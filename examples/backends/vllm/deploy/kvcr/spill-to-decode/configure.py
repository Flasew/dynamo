# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write the worker connector configs and the router policy for serve.sh.

Usage: configure.py RUN_DIR. Reads the environment serve.sh exports and writes
<worker>-transfer.json and <worker>-events.json for every worker, and policy.yaml.
The workers are "prefill", "decode" and, with PREFILL_WORKERS or DECODE_WORKERS above 1,
"prefill1", "prefill2", ... and "decode1", "decode2", ...
"""

import json
import math
import os
import re
import sys
from pathlib import Path


def env_int(name: str) -> int:
    return int(os.environ[name])


def workers() -> list[tuple[str, str]]:
    """The (name, role) of every worker: the prefill workers, then the decode workers."""
    named = []
    for role in ("prefill", "decode"):
        count = int(os.environ.get(f"{role.upper()}_WORKERS") or 1)
        if count < 1:
            sys.exit(f"{role.upper()}_WORKERS must be a positive integer")
        named += [(role, role)] + [(f"{role}{n}", role) for n in range(1, count)]
    return named


def ports(index: int) -> tuple[int, int]:
    """The KVCR control port and the KV event port of worker number `index`.

    Control ports come first, one per worker, then the event ports. serve.sh puts the NIXL
    side-channel ports after those.
    """
    port_base = env_int("PORT_BASE")
    return port_base + index, port_base + len(workers()) + index


def tiering_extra(role: str) -> dict:
    """More keys for one role's TieringOffloadingSpec, from <ROLE>_TIERING_EXTRA.

    PREFILL_TIERING_EXTRA and DECODE_TIERING_EXTRA are JSON objects (no spaces when they pass
    through ARM_ENV). Each is merged last into the spec's extra config of every worker of
    that role, so it can also replace a key set below. This is how an arm turns on the store
    admission of vLLM pull request 66154:
    {"store_admission_policy":"bounded","store_batch_chunks":256,
    "store_max_inflight_chunks":512,"store_read_reserve_chunks":128}
    """
    name = f"{role.upper()}_TIERING_EXTRA"
    try:
        extra = json.loads(os.environ.get(name) or "{}")
    except json.JSONDecodeError as error:
        sys.exit(f"{name} must be a JSON object: {error}")
    if not isinstance(extra, dict):
        sys.exit(f"{name} must be a JSON object")
    return extra


def worker_configs(index: int) -> tuple[dict, dict]:
    """The KV connector and KV event configs of one worker."""
    name, role = workers()[index]
    host = os.environ["KVCR_HOST"]
    control_port, events_port = ports(index)
    kvcr_tier = {
        "type": "kvcr",
        # Lets the router address this pool in kv.fetch and kv.move.
        "router_capabilities": ["router_hint"],
        "control_host": host,
        "control_advertise_host": host,
        "control_ports": [control_port],
        # A KVCR-owned pool on every worker: the source and the destination of a move.
        "secondary_g2_slots": env_int(f"{role.upper()}_SLOTS"),
        # A fetch reads exactly the blocks the router named.
        "opportunistic_query": False,
        # One deadline covers a whole prefix or a whole move action.
        "operation_timeout_ms": env_int("KVCR_OPERATION_TIMEOUT_MS"),
        "abandon_timeout_ms": env_int("KVCR_ABANDON_TIMEOUT_MS"),
        "enable_telemetry": os.environ["KVCR_TELEMETRY"] == "1",
    }
    transfer = {
        "kv_connector": "MultiConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "connectors": [
                # First, so the prefill-to-decode handoff wins a load.
                {
                    "kv_connector": "NixlConnector",
                    "kv_role": "kv_producer" if role == "prefill" else "kv_consumer",
                },
                {
                    "kv_connector": "OffloadingConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {
                        "spec_name": "TieringOffloadingSpec",
                        "cpu_bytes_to_use": env_int(f"{role.upper()}_HOST_BYTES"),
                        # One engine block per KVCR slot, so every block hash resolves.
                        "blocks_per_chunk": 1,
                        # KVCR-owned stores carry tokens, which is how the router
                        # learns which prompt a block belongs to.
                        "self_describing_kv_events": True,
                        "secondary_tiers": [kvcr_tier],
                        **tiering_extra(role),
                    },
                },
            ]
        },
    }
    events = {
        "publisher": "zmq",
        "enable_kv_cache_events": True,
        "endpoint": f"tcp://*:{events_port}",
        "topic": f"kvcr-{name}",
    }
    return transfer, events


def local_prefill_policy() -> str | None:
    """The conditional-disaggregation policy that LOCAL_PREFILL_EXTRA names, or None.

    serve.sh hands LOCAL_PREFILL_EXTRA to the frontend as members of a JSON object, and the
    frontend reads them with a JSON parser. They are read the same way here and not as text:
    '"policy": "isl_or_wait"', with a space, names the same policy. LOCAL_DECODE_COST_FACTOR
    and LOCAL_MAX_LARGE are checked here too. The frontend only logs a value it cannot take
    and then serves with the defaults of both, and under another policy it reads neither.
    """
    name = None
    if os.environ.get("LOCAL_PREFILL_TOKENS") and os.environ.get("LOCAL_PREFILL_EXTRA"):
        try:
            members = json.loads("{" + os.environ["LOCAL_PREFILL_EXTRA"] + "}")
        except json.JSONDecodeError as error:
            sys.exit(
                "LOCAL_PREFILL_EXTRA must be members of a JSON object, such as "
                f'"policy":"isl_or_wait": {error}'
            )
        name = members.get("policy")
    factor = os.environ.get("LOCAL_DECODE_COST_FACTOR")
    limit = os.environ.get("LOCAL_MAX_LARGE")
    if (factor or limit) and name != "isl_or_wait":
        sys.exit(
            "LOCAL_DECODE_COST_FACTOR and LOCAL_MAX_LARGE need LOCAL_PREFILL_TOKENS and "
            '"policy":"isl_or_wait" in LOCAL_PREFILL_EXTRA: nothing else reads them'
        )
    if factor and not (
        re.fullmatch(r"[0-9]+(\.[0-9]+)?", factor) and 0 < float(factor) < math.inf
    ):
        sys.exit("LOCAL_DECODE_COST_FACTOR must be a positive number, such as 1.5")
    if limit and not re.fullmatch(r"[0-9]{1,9}", limit):
        sys.exit("LOCAL_MAX_LARGE must be a whole number, 0 or more")
    return name


def policy() -> dict:
    """The router policy: the plugin, where its hints are attached, and queueing."""
    host = os.environ["KVCR_HOST"]
    # For every SPILL_POLICY: a setting of the router's local-or-hop rule that would not be
    # read as it was meant stops the launcher here.
    local_policy = local_prefill_policy()
    pools = {}
    for index, (name, role) in enumerate(workers()):
        control_port, events_port = ports(index)
        pools[name] = {
            "control": f"tcp://{host}:{control_port}",
            "events": f"tcp://{host}:{events_port}",
            "topic": f"kvcr-{name}",
            "capacity_blocks": env_int(f"{role.upper()}_SLOTS"),
        }
    config: dict = {}
    mode = os.environ["SPILL_POLICY"]
    if mode == "peer":
        # A request about to be prefilled on any worker can carry a fetch from another, so
        # both roles list the hint, with the same parameters: every worker, the prefill
        # workers first.
        parameters = {
            "block_size": env_int("BLOCK_SIZE"),
            "workers": [
                {
                    "name": name,
                    "role": role,
                    "control": pools[name]["control"],
                    "events": pools[name]["events"],
                    "topic": pools[name]["topic"],
                    # The worker's KVCR pool, in blocks. 0 means it has none.
                    "pool_blocks": pools[name]["capacity_blocks"],
                }
                for name, role in workers()
            ],
        }
        # A fetch takes about as long to arrive as the pause LOCAL_PREFILL_TOKENS allows, so
        # one that saves less computing than that is not worth sending.
        if os.environ.get("LOCAL_PREFILL_TOKENS"):
            parameters["min_fetch_blocks"] = max(
                1, env_int("LOCAL_PREFILL_TOKENS") // env_int("BLOCK_SIZE")
            )
            # The router's own threshold, so the plugin can tell which requests will take the
            # prefill hop.
            parameters["local_prefill_tokens"] = env_int("LOCAL_PREFILL_TOKENS")
            # With "policy":"isl_or_wait" in LOCAL_PREFILL_EXTRA the router also prefills a
            # turn of that size or more on its decode worker when the prefill worker is busy.
            # The plugin cannot see the router's policy, so it is told to stop waiting for
            # such a request at its decode booking. Otherwise the parameter is not written:
            # a plugin without it refuses it.
            if local_policy == "isl_or_wait":
                parameters["forget_local_turns"] = True
        # Decode workers that act on hints carried by handed-off requests.
        if os.environ.get("DECODE_HOP_HINTS") == "1":
            parameters["hop_carriers"] = True
        # Optional overrides, such as {"min_fetch_blocks": 4}.
        parameters.update(json.loads(os.environ.get("PEER_PARAMETERS") or "{}"))
        hint = {"type": "kvcr-peer-fetch", "parameters": parameters}
        config["worker_selection"] = {
            role: {"type": "dynamo-default-cost-fn", "hints": [hint]}
            for role in ("prefill", "decode")
        }
    elif mode != "off":
        # The plugin of spill and readback knows one prefill and one decode pool.
        if len(pools) != 2:
            sys.exit(
                f"SPILL_POLICY={mode} runs one prefill and one decode worker: "
                "unset PREFILL_WORKERS and DECODE_WORKERS"
            )
        parameters = {
            "block_size": env_int("BLOCK_SIZE"),
            "mode": os.environ["SPILL_POLICY"],
            **pools,
            # Optional overrides, such as {"high_watermark": 0.6, "low_watermark": 0.3}.
            **json.loads(os.environ.get("SPILL_PARAMETERS") or "{}"),
        }
        # Admission control owns the policy.
        config["request_classifier"] = {
            "type": "kvcr-decode-spill",
            "parameters": parameters,
        }
        # Its actions ride on requests booked on a prefill worker.
        config["worker_selection"] = {
            "prefill": {
                "type": "dynamo-default-cost-fn",
                "hints": [{"type": "kvcr-decode-spill"}],
            }
        }
    queue_frac = os.environ.get("PREFILL_QUEUE_FRAC")
    deadline_ms = os.environ.get("QUEUE_DEADLINE_MS")
    if deadline_ms:
        if not queue_frac or os.environ.get("QUEUE_POLICY") != "wspt":
            sys.exit("QUEUE_DEADLINE_MS needs PREFILL_QUEUE_FRAC and QUEUE_POLICY=wspt")
        if not deadline_ms.isdigit() or int(deadline_ms) == 0:
            sys.exit("QUEUE_DEADLINE_MS must be a positive number of milliseconds")
    if queue_frac:
        # Hold requests in the router rather than inside the prefill engine, so a
        # request is booked, and its hint written, just before it runs.
        # QUEUE_POLICY orders that queue: fcfs (default), or wspt, which serves the request with
        # the fewest tokens to compute first.
        policy_class = {
            "name": "standard",
            "queue_policy": os.environ.get("QUEUE_POLICY") or "fcfs",
            "quantum": 1,
            "prefill_busy_threshold_frac": float(queue_frac),
        }
        # QUEUE_DEADLINE_MS, with wspt: a request that has waited this long since it reached
        # the router is released next, whatever it costs. The two keys are written only when
        # it is set: a router without them refuses a policy file that names them.
        if deadline_ms:
            policy_class["slo_ttft_ms"] = int(deadline_ms)
            policy_class["overdue_first"] = True
        config["policy_classes"] = [policy_class]
    return config


def main() -> None:
    run_dir = Path(sys.argv[1])
    # Before any file is written, so a refused setting leaves nothing behind.
    router_policy = policy()
    for role in ("prefill", "decode"):
        tiering_extra(role)
    for index, (name, _) in enumerate(workers()):
        transfer, events = worker_configs(index)
        (run_dir / f"{name}-transfer.json").write_text(json.dumps(transfer))
        (run_dir / f"{name}-events.json").write_text(json.dumps(events))
    # Every arm gets the same router queueing; only the plugin differs. JSON is YAML.
    if router_policy:
        (run_dir / "policy.yaml").write_text(json.dumps(router_policy, indent=2))


if __name__ == "__main__":
    main()
