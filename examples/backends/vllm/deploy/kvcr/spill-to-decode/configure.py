# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write the worker connector configs and the router policy for serve.sh.

Usage: configure.py RUN_DIR. Reads the environment serve.sh exports and writes
{prefill,decode}-transfer.json, {prefill,decode}-events.json and policy.yaml.
"""

import json
import os
import sys
from pathlib import Path

ROLES = ("prefill", "decode")


def env_int(name: str) -> int:
    return int(os.environ[name])


def worker_configs(role_index: int) -> tuple[dict, dict]:
    """The KV connector and KV event configs of one worker."""
    role = ROLES[role_index]
    port_base = env_int("PORT_BASE")
    host = os.environ["KVCR_HOST"]
    kvcr_tier = {
        "type": "kvcr",
        # Lets the router address this pool in kv.fetch and kv.move.
        "router_capabilities": ["router_hint"],
        "control_host": host,
        "control_advertise_host": host,
        "control_ports": [port_base + role_index],
        # A KVCR-owned pool on both workers: the source and the destination of a move.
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
                    "kv_role": ("kv_producer", "kv_consumer")[role_index],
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
                    },
                },
            ]
        },
    }
    events = {
        "publisher": "zmq",
        "enable_kv_cache_events": True,
        "endpoint": f"tcp://*:{port_base + 2 + role_index}",
        "topic": f"kvcr-{role}",
    }
    return transfer, events


def policy() -> dict:
    """The router policy: the admission plugin, where its hints are attached, and queueing."""
    port_base = env_int("PORT_BASE")
    host = os.environ["KVCR_HOST"]
    pools = {
        role: {
            "control": f"tcp://{host}:{port_base + index}",
            "events": f"tcp://{host}:{port_base + 2 + index}",
            "topic": f"kvcr-{role}",
            "capacity_blocks": env_int(f"{role.upper()}_SLOTS"),
        }
        for index, role in enumerate(ROLES)
    }
    config: dict = {}
    if os.environ["SPILL_POLICY"] != "off":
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
    if queue_frac:
        # Hold requests in the router rather than inside the prefill engine, so a
        # request is booked, and its hint written, just before it runs.
        config["policy_classes"] = [
            {
                "name": "standard",
                "queue_policy": "fcfs",
                "quantum": 1,
                "prefill_busy_threshold_frac": float(queue_frac),
            }
        ]
    return config


def main() -> None:
    run_dir = Path(sys.argv[1])
    for index, role in enumerate(ROLES):
        transfer, events = worker_configs(index)
        (run_dir / f"{role}-transfer.json").write_text(json.dumps(transfer))
        (run_dir / f"{role}-events.json").write_text(json.dumps(events))
    # Every arm gets the same router queueing; only the plugin differs. JSON is YAML.
    router_policy = policy()
    if router_policy:
        (run_dir / "policy.yaml").write_text(json.dumps(router_policy, indent=2))


if __name__ == "__main__":
    main()
