# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write the two worker configs and admission policy from one local topology."""

import json
import os
import sys
from pathlib import Path


def configure(root: Path) -> None:
    base_port = int(os.environ["PORT_BASE"])
    block_size = int(os.environ["BLOCK_SIZE"])
    parameters = {"block_size": block_size}
    if "MIN_READBACK_TOKENS" in os.environ:
        minimum = int(os.environ["MIN_READBACK_TOKENS"])
        if minimum < 0:
            raise ValueError("MIN_READBACK_TOKENS must be nonnegative")
        parameters["min_readback_tokens"] = minimum
    if os.environ.get("MOVE_POLICY") == "pressure":
        parameters["stage_on_first_use"] = True
    if os.environ.get("MOVE_POLICY") == "readback":
        parameters["enable_moves"] = False
    for index, role in enumerate(("prefill", "decode")):
        control_port = base_port + index
        event_port = base_port + 2 + index
        slots = int(os.environ[f"{role.upper()}_SLOTS"])
        if slots <= 0:
            raise ValueError(f"{role} requires a positive managed G2 slot count")
        topic = f"kvcr-{role}"
        parameters[role] = {
            "events": f"tcp://127.0.0.1:{event_port}",
            "topic": topic,
            "control": f"tcp://127.0.0.1:{control_port}",
            "capacity_blocks": slots,
        }
        tier = {
            "type": "kvcr",
            "router_capabilities": ["router_hint"],
            "control_host": "127.0.0.1",
            "control_advertise_host": "127.0.0.1",
            "control_ports": [control_port],
            "secondary_g2_slots": slots,
            "opportunistic_query": False,
            "enable_telemetry": True,
        }
        offload = {
            "kv_connector": "OffloadingConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "spec_name": "TieringOffloadingSpec",
                "cpu_bytes_to_use": int(os.environ["CPU_OFFLOAD_BYTES"]),
                "blocks_per_chunk": 1,
                "self_describing_kv_events": True,
                "secondary_tiers": [tier],
            },
        }
        # MultiConnector uses the first matching child for loads. Decode must
        # prefer the NIXL handoff when it has both a handoff and a cache hit.
        nixl = {
            "kv_connector": "NixlConnector",
            "kv_role": "kv_producer" if role == "prefill" else "kv_consumer",
        }
        transfer = {
            "kv_connector": "MultiConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"connectors": [nixl, offload]},
        }
        events = {
            "publisher": "zmq",
            "enable_kv_cache_events": True,
            "endpoint": f"tcp://*:{event_port}",
            "topic": topic,
        }
        (root / f"{role}-transfer.json").write_text(json.dumps(transfer))
        (root / f"{role}-events.json").write_text(json.dumps(events))
    policy = {
        "request_classifier": {"type": "kvcr-decode-spill", "parameters": parameters}
    }
    (root / "policy.json").write_text(json.dumps(policy, indent=2) + "\n")


if __name__ == "__main__":
    configure(Path(sys.argv[1]))
