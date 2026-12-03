# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate engine, state-agent and policy configuration from one TP1 topology."""

import hashlib
import json
import os
import sys
from pathlib import Path

from dynamo.common.kv_state_agent import validate_advertise_host, worker_raw_topic


def configure(root: Path, count: int) -> None:
    host = os.environ["ADVERTISE_HOST"]
    validate_advertise_host(host)
    block = int(os.environ["BLOCK_SIZE"])
    slots = int(os.environ["MANAGED_SLOTS"])
    cpu_bytes = int(os.environ["CPU_OFFLOAD_BYTES"])
    if min(count, block, slots, cpu_bytes) < 1:
        raise ValueError(
            "worker count, cache capacities and block size must be positive"
        )
    geometry = [
        os.environ[k] for k in ("MODEL", "MODEL_REVISION", "DTYPE", "BLOCK_SIZE")
    ]
    layout = hashlib.sha256(
        json.dumps(["TP1", "full_attention", *geometry]).encode()
    ).hexdigest()
    workers = []
    for rank in range(count):
        owner = f"{layout[:32]}:{layout[32:]}/0000000000000001/{rank:032x}"
        topic = worker_raw_topic([owner])
        events = int(os.environ["EVENT_PORT_BASE"]) + rank
        control = int(os.environ["CONTROL_PORT_BASE"]) + rank
        transfer = {
            "kv_connector": "OffloadingConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "cpu_bytes_to_use": cpu_bytes,
                "spec_name": "TieringOffloadingSpec",
                "blocks_per_chunk": 1,
                "self_describing_kv_events": True,
                "dynamo_state_agent": {
                    "raw_advertise_host": host,
                    "cache_owner_ids": {"0": owner},
                },
                "secondary_tiers": [
                    {
                        "type": "kvcr",
                        "router_capabilities": ["router_hint"],
                        "control_host": host,
                        "control_ports": [control],
                        "control_advertise_host": host,
                        "secondary_g2_slots": slots,
                        "enable_telemetry": True,
                    }
                ],
            },
        }
        event_config = {
            "publisher": "zmq",
            "topic": topic,
            # vLLM binds wildcard addresses and connects to named hosts.
            "endpoint": f"tcp://*:{events}",
            "enable_kv_cache_events": True,
        }
        workers.append(
            {
                "owner": owner,
                "events": f"tcp://{host}:{events}",
                "topic": topic,
                "control": f"tcp://{host}:{control}",
                "layout": layout,
                "block_size": block,
                "capacity_blocks": slots,
            }
        )
        (root / f"tier-{rank}.json").write_text(json.dumps(transfer))
        (root / f"events-{rank}.json").write_text(json.dumps(event_config))
    (root / "workers.json").write_text(json.dumps(workers, indent=2) + "\n")


if __name__ == "__main__":
    configure(Path(sys.argv[1]), int(sys.argv[2]))
