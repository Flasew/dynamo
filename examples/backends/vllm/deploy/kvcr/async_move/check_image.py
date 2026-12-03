# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the server's installed key adapter, worker entry point and router metadata."""

import hashlib
import os
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

os.environ["VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES"] = "1"

import dynamo.vllm.main  # noqa: F401
from dynamo.llm import WorkerType
from dynamo.vllm.kv_hints import resolve_kv_transfer_hint_sources
from vllm.v1.kv_offload.base import make_offload_key
from vllm.v1.kv_offload.tiering.kvcr import manager

assert version("vllm") == "0.34.0" and version("kvcr") == "0.2.1"
assert hashlib.sha256(Path(manager.__file__).read_bytes()).hexdigest() == (
    "893ab4334f738a25e011c4c1a6fc041e02a9bd24c730aa78fed7bb0451b4f74a"
)
adapter = manager._VllmKeyAdapter()
key = make_offload_key(bytes(range(32)), 0)
assert type(adapter.encode_to_router(adapter.decode_from_framework(key))) is int
extra = {
    "secondary_tiers": [
        {
            "type": "kvcr",
            "router_capabilities": ["router_hint"],
            "control_advertise_host": "worker",
            "control_ports": [23280],
        }
    ]
}
args = SimpleNamespace(
    kv_transfer_config=SimpleNamespace(kv_connector_extra_config=extra)
)
assert (
    resolve_kv_transfer_hint_sources(args, WorkerType.Aggregated)[
        0
    ].source_control_endpoint
    == "tcp://worker:23280"
)
for name in ("ai-dynamo", "ai-dynamo-runtime", "vllm", "kvcr", "torch", "nixl"):
    print(f"{name}=={version(name)}")
