# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the server's installed key adapter, worker entry point and router metadata."""

import hashlib
import json
import os
from functools import partial
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

os.environ["VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES"] = "1"

from configure import configure
import kvcr
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
    OffloadPromMetrics,
)
from vllm.distributed.kv_events import ZmqEventPublisher

import dynamo.vllm.main  # noqa: F401
from dynamo.llm import WorkerType
from dynamo.vllm.kv_hints import resolve_kv_transfer_hint_sources
from vllm.v1.kv_offload.base import make_offload_key
from vllm.v1.kv_offload.tiering.kvcr import manager

assert version("vllm") == "0.34.0" and version("kvcr") == "0.2.1"
assert hashlib.sha256(Path(manager.__file__).read_bytes()).hexdigest() == (
    "129ae160ddb4b5948f149be4a906189c1cac1332c74d2e044de5f1809570a4e0"
)
adapter = manager._VllmKeyAdapter()
key = make_offload_key(bytes(range(32)), 0)
assert type(adapter.encode_to_router(adapter.decode_from_framework(key))) is int


def verify_metric_families(config):
    registry = CollectorRegistry()
    collector = OffloadPromMetrics(
        config,
        {cls: partial(cls, registry=registry) for cls in (Counter, Gauge, Histogram)},
        ["engine"],
        {0: ["0"]},
    )
    stats = OffloadingConnectorStats()
    stats.observe_histogram(kvcr.DURATION_METRIC, 0.01, ("fetch", "success"))
    stats.increase_counter(kvcr.TRANSFER_BYTES_METRIC, 4096, ("source_write",))
    stats.increase_counter(kvcr.TRANSFER_BLOCKS_METRIC, 1, ("source_write",))
    stats.set_gauge(kvcr.STATE_METRIC, 4096, ("poc_duplicate_bytes_reclaimed",))
    stats.increase_counter(kvcr.UNSERVED_BLOCKS_METRIC, 2, ("source_write", "miss"))
    # Cross the adapter's namespacing boundary before using vLLM's real collector.
    tier = SimpleNamespace(_kvcr=SimpleNamespace(get_stats=lambda: stats))
    collector.observe(manager.KVCRSecondaryTierManager.get_stats(tier).data)
    assert (
        registry.get_sample_value(
            "vllm:kvcr_unserved_blocks_total",
            {"engine": "0", "scope": "source_write", "reason": "miss"},
        )
        == 2
    )


# Validate the same engine and observer settings the launcher generates.
os.environ.update(
    MODEL="test-model",
    MODEL_REVISION="test-revision",
    DTYPE="bfloat16",
    ADVERTISE_HOST="worker",
    BLOCK_SIZE="16",
    MANAGED_SLOTS="32",
    CPU_OFFLOAD_BYTES="1048576",
    EVENT_PORT_BASE="23080",
    CONTROL_PORT_BASE="23280",
)
with TemporaryDirectory() as directory:
    root = Path(directory)
    configure(root, 2)
    for rank, worker in enumerate(json.loads((root / "workers.json").read_text())):
        events = json.loads((root / f"events-{rank}.json").read_text())
        assert ZmqEventPublisher._is_bind_endpoint(events["endpoint"])
        assert events["endpoint"].replace("://*", "://worker") == worker["events"]
        assert events["topic"] == worker["topic"]
        tier = json.loads((root / f"tier-{rank}.json").read_text())
        args = SimpleNamespace(kv_transfer_config=SimpleNamespace(**tier))
        if rank == 0:
            verify_metric_families(args)
        sources = resolve_kv_transfer_hint_sources(args, WorkerType.Aggregated)
        assert sources[0].source_control_endpoint == worker["control"]
for name in ("ai-dynamo", "ai-dynamo-runtime", "vllm", "kvcr", "torch", "nixl"):
    print(f"{name}=={version(name)}")
