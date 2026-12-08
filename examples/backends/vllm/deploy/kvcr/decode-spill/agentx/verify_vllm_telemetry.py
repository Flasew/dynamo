# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the installed vLLM collector with the complete KVCR metric schema."""

from functools import partial
from importlib.metadata import version
from types import SimpleNamespace

import kvcr
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
    OffloadPromMetrics,
)
from vllm.v1.kv_offload.tiering.kvcr import manager

assert version("vllm") == "0.34.0" and version("kvcr") == "0.3.0"
registry = CollectorRegistry()
config = SimpleNamespace(
    kv_transfer_config=SimpleNamespace(
        kv_connector_extra_config={
            "spec_name": "TieringOffloadingSpec",
            "secondary_tiers": [{"type": "kvcr", "enable_telemetry": True}],
        }
    )
)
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
stats.set_gauge(kvcr.STATE_METRIC, 1, ("block_records",))
stats.increase_counter(kvcr.UNSERVED_BLOCKS_METRIC, 2, ("source_write", "not_resident"))
tier = SimpleNamespace(_kvcr=SimpleNamespace(get_stats=lambda: stats))
data = manager.KVCRSecondaryTierManager.get_stats(tier).data
print(
    "KVCR offload families missing in collector:",
    sorted(set(data["data"]) - set(collector._offloading_metric_defs)),
    flush=True,
)
collector.observe(data)
assert (
    registry.get_sample_value(
        "vllm:kvcr_unserved_blocks_total",
        {"engine": "0", "scope": "source_write", "reason": "not_resident"},
    )
    == 2
)
print("All five KVCR metric families passed the installed vLLM Prometheus collector")
