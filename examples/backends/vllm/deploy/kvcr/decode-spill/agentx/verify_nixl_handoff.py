# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise installed vLLM arbitration with an ordinary NIXL pull and a pending KVCR promotion."""

import argparse
import inspect
from types import MethodType
from types import SimpleNamespace as Obj
from unittest.mock import Mock

from dynamo.vllm.handlers import _update_kv_transfer_params
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_scheduler import (
    NixlPullConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
    _create_req_context,
)
from vllm.v1.kv_offload.base import LookupResult
from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager


def arbitration(params, enabled):
    sampling = Obj(extra_args={})
    kwargs = (
        {"decode_handoff_only": enabled}
        if "decode_handoff_only"
        in inspect.signature(_update_kv_transfer_params).parameters
        else {}
    )
    _update_kv_transfer_params(sampling, params, **kwargs)
    req = Obj(
        request_id="turn",
        prompt_token_ids=[1] * 513,
        kv_hints=None,
        kv_transfer_params=sampling.extra_args["kv_transfer_params"],
    )
    # Only physical cache residency / job readiness are test doubles. Use the
    # installed request parser, prefix scan, tier manager and MultiConnector.
    secondary = Mock(medium=None, locality=None)
    secondary.lookup.return_value = LookupResult.HIT
    manager = Obj(
        primary_tier=Mock(),
        secondary_tiers=[secondary],
        _metrics=Mock(),
        _maybe_process_finished_jobs=Mock(),
        _promotions_held=False,
        _initiate_promotion=Mock(return_value=True),
    )
    manager.primary_tier.lookup.return_value = LookupResult.MISS
    manager.lookup = MethodType(TieringOffloadingManager.lookup, manager)
    sched = Obj(manager=manager, _events_tracker=Mock())
    ctx = _create_req_context(req, sched)

    def offload(request, local):
        hits = OffloadingConnectorScheduler._maximal_prefix_lookup(
            sched, [b"block"], ctx, request, None, 0
        )
        return (None if hits is None else 0, False)

    nixl = Obj(
        _get_remote_prefill_token_count=lambda n: n,
        is_bidirectional_kv_xfer_enabled=False,
    )
    nixl.get_num_new_matched_tokens = MethodType(
        NixlPullConnectorScheduler.get_num_new_matched_tokens, nixl
    )
    multi = Obj(
        _connectors=[nixl, Obj(get_num_new_matched_tokens=offload)],
        _requests_to_connector={},
    )
    return (
        MultiConnector.get_num_new_matched_tokens(multi, req, 0),
        manager._initiate_promotion.call_count,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock", action="store_true")
    args = ap.parse_args()
    ready = dict(
        do_remote_prefill=True,
        transfer_mode="pull",
        remote_engine_id="P",
        remote_request_id="prefill",
        remote_host="localhost",
        remote_port=4410,
        remote_block_ids=[[0, 1]],
    )
    pending = ((None, False), 1)
    complete = ((513, True), 0)
    cases = [
        ("native handoff", ready, True, pending if args.stock else complete),
        ("flag disabled", ready, False, pending),
        ("standalone decode canary", {}, True, pending),
        ("unmatched peer metadata", {**ready, "remote_block_ids": []}, True, pending),
        ("explicit user tiers", {**ready, "kv_load_tiers": [{}]}, True, pending),
    ]
    for name, params, enabled, expect in cases:
        result = arbitration(params, enabled)
        assert result == expect, (name, result, expect)
        print(f"{name}: selected={result[0]}, pending promotions={result[1]}")
