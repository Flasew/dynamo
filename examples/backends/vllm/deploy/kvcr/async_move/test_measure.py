# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression checks for Dynamo's repeated vLLM series on the worker metrics port."""

import io

import pytest

import measure


@pytest.mark.parametrize("replica", [6, 7])
def test_scrape_counts_a_series_once_and_rejects_conflicts(monkeypatch, replica):
    lines = [
        'vllm:kvcr_state{resource="poc_reused_slot_hits",engine="0"} 2',
        'vllm:kvcr_state{resource="poc_move_submitted",engine="0"} 0',
        'vllm:kvcr_state{resource="poc_duplicate_bytes_reclaimed",engine="0"} 6',
        f'vllm:kvcr_state{{engine="0",resource="poc_duplicate_bytes_reclaimed"}} {replica}',
        'vllm:kvcr_state{resource="poc_duplicate_bytes_reclaimed",engine="1"} 3',
    ]
    monkeypatch.setattr(
        measure,
        "urlopen",
        lambda *args, **kwargs: io.BytesIO("\n".join(lines).encode()),
    )
    if replica == 6:
        assert measure.scrape("unused")["duplicate_bytes_reclaimed"] == 9
    else:
        with pytest.raises(ValueError, match="Conflicting samples"):
            measure.scrape("unused")
