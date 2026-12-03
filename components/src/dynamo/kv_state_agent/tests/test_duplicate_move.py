# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import msgspec
import pytest

from dynamo.kv_state_agent.duplicate_move import Inventory, Worker, sample


def pool(i, *, capacity=4, layout="tp1-qwen3-fp16"):
    return Inventory(
        Worker(
            str(i),
            f"tcp://w{i}:23080",
            "topic",
            f"tcp://w{i}:23280",
            layout=layout,
            block_size=2,
            capacity_blocks=capacity,
        )
    )


def store(*hashes, parent=None, **fields):
    return {
        "type": "BlockStored",
        "block_hashes": list(hashes),
        "parent_block_hash": parent,
        "token_ids": list(range(2 * len(hashes))),
        "group_idx": 0,
        "block_size": 2,
        "kv_cache_spec_kind": "full_attention",
        "ownership": "kvcr",
        "medium": "CPU",
        **fields,
    }


def remove(*hashes):
    return {
        "type": "BlockRemoved",
        "block_hashes": list(hashes),
        "group_idx": 0,
        "ownership": "kvcr",
        "medium": "CPU",
    }


def batch(p, seq, *events):
    p.receive(
        [b"topic", seq.to_bytes(8, "big"), msgspec.msgpack.encode([1.0, events, 0])]
    )


def test_sends_trailing_managed_hashes_on_source_and_suppresses_duplicates():
    a, b = pool(0), pool(1, capacity=8)
    for p in (a, b):
        batch(p, 0, store(0, 1, 2, -1))
    frames = []

    def send(worker, frame):
        frames.append((worker, msgspec.msgpack.decode(frame)))
        return True

    sample([a, b], None, 1, 2, 1)
    assert a.pending == set() and a.counters["samples_with_move_candidate"] == 1
    sample([a, b], send, 1, 2, 1)
    sample([a, b], send, 1, 2, 1)
    assert len(frames) == 1
    worker, envelope = frames[0]
    assert worker == a.worker
    assert envelope == {
        "protocol_version": "0.1",
        "message_id": envelope["message_id"],
        "actions": [
            {
                "action_id": "a1",
                "action_type": "kv.move",
                "action_version": "1.0",
                "payload": {
                    "destination_control_endpoint": b.worker.control,
                    "block_hashes": [2, (1 << 64) - 1],
                },
            }
        ],
    }
    assert a.pending == {2, (1 << 64) - 1}
    batch(a, 1, remove(-1))
    sample([a, b], send, 0.5, 2, 1)
    assert len(frames) == 1 and a.pending == {2}
    batch(a, 2, remove(2))
    assert not a.pending and a.counters["observed_removals_after_send"] == 2


@pytest.mark.parametrize(
    "fields",
    [
        {"ownership": None},
        {"medium": "GPU"},
        {"medium": "STORAGE"},
        {"locality": "REMOTE"},
        {"group_idx": 1},
        {"kv_cache_spec_kind": "sliding_window"},
        {"block_size": 0, "token_ids": []},
        {"token_ids": [1]},
    ],
)
def test_excludes_ineligible_inventory(fields):
    p = pool(0)
    batch(p, 0, store(1, 2, **fields))
    assert not p.parents


def test_pressure_layout_and_complete_destination_prefix_required():
    a, b = pool(0), pool(1)
    c = pool(2, layout="different")
    batch(a, 0, store(1, 2, 3))
    batch(b, 0, store(2, 3, parent=1))  # Misses the root.
    batch(c, 0, store(1, 2, 3))
    sample([a, b, c], None, 0.5, 16, 4)
    assert a.counters["samples_with_move_candidate"] == 0
    batch(b, 1, store(1))
    sample([a, b, c], None, 1, 16, 4)
    assert a.counters["peak_duplicate_blocks"] == 3
    assert a.counters["samples_with_move_candidate"] == 0
    sample([a, b, c], None, 0.75, 16, 4)
    assert a.counters["samples_with_move_candidate"] == 1


def test_gap_withdraws_owner_and_unobserved_move_stays_charged():
    a, b, c, d = (pool(i) for i in range(4))
    batch(a, 0, store(1, 2))
    batch(b, 0, store(1, 2))
    batch(c, 0, store(3, 4))
    batch(d, 0, store(3, 4))
    sample([a, b, c, d], lambda *_: True, 0.5, 16, 1)
    assert a.pending == {2} and all(not p.pending for p in (b, c, d))
    batch(a, 2, remove(2))
    assert a.fault and not a.parents
    sample([a, b, c, d], lambda *_: True, 0.5, 16, 1)
    assert a.pending == {2} and all(not p.pending for p in (b, c, d))


def test_send_backpressure_leaves_inventory_untouched():
    a, b = pool(0), pool(1)
    for p in (a, b):
        batch(p, 0, store(1, 2))
    sample([a, b], lambda *_: False, 0.5, 16, 1)
    assert a.parents == b.parents == {1: None, 2: 1}
    assert not a.pending and not b.pending
    assert a.counters["socket_would_block"] == 1


def test_fork_retains_branch_point_and_shared_root():
    a, b = pool(0, capacity=5), pool(1, capacity=8)
    for p in (a, b):
        batch(p, 0, store(1, 2, 3), store(4, 5, parent=2))
    sample([a, b], lambda *_: True, 1.0, 16, 1)
    assert a.pending == {4, 5}
