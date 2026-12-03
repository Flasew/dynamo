# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Observe a homogeneous TP1 deployment's owned residency streams beside the router."""

import argparse
import json
import logging
import math
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import msgspec
import zmq
from zmq.utils.monitor import recv_monitor_message

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Worker:
    owner: str
    events: str
    topic: str
    control: str
    layout: str
    block_size: int
    capacity_blocks: int

    def __post_init__(self):
        if not (self.owner and self.topic and self.layout):
            raise ValueError("owner, exact event topic and layout digest are required")
        if self.block_size <= 0 or self.capacity_blocks <= 0:
            raise ValueError("block_size and capacity_blocks must be positive")
        if not all(uri.startswith("tcp://") for uri in (self.events, self.control)):
            raise ValueError("expected advertised TCP endpoints")


def encode_move(destination: str, hashes: list[int], message_id: str) -> bytes:
    return msgspec.msgpack.encode(
        {
            "protocol_version": "0.1",
            "message_id": message_id,
            "actions": [
                {
                    "action_type": "kv.move",
                    "action_id": "a1",
                    "action_version": "1.0",
                    "payload": {
                        "destination_control_endpoint": destination,
                        "block_hashes": hashes,
                    },
                }
            ],
        }
    )


def router_hash(value):
    if type(value) is not int or not -(1 << 63) <= value < 1 << 64:
        raise ValueError("expected a vLLM integer block hash")
    return value % (1 << 64)


@dataclass
class Inventory:
    worker: Worker
    # One process-local managed slot per full-attention block, one group and rank.
    parents: dict[int, int | None] = field(default_factory=dict)
    # An uncertain send must never make this copy a destination.
    submitted: set[int] = field(default_factory=set)
    pending: set[int] = field(default_factory=set)
    counters: Counter = field(default_factory=Counter)
    cursor: int | None = None
    fault: str | None = None

    def withdraw(self, reason):
        if self.fault is None:
            log.warning("withdrawing %s: %s", self.worker.owner, reason)
        self.fault = reason
        self.parents.clear()
        # Keep an unresolved send charged to the global limit.

    def receive(self, frames):
        if self.fault:
            return
        try:
            topic, cursor, payload = frames
            if topic != self.worker.topic.encode() or len(cursor) != 8:
                raise ValueError("incorrect event topic or cursor length")
            cursor = int.from_bytes(cursor, "big")
            if self.cursor is not None and cursor != self.cursor + 1:
                raise ValueError(f"event cursor jumped from {self.cursor} to {cursor}")
            self.cursor = cursor
            batch = msgspec.msgpack.decode(payload)
            if len(batch) not in (2, 3) or (
                len(batch) == 3 and batch[2] not in (None, 0)
            ):
                raise ValueError("expected a vLLM batch for a TP1 worker at DP rank 0")
            for event in batch[1]:
                self.event(event)
        except (
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            msgspec.DecodeError,
        ) as exc:
            self.withdraw(str(exc))

    def event(self, event):
        kind = event["type"]
        if kind == "AllBlocksCleared":
            # An unscoped clear may only refer to the framework. Forget our evidence.
            self.parents.clear()
            return
        if event.get("ownership") != "kvcr" or event.get("locality") not in (
            None,
            "LOCAL",
        ):
            return
        if event.get("medium") not in ("CPU", "CPU_PINNED"):
            return
        if event.get("group_idx") != 0:
            raise ValueError("this policy requires one full-attention cache group")
        hashes = [router_hash(h) for h in event["block_hashes"]]
        if kind == "BlockRemoved":
            for h in hashes:
                self.parents.pop(h, None)
                self.submitted.discard(h)
                if h in self.pending:
                    self.counters["observed_removals_after_send"] += 1
                    self.pending.remove(h)
            return
        if kind != "BlockStored":
            raise ValueError(f"unsupported managed residency event {kind!r}")
        if event.get("kv_cache_spec_kind") != "full_attention":
            raise ValueError("unsupported managed cache group")
        if (
            event["block_size"] != self.worker.block_size
            or len(event["token_ids"]) != len(hashes) * self.worker.block_size
        ):
            # vLLM emits placeholders when the originating prefix metadata is missing.
            self.counters["incomplete_stores"] += 1
            return
        parent = event["parent_block_hash"]
        parent = router_hash(parent) if parent is not None else None
        for h in hashes:
            if h == parent or self.parents.get(h, parent) != parent:
                raise ValueError("ambiguous managed block ancestry")
            self.parents[h] = parent
            parent = h
        if len(self.parents) > self.worker.capacity_blocks:
            raise ValueError("indexed blocks exceed configured managed slot capacity")
        self.counters["peak_managed_blocks"] = max(
            self.counters["peak_managed_blocks"], len(self.parents)
        )

    def reachable(self):
        """Hashes with an unbroken locally managed path from the root."""
        reached = set()
        visited = set()
        for h in self.parents:
            chain = []
            while h in self.parents and h not in visited and h not in self.submitted:
                visited.add(h)
                chain.append(h)
                h = self.parents[h]
            if h is None or h in reached:
                reached.update(chain)
        return reached


def duplicate_tail(src: Inventory, dst: Inventory, target_prefix: set[int], limit: int):
    children = Counter(src.parents.values())
    best = []
    for leaf in src.parents:
        if children[leaf] or leaf not in target_prefix:
            continue
        tail = []
        h = leaf
        while (
            len(tail) < limit
            and h in target_prefix
            and h in src.parents
            and h not in src.submitted
        ):
            parent = src.parents[h]
            if parent is None or children[h] > 1 or dst.parents[h] != parent:
                break
            tail.append(h)
            h = parent
        if len(tail) > len(best):
            best = tail
            if len(best) == limit:
                break
    return list(reversed(best))


def sample(pools, send, pressure: float, max_blocks: int, max_outstanding: int):
    reachable = {p.worker: p.reachable() for p in pools if not p.fault}
    outstanding = sum(bool(p.pending) for p in pools)
    for src in pools:
        if src.fault:
            continue
        full = len(src.parents) >= math.ceil(src.worker.capacity_blocks * pressure)
        if full:
            src.counters["samples_under_pressure"] += 1
        candidates = []
        duplicates = set()
        for dst in pools:
            if (
                src is dst
                or dst.fault
                or (src.worker.layout, src.worker.block_size)
                != (dst.worker.layout, dst.worker.block_size)
            ):
                continue
            target_prefix = reachable[dst.worker]
            duplicates.update(src.parents.keys() & target_prefix)
            if not full or src.pending or outstanding >= max_outstanding:
                continue
            tail = duplicate_tail(src, dst, target_prefix, max_blocks)
            if tail:
                candidates.append((len(tail), dst.worker.owner, dst, tail))
        src.counters["peak_duplicate_blocks"] = max(
            src.counters["peak_duplicate_blocks"], len(duplicates)
        )
        if not candidates:
            continue
        _, _, dst, hashes = max(candidates)
        src.counters["samples_with_move_candidate"] += 1
        if send is None:
            continue
        message_id = uuid.uuid4().hex
        if send(src.worker, encode_move(dst.worker.control, hashes, message_id)):
            src.counters["hints_sent"] += 1
            src.counters["blocks_sent"] += len(hashes)
            src.pending.update(hashes)
            src.submitted.update(hashes)
            # A later source in this tick must not choose a destination whose
            # prefix includes one of the copies we just asked to remove.
            reachable[src.worker] = src.reachable()
            outstanding += 1
            log.info(
                "move %s source=%s destination=%s hashes=%s",
                message_id,
                src.worker.owner,
                dst.worker.owner,
                hashes,
            )
        else:
            src.counters["socket_would_block"] += 1


def run(args, workers):
    pools = [Inventory(w) for w in workers]
    ctx = zmq.Context()
    poller = zmq.Poller()
    subscriptions = {}
    monitors = {}
    controls = {}
    sockets = []

    def send(worker, frame):
        try:
            controls[worker].send(frame, flags=zmq.DONTWAIT)
            return True
        except zmq.Again:
            return False

    try:
        for p in pools:
            subscriber = ctx.socket(zmq.SUB)
            sockets.append(subscriber)
            monitor = subscriber.get_monitor_socket(events=zmq.EVENT_DISCONNECTED)
            sockets.append(monitor)
            monitors[monitor] = p
            subscriptions[subscriber] = p
            poller.register(subscriber, zmq.POLLIN)
            poller.register(monitor, zmq.POLLIN)
            subscriber.subscribe(p.worker.topic.encode())
            subscriber.connect(p.worker.events)
            if args.apply:
                push = ctx.socket(zmq.PUSH)
                sockets.append(push)
                push.setsockopt(zmq.SNDHWM, 1)
                push.setsockopt(zmq.IMMEDIATE, 1)
                push.connect(p.worker.control)
                controls[p.worker] = push
        next_sample = time.monotonic()
        while True:
            ready = dict(
                poller.poll(max(0, math.ceil(1000 * (next_sample - time.monotonic()))))
            )
            for socket in ready:
                if socket in monitors:
                    recv_monitor_message(socket)
                    monitors[socket].withdraw(
                        "publisher disconnected; restart observer after worker recovery"
                    )
                else:
                    subscriptions[socket].receive(socket.recv_multipart())
            # Drain pending inventory ahead of a decision; sustained backlog
            # may delay a tick. Both this work and control I/O are off-path.
            if time.monotonic() >= next_sample and not poller.poll(0):
                sample(
                    pools,
                    send if args.apply else None,
                    args.pressure,
                    args.max_blocks,
                    args.max_outstanding,
                )
                if args.metrics_file:
                    result = {
                        p.worker.owner: {
                            "managed_blocks": len(p.parents),
                            "capacity_blocks": p.worker.capacity_blocks,
                            "pending_blocks": len(p.pending),
                            "last_cursor": p.cursor,
                            "fault": p.fault,
                            **p.counters,
                        }
                        for p in pools
                    }
                    tmp = args.metrics_file.with_suffix(".tmp")
                    tmp.write_text(json.dumps(result, indent=2) + "\n")
                    tmp.replace(args.metrics_file)
                next_sample = time.monotonic() + args.interval
    finally:
        for socket in sockets:
            socket.close(linger=0)
        ctx.term()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=Path, required=True)
    parser.add_argument(
        "--apply", action="store_true", help="send moves (default is observe only)"
    )
    parser.add_argument("--pressure", type=float, default=0.85)
    parser.add_argument("--interval", type=float, default=1)
    parser.add_argument("--max-blocks", type=int, default=16)
    parser.add_argument("--max-outstanding", type=int, default=4)
    parser.add_argument("--metrics-file", type=Path)
    args = parser.parse_args()
    workers = [Worker(**w) for w in json.loads(args.workers.read_text())]
    if len(workers) < 2 or any(
        len({getattr(w, attr) for w in workers}) != len(workers)
        for attr in ("owner", "events", "control")
    ):
        parser.error(
            "supply at least two distinct owners with separate event and control endpoints"
        )
    if (
        not 0 < args.pressure <= 1
        or not 0 < args.interval <= 60
        or min(args.max_blocks, args.max_outstanding) <= 0
    ):
        parser.error("invalid threshold, interval or bounds")
    logging.basicConfig(level=logging.INFO)
    run(args, workers)


if __name__ == "__main__":
    main()
