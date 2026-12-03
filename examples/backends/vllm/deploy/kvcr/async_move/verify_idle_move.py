# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify an idle duplicate move using two isolated, native KVCR workers on loopback."""

import argparse
import ctypes
import hashlib
import json
import logging
import multiprocessing
import os
import socket
import subprocess
import sys
import tempfile
import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path
from threading import Event

import msgspec
import zmq
from dynamo.kv_state_agent.duplicate_move import encode_move
from kvcr import (
    KVCR,
    STATE_METRIC,
    TRANSFER_BYTES_METRIC,
    KVCRBindings,
    ZmqPeerControlChannel,
)
from kvcr.config import KVCRBackendConfigs, KVCRConfig, LocalDramOptions
from kvcr.hints.hint_types import KvHintsEnvelope
from kvcr.types import BlockKey, CacheTier, MemoryRef, RegionDescriptor

SIZE = 4096
PREFIX = (0, 1, 2)
TAIL = (1, 2)
NEW = (3, 4)
# vLLM OffloadKey is the digest followed by the big-endian cache group index.
DIGESTS = [hashlib.sha256(bytes([i])).digest() for i in range(5)]
KEYS = [BlockKey(digest + bytes(4)) for digest in DIGESTS]


class NativeKeyAdapter:
    def encode_to_router(self, key):
        return int.from_bytes(key[-12:-4], "big")


def key_adapter():
    if os.environ.get("PROOF_VLLM_ADAPTER") == "1":
        from vllm.v1.kv_offload.tiering.kvcr.manager import _VllmKeyAdapter

        return _VllmKeyAdapter()
    return NativeKeyAdapter()


def envelope(action, indices, **payload):
    return {
        "protocol_version": "0.1",
        "message_id": action,
        "actions": [
            {
                "action_id": action,
                "action_type": action,
                "action_version": "1.0",
                "payload": {
                    "block_hashes": [
                        key_adapter().encode_to_router(KEYS[i]) for i in indices
                    ],
                    **payload,
                },
            }
        ],
    }


class TransferStats:
    def __init__(self):
        self.bytes = Counter()
        self.gauges = {}

    def increase_counter(self, name, value, labelvalues=()):
        if name == TRANSFER_BYTES_METRIC:
            self.bytes[labelvalues[0]] += value

    def set_gauge(self, name, value, labelvalues=()):
        if name == STATE_METRIC:
            self.gauges[labelvalues[0]] = value

    def observe_histogram(self, *args):
        pass


def pattern(i):
    return DIGESTS[i] * (SIZE // len(DIGESTS[i]))


def worker(pipe, capacity):
    listener = socket.create_server(("127.0.0.1", 0))
    host, port = listener.getsockname()
    channel = ZmqPeerControlChannel(host, port, host)
    channel.adopt_listener(listener.detach())
    name = f"move-proof-{os.getpid()}"
    pool = ctypes.create_string_buffer(capacity * SIZE)
    framework = ctypes.create_string_buffer(len(KEYS) * SIZE)
    removal = Event()
    removed = set()
    stored = []

    def on_inventory(event):
        if event.tier == CacheTier.LOCAL_G2 and not event.removed:
            stored.extend(KEYS.index(k) for k in event.keys)
        if event.removed and event.tier == CacheTier.LOCAL_G2:
            removed.update(event.keys)
            if all(KEYS[i] in removed for i in TAIL):
                removal.set()

    kv = KVCR(
        KVCRConfig(
            name,
            [("", SIZE)],
            enable_telemetry=True,
            nixl_listen_port=0,
            operation_timeout_ms=5000,
            abandon_timeout_ms=10000,
        ),
        KVCRBindings(
            framework_control=channel,
            inventory_sink=on_inventory,
            stats_factory=TransferStats,
            key_adapter=key_adapter(),
        ),
        KVCRBackendConfigs(
            framework_regions=[
                RegionDescriptor(
                    addr=ctypes.addressof(framework), size=SIZE, count=len(KEYS)
                )
            ],
            local_dram=LocalDramOptions(
                [("", ctypes.addressof(pool), ctypes.sizeof(pool))]
            ),
        ),
    )
    try:
        pipe.send(channel.endpoint)
        while True:
            op, indices, endpoint = pipe.recv()
            if op == "stop":
                return
            if op == "wait_removed":
                # Neither framework calls ANY KVCR API during the move.
                pipe.send(removal.wait(endpoint))
                continue
            if op == "stores":
                pipe.send(list(stored))
                continue
            if op == "query":
                pipe.send(
                    [
                        (status.value, tier.value if tier else None)
                        for status, tier in kv.query([KEYS[i] for i in indices])
                    ]
                )
                continue
            if op == "stats":
                # Flush telemetry emitted on progress before taking its interval snapshot.
                list(kv.poll_completed())
                stats = kv.get_stats()
                pipe.send((dict(stats.bytes), stats.gauges))
                continue
            if op == "poll":
                list(kv.poll_completed())
                pipe.send(True)
                continue
            refs = {
                KEYS[i]: [MemoryRef(end_point_name=name, element_index=i)]
                for i in indices
            }
            if op == "seed":
                for i in indices:
                    ctypes.memmove(
                        ctypes.addressof(framework) + i * SIZE, pattern(i), SIZE
                    )
                handle = kv.deposit(refs, expected_layout=[""])
            elif op == "deliver":
                ctypes.memset(ctypes.addressof(framework), 0, ctypes.sizeof(framework))
                request_id = None
                if endpoint:
                    request_id = "reactive-read"
                    hint = envelope(
                        "kv.fetch", indices, source_control_endpoint=endpoint
                    )
                    kv.submit_hint(
                        msgspec.convert(hint, KvHintsEnvelope), request_id=request_id
                    )
                handle = kv.deliver(refs, request_id=request_id)
            else:
                raise ValueError(op)
            start = time.monotonic()
            while handle not in (done := dict(kv.poll_completed())):
                if time.monotonic() - start > 10:
                    raise TimeoutError(op)
                time.sleep(0.001)
            results = done[handle]
            assert set(results) == set(refs) and all(
                r.success for r in results.values()
            ), results
            if op == "deliver":
                for i in indices:
                    assert framework.raw[i * SIZE : (i + 1) * SIZE] == pattern(i)
                if request_id:
                    kv.discard_hint(request_id)
            pipe.send(True)
    finally:
        kv.close()
        pipe.close()


@contextmanager
def start_worker(capacity):
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=worker, args=(child, capacity))
    process.start()
    child.close()
    try:
        assert parent.poll(60), "KVCR startup timed out"
        yield parent, parent.recv()
    finally:
        if process.is_alive():
            try:
                parent.send(("stop", (), None))
            except BrokenPipeError:
                pass
        process.join(10)
        if process.is_alive():
            process.kill()
            process.join()
        parent.close()
        if process.exitcode:
            raise RuntimeError(f"worker exited with {process.exitcode}")


def rpc(pipe, op, indices=(), endpoint=None):
    pipe.send((op, indices, endpoint))
    assert pipe.poll(20), f"worker timed out during {op}"
    return pipe.recv()


def run(parent_check, patched_metrics):
    with ExitStack() as stack:
        a, source = stack.enter_context(start_worker(3))
        b, destination = stack.enter_context(start_worker(6))
        workers = []
        publishers = []
        adapter = key_adapter()
        for name, client, ctrl, slots in (
            ("A", a, source, 3),
            ("B", b, destination, 6),
        ):
            rpc(client, "seed", PREFIX)
            assert rpc(client, "query", PREFIX) == [("HIT", "DRAM")] * len(PREFIX)
            _, gauges = rpc(client, "stats")
            assert gauges["local_g2_free_slots"] == slots - len(PREFIX)
            # Supply vLLM-format block metadata for the native worker's actual
            # inventory callbacks. The synthetic prefix has one token per key.
            publisher = stack.enter_context(zmq.Context.instance().socket(zmq.XPUB))
            port = publisher.bind_to_random_port("tcp://127.0.0.1")
            workers.append(
                {
                    "owner": name,
                    "events": f"tcp://127.0.0.1:{port}",
                    "topic": "kv-events",
                    "control": ctrl,
                    "layout": "test",
                    "block_size": 1,
                    "capacity_blocks": slots,
                }
            )
            recorded = rpc(client, "stores")
            assert sorted(recorded) == list(PREFIX)
            events = [
                {
                    "type": "BlockStored",
                    "medium": "CPU",
                    "ownership": "kvcr",
                    "locality": "LOCAL",
                    "group_idx": 0,
                    "kv_cache_spec_kind": "full_attention",
                    "block_size": 1,
                    "token_ids": [i],
                    "block_hashes": [adapter.encode_to_router(KEYS[i])],
                    "parent_block_hash": adapter.encode_to_router(KEYS[i - 1])
                    if i
                    else None,
                }
                for i in recorded
            ]
            publishers.append((publisher, events))
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        manifest = root / "workers.json"
        report = root / "observer.json"
        manifest.write_text(json.dumps(workers))
        observer = stack.enter_context(
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "dynamo.kv_state_agent.duplicate_move",
                    "--workers",
                    str(manifest),
                    "--metrics-file",
                    str(report),
                    "--apply",
                    "--interval",
                    "0.05",
                    "--max-blocks",
                    "2",
                ]
            )
        )
        stack.callback(observer.terminate)
        for publisher, events in publishers:
            assert publisher.poll(5000) and publisher.recv() == b"\x01kv-events"
            publisher.send_multipart(
                [
                    b"kv-events",
                    bytes(8),
                    msgspec.msgpack.encode([time.time(), events, 0]),
                ]
            )
        deadline = time.monotonic() + 5
        while not report.exists() or json.loads(report.read_text())["A"].get(
            "blocks_sent"
        ) != len(TAIL):
            assert observer.poll() is None and time.monotonic() < deadline, (
                "observer never issued the move"
            )
            time.sleep(0.01)

        sender = stack.enter_context(zmq.Context.instance().socket(zmq.PUSH))
        sender.setsockopt(zmq.LINGER, 0)
        sender.setsockopt(zmq.IMMEDIATE, 1)
        sender.setsockopt(zmq.SNDTIMEO, 2000)
        sender.connect(source)

        def send(indices, target):
            sender.send(
                encode_move(
                    target,
                    [adapter.encode_to_router(KEYS[i]) for i in indices],
                    "probe",
                )
            )

        released = rpc(a, "wait_removed", endpoint=1 if parent_check else 10)
        if parent_check:
            assert not released and rpc(a, "query", PREFIX) == [("HIT", "DRAM")] * len(
                PREFIX
            )
            return {"parent_idle_removals": 0, "observation_seconds": 1}

        assert released, "no trailing-block removal events while the framework was idle"
        assert rpc(a, "query", PREFIX) == [
            ("HIT", "DRAM"),
            ("MISS", None),
            ("MISS", None),
        ]
        assert rpc(b, "query", PREFIX) == [("HIT", "DRAM")] * len(PREFIX)
        source_bytes, source_gauges = rpc(a, "stats")
        target_bytes, target_gauges = rpc(b, "stats")
        free = source_gauges["local_g2_free_slots"]
        target_free = target_gauges["local_g2_free_slots"]
        assert (free, target_free) == (len(TAIL), 3)
        payload = sum(m.get("source_write", 0) for m in [source_bytes, target_bytes])
        assert payload == 0
        rpc(b, "deliver", TAIL)

        # Hold a bound, non-listening address so that no peer can receive this move.
        unused = stack.enter_context(socket.socket())
        unused.bind(("127.0.0.1", 0))
        send([0], f"tcp://127.0.0.1:{unused.getsockname()[1]}")
        # Briefly accept a raw TCP retry to verify A actually forwarded the hint.
        # The port never speaks ZMQ or acknowledges any KVCR operation.
        time.sleep(0.2)
        unused.listen(1)
        unused.settimeout(5)
        attempted, _ = unused.accept()
        attempted.close()
        unused.close()
        rpc(a, "deliver", [0])
        rpc(a, "seed", NEW)
        assert rpc(a, "query", [0, *NEW]) == [("HIT", "DRAM")] * 3
        rpc(a, "deliver", NEW)
        _, reuse = rpc(a, "stats")
        if patched_metrics:
            assert source_gauges["poc_duplicate_bytes_reclaimed"] == len(TAIL) * SIZE
            assert reuse["poc_reused_slot_hits"] == len(NEW)
            assert source_gauges["poc_move_submitted"] == 0

        # Exercise ordinary request-scoped fetch after the unreachable move.
        # Poll the source as a normal framework would during reactive delivery.
        a.send(("deliver", TAIL, destination))
        deadline = time.monotonic() + 15
        while not a.poll(0.01):
            assert time.monotonic() < deadline, "reactive delivery timed out"
            rpc(b, "poll")
        assert a.recv()
        rpc(b, "poll")
        calibration, _ = rpc(b, "stats")
        assert calibration.get("source_write") == len(TAIL) * SIZE, calibration
        metric_result = {}
        if patched_metrics:
            # Force stale destination evidence: a move miss must count real bytes.
            send([NEW[-1]], destination)
            deadline = time.monotonic() + 10
            while rpc(a, "query", [NEW[-1]]) != [("MISS", None)]:
                assert time.monotonic() < deadline, (
                    "independent move miss did not finish"
                )
                time.sleep(0.01)
            rpc(b, "deliver", [NEW[-1]])
            positive, final = rpc(a, "stats")
            assert (
                final["poc_move_submitted"] == SIZE and positive["source_write"] == SIZE
            ), positive
            assert final["poc_duplicate_bytes_reclaimed"] == len(TAIL) * SIZE
            metric_result = {
                "poc_duplicate_bytes_reclaimed": final["poc_duplicate_bytes_reclaimed"],
                "poc_reused_slot_hits": reuse["poc_reused_slot_hits"],
                "positive_control_poc_move_submitted_bytes": final[
                    "poc_move_submitted"
                ],
            }
        return {
            **metric_result,
            "source_free_slots_before": 0,
            "source_free_slots_after": free,
            "destination_free_slots_after": target_free,
            "duplicate_bytes_reclaimed": free * SIZE,
            "move_payload_bytes": payload,
            "destination_delivered_bytes_verified": len(TAIL) * SIZE,
            "later_source_local_hit_bytes_verified": len(NEW) * SIZE,
            "local_delivery_after_unreachable_move": True,
            "reactive_fetch_payload_bytes_verified": calibration["source_write"],
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parent-check",
        action="store_true",
        help="On 72e2356081, expect no idle socket move in a 1s window.",
    )
    logging.basicConfig(level=logging.WARNING)
    parser.add_argument(
        "--patched-metrics",
        action="store_true",
        help="Verify deployment image metrics and a positive-payload move.",
    )
    parser.add_argument(
        "--vllm-adapter",
        action="store_true",
        help="Use the installed server's actual vLLM key adapter on both workers.",
    )
    args = parser.parse_args()
    if args.vllm_adapter:
        os.environ["PROOF_VLLM_ADAPTER"] = "1"
        os.environ["VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES"] = "1"
    print(json.dumps(run(args.parent_check, args.patched_metrics), indent=2))
