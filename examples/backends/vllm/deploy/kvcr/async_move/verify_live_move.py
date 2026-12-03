# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise an idle move on an otherwise idle, disposable pair started by serve.sh."""

import argparse
import asyncio
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import msgspec
import zmq

from dynamo.kv_state_agent.duplicate_move import Inventory, Worker, sample
from dynamo.runtime import DistributedRuntime
from measure import scrape
from verify_unreachable import infer


async def worker_ids(target, clear=None):
    runtime = DistributedRuntime(
        asyncio.get_running_loop(), "file", "tcp", event_plane="zmq"
    )
    try:
        if clear:
            target = target.rsplit(".", 1)[0] + ".clear_kv_blocks"
        client = await runtime.endpoint(target).client()
        await asyncio.wait_for(client.wait_for_instances(), 15)
        if clear:
            for worker in clear:
                stream = await client.direct({}, worker, annotated=False)
                responses = [item async for item in stream]
                assert any(item.get("status") == "success" for item in responses), (
                    responses
                )
        return sorted(client.instance_ids())
    finally:
        runtime.shutdown()


def run(args):
    print(f"Live move proof seed={args.seed}", file=sys.stderr, flush=True)
    os.environ.setdefault("DYN_FILE_KV", str(args.workers.parent / "discovery"))
    workers = [Worker(**row) for row in json.loads(args.workers.read_text())]
    ids = asyncio.run(worker_ids(args.generate))
    if (
        len(ids) != 2
        or len(workers) != 2
        or any(w.capacity_blocks != 32 for w in workers)
    ):
        raise ValueError("use the documented two-worker, 32-slot disposable deployment")
    size = workers[0].block_size
    if size != workers[1].block_size:
        raise ValueError("expected identical TP1 cache geometry")
    rng = random.Random(args.seed)

    def prompt(n):
        return [rng.randrange(1000, 3000) for _ in range(n * size + 1)]

    def generate(tokens, worker):
        return infer(args.endpoint, args.model, tokens, worker)[1]

    pools = [Inventory(w) for w in workers]
    urls = {
        w.owner: f"http://127.0.0.1:{args.system_base + 2 + i}/metrics"
        for i, w in enumerate(workers)
    }
    with ExitStack() as stack:
        context = zmq.Context.instance()
        poller = zmq.Poller()
        inputs = {}
        for pool in pools:
            sub = stack.enter_context(context.socket(zmq.SUB))
            sub.subscribe(pool.worker.topic.encode())
            sub.connect(pool.worker.events)
            inputs[sub] = pool
            poller.register(sub, zmq.POLLIN)

        def receive():
            events = []
            for sub, _ in poller.poll(200):
                frames = sub.recv_multipart()
                pool = inputs[sub]
                pool.receive(frames)
                assert not pool.fault, pool.fault
                events.extend((pool, e) for e in msgspec.msgpack.decode(frames[2])[1])
            return events

        # Identify which registered instance serves each cache owner. These probes
        # also fill the extra slots so that the source's new blocks use freed slots.
        by_owner = {}
        time.sleep(0.5)
        for ident in ids:
            probe = prompt(3)
            generate(probe, ident)
            deadline = time.monotonic() + 20
            while ident not in by_owner.values():
                assert time.monotonic() < deadline, "missing worker-identity store"
                for pool, event in receive():
                    if (
                        event.get("ownership") == "kvcr"
                        and event.get("token_ids", [])[:size] == probe[:size]
                    ):
                        by_owner[pool.worker.owner] = ident
        assert len(by_owner) == 2
        prefix = prompt(30)
        with ThreadPoolExecutor(2) as executor:
            seeded = list(executor.map(lambda ident: generate(prefix, ident), ids))
        assert seeded[0] == seeded[1], (
            f"Initial generation differs across workers, seed={args.seed}, "
            f"worker {ids[0]}={seeded[0]!r}, worker {ids[1]}={seeded[1]!r}"
        )

        a, b = pools
        deadline = time.monotonic() + 20
        while len(a.reachable() & b.reachable()) < 30:
            assert time.monotonic() < deadline, (
                "both owners must hold the complete common prefix"
            )
            receive()

        before = {name: scrape(url) for name, url in urls.items()}
        source_id, target_id = by_owner[a.worker.owner], by_owner[b.worker.owner]
        push = stack.enter_context(context.socket(zmq.PUSH))
        push.linger = 0
        push.immediate = 1
        push.sndtimeo = 2000
        push.connect(a.worker.control)
        moved = []

        def send(source, frame):
            action = msgspec.msgpack.decode(frame)["actions"][0]
            assert (
                source == a.worker
                and action["payload"]["destination_control_endpoint"]
                == b.worker.control
            )
            moved.extend(action["payload"]["block_hashes"])
            push.send(frame)
            return True

        sample(pools, send, pressure=0.85, max_blocks=2, max_outstanding=1)
        assert len(moved) == 2
        deadline = time.monotonic() + 30
        while any(h in a.parents for h in moved):
            assert time.monotonic() < deadline, "no source removal for moved tail"
            receive()
        assert all(h in b.parents for h in moved)

        # Store new keys in the released slots. Reset only this deployment's
        # HBM + connector primary tiers to force the measured local G2 reads.
        new = prompt(2)
        new_output = generate(new, source_id)
        deadline = time.monotonic() + 20
        while True:
            assert time.monotonic() < deadline, "new source slot admissions missing"
            if any(
                pool is a
                and e.get("ownership") == "kvcr"
                and e.get("token_ids", [])[:size] == new[:size]
                for pool, e in receive()
            ):
                break
        asyncio.run(worker_ids(args.generate, clear=ids))
        # Run both reads so diagnostics include both workers even on a mismatch.
        new_restored = generate(new, source_id)
        prefix_restored = generate(prefix, target_id)
        deadline = time.monotonic() + 30
        while True:
            after = {name: scrape(url) for name, url in urls.items()}

            def change(owner, key):
                return (after[owner][key] or 0) - (before[owner][key] or 0)

            result = {
                "seed": args.seed,
                "duplicate_bytes_reclaimed": change(
                    a.worker.owner, "duplicate_bytes_reclaimed"
                ),
                "move_payload_bytes": sum(
                    change(w.owner, "move_payload_bytes_submitted") for w in workers
                ),
                "reused_slot_hits": change(a.worker.owner, "reused_slot_hits"),
                "destination_local_deliver_blocks": change(
                    b.worker.owner, "local_deliver_blocks"
                ),
            }
            if (
                result["reused_slot_hits"] >= 2
                and result["destination_local_deliver_blocks"] >= 30
            ):
                assert (
                    result["duplicate_bytes_reclaimed"] > 0
                    and result["move_payload_bytes"] == 0
                ), result
                mismatches = []
                for stage, expected, actual in (
                    ("A new blocks after clear", new_output, new_restored),
                    ("B original prefix after clear", seeded[0], prefix_restored),
                ):
                    if actual != expected:
                        mismatches.append(
                            f"{stage}: before={expected!r}, after={actual!r}"
                        )
                assert not mismatches, f"{'; '.join(mismatches)}, metrics={result}"
                return result
            assert time.monotonic() < deadline, result
            time.sleep(0.5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=42, help="synthetic prompt seed")
    parser.add_argument("--system-base", type=int, default=9010)
    parser.add_argument("--generate", default="dynamo.backend.generate")
    print(json.dumps(run(parser.parse_args()), indent=2))
