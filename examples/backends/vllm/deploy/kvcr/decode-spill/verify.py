# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prove a source-only move on a fresh, idle serve.sh instance. Run in its network namespace."""

import argparse
import asyncio
import json
import os
import random
import re
import time
from contextlib import ExitStack
from pathlib import Path
from urllib.request import Request, urlopen

import msgspec
import zmq
from dynamo.common.backend.health_check import HEALTH_CHECK_KEY
from dynamo.runtime import DistributedRuntime


async def seed_prefill(tokens):
    # A local canary uses real prefill and offload, and skips the NIXL handoff.
    runtime = DistributedRuntime(
        asyncio.get_running_loop(), "file", "tcp", event_plane="zmq"
    )
    try:
        client = await runtime.endpoint("dynamo.prefill.generate").client()
        await client.wait_for_instances()
        (worker,) = client.instance_ids()
        request = {
            HEALTH_CHECK_KEY: True,
            "token_ids": tokens,
            "sampling_options": {"temperature": 0},
            "stop_conditions": {"max_tokens": 1},
        }
        stream = await client.direct(request, worker, annotated=False)
        if not any([reply.get("token_ids") async for reply in stream]):
            raise RuntimeError("prefill seed produced no token")
        return worker
    finally:
        runtime.shutdown()


def completion(url, model, tokens):
    # Short prompts cannot independently materialize any of the long seed's blocks.
    payload = {
        "model": model,
        "prompt": tokens,
        "max_tokens": 3,
        "temperature": 0,
        "nvext": {"extra_fields": ["worker_id"]},
    }
    request = Request(
        url + "/v1/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=60) as response:
        result = json.load(response)
    if (
        not result["choices"][0]["finish_reason"]
        or result["usage"]["completion_tokens"] < 1
    ):
        raise RuntimeError(f"incomplete carrier response: {result}")
    return result


def verify(args):
    os.environ["DYN_SYSTEM_PORT"] = "0"
    os.environ["DYN_FILE_KV"] = str((args.run_dir / "discovery").resolve())
    cfg = json.loads((args.run_dir / "policy.json").read_text())["request_classifier"][
        "parameters"
    ]
    with urlopen(args.url + "/v1/models", timeout=10) as response:
        model = json.load(response)["data"][0]["id"]
    size = cfg["block_size"]
    slots = cfg["prefill"]["capacity_blocks"]
    # Fill to the policy's 80% high-water mark, leaving room for control traffic.
    blocks = slots - slots // 5
    rng = random.Random(args.seed)
    prompt = [rng.randrange(1000, 3000) for _ in range(blocks * size + 1)]
    prompt_blocks = {tuple(prompt[i : i + size]) for i in range(0, blocks * size, size)}
    seed_hashes, removed = set(), set()
    resident = {"prefill": set(), "decode": set()}
    moves = []
    with ExitStack() as stack:
        poller = zmq.Poller()
        roles = {}
        for role in resident:
            sub = stack.enter_context(zmq.Context.instance().socket(zmq.SUB))
            sub.linger = 0
            sub.subscribe(cfg[role]["topic"].encode())
            sub.connect(cfg[role]["events"])
            roles[sub] = role
            poller.register(sub, zmq.POLLIN)
        log = stack.enter_context((args.run_dir / "frontend.log").open())
        log.seek(0, 2)
        last_seq = {}

        def drain(wait_ms):
            for sub, _ in poller.poll(wait_ms):
                role = roles[sub]
                while sub.poll(0):
                    topic, seq, payload = sub.recv_multipart()
                    if topic != cfg[role]["topic"].encode():
                        continue
                    seq = int.from_bytes(seq, "big")
                    if role in last_seq and seq != last_seq[role] + 1:
                        raise RuntimeError(f"{role} event gap at {seq}")
                    last_seq[role] = seq
                    for event in msgspec.msgpack.decode(payload)[1]:
                        if event.get("type") == "AllBlocksCleared":
                            raise RuntimeError(
                                "worker cache cleared during verification"
                            )
                        if event.get("ownership") != "kvcr" or event.get(
                            "medium"
                        ) not in ("CPU", "CPU_PINNED"):
                            continue
                        hashes = [h % (1 << 64) for h in event["block_hashes"]]
                        if event["type"] == "BlockStored":
                            resident[role].update(hashes)
                            if (
                                role == "prefill"
                                and tuple(event.get("token_ids", [])[:size])
                                in prompt_blocks
                            ):
                                seed_hashes.update(hashes)
                        elif event["type"] == "BlockRemoved":
                            resident[role].difference_update(hashes)
                            if role == "prefill":
                                removed.update(hashes)
            for raw in log:
                line = re.sub(r"\x1b\[[0-9;]*m", "", raw)
                if "piggybacking kv.move" in line and all(
                    cfg[r]["control"] in line for r in roles.values()
                ):
                    moves.extend(json.loads(re.search(r"hashes=(\[[^\]]+\])", line)[1]))

        time.sleep(0.5)  # Connect the two SUB sockets before seeding.
        # Initialize both event streams with one complete block under normal P/D serving.
        completion(args.url, model, [101] * (size + 1))
        worker = asyncio.run(
            asyncio.wait_for(seed_prefill(prompt), timeout=args.timeout)
        )
        deadline = time.monotonic() + args.timeout
        while (
            len(seed_hashes & resident["prefill"]) < blocks
            and time.monotonic() < deadline
        ):
            drain(200)
        unique = (seed_hashes & resident["prefill"]) - resident["decode"]
        if len(unique) < blocks:
            raise RuntimeError(
                f"expected {blocks} prefill-only seed blocks, observed {len(unique)}"
            )

        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            reply = completion(args.url, model, [101, 202, 303])
            roles_used = reply["nvext"]["worker_id"]
            if (
                roles_used["prefill_worker_id"] != worker
                or roles_used["decode_worker_id"] == worker
            ):
                raise RuntimeError(
                    f"expected a prefill/decode carrier, got {roles_used}"
                )
            until = time.monotonic() + 1
            while time.monotonic() < until:
                drain(100)
            verified = (unique & set(moves) & removed & resident["decode"]) - resident[
                "prefill"
            ]
            if verified:
                print(
                    json.dumps(
                        {
                            "model": model,
                            "seed": args.seed,
                            "workers": roles_used,
                            "seed_blocks": len(unique),
                            "policy_hashes": moves,
                            "moved_hashes": sorted(verified),
                            "carrier_usage": reply["usage"],
                        }
                    )
                )
                return
        raise RuntimeError(
            f"no confirmed spill: proposed={moves}, source_removals={len(removed)}, "
            f"decode_resident={len(resident['decode'])}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=40)
    verify(parser.parse_args())
