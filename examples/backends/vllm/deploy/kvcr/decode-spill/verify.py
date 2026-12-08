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
from worker_probe import probe_worker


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
    # Reserve a whole move batch for a contiguous, prefill-only prefix. Normal
    # P/D traffic fills the rest of the 80% high-water mark on both workers.
    threshold = slots - slots // 5
    blocks = min(8, threshold)
    shared_blocks = max(1, threshold - blocks)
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
        completion(args.url, model, [101] * (shared_blocks * size + 1))
        # vLLM can publish managed stores on the next scheduler step. Wait for
        # both observed inventories before adding source-only blocks to the pool.
        deadline = time.monotonic() + args.timeout
        while len(resident["prefill"] & resident["decode"]) < shared_blocks:
            if time.monotonic() >= deadline:
                raise RuntimeError("shared seed did not reach both managed pools")
            completion(args.url, model, [101, 202, 303])
            drain(200)
        worker, cold_output, cold_cached = asyncio.run(
            asyncio.wait_for(probe_worker("prefill", prompt), timeout=args.timeout)
        )
        if cold_cached != 0:
            raise RuntimeError(
                f"prefill seed was expected to be cold, got {cold_cached}"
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
            if verified == unique and set(moves) == unique:
                decode, warm_output, warm_cached = asyncio.run(
                    asyncio.wait_for(
                        probe_worker("backend", prompt), timeout=args.timeout
                    )
                )
                if (
                    decode != roles_used["decode_worker_id"]
                    or warm_cached != blocks * size
                    or cold_output != warm_output
                ):
                    raise RuntimeError(
                        f"decode readback: worker={decode}, reused={warm_cached}, "
                        f"output={warm_output}; expected {blocks * size} reused tokens "
                        f"and the cold prefill output {cold_output}"
                    )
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
                            "cold_prefill_output": cold_output,
                            "decode_output": warm_output,
                            "decode_cached_tokens": warm_cached,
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
