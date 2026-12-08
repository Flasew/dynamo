# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measure one arm on a fresh deployment. Use the same seed and geometry in every arm."""

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import re
import statistics
import time
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from urllib.request import Request, urlopen

import msgspec
import zmq
from worker_probe import probe_worker


def generation(url, model, tokens, *, decode_worker_id=None):
    data = {
        "model": model,
        "prompt": tokens,
        "temperature": 0,
        "max_tokens": 4,
        "stream": True,
        "stream_options": {"include_usage": True},
        "nvext": {"extra_fields": ["completion_token_ids", "worker_id"]},
    }
    if decode_worker_id is not None:
        data["nvext"]["decode_worker_id"] = decode_worker_id
    request = Request(
        url + "/v1/completions",
        json.dumps(data).encode(),
        {"Content-Type": "application/json"},
    )
    before = time.monotonic()
    first = None
    ids = []
    worker_ids = {}
    finished = False
    usage = None
    with urlopen(request, timeout=120) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            event = json.loads(payload)
            if "error" in event:
                raise RuntimeError(event["error"])
            nvext = event.get("nvext") or {}
            worker_ids.update(
                {
                    k: v
                    for k, v in (nvext.get("worker_id") or {}).items()
                    if v is not None
                }
            )
            chunk_ids = nvext.get("completion_token_ids") or []
            if first is None and (
                chunk_ids or any(c.get("text") for c in event.get("choices", []))
            ):
                first = time.monotonic()
            ids.extend(chunk_ids)
            finished |= any(c.get("finish_reason") for c in event.get("choices", []))
            usage = event.get("usage") or usage
    if (
        not finished
        or first is None
        or not usage
        or len(ids) != usage["completion_tokens"]
    ):
        raise RuntimeError(f"incomplete carrier response: ids={ids}, usage={usage}")
    if (
        decode_worker_id is not None
        and worker_ids.get("decode_worker_id") != decode_worker_id
    ):
        raise RuntimeError(f"requested D {decode_worker_id}, got {worker_ids}")
    return {
        "worker_ids": worker_ids,
        "token_ids": ids,
        "ttft_ms": (first - before) * 1000,
        "usage": usage,
    }


def counters(url):
    with urlopen(url + "/metrics", timeout=10) as response:
        raw = response.read().decode()
    result = {}
    names = {
        "prompt_tokens_by_source": "source",
        "prompt_tokens_cached_by_source": "source",
        "kvcr_transfer_bytes": "operation",
        "kvcr_transfer_blocks": "operation",
    }
    for metric, labels, value in re.findall(
        r"^vllm:(\w+)_total\{([^}]+)\} ([^\n]+)$", raw, re.M
    ):
        if metric not in names:
            continue
        label = dict(re.findall(r'(\w+)="([^"]*)"', labels))[names[metric]]
        # The single-worker endpoint can expose the same series twice.
        key = f"{metric}.{label}"
        result[key] = max(result.get(key, 0), int(float(value)))
    return result


class ObservedPools:
    def __init__(self, stack, cfg, block_tokens):
        self.subs = {}
        self.seq = {}
        self.resident = {role: set() for role in cfg}
        self.hashes = {}
        self.block_tokens = block_tokens
        for role in self.resident:
            sub = stack.enter_context(zmq.Context.instance().socket(zmq.SUB))
            sub.linger = 0
            sub.subscribe(cfg[role]["topic"].encode())
            sub.connect(cfg[role]["events"])
            self.subs[role] = sub

    def drain(self):
        for role, sub in self.subs.items():
            while sub.poll(0):
                _, seq, payload = sub.recv_multipart()
                seq = int.from_bytes(seq, "big")
                if role in self.seq and self.seq[role] + 1 != seq:
                    raise RuntimeError(f"{role} lost inventory events")
                self.seq[role] = seq
                for event in msgspec.msgpack.decode(payload)[1]:
                    if event["type"] == "AllBlocksCleared":
                        raise RuntimeError("unexpected cache reset during workload")
                    if (
                        event.get("ownership") != "kvcr"
                        or event.get("medium") not in ("CPU", "CPU_PINNED")
                        or event.get("locality") not in (None, "local")
                        or event.get("group_idx") != 0
                    ):
                        continue
                    hashes = [n % (1 << 64) for n in event["block_hashes"]]
                    if event["type"] == "BlockRemoved":
                        self.resident[role].difference_update(hashes)
                    elif event["type"] == "BlockStored":
                        self.resident[role].update(hashes)
                        size = event.get("block_size") or 0
                        tokens = event.get("token_ids") or []
                        if (
                            role == "prefill"
                            and size
                            and len(tokens) == len(hashes) * size
                        ):
                            for i, h in enumerate(hashes):
                                block = tuple(tokens[i * size : (i + 1) * size])
                                if block in self.block_tokens:
                                    self.hashes[block] = h


def session_inputs(model, seed, sessions, length, corpus):
    rng = random.Random(seed)
    seed_suffix, resume_suffix = [202], [303, 404, 505]
    corpus_hash = None
    if corpus:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model)
        content = corpus.read_bytes()
        corpus_hash = hashlib.sha256(content).hexdigest()
        tokens = tokenizer.encode(content.decode(), add_special_tokens=False)
        if len(tokens) < sessions * length:
            raise ValueError(
                "corpus must have at least sessions × blocks × block_size tokens"
            )
        histories = [
            tokens[i : i + length] for i in range(0, sessions * length, length)
        ]
        seed_suffix = tokenizer.encode(
            "\nSummarize this excerpt.", add_special_tokens=False
        )
        resume_suffix = tokenizer.encode(
            "\nWhich detail in this excerpt is most important?",
            add_special_tokens=False,
        )
    else:
        histories = [
            [rng.randrange(1000, 5000) for _ in range(length)] for _ in range(sessions)
        ]
    return histories, seed_suffix, resume_suffix, corpus_hash


def main(args):
    os.environ["DYN_SYSTEM_PORT"] = "0"
    os.environ["DYN_FILE_KV"] = str((args.run_dir / "discovery").resolve())
    cfg = json.loads((args.run_dir / "policy.json").read_text())["request_classifier"][
        "parameters"
    ]
    with urlopen(args.url + "/v1/models", timeout=10) as response:
        model = json.load(response)["data"][0]["id"]
    generate = partial(
        generation, args.url, model, decode_worker_id=args.decode_worker_id
    )
    size = cfg["block_size"]
    histories, seed_suffix, resume_suffix, corpus_hash = session_inputs(
        model, args.seed, args.sessions, args.blocks * size, args.corpus
    )
    blocks = [
        [tuple(history[i : i + size]) for i in range(0, len(history), size)]
        for history in histories
    ]
    metrics = {"prefill": args.prefill_metrics, "decode": args.decode_metrics}
    event_sources = {role: cfg[role] for role in metrics}
    if args.other_decode_endpoints:
        topic, events, metrics["serving_decode"] = args.other_decode_endpoints
        event_sources["serving_decode"] = {"topic": topic, "events": events}
    with ExitStack() as stack:
        pools = ObservedPools(stack, event_sources, {b for row in blocks for b in row})
        time.sleep(0.5)
        generate([101] * (size + 1))
        seed_and_carrier_seconds = 0.0
        for index, history in enumerate(histories):
            start = time.monotonic()
            if args.seed_mode == "prefill-only":
                asyncio.run(
                    asyncio.wait_for(
                        probe_worker("prefill", history + seed_suffix), timeout=90
                    )
                )
            else:
                generate(history + seed_suffix)
            seed_and_carrier_seconds += time.monotonic() - start
            time.sleep(args.interval)
            start = time.monotonic()
            generate([101, 303, 500 + index])
            seed_and_carrier_seconds += time.monotonic() - start
            time.sleep(args.interval)
            pools.drain()
        time.sleep(args.settle)
        pools.drain()
        if len(pools.hashes) != args.blocks * args.sessions:
            raise RuntimeError(
                f"observed {len(pools.hashes)} seed block hashes, expected {args.sessions * args.blocks}"
            )
        residency = {
            role: [sum(pools.hashes.get(b) in values for b in row) for row in blocks]
            for role, values in pools.resident.items()
        }
        before = {role: counters(url) for role, url in metrics.items()}
        rows = []
        resume_start = time.monotonic()
        for history in histories:
            rows.append(generate(history + resume_suffix))
            pools.drain()
        resume_seconds = time.monotonic() - resume_start
        time.sleep(args.settle)
        after = {role: counters(url) for role, url in metrics.items()}
    delta = {
        role: {k: v - before[role].get(k, 0) for k, v in after[role].items()}
        for role in metrics
    }
    times = sorted(r["ttft_ms"] for r in rows)
    result = {
        "seed": args.seed,
        "seed_mode": args.seed_mode,
        "corpus": str(args.corpus) if args.corpus else None,
        "corpus_sha256": corpus_hash,
        "decode_worker_pin": args.decode_worker_id,
        "model": model,
        "sessions": args.sessions,
        "blocks_per_session": args.blocks,
        "block_size": size,
        "seed_residency_before_resumes": residency,
        "resume_metrics_delta": delta,
        "ttft_p50_ms": statistics.median(times),
        "ttft_p90_ms": times[math.ceil(0.9 * len(times)) - 1],
        "seed_and_carrier_seconds": seed_and_carrier_seconds,
        "resume_seconds": resume_seconds,
        "resumes": rows,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "resumes"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--prefill-metrics", default="http://127.0.0.1:9011")
    parser.add_argument("--decode-metrics", default="http://127.0.0.1:9012")
    parser.add_argument(
        "--seed-mode", choices=("prefill-only", "http"), default="prefill-only"
    )
    parser.add_argument(
        "--decode-worker-id",
        type=int,
        help="Pin every HTTP call and verify the serving decode worker ID",
    )
    parser.add_argument(
        "--other-decode-endpoints",
        nargs=3,
        metavar=("TOPIC", "EVENT_URL", "METRICS_URL"),
        help="Also measure inventory and counters at a separate traffic-serving decode worker",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        help="Read disjoint history excerpts from this text using the served model tokenizer",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sessions", type=int, default=16)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--settle", type=float, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.sessions, args.blocks) < 1 or min(args.interval, args.settle) < 0:
        parser.error(
            "sessions and blocks must be positive, and time intervals nonnegative"
        )
    main(args)
