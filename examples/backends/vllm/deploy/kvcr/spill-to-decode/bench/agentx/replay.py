# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Replay a fixed Weka request manifest through streaming Dynamo completions."""

import argparse
import asyncio
import hashlib
import json
import math
import struct
import sys
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from graphlib import TopologicalSorter
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


@lru_cache(maxsize=65536)
def token_block(seed, trace, namespace, key, size):
    material = json.dumps([seed, trace, namespace, key], separators=(",", ":")).encode()
    raw = hashlib.shake_256(material).digest(2 * size)
    # Ordinary vocab IDs shared by the Qwen3 and Llama checkpoints on this host.
    return tuple(1000 + x % 30000 for (x,) in struct.iter_unpack("<H", raw))


def prepare(req, args):
    size, n, out = req["block_size"], req["in"], req["out"]
    if size <= 0 or n <= 0 or out <= 0 or not 0 <= req["arrival_s"] < math.inf:
        raise ValueError(f"unsupported lengths or arrival for {req['request_id']}")
    if len(req["hash_ids"]) > n // size:
        raise ValueError(
            f"more complete hashes than input blocks for {req['request_id']}"
        )
    tokens = []
    for key in req["hash_ids"]:
        tokens.extend(token_block(args.seed, req["trace_id"], "block", key, size))
    known = len(tokens)
    # The trace provides no identity for an unreported suffix or partial block.
    # A request-private suffix avoids inventing shareable history.
    if known < n:
        tokens.extend(
            token_block(
                args.seed, req["trace_id"], "tail", req["request_id"], n - known
            )
        )
    digest = hashlib.sha256(struct.pack(f"<{n}H", *tokens)).hexdigest()
    payload = {
        "model": args.model,
        "prompt": tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0,
        "ignore_eos": True,
        "min_tokens": out,
        "max_tokens": out,
        "nvext": {
            "extra_fields": ["completion_token_ids", "worker_id"],
        },
    }
    if args.decode_worker_id is not None:
        payload["nvext"]["decode_worker_id"] = args.decode_worker_id
    return json.dumps(payload, separators=(",", ":")).encode(), digest, known


def stream(url, timeout, body, req, row, origin):
    client_id = str(uuid.uuid4())
    request = Request(
        url.rstrip("/") + "/v1/completions",
        body,
        {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "x-dynamo-session-id": req["stream_id"],
            "x-request-id": client_id,
        },
    )
    row["client_request_id"] = client_id
    row["sent_s"] = time.monotonic() - origin
    usage, done = {}, False
    try:
        with urlopen(request, timeout=timeout) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if "error" in event:
                    raise ValueError(str(event["error"]))
                if event.get("id"):
                    if row["request_id"] not in (None, event["id"]):
                        raise ValueError("SSE request ID changed")
                    row["request_id"] = event["id"]
                ext = event.get("nvext") or {}
                for role, worker in (ext.get("worker_id") or {}).items():
                    if worker is not None:
                        if row["worker_ids"].get(role, worker) != worker:
                            raise ValueError("serving worker ID changed")
                        row["worker_ids"][role] = worker
                ids = ext.get("completion_token_ids") or []
                choices = event.get("choices") or []
                if row["first_token_s"] is None and (
                    ids or any(c.get("text") for c in choices)
                ):
                    row["first_token_s"] = time.monotonic() - origin
                row["output_token_ids"].extend(ids)
                for choice in choices:
                    if choice.get("finish_reason"):
                        row["finish_reason"] = choice["finish_reason"]
                usage = event.get("usage") or usage
        row["prompt_tokens"] = usage.get("prompt_tokens")
        row["completion_tokens"] = usage.get("completion_tokens")
        row["cached_tokens"] = (usage.get("prompt_tokens_details") or {}).get(
            "cached_tokens"
        )
        if not (
            done
            and row["finish_reason"]
            and row["first_token_s"] is not None
            and row["request_id"]
        ):
            raise ValueError("incomplete SSE response")
        if (
            row["prompt_tokens"],
            row["completion_tokens"],
            len(row["output_token_ids"]),
        ) != (req["in"], req["out"], req["out"]):
            raise ValueError(
                f"unexpected engine token counts {usage}; "
                f"received {len(row['output_token_ids'])} IDs"
            )
        workers = row["worker_ids"]
        prefill, decode = (
            workers.get("prefill_worker_id"),
            workers.get("decode_worker_id"),
        )
        pin = row["pinned_decode_worker_id"]
        # A request the router prefills on its decode worker has no prefill worker.
        if (
            decode is None
            or prefill == decode
            or (pin is not None and pin != decode)
        ):
            raise ValueError(
                f"could not verify disaggregated worker placement: {workers}, pin={pin}"
            )
        row["local_prefill"] = prefill is None
        row["status"] = "ok"
    except HTTPError as exc:
        row["error"] = f"HTTP {exc.code}: {exc.read(2048).decode(errors='replace')}"
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        row["end_s"] = time.monotonic() - origin
        if row["first_token_s"] is not None:
            row["ttft_ms"] = (row["first_token_s"] - row["sent_s"]) * 1000
            row["scheduled_ttft_ms"] = (
                row["first_token_s"] - row["scheduled_s"]
            ) * 1000
            row["ready_ttft_ms"] = (row["first_token_s"] - row["causal_ready_s"]) * 1000


def occupancy(intervals, duration, target):
    edges = Counter()
    for start, end in intervals:
        edges[start] += 1
        edges[end] -= 1
    prior, active, peak, integral, at_target = 0, 0, 0, 0.0, 0.0
    for timestamp, change in sorted(edges.items()):
        dt = timestamp - prior
        integral += active * dt
        if active >= target:
            at_target += dt
        active += change
        peak = max(peak, active)
        prior = timestamp
    return {
        "peak": peak,
        "average": integral / duration,
        "fraction_at_target": at_target / duration,
    }


def latency_quantiles(values):
    if not values:
        return {}
    values = sorted(values)
    return {
        f"p{percent}": values[math.ceil(percent / 100 * len(values)) - 1]
        for percent in (50, 90, 99)
    }


async def replay(args):
    data = args.manifest.read_bytes()
    manifest = json.loads(data)
    requests = manifest["requests"]
    digest = hashlib.sha256(data).hexdigest()
    if manifest.get("schema_version") != 1 or not requests:
        raise ValueError("expected a nonempty version 1 request manifest")
    keys = [r["request_id"] for r in requests]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate manifest request IDs")
    graph = {r["request_id"]: r["dependencies"] for r in requests}
    if set(TopologicalSorter(graph).static_order()) != set(keys):
        raise ValueError("manifest dependency points outside this workload")
    prep_start = time.monotonic()
    bodies = {r["request_id"]: prepare(r, args) for r in requests}
    prep_s = time.monotonic() - prep_start
    prep_bytes = sum(len(body) for body, _, _ in bodies.values())
    print(
        f"Prepared {len(requests)} request bodies ({prep_bytes} bytes) "
        f"in {prep_s:.2f}s before replay",
        flush=True,
    )
    semaphore = asyncio.Semaphore(args.concurrency)
    finished = {key: asyncio.Event() for key in keys}
    errors = 0
    samples = []
    loop = asyncio.get_running_loop()
    with (
        ThreadPoolExecutor(args.concurrency) as pool,
        args.output.open("x", buffering=1) as ledger,
    ):
        start_unix, origin = time.time(), time.monotonic()

        async def run_one(req):
            nonlocal errors
            key = req["request_id"]
            scheduled = req["arrival_s"] * args.time_scale
            await asyncio.sleep(max(0, origin + scheduled - time.monotonic()))
            for dep in graph[key]:
                await finished[dep].wait()
            ready = time.monotonic() - origin
            body, prompt_hash, known = bodies[key]
            row = {
                "request_key": key,
                "trace_id": req["trace_id"],
                "session_id": req["stream_id"],
                "turn_id": req["turn_id"],
                "dependencies": graph[key],
                "manifest_sha256": digest,
                "seed": args.seed,
                "model": args.model,
                "time_scale": args.time_scale,
                "concurrency": args.concurrency,
                "pinned_decode_worker_id": args.decode_worker_id,
                "start_unix_s": start_unix,
                "scheduled_s": scheduled,
                "recorded_arrival_s": req["arrival_s"],
                "causal_ready_s": ready,
                "entered_backlog": semaphore.locked(),
                "request_id": None,
                "status": "error",
                "error": None,
                "first_token_s": None,
                "ttft_ms": None,
                "scheduled_ttft_ms": None,
                "ready_ttft_ms": None,
                "finish_reason": None,
                "prompt_sha256": prompt_hash,
                "known_prefix_tokens": known,
                "expected_prompt_tokens": req["in"],
                "expected_completion_tokens": req["out"],
                "prompt_tokens": None,
                "completion_tokens": None,
                "cached_tokens": None,
                "output_token_ids": [],
                "worker_ids": {},
            }
            async with semaphore:
                row["client_admit_s"] = time.monotonic() - origin
                await loop.run_in_executor(
                    pool, stream, args.url, args.timeout, body, req, row, origin
                )
            finished[key].set()
            errors += row["status"] != "ok"
            samples.append(row)
            ledger.write(json.dumps(row, separators=(",", ":")) + "\n")

        await asyncio.gather(
            *(run_one(r) for r in sorted(requests, key=lambda r: r["arrival_s"]))
        )
    elapsed = max(row["end_s"] for row in samples)
    successful = [r for r in samples if r["status"] == "ok"]
    output_tokens = sum(r["completion_tokens"] for r in successful)
    prompt_tokens = sum(r["prompt_tokens"] for r in successful)
    summary = {
        "requests": len(requests),
        "errors": errors,
        "duration_s": elapsed,
        "trajectories": len({r["trace_id"] for r in samples}),
        "streams": len({r["session_id"] for r in samples}),
        "manifest_sha256": digest,
        "seed": args.seed,
        "time_scale": args.time_scale,
        "concurrency": args.concurrency,
        "pinned_decode_worker_id": args.decode_worker_id,
        "prepared_bytes": prep_bytes,
        "preparation_s": prep_s,
        "successful_requests_per_s": len(successful) / elapsed,
        "output_tokens_per_s": output_tokens / elapsed,
        "logical_input_tokens_per_s": prompt_tokens / elapsed,
        "logical_input_and_output_tokens_per_s": (prompt_tokens + output_tokens)
        / elapsed,
        "send_to_first_token_ms": latency_quantiles([r["ttft_ms"] for r in successful]),
        "eligible_to_first_token_ms": latency_quantiles(
            [r["ready_ttft_ms"] for r in successful]
        ),
        "scheduled_to_first_token_ms": latency_quantiles(
            [r["scheduled_ttft_ms"] for r in successful]
        ),
        "actual_decode_counts": dict(
            Counter(r["worker_ids"]["decode_worker_id"] for r in successful)
        ),
        "http_in_flight": occupancy(
            [(r["sent_s"], r["end_s"]) for r in samples], elapsed, args.concurrency
        ),
        "ready_backlog": occupancy(
            [
                (r["causal_ready_s"], r["client_admit_s"])
                for r in samples
                if r["entered_backlog"]
            ],
            elapsed,
            1,
        ),
    }
    with args.output.with_suffix(".summary.json").open("x") as out:
        print(json.dumps(summary, indent=2), file=out)
    print(json.dumps(summary))
    return bool(errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:29900")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--concurrency", required=True, type=int)
    parser.add_argument(
        "--decode-worker-id",
        type=int,
        help="Pin decode placement and verify each response",
    )
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument(
        "--saturate",
        dest="time_scale",
        action="store_const",
        const=0.0,
        help="Dispatch immediately, honoring dependencies and the concurrency limit",
    )
    timing.add_argument(
        "--time-scale",
        type=float,
        default=1.0,
        help="Multiply trace arrival offsets by this factor (1 is original pace)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=900)
    parser.set_defaults(time_scale=1.0)
    args = parser.parse_args()
    if args.output.with_suffix(
        ".summary.json"
    ).exists() or args.output == args.output.with_suffix(".summary.json"):
        parser.error("specify a new output ledger and corresponding .summary.json")
    if (
        args.concurrency < 1
        or not math.isfinite(args.time_scale)
        or args.time_scale < 0
        or args.timeout <= 0
    ):
        parser.error("invalid concurrency, interval scale or timeout")
    sys.exit(asyncio.run(replay(args)))
