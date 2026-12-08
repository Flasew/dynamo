# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify the cutoff admits long prefixes restored from the paired decode."""

import argparse
import asyncio
import json
import math
import os
import random
import re
import time
from contextlib import ExitStack
from pathlib import Path
from urllib.request import urlopen

from benchmark import counters, generation
from calibrate import Inventory, changed, host_bytes, measured
from dynamo.common.backend.health_check import HEALTH_CHECK_KEY
from dynamo.runtime import DistributedRuntime
from transformers import AutoTokenizer


def worker_from(run_dir, role):
    log = (run_dir / f"{role}.log").read_text()
    ids = set(re.findall(r"WorkerKvQuery endpoint starting for worker (\d+)", log))
    if len(ids) != 1:
        raise RuntimeError(f"expected one {role} instance, found {ids}")
    gpu = int(
        re.search(r"GPU KV cache size: ([0-9,]+) tokens", log).group(1).replace(",", "")
    )
    return int(ids.pop()), gpu


async def churn(roles, rng, size, inventory):
    runtime = DistributedRuntime(
        asyncio.get_running_loop(), "file", "tcp", event_plane="zmq"
    )
    try:
        for component, worker, count in roles:
            client = await runtime.endpoint(f"dynamo.{component}.generate").client()
            await client.wait_for_instances()
            if worker not in client.instance_ids():
                raise ValueError(f"could not find {component} {worker}")
            for _ in range(count):
                req = {
                    HEALTH_CHECK_KEY: True,
                    "token_ids": [rng.randrange(15000, 45000) for _ in range(size + 1)],
                    "sampling_options": {"temperature": 0},
                    "stop_conditions": {"max_tokens": 1},
                }
                stream = await client.direct(req, worker, annotated=False)
                ids = []
                hit = None
                async for item in stream:
                    ids.extend(item.get("token_ids", []))
                    details = (item.get("completion_usage") or {}).get(
                        "prompt_tokens_details"
                    ) or {}
                    if "cached_tokens" in details:
                        hit = details["cached_tokens"]
                if len(ids) != 1 or hit != 0:
                    raise RuntimeError(f"unexpected churn result {ids}, cached={hit}")
                inventory.drain()
    finally:
        runtime.shutdown()


def run(args):
    os.environ["DYN_SYSTEM_PORT"] = "0"
    os.environ["DYN_FILE_KV"] = str((args.run_dir / "discovery").resolve())
    args.url = f"http://127.0.0.1:{args.port}"
    cfg = json.loads((args.run_dir / "policy.json").read_text())["request_classifier"][
        "parameters"
    ]
    threshold = cfg.get("min_readback_tokens", 0)
    block = cfg["block_size"]
    if not (0 < threshold <= args.length and args.length % block == 0):
        raise ValueError(
            f"length {args.length} must be aligned and meet positive cutoff {threshold}"
        )
    roles = ("prefill", "decode", "serving-decode")
    workers = {r: worker_from(args.run_dir, r) for r in roles}
    if len(set(x[0] for x in workers.values())) != 3:
        raise RuntimeError(f"workers must be distinct: {workers}")
    extra = json.loads((args.run_dir / "serving-decode-events.json").read_text())
    cfg["serving-decode"] = {
        "topic": extra["topic"],
        "events": extra["endpoint"].replace("://*:", "://127.0.0.1:"),
    }
    with urlopen(args.url + "/v1/models") as resp:
        model = json.load(resp)["data"][0]["id"]
    tok = AutoTokenizer.from_pretrained(model)
    body = tok.encode(args.corpus.read_text(), add_special_tokens=False)
    start = args.corpus_offset
    n = args.length
    if len(body) < start + n * args.samples:
        raise ValueError("corpus does not have enough disjoint new excerpts")
    histories = [body[start + i * n : start + (i + 1) * n] for i in range(args.samples)]
    suffix = tok.encode(
        "\nWhich detail in this excerpt is most important?", add_special_tokens=False
    )
    seed_suffix = tok.encode("\nSummarize this excerpt.", add_special_tokens=False)
    model_cfg = json.loads(
        (Path(os.environ.get("MODEL", model)) / "config.json").read_text()
    )
    dim = (
        model_cfg.get("head_dim")
        or model_cfg["hidden_size"] // model_cfg["num_attention_heads"]
    )
    logical_bytes = (
        4 * model_cfg["num_hidden_layers"] * model_cfg["num_key_value_heads"] * dim
    )
    rng = random.Random(8382)
    churn_counts = {}
    for r in ("prefill", "serving-decode"):
        spec = json.loads((args.run_dir / f"{r}-transfer.json").read_text())
        offload = next(
            c["kv_connector_extra_config"]
            for c in spec["kv_connector_extra_config"]["connectors"]
            if c["kv_connector"] == "OffloadingConnector"
        )
        slots = offload["secondary_tiers"][0]["secondary_g2_slots"]
        approximate = (
            workers[r][1]
            + math.ceil(host_bytes(args.run_dir, r) / logical_bytes)
            + slots * block
        )
        churn_counts[r] = math.ceil(approximate / n) + 1
    result = {
        "model": model,
        "min_readback_tokens": threshold,
        "length": n,
        "block_size": block,
        "kv_bytes_per_token": logical_bytes,
        "churn_calls": churn_counts,
        "corpus_offset": start,
        "workers": {k: v[0] for k, v in workers.items()},
        "samples": [],
    }

    def snapshot():
        return {
            r: counters(f"http://127.0.0.1:{args.port + offset}")
            for r, offset in zip(roles, [2, 3, 4])
        }

    with ExitStack() as stack:
        inventory = Inventory(cfg, histories, stack, roles=roles)
        time.sleep(0.4)
        for history in histories:
            cold = measured(
                args,
                model,
                history + suffix,
                decode_log="serving-decode.log",
                decode_worker_id=workers["serving-decode"][0],
            )
            if cold["usage"]["prompt_tokens_details"]["cached_tokens"] != 0:
                raise RuntimeError("cold control reused target tokens")
            seed = generation(
                args.url,
                model,
                history + seed_suffix,
                decode_worker_id=workers["decode"][0],
            )
            asyncio.run(
                asyncio.wait_for(
                    churn(
                        [
                            ("prefill", workers["prefill"][0], churn_counts["prefill"]),
                            (
                                "backend",
                                workers["serving-decode"][0],
                                churn_counts["serving-decode"],
                            ),
                        ],
                        rng,
                        n,
                        inventory,
                    ),
                    timeout=60,
                )
            )
            time.sleep(6)
            before = inventory.history_tokens(history, block)
            if before["decode"]["g2"]["resident"] != n or any(
                before[r][t]["resident"]
                for r in ("prefill", "serving-decode")
                for t in ("gpu", "host", "g2")
            ):
                raise RuntimeError(
                    f"target inventory not eligible for paired readback: {before}"
                )
            initial = snapshot()
            remote = measured(
                args,
                model,
                history + suffix,
                decode_log="serving-decode.log",
                decode_worker_id=workers["serving-decode"][0],
            )
            if remote["usage"]["prompt_tokens_details"]["cached_tokens"] != n:
                raise RuntimeError(
                    f"above-cutoff request got wrong cached count: {remote['usage']}"
                )
            until = time.monotonic() + 10
            while True:
                delta = changed(snapshot(), initial)
                p, d, other = (delta[r] for r in roles)
                if (
                    p.get("prompt_tokens_by_source.external_kv_transfer") == n
                    and p.get("kvcr_transfer_blocks.remote_deliver") == n // block
                    and not p.get("prompt_tokens_cached_by_source.host", 0)
                    and not p.get("prompt_tokens_cached_by_source.device", 0)
                    and d.get("kvcr_transfer_blocks.source_write") == n // block
                    and d.get("kvcr_transfer_bytes.source_write") == n * logical_bytes
                    and not other.get("kvcr_transfer_bytes.source_write", 0)
                ):
                    break
                if time.monotonic() >= until:
                    raise RuntimeError(f"unverified remote counters: {delta}")
                time.sleep(0.2)
            result["samples"].append(
                {
                    "cold": cold,
                    "seed_D0": seed,
                    "remote": remote,
                    "before_remote": before,
                    "counter_delta": delta,
                    "matched_greedy_ids": cold["token_ids"] == remote["token_ids"],
                }
            )
            temp = args.output.with_suffix(".tmp")
            temp.write_text(json.dumps(result, indent=2) + "\n")
            temp.replace(args.output)
            print(
                f"restored {n}, P cold {cold['prefill_ms']:.2f}, "
                f"remote {remote['prefill_ms']:.2f} ms",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--length", type=int, default=3072)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--corpus", type=Path, default=Path("/corpus.txt"))
    parser.add_argument("--corpus-offset", type=int, default=24576)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
