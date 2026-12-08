# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measure cold prefill, native hits, and paired decode readback."""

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

import msgspec
import zmq
from benchmark import counters, generation
from worker_probe import probe_worker
from worker_spans import joined, spans


def measured(args, model, tokens, *, decode_log="decode.log", decode_worker_id=None):
    paths = [args.run_dir / name for name in ("prefill.log", decode_log)]
    start = [path.stat().st_size for path in paths]
    response = generation(args.url, model, tokens, decode_worker_id=decode_worker_id)
    deadline = time.monotonic() + 5
    while True:
        observed = []
        for path, offset in zip(paths, start):
            with path.open("rb") as f:
                f.seek(offset)
                observed.append(spans(f.read().decode(errors="replace").splitlines()))
        p, d = observed
        if len(p) == len(d) == 1 and p.keys() == d.keys():
            break
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"generate IDs differ: prefill={p.keys()} decode={d.keys()}"
            )
        time.sleep(0.03)
    req = next(iter(p))
    times = joined(req, p[req], d[req])
    expected = response["worker_ids"]
    if (times["p_worker"], times["d_worker"]) != (
        expected["prefill_worker_id"],
        expected["decode_worker_id"],
    ):
        raise RuntimeError(f"HTTP worker IDs disagree with generate RPCs for {req}")
    response.update(times)
    return response


class Inventory:
    """Follow target block hashes through each worker's G1, primary, and KVCR pools."""

    def __init__(self, cfg, histories, stack, roles=("prefill", "decode")):
        self.subs = {}
        self.resident = {r: {k: set() for k in ("gpu", "host", "g2")} for r in roles}
        self.hashes = {}
        self.sizes = {}
        self.seq = {}
        self.histories = histories
        self.blocks = {}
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
                if role in self.seq and seq != self.seq[role] + 1:
                    raise RuntimeError(f"lost {role} inventory events")
                self.seq[role] = seq
                for event in msgspec.msgpack.decode(payload)[1]:
                    if event["type"] == "AllBlocksCleared":
                        raise RuntimeError("unexpected cache reset")
                    if event.get("group_idx") != 0 or event.get("locality") not in (
                        None,
                        "local",
                    ):
                        continue
                    medium = event.get("medium")
                    if medium == "GPU":
                        tier = "gpu"
                    elif medium in ("CPU", "CPU_PINNED"):
                        tier = "g2" if event.get("ownership") == "kvcr" else "host"
                    else:
                        continue
                    resident = self.resident[role][tier]
                    hashes = [h % (1 << 64) for h in event["block_hashes"]]
                    if event["type"] == "BlockRemoved":
                        resident.difference_update(hashes)
                    elif event["type"] == "BlockStored":
                        resident.update(hashes)
                        size = event.get("block_size", 0)
                        tokens = event.get("token_ids") or []
                        if not size or len(tokens) != size * len(hashes):
                            continue
                        self.sizes[role, tier] = size
                        if size not in self.blocks:
                            self.blocks[size] = {
                                tuple(h[i : i + size])
                                for h in self.histories
                                for i in range(0, len(h) - size + 1, size)
                            }
                        for i, h in enumerate(hashes):
                            block = tuple(tokens[i * size : (i + 1) * size])
                            if block in self.blocks[size]:
                                self.hashes[block] = h

    def history_tokens(self, history, block_size):
        self.drain()
        observed = {}
        for role, tiers in self.resident.items():
            observed[role] = {}
            for tier, resident in tiers.items():
                size = self.sizes.get((role, tier), block_size)
                blocks = [
                    tuple(history[i : i + size]) for i in range(0, len(history), size)
                ]
                known = [self.hashes.get(b) for b in blocks]
                observed[role][tier] = {
                    "known": size * sum(h is not None for h in known),
                    "resident": size * sum(h in resident for h in known),
                }
        return observed


def host_bytes(run_dir, role):
    config = json.loads((run_dir / f"{role}-transfer.json").read_text())
    children = config["kv_connector_extra_config"]["connectors"]
    return next(c for c in children if c["kv_connector"] == "OffloadingConnector")[
        "kv_connector_extra_config"
    ]["cpu_bytes_to_use"]


def counters_by_role(args):
    return {
        "prefill": counters(args.prefill_metrics),
        "decode": counters(args.decode_metrics),
    }


def changed(current, previous):
    return {
        r: {k: v - previous[r].get(k, 0) for k, v in series.items()}
        for r, series in current.items()
    }


def main(args):
    os.environ["DYN_SYSTEM_PORT"] = "0"
    os.environ["DYN_FILE_KV"] = str((args.run_dir / "discovery").resolve())
    cfg = json.loads((args.run_dir / "policy.json").read_text())["request_classifier"][
        "parameters"
    ]
    if cfg.get("enable_moves", True) or cfg.get("min_readback_tokens", 0):
        raise ValueError(
            "calibrate on a readback-only deployment with unrestricted readback lengths"
        )
    with urlopen(args.url + "/v1/models", timeout=10) as resp:
        model = json.load(resp)["data"][0]["id"]
    model_cfg = json.loads(
        (
            args.model_config or Path(os.environ.get("MODEL", model)) / "config.json"
        ).read_text()
    )
    cfg_heads = model_cfg.get("num_key_value_heads", model_cfg["num_attention_heads"])
    head_dim = (
        model_cfg.get("head_dim")
        or model_cfg["hidden_size"] // model_cfg["num_attention_heads"]
    )
    kv_bytes_token = (
        2 * 2 * model_cfg["num_hidden_layers"] * cfg_heads * head_dim
    )  # K/V, bfloat16
    block = cfg["block_size"]
    if any(n % block or n <= 0 for n in args.lengths):
        raise ValueError(f"prefix lengths must be positive multiples of {block}")
    chunk = (
        min(args.churn_tokens, int(os.environ.get("MAX_MODEL_LEN", "3200")) - 1)
        // block
        * block
    )
    churn_counts = {}
    for role in ("prefill", "decode"):
        logs = (args.run_dir / f"{role}.log").read_text()
        gpu = int(
            re.search(r"GPU KV cache size: ([0-9,]+) tokens", logs)
            .group(1)
            .replace(",", "")
        )
        capacity = gpu + math.ceil(host_bytes(args.run_dir, role) / kv_bytes_token)
        if role == "prefill":
            capacity += cfg[role]["capacity_blocks"] * block
        churn_counts[role] = math.ceil(capacity / chunk) + 1
    if (
        args.churn_decode
        and max(args.lengths) + churn_counts["decode"] * chunk
        > cfg["decode"]["capacity_blocks"] * block
    ):
        raise ValueError(
            "increase DECODE_SLOTS to retain the target during decode churn"
        )
    rng = random.Random(args.seed)
    lengths = []
    for _ in range(args.samples):
        group = args.lengths.copy()
        rng.shuffle(group)
        lengths.extend(group)
    histories = [[rng.randrange(1000, 30000) for _ in range(n)] for n in lengths]
    results = {
        "model": model,
        "seed": args.seed,
        "block_size": block,
        "kv_bytes_per_token": kv_bytes_token,
        "churn_tokens_per_call": chunk,
        "churn_calls": churn_counts,
        "churn_decode": args.churn_decode,
        "settle_before_read_seconds": args.settle_before_read,
        "samples": [],
    }

    def save():
        temp = args.output.with_name(args.output.name + ".tmp")
        temp.write_text(json.dumps(results, indent=2) + "\n")
        temp.replace(args.output)

    def churn(component, count):
        for _ in range(count):
            tokens = [rng.randrange(30001, 45000) for _ in range(chunk + 1)]
            _, _, cached = asyncio.run(
                asyncio.wait_for(probe_worker(component, tokens), 60)
            )
            if cached != 0:
                raise RuntimeError(f"churn call unexpectedly reused {cached} tokens")
            inventory.drain()

    with ExitStack() as stack:
        inventory = Inventory(cfg, histories, stack)
        time.sleep(0.5)
        generation(args.url, model, [109] * (block + 1))
        time.sleep(args.metrics_timeout / 2)
        for index, history in enumerate(histories):
            n = len(history)
            prompt = history + [850, 840, 830]
            baseline = counters_by_role(args)
            cold = measured(args, model, prompt)
            native = measured(args, model, prompt)
            churn("prefill", churn_counts["prefill"])
            before_decode_churn = inventory.history_tokens(history, block)
            if args.churn_decode:
                churn("backend", churn_counts["decode"])
            deadline = time.monotonic() + args.metrics_timeout
            while True:
                state = inventory.history_tokens(history, block)
                p, d = state["prefill"], state["decode"]
                if (
                    p["g2"]["known"] == n
                    and d["g2"]["resident"] == n
                    and all(p[t]["resident"] == 0 for t in ("gpu", "host", "g2"))
                    and (
                        not args.churn_decode
                        or all(d[t]["resident"] == 0 for t in ("gpu", "host"))
                    )
                ):
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"unexpected pre-readback residency for {n} tokens: {state}"
                    )
                time.sleep(0.1)
            if args.settle_before_read:
                time.sleep(args.settle_before_read)
                settled_state = inventory.history_tokens(history, block)
                if settled_state != state:
                    raise RuntimeError(f"inventory changed: {state} -> {settled_state}")
            remote = measured(args, model, prompt)
            hits = [
                r["usage"]["prompt_tokens_details"]["cached_tokens"]
                for r in (cold, native, remote)
            ]
            if hits != [0, n, n]:
                raise RuntimeError(
                    f"expected cold/native/remote hits 0/{n}/{n}, got {hits}"
                )
            deadline = time.monotonic() + args.metrics_timeout
            while True:
                delta = changed(counters_by_role(args), baseline)
                p, d = delta["prefill"], delta["decode"]
                expected = n // block
                if (
                    p.get("prompt_tokens_cached_by_source.device") == n
                    and p.get("prompt_tokens_by_source.external_kv_transfer") == n
                    and not p.get("prompt_tokens_cached_by_source.host", 0)
                    and p.get("kvcr_transfer_blocks.remote_deliver") == expected
                    and d.get("kvcr_transfer_blocks.source_write") == expected
                    and d.get("kvcr_transfer_bytes.source_write") == n * kv_bytes_token
                ):
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"metrics failed at length={n}: {delta}")
                time.sleep(0.25)
            results["samples"].append(
                {
                    "length": n,
                    "cold": cold,
                    "native": native,
                    "remote": remote,
                    "before_decode_churn": before_decode_churn,
                    "before_remote": state,
                    "matches_native_ids": native["token_ids"] == remote["token_ids"],
                    "counter_delta": delta,
                }
            )
            save()
            print(
                f"sample {index + 1}, length {n}, cold/native/remote P ms "
                f"{cold['prefill_ms']:.2f}/{native['prefill_ms']:.2f}/{remote['prefill_ms']:.2f}",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--prefill-metrics", default="http://127.0.0.1:9011")
    parser.add_argument("--decode-metrics", default="http://127.0.0.1:9012")
    parser.add_argument("--lengths", nargs="+", type=int, default=[256, 1024, 3072])
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--churn-tokens", type=int, default=3072)
    parser.add_argument("--churn-decode", action="store_true")
    parser.add_argument(
        "--settle-before-read",
        type=float,
        default=0,
        help="Wait after confirmed churn and verify residency again before remote read",
    )
    parser.add_argument("--model-config", type=Path)
    parser.add_argument("--metrics-timeout", type=float, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.samples, args.churn_tokens, args.metrics_timeout) <= 0:
        parser.error("samples, churn size and timeout must be positive")
    main(args)
