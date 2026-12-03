#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collect per-worker snapshots and join one arm's server and client results."""

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from prometheus_client.parser import text_string_to_metric_families

METRICS = {
    "duplicate_bytes_reclaimed": (
        "vllm:kvcr_state",
        "resource",
        "poc_duplicate_bytes_reclaimed",
    ),
    "reused_slot_hits": ("vllm:kvcr_state", "resource", "poc_reused_slot_hits"),
    "move_payload_bytes_submitted": (
        "vllm:kvcr_state",
        "resource",
        "poc_move_submitted",
    ),
    "local_deliver_blocks": (
        "vllm:kvcr_transfer_blocks_total",
        "operation",
        "local_deliver",
    ),
    "remote_deliver_blocks": (
        "vllm:kvcr_transfer_blocks_total",
        "operation",
        "remote_deliver",
    ),
}
OBS_COUNTS = (
    "samples_under_pressure",
    "samples_with_move_candidate",
    "hints_sent",
    "blocks_sent",
)


def scrape(url):
    totals = {}
    series = {}
    with urlopen(url, timeout=5) as response:
        metrics = response.read().decode()
    for family in text_string_to_metric_families(metrics):
        for sample in family.samples:
            for key, (name, label, value) in METRICS.items():
                if sample.name == name and sample.labels.get(label) == value:
                    if not math.isfinite(sample.value) or sample.value < 0:
                        raise ValueError(f"Invalid {key} sample at {url}")
                    # Dynamo may expose both its registry and the vLLM
                    # multiprocess collector on the same metrics endpoint.
                    identity = sample.name, tuple(sorted(sample.labels.items()))
                    if identity in series:
                        if series[identity] != sample.value:
                            raise ValueError(f"Conflicting samples for {key} at {url}")
                        continue
                    series[identity] = sample.value
                    totals[key] = totals.get(key, 0) + sample.value
    for required in (
        "duplicate_bytes_reclaimed",
        "move_payload_bytes_submitted",
        "reused_slot_hits",
    ):
        if required not in totals:
            raise ValueError(
                f"{url} has not published the patched KVCR state gauge {required}"
            )
    return {key: totals.get(key) for key in METRICS}


def prime(args, worker_count):
    """Wait for registered TP1 workers and send each a sub-block readiness probe."""
    cards = args.observer.parent / "discovery/v1/mdc"
    endpoint = args.prime_endpoint.rstrip("/")
    deadline = time.monotonic() + args.wait
    while True:
        try:
            ids = set()
            for path in cards.glob("*"):
                if path.name.startswith(".") or not path.is_file():
                    continue
                card = json.loads(path.read_text())
                if (
                    card.get("type") == "Model"
                    and card.get("endpoint") == "generate"
                    and card["card_json"]["display_name"] == args.model
                ):
                    ids.add(card["instance_id"])
            if len(ids) != worker_count:
                raise ValueError(
                    f"Found {len(ids)} of {worker_count} worker IDs for {args.model}"
                )
            with urlopen(endpoint + "/v1/models", timeout=5) as res:
                if args.model not in {m["id"] for m in json.load(res)["data"]}:
                    raise ValueError(f"Frontend has not registered {args.model}")
            break
        except (OSError, ValueError) as exc:
            if time.monotonic() >= deadline:
                raise SystemExit(f"Readiness timeout: {exc}") from exc
            time.sleep(1)
    for worker_id in sorted(ids):
        body = {
            "model": args.model,
            "prompt": [42],
            "max_tokens": 1,
            "temperature": 0,
            "nvext": {"backend_instance_id": worker_id},
        }
        req = Request(
            endpoint + "/v1/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        with urlopen(req, timeout=min(60, max(1, deadline - time.monotonic()))) as res:
            if not json.load(res).get("choices"):
                raise ValueError(f"No completion from worker {worker_id}")
    return sorted(ids)


def snapshot(args):
    urls = args.url or [
        f"http://127.0.0.1:{args.system_base + 2 + i}/metrics"
        for i in range(args.workers)
    ]
    if not urls or len(set(urls)) != len(urls):
        raise ValueError("Supply distinct metrics URLs, one per worker")
    if args.output.exists():
        raise ValueError(f"Choose a new snapshot path: {args.output}")
    primed = prime(args, len(urls)) if args.prime_endpoint else []
    time.sleep(args.settle)
    deadline = time.monotonic() + args.wait
    while True:
        try:
            with ThreadPoolExecutor(max_workers=min(16, len(urls))) as pool:
                workers = dict(zip(urls, pool.map(scrape, urls), strict=True))
            observer = json.loads(args.observer.read_text())
            if (
                len(observer) != len(urls)
                or time.time() - args.observer.stat().st_mtime > 10
            ):
                raise ValueError("Observer is stale or has a different worker count")
            break
        except (OSError, ValueError, URLError) as exc:
            if time.monotonic() >= deadline:
                raise SystemExit(f"Snapshot unavailable: {exc}") from exc
            time.sleep(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as dst:
        json.dump(
            {
                "timestamp": time.time(),
                "workers": workers,
                "observer": observer,
                "primed_worker_ids": primed,
            },
            dst,
            indent=2,
        )
        dst.write("\n")


def delta(before, after):
    if before is None or after is None:
        return None
    if after < before:
        raise ValueError(
            "Counter decreased. A worker or the observer restarted during the arm."
        )
    return after - before


def report(args):
    before, after, client = [
        json.loads(p.read_text()) for p in (args.before, args.after, args.client)
    ]
    if after["timestamp"] <= before["timestamp"]:
        raise ValueError("Snapshots are out of order")
    if before.get("primed_worker_ids", []) != after.get("primed_worker_ids", []):
        raise ValueError("Primed backend IDs changed between snapshots")
    for section in ("workers", "observer"):
        if before[section].keys() != after[section].keys():
            raise ValueError(f"{section} identities changed between snapshots")
    totals, missing = {}, {}
    for key in METRICS:
        differences = {
            url: delta(row[key], after["workers"][url][key])
            for url, row in before["workers"].items()
        }
        absent = [url for url, value in differences.items() if value is None]
        if absent:
            missing[key] = absent
        totals[key] = None if absent else sum(differences.values())
    observations = {}
    for owner, row in after["observer"].items():
        start = before["observer"][owner]
        if row["fault"] or start["fault"]:
            raise ValueError(
                f"Observer withdrew {owner}: {row['fault'] or start['fault']}"
            )
        if row["capacity_blocks"] != start["capacity_blocks"]:
            raise ValueError(f"Managed capacity changed for {owner}")
        observations[owner] = {
            "capacity_blocks": row["capacity_blocks"],
            "managed_blocks_at_end": row["managed_blocks"],
            "peak_managed_blocks_since_start": row.get("peak_managed_blocks", 0),
            "peak_duplicate_blocks_since_start": row["peak_duplicate_blocks"],
            "received_event_by_end": row["last_cursor"] is not None,
            **{k: delta(start.get(k, 0), row.get(k, 0)) for k in OBS_COUNTS},
        }
    print(
        json.dumps(
            {
                "client": client,
                "server_deltas": totals,
                "missing_series_on": missing,
                "observer_by_owner": observations,
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    snap = actions.add_parser("snapshot")
    snap.add_argument(
        "--url", action="append", help="worker /metrics URL (repeat for each worker)"
    )
    snap.add_argument("--workers", type=int, default=8)
    snap.add_argument(
        "--system-base", type=int, default=9010, help="serve.sh SYSTEM_PORT_BASE"
    )
    snap.add_argument("--observer", type=Path, required=True)
    snap.add_argument("--output", type=Path, required=True)
    snap.add_argument(
        "--prime-endpoint", help="Dynamo HTTP origin for per-worker readiness requests"
    )
    snap.add_argument("--model", help="served model for --prime-endpoint")
    snap.add_argument(
        "--wait",
        type=int,
        default=60,
        help="readiness and metric publication timeouts in seconds",
    )
    snap.add_argument(
        "--settle",
        type=int,
        default=0,
        help="seconds to allow final metrics to publish",
    )
    out = actions.add_parser("report")
    for flag in ("before", "after", "client"):
        out.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    if args.action == "snapshot":
        if bool(args.prime_endpoint) != bool(args.model):
            parser.error("Supply --prime-endpoint and --model together")
        if args.wait < 0 or args.settle < 0:
            parser.error("wait and settle must be nonnegative")
        snapshot(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
