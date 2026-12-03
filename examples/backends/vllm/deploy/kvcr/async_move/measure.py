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
from urllib.request import urlopen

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
    with urlopen(url, timeout=5) as response:
        metrics = response.read().decode()
    for family in text_string_to_metric_families(metrics):
        for sample in family.samples:
            for key, (name, label, value) in METRICS.items():
                if sample.name == name and sample.labels.get(label) == value:
                    if not math.isfinite(sample.value) or sample.value < 0:
                        raise ValueError(f"Invalid {key} sample at {url}")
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


def snapshot(args):
    urls = args.url or [
        f"http://127.0.0.1:{args.system_base + 2 + i}/metrics"
        for i in range(args.workers)
    ]
    if not urls or len(set(urls)) != len(urls):
        raise ValueError("Supply distinct metrics URLs, one per worker")
    if args.output.exists():
        raise ValueError(f"Choose a new snapshot path: {args.output}")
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
            {"timestamp": time.time(), "workers": workers, "observer": observer},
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
        "--wait", type=int, default=60, help="seconds to retry uninitialized metrics"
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
        snapshot(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
