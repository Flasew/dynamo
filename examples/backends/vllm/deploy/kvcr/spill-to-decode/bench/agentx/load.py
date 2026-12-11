# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sample all host GPUs and worker queues, then measure their load during a trace."""

import argparse
import bisect
import collections
import concurrent.futures
import csv
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

from telemetry import jsonl, metric_values, worker_spans

DEFAULT_WORKERS = ["prefill=29902:0,1", "decode=29903:2,3", "serving-decode=29904:4,5"]
GPU_COLS = (
    "index",
    "uuid",
    "utilization.gpu",
    "utilization.memory",
    "power.draw",
    "power.limit",
    "memory.used",
)
METRIC_KEYS = ("num_requests_running", "num_requests_waiting", "kv_cache_usage_perc")


def topology(options):
    workers = {}
    assigned = set()
    for item in options:
        name, spec = item.split("=", 1)
        port, devices = spec.split(":", 1)
        ids = [int(i) for i in devices.split(",")]
        if (
            not name
            or name in workers
            or len(ids) != len(set(ids))
            or assigned.intersection(ids)
            or not all(i >= 0 for i in ids)
        ):
            raise ValueError(f"duplicate worker role/GPU, or invalid --worker {item!r}")
        assigned.update(ids)
        workers[name] = {"port": int(port), "gpu_ids": ids}
    return workers


def gpu_sample():
    data = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=" + ",".join(GPU_COLS),
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=5,
    )
    rows = {}
    for raw in csv.reader(data.splitlines(), skipinitialspace=True):
        index, uuid, util, mem_util, watts, limit, memory = raw
        rows[int(index)] = {
            "uuid": uuid,
            "util_pct": float(util),
            "memory_busy_pct": float(mem_util),
            "power_w": float(watts),
            "power_limit_w": float(limit),
            "memory_used_mib": int(memory),
        }
    if not rows:
        raise ValueError("nvidia-smi returned no GPUs")
    return rows


def worker_sample(spec):
    try:
        with urlopen(f"http://127.0.0.1:{spec['port']}/metrics", timeout=2) as r:
            values = metric_values(r.read().decode())
        return {k: values[k] for k in METRIC_KEYS}
    except (OSError, ValueError, KeyError) as err:
        return {"error": str(err)}


def capture(args):
    if args.interval <= 0 or args.until and args.until.exists():
        raise ValueError("use a positive interval and a fresh --until sentinel")
    workers = topology(args.worker or DEFAULT_WORKERS)
    now = time.monotonic()
    with (
        args.output.open("x", buffering=1) as out,
        concurrent.futures.ThreadPoolExecutor(max_workers=len(workers) + 1) as pool,
    ):
        while True:
            start = time.time()
            gpu = pool.submit(gpu_sample)
            queues = {
                role: pool.submit(worker_sample, spec) for role, spec in workers.items()
            }
            cards = gpu.result()
            if any(
                i not in cards for spec in workers.values() for i in spec["gpu_ids"]
            ):
                raise ValueError("configured role GPU missing from nvidia-smi")
            worker_rows = {role: future.result() for role, future in queues.items()}
            end = time.time()
            print(
                json.dumps(
                    {
                        "unix_s": (start + end) / 2,
                        "scrape_seconds": end - start,
                        "interval_seconds": args.interval,
                        "workers": workers,
                        "gpus": cards,
                        "worker_gauges": worker_rows,
                    }
                ),
                file=out,
            )
            if not args.until or args.until.exists():
                break
            now += args.interval
            if time.monotonic() > now:
                now = time.monotonic()
            time.sleep(max(0, now - time.monotonic()))


def concurrency(intervals, a, b):
    edges = []
    for start, end in intervals:
        if start < b and end > a:
            edges.extend([(max(start, a), 1), (min(end, b), -1)])
    current = peak = 0
    seconds = collections.Counter()
    previous = a
    for stamp, change in sorted(edges):
        seconds[current] += stamp - previous
        current += change
        peak = max(peak, current)
        previous = stamp
    seconds[current] += b - previous
    return {
        "peak": peak,
        "mean": sum(n * s for n, s in seconds.items()) / (b - a),
        "fraction_nonzero": 1 - seconds[0] / (b - a),
        "fraction_at_least_two": sum(s for n, s in seconds.items() if n >= 2) / (b - a),
    }


def phase_report(a, b, points, ledger, rpcs):
    weights = [(p, max(0, min(p["right"], b) - max(p["left"], a))) for p in points]
    data = [(p, w) for p, w in weights if w]
    coverage = sum(w for p, w in data)

    def av(values):
        return sum(v * w for v, w in values) / sum(w for _, w in values)

    def describe(records):
        # Every value describes this complete tensor-parallel group at a sample.
        out = {}
        if records:
            for k in records[0][0]:
                vals = [(row[k], w) for row, w in records]
                out["mean_" + k] = av(vals)
                out["peak_" + k] = max(v for v, w in vals)
            for threshold in (30, 70, 90):
                at = sum(w for row, w in records if row["util_pct"] >= threshold)
                out[f"sampled_seconds_at_least_{threshold}pct"] = at
                out[f"sampled_fraction_at_least_{threshold}pct"] = at / coverage
            out["sampled_energy_wh"] = sum(
                w * row["group_power_w"] / 3600 for row, w in records
            )
        return out

    workers = points[0]["roles"]
    roles = {}
    for role in workers:
        role_data = [(p["roles"][role], w) for p, w in data]
        agg = describe([(r["gpu"], w) for r, w in role_data])
        queues = [(r["gauges"], w) for r, w in role_data if "error" not in r["gauges"]]
        agg["worker_metrics_covered_seconds"] = sum(w for _, w in queues)
        if queues:
            for key in METRIC_KEYS:
                vals = [(row[key], w) for row, w in queues]
                agg["mean_" + key] = av(vals)
                agg["peak_" + key] = max(v for v, w in vals)
            agg["sampled_seconds_worker_waiting"] = sum(
                w for row, w in queues if row["num_requests_waiting"] > 0
            )
        agg["rpc_overlap"] = concurrency(rpcs[role], a, b)
        roles[role] = agg
    client = [
        (r["start_unix_s"] + r["sent_s"], r["start_unix_s"] + r["end_s"])
        for r in ledger
    ]
    arrivals = [r["start_unix_s"] + r["scheduled_s"] for r in ledger]
    ready = [
        r["start_unix_s"] + r.get("causal_ready_s", r["scheduled_s"]) for r in ledger
    ]
    sends, ends = zip(*client)

    # Include the final completion once when splitting the trace into phases.
    def contained(t):
        return a <= t and (t < b or (b == max_end and t == b))

    max_end = max(ends)
    completed = [
        r for r, end in zip(ledger, ends) if contained(end) and r["status"] == "ok"
    ]
    output_tokens = sum(r["completion_tokens"] for r in completed)
    rpc_union = []
    for role, intervals in rpcs.items():
        for start, end in intervals:
            if start < b and end > a:
                rpc_union.extend([(max(start, a), role, 1), (min(end, b), role, -1)])
    active = collections.Counter()
    both = every = 0.0
    prev = a
    for timestamp, role, change in sorted(rpc_union):
        # The prefill workers are prefill, prefill1, ...; every other role decodes.
        prefilling = any(v > 0 for k, v in active.items() if k.startswith("prefill"))
        decoding = any(v > 0 for k, v in active.items() if not k.startswith("prefill"))
        if prefilling and decoding:
            both += timestamp - prev
        if all(active[k] > 0 for k in workers):
            every += timestamp - prev
        active[role] += change
        prev = timestamp
    return {
        "start_unix_s": a,
        "end_unix_s": b,
        "duration_s": b - a,
        "gpu_sample_count": len(data),
        "hardware_covered_seconds": coverage,
        "hardware_coverage_fraction": coverage / (b - a),
        "scheduled_arrivals": sum(map(contained, arrivals)),
        "sent_requests": sum(map(contained, sends)),
        "completed_requests": len(completed),
        "completed_requests_per_second": len(completed) / (b - a),
        "output_tokens_in_completed_requests": output_tokens,
        "completed_output_tokens_per_second": output_tokens / (b - a),
        "scheduled_minus_sent_at_start": sum(t < a for t in arrivals)
        - sum(t < a for t in sends),
        "scheduled_minus_sent_at_end": sum(t <= b for t in arrivals)
        - sum(t <= b for t in sends),
        "ready_minus_sent_at_start": sum(t < a for t in ready)
        - sum(t < a for t in sends),
        "ready_minus_sent_at_end": sum(t <= b for t in ready)
        - sum(t <= b for t in sends),
        "client_in_flight": concurrency(client, a, b),
        "roles": roles,
        "fraction_simultaneous_prefill_and_any_decode_rpc": both / (b - a),
        "fraction_all_roles_with_rpc": every / (b - a),
    }


def summarize(args):
    samples = list(jsonl(args.samples))
    ledger = list(jsonl(args.ledger))
    if not samples or not ledger or not 0 < args.trim_fraction < 0.5:
        raise ValueError(
            "need nonempty telemetry and trace records, and 0 < trim fraction < 0.5"
        )
    workers = samples[0]["workers"]
    rpcs = {}
    wanted = {
        str(r["request_id"]).partition("-")[2]: r for r in ledger if r.get("request_id")
    }
    for role in workers:
        partial = worker_spans(args.run_dir / f"{role}.log", wanted)
        rpcs[role] = [
            (d["received"], d["completed"])
            for d in partial.values()
            if "received" in d and "completed" in d
        ]
    t = [s["unix_s"] for s in samples]
    if any(b <= a for a, b in zip(t, t[1:])) or any(
        s["workers"] != workers for s in samples
    ):
        raise ValueError("changed topology or non-increasing host timestamps")
    rid = set(i for w in workers.values() for i in w["gpu_ids"])
    a = min(r["start_unix_s"] + r["sent_s"] for r in ledger)
    b = max(r["start_unix_s"] + r["end_s"] for r in ledger)
    trim = args.trim_fraction * (b - a)
    starts = sorted(r["start_unix_s"] + r["sent_s"] for r in ledger)
    ends = sorted(r["start_unix_s"] + r["end_s"] for r in ledger)
    rpc_edges = {
        role: (sorted(i[0] for i in spans), sorted(i[1] for i in spans))
        for role, spans in rpcs.items()
    }

    def active(timepoint, st, en):
        return bisect.bisect_right(st, timepoint) - bisect.bisect_right(en, timepoint)

    points = []
    with args.timeline.open("w") as out:
        for i, s in enumerate(samples):
            stamp = s["unix_s"]
            radius = s["interval_seconds"] * 0.75
            left = (
                max(stamp - radius, (t[i - 1] + stamp) / 2)
                if i
                else stamp - s["interval_seconds"] / 2
            )
            right = (
                min(stamp + radius, (t[i + 1] + stamp) / 2)
                if i + 1 < len(samples)
                else stamp + s["interval_seconds"] / 2
            )
            roles = {}
            for role, spec in workers.items():
                g = [s["gpus"][str(dev)] for dev in spec["gpu_ids"]]
                u = [x["util_pct"] for x in g]
                roles[role] = {
                    "gpu": {
                        "util_pct": statistics.mean(u),
                        "rank_spread_pct": max(u) - min(u),
                        "memory_busy_pct": statistics.mean(
                            x["memory_busy_pct"] for x in g
                        ),
                        "group_power_w": sum(x["power_w"] for x in g),
                    },
                    "gauges": s["worker_gauges"][role],
                    "in_flight_rpcs": active(stamp, *rpc_edges[role]),
                }
            p = {
                "unix_s": stamp,
                "relative_s": stamp - a,
                "left": left,
                "right": right,
                "client_in_flight": active(stamp, starts, ends),
                "unassigned_gpu_util_pct": {
                    dev: vals["util_pct"]
                    for dev, vals in s["gpus"].items()
                    if int(dev) not in rid
                },
                "roles": roles,
            }
            points.append(p)
            if left < b and right > a:
                print(json.dumps(p, separators=(",", ":")), file=out)
    ranges = {
        "request_window": (a, b),
        "ramp": (a, a + trim),
        "interior": (a + trim, b - trim),
        "drain": (b - trim, b),
    }
    report = {
        "workers": workers,
        "n_completed_worker_spans": {k: len(v) for k, v in rpcs.items()},
        "window_definition": (
            "First send through last receipt. The interior excludes the same "
            "fraction of elapsed time from each end."
        ),
        "trim_fraction_each_end": args.trim_fraction,
        "phases": {
            k: phase_report(x, y, points, ledger, rpcs) for k, (x, y) in ranges.items()
        },
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    interior = report["phases"]["interior"]
    print(
        json.dumps(
            {
                "interior_s": interior["duration_s"],
                "coverage": interior["hardware_coverage_fraction"],
                "roles": {
                    k: {
                        key: r.get(key)
                        for key in (
                            "mean_util_pct",
                            "mean_group_power_w",
                            "mean_num_requests_running",
                            "peak_num_requests_waiting",
                        )
                    }
                    for k, r in interior["roles"].items()
                },
            }
        )
    )
    return 0 if interior["hardware_coverage_fraction"] >= 0.9 else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="cmd", required=True)
    c = cmds.add_parser("capture")
    c.add_argument("output", type=Path)
    c.add_argument("--interval", type=float, default=1)
    c.add_argument(
        "--until",
        type=Path,
        help="stop after this file appears; omit for a single sample",
    )
    c.add_argument(
        "--worker",
        action="append",
        help="ROLE=SYSTEM_METRICS_PORT:HOST_GPU_IDS (comma-separated, repeat by role)",
    )
    s = cmds.add_parser("summarize")
    s.add_argument("samples", type=Path)
    s.add_argument("ledger", type=Path)
    s.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="contains ROLE.log for every --worker role",
    )
    s.add_argument("--output", type=Path, required=True)
    s.add_argument("--timeline", type=Path, required=True)
    s.add_argument("--trim-fraction", type=float, default=0.1)
    args = p.parse_args()
    return capture(args) if args.cmd == "capture" else summarize(args)


if __name__ == "__main__":
    sys.exit(main())
