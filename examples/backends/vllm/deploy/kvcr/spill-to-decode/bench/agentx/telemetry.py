# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sample each DP0 worker and join trace receipts to prefill and decode RPCs."""

import argparse
import bisect
import collections
import concurrent.futures
import json
import math
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen

ROLES = ("prefill", "decode", "serving-decode")
COUNTERS = {
    "prompt_tokens_by_source_total": ("source",),
    "prompt_tokens_cached_by_source_total": ("source",),
    "kvcr_transfer_bytes_total": ("operation",),
    "kvcr_transfer_blocks_total": ("operation",),
    "kvcr_unserved_blocks_total": ("scope", "reason"),
    "nixl_xfer_time_seconds_sum": (),
    "nixl_xfer_time_seconds_count": (),
    "nixl_post_time_seconds_sum": (),
    "nixl_bytes_transferred_sum": (),
    "nixl_bytes_transferred_count": (),
    "kv_offload_allocation_failure_total": (),
    "kv_offload_tiering_promotion_allocation_failures_total": (),
    "kv_offload_load_bytes_total": (),
    "kv_offload_load_time_total": (),
    "kv_offload_store_bytes_total": (),
    "kv_offload_store_time_total": (),
    "kvcr_duration_seconds_sum": ("scope", "result"),
    "kvcr_duration_seconds_count": ("scope", "result"),
    "num_preemptions_total": (),
    "generation_tokens_total": (),
    "request_success_total": ("finished_reason",),
}
GAUGES = {
    "num_requests_running": (),
    "num_requests_waiting": (),
    "kv_cache_usage_perc": (),
    "kv_offload_cpu_cache_usage_perc": (),
}
METRIC = re.compile(r"^vllm:(\w+)(?:\{([^}]*)\})?\s+(\S+)(?:\s+\d+)?$")
LABEL = re.compile(r'(\w+)="((?:\\.|[^"\\])*)"')
ANSI = re.compile(r"\x1b\[[0-9;]*m")
RPC = re.compile(r"\brequest (received|completed) request_id=([\w-]+)")
WORKER = re.compile(r"\binstance_id=(\d+)")


def metric_values(body):
    metrics = {}
    engines = set()
    for line in body.splitlines():
        m = METRIC.match(line)
        if not m:
            continue
        name, label_text, raw = m.groups()
        fields = COUNTERS.get(name, GAUGES.get(name))
        if fields is None:
            continue
        labels = dict(LABEL.findall(label_text or ""))
        if "engine" in labels:
            engines.add(labels["engine"])
        if any(k not in labels for k in fields):
            continue
        key = ".".join([name, *(labels[k] for k in fields)])
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError(f"{key} is not finite")
        # This single-worker exporter can repeat a series at the same endpoint.
        metrics[key] = max(metrics.get(key, value), value)
    if len(engines) > 1 or "prompt_tokens_by_source_total.local_compute" not in metrics:
        raise ValueError(
            f"expected single-engine vLLM prompt counters, observed engines {engines}"
        )
    return metrics


def worker_names(decode_workers, prefill_workers=1):
    """The prefill workers (prefill, prefill1, ...), then the decode workers."""
    names = []
    for role, count in (("prefill", prefill_workers), ("decode", decode_workers)):
        names += [role] + [f"{role}{n}" for n in range(1, count)]
    return names


def prefill_roles(roles):
    """The prefill workers among `roles`."""
    return [role for role in roles if role.startswith("prefill")]


def sample(base_port, paired=False, decode_workers=None, prefill_workers=1):
    # Each worker's system port follows the frontend's: base+2, base+3, ...
    if decode_workers:
        roles = worker_names(decode_workers, prefill_workers)
    else:
        roles = ROLES[:2] if paired else ROLES

    def get(item):
        role, port = item
        with urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10) as r:
            return role, metric_values(r.read().decode())

    start = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(roles)) as pool:
        workers = dict(
            pool.map(get, zip(roles, range(base_port + 2, base_port + 2 + len(roles))))
        )
    return {
        "start_unix_s": start,
        "end_unix_s": time.time(),
        "roles": workers,
        "counter_families": sorted(COUNTERS),
        "metric_schema_version": 2,
    }


def capture(args):
    if bool(args.interval) != bool(args.until) or args.interval < 0:
        raise ValueError(
            "continuous capture requires a positive --interval and an --until file"
        )
    if args.interval:
        with args.output.open("x") as out:
            while not args.until.exists():
                print(
                    json.dumps(
                        sample(
                            args.base_port,
                            args.paired,
                            args.decode_workers,
                            args.prefill_workers,
                        )
                    ),
                    file=out,
                    flush=True,
                )
                time.sleep(args.interval)
    else:
        args.output.write_text(
            json.dumps(
                sample(
                    args.base_port,
                    args.paired,
                    args.decode_workers,
                    args.prefill_workers,
                ),
                indent=2,
            )
            + "\n"
        )


def deltas(before, after):
    # Older captures selected fewer metric families. Absent schemas cannot prove
    # that counters added later started from zero.
    legacy = {
        "prompt_tokens_by_source_total",
        "prompt_tokens_cached_by_source_total",
        "kvcr_transfer_bytes_total",
        "kvcr_transfer_blocks_total",
        "num_preemptions_total",
        "generation_tokens_total",
        "request_success_total",
        "kvcr_unserved_blocks_total",
    }
    measured = set(before.get("counter_families", legacy)) & set(
        after.get("counter_families", legacy)
    )
    if (
        min(
            before.get("metric_schema_version", 1),
            after.get("metric_schema_version", 1),
        )
        < 2
    ):
        # vLLM uses scope/result; v1 omitted these values on its first scrape.
        measured.difference_update(
            {
                "kvcr_duration_seconds_sum",
                "kvcr_duration_seconds_count",
                "kvcr_unserved_blocks_total",
            }
        )
    result = {}
    if set(before["roles"]) != set(after["roles"]):
        raise ValueError("worker topology changed between samples")
    for role in before["roles"]:
        a, b = before["roles"][role], after["roles"][role]
        delta = {
            k: b.get(k, 0) - a.get(k, 0)
            for k in a.keys() | b.keys()
            if k.split(".")[0] in measured
        }
        resets = [k for k, v in delta.items() if v < 0]
        if resets:
            raise ValueError(f"{role} counters decreased: {resets}")
        result[role] = delta
    return result


def transfer_summary(delta):
    def looking(role, quantity, op):
        return int(delta[role].get(f"kvcr_transfer_{quantity}_total.{op}", 0))

    # With several prefill workers the P figures are sums over them.
    def prefill(quantity, op):
        return sum(looking(role, quantity, op) for role in prefill_roles(delta))

    def prefill_tokens(source):
        key = f"prompt_tokens_by_source_total.{source}"
        return sum(int(delta[role].get(key, 0)) for role in prefill_roles(delta))

    return {
        "spill_P_to_D0_source_bytes": prefill("bytes", "source_write"),
        "spill_P_to_D0_source_blocks": prefill("blocks", "source_write"),
        "spill_D0_remote_fetch_blocks": looking("decode", "blocks", "remote_fetch"),
        "restore_D0_to_P_source_bytes": looking("decode", "bytes", "source_write"),
        "restore_D0_to_P_source_blocks": looking("decode", "blocks", "source_write"),
        "restore_P_remote_deliver_blocks": prefill("blocks", "remote_deliver"),
        "P_computed_prompt_tokens": sum(
            int(delta[role]["prompt_tokens_by_source_total.local_compute"])
            for role in prefill_roles(delta)
        ),
        "P_native_prompt_tokens": prefill_tokens("local_cache_hit"),
        "P_external_prompt_tokens": prefill_tokens("external_kv_transfer"),
    }


def jsonl(path):
    with path.open() as src:
        for line in src:
            if line.strip():
                yield json.loads(line)


def timestamp(line):
    # UCX's protocol text can precede a Dynamo log entry on the same physical line.
    stamps = re.findall(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d\d:\d\d)", line
    )
    if not stamps:
        raise ValueError(f"missing worker RPC timestamp: {line[:180]}")
    return datetime.fromisoformat(stamps[-1].replace("Z", "+00:00")).timestamp()


def worker_spans(path, wanted):
    spans = {}
    with path.open(errors="replace") as src:
        for line in src:
            if "request received" not in line and "request completed" not in line:
                continue
            line = ANSI.sub("", line)
            if ' endpoint="generate"' not in line:
                continue
            match = RPC.search(line)
            if not match or (wanted is not None and match[2] not in wanted):
                continue
            action, rid = match.groups()
            event = spans.setdefault(rid, {})
            if action in event:
                raise ValueError(f"duplicate {action} for {rid} at {path}")
            worker = int(WORKER.search(line)[1])
            if event.setdefault("worker", worker) != worker:
                raise ValueError(f"worker changed for {rid}")
            event[action] = timestamp(line[: match.start()])
    return spans


def instance_id(path):
    """The Dynamo instance ID of a worker, which its log gives with every RPC it receives."""
    with path.open(errors="replace") as src:
        for line in src:
            if "request received" in line:
                match = WORKER.search(ANSI.sub("", line))
                if match:
                    return int(match[1])
    return None


def quantiles(samples):
    if not samples:
        return {}
    values = sorted(samples)
    return {f"p{q}": values[math.ceil(q * len(values) / 100) - 1] for q in (50, 90, 99)}


def admission_occupancy(run_dir, prefill_admissions):
    """Match the observer's latest occupancy to P RPC receipt."""
    summary_file = run_dir / "managed-summary.json"
    if not summary_file.exists():
        return None
    inventory = json.loads(summary_file.read_text())
    cfg = json.loads((run_dir / "policy.json").read_text())["request_classifier"][
        "parameters"
    ]
    roles = ("prefill", "decode")
    data = {role: [] for role in roles}
    for stamp, role, seq, blocks, changes in jsonl(run_dir / "managed.jsonl"):
        if role in data:
            data[role].append((stamp, blocks))
    for events in data.values():
        events.sort()
    p_max, d_max = [cfg[role]["capacity_blocks"] for role in roles]
    p_trigger, d_ceiling = p_max - p_max // 5, d_max * 3 // 4
    counts = collections.Counter()
    observed = {role: [] for role in roles}
    for stamp in prefill_admissions:
        levels = {}
        for role, events in data.items():
            idx = bisect.bisect_right(events, (stamp, math.inf))
            levels[role] = events[idx - 1][1] if idx else 0
            observed[role].append(levels[role])
        pressured = levels["prefill"] >= p_trigger
        headroom = levels["decode"] < d_ceiling
        counts["P_pressured"] += pressured
        counts["D_below_ceiling"] += headroom
        counts["P_pressured_and_D_headroom"] += pressured and headroom
        counts["P_pressured_and_D_at_or_above_ceiling"] += pressured and not headroom
    return {
        "matched_prefill_rpcs": len(prefill_admissions),
        "P_trigger_blocks": p_trigger,
        "D_ceiling_blocks": d_ceiling,
        "by_condition": dict(counts),
        "managed_occupancy_at_entry": {
            role: quantiles(vals) for role, vals in observed.items()
        },
        "peak_observed_blocks": inventory["peak_observed_blocks"],
        "complete_from_start": inventory["complete_from_start"],
        "caveat": (
            "Worker RPC entry approximates booking time. Eligibility also depends "
            "on ancestry, carrier conflicts and pending moves."
        ),
    }


def summarize(args):
    before = json.loads((args.before or args.run_dir / "before.json").read_text())
    after = json.loads((args.after or args.run_dir / "after.json").read_text())
    if before["end_unix_s"] > after["start_unix_s"]:
        raise ValueError("counter snapshots overlap or are reversed")
    raw_delta = deltas(before, after)
    receipts = list(jsonl(args.requests))
    good = [r for r in receipts if r["status"] == "ok"]
    wanted = {}
    for r in good:
        prefix, separator, rid = str(r["request_id"]).partition("-")
        if (
            prefix not in ("chatcmpl", "cmpl")
            or not separator
            or not rid
            or rid in wanted
        ):
            raise ValueError(f"invalid or duplicate SSE ID {r['request_id']}")
        wanted[rid] = r
    spans = {
        s: worker_spans(args.run_dir / f"{s}.log", wanted) for s in before["roles"]
    }
    issues, matches = [], []
    stage_keys = (
        "prefill_rpc_ms",
        "p_receive_to_d_receive_ms",
        "serving_decode_rpc_ms",
    )
    prefills = prefill_roles(spans)
    # When each matched request entered its prefill worker.
    prefill_entry = {}
    for rid, r in wanted.items():
        # The prefill worker that ran the request, if one did.
        hops = [role for role in prefills if rid in spans[role]]
        p = spans[hops[0]][rid] if len(hops) == 1 else {}
        decode_roles = [
            role for role in spans if role not in prefills and rid in spans[role]
        ]
        d = spans[decode_roles[0]][rid] if len(decode_roles) == 1 else {}
        if any(k not in event for k in ("received", "completed") for event in (p, d)):
            issues.append(
                {
                    "request_id": rid,
                    "reason": "missing P span, or missing/ambiguous serving D span",
                }
            )
            continue
        expected = r["worker_ids"]
        if (
            p["worker"] != expected["prefill_worker_id"]
            or d["worker"] != expected["decode_worker_id"]
        ):
            issues.append(
                {"request_id": rid, "reason": "worker IDs differ from receipt"}
            )
            continue
        durations = [
            1000 * (p["completed"] - p["received"]),
            1000 * (d["received"] - p["received"]),
            1000 * (d["completed"] - d["received"]),
        ]
        if any(x < 0 for x in durations):
            issues.append(
                {"request_id": rid, "reason": "inconsistent worker timestamps"}
            )
            continue
        prefill_entry[rid] = p["received"]
        matches.append(
            {
                "request_id": rid,
                "request_key": r["request_key"],
                **dict(zip(stage_keys, durations)),
                "client_send_to_prefill_entry_ms": 1000
                * (p["received"] - (r["start_unix_s"] + r["sent_s"])),
                "client_ttft_ms": r["ttft_ms"],
                "worker_ids": expected,
                "actual_decode_role": decode_roles[0],
            }
        )
    hint_counts = collections.Counter()
    with (args.run_dir / "frontend.log").open(errors="replace") as f:
        for line in f:
            if (
                "piggybacking kv.move" not in line
                and "fetching prefill prefix from decode" not in line
            ):
                continue
            line = ANSI.sub("", line)
            if any(
                rid in wanted for rid in re.findall(r'\brequest_id="?([\w-]+)', line)
            ):
                hint_counts["move" if "piggybacking" in line else "fetch_debug"] += 1
    elapsed = (
        (max(r["end_s"] for r in receipts) - min(r["scheduled_s"] for r in receipts))
        if receipts
        else 0
    )
    result = {
        "requests": len(receipts),
        "successes": len(good),
        "matched_worker_calls": len(matches),
        "worker_join_issues": issues,
        "decode_role_counts": dict(
            collections.Counter(r["actual_decode_role"] for r in matches)
        ),
        "interval_start_unix_s": before["end_unix_s"],
        "interval_end_unix_s": after["start_unix_s"],
        "interval_counters": raw_delta,
        # Joins a receipt's prefill_worker_id and decode_worker_id to a worker's name.
        "worker_instance_ids": {
            role: instance_id(args.run_dir / f"{role}.log") for role in before["roles"]
        },
        "worker_transfer_rates": {
            role: {
                name: {
                    "bytes": data.get(byt),
                    "summed_operation_seconds": data.get(sec),
                    "effective_GB_per_s": data[byt] / data[sec] / 1e9
                    if data.get(sec, 0) > 0 and byt in data
                    else None,
                }
                for name, byt, sec in [
                    (
                        "nixl_handoff",
                        "nixl_bytes_transferred_sum",
                        "nixl_xfer_time_seconds_sum",
                    ),
                    (
                        "offload_read_to_gpu",
                        "kv_offload_load_bytes_total",
                        "kv_offload_load_time_total",
                    ),
                    (
                        "offload_write_from_gpu",
                        "kv_offload_store_bytes_total",
                        "kv_offload_store_time_total",
                    ),
                    (
                        "kvcr_source_transfer",
                        "kvcr_transfer_bytes_total.source_write",
                        "kvcr_duration_seconds_sum.transfer.success",
                    ),
                ]
            }
            for role, data in raw_delta.items()
        },
        "transfers_and_prompt_tokens": transfer_summary(raw_delta),
        "matched_frontend_hint_logs": dict(hint_counts),
        "client": {
            "trace_elapsed_s": elapsed,
            "output_tokens": sum(r["completion_tokens"] for r in good),
            "cached_prompt_tokens": sum(r.get("cached_tokens") or 0 for r in good),
            "prompt_tokens": sum(r["prompt_tokens"] for r in good),
            "ttft_ms": quantiles([r["ttft_ms"] for r in good]),
            "scheduled_ttft_ms": quantiles([r["scheduled_ttft_ms"] for r in good]),
            "e2e_ms": quantiles([1000 * (r["end_s"] - r["sent_s"]) for r in good]),
            "arrival_lag_ms": quantiles(
                [1000 * (r["sent_s"] - r["scheduled_s"]) for r in good]
            ),
            "output_tokens_per_second": sum(r["completion_tokens"] for r in good)
            / elapsed
            if elapsed
            else None,
        },
        "worker_stage_ms": {k: quantiles([x[k] for x in matches]) for k in stage_keys},
        "joined_requests": matches,
    }
    outside = [
        r["request_key"]
        for r in receipts
        if r["start_unix_s"] + r["sent_s"] < before["end_unix_s"]
        or r["start_unix_s"] + r["end_s"] > after["start_unix_s"]
    ]
    result["requests_outside_counter_window"] = outside
    if (args.run_dir / "managed-summary.json").exists() and receipts:
        first_send = min(r["start_unix_s"] + r["sent_s"] for r in receipts)
        last_end = max(r["start_unix_s"] + r["end_s"] for r in receipts)
        all_prefill = worker_spans(args.run_dir / "prefill.log", None)
        result["occupancy_at_all_prefill_rpc_entries_in_client_window"] = (
            admission_occupancy(
                args.run_dir,
                [
                    s["received"]
                    for s in all_prefill.values()
                    if first_send <= s.get("received", 0) <= last_end
                ],
            )
        )

    result["occupancy_at_matched_prefill_rpc_entry"] = admission_occupancy(
        args.run_dir, [prefill_entry[r["request_id"]] for r in matches]
    )

    result["client"]["causal_delay_ms"] = quantiles(
        [
            1000 * (r["causal_ready_s"] - r["scheduled_s"])
            for r in good
            if "causal_ready_s" in r
        ]
    )
    result["client"]["concurrency_delay_ms"] = quantiles(
        [
            1000 * (r["sent_s"] - r["causal_ready_s"])
            for r in good
            if "causal_ready_s" in r
        ]
    )
    result["worker_stage_ms"]["client_send_to_prefill_entry_ms"] = quantiles(
        [r["client_send_to_prefill_entry_ms"] for r in matches]
    )
    if args.samples:
        samples = [
            s
            for s in jsonl(args.samples)
            if before["end_unix_s"] <= s["start_unix_s"]
            and s["end_unix_s"] <= after["start_unix_s"]
        ]
        result["sample_count"] = len(samples)
        points = [before, *samples, after]
        result["transfer_intervals"] = [
            {
                "start_unix_s": a["end_unix_s"],
                "end_unix_s": b["end_unix_s"],
                **transfer_summary(deltas(a, b)),
            }
            for a, b in zip(points, points[1:])
        ]
        result["sampled_gauge_max"] = {
            role: {
                k: max(s["roles"][role][k] for s in samples if k in s["roles"][role])
                for k in GAUGES
                if any(k in s["roles"][role] for s in samples)
            }
            for role in before["roles"]
        }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k
                in (
                    "requests",
                    "successes",
                    "matched_worker_calls",
                    "transfers_and_prompt_tokens",
                    "client",
                )
            }
        )
    )
    return int(bool(issues or outside or not receipts or not good))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cmd = cli.add_subparsers(dest="command", required=True)
    c = cmd.add_parser("capture")
    c.add_argument("output", type=Path)
    c.add_argument("--base-port", type=int, default=29900)
    c.add_argument(
        "--paired", action="store_true", help="one P and one D, system ports base+2/+3"
    )
    c.add_argument(
        "--decode-workers",
        type=int,
        help="the --prefill-workers P (default one), then this many D (decode, "
        "decode1, ...), system ports from base+2",
    )
    c.add_argument(
        "--prefill-workers",
        type=int,
        default=1,
        help="this many P (prefill, prefill1, ...) before the D; needs "
        "--decode-workers",
    )
    c.add_argument("--interval", type=float, default=0)
    c.add_argument("--until", type=Path)
    s = cmd.add_parser("summarize")
    s.add_argument("run_dir", type=Path)
    s.add_argument("requests", type=Path)
    s.add_argument("--output", required=True, type=Path)
    s.add_argument("--before", type=Path)
    s.add_argument("--after", type=Path)
    s.add_argument("--samples", type=Path)
    args = cli.parse_args()
    if args.command == "capture":
        if args.prefill_workers < 1:
            cli.error("--prefill-workers must be at least 1")
        # --paired and the default name the second worker decode, which it is not here.
        if args.prefill_workers > 1 and not args.decode_workers:
            cli.error("--prefill-workers above 1 needs --decode-workers")
    return capture(args) if args.command == "capture" else summarize(args)


if __name__ == "__main__":
    sys.exit(main())
