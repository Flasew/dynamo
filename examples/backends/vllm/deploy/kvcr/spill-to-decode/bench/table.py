#!/usr/bin/env python3
"""One markdown row per arm for the runs given. Usage: table.py RUN_DIR [RUN_DIR ...]

For an arm with several prefill or decode workers the P or D columns are sums over them, "busy"
lists every worker, and a further table has one row per worker of that role.
"""
import json
import sys
from collections import Counter
from pathlib import Path


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None


def pct(values, p):
    values = sorted(values)
    if not values:
        return float("nan")
    return values[min(len(values) - 1, int(round(p / 100 * (len(values) - 1))))]


def total(counters):
    """Counters summed over workers."""
    out = Counter()
    for one in counters:
        for key, value in one.items():
            out[key] += value or 0
    return dict(out)


def decode_id(row):
    return (row.get("worker_ids") or {}).get("decode_worker_id")


def prefill_id(row):
    return (row.get("worker_ids") or {}).get("prefill_worker_id")


def moved_turns(done, worker_id):
    """The request keys of turns served by another worker than the previous turn of their
    session, and how many turns have a previous turn."""
    sessions = {}
    for r in sorted(done, key=lambda r: (r["turn_id"], r["sent_s"])):
        sessions.setdefault(r["session_id"], []).append(r)
    pairs = [(a, b) for turns in sessions.values() for a, b in zip(turns, turns[1:])]
    return {b["request_key"] for a, b in pairs if worker_id(a) != worker_id(b)}, len(pairs)


# Rows of the further tables: one per prefill or decode worker of an arm that ran several.
prefill_rows = []
decode_rows = []
print("| run | arm | wall s | out tok/s | TTFT p50/p90/p99 s | turns>=2 p50/p90 s | local | local TTFT p50/p90 s | "
      "computed P / D | read back | P gpu-hit | per-req out tok/s p50/p10 | busy P / D | failed | "
      "P own host / fetched | D fetched | from schedule: turns>=2 p50/p90 s, sent late p90 s |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for root in map(Path, sys.argv[1:]):
    for arm in sorted(p for p in root.iterdir() if (p / "requests.jsonl").exists()):
        rows = [json.loads(line) for line in (arm / "requests.jsonl").open()]
        done = [r for r in rows if r.get("first_token_s") is not None and r.get("end_s") is not None
                and (r["status"] == "ok" or "worker placement" in (r.get("error") or ""))]
        if not done:
            continue
        local = [r for r in done if prefill_id(r) is None]
        ttft = [r["ttft_ms"] / 1000 for r in done]
        later = [r["ttft_ms"] / 1000 for r in done if r["turn_id"] >= 2]
        wall = max(r["end_s"] for r in done) - min(r["sent_s"] for r in done)
        prompt = sum(r["prompt_tokens"] for r in done)
        out = sum(r["completion_tokens"] for r in done)
        speed = [(r["completion_tokens"] - 1) / (r["end_s"] - r["first_token_s"]) for r in done
                 if r["completion_tokens"] > 8 and r["end_s"] > r["first_token_s"]]
        tel = load(arm / "telemetry.json") or {}
        ic = tel.get("interval_counters") or {}
        # The arm's workers of each role: prefill or decode, then prefill1, ... or decode1, ...
        # if it ran several.
        settings = (load(root / f"{arm.name}-launch.json") or {}).get("settings") or {}
        pnames = ["prefill"] + [f"prefill{n}" for n in range(1, int(settings.get("PREFILL_WORKERS") or 1))]
        # telemetry.json's counters name the prefill workers too, which covers a launch file
        # that is missing or lacks PREFILL_WORKERS.
        counted = sorted((int(name[7:] or 0), name) for name in ic
                         if name == "prefill" or (name.startswith("prefill") and name[7:].isdigit()))
        if len(counted) > len(pnames):
            pnames = [name for _, name in counted]
        prefills = [ic.get(name) or {} for name in pnames]
        pre = prefills[0] if len(pnames) == 1 else total(prefills)
        names = ["decode"] + [f"decode{n}" for n in range(1, int(settings.get("DECODE_WORKERS") or 1))]
        decodes = [ic.get(name) or {} for name in names]
        dec = decodes[0] if len(names) == 1 else total(decodes)
        hw = load(arm / "hardware.json") or {}
        roles = (((hw.get("phases") or {}).get("interior") or {}).get("roles")) or {}

        def share(d, key):
            return 100 * (d.get(f"prompt_tokens_by_source_total.{key}", 0) or 0) / prompt

        def reused(d, key):
            return 100 * (d.get(f"prompt_tokens_cached_by_source_total.{key}", 0) or 0) / prompt

        # A paced replay sends a request late when its session's earlier turn was late.
        paced = "-"
        if any(r.get("time_scale") for r in done):
            sl = [r["scheduled_ttft_ms"] / 1000 for r in done if r["turn_id"] >= 2]
            lag = [r["sent_s"] - r["scheduled_s"] for r in done]
            paced = f"{pct(sl, 50):.1f}/{pct(sl, 90):.1f}, {pct(lag, 90):.1f}"
        tl = [r["ttft_ms"] / 1000 for r in local]
        busy = "/".join(f"{roles.get(role, {}).get('mean_util_pct', float('nan')):.0f}%" for role in pnames + names)
        print(f"| {root.name} | {arm.name} | {wall:.1f} | {out / wall:.1f} | "
              f"{pct(ttft, 50):.1f}/{pct(ttft, 90):.1f}/{pct(ttft, 99):.1f} | {pct(later, 50):.1f}/{pct(later, 90):.1f} | "
              f"{len(local)} | " + (f"{pct(tl, 50):.2f}/{pct(tl, 90):.2f}" if tl else "-") + " | "
              f"{share(pre, 'local_compute'):.1f}% / {share(dec, 'local_compute'):.1f}% | "
              f"{share(pre, 'external_kv_transfer'):.1f}% | {share(pre, 'local_cache_hit'):.1f}% | "
              + (f"{pct(speed, 50):.1f}/{pct(speed, 10):.1f}" if speed else "-") + f" | {busy} | {len(rows) - len(done)} | "
              f"{reused(pre, 'host'):.1f}% / {reused(pre, 'external_unspecified'):.1f}% | "
              f"{reused(dec, 'external_unspecified'):.1f}% | {paced} |")
        # telemetry.json names the worker behind each worker ID in the receipts.
        ids = tel.get("worker_instance_ids") or {}
        if len(pnames) > 1:
            # Hop turns served by another prefill worker than their session's previous hop turn.
            hops = [r for r in done if prefill_id(r) is not None]
            moved, followers = moved_turns(hops, prefill_id)
            for name, d in zip(pnames, prefills):
                served = "? | ?"
                if ids.get(name) is not None:
                    mine = [r for r in hops if prefill_id(r) == ids[name]]
                    served = f"{len(mine)} | {sum(r['request_key'] in moved for r in mine)}"
                prefill_rows.append(
                    f"| {root.name} | {arm.name} | {name} | {served} | {share(d, 'local_compute'):.1f}% | "
                    f"{reused(d, 'host'):.1f}% | {reused(d, 'external_unspecified'):.1f}% | "
                    f"{roles.get(name, {}).get('mean_util_pct', float('nan')):.0f}% |")
            prefill_rows.append(
                f"| {root.name} | {arm.name} | all {len(pnames)} | {len(hops)} | {len(moved)} of {followers} | "
                f"{share(pre, 'local_compute'):.1f}% | {reused(pre, 'host'):.1f}% | "
                f"{reused(pre, 'external_unspecified'):.1f}% | - |")
        if len(names) > 1:
            # Turns served by another decode worker than the previous turn of their session.
            moved, followers = moved_turns(done, decode_id)
            for name, d in zip(names, decodes):
                served = "? | ? | ?"
                if ids.get(name) is not None:
                    mine = [r for r in done if decode_id(r) == ids[name]]
                    here = sum((r.get("worker_ids") or {}).get("prefill_worker_id") is None for r in mine)
                    served = f"{len(mine)} | {here} | {sum(r['request_key'] in moved for r in mine)}"
                decode_rows.append(
                    f"| {root.name} | {arm.name} | {name} | {served} | {share(d, 'local_compute'):.1f}% | "
                    f"{share(d, 'local_cache_hit'):.1f}% | {reused(d, 'external_unspecified'):.1f}% | "
                    f"{roles.get(name, {}).get('mean_util_pct', float('nan')):.0f}% |")
            decode_rows.append(
                f"| {root.name} | {arm.name} | all {len(names)} | {len(done)} | {len(local)} | "
                f"{len(moved)} of {followers} | {share(dec, 'local_compute'):.1f}% | "
                f"{share(dec, 'local_cache_hit'):.1f}% | {reused(dec, 'external_unspecified'):.1f}% | - |")
if prefill_rows:
    print()
    print("| run | arm | prefill worker | requests | hop turns from another prefill worker | computed | "
          "own host | fetched | busy |")
    print("|---|---|---|---|---|---|---|---|---|")
    print("\n".join(prefill_rows))
if decode_rows:
    print()
    print("| run | arm | decode worker | requests | local | turns from another decode worker | computed | "
          "gpu-hit | fetched | busy |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    print("\n".join(decode_rows))
