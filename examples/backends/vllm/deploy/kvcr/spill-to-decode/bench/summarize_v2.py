#!/usr/bin/env python3
"""Summarise arms of a run from requests.jsonl and telemetry.json, counting requests the router
prefilled on the decode worker. Usage: summarize_v2.py RESULTS_DIR [ARM ...]"""
import json
import sys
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


def gb(value):
    return f"{(value or 0) / 1e9:.1f}G"


def main():
    root = Path(sys.argv[1])
    wanted = sys.argv[2:]
    for arm in sorted(p for p in root.iterdir() if (p / "requests.jsonl").exists()):
        if wanted and arm.name not in wanted:
            continue
        rows = [json.loads(line) for line in (arm / "requests.jsonl").open()]
        # A row the old harness flagged only for having no prefill worker still completed.
        done = [r for r in rows if r.get("first_token_s") is not None and r.get("end_s") is not None
                and (r["status"] == "ok" or "worker placement" in (r.get("error") or ""))]
        failed = len(rows) - len(done)
        local = [r for r in done if (r.get("worker_ids") or {}).get("prefill_worker_id") is None]
        ttft = [r["ttft_ms"] / 1000 for r in done]
        later = [r["ttft_ms"] / 1000 for r in done if r["turn_id"] >= 2]
        early = [r["ttft_ms"] / 1000 for r in done if r["turn_id"] < 2]
        wall = max(r["end_s"] for r in done) - min(r["sent_s"] for r in done)
        prompt = sum(r["prompt_tokens"] for r in done)
        out = sum(r["completion_tokens"] for r in done)
        speed = [(r["completion_tokens"] - 1) / (r["end_s"] - r["first_token_s"]) for r in done
                 if r["completion_tokens"] > 8 and r["end_s"] > r["first_token_s"]]
        launch = load(root / f"{arm.name}-launch.json") or {}
        tel = load(arm / "telemetry.json") or {}
        ic = tel.get("interval_counters") or {}
        pre, dec = ic.get("prefill") or {}, ic.get("decode") or {}
        hw = load(arm / "hardware.json") or {}

        def src(d, key):
            return int(d.get(f"prompt_tokens_by_source_total.{key}", 0) or 0)

        print(f"== {arm.name}  [{launch.get('mode')} frac={launch.get('queue_frac')} {launch.get('arm_env') or ''}]")
        print(f"   requests {len(done)} failed {failed} local-prefill {len(local)} | wall {wall:.1f}s | "
              f"out {out / wall:.1f} tok/s | in {prompt / wall:.0f} tok/s")
        print(f"   TTFT p50/p90/p99 {pct(ttft, 50):.1f}/{pct(ttft, 90):.1f}/{pct(ttft, 99):.1f}s | "
              f"turns>=2 p50/p90 {pct(later, 50):.1f}/{pct(later, 90):.1f}s (n={len(later)}) | "
              f"turns<2 p50/p90 {pct(early, 50):.1f}/{pct(early, 90):.1f}s")
        if local:
            tl = [r["ttft_ms"] / 1000 for r in local]
            tr = [r["ttft_ms"] / 1000 for r in done if r not in local]
            print(f"   local-prefill TTFT p50/p90/p99 {pct(tl, 50):.2f}/{pct(tl, 90):.2f}/{pct(tl, 99):.2f}s | "
                  f"via prefill p50/p90 {pct(tr, 50):.1f}/{pct(tr, 90):.1f}s (n={len(tr)})")
        if speed:
            print(f"   per-request output tok/s p50 {pct(speed, 50):.1f} p10 {pct(speed, 10):.1f}")
        if prompt and ic:
            pc, dc = src(pre, "local_compute"), src(dec, "local_compute")
            print(f"   computed: prefill {pc} ({100 * pc / prompt:.1f}%) decode {dc} ({100 * dc / prompt:.1f}%) | "
                  f"prefill read back {src(pre, 'external_kv_transfer')} ({100 * src(pre, 'external_kv_transfer') / prompt:.1f}%) "
                  f"gpu-hit {100 * src(pre, 'local_cache_hit') / prompt:.1f}% | "
                  f"decode gpu-hit {100 * src(dec, 'local_cache_hit') / prompt:.1f}% "
                  f"loaded {100 * src(dec, 'external_kv_transfer') / prompt:.1f}%")
            print(f"   kvcr bytes: read-back served by decode {gb(dec.get('kvcr_transfer_bytes_total.source_write'))} | "
                  f"decode pool writes {gb(dec.get('kvcr_transfer_bytes_total.local_fill'))} "
                  f"pool reads {gb(dec.get('kvcr_transfer_bytes_total.local_deliver'))} | "
                  f"prefill pool writes {gb(pre.get('kvcr_transfer_bytes_total.local_fill'))}")
            rd = pre.get("kvcr_duration_seconds_sum.remote_deliver.success")
            rn = pre.get("kvcr_duration_seconds_count.remote_deliver.success")
            sw = dec.get("kvcr_duration_seconds_sum.transfer.success")
            if rd and rn:
                print(f"   read-backs {int(rn)}: mean {rd / rn:.2f}s end to end" + (f", {sw / rn:.2f}s copying" if sw else ""))
            problems = {}
            for role, d in (("P", pre), ("D", dec)):
                for key, value in d.items():
                    if value and ("unserved" in key or "allocation_failure" in key or "preemptions" in key):
                        problems[f"{role}.{key.replace('kvcr_unserved_blocks_total.', 'unserved.').replace('_total', '')}"] = int(value)
            if problems:
                print("   problems: " + " ".join(f"{k}={v}" for k, v in sorted(problems.items())))
        roles = (((hw.get("phases") or {}).get("interior") or {}).get("roles")) or {}
        if roles:
            print("   gpu busy: " + " ".join(f"{role} {info.get('mean_util_pct', 0):.0f}%" for role, info in roles.items()))


if __name__ == "__main__":
    main()
