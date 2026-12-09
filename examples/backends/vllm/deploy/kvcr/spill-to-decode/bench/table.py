#!/usr/bin/env python3
"""One markdown row per arm for the runs given. Usage: table.py RUN_DIR [RUN_DIR ...]"""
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


print("| run | arm | wall s | out tok/s | TTFT p50/p90/p99 s | turns>=2 p50/p90 s | local | local TTFT p50/p90 s | "
      "computed P / D | read back | P gpu-hit | per-req out tok/s p50/p10 | busy P / D | failed |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for root in map(Path, sys.argv[1:]):
    for arm in sorted(p for p in root.iterdir() if (p / "requests.jsonl").exists()):
        rows = [json.loads(line) for line in (arm / "requests.jsonl").open()]
        done = [r for r in rows if r.get("first_token_s") is not None and r.get("end_s") is not None
                and (r["status"] == "ok" or "worker placement" in (r.get("error") or ""))]
        if not done:
            continue
        local = [r for r in done if (r.get("worker_ids") or {}).get("prefill_worker_id") is None]
        ttft = [r["ttft_ms"] / 1000 for r in done]
        later = [r["ttft_ms"] / 1000 for r in done if r["turn_id"] >= 2]
        wall = max(r["end_s"] for r in done) - min(r["sent_s"] for r in done)
        prompt = sum(r["prompt_tokens"] for r in done)
        out = sum(r["completion_tokens"] for r in done)
        speed = [(r["completion_tokens"] - 1) / (r["end_s"] - r["first_token_s"]) for r in done
                 if r["completion_tokens"] > 8 and r["end_s"] > r["first_token_s"]]
        ic = (load(arm / "telemetry.json") or {}).get("interval_counters") or {}
        pre, dec = ic.get("prefill") or {}, ic.get("decode") or {}
        hw = load(arm / "hardware.json") or {}
        roles = (((hw.get("phases") or {}).get("interior") or {}).get("roles")) or {}

        def share(d, key):
            return 100 * (d.get(f"prompt_tokens_by_source_total.{key}", 0) or 0) / prompt

        tl = [r["ttft_ms"] / 1000 for r in local]
        busy = "/".join(f"{roles.get(role, {}).get('mean_util_pct', float('nan')):.0f}%" for role in ("prefill", "decode"))
        print(f"| {root.name} | {arm.name} | {wall:.1f} | {out / wall:.1f} | "
              f"{pct(ttft, 50):.1f}/{pct(ttft, 90):.1f}/{pct(ttft, 99):.1f} | {pct(later, 50):.1f}/{pct(later, 90):.1f} | "
              f"{len(local)} | " + (f"{pct(tl, 50):.2f}/{pct(tl, 90):.2f}" if tl else "-") + " | "
              f"{share(pre, 'local_compute'):.1f}% / {share(dec, 'local_compute'):.1f}% | "
              f"{share(pre, 'external_kv_transfer'):.1f}% | {share(pre, 'local_cache_hit'):.1f}% | "
              + (f"{pct(speed, 50):.1f}/{pct(speed, 10):.1f}" if speed else "-") + f" | {busy} | {len(rows) - len(done)} |")
