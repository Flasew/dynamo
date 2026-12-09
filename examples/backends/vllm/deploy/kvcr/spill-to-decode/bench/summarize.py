#!/usr/bin/env python3
"""Print one compact block per arm of a run_arms.sh results directory."""

import json
import re
import sys
from pathlib import Path


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def last_inventory(arm):
    log = arm / "spill-hints.log"
    if not log.exists():
        return ""
    lines = [line for line in log.read_text(errors="replace").splitlines() if "summary=" in line]
    if not lines:
        return ""
    summary = lines[-1].split("summary=", 1)[1]
    summary = re.split(r" method=| request_id=", summary)[0]
    return summary.strip()


def gib(value):
    return f"{value / 2**30:.1f}G" if value else "0"


def main():
    root = Path(sys.argv[1])
    arms = [p for p in sorted(root.iterdir()) if (p / "requests.summary.json").exists() or (p / "frontend.log").exists()]
    for arm in arms:
        req = load(arm / "requests.summary.json") or {}
        tel = load(arm / "telemetry.json") or {}
        hw = load(arm / "hardware.json") or {}
        launch = load(root / f"{arm.name}-launch.json") or {}
        ttft = req.get("send_to_first_token_ms") or {}
        tp = tel.get("transfers_and_prompt_tokens") or {}
        ic = tel.get("interval_counters") or {}
        pre, dec = ic.get("prefill") or {}, ic.get("decode") or {}
        print(f"== {arm.name} (mode={launch.get('mode')}, queue_frac={launch.get('queue_frac')}, self_offload={launch.get('self_offload')}, arm_env={launch.get('arm_env')})")
        if not req:
            print("   no requests.summary.json")
            continue
        print(
            f"   requests {req.get('requests')} errors {req.get('errors')} wall {req.get('duration_s', 0):.1f}s "
            f"out_tok/s {req.get('output_tokens_per_s', 0):.1f} in_tok/s {req.get('logical_input_tokens_per_s', 0):.0f}"
        )
        print(
            "   TTFT s p50/p90/p99 "
            + "/".join(f"{ttft.get(k, 0) / 1000:.1f}" for k in ("p50", "p90", "p99"))
        )
        computed = tp.get("P_computed_prompt_tokens", 0)
        native = tp.get("P_native_prompt_tokens", 0)
        external = tp.get("P_external_prompt_tokens", 0)
        total = computed + native + external
        if total:
            print(
                f"   prefill tokens: computed {computed} ({100 * computed / total:.1f}%) gpu-hit {native} "
                f"({100 * native / total:.1f}%) loaded-from-host/peer {external} ({100 * external / total:.1f}%)"
            )
        def counter(d, key):
            return d.get(key, 0) or 0
        print(
            "   prefill kvcr: local_fill "
            + gib(counter(pre, "kvcr_transfer_bytes_total.local_fill"))
            + " remote_deliver "
            + gib(counter(pre, "kvcr_transfer_bytes_total.remote_deliver"))
            + f" ({int(counter(pre, 'kvcr_transfer_blocks_total.remote_deliver'))} blocks)"
            + " local_deliver "
            + gib(counter(pre, "kvcr_transfer_bytes_total.local_deliver"))
            + " source_write "
            + gib(counter(pre, "kvcr_transfer_bytes_total.source_write"))
        )
        print(
            "   decode  kvcr: local_fill "
            + gib(counter(dec, "kvcr_transfer_bytes_total.local_fill"))
            + " source_write "
            + gib(counter(dec, "kvcr_transfer_bytes_total.source_write"))
            + " remote_fetch "
            + gib(counter(dec, "kvcr_transfer_bytes_total.remote_fetch"))
        )
        problems = {}
        for role, d in (("P", pre), ("D", dec)):
            for key, value in d.items():
                if value and ("unserved" in key or "allocation_failure" in key or "preemptions" in key):
                    problems[f"{role}.{key.replace('kvcr_unserved_blocks_total.', 'unserved.').replace('_total', '')}"] = int(value)
        if problems:
            print("   problems: " + " ".join(f"{k}={v}" for k, v in sorted(problems.items())))
        roles = (((hw.get("phases") or {}).get("interior") or {}).get("roles")) or {}
        if roles:
            print(
                "   gpu util: "
                + " ".join(
                    f"{role} {info.get('mean_util_pct', 0):.0f}% waiting {info.get('mean_num_requests_waiting', 0):.1f}"
                    for role, info in roles.items()
                )
            )
        inv = last_inventory(arm)
        if inv:
            print("   plugin: " + inv)


if __name__ == "__main__":
    main()


def decode_rates(root):
    """Per-arm output speed after the first token, which is the decode worker's own pace."""
    import statistics
    for arm in sorted(Path(root).iterdir()):
        path = arm / "requests.jsonl"
        if not path.exists():
            continue
        rates, gens = [], []
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r.get("error") or not r.get("first_token_s") or not r.get("end_s"):
                continue
            n = r.get("completion_tokens") or 0
            dt = r["end_s"] - r["first_token_s"]
            if n > 16 and dt > 0:
                rates.append((n - 1) / dt)
                gens.append(dt)
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        ok = [r for r in rows if not r.get("error") and r.get("ttft_ms") is not None]
        def pct(values, q):
            values = sorted(values)
            return values[min(len(values) - 1, int(q * len(values)))] / 1000 if values else float("nan")
        for name, group in (("first two turns", [r for r in ok if r.get("turn_id", 0) < 2]),
                            ("later turns", [r for r in ok if r.get("turn_id", 0) >= 2])):
            t = [r["ttft_ms"] for r in group]
            print(f"   {arm.name}: TTFT {name} (n={len(t)}) p50 {pct(t, 0.5):.1f}s p90 {pct(t, 0.9):.1f}s")
        if rates:
            rates.sort()
            print(f"   {arm.name}: per-request output tok/s after first token p50 {statistics.median(rates):.1f} "
                  f"p10 {rates[len(rates)//10]:.1f}; generation time p50 {statistics.median(gens):.1f}s")


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "--decode":
    decode_rates(sys.argv[1])
