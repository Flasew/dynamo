#!/usr/bin/env python3
"""Summarise arms of a run from requests.jsonl and telemetry.json, counting requests the router
prefilled on the decode worker. With several prefill or decode workers the figures of that role
are their sum, and one more line is printed per worker of it. With several prefill workers the
fetches of both roles are on one line, because a prefill worker can fetch from another.
Usage: summarize_v2.py RESULTS_DIR [ARM ...]"""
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


def gb(value):
    return f"{(value or 0) / 1e9:.1f}G"


def worker_names(launch, role):
    """The arm's workers of a role, such as decode, then decode1, decode2, ... if it ran several."""
    count = int((launch.get("settings") or {}).get(f"{role.upper()}_WORKERS") or 1)
    return [role] + [f"{role}{n}" for n in range(1, count)]


def prefill_names(launch, counters):
    """The arm's prefill workers: prefill, then prefill1, prefill2, ... if it ran several.
    telemetry.json's counters name them too, which covers a launch file that is missing or
    lacks PREFILL_WORKERS."""
    names = worker_names(launch, "prefill")
    counted = sorted((int(name[7:] or 0), name) for name in counters
                     if name == "prefill" or (name.startswith("prefill") and name[7:].isdigit()))
    return [name for _, name in counted] if len(counted) > len(names) else names


def total(counters):
    """Counters summed over workers."""
    out = Counter()
    for one in counters:
        for key, value in one.items():
            out[key] += value or 0
    return dict(sorted(out.items()))


def decode_id(row):
    return (row.get("worker_ids") or {}).get("decode_worker_id")


def prefill_id(row):
    return (row.get("worker_ids") or {}).get("prefill_worker_id")


def moved_turns(done, worker_id=decode_id):
    """The request keys of turns served by another worker than the previous turn of their
    session, and how many turns have a previous turn. `worker_id` gives the worker of a turn:
    its decode worker, or its prefill worker when `done` holds only turns that had one."""
    sessions = {}
    for r in sorted(done, key=lambda r: (r["turn_id"], r["sent_s"])):
        sessions.setdefault(r["session_id"], []).append(r)
    pairs = [(a, b) for rows in sessions.values() for a, b in zip(rows, rows[1:])]
    return {b["request_key"] for a, b in pairs if worker_id(a) != worker_id(b)}, len(pairs)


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
        local = [r for r in done if prefill_id(r) is None]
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
        # With several workers of a role its figures below are sums over them.
        pnames = prefill_names(launch, ic)
        prefills = [ic.get(name) or {} for name in pnames]
        pre = prefills[0] if len(pnames) == 1 else total(prefills)
        names = worker_names(launch, "decode")
        decodes = [ic.get(name) or {} for name in names]
        dec = decodes[0] if len(names) == 1 else total(decodes)
        hw = load(arm / "hardware.json") or {}

        def src(d, key):
            return int(d.get(f"prompt_tokens_by_source_total.{key}", 0) or 0)

        print(f"== {arm.name}  [{launch.get('mode')} frac={launch.get('queue_frac')} {launch.get('arm_env') or ''}]")
        print(f"   requests {len(done)} failed {failed} local-prefill {len(local)} | wall {wall:.1f}s | "
              f"out {out / wall:.1f} tok/s | in {prompt / wall:.0f} tok/s")
        print(f"   TTFT p50/p90/p99 {pct(ttft, 50):.1f}/{pct(ttft, 90):.1f}/{pct(ttft, 99):.1f}s | "
              f"turns>=2 p50/p90 {pct(later, 50):.1f}/{pct(later, 90):.1f}s (n={len(later)}) | "
              f"turns<2 p50/p90/p99 {pct(early, 50):.1f}/{pct(early, 90):.1f}/{pct(early, 99):.1f}s")
        if any(r.get("time_scale") for r in done):
            # Paced replay: a request held back because its session's earlier turn was late is
            # sent late, and time from send hides that. Count from the scheduled time too.
            st = [r["scheduled_ttft_ms"] / 1000 for r in done]
            sl = [r["scheduled_ttft_ms"] / 1000 for r in done if r["turn_id"] >= 2]
            lag = [r["sent_s"] - r["scheduled_s"] for r in done]
            print(f"   from schedule: TTFT p50/p90/p99 {pct(st, 50):.1f}/{pct(st, 90):.1f}/{pct(st, 99):.1f}s | "
                  f"turns>=2 p50/p90/p99 {pct(sl, 50):.1f}/{pct(sl, 90):.1f}/{pct(sl, 99):.1f}s | "
                  f"sent late by p50/p90/max {pct(lag, 50):.1f}/{pct(lag, 90):.1f}/{max(lag):.1f}s")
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
            def reused(d, key):
                return 100 * int(d.get(f"prompt_tokens_cached_by_source_total.{key}", 0) or 0) / prompt

            # Where reused prompt tokens came from. "fetched" is everything that arrived through
            # KVCR: a peer fetch, and in arms with pools also the worker's own pool.
            print(f"   reused: prefill gpu {reused(pre, 'device'):.1f}% own host {reused(pre, 'host'):.1f}% "
                  f"fetched {reused(pre, 'external_unspecified'):.1f}% | decode gpu {reused(dec, 'device'):.1f}% "
                  f"own host {reused(dec, 'host'):.1f}% handoff {reused(dec, 'p2p'):.1f}% "
                  f"fetched {reused(dec, 'external_unspecified'):.1f}%")
            for name, dst in (("prefill", pre), ("decode", dec)):
                ops = {k.rsplit(".", 1)[1]: int(v) for k, v in dst.items()
                       if k.startswith("kvcr_duration_seconds_count.remote_deliver.") and v}
                blocks = int(dst.get("kvcr_transfer_blocks_total.remote_deliver", 0) or 0)
                if ops or blocks:
                    print(f"   {name} fetch operations {ops} blocks {blocks}")
            threshold = (launch.get("settings") or {}).get("LOCAL_PREFILL_TOKENS")
            if local and threshold:
                # A request prefilled on decode that found less cached than the router counted on.
                over = [r["prompt_tokens"] - (r.get("cached_tokens") or 0) for r in local]
                over = [n for n in over if n >= int(threshold)]
                if over:
                    print(f"   prefilled on decode but computed {threshold} tokens or more: {len(over)} requests, most {max(over)}")
            # What each worker's KVCR did, in blocks, from its own counters: deposited into its
            # pool, received into its pool from peers (moves and prefetches), read back out of
            # its pool, fetched from peers into its host tier, and sent to peers.
            for worker, counters in ic.items():
                moved = {name: int(counters.get(f"kvcr_transfer_blocks_total.{key}", 0) or 0)
                         for name, key in (("deposited", "local_fill"), ("received", "remote_fetch"),
                                           ("read", "local_deliver"), ("fetched", "remote_deliver"),
                                           ("sent", "source_write"))}
                if any(moved.values()):
                    print(f"   {worker} pool blocks: " + " ".join(f"{k} {v}" for k, v in moved.items()))
            # With several prefill workers one of them can fetch from another, so what the decode
            # workers sent did not all go to prefill, and the per-worker lines say what each sent.
            sent = "read-back served by decode" if len(pnames) == 1 else "decode sent to other workers"
            print(f"   kvcr bytes: {sent} {gb(dec.get('kvcr_transfer_bytes_total.source_write'))} | "
                  f"decode pool writes {gb(dec.get('kvcr_transfer_bytes_total.local_fill'))} "
                  f"pool reads {gb(dec.get('kvcr_transfer_bytes_total.local_deliver'))} | "
                  f"prefill pool writes {gb(pre.get('kvcr_transfer_bytes_total.local_fill'))}")
            rd = pre.get("kvcr_duration_seconds_sum.remote_deliver.success")
            rn = pre.get("kvcr_duration_seconds_count.remote_deliver.success")
            sw = dec.get("kvcr_duration_seconds_sum.transfer.success")
            # The other direction: the decode worker fetching from the prefill worker.
            dd = dec.get("kvcr_duration_seconds_sum.remote_deliver.success")
            dn = dec.get("kvcr_duration_seconds_count.remote_deliver.success")
            pw = pre.get("kvcr_duration_seconds_sum.transfer.success")
            if len(pnames) > 1:
                # The counters do not say which role served a fetch, so the two directions
                # cannot be told apart: every fetch against every worker's copying time.
                fetches = (rn or 0) + (dn or 0)
                copying = (sw or 0) + (pw or 0)
                if fetches:
                    print(f"   fetches {int(fetches)}: mean {((rd or 0) + (dd or 0)) / fetches:.2f}s end to end"
                          + (f", {copying / fetches:.2f}s copying" if copying else ""))
            else:
                if rd and rn:
                    print(f"   read-backs {int(rn)}: mean {rd / rn:.2f}s end to end" + (f", {sw / rn:.2f}s copying" if sw else ""))
                if dd and dn:
                    print(f"   decode fetches {int(dn)}: mean {dd / dn:.2f}s end to end" + (f", {pw / dn:.2f}s copying" if pw else "")
                          + f" | served by prefill {gb(pre.get('kvcr_transfer_bytes_total.source_write'))}")
            problems = {}
            # P, D and, for further workers, P1, P2, ... and D1, D2, ...
            for role, d in ([("P" + name[7:], d) for name, d in zip(pnames, prefills)]
                            + [("D" + name[6:], d) for name, d in zip(names, decodes)]):
                for key, value in d.items():
                    if value and ("unserved" in key or "allocation_failure" in key or "preemptions" in key):
                        problems[f"{role}.{key.replace('kvcr_unserved_blocks_total.', 'unserved.').replace('_total', '')}"] = int(value)
            if problems:
                print("   problems: " + " ".join(f"{k}={v}" for k, v in sorted(problems.items())))
        roles = (((hw.get("phases") or {}).get("interior") or {}).get("roles")) or {}
        if roles:
            print("   gpu busy: " + " ".join(f"{role} {info.get('mean_util_pct', 0):.0f}%" for role, info in roles.items()))
        if len(pnames) > 1:
            # Only turns that took the prefill hop have a prefill worker.
            moved, followers = moved_turns([r for r in done if prefill_id(r) is not None], prefill_id)
            print(f"   prefill workers {len(pnames)}; the prefill figures above are their sum | hop turns on another "
                  f"prefill worker than their session's previous hop turn: {len(moved)} of {followers}")
            ids = tel.get("worker_instance_ids") or {}
            for name, d in zip(pnames, prefills):
                line = f"   {name}: "
                if ids.get(name) is None:
                    line += "requests unknown (no worker ID in telemetry.json)"
                else:
                    mine = [r for r in done if prefill_id(r) == ids[name]]
                    line += (f"requests {len(mine)} "
                             f"from another prefill worker {sum(r['request_key'] in moved for r in mine)}")
                if prompt and d:
                    host = int(d.get("prompt_tokens_cached_by_source_total.host", 0) or 0)
                    fetched = int(d.get("prompt_tokens_cached_by_source_total.external_unspecified", 0) or 0)
                    line += (f" | computed {src(d, 'local_compute')} ({100 * src(d, 'local_compute') / prompt:.1f}%) "
                             f"own host {host} ({100 * host / prompt:.1f}%) "
                             f"fetched {fetched} ({100 * fetched / prompt:.1f}%) "
                             f"| sent to other workers {gb(d.get('kvcr_transfer_bytes_total.source_write'))}")
                if name in roles:
                    line += f" | gpu busy {roles[name].get('mean_util_pct', 0):.0f}%"
                print(line)
            if not ids:
                served = Counter(prefill_id(r) for r in done if prefill_id(r) is not None)
                print("   requests by prefill worker ID: " + " ".join(f"{k}={v}" for k, v in served.most_common()))
        if len(names) > 1:
            moved, followers = moved_turns(done)
            print(f"   decode workers {len(names)}; the decode figures above are their sum | turns on another "
                  f"decode worker than their session's previous turn: {len(moved)} of {followers}")
            # telemetry.json names the worker behind each worker ID in the receipts.
            ids = tel.get("worker_instance_ids") or {}
            for name, d in zip(names, decodes):
                line = f"   {name}: "
                if ids.get(name) is None:
                    line += "requests unknown (no worker ID in telemetry.json)"
                else:
                    mine = [r for r in done if decode_id(r) == ids[name]]
                    here = sum((r.get("worker_ids") or {}).get("prefill_worker_id") is None for r in mine)
                    line += (f"requests {len(mine)} local-prefill {here} "
                             f"from another decode worker {sum(r['request_key'] in moved for r in mine)}")
                if prompt and d:
                    fetched = int(d.get("prompt_tokens_cached_by_source_total.external_unspecified", 0) or 0)
                    line += (f" | computed {src(d, 'local_compute')} ({100 * src(d, 'local_compute') / prompt:.1f}%) "
                             f"gpu-hit {src(d, 'local_cache_hit')} ({100 * src(d, 'local_cache_hit') / prompt:.1f}%) "
                             f"fetched {fetched} ({100 * fetched / prompt:.1f}%) "
                             f"| sent to other workers {gb(d.get('kvcr_transfer_bytes_total.source_write'))}")
                if name in roles:
                    line += f" | gpu busy {roles[name].get('mean_util_pct', 0):.0f}%"
                print(line)
            if not ids:
                served = Counter(decode_id(r) for r in done)
                print("   requests by decode worker ID: " + " ".join(f"{k}={v}" for k, v in served.most_common()))


if __name__ == "__main__":
    main()
