#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One table for the policies compared by compare-policies.sh: results and KV hints per run.

Usage: policy_table.py [--title TEXT] [--kv-bytes-per-token N] "NAME=ARM_DIR" ...

NAME is the row's name (a policy, in plain words) and ARM_DIR a results directory written by
run_arms.sh for one arm. Give the same NAME again for a repeated run: each run is a row.
Output is GitHub-flavoured markdown on stdout. Reads only; standard library only.

What is read, per arm directory:
  requests.jsonl          one line per request, written by the replay client
  requests.summary.json   what the replay client said as an agent harness, if it did
  telemetry.json          interval_counters.<worker>.*: each worker's counters over the run
                          (after.json minus before.json if telemetry.json is missing)
  ../<arm>-launch.json    the arm's settings: queue, host tiers and pool slots
  spill-hints.log         the router plugin's log lines (frontend.log if it is missing)

Sent is what the router plugin logged. Served is what the workers' KVCR counted, which needs
KVCR_TELEMETRY=1 (run_arms.sh sets it). The workers count no invalidations, so those are
"confirmed" by the plugin, from the workers' KV events.

The harness column is there when a client spoke as an agent harness: what it said in request
headers, from its summary, and what the plugin did with it, from the plugin's last
`sessions` line and, for a plugin that asks a host tier for leases, its last `leases` line.
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

GIB = 2**30
NA = "n/a"
ANSI = re.compile(r"\x1b\[[0-9;]*m")
HINT = re.compile(r"kvcr-peer-fetch hint\b.*?\bbooked=(\S+) source=(\S+) fetch_blocks=(\d+) added_blocks=(\d+)")
TRANSFERS = re.compile(
    r"kvcr-peer-fetch transfers\b.*?\bbooked=(\S+) move_blocks=(\d+) prefetch_blocks=(\d+) invalidate_blocks=(\d+)"
)
SUMMARY = re.compile(r"\bsummary=(.*?)(?: method=|$)")
SESSIONS = re.compile(r"kvcr-peer-fetch sessions\b.*?\bsessions=(.*?)(?: method=|$)")
LEASES = re.compile(r"kvcr-peer-fetch leases\b.*?\bleases=(.*?)(?: method=|$)")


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


def role_workers(settings, counters, role):
    """The arm's workers of a role: prefill, then prefill1, prefill2, ... (or decode, ...).
    The counters name them too, which covers a launch file that is missing."""
    count = int(settings.get(f"{role.upper()}_WORKERS") or 1)
    names = [role] + [f"{role}{n}" for n in range(1, count)]
    counted = sorted((int(name[len(role):] or 0), name) for name in counters
                     if name == role or (name.startswith(role) and name[len(role):].isdigit()))
    return [name for _, name in counted] if len(counted) > len(names) else names


def outcomes(counters, scope):
    """How many KVCR operations of a scope ended with each result."""
    prefix = f"kvcr_duration_seconds_count.{scope}."
    return {key[len(prefix):]: int(value) for key, value in counters.items()
            if key.startswith(prefix) and value}


def blocks(counters, operation):
    return int(counters.get(f"kvcr_transfer_blocks_total.{operation}", 0) or 0)


def interval_counters(arm, notes):
    """Each worker's counters over the run."""
    counters = (load(arm / "telemetry.json") or {}).get("interval_counters")
    if counters:
        return counters
    before = (load(arm / "before.json") or {}).get("roles") or {}
    after = (load(arm / "after.json") or {}).get("roles") or {}
    if before and after:
        notes.append("telemetry.json is missing; counters are after.json minus before.json")
        return {name: {key: (after[name].get(key) or 0) - (before.get(name, {}).get(key) or 0)
                       for key in after[name]} for name in after}
    notes.append("no worker counters (telemetry.json, after.json): what the workers served is unknown")
    return {}


def plugin_log(arm, notes):
    """What the router plugin sent, from its log lines, and its counters of what a harness
    said, which are there when its parameters listen to one. (None, None) if the arm ran no
    plugin."""
    path = arm / "spill-hints.log"
    if path.exists():
        lines = path.read_text(errors="replace").splitlines()
    elif (arm / "frontend.log").exists():
        # run_arms.sh cuts spill-hints.log out of frontend.log like this when the arm ends.
        with (arm / "frontend.log").open(errors="replace") as source:
            lines = [ANSI.sub("", line.rstrip("\n")) for line in source if "kvcr-peer-fetch" in line]
        if lines:
            notes.append("spill-hints.log is missing; the plugin's lines were read from frontend.log")
    else:
        return None, None
    lines = [line for line in lines if "kvcr-peer-fetch" in line]
    if not lines:
        return None, None
    sent = Counter()
    last = {}
    heard = None
    leased = None
    for line in lines:
        match = SESSIONS.search(line)
        if match:
            # Running counters as well: the last line has the totals.
            heard = {key: int(value) for key, value in re.findall(r"([a-z_]+) (\d+)", match[1])}
            continue
        match = LEASES.search(line)
        if match:
            # The same for the leases a host tier was asked for.
            leased = {key: int(value) for key, value in re.findall(r"([a-z_]+) (\d+)", match[1])}
            continue
        match = HINT.search(line)
        if match:
            sent["fetch_hints"] += 1
            sent["fetch_insurance_only"] += int(match[4]) == 0
            sent["fetch_blocks_to_add"] += int(match[4])
        match = TRANSFERS.search(line)
        if match:
            sent["move_blocks"] += int(match[2])
            sent["prefetch_blocks"] += int(match[3])
            sent["invalidate_blocks"] += int(match[4])
        match = SUMMARY.search(line)
        if match and " | " in match[1]:
            # The plugin's own running counters; the last line has the totals.
            last = {key: int(value) for key, value in
                    re.findall(r"([a-z_]+) (\d+)", match[1].split(" | ", 1)[1])}
    for key in ("move_hints", "prefetch_hints", "invalidate_hints", "confirmed", "expired"):
        sent[key] = last.get(key, 0)
    for kind, key in (("move", "moved_blocks"), ("prefetch", "prefetch_blocks"), ("invalidate", "invalidated_blocks")):
        if last and last.get(key, 0) != sent[f"{kind}_blocks"]:
            notes.append(f"{kind}: {sent[f'{kind}_blocks']} blocks in the plugin's log lines, "
                         f"{last.get(key, 0)} in its last counter line")
    if leased is not None:
        heard = dict(heard or {}, leases=leased)
    return sent, heard


def harness_said(arm, notes):
    """What the arm's replay client said as an agent harness, in words, or None if it said
    nothing. From the client's summary."""
    summary = load(arm / "requests.summary.json") or {}
    exact = summary.get("harness_hints")
    if not exact:
        return None
    # A client that was made silent, coarse or wrong has what it really sent beside it.
    changed = summary.get("hint_imperfections")
    said = changed or exact
    text = f"{said['false']} false, {said['true']} true"
    if "next_turn" in summary:
        text += f", {changed['sizes_sent'] if changed else summary['next_turn']['requests']} sizes"
    if "reuse_limit" in summary:
        text += f", {changed['limits_sent'] if changed else summary['reuse_limit']['requests']} limits"
    if changed:
        options = ", ".join(f"{key} {value}" for key, value in changed["options"].items() if value not in (0, 0.0)
                            and not (key == "limit_scale" and value == 1.0))
        notes.append(f"the client's harness was made imperfect ({options}): {changed['changed_requests']} "
                     f"requests did not say what an exact harness says ({exact['false']} false, {exact['true']} true)")
    return text


def harness_heard(heard):
    """What the plugin did with what a harness said, in words, from its `sessions` counters
    and its `leases` counters. A plugin has either or both."""
    leases = heard.get("leases")
    held = None
    if leases is not None:
        held = (f"{leases.get('asked', 0)} leases asked for ({leases.get('renewed', 0)} of them renewed one), "
                f"{leases.get('released', 0)} released, {leases.get('lapsed', 0)} ended by their time")
        if len(heard) == 1:
            return held
    text = f"{heard.get('announced', 0)} prompts announced, {heard.get('ended_sessions', 0)} sessions ended"
    if "aimed_hop" in heard:
        text += (f"; next turn on prefill {heard['aimed_hop']}, on decode {heard['aimed_local']}, "
                 f"not said {heard['unaimed']}")
    text += f"; {heard.get('sent_blocks', 0)} blocks sent ahead for announced prompts"
    if heard.get("moved_blocks"):
        text += f" ({heard['moved_blocks']} as moves)"
    text += f", {heard.get('ended_blocks', 0)} dropped for ended ones"
    if heard.get("marked_blocks"):
        text += f"; {heard['marked_blocks']} blocks marked not to be stored"
    if "limited" in heard:
        text += (f"; {heard['limited']} limits below their prompt, {heard['tail_dropped_blocks']} blocks "
                 "beyond a limit dropped")
        if heard.get("limit_overruns"):
            text += f", {heard['limit_overruns']} limits run past"
    if held:
        text += f"; {held}"
    return text


def invalidations_confirmed(sent):
    """Blocks of invalidations that KV events confirmed. The plugin has one `confirmed`
    counter for moves, prefetches and invalidations, so the invalidations' share is known
    only when everything sent was confirmed or nothing else was sent."""
    asked = sent["move_blocks"] + sent["prefetch_blocks"] + sent["invalidate_blocks"]
    if sent["confirmed"] == asked:
        return sent["invalidate_blocks"]
    if not sent["move_blocks"] and not sent["prefetch_blocks"]:
        return sent["confirmed"]
    return None


def read_arm(name, arm, block_bytes_per_token):
    notes = []
    row = {"name": name, "arm": arm, "notes": notes, "ran": False}
    settings = (load(arm.parent / f"{arm.name}-launch.json") or {}).get("settings") or {}
    if not settings:
        notes.append(f"{arm.name}-launch.json is missing: queue and memory are not shown")

    # The setup, in plain words.
    order = {"fcfs": "arrival order", "wspt": "shortest first"}.get(settings.get("QUEUE_POLICY") or "fcfs", "?")
    frac = settings.get("PREFILL_QUEUE_FRAC")
    row["queue"] = f"{order}, hold fraction {frac}" if frac else f"{order}, not held by the router" if settings else NA
    memory = []
    for role in ("PREFILL", "DECODE"):
        host, slots = settings.get(f"{role}_HOST_BYTES"), int(settings.get(f"{role}_SLOTS") or 0)
        if host is None:
            memory.append(NA)
            continue
        text = f"{role.lower()} host {int(host) / GIB:g}"
        if slots:
            block = int(settings.get("BLOCK_SIZE") or 256) * (block_bytes_per_token or 0)
            text += f" + pool {slots * block / GIB:.0f}" if block else f" + pool of {slots} blocks"
        memory.append(text)
    row["memory"] = ", ".join(memory) + (" GiB" if NA not in memory else "")

    if not (arm / "requests.jsonl").exists():
        notes.append("no requests.jsonl: the arm did not run")
        return row
    rows = [json.loads(line) for line in (arm / "requests.jsonl").open() if line.strip()]
    # A request that was prefilled on its decode worker has no prefill worker: it completed.
    done = [r for r in rows if r.get("first_token_s") is not None and r.get("end_s") is not None
            and (r["status"] == "ok" or "worker placement" in (r.get("error") or ""))]
    completed = {id(r) for r in done}
    reasons = Counter((r.get("error") or r.get("status") or "?").split(":")[0]
                      for r in rows if id(r) not in completed)
    row["failed"] = str(len(rows) - len(done)) + (
        " (" + ", ".join(f"{count} {why}" for why, count in reasons.most_common()) + ")" if reasons else "")
    counters = interval_counters(arm, notes)
    if done:
        wall = max(r["end_s"] for r in done) - min(r["sent_s"] for r in done)
        out = sum(r["completion_tokens"] for r in done)
        prompt = sum(r["prompt_tokens"] for r in done)
        ttft = [r["ttft_ms"] / 1000 for r in done]
        row.update(ran=True, wall=wall, speed=out / wall if wall else float("nan"),
                   ttft50=pct(ttft, 50), ttft99=pct(ttft, 99))
        if counters and prompt:
            computed = sum(int((counters.get(worker) or {}).get("prompt_tokens_by_source_total.local_compute", 0) or 0)
                           for worker in role_workers(settings, counters, "prefill"))
            row["computed"] = 100 * computed / prompt

    # Hints: sent by the router plugin, served by the workers' KVCR.
    sent, heard = plugin_log(arm, notes)
    row["sent"] = sent
    said = harness_said(arm, notes)
    if said:
        row["harness"] = f"{said}; " + (harness_heard(heard) if heard else "the policy does not listen")
    if counters:
        workers = [counters.get(worker) or {} for role in ("prefill", "decode")
                   for worker in role_workers(settings, counters, role)]
        row["served"] = {
            # A fetch hint counts as used once its request started to pull blocks.
            "fetch_used": sum(sum(outcomes(c, "hint_wait").values()) for c in workers),
            "fetch_blocks": sum(blocks(c, "remote_deliver") for c in workers),
            # Blocks that arrived in a pool from another worker's pool.
            "pool_blocks": sum(blocks(c, "remote_fetch") for c in workers),
            "unserved": sum(int(value) for c in workers for key, value in c.items()
                            if key.startswith("kvcr_unserved_blocks_total.") and value),
        }
    if sent and sent["prefetch_blocks"]:
        notes.append(f"{sent['prefetch_hints']} kv.prefetch actions of {sent['prefetch_blocks']} blocks were sent as "
                     "well; the blocks that arrived in pools include theirs")
    if sent and sent["expired"]:
        notes.append(f"{sent['expired']} blocks of moves or invalidations were never confirmed and expired")
    if row.get("served", {}).get("unserved"):
        notes.append(f"{row['served']['unserved']} blocks were asked of a worker that no longer held them")
    return row


def hint_cells(row):
    """The three hint columns: kv.fetch, kv.move, kv.invalidate."""
    sent, served = row.get("sent"), row.get("served")
    if sent is None:
        # No plugin line in the router's log: this policy sends nothing. An arm that left no
        # requests behind did not get that far.
        return ["-", "-", "-"] if "failed" in row else [NA, NA, NA]
    fetch = f"{sent['fetch_hints']} sent ({sent['fetch_insurance_only']} as insurance only); "
    move = f"{sent['move_hints']} sent, {sent['move_blocks']} blocks; "
    if served is None:
        fetch += f"served {NA}"
        move += f"arrived {NA}"
    else:
        fetch += f"{served['fetch_used']} used, {served['fetch_blocks']} blocks copied"
        move += f"{served['pool_blocks']} blocks arrived"
    confirmed = invalidations_confirmed(sent)
    invalidate = (f"{sent['invalidate_hints']} sent, {sent['invalidate_blocks']} blocks; "
                  f"{NA if confirmed is None else confirmed} blocks confirmed dropped")
    return [fetch, move, invalidate]


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--title", help="the setup, printed above the table")
    cli.add_argument("--kv-bytes-per-token", type=int, help="to show a KVCR pool in GiB, not in blocks")
    cli.add_argument("arms", nargs="+", metavar="NAME=ARM_DIR", help="row name and arm directory")
    args = cli.parse_args()
    rows, runs = [], Counter()
    for pair in args.arms:
        name, _, path = pair.rpartition("=")
        if not name or not path:
            cli.error(f"not NAME=ARM_DIR: {pair}")
        runs[name] += 1
        row = read_arm(name, Path(path), args.kv_bytes_per_token)
        row["run"] = runs[name]
        rows.append(row)

    if args.title:
        print(f"## {args.title}")
        print()
    header = ["Policy", "Run", "Queue", "Host memory per worker", "Output tok/s", "Wall s", "TTFT p50 s",
              "TTFT p99 s", "Prompt tokens computed on prefill", "Failed requests",
              "kv.fetch hints: sent; served", "kv.move actions: sent; served", "kv.invalidate actions: sent; served"]
    # Only when a client spoke as an agent harness.
    with_harness = any("harness" in row for row in rows)
    if with_harness:
        header.append("Harness hints: said; what the plugin did")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    # Rows of one policy together, in the order the policies were first named.
    for name in runs:
        for row in (row for row in rows if row["name"] == name):
            cells = [name, row["run"], row["queue"], row["memory"]]
            if row["ran"]:
                computed = f"{row['computed']:.1f}%" if "computed" in row else NA
                cells += [f"{row['speed']:.1f}", f"{row['wall']:.1f}", f"{row['ttft50']:.1f}",
                          f"{row['ttft99']:.1f}", computed, row["failed"]]
            else:
                cells += [NA] * 5 + [row.get("failed", "did not run")]
            cells += hint_cells(row)
            if with_harness:
                cells.append(row.get("harness", "-"))
            print("| " + " | ".join(str(cell).replace("|", "\\|") for cell in cells) + " |")
    print()
    print("Output tok/s is the output tokens of completed requests over the wall time, from the first request "
          "sent to the last one finished. TTFT is the time from sending a request to its first token, over all "
          "completed requests. Computed on prefill is the share of their prompt tokens that the prefill "
          "worker computed; the rest was reused, or computed on the decode worker.")
    print("Queue: the order in which the router lets requests into a prefill worker, and the hold fraction. The "
          "router passes requests on while the prompts being prefilled on that worker are below this many times "
          "the engine's batched-token budget, and holds the rest in its own queue: a lower value holds more.")
    print("Hints: sent is from the router plugin's log, served from the workers' KVCR counters. \"-\" means the "
          "policy sends nothing. A block is the KV of BLOCK_SIZE prompt tokens (256 in the presets). "
          "A fetch hint is used when its request went on to copy blocks; one sent as "
          "insurance names a copy the worker needs only if it drops its own. Blocks of a move arrive in the "
          "destination worker's pool. Invalidations are confirmed by the plugin from the workers' KV events, the "
          "messages a worker publishes when it stores or drops a block. The plugin counts confirmed moves and "
          f"invalidations together, so \"{NA} blocks confirmed dropped\" appears whenever some block it sent was "
          "not confirmed: the invalidations' share is then not known. It is not a failure.")
    if with_harness:
        print("Harness hints: said is what the replay client sent in request headers, standing in for an agent "
              "harness: x-dynamo-session-final false (a later request will start with this prompt) or true (this "
              "stream is over), sizes of the next turn, and limits (how much of a prompt a later request starts "
              "with). Every policy of a run is sent the same; \"the policy does not listen\" marks one whose plugin "
              "has no parameter for them. What the plugin did is from its own counters: prompts it kept for a "
              "next turn and sessions it ended, where the harness said the next turn would be prefilled, and the "
              "blocks it sent ahead, dropped and marked because of what was said; for a policy that has a host "
              "tier hold announced prompts, the leases it asked for and released.")
    notes = [f"{row['name']}, run {row['run']} (`{row['arm']}`): {note}" for row in rows for note in row["notes"]]
    if notes:
        print()
        print("Notes:")
        for note in notes:
            print(f"- {note}.")


if __name__ == "__main__":
    sys.exit(main())
