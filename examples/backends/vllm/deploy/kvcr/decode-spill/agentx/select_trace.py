# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Make nested fixed-work Weka cohorts using only the published, hash-pinned file."""

import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

REPO = "semianalysisai/cc-traces-weka-062126"
REV = "23f152f6f0f9399a85901b89a6458def0ef16729"
SHA = "29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276"


def flatten(trace):
    key = trace["id"]
    entries = []
    for outer, entry in enumerate(trace["requests"]):
        children = entry.get("requests")
        for inner, item in enumerate(children if children is not None else [entry]):
            t = item["t"]
            if children is not None and t + 0.000001 < entry["t"]:
                t += entry["t"]
            inner = inner if children is not None else None
            stream = entry["agent_id"] if children is not None else "main"
            entries.append(
                dict(
                    request_id=f"{key}:{outer}:{inner if inner is not None else 'main'}",
                    trace_id=key,
                    stream_id=f"{key}:{stream}",
                    outer_idx=outer,
                    inner_idx=inner,
                    source_t_s=t,
                    api_time_s=item.get("api_time"),
                    think_time_s=item.get("think_time"),
                    model=item["model"],
                    block_size=trace["block_size"],
                    **{f: item[f] for f in ("in", "out", "hash_ids")},
                )
            )
    entries.sort(
        key=lambda r: (
            r["source_t_s"],
            r["outer_idx"],
            r["inner_idx"] if r["inner_idx"] is not None else -1,
        )
    )
    return entries


def summarize(rows):
    lengths = sorted(r["in"] for r in rows)
    outs = sorted(r["out"] for r in rows)

    def dist(a):
        return dict(
            min=a[0],
            p50=statistics.median(a),
            p90=a[math.ceil(len(a) * 0.9) - 1],
            max=a[-1],
            total=sum(a),
        )

    prior, reused = {}, []
    for r in rows:
        h = r["hash_ids"]
        best = 0
        for old in prior.setdefault(r["trace_id"], []):
            n = 0
            for x, y in zip(old, h):
                if x != y:
                    break
                n += 1
            best = max(best, n)
        prior[r["trace_id"]].append(h)
        reused.append(min(best * 64, r["in"]))
    return dict(
        requests=len(rows),
        sessions=len(prior),
        children=sum(r["inner_idx"] is not None for r in rows),
        arrival_span_s=max(r["arrival_s"] for r in rows)
        - min(r["arrival_s"] for r in rows),
        prompt_tokens=dist(lengths),
        output_tokens=dist(outs),
        trace_prefix_repeat_requests=sum(bool(x) for x in reused),
        trace_prefix_repeat_tokens=sum(reused),
        seen_prefix_fraction=sum(reused) / sum(lengths),
        requests_by_session={k: len(v) for k, v in prior.items()},
    )


def choose(rows, ceiling, window):
    subset = [r for r in rows if r["source_t_s"] <= window][:ceiling]
    prior = defaultdict(list)
    completed_candidates = []
    for r in subset:
        stream = prior[r["stream_id"]]
        r["turn_id"] = len(stream)
        r["arrival_s"] = r["source_t_s"]
        prev = stream[-1] if stream else None
        r["prev_request_id"] = prev["request_id"] if prev else None
        # The capture contains overlapping calls and no authoritative causal DAG.
        # Enforce all recorded finish-before-start relations within the same root
        # session. Keep the maximal frontier to avoid redundant ancestors.
        earlier = [
            x
            for x in completed_candidates
            if x["source_t_s"] < r["source_t_s"]
            and x["source_t_s"] + (x["api_time_s"] or 0) <= r["source_t_s"] + 1e-6
        ]
        r["dependencies"] = [
            x["request_id"]
            for x in earlier
            if not any(
                y["source_t_s"] > x["source_t_s"]
                and x["source_t_s"] + (x["api_time_s"] or 0) <= y["source_t_s"] + 1e-6
                for y in earlier
            )
        ]
        completed_candidates.append(r)
        stream.append(r)
    return subset


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("--output-dir", type=Path, default=Path("."))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--context", type=int, default=131072)
    p.add_argument("--requests-per-session", type=int, default=8)
    p.add_argument("--window-s", type=float, default=180.0)
    p.add_argument("--session-counts", type=int, nargs="+", default=[8, 16, 32])
    a = p.parse_args()
    eligible = []
    sha = hashlib.sha256()
    source_n = source_requests = 0
    with a.trace.open("rb") as src:
        for line in src:
            sha.update(line)
            trace = json.loads(line)
            rows = flatten(trace)
            source_n += 1
            source_requests += len(rows)
            if trace["block_size"] != 64 or trace["hash_id_scope"] != "local":
                raise ValueError("unexpected block representation")
            if max(r["in"] + r["out"] for r in rows) > a.context:
                continue
            selected = choose(rows, a.requests_per_session, a.window_s)
            eligible.append((trace["id"], selected))
    if sha.hexdigest() != SHA:
        raise ValueError(f"unexpected source SHA-256 {sha.hexdigest()}")
    eligible.sort(
        key=lambda item: hashlib.sha256(f"{a.seed}:{item[0]}".encode()).digest()
    )
    a.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for n in a.session_counts:
        if n > len(eligible):
            raise ValueError("insufficient eligible sessions")
        selections = [(f"pilot{n}", eligible[:n])]
        if n == max(a.session_counts) and len(eligible) >= 2 * n:
            selections.append((f"holdout{n}", eligible[n : 2 * n]))
        for name, cohort in selections:
            rank = {sid: i for i, (sid, _) in enumerate(cohort)}
            rows = sorted(
                (r for _, g in cohort for r in g),
                key=lambda r: (
                    r["arrival_s"],
                    rank[r["trace_id"]],
                    r["outer_idx"],
                    r["inner_idx"] if r["inner_idx"] is not None else -1,
                ),
            )
            stats = summarize(rows)
            manifest = dict(
                schema_version=1,
                dataset=dict(
                    repo=REPO,
                    revision=REV,
                    sha256=SHA,
                    file="traces.jsonl",
                    license="Apache-2.0",
                ),
                selection=dict(
                    name=name,
                    seed=a.seed,
                    context_tokens=a.context,
                    population=source_n,
                    total_source_requests=source_requests,
                    complete_session_eligible=len(eligible),
                    session_ids=list(rank),
                    session_order='ascending sha256(UTF8(str(seed)+":"+source_session_id))',
                    arrival_clock="synchronized session-relative source start, unscaled, seconds",
                    native_window_s=a.window_s,
                    requests_per_session_cap=a.requests_per_session,
                    hash_namespace="trace_id",
                    causal_policy="inferred maximal finish-before-start frontier within the entire root trace from t and api_time; overlapping intervals have no dependency; missing api_time is treated as zero",
                ),
                summary=stats,
                requests=rows,
            )
            data = (
                json.dumps(manifest, separators=(",", ":"), ensure_ascii=False) + "\n"
            ).encode()
            path = a.output_dir / (name + ".json")
            path.write_bytes(data)
            stats = {k: v for k, v in stats.items() if k != "requests_by_session"}
            stats["manifest_sha256"] = hashlib.sha256(data).hexdigest()
            summary[name] = stats
            print(name, stats, flush=True)
    (a.output_dir / "cohort-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
