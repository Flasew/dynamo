# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Join prefill and decode RPC IDs for archived sequential HTTP resumes."""

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from statistics import mean, median

ANSI = re.compile(r"\x1b\[[0-9;]*m")
RPC = re.compile(r"request (received|completed) request_id=([\w-]+)")
WORKER = re.compile(r" instance_id=(\d+)")


def spans(lines):
    starts, done = {}, {}
    for line in lines:
        line = ANSI.sub("", line)
        if ' endpoint="generate"' not in line:
            continue
        m = RPC.search(line)
        if m is None:
            continue
        action, rid = m.groups()
        worker = int(WORKER.search(line).group(1))
        stamp = datetime.fromisoformat(line.split()[0].replace("Z", "+00:00"))
        if action == "received":
            if rid in starts or rid in done:
                raise ValueError(f"duplicate request ID {rid}")
            starts[rid] = (worker, stamp)
        elif rid in starts:
            registered, start = starts.pop(rid)
            if registered != worker or stamp < start:
                raise ValueError(f"inconsistent generate span for {rid}")
            done[rid] = (worker, start, stamp)
    return done


def time_ms(a, b):
    return (b - a).total_seconds() * 1000


def joined(req, p, d):
    pw, ps, pe = p
    dw, ds, de = d
    return {
        "request_id": req,
        "p_worker": pw,
        "d_worker": dw,
        "prefill_ms": time_ms(ps, pe),
        "prefill_to_decode_start_ms": time_ms(ps, ds),
        "decode_to_finish_ms": time_ms(ds, de),
    }


def archive(run_dir, report, offset=None, stride=1):
    p = spans((run_dir / "prefill.log").read_text().splitlines())
    d_path = run_dir / "serving-decode.log"
    if not d_path.is_file():
        d_path = run_dir / "decode.log"
    d = spans(d_path.read_text().splitlines())
    calls = sorted(p.keys() & d.keys(), key=lambda req: d[req][1])
    # Local worker-only primers/churn have no P+D ID pair. In closed-loop HTTP
    # the frontend calls appear in trace order across both workers.
    n = len(report["resumes"])
    if offset is None:
        offset = 1 + n * (2 if report["seed_mode"] == "http" else 1)
    selection = calls[offset : offset + n * stride : stride]
    if len(selection) != n:
        raise ValueError(f"{n} reported resumes, only {len(selection)} joined RPCs")
    results = []
    for req, response in zip(selection, report["resumes"]):
        times = joined(req, p[req], d[req])
        proof = response["worker_ids"]
        if (times["p_worker"], times["d_worker"]) != (
            proof["prefill_worker_id"],
            proof["decode_worker_id"],
        ):
            raise ValueError(f"reported workers mismatch for {req}")
        times["client_ttft_ms"] = response["ttft_ms"]
        times["remaining_to_first_ms"] = (
            response["ttft_ms"] - times["prefill_to_decode_start_ms"]
        )
        results.append(times)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--offset", type=int)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    rows = archive(
        args.run_dir, json.loads(args.report.read_text()), args.offset, args.stride
    )
    timing = sorted(k for k in rows[0] if k.endswith("_ms"))
    print(
        json.dumps(
            {
                "mean": {k: mean(r[k] for r in rows) for k in timing},
                "median": {k: median(r[k] for r in rows) for k in timing},
                "requests": rows,
            },
            indent=2,
        )
    )
