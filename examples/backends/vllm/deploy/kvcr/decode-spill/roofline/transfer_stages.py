# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Extract complete P-worker transfer intervals from vLLM 0.34 textual metrics."""

import argparse
import ast
import json
import re
from collections import Counter
from pathlib import Path

RECORD = re.compile(
    r"\(MainProcess pid=(\d+)\) INFO (\d\d-\d\d) (\d\d:\d\d:\d\d)"
    r" \[metrics\.py:\d+\] KV Transfer metrics: "
)


def read_intervals(path, samples):
    counts = Counter()
    seen, processes, intervals = set(), set(), []
    for line in path.read_text().splitlines():
        match = RECORD.search(line)
        if not match or "OffloadingConnector=" not in line:
            continue
        pid, day, timestamp = match.groups()
        timestamp = f"{day}T{timestamp}"
        intervals.append(timestamp)
        if timestamp not in samples:
            continue
        if timestamp in seen or line.count("OffloadingConnector=") != 1:
            raise ValueError(f"duplicated sample or connector at {timestamp}")
        seen.add(timestamp)
        processes.add(pid)
        payload = line.split("OffloadingConnector=", 1)[1]
        payload = re.split(r", [A-Za-z_][A-Za-z0-9_]*=\{", payload, maxsplit=1)[0]
        counts.update(ast.literal_eval(payload))
    if seen != set(samples) or len(seen) != len(samples) or len(processes) != 1:
        raise ValueError("each selected interval must occur once on a single process")
    first, last = intervals.index(samples[0]), intervals.index(samples[-1])
    if intervals[first : last + 1] != samples:
        raise ValueError("selected intervals must be consecutive and in log order")
    return counts


def extract(args):
    counters = read_intervals(args.log, args.samples)
    report = json.loads(args.report.read_text())
    jobs = report["sessions"]
    blocks = jobs * report["blocks_per_session"]
    delta = report["resume_metrics_delta"]
    payload = delta["decode"]["kvcr_transfer_bytes.source_write"]
    if (
        jobs <= 0
        or payload <= 0
        or delta["decode"]["kvcr_transfer_blocks.source_write"] != blocks
        or delta["prefill"]["kvcr_transfer_blocks.remote_deliver"] != blocks
    ):
        raise ValueError("report must independently confirm every prefix was restored")

    def check(key, expected):
        if counters[key] != expected:
            raise ValueError(f"{key}: expected {expected}, observed {counters[key]}")

    stages = {}

    def stage(name, seconds_key, count_key, expected, measured_bytes=None):
        check(count_key, expected)
        seconds = counters[seconds_key]
        if seconds <= 0:
            raise ValueError(f"missing positive duration for {seconds_key}")
        output = dict(jobs=expected, seconds=seconds, mean_ms=seconds * 1000 / expected)
        if measured_bytes is not None:
            check(measured_bytes, payload)
            output["payload_bytes"] = payload
            output["effective_GB_per_s"] = payload / seconds / 1e9
        stages[name] = output

    def kvcr(name, size_key=None, result="success"):
        key = f"vllm:kvcr_duration_seconds:('{name}', '{result}')"
        stage(name, key + "_sum", key + "_count", jobs, size_key)

    if args.phase == "spill":
        check("vllm:kvcr_transfer_blocks:('remote_deliver',)", 0)
        check("vllm:kvcr_transfer_blocks:('source_write',)", blocks)
        kvcr("transfer_submit")
        kvcr("source_write", "vllm:kvcr_transfer_bytes:('source_write',)")
    else:
        check("vllm:kvcr_transfer_blocks:('source_write',)", 0)
        check("vllm:kvcr_transfer_blocks:('remote_deliver',)", blocks)
        size_key = "vllm:kv_offload_tiering_read_bytes:('1:kvcr',)"
        kvcr("hint_wait", result="complete")
        kvcr("remote_deliver", size_key)
        for name, key in (
            (
                "promotion",
                "vllm:kv_offload_tiering_promotion_latency_seconds:"
                "('1:kvcr', 'success')",
            ),
            ("async_lookup", "vllm:kv_offload_lookup_async_delay_seconds"),
        ):
            stage(name, key + "_sum", key + "_count", jobs, size_key)
        check("vllm:kv_offload_load_size_sum", payload)
        stage(
            "h2d_per_rank",
            "vllm:kv_offload_load_time",
            "vllm:kv_offload_load_size_count",
            jobs * args.tp,
            "vllm:kv_offload_load_bytes",
        )
    return {"phase": args.phase, "interval_ends": args.samples, "stages": stages}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["spill", "resume"])
    parser.add_argument("log", type=Path, help="one prefill.log")
    parser.add_argument("report", type=Path, help="benchmark JSON for the same run")
    parser.add_argument("--tp", required=True, type=int)
    parser.add_argument("samples", nargs="+", metavar="MM-DDTHH:MM:SS")
    args = parser.parse_args()
    if args.tp < 1:
        parser.error("--tp must be positive")
    print(json.dumps(extract(args), indent=2))
