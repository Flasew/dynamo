#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run one arm of the KVCR comparison from the load-generator host."""

import argparse
import json
import os
import re
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from urllib.parse import urlsplit

AIPERF = "0.13.0"
SCENARIO = "inferencex-agentx-mvp"
LOADER = "semianalysis_cc_traces_weka_062126"
REPO = "semianalysisai/cc-traces-weka-062126"
REVISION = "23f152f6f0f9399a85901b89a6458def0ef16729"


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def profiling_drain(log_path):
    # AIPerf 0.13.0's JSON counts completed requests. The phase log also
    # accounts for in-flight credits cancelled when the duration expires.
    if log_path.is_file():
        with log_path.open() as log:
            for line in log:
                match = re.search(
                    r"Phase profiling \(profiling\) complete \| "
                    r"completed=[\d,]+, cancelled=([\d,]+), errors=[\d,]+ \|",
                    line,
                )
                if match:
                    return {
                        "profiling_requests_cancelled": int(match[1].replace(",", "")),
                        "profiling_grace_period_timeout": "grace_period_timeout=True"
                        in line,
                    }
    return {
        "profiling_requests_cancelled": None,
        "profiling_grace_period_timeout": None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--endpoint", required=True, help="frontend origin, e.g. http://host:8000"
    )
    parser.add_argument("--model", required=True, help="name advertised by the server")
    parser.add_argument(
        "--tokenizer", required=True, help="matching HF tokenizer or local directory"
    )
    parser.add_argument(
        "--tokenizer-revision", default="main", help="HF tokenizer commit or tag"
    )
    parser.add_argument("--max-context-length", required=True, type=positive)
    parser.add_argument(
        "--concurrency", type=positive, default=32, help="total active session trees"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--duration",
        type=positive,
        default=900,
        help="profile seconds, excluding warmup",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="new artifact directory"
    )
    parser.add_argument(
        "--cache", type=Path, default=Path.home() / ".cache" / "agentx-kvcr"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="use one eligible trace and relax scenario minimum duration",
    )
    args = parser.parse_args()
    origin = urlsplit(args.endpoint)
    if (
        origin.scheme not in {"http", "https"}
        or not origin.hostname
        or origin.username is not None
        or origin.path not in {"", "/"}
        or origin.query
        or origin.fragment
    ):
        parser.error("endpoint must be an HTTP(S) origin")
    if not args.smoke and args.duration < 900:
        parser.error("AgentX comparison duration must be at least 900 seconds")
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    if version("aiperf") != AIPERF:
        parser.error(f"install the pinned AIPerf {AIPERF} environment")
    output = args.output.resolve()
    if output.exists():
        parser.error(f"output already exists: {output}")
    cache = args.cache.expanduser().resolve() / REVISION
    os.environ["HF_DATASETS_CACHE"] = str(cache / "datasets")
    os.environ["AIPERF_DATASET_MMAP_CACHE_DIR"] = str(cache / "mmap")
    # The public loader selects a dated repo on its default branch. Populate
    # its own Arrow cache at a fixed commit, then force cached dataset reads.
    from datasets import load_dataset

    dataset = load_dataset(REPO, revision=REVISION, split="train")
    # datasets' offline fallback chooses the latest cached revision. Keep this
    # cache dedicated to the pin and verify the Arrow files before using it.
    snapshots = {Path(item["filename"]).parent for item in dataset.cache_files}
    if len(snapshots) != 1:
        raise RuntimeError(f"Expected one dataset snapshot in {cache}")
    snapshot = snapshots.pop()
    cached_revisions = {
        path.name for path in snapshot.parent.iterdir() if path.is_dir()
    }
    if snapshot.name != REVISION or cached_revisions != {REVISION}:
        raise RuntimeError(
            f"Expected only dataset revision {REVISION} under {snapshot.parent}"
        )
    if len(dataset) != 393:
        raise RuntimeError(f"Expected 393 traces at {REVISION}, found {len(dataset)}")
    del dataset
    env = dict(
        os.environ,
        HF_DATASETS_OFFLINE="1",
        AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID="1",
    )
    env.setdefault("AIPERF_DATASET_CONFIGURATION_TIMEOUT", "1800")
    env.setdefault("AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT", "1800")
    command = [
        str(Path(sys.executable).with_name("aiperf")),
        "profile",
        "--scenario",
        SCENARIO,
        "--public-dataset",
        LOADER,
        "--url",
        args.endpoint.rstrip("/"),
        "--model",
        args.model,
        "--tokenizer",
        args.tokenizer,
        "--tokenizer-revision",
        args.tokenizer_revision,
        "--endpoint-type",
        "chat",
        "--streaming",
        "--use-server-token-count",
        "--max-context-length",
        str(args.max_context_length),
        "--concurrency",
        str(args.concurrency),
        "--benchmark-duration",
        str(args.duration),
        "--random-seed",
        str(args.seed),
        "--warmup-grace-period",
        "1800",
        "--request-timeout-seconds",
        "600",
        "--no-gpu-telemetry",
        "--no-server-metrics",
        "--ui",
        "none",
        "--artifact-dir",
        str(output),
    ]
    if args.smoke:
        command.extend(["--num-dataset-entries", "1", "--unsafe-override"])
    output.mkdir(parents=True)
    (output / "invocation.json").write_text(
        json.dumps(
            {"aiperf": AIPERF, "dataset_revision": REVISION, "command": command},
            indent=2,
        )
        + "\n"
    )
    run = subprocess.run(command, env=env, check=False)
    export = output / "profile_export_aiperf.json"
    if not export.is_file():
        raise SystemExit(
            f"AIPerf returned {run.returncode} without a metrics export. See {output}/logs."
        )
    result = json.loads(export.read_text())
    metadata = result["metadata"]
    if metadata["scenario"] != SCENARIO or metadata["dataset"]["loader"] != LOADER:
        raise RuntimeError("Unexpected scenario or dataset in export")
    ttft = result.get("time_to_first_token", {})
    throughput = result.get("output_token_throughput", {})
    summary = {
        "p90_ttft": ttft.get("p90"),
        "ttft_unit": ttft.get("unit"),
        "output_tokens_per_second": throughput.get("avg"),
        "successful_requests": result.get("request_count", {}).get("avg", 0),
        "request_errors": result.get("error_request_count", {}).get("avg", 0),
        **profiling_drain(output / "logs" / "aiperf.log"),
        "skipped_context_overflows": result.get(
            "skipped_context_overflow_count", {}
        ).get("avg", 0),
        "submission_valid": metadata["submission_valid"],
        "invalid_reasons": metadata.get("submission_invalid_reasons", []),
        "complete": result.get("is_complete") is True
        and not result.get("was_cancelled"),
        "aiperf_exit_code": run.returncode,
    }
    rendered = json.dumps(summary, indent=2)
    (output / "client-summary.json").write_text(rendered + "\n")
    print(rendered)
    if (
        run.returncode
        or not summary["complete"]
        or not summary["successful_requests"]
        or not (args.smoke or summary["submission_valid"])
    ):
        raise SystemExit("Incomplete or invalid comparison. See the exported metrics.")


if __name__ == "__main__":
    main()
