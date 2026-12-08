# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fit an effective prefill/readback cost model on independent calibration requests."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean


def fit(rows, bytes_token):
    x = [r["length"] for r in rows]
    saved = [r["cold"]["prefill_ms"] - r["native"]["prefill_ms"] for r in rows]
    load = [r["remote"]["prefill_ms"] - r["native"]["prefill_ms"] for r in rows]
    # Reusing zero tokens saves zero computation. Remove common RPC/engine overhead
    # with the native hit in the same deployment and the same trial.
    compute = max(0, sum(n * t for n, t in zip(x, saved)) / sum(n * n for n in x))
    # Transfer has per-request setup; only setup >= 0 and marginal time >= 0 are
    # admissible. Test the interior and both boundaries of this two-variable fit.
    mx, my = mean(x), mean(load)
    slope = sum((n - mx) * (t - my) for n, t in zip(x, load)) / sum(
        (n - mx) ** 2 for n in x
    )
    intercept = my - slope * mx
    candidates = [
        (0, max(0, sum(n * t for n, t in zip(x, load)) / sum(n * n for n in x))),
        (max(0, my), 0),
    ]
    if min(intercept, slope) >= 0:
        candidates.append((intercept, slope))
    setup, load_per_token = min(
        candidates,
        key=lambda pair: sum((t - pair[0] - pair[1] * n) ** 2 for n, t in zip(x, load)),
    )
    return {
        "compute_ms_per_token": compute,
        "readback_setup_ms": setup,
        "readback_ms_per_byte": load_per_token / bytes_token,
        "effective_payload_GBps": (bytes_token / load_per_token / 1e6)
        if load_per_token
        else None,
    }


def summarize(path, target):
    raw = json.loads(path.read_text())
    rows = raw["samples"]
    sizes = sorted(set(r["length"] for r in rows))
    by_size = {n: [r for r in rows if r["length"] == n] for n in sizes}
    count = len(by_size[sizes[0]])
    if len(sizes) < 2 or count < 2 or any(len(v) != count for v in by_size.values()):
        raise ValueError("need balanced complete repeated calibration lengths")
    bytes_token, block = raw["kv_bytes_per_token"], raw["block_size"]

    def evaluate(params):
        compute = params["compute_ms_per_token"]
        xfer = params["readback_ms_per_byte"] * bytes_token
        setup = params["readback_setup_ms"]
        threshold = None
        if compute > xfer:
            threshold = block * (math.floor(setup / ((compute - xfer) * block)) + 1)
        return {
            **params,
            "break_even_tokens": threshold,
            "held_out_length": target,
            "predicted_compute_saved_ms": compute * target,
            "predicted_readback_cost_ms": setup + xfer * target,
            "predicted_saving_ms": (compute - xfer) * target - setup,
        }

    primary = evaluate(fit(rows, bytes_token))
    jackknife = [
        evaluate(
            fit(
                [r for n in sizes for i, r in enumerate(by_size[n]) if i != omit],
                bytes_token,
            )
        )
        for omit in range(count)
    ]
    per_length = []
    for n in sizes:
        sample = by_size[n]
        per_length.append(
            {
                "length": n,
                "n": len(sample),
                "P_compute_saved_ms": mean(
                    r["cold"]["prefill_ms"] - r["native"]["prefill_ms"] for r in sample
                ),
                "P_readback_cost_ms": mean(
                    r["remote"]["prefill_ms"] - r["native"]["prefill_ms"]
                    for r in sample
                ),
                "P_observed_saving_ms": mean(
                    r["cold"]["prefill_ms"] - r["remote"]["prefill_ms"] for r in sample
                ),
                "client_observed_saving_ms": mean(
                    r["cold"]["ttft_ms"] - r["remote"]["ttft_ms"] for r in sample
                ),
            }
        )
    return {
        "fit": primary,
        "observed_by_calibration_length": per_length,
        "omit_one_repetition_saving_range_ms": [
            min(e["predicted_saving_ms"] for e in jackknife),
            max(e["predicted_saving_ms"] for e in jackknife),
        ],
        "interpolated": min(sizes) <= target <= max(sizes) and target not in sizes,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--target", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.calibration, args.target), indent=2))
