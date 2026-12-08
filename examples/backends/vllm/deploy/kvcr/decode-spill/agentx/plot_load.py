# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plot the measured power, utilization and prefill queue across a matched replay."""

import argparse
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from telemetry import jsonl


def plot(control, policy, output, control_label, treatment_label):
    fig, axes = plt.subplots(3, 2, figsize=(10, 6.7), sharex=True, sharey="row")
    colors = {"prefill": "#0072B2", "decode": "#D55E00"}
    for column, (arm, path) in enumerate(
        ((control_label, control), (treatment_label, policy))
    ):
        receipts = list(jsonl(path / "requests.jsonl"))
        if not receipts or any(r["status"] != "ok" for r in receipts):
            raise ValueError(f"incomplete successful workload at {path}")
        start = receipts[0]["start_unix_s"]
        end = start + max(r["end_s"] for r in receipts)
        bins = {}
        for row in jsonl(path / "load.jsonl"):
            if start <= row["unix_s"] < end and "error" not in row:
                bins.setdefault(int((row["unix_s"] - start) // 10), []).append(row)
        times = [
            mean(s["unix_s"] - start for s in samples) for samples in bins.values()
        ]
        for role, color in colors.items():
            for axis, field in enumerate(("power_w", "util_pct")):
                values = [
                    mean(
                        sample["gpus"][str(rank)][field]
                        for sample in samples
                        for rank in sample["workers"][role]["gpu_ids"]
                    )
                    for samples in bins.values()
                ]
                axes[axis, column].plot(
                    times, values, color=color, label=role.title(), lw=1.8
                )
        queues = [
            [
                s["worker_gauges"]["prefill"]["num_requests_waiting"]
                for s in samples
                if "num_requests_waiting" in s["worker_gauges"]["prefill"]
            ]
            for samples in bins.values()
        ]
        axes[2, column].plot(
            times,
            [mean(v) if v else float("nan") for v in queues],
            color="#36454F",
            lw=1.8,
        )
        axes[0, column].set_title(arm)
        axes[2, column].set_xlabel("Seconds from replay start")
        for axis in axes[:, column]:
            axis.grid(axis="y", alpha=0.18)
            axis.spines[["top", "right"]].set_visible(False)
            axis.xaxis.set_major_locator(MaxNLocator(6))
    axes[0, 0].set_ylabel("Power per GPU (W)")
    axes[0, 0].set_ylim(0, 420)
    axes[1, 0].set_ylabel("GPU utilization (%)")
    axes[1, 0].set_ylim(0, 105)
    axes[2, 0].set_ylabel("Prefill requests waiting")
    axes[2, 0].set_ylim(bottom=0)
    axes[0, 0].legend(loc="lower left", frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "policy", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--control-label", default="Hints off")
    parser.add_argument("--treatment-label", default="Spill + readback")
    args = parser.parse_args()
    plot(
        args.control, args.policy, args.output, args.control_label, args.treatment_label
    )
