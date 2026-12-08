# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plot the off-critical-path calibration and its held-out operating points."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from fit_stages import summarize


def plot(axes, path, title, target):
    raw = json.loads(path.read_text())
    fit = summarize(path, target)["fit"]
    samples = raw["samples"]
    nmax = max(s["length"] for s in samples)
    colors = ("#006d77", "#ae4a0b")
    for i, (arm, name) in enumerate(
        (("cold", "Compute saved"), ("remote", "Readback cost"))
    ):
        for n in sorted({s["length"] for s in samples}):
            y = [
                s[arm]["prefill_ms"] - s["native"]["prefill_ms"]
                for s in samples
                if s["length"] == n
            ]
            axes.scatter(
                [n] * len(y), y, s=26, color=colors[i], alpha=0.48, edgecolors="none"
            )
        slope = (
            fit["compute_ms_per_token"]
            if i == 0
            else fit["readback_ms_per_byte"] * raw["kv_bytes_per_token"]
        )
        offset = 0 if i == 0 else fit["readback_setup_ms"]
        axes.plot(
            [0, nmax],
            [offset, offset + slope * nmax],
            color=colors[i],
            lw=2.4,
            label=name,
        )
    axes.axvline(target, color="#555", lw=1, linestyle=":")
    axes.text(
        target,
        0.99,
        f" {target:,} held out",
        va="top",
        ha="left",
        color="#555",
        transform=axes.get_xaxis_transform(),
        fontsize=9,
    )
    axes.set_title(title, loc="left", fontweight="bold")
    axes.set_xlabel("Reusable prefix tokens")
    axes.set_xlim(0, nmax * 1.04)
    axes.grid(axis="y", linestyle=":", alpha=0.32)
    axes.spines[["top", "right"]].set_visible(False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("qwen", type=Path)
    ap.add_argument("llama", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), layout="constrained")
    plot(axes[0], args.qwen, "Qwen3 4B · TP2", 512)
    plot(axes[1], args.llama, "Llama 3.1 8B · TP2", 2048)
    axes[0].set_ylabel("Prefill service time relative to a GPU hit (ms)")
    axes[0].legend(
        loc="upper left", bbox_to_anchor=(0, 0.89), frameon=False, fontsize=9
    )
    figure.savefig(args.output, dpi=165, bbox_inches="tight")
