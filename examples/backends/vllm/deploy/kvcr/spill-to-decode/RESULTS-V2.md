<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Prefill where the KV is: measurements

Same host, models, cohort and harness as [RESULTS.md](RESULTS.md): eight A100-80GB, one prefill
and one decode worker per arm, 32 concurrent AgentX sessions (217 requests). "Policy 1" is the
first policy (read back from decode, move under pressure). "Policy 2" is
[README section 6](README.md#6-second-generation-prefill-where-the-kv-is): a turn is prefilled
on its decode worker when that worker would compute fewer than `T` tokens.

Percentiles here are nearest-rank values from `bench/table.py`, so a p90 can differ by a few
seconds from the interpolated ones in RESULTS.md. Each number is one run.

## Summary

Closed loop, wall time to finish the cohort.

| Model | Outputs | Baseline | Policy 1 | Policy 1, pools pre-faulted | Policy 2, no read-back | Policy 2 with read-back |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GLM-4-32B | full | 567.5 s | 197.7 s | 200.2 s | 157.0 s | 158.4 s |
| DeepSeek-R1-Distill-Qwen-32B | full | 556.3 s | 336.1 s | 285.1 s | 205.3 s | 205.6 s |
| Kimi-Dev-72B | full | 665.1 s | 400.0 s | – | 207.9 s | – |
| Llama 3.1 8B | capped at 16 | 697.6 s | 403.3 s | 326.8 s | 139.0 s | 132.8 s |
| Llama 3.1 8B | full | 728.7 s | 553.1 s | – | 426.2 s | – |
| DeepSeek-V2-Lite | capped at 16 | 909.4 s | 316.5 s | 317.1 s | 250.1 s | 182.4 s |

Time to first token for a session's third request onward, median / p90:

| Model | Outputs | Baseline | Policy 1 | Policy 2 |
| --- | --- | ---: | ---: | ---: |
| GLM-4-32B | full | 72.8 / 81.9 s | 3.2 / 23.0 s | 0.3 / 0.5 s |
| DeepSeek-R1-Distill-Qwen-32B | full | 68.3 / 76.9 s | 19.4 / 29.1 s | 0.5 / 5.4 s |
| Kimi-Dev-72B | full | 82.2 / 92.1 s | 31.9 / 70.9 s | 0.4 / 0.7 s |
| Llama 3.1 8B | capped at 16 | 100.0 / 108.0 s | 38.0 / 53.5 s | 0.2 / 0.6 s |
| Llama 3.1 8B | full | 89.2 / 99.7 s | 38.5 / 102.5 s | 12.2 / 31.1 s |
| DeepSeek-V2-Lite | capped at 16 | 130.6 / 140.6 s | 20.7 / 69.7 s | 0.3 / 13.5 s |

Which run each cell is from:

- Policy 2 ran with `T` = prefill rate x 0.5 s (2,052 / 2,167 / 1,819 / 5,688 / 4,332 tokens in
  table order) and the ratio test off, except the two DeepSeek-R1-Distill arms, which used the
  router's defaults (2,048 tokens, ratio 0.7) on the earlier image.
- In the TTFT table, policy 1 is the pre-faulted run where there is one (every row but Kimi and
  Llama with full outputs), and policy 2 is the arm without read-back, except DeepSeek-V2-Lite,
  where it is the arm with read-back (0.3 / 42.4 s without).
- The Llama row with full outputs is not a matched set. Its baseline and policy 1 are from the
  first runs (queue fraction 30, prefill pool 512 slots, host tiers 32 GiB each); its policy 2 is
  from the later settings (queue fraction 60, host tiers 64 and 256 GiB). The baseline changed
  by under 1% between such settings (728.7 s and 734.1 s).

### The same comparison from `compare.sh`

One run of `bench/compare.sh` per settings file in `bench/configs/`, as shipped. The three arms
of a row share every setting but the policy and policy 2's decode host tier. Policy 1 has
pre-faulted pools; policy 2 has read-back. Wall time, then time to first token for a session's
third request onward (median / p90):

| Model | Outputs | Baseline | Policy 1 | Policy 2 | TTFT: baseline | Policy 1 | Policy 2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GLM-4-32B | full | 567.9 s | 199.9 s | 153.5 s | 72.3 / 81.0 s | 2.8 / 23.0 s | 0.3 / 0.6 s |
| DeepSeek-R1-Distill-Qwen-32B | full | 556.9 s | 295.4 s | 196.1 s | 68.5 / 76.5 s | 19.4 / 31.9 s | 0.4 / 4.1 s |
| Kimi-Dev-72B | full | 662.9 s | 329.5 s | 207.4 s | 81.5 / 92.4 s | 21.7 / 32.3 s | 0.4 / 0.7 s |
| Llama 3.1 8B | capped at 16 | 691.7 s | 319.5 s | 131.6 s | 97.7 / 108.1 s | 36.9 / 52.8 s | 0.2 / 0.6 s |
| Llama 3.1 8B | full | 732.3 s | 467.6 s | 430.5 s | 88.7 / 99.2 s | 26.0 / 40.0 s | 15.6 / 31.0 s |
| DeepSeek-V2-Lite | capped at 16 | 914.5 s | 362.1 s | 179.5 s | 131.1 / 141.8 s | 19.8 / 82.1 s | 0.3 / 13.7 s |

Output tokens per second over the run, baseline / policy 1 / policy 2: GLM 72.9 / 207.2 / 269.8,
DeepSeek-R1-Distill 74.4 / 140.2 / 211.2, Kimi 62.5 / 125.7 / 199.7, Llama with full outputs
170.0 / 266.2 / 289.1. No request failed in any arm.

This set fills the gaps in the first table: Kimi's policy 1 with pre-faulted pools (329.5 s
against 400.0 s without), and a matched Llama row with full outputs (policy 1 at 467.6 s with
the later settings and pre-faulted pools, against 553.1 s).

Policy 1 on DeepSeek-V2-Lite is the one arm that does not repeat closely: eight runs on these
settings took 308 to 362 s (316.5, 317.1 and 320.9 s earlier; 362.1 s here; then 307.6, 320.1,
331.7 and 358.5 s side by side), with prefill computing 30% to 35% of prompt tokens. Prefill
is 99% busy in that arm, so a little more recomputation in one run delays every later turn.
Pinning the workers to cores on the other socket from their GPUs made no difference (two of
the last four runs). Every other arm that was repeated on the same settings came within 4%.

## What the first policy's runs showed

- **Router wait is 70% to 87% of time to first token.** The prefill gate counts nearly whole
  prompts although 67% to 77% of their tokens are read back, so three to five mostly-cached
  requests fill it while 16 to 22 wait. On the three models with 8 KV heads the prefill GPU is
  idle 40% to 59% of the run.
- **A decode worker serves read-backs one at a time**, on its single KVCR thread at 4.5 to
  4.9 GB/s, and that thread also writes decode's own pool. A 6 GB read-back copies for 1.3 s
  and waits about 3 s.
- **Prefill's own KVCR pool served under 2% of blocks** in 13 of 15 arms. Read-backs land in
  prefill's vLLM host tier, not in its pool, so the moves have nothing to protect.
- **A warm turn reuses 16k to 49k tokens to compute 0.6k to 1.7k new ones** (medians of the
  scaled and the full cohort). The prefix is on the decode worker, which generated from it.

## The threshold

Llama 3.1 8B, outputs capped, decode host tier 256 GiB:

| `T` | Ratio test | Wall | Later-turn TTFT, median / p90 | Prefilled on decode | Read back to prefill |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2,048 | 0.7 | 199.2 s | 0.2 / 64.0 s | 85 of 217 | 23.0% |
| 8,192 | 0.7 | 136.3 s | 0.3 / 14.7 s | 135 | 1.6% |
| 5,688 (`R x 0.5 s`) | off | 139.0 s | 0.2 / 0.6 s | 172 | 0 (no plugin) |
| 5,688, no router queue fraction | off | 141.6 s | 0.2 / 0.6 s | 172 | 0 (no plugin) |

- A fixed 2,048 tokens is a different pause on every model: about 0.2 s on Llama, 0.5 s on the
  32B models and 0.6 s on the 72B model. On the full-context cohort it leaves 60 warm turns in the prefill
  queue. `R x 0.5 s` selects the same requests as 8,192 here and about 2,000 for the 32k models.
- Without the router's queue fraction (`PREFILL_QUEUE_FRAC` unset) the result is the same
  within noise, so policy 2 does not need that setting tuned.
- The ratio test (new tokens under 0.7 of the prompt) only keeps small cold calls out: 36
  requests of at most 1,344 tokens waited a median 16 s behind cold prompts on GLM. With it off
  they are prefilled on decode too, which is what takes the later-turn p90 from 14.7 s to 0.6 s.

## Spare decode memory

The decode host tier is read whenever decode's GPU cache cannot hold the sessions. Where it can
(GLM, Kimi, DeepSeek-V2-Lite, and Llama with capped outputs) under 1% of prompt tokens came from
it in the closed loop; on DeepSeek-R1-Distill, whose decode GPU cache holds 333k of the cohort's
650k tokens, 21% did, and on Llama with full outputs 48%. This run isolates what it is worth.
DeepSeek-R1-Distill-Qwen-32B, full outputs, arrivals at the recorded times stretched four times
(every arm takes 600 s, same offered load):

| Arm | TTFT median / p90 | Later-turn TTFT, median / p90 | Prefilled on decode | Computed, prefill / decode |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 56.5 / 67.5 s | 59.7 / 68.4 s | 0 | 95.8% / 0 |
| Policy 1, pools pre-faulted | 14.4 / 46.8 s | 3.2 / 33.7 s | 0 | 24.4% / 0 |
| Policy 2, decode host tier 192 GiB | 0.3 / 27.5 s | 0.3 / 0.7 s | 172 | 21.5% / 3.6% |
| Policy 2, decode host tier 1 GiB | 0.4 / 27.8 s | 0.3 / 4.4 s | 143 | 38.0% / 3.0% |

Without the host tier, 29 warm turns found their prefix gone from decode's GPU, took the
prefill hop and recomputed their whole prompt.

GLM-4-32B at the same arrival times: later-turn TTFT 0.2 / 0.4 s with policy 2 against
0.5 / 20.0 s with policy 1.

## What read-back still adds

"No read-back" runs no plugin and no KVCR pools: the turns over the threshold recompute their
whole prompt. (The DeepSeek-R1-Distill arms kept their pools, and its read-back arm ran the whole
first policy.) The difference depends on how many such turns there are and on whether the
prefill GPU is the bottleneck.

| Model | Tokens still read back | Wall, without / with read-back | Gain |
| --- | ---: | ---: | ---: |
| DeepSeek-R1-Distill-Qwen-32B | 2.8% | 205.3 / 205.6 s | none |
| GLM-4-32B | 3.0% | 157.0 / 158.4 s | none |
| Llama 3.1 8B, capped | 1.6% | 139.0 / 132.8 s | 4.5% |
| DeepSeek-V2-Lite, capped | 8.1% | 250.1 / 182.4 s | 27% |

## Costs

- **The decode worker becomes the bound.** Policy 2 hands requests to it sooner, so more
  streams generate at once and each is slower. Generation speed of one stream, median, baseline
  / policy 1 / policy 2, closed loop: GLM 39.4 / 30.3 / 27.4 tokens/s; DeepSeek-R1-Distill
  34.3 / 26.5 / 16.7; Kimi 30.6 / 26.8 / 18.4. Overall output throughput still rises: GLM
  73 / 210 / 264 tokens/s, DeepSeek-R1-Distill 75 / 123 / 202, Kimi 62 / 104 / 199.
- **At equal offered load the local prefills themselves cost little.** DeepSeek-R1-Distill at
  recorded arrival times: 29.7 tokens/s per stream with policy 2 against 30.0 with policy 1
  (baseline 34.4). GLM: 37.0 against 38.5.
- **A decode worker that cannot hold its streams queues them itself.** Llama with full outputs
  has 32 prompts of about 50k tokens against 786k tokens of decode GPU cache. At `T` = 5,688 the
  locally prefilled requests wait inside the decode engine (their median TTFT is 7.4 s; 12.2 s
  over all requests), wall is 426 s and one stream generates at 22.1 tokens/s. At `T` = 2,048
  with no read-back, 61 warm turns take the prefill hop and recompute three quarters of their
  prompt tokens, which slows arrivals at decode: 412 s, median TTFT 0.3 s for the locally
  prefilled requests and 2.1 s over all, 27.9 tokens/s. Policy 1 took 553 s.

## Pool pre-fault

Llama 3.1 8B, outputs capped, policy 1:

| KVCR pools | Wall | TTFT p90 | Prefill computed | Read-back, end to end (copying) | Blocks past the deadline |
| --- | ---: | ---: | ---: | ---: | ---: |
| As mapped | 410.1 s | 108.5 s | 28.1% | 4.24 s (1.34 s) | 466 |
| Pre-faulted | 326.8 s | 73.7 s | 22.4% | 3.59 s (1.35 s) | 0 |

First writes to an untouched pool page ran at about 1.2 GB/s against 4.6 GB/s afterwards. The
patch faults 256 GiB in 204 s at start.

## When the working set fits on prefill

Same workload in every row; only prefill's cache differs. "Fits" rows run no plugin.

| Model | Configuration | Prefill GPU cache | Prefill host tier | Wall | Output tokens/s | Median TTFT | Prefill computed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GLM-4-32B | Prefill GPU cache holds all sessions | 1.41M tokens | 16 GiB | 189.8 s | 218.3 | 2.6 s | 22.7% |
| | Prefill host memory holds all sessions | 137k tokens | 64 GiB | 195.5 s | 211.9 | 3.5 s | 22.7% |
| | Too small; overflow on decode (policy 1) | 137k tokens | 16 GiB | 200.2 s | 206.9 | 4.0 s | 22.7% |
| | Too small; no overflow (baseline) | 137k tokens | 16 GiB | 567.5 s | 73.0 | 70.1 s | 96.8% |
| DeepSeek-R1-Distill-Qwen-32B | Prefill host memory holds all sessions | 131k tokens | 192 GiB | 239.7 s | 172.8 | 7.2 s | 22.7% |
| | Too small; overflow on decode (policy 1) | 131k tokens | 32 GiB | 285.1 s | 145.3 | 19.4 s | 24.9% |
| | Too small; no overflow (baseline) | 131k tokens | 32 GiB | 556.3 s | 74.5 | 64.9 s | 99.6% |

"Too small" is made by capping prefill's cache. On GLM the cap is the only reason the working
set (650k tokens) overflows: uncapped, it fits. On DeepSeek-R1-Distill an uncapped GPU cache
holds about 333k tokens, so it overflows regardless. Overflowing to decode costs 2% of wall
against prefill host memory on GLM and 19% on DeepSeek-R1-Distill, where a read-back takes
3.6 s against 0.6 s and prefill's 32 GiB host tier failed 1,599 promotions.

## Limits of these measurements

- One prefill and one decode worker on one host. Copies between them are same-host memory
  copies, and the decode worker that holds a session's KV is always the one that decodes it.
- The cohort keeps each session's first eight calls or fewer, so cold first prompts are 17 of
  the 22.7 points no policy can avoid. Over whole sessions 96% of prompt tokens repeat.
- The closed loop starts all 32 sessions cold together, which sets the p90 and p99 of the
  overall TTFT in every arm.
- The threshold bounds one pause. Nothing here limits how many local prefills a busy decode
  worker takes, and no run had a decode worker serving sessions it did not already hold.

## Reproducing

`bench/compare.sh` runs the baseline, policy 1 and policy 2 for one model and prints a table;
the settings of each model are in `bench/configs/`. A policy 2 arm is `SPILL_POLICY=readback`
(or `off`) with `LOCAL_PREFILL_TOKENS` set and `DECODE_HOST_BYTES` sized for the sessions.

```bash
bash bench/compare.sh bench/configs/glm-4-32b.env /models/glm-4-32b-0414 results/glm
```

The runs above were made with an earlier, host-specific runner, with each arm's workers and its
client pinned to their own CPU cores. Policy 2 arms marked "no read-back" ran `SPILL_POLICY=off`
with no KVCR pools, which `compare.sh` does not do: its policy 2 arm has read-back.
