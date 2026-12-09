<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Spill to decode: measurements

One host, eight A100-SXM4-80GB GPUs, 2 TB RAM, loopback only. Dynamo `679f73f` plus this branch,
KVCR `8839674`, vLLM 0.34.0 with the KVCR adapter patched to register `kvcr_unserved_blocks`.
Every arm is one prefill worker and one decode worker of the same tensor-parallel width in its
own container, with the same settings except `SPILL_POLICY`. The two arms of a pair run side by
side on four GPUs each, except Kimi-Dev-72B, whose arms ran one after the other on all eight.
Each number is one run.

## Summary

Closed loop, 32 concurrent sessions, no think time. "Off" is plain disaggregated serving with the
same pools and router queueing.

| Model | KV per token | Workload | Wall, off → spill | Throughput | Median TTFT, off → spill | Prefill tokens computed, off → spill |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| GLM-4-32B | 62 KB | scaled cohort, full outputs | 568 s → 198 s | 2.9× | 70.1 s → 4.1 s | 96.8% → 22.7% |
| GLM-4-32B | 62 KB | scaled cohort, outputs capped at 16 | 529 s → 148 s | 3.6× | 71.2 s → 12.9 s | 96.9% → 25.2% |
| DeepSeek-V2-Lite (MLA) | 31 KB | full cohort, outputs capped at 16 | 912 s → 317 s | 2.9× | 120.8 s → 21.7 s | 99.6% → 31.1% |
| DeepSeek-R1-Distill-Qwen-32B | 262 KB | scaled cohort, full outputs | 556 s → 336 s | 1.65× | 64.9 s → 24.0 s | 99.6% → 25.3% |
| Kimi-Dev-72B | 328 KB | scaled cohort, full outputs | 665 s → 400 s | 1.66× | 78.2 s → 31.6 s | 99.6% → 22.7% |
| Llama 3.1 8B | 131 KB | full cohort, outputs capped at 16 | 698 s → 403 s | 1.7× | 93.2 s → 42.0 s | 99.4% → 29.0% |
| Llama 3.1 8B | 131 KB | full cohort, full outputs | 729 s → 553 s | 1.3× | 86.0 s → 37.2 s | 99.5% → 26.7% |

At equal offered load (GLM-4-32B, trace arrival times stretched 4×, so neither arm is
saturated): later-turn TTFT is 0.6 s with spill against 64.8 s off at the median (25.0 s against
72.5 s at p90), prefill GPUs are 16% busy against 84%, and per-request output speed is unchanged
(38.5 against 39.3 tokens/s).

About 78% of this cohort's prompt tokens repeat an earlier prefix, so about 22% is the least a
prefill worker can compute. The policy reaches 23% to 31%.

## Workload

- **Cohort.** `holdout32`: 32 Claude Code sessions from the SemiAnalysis AgentX trace
  (`cc-traces-weka-062126`), each session's first eight calls or fewer; 217 requests, 8.87M
  prompt tokens (median 45.8k, maximum 88.8k), 124k output tokens. The trace has no text, so the
  replay synthesises token IDs per 64-token trace block and enforces the recorded output length.
- **Scaled cohort.** `holdout32-div3` keeps every third trace block of each request, for models
  with a 32k context: 2.96M prompt tokens (median 15.3k, maximum 29.6k), outputs a third as long.
  Shared prefixes stay shared.
- **Outputs capped at 16.** Same prompts, at most 16 output tokens. With full outputs the decode
  worker is the ceiling once prefill speeds up; the cap removes that ceiling to show the prefill
  side alone.
- **Replay.** Codex's `agentx/replay.py`, 32 sessions at once, a session's next request sent
  when its previous one completes (`--time-scale 0`), or no earlier than the recorded arrival
  time times four (`--time-scale 4`).

## Settings

| Model | TP per side | Block (256 tokens) | Prefill GPU KV | Prefill pool | Host tiers P / D | Decode pool | Queue frac |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama 3.1 8B | 2 | 32 MiB | 48 GiB/rank (786k tokens), both workers | 512 or 1024 slots (16 or 32 GiB) | 32 GiB (pair1), 64 GiB each | 8192 slots (256 GiB) | 30 to 150 |
| GLM-4-32B | 2 | 16 MiB | 4 GiB/rank (137k tokens) | 512 slots (8 GiB) | 16 GiB each | 8192 slots (128 GiB) | 30 |
| DeepSeek-R1-Distill-Qwen-32B | 2 | 64 MiB | 16 GiB/rank (131k tokens) | 512 slots (32 GiB) | 32 GiB each | 4096 slots (256 GiB) | 30 |
| Kimi-Dev-72B | 4 | 80 MiB | 8 GiB/rank (105k tokens) | 400 slots (31 GiB) | 48 GiB each | 3200 slots (250 GiB) | 30 |
| DeepSeek-V2-Lite | 1 | 7.6 MiB | 8 GiB (275k tokens) | 512 slots (3.8 GiB) | 8 GiB each | 8192 slots (62 GiB) | 60 |

Plugin parameters in every spill arm: `high_watermark 0.7`, `low_watermark 0.4`,
`pin_ttl_ms 120000`, and in every run after Llama pair1 `payload_min_idle_ms 15000`. KVCR
deadlines 30 s and 90 s. Decode writes handed-off prompts into its own tiers unless stated.

Most runs predate two fixes from a code review. Old blocks that decode has no room for no
longer hold back younger blocks that move for free, and a prompt's trailing partial block is no
longer counted as a block. The first applies only when decode's pool is above
`decode_fill_limit`, which happened in the Llama and DeepSeek-V2-Lite runs. Both were repeated
on the final code and came out the same: Llama pair6 (403.3 s against pair4's 401.4 s) and
DeepSeek-V2-Lite pair2 (316.5 s against pair1's 320.9 s). GLM-4-32B, DeepSeek-R1-Distill and
Kimi-Dev-72B were not rerun.

## Llama 3.1 8B

| Run | Arm | Outputs | Prefill pool | Queue frac | Wall | TTFT p50 / p90 / p99 | Computed | Read back | GPU hit | Prefill GPU busy |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| pair1 | off | full | 512 | 30 | 728.7 s | 86.0 / 98.5 / 104.8 s | 99.5% | 0 | 0.5% | 100% |
| pair1 | spill | full | 512 | 30 | 553.1 s | 37.2 / 102.8 / 119.4 s | 26.7% | 56.5% | 16.8% | 36% |
| pair2 | off | full | 512 | 100 | 734.1 s | 86.6 / 99.9 / 110.9 s | 98.7% | 0 | 1.3% | 100% |
| pair2 | readback | full | 512 | 100 | 539.8 s | 33.3 / 91.7 / 132.7 s | 31.4% | 50.2% | 18.4% | 45% |
| pair3 | off | 16 | 512 | 100 | 681.0 s | 90.7 / 106.5 / 111.0 s | 97.9% | 0 | 2.1% | 100% |
| pair3 | spill | 16 | 512 | 100 | 452.8 s | 46.4 / 116.3 / 157.1 s | 39.0% | 50.7% | 10.3% | 63% |
| pair6 | off | 16 | 1024 | 60 | 697.6 s | 93.2 / 106.4 / 111.2 s | 99.4% | 0 | 0.6% | 100% |
| pair6 | spill | 16 | 1024 | 60 | 403.3 s | 42.0 / 105.6 / 124.8 s | 29.0% | 69.1% | 1.9% | 58% |
| pair4 | spill | 16 | 1024 | 60 | 401.4 s | 41.2 / 94.1 / 115.7 s | 27.9% | 71.7% | 0.4% | 53% |
| pair4 | spill, decode pool filled only by moves | 16 | 1024 | 60 | 437.5 s | 60.0 / 93.9 / 98.3 s | 45.0% | 51.8% | 3.1% | 79% |
| pair5 | spill | 16 | 1024 | 150 | 380.8 s | 48.7 / 105.4 / 128.2 s | 32.7% | 45.6% | 21.8% | 62% |

- pair4 and pair5 compare spill variants and have no off arm; pair6 is the matched pair for
  pair4's settings.
- With full outputs the decode worker is the ceiling. It is 93% busy with the policy off and
  98% with it on, output rises from 171 to 225–231 tokens/s, and per-request output speed after
  the first token falls from 67 to 39 tokens/s because more requests decode at once.
- Later turns improve less than on the other models: median later-turn TTFT is 42.4 s against
  100.0 s in pair6, and the p90 barely moves (104.7 s against 108.0 s).
- Read-back only (pair2) matches spill. Decode already holds a copy of every prompt it was
  handed, so a move transfers nothing and the gain comes from reading back.
- A read-back of about 6 GB takes 4 to 5 s end to end, although the transfer itself runs at
  about 4.5 GB/s. Some wait past the 30 s deadline and are then recomputed: 10 blocks in pair1,
  837 in pair2, 1,316 in pair3, none in pair4, 1,328 in pair5 and 502 in pair6.
- With decode's own writes off (pair4, second row) the pool is filled only by moves that carry
  data. That path managed about 1 GB/s; 2,194 blocks were gone from prefill before they could be
  moved, and prefill computed 45% of the tokens.

## GLM-4-32B

| Run | Arm | Outputs | Wall | Output tokens/s | TTFT p50 / p90 / p99 | Later-turn TTFT p50 / p90 | Computed | Read back | GPU hit |
| --- | --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: |
| pair1 | off | 16 | 528.7 s | – | 71.2 / 84.1 / 86.8 s | 77.1 / 85.7 s | 96.9% | 2.7% | 0.4% |
| pair1 | spill | 16 | 147.9 s | – | 12.9 / 59.9 / 76.6 s | 10.8 / 31.3 s | 25.2% | 62.2% | 12.5% |
| pair2 | off | scaled | 567.5 s | 73.0 | 70.1 / 81.1 / 85.8 s | 72.8 / 82.0 s | 96.8% | 2.8% | 0.4% |
| pair2 | spill | scaled | 197.7 s | 209.6 | 4.1 / 50.6 / 67.1 s | 3.1 / 23.2 s | 22.7% | 69.1% | 8.2% |
| think4 | off | scaled, arrivals ×4 | 599.8 s | 69.1 | 61.9 / 71.7 / 78.8 s | 64.8 / 72.5 s | 85.6% | 10.0% | 4.4% |
| think4 | spill | scaled, arrivals ×4 | 599.8 s | 69.1 | 1.4 / 44.7 / 69.6 s | 0.6 / 25.0 s | 22.7% | 52.7% | 24.6% |

- pair2 ran on the final plugin code with the GPU groups swapped relative to pair1.
- In pair2 the decode worker is 99% busy with spill (91% off), and per-request output speed
  after the first token is 30.3 against 39.4 tokens/s: more requests decode at once. At equal
  offered load (think4) it is 38.5 against 39.3.
- All moves were zero-payload and all were confirmed (2,961, 2,448 and 2,357 blocks). No
  read-back missed its deadline; a read-back took about 1.1 s.
- "Later turns" are a session's third request onward. The p90 and p99 that remain are the cold
  first turns: all 32 sessions start within the first seconds of the run.
- "Read back" in the off arms is prefill's own host tier, not decode.

## DeepSeek-R1-Distill-Qwen-32B

| Arm | Wall | Output tokens/s | TTFT p50 / p90 / p99 | Later-turn TTFT p50 / p90 | Computed | Read back |
| --- | ---: | ---: | --- | --- | ---: | ---: |
| off | 556.3 s | 74.5 | 64.9 / 75.8 / 80.6 s | 68.3 / 77.6 s | 99.6% | 0 |
| spill | 336.1 s | 123.2 | 24.0 / 60.9 / 86.8 s | 24.1 / 52.2 s | 25.3% | 70.5% |

Same parameter count as GLM-4-32B with four times the KV bytes per token, so four times the
read-back volume for the same prompts. Prefill was 47% busy and decode 99%. The 32 GiB prefill
host tier was too small for the prefixes staged at once (329 promotion allocation failures).

## Kimi-Dev-72B

| Arm | Wall | Output tokens/s | TTFT p50 / p90 / p99 | Later-turn TTFT p50 / p90 | Computed | Read back |
| --- | ---: | ---: | --- | --- | ---: | ---: |
| off | 665.1 s | 62.3 | 78.2 / 91.2 / 96.7 s | 82.2 / 92.1 s | 99.6% | 0 |
| spill | 400.0 s | 103.6 | 31.6 / 74.7 / 104.6 s | 31.9 / 71.2 s | 22.7% | 76.9% |

Moonshot's 72B coding model (Qwen2 architecture, 80 layers); Kimi-K2 does not fit this host
twice. Each worker takes four GPUs, so the two arms ran one after the other on all eight.
Prefill was 39% busy and decode 99%; per-request output speed was 26.8 against 30.6 tokens/s.
Of 2,508 moved blocks 1,431 were zero-payload, all were confirmed, and no read-back missed its
deadline. A read-back here is the largest of the set: 76.9% of prompt tokens at 328 KB each.

## DeepSeek-V2-Lite (MLA)

| Run | Arm | Wall | TTFT p50 / p90 / p99 | Later-turn TTFT p50 / p90 | Computed | Read back |
| --- | --- | ---: | --- | --- | ---: | ---: |
| pair1 | off | 912.0 s | 119.9 / 139.5 / 144.0 s | 130.7 / 141.2 s | 99.6% | 0 |
| pair1 | spill | 320.9 s | 21.4 / 88.5 / 118.7 s | 21.2 / 71.1 s | 31.3% | 68.3% |
| pair2 | off | 911.8 s | 120.8 / 138.7 / 145.9 s | 130.7 / 140.1 s | 99.6% | 0 |
| pair2 | spill | 316.5 s | 21.7 / 95.4 / 114.9 s | 21.7 / 74.2 s | 31.1% | 66.8% |

This is the attention design of DeepSeek-V3, DeepSeek-R1 and Kimi-K2, which are too large to
hold a prefill and a decode copy on this host. vLLM stores the compressed latent (1,152 bytes per
layer-token) and reports the group as `mla_attention`; the plugin needed one line to accept it.
On A100 vLLM has a single MLA backend (`TRITON_MLA`), so prefill speed here says little about
newer GPUs. pair2 is the same pair on the final code with the GPU groups swapped. Every move
was zero-payload (8,323 and 7,964 blocks).

## What limits the gain

- **KV bytes against compute.** Read-backs share one path that moves about 4.5 GB/s while
  active. The fewer KV bytes a model stores per unit of prefill compute, the more the policy
  saves: GLM-4-32B (2 KV heads) and the MLA model gain 2.9× to 3.6×, the three models with
  8 KV heads (Llama 8B and the Qwen-architecture 32B and 72B) 1.3× to 1.7×.
- **The decode worker.** Once prefill stops being the bottleneck, a single decode worker of the
  same width is. Capping outputs shows the prefill-side gain; with full outputs part of it is
  absorbed by decode.
- **Cold first turns.** A session's first prompt has no prefix anywhere. In a closed loop that
  starts all sessions together those requests set the tail.
- **Read-back latency.** A fetch starts when the engine first looks the request up and needs
  several engine steps of bookkeeping on both workers. Too many at once miss the deadline and
  are recomputed after waiting; `PREFILL_QUEUE_FRAC` bounds that.

## Tried and dropped

- **A cap on blocks being read back at once** (500 blocks, Llama, frac 150): 545 s against 381 s
  without it. It pushed work back onto the GPU, which was the scarcer resource. Removed.
- **Decode as a pure move target** (`DECODE_SELF_OFFLOAD=0`): see Llama pair4. Kept as an option
  because it is the configuration in which `kv.move` carries data, not as a recommendation.

## Earlier branch on the same cohort

Codex's `kvcr-decode-poc` branch ran the same cohort and model (Llama 3.1 8B, TP2, full outputs,
its launcher and policy). Its two valid pairs: read-back only 169.6 against moves plus read-back
172.5 output tokens/s, and off 172.1 against moves plus read-back 168.7. Prefill computed 97% or
more of prompt tokens in every arm. Its off arm matches this one (170.8 tokens/s).

## Reproducing

`bench/run_arms.sh` starts the arms side by side from one image, waits for all of them, replays
the manifest against each and collects telemetry. The host needs only bash, docker and the GPUs;
the replay client and collectors (`bench/agentx/`) run in a helper container from the same image.
`bench/summarize_v2.py RESULTS_DIR` prints a block per arm and `bench/table.py RESULTS_DIR` one
table row per arm. `bench/scale_manifest.py` makes the scaled manifests from `holdout32`.
Example, GLM-4-32B pair2:

```bash
IMAGE=dynamo-kvcr-spill-to-decode:latest MODEL_DIR=/models/glm-4-32b-0414 \
ARMS="off spill" ARM_GPUS="4,5,6,7 0,1,2,3" TP_SIZE=2 BLOCK_SIZE=256 MAX_MODEL_LEN=32768 \
PREFILL_SLOTS=512 DECODE_SLOTS=8192 PREFILL_HOST_BYTES=17179869184 DECODE_HOST_BYTES=17179869184 \
PREFILL_GPU_KV_BYTES=4294967296 CONCURRENCY=32 PREFILL_QUEUE_FRAC=30 \
SPILL_PARAMETERS='{"high_watermark":0.7,"low_watermark":0.4,"pin_ttl_ms":120000,"payload_min_idle_ms":15000}' \
bash bench/run_arms.sh holdout32-div3.json RESULTS_DIR
```

The runs above were made with an earlier, host-specific version of this runner, with each arm's
workers and its client pinned to their own CPU cores.
