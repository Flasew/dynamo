<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# When is it faster to read a prefix from decode?

The decision is whether to recompute a prefix on prefill or read it back from the paired decode worker. A prefix that is already in the prefill engine's cache takes its ordinary local path. This model concerns a serial request with a confirmed external copy. Under concurrency, queue length, link sharing and opportunity cost can change which path wins.

The saturated AgentX experiment measures useful prefix work, host-tier read amplification and the gap to a finite-staging ceiling with both TP2 groups serving. [Loaded trace measurements](AGENTX.md)

## Measured crossover at TP2

The independent calibration selected **recompute** for both held-out workloads. Qwen had no fitted crossover in the measured range. Llama crossed at **2,816 remote tokens**. The 2,048-token Llama case was close enough that leaving out one calibration repetition could change the choice.

| Per-deployment fit | Qwen3 4B | Llama 3.1 8B |
| --- | ---: | ---: |
| Incremental prefill time saved per remote token | 0.0227 ms | 0.0415 ms |
| Fitted read setup | 47.2 ms | 40.7 ms |
| Effective payload slope | 5.02 GB/s | 5.04 GB/s |
| Held-out reusable tokens | 512 | 2,048 |
| Predicted additional prefill time if fetched | 50.7 ms | 8.9 ms |
| Measured additional prefill time if fetched | 28.4 ms | 14.9 ms |
| Predicted additional time, omitting one repetition | 28.1 to 63.6 ms | −5.7 to 16.8 ms |

The model got both directions right. It overestimated Qwen's penalty by 22.3 ms and underestimated Llama's by 6.0 ms. The first read in each fresh deployment incurred a large setup cost. Each fit includes this observation. The single cutoff cannot distinguish a first use from a warm peer. On the independent 3,072-token Llama calibration trials, recovered prefixes beat cold prefill service by 17.8–24.6 ms across all three trials. The 1P1D calibration still recorded worse client TTFT there. The three-worker checks below keep the serving decode separate from the spare.

![Measured prefill compute savings and readback cost by prefix length for Qwen and Llama at TP2. Lines show the independent fit and dots show individual measurements.](roofline/roofline.png)

The samples used for the figure and fit are checked in. [Qwen TP2 samples](roofline/measurements/qwen-tp2.json) · [Llama TP2 samples](roofline/measurements/llama-tp2.json)

### Gap to the faster measured path

We applied those cutoffs to fresh three-worker runs. All seeds, carriers and resumes used the ordinary HTTP frontend and the separate serving decode. The reference is the faster mean prefill service time from the two measured choices on the same workload. This is an empirical reference for a placement decision. A hardware peak is a different limit.

| Held-out workload | Recompute P time | Always-fetch P time | Fitted policy P time | Observed gap from faster arm | Client p90, recompute / always fetch / fitted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen TP2, 512 tokens, 16 sessions | 33.52 ms | 61.97 ms | 32.82 ms | −0.70 ms | 215 / 246 / 215 ms |
| Llama TP2, 2,048 tokens, 8 sessions | 102.07 ms | 116.95 ms | 102.35 ms | +0.28 ms | 670 / 699 / 651 ms |

The no-crossing Qwen cutoff was 32,769 tokens, one beyond the router's matching window. Llama used 2,816 tokens. The spare still held all 128 Qwen blocks or all 64 Llama blocks before the resumes. Both arms sent zero readback bytes at their held-out length. Every Qwen and Llama continuation matched the corresponding cold control. At these two lengths the fitted policy was within 0.7 ms of the fastest mean prefill arm. The Qwen difference is consistent with ordinary variation across deployments. Llama's client mean was 620 ms versus 658 ms for recomputing without spill, while prefill service differed by 0.28 ms. The larger client difference includes downstream variability. The cutoff deployment raised the maximum context to 3,200 for the subsequent long-prefix test and held the 512 MiB per-rank GPU byte budget fixed. Both configurations used 32 physical 256-token GPU blocks. vLLM reported 7,876 versus 7,376 effective tokens because its maximum-concurrency calculation rounds each maximum-length request up to whole pages. Prefill reported zero hidden GPU or primary-cache hits on the held-out replays.

**Above the cutoff**, two fresh 3,072-token Llama excerpts exercised the same TP2 deployment. We first measured a cold HTTP request on the serving decode, then seeded the spare via a pinned HTTP request and displaced the history from all three tiers on prefill and the serving decode. Each resumed request restored all 12 blocks from the spare (384 MiB), and all eight generated IDs matched cold inference. Prefill service changed from 165.70 to 165.32 ms and from 164.98 to 150.97 ms. The fitted cost model predicted 6.98 ms of prefill savings at this already-calibrated length. The two new natural-language histories averaged **7.20 ms**. Client TTFT increased by **11.19 ms** on average. This is a readback positive control with a deliberately seeded spare. The held-out pressure workload separately demonstrates how eight-block moves populate spare decode memory.

On the same running Llama cutoff deployment, the check can be repeated after the 2,048-token benchmark. Supply the same local API-reference corpus, set the listening port and use an unused excerpt offset.

```bash
PYTHONPATH="$example" python "$example/roofline/above_cutoff.py" "$RUN_DIR" \
  --port "${DYN_HTTP_PORT:-8000}" --corpus "$corpus" --samples 2 \
  --output "$RUN_DIR/above-cutoff.json"
```



## The two costs

Let `n` be the number of **matching remote tokens** and `b` the logical KV bytes per token across all ranks. The amount read or written is `n × b`. For BF16 grouped-query attention, `b = 2 × layers × KV heads × head dimension × 2 bytes`. TP divides the row among ranks. Doubling TP can speed recomputation while the host-to-host read still carries the same number of bytes.

For a prefix starting at the beginning of the prompt, an approximate dense compute requirement is

```text
F(n) ≈ 2 × transformer matrix parameters × n
       + 2 × layers × query heads × head dimension × n × (n + 1)
```

The second term counts QK and AV with causal attention. The matrix counts below use the two-dimensional weights in the model's transformer layers. Embedding lookup, final-token projection, normalization, launch costs, inter-rank communication and imperfect kernel utilization are outside this arithmetic estimate. Using the dense BF16 peak of 312 TFLOP/s per A100 gives an optimistic device arithmetic time. [NVIDIA A100 specifications](https://www.nvidia.com/en-us/data-center/a100/)

| Model | Prefix | Logical KV | Approximate FLOPs | Ideal compute, TP1 / TP2 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 4B | 512 tokens | 72 MiB (144 KiB/token) | 3.80 TFLOP | 12.2 / 6.1 ms |
| Llama 3.1 8B | 2,048 tokens | 256 MiB (128 KiB/token) | 29.69 TFLOP | 95.2 / 47.6 ms |

Reading the prefix has a setup cost, a KVCR host-to-host transfer and a later copy from the local primary host tier to GPU. With `u` observed host-to-host bytes/second and `v` aggregate host-to-GPU bytes/second, perfect pipelining could approach `max(nb/u, nb/v)` for the two payload stages. This vLLM path promotes the requested blocks into the primary tier before scheduling their GPU loads. Its serial estimate includes both stages and setup. Rank-local GPU copies may overlap. The nominal NVLink GPU-to-GPU rate does not describe the CPU-managed remote read.

## Which stages take time

The following averages use isolated, validated vLLM metric intervals. Each row is one recovered prefix. “Promotion” includes the remote transfer, and “lookup” includes promotion. The GPU column is per rank. Add only disjoint stages when estimating a critical path.

| Workload | Remote delivery | Effective remote GB/s | Promotion / total async lookup | Host-to-GPU copy | Prior background write |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen 4B TP2, 512 tokens | 19.0 ms | 3.97 | 20.0 / 20.6 ms | 4.4 ms per rank | 90.2 ms |
| Llama 8B TP1, 2,048 tokens, group B | 57.5 ms | 4.67 | 58.5 / 59.1 ms | 10.9 ms | 231.0 ms |

The Qwen receiver spent 0.76 ms waiting for the hint. Ideal overlap of its measured remote and GPU copies could hide at most about one 4.4 ms rank copy if ranks proceed in parallel. The observed lookup already accounts for most of the read time. For the Llama TP1 case, merging those stages could hide roughly 11 ms. These are bounds using observed rates on this host. A faster transfer implementation would move those bounds.

In the paired Llama TP1 run, each 256 MiB background write took 231 ms (1.16 GB/s), including 217 ms of transfer submission.

Spilling also consumes resources on the first turn. For Qwen the eight-block background move wrote 72 MiB at 0.84 GB/s, including about 62 ms in transfer submission. The benchmark spaces carriers to allow background progress. If one staged prefix yields `k` later reads, its resource cost per read includes `write_cost/k`. An unused prefix incurs the entire write cost. Duplicate cleanup releases prefill space with zero payload. Foreground TTFT savings and the sustainable background spill rate are separate deployment limits.

## A one-number deployment policy

On a fresh paired deployment, measure the prefill worker's RPC service time for the same prompt with a cold cache, a native GPU prefix hit, and verified remote delivery after displacing the prefix from prefill. Pair prefill and decode spans by request ID. A warm decode worker can substantially shorten client TTFT independently of prefill. The service-time fit uses prefill spans. The held-out check measures the client.

The calibration uses three disjoint random-token prefixes per length at 256, 1,024 and 3,072 tokens. The 512-token Qwen and 2,048-token Llama workloads use unrelated natural-language histories. Fit the following two costs separately for each model and TP width.

```text
Saved(n) = c × n                from cold P time minus native-hit P time
Read(n)  = f + r × n × b        from remote P time minus native-hit P time
```

The fit uses least squares with nonnegative rates and setup time. Read a prefix when `Saved(n) > Read(n)`. When `c > r × b`, the deployment threshold is the first full block strictly above `f / (c − r × b)`. If the fitted read cost grows at least as quickly as the saved compute, the model recommends recomputation throughout the measured range. The report also refits while leaving out each repetition in turn. Three repetitions measure sensitivity and do not give a production tail-latency guarantee.

Admission needs one integer, `MIN_READBACK_TOKENS`. It counts the matched complete blocks actually missing from prefill G2 and observed at decode. Leaving it unset preserves the original cache-capacity behavior. A value above `512 × BLOCK_SIZE` suppresses this classifier's readbacks because it matches at most 512 blocks per request. The move policy can still free prefill slots. For a pure latency goal on a no-crossing deployment, `MOVE_POLICY=off` also avoids the outbound write. An unrelated future turn determines whether an eight-block staging batch participates in a longer reusable prefix, so the read threshold applies only at booking of the actual resumed turn.

## What limits the gain

- **The normal disaggregated handoff still runs.** A hit at prefill still leaves the prefill-to-serving-decode NIXL handoff and first-token work. A naive comparison against a warm end-to-end request also warms that serving decode. At Qwen TP2, the 1P2D prefill RPC means were 33.5 ms cold, 30.9 ms with a native hit and 62.0 ms with a remote hit. A hypothetical free read with native-hit performance can save approximately 2.7 ms on this measured prefill span. The real read added about 31 ms over native. These are exposed RPC times, including the different work on the residual suffix.
- **Write and read bandwidth differ.** The Qwen move submitted data considerably more slowly than the later read delivered it. Inventory confirmation measures arrival. Overlapping moves and reads would contend for resources, an effect the serial workload does not quantify. Improving background submission or reducing duplicate payload is a separate opportunity from shortening the resume.
- **The reuse probability matters.** High prefill occupancy shows that space is valuable. It gives no estimate of how often the next moved prefix will be read. Root-first placement and bounded batches make a prefix usable. An observed-reuse or session policy would need a separate workload test to justify its added state.
- **Matching TP widths do not divide host-to-host bytes.** Each logical block contains every rank's stripe. Host memory placement, CPU scheduling, the UCX transport and the number of concurrent requests affect the effective rates. Calibrate against the deployed topology when pricing latency. A capacity goal can still select spilling even when recomputation is faster.

## Reproducing the calibration

Start one prefill and one decode group on a fresh, otherwise idle deployment. Use `MOVE_POLICY=readback`, `TP_SIZE=2`, `MAX_MODEL_LEN=3200`, `CPU_OFFLOAD_BYTES=536870912`, `_PROFILE_OVERRIDE_VLLM_KV_CACHE_BYTES=805306368` and `DECODE_SLOTS=512`. Use `BLOCK_SIZE=64 PREFILL_SLOTS=52` for Qwen and `BLOCK_SIZE=256 PREFILL_SLOTS=16` for Llama. The larger GPU and primary caches accommodate the 3,072-token cold request. The driver uses unrelated worker-local canaries to expel each target from the fast tiers before readback and validates the cold/native/remote cache counts plus KVCR byte counters. The calibration and held-out benchmark use separate deployments.

```bash
example=examples/backends/vllm/deploy/kvcr/decode-spill
PYTHONPATH="$example" python "$example/roofline/calibrate.py" "$RUN_DIR" \
  --lengths 256 1024 3072 --samples 3 --churn-decode --settle-before-read 6 --output "$RUN_DIR/calibration.json"
# Set target to 512 for the Qwen workload and 2048 for the Llama workload.
python "$example/roofline/fit_stages.py" "$RUN_DIR/calibration.json" --target "$target"
```

To regenerate the figure from the checked-in samples, run `python "$example/roofline/plot_costs.py" "$example/roofline/measurements/qwen-tp2.json" "$example/roofline/measurements/llama-tp2.json" roofline.png`.

The driver defaults to the example's HTTP and system ports. Override `--url`, `--prefill-metrics` and `--decode-metrics` together for another set of ports. `fit_stages.py` needs only Python. The optional figure uses Matplotlib. Raw calibration samples include each request ID, observed residency and source counters.

## Outstanding writes change the operating point

We also ran the same independent calibration with no settling interval after evicting both workers' fast tiers. All nine samples per model passed the residency and byte checks. Remote requests arrived 2.5–3.9 ms after the last long decode churn request. The resulting fit predicted 183 ms of extra prefill service at 512 tokens on Qwen and 267 ms at 2,048 tokens on Llama. The actual held-out differences were 28.4 and 14.9 ms. In the Llama telemetry windows, hint wait averaged under 1 ms, remote delivery averaged 289–369 ms and concurrent local fills at decode averaged 279–300 ms. The timers overlap, so they do not establish exactly how much time one job spent behind another.

We repeated the calibration at the same three lengths with the six-second drain used before the held-out resumes. Both calibrations are retained. The tested cutoff comes from the settled regime. A single rate cannot represent both an idle destination and one busy absorbing writes. A deployment with sustained transfer pressure can choose a more conservative cutoff using its corresponding calibration.

The tested cutoff implementation is `daab4ab`. Its runtime wheel SHA-256 is `0ff5de40ba366b70ce68f93c416c8523caaf8c3e1d4eb7498f8dd5a6ca0692e5`. The full calibration and validation logs, request traces and launch commands are under `/raid/wafrank/dynamo-decode-build/roofline` on the test host.
