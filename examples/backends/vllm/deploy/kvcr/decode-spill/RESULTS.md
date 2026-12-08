<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Decode spill validation

Tests ran on a single eight-GPU A100-SXM4-80GB host. Each prefill and decode group used the same TP width, model and KV geometry. KVCR came from commit `8839674b25`, with stock vLLM 0.34.0 and NIXL 1.5.2. All routed move and fetch hints traveled on inference requests.

The isolated placement controls used the original pressure-only selection. Set `MOVE_POLICY=pressure` on a fresh deployment of the current branch to reproduce them. The normal serving policy and the loaded trace results are described in [AGENTX.md](AGENTX.md).

## Spare decode under normal HTTP traffic

Each deployment has one prefill worker (P), one spare decode worker (D0), and a separate decode worker serving every measured HTTP request (D1). The benchmark pins seed, carrier and resumed requests to D1 and checks each response's actual worker ID. D0 receives a startup probe and stays out of the inference path. Each cell below shows readback only → move plus readback. Both arms can recover any matching history that D0 already has. TTFT starts when the client submits the request.

| Model and placement | Tokens recomputed | Median TTFT | p90 TTFT | Time for all resumes | Matching continuations |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 4B, TP2 | 8,352 → 160 | 212 → 241 ms | 215 → 246 ms | 4.71 → 5.18 s | 16/16 |
| Llama 3.1 8B, TP1 group A | 16,464 → 80 | 1,091 → 1,054 ms | 1,110 → 1,083 ms | 9.06 → 8.78 s | 8/8 |
| Llama 3.1 8B, TP1 group B | 16,464 → 80 | 1,074 → 1,078 ms | 1,104 → 1,111 ms | 8.93 → 8.98 s | 8/8 |
| Llama 3.1 8B, TP2 | 16,464 → 80 | 665 → 660 ms | 670 → 699 ms | 5.80 → 5.86 s | 8/8 |

Qwen used 16 disjoint 512-token excerpts from the Dynamo planner design, each with a ten-token follow-up. D1 retained eight history blocks in both arms. Before resuming, D0 held zero with readback only and all 128 with spill. The full arm recovered 1,152 MiB from D0. All 64 generated IDs matched both cold inference and native GPU prefix hits. Seeding the histories and issuing the carriers took 7.44 and 7.49 seconds. In this short-context shape, the remote reads saved prefill computation and added client latency.

Llama used eight disjoint 2,048-token excerpts from Dynamo's Kubernetes API reference with ten-token follow-ups. Spill moved 64 prefix blocks into an otherwise empty spare and supplied 2 GiB on resume. All four generated IDs matched for every history at both TP widths. At TP1, group A ran readback only first and group B reversed the order, on disjoint GPU groups with separate CPU affinity. One group improved and the other was essentially flat. At TP2, client mean TTFT rose from 657.9 to 663.4 ms while the median fell from 665.0 to 659.6 ms. This sample demonstrates compute savings. The end-to-end difference on natural HTTP traffic is small relative to run-to-run variation. The controlled TP1 latency gain below reproduced on the same GPU pair.

## Tensor-parallel integrity

On fresh deployments, seed 313 created eight contiguous 16-token Qwen blocks only on prefill. A three-token unrelated HTTP completion carried the move. All eight proposed hashes appeared on decode and disappeared from prefill. The verifier then ran the original 129-token prompt locally at decode.

| TP per worker | A100s used | Bytes per rank stripe | Bytes per logical row | Prefill source-write bytes | Cached tokens on decode | Cold / restored greedy token |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2 | 4 | 1,179,648 | 2,359,296 | 18,874,368 | 128 | 12051 / 12051 |
| 4 | 8 | 589,824 | 2,359,296 | 18,874,368 | 128 | 12051 / 12051 |

The TP4 run used the packaged reviewed runtime. The TP2 direct integrity check also works on the predecessor move-only runtime. The separate TP2 resume experiments below exercise the reviewed router in both directions.

## Placement controls and token integrity

The Qwen TP2 isolation test seeded 16 disjoint 512-token histories at prefill. After each seed, an unrelated three-token HTTP request could carry a move. All 16 resumes then arrived over HTTP with 515 input tokens apiece. The GPU and primary caches were small enough to expel those histories. Entries in the spare column count complete history blocks immediately before the first resume. TTFT includes queue and transport time.

| Qwen TP2, prefill-only seeds | Spare blocks out of 128 | Tokens recomputed at prefill | Resume p50 / p90 TTFT |
| --- | ---: | ---: | ---: |
| Off | 0 | 8,240 | 220 / 225 ms |
| Readback only | 0 | 8,240 | 222 / 227 ms |
| Original move only | 128 | 8,240 | 235 / 239 ms |
| Move and readback | 128 | 48 | 255 / 262 ms |

The full arm fetched 128 logical blocks from decode, totaling 1,207,959,552 bytes (1,152 MiB). It avoided 8,192 tokens of prefill compute. The 16 resumes took 5.46 seconds, versus 4.91 seconds with readback only. Seed and carrier service occupied 3.44 and 3.52 seconds respectively. The original move-only values come from the predecessor runtime. The other three arms used the same reviewed runtime. The later duplicate-ancestry fix restricts reclamation of unmatchable duplicates.

All 16 remotely restored four-token continuations matched vLLM's native GPU prefix-hit control. The worker reported 8,192 device hits in that control. Fifteen of 16 also matched cold recomputation. For the remaining session, the third-token log probabilities were close enough for the winner to flip by 0.03125. The remote and native hits agreed on the full top-five log probabilities at all four positions.

With the same Qwen workloads seeded through normal disaggregated HTTP inference, the serving decode worker already held all 128 history blocks in every arm. Off recomputed 8,240 tokens (244/250 ms p50/p90). Readback only recomputed 48 (283/296 ms) and full spill also recomputed 48 (278/285 ms). Readback only obtained eight blocks locally and 120 from decode. Full spill obtained all 128 from decode. In this topology all the compute savings were available with readback alone.

The Llama 3.1 8B prefill-only control used eight 2,048-token histories at TP1. On the same GPU pair and audited image, readback only recomputed all 16,408 tokens and took 1,198/1,234 ms p50/p90. Move and readback recomputed 24 tokens and took 1,139/1,164 ms. The spare returned 64 blocks (2 GiB) and all eight four-token outputs matched cold inference. Eight resumes took 9.43 seconds, down from 9.93 seconds, with 2.99 versus 3.07 seconds of seed/carrier service time. An earlier two-pair pilot had the same direction (1,287 to 1,227 ms p50 and 1,345 to 1,305 ms p90).

## Running the matched controls

Start each arm in a fresh run directory. Use `MOVE_POLICY=off` for ordinary disaggregated inference, `readback` to let prefill fetch existing decode copies, and `on` for moves plus readback. Use the same model, pool sizes and benchmark inputs in every arm. Allow both workers to finish registration and wait for `$RUN_DIR/decode-ready`.

For the Qwen3-4B-Instruct-2507 TP2 benchmark, use the following settings with the launcher in the [README](README.md).

```bash
export TP_SIZE=2 GPU_IDS=0,1,2,3 BLOCK_SIZE=64
export PREFILL_SLOTS=8 DECODE_SLOTS=256 CPU_OFFLOAD_BYTES=201326592
export MAX_MODEL_LEN=1056 _PROFILE_OVERRIDE_VLLM_KV_CACHE_BYTES=201326592
example=examples/backends/vllm/deploy/kvcr/decode-spill
# In the serving shell, choose the arm and a fresh RUN_DIR, then run serve.sh.
# Run the driver in a second shell after registration.
python "$example/benchmark.py" "$RUN_DIR" --seed-mode http --output "$RUN_DIR/report.json"
```

The driver records the first streamed token at the client, final token IDs, worker IDs, managed-cache residency before the resumes, and worker counter deltas across the resumes. The workload is serial. The p90 is the nearest-rank sample quantile. All arms use the same setup and settling intervals. Seed/carrier service time and resume wall time exclude those imposed waits. `--seed-mode prefill-only` writes the histories through a local prefill canary to isolate the role of placement. Carriers and resumes still use the normal HTTP frontend.

### Sending user traffic to a different decode worker

Start the main launcher with the same settings and run the companion with a third disjoint GPU group and shared environment. The main launcher primes its paired decode worker (D0) once. D1 serves inference and advertises an independent KVCR pool. Start both processes in the same network and file discovery namespace.

```bash
EXTRA_DECODE_GPU_IDS=4,5 EXTRA_DECODE_SLOTS=8 bash "$example/serve-extra-decode.sh"
```

After the second worker registers, use its decimal worker ID from `$RUN_DIR/serving-decode.log`. The benchmark verifies the serving decode worker on every HTTP response. This command uses the default ports.

```bash
serving_id=$(sed -nE 's/.*WorkerKvQuery endpoint starting for worker ([0-9]+).*/\1/p' "$RUN_DIR/serving-decode.log" | head -n1)
python "$example/benchmark.py" "$RUN_DIR" --seed-mode http --decode-worker-id "$serving_id" \
  --other-decode-endpoints kvcr-serving-decode tcp://127.0.0.1:23288 http://127.0.0.1:9013 \
  --corpus docs/fern/pages/developer-guide/knowledge-base/modular-components/planner/planner-design.md \
  --output "$RUN_DIR/report.json"
```

## Review findings

- The original spill chose blocks by external hash. A set of disconnected suffixes could occupy decode memory while offering a resumed request little prefix reuse. The revised policy walks the observed prefix tree from its roots, including for duplicate reclamation. It holds back a move that touches the carrier's own matched prefix.
- A move-only control confirmed the placement gap. Decode held all 128 history blocks, but prefill recomputed all 8,240 resume tokens. Admission now attaches a request-scoped fetch when a matching prefix has left prefill G2. A prior request-scoped fetch keeps its source. An independent move can share its envelope.
- A spare decode worker can remain silent indefinitely. The example issues a single local probe at startup to establish the first event on its stream. The observer can then enforce contiguous sequence numbers, including while that decode serves no client traffic.
- TP uses one inventory and one KVCR endpoint per DP scheduler. The TP processes contribute rank stripes to a logical host row. Counting that row once at the scheduler avoids independent per-rank move decisions.

## Reproducing the 8B workload

Use the local Llama 3.1 8B model, eight sessions, eight blocks per history and a 256-token block. Set these variables for both launchers. The 512 MiB GPU cache limit applies to each rank. The primary host tier limit applies to each worker.

```bash
export BLOCK_SIZE=256 MAX_MODEL_LEN=2305 CPU_OFFLOAD_BYTES=536870912
export PREFILL_SLOTS=8 DECODE_SLOTS=128 EXTRA_DECODE_SLOTS=8
export _PROFILE_OVERRIDE_VLLM_KV_CACHE_BYTES=536870912
```

For the prefill-only control, run `benchmark.py` with `--sessions 8 --seed-mode prefill-only`. For the HTTP workload, give the same driver `--sessions 8 --seed-mode http`, the serving worker pin and its endpoints, plus `--corpus docs/fern/pages/reference/kubernetes-api/additional-resources/api-reference-k8s.md`. Keep the paired decode worker available for spill. Each JSON report includes the corpus digest and the actual number of submitted prompt tokens.

## Verification artifacts

The full-spill controls use the prefix-aware router from commit `ea35386`. The corresponding runtime wheel SHA-256 is `d1fdedc3a79267d6f88cc656a8c383054f8f261d955ca818ce1c3ced02f50448`. The optional cutoff and its independently calibrated results are documented in [ROOFLINE.md](ROOFLINE.md). The test host retains reports, worker and inventory logs, verifier receipts and launch commands under `/raid/wafrank/dynamo-decode-build/tp-review` and `/raid/wafrank/dynamo-decode-build/evidence/tp2-benefit`.

The router policy and scheduler suites passed 514 tests and 115 benchmark smoke cases. Clippy passed for all targets with warnings treated as errors.

```bash
cargo test --locked --all-targets -p dynamo-router-policies -p dynamo-scheduler
cargo clippy --locked --all-targets --no-deps -p dynamo-router-policies -p dynamo-scheduler -- -D warnings
```
