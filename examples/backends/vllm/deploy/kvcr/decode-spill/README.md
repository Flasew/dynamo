<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Move prefill KV into spare decode memory

This example runs one prefill worker and one decode worker on the same host. Each gets a disjoint GPU group of the same tensor-parallel width, runs the same model, and uses a single full-attention cache group. When prefill's KVCR-managed host memory (G2) reaches 80% occupancy, a Dynamo admission policy can attach a `kv.move@1.0` action to an ordinary request going to prefill. It selects a usable duplicate or a prefix with observed reuse and otherwise lets the request proceed. The payload identifies blocks in prefill's cache and the control endpoint of the decode worker that should receive them. On a later matching prefill request, the classifier can attach a request-scoped `kv.fetch@1.0` pointing back to decode.

The TP integrity checks, matched controls and reproduction commands are in [RESULTS.md](RESULTS.md). The measured cost of restoring a prefix and the optional per-deployment cutoff are in [ROOFLINE.md](ROOFLINE.md).

The loaded TP2 AgentX runs, per-GPU power and utilization, end-to-end results and trace-specific roofline are in [AGENTX.md](AGENTX.md).

## Run the example

Build the Dynamo runtime bindings from this branch. The policy is statically linked into the bindings. Use vLLM 0.34.0, NIXL 1.5.2 and KVCR 0.3.0. The KVCR revision used here is `8839674b25a25a6f1a4361d92ddaa40382c4ba20`. In a configured Dynamo vLLM development environment, from this repository's root, run the following commands. Set `KVCR_DIR` to that KVCR checkout. The Dynamo build guide lists the system and Rust prerequisites. [Building from source](../../../../../../docs/fern/pages/developer-guide/advanced-customizations/building-from-source.md)

```bash
(cd lib/bindings/python && maturin develop --release --locked --features kv-indexer,select-service)
python -m pip install --no-deps -e . "$KVCR_DIR"

example=examples/backends/vllm/deploy/kvcr/decode-spill
export MODEL=/path/to/local/full-attention-model TP_SIZE=2 GPU_IDS=0,1,2,3
export RUN_DIR="$PWD/spill-run-$(date +%s)"
bash "$example/serve.sh"
```

For vLLM 0.34.0 with KVCR revision `8839674b25`, register the `kvcr_unserved_blocks` counter in vLLM's KVCR adapter before using transfer telemetry under load. The stock exporter raises an assertion the first time a remote operation reports unserved blocks. The supplied image overlay registers the counter and exercises all five metric families during its build. From the repository root, place the runtime wheel from this branch in a temporary build context with the example. [Compatibility patch](agentx/vllm-telemetry.patch)

```bash
image_context=$(mktemp -d)
cp -R "$example/." "$image_context/"
cp components/src/dynamo/vllm/handlers.py "$image_context/"
(cd lib/bindings/python && maturin build --release --locked --features kv-indexer,select-service --out "$image_context")
docker build -f "$image_context/agentx/Dockerfile" -t dynamo-kvcr:decode-spill-reuse "$image_context"
```

The overlay enables intra-node CUDA IPC and vLLM graph capture. Set `ENFORCE_EAGER=1` for the original eager smoke-test configuration.

Use a fresh run directory for each launch. The launcher starts the frontend and both workers, writes their configurations and logs under `RUN_DIR`, and uses file discovery. The defaults allocate 64 managed slots on prefill and 512 on decode. `PREFILL_SLOTS` and `DECODE_SLOTS` size those pools independently. `CPU_OFFLOAD_BYTES` sizes each worker's vLLM primary host tier. `GPU_IDS` lists prefill devices first, then decode devices. Each worker uses `TP_SIZE` GPUs and has one KVCR endpoint and logical block inventory per DP scheduler. A logical host row contains the stripes from the entire TP group. `MOVE_POLICY=on` is the normal reuse-aware policy, `readback` enables only fetches from decode, and `off` omits the classifier. The explicit `pressure` mode reproduces the original placement experiment.

For the isolated block-movement check, start a fresh deployment with `MOVE_POLICY=pressure`. From another shell in the same environment and network namespace, set `RUN_DIR` to the directory from the first shell and run the verifier on the fresh deployment once the model is ready and the launcher has created `$RUN_DIR/decode-ready`.

```bash
curl -fsS http://127.0.0.1:8000/v1/models
python examples/backends/vllm/deploy/kvcr/decode-spill/verify.py "$RUN_DIR"
```

The verifier warms a shared prefix, then seeds a distinct, contiguous prefix exclusively on prefill. A short, unrelated HTTP completion carries the move. The verifier checks every selected hash at both ends. It then reads the moved prefix directly on decode, checks the number of cached tokens and compares its greedy next-token ID with cold prefill for the same input.

### Run the prebuilt image on the test DGX

The dedicated Docker daemon on the test host has the image `dynamo-kvcr:decode-spill-reuse` with the current admission policy and vLLM 0.34.0 metric registration. The model directory below contains Qwen3-4B-Instruct-2507. The following commands use GPUs 0–3.

```bash
d=(sudo -n docker -H unix:///tmp/kvcr-dgx/docker.sock)
"${d[@]}" run -d --name decode-spill --runtime=nvidia --network host \
  --shm-size=8g --ulimit memlock=-1 --ulimit stack=67108864 \
  -e NVIDIA_VISIBLE_DEVICES=0,1,2,3 -e GPU_IDS=0,1,2,3 -e TP_SIZE=2 -e HF_HUB_OFFLINE=1 \
  -e MODEL=/model -e MOVE_POLICY=pressure -e RUN_DIR=/tmp/paired-run -e DYN_HTTP_HOST=127.0.0.1 \
  -e _PROFILE_OVERRIDE_VLLM_KV_CACHE_BYTES=1610612736 \
  -v /raid/wafrank/e2epoc/poc-model:/model:ro dynamo-kvcr:decode-spill-reuse
# Once /v1/models lists /model and both workers are registered
"${d[@]}" exec decode-spill python3 examples/backends/vllm/deploy/kvcr/decode-spill/verify.py /tmp/paired-run
"${d[@]}" stop decode-spill
```

## What changes on the decode server

Each worker runs vLLM's `MultiConnector` with two children. The first is `NixlConnector` for the usual disaggregated GPU handoff, with prefill as producer and decode as consumer. The second is `OffloadingConnector` with `TieringOffloadingSpec` and a process-local KVCR secondary tier. Decode therefore has a managed G2 pool as well as the GPU cache used for generation. Each pool advertises its own transfer endpoint and publishes a separate stream of KV events. On startup the launcher sends a single local, one-block inference probe to the paired decode worker. This initializes its inventory stream even when a different decode worker serves all user traffic. The launcher sets one engine block per offload chunk, integer external hashes and a common hash seed. The two workers share the same KV layout.

On decode, the example enables `DYN_VLLM_KVCR_DECODE_HANDOFF_ONLY=1`. When the prefill worker returns a complete NIXL pull handoff, the Dynamo vLLM handler sets the stock per-request `kv_load_tiers=[]` filter unless the request already supplied one. vLLM otherwise polls the secondary offload connector even when NIXL has matched, and a pending host promotion can defer the entire request. Decode can still deposit KV locally and serve it to the prefill worker. Ordinary local probes retain their usual lookup behavior. [Loaded failure and verification](AGENTX.md)

This configuration uses KVCR's existing request hint parser, managed block lookup and peer transfer implementation. The only router-to-worker path for the move action is the booked prefill request. KVCR uses its normal peer control and data paths to execute the action.

## What changes in Dynamo

The optional `kvcr-decode-spill` request classifier subscribes to the two vLLM event streams. The frontend shares its booking callback with the separately activated prefill chooser, including when a prefill binding is replaced. The callback runs once the scheduler knows the selected rank's advertised transfer endpoint. If it returns an action, the scheduler appends it to the existing request hint envelope, preserving prior actions and their numbering. A worker preview, a booking on another endpoint, or a full hint envelope cannot consume a move. The existing vLLM request handler forwards the envelope.

The dispatch gate runs before final worker selection and can recheck a queued head. This operation needs the actual carrier worker and has no reason to delay inference. Booking supplies that worker directly. With no prefill request in flight to carry a new hint, the policy waits for the next booking.

## How the policy chooses blocks

- Count distinct external block hashes from local, KVCR-owned CPU store and removal events. GPU blocks and vLLM's separate primary host tier do not contribute to the pressure calculation.
- Start considering moves at 80% prefill occupancy. First reclaim up to eight duplicate blocks whose complete prefix already resides at decode. This can free prefill slots even when decode has reached its staging ceiling.
- For a new copy, look for a prefix shared by two different recent prefill bookings. Identical token sequences alone can be a retry. Keep the last 64 bookings and their first 512 block hashes. Consider up to four recently reused paths on an unrelated carrier. Move up to eight prefill-only blocks in root order if there is enough known history and destination space to make a later read eligible. Reserve at least 25% of decode slots for its own use.
- Prefer serving a qualifying remote read for the current request. A missing ancestor ends the usable prefix. An unrelated request carries a move only when the checks above find one.
- Suppress further proposals until the inventory shows the selected blocks at decode and absent from prefill, or five seconds elapse. KVCR processes the move asynchronously after receiving the request. A proposed action alone provides no evidence of completion.
- The launcher supplies one compatible pair. Each subscriber must observe its stream from sequence zero. A gap, disconnect or incompatible managed event disables spill for this run. Restart the frontend and both workers together to rebuild the two process-local inventories.

The classifier matches plain token blocks using both the parent and Dynamo's token-block hash, then uses the engine's external hash on the wire. It skips readback for salted, multimodal, LoRA and Eagle requests. The launcher sets KVCR's `opportunistic_query=false` so an advertised hash set limits the fetch to matching blocks.

## TP1 placement check on the original branch

On December 8, 2026, two A100-SXM4-80GB workers served Qwen3-4B-Instruct-2507 with 16-token blocks, 64 prefill slots and 512 decode slots. The frontend and workers used this Dynamo branch, based on `679f73f69a`, with unmodified KVCR `8839674b25` and the stock vLLM 0.34.0 KVCR adapter.

| Case | Prefill G2 | Decode G2 | Observed result |
| --- | ---: | ---: | --- |
| Prefill-only seed, then unrelated request | 53 → 45 | 1 → 9 | All eight hashes in the router hint appeared at decode and disappeared from prefill. KVCR recorded eight source writes totaling 18,874,368 bytes (18 MiB) and eight remote fetches at decode. |
| Shared prompt blocks from normal disaggregated requests | 64 → 56 | 121 → 121 | Eight duplicate blocks were reclaimed at prefill and retained at decode. The source-write byte counter and decode remote-fetch counter were unchanged across the carrier. |

The first carrier had three prompt tokens and returned three generated tokens. A second cold deployment of the packaged image reproduced all eight source-only moves with verifier seed 43. The scheduler suite passed 394 tests and the router policy crate passed 120, including the ZMQ inventory regression.
