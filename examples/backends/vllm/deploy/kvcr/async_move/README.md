# Reclaim duplicate KVCR host blocks

This single-node PoC runs a Dynamo KV router, a state agent, one aggregated vLLM process per GPU and a separate observer. The observer watches the workers' KVCR-owned local DRAM inventory. With `MOVE_POLICY=on`, it asks a pressured source to move a duplicate prefix tail to a peer that already has the complete prefix. A complete destination hit can release the source slots without a KV payload transfer. The default is observation only. [Policy and integration points](POLICY.md) · [Two-worker mechanism test](NATIVE.md) · [Remote AgentX client](client/README.md)

## Build

Use Linux x86-64, Docker with BuildKit, the NVIDIA Container Toolkit and a CUDA 13-compatible driver. Allow storage for the image, Rust build and model. Build from the root of the fork.

```bash
git clone --branch poc/kvcr-async-move --single-branch https://github.com/Flasew/dynamo.git
cd dynamo
export POC=examples/backends/vllm/deploy/kvcr/async_move
export IMAGE=${IMAGE:-dynamo-kvcr-move:local}
docker build --network=host --ulimit nofile=65536:65536 --build-arg CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-8}" \
  -t "$IMAGE" -f "$POC/Dockerfile" .
docker run --rm "$IMAGE" python3 check_image.py
docker run --rm --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all --shm-size 1g --ulimit memlock=-1 -e UCX_TLS=tcp,sm,self,cuda_copy "$IMAGE" python3 verify_idle_move.py --patched-metrics --vllm-adapter
```

| Component | Source |
| --- | --- |
| Dynamo | This branch starts at `656d0b0254bb57ec842906e922188dc529f8ba8e`. The image builds its Python components and native bindings from the checkout. |
| KVCR | `Flasew/kvcr@dcce44cb1eddd9d9f9cd841d57cdfe3145a4e98c` plus [PoC measurement hooks](metrics.patch) in **both** arms. The immediate parent `72e2356081ba5fa250ef32c3e7f39869b3f1f514` is a separate negative control for idle socket ingress. |
| vLLM | The image uses public `vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1`. Release commit `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`. |
| Adapter | The deployment example's `fed7de909f894fbee0c45130376aed2e2c9bf0d3` uses `encode` and `decode`. PR #196 calls `encode_to_router` to populate its hash index. v0.34.0 supplies this interface. The build checks the original manager SHA-256 and applies [one metric registration](vllm-telemetry.patch) in both comparison arms. It registers PR #196’s lazily emitted `kvcr_unserved_blocks` counter with its two labels, `scope` and `reason`. The image check verifies the patched manager, exercises a real offload key and advertised control endpoint, and passes all five KVCR metric families through vLLM’s Prometheus collector. |

Adapter file SHA-256 was `893ab4334f738a25e011c4c1a6fc041e02a9bd24c730aa78fed7bb0451b4f74a` in vLLM 0.34.0 and is `129ae160ddb4b5948f149be4a906189c1cac1332c74d2e044de5f1809570a4e0` after the metric registration.

`VLLM_IMAGE` is a Docker build argument. A replacement must satisfy the image checks. Keep the built image identical for both arms and record its ID using `docker image inspect --format '{{.Id}}' "$IMAGE"`. [Original deployment example](https://github.com/ai-dynamo/dynamo/tree/656d0b0254bb57ec842906e922188dc529f8ba8e/examples/backends/vllm/deploy/kvcr) · [KVCR PR](https://github.com/ai-dynamo/kvcr/pull/196) · [vLLM release adapter](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/kv_offload/tiering/kvcr/manager.py)

The clean build and adapter check passed with Dynamo and its bindings at 1.8.0, KVCR 0.2.1, Torch 2.14.0, NIXL 1.5.2 and the base image's NCCL 2.31.2. We used `CARGO_BUILD_JOBS=48` for that build. The pinned vLLM base ships OpenTelemetry 1.40.0 although its vLLM package metadata requires 1.45.1 or newer. The inference and KVCR checks used tracing disabled.

## Start a comparison arm

Use an otherwise idle server. Run each arm in a fresh container. Process exit discards all primary and managed DRAM pools. Give the workers enough shared memory for the configured primary host tier. Allow the model cache to persist across arms. The default model is Qwen3-4B-Instruct-2507 at `cdbee75f17c01a7cc42f958dc650907174af0554` with a 131072-token request limit.

```bash
export GPU_IDS=${GPU_IDS:-0,1,2,3,4,5,6,7}
export DYN_HTTP_PORT=${DYN_HTTP_PORT:-8000}
export RESULTS=${RESULTS:-"$HOME/kvcr-move-results"}
mkdir -p "$RESULTS"
launch_arm() {
    local arm=$1
    docker run -d --name "kvcr-move-$arm" --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all --network host \
      --shm-size 32g --ulimit memlock=-1 --ulimit stack=67108864 \
      -e UCX_TLS="${UCX_TLS:-tcp,sm,self,cuda_copy}" \
      -v kvcr-poc-models:/models -e HF_HOME=/models \
      -v "$RESULTS:/results" -e RUN_DIR="/results/$arm" \
      -e GPU_IDS -e DYN_HTTP_PORT -e MOVE_POLICY="$arm" "$IMAGE"
}
launch_arm off
# Check every worker's startup in $RESULTS/off/worker-*.log.
curl -fsS "http://localhost:$DYN_HTTP_PORT/v1/models"
```

The launcher uses file discovery, TCP requests and ZMQ events inside the node. `DYN_ROUTER_WORKER_SELECTION_POLICY=kvcr` keeps reactive `kv.fetch` enabled in both arms. Only HTTP needs to be reachable from the client. Set `ADVERTISE_HOST` to a local non-loopback address reachable by all workers if automatic selection is unsuitable. Run controls within a trusted serving network. For a probe with two free GPUs, set `GPU_IDS=2,3` before launch.

Pass environment settings to `docker run` with `-e`. Supported settings include `MODEL`, `MODEL_REVISION`, `SERVED_MODEL`, `MAX_MODEL_LEN`, `BLOCK_SIZE`, `DTYPE`, `EAGER`, `_PROFILE_OVERRIDE_VLLM_KV_CACHE_BYTES`, `CPU_OFFLOAD_BYTES`, `MANAGED_SLOTS`, `PRESSURE`, `SYSTEM_PORT_BASE`, `EVENT_PORT_BASE` and `CONTROL_PORT_BASE`. The PoC supports homogeneous full-attention, single cache-group TP1 workers. The default event, control and system ports start at 23080, 23280 and 9010. Worker system ports start at the system base + 2. Each engine uses a private Prometheus multiprocess directory.

Run the remote client's smoke on a disposable deployment. On the measurement node start a cold deployment for the off run, capture the initial snapshot, run the client for 900 seconds, let requests drain and capture the final snapshot. Stop that container before starting the on run. Preserve the same worker configuration, model, readiness traffic, client cache, concurrency, seed, context limit and duration. Use a new results directory for each repetition.

```bash
docker stop kvcr-move-off
launch_arm on
# Repeat the same readiness checks, server snapshots and client command.
docker stop kvcr-move-on
```

## Interpret the counters

The PoC instrumentation counts the physical bytes freed when source invalidation settles for the complete-hit path. It counts a reuse hit once per tracked freed slot when a different key later completes a local DRAM delivery from that slot. This proves slot reuse and service, without quantifying the counterfactual hit rate. The move payload metric counts bytes submitted to NIXL for named-source moves, including submissions whose final disposition is uncertain. Complete-hit control frames have zero such bytes. Ordinary reactive transfers have their own counters. Run only the provided policy during measurement so the peer's cached-hit invalidations can be attributed to it.

The controller also reports peak observed duplication, samples over the occupancy threshold, candidate and submitted hints, unresolved blocks and inventory faults. Inspect these when a byte counter stays at zero. The KVCR `source_write` counter includes other traffic, so it cannot isolate move bytes during inference. [Native validation](NATIVE.md) · [Client setup and comparison](client/README.md)
