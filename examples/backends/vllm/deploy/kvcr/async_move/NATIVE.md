# Two-worker mechanism check

Run the proof inside the PoC server image on a Linux host with a working NIXL UCX backend. The proof uses registered host DRAM for both the mock framework buffers and the real KVCR pools. It needs loopback TCP and shared memory. On a GPU host the UCX plugin also requires CUDA memory support.

```bash
docker run --rm --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all --shm-size=1g --ulimit memlock=-1 \
  -e UCX_TLS=tcp,sm,self,cuda_copy \
  "$IMAGE" python3 verify_idle_move.py --patched-metrics --vllm-adapter
```

**Observed results on KVCR `dcce44cb1e`.** The standalone Dynamo observer received inventory through two ZMQ subscriptions. Each publisher used the native worker's actual managed-DRAM inventory callbacks and added metadata for a known three-block prefix. Both workers held all three complete 4,096-byte blocks. Worker A had three slots and worker B had six. The observer used its normal control socket to send a move to A for the last two blocks. Both framework threads remained idle until A's inventory callback reported removal of both blocks.

| Check | Observed |
| --- | ---: |
| Free slots at A, before → after | 0 → 2 |
| Free slots at B, before → after | 3 → 3 |
| Source duplicate bytes reclaimed | 8,192 |
| Move NIXL `source_write` bytes across both workers | 0 |
| Bytes delivered at B and checked against the seeded data | 8,192 |
| Subsequent new bytes stored and delivered locally at A | 8,192 |
| Ordinary request-scoped fetch from B after a move to an unavailable peer | 8,192 verified bytes |

The unavailable-peer case observes A retrying a TCP connection to a local port without a KVCR peer. A still serves a local read. A subsequent request-scoped `kv.fetch` has a remote source, which calibrates the native byte counter with a known nonzero result. The test clears its framework output buffer before each delivery.

The instrumented proof passed on a host with NIXL 1.5.0 and in a clean PoC image built from the pinned vLLM base, using its real vLLM 0.34.0 key adapter, NIXL 1.5.2 and Torch 2.14.0. The clean native run used image ID `sha256:94c13728ea226773dca3e854ed5f057509898fe90b5f17f0d464cf5d41bf4d88` and no source mounts. It observed `poc_duplicate_bytes_reclaimed=8192` and `poc_reused_slot_hits=2`. A separate forced destination miss measured 4,096 bytes in both the move-specific submitted-byte counter and the completed native write counter. Reuse means a new key was successfully delivered from a slot previously freed by duplicate cleanup. An impact on workload latency requires the policy comparison.

## Reproduce the parent control

From the Dynamo checkout, clone both KVCR revisions on the host. Use the same runtime image's native dependencies in both runs. The source overrides below replace Python KVCR only. The head run uses the original PR without the metrics patch.

```bash
export PROOF_ROOT=$(mktemp -d)
git clone https://github.com/Flasew/kvcr "$PROOF_ROOT/head"
git -C "$PROOF_ROOT/head" checkout --detach dcce44cb1eddd9d9f9cd841d57cdfe3145a4e98c
git -C "$PROOF_ROOT/head" worktree add --detach "$PROOF_ROOT/parent" 72e2356081ba5fa250ef32c3e7f39869b3f1f514
docker run --rm --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all --shm-size=1g --ulimit memlock=-1 \
  -v "$PROOF_ROOT/head:/reference:ro" -e PYTHONPATH=/reference/src \
  -e UCX_TLS=tcp,sm,self,cuda_copy "$IMAGE" python3 verify_idle_move.py
docker run --rm --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all --shm-size=1g --ulimit memlock=-1 \
  -v "$PROOF_ROOT/parent:/reference:ro" -e PYTHONPATH=/reference/src \
  -e UCX_TLS=tcp,sm,self,cuda_copy "$IMAGE" python3 verify_idle_move.py --parent-check
```

The immediate parent emitted zero idle removals during the one-second observation window. All three source blocks remained queryable in managed DRAM. These native checks ran in a Python 3.12 host environment with NIXL 1.5.0, `PYTHONPATH` pointing to each tested source tree and Dynamo's Python components, and the UCX transport shown above.

The full KVCR unit suite passed on both the original head and the instrumented head, with 996 passed and 2 skipped on each. The skipped cases require a hugetlbfs mount and Linux `SO_PEERPIDFD`. To rerun from the checkout above with a Python 3.12 KVCR development environment and host IPC access:

```bash
(cd "$PROOF_ROOT/head" && PYTHONPATH=src python -m pytest -q -rs tests/unit)
git -C "$PROOF_ROOT/head" worktree add --detach "$PROOF_ROOT/instrumented" dcce44cb1e
git -C "$PROOF_ROOT/instrumented" apply "$PWD/examples/backends/vllm/deploy/kvcr/async_move/metrics.patch"
(cd "$PROOF_ROOT/instrumented" && PYTHONPATH=src python -m pytest -q -rs tests/unit)
```

## Two model-serving workers

Start a fresh, disposable two-worker deployment for these tests. The idle-move script directs real completion requests to each TP1 worker, issues one decision using the production policy, then clears both workers' GPU prefix caches and primary connector caches to force reads from KVCR DRAM. Run it separately from any timed workload. The observer launched by `serve.sh` should remain in observation-only mode.

Build `$IMAGE` as in the [deployment instructions](README.md). The commands below select the two physical GPUs with `PROOF_GPUS`, then refer to them inside the container as device 0 and 1. Use free server, system, event and control ports.

```bash
export PROOF_GPUS=${PROOF_GPUS:-0,1}
export DYN_HTTP_PORT=${DYN_HTTP_PORT:-8000} SYSTEM_PORT_BASE=${SYSTEM_PORT_BASE:-9010}
export EVENT_PORT_BASE=${EVENT_PORT_BASE:-23080} CONTROL_PORT_BASE=${CONTROL_PORT_BASE:-23280}
export MODEL=${MODEL:-Qwen/Qwen3-4B-Instruct-2507}
export SERVED_MODEL=${SERVED_MODEL:-$MODEL}
docker run -d --name kvcr-proof --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES="$PROOF_GPUS" \
  --network host --shm-size 16g --ulimit memlock=-1 --ulimit stack=67108864 \
  -v kvcr-poc-models:/models -e HF_HOME=/models -e GPU_IDS=0,1 -e MOVE_POLICY=off \
  -e MANAGED_SLOTS=32 -e EAGER=1 -e RUN_DIR=/tmp/proof -e UCX_TLS=tcp,sm,self,cuda_copy \
  -e MODEL -e SERVED_MODEL -e DYN_HTTP_PORT -e SYSTEM_PORT_BASE -e EVENT_PORT_BASE -e CONTROL_PORT_BASE "$IMAGE"
origin="http://127.0.0.1:$DYN_HTTP_PORT"
docker exec kvcr-proof python3 measure.py snapshot --workers 2 --system-base "$SYSTEM_PORT_BASE" \
  --observer /tmp/proof/observer.json --output /tmp/proof/ready.json \
  --prime-endpoint "$origin" --model "$SERVED_MODEL" --wait 1200
docker exec kvcr-proof python3 verify_unreachable.py --workers /tmp/proof/workers.json \
  --endpoint "$origin" --model "$SERVED_MODEL"
docker exec kvcr-proof python3 verify_live_move.py --workers /tmp/proof/workers.json \
  --endpoint "$origin" --model "$SERVED_MODEL" --system-base "$SYSTEM_PORT_BASE" --seed 42
docker stop kvcr-proof
```

The proof uses synthetic token IDs and defaults to prompt seed 42. It prints the seed before issuing requests. Reproduce another seed on a fresh deployment. On a post-clear output mismatch the assertion identifies the worker and prompt, prints the greedy text before and after restoration, and includes the measured counters.

Tests ran with Qwen3-4B-Instruct-2507 on two A100 80 GB GPUs. The unreachable-peer check matched a generated prompt to a complete, KVCR-owned source block by token IDs. It observed the source retry a TCP connection to the unavailable destination. The same worker then completed another streamed request with identical greedy output.

For the idle move, the two workers received concurrent requests for a common prefix, producing 30 complete, 16-token blocks in both 32-slot managed DRAM pools. Once generation finished, the policy selected the last two duplicate blocks at the 85% occupancy threshold. Source removal events and destination inventory confirmed that A released the two hashes and B retained both.

| Metric delta | Observed |
| --- | ---: |
| Duplicate bytes reclaimed at A | 4,718,592 |
| Move payload bytes submitted, both workers | 0 |
| New blocks subsequently delivered from A's reclaimed slots | 2 |
| Original prefix blocks delivered from B's local managed DRAM | 30 |

On the image used for the eight-worker comparison, two independent runs with predeclared prompt seeds 42 and 43 each produced the table above. In both trials B's original prefix and A's newly admitted blocks reproduced the saved greedy text after the cache clear.

An earlier trial with unseeded synthetic prompts reclaimed the same 4,718,592 bytes, submitted zero move payload and delivered both of A's new blocks locally. A's post-clear text differed from its initial generation. That assertion ended the trial before B's read. The original verifier did not save the prompt seed or text. The cause of this specific difference remains undetermined. The native byte-for-byte checks and the two reproducible HTTP trials passed.

In a separate control with the move policy off, we compared four greedy output token IDs before and after clearing the primary caches for 32 fresh two-block prompts (seed 20261203). Both workers delivered 32 blocks each from local managed DRAM. All four output tokens matched on 31 prompts and differed on one. The run issued zero moves. A greedy-output difference can therefore occur during this restore test with the move policy off as well.

The metrics scraper counts each Prometheus metric name and label set once because this vLLM/Dynamo combination exposes some series twice. Conflicting values for the same series invalidate a snapshot.
