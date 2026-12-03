# Two-worker mechanism check

Run the proof inside the PoC server image on a Linux host with a working NIXL UCX backend. The proof uses registered host DRAM for both the mock framework buffers and the real KVCR pools. It needs loopback TCP and shared memory. On a GPU host the UCX plugin also requires CUDA memory support.

```bash
docker run --rm --gpus all --shm-size=1g \
  -e UCX_TLS=tcp,sm,self,cuda_copy \
  "$IMAGE" python3 verify_idle_move.py --patched-metrics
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

The same proof passed with the deployment metrics patch. It observed `poc_duplicate_bytes_reclaimed=8192` and `poc_reused_slot_hits=2`. A separate forced destination miss measured 4,096 bytes in both the move-specific submitted-byte counter and the completed native write counter. Reuse means a new key was successfully delivered from a slot previously freed by duplicate cleanup. An impact on workload latency requires the policy comparison.

## Reproduce the parent control

From the Dynamo checkout, clone both KVCR revisions on the host. Use the same runtime image's native dependencies in both runs. The source overrides below replace Python KVCR only. The head run uses the original PR without the metrics patch.

```bash
git clone https://github.com/Flasew/kvcr "$PWD/kvcr-proof-head"
git -C kvcr-proof-head checkout --detach dcce44cb1eddd9d9f9cd841d57cdfe3145a4e98c
git -C kvcr-proof-head worktree add --detach "$PWD/kvcr-proof-parent" 72e2356081ba5fa250ef32c3e7f39869b3f1f514
docker run --rm --gpus all --shm-size=1g \
  -v "$PWD/kvcr-proof-head:/reference:ro" -e PYTHONPATH=/reference/src \
  -e UCX_TLS=tcp,sm,self,cuda_copy "$IMAGE" python3 verify_idle_move.py
docker run --rm --gpus all --shm-size=1g \
  -v "$PWD/kvcr-proof-parent:/reference:ro" -e PYTHONPATH=/reference/src \
  -e UCX_TLS=tcp,sm,self,cuda_copy "$IMAGE" python3 verify_idle_move.py --parent-check
```

The immediate parent emitted zero idle removals during the one-second observation window. All three source blocks remained queryable in managed DRAM. These native checks ran in a Python 3.12 host environment with NIXL 1.5.0, `PYTHONPATH` pointing to each tested source tree and Dynamo's Python components, and the UCX transport shown above.

## Live inference after an unreachable move

Run this inside the serving container or the same network namespace as both workers. Start with an idle deployment and run it separately from the timed comparison. The script subscribes to the configured workers, requests a fresh token sequence and matches a complete KVCR-owned store event to that sequence. It sends the observed worker a move to an unserved loopback port, observes a source connection attempt, then checks that the same worker completes another generation with identical greedy output. This uses the frontend's streamed worker attribution.

```bash
python3 verify_unreachable.py --workers "$RUN_DIR/workers.json" \
  --endpoint "http://127.0.0.1:${DYN_HTTP_PORT:-8000}" --model "${SERVED_MODEL:-$MODEL}"
```
