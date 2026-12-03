# Remote AgentX client

Run the load generator on a Linux CPU machine with HTTP access to the Dynamo frontend, storage for the reconstructed traces, and access to PyPI and Hugging Face. The client replays the public with-subagents corpus through AIPerf's native `inferencex-agentx-mvp` scenario. It sends streaming chat requests with a stable `x-dynamo-session-id` per conversation and uses server-reported token counts.

## Setup

From this directory, use CPython 3.12 and the pinned Linux x86-64 client dependencies. Set `CLIENT_DATA` on a volume with room for the Hugging Face download, the Arrow dataset, reconstructed prompts and per-request artifacts. The initial corpus download alone is about 2 GB. Warmup, reconstruction and request drain add wall-clock time to each profile.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://pypi.org/simple -r requirements.txt
export CLIENT_DATA=${CLIENT_DATA:-"$HOME/agentx-data"}
export HF_HOME="$CLIENT_DATA/hf" TMPDIR="$CLIENT_DATA/tmp"
mkdir -p "$TMPDIR" "$CLIENT_DATA/runs"

export ENDPOINT=http://your-frontend:8000
export MODEL=Qwen/Qwen3-4B-Instruct-2507
export TOKENIZER=Qwen/Qwen3-4B-Instruct-2507
export TOKENIZER_REV=cdbee75f17c01a7cc42f958dc650907174af0554
export CONTEXT=131072
common=(--endpoint "$ENDPOINT" --model "$MODEL" --tokenizer "$TOKENIZER"
        --tokenizer-revision "$TOKENIZER_REV" --max-context-length "$CONTEXT"
        --cache "$CLIENT_DATA/cache" --seed 42)
```

Use the served model alias for `MODEL`. Set `CONTEXT` to the maximum accepted input plus output length on each worker. Of 393 traces at the pinned revision, the smallest peak is 44,048 tokens, seven traces fit 65,536 tokens and 82 fit 131,072. These counts include child requests. A 32K-token server cannot run a complete trajectory from this corpus. The client pins the dataset by commit in a dedicated cache, then the date-specific AIPerf loader reads that cache offline. Keep the same tokenizer, cache and client host for both arms. [Pinned AIPerf scenario](https://github.com/ai-dynamo/aiperf/blob/794f8bb75f8582f22e412d7e650fc71ca2a3d21a/docs/tutorials/agentx-mvp.md) · [Pinned trace corpus](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/tree/23f152f6f0f9399a85901b89a6458def0ef16729)

## Smoke

```bash
python agentx.py "${common[@]}" --smoke --concurrency 1 --duration 30 \
    --output "$CLIENT_DATA/runs/smoke"
```

This checks one eligible trace and lowers the 900-second scenario minimum using AIPerf's explicit override. The smoke export records an invalid submission. Reset the server-side caches after this run.

## Comparison on eight aggregated TP1 workers

Use the same KVCR PR #196 build, worker identities/layout, model revision, context limit, cache sizes, frontend routing and reactive fetch in both arms. Start each arm with empty GPU caches, fresh managed DRAM pools, and fresh router inventory. A worker process restart can preserve managed DRAM. Check that both the router and the persistent pool services have reset before each run. Use the same startup/readiness probe in both arms, then let the scenario perform its own warmup. Keep other traffic off the deployment. Capture server metrics and inventory across each arm from immediately before warmup through request drain.

Run once with the router move policy off.

```bash
python agentx.py "${common[@]}" --concurrency 32 --duration 900 \
    --output "$CLIENT_DATA/runs/off"
```

After the same cold reset, start all eight TP1 workers with the same settings and enable only the router move policy.

```bash
python agentx.py "${common[@]}" --concurrency 32 --duration 900 \
    --output "$CLIENT_DATA/runs/on"
cat "$CLIENT_DATA"/runs/{off,on}/client-summary.json
```

Concurrency 32 is the total across eight workers. Each output directory must be new. `client-summary.json` contains p90 TTFT with its unit, aggregate output tokens/s, successful requests, request errors and skipped context overflows. It also reads the profiling phase completion record in `logs/aiperf.log` for cancelled requests and whether the drain grace period expired. Both fields are null if the record is missing. Report cancellations alongside request errors. `profile_export_aiperf.json` and per-request exports retain the full results, scenario validity and warmup metrics.

Pair each client summary with the server observations from the same interval. Record observed eligible duplicate blocks/bytes, pressure samples, bytes of eligible copies actually released after a destination hit, and actual move payload bytes. An acknowledged hint gives neither byte count. Track a subsequent prefix admission into space freed at the source and a later hit on that newly admitted prefix to demonstrate reuse. Total prefix-cache hits alone cannot establish that link. Report sparse duplication, lack of pressure, missing counters, or unobserved reuse explicitly. Keep all local run outputs out of the repository.

### Collecting the server side

On the server, use `measure.py` from the `async_move` directory (inside the serving image, or with `prometheus_client` installed). For each arm, take a snapshot after startup and before launching the client. Use `RUN_DIR` and `SYSTEM_PORT_BASE` from that deployment.

```bash
export RUN_DIR=/path/to/this/arm
snap=(--workers 8 --system-base "${SYSTEM_PORT_BASE:-9010}" --observer "$RUN_DIR/observer.json"
      --prime-endpoint "$ENDPOINT" --model "$MODEL" --wait 900 --settle 15)
python measure.py snapshot "${snap[@]}" --output "$RUN_DIR/before.json"
```

The snapshot helper waits for each model card next to the observer under `discovery/v1/mdc` and for the frontend to advertise the served model. It targets each distinct backend ID with a one-token prompt and requests one output token to publish worker metrics. Run the same probe in both snapshots in both arms.

After the client finishes and drains, let worker metrics publish before taking the second snapshot. Copy the client's `client-summary.json` beside these files and run the report. For deployments with different ports/hosts, replace `--workers` and `--system-base` with a repeated `--url http://worker-host:system-port/metrics` for each TP1 worker.

```bash
python measure.py snapshot "${snap[@]}" --output "$RUN_DIR/after.json"
python measure.py report --before "$RUN_DIR/before.json" --after "$RUN_DIR/after.json" \
    --client "$RUN_DIR/client-summary.json" > "$RUN_DIR/report.json"
```

The report sums per-worker deltas. All three cumulative PoC state gauges must be present on every worker. KVCR publishes the local and remote delivery counters on first use. A missing delivery series gives a null total with the affected URLs. Zero means the named series was present in both snapshots on every worker. `move_payload_bytes_submitted` counts KV payload bytes submitted to the data transport, excluding control frames. `reused_slot_hits` counts successful local deliveries from a different key subsequently resident in a reclaimed slot, once per marked slot. Pressure samples and hints are interval deltas. Duplication peaks are per owner since observer startup and can occur at different times. An owner that never received an event has unknown residency.
