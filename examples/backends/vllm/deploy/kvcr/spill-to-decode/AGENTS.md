<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Running the spill-to-decode benchmarks: instructions for an agent

You have been pointed at a container image and this directory. Your job is to run the benchmark on
the hardware in front of you and report the comparison. You were not part of the development,
so this file gives you everything in order. Read it to the end before running anything.

This file covers the baseline and policies 1 and 2 (`bench/compare.sh`). The four KV hint
policies that came after them (no hints, shortest-first queue, fetch, move + invalidate) and
the policies that use what an agent harness says have their own guide,
[POLICIES.md](POLICIES.md), and their own script; sections 12 and 13 are the short version.

## 1. What this is

NVIDIA Dynamo serves a model with one **prefill** worker and one **decode** worker
(disaggregated serving), both vLLM 0.34.0. KVCR gives each worker a pool of host memory for KV
cache and lets the router tell workers to copy KV to each other. The image contains Dynamo with
two router policies that use the decode worker's spare memory.

| Configuration | `SPILL_POLICY` | Extra setting | What it does |
| --- | --- | --- | --- |
| Baseline | `off` | | Plain disaggregated serving. Prefill recomputes what it cannot keep. |
| Policy 1 | `spill` | | Prefill reads a session's prefix back from the decode worker's pool, and releases its own least recently used blocks there. |
| Policy 2 | `readback` | `LOCAL_PREFILL_TOKENS` | A turn with few new tokens is prefilled on the decode worker itself, with no KV transfer. Other turns take the prefill hop and read the prefix back. |

**The image only serves.** The benchmark is in `bench/` here and is mounted into
containers at run time: the runner, the client that replays 32 concurrent Claude Code sessions
from the AgentX trace (217 requests), the request manifests and the per-model settings. You can
change or replace any of it (section 8).

One run starts each configuration ("arm") in its own container on its own GPUs, replays the same
requests against each, and writes a results directory per arm.

## 2. What you need

- Linux, docker with GPU support, NVIDIA GPUs.
- GPUs per arm: 2 x `TP_SIZE` (prefill's GPUs, then decode's). With `TP_SIZE=2`, two arms use 8 GPUs.
- Host memory. Each arm commits its host tiers and KVCR pools; section 6 gives GiB per arm.
  If the host has less, do not shrink the numbers ad hoc: see section 9.
- The model as a local directory of real files (`config.json`, weights, tokenizer), for
  example from `hf download --local-dir`. A hub-cache `snapshots/<hash>` directory does not
  work: its files are links to blobs outside it. Models are not in the image.
- Free TCP ports 29900 to 30060 on the host (the arms use the host network).
- On the host: bash and docker. Nothing else; Python runs inside the containers.

## 3. Load the image

Pull it from NGC and give it the name the scripts expect:

```bash
docker pull nvcr.io/0980761089281446/dynamo-kvcr-spill-to-decode:v6
docker tag nvcr.io/0980761089281446/dynamo-kvcr-spill-to-decode:v6 dynamo-kvcr-spill-to-decode:v6
```

Then check it:

```bash
docker run --rm dynamo-kvcr-spill-to-decode:v6 cat /opt/spill-to-decode/VERSION
```

Settings that belong to your machine go in the file `bench/local.env`, which both scripts read,
so nothing has to stay exported in your shell. Copy `bench/configs/local.env.example` to
`bench/local.env` and uncomment what you need:

- `DOCKER`: the docker command, if it is not plain `docker`. Example: `sudo docker`.
- `DOCKER_GPU_ARGS`: how a container gets GPUs. The default is `--gpus all`. If docker answers
  that the `--gpus` flag is not supported, use
  `--runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all`.
- `IMAGE`: only if you retagged the image. The default is `dynamo-kvcr-spill-to-decode:v6`.

The file is read after the environment. The example's lines have the form
`: "${NAME:=value}"`, which sets a value only when none was given, so a value in front of a
command wins for that run. A plain assignment (`NAME=value`) in the file would replace it.

## 4. Smoke test (about 10 minutes, do this first)

Use any model with at least a 32k context. This replays 29 requests against all three
configurations, with small memory settings. It checks the plumbing; it is not a measurement,
because prefill is not short of cache here and all three arms finish in about the same time.

```bash
mkdir -p results
bash bench/compare.sh bench/configs/smoke.env /path/to/model results/smoke
```

It uses GPUs 0-7. With fewer, name them: `GPUS=0,1,2,3 bash bench/compare.sh ...` runs the arms
one after another. The settings file fixes `TP_SIZE=2`; for one GPU per worker, copy it and
change `TP_SIZE`.

It passes when the script exits 0 and its final table has three rows (`baseline`, `policy1`,
`policy2`), each with 0 in the last column (`failed`), and `policy2` has a `local` count above 0.
Model loading takes most of the time; the script waits up to `STARTUP_TIMEOUT` seconds
(default 1800) for each arm.

## 5. Rules for a valid comparison

- Arms in one comparison differ only in the policy settings in the table of section 1. Never
  change memory, GPU cache or queue settings between arms. The one exception is built into
  policy 2: its decode worker gets a larger host tier (`POLICY2_DECODE_HOST_BYTES`), because
  holding the sessions there is what the policy does. `compare.sh` also runs policy 2 on its
  own while baseline and policy 1 share the host; `SEQUENTIAL=1` runs all three one at a time.
- Use a new results directory for every run. The scripts refuse an existing one.
- A run counts only if every arm shows 0 failed requests and the script exits 0.
- Nothing else may use the GPUs during a run.
- Report what you ran: model, GPUs, the exact command, the settings file, and whether CPU
  pinning was used.
- Each number is one run. If two arms are within a few percent, repeat before concluding.

## 6. The benchmark runs

One command per model runs the baseline and policy 1 side by side (when there are GPUs for two
arms), then policy 2, and prints a table:

```bash
bash bench/compare.sh bench/configs/glm-4-32b.env /models/glm-4-32b-0414 results/glm
```

| Settings file | Model | GPUs per arm | Host GiB per arm (policy 1 / policy 2) |
| --- | --- | ---: | --- |
| `glm-4-32b.env` | GLM-4-32B | 4 | 162 / 194 |
| `deepseek-r1-distill-qwen-32b.env` | DeepSeek-R1-Distill-Qwen-32B | 4 | 350 / 510 |
| `kimi-dev-72b.env` | Kimi-Dev-72B | 8 | 380 / 555 |
| `llama-3.1-8b.env` | Llama 3.1 8B, full outputs | 4 | 420 / 610 |
| `llama-3.1-8b-out16.env` | Llama 3.1 8B, outputs capped at 16 | 4 | 420 / 610 |
| `deepseek-v2-lite.env` | DeepSeek-V2-Lite, outputs capped at 16 | 2 | 81 / 137 |

Most of a run's time is model loading and the slowest arm's replay.

What a settings file sets, for reference (values are in the files; each also reads
`configs/common.env`, which sets the block size, the client slots and policy 1's plugin
parameters):

| Variable | Meaning |
| --- | --- |
| `TP_SIZE`, `MAX_MODEL_LEN` | Tensor-parallel width of each worker; context length. |
| `MANIFEST` | The requests to replay, a file in `bench/manifests/`. `holdout32.json` is the full cohort (prompts up to 89k tokens); `holdout32-div3.json` is the same sessions scaled to a third for 32k-context models; the `-out16` variants cap outputs at 16 tokens, which takes the decode worker out of the picture. |
| `PREFILL_SLOTS`, `DECODE_SLOTS` | KVCR pool sizes in blocks of 256 tokens. |
| `PREFILL_HOST_BYTES`, `DECODE_HOST_BYTES` | vLLM's own host tier on each worker. |
| `PREFILL_GPU_KV_BYTES` or `GPU_KV_BYTES` | Cap on the GPU KV cache per rank (prefill only, or both workers). It makes prefill's cache smaller than the working set on purpose. |
| `PREFILL_QUEUE_FRAC` | Requests wait in the router when prefill has more than this x 2048 prompt tokens in flight. |
| `POLICY2_DECODE_HOST_BYTES` | The decode host tier for the policy 2 arm: room for every session's KV. |
| `POLICY2_LOCAL_PREFILL_TOKENS` | Policy 2's threshold: prefill rate in tokens/s x 0.5 s. |

To run at the trace's recorded arrival times stretched four times instead of a closed loop, put
`TIME_SCALE=4` in front of the command (every arm then takes 600 s). To change anything else,
copy a settings file and edit the copy.

`compare.sh` is a thin wrapper around `bench/run_arms.sh`, which runs any set of arms. Its
header documents every variable. Example, two arms of your own choosing side by side:

```bash
source bench/configs/glm-4-32b.env
mkdir -p results/custom
MODEL_DIR=/models/glm-4-32b-0414 ARMS="off readback" ARM_GPUS="0,1,2,3 4,5,6,7" \
    bash bench/run_arms.sh "$MANIFEST" results/custom
```

An arm's label is its `SPILL_POLICY` unless `ARM_MODE_<label>` says otherwise, and
`ARM_ENV_<label>="K=V K=V"` gives one arm extra settings.

## 7. Reading the results

`compare.sh` ends with one table row per arm. To print it again, or a longer block per arm:

```bash
docker run --rm -v $PWD/results/glm:/results:ro -v $PWD/bench:/bench:ro \
    dynamo-kvcr-spill-to-decode:v6 bash -c 'python3 /bench/table.py /results/*/'
docker run --rm -v $PWD/results/glm/policy2:/results:ro -v $PWD/bench:/bench:ro \
    dynamo-kvcr-spill-to-decode:v6 python3 /bench/summarize_v2.py /results
```

| Column | Meaning |
| --- | --- |
| `wall s` | Seconds to finish all requests. Lower is better. |
| `out tok/s` | Output tokens per second over the whole run: overall throughput. |
| `TTFT p50/p90/p99 s` | Time to first token. `turns>=2` is the same for a session's third request onward. |
| `local` | Requests prefilled on the decode worker (policy 2 only). |
| `computed P / D` | Share of prompt tokens the prefill and the decode worker computed. About 22.7% in total is the least possible for this cohort: those tokens are new. |
| `read back` | Share of prompt tokens prefill loaded instead of computing. |
| `busy P / D` | GPU utilisation of each worker. |
| `failed` | Requests that did not complete. Must be 0. |

`summarize_v2.py` also prints a `problems` line. `promotion_allocation_failures` means prefill's
host tier is too small; `unserved...deadline` means read-backs timed out.

What to expect, from how the policies work. This file gives no numbers: measure on your
hardware.

- The baseline is expected to be the slowest of the three wherever prefill's cache is smaller
  than the sessions' KV: prefill computes again what it could not keep.
- Policy 1 is expected to finish sooner than the baseline there, because prefill reads a
  prefix back from the decode worker's pool and does not compute it.
- Policy 2 is expected to finish sooner than policy 1 when most turns add little to a long
  prefix: those turns skip the prefill hop, and their time to first token no longer includes
  the wait for prefill.
- With full outputs the decode worker is the limit once prefill is faster, so the three are
  closer together than with outputs capped at 16 tokens.

## 8. Using your own scripts and settings

Nothing in `bench/` is built into the image, so any of it can be swapped.

- **Settings.** Copy a file in `bench/configs/` and pass the copy to `compare.sh`.
- **Requests.** `run_arms.sh` takes any manifest file as its first argument.
  `bench/scale_manifest.py` scales one to a shorter context; `bench/agentx/select_trace.py`
  is how the cohort was cut from the AgentX trace.
- **Launcher.** `LAUNCHER_DIR=/your/dir` mounts your own `serve.sh` and `configure.py` over the
  image's. Start from `serve.sh` and `configure.py` in this directory.
- **Your own client or harness.** Start one arm by hand and send it requests. It is an
  OpenAI-compatible endpoint; the model name is `/model`.

```bash
docker run --rm -d --name arm --network host --gpus all --shm-size=80g --ulimit memlock=-1 \
  -e GPU_IDS=0,1,2,3 -e TP_SIZE=2 -e MODEL=/model -e MAX_MODEL_LEN=32768 -e BLOCK_SIZE=256 \
  -e DYN_HTTP_PORT=8000 -e RUN_DIR=/results/arm \
  -e SPILL_POLICY=readback -e LOCAL_PREFILL_TOKENS=2052 \
  -e PREFILL_SLOTS=512 -e DECODE_SLOTS=8192 \
  -e PREFILL_HOST_BYTES=17179869184 -e DECODE_HOST_BYTES=51539607552 \
  -e PREFILL_GPU_KV_BYTES=4294967296 -e PREFILL_QUEUE_FRAC=30 \
  -v /models/glm-4-32b-0414:/model:ro -v $PWD/results:/results dynamo-kvcr-spill-to-decode:v6
# Ready when this lists "/model"; logs are in results/arm/.
curl -s http://127.0.0.1:8000/v1/models
```

`GPU_IDS` lists prefill's GPUs, then decode's. `RUN_DIR` must not exist yet. `--shm-size` must
be at least the two host tiers plus 16 GiB. Every variable is described in
[README.md](README.md). Send each session's requests with the same `x-dynamo-session-id`
header if your client has sessions.

## 9. Adapting to other hardware

- **Less host memory.** The decode worker needs room for every session's KV: the sessions'
  distinct prompt tokens (650k for the scaled cohort, 1.97M for the full one; roughly each
  session's largest prompt, summed) x KV bytes per token. That is 41 GB (GLM-4-32B),
  171 GB (DeepSeek-R1-Distill), 213 GB (Kimi-Dev-72B), 258 GB (Llama, full prompts) and 61 GB
  (DeepSeek-V2-Lite). `DECODE_SLOTS` x block bytes (policy 1) and the policy 2 decode host tier
  must be at least that. If they cannot be, say so in the report: the policies then have less
  to work with.
- **Different GPUs.** `PREFILL_GPU_KV_BYTES` deliberately caps prefill's GPU cache below the
  working set, which is the situation the policies are for. Keep it as given.
- **`POLICY2_LOCAL_PREFILL_TOKENS` for another model or GPU.** It is the prefill rate in
  tokens per second times 0.5 s. For the rate, take about 80% of the baseline arm's input
  tokens per second (prompt tokens over wall time; `summarize_v2.py` prints it as `in`). Up
  to twice the value is expected to change little. Much less than the value sends warm turns
  back through prefill.
- **CPU pinning.** `ARM_CPUS` and `CLIENT_CPUS` pin each arm's workers and its client to
  their own cores, one cpuset per arm. Without pinning the runs are noisier.

## 10. When something goes wrong

| Symptom | Likely cause and what to do |
| --- | --- |
| Docker says the `--gpus` flag is not supported | Set `DOCKER_GPU_ARGS="--runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all"` (section 3). |
| `Arm X did not start` | The launcher stopped before starting the workers; the script prints the end of `<arm>-serve.log` from the results directory. Usual causes: a GPU group that is not 2 x `TP_SIZE` long, a bad settings value. |
| `Arm X stopped while starting` or `was not ready within STARTUP_TIMEOUT` | Read `prefill.log`, `decode.log` and `frontend.log` in that arm's results directory. Usual causes: not enough GPU memory for the model at this `TP_SIZE`, not enough host memory or `/dev/shm`. |
| Long wait before the replay | The script is waiting for the workers; a 72B model takes 10 minutes or more. It gives up after `STARTUP_TIMEOUT` seconds. |
| `Inventory observer problem` | The frontend missed part of a worker's KV event stream. Rerun in a new results directory. |
| `Run directory exists`, or `mkdir: cannot create directory` | Use a new results directory. |
| Bind or port errors | Another run's containers are still up (`docker ps`), or ports 29900-30060 are taken. Set `PAIR_PORT_BASE` to move them. |
| `local` is 0 in the policy 2 row | `LOCAL_PREFILL_TOKENS` did not reach the arm, or the image is older than v6. |
| Many `promotion_allocation_failures` | Raise `PREFILL_HOST_BYTES` for all arms and rerun. |
| Results files owned by root | The runner fixes ownership at the end; if it was interrupted, `sudo chown -R $USER results/`. |

To stop a run, interrupt the script; it stops its containers. If it was killed, find them with
`docker ps` and stop them with `docker stop`.

## 11. Where the rest is

| Path | Content |
| --- | --- |
| `bench/` | `compare.sh`, `run_arms.sh`, `configs/`, `manifests/`, the replay harness in `agentx/`, `table.py` and `summarize_v2.py`. Not in the image. |
| [README.md](README.md) | How the policies work: running KVCR on decode, what changed in Dynamo, how a hint is built and sent, both policies, every launcher variable. |
| `serve.sh`, `configure.py`, `stack_info.py` | The launcher the image runs, and the lines it prints at start about the KVCR, the vLLM and the KV transport it runs. |

The code is this branch: upstream Dynamo `679f73f` plus the commits on top. Branch
`kvcr-decode-poc-claude-policy1` stops after policy 1. KVCR is `8839674`, unchanged.

## 12. The four KV hint policies

[POLICIES.md](POLICIES.md) is the full guide. In short:

```bash
cd bench
DRY_RUN=1 bash compare-policies.sh configs/policies-deepseek-v2-lite.env /models/deepseek-v2-lite-chat results/dsv2
bash compare-policies.sh configs/policies-deepseek-v2-lite.env /models/deepseek-v2-lite-chat results/dsv2
```

The first command prints every container's environment and starts nothing; read it before the
second. The script runs each policy as one arm of `run_arms.sh` (one prefill and one decode
worker), twice, with the policies on the GPU groups in reverse order the second time, and ends
with one table (`results/dsv2/table.md`). Sections 2, 3, 5 and 10 above apply to it as they
are, with one difference: its image is `dynamo-kvcr-hint-policies:v1`, which is not the image
of section 3 and is not published in a registry (POLICIES.md, section 5, says what it is).

The launcher takes a policy by name, and the script uses the same presets:

| Variable | Meaning |
| --- | --- |
| `POLICY` | `no-hints`, `no-hints-shortest-first-held`, `fetch` or `move-invalidate-early`: a preset in `policies/` that sets the launcher's variables. A variable given explicitly wins. Section 13 has four more presets. |
| `MEM_PER_WORKER_GIB` | Host memory each worker may use for KV outside its GPU. Every policy gets the same; each preset divides it into host tier and KVCR pool as it needs. |
| `LOCAL_PREFILL_TOKENS` | As for policy 2; every preset needs it. The script takes it from `POLICY2_LOCAL_PREFILL_TOKENS`. |
| `QUEUE_ORDER`, `QUEUE_HOLD_FRAC` | The router's prefill queue: `arrival` (default) or `shortest-first`, and how much the router lets into the prefill engine before it holds requests back (default 60). `no-hints-shortest-first-held` fixes both. |
| `FETCH_LAYOUT` | For `fetch`: `prefill-keeps-copy` (default) or `one-copy`. |
| `KV_BYTES_PER_TOKEN`, `PREFILL_HOST_TIER_GIB`, `DECODE_HOST_TIER_GIB`, `WAITING_TTL_MS` | For `move-invalidate-early`: the model's KV bytes per token, the host tier kept beside each pool, and how long a waiting request's prefix is kept. |

Rules for a valid comparison, beyond section 5: all four policies run with the same
`MEM_PER_WORKER_GIB`, workload and image; report the KV transport the script prints
(`UCX_TLS`, `UCX_NET_DEVICES`) with the numbers; and check the table's hint columns, which
show whether the router's hints were sent and served (POLICIES.md, section 7).

What the move policies need in the workers, and nothing else:

- KVCR at pull request 196 (`ai-dynamo/kvcr#196`). If the move + invalidate row shows moves
  sent and no blocks arrived, the workers ran another KVCR.
- For a framework whose inventory callback is not thread-safe, which vLLM's KVCR adapter is:
  the KVCR-side change that delivers inventory events on the framework's thread. It is being
  added to that pull request.
- vLLM at pull request 66154 (`vllm-project/vllm#66154`, bounded store admission). Nothing
  else on the vLLM side.

The comparison, not a policy, has one more need. It reads KVCR's counters
(`KVCR_TELEMETRY=1`), and with them on the workers' vLLM has to register the
`kvcr_unserved_blocks` metric. vLLM 0.35.0 registers it; the tree of pull request 66154 does
not (POLICIES.md, section 9).

Two things to know before reading a comparison:

- Without hints a decode worker's host memory is not read, as long as its GPU holds the
  prompts it decodes from. Host memory therefore belongs on the prefill worker, and the fair
  no-hint baseline at equal total memory has it there, which `compare-policies.sh` does not
  do by itself.
- Hints are not supported for a model with more than one KV cache group (sliding-window,
  linear-attention or recurrent-state layers beside ordinary attention): KVCR refuses a
  move, a copy or an invalidation for a block that is stored under two groups, and the
  plugin follows one group only.

## 13. The harness-hint policies

Three more presets are move + invalidate with a plugin that listens to an agent harness
(POLICIES.md, section 3, is the full text). The harness sends, next to `x-dynamo-session-id`:

| Header | What it says |
| --- | --- |
| `x-dynamo-session-final: false` | A later request will start with this request's prompt. |
| `x-dynamo-session-final: true` | This stream is over. |
| `x-claude-code-next-input-tokens: N` | On a request that says `false`: the next request brings N new input tokens. |
| `x-claude-code-reuse-prefix-tokens: N` | A later request will start with only the first N tokens of this prompt. |

| Preset | What the router does with it |
| --- | --- |
| `harness-announce` | Copies the prompt of a request that said `false` into the prefill worker's pool and keeps it for the coming turn. Drops a session's KV from every pool when it says `true`. |
| `harness-announce-next-turn-copy` | The same, but copies a prompt only when the next turn's size says that the turn will be prefilled on the prefill worker. |
| `harness-announce-next-turn-move` | Moves such a prompt instead of copying it, and tells a decode worker not to store the prompts of a session that is over (`kv.no_retain`). |

In the benchmark the replay client stands in for the harness. Name the presets in `POLICIES`,
with the policies to read them against; the client of every policy of the run then sends the
headers, and a policy that does not listen ignores them:

```bash
cd bench
export POLICIES="no-hints move-invalidate-early harness-announce-next-turn-copy harness-announce-next-turn-move"
DRY_RUN=1 bash compare-policies.sh configs/policies-deepseek-v2-lite.env /models/deepseek-v2-lite-chat results/dsv2-harness
bash compare-policies.sh configs/policies-deepseek-v2-lite.env /models/deepseek-v2-lite-chat results/dsv2-harness
```

| Variable | Meaning |
| --- | --- |
| `ANNOUNCE_TTL_MS` | How long an announced prompt is kept for the session's next turn (default 300000). It has to follow the real gap between a session's turns: shorter, and the announcement is gone when the turn comes; much longer, and a turn that never comes holds its room. |
| `NEXT_TURN_HEADER` | The header with the next turn's size, if it is not `x-claude-code-next-input-tokens`. |
| `REUSE_LIMIT_HEADER` | Set it to `x-claude-code-reuse-prefix-tokens` to have the harness presets read the reuse limit too: the blocks of a prompt beyond the limit are dropped once the request's own turn is over. |
| `ARM_CLIENT_<preset>` | Exported, with `_` for `-` in the preset's name: options that make that policy's client a harness that is silent, coarse or wrong, such as `--hint-silent-sessions 0.5 --hint-seed 1` (POLICIES.md, section 3, lists them). |

One preset more, `hold-on-announcement`, uses `x-dynamo-session-final` with no pool: the
prefill worker's own host tier holds what a request that said `false` loaded from it and
stored in it under a lease (`cpu.retain`, an action of vLLM's host tier), and the lease is
released when the session says `true` or its announced turn has come. It takes the settings
of `no-hints`, `ANNOUNCE_TTL_MS` and, optionally, `ANNOUNCE_TTL_AUTO` (1: the plugin takes
the time of a lease from the gaps between a session's lease requests that it sees, and
`ANNOUNCE_TTL_MS` is the least time), is named in `POLICIES` like a harness preset, and
needs vLLM's retention leases, which vLLM 0.35.0 has (POLICIES.md, section 3,
"Hold on announcement"). Two optional settings more are for a prefill worker whose host
tier is smaller than the announced prompts: `ANNOUNCE_ROOM` (`worth` or `book`: the plugin
decides which prompts get a lease and which leases give way) and, with it,
`ANNOUNCE_HOST_BLOCKS` (that tier's size in blocks, which the prefill worker's log states;
unset, the plugin learns it). Both are off unless set. Do not set `ANNOUNCE_ROOM` as a
default: it was tried on one workload, and a session whose lease it releases computes its
prompt again.

What to check, beyond section 12:

- The image must be built from this branch. An older plugin refuses the presets' parameters
  and the arm is never ready.
- The table has a column `Harness hints: said; what the plugin did`. For a harness policy the
  prompts announced and the sessions ended are close to the requests that said `false` and
  `true`. Requests that said `false` and no prompt announced means the headers did not reach
  the plugin.
- Report what the clients sent (the script prints it), `ANNOUNCE_TTL_MS`, the client slots
  and the queue order with the numbers: what an announcement is worth depends on how long a
  session's next turn takes to arrive.
- A harness preset gives both workers the same memory, so its two pools come out about
  equal. Where the two workers' KV memory is one budget, the harness presets did better on
  the three models tried with a decode pool sized for the prompts in transit and the rest
  in the prefill pool, which `compare-policies.sh` cannot do (POLICIES.md, section 4,
  "Sizing the two pools"). Report the pools the numbers were measured with:
  `bench/policy_table.py`, run on the arms' result directories, shows them in its
  `Host memory per worker` column.
- A harness policy needs what move + invalidate needs, listed in section 12.
