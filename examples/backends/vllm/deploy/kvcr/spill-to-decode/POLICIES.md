<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Four KV hint policies for disaggregated serving

This guide is for someone who was not part of the work. It says what the four policies do,
what each needs, how to run one, how to compare all four on your hardware, and how to read the
result.

## 1. The setting

Dynamo serves a model with a **prefill worker** and a **decode worker**, both vLLM. A request
is normally prefilled on the prefill worker (its "prefill hop") and handed to the decode
worker, which generates. A session's next turn repeats the earlier prompt as a prefix, so the
KV cache of that prefix is worth keeping: a worker that still holds it computes only the new
tokens.

Each worker keeps KV in three places: on its GPU, in vLLM's own host memory tier (the "host
tier"), and, if it has one, in a pool of host memory owned by **KVCR**. KVCR runs inside each
worker and can copy KV blocks between workers; a block is the KV of `BLOCK_SIZE` prompt
tokens, 256 in the presets. A **KV hint** is an instruction the Dynamo router sends to a
worker's KVCR. Three kinds are used here:

| Hint | What it tells KVCR |
| --- | --- |
| `kv.fetch` | Copy these blocks from that other worker, for the request that carries the hint. |
| `kv.move` | Copy these blocks from your pool into that other worker's pool, and drop your copy. |
| `kv.invalidate` | Drop these blocks from your pool. |

All four policies share one rule, which needs no hint: a turn that leaves its decode worker
fewer than `LOCAL_PREFILL_TOKENS` tokens to compute is prefilled on that decode worker, with
no prefill hop. The router calls this conditional disaggregation. The earlier work on this
example introduced it as its second policy ([README.md](README.md), section 6), which is why
the baseline below is named "policy 2". The policies differ in what happens to the other
turns, the ones that go to the prefill worker.

## 2. The policies

| Policy | Preset (`POLICY=`) | The router sends | KV outside the GPU lives in | Needs |
| --- | --- | --- | --- | --- |
| No hints (policy 2) | `no-hints` | nothing | each worker's host tier | nothing beyond this branch |
| No hints, shortest-first queue held in the router | `no-hints-shortest-first-held` | nothing | each worker's host tier | a router queue setting |
| Fetch | `fetch` | `kv.fetch` on each request | each worker's host tier | KVCR on both workers; the router plugin `kvcr-peer-fetch` |
| Move + invalidate, early | `move-invalidate-early` | `kv.move` and `kv.invalidate` straight to KVCR while a request waits; `kv.fetch` on each request | a small host tier and a KVCR pool on each worker | KVCR at pull request 196; vLLM with bounded store admission; the plugin |

Each preset is a short file in [policies/](policies/) that starts with the same description
and lists every launcher setting it stands for.

### No hints (policy 2)

The baseline. The router sends nothing to KVCR and no plugin is installed. Each worker writes
the KV it computed or was handed into its own host tier and reuses only what it holds itself.
What a worker has dropped is computed again, even if the other worker still has it.

- Depends on: nothing beyond the launcher.
- Expected to do well when each worker's memory holds what it will need again: a few
  sessions, short gaps between a session's turns, or plenty of host memory. If you can choose
  where the host memory goes, most of it on the prefill worker serves this policy best.
- Expected to do badly when requests are served in arrival order and many other sessions
  pass through the prefill worker between two turns of one session. Their KV pushes the
  session's prefix out of the prefill worker's GPU and host tier, and the whole prompt is
  computed again although the decode worker has just used it.

### No hints, shortest-first queue held in the router

The same as the baseline, with the router's prefill queue changed: the request with the
fewest tokens to compute goes first, and the router holds waiting requests in its own queue
instead of passing them to the prefill engine, because it can only order what it still holds.
A turn whose prefix is still on the prefill worker's GPU has little to compute, so it runs
soon, before the prefix is pushed out.

- Depends on: nothing beyond the launcher. It is one router setting: a policy class with
  `queue_policy: wspt` (the router's name for shortest first; arrival order is `fcfs`) and
  `prefill_busy_threshold_frac: 5`.
- Expected to help when the prefill worker is the bottleneck and requests queue for it. It
  needs no hint and no extra memory.
- The price is who waits. A typical request gets its first token much sooner, and the
  requests with the most to compute wait much longer than in arrival order. Do not use it
  where the order of service or the longest wait matters.
- With this queue a turn's prefix is usually still on the prefill worker's GPU when the turn
  runs, which leaves a hint policy less to fetch or move.

### Fetch

When the router assigns a request to a worker (the router's word is "books"), its plugin
names the other worker and the blocks of the session's prefix that worker holds in host
memory. The assigned worker's KVCR copies the blocks it lacks when its engine looks the
prefix up, and the engine computes only the rest. Nothing is sent while a request waits, and
nothing is deleted.

Two layouts say which worker keeps a session's KV (`FETCH_LAYOUT`):

- `prefill-keeps-copy` (default): the prefill worker keeps what it computes. The decode
  worker keeps only the turns it prefilled itself, not the prompts handed to it, so its
  memory is not spent on copies of what the prefill worker has. Each fetches the other's
  part.
- `one-copy`: the prefill worker keeps nothing and the decode worker keeps every prompt. The
  prefill worker fetches from it whenever a turn takes the prefill hop.

- Depends on: KVCR on both workers (KVCR main serves `kv.fetch`; no pull request is needed),
  no pool, no vLLM feature beyond the KVCR tier.
- Expected to help when a prefix has left the worker that needs it and is still in the other
  worker's host tier. It is the simplest hint policy and needs the least.
- Its limit: a fetch starts only when the request is assigned to a worker, after it has
  waited. By then the other worker, which has the same amount of memory and sees the same
  traffic, may have dropped the prefix too.
- It needs no waiting time in the router to work in. That makes it the hint policy to try
  where a session's next request reaches the router late, after a pause or a wait on the
  client's side, and then hardly waits there.

### Move + invalidate, early

Each worker has a KVCR pool beside a small host tier. As soon as a request starts to wait in
the router's queue, the plugin tells the worker whose pool holds the request's prefix to move
it into the prefill worker's pool, and it goes on doing so while the request is inside the
prefill engine. The prefix is then next to the GPU that will need it and no longer at risk on
the decode worker. The plugin also decides what leaves a pool: it invalidates blocks that no
waiting or running request needs. KVCR by itself drops what arrived first, which is the
prefix that has waited longest. Together the two pools behave as one store of both workers'
memory.

- Depends on:
  - KVCR at pull request 196
    ([ai-dynamo/kvcr#196](https://github.com/ai-dynamo/kvcr/pull/196)) on both workers. Moves
    and invalidations are sent straight to KVCR's control endpoint, with no request to carry
    them, and only that KVCR runs them. Another KVCR drops them without a sign; the launcher
    warns when it sees one.
  - For a framework whose inventory callback is not thread-safe, which vLLM's KVCR adapter
    is: the KVCR-side change that delivers inventory events on the framework's thread. It is
    being added to that pull request. KVCR runs a move or an invalidation on its own thread
    and reports what its pool stored and dropped from there.
  - vLLM at pull request 66154
    ([vllm-project/vllm#66154](https://github.com/vllm-project/vllm/pull/66154), bounded store
    admission) on both workers, so that reads from a pool are not starved by writes into the
    small host tier. Nothing else is needed on the vLLM side.
  - A host tier on each worker that holds one longest prompt and more than 128 blocks; the
    pool gets the rest of the worker's memory.
- Expected to help most where the baseline does worst: arrival order, the prefill worker as
  the bottleneck, equal and limited host memory on both workers. It keeps arrival order, so
  no request waits longer for the sake of another.
- It needs the two pools together to hold the KV of the sessions that come between two
  turns of one session. The less memory they have, the less of a prefix is still there to
  move.
- It needs the request to wait in the router while its prefix is still in a pool. Where a
  session's next request reaches the router only after the decode worker's pool has dropped
  the prefix (fewer client slots than sessions, sessions that pause), there is nothing left
  to move, and the prefill worker, which keeps no copy of its own under this policy,
  computes the prompt again. Fetch suits that case better.
- With the shortest-first queue held in the router the prefix is usually still on the
  prefill worker's GPU, so the pool is filled and hardly read.

These expectations follow from how each policy works. They were tried with one prefill and
one decode worker only, on a workload chosen to stress the prefill hop (section 5). They say
what to look for, not what you will measure; section 5 is how to measure it on your hardware.

## 3. Settings

A preset reads a few plain settings and turns them into launcher settings. A launcher setting
that you give explicitly always wins over the preset, and the launcher says so in its log.

| Setting | Read by | Meaning |
| --- | --- | --- |
| `POLICY` | launcher | The preset: `no-hints`, `no-hints-shortest-first-held`, `fetch` or `move-invalidate-early`. Without it the launcher behaves as before and reads only its own settings ([README.md](README.md), section 4). |
| `MEM_PER_WORKER_GIB` | all | Host memory each worker may use for KV outside its GPU, in GiB. The first three presets make all of it the worker's host tier. Move + invalidate splits it into host tier and pool. |
| `LOCAL_PREFILL_TOKENS` | all | The threshold of section 1: about what a decode worker computes in half a second (prefill rate in tokens per second x 0.5). |
| `QUEUE_ORDER` | all but `no-hints-shortest-first-held` | `arrival` (default): first come, first served; the launcher's `QUEUE_POLICY=fcfs`. `shortest-first`: fewest tokens to compute first; `QUEUE_POLICY=wspt`. |
| `QUEUE_HOLD_FRAC` | all but `no-hints-shortest-first-held` | The hold fraction, default 60. The router gives a prefill worker new requests while the prompts in their prefill hop there are below this many times the engine's batched-token budget, and holds the rest. A lower value holds more: with 5, about one long prompt is inside the engine at a time. The order applies to held requests only. |
| `FETCH_LAYOUT` | `fetch` | `prefill-keeps-copy` (default) or `one-copy`. |
| `KV_BYTES_PER_TOKEN` | `move-invalidate-early` | Bytes of KV one prompt token takes on a worker, for the pool's slot count. Ordinary attention: layers x 2 x KV heads x head size x 2 bytes (bfloat16); Llama 3.1 8B: 32 x 2 x 8 x 128 x 2 = 131072. Models that keep a compressed attention state take less (DeepSeek-V2-Lite: 31104). A worker's log states its host tier's size in blocks, which gives the bytes per block. |
| `PREFILL_HOST_TIER_GIB`, `DECODE_HOST_TIER_GIB` | `move-invalidate-early` | The part of `MEM_PER_WORKER_GIB` that stays the worker's host tier. Default: room for one prompt of `MAX_MODEL_LEN` tokens, in whole GiB. |
| `WAITING_TTL_MS` | `move-invalidate-early` | How long a waiting request's prefix is kept for it. Default 600000 in arrival order, 60000 with a shortest-first queue. |

What each preset sets:

| Launcher setting | `no-hints` | `no-hints-shortest-first-held` | `fetch` | `move-invalidate-early` |
| --- | --- | --- | --- | --- |
| `SPILL_POLICY` | `off` | `off` | `peer` | `peer` |
| `PREFILL_HOST_BYTES`, `DECODE_HOST_BYTES` | all the memory | all the memory | all the memory | the host tier part |
| `PREFILL_SLOTS`, `DECODE_SLOTS` (pool) | 0 | 0 | 0 | the rest, in blocks of `BLOCK_SIZE` x `KV_BYTES_PER_TOKEN` bytes |
| `PREFILL_SELF_OFFLOAD` / `DECODE_SELF_OFFLOAD` | 1 / unset | 1 / unset | 1 / 0, or 0 / unset with `one-copy` | 0 / unset |
| `QUEUE_POLICY`, `PREFILL_QUEUE_FRAC` | from the queue settings | `wspt`, 5 | from the queue settings | from the queue settings |
| `PEER_PARAMETERS` | | | `{"insure":true}` | insurance, early moves sent straight to KVCR, invalidation; see the preset |
| `PREFILL_TIERING_EXTRA`, `DECODE_TIERING_EXTRA` | | | | vLLM's bounded store admission |
| `DECODE_HOP_HINTS` | | | | 1 |
| `BLOCK_SIZE` | 256 | 256 | 256 | 256 |

## 4. Running one policy

`dynamo-kvcr-hint-policies:v1`, the image named here and in section 5, is not published in a
registry and this repository has no Dockerfile for it. It stands for the stack of section 8 on
`vllm/vllm-openai:v0.35.0`: this branch's Dynamo runtime and launcher, KVCR at pull request
196 installed as the only KVCR, and vLLM at pull request 66154. Build an image of that stack
and give it this name, or name yours in `IMAGE`. Without an image, install the stack and use
the last paragraph of this section.

The image's default command is the launcher, so a policy is one `docker run`. This starts move
+ invalidate for DeepSeek-V2-Lite with 40 GiB of host memory per worker:

```bash
docker run --rm -d --name hints --network host --gpus all \
  --shm-size=96g --ulimit memlock=-1 --ulimit stack=67108864 \
  -e POLICY=move-invalidate-early -e MEM_PER_WORKER_GIB=40 \
  -e LOCAL_PREFILL_TOKENS=4332 -e KV_BYTES_PER_TOKEN=31104 \
  -e PREFILL_HOST_TIER_GIB=4 -e DECODE_HOST_TIER_GIB=3 \
  -e GPU_IDS=0,1 -e TP_SIZE=1 -e MODEL=/model -e MAX_MODEL_LEN=131072 \
  -e PREFILL_GPU_KV_BYTES=8589934592 -e EXTRA_VLLM_ARGS=--trust-remote-code \
  -e DYN_HTTP_PORT=8000 -e RUN_DIR=/results/hints \
  -v /models/deepseek-v2-lite-chat:/model:ro -v "$PWD/results:/results" \
  dynamo-kvcr-hint-policies:v1
# Ready when this lists "/model". Logs and configuration are in results/hints/.
curl -s http://127.0.0.1:8000/v1/models
```

- `GPU_IDS` lists the prefill worker's `TP_SIZE` GPUs, then the decode worker's. `RUN_DIR`
  must not exist yet.
- `--shm-size` must be at least the two host tiers plus 16 GiB; twice `MEM_PER_WORKER_GIB`
  plus 16 is always enough. The pools are not in `/dev/shm`, but they are host memory: a
  pool's pages are taken as blocks are first written into them.
- For another policy change `POLICY` and leave out the settings it does not read. Other
  docker commands (`sudo docker`, `--runtime=nvidia`) work as usual. A name that is not a
  preset stops the launcher with the list of presets, and so does a `POLICY` that is set but
  empty.
- `docker logs hints` begins with what the preset resolved to, one launcher setting per
  line. Three lines follow: the KVCR and the vLLM that the workers import, each with its
  commit where the installation records one, and the KV transport (section 7). That is the
  place to check what is running.
- The endpoint is OpenAI compatible and the model's name is `/model`. Send every request of
  a session with the same `x-dynamo-session-id` header.
- `PREFILL_GPU_KV_BYTES` is not part of a policy. It caps the prefill worker's GPU KV cache,
  which is how the comparison makes that cache smaller than the sessions' KV.

Outside a container, with this branch's Dynamo and the rest of the stack installed, the same
settings go in front of `serve.sh`: `POLICY=fetch MEM_PER_WORKER_GIB=40 ... bash serve.sh`.

## 5. Comparing the four

`bench/compare-policies.sh` runs the four policies on the same requests with the same host
memory on every worker, each in a container of its own, and prints one table:

```bash
cd bench
bash compare-policies.sh configs/policies-deepseek-v2-lite.env /models/deepseek-v2-lite-chat /data/results/dsv2
```

The three arguments are a settings file, the model as a directory of real files, and a
results directory that the script creates. The host needs bash, docker and GPUs; Python runs
in containers. Start with `DRY_RUN=1` in front: it prints every container's full environment
and starts nothing.

| Settings file | Model (Hugging Face) | Memory per worker | GPUs per policy |
| --- | --- | --- | --- |
| `configs/policies-deepseek-v2-lite.env` | DeepSeek-V2-Lite, the chat model: `deepseek-ai/DeepSeek-V2-Lite-Chat` | 40 GiB | 2 |
| `configs/policies-llama-3.1-8b.env` | Llama 3.1 8B, the instruct model: `meta-llama/Llama-3.1-8B-Instruct` | 128 GiB | 2 |

Both files are written for GPUs with 80 GB. The Llama file caps the GPU KV cache of each
worker at 48 GiB (`GPU_KV_BYTES` in `configs/llama-3.1-8b.env`), beside 16 GB of weights; on
smaller GPUs lower it in a copy of the file.

For another model copy one of them: set the model's file to source, `TP_SIZE`,
`POLICY2_LOCAL_PREFILL_TOKENS`, `KV_BYTES_PER_TOKEN` and `MEM_PER_WORKER_GIB`.

What the script does:

- **Arms.** Each policy runs as one arm of `run_arms.sh`: its prefill worker and its decode
  worker in one container, with a replay client of its own. The script works out each
  preset's settings itself, from the files in `policies/`, and passes them to the launcher.
- **Requests.** `manifests/bigturn32-out16.json`: 250 requests of 32 coding-agent sessions
  from the public AgentX trace, prompts of up to 96k tokens, outputs capped at 16 tokens so
  that prefill is the bottleneck. The client keeps 32 requests open (`CONCURRENCY`, the
  client slots) and sends a session's next turn when the previous one has finished. The
  sessions were picked for turns that add much to a long cached prefix, which is where these
  policies differ; it is not a neutral sample. `WORKLOAD=<file>` replays another manifest.
- **Memory.** Every policy gets `MEM_PER_WORKER_GIB` on each worker and divides it as its
  preset says. `MEM_PER_WORKER_GIB=32 bash compare-policies.sh ...` overrides the file.
  Side by side, the four policies take eight times that much host memory.
- **Queue.** `no-hints-shortest-first-held` has its own queue. The other three get
  `QUEUE_ORDER` and `QUEUE_HOLD_FRAC` (default: arrival order, 60).
- **GPUs.** A policy needs 2 x `TP_SIZE` GPUs. By default the script takes every GPU on
  which no process holds memory, runs as many policies side by side as fit and the rest
  after them. `GPUS=0,1,2,3` names the GPUs; `SEQUENTIAL=1` runs one policy at a time.
- **Runs.** Two by default (`REPS="1 2"`). In the second the policies take the GPU groups in
  reverse order, so a difference between GPUs or their cores does not look like a difference
  between policies.
- **Cores.** `ARM_CPUS` and `CLIENT_CPUS` pin the workers and the client of each GPU group,
  one cpuset per group, as in `run_arms.sh`. Without them the runs are noisier.
- **Machine settings** (`DOCKER`, `DOCKER_GPU_ARGS`, `IMAGE`) go in `bench/local.env`; see
  `configs/local.env.example`. The file is read after the environment. A plain assignment
  in it (`NAME=value`) replaces a value given in front of the command, and the script prints
  a `NOTE` when that happens; a line in the example's form, `: "${NAME:=value}"`, gives way
  to the command line. The image defaults to `dynamo-kvcr-hint-policies:v1`. An `IMAGE` in
  `local.env` is used by every script in `bench/`, so leave it out unless all of them should
  run that image.
- **KV transport.** The script prints `UCX_TLS` and `UCX_NET_DEVICES` with every run and in
  the table's heading (section 7).

Results: `OUT_DIR/run1/<preset>/` and `OUT_DIR/run2/<preset>/` hold each policy's logs,
requests and counters. Beside them, `<preset>-launch.json` is what the policy was started
with, every launcher setting included, and `<preset>-serve.log` is the launcher's output. It
begins with the three lines about the KVCR, the vLLM and the KV transport (section 4) and
does not hold the preset's resolution, because here the script resolved the preset.
`OUT_DIR/table.md` is the table; its heading names the settings file, the model, the
workload, the client slots, the memory, the image and the KV transport. With fewer GPUs than
policies a run is split (`run1-1`, `run1-2`). A comparison counts only if the script exits 0
and no request failed. Nothing else should use the machine meanwhile.

## 6. Reading the table

One row per policy and run.

| Column | Meaning |
| --- | --- |
| Policy, Run | The preset's name in words, and the run number. |
| Queue, Host memory per worker | What the row ran with: queue order and hold fraction (section 3; a lower fraction holds more in the router), host tier and pool on each worker. |
| Output tok/s | Output tokens of completed requests over the wall time. Higher is better. With outputs capped at 16 tokens it measures how fast prompts get through prefill. |
| Wall s | From the first request sent to the last one finished. |
| TTFT p50 s, TTFT p99 s | Time from sending a request to its first token, at the median and for the slowest one in a hundred. Compare both: a queue order can improve the median and worsen the tail. |
| Prompt tokens computed on prefill | The share of all prompt tokens that the prefill worker computed. The rest was reused or computed on the decode worker. Lower is better; the floor is the share of tokens that are new. |
| Failed requests | Must be 0. |
| kv.fetch hints: sent; served | Hints the router attached, and how many of them were sent as insurance only (naming a copy the worker needs only if it drops its own). Served: hints whose request went on to copy blocks, and the blocks copied. |
| kv.move actions: sent; served | Moves the router sent and the blocks they named. Served: blocks that arrived in the destination pool. |
| kv.invalidate actions: sent; served | Invalidations sent and the blocks they named. Served: blocks the router saw dropped, from the workers' KV events (the messages a worker publishes when it stores or drops a block). `n/a` there is not a failure: the plugin counts confirmed moves and invalidations together, so the invalidations' share is printed only when everything it sent was confirmed. |

What to check:

- The two no-hint rows show `-` in the hint columns: no plugin ran.
- Fetch: hints sent and used, blocks copied, no moves. Most hints being insurance is normal.
- Move + invalidate: moves sent, about as many blocks arrived as the moves named, and
  invalidations sent. Its fetch hints are mostly insurance and rarely used. **Moves sent but
  no blocks arrived**
  means the workers' KVCR is not the one of pull request 196 or the transport does not
  complete (section 7). For the first, read the `KVCR:` line at the top of
  `<preset>-serve.log`: it must end in `takes kv.move and kv.invalidate on its control
  endpoint: yes`. The loader's `WARNING` about the KVCR appears only when the launcher itself
  loads the preset (`POLICY=`, section 4), not in a comparison.
- The lines under the table name anything unusual: blocks that expired unconfirmed, blocks a
  worker was asked for and no longer held, missing counters.
- The two runs of a policy show the run-to-run spread. Two policies closer than that are
  level; repeat before concluding otherwise.

`bench/table.py` and `bench/summarize_v2.py` print more per arm from the same directories
([AGENTS.md](AGENTS.md), section 7). `run_arms.sh` prints the second one's text for every arm
after each run, above the table. It is detail for development: its `problems:` line lists
counters that are not zero and is not a verdict. The table and the checks above are.

## 7. KV transport

Workers copy KV to each other with NIXL over UCX, and `UCX_TLS` lists the transports UCX may
use. The image's default is `tcp,sm,self,cuda_copy,cuda_ipc`: no RDMA. Between two workers on
one host the bytes are copied by the kernel from one process to the other. Everything works
with it, and it is what the presets were developed with. The launcher prints the list it
runs with at every start (`KV transport:`).

RDMA copies faster. Whether that raises throughput depends on how much of a run is spent
copying, which grows with the model's KV bytes per token. It is switched on from outside the
image, with docker arguments and two variables:

| What | Why |
| --- | --- |
| `--network host` | Workers reach each other's KVCR and NIXL ports. The scripts already use it. |
| `--device /dev/infiniband` | Gives the container the RDMA devices. |
| `--cap-add IPC_LOCK` and `--ulimit memlock=-1` | RDMA pins the memory it sends. The scripts already set the memlock limit. |
| `-e UCX_TLS=rc,sm,self,cuda_copy,cuda_ipc` | Adds the RDMA transport to the list. |
| `-e UCX_NET_DEVICES=<adapter:port>[,<adapter:port>]` | Names the adapters to use. |

**Test first.** Not every adapter carries a transfer between two processes of one host, and
on some machines UCX's own choice (`UCX_TLS=all` with no adapter named) never completes. A
worker with such a setting does not fail: its copies hang, requests wait, and moves expire.
`bench/transport-probe/rdma_probe.py` tries every adapter in a few minutes, without a GPU,
and prints the two settings to use, or the advice to stay with the default
([its README](bench/transport-probe/README.md)).

For the comparison, put the arguments in `bench/local.env`; every container of every policy
then gets them, and the script prints the transport it found there:

```bash
: "${DOCKER_GPU_ARGS:=--gpus all --device /dev/infiniband --cap-add IPC_LOCK -e UCX_TLS=rc,sm,self,cuda_copy,cuda_ipc -e UCX_NET_DEVICES=mlx5_0:1}"
```

The workers of all policies that run side by side then share those adapters. That
arrangement has not been tried; `SEQUENTIAL=1` gives the adapters to one policy at a time.
The script prints a `WARNING` when RDMA transports are in the list and no adapter is named.

For one policy add the same arguments to the `docker run` of section 4. Compare a policy with
and without RDMA before relying on it: a faster copy does not by itself make a run faster.
For the run without RDMA give the plain arguments in front of the command
(`DOCKER_GPU_ARGS="--gpus all" bash compare-policies.sh ...`), which wins over a line of that
form, or take the line out of `local.env`. Then check that the `KV transport:` lines of the
two runs differ.

## 8. Versions

| Component | Version |
| --- | --- |
| Dynamo | upstream `679f73f` plus the commits of this branch (router plugin `kvcr-peer-fetch`, router changes for it, worker handler, launcher). |
| KVCR | pull request [ai-dynamo/kvcr#196](https://github.com/ai-dynamo/kvcr/pull/196) at `3aefcfc6e72a07b7cc0b144ddb7bfdd6feecc0a6`, four commits on KVCR main `8839674` (0.3.0). It is the one KVCR in the image and every policy runs it. Move + invalidate needs it. The no-hint and fetch policies do not: main serves `kv.fetch`, and they were developed on main. |
| vLLM | pull request [vllm-project/vllm#66154](https://github.com/vllm-project/vllm/pull/66154) at `f8f0dd1251` (bounded store admission), on vLLM main `631cab71e6`. Move + invalidate needs it; the other policies need no vLLM feature beyond the KVCR tier. No policy needs anything else of vLLM. The comparison has one need of its own, which is not a policy's: the table's served columns come from KVCR's counters (`KVCR_TELEMETRY=1`, which `run_arms.sh` sets for every arm), and with the counters on the workers' vLLM has to register the `kvcr_unserved_blocks` metric in its KVCR adapter. vLLM 0.35.0 registers it; the pull request's tree at `f8f0dd1251` does not. The need comes with the counters, which are off unless asked for (`KVCR_TELEMETRY`, [README.md](README.md), section 1). |
| NIXL | 1.5.2, as in the `vllm/vllm-openai:v0.35.0` image the stack is built on. |

## 9. Files

| Path | Content |
| --- | --- |
| `policies/*.env` | The four presets. Each begins with what the router sends, what the policy needs and its knobs. |
| `policies/load.sh` | Loads a preset; describes the plain settings. |
| `serve.sh`, `configure.py` | The launcher. `POLICY` is read at the top of `serve.sh`. |
| `stack_info.py` | The three lines the launcher prints at start: KVCR, vLLM and the KV transport. `python3 stack_info.py` prints them without starting anything. |
| `bench/compare-policies.sh` | The comparison. Its header lists every variable. |
| `bench/policy_table.py` | The table, from the results directories. |
| `bench/configs/policies-*.env` | Settings files for the comparison. |
| `bench/manifests/bigturn32-out16.json` | The requests. |
| `bench/transport-probe/` | The KV transport probe. |
| `bench/run_arms.sh` | Starts any set of arms and replays a manifest against each; the comparison is a wrapper around it. |
| [README.md](README.md), [AGENTS.md](AGENTS.md) | The earlier policies of this example, every launcher variable, and the benchmark runner in detail. |
