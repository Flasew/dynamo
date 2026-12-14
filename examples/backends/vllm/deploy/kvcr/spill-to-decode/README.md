<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Spill prefill KV into spare decode memory

> **Newer work: KV hint policies.** [POLICIES.md](POLICIES.md) is the guide to them: no
> hints, no hints with a shortest-first router queue, fetch, move + invalidate, and three
> policies in which an agent harness tells the router what it knows about a session. Each is a
> preset the launcher loads with `POLICY=<name>`, and `bench/compare-policies.sh` runs them
> side by side. This file describes the two earlier policies and the launcher's own
> variables.

A disaggregated deployment keeps a prefix in two places: the prefill worker retains it for the
session's next turn, and the decode worker holds the copy it generated from. This example runs
KVCR on both workers and lets the router treat decode's host memory as overflow for prefill's.
When prefill's KVCR pool is tight the router moves its coldest blocks to decode with `kv.move`,
and when a later request needs them it tells prefill to fetch them back with `kv.fetch`. Both
actions ride on ordinary requests; nothing is sent out of band.

Built against Dynamo `679f73f`, KVCR `8839674` and vLLM 0.34.0.

Sections 1 to 5 describe that first policy. Most of the KV it moves does not need to move at
all: [section 6](#6-second-generation-prefill-where-the-kv-is) describes a second policy that
prefills a turn on the decode worker when little of it is new.

## 1. Running KVCR on the decode worker

No KVCR change is needed. The decode worker gets the same connector stack as prefill, with its
own ports, and the two must agree on how a block is identified.

| What | Setting | Why |
| --- | --- | --- |
| A KVCR-owned pool on decode | `secondary_g2_slots` in a `type: kvcr` secondary tier under `OffloadingConnector` + `TieringOffloadingSpec`, wrapped with `NixlConnector` in a `MultiConnector` (NIXL first) | `kv.move` needs KVCR-owned DRAM at both ends, otherwise it fails with `destination_has_no_managed_dram`. NIXL first keeps the normal prefill-to-decode handoff in charge of loads. |
| Its own control endpoint | `control_ports`, `control_advertise_host`, `router_capabilities: ["router_hint"]` | The endpoint is the address a move names as its destination and a fetch names as its source. |
| Its own KV event stream | `--kv-events-config` with a distinct port and topic, `self_describing_kv_events: true` | Events are the router's only view of what each pool holds, and its only evidence that a move finished. |
| Identical block identity | Same model, dtype, TP width and `--block-size`; `blocks_per_chunk: 1`; `PYTHONHASHSEED=0`; `VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=1`; `--disable-hybrid-kv-cache-manager` | A block must have the same hash and the same slot layout on both workers, or KVCR rejects the transfer (`incompatible_layout`) or cannot resolve the hash. |
| Deadlines sized for whole prefixes | `operation_timeout_ms`, `abandon_timeout_ms` on the tier (this example: 30 s and three times that) | KVCR applies one deadline to a whole fetch or move action. The adapter default is 1 s, which a multi-GiB prefix cannot meet. The abandon timeout must be at least twice the operation timeout. |
| Decode's tier kept out of handoffs | `DYN_VLLM_DECODE_HANDOFF_KV_PARAMS='{"kv_load_tiers": []}'` on the decode worker | Without it decode's offloading connector also looks the handed-off prompt up in its own tiers and can defer a request whose KV prefill already holds. |
| A host tier that fits the prompts in flight | `cpu_bytes_to_use` (`PREFILL_HOST_BYTES`, `DECODE_HOST_BYTES`), and `/dev/shm` at least their sum | vLLM stages every block in this tier on the way in and out. Decode offers a handed-off prompt in one piece, and each prefix read back on prefill is staged here before it reaches the GPU. |
| KVCR telemetry, if wanted | `KVCR_TELEMETRY=1` and a vLLM adapter that registers `kvcr_unserved_blocks` | Stock vLLM 0.34.0 stops serving the first time KVCR reports an unserved block with telemetry on. |

The decode worker needs no warm-up request, and the router needs no state agent.

Decode writes every prompt it receives into its own host tiers, so its pool already holds a copy
of most of what prefill computed. With that copy in place a move transfers nothing: KVCR only
releases prefill's copy. `DECODE_SELF_OFFLOAD=0` turns decode's own writes off
(`"max_offload_tokens": 0` on handoffs), which leaves its pool empty until prefill moves blocks
into it. That is the configuration in which every move carries data. It is not the default:
a move that carries data costs a transfer, and a move of a block decode already holds costs
none.

## 2. What changed in Dynamo

The policy is an admission-control plugin. Its actions are attached by Dynamo's existing hint
stage, which already runs after worker selection for the booked worker, so the scheduler,
admission, routing host and discovery code are untouched apart from two read-only facts added to
the hint stage's context.

| File | Change |
| --- | --- |
| `lib/router/plugins/builtin/src/kvcr_decode_spill.rs` (new) | The plugin: inventory from both workers' KV events, the policy, a request classifier and a hint policy, both registered as `kvcr-decode-spill`. |
| `lib/router/scheduler/src/hint_policy.rs`, `hint_policy/runtime.rs`, `selection/core/{hint,run,reservations}.rs` | `HintContext` gains `routing_hashes()` (the request's token-block hashes) and `worker_control_endpoint()` (the booked rank's own KVCR endpoint). About 45 lines. |
| `lib/router/kv-router/src/plugins/{registry,hint_policy,experimental}.rs` | `register_hint_policy` becomes `pub`, and `experimental` re-exports the hint-policy types and the KV-event wire types for plugin crates. |
| `lib/router/plugins/builtin/{src/lib.rs,Cargo.toml,README.md}`, both `Cargo.lock` | Register the plugin; add the `zmq` dependency, which this crate now needs unconditionally. |
| `components/src/dynamo/vllm/handlers.py` | `DYN_VLLM_DECODE_HANDOFF_KV_PARAMS`: connector parameters a decode worker adds to each handoff. |

Why two plugin halves. A request classifier is installed only on the decode router and cannot
write a request's KV hint. A hint policy can, and runs for the prefill role, but sees one booking
at a time. So the classifier owns the state and learns from each request's lifecycle when its
prefill hop is over, and the hint policy hands each prefill booking the actions the plugin
decided on.

Why its own event subscription. Without the state agent the router's index drops KVCR-owned
events, so it holds neither pool's contents nor the engine hashes of blocks that have left
prefill.

### How a hint is built and sent

The plugin only decides what a hint says. Dynamo's existing hint stage delivers it.

1. A request waits in the router's queue until the prefill gate admits it.
2. Worker selection books it on the prefill worker.
3. The booking calls each hint policy listed for the role (`worker_selection.prefill.hints`).
   This happens once per booking, after the worker is known, and only for a worker that
   advertises `router_hint`.
4. The plugin's `build_hints` returns its actions for that booking. The scheduler numbers them
   `a1`, `a2`, and so on, keeps at most 32 per hint, and puts the hint on that same request.
5. The vLLM handler passes the hint to the engine, whose KVCR tier acts on it.

Nothing is sent out of band, so an action reaches a worker only on a request booked there. Both
actions are for prefill's KVCR, so both ride prefill bookings.

One hint can hold two kinds of action, and they are about different blocks:

| Action | Blocks it names | Who it is for |
| --- | --- | --- |
| `kv.fetch`, at most one | This request's own prefix, as far as decode holds it. Prefill pulls the blocks it lacks when its engine looks the prefix up. | The request that carries it. |
| `kv.move`, up to 4 of 64 blocks | Prefill's least recently used pool blocks. Prefill hands them to decode and drops its copies. | Other sessions, idle now. The request is only the carrier. |

A request never carries a move for its own blocks. Its prefix is held from booking until its
decode hop is dispatched, and a held block is not a candidate.

Example. Session A's first turn leaves its KV in prefill's pool. Other sessions follow and the
pool passes the high watermark, so the next booking carries a `kv.move` naming A's blocks, which
then live only on decode. When A's next turn is booked, its hint carries a `kv.fetch` for A's
prefix, and perhaps a `kv.move` for another idle session.

On the wire, with decode's control endpoint as the peer in both:

```json
{"protocol_version": "0.1", "actions": [
  {"action_id": "a1", "action_type": "kv.fetch", "action_version": "1.0",
   "payload": {"source_control_endpoint": "tcp://127.0.0.1:23281", "block_hashes": [513169058963060271]}},
  {"action_id": "a2", "action_type": "kv.move", "action_version": "1.0",
   "payload": {"destination_control_endpoint": "tcp://127.0.0.1:23281", "block_hashes": [16629328721892170926]}}
]}
```

`block_hashes` are the engine's block hashes. The router knows a request by a different hash,
of each block's tokens. The plugin learns which engine hash follows which from the workers' KV
events, which is why the hint stage now passes it the request's token-block hashes.

## 3. The policy

Per request booked on the prefill worker:

1. **Recency.** The request's prompt blocks are marked used now, and held on prefill until the
   request's decode hop is dispatched (or `pin_ttl_ms`). When that happens the whole prompt, with
   the blocks the request added, is stamped with one time, as KVCR does when a request finishes.
2. **Read back.** If decode holds, or a move is taking there, blocks of this prompt that
   prefill's pool lacks or is giving up, attach one `kv.fetch` naming decode and those blocks.
   The engine fetches only what it is missing when it looks the prefix up. Blocks behind a
   block that neither pool holds do not count, because the engine's lookup stops there.
3. **Spill.** Take prefill's pool occupancy plus the blocks that booked requests are about to
   add. If that is at or above `high_watermark` (default 85%), name the pool's
   least-recently-used blocks in `kv.move` actions to decode until it would be back at
   `low_watermark` (70%). Within a prompt the tail goes before the head. The prefix an
   in-flight request was booked with is skipped. A block decode already holds moves without
   payload. A block decode lacks moves once it has been idle `payload_min_idle_ms`, and only
   into decode's free room (`decode_fill_limit`, 90%); with no room it is passed over and left
   to KVCR's own eviction.

A move is counted done when prefill reports the block removed. An unconfirmed move is forgotten
after 30 s and its blocks become eligible again. If an event stream skips, that pool's inventory
is cleared and rebuilt from later events; the plugin keeps running.

A booking carries at most 4 move actions of 64 blocks each, and at most 256 blocks are
outstanding at once. These and the other thresholds are parameters under
`request_classifier.parameters`; pass overrides in `SPILL_PARAMETERS`.

Known gaps:

- The low watermark must leave room for the largest request that arrives before the previous
  moves finish. KVCR evicts when the pool is full, and an eviction drops the block.
- A move is recorded when the hint is built. If the request is then cancelled, the blocks wait
  out the 30 s before they are named again.
- The plugin hears about a request again only when its decode hop is dispatched or ends. A
  request that fails during its prefill hop keeps its prefix held, and the blocks it was going
  to add counted, until `pin_ttl_ms`.
- After a gap in decode's event stream the plugin knows only the blocks decode stores from then
  on. Until the pool has turned over it under-counts decode's occupancy, so
  `decode_fill_limit` does not hold for moves that carry data.
- A frontend that starts after the workers joins their event streams late and starts with an
  incomplete inventory. It logs a warning and counts it (`late_joins`); start the frontend
  first.
- One prefill pool and one decode pool, named by endpoint in the parameters. An IPv6 host must
  be written as Dynamo advertises it.

## 4. Running it

Build the Dynamo runtime bindings from this branch (the plugin is linked into them) and
install this branch's `ai-dynamo` Python package and KVCR. The Python package carries the
handler change and the frontend's list of conditional-disaggregation policies: the frontend
checks a policy's name against that list before the router sees it, so with an older
package it refuses `"policy":"isl_or_wait"` at start, whatever the bindings were built
from. Then start one arm per fresh `RUN_DIR`:

```bash
example=examples/backends/vllm/deploy/kvcr/spill-to-decode
export MODEL=/path/to/model TP_SIZE=2 GPU_IDS=0,1,2,3 BLOCK_SIZE=256 MAX_MODEL_LEN=32768
export PREFILL_SLOTS=512 DECODE_SLOTS=8192
export PREFILL_HOST_BYTES=17179869184 DECODE_HOST_BYTES=17179869184
export PREFILL_GPU_KV_BYTES=4294967296 PREFILL_QUEUE_FRAC=30
export SPILL_PARAMETERS='{"high_watermark":0.7,"low_watermark":0.4,"payload_min_idle_ms":15000}'
RUN_DIR="$PWD/run-spill" SPILL_POLICY=spill bash "$example/serve.sh"    # or readback, or off
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `POLICY` | unset | Loads a preset from `policies/`, which sets the variables below from a few plain settings (`MEM_PER_WORKER_GIB`, `QUEUE_ORDER`, ...). A variable given explicitly wins. See [POLICIES.md](POLICIES.md). |
| `ANNOUNCE_TTL_MS` | 300000 | With a harness preset (`POLICY=harness-...`): how long the prompt of a request whose harness said that a later request will start with it is kept for that request, in milliseconds. It has to follow the real gap between a session's turns. With `POLICY=hold-on-announcement`: how long the prefill worker's host tier keeps a session's lease after the request that last asked for it, at most 3600000. |
| `ANNOUNCE_TTL_AUTO` | 0 | With `POLICY=hold-on-announcement`: 1 has the plugin take the time of a lease from the gaps between a session's lease requests that it sees on the prefill worker, never less than `ANNOUNCE_TTL_MS` and at most 3600000. See [POLICIES.md](POLICIES.md), section 3, under "Hold on announcement". |
| `ANNOUNCE_ROOM` | unset | With `POLICY=hold-on-announcement`: `worth` or `book` has the plugin decide which announced prompts get a lease when they do not all fit the prefill worker's host tier, and which leases give way to a new one. A session whose lease is released computes its prompt again. It is off unless set, and no safe default for every mix of sessions. See [POLICIES.md](POLICIES.md), section 3, under "Hold on announcement". |
| `ANNOUNCE_HOST_BLOCKS` | unset | With `ANNOUNCE_ROOM`: the blocks that the prefill worker's host tier holds, which the worker's vLLM logs when it starts. Unset or 0: the plugin learns the size from the worker's KV events, and the rule does nothing until it is known. See [POLICIES.md](POLICIES.md), section 3, under "Hold on announcement". |
| `NEXT_TURN_HEADER` | `x-claude-code-next-input-tokens` | With the two next-turn harness presets: the request header in which the harness says how many new input tokens the session's next request will bring. |
| `REUSE_LIMIT_HEADER` | unset | With a harness preset: the request header in which the harness says how many leading tokens of a prompt a later request will start with, such as `x-claude-code-reuse-prefix-tokens`. Unset: no limit is read. |
| `SPILL_POLICY` | `spill` | `spill` moves and reads back; `readback` only reads back; `peer` installs the `kvcr-peer-fetch` plugin, with which a worker fetches the KV it lacks from another worker; `off` installs no plugin. |
| `PREFILL_WORKERS`, `DECODE_WORKERS` | 1, 1 | Workers of each role, named `prefill`, `prefill1`, ... and `decode`, `decode1`, ... `GPU_IDS` lists each prefill worker's `TP_SIZE` GPUs, then each decode worker's. `spill` and `readback` run one of each. |
| `PREFILL_SLOTS`, `DECODE_SLOTS` | 256, 2048 | KVCR pool slots. One slot is one block across all TP ranks. With a preset that has pools, values given here win over the preset's split; [POLICIES.md](POLICIES.md), section 4, "Sizing the two pools", says how to divide one budget between the two. |
| `PREFILL_HOST_BYTES`, `DECODE_HOST_BYTES` | 1 GiB | vLLM's own host tier on each worker. |
| `PREFILL_GPU_KV_BYTES`, `DECODE_GPU_KV_BYTES` | unset | Cap each rank's GPU KV cache on that role (`--kv-cache-memory-bytes`). `_PROFILE_OVERRIDE_VLLM_KV_CACHE_BYTES` sets both. |
| `DECODE_SELF_OFFLOAD` | 1 | 0 stops decode writing handed-off prompts into its own tiers. |
| `PREFILL_SELF_OFFLOAD` | 1 | 0 stops the prefill worker writing what it computes into its own tiers. |
| `PREFILL_QUEUE_FRAC` | unset | Sets `prefill_busy_threshold_frac`, so requests wait in the router instead of inside the prefill engine. Applied in every arm, `off` included. |
| `QUEUE_POLICY` | `fcfs` | The order of the router's prefill queue when `PREFILL_QUEUE_FRAC` is set: `fcfs`, or `wspt` for fewest tokens to compute first. |
| `QUEUE_DEADLINE_MS` | unset | With `QUEUE_POLICY=wspt`: a request that has waited this many milliseconds since it reached the router is released next, whatever it costs, the longest overdue first. It sets `slo_ttft_ms` and `overdue_first` on the policy class. The launcher stops on it without `PREFILL_QUEUE_FRAC` and `QUEUE_POLICY=wspt`. Unset: the largest request waits for as long as cheaper ones keep arriving. The trade, as tried with one model, short outputs, a few client slots and one deadline: the time to first token becomes much shorter at the 99th percentile and for the slowest request, the output falls a little, and the 90th percentile becomes longer, because a large request that was released holds the prefill worker while cheaper ones wait. With the `hold-on-announcement` preset and a few client slots the output did not fall and the 90th percentile rose only a little; with more client slots the output fell there too. |
| `PEER_PARAMETERS` | unset | With `peer`: JSON merged into the `kvcr-peer-fetch` plugin's parameters. The parameters that listen to an agent harness (`announce_ttl_ms`, `session_end`, `next_turn_header`, `announce_moves`, `no_retain`, `reuse_limit_header`, `drop_grace_ms`, `announce_one_copy`) are described in [POLICIES.md](POLICIES.md), section 3. The two for workers whose KV events arrive late (`landing_timeout_ms`, `room_counts_drops`) are described in its section 2, under "Move + invalidate, early". The three that have the prefill worker's own host tier hold an announced prompt (`host_lease`, `host_lease_ttl_ms`, `host_lease_ttl_auto`), and the two for a host tier that is smaller than the announced prompts (`host_lease_room`, `host_blocks`), are described in its section 3, under "Hold on announcement". |
| `DECODE_HOP_HINTS` | 0 | With `peer`: 1 lets a decode worker act on a hint carried by a request handed off to it. |
| `PREFILL_TIERING_EXTRA`, `DECODE_TIERING_EXTRA` | unset | JSON merged into that role's `TieringOffloadingSpec` configuration, such as vLLM's bounded store admission or the host tier's `eviction_policy`. |
| `KVCR_OPERATION_TIMEOUT_MS`, `KVCR_ABANDON_TIMEOUT_MS` | 30000, three times that | KVCR deadlines. |
| `KVCR_TELEMETRY` | 0 | See section 1. |
| `SPILL_PARAMETERS` | unset | JSON merged into the plugin's parameters. |
| `LOCAL_PREFILL_TOKENS` | unset | Section 6. Prefill a request on its decode worker when that worker would compute fewer tokens than this. |
| `LOCAL_PREFILL_EXTRA` | unset | More fields for the router's conditional-disaggregation settings, as `"key":value` pairs: members of a JSON object, written without spaces where they pass through `ARM_ENV`. Text that is not that stops the launcher. `"policy":"isl_or_wait"` also prefills a larger turn on its decode worker when it would wait longer for the prefill worker than that takes: `(new tokens + tokens of local prefill already booked on the decode worker) x LOCAL_DECODE_COST_FACTOR < LOCAL_PREFILL_TOKENS + tokens booked on the prefill worker + tokens queued ahead of it`. With `peer` the launcher then also sets the plugin's `forget_local_turns`: the plugin stops keeping a prefix for a request that it expected on the prefill hop once the router has booked it on its decode worker. `isl_or_wait` is experimental: neither it nor `forget_local_turns` was measured on GPUs. The rule counts prompt tokens only and does not see what a decode worker is generating. With long outputs a decode worker that is busy generating makes a local prefill cost more than the rule counts. |
| `LOCAL_DECODE_COST_FACTOR` | 1.0 | With `"policy":"isl_or_wait"`: how many times longer the decode worker takes to compute a prompt token than the prefill worker. A positive number such as `1.5`. The launcher stops on anything else, and on this setting or the next without that policy: the frontend would only log it and serve with the defaults. Experimental, as the policy is: no run on GPUs has measured the factor. |
| `LOCAL_MAX_LARGE` | 1 | With `"policy":"isl_or_wait"`: how many local computes of `LOCAL_PREFILL_TOKENS` or more one decode worker runs at once, a whole number. The others take the prefill hop. Experimental, as the policy is. |
| `EXTRA_VLLM_ARGS` | unset | Extra `dynamo.vllm` arguments for both workers, such as `--trust-remote-code`. |

The frontend logs one `kvcr-decode-spill hints` line per booking that carries an action and one
`kvcr-decode-spill inventory` line every 30 s, both with pool occupancy and running counters.

## 5. Sizing a run that can show a difference

The larger cache only matters when all of these hold.

- **The working set exceeds what prefill can keep and fits with decode's pool.** Working set =
  concurrent sessions x context x KV bytes per token. Prefill's GPU cache counts: cap it with
  `PREFILL_GPU_KV_BYTES` so host memory is what is scarce.
- **Prefill is the bottleneck.** Each token read back instead of recomputed frees GPU time. With
  long outputs the decode worker becomes the ceiling once prefill speeds up.
- **Requests queue in the router, not inside the prefill engine.** KVCR starts a fetch when the
  engine first looks the request up. If the request then waits behind others, the staged blocks
  are evicted again before it runs. Set `PREFILL_QUEUE_FRAC` so only a few requests are in the
  engine at once: the threshold is that fraction of the engine's batched-token budget (2048
  tokens here), counted over the prompts in their prefill hop.
- **The host tier fits the prefixes being staged at once** (see section 1). Promotion allocation
  failures in the prefill worker's metrics mean it does not.
- **The model computes much per KV byte.** Read-back copies bytes on one path, at a rate that
  does not depend on the model. It pays off most on models whose KV is small for their size:
  few KV heads, or latent attention.

## 6. Second generation: prefill where the KV is

In this workload a warm turn reuses a prefix of 16k to 49k tokens and adds about 0.6k to 1.7k new
ones. The prefix is on the decode worker, which generated from it a moment ago. The first policy
reads it back to prefill, computes the few new tokens there and hands everything to decode again.
The second policy leaves it where it is.

**The rule.** A request is prefilled on its decode worker, with no prefill hop and no KV
transfer, when the tokens that worker would have to compute are fewer than

```text
T = R x S
```

- `R` is the worker's prefill rate in tokens per second: prompt tokens computed over prefill
  time, from the vLLM metrics of any run.
- `S` is the longest pause one such prefill may add to the streams already decoding on that
  worker. The settings files use 0.5 s.

Every other request takes the prefill hop as before. With `SPILL_POLICY=readback` it still reads
back whatever prefix decode holds; with `off` it computes its whole prompt.

| Setting | Value | Why |
| --- | --- | --- |
| `LOCAL_PREFILL_TOKENS` | `R x 0.5` | Turns on the router's conditional disaggregation with this threshold, switches its ratio test off and credits decode's host tier in full. |
| `DECODE_HOST_BYTES` | The spare decode memory; at least the sessions' distinct prompt tokens x KV bytes per token | The router's index sees a decode worker's GPU and vLLM host tier, not its KVCR pool. With the host tier, a session whose prefix has left the GPU is still prefilled on decode. |
| `SPILL_POLICY` | `off` or `readback` | `readback` adds the plugin's `kv.fetch` for the requests that still take the hop. |
| `PREFILL_SLOTS`, `DECODE_SLOTS` | 0 with `off`; as before with `readback` | Without the plugin neither pool is used. With it only decode's is read, but the plugin still needs both above 0. |

`R x 0.5 s` in the settings files of `bench/configs/`, for two GPUs per worker (four for
Kimi-Dev-72B, one for DeepSeek-V2-Lite): 5,688 (Llama 3.1 8B), 4,332 (DeepSeek-V2-Lite), 2,052
(GLM-4-32B), 2,167 (DeepSeek-R1-Distill-Qwen-32B), 1,819 (Kimi-Dev-72B). `R` depends on the
GPUs: work it out again on other hardware.

**What changed in Dynamo.** Three lines in `lib/router/worker-selection/src/conditional_disagg.rs`:
a ratio threshold of 1.0 switches the ratio test off, so a small request with no cached prefix
qualifies too. Everything else is existing router behaviour, set by `serve.sh` through
`DYN_ROUTER_CONDITIONAL_DISAGG`, `DYN_ROUTER_CONDITIONAL_DISAGG_CONFIG` and
`DYN_ROUTER_HOST_CACHE_HIT_WEIGHT`.

**What it no longer uses.** `kv.move`, the watermarks and the prefill KVCR pool. Read-back
remains only as a fallback for the turns over the threshold.

Known limits:

- The decode worker becomes the bound. More streams decode at once, so each is slower, and a
  decode worker whose GPU cannot hold its concurrent prompts queues them itself.
- The threshold bounds one pause, not their sum. It does not look at how many streams are
  decoding or at how long the prefill queue is.
- The router decides on what its index credits to the decode worker. If that copy has gone, the
  decode worker computes the missing prefix itself and nothing reports it.
- One prefill and one decode worker. With several decode workers the turn must land on the one
  that holds the prefix, which the router's cost function does not guarantee.

## 7. Comparing the configurations

`bench/compare.sh` runs the baseline, policy 1 and policy 2 for one model from a container
image and prints one table row per arm:

```bash
bash bench/compare.sh bench/configs/glm-4-32b.env /models/glm-4-32b-0414 results/glm
```

| In `bench/` | What it is |
| --- | --- |
| `compare.sh` | The three arms for one settings file. |
| `compare-policies.sh` | The KV hint policies of [POLICIES.md](POLICIES.md) for one settings file: the four by default, the harness policies when `POLICIES` names them. |
| `run_arms.sh` | Any set of arms side by side; its header lists every variable. |
| `configs/` | The settings for each model, and `smoke.env` for a ten-minute check. |
| `manifests/` | The AgentX requests: the full cohort, the cohort scaled to a third, and both with outputs capped at 16 tokens. |
| `agentx/` | The replay client and collectors. With `--harness-hints` the client also sends what an agent harness knows about a session. |
| `table.py`, `summarize_v2.py` | One row, or one block, per arm. |

The host needs only bash, docker and GPUs. The image only serves: everything in `bench/` is
mounted into containers at run time, so it can be changed without rebuilding.

