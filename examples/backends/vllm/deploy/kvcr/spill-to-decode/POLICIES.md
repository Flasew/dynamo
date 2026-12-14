<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# KV hint policies for disaggregated serving

This guide is for someone who was not part of the work. It says what four KV hint policies
do, what each needs, how to run one, how to compare them on your hardware, and how to read
the result. Section 3 adds three policies that build on the last of the four with what an
agent harness says about a session, and one that uses the same words with no KVCR pool.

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

The harness policies of section 3 use two more, `kv.prefetch` and `kv.no_retain`.

All policies share one rule, which needs no hint: a turn that leaves its decode worker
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
and lists every launcher setting it stands for. Three more presets are move + invalidate
with what an agent harness says about a session: `harness-announce`,
`harness-announce-next-turn-copy` and `harness-announce-next-turn-move` (section 3). One
more, `hold-on-announcement`, is the no-hint layout with what a harness says: the prefill
worker's own host tier holds a session's prompt for the turn that is coming (section 3,
"Hold on announcement").

### No hints (policy 2)

The baseline. The router sends nothing to KVCR and no plugin is installed. Each worker writes
the KV it computed or was handed into its own host tier and reuses only what it holds itself.
What a worker has dropped is computed again, even if the other worker still has it.

- Depends on: nothing beyond the launcher.
- Expected to do well when each worker's memory holds what it will need again: a few
  sessions, short gaps between a session's turns, or plenty of host memory.
- Without hints a decode worker's host memory is not read, as long as its GPU holds the
  prompts it decodes from: the worker reuses a session's prompt from its GPU, and no other
  worker can ask for what its host tier holds. So host memory belongs on the prefill worker.
  The preset gives both workers `MEM_PER_WORKER_GIB`; to place it, give `PREFILL_HOST_BYTES`
  and `DECODE_HOST_BYTES` yourself, which win over the preset.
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
- A deadline shortens the longest waits, at a cost in output. With the launcher's
  `QUEUE_DEADLINE_MS` ([README.md](README.md), section 4), a request in a shortest-first
  queue that has waited that long is released next, whatever it has to compute. It is off
  by default and no preset sets it. Tried with one model, short outputs, a few client slots
  and one deadline, without hints and with a pool preset, it made the time to first token
  much shorter at the 99th percentile and for the slowest request, lowered the output a
  little and made the 90th percentile longer, because the large request that was released
  holds the prefill worker while cheaper ones wait. With the preset `hold-on-announcement`
  on the same setup it shortened the longest waits as much and did not lower the output;
  with more client slots and short outputs it lowered that preset's output too, and with
  outputs at their recorded length it did not (section 3, "Hold on announcement"). The
  comparison of section 6 runs without it.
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
- It plans from the KV events of both workers and assumes that they are prompt. Two
  settings are for workers whose events reach the router late. Both are unset by default.
  - `LANDING_TIMEOUT_MS` (the plugin's `landing_timeout_ms`): how long a moved block counts
    as in the pool it went to before that pool has reported it. The default is five
    seconds. When the prefill worker's store events are later than that, the plugin counts
    the blocks' slots as free, sends the pool more blocks than it has slots for, and KVCR
    evicts prefixes that are needed. A longer time has a price only when the decode worker's
    events are late too: a block that the decode pool had already evicted when it was asked
    for then holds a slot of the prefill pool until the time is over.
  - `ROOM_COUNTS_DROPS=1` (the plugin's `room_counts_drops`): a prefix is sent into the
    slots the prefill pool is freeing as soon as the pool is told to drop the blocks.
    Otherwise it is sent when the pool's events report the drop, which is one step of the
    prefill engine later and as much later again as the events are late. It needs the
    landing time to be as long as the plugin waits for a transfer (30000 ms), and the
    preset sets it. With a shorter one it fills a slot that a late store event leaves
    looking free at once and does worse than the policy without it, so the plugin refuses
    that combination.

  With either setting the plugin's `inventory` line ends with what became of the moved
  blocks: `landing` and `landed`, `landing_expired` (not reported within the landing time),
  `landing_mean_ms` and `landing_max_ms` (from the source pool's drop to the destination's
  report), and `prefill_unasked_drops` (blocks the prefill pool dropped that the plugin had
  not asked it to: what KVCR evicted because the pool was sent too much). Both settings
  come from a simulation of late events and are covered by the plugin's unit tests. They
  were not measured on GPUs. They are insurance: in the simulation they change nothing
  while the events are as prompt as in the setups tried so far, so leave them unset unless
  your workers' events are late.

These expectations follow from how each policy works. They were tried with one prefill and
one decode worker only, on a workload chosen to stress the prefill hop (section 6). They say
what to look for, not what you will measure; section 6 is how to measure it on your hardware.

## 3. Harness hints

An agent harness is the program that runs an agent's loop and sends its requests. It knows
things about a session that the router cannot see: whether another request will follow,
whether the stream is over, how large the next turn will be, and how much of this prompt
will be sent again. The router sees a request only when it arrives. With the policies of
this section the harness says what it knows, in request headers, and the router's plugin
uses it to decide what the KVCR pools keep, copy, move and drop or, in one of them, what
the prefill worker's own host tier holds.

The first three are the move + invalidate policy with more plugin parameters. They need
what it needs (section 2) and nothing more, every parameter is off unless a preset asks for
it, and a request that carries no hint is treated as by move + invalidate. The fourth,
under "Hold on announcement" below, uses no pool and has its own needs.

### What a harness sends

On the requests of a session, next to `x-dynamo-session-id`:

| Header | Value | What it says |
| --- | --- | --- |
| `x-dynamo-session-final` | `false` | A later request will start with this request's prompt. |
| `x-dynamo-session-final` | `true` | This stream is over: nothing will reuse its KV. |
| `x-dynamo-session-final` | not sent | Neither is known. |
| `x-claude-code-next-input-tokens` | a whole number | On a request that says `false`: the session's next request will bring this many new input tokens. |
| `x-claude-code-reuse-prefix-tokens` | a whole number N | A later request will start with only the first N tokens of this prompt. 0: with none of it. |

The first header's name is fixed. The other two are named in plugin parameters
(`next_turn_header`, `reuse_limit_header`); the names above are the ones the presets and the
benchmark client use. Such a name must be lower case and start with `x-claude-code-` or
`x-codex-`: the plugin takes a name of these two families only, which are among the headers
the frontend hands to a hint policy. A value that is not one whole number in digits counts
as not sent.

The plugin hears a request's words when the router assigns the request to a worker. It acts
on them at the request's **decode booking**: the moment the request is assigned to its decode
worker, after its prefill hop or, for a turn the decode worker prefills itself, at once. That
is the last the router hears of a turn, so it stands in for the turn's end.

### The three presets

| Preset (`POLICY=`) | The harness sends | What the router does beyond move + invalidate |
| --- | --- | --- |
| `harness-announce` | `x-dynamo-session-final` | Keeps the prompt of a request that said `false` for the coming turn and copies it into the prefill worker's pool (`kv.prefetch`). Drops the KV of a session that said `true` from every pool (`kv.invalidate`). |
| `harness-announce-next-turn-copy` | that, and the next turn's size | The same, but a prompt is copied only when its next turn will be prefilled on the prefill worker: the size is at or above `LOCAL_PREFILL_TOKENS`. The "aimed copy". |
| `harness-announce-next-turn-move` | that, and the next turn's size | Such a prompt is moved (`kv.move`), not copied, and a decode worker is told not to store the prompts of a session that said `true` (`kv.no_retain`). The "aimed move". |

`REUSE_LIMIT_HEADER=x-claude-code-reuse-prefix-tokens` is an option of all three: the
plugin then also reads the reuse limit. The limit was tried with the two next-turn presets.
With `harness-announce` the plugin takes the parameters, which a unit test checks, and
nothing else has run that combination.

Two KVCR actions appear here that section 1 does not list. `kv.prefetch` tells a worker to
copy blocks from its pool into another worker's pool and to keep its own copy. `kv.no_retain`
tells a worker not to store the named blocks in its pool, until it is told otherwise. Both
are actions of KVCR at pull request 196.

### What each plugin parameter does

| Parameter | Set by | What it does |
| --- | --- | --- |
| `announce_ttl_ms` | all three presets, from `ANNOUNCE_TTL_MS` | At the decode booking of a request that said `false`, the request's whole prompt is announced: kept for this many milliseconds as if a request were already waiting for it. It is copied into free slots of the prefill pool after the prefixes of the requests that are waiting, oldest announcement first. The prefill pool makes room for it only from blocks nobody needs, and gives its blocks up only for a request that is here or for the free slots the pool keeps (`pool_headroom_blocks`), newest announcement first. The session's next request that starts with the prompt releases it, and announces its own prompt if it says `false` again. |
| `session_end` | all three presets | At the decode booking of a request that said `true`, what was announced for the session stops being kept, and every pool is told to drop the session's blocks. Never a block that a waiting, running or announced request needs, and never a block that requests of two sessions have used, such as a shared system prompt. A session that sends again is alive again. |
| `next_turn_header` | the two next-turn presets, from `NEXT_TURN_HEADER` | The header with the next turn's size. The router prefills a turn on its decode worker when fewer than `LOCAL_PREFILL_TOKENS` tokens of its prompt are new there, so the size gives an announced prompt an aim. At or above the threshold the next turn takes the prefill hop: the prompt is kept and sent to the prefill pool. Below it the next turn stays on the decode worker, which has the prompt on its GPU: nothing is sent and no room is kept in the prefill pool. No number: as without the parameter. |
| `announce_moves` | `harness-announce-next-turn-move` | An announced prompt whose next turn takes the prefill hop is sent with `kv.move`, so the decode pool keeps no second copy. A block that a request used within `drop_grace_ms` is not moved yet, nor any block behind it in the prompt, because the turn that announced it may still be reading it. A block two sessions have used is copied. |
| `no_retain` | `harness-announce-next-turn-move` | The decode worker at whose booking a session ended is told not to store that session's prompts in its pool. The last turn's KV, which `session_end` would have the pool drop a moment later, is then never written. KVCR keeps such a mark until it is told otherwise, so the plugin takes it back when the session sends again, when another request needs the block, and when it forgets the ended prompt. |
| `reuse_limit_header` | any of the three, from `REUSE_LIMIT_HEADER` | The header with the reuse limit. At the decode booking of a request that does not say `true`, the blocks of its prompt beyond the limit are dropped from every pool once `drop_grace_ms` is over, and with `no_retain` the decode worker is told not to store them. A request that says `false` has its prompt announced only as far as the limit. The session's other announcements stay, which is what `true` cannot say. These are the blocks of a one-off call, of a sub-agent's last request, of a turn after which the history is rewritten. |
| `drop_grace_ms` | no preset; the default is 5000 | No block is dropped or moved because of what a harness said while a request used it within this many milliseconds. A turn that its decode worker prefills itself reads its prefix from the pools after its booking. |
| `announce_one_copy` | no preset | A block of an announced prompt that a prefill pool holds is dropped from the decode pools. The aimed move reaches the same end without making the second copy. |

What the plugin cannot do. It cannot pin a block: a full pool evicts by arrival time,
whatever was announced, and the plugin only chooses what leaves before that. It does not see
a turn end, so what is announced is the request's prompt in full blocks and not what the turn
adds to it. And it trusts the session ID and the word of every request: a client that says
`true` for a session ends that session's KV. It is for clients that trust each other, behind
an ingress that sets or checks these headers.

### When each piece is expected to help, and when not

These follow from how each piece works. They say what to look for, not what you will
measure.

- **Announcements** (`false`). Move + invalidate can only send a prefix ahead while its
  request waits in the router. An announced prompt is sent before the request exists, so it
  is expected to help where the next turn reaches the router late and then hardly waits:
  fewer client slots than sessions, sessions that pause. It does nothing for a turn that
  stays on its decode worker. Without the next turn's size such a turn's prompt is copied all
  the same and takes room in the prefill pool from prompts that will be read there. And an
  announced prompt holds its slots until it is used or expires, and never displaces another
  one: with a prefill pool much smaller than the prompts of the live sessions, most
  announced prompts find no room there and stay in the decode pool, where they are evicted
  as before. Section 4, "Sizing the two pools", says how to divide the memory between the
  two pools.
- **Stream over** (`true`). KVCR cannot tell a finished session's blocks from a live one's
  and evicts by arrival time. Dropping finished sessions first is expected to help when the
  pools are full and sessions end during the load. It does nothing while the pools have
  room, or when no session ends.
- **The next turn's size.** It is expected to help when many turns are small, as in an agent
  loop of tool calls with an occasional large input: the small turns' prompts are no longer
  copied, and the prefill pool is left to the prompts that will be read there. It does
  nothing when every next turn is at or above the threshold. The number is only compared
  with `LOCAL_PREFILL_TOKENS`, so a harness that knows "small" or "large" can send 0 or any
  number above the threshold. A size that is wrong sends a prompt to the wrong side. Too
  large costs room in the prefill pool for a prompt that is not read there. Too small means
  the prompt is not sent ahead; the request then waits in the router like any other and its
  prefix is moved, as by move + invalidate.
- **Moving instead of copying.** The copy leaves a second copy in the decode pool. Moving is
  expected to help when the decode pool is short of room. It relies on the size being right:
  if the turn stays on the decode worker after all and that worker's GPU has dropped the
  prompt, the worker fetches it back from the prefill pool.
- **`kv.no_retain`.** It saves the write of a finished session's last turn into the decode
  pool and the slots that copy would hold until it is dropped. It is expected to help where
  `session_end` helps, and does nothing when no session ends.
- **The reuse limit.** It names blocks that no other header names, in a session that goes
  on. It is expected to help when such blocks take a visible share of a full pool: many
  sub-agents, many one-off calls, frequent rewriting of the history. It does little when few
  requests have a limit below their prompt, or when the pools have room. A limit that is
  too high keeps blocks as before. One that is too low costs a prefill and never a wrong
  answer: a request whose prompt runs past an earlier limit stops the dropping, what was
  dropped is computed again, and the plugin stops reading that session's limits.

A harness is rarely exact. A session or a request that says nothing is treated as by move +
invalidate, so what the hints add shrinks with the share of sessions that send them. A
harness that never says `true` leaves finished prompts in the pools until KVCR evicts them.
One that announces a turn that never comes holds room for it until the announcement expires.

### How long an announcement lives

`ANNOUNCE_TTL_MS` (the parameter `announce_ttl_ms`, 300000 in the presets) has to follow the
real gap between a session's turns: the time from the end of one turn to the arrival of the
session's next request at the router, with everything the client waits in between, such as
a tool's run time or a free client slot. An announcement that expires before the next turn
arrives is gone when it is needed, and that turn is served as with no announcement. One that
lives much longer than the gap holds its slots for turns that never come, when the harness
announces such turns. So no single number fits every load: measure the gap between turns in
your deployment, and set the value above it.

### Hold on announcement

The three presets above keep an announced prompt in KVCR pools, and a pool cannot pin a
block. vLLM's own host tier can hold one: a request may carry `cpu.retain`, and the tier
then puts what that request loaded from it and stored in it under a lease, and evicts
leased blocks only when the others do not give the room. The preset `hold-on-announcement`
uses that and nothing else. Its layout is the no-hint one: each worker keeps KV in its own
host tier, there is no pool, and nothing is copied between workers.

| Preset (`POLICY=`) | The harness sends | What the router does beyond no hints |
| --- | --- | --- |
| `hold-on-announcement` | `x-dynamo-session-final` | Puts `cpu.retain` on a request that said `false` when it assigns the request to the prefill worker: when the request ends, that worker's host tier puts what the request loaded from it and stored in it under the session's lease. Sends `cpu.release` for the lease of a session that said `true`, or whose announced turn has come and announced no other. |

| Parameter | Set by | What it does |
| --- | --- | --- |
| `host_lease` | `hold-on-announcement` | A request that said `false` carries `cpu.retain` at its prefill booking, with a lease name made from the session ID, the same on every request of the session. The host tier grants the lease when the request ends; a later request of the session that says `false` renews it, which keeps what it holds, adds what that request saw and starts its time anew. The lease is released at the decode booking of a request that says `true`, and at the decode booking of a request of the session that starts with the leased prompt and says nothing. The host tier takes an action from a request only, so a release rides on the next request assigned to that prefill worker, whatever its session, at most eight on one request, and never on a request of the session itself: the tier would apply it before that request has read its prompt. A request of the session that reaches the prefill worker before the release was sent, or that says `false`, takes the release back. A turn that its decode worker prefills itself cannot renew a lease: if it says `false` the lease stays as it is. |
| `host_lease_ttl_ms` | `hold-on-announcement`, from `ANNOUNCE_TTL_MS` | How long the host tier keeps a lease after the request that last asked for it has ended; 300000 when unset, at most 3600000. It ends the lease of a session that is never heard of again, and of one whose release never reached the worker. |
| `host_lease_ttl_auto` | `hold-on-announcement`, with `ANNOUNCE_TTL_AUTO=1` | Off unless asked for. The time of a lease follows the gaps that the plugin sees. A gap is the time between two consecutive requests of one session that are assigned to the same prefill worker and each carry `cpu.retain`, whatever became of the lease in between; one longer than the host tier keeps any lease is not counted. A request then asks for the 90th percentile of the last 64 gaps seen on its prefill worker, multiplied by 1.25: of the gaps in ascending order, the one at nine tenths of their number, rounded up. It never asks for less than `host_lease_ttl_ms`, which is also what it asks for while that worker has shown fewer than 8 gaps, and never for more than 3600000. So the switch only lengthens the configured time. A renewal carries the newest figure, and the host tier extends a lease that is live and never shortens it. The plugin's `leases` line then goes on with each prefill worker's figure in seconds (`ttl_s`) and the number of gaps it rests on (`gaps`). |
| `host_lease_room` | `hold-on-announcement`, from `ANNOUNCE_ROOM` | Off unless asked for; `"worth"` or `"book"`, and only with `host_lease`. For a prefill worker whose host tier is smaller than the prompts it is asked to hold. The plugin counts, for each prefill worker, the distinct blocks of the prompts it has asked leases for there; two prompts have a block in common only as far as they are the same from their first block on. A request that says `false` carries `cpu.retain` only if its prompt fits the tier beside them. One that does not fit is booked like a request that announced nothing: no `cpu.retain`, and no lease is remembered for it. The word names the rule by which leases give way. `"worth"`: a lease is worth the blocks of its prompt multiplied by the chance that its session comes back while it lasts. The chance is read from the last 64 lease requests that have ended on that worker: of those that were open for longer than the lease's session has been away, the share that ended in a request of their session booked there before the lease's time is over. A prompt that does not fit is worth its blocks multiplied by that chance for a lease asked for now. The leases worth least are released on the same booking, `cpu.release` before the request's `cpu.retain`, until the prompt fits; a lease older than every lease request that has ended goes first. If the next lease to go is not worth less than the prompt, if none is left that can go, or if the booking has no place for one more release, none is released and the request goes without `cpu.retain`. So it is while fewer than 8 lease requests have ended on that worker. Never released for room: a lease that a request in its prefill hop has asked for, one whose session has a request in its hop on that worker, and one whose prompt a request that has arrived at the router starts with. The lease of a session whose own request went without `cpu.retain` holds an earlier prompt of that session: it is released at that request's decode booking, unless a request of the session has asked for it meanwhile. `"book"`: nothing is weighed. The prompt is counted beside the prompt of every lease remembered on that worker, the session's own among them. If it does not fit, the leases of sessions that are away are released on the same booking, the one whose session was booked longest ago first, until it fits; never a lease that a request in its hop has asked for, or whose session has a request in its hop there. If the prompt still does not fit, the request goes without `cpu.retain`, the leases that went stay released, and its session's own lease stays as it is. A session is away when no request of it has been booked for longer than the 90th percentile of the last 64 gaps on that worker, multiplied by 1.25. They are the gaps of `host_lease_ttl_auto`, kept with or without that switch, and no session is away until 8 gaps are known. While the time of a lease is shorter than that percentile the rule stands aside: every request asks as without it. |
| `host_blocks` | `hold-on-announcement`, from `ANNOUNCE_HOST_BLOCKS` | Only with `host_lease_room`. The blocks that a prefill worker's host tier holds, as the worker logs them when it starts. It is one figure for all prefill workers, which is what the launcher gives; the plugin also takes a worker's own figure in that worker's entry of `workers`. Unset or 0, the size is learned: the most blocks that the worker's KV events have shown in the tier, once the tier has dropped a block, and only if the router has followed the worker's event stream from its first batch. Until then, and after a batch was missed, the size is unknown and every request asks as without the rule. |

The two actions are vLLM's and not KVCR's. They travel in the request's KV hint like every
other action, numbered by the router, and the worker hands the hint to its engine as it is:

```json
{"protocol_version": "0.1", "message_id": "<request id>", "actions": [
  {"action_id": "a1", "action_type": "cpu.release", "action_version": "1.0",
   "payload": {"lease_id": "kvcr-peer-fetch:<another session's id>"}},
  {"action_id": "a2", "action_type": "cpu.retain", "action_version": "1.0",
   "payload": {"lease_id": "kvcr-peer-fetch:<session id>", "ttl_s": 300.0}}
]}
```

The host tier ends a released lease when the request enters the engine, and grants the
request's own when the request ends. KVCR sees the same hint, refuses the two actions it
does not know, with one warning, and runs a `kv.fetch` that is beside them. The preset sends
no `kv.fetch` (`min_fetch_blocks` above any prompt), so that it differs from no hints by the
lease alone; give `PEER_PARAMETERS` yourself to have both.

- Depends on: vLLM whose host tier has retention leases
  ([vllm-project/vllm#70151](https://github.com/vllm-project/vllm/pull/70151); vLLM 0.35.0
  has them), with its eviction policy `lru` or `arc`. KVCR on both workers with no pool, as
  for fetch: it gives a worker the control endpoint by which the router knows it. A prefill
  worker that keeps what it computes in its host tier, which is the launcher's default; the
  preset refuses `PREFILL_SELF_OFFLOAD=0`, with which the tier would have nothing to lease.
- Expected to help where the no-hint baseline loses a session's prefix between two of its
  turns: other sessions' prompts pass through the prefill worker's host tier meanwhile and
  push it out, oldest first. With the lease, the prompts that go first are those nobody
  announced and those of sessions that are over. It needs no pool, no transfer and no KVCR
  feature, and it does not depend on a request waiting in the router.
- A lease is a preference and no ban. When everything else in the tier is leased or in
  use, leased blocks are evicted too, in the eviction policy's own order. Who loses then
  follows from how the tier stores a prompt: one step of the engine at a time, each store
  protecting only the blocks of its own step, and none of the request's blocks under a
  lease until the request ends. So when leased blocks fill the tier, a newly announced
  prompt takes the room for its first step from the oldest lease and the room for every
  later step from its own earlier blocks. Its next turn finds the head of the prompt gone,
  loads nothing and computes the prompt again, while the older leases mostly survive. This
  was seen in a check on GPUs and reproduced with vLLM's own host-tier code. So the hold
  helps while the announced prompts of the sessions that are waiting for a turn fit into
  the prefill worker's host tier. Beyond that the newest announcements are the ones lost.
  A harness that says `true` when a session ends, and an `ANNOUNCE_TTL_MS` that is not much
  longer than the gap between turns, keep the leases of sessions that are over from adding
  to what the tier has to hold. This follows from the mechanism and was not measured.
  Neither helps when the announced prompts of the live sessions alone exceed the tier.
  For that case the plugin has a rule that decides which prompts get a lease. It is off
  unless asked for, and the next point describes it.
- When the announced prompts of the live sessions exceed the prefill worker's host tier,
  the plugin can choose which of them get a lease, where otherwise the tier drops the
  newest. Two settings are for that case. Both are unset by default, and without the
  first the plugin asks for every lease, as described above.
  - `ANNOUNCE_ROOM` (the plugin's `host_lease_room`, in the table above): `worth` or
    `book`. The plugin then counts, for each prefill worker, the prompts it has asked
    leases for there, in distinct blocks. A request that says `false` asks for its lease
    only if its prompt fits the tier beside them. If it does not fit, leases give way to
    it by the rule that the word names, or the request goes without `cpu.retain` and is
    booked like one that announced nothing. With `worth` a lease is worth the blocks of
    its prompt multiplied by the chance that its session comes back to that worker
    before the lease ends. The plugin reads the chance from how the last 64 lease
    requests there ended: in a later request of their session on that worker, or
    without one. The leases worth least are released on the same booking until the
    prompt fits. When the next lease to go is not worth less than the prompt, none is
    released and the prompt goes without its lease. So it is while fewer than 8 lease
    requests have ended on that worker. With `book` nothing is weighed. Only the
    leases of sessions that are away are released: sessions of which no request has
    been booked for longer than the 90th percentile of the last 64 gaps between a
    session's lease requests on that worker, multiplied by 1.25. A prompt that still
    does not fit goes without its lease. While the time of a lease is shorter than that
    percentile, `book` stands aside and every request asks as without the rule. So
    give `book` an `ANNOUNCE_TTL_MS` above the gaps, or `ANNOUNCE_TTL_AUTO=1`.
  - `ANNOUNCE_HOST_BLOCKS` (the plugin's `host_blocks`), only with `ANNOUNCE_ROOM`: the
    blocks that the prefill worker's host tier holds. It is the N of the line `Created
    TieringOffloadingManager with primary tier (lru, N chunks)`, which vLLM writes into
    the prefill worker's log (`prefill.log`) when the worker starts; the word before N
    is the tier's eviction policy. Unset or 0, the plugin learns the size from the
    worker's KV events. It knows the size only after the tier has dropped its first
    block, and only when the router has followed that worker's event stream from its
    first batch. Until then the rule does nothing. It does nothing either after the
    router has joined a worker's stream late or missed a batch of it, as after a
    restart of the router while the workers keep running: state the size there.

  Which to choose. Start with `worth`: it did best where the two were tried (below).
  `book` is the simpler rule. It acts in two ways only: it withholds a lease, and it
  releases the leases of sessions that have stayed away for longer than sessions do
  between two turns. Neither is a safe default for every mix of sessions, which is why
  both are off unless asked for.

  When to leave it off. Where the announced prompts fit the tier the rule has nothing
  to decide: leave both settings unset. And do not rely on it for a mix of sessions
  other than the one it was tried on (below) before it has been measured there against
  the plain hold: in a simulation single runs lost against it.

  What it costs. The rule makes no room. It chooses who goes without, where the tier
  alone would drop the newest prompt. A session whose lease the rule releases computes
  its prompt again at its next turn, as far as the tier has dropped it by then. So
  does a session whose request went without a lease, and with `worth` that session
  also gives up the lease it held for its earlier prompt. `worth` judges a lease by
  how the last lease requests on that worker ended, so it is right only as far as the
  live sessions behave like the ones before them.

  Which size to state. State what the worker logged. The rule withholds the lease, not
  the store: a request that goes without a lease still has its prompt written into the
  tier, like any other. In a tier that holds exactly the leased prompts, the first
  blocks it writes push out blocks of the oldest lease, and then it overwrites its
  own. In a tier with some room beyond the leased prompts it overwrites itself in that
  room, and the leased prompts stay whole. Both were seen in a check on GPUs, each with
  the tier's own size stated. A size stated a little under the tier's would keep such
  room free, since the rule keeps the prompts it has asked leases for within the
  stated size. That was not tried. How much room is needed depends on how much of a
  prompt the worker writes at a time, and only that one check looked at it. Never
  state much less. A size stated too small makes the rule withhold leases that would
  have fit, and one stated too large only makes it act later. In a simulation the
  first lost against the plain hold on many of the workloads, and the second only gave
  up part of the gain. A learned size is the tier's whole size, with no room to spare.

  What the plugin's log shows. A request that announced a next turn and carries no
  `cpu.retain` has a `lease-withheld` line in the place of its `lease` line. It names
  the blocks of the prompt (`prompt_blocks`), the distinct blocks that were counted
  (`book_blocks`) and the tier's size (`room_blocks` with `worth`, `tier_blocks` with
  `book`). With `worth` it also has the prompt's worth, the least worth among the
  leases that could give way, and the number of ended lease requests the chance rests
  on (`observations`). A `lease-release` line has the reason `room` for a lease that
  `worth` released; where the lease gave way to a prompt, the line also has the lease's
  worth and the prompt's. It has the reason `away` for a lease that `book` released,
  with how long its session had been away and from when a session counts as away. The
  `leases` line goes on with a part that starts with `room` and the rule's name. With
  `worth` it counts the leases released by reason, the requests that went without a
  lease (`withheld`) and the bookings whose prompt did not fit (`over`). With `book` it
  counts the requests that went without a lease, the leases released because their
  session was away (`away`) and the bookings at which the rule stood aside (`aside`).
  Then it names, for each prefill worker, the tier's size and where the figure is
  from: `configured`, `seen` for a learned size, or `unknown`. Three things to look for
  there. A size that stays `unknown`, and an `aside` count that keeps growing: in both
  cases the rule is doing nothing. And, where neither is the case, counts of
  `withheld`, `over` and `away` that stay at 0: the announced prompts have fit the tier
  so far, and the rule has had nothing to decide.

  What was tried on GPUs. One workload of multi-turn agent sessions with short outputs,
  one prefill and one decode worker and a few client slots, at two sizes of host
  memory at each of which the leased prompts overflow the tier. The lease time was
  fixed and the tier's size was stated as the worker logged it. The hold with `worth`
  gave clearly more output than the plain hold at both sizes. It gave as much as or
  more than a reference run in which the client itself left the announcement off the
  requests that were known beforehand to overflow the tier. `book` gave less than
  `worth` at both sizes, and a little less than that reference at the tighter size.

  What was not tried on GPUs. The rule with outputs at their recorded length: there
  only the reference was run, on another machine and model, and it gained over the
  plain hold. Other mixes of sessions: in a simulation, on the workloads on which the
  plain hold itself is steady from run to run, neither rule lost against it in the
  median of the runs, and single runs did lose. More client slots. Several prefill
  workers. A size stated under the tier's. And the comparison above had neither a
  learned size nor `ANNOUNCE_TTL_AUTO` beside the rule. The plugin's part is covered
  by its unit tests.
- The release matters as much as the lease. A harness that never says `true` leaves the
  leases of finished sessions in place until they expire, and they then hold memory against
  the sessions that are alive. `ANNOUNCE_TTL_MS` bounds that. It has to be longer than the
  real gap between a session's turns, as for the other harness presets, and not much
  longer.
- That gap is not the harness's alone. A session's next turn waits behind the turns of the
  other sessions, so the gap grows with the length of the outputs and with the number of
  sessions that share the workers. A lease that ends before its turn protects nothing, and
  the turn computes its prompt again. The plugin's `leases` line counts such leases under
  `lapsed`: a count that keeps growing while the sessions are alive says that
  `ANNOUNCE_TTL_MS` is too short for the load. This was seen on GPUs (below).
- A longer time is not a safe default either. In a trial with outputs at their recorded
  length, a lease well beyond the longest gap cost nothing where the host memory was
  ample, and cost output where it was short: leases that outlive their use hold room that
  the other sessions need, and more prompts were computed again. So set
  `ANNOUNCE_TTL_MS` a little above the gaps between a session's turns under the load at
  hand, which the times of the plugin's `lease` lines show, and no higher than that where
  memory is short.
- The plugin can follow that gap itself. With `ANNOUNCE_TTL_AUTO=1` (the plugin's
  `host_lease_ttl_auto`, in the table above) a request asks for a lease a little longer
  than the long gaps between a session's lease requests that the plugin has seen on that
  prefill worker, and never for less than `ANNOUNCE_TTL_MS`, which stays the time while
  few gaps are known. A gap that grows with the outputs or with the number of sessions is
  then followed without a time set by hand. A time that was set too high stays as it is:
  the switch only lengthens a lease. It follows a gap that grows sooner than one that
  shrinks: the time goes up as soon as seven of the last 64 gaps on a prefill worker are
  long, and comes down only when fewer than seven of them are left, which can take 58
  more gaps there. Until then the leases are longer than the load needs, and where host
  memory is short that costs output as a time set too high does (the point above). The
  plugin's `leases` line shows the time in use and the number of gaps it rests on. The
  rule comes from a simulation of the hold and is covered by the plugin's unit tests. It
  was tried on GPUs in one direction: with outputs at their recorded length, on a load
  whose gaps exceeded `ANNOUNCE_TTL_MS`, a hold with the switch gave the output of a hold
  whose time had been set by hand above the longest gap. The leases asked for before
  enough gaps were known had `ANNOUNCE_TTL_MS`, some of them ended before their turn, and
  the median time to first token was a little longer than with the time set by hand. The
  other direction, a gap that shrinks where host memory is short, was not measured. Use
  the switch where the gaps of the load are not known beforehand or change with the load.
  It is off unless asked for.
- A release needs a later request on the same prefill worker to carry it. On an idle
  worker it waits, and the lease ends by its time.
- The plugin does not use the next turn's size or the reuse limit here: a request that says
  `false` and takes the prefill hop asks for the lease over everything it loaded and
  stored, also when the next turn will stay on the decode worker.
- A session whose harness sends no header gets no lease, and the tier evicts unleased
  blocks before leased ones, so that session's prompts are the first to go. Under no hints
  they would have competed with the others on equal terms: a silent session is served
  worse here than there. Which eviction policy the tier has then matters, and no one policy
  is right for every fleet. `arc` evicts blocks it has seen once before blocks it has seen
  more often. That keeps more of a silent session's prompt, which is read at every turn.
  It also takes a newly stored prompt's blocks, seen once, before the prompts of sessions
  that are over, seen often, and an announced prompt has no lease until its request ends.
  vLLM's default, `lru`, has neither effect. So the preset sets no eviction policy. Give
  `PREFILL_TIERING_EXTRA='{"eviction_policy":"arc"}'` when a large part of the sessions
  sends no header, and leave the default when all of them announce.
- What has been run on GPUs. First a check of the mechanism: with other prompts pushed
  through the prefill worker's host tier meanwhile, the next turn of a leased prompt loaded
  all of its blocks from the tier and the next turn of an unleased prompt none; without
  the lease the first loaded none either; and a release gave the room to a later prompt.
  Then one comparison, two runs of each setup at equal host memory: DeepSeek-V2-Lite with
  one prefill and one decode worker on the workload of section 6, with outputs capped at
  16 tokens, a few client slots (fewer than sessions) and a shortest-first queue. There
  the preset was ahead of the best no-hint setup and of the best preset with pools in
  output, computed the smallest share of prompt tokens on prefill and had the shortest
  tail in time to first token. The same setup without the lease was the slowest of the
  comparison, so the gain is the lease's. Two further trials on that setup, two runs of
  each. With a large part of the sessions silent, the preset on `lru` fell below the best
  no-hint setup and the silent sessions computed most of their prompts again; on `arc` it
  stayed ahead of that setup, the silent sessions computed clearly less again and the
  announcing sessions lost nothing, so the lease holds on an `arc` tier. With more host
  memory, enough for the leases to fit, and every session announcing, the preset was
  slower on `arc` than on `lru`. One more trial gave the preset the deadline of the
  shortest-first queue (`QUEUE_DEADLINE_MS`, section 2). The 99th percentile and the
  slowest request came down to where the deadline had brought them for the preset with
  pools, far fewer requests had to be released overdue than there, the 90th percentile
  rose only a little, and the output did not fall: of the settings tried on that setup,
  the preset with the deadline had the most output and a bounded tail. Three more
  trials changed one thing each. With more client slots, still fewer than sessions, the
  preset still led the best no-hint setup, the preset with pools no longer did, and the
  longest waits grew for every setup. The deadline then still bounded them, but it
  lowered the preset's output clearly, and a longer deadline brought no more output
  back: the price of the deadline grows with the number of requests in flight. And a
  higher `LOCAL_PREFILL_TOKENS`, which helps the no-hint setup with short outputs,
  brought the preset nothing. Further trials ran the workload with outputs at their
  recorded length, where generating takes more of the time than computing prompts. The
  preset still led the best no-hint setup in output, by less than with short outputs,
  and its median time to first token was much shorter. That held with a few and with
  more client slots, and on a second model. The preset with pools had no clear lead
  there. With more client slots the deadline then bounded the longest waits and did not
  lower the output. On the second model the default `ANNOUNCE_TTL_MS` was shorter than
  the gap between a session's turns, which had grown with the outputs: a large part of
  the leases ended before their turn and the preset kept only part of its lead. With a
  longer time few leases ended early and the lead was whole. The trials of
  `ANNOUNCE_ROOM`, for a tier that the leased prompts overflow, are in the point on it
  above. Two models and one
  workload say little about another load. `bench/compare-policies.sh` (section 6)
  measures the presets
  on yours, each with its own memory split and with 32 client slots unless `CONCURRENCY`
  says otherwise; a no-hint baseline with its memory on the prefill worker, or a pool
  preset with another split, needs `run_arms.sh` (section 6, "Memory"). The plugin's part
  is covered by its unit tests.

### Limits

- Tried with one prefill and one decode worker only, on the workload of section 6.
- **Models with more than one KV cache group are not supported with hints**: models whose
  layers do not all use ordinary or latent attention, such as those with sliding-window,
  linear-attention or recurrent-state layers. The launcher starts every worker with
  `--disable-hybrid-kv-cache-manager`, which makes a model one group or stops it at start.
  With vLLM's hybrid manager switched on, KVCR refuses a move, a copy or an invalidation for
  a block hash that is stored under two groups, and the plugin follows a worker's first group
  only, and only when that is ordinary or latent attention; otherwise it sends nothing and
  reports no error. This holds for every hint policy of this guide, not only for this
  section's.
- **Without hints a decode worker's host memory is not read**, as long as its GPU holds the
  prompts it decodes from, which was the case in the setups these policies were developed
  on. The worker reuses a session's prompt from its GPU, where the last turn left it, and no
  other worker can ask for what its host tier holds. Host memory therefore belongs on the
  prefill worker. Keep that in mind when a hint policy is compared with no hints at equal
  memory (section 6): the fair no-hint baseline has its host memory on the prefill worker,
  not half of it on each.

### Trying it without a harness

The benchmark's replay client can speak as a harness. It works out from the manifest what
an exact harness would know and sends it: `bench/agentx/replay.py --harness-hints
[--next-turn-header NAME] [--reuse-limit-header NAME]`. It counts what a later request
reuses in whole KV blocks of the engine: `--hint-block-tokens N` is the workers'
`BLOCK_SIZE` (default 256), and `run_arms.sh` passes it. `compare-policies.sh` switches the
harness on for every policy of a run in which `POLICIES` names a harness preset (section
6). Options make the client a harness that is silent, coarse or wrong, one policy at a time
(`ARM_CLIENT_<preset>`):

| Client option | What the client's harness does |
| --- | --- |
| `--hint-silent-sessions F` | Each session says nothing at all with the chance F. |
| `--hint-silent-requests F` | Each request says nothing with the chance F. |
| `--next-turn-class B` | The size is sent as a class: 0 below B tokens, a number above any threshold otherwise. |
| `--next-turn-noise S` | The size is wrong by a random factor; S is the spread in doublings. |
| `--hint-false-announce F` | Each stream end says `false` with the chance F: a next turn that never comes. |
| `--hint-missing-end F` | Each request that would say `true` says nothing with the chance F. |
| `--reuse-limit-scale X` | Every limit is the exact one times X. Below 1 the harness says too little. |
| `--hint-seed N` | Seeds the draws of the options above. |

A chance is drawn for each session or request by itself, so the number that is hit depends
on the seed; the client's summary (`requests.summary.json`) has the counts.

## 4. Settings

A preset reads a few plain settings and turns them into launcher settings. A launcher setting
that you give explicitly always wins over the preset, and the launcher says so in its log.

| Setting | Read by | Meaning |
| --- | --- | --- |
| `POLICY` | launcher | The preset: `no-hints`, `no-hints-shortest-first-held`, `fetch`, `move-invalidate-early`, one of the harness presets `harness-announce`, `harness-announce-next-turn-copy` and `harness-announce-next-turn-move`, or `hold-on-announcement`. Without it the launcher behaves as before and reads only its own settings ([README.md](README.md), section 4). |
| `MEM_PER_WORKER_GIB` | all | Host memory each worker may use for KV outside its GPU, in GiB. The first three presets and `hold-on-announcement` make all of it the worker's host tier. Move + invalidate and the harness presets split it into host tier and pool. |
| `LOCAL_PREFILL_TOKENS` | all | The threshold of section 1: about what a decode worker computes in half a second (prefill rate in tokens per second x 0.5). |
| `QUEUE_ORDER` | all but `no-hints-shortest-first-held` | `arrival` (default): first come, first served; the launcher's `QUEUE_POLICY=fcfs`. `shortest-first`: fewest tokens to compute first; `QUEUE_POLICY=wspt`. |
| `QUEUE_HOLD_FRAC` | all but `no-hints-shortest-first-held` | The hold fraction, default 60. The router gives a prefill worker new requests while the prompts in their prefill hop there are below this many times the engine's batched-token budget, and holds the rest. A lower value holds more: with 5, about one long prompt is inside the engine at a time. The order applies to held requests only. |
| `FETCH_LAYOUT` | `fetch` | `prefill-keeps-copy` (default) or `one-copy`. |
| `KV_BYTES_PER_TOKEN` | `move-invalidate-early` | Bytes of KV one prompt token takes on a worker, for the pool's slot count. Ordinary attention: layers x 2 x KV heads x head size x 2 bytes (bfloat16); Llama 3.1 8B: 32 x 2 x 8 x 128 x 2 = 131072. Models that keep a compressed attention state take less (DeepSeek-V2-Lite: 31104). A worker's log states its host tier's size in blocks, which gives the bytes per block. |
| `PREFILL_HOST_TIER_GIB`, `DECODE_HOST_TIER_GIB` | `move-invalidate-early` | The part of `MEM_PER_WORKER_GIB` that stays the worker's host tier. Default: room for one prompt of `MAX_MODEL_LEN` tokens, in whole GiB. |
| `WAITING_TTL_MS` | `move-invalidate-early` | How long a waiting request's prefix is kept for it. Default 600000 in arrival order, 60000 with a shortest-first queue. |
| `LANDING_TIMEOUT_MS` | `move-invalidate-early` | Optional, for workers whose KV events reach the router late. How long a moved block counts as in the pool it went to before that pool has reported it, in milliseconds. Unset: the plugin's five seconds (section 2). |
| `ROOM_COUNTS_DROPS` | `move-invalidate-early` | Optional, for the same case. 1: a prefix is sent into the slots the prefill pool is freeing without waiting for the event that reports the drop. Sets `LANDING_TIMEOUT_MS` to 30000 unless it is given, and stops when it is given lower (section 2). |
| `ANNOUNCE_TTL_MS` | the harness presets, `hold-on-announcement` | How long an announced prompt is kept for the session's next turn, in milliseconds. Default 300000. It has to follow the real gap between a session's turns (section 3). With `hold-on-announcement` it is the time of a lease, at most 3600000. |
| `ANNOUNCE_TTL_AUTO` | `hold-on-announcement` | Optional. 1: the plugin takes the time of a lease from the gaps between a session's lease requests that it sees, and `ANNOUNCE_TTL_MS` is the least time (section 3, "Hold on announcement"). Unset or 0: every lease gets `ANNOUNCE_TTL_MS`. |
| `ANNOUNCE_ROOM` | `hold-on-announcement` | Optional: `worth` or `book`. For a prefill worker whose host tier is smaller than the announced prompts it is asked to hold. The plugin then decides which prompts get a lease and which leases give way: by what each lease is worth (`worth`), or only the leases of sessions that are away (`book`). A session whose lease is released computes its prompt again (section 3, "Hold on announcement"). Unset or empty: no rule, and every announced prompt asks for its lease. |
| `ANNOUNCE_HOST_BLOCKS` | `hold-on-announcement` | Optional, only with `ANNOUNCE_ROOM`. The blocks that the prefill worker's host tier holds, which the worker's log states when it starts. State that figure, and never much less: with a size stated too small, leases that would fit are withheld (section 3, "Hold on announcement"). Unset or 0: the plugin learns the size from the worker's KV events, and the rule does nothing until it is known. |
| `NEXT_TURN_HEADER` | the two next-turn presets | The header with the next turn's size. Default `x-claude-code-next-input-tokens`. |
| `REUSE_LIMIT_HEADER` | the harness presets | Optional. The header with the reuse limit, such as `x-claude-code-reuse-prefix-tokens`. Unset: no limit is read. |

The harness presets also read the settings of `move-invalidate-early`, with one difference:
`WAITING_TTL_MS` defaults to 600000 in both queue orders.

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

A harness preset sets what `move-invalidate-early` sets, and adds to `PEER_PARAMETERS` the
plugin parameters of section 3. `hold-on-announcement` sets what `no-hints` sets, with
`SPILL_POLICY` `peer` and `PEER_PARAMETERS`
`{"host_lease":true,"host_lease_ttl_ms":300000,"min_fetch_blocks":1000000}`.
With `ANNOUNCE_TTL_AUTO=1` the object also has `"host_lease_ttl_auto":true`. With
`ANNOUNCE_ROOM=worth` it also has `"host_lease_room":"worth"`, or `"book"` for `book`, and
with an `ANNOUNCE_HOST_BLOCKS` of N above 0 beside it `"host_blocks":N`.

**Sizing the two pools.** A preset with pools gives each worker `MEM_PER_WORKER_GIB` and
makes what the worker's host tier leaves of it the worker's pool, so the two pools come out
about equal. Where the KV memory of both workers is one budget, as with a prefill and a
decode worker on one host, that is not the best split for the harness presets. They send an
announced prompt to the prefill worker's pool without waiting for the session's next
request, so the decode worker's pool is needed only for prompts on their way there. Size it
for the prompts in transit: about one largest prompt with a few client slots, and more with
many requests open at once, where a pool of one prompt was too small. Give the rest to the
prefill pool. Tried on three models, each with one prefill and one decode worker on one
host, the harness presets did clearly better with such a split than with a larger decode
pool. In one setup with several decode workers and long outputs the smaller decode pool
changed nothing. Other layouts and loads were not tried. The split assumes that the decode
worker's GPU holds the prompts it decodes from (section 3, "Limits"). With
`move-invalidate-early` by itself a prefix stays in the decode pool until the session's
next request waits in the router, so there the prompts in transit include those of the
sessions between two turns.

To set a split, give `PREFILL_SLOTS` and `DECODE_SLOTS` yourself, in blocks: one slot holds
one block, and a prompt of N tokens is N / `BLOCK_SIZE` blocks. Give `PREFILL_HOST_BYTES`
and `DECODE_HOST_BYTES` too if the host tiers should change. What you give wins over the
preset. The launcher checks none of the four against `MEM_PER_WORKER_GIB`: keeping the two
workers' host tiers and pools together within the budget is yours. `compare-policies.sh`
runs every preset with the preset's own split (section 6, "Memory").

## 5. Running one policy

`dynamo-kvcr-hint-policies:v1`, the image named here and in section 6, is not published in a
registry and this repository has no Dockerfile for it. It stands for the stack of section 9 on
`vllm/vllm-openai:v0.35.0`: this branch's Dynamo runtime and launcher, KVCR at pull request
196 installed as the only KVCR, and vLLM at pull request 66154, which for the comparison
also has to register the metric that section 9 names. Build an image of that stack and give
it this name, or name yours in `IMAGE`. Without an image, install the stack and use the last
paragraph of this section. An image whose Dynamo is older than this branch does not have
the plugin parameters of section 3: its router refuses a harness preset's policy file each
time it tries to install the plugin, so the plugin is never installed, and in the benchmark
such an arm is never ready. That holds for an image that was built under this name before
this branch, for the four policies of section 2: build it again from this branch, or give
the new image another name in `IMAGE`.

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
- A harness preset takes the same settings as move + invalidate, as in the command above
  with `POLICY=harness-announce-next-turn-move`, and optionally `ANNOUNCE_TTL_MS`,
  `NEXT_TURN_HEADER` and `REUSE_LIMIT_HEADER` (section 4).
- `POLICY=hold-on-announcement` takes the settings of `no-hints`, and optionally
  `ANNOUNCE_TTL_MS`.
- `docker logs hints` begins with what the preset resolved to, one launcher setting per
  line. Three lines follow: the KVCR and the vLLM that the workers import, each with its
  commit where the installation records one, and the KV transport (section 8). That is the
  place to check what is running. For a harness preset the resolution ends with the request
  headers its plugin listens to.
- The endpoint is OpenAI compatible and the model's name is `/model`. Send every request of
  a session with the same `x-dynamo-session-id` header. With a harness preset the client, or
  the harness in front of it, also sends the headers of section 3; a request without them is
  served as by move + invalidate.
- `PREFILL_GPU_KV_BYTES` is not part of a policy. It caps the prefill worker's GPU KV cache,
  which is how the comparison makes that cache smaller than the sessions' KV.
- KVCR's counters are off in this command (`KVCR_TELEMETRY`, 0 by default): a policy needs
  none. The comparison of section 6 turns them on, and section 9 says what they need of
  vLLM.

Outside a container, with this branch's Dynamo and the rest of the stack installed, the same
settings go in front of `serve.sh`: `POLICY=fetch MEM_PER_WORKER_GIB=40 ... bash serve.sh`.

## 6. Comparing the policies

`bench/compare-policies.sh` runs the four policies on the same requests with the same host
memory on every worker, each in a container of its own, and prints one table:

```bash
cd bench
bash compare-policies.sh configs/policies-deepseek-v2-lite.env /models/deepseek-v2-lite-chat results/dsv2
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
- **Policies.** `POLICIES` names the presets to run; the default is the four of section 2.
  To compare harness policies, name them, with the policies to read them against:
  `POLICIES="no-hints move-invalidate-early harness-announce-next-turn-copy
  harness-announce-next-turn-move" bash compare-policies.sh ...`. `hold-on-announcement`
  is named in the same way, and switches the clients' harness on like a harness preset.
- **Harness hints.** When `POLICIES` names a harness preset, the replay client of every
  policy of the run speaks as an exact agent harness (section 3) and sends the headers the
  presets listen to. All policies then get the same requests, and a policy whose plugin does
  not listen ignores the headers. `REUSE_LIMIT_HEADER=x-claude-code-reuse-prefix-tokens`
  turns the reuse limit on in every harness preset of the run, and `ANNOUNCE_TTL_MS` sets how
  long their announcements live. `ARM_CLIENT_<preset>`, exported, with the preset's name
  written with `_` for `-`, gives one policy's client the options that make its harness
  imperfect: `export ARM_CLIENT_harness_announce_next_turn_copy="--hint-silent-sessions 0.5
  --hint-seed 1"`. The script prints what the clients send, and `DRY_RUN=1` prints each
  client's options. An option that `run_arms.sh` would refuse is refused here first, in a
  dry run too.
- **Memory.** Every policy gets `MEM_PER_WORKER_GIB` on each worker and divides it as its
  preset says. `MEM_PER_WORKER_GIB=32 bash compare-policies.sh ...` overrides the file.
  Side by side, the four policies take eight times that much host memory. The script cannot
  place a no-hint policy's memory on the prefill worker (section 3, "Limits"), and it
  cannot divide a harness preset's memory between the two pools in another way than the
  preset does (section 4, "Sizing the two pools"); for either start `run_arms.sh`
  yourself.
- **Queue.** `no-hints-shortest-first-held` has its own queue. The other policies get
  `QUEUE_ORDER` and `QUEUE_HOLD_FRAC` (default: arrival order, 60). With
  `QUEUE_ORDER=shortest-first` a waiting request's prefix is kept for 60000 ms by
  `move-invalidate-early` and for 600000 ms by the harness presets (section 4). To compare
  them in that order give `WAITING_TTL_MS=600000`, so that they differ only in what they do
  with the harness's words.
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
  the table's heading (section 8).

Results: `OUT_DIR/run1/<preset>/` and `OUT_DIR/run2/<preset>/` hold each policy's logs,
requests and counters. Beside them, `<preset>-launch.json` is what the policy was started
with, every launcher setting included, and `<preset>-serve.log` is the launcher's output. It
begins with the three lines about the KVCR, the vLLM and the KV transport (section 5) and
does not hold the preset's resolution, because here the script resolved the preset.
`OUT_DIR/table.md` is the table; its heading names the settings file, the model, the
workload, the client slots, the memory, the image and the KV transport. With fewer GPUs than
policies a run is split (`run1-1`, `run1-2`). A comparison counts only if the script exits 0
and no request failed. Nothing else should use the machine meanwhile.

## 7. Reading the table

One row per policy and run.

| Column | Meaning |
| --- | --- |
| Policy, Run | The preset's name in words, and the run number. |
| Queue, Host memory per worker | What the row ran with: queue order and hold fraction (section 4; a lower fraction holds more in the router), host tier and pool on each worker. |
| Output tok/s | Output tokens of completed requests over the wall time. Higher is better. With outputs capped at 16 tokens it measures how fast prompts get through prefill. |
| Wall s | From the first request sent to the last one finished. |
| TTFT p50 s, TTFT p99 s | Time from sending a request to its first token, at the median and for the slowest one in a hundred. Compare both: a queue order can improve the median and worsen the tail. |
| Prompt tokens computed on prefill | The share of all prompt tokens that the prefill worker computed. The rest was reused or computed on the decode worker. Lower is better; the floor is the share of tokens that are new. |
| Failed requests | Must be 0. |
| kv.fetch hints: sent; served | Hints the router attached, and how many of them were sent as insurance only (naming a copy the worker needs only if it drops its own). Served: hints whose request went on to copy blocks, and the blocks copied. |
| kv.move actions: sent; served | Moves the router sent and the blocks they named. Served: blocks that arrived in the destination pool. |
| kv.invalidate actions: sent; served | Invalidations sent and the blocks they named. Served: blocks the router saw dropped, from the workers' KV events (the messages a worker publishes when it stores or drops a block). `n/a` there is not a failure: the plugin counts confirmed moves and invalidations together, so the invalidations' share is printed only when everything it sent was confirmed. |
| Harness hints: said; what the plugin did | Only in a run whose clients spoke as a harness. Said: how many requests said `false` and `true`, and how many sizes and limits were sent. What the plugin did, from its own counters: prompts announced and sessions ended, where the harness said the next turn would be prefilled, the blocks sent ahead for announced prompts and how many of them as moves, the blocks dropped for ended sessions, the blocks marked not to be stored, and the limits that cut a prompt. For `hold-on-announcement`, from its `leases` counters: the leases asked for, how many of those renewed one, the leases released, and those that ended by their time. `the policy does not listen` marks a policy whose plugin has no parameter for them. |

What to check:

- The two no-hint rows show `-` in the hint columns: no plugin ran.
- Fetch: hints sent and used, blocks copied, no moves. Most hints being insurance is normal.
- Move + invalidate: moves sent, about as many blocks arrived as the moves named, and
  invalidations sent. Its fetch hints are mostly insurance and rarely used. **Moves sent but
  no blocks arrived**
  means the workers' KVCR is not the one of pull request 196 or the transport does not
  complete (section 8). For the first, read the `KVCR:` line at the top of
  `<preset>-serve.log`: it must end in `takes kv.move and kv.invalidate on its control
  endpoint: yes`. The loader's `WARNING` about the KVCR appears only when the launcher itself
  loads the preset (`POLICY=`, section 5), not in a comparison.
- A harness policy: prompts announced and sessions ended are close to what the client said,
  the next-turn presets show both aims, and the aimed move shows blocks sent as moves and
  blocks marked. **Requests said `false` and no prompt was announced** means the headers did
  not reach the plugin or its parameters do not listen. Its copies of announced prompts are
  `kv.prefetch` actions, which a note under the table counts.
- Hold on announcement: no fetch, move or invalidation is sent. The leases asked for are
  the requests that said `false` and took the prefill hop, and the leases released are
  close to the sessions that ended. **Requests said `false` and no lease was asked for**
  means the headers did not reach the plugin, or every such turn stayed on its decode
  worker.
- The lines under the table name anything unusual: blocks that expired unconfirmed, blocks a
  worker was asked for and no longer held, missing counters.
- The two runs of a policy show the run-to-run spread. Two policies closer than that are
  level; repeat before concluding otherwise.

`bench/table.py` and `bench/summarize_v2.py` print more per arm from the same directories
([AGENTS.md](AGENTS.md), section 7). `run_arms.sh` prints the second one's text for every arm
after each run, above the table. It is detail for development: its `problems:` line lists
counters that are not zero and is not a verdict. The table and the checks above are.

## 8. KV transport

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

For one policy add the same arguments to the `docker run` of section 5. Compare a policy with
and without RDMA before relying on it: a faster copy does not by itself make a run faster.
For the run without RDMA give the plain arguments in front of the command
(`DOCKER_GPU_ARGS="--gpus all" bash compare-policies.sh ...`), which wins over a line of that
form, or take the line out of `local.env`. Then check that the `KV transport:` lines of the
two runs differ.

## 9. Versions

| Component | Version |
| --- | --- |
| Dynamo | upstream `679f73f` plus the commits of this branch (router plugin `kvcr-peer-fetch` with its harness parameters, router changes for it, worker handler, launcher). |
| KVCR | pull request [ai-dynamo/kvcr#196](https://github.com/ai-dynamo/kvcr/pull/196), developed at `3aefcfc6e72a07b7cc0b144ddb7bfdd6feecc0a6`, four commits on KVCR main `8839674` (0.3.0). Move + invalidate and the harness policies need it, together with the change that delivers inventory events on the framework's thread, which is being added to the pull request (section 2). The no-hint and fetch policies do not: main serves `kv.fetch`, and they were developed on main. |
| vLLM | pull request [vllm-project/vllm#66154](https://github.com/vllm-project/vllm/pull/66154) at `f8f0dd1251` (bounded store admission), on vLLM main `631cab71e6`. Move + invalidate needs it. Hold on announcement needs the host tier's retention leases ([vllm-project/vllm#70151](https://github.com/vllm-project/vllm/pull/70151)), which that tree and vLLM 0.35.0 have. The other policies need no vLLM feature beyond the KVCR tier, and no policy needs anything else of vLLM. The comparison has one need of its own, which is not a policy's: the table's served columns come from KVCR's counters (`KVCR_TELEMETRY=1`, which `run_arms.sh` sets for every arm), and with the counters on the workers' vLLM has to register the `kvcr_unserved_blocks` metric in its KVCR adapter. vLLM 0.35.0 registers it; the pull request's tree at `f8f0dd1251` does not. The need comes with the counters, which are off unless asked for (`KVCR_TELEMETRY`, [README.md](README.md), section 1). |
| NIXL | 1.5.2, as in the `vllm/vllm-openai:v0.35.0` image the stack is built on. |

## 10. Files

| Path | Content |
| --- | --- |
| `policies/*.env` | The presets. Each begins with what the router sends, what the policy needs and its knobs. |
| `policies/load.sh` | Loads a preset; describes the plain settings. |
| `policies/harness.sh` | What the three harness presets share; describes their settings. |
| `serve.sh`, `configure.py` | The launcher. `POLICY` is read at the top of `serve.sh`. |
| `stack_info.py` | The three lines the launcher prints at start: KVCR, vLLM and the KV transport. `python3 stack_info.py` prints them without starting anything. |
| `bench/compare-policies.sh` | The comparison. Its header lists every variable. |
| `bench/policy_table.py` | The table, from the results directories. |
| `bench/agentx/replay.py` | The replay client. Its `--harness-hints` and the options beside it make it speak as an agent harness. |
| `bench/configs/policies-*.env` | Settings files for the comparison. |
| `bench/manifests/bigturn32-out16.json` | The requests. |
| `bench/transport-probe/` | The KV transport probe. |
| `bench/run_arms.sh` | Starts any set of arms and replays a manifest against each; the comparison is a wrapper around it. |
| [README.md](README.md), [AGENTS.md](AGENTS.md) | The earlier policies of this example, every launcher variable, and the benchmark runner in detail. |
