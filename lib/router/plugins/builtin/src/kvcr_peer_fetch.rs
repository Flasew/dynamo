// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Treat the host memory of a prefill worker and its decode workers as one KV store.
//!
//! Under conditional disaggregation a turn is prefilled on a decode worker when little of its
//! prompt is new to that worker, and on the prefill worker otherwise. Without hints each worker
//! can reuse only what it holds itself, so a session has to be kept on every worker that may
//! prefill it, and what one worker evicts is lost. This plugin follows where every block is and
//! uses three KVCR actions:
//!
//! - **Fetch.** A request about to be prefilled on a worker carries one `kv.fetch` naming the
//!   peer that holds most of its prefix in host memory, and those blocks. The engine pulls the
//!   ones it lacks when it looks the prefix up. That is a booking on the prefill worker, or a
//!   booking on a decode worker with no prefill hop before it. The router's decision to skip
//!   the prefill hop is credited with what the decode worker can fetch.
//! - **Move** (`spill`). When a decode worker's KVCR pool is at or above `high_watermark`, its
//!   coldest blocks are named in `kv.move` actions until it would be back at `low_watermark`.
//!   A block another pool already holds goes there, which transfers nothing and only drops
//!   the duplicate. Any other block goes where earlier blocks of its prompt went, or else to
//!   the pool with the most free room. So a block is kept in one pool, a pool that is full
//!   hands blocks on instead of dropping them, and a prompt is not scattered over pools: a
//!   request can fetch from one peer only.
//! - **Prefetch** (`prefetch`). A request that will take the prefill hop waits in the router's
//!   queue first. Meanwhile the decode worker that holds its prefix is told to copy it into
//!   free slots of the prefill worker's pool with `kv.prefetch`, so it is there when the
//!   request runs and is safe from eviction on the decode worker in between. The plugin, not
//!   KVCR, decides what leaves that pool: blocks no waiting or running request needs are
//!   dropped with `kv.invalidate` when room is wanted. KVCR by itself evicts by arrival time,
//!   which drops the prefix that has waited longest: the next one to run.
//!
//! A fetch is attached only when it brings at least `min_fetch_blocks` and at least as many
//! blocks as the booked worker holds of that prefix in its host tier alone and the peer could
//! not send again: a request that waits for a fetch does not hold on to its own copies
//! meanwhile. Every block the peer holds is named, the booked worker's own included, so one it
//! drops before the request runs comes back with the fetch. With `insure`, a booking that gets
//! no fetch of its own still names the peer's copy of its prefix: what a worker holds on its
//! GPU is pushed out by the requests ahead of this one in the engine. Moves and prefetches are
//! sent to the worker that gives the blocks up, so they ride on requests booked there.
//!
//! With `direct`, moves, prefetches and invalidations ride on no request. A KVCR that takes
//! these three on its control endpoint runs them on its own thread, with no request and no
//! engine step. A sender thread plans them for every worker, booked or not, every
//! `direct_tick_ms` and as soon as a request starts waiting for its prefill hop. It pushes each
//! worker one MessagePack envelope: a move or a prefetch to the worker that gives the blocks
//! up, an invalidation to the worker whose pool drops them. A booking then carries only its
//! fetch, which KVCR takes from a request alone. One round names for one worker what one
//! booking on it could carry, and `max_inflight_blocks` bounds what all workers have not yet
//! confirmed. Nothing comes back for an envelope. A worker whose socket does not take one is
//! known at once: its transfers are taken back and the next round plans them again. The
//! sender also looks at every worker's socket before each round, and nothing is moved or
//! prefetched to a worker whose socket takes no envelope, such as one that is gone: its
//! source would take the envelope and the transfer could only expire. Whatever else goes
//! wrong shows only as a transfer that expires. A prefill pool is planned for far more often
//! than it is booked, and the events that confirm an invalidation come only with its engine's
//! next step, so with `direct` the blocks a pool is already dropping count as the room they
//! will make.
//!
//! With `spill_whole_prompts`, a tight pool gives up whole prompts, not single blocks. A
//! prompt is all the blocks of one session that the pool holds, and the coldest goes first, by
//! the latest use of any of its blocks. A prompt that a waiting or running request needs, or
//! that a booking covered within `min_idle_ms`, stays, and so does one with blocks on their
//! way into or out of the pool. If one peer pool holds the prompt from its first block at
//! least as far as this pool does, the move names that pool: nothing is copied and the copy
//! here, which is no longer than the other, is dropped. Otherwise the prompt goes whole to a
//! pool that stays at or below `low_watermark` with it: the one that holds the prompt's first
//! block, or else the one with the most free room. If no pool can take it, or
//! `max_actions_per_booking` and `max_inflight_blocks` do not cover all of it, it is left
//! alone and KVCR evicts from the pool as it does by itself. So no pool is left with a tail
//! whose head went elsewhere. A block that arrives in a pool joins the prompt of the block
//! before it.
//!
//! With either of the two, a block named in a move to a pool that holds it already is not
//! counted as still to arrive there: a dropped duplicate takes up no room in the other pool.
//!
//! With several prefill workers the plugin cannot know which one a waiting request will run
//! on: the queue order is credited with the least any of them could reuse, and waiting
//! prefixes are prefetched into the prefill pool with the most free room.
//!
//! Four switches change what `prefetch` sends and how long the prefill pool keeps it. Each is
//! off unless asked for, and with all four off the plugin decides as it did before them.
//!
//! - `prefetch_over_gpu`: a prefill worker counts as having a block only when the block is in
//!   its pool. A prefix it holds on its GPU or in its host tier is sent to its pool all the
//!   same: the requests ahead of this one in its engine push those copies out before the
//!   request runs, and by then the decode pool may have dropped the prefix too.
//! - `prefetch_booked`: a prefix is also sent for a request that is already booked on a prefill
//!   worker, into that worker's pool, until its decode booking. A request spends longer inside
//!   the prefill engine than in the router's queue. Booked requests are served before waiting
//!   ones, in the order they were booked, which is the order the engine runs them in. A
//!   request whose decode booking has not come ten minutes after its prefill booking, such as
//!   one its client gave up, is sent for and kept no more.
//! - `prefetch_queue_order`: waiting prefixes are served in the order the router's queue books
//!   them when it is shortest-first (`wspt`), not in the order the requests arrived: fewest
//!   tokens to compute on a prefill worker first, as the queue counts them.
//! - `release_promoted`: a prefix stops being kept for a request booked on a prefill worker
//!   once that worker's events show that its engine has the prefix on its GPU for this
//!   request, not only at the decode booking. The pool copy can then make room for the next
//!   prefix. The sign is a GPU store, reported after the booking, of the block that follows the
//!   known prefix in the request's own prompt, or of the prefix's last block when the prompt
//!   ends with it. Only a request with this prefix and this next block stores it, and it does
//!   so after its lookup. A block the worker already had on its GPU before the prefix arrived
//!   in its pool is no sign, nor is a block staged in its host tier, which may drop it again
//!   before the GPU has it. One store releases one request: of two with the same prompt, the
//!   one booked first.
//!
//! The first two of these keep the prefill pool full, so with either of them a slot that
//! looks free is filled in the next round. A move shows first as the source pool dropping the
//! block and only later as the block arriving, each in its own worker's events. In between
//! the block is in no pool the plugin knows of. With either switch such a block counts as in
//! the pool it went to, so its slot is not given to another block and no second pool is told
//! to move it there.
//!
//! Three more parameters use what an agent harness says about a session. Each is off unless
//! asked for, and with all three off the plugin decides as it did before them. The harness speaks
//! through the request header `x-dynamo-session-final`, which reaches the plugin with the
//! session ID at every booking. A request without a session, or without that header, is
//! treated as before.
//!
//! - `announce_ttl_ms` (next turn coming): a request that carries `false` says that a later
//!   request will start with this request's prompt. At its decode booking, the last the
//!   plugin hears of the turn, the whole prompt is kept for this many milliseconds as if a
//!   request were already waiting for it. `prefetch` sends for it after every request that is
//!   here already, oldest announcement first, and always as a copy (`kv.prefetch`), also
//!   where a request's prefix is moved: the plugin cannot know whether the next turn will
//!   run on the prefill worker or on its decode worker, and the turn that announced the
//!   prompt may still have to read it. The prefill pool makes room for it only from blocks
//!   nobody needs, and drops its blocks only for a request that is here or for the headroom,
//!   newest announcement first and the tail of a prompt before its head. The next decode
//!   booking of the session whose prompt starts with it releases it, and announces the
//!   longer prompt if it says `false` again. So does one that says `false` and shares only
//!   its first blocks, a turn whose history was rewritten: the new prompt takes its place.
//!   A prefill booking of a request that continues it restarts its time and puts it last
//!   in line. An earlier turn of the session that is booked late changes nothing.
//! - `session_end` (session ended): a request that carries `true` says that nothing will
//!   reuse its session's KV. At its decode booking, what was announced for the session stops
//!   being kept and the request's own prompt is known as ended too. Every pool, a decode
//!   worker's included, is told to drop the blocks of ended prompts with `kv.invalidate`,
//!   except a block that a waiting, booked or announced request needs, and except a block
//!   that bookings of two sessions have covered, such as a system prompt. A session that
//!   sends again is alive again.
//! - `announce_one_copy`: a block of an announced prompt that a prefill pool holds is dropped
//!   from the decode pools, so that their slots go to announced prompts that found no room
//!   in the prefill pool and not to second copies. Not the blocks of the announcement that
//!   the prefill pool would give up next.
//! - `drop_grace_ms`: neither of the last two drops a block that a booking covered within
//!   this many milliseconds. A request booked on a decode worker with no prefill hop reads
//!   its prefix from the pools after the booking.
//!
//! These drops take at most half of the actions a worker gets in one round and at most half
//! of `max_inflight_blocks`, so they cannot keep a waiting request's prefix from being sent
//! for. `spill` leaves alone what a harness spoke of: an announced prompt is sent for by
//! `prefetch`, and an ended one is dropped where it is.
//!
//! The plugin cannot pin a block: a full pool evicts by arrival time, whatever was announced.
//! It can only choose what leaves before that. It does not see a turn end either: the decode
//! booking stands in for it, so what is announced is the request's prompt in full blocks and
//! not what the turn adds to it. And it trusts the session ID and the word of every request:
//! it is for clients that trust each other.
//!
//! Three parameters more use one further thing a harness can say and one further KVCR action,
//! `kv.no_retain`. Each is off unless asked for, and with all three off the plugin decides as
//! it did before them.
//!
//! - `next_turn_header` (how large the next turn is): the name of a request header in which
//!   the harness says how many new input tokens the session's next request will bring. The
//!   router prefills a turn on its decode worker when less than `local_prefill_tokens` of
//!   its prompt is new there, and on a prefill worker otherwise, so with this number an
//!   announced prompt has an aim. One whose next turn takes the prefill hop is kept and
//!   sent for as before. One whose next turn stays on the decode worker is read from that
//!   worker's GPU and from no pool: it is remembered, but it is not sent to a prefill pool
//!   and not kept there, and `announce_one_copy` leaves its decode copy alone. A request
//!   without the header, or with a value that is no whole number, is treated as without this
//!   parameter. If the harness is wrong and the turn takes the hop after all, the request is
//!   here like any other and its prefix is sent for then.
//! - `announce_moves`: an announced prompt whose next turn takes the prefill hop is sent
//!   with `kv.move`, not `kv.prefetch`. The copy was for a next turn that might run on the
//!   decode worker, and the harness has said that this one does not. The decode pool then
//!   holds no second copy to drop. A block that a booking covered within `drop_grace_ms` is
//!   not moved yet: the turn that announced it may still be reading it.
//! - `no_retain`: with `session_end`, the decode worker at whose booking a session ended
//!   is told not to store that session's prompts in its pool (`kv.no_retain`): the last
//!   turn's deposit, which `session_end` would have the pool drop a moment later, is then
//!   never made. Never a block that a waiting or booked request needs, that an announced
//!   prompt keeps, or that bookings of two sessions have covered. A mark rides on the
//!   decode booking itself where the worker acts on a booking's hint, so that it is there
//!   before the turn is stored, and otherwise in an envelope of the next round. KVCR keeps
//!   a mark until it is told otherwise and reports nothing, so the plugin keeps the books:
//!   at each round and each decode booking it compares what should be marked on a worker
//!   with what it has marked there, and clears a mark (`"no_retain": false`) as soon as
//!   the session sends again, the block is asked for or shared, or the ended prompt is
//!   forgotten. A clearing that rode on a booking is said again in the next round, in
//!   case the request never reached the worker. A mark removes nothing that is stored and
//!   does not keep a transfer from filling the block: dropping is `kv.invalidate`, which
//!   `session_end` sends.
//!
//! A prompt whose next turn stays on the decode worker is not marked. vLLM offers a block
//! to its KVCR tier only when it writes the block into its own host tier, so a block whose
//! deposit was refused comes back to the pool only after the host tier has dropped it and
//! a later turn has stored it again. A mark that is meant to be lifted for the turn after
//! next would leave the pool without the prompt when that turn follows quickly.
//!
//! One parameter more uses one further thing a harness can say. It is off unless asked for,
//! and with it off the plugin decides as it did before it.
//!
//! - `reuse_limit_header` (how much of this prompt a later request starts with): the name
//!   of a request header in which the harness says how many leading tokens of the
//!   request's prompt a later request will start with, 0 for none. The blocks beyond that
//!   limit, the tail, are asked for by nobody once the request's own turn is over, in a
//!   session that goes on: a one-off call, the last request of a sub-agent, a turn after
//!   which the history is rewritten. At the decode booking of a request that does not say
//!   its session is over, a request that says `false` has its prompt announced only as
//!   far as the limit, and the tail is remembered as an ended prompt of that request
//!   alone: every pool is told to drop it (`kv.invalidate`) once `drop_grace_ms` is over,
//!   and with `no_retain` the decode worker is told on the booking not to store what is
//!   known of it. The session's announcements are left alone, which is what `true` cannot
//!   say. Never a block that a waiting or booked request needs, that a live announcement
//!   names, whatever its aim, or that bookings of two sessions have covered. A request
//!   that says `true` is handled by `session_end` and its limit is not read; a request
//!   without the header, or with a value that is no whole number, is treated as without this
//!   parameter. A limit that is too high keeps blocks as before. One that is too low costs a
//!   prefill and never a wrong answer: a request whose prompt runs past an earlier
//!   request's limit takes that tail back at its first booking, and the limit of that
//!   session is not read again.
//!
//! Two parameters more are for workers whose events reach the plugin late. Each is off unless
//! asked for, and with both off the plugin decides as it did before them.
//!
//! - `landing_timeout_ms`: how long a moved block counts as in the pool it went to, once its
//!   source pool has reported the drop and until that pool reports the block. Unset, it is
//!   five seconds. A prefill pool whose store events come later than this is sent more
//!   blocks than it has slots for, and KVCR makes the room by evicting prefixes that are
//!   needed. A longer time has a price: a block that its source had lost before it was asked
//!   never arrives, and holds its slot until the time is over. So it is for workers whose
//!   decode pools report what they evict promptly. It is never longer than
//!   `transfer_timeout_ms`.
//! - `room_counts_drops`: what is sent into a prefill pool is sized by its free slots and
//!   the slots that the plugin's own `kv.invalidate` actions for that pool, not yet
//!   confirmed, are freeing. Without it a prefix is sent only when the pool's events show
//!   the slots free: with `direct` one engine step of the prefill worker later, and as much
//!   later again as its events are late. The room is counted before it is cut off at
//!   nothing, so the slots already promised to blocks on their way in are taken off the
//!   slots being freed, both when a send is sized and when the pool's next drops are. It
//!   needs `landing_timeout_ms` of at least `transfer_timeout_ms`: it fills a slot as soon
//!   as the slot is being freed, so a slot that a late store event leaves looking free is
//!   filled at once, and with the shorter time it does worse than the plugin without it.
//!
//! `forget_local_turns` is for a router whose conditional disaggregation can prefill a turn of
//! `local_prefill_tokens` or more on its decode worker, as its policy `isl_or_wait` does when
//! the prefill worker is busy. The plugin notes such a request as waiting for its prefill hop
//! and cannot see that it will not take it. With the switch, a decode booking that no prefill
//! booking came before ends the wait, and the request's prefix is no longer kept or sent for.
//! It is off unless asked for, and without it the plugin decides as it did before: the prefix
//! is kept until `waiting_ttl_ms` is over.
//!
//! Three parameters more ask a prefill worker's own host tier, and no KVCR pool, to hold what
//! a harness announced. Each is off unless asked for, and with `host_lease` off the plugin
//! decides as it did before them and sends nothing new.
//!
//! - `host_lease`: a request that carries `x-dynamo-session-final: false` and is booked on a
//!   prefill worker also carries `cpu.retain`, which is an action of vLLM's host tier and
//!   not of KVCR. When the request ends, the tier puts the blocks that the request loaded
//!   from it and stored in it under a lease named after the session, and from then on it
//!   evicts a leased block only when the others do not give the room. The lease names no
//!   block, and a head of the prompt that the worker's GPU cache served, with the rest
//!   loaded from the tier, is not among the blocks it takes. Every such request of the
//!   session asks again under the same name, which keeps what the lease holds, adds what
//!   the request saw and starts its time anew.
//!
//!   The lease is given up with `cpu.release` at the decode booking of a request that says
//!   `true`, and at the decode booking of a request of the session that starts with the
//!   leased prompt and says nothing: the turn that was announced has come and announces no
//!   other. The host tier takes these actions from a request only, so the release rides on
//!   the next request booked on that prefill worker, whatever its session, and at most
//!   eight ride on one booking. It never rides on a request of the session itself: the tier
//!   applies a release when the request enters its engine, which can be long before the
//!   request's lookup, and the prompt would be the first to go while its own turn waits. A
//!   request of the session that is booked on that prefill worker before the release was
//!   sent takes it back, and so does one that says `false` anywhere.
//!
//!   A turn that the router prefills on its decode worker asks for nothing and renews
//!   nothing: only a request that runs on the prefill worker can. If it says `true`, or
//!   starts with the leased prompt and says nothing, the lease is released as after a hop.
//!   If it says `false` the lease stays as it is, for the turn after it.
//! - `host_lease_ttl_ms`: for how long the tier keeps a lease after the request that last
//!   asked for it has ended. Unset, it is five minutes; the tier takes at most an hour. It
//!   covers a session that is never heard of again and a release whose carrier never
//!   reached the engine. It has to be longer than the real gap between a session's turns.
//! - `host_lease_ttl_auto`: the time of a lease follows the gaps that the plugin sees. A
//!   lease that ends before its turn protects nothing, one that outlives its use holds
//!   room that other sessions need, and the gap between a session's turns grows with the
//!   outputs and with the sessions that share the workers, so no one time fits every load.
//!   A gap is the time between two consecutive prefill bookings of one session on the same
//!   worker that each carry `cpu.retain`, on the plugin's own clock and whatever became of
//!   the lease in between. One of more than an hour is not counted: no lease covers it,
//!   and the session counts as new. A `cpu.retain` then asks for the 90th percentile of
//!   the last 64 gaps seen on its worker, multiplied by 1.25. The percentile is by
//!   nearest rank: of n gaps in ascending order, the one at place 0.9 n, rounded up. It
//!   never asks for less than `host_lease_ttl_ms`, or its five minutes, and that is what
//!   it asks for while the worker has shown fewer than 8 gaps; it never asks for more
//!   than the tier's hour. So the switch only lengthens the configured time. The time is
//!   worked out at every such booking, with the booking's own gap among the 64, and a
//!   renewal carries the newest: the tier extends a lease that is live and never shortens
//!   it. Each prefill worker has its own gaps, since a lease lives in one worker's tier
//!   and only a request booked there renews it.
//!
//! The plugin keeps the leases it has asked for, by session and prefill worker, with the
//! prompt of the request that asked. They are read from the bookings alone, not from the
//! workers' events: a lease is asked for before any block of the turn is reported. A lease
//! is forgotten when its release is sent or its time is over. The time is counted from the
//! decode booking of the request that asked, which stands in for the request's end, and it
//! is the time that the lease's last `cpu.retain` carried. With `host_lease_ttl_auto` the
//! plugin also keeps, for each prefill worker, the last 64 gaps and when each session last
//! asked there: until a request says that the session is over, and for as many sessions
//! as it remembers leases. With `host_lease_room` `"worth"` it keeps, for each prefill
//! worker, each session's open lease request, for as many sessions as it remembers leases,
//! and the last 64 that ended; and the requests that the router has asked a cache credit
//! for and has not booked yet, which is how it hears that a request has arrived. With
//! `"book"` it keeps the gaps of `host_lease_ttl_auto`, with that switch or without it.
//!
//! It needs a prefill worker that writes what it computes into its own host tier
//! (`PREFILL_SELF_OFFLOAD=1`) and a vLLM whose host tier takes `cpu.retain` and
//! `cpu.release`. It needs no pool, and no other parameter. KVCR sees the same hint, refuses
//! the two actions it does not know and still runs a `kv.fetch` beside them.
//!
//! Two parameters more are for a prefill worker whose host tier is smaller than the prompts
//! it is asked to hold. Both are off unless asked for, and without `host_lease_room` the
//! plugin decides as it did before them.
//!
//! - `host_lease_room`: `"worth"` or `"book"`. A lease makes no room. A tier that is asked
//!   to hold more blocks than it has evicts leased blocks as well, and a prompt that it
//!   was asked to hold is then computed again by its next turn. With the parameter the
//!   plugin counts, for each prefill worker, the distinct blocks of the prompts that it
//!   has asked leases for there, and a request that says `false` carries `cpu.retain` only
//!   if its prompt fits the tier beside them. Two prompts have a block in common only as
//!   far as they are the same from their first block on. A request whose prompt does not
//!   fit is booked like one that announced nothing: it carries no `cpu.retain`, and no
//!   lease is remembered for it, at its prefill booking or at its decode booking. The
//!   word names the rule by which leases give way to one another.
//!
//!   With `"worth"` a lease is worth the blocks it is expected to save: the blocks of its
//!   prompt multiplied by the chance that its session comes back while it lasts. The
//!   chance is read from how the lease requests on that worker ended: of the last 64 that
//!   were open for longer than this lease's session has been away, the share that ended
//!   in a request of their session booked there before this lease's time is over. A
//!   prompt that does not fit is worth its blocks multiplied by that chance for a lease
//!   that is asked for now. The leases of least worth are released on the same booking,
//!   `cpu.release` before the request's `cpu.retain`, until the prompt fits; a lease
//!   older than every lease request that has ended goes before all others. If the next
//!   lease to go is not worth less than the prompt, if no lease is left that can go, or
//!   if the booking has no place for one more release, none is released and the request
//!   carries no `cpu.retain`. So it is until the worker has shown 8 ended lease requests.
//!   Three kinds of lease are never released for room: one that a request in its hop
//!   has asked for, one whose session has any request in its hop on that worker, and one
//!   whose prompt a request that has arrived at the router starts with. A lease whose
//!   release is due is not counted beside a prompt. Nor is the lease of a session whose
//!   own request has just gone without `cpu.retain`: it holds an earlier prompt of that
//!   session, and its release becomes due, with the reason `room`, at that request's
//!   decode booking, unless another request of the session has asked for the lease
//!   meanwhile. The session's next booking on the worker takes it back like any release.
//!
//!   With `"book"` nothing is weighed. A prompt is counted beside the prompt of every
//!   lease that is remembered on the worker: the other sessions', also those whose
//!   release is due and has not been sent, and the session's own, which holds what an
//!   earlier request of the session left in the tier. If that does not fit, the leases
//!   of sessions that are away are released on the same booking, `cpu.release` before
//!   the request's `cpu.retain`, the one whose session was booked longest ago first,
//!   until the prompt fits. A session is away when no request of it has been booked for
//!   longer than the 90th percentile of the last 64 gaps between a session's lease
//!   requests on that worker, multiplied by 1.25. They are the gaps that
//!   `host_lease_ttl_auto` reads, and with this rule the plugin keeps them also without
//!   that switch. A lease that a request in its hop has asked for, and one whose session
//!   has a request in its hop on that worker, are not released. If the prompt still does
//!   not fit, the request carries no `cpu.retain`, the leases that went stay released,
//!   and its session's own lease is left as it is. No session counts as away until the
//!   worker has shown 8 gaps. And while a lease's time is shorter than that percentile
//!   the rule stands aside: every request asks as it does without the rule.
//! - `host_blocks`: the blocks that a prefill worker's host tier holds, which the worker
//!   logs when it starts. One figure for all prefill workers, or a worker's own in its
//!   entry of `workers`, which then counts for that worker. Unset or 0, the size is
//!   learned: the most blocks that the worker's events have shown in the tier, once the
//!   tier has dropped a block, and only if the worker's event stream was followed from its
//!   first batch. Until then, and after a batch was missed, the size is unknown, and every
//!   request asks as it does without the rule.
//!
//! The plugin follows every worker's vLLM KV-event stream, because the router's index keeps
//! no engine hashes and drops KVCR-owned blocks. Events are also its only evidence that a move
//! or a prefetch finished.
//!
//! Every booking logs one `plan` line: what the booked worker holds of the prompt in each
//! tier, the peer and what it holds, what the fetch names and adds, or why there is no fetch.
//! The `inventory` line every 30 s ends with the direct sends taken and refused and with how
//! long moves, prefetches and invalidations took from being named to being confirmed. With
//! `landing_timeout_ms` it goes on with what became of the moved blocks after that. With
//! `host_lease` a `lease` line says each lease that is asked for, a `lease-release` line each
//! release that is sent, and a `leases` line every 30 s what became of them all.
//! With `host_lease_ttl_auto` that line ends with each prefill worker's lease time and the
//! number of gaps it rests on. With `host_lease_room` a `lease-withheld` line says each
//! request that announced a next turn and carries no `cpu.retain`, and the `leases` line
//! goes on with the rule's name, what the rule did, and each prefill worker's tier size.
//! A `lease-release` line for a lease that gave way to a prompt has the reason `room`,
//! the lease's worth, the prompt's and how long ago the lease's session asked, or the
//! reason `away`, how long ago its session was booked and from when a session is away.
//!
//! Scope of this proof of concept: one model per frontend, DP rank 0, plain-text prompts.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, RwLock, Weak};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use dynamo_kv_router::plugins::experimental::hint_policy::{
    HintContext, HintHost, HintPolicy, HintPolicyConstructor, HintPolicyError,
    HintPolicyProviderError, KvHintAction,
};
use dynamo_kv_router::plugins::experimental::kv_events::{
    KvCacheSpecKind, Locality, RawKvEvent, compute_block_hash_for_seq, decode_event_batch,
};
use dynamo_kv_router::plugins::experimental::peer_cache::{
    PeerCacheCredit, PeerCacheQuery, set_peer_cached_tokens,
};
use dynamo_kv_router::plugins::request_classifier::*;
use parking_lot::Mutex;
use serde::Deserialize;

/// Type name of the hint policy, listed under both roles' `hints`.
pub const TYPE: &str = "kvcr-peer-fetch";

/// How long an observer waits for an event before checking that the plugin is still installed.
const POLL_MS: i64 = 250;
/// Forget the ancestry of blocks no worker holds once this many are tracked.
const FORGET_ABOVE_BLOCKS: usize = 1 << 20;
/// Requests remembered between their prefill booking and their decode booking, and requests
/// remembered while they wait for their prefill booking.
const MAX_OPEN_REQUESTS: usize = 8192;
/// The least time between two rounds of direct sends.
const ROUND_GAP: Duration = Duration::from_millis(20);
/// Envelopes that may wait in the socket to one worker's control endpoint. A worker that does
/// not take them is sent no more.
const SEND_HWM: i32 = 8;
/// Blocks one envelope may name: what KVCR dispatches from its control socket in one poll.
/// That keeps an envelope far below the 16 MiB above which KVCR drops it.
const MAX_ENVELOPE_BLOCKS: usize = 1 << 13;
/// How long a moved block that its source pool has dropped may take to show in the pool it
/// went to, unless `landing_timeout_ms` says another time. The two events come from two
/// workers' streams, so the second can lag the first.
/// A block the source had lost before it was asked never shows, and is forgotten after this.
const LANDING_TIMEOUT: Duration = Duration::from_secs(5);
/// With `prefetch_booked`: how long a request may take from its prefill booking to its decode
/// booking and still be sent for and kept. Far longer than a hop is expected to take.
const HOP_TIMEOUT: Duration = Duration::from_secs(600);
/// Prompts remembered because a harness said that they will be continued or that their
/// session has ended. Beyond it an ended prompt is forgotten first, then the oldest.
const MAX_ANNOUNCED: usize = 1024;
/// With `session_end`: how long an ended prompt is remembered, so that blocks of it that reach
/// a pool later, such as the decode worker's deposit of the last turn, are dropped as well.
const ENDED_LINGER: Duration = Duration::from_secs(120);
/// With `no_retain`: the blocks one worker may be told not to store at a time. KVCR keeps
/// one set of hashes per worker and never forgets one by itself.
const MAX_MARKED: usize = 1 << 16;
/// With `no_retain`: how long a mark that rides on a request may take to reach the worker's
/// KVCR. A request's hint is applied when the worker's engine takes the request up, a frame
/// on the control socket by KVCR's own thread, and the two are not ordered. A clearing that
/// follows such a mark sooner than this is said once more when the time is over, by frame:
/// if it overtook the mark, the mark would stay, and nothing would show it.
const MARK_SETTLE: Duration = Duration::from_secs(1);
/// With `next_turn_header`: the request headers of the two families a hint policy is handed
/// that the frontend itself reads a request's agent session from
/// (`lib/frontend/protocols/src/agents.rs`).
const SESSION_HEADERS: [&str; 4] = [
    "x-claude-code-session-id",
    "x-claude-code-agent-id",
    "x-claude-code-parent-agent-id",
    "x-codex-parent-thread-id",
];
/// With `reuse_limit_header`: the sessions remembered whose limit is read no more, because
/// a request ran past a limit their harness had said. Beyond it the oldest is believed again.
const MAX_DISTRUSTED: usize = 1024;
/// With `host_lease`: how long a prefill worker's host tier keeps a lease after the request
/// that last asked for it has ended, unless `host_lease_ttl_ms` says another time.
const LEASE_TTL: Duration = Duration::from_secs(300);
/// With `host_lease`: the longest time vLLM's host tier keeps a lease, in milliseconds. It
/// cuts a longer one down to this, and the plugin's books would then be wrong.
const MAX_LEASE_TTL_MS: u64 = 3_600_000;
/// With `host_lease`: the characters vLLM's host tier takes in a lease's name. It skips an
/// action with a longer one.
const MAX_LEASE_ID: usize = 256;
/// With `host_lease`: the leases remembered. Beyond it the one nearest its end is forgotten
/// unreleased, and the host tier ends it when its time is over.
const MAX_LEASES: usize = 4096;
/// With `host_lease`: the releases one booking carries.
const MAX_RELEASES_PER_BOOKING: usize = 8;
/// With `host_lease_ttl_auto`: the gaps between a session's lease requests that a prefill
/// worker's lease time is taken from: the last so many seen on that worker.
const LEASE_GAPS: usize = 64;
/// With `host_lease_ttl_auto`: the gaps a prefill worker has to have shown before its lease
/// time follows them. Until then its leases get the configured time.
const MIN_LEASE_GAPS: usize = 8;
/// With `host_lease_room`: what the running number of a prompt's first block is made from in
/// the place of a block before it.
const PROMPT_HEAD: u64 = 0;
/// With `host_lease_room` `"worth"`: the ended lease requests that a prefill worker's chances
/// are taken from: the last so many seen on that worker, as many as it keeps gaps.
const LEASE_REQUESTS: usize = LEASE_GAPS;
/// With `host_lease_room` `"worth"`: the ended lease requests a prefill worker has to have
/// shown before a lease there gives way to another. Until then a prompt that does not fit
/// is the one that goes without.
const MIN_LEASE_REQUESTS: usize = MIN_LEASE_GAPS;
/// The actions the router takes in one hint. It refuses all the actions of a booking that
/// offers more, so a lease action is added only where it fits.
const MAX_HINT_ACTIONS: usize = 32;
/// Who the bookings that covered a block were for: nobody yet, a request without an agent
/// session, or a session, as a number above these two.
const NOBODY: u64 = 0;
const ANONYMOUS: u64 = 1;

/// Where a worker holds a block.
const GPU: u8 = 1;
/// vLLM's own host tier.
const HOST: u8 = 2;
/// A KVCR-owned pool.
const POOL: u8 = 4;
/// KVCR can serve a fetch from either kind of host memory, not from the GPU.
const COPYABLE: u8 = HOST | POOL;

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Role {
    Prefill,
    Decode,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct WorkerConfig {
    name: String,
    role: Role,
    /// KVCR control endpoint, exactly as the worker advertises it to the router.
    control: String,
    /// vLLM KV-event publisher endpoint and topic.
    events: String,
    topic: String,
    /// Slots in the worker's KVCR-owned pool (`secondary_g2_slots`); 0 for none.
    #[serde(default)]
    pool_blocks: usize,
    /// With `host_lease_room`, for a prefill worker: the blocks its own host tier holds, as
    /// the worker logs them when it starts. It takes the place of the `host_blocks` that is
    /// given for all prefill workers; 0 is that one.
    #[serde(default)]
    host_blocks: usize,
}

/// With `host_lease_room`: the rule by which leases give way when the prompts they were
/// asked for do not fit a prefill worker's host tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RoomRule {
    Worth,
    Book,
}

impl RoomRule {
    fn name(self) -> &'static str {
        match self {
            RoomRule::Worth => "worth",
            RoomRule::Book => "book",
        }
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Config {
    /// Tokens per KV block.
    block_size: usize,
    workers: Vec<WorkerConfig>,
    /// Blocks a fetch must add to what the booked worker holds before it is worth attaching:
    /// about what the worker computes in the time a fetch takes to arrive.
    #[serde(default = "default_min_fetch_blocks")]
    min_fetch_blocks: usize,
    /// Prompt blocks matched per request.
    #[serde(default = "default_max_prefix_blocks")]
    max_prefix_blocks: usize,
    /// The router's threshold for prefilling a turn on its decode worker. With it the plugin
    /// knows which arriving requests will take the prefill hop.
    #[serde(default)]
    local_prefill_tokens: Option<usize>,
    /// Move a pool's coldest blocks to a peer when it is tight.
    #[serde(default)]
    spill: bool,
    /// Pool occupancy at which moving starts, and the occupancy it moves down to.
    #[serde(default = "default_high_watermark")]
    high_watermark: f64,
    #[serde(default = "default_low_watermark")]
    low_watermark: f64,
    /// A block is movable once no booking has covered it for this long.
    #[serde(default = "default_min_idle_ms")]
    min_idle_ms: u64,
    /// Copy the prefix of a request waiting for its prefill hop into the prefill worker's pool.
    #[serde(default)]
    prefetch: bool,
    /// Send those prefixes with `kv.move` instead of `kv.prefetch`. The decode worker needs
    /// its pool copy again only after the request has run, and the handoff then brings it a
    /// new one, so giving it up meanwhile leaves that pool to other sessions.
    #[serde(default)]
    prefetch_moves: bool,
    #[serde(default = "default_max_blocks_per_action")]
    max_blocks_per_action: usize,
    /// Move and prefetch actions one booking may carry, or with `direct` one worker is sent in
    /// one round.
    #[serde(default = "default_max_actions_per_booking")]
    max_actions_per_booking: usize,
    /// Blocks named in moves and prefetches that events have not yet confirmed.
    #[serde(default = "default_max_inflight_blocks")]
    max_inflight_blocks: usize,
    /// After this long an unconfirmed move or prefetch is forgotten.
    #[serde(default = "default_transfer_timeout_ms")]
    transfer_timeout_ms: u64,
    /// How long a request is expected to wait for its prefill hop at most.
    #[serde(default = "default_waiting_ttl_ms")]
    waiting_ttl_ms: u64,
    /// The decode workers act on a hint carried by a request a prefill worker hands off
    /// (`DYN_VLLM_DECODE_HANDOFF_KV_HINTS=1`), so such a booking can carry moves and
    /// prefetches. It never carries a fetch, and with `direct` it carries nothing.
    #[serde(default)]
    hop_carriers: bool,
    /// Free slots to keep in the prefill worker's pool for what it is about to store itself,
    /// by dropping blocks no waiting or running request needs, oldest first. For a prefill
    /// worker that keeps what it computes (`PREFILL_SELF_OFFLOAD=1`): KVCR alone would evict by
    /// arrival time, whoever is waiting for the block. About the new tokens the router lets
    /// into the prefill engine at once, in blocks.
    #[serde(default)]
    pool_headroom_blocks: usize,
    /// Also name a peer's copy of a prefix the booked worker holds in full. The engine asks for
    /// nothing while it still has the blocks. If it has dropped some by the time the request
    /// runs, which happens to a request that waits inside a busy engine, it fetches them
    /// instead of computing them.
    #[serde(default)]
    insure: bool,
    /// Push moves, prefetches and invalidations to the workers' control endpoints instead of
    /// attaching them to bookings. The workers' KVCR must take them there and run them with no
    /// request: one that does not drops them unseen, and they only expire.
    #[serde(default)]
    direct: bool,
    /// With `direct`: how often moves, prefetches and invalidations are planned for every
    /// worker. A request that starts waiting for its prefill hop brings the next round
    /// forward.
    #[serde(default = "default_direct_tick_ms")]
    direct_tick_ms: u64,
    /// With `spill`: move whole prompts, never single blocks, and drop a prompt here only for
    /// a peer pool that holds it from its first block at least as far.
    #[serde(default)]
    spill_whole_prompts: bool,
    /// With `prefetch`: a prefill worker counts as having a block only when the block is in
    /// its pool. What it holds on its GPU or in its host tier is sent to its pool as well:
    /// the requests ahead in its engine push those copies out before the request runs.
    #[serde(default)]
    prefetch_over_gpu: bool,
    /// With `prefetch`: also send the prefix of a request that is already booked on a prefill
    /// worker, into that worker's pool, until its decode booking. Without it nothing is sent
    /// for a request once it is booked, and it spends longer in the engine than in the queue.
    /// A request whose decode booking is ten minutes overdue is sent for and kept no more.
    #[serde(default)]
    prefetch_booked: bool,
    /// With `prefetch`: serve waiting prefixes fewest tokens to compute first, which is the
    /// order a shortest-first router queue (`wspt`) books them in, not oldest first. Only for
    /// a router whose prefill queue is ordered that way: the plugin cannot see the policy.
    #[serde(default)]
    prefetch_queue_order: bool,
    /// With `prefetch`: stop keeping a booked request's prefix in the pools once the prefill
    /// worker's events show its engine has taken the prefix up, not only at the decode
    /// booking, so the prefill pool can drop it for the next prefix.
    #[serde(default)]
    release_promoted: bool,
    /// With `prefetch` or `pool_headroom_blocks`: at the decode booking of a request whose
    /// harness says that its session continues (`x-dynamo-session-final: false`), keep the
    /// request's prompt for this many milliseconds as if a request were waiting for it. It is
    /// sent for after the waiting prefixes and is dropped from the prefill pool only when a
    /// request that is here, or the headroom, needs the room. 0 is off.
    #[serde(default)]
    announce_ttl_ms: u64,
    /// At a booking of a request whose harness says that its session has ended
    /// (`x-dynamo-session-final: true`), stop keeping what was announced for that session and
    /// drop its blocks from every pool, except those a waiting, booked or announced request
    /// needs.
    #[serde(default)]
    session_end: bool,
    /// With `announce_ttl_ms`: drop a block of an announced prompt from the decode pools once
    /// a prefill pool holds it. A decode pool then keeps only the announced prompts that
    /// found no room in the prefill pool, and the one the prefill pool would give up next.
    #[serde(default)]
    announce_one_copy: bool,
    /// With `session_end` and `announce_one_copy`: a block is not dropped because of what a
    /// harness said while a booking covered it within this many milliseconds. A request
    /// booked on a decode worker with no prefill hop reads its prefix from the pools after
    /// the booking, and the grace is the time it is given to do so.
    #[serde(default = "default_drop_grace_ms")]
    drop_grace_ms: u64,
    /// With `announce_ttl_ms`: the name of a request header whose value is the number of new
    /// input tokens the harness expects of the session's next request. An announced prompt
    /// whose next turn brings fewer than `local_prefill_tokens` will be prefilled on its
    /// decode worker: it is not sent to a prefill pool and not kept there. The header has to
    /// be one the frontend captures for hint policies, so its name starts with
    /// `x-claude-code-` or `x-codex-`. Empty is off.
    #[serde(default)]
    next_turn_header: String,
    /// With `next_turn_header` and `prefetch`: send an announced prompt whose next turn takes
    /// the prefill hop with `kv.move` instead of `kv.prefetch`.
    #[serde(default)]
    announce_moves: bool,
    /// With `session_end` and `direct`: tell the decode worker at whose booking a session
    /// ended not to store that session's prompts in its pool (`kv.no_retain`), and tell it
    /// otherwise when the session sends again, a block is asked for or shared, or the
    /// ended prompt is forgotten.
    #[serde(default)]
    no_retain: bool,
    /// With `session_end`: the name of a request header whose value is the number of leading
    /// tokens of the request's prompt that a later request will start with. At the decode
    /// booking of a request that does not say its session is over, the blocks beyond that
    /// limit are dropped from every pool like an ended prompt of that request alone, and
    /// with `announce_ttl_ms` only the blocks below it are announced. The header has to be
    /// one the frontend captures for hint policies, so its name starts with
    /// `x-claude-code-` or `x-codex-`. Empty is off.
    #[serde(default)]
    reuse_limit_header: String,
    /// With `prefetch_over_gpu` or `prefetch_booked`: for how many milliseconds a moved
    /// block counts as in the pool it went to, after its source pool has dropped it and
    /// until that pool reports it. Unset is five seconds, and it is never longer than
    /// `transfer_timeout_ms`. For a prefill worker whose store events can come later than
    /// five seconds: its pool is otherwise sent more blocks than it has slots for. A block
    /// that its source had lost before it was asked holds its slot for this long.
    #[serde(default)]
    landing_timeout_ms: Option<u64>,
    /// With `prefetch` and `direct`: size what is sent into a prefill pool by its free slots
    /// and the slots that its own invalidations in flight are freeing, less the blocks
    /// already on their way in, so that a prefix does not wait for the events that confirm
    /// the drops. Needs `landing_timeout_ms` of at least `transfer_timeout_ms`.
    #[serde(default)]
    room_counts_drops: bool,
    /// With `local_prefill_tokens`: stop waiting for a request that the plugin expected on
    /// the prefill hop when the router books it on its decode worker with no prefill booking
    /// before. For a router whose conditional disaggregation can prefill a turn of
    /// `local_prefill_tokens` or more on its decode worker, as its policy `isl_or_wait` does:
    /// the plugin cannot see the policy. Without it such a request's prefix is kept, and with
    /// `prefetch` sent for, until `waiting_ttl_ms` is over.
    #[serde(default)]
    forget_local_turns: bool,
    /// A request whose harness says that its session continues
    /// (`x-dynamo-session-final: false`) and that is booked on a prefill worker carries
    /// `cpu.retain`: the worker's own host tier then holds the blocks that the request
    /// loaded from it and stored in it under a lease named after the session, and evicts
    /// them only when nothing else gives the room. A head of the prompt that the worker's
    /// GPU cache served, with the rest loaded from the tier, is not among them. The lease
    /// is released (`cpu.release`, on the next request booked on that worker) once a
    /// request says that the session is over, or once a request of the session that starts
    /// with the leased prompt has been booked on its decode worker and announces no other
    /// turn. For a prefill worker that keeps what it computes in its host tier, and a vLLM
    /// whose host tier takes the two actions.
    #[serde(default)]
    host_lease: bool,
    /// With `host_lease`: for how many milliseconds the host tier keeps a lease after the
    /// request that last asked for it has ended. Unset is five minutes, and the tier takes
    /// no more than an hour. It covers a session that is never heard of again, so it has to
    /// be longer than the gap between a session's turns and not much longer.
    #[serde(default)]
    host_lease_ttl_ms: Option<u64>,
    /// With `host_lease`: take a lease's time from the gaps between a session's lease
    /// requests that the plugin sees on the lease's prefill worker: the 90th percentile of
    /// the last 64 of them multiplied by 1.25, never less than `host_lease_ttl_ms` or its
    /// five minutes, and never more than the tier's hour. While a worker has shown fewer
    /// than 8 gaps its leases get that configured time. For a load whose gap between a
    /// session's turns is not known beforehand or does not stay the same: it grows with
    /// the outputs and with the sessions that share the workers.
    #[serde(default)]
    host_lease_ttl_auto: bool,
    /// With `host_lease`: `"worth"` or `"book"`. The plugin counts the distinct blocks of the
    /// prompts that it has asked each prefill worker's host tier to hold, and a request
    /// that announces a next turn carries `cpu.retain` only if its prompt fits the tier
    /// beside them. A tier that is asked to hold more than it has evicts leased blocks as
    /// well, and a prompt that it was asked to hold is computed again by its next turn.
    /// The word names the rule by which leases give way to one another. With `"worth"`
    /// the leases that are least likely to be used before they end, by their blocks, are
    /// released on the booking for a prompt that is worth more, and a prompt that is
    /// worth no more goes without. With `"book"` the leases of sessions that have been
    /// away for longer than sessions stay away between two turns are released on the
    /// booking, and a prompt that still does not fit goes without. Unset is off: every
    /// such request carries `cpu.retain`.
    #[serde(default)]
    host_lease_room: Option<String>,
    /// With `host_lease_room`: the blocks that the host tier of every prefill worker holds,
    /// unless the worker's own entry says its figure. 0, with none there either, is to learn
    /// it: the most blocks that the worker's events have shown in its host tier, once the
    /// tier has evicted a block and only on an event stream that was followed from its
    /// first batch. Until then the size is unknown, and the rule does nothing on that
    /// worker. A figure that is too large only makes the rule act later; one that is too
    /// small keeps prompts out of a tier that has the room.
    #[serde(default)]
    host_blocks: usize,
}

fn default_drop_grace_ms() -> u64 {
    5_000
}

fn default_direct_tick_ms() -> u64 {
    200
}

fn default_min_fetch_blocks() -> usize {
    1
}

fn default_max_prefix_blocks() -> usize {
    4096
}

fn default_high_watermark() -> f64 {
    0.85
}

fn default_low_watermark() -> f64 {
    0.7
}

fn default_min_idle_ms() -> u64 {
    10_000
}

fn default_max_blocks_per_action() -> usize {
    64
}

fn default_max_actions_per_booking() -> usize {
    4
}

fn default_max_inflight_blocks() -> usize {
    256
}

fn default_transfer_timeout_ms() -> u64 {
    30_000
}

fn default_waiting_ttl_ms() -> u64 {
    300_000
}

impl Config {
    fn validate(&self) -> Result<(), String> {
        if self.block_size == 0 {
            return Err("block_size must be positive".into());
        }
        if self.max_prefix_blocks == 0
            || self.max_blocks_per_action == 0
            || self.max_actions_per_booking == 0
        {
            return Err(
                "max_prefix_blocks, max_blocks_per_action and max_actions_per_booking must be \
                 positive"
                    .into(),
            );
        }
        for role in [Role::Prefill, Role::Decode] {
            if !self.workers.iter().any(|worker| worker.role == role) {
                return Err(format!("workers needs at least one {role:?} worker"));
            }
        }
        for (index, worker) in self.workers.iter().enumerate() {
            if worker.name.is_empty()
                || worker.control.is_empty()
                || worker.events.is_empty()
                || worker.topic.is_empty()
            {
                return Err(format!(
                    "worker {index} needs name, control, events and topic"
                ));
            }
            if self.workers[..index]
                .iter()
                .any(|other| other.control == worker.control || other.name == worker.name)
            {
                return Err(format!(
                    "worker {} repeats a name or a control endpoint",
                    worker.name
                ));
            }
        }
        let pools = self
            .workers
            .iter()
            .filter(|worker| worker.pool_blocks > 0)
            .count();
        if self.spill {
            if !(0.0 < self.low_watermark
                && self.low_watermark < self.high_watermark
                && self.high_watermark <= 1.0)
            {
                return Err("watermarks must satisfy 0 < low < high <= 1".into());
            }
            if pools < 2 {
                return Err("spill needs a pool (pool_blocks) on at least two workers".into());
            }
        }
        if self.prefetch {
            if self.local_prefill_tokens.is_none() {
                return Err("prefetch needs local_prefill_tokens".into());
            }
            let pool_on = |role: Role| {
                self.workers
                    .iter()
                    .any(|worker| worker.role == role && worker.pool_blocks > 0)
            };
            if !pool_on(Role::Prefill) || !pool_on(Role::Decode) {
                return Err(
                    "prefetch needs a pool on the prefill worker and on a decode worker".into(),
                );
            }
        }
        if self.spill_whole_prompts && !self.spill {
            return Err("spill_whole_prompts needs spill".into());
        }
        // Each of these changes what prefetch sends or keeps, and does nothing without it.
        for (name, on) in [
            ("prefetch_over_gpu", self.prefetch_over_gpu),
            ("prefetch_booked", self.prefetch_booked),
            ("prefetch_queue_order", self.prefetch_queue_order),
            ("release_promoted", self.release_promoted),
        ] {
            if on && !self.prefetch {
                return Err(format!("{name} needs prefetch"));
            }
        }
        // An announced prompt is read by `prefetch` and by the room the prefill pool makes,
        // and an ended one by a pool. Without them the parameter would do nothing.
        if self.announce_ttl_ms > 0 && !self.prefetch && self.pool_headroom_blocks == 0 {
            return Err("announce_ttl_ms needs prefetch or pool_headroom_blocks".into());
        }
        if self.session_end && pools == 0 {
            return Err("session_end needs a pool (pool_blocks) on a worker".into());
        }
        if self.announce_one_copy {
            if self.announce_ttl_ms == 0 {
                return Err("announce_one_copy needs announce_ttl_ms".into());
            }
            let pool_on = |role: Role| {
                self.workers
                    .iter()
                    .any(|worker| worker.role == role && worker.pool_blocks > 0)
            };
            if !pool_on(Role::Prefill) || !pool_on(Role::Decode) {
                return Err(
                    "announce_one_copy needs a pool on the prefill worker and on a decode worker"
                        .into(),
                );
            }
        }
        // Their drops take at most half of the actions of a round, so that what a waiting
        // request needs is still sent for in it.
        if (self.session_end || self.announce_one_copy) && self.max_actions_per_booking < 2 {
            return Err(
                "session_end and announce_one_copy need max_actions_per_booking of at least 2"
                    .into(),
            );
        }
        // The next turn's size says something of an announced prompt only, and only beside
        // the router's threshold. A header the frontend does not capture never arrives, and
        // the parameter would be ignored in silence.
        if !self.next_turn_header.is_empty() {
            if self.announce_ttl_ms == 0 {
                return Err("next_turn_header needs announce_ttl_ms".into());
            }
            if self.local_prefill_tokens.is_none() {
                return Err("next_turn_header needs local_prefill_tokens".into());
            }
            let name = self.next_turn_header.as_str();
            let captured = ["x-claude-code-", "x-codex-"]
                .iter()
                .any(|family| name.len() > family.len() && name.starts_with(family));
            let spelt = name
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-');
            if !captured || !spelt {
                return Err(
                    "next_turn_header must be a header the frontend captures: lower case, \
                     x-claude-code-... or x-codex-..."
                        .into(),
                );
            }
            // The headers of those families that the frontend reads the agent session from:
            // their value is a session's name, never a number of tokens.
            if SESSION_HEADERS.contains(&name) {
                return Err(
                    "next_turn_header must not be a header the frontend reads the session from"
                        .into(),
                );
            }
        }
        // Without the harness's word that the next turn takes the prefill hop, a move takes
        // the prompt away from a turn that may run on the decode worker.
        if self.announce_moves {
            if self.next_turn_header.is_empty() {
                return Err("announce_moves needs next_turn_header".into());
            }
            if !self.prefetch {
                return Err("announce_moves needs prefetch".into());
            }
        }
        if self.no_retain {
            // Only an ended session's prompt is one that nobody will ask a pool for.
            if !self.session_end {
                return Err("no_retain needs session_end".into());
            }
            // The marks go to the decode worker a session's end was heard at.
            if !self
                .workers
                .iter()
                .any(|worker| worker.role == Role::Decode && worker.pool_blocks > 0)
            {
                return Err("no_retain needs a pool (pool_blocks) on a decode worker".into());
            }
            // A mark is cleared when no request of its session is there to carry it.
            if !self.direct {
                return Err("no_retain needs direct".into());
            }
        }
        // A tail is dropped by the code that drops an ended prompt. A header the frontend
        // does not capture never arrives, and the parameter would be ignored in silence.
        if !self.reuse_limit_header.is_empty() {
            if !self.session_end {
                return Err("reuse_limit_header needs session_end".into());
            }
            let name = self.reuse_limit_header.as_str();
            let captured = ["x-claude-code-", "x-codex-"]
                .iter()
                .any(|family| name.len() > family.len() && name.starts_with(family));
            let spelt = name
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-');
            if !captured || !spelt {
                return Err(
                    "reuse_limit_header must be a header the frontend captures: lower case, \
                     x-claude-code-... or x-codex-..."
                        .into(),
                );
            }
            if SESSION_HEADERS.contains(&name) {
                return Err(
                    "reuse_limit_header must not be a header the frontend reads the session from"
                        .into(),
                );
            }
            // One header cannot say both the next turn's size and this prompt's limit.
            if name == self.next_turn_header {
                return Err("reuse_limit_header must not be next_turn_header's name".into());
            }
        }
        // A moved block counts as landing only with these two switches, so without them the
        // time would be ignored in silence. No time at all gives every moved block's slot
        // away a second time.
        if let Some(landing) = self.landing_timeout_ms {
            if landing == 0 {
                return Err("landing_timeout_ms must be positive".into());
            }
            if !self.prefetch_over_gpu && !self.prefetch_booked {
                return Err("landing_timeout_ms needs prefetch_over_gpu or prefetch_booked".into());
            }
        }
        if self.room_counts_drops {
            if !self.prefetch {
                return Err("room_counts_drops needs prefetch".into());
            }
            // Only with `direct` does an invalidation run with no request, and only then are
            // the blocks a pool is dropping counted.
            if !self.direct {
                return Err("room_counts_drops needs direct".into());
            }
            // It fills a slot as soon as the slot is being freed. With a landing time below
            // the transfer timeout, a moved block whose store event is only late gives its
            // slot away, the pool is sent more than it holds, and KVCR evicts what is needed:
            // worse than without the switch.
            if self
                .landing_timeout_ms
                .is_none_or(|landing| landing < self.transfer_timeout_ms)
            {
                return Err(format!(
                    "room_counts_drops needs landing_timeout_ms of at least transfer_timeout_ms \
                     ({})",
                    self.transfer_timeout_ms
                ));
            }
        }
        // Only a plugin that knows the router's threshold notes a request as waiting for its
        // prefill hop, so without the threshold the switch would do nothing.
        if self.forget_local_turns && self.local_prefill_tokens.is_none() {
            return Err("forget_local_turns needs local_prefill_tokens".into());
        }
        // The time is read only where a lease is asked for, so without the switch it would
        // be ignored in silence. No time at all is no lease, and the host tier cuts a time
        // above its own limit down, which the plugin's books would not know.
        if let Some(ttl) = self.host_lease_ttl_ms {
            if !self.host_lease {
                return Err("host_lease_ttl_ms needs host_lease".into());
            }
            if ttl == 0 {
                return Err("host_lease_ttl_ms must be positive".into());
            }
            if ttl > MAX_LEASE_TTL_MS {
                return Err(format!(
                    "host_lease_ttl_ms must be at most {MAX_LEASE_TTL_MS}: the host tier keeps no \
                     lease longer"
                ));
            }
        }
        // The gaps are read only where a lease is asked for, so without that switch this
        // one would be ignored in silence.
        if self.host_lease_ttl_auto && !self.host_lease {
            return Err("host_lease_ttl_auto needs host_lease".into());
        }
        // The rule decides whether a lease is asked for, so without that switch it would be
        // ignored in silence. So would a word that names no rule.
        if let Some(rule) = &self.host_lease_room {
            if !self.host_lease {
                return Err("host_lease_room needs host_lease".into());
            }
            if self.room_rule().is_none() {
                return Err(format!(
                    "host_lease_room must be \"worth\" or \"book\", not {rule:?}"
                ));
            }
        }
        // Only the rule reads a host tier's size, and only a prefill worker's host tier is
        // asked for leases.
        let sized: Vec<&WorkerConfig> = self
            .workers
            .iter()
            .filter(|worker| worker.host_blocks > 0)
            .collect();
        if self.host_lease_room.is_none() && (self.host_blocks > 0 || !sized.is_empty()) {
            return Err("host_blocks needs host_lease_room".into());
        }
        if let Some(worker) = sized.iter().find(|worker| worker.role != Role::Prefill) {
            return Err(format!(
                "host_blocks of worker {} would not be read: only a prefill worker's host tier \
                 holds leases",
                worker.name
            ));
        }
        // The router drops all the actions of a booking that offers more than a hint takes.
        // A prefill booking's fetch and its `cpu.retain` are two of them, beside the moves
        // and prefetches it carries without `direct`. Releases ride only where there is
        // room left.
        if self.host_lease && !self.direct && self.max_actions_per_booking > MAX_HINT_ACTIONS - 2 {
            return Err(format!(
                "host_lease needs max_actions_per_booking of at most {} without direct",
                MAX_HINT_ACTIONS - 2
            ));
        }
        if self.direct {
            if self.direct_tick_ms == 0 {
                return Err("direct_tick_ms must be positive".into());
            }
            // One round for one worker is one envelope.
            if self
                .max_actions_per_booking
                .saturating_mul(self.max_blocks_per_action)
                > MAX_ENVELOPE_BLOCKS
            {
                return Err(format!(
                    "direct needs max_actions_per_booking x max_blocks_per_action of at most \
                     {MAX_ENVELOPE_BLOCKS}"
                ));
            }
        }
        Ok(())
    }

    /// How long a moved block that its source pool has dropped counts as in the pool it
    /// went to: `landing_timeout_ms`, or five seconds, and never longer than a transfer is
    /// waited for.
    fn landing(&self) -> Duration {
        let landing = self
            .landing_timeout_ms
            .map_or(LANDING_TIMEOUT, Duration::from_millis);
        landing.min(Duration::from_millis(self.transfer_timeout_ms))
    }

    /// With `host_lease`: how long a host tier keeps a lease after the request that last
    /// asked for it has ended: `host_lease_ttl_ms`, or five minutes. With
    /// `host_lease_ttl_auto` it is the least time, and the time while few gaps are known.
    fn lease_ttl(&self) -> Duration {
        self.host_lease_ttl_ms
            .map_or(LEASE_TTL, Duration::from_millis)
    }

    /// The rule that `host_lease_room` names, and `None` without the parameter. `validate`
    /// refuses a word that names none.
    fn room_rule(&self) -> Option<RoomRule> {
        match self.host_lease_room.as_deref()? {
            "worth" => Some(RoomRule::Worth),
            "book" => Some(RoomRule::Book),
            _ => None,
        }
    }
}

#[derive(Default)]
struct Counters {
    bookings: u64,
    /// Decode bookings that followed a prefill hop, which carry nothing.
    decode_hops: u64,
    fetch_hints: u64,
    /// Blocks the fetches were expected to add.
    fetch_blocks: u64,
    /// Fetches attached only in case the booked worker drops what it holds.
    insure_hints: u64,
    credits: u64,
    credit_blocks: u64,
    move_hints: u64,
    moved_blocks: u64,
    /// Moved blocks the destination pool already held: the move only drops a duplicate.
    moved_duplicates: u64,
    prefetch_hints: u64,
    prefetch_blocks: u64,
    invalidate_hints: u64,
    invalidated_blocks: u64,
    /// Moves and prefetches that events confirmed, and ones forgotten unconfirmed.
    confirmed_blocks: u64,
    expired_blocks: u64,
    /// Requests seen that were expected to take the prefill hop.
    expected_hops: u64,
    stream_resets: u64,
    /// Event streams joined after their first batch: that worker's inventory starts incomplete.
    late_joins: u64,
    /// With `direct`: envelopes a worker's socket took, envelopes one refused, and the blocks
    /// of refused envelopes that were taken back.
    direct_frames: u64,
    refused_sends: u64,
    undone_blocks: u64,
    /// With `release_promoted`: requests whose prefix stopped being kept before their decode
    /// booking. It is on the `released` line, not on the inventory line.
    released_hops: u64,
    /// How long blocks took from being named in an action to the event that confirmed it.
    move_wait: Wait,
    prefetch_wait: Wait,
    invalidate_wait: Wait,
    /// How long moved blocks took from their source pool's drop to the store event of the
    /// pool they went to, and the moved blocks forgotten because that event did not come
    /// within the landing time. They are on the inventory line only with
    /// `landing_timeout_ms`.
    landing_wait: Wait,
    landing_expired: u64,
}

impl Counters {
    /// An event confirmed a block named in a `kind` action `waited` ago.
    fn confirm(&mut self, kind: Kind, waited: Duration) {
        self.confirmed_blocks += 1;
        let wait = match kind {
            Kind::Move => &mut self.move_wait,
            Kind::Prefetch => &mut self.prefetch_wait,
            Kind::Invalidate => &mut self.invalidate_wait,
        };
        wait.add(waited);
    }
}

/// Confirmed blocks of one kind of action, and how long they waited for the confirming event.
#[derive(Default)]
struct Wait {
    blocks: u64,
    total_ms: u64,
    max_ms: u64,
}

impl Wait {
    fn mean_ms(&self) -> u64 {
        self.total_ms / self.blocks.max(1)
    }

    /// One more block, whose event came `waited` after what it is timed from.
    fn add(&mut self, waited: Duration) {
        let waited = waited.as_millis() as u64;
        self.blocks += 1;
        self.total_ms += waited;
        self.max_ms = self.max_ms.max(waited);
    }
}

#[derive(Default)]
struct Worker {
    /// Where this worker holds each block, by the engine's hash.
    held: HashMap<u64, u8>,
    /// Blocks in its KVCR pool.
    pool: usize,
    /// Blocks in its own host tier, the most there have been, and whether the tier has
    /// dropped one. A full tier drops a block for every block it takes, so from the first
    /// drop on the most it has shown is its size. With `host_lease_room` that is the size
    /// of a prefill worker's tier when no `host_blocks` says it.
    host: usize,
    host_max: usize,
    host_evicted: bool,
    /// Its event stream has been followed from its first batch, so that `host` leaves no
    /// block out. Not after a batch was missed, until the stream numbers from 0 again.
    whole: bool,
    /// Next event sequence number; `None` until the first batch arrives.
    cursor: Option<u64>,
    /// The router's ID for this worker, learned from its first booking.
    router_id: Option<u64>,
    /// With `direct`: its socket takes no envelope. The sender has not seen it connected yet,
    /// or it had no connection or too many envelopes waiting when the sender last looked, or
    /// it refused the last envelope. Nothing is moved or prefetched to such a worker.
    refusing: bool,
    /// With `no_retain`: the blocks this worker has been told not to store in its pool and
    /// has not been told otherwise since. KVCR keeps such a mark until it is cleared and
    /// says nothing of it, so this is the only record.
    marked: HashSet<u64>,
    /// With `no_retain`: the blocks this worker is told once more, by direct frame, that it
    /// may store again, each not before its time. They are the clearings a booking carried,
    /// said again in the next round: if the request never reached the worker's KVCR, the
    /// mark would stay there for good, and nothing would show it. And the clearings of a
    /// mark that rode on a booking less than `MARK_SETTLE` before, said again when that time
    /// is over: the clearing may have overtaken the mark. And what was marked when the
    /// worker's inventory was reset.
    said_again: HashMap<u64, Instant>,
    /// With `no_retain`: the marks a booking on this worker carried within `MARK_SETTLE`,
    /// with the time of the booking.
    rode: HashMap<u64, Instant>,
    /// Blocks its pool dropped that no move or invalidation in flight had named: what KVCR
    /// evicted by itself, and what an action dropped after it had been forgotten. It is on
    /// the inventory line only with `landing_timeout_ms`, for the prefill workers.
    unasked: u64,
    /// With `host_lease_ttl_auto`, on a prefill worker: what its bookings show of the time
    /// between a session's lease requests, from which the time of its leases is taken.
    /// With `host_lease_room` `"book"` it is kept as well, with or without that switch:
    /// the rule reads from it how long a session stays away between two turns.
    gaps: Gaps,
    /// With `host_lease_room` `"worth"`, on a prefill worker: what its bookings show of how
    /// lease requests end, from which the worth of a lease is taken.
    requests: Requests,
}

/// With `host_lease_room` `"worth"`: what the bookings on one prefill worker show of how the
/// lease requests there end: in a request of the session that is booked there while the
/// lease lasts, which is what a lease is for, or in nothing. Each worker has its own, as it
/// has its own gaps.
#[derive(Default)]
struct Requests {
    /// The open lease request of each session: when a request of it that announced a next
    /// turn was last booked here, and until when the lease that it asked for lasts. It is
    /// kept whether or not that booking carried `cpu.retain`, and when the lease is
    /// released to make room: the session's return says the same of a lease in both
    /// cases. In the order in which they were asked, and at most `MAX_LEASES`: beyond it
    /// the one nearest its end is forgotten.
    open: Vec<Open>,
    /// The last `LEASE_REQUESTS` lease requests that ended, oldest first: for how long each
    /// was open, and whether it ended in a use.
    ended: VecDeque<(Duration, bool)>,
}

/// With `host_lease_room` `"worth"`: a session's open lease request on a prefill worker.
struct Open {
    session: String,
    asked: Instant,
    until: Instant,
}

impl Requests {
    /// When `session` last asked here, if its lease request is open.
    fn asked(&self, session: &str) -> Option<Instant> {
        let open = self.open.iter().find(|open| open.session == session);
        open.map(|open| open.asked)
    }

    /// The open lease request of `session` ends at `end`: in a request of the session that
    /// is booked here (`used`), or in nothing.
    fn close(&mut self, session: &str, end: Instant, used: bool) {
        let Some(index) = self.open.iter().position(|open| open.session == session) else {
            return;
        };
        let open = self.open.remove(index);
        if self.ended.len() >= LEASE_REQUESTS {
            self.ended.pop_front();
        }
        let lasted = end.saturating_duration_since(open.asked);
        self.ended.push_back((lasted, used));
    }

    /// A request of `session` that announces a next turn is booked here at `now`, and the
    /// lease that it asks for, or would have asked for, lasts until `until`.
    fn asks(&mut self, session: &str, now: Instant, until: Instant) {
        self.open.retain(|open| open.session != session);
        while self.open.len() >= MAX_LEASES {
            let nearest = (0..self.open.len()).min_by_key(|&index| self.open[index].until);
            self.open.remove(nearest.unwrap_or(0));
        }
        self.open.push(Open {
            session: session.to_owned(),
            asked: now,
            until,
        });
    }

    /// The chance that a lease whose session last asked `age` ago is used within `more`
    /// from now: of the lease requests that were open for longer than `age`, the share
    /// that ended in a use no later than `age + more` after they were asked. `None` when
    /// none was open for longer than `age`: the lease is older than anything seen here.
    fn chance(&self, age: Duration, more: Duration) -> Option<f64> {
        let longer = self.ended.iter().filter(|(lasted, _)| *lasted > age);
        let (mut all, mut used) = (0u32, 0u32);
        for (lasted, in_use) in longer {
            all += 1;
            used += u32::from(*in_use && *lasted <= age + more);
        }
        (all > 0).then(|| f64::from(used) / f64::from(all))
    }
}

/// With `host_lease_ttl_auto`: what the bookings on one prefill worker show of the time
/// between two lease requests of a session there. A lease lives in one worker's host tier
/// and is renewed only by a request booked on that worker, so each worker has its own.
#[derive(Default)]
struct Gaps {
    /// When each session was last booked here with a `cpu.retain`, until a request says
    /// that the session is over. At most `MAX_LEASES` sessions: beyond it the one that
    /// asked longest ago is forgotten, and counts as new when it asks again.
    asked: HashMap<String, Instant>,
    /// The last `LEASE_GAPS` times between two such bookings of one session, oldest first,
    /// whatever became of the lease in between.
    seen: VecDeque<Duration>,
}

impl Gaps {
    /// A request of `session` is booked here at `now` and carries `cpu.retain`. The time
    /// since the session's last such booking is one gap more, unless it is longer than
    /// the host tier keeps any lease: no lease covers such a gap, and the session counts
    /// as new.
    fn asks(&mut self, session: &str, now: Instant) {
        let Some(last) = self.asked.get_mut(session) else {
            while self.asked.len() >= MAX_LEASES {
                let oldest = self.asked.iter().min_by_key(|&(_, &at)| at);
                let Some(oldest) = oldest.map(|(other, _)| other.clone()) else {
                    break;
                };
                self.asked.remove(&oldest);
            }
            self.asked.insert(session.to_owned(), now);
            return;
        };
        let gap = now.saturating_duration_since(*last);
        *last = now;
        if gap > Duration::from_millis(MAX_LEASE_TTL_MS) {
            return;
        }
        if self.seen.len() >= LEASE_GAPS {
            self.seen.pop_front();
        }
        self.seen.push_back(gap);
    }

    /// The 90th percentile of the gaps, by nearest rank: of `n` gaps in ascending order the
    /// one at place `0.9 n`, rounded up. `None` while fewer than `MIN_LEASE_GAPS` gaps are
    /// known.
    fn p90(&self) -> Option<Duration> {
        if self.seen.len() < MIN_LEASE_GAPS {
            return None;
        }
        let mut gaps: Vec<Duration> = self.seen.iter().copied().collect();
        gaps.sort_unstable();
        Some(gaps[(9 * gaps.len()).div_ceil(10) - 1])
    }

    /// How long a lease that is asked for here now is to last: the 90th percentile of the
    /// gaps (`p90`) multiplied by 1.25. Never less than `least`, the configured time,
    /// which it is while fewer than `MIN_LEASE_GAPS` gaps are known, and never more than
    /// the host tier takes.
    fn ttl(&self, least: Duration) -> Duration {
        let Some(gap) = self.p90() else {
            return least;
        };
        let most = Duration::from_millis(MAX_LEASE_TTL_MS);
        (gap + gap / 4).min(most).max(least)
    }
}

/// When a booked request's prompt last covered a block, and where the block sits in it.
#[derive(Clone, Copy)]
struct Meta {
    last_use: Instant,
    depth: u32,
    /// The first block of that prompt, which stands for the session.
    root: u64,
    /// Who the last booking that covered it was for: `NOBODY` when the block arrived in a
    /// pool and no booking has covered it, `ANONYMOUS` for a request without an agent
    /// session, else the session as a number.
    owner: u64,
    /// Bookings of two sessions have covered it, or one of a session and one of a request
    /// without a session. Such a block, a system prompt for one, is not dropped when one of
    /// them ends. It stays so for as long as the block is tracked.
    shared: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Move,
    Prefetch,
    /// Drop the blocks from the booked worker's own pool. It has no destination.
    Invalidate,
}

/// A block named in a move or a prefetch that events have not confirmed.
struct Transfer {
    at: Instant,
    from: usize,
    to: usize,
    kind: Kind,
}

/// A request expected to take the prefill hop, from its arrival until its prefill booking.
struct Waiting {
    request_id: String,
    chain: Vec<u64>,
    at: Instant,
    /// The tokens a shortest-first router queue orders the request by: its prompt less what
    /// the queue counts as cached on a prefill worker, and at least one. The queue counts the
    /// larger of the credit the plugin gave it and the router's own best figure over its
    /// prefill workers. The plugin does not see that figure and takes in its place the most
    /// any prefill worker holds of the prompt itself, which with one prefill worker is never
    /// more than the credit.
    cost: usize,
}

/// A request booked on a prefill worker, from that booking until its decode booking.
struct Hop {
    /// The prefix it needs there.
    chain: Vec<u64>,
    /// The prefill worker it is booked on.
    worker: Option<usize>,
    /// The block after `chain` in its prompt, as `children` keys it once a worker has stored
    /// it: the block before it and its token-block hash. `None` when the prompt has no full
    /// block after `chain`.
    next: Option<(Option<u64>, u64)>,
    /// `max_prefix_blocks` cut `chain` short of what was known of the prompt. The block
    /// after it was then known before the booking and may have been on the worker's GPU, so
    /// its store is no sign that the engine has taken this request's prefix up.
    cut: bool,
    /// When the request was booked.
    at: Instant,
    /// With `release_promoted`: when its worker first reported the last block of `chain` on
    /// its GPU after the booking, for this request or for another that shares the prefix.
    /// Only the `released` line reads it, to show how long the engine had the prefix before
    /// it gave the sign.
    loaded: Option<Instant>,
    /// Nothing is kept or sent for this request any more: with `release_promoted` its engine
    /// has taken the prefix up, or with `prefetch_booked` its decode booking is overdue. It
    /// stays here for its decode booking, which is still a handoff.
    taken: bool,
    /// With `host_lease_room`: the request announced a next turn and its booking carried no
    /// `cpu.retain`, because its prompt did not fit the worker's host tier. Its decode
    /// booking then has no lease to count the time of.
    withheld: bool,
    /// With `host_lease_room`: the request's agent session. A lease of that session on the
    /// hop's worker is not released to make room while the request is in its hop: the
    /// host tier applies a release when its carrier enters the engine, which can be before
    /// this request has read its prompt there.
    session: Option<String>,
}

impl Hop {
    /// For the `released` line: the milliseconds at `now` since the booking, and since the
    /// worker first reported the prefix's last block on its GPU after the booking. There is
    /// no second time when its GPU has held that block since before the booking.
    fn waited(&self, now: Instant) -> (u64, Option<u64>) {
        let since = |at: Instant| now.saturating_duration_since(at).as_millis() as u64;
        (since(self.at), self.loaded.map(since))
    }
}

/// A prompt a harness said something about. One it said will be continued is kept like a
/// waiting request's prefix, with no request behind it yet. One whose session has ended is
/// dropped from the pools.
struct Announced {
    session: String,
    /// The token-block hashes of the request that announced it, as far as `max_prefix_blocks`
    /// reaches: what a later prompt is compared with, and what `chain` grows from.
    prompt: Vec<u64>,
    /// The engine's hashes of those blocks, as far as their ancestry is known.
    chain: Vec<u64>,
    /// When it was announced, or when its session ended. A prefill booking of a request that
    /// continues it sets it anew.
    at: Instant,
    /// For a prompt whose session has ended: from when it is kept no more. Until then its
    /// blocks are kept, for a final request booked with no prefill hop, which still has to
    /// read them: `drop_grace_ms` after its booking.
    ended: Option<Instant>,
    /// A request that continues it is booked on a prefill worker, and its decode booking
    /// has not come. That session's next turn is further away than any other's, so this
    /// prompt is sent for last and is the first to give way to a request that is here.
    hopping: bool,
    /// With `next_turn_header`: where the harness expects the session's next turn to be
    /// prefilled. `Aim::Unknown` without the parameter or the header, and for an ended
    /// prompt.
    aim: Aim,
    /// The decode worker whose booking announced or ended this prompt, when it is known.
    /// With `no_retain` that worker is told not to store the blocks of an ended prompt.
    heard_on: Option<usize>,
    /// With `reuse_limit_header`, for a tail: the first block of `prompt` that no later
    /// request starts with, by the request's harness. The blocks before it are not this
    /// entry's to drop. 0 for every other entry, which speaks of its whole prompt.
    dead_from: usize,
    /// With `reuse_limit_header`: the request whose harness said the limit, for a tail. A
    /// tail is the prompt of that request alone: it is dropped like an ended prompt from
    /// block `dead_from` on, while its session goes on. `None` for every other entry.
    tail_of: Option<String>,
    /// With `reuse_limit_header`: this announcement is the head of a longer prompt, cut at
    /// the limit its request's harness gave. A request of the session that starts with the
    /// head need not be the turn the head is kept for (`State::listen_to`). `false` for
    /// every other entry.
    cut: bool,
}

/// With `reuse_limit_header`: a tail that was taken back, for its `overrun` line: its
/// session, the request whose harness said the limit, the limit and the tail in blocks, and
/// whether the booking ran past this limit itself or the tail went with its session's.
#[derive(Debug, PartialEq, Eq)]
struct Overrun {
    session: String,
    request_id: String,
    limit_blocks: usize,
    tail_blocks: usize,
    proven: bool,
}

/// With `next_turn_header`: where the next turn of an announced prompt will be prefilled, by
/// the new input tokens its harness expects and the router's `local_prefill_tokens`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Aim {
    /// The harness did not say. The prompt is treated as without `next_turn_header`.
    #[default]
    Unknown,
    /// On a prefill worker: the prompt is kept and sent to a prefill pool.
    Hop,
    /// On its decode worker, which has the prompt on its GPU: no pool is read for it.
    Local,
}

impl Aim {
    fn name(self) -> &'static str {
        match self {
            Aim::Unknown => "unknown",
            Aim::Hop => "hop",
            Aim::Local => "local",
        }
    }
}

impl Announced {
    /// The harness said this prompt will be continued, and it is still waited for.
    fn live(&self) -> bool {
        self.ended.is_none()
    }

    /// Its blocks may not be dropped at `now`: it is waited for, or its final request may
    /// still be reading it.
    fn kept(&self, now: Instant) -> bool {
        self.ended.is_none_or(|from| now < from)
    }

    /// With `next_turn_header`: the harness said that the next turn stays on the decode
    /// worker. Such a prompt is remembered, so that the turn that continues it releases
    /// it, but no pool is asked to hold it.
    fn local(&self) -> bool {
        self.ended.is_none() && self.aim == Aim::Local
    }

    /// With `reuse_limit_header`: the blocks of one request's prompt beyond what its harness
    /// said a later request starts with.
    fn tail(&self) -> bool {
        self.tail_of.is_some()
    }

    /// The blocks this entry speaks of, as far as they are known: the whole prompt, or for
    /// a tail the blocks from its limit on.
    fn spoken(&self) -> &[u64] {
        &self.chain[self.dead_from.min(self.chain.len())..]
    }
}

/// What a request's harness says, as the router hands it to a hint policy at a booking: the
/// agent session, the request's `x-dynamo-session-final`, and with `next_turn_header` the new
/// input tokens it expects of the session's next request.
#[derive(Clone, Copy, Debug)]
struct Words<'a> {
    session: &'a str,
    last: Option<bool>,
    next_tokens: Option<u64>,
}

/// With `no_retain`: what one worker is told about storing blocks in its pool: the blocks it
/// may store again, and the blocks it is not to store from now on.
#[derive(Debug, Default, PartialEq, Eq)]
struct Marks {
    clear: Vec<u64>,
    set: Vec<u64>,
}

impl Marks {
    fn is_empty(&self) -> bool {
        self.clear.is_empty() && self.set.is_empty()
    }
}

/// Where a request is being booked, for what its harness says: on a prefill worker, on a
/// decode worker after its prefill hop, or on a decode worker with no hop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Booked {
    Prefill,
    Handoff,
    Decode,
}

/// What became of the harness's words, for the `sessions` line.
#[derive(Default)]
struct Heard {
    /// Prompts kept because their request said its session continues.
    announced: u64,
    /// Announced prompts released by the decode booking of a request that continued them.
    replaced: u64,
    /// Announced prompts released by the decode booking of a request of their session that
    /// said `false` and shared only their first blocks: its prompt was announced in their
    /// place.
    rewritten: u64,
    /// Announced prompts that no request continued within `announce_ttl_ms`.
    expired: u64,
    /// Prompts forgotten because more than `MAX_ANNOUNCED` were remembered.
    forgotten: u64,
    /// Blocks of announced prompts that a decode pool was told to send to a prefill pool,
    /// with no request there for them yet.
    sent_blocks: u64,
    /// Blocks of announced prompts that the prefill pool was told to drop for a request that
    /// was there or for the headroom, and how many of them no decode pool held then: those
    /// are in no pool afterwards.
    displaced_blocks: u64,
    displaced_last_copies: u64,
    /// Final requests heard at their decode booking, and sessions heard of again after it.
    ended_sessions: u64,
    revived: u64,
    /// Blocks of ended prompts that pools were told to drop.
    ended_blocks: u64,
    /// With `announce_one_copy`: second copies that decode pools were told to drop.
    copy_blocks: u64,
    /// With `next_turn_header`: announced prompts whose next turn the harness said takes the
    /// prefill hop, ones whose next turn it said stays on the decode worker, and ones it
    /// said nothing of.
    aimed_hop: u64,
    aimed_local: u64,
    unaimed: u64,
    /// With `announce_moves`: blocks of announced prompts sent with `kv.move`.
    moved_blocks: u64,
    /// With `no_retain`: blocks workers were told not to store and blocks they were told
    /// they may store again; how many of the first rode on a booking; how many of the
    /// second were said again in a round after a booking had carried them; the envelopes
    /// of marks a worker's socket took and the ones it refused.
    marked_blocks: u64,
    cleared_blocks: u64,
    marked_on_bookings: u64,
    repeated_clears: u64,
    mark_frames: u64,
    refused_mark_frames: u64,
    /// With `reuse_limit_header`: requests whose limit at their decode booking was below
    /// their prompt (a request that is booked again is counted once), and the blocks
    /// beyond those limits; the blocks of tails that pools were told to drop
    /// (they are among `ended_blocks` too); tails taken back because a booking ran past
    /// their limit; and decode bookings whose limit was not read, because the header did
    /// not come once with a whole number, or because the session is believed no more.
    limited: u64,
    tail_blocks: u64,
    tail_dropped_blocks: u64,
    limit_overruns: u64,
    limits_unread: u64,
    limits_distrusted: u64,
}

/// What a booking's harness words did, for its log lines: the blocks of the prompt that was
/// announced and how many of them are known; the same for a prompt that was not announced
/// because a longer prompt of its session is remembered already; and the prompts that ended
/// with the session and their known blocks.
#[derive(Debug, Default, PartialEq, Eq)]
struct Said {
    announced: Option<(usize, usize)>,
    covered: Option<(usize, usize)>,
    ended: Option<(usize, usize)>,
    /// With `next_turn_header`: the aim of the prompt that was announced.
    aim: Aim,
    /// With `reuse_limit_header`: the limit in blocks when it is below the prompt, the
    /// blocks beyond it, and how many of those are known. `None` when the request had a
    /// tail already: a request that is booked again has one `limited` line.
    limited: Option<(usize, usize, usize)>,
}

/// With `host_lease`: a lease that a prefill worker's host tier was asked for, from the
/// booking that asked until its release is sent or its time is over.
struct Lease {
    session: String,
    /// The prefill worker whose host tier holds it.
    worker: usize,
    /// The token-block hashes of the request that asked for it, as far as
    /// `max_prefix_blocks` reaches: the request's own blocks, which no worker's event has to
    /// report first. A later prompt of the session is compared with them. Of two requests
    /// that asked, the longer prompt stays when it starts with the other.
    prompt: Vec<u64>,
    /// Until when the host tier keeps it, as far as the plugin can tell: the lease's time
    /// after the last booking that asked for it, and after the decode booking of that
    /// request, which is when the tier grants it.
    until: Instant,
    /// The time that the last `cpu.retain` for it carried, which `until` is counted with:
    /// with `host_lease_ttl_auto` it is not the same for every lease, nor for every
    /// request of one.
    ttl: Duration,
    /// The request that asked for it last, while it is in its prefill hop. The host tier
    /// grants at that request's end, and a release that came before would cancel it.
    asking: Option<String>,
    /// Since when its release is due, and why. It rides on the next request booked on
    /// `worker`.
    due: Option<(Instant, Due)>,
    /// With `host_lease_room`: the running number of each block of `prompt`, by which the
    /// distinct blocks of several prompts are counted (`prefixes`). Empty until it is
    /// first counted and after `prompt` has changed.
    prefixes: Vec<u64>,
    /// With `host_lease_room`: when a request of the session was last booked, on any worker
    /// and whatever it said.
    seen: Instant,
    /// With `host_lease_room` `"worth"`: a request of the session that was booked on
    /// `worker` without `cpu.retain`, because its prompt did not fit, and has not reached
    /// its decode booking. The lease is then about to be released, so it is not counted
    /// beside other prompts, and it is not the one to give way to them.
    yielding: Option<String>,
    /// With `host_lease_room` `"worth"`: the requests that have arrived at the router, are
    /// not booked yet and start with `prompt`: the turn that the lease is held for may be
    /// among them, so the lease does not give way.
    expected: Vec<String>,
}

impl Lease {
    /// With `host_lease_room`: the running numbers of the blocks of its prompt, worked out
    /// when the prompt is new.
    fn counted(&mut self) -> &[u64] {
        if self.prefixes.len() != self.prompt.len() {
            self.prefixes = prefixes(&self.prompt);
        }
        &self.prefixes
    }
}

/// With `host_lease`: why a lease is released.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Due {
    /// A request said that the session is over.
    Ended,
    /// A request of the session that starts with the leased prompt was booked on its decode
    /// worker and announced no other turn.
    Served,
    /// With `host_lease_room` `"worth"`: the prompts did not fit the host tier, and this
    /// lease gave way: to a request that was worth more, or because a request of its own
    /// session went without `cpu.retain`.
    Room,
    /// With `host_lease_room` `"book"`: the prompts did not fit the host tier, and the
    /// lease's session has been away for longer than sessions stay away between two
    /// turns. A release with this reason is never due: it rides on the booking that
    /// found the session away.
    Away,
}

impl Due {
    fn name(self) -> &'static str {
        match self {
            Due::Ended => "ended",
            Due::Served => "served",
            Due::Room => "room",
            Due::Away => "away",
        }
    }
}

/// With `host_lease`: what became of the leases, for the `leases` line.
#[derive(Default)]
struct Leased {
    /// Bookings that carried `cpu.retain`, and how many of them asked again for a lease
    /// the plugin remembered.
    asked: u64,
    renewed: u64,
    /// Leases whose `cpu.release` a booking carried.
    released: u64,
    /// Releases that were due and were taken back, because the session sent again.
    kept: u64,
    /// Leases forgotten because their time was over, and because more than `MAX_LEASES`
    /// were remembered.
    lapsed: u64,
    forgotten: u64,
    /// With `host_lease_room`: bookings of requests that announced a next turn and carried
    /// no `cpu.retain`, because their prompt did not fit the worker's host tier.
    withheld: u64,
    /// With `host_lease_room` `"worth"`: the released leases by their reason, and the
    /// bookings of requests that announced a next turn and whose prompt did not fit
    /// beside the leases that were there, whether or not leases then gave way to it.
    ended: u64,
    served: u64,
    room: u64,
    over: u64,
    /// With `host_lease_room` `"book"`: the leases released because their session was away,
    /// and the bookings at which the rule stood aside, because the lease time was shorter
    /// than the gaps between a session's turns.
    away: u64,
    aside: u64,
}

/// With `host_lease`: what a booking carries for the leases: whether its own request asks
/// its worker's host tier for its session's lease, and if so whether the plugin remembered
/// that lease already and for how long it asks; and the sessions whose leases it releases
/// there, each with the reason and with how many milliseconds the release was due. With
/// `host_lease_room` also why its request, which announced a next turn, asks for nothing,
/// and for the last of the releases, which the rule chose at this booking to make room for
/// the request, what the rule says of each (`gone`).
#[derive(Debug, Default, PartialEq)]
struct Carried {
    asked: Option<bool>,
    ttl: Duration,
    released: Vec<(String, Due, u64)>,
    withheld: Option<Withheld>,
    gone: Vec<Gone>,
}

/// With `host_lease_room`: why a request that announced a next turn carries no `cpu.retain`,
/// for its `lease-withheld` line: the distinct blocks of its prompt and of the prompts
/// counted beside it, and the blocks its worker's host tier holds, which are fewer. With
/// the rule `"worth"` also the ended lease requests that the worker has shown, the worth of
/// the request's prompt, and the least worth among the leases that could have given way.
/// There is no worth while too few lease requests have ended, and no least worth when no
/// lease could give way or none of those has a worth. With the rule `"book"` the blocks
/// are counted after the leases of sessions that were away have gone.
#[derive(Debug, PartialEq)]
struct Withheld {
    book_blocks: usize,
    room_blocks: usize,
    observations: usize,
    worth: Option<f64>,
    least_worth: Option<f64>,
}

/// With `host_lease_room`: what the rule says of a lease that it releases at a booking to
/// make room for the booking's own request, for the `lease-release` line.
#[derive(Debug, PartialEq)]
enum Gone {
    /// The lease's worth, which was below the request's, and how long ago its session
    /// last asked. No worth for a lease that is older than every lease request that has
    /// ended on the worker.
    Worth {
        worth: Option<f64>,
        newcomer_worth: f64,
        age: Duration,
    },
    /// How long ago the lease's session was last booked, and the time beyond which a
    /// session counts as away.
    Away { away: Duration, limit: Duration },
}

/// With `host_lease_room`: the distinct blocks of some prompts. A prompt is a list of
/// token-block hashes, which name a block by its own tokens, so two prompts hold the same
/// block at a place only when they agree on every block up to it. A block is therefore
/// counted by its running number (`prefixes`), and the count keeps how many of the prompts
/// have each, so that a prompt can leave it.
#[derive(Default)]
struct Distinct(HashMap<u64, usize>);

impl Distinct {
    /// One prompt more, by the running numbers of its blocks.
    fn add(&mut self, prefixes: &[u64]) {
        for &block in prefixes {
            *self.0.entry(block).or_insert(0) += 1;
        }
    }

    /// One prompt fewer, of those that were added.
    fn take(&mut self, prefixes: &[u64]) {
        for block in prefixes {
            if let Some(prompts) = self.0.get_mut(block) {
                *prompts -= 1;
                if *prompts == 0 {
                    self.0.remove(block);
                }
            }
        }
    }

    fn blocks(&self) -> usize {
        self.0.len()
    }
}

/// With `host_lease_room`: for each block of `prompt` its running number, made from the
/// block's own hash and the running number of the block before it. Two prompts have the
/// same number at a place exactly when they agree on every block up to it, but for a
/// chance of one in 2^64.
fn prefixes(prompt: &[u64]) -> Vec<u64> {
    let mut before = PROMPT_HEAD;
    let numbered = prompt.iter().map(|&block| {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        (before, block).hash(&mut hasher);
        before = hasher.finish();
        before
    });
    numbered.collect()
}

/// Actions for blocks other than the carrying request's: what to send, the pool the blocks go
/// to, and the blocks.
type Transfers = Vec<(Kind, usize, Vec<u64>)>;

/// The block sets that planning one worker's transfers reads, built once for it: what
/// waiting and booked requests need; what is kept for announced prompts; and the blocks of
/// ended prompts that are to be dropped, which are those that are neither kept nor shared
/// with a second session.
#[derive(Default)]
struct Sets {
    needed: HashSet<u64>,
    kept: HashSet<u64>,
    doomed: HashSet<u64>,
}

struct State {
    workers: Vec<Worker>,
    /// `(parent engine hash, token-block hash)` to the engine's hash for that block, learned from
    /// the store events of any worker.
    children: HashMap<(Option<u64>, u64), u64>,
    meta: HashMap<u64, Meta>,
    transfers: HashMap<u64, Transfer>,
    /// Requests booked on a prefill worker whose decode booking has not been seen, with the
    /// prefix each needs there.
    hops: HashMap<String, Hop>,
    hop_order: VecDeque<String>,
    waiting: VecDeque<Waiting>,
    /// With `announce_ttl_ms` or `session_end`: the prompts a harness said will be continued,
    /// in the order they were announced, and the prompts of ended sessions.
    announced: Vec<Announced>,
    heard: Heard,
    /// Blocks of a move that the source pool has dropped and the pool they went to has not
    /// reported yet, with that pool and the time of the drop. A move is confirmed by its
    /// source, and the other pool's store event comes in its own worker's stream, later for
    /// most blocks. In between the block is in no pool's inventory and its slot looks free.
    landing: HashMap<u64, (usize, Instant)>,
    /// The pool a prompt's moved blocks went to, by the prompt's first block.
    homes: HashMap<u64, usize>,
    /// With `spill_whole_prompts`: the block before each block in its prompt, by engine hash,
    /// learned with `children`.
    parents: HashMap<u64, u64>,
    /// With `direct`: the envelopes planned so far, which numbers them, and the sender
    /// thread, to wake it between rounds.
    messages: u64,
    sender: Option<std::thread::Thread>,
    counters: Counters,
    /// With `reuse_limit_header`: the sessions whose limit is read no more, and the order
    /// in which they were found out.
    distrusted: HashSet<String>,
    distrust_order: VecDeque<String>,
    /// With `host_lease`: the leases the prefill workers' host tiers were asked for and
    /// still hold, as far as the plugin can tell, and what became of all of them.
    leases: Vec<Lease>,
    leased: Leased,
    /// With `host_lease_room` `"worth"`: the requests that the router has asked a cache
    /// credit for and has not booked yet, with the time of the last query, in the order
    /// in which they came: the requests that have arrived. At most `MAX_OPEN_REQUESTS`.
    arrived: VecDeque<(String, Instant)>,
    /// For the tests: the blocks that pools were told to drop for a tail.
    #[cfg(test)]
    harness_tail_dropped: Vec<u64>,
    /// For the tests: how often the block sets were built, and the blocks that pools were
    /// told to drop because of what a harness said.
    #[cfg(test)]
    built: usize,
    #[cfg(test)]
    harness_dropped: Vec<u64>,
    /// For the tests: the blocks of announced prompts that were named in a `kv.move`, and
    /// the blocks workers were told not to store.
    #[cfg(test)]
    harness_moved: Vec<u64>,
    #[cfg(test)]
    harness_marked: Vec<u64>,
}

impl State {
    fn new(workers: usize) -> Self {
        Self {
            workers: (0..workers).map(|_| Worker::default()).collect(),
            children: HashMap::new(),
            meta: HashMap::new(),
            transfers: HashMap::new(),
            hops: HashMap::new(),
            hop_order: VecDeque::new(),
            waiting: VecDeque::new(),
            announced: Vec::new(),
            heard: Heard::default(),
            landing: HashMap::new(),
            homes: HashMap::new(),
            parents: HashMap::new(),
            messages: 0,
            sender: None,
            counters: Counters::default(),
            distrusted: HashSet::new(),
            distrust_order: VecDeque::new(),
            leases: Vec::new(),
            leased: Leased::default(),
            arrived: VecDeque::new(),
            #[cfg(test)]
            harness_tail_dropped: Vec::new(),
            #[cfg(test)]
            built: 0,
            #[cfg(test)]
            harness_dropped: Vec::new(),
            #[cfg(test)]
            harness_moved: Vec::new(),
            #[cfg(test)]
            harness_marked: Vec::new(),
        }
    }

    fn store(&mut self, worker: usize, hashes: &[u64], tier: u8, now: Instant) {
        for &hash in hashes {
            let state = &mut self.workers[worker];
            let held = state.held.entry(hash).or_insert(0);
            let new_in_pool = tier & POOL != 0 && *held & POOL == 0;
            if tier & HOST != 0 && *held & HOST == 0 {
                state.host += 1;
                state.host_max = state.host_max.max(state.host);
            }
            *held |= tier;
            if !new_in_pool {
                continue;
            }
            state.pool += 1;
            // A moved block that its source had dropped has now arrived.
            if self.landing.get(&hash).is_some_and(|(to, _)| *to == worker)
                && let Some((_, dropped)) = self.landing.remove(&hash)
            {
                let waited = now.saturating_duration_since(dropped);
                self.counters.landing_wait.add(waited);
            }
            if !self.meta.contains_key(&hash) {
                let meta = self.arrival(hash, now);
                self.meta.insert(hash, meta);
            }
            // A block arriving in a pool is how a prefetch into it shows.
            if self
                .transfers
                .get(&hash)
                .is_some_and(|transfer| transfer.kind == Kind::Prefetch && transfer.to == worker)
                && let Some(transfer) = self.transfers.remove(&hash)
            {
                self.counters
                    .confirm(Kind::Prefetch, now.saturating_duration_since(transfer.at));
            }
        }
    }

    /// What is known of a block that arrives in a pool before a booking has covered it: a
    /// prompt of its own, or with `spill_whole_prompts` its place in the prompt of the nearest
    /// block before it that has one.
    fn arrival(&self, hash: u64, now: Instant) -> Meta {
        let mut block = hash;
        // Bounded, in case events ever name a block as its own ancestor.
        for depth in 1..=u32::from(u16::MAX) {
            let Some(parent) = self.parents.get(&block) else {
                break;
            };
            if let Some(meta) = self.meta.get(parent) {
                return Meta {
                    last_use: now,
                    depth: meta.depth + depth,
                    root: meta.root,
                    owner: NOBODY,
                    shared: false,
                };
            }
            block = *parent;
        }
        Meta {
            last_use: now,
            depth: 0,
            root: hash,
            owner: NOBODY,
            shared: false,
        }
    }

    #[cfg(test)]
    fn remove(&mut self, worker: usize, hashes: &[u64], tier: u8) {
        self.removed(worker, hashes, tier, Instant::now());
    }

    /// `worker` dropped `hashes` from `tier` at `now`.
    fn removed(&mut self, worker: usize, hashes: &[u64], tier: u8, now: Instant) {
        for hash in hashes {
            let state = &mut self.workers[worker];
            let Some(held) = state.held.get_mut(hash) else {
                continue;
            };
            let left_pool = tier & POOL != 0 && *held & POOL != 0;
            if tier & HOST != 0 && *held & HOST != 0 {
                state.host -= 1;
                state.host_evicted = true;
            }
            *held &= !tier;
            let gone = *held == 0;
            if gone {
                state.held.remove(hash);
            }
            if !left_pool {
                continue;
            }
            state.pool -= 1;
            // A block leaving its pool is the only sign that a move or an invalidation
            // finished.
            if self
                .transfers
                .get(hash)
                .is_some_and(|transfer| transfer.kind != Kind::Prefetch && transfer.from == worker)
                && let Some(transfer) = self.transfers.remove(hash)
            {
                self.counters
                    .confirm(transfer.kind, now.saturating_duration_since(transfer.at));
                // A moved block is from now on in neither pool's inventory, until the pool
                // it went to reports it.
                let there = self.workers[transfer.to]
                    .held
                    .get(hash)
                    .is_some_and(|held| held & POOL != 0);
                if transfer.kind == Kind::Move && !there {
                    self.landing.insert(*hash, (transfer.to, now));
                }
            } else {
                // Nobody asked for it in an action that is still waited for.
                self.workers[worker].unasked += 1;
            }
        }
    }

    /// Forget `tiers` of one worker: its engine cleared them, or its event stream skipped.
    /// Forgetting is the safe direction, because an unknown block is named in nothing.
    fn clear(&mut self, worker: usize, tiers: u8) {
        let state = &mut self.workers[worker];
        if tiers & HOST != 0 {
            // What the host tier had shown before says nothing of it now: its size is
            // learned anew from the next block it drops.
            state.host = 0;
            state.host_max = 0;
            state.host_evicted = false;
        }
        state.held.retain(|_, held| {
            *held &= !tiers;
            *held != 0
        });
        state.pool = state.held.values().filter(|&&held| held & POOL != 0).count();
        if tiers & POOL != 0 {
            // With `no_retain`: a worker that restarted has no marks, so none counts as told
            // any more, and the next round marks again what is still not to be stored. If
            // the worker did not restart, its KVCR still has them all: what was marked is
            // cleared once by frame, or a mark that was due to be cleared would stay.
            let now = Instant::now();
            for hash in std::mem::take(&mut state.marked) {
                state.said_again.insert(hash, now);
            }
            state.rode.clear();
            self.transfers
                .retain(|_, transfer| transfer.from != worker && transfer.to != worker);
            self.landing.retain(|_, (to, _)| *to != worker);
        }
    }

    /// The next batch of `worker`'s event stream is numbered `seq`. A stream that skipped a
    /// number resets that worker's inventory and carries on. Returns for the log the number
    /// that was expected if the stream skipped, and whether the stream was joined after its
    /// first batch.
    ///
    /// It also notes whether the stream is followed whole: from a first batch numbered 0,
    /// and after a skip only once it numbers from 0 again, which is a worker that
    /// restarted. Only then has the inventory every block that the worker holds.
    fn sequenced(&mut self, worker: usize, seq: u64) -> (Option<u64>, bool) {
        let cursor = self.workers[worker].cursor;
        let skipped = cursor.filter(|&expected| seq != expected);
        if skipped.is_some() {
            self.clear(worker, GPU | HOST | POOL);
            self.counters.stream_resets += 1;
        }
        // Blocks stored before this batch are unknown, so they are named in nothing.
        let late = cursor.is_none() && seq != 0;
        if late {
            self.counters.late_joins += 1;
        }
        let state = &mut self.workers[worker];
        if cursor != Some(seq) {
            state.whole = seq == 0;
        }
        state.cursor = Some(seq + 1);
        (skipped, late)
    }

    /// A batch of `worker`'s event stream could not be read: its inventory is reset, and
    /// from here on the stream is not followed whole.
    fn unread(&mut self, worker: usize) {
        self.clear(worker, GPU | HOST | POOL);
        self.counters.stream_resets += 1;
        self.workers[worker].whole = false;
    }

    /// With `host_lease_room`: the blocks that prefill worker `worker`'s host tier holds, and
    /// where the figure is from. `configured`: the worker's `host_blocks`, or else the one
    /// given for all prefill workers. `seen`: the most blocks that its events have shown in
    /// the tier, which is its size once the tier has dropped a block, on a stream that was
    /// followed whole. `unknown` otherwise: after a late join or a missed batch the
    /// inventory lacks blocks that the tier holds, and the figure would be too small.
    fn host_room(&self, config: &Config, worker: usize) -> (Option<usize>, &'static str) {
        let configured = match config.workers[worker].host_blocks {
            0 => config.host_blocks,
            blocks => blocks,
        };
        if configured > 0 {
            return (Some(configured), "configured");
        }
        let seen = &self.workers[worker];
        match seen.whole && seen.host_evicted {
            true => (Some(seen.host_max), "seen"),
            false => (None, "unknown"),
        }
    }

    /// Bound what is kept for blocks no worker holds.
    fn forget_unheld(&mut self) {
        if self.children.len() <= FORGET_ABOVE_BLOCKS {
            return;
        }
        let workers = &self.workers;
        let held = |hash: &u64| workers.iter().any(|worker| worker.held.contains_key(hash));
        self.children.retain(|_, hash| held(hash));
        self.meta.retain(|hash, _| held(hash));
        self.homes.retain(|root, _| held(root));
        self.parents.retain(|hash, _| held(hash));
    }

    /// Drop bookkeeping whose completion signal never came.
    fn expire(&mut self, config: &Config, now: Instant) {
        let timeout = Duration::from_millis(config.transfer_timeout_ms);
        let before = self.transfers.len();
        self.transfers
            .retain(|_, transfer| now.duration_since(transfer.at) < timeout);
        self.counters.expired_blocks += (before - self.transfers.len()) as u64;
        // A moved block the source had lost before it was asked never arrives.
        let landing = config.landing();
        let before = self.landing.len();
        self.landing
            .retain(|_, (_, at)| now.saturating_duration_since(*at) < landing);
        self.counters.landing_expired += (before - self.landing.len()) as u64;
        let ttl = Duration::from_millis(config.waiting_ttl_ms);
        while self
            .waiting
            .front()
            .is_some_and(|waiting| now.duration_since(waiting.at) >= ttl)
        {
            self.waiting.pop_front();
        }
        // With `host_lease_room` `"worth"`: a request that arrived and was not booked in
        // that time is expected no longer by the leases whose prompt it starts with.
        while self
            .arrived
            .front()
            .is_some_and(|(_, at)| now.saturating_duration_since(*at) >= ttl)
        {
            if let Some((request_id, _)) = self.arrived.pop_front() {
                self.unexpected(&request_id);
            }
        }
        // With `prefetch_booked` a booked request is sent for ahead of every waiting one,
        // and what arrives is kept, until its decode booking. One whose decode booking never
        // comes, because its client gave up or it failed, would be first in line and hold
        // its slots for the rest of the run.
        if config.prefetch_booked {
            for (request_id, hop) in &mut self.hops {
                let open = now.saturating_duration_since(hop.at);
                if hop.taken || open < HOP_TIMEOUT {
                    continue;
                }
                hop.taken = true;
                tracing::info!(
                    request_id = request_id.as_str(),
                    prefix_blocks = hop.chain.len(),
                    open_ms = open.as_millis() as u64,
                    "kvcr-peer-fetch overdue"
                );
            }
        }
        // With `host_lease`: a lease whose time is over is gone from its host tier, whether
        // its release was sent or not.
        if !self.leases.is_empty() {
            let before = self.leases.len();
            self.leases.retain(|lease| now < lease.until);
            self.leased.lapsed += (before - self.leases.len()) as u64;
        }
        if self.announced.is_empty() {
            return;
        }
        // An announcement that never comes true is dropped after `announce_ttl_ms`, and its
        // blocks are ordinary blocks again. An ended prompt is remembered for a while, for
        // the blocks of it that reach a pool late.
        let ttl = Duration::from_millis(config.announce_ttl_ms);
        let outlived = |entry: &Announced| {
            let age = now.saturating_duration_since(entry.at);
            match entry.live() {
                true => age >= ttl,
                false => age >= ENDED_LINGER,
            }
        };
        let live = |entries: &[Announced]| entries.iter().filter(|entry| entry.live()).count();
        let before = live(&self.announced);
        self.announced.retain(|entry| !outlived(entry));
        self.heard.expired += (before - live(&self.announced)) as u64;
        // A prompt is known as far as the stores of its blocks have been seen. One that was
        // prefilled on its decode worker is announced before its last blocks exist.
        for index in 0..self.announced.len() {
            let entry = &self.announced[index];
            let mut parent = entry.chain.last().copied();
            let mut grown = Vec::new();
            for &local in &entry.prompt[entry.chain.len()..] {
                let Some(&hash) = self.children.get(&(parent, local)) else {
                    break;
                };
                grown.push(hash);
                parent = Some(hash);
            }
            self.announced[index].chain.extend(grown);
        }
    }

    /// The blocks of the prompts a harness said will be continued, and of an ended prompt
    /// whose final request may still be reading it. They are kept like the blocks waiting
    /// requests need, but give way to those.
    fn kept(&self, now: Instant) -> HashSet<u64> {
        // Not a prompt whose next turn stays on the decode worker: no pool is read for it.
        let kept = self.announced.iter();
        let kept = kept.filter(|entry| entry.kept(now) && !entry.local());
        kept.flat_map(|entry| entry.spoken().iter()).copied().collect()
    }

    /// The kept prompts in the order they give way to a request that is here: first those
    /// whose own request is in its prefill hop, then the newest announcement first, since
    /// the oldest is the next to be asked for.
    fn giving_way(&self, now: Instant) -> impl Iterator<Item = &Announced> {
        let kept = move |hopping: bool| {
            let newest_first = self.announced.iter().rev();
            newest_first.filter(move |entry| {
                entry.kept(now) && !entry.local() && entry.hopping == hopping
            })
        };
        kept(true).chain(kept(false))
    }

    /// The block sets for planning one worker's transfers at `now`. They are built here
    /// once, under the state lock, and not again by each step of the planning.
    fn sets(&mut self, now: Instant) -> Sets {
        #[cfg(test)]
        {
            self.built += 1;
        }
        let needed = self.needed();
        if self.announced.is_empty() {
            return Sets {
                needed,
                ..Sets::default()
            };
        }
        let kept = self.kept(now);
        let shared = |hash: &u64| self.meta.get(hash).is_some_and(|meta| meta.shared);
        // With `reuse_limit_header`: a tail is of a session that goes on, so it does not
        // doom a block that a live announcement names, whatever the announcement's aim. The
        // kept blocks leave out a prompt whose next turn stays on the decode worker, which
        // is right for an ended session and not for a tail whose limit was too low.
        let tails = self.announced.iter().any(|entry| entry.tail());
        let asked: HashSet<u64> = match tails {
            true => {
                let live = self.announced.iter().filter(|entry| entry.live());
                live.flat_map(|entry| entry.chain.iter()).copied().collect()
            }
            false => HashSet::new(),
        };
        let ended = self.announced.iter().filter(|entry| !entry.kept(now));
        let doomed = ended
            .flat_map(|entry| entry.spoken().iter().map(move |hash| (entry.tail(), *hash)))
            .filter(|(tail, hash)| {
                !kept.contains(hash) && !shared(hash) && !(*tail && asked.contains(hash))
            })
            .map(|(_, hash)| hash)
            .collect();
        Sets {
            needed,
            kept,
            doomed,
        }
    }

    /// What a harness says of the session of a request that is being booked: the session's ID
    /// and the request's `x-dynamo-session-final`, which is `Some(false)` for "a later request
    /// will start with this prompt" and `Some(true)` for "this session is over". `prompt` is
    /// the request's token-block hashes and `chain` what is known of them.
    ///
    /// An announced prompt is released by a decode booking of its session that continues it:
    /// one whose prompt starts with the announced prompt. A request of the session that
    /// shares only some first blocks with it and says nothing, such as a one-off call
    /// between two turns, leaves it alone. With `reuse_limit_header` the same holds for an
    /// announcement that a limit cut short, which is only the head of its prompt: a request
    /// that starts with the head and says nothing leaves it alone, unless its own limit is
    /// below the head or its session's limits are believed no more (`listen_to`). One that
    /// says `false` takes its place: the
    /// session's history was rewritten, and the new prompt, which has those first blocks,
    /// is the one a later request will start with. An earlier turn of the session that is
    /// booked late changes nothing: that is a request whose prompt a remembered prompt of
    /// the session starts with and goes on from. Two requests of a session can be on their
    /// way at once, and the longer prompt is the one to keep. Such a request announces
    /// nothing and is no sign that an ended session is alive.
    ///
    /// A session ends at the decode booking of a request that says `true`, not at its
    /// prefill booking: a final request that fails in its hop is sent again, and finds
    /// what was kept for it.
    #[cfg(test)]
    fn heard(
        &mut self,
        config: &Config,
        booked: Booked,
        (session, last): (&str, Option<bool>),
        prompt: &[u64],
        chain: &[u64],
        now: Instant,
    ) -> Said {
        let words = Words {
            session,
            last,
            next_tokens: None,
        };
        self.listen(config, (booked, None), words, prompt, chain, now)
    }

    /// `heard` with the worker the request is being booked on and, with `next_turn_header`,
    /// the new input tokens the harness expects of the session's next request. A prompt
    /// that is announced gets its aim from that number: at or above `local_prefill_tokens`
    /// the next turn takes the prefill hop, below it the turn stays on the decode worker.
    /// Without the number the aim is unknown and the prompt is treated as without the header.
    #[cfg(test)]
    fn listen(
        &mut self,
        config: &Config,
        booked: (Booked, Option<usize>),
        words: Words<'_>,
        prompt: &[u64],
        chain: &[u64],
        now: Instant,
    ) -> Said {
        self.listen_to(config, booked, words, ("", None), prompt, chain, now)
    }

    /// With `reuse_limit_header`: how many leading blocks of a request's prompt a later
    /// request will start with, by its harness, as read at a booking. `None` when it is
    /// not read: the parameter is off; the booking is on a prefill worker, since a request
    /// that fails in its hop is sent again and must find its prefix; the request says that
    /// its session is over, which ends the whole session; a request has run past a limit
    /// of this session before; or the header did not come once with a whole number. A
    /// limit that cuts a block keeps the block, and one beyond the prompt is the prompt.
    fn limit(
        &mut self,
        config: &Config,
        booked: Booked,
        words: Words<'_>,
        tokens: Option<u64>,
        blocks: usize,
    ) -> Option<usize> {
        if config.reuse_limit_header.is_empty()
            || booked == Booked::Prefill
            || words.last == Some(true)
        {
            return None;
        }
        if self.distrusted.contains(words.session) {
            self.heard.limits_distrusted += 1;
            return None;
        }
        let Some(tokens) = tokens else {
            self.heard.limits_unread += 1;
            return None;
        };
        let limit = tokens.div_ceil(config.block_size as u64);
        Some(usize::try_from(limit).unwrap_or(usize::MAX).min(blocks))
    }

    /// With `reuse_limit_header`: the limit of `session` is read no more. Beyond
    /// `MAX_DISTRUSTED` sessions the one found out first is believed again, which can cost
    /// it one more prefill and nothing else.
    fn distrust(&mut self, session: &str) {
        if !self.distrusted.insert(session.to_owned()) {
            return;
        }
        self.distrust_order.push_back(session.to_owned());
        while self.distrust_order.len() > MAX_DISTRUSTED {
            if let Some(oldest) = self.distrust_order.pop_front() {
                self.distrusted.remove(&oldest);
            }
        }
    }

    /// With `reuse_limit_header`: the tails that a booking of `prompt` takes back. A
    /// request whose prompt has a tail's first block in the same place, after the same
    /// blocks, starts with more of that prompt than its harness said: the limit was too
    /// low. The tail is forgotten before anything more of it is dropped, and with it every
    /// other tail of its session, whose limit is not read again. What was dropped is
    /// computed again. Any booking counts, on a prefill worker or a decode worker, of any
    /// session or of none, but not one of the request that the tail is of: a handoff that
    /// is booked again is no later request. The marks on the forgotten blocks are cleared
    /// by the next `remark`, which a decode booking runs after this.
    fn overrun(&mut self, config: &Config, request_id: &str, prompt: &[u64]) -> Vec<Overrun> {
        if config.reuse_limit_header.is_empty() || !self.announced.iter().any(|entry| entry.tail())
        {
            return Vec::new();
        }
        let prompt = &prompt[..prompt.len().min(config.max_prefix_blocks)];
        let past = |entry: &Announced| {
            let first = entry.dead_from;
            entry.tail_of.as_deref().is_some_and(|of| of != request_id)
                && prompt.len() > first
                && entry.prompt.len() > first
                && entry.prompt[..=first] == prompt[..=first]
        };
        let sessions: HashSet<String> = self
            .announced
            .iter()
            .filter(|entry| past(entry))
            .map(|entry| entry.session.clone())
            .collect();
        if sessions.is_empty() {
            return Vec::new();
        }
        let mut taken = Vec::new();
        for entry in std::mem::take(&mut self.announced) {
            if !entry.tail() || !sessions.contains(&entry.session) {
                self.announced.push(entry);
                continue;
            }
            let proven = past(&entry);
            self.heard.limit_overruns += u64::from(proven);
            self.distrust(&entry.session);
            taken.push(Overrun {
                limit_blocks: entry.dead_from,
                tail_blocks: entry.prompt.len() - entry.dead_from,
                request_id: entry.tail_of.unwrap_or_default(),
                session: entry.session,
                proven,
            });
        }
        taken
    }

    /// `listen` with the request's ID and, with `reuse_limit_header`, the number of leading
    /// tokens of its prompt that its harness says a later request will start with. At the
    /// decode booking of a request that does not say its session is over, a limit below
    /// the prompt does two things. A request that says `false` has its prompt announced
    /// only as far as the limit: with a limit of 0 nothing is announced. And the blocks
    /// beyond the limit are remembered as a tail, an ended prompt of this request alone:
    /// from the booking after a prefill hop, and `drop_grace_ms` later with no hop, since
    /// the request then still reads its prefix from the pools. A tail does not touch the
    /// session's announcements, is no sign that a session has ended, and is not what an
    /// earlier turn of the session is measured against.
    ///
    /// An announcement that a limit cut short is the head of its prompt, and every request
    /// of the session that shares the head starts with it: the turn the head is kept for,
    /// and a one-off call before that turn alike. With no limit the whole prompt is announced, and
    /// such a call leaves it alone. So a decode booking that starts with a cut announcement
    /// releases it only when the request says something of its session (`false` puts its
    /// own prompt in the announcement's place, `true` ends the session), when its own limit
    /// is below the head (its harness says that nothing later starts with all of it), or
    /// when its session's limits are believed no more (the cut was made on such a word).
    /// A request that says nothing and whose limit covers the head, or gives no number,
    /// leaves the head for a later request, as its harness says or does not deny.
    #[allow(clippy::too_many_arguments)]
    fn listen_to(
        &mut self,
        config: &Config,
        (booked, worker): (Booked, Option<usize>),
        words: Words<'_>,
        (request_id, limit_tokens): (&str, Option<u64>),
        prompt: &[u64],
        chain: &[u64],
        now: Instant,
    ) -> Said {
        let (session, last) = (words.session, words.last);
        let mut said = Said::default();
        let prompt = &prompt[..prompt.len().min(config.max_prefix_blocks)];
        // With `reuse_limit_header`: the blocks a later request will start with. `None`
        // without the parameter and whenever the limit is not read: the whole prompt then.
        let limit = self.limit(config, booked, words, limit_tokens, prompt.len());
        // An earlier turn of the session, booked late: a remembered prompt of the session
        // starts with this one and goes on.
        let earlier = !prompt.is_empty()
            && self.announced.iter().any(|entry| {
                !entry.tail()
                    && entry.session == session
                    && entry.prompt.len() > prompt.len()
                    && entry.prompt.starts_with(prompt)
            });
        // A session that sends again after its end is alive: nothing more of it is dropped.
        // What was dropped meanwhile is computed again. Its tails stay: they are of
        // requests of a session that goes on.
        if last != Some(true) && !earlier {
            let before = self.announced.len();
            self.announced
                .retain(|entry| entry.live() || entry.tail() || entry.session != session);
            self.heard.revived += u64::from(self.announced.len() < before);
        }
        let continues = |entry: &Announced| {
            entry.live() && entry.session == session && prompt.starts_with(&entry.prompt)
        };
        // With `reuse_limit_header`: a cut announcement that this request starts with and
        // does not release (see above). No entry is cut with the parameter off.
        let believed = !self.distrusted.contains(session);
        let stays = |entry: &Announced| {
            entry.cut
                && last.is_none()
                && believed
                && limit.is_none_or(|own| own >= entry.prompt.len())
        };
        match booked {
            // The announced request is here and its hop keeps the prefix. The announcement
            // stays, for the time between the engine taking the prefix up and the decode
            // booking, and its time starts anew. From now on it is last in line: see
            // `Announced::hopping`.
            Booked::Prefill => {
                for entry in self.announced.iter_mut().filter(|entry| continues(entry)) {
                    entry.at = now;
                    entry.hopping = true;
                }
            }
            Booked::Handoff | Booked::Decode => {
                let before = self.announced.len();
                self.announced
                    .retain(|entry| !continues(entry) || stays(entry));
                self.heard.replaced += (before - self.announced.len()) as u64;
                // A cut announcement that stays waits for a later request again: if this
                // request took the prefill hop, its hop is over.
                for entry in self.announced.iter_mut().filter(|entry| continues(entry)) {
                    entry.hopping = false;
                }
                // With a limit below the prompt, what is announced is the prompt as far as
                // a later request will start with it. Without one it is the whole prompt.
                let head = &prompt[..limit.unwrap_or(prompt.len())];
                let known = match limit {
                    Some(_) => &chain[..chain.len().min(head.len())],
                    None => chain,
                };
                if last == Some(false) && config.announce_ttl_ms > 0 && earlier {
                    said.covered = Some((prompt.len(), chain.len()));
                } else if last == Some(false) && config.announce_ttl_ms > 0 && !head.is_empty() {
                    // What is left of the session's announcements with the same first
                    // block goes another way after some blocks: this turn rewrote its
                    // history. Its prompt has the blocks they share and is announced in
                    // their place, or each such turn would add a prompt that nothing
                    // releases before `announce_ttl_ms`.
                    let before = self.announced.len();
                    self.announced.retain(|entry| {
                        !(entry.live()
                            && entry.session == session
                            && entry.prompt.first() == prompt.first())
                    });
                    self.heard.rewritten += (before - self.announced.len()) as u64;
                    let aim = match (words.next_tokens, config.local_prefill_tokens) {
                        (Some(tokens), Some(threshold)) if !config.next_turn_header.is_empty() => {
                            match tokens >= threshold as u64 {
                                true => Aim::Hop,
                                false => Aim::Local,
                            }
                        }
                        _ => Aim::Unknown,
                    };
                    if !config.next_turn_header.is_empty() {
                        match aim {
                            Aim::Hop => self.heard.aimed_hop += 1,
                            Aim::Local => self.heard.aimed_local += 1,
                            Aim::Unknown => self.heard.unaimed += 1,
                        }
                    }
                    self.announced.push(Announced {
                        session: session.to_owned(),
                        prompt: head.to_vec(),
                        chain: known.to_vec(),
                        at: now,
                        ended: None,
                        hopping: false,
                        aim,
                        heard_on: worker,
                        dead_from: 0,
                        tail_of: None,
                        cut: head.len() < prompt.len(),
                    });
                    self.heard.announced += 1;
                    said.announced = Some((head.len(), known.len()));
                    said.aim = aim;
                }
            }
        }
        // With `reuse_limit_header`: the blocks beyond the limit are a tail, the prompt of
        // this request alone from block `first` on. Only at a decode booking, where `limit`
        // reads the header. The request reads its prompt through its hop until this
        // booking, and with no hop for a moment after it, as a final request does.
        if let Some(first) = limit.filter(|first| *first < prompt.len()) {
            let from = match booked {
                Booked::Decode => now + Duration::from_millis(config.drop_grace_ms),
                _ => now,
            };
            // A request that is booked again has one tail, the one of its last booking, and
            // is counted and logged once: the counters and the `limited` lines are of
            // requests, as the client's ledger is.
            let before = self.announced.len();
            self.announced
                .retain(|entry| entry.tail_of.as_deref() != Some(request_id));
            let again = self.announced.len() < before;
            self.announced.push(Announced {
                session: session.to_owned(),
                prompt: prompt.to_vec(),
                chain: chain.to_vec(),
                at: now,
                ended: Some(from),
                hopping: false,
                aim: Aim::Unknown,
                heard_on: worker,
                dead_from: first,
                tail_of: Some(request_id.to_owned()),
                cut: false,
            });
            if !again {
                self.heard.limited += 1;
                self.heard.tail_blocks += (prompt.len() - first) as u64;
                said.limited =
                    Some((first, prompt.len() - first, chain.len().saturating_sub(first)));
            }
        }
        // Not at the prefill booking: the request may fail in its hop and be sent again.
        if last == Some(true) && config.session_end && booked != Booked::Prefill {
            let (mut entries, mut blocks) = (0, 0);
            let of_session = |entry: &&mut Announced| entry.live() && entry.session == session;
            for entry in self.announced.iter_mut().filter(of_session) {
                entry.ended = Some(now);
                entry.at = now;
                entries += 1;
                blocks += entry.chain.len();
            }
            // The request's own prompt is needed until the request has read it: through its
            // hop until this booking, and with no hop for a moment after it.
            let from = match booked {
                Booked::Decode => now + Duration::from_millis(config.drop_grace_ms),
                _ => now,
            };
            if !prompt.is_empty() {
                self.announced.push(Announced {
                    session: session.to_owned(),
                    prompt: prompt.to_vec(),
                    chain: chain.to_vec(),
                    at: now,
                    ended: Some(from),
                    hopping: false,
                    aim: Aim::Unknown,
                    heard_on: worker,
                    dead_from: 0,
                    tail_of: None,
                    cut: false,
                });
                entries += 1;
                blocks += chain.len();
            }
            self.heard.ended_sessions += 1;
            said.ended = Some((entries, blocks));
        }
        // Beyond the bound an ended prompt goes first: forgetting it only leaves blocks to
        // KVCR's own eviction. Then the oldest announcement.
        while self.announced.len() > MAX_ANNOUNCED {
            let ended = self.announced.iter().position(|entry| !entry.live());
            self.announced.remove(ended.unwrap_or(0));
            self.heard.forgotten += 1;
        }
        // With `direct`, what was said need not wait for the next round to be acted on.
        if (said.announced.is_some() || said.ended.is_some() || said.limited.is_some())
            && let Some(sender) = &self.sender
        {
            sender.unpark();
        }
        said
    }

    /// With `host_lease`: what a booking does to the leases that prefill workers' host tiers
    /// were asked for, and what it carries for them. `words` is what the request's harness
    /// says, `None` for a request without a session. `prefill` is the prefill worker the
    /// request is booked on, or was prefilled on before this decode booking, and `None` for
    /// a turn its decode worker prefills itself. `room` is how many more actions the
    /// booking's hint takes.
    ///
    /// A prefill booking of a request that says `false` asks that worker's host tier for
    /// the session's lease: the tier grants it when the request ends, over what the request
    /// saw in it, and a lease the session has there already is renewed. The decode booking
    /// of that request is the nearest the plugin comes to its end on the prefill worker,
    /// so the lease's time is counted from there. The time is the one the request's
    /// `cpu.retain` carries, which with `host_lease_ttl_auto` follows the gaps between a
    /// session's lease requests on that worker, this booking's own among them.
    ///
    /// A decode booking, after a prefill hop or with none, of a request that says `true`
    /// makes the release of every lease of the session due. One of a request that says
    /// nothing does so for a lease whose prompt the request starts with: the turn that the
    /// lease was for has come and announces no other. Not while another request of the
    /// session that asked for the lease is in its prefill hop: the tier grants at that
    /// request's end, and a release before it would cancel the grant. A request that says
    /// nothing and shares only some first blocks with the leased prompt, such as a one-off
    /// call between two turns, leaves the lease alone.
    ///
    /// A release is never carried by a request of the session itself. A request of the
    /// session that is booked on the worker that holds the lease takes back a release that
    /// has not been sent, whatever it says: it is about to read its prompt there. So does a
    /// request that says `false`, at any of its bookings on any worker: the session goes on.
    /// A turn that its decode worker prefills itself cannot renew a lease, so with `false`
    /// the lease stays as it is and ends when its time is over, unless a later turn of the
    /// session takes the prefill hop and asks again.
    ///
    /// A prefill booking then carries the releases that are due on its worker, the longest
    /// due first, at most `MAX_RELEASES_PER_BOOKING` and as many as its hint takes. Their
    /// leases are forgotten: a release whose request never reaches the worker's engine is
    /// not said again, and that lease ends when its time is over.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn lease_booked(
        &mut self,
        config: &Config,
        at: (Booked, Option<usize>),
        words: Option<Words<'_>>,
        request_id: &str,
        prompt: &[u64],
        room: usize,
        now: Instant,
    ) -> Carried {
        self.lease_booked_with(config, at, words, request_id, prompt, room, now, false)
    }

    /// `lease_booked` with, for `host_lease_room`, whether the prefill booking of the request
    /// whose hop this decode booking ends carried no `cpu.retain` although the request
    /// announced a next turn (`withheld`). Such a request asked its prefill worker's host
    /// tier for nothing, so its decode booking remembers no lease and starts no time. With
    /// that parameter a booking on a prefill worker is `lease_roomed`'s.
    #[allow(clippy::too_many_arguments)]
    fn lease_booked_with(
        &mut self,
        config: &Config,
        (booked, prefill): (Booked, Option<usize>),
        words: Option<Words<'_>>,
        request_id: &str,
        prompt: &[u64],
        mut room: usize,
        now: Instant,
        withheld: bool,
    ) -> Carried {
        let mut carried = Carried::default();
        let prompt = &prompt[..prompt.len().min(config.max_prefix_blocks)];
        let rule = config.room_rule();
        if let Some(rule) = rule {
            if let (Booked::Prefill, Some(worker)) = (booked, prefill) {
                let id = request_id;
                return self.lease_roomed(config, rule, worker, words, id, prompt, room, now);
            }
            // A booking of any kind is the latest that was heard of the session, and the
            // first booking of a request ends its wait.
            if let Some(Words { session, .. }) = words {
                let of_session = |lease: &&mut Lease| lease.session == session;
                for lease in self.leases.iter_mut().filter(of_session) {
                    lease.seen = now;
                }
            }
            if rule == RoomRule::Worth {
                self.booked_first(request_id);
            }
        }
        if let Some(Words { session, last, .. }) = words {
            let mut kept = 0;
            match (booked, last) {
                (Booked::Prefill, _) => {
                    let here = |lease: &&mut Lease| {
                        lease.session == session
                            && (Some(lease.worker) == prefill || last == Some(false))
                    };
                    for lease in self.leases.iter_mut().filter(here) {
                        kept += u64::from(lease.due.take().is_some());
                    }
                    // A prompt without a full block has nothing for a lease to hold.
                    if let Some(worker) = prefill
                        && last == Some(false)
                        && !prompt.is_empty()
                        && room > 0
                    {
                        // The gap since the session last asked here is counted before the
                        // time is worked out, so that a renewal carries the newest figure.
                        if config.host_lease_ttl_auto {
                            self.workers[worker].gaps.asks(session, now);
                        }
                        let ttl = self.lease_time(config, worker);
                        let (index, renewed) = self.lease_of(session, worker, prompt, ttl, now);
                        self.leases[index].asking = Some(request_id.to_owned());
                        self.leased.asked += 1;
                        self.leased.renewed += u64::from(renewed);
                        carried.asked = Some(renewed);
                        carried.ttl = ttl;
                        room -= 1;
                    }
                }
                (_, Some(true)) => {
                    let of_session = |lease: &&mut Lease| lease.session == session;
                    for lease in self.leases.iter_mut().filter(of_session) {
                        lease.due.get_or_insert((now, Due::Ended));
                    }
                    // The session is over, and one of its name that asks later is new: the
                    // time in between is no gap between two turns.
                    if config.host_lease_ttl_auto || rule == Some(RoomRule::Book) {
                        for worker in &mut self.workers {
                            worker.gaps.asked.remove(session);
                        }
                    }
                }
                (_, Some(false)) => {
                    // With the rule `"worth"`, at the end of the hop of a request that
                    // went without `cpu.retain`: the session's lease on that worker holds
                    // an earlier prompt of a session whose newest one the tier was not
                    // asked to hold. Its release is due, unless it is due already, and
                    // this request's word does not take it back. Not while another
                    // request of the session that asked for the lease is in its hop: a
                    // release cancels what that one asked for.
                    let yields =
                        withheld && booked == Booked::Handoff && rule == Some(RoomRule::Worth);
                    let of_session = |lease: &&mut Lease| lease.session == session;
                    for lease in self.leases.iter_mut().filter(of_session) {
                        if yields && Some(lease.worker) == prefill {
                            lease.yielding = None;
                            if lease.asking.is_none() {
                                lease.due.get_or_insert((now, Due::Room));
                            }
                            continue;
                        }
                        kept += u64::from(lease.due.take().is_some());
                    }
                    if booked == Booked::Handoff
                        && let Some(worker) = prefill
                        && !prompt.is_empty()
                        && !withheld
                    {
                        // The request has ended on its prefill worker, whose host tier has
                        // granted what the request asked for: the time starts now. A lease
                        // that the plugin forgot while the hop lasted is remembered again.
                        // The time is the one the lease's last `cpu.retain` carried, and
                        // for a forgotten lease the one that a request booked now would.
                        let held =
                            |lease: &&Lease| lease.session == session && lease.worker == worker;
                        let ttl = self.leases.iter().find(held).map(|lease| lease.ttl);
                        let ttl = ttl.unwrap_or_else(|| self.lease_time(config, worker));
                        let (index, _) = self.lease_of(session, worker, prompt, ttl, now);
                        let lease = &mut self.leases[index];
                        if lease.asking.as_deref() == Some(request_id) {
                            lease.asking = None;
                        }
                        // With the rule `"worth"`: the session's open lease request lasts
                        // as long as the lease, whose time has started here.
                        if rule == Some(RoomRule::Worth) {
                            let requests = &mut self.workers[worker].requests;
                            let of_session = |open: &&mut Open| open.session == session;
                            if let Some(open) = requests.open.iter_mut().find(of_session) {
                                open.until = open.until.max(now + ttl);
                            }
                        }
                    }
                }
                (_, None) => {
                    let served = |lease: &&mut Lease| {
                        lease.session == session
                            && lease.asking.is_none()
                            && prompt.starts_with(&lease.prompt)
                    };
                    for lease in self.leases.iter_mut().filter(served) {
                        lease.due.get_or_insert((now, Due::Served));
                    }
                }
            }
            self.leased.kept += kept;
        }
        let (Booked::Prefill, Some(worker)) = (booked, prefill) else {
            return carried;
        };
        let places = room.min(MAX_RELEASES_PER_BOOKING);
        self.releases_due(worker, places, now, &mut carried);
        carried
    }

    /// With `host_lease`: a booking on prefill worker `worker` carries the releases that are
    /// due there, the longest due first and at most `places`. Their leases are forgotten.
    fn releases_due(&mut self, worker: usize, places: usize, now: Instant, carried: &mut Carried) {
        let mut due: Vec<(Instant, usize, Due)> = self
            .leases
            .iter()
            .enumerate()
            .filter(|(_, lease)| lease.worker == worker)
            .filter_map(|(index, lease)| lease.due.map(|(since, why)| (since, index, why)))
            .collect();
        due.sort_unstable_by_key(|&(since, index, _)| (since, index));
        due.truncate(places);
        for &(since, index, why) in &due {
            let waited = now.saturating_duration_since(since).as_millis() as u64;
            carried
                .released
                .push((self.leases[index].session.clone(), why, waited));
        }
        let mut gone: Vec<usize> = due.iter().map(|&(_, index, _)| index).collect();
        gone.sort_unstable_by_key(|&index| Reverse(index));
        for index in gone {
            self.leases.remove(index);
        }
        self.leased.released += due.len() as u64;
    }

    /// With `host_lease_room`: `lease_booked` for a request that is booked on prefill worker
    /// `worker`. It differs from the booking without the parameter in two things.
    ///
    /// The releases that are due on the worker are chosen before the request's own lease
    /// is looked at, and no longer after it, with one of the hint's actions kept for the
    /// request's `cpu.retain` as before: a lease whose release this booking carries holds
    /// nothing any more that the request's prompt would have to fit beside.
    ///
    /// And a request that says `false` asks for its session's lease only if its prompt
    /// fits the worker's host tier beside the prompts that leases were asked for there,
    /// by the rule that the parameter names (`by_worth`, `by_book`). If it does not, the
    /// booking carries no `cpu.retain`, no lease is remembered for the request, and its
    /// hop is marked so that its decode booking remembers none either. The tier would
    /// have taken the lease and made the room by dropping leased blocks, the request's
    /// own among them. The booking still counts as one of the session's lease requests
    /// for `host_lease_ttl_auto`: the gap to the session's next request is the same
    /// whether or not the tier was asked.
    ///
    /// While the tier's size is not known (`host_room`), every such request asks as it
    /// does without the parameter.
    ///
    /// With the rule `"worth"` every booking here also ends lease requests
    /// (`requests_end`), and a request that says `false` opens its session's anew, with
    /// `cpu.retain` or without it. With the rule `"book"` the gap since the session last
    /// asked here is counted also without `host_lease_ttl_auto`: the rule reads the gaps,
    /// and the lease time then stays the configured one.
    #[allow(clippy::too_many_arguments)]
    fn lease_roomed(
        &mut self,
        config: &Config,
        rule: RoomRule,
        worker: usize,
        words: Option<Words<'_>>,
        request_id: &str,
        prompt: &[u64],
        room: usize,
        now: Instant,
    ) -> Carried {
        let mut carried = Carried::default();
        // From here to its decode booking the request is in its hop, for its session.
        if let Some(hop) = self.hops.get_mut(request_id) {
            hop.session = words.map(|words| words.session.to_owned());
        }
        if rule == RoomRule::Worth {
            self.booked_first(request_id);
        }
        if let Some(Words { session, last, .. }) = words {
            let mut kept = 0;
            let of_session = |lease: &&mut Lease| lease.session == session;
            for lease in self.leases.iter_mut().filter(of_session) {
                lease.seen = now;
                if lease.worker == worker {
                    // The session is here again, so its lease counts again.
                    lease.yielding = None;
                }
                if lease.worker == worker || last == Some(false) {
                    kept += u64::from(lease.due.take().is_some());
                }
            }
            self.leased.kept += kept;
        }
        // A prompt without a full block has nothing for a lease to hold.
        let asks =
            words.filter(|words| words.last == Some(false) && !prompt.is_empty() && room > 0);
        let places = room - usize::from(asks.is_some());
        let places = places.min(MAX_RELEASES_PER_BOOKING);
        self.releases_due(worker, places, now, &mut carried);
        let places = places - carried.released.len();
        if rule == RoomRule::Worth {
            let session = words.map(|words| words.session);
            self.requests_end(worker, session, &carried.released, now);
        }
        if let Some(Words { session, .. }) = asks {
            // The gap since the session last asked here is counted before the time is
            // worked out, so that a renewal carries the newest figure.
            if config.host_lease_ttl_auto || rule == RoomRule::Book {
                self.workers[worker].gaps.asks(session, now);
            }
            let ttl = self.lease_time(config, worker);
            let asked = (session, prompt, ttl);
            let fits = match rule {
                RoomRule::Worth => self.by_worth(config, worker, asked, places, now, &mut carried),
                RoomRule::Book => self.by_book(config, worker, asked, places, now, &mut carried),
            };
            match fits {
                Ok(()) => {
                    let (index, renewed) = self.lease_of(session, worker, prompt, ttl, now);
                    self.leases[index].asking = Some(request_id.to_owned());
                    self.leased.asked += 1;
                    self.leased.renewed += u64::from(renewed);
                    carried.asked = Some(renewed);
                    carried.ttl = ttl;
                }
                Err(withheld) => {
                    if let Some(hop) = self.hops.get_mut(request_id) {
                        hop.withheld = true;
                    }
                    self.leased.withheld += 1;
                    carried.withheld = Some(withheld);
                    // With the rule `"worth"`: what the session's lease here holds is an
                    // earlier prompt, and its release becomes due when this request ends.
                    let held =
                        |lease: &&mut Lease| lease.session == session && lease.worker == worker;
                    if rule == RoomRule::Worth
                        && let Some(lease) = self.leases.iter_mut().find(held)
                    {
                        lease.yielding = Some(request_id.to_owned());
                    }
                }
            }
            if rule == RoomRule::Worth {
                self.workers[worker].requests.asks(session, now, now + ttl);
            }
        }
        for (_, why, _) in &carried.released {
            match why {
                Due::Ended => self.leased.ended += 1,
                Due::Served => self.leased.served += 1,
                Due::Room => self.leased.room += 1,
                Due::Away => self.leased.away += 1,
            }
        }
        carried
    }

    /// With `host_lease_room` `"worth"`: the lease requests that a booking on prefill worker
    /// `worker` ends, each one more that is known of how leases are used there. `released`
    /// are the releases that the booking carries because they were due, and `session` is
    /// the booked request's, if it has one.
    ///
    /// A lease that is released because its session is over, or because its turn has come
    /// and announced no other, ends its session's lease request unused, after the time it
    /// was open. One that is released to make room does not: its session may still come
    /// back, and that says of the lease what it would have said had the lease stayed. A
    /// lease request of another session whose time is over ends unused, after the time
    /// its lease lasted. And the booked session's own ends in a use, after the time since
    /// it asked, whatever this request says and also when its time was over already: the
    /// session did come back, and `Requests::chance` counts a use only where it falls
    /// within the lease's time.
    fn requests_end(
        &mut self,
        worker: usize,
        session: Option<&str>,
        released: &[(String, Due, u64)],
        now: Instant,
    ) {
        let requests = &mut self.workers[worker].requests;
        for (gone, why, _) in released {
            if matches!(why, Due::Ended | Due::Served) {
                requests.close(gone, now, false);
            }
        }
        let over = |open: &&Open| open.until <= now && Some(open.session.as_str()) != session;
        let over: Vec<(String, Instant)> = requests
            .open
            .iter()
            .filter(over)
            .map(|open| (open.session.clone(), open.until))
            .collect();
        for (other, until) in over {
            requests.close(&other, until, false);
        }
        if let Some(session) = session {
            requests.close(session, now, true);
        }
    }

    /// With `host_lease_room` `"worth"`: whether a request of `session` that announces a
    /// next turn carries `cpu.retain` on prefill worker `worker`: `asked` is its session,
    /// its prompt and the time its lease would get. `places` are the releases that the
    /// booking can still carry. `Err` says why it carries none.
    ///
    /// The prompt is counted beside the prompts of the leases that other sessions hold on
    /// the worker, by distinct blocks, leaving out a lease whose release is due and one
    /// whose own session has just gone without `cpu.retain` (`Lease::yielding`): both are
    /// on their way out. If that fits the tier, the request asks as it does without the
    /// rule. If not, a lease is worth the blocks it is expected to save: its prompt's
    /// blocks multiplied by the chance that its session comes back while it lasts, read
    /// from how the worker's lease requests ended (`Requests::chance`): of those that were
    /// open for longer than this lease's session has been away, the share that ended in
    /// a use before this lease's time is over. The request's own worth is its prompt's
    /// blocks multiplied by that chance for a lease that is asked for now.
    ///
    /// The leases of least worth are released at this booking until the prompt fits, a
    /// lease that is older than every lease request that has ended before all others, and
    /// of two with the same worth the one whose session asked longer ago. Never a lease
    /// that a request in its hop has asked for, nor one whose session has any request in
    /// its hop on the worker: the tier applies a release when its carrier enters the
    /// engine, which cancels what the first asked for and takes the prompt from under the
    /// second. Nor a lease whose prompt a request that has arrived starts with.
    ///
    /// Nothing is released, and the request goes without `cpu.retain`, if the worker has
    /// shown fewer than `MIN_LEASE_REQUESTS` ended lease requests, if the next lease to
    /// give way is not worth less than the request, if no lease is left to give way, or
    /// if the booking has no place left for one more release.
    fn by_worth(
        &mut self,
        config: &Config,
        worker: usize,
        (session, prompt, ttl): (&str, &[u64], Duration),
        places: usize,
        now: Instant,
        carried: &mut Carried,
    ) -> Result<(), Withheld> {
        let (Some(room_blocks), _) = self.host_room(config, worker) else {
            return Ok(());
        };
        let mut book = Distinct::default();
        book.add(&prefixes(prompt));
        let mut beside = Vec::new();
        for (index, lease) in self.leases.iter_mut().enumerate() {
            let counts = lease.worker == worker && lease.session != session;
            if counts && lease.due.is_none() && lease.yielding.is_none() {
                book.add(lease.counted());
                beside.push(index);
            }
        }
        if book.blocks() <= room_blocks {
            return Ok(());
        }
        self.leased.over += 1;
        let requests = &self.workers[worker].requests;
        let mut withheld = Withheld {
            book_blocks: book.blocks(),
            room_blocks,
            observations: requests.ended.len(),
            worth: None,
            least_worth: None,
        };
        if requests.ended.len() < MIN_LEASE_REQUESTS {
            return Err(withheld);
        }
        let chance = requests.chance(Duration::ZERO, ttl);
        let newcomer = chance.unwrap_or(0.0) * prompt.len() as f64;
        withheld.worth = Some(newcomer);
        let on_worker = |hop: &&Hop| hop.worker.is_none_or(|on| on == worker);
        let hops = self.hops.values().filter(on_worker);
        let hopping: HashSet<&str> = hops.filter_map(|hop| hop.session.as_deref()).collect();
        // The leases that can give way: each with its worth, if it has one, how long ago
        // its session asked, and its place among the leases.
        let mut candidates: Vec<(Option<f64>, Duration, usize)> = Vec::new();
        for &index in &beside {
            let lease = &self.leases[index];
            let waited_for = lease.asking.is_some() || !lease.expected.is_empty();
            if waited_for || hopping.contains(lease.session.as_str()) {
                continue;
            }
            // A lease that was remembered again after its lease request had ended has
            // none: its session was last heard of when it was last booked.
            let asked = requests.asked(&lease.session).unwrap_or(lease.seen);
            let age = now.saturating_duration_since(asked);
            let left = lease.until.saturating_duration_since(now);
            let chance = requests.chance(age, left);
            let worth = chance.map(|chance| chance * lease.prompt.len() as f64);
            candidates.push((worth, age, index));
        }
        candidates.sort_by(|one, other| {
            let older_first = other.1.cmp(&one.1);
            match (one.0, other.0) {
                (None, None) => older_first,
                (None, Some(_)) => std::cmp::Ordering::Less,
                (Some(_), None) => std::cmp::Ordering::Greater,
                (Some(worth), Some(than)) => worth.total_cmp(&than).then(older_first),
            }
        });
        let worths = candidates.iter().filter_map(|candidate| candidate.0);
        withheld.least_worth = worths.min_by(f64::total_cmp);
        let mut taken = 0;
        for &(worth, _, index) in &candidates {
            if book.blocks() <= room_blocks {
                break;
            }
            if taken >= places || worth.is_some_and(|worth| worth >= newcomer) {
                return Err(withheld);
            }
            book.take(&self.leases[index].prefixes);
            taken += 1;
        }
        if book.blocks() > room_blocks {
            return Err(withheld);
        }
        let mut gone = Vec::new();
        for &(worth, age, index) in &candidates[..taken] {
            let session = self.leases[index].session.clone();
            carried.released.push((session, Due::Room, 0));
            carried.gone.push(Gone::Worth {
                worth,
                newcomer_worth: newcomer,
                age,
            });
            gone.push(index);
        }
        gone.sort_unstable_by_key(|&index| Reverse(index));
        for index in gone {
            self.leases.remove(index);
        }
        self.leased.released += taken as u64;
        Ok(())
    }

    /// With `host_lease_room` `"book"`: whether a request of a session that announces a next
    /// turn carries `cpu.retain` on prefill worker `worker`: `asked` is its session, its
    /// prompt and the time its lease would get. `places` are the releases that the booking
    /// can still carry. `Err` says why it carries none.
    ///
    /// The prompt is counted beside the prompt of every lease that is remembered on the
    /// worker, by distinct blocks: the other sessions', also those whose release is due
    /// and has not ridden, and the session's own, which holds what an earlier request of
    /// it left in the tier. A lease whose release this booking carries is gone already.
    ///
    /// If that does not fit, the leases of sessions that are away are released at this
    /// booking, the one whose session was last booked longest ago first, until the prompt
    /// fits or the booking has no place for one more release. A session is away when no
    /// request of it has been booked, on any worker and whatever it said, for longer
    /// than the 90th percentile of the gaps between a session's lease requests on this
    /// worker (`Gaps::p90`) multiplied by 1.25. Never a lease that a request in its hop
    /// has asked for, nor one whose session has any request in its hop on the worker:
    /// the tier applies a release when its carrier enters the engine. A lease that finds
    /// no place stays and still counts. The leases that went stay released if the prompt
    /// still does not fit. The request then carries no `cpu.retain`, and its session's
    /// lease, if it has one, is left as it is.
    ///
    /// Until the worker has shown `MIN_LEASE_GAPS` gaps, no session counts as away. And
    /// while the lease time of this booking is shorter than that percentile, so that a
    /// tenth of the returns or more come after their lease has ended, the rule stands
    /// aside: the request asks as it does without the rule.
    fn by_book(
        &mut self,
        config: &Config,
        worker: usize,
        (session, prompt, ttl): (&str, &[u64], Duration),
        places: usize,
        now: Instant,
        carried: &mut Carried,
    ) -> Result<(), Withheld> {
        let (Some(room_blocks), _) = self.host_room(config, worker) else {
            return Ok(());
        };
        let p90 = self.workers[worker].gaps.p90();
        if p90.is_some_and(|p90| ttl < p90) {
            self.leased.aside += 1;
            return Ok(());
        }
        let mut book = Distinct::default();
        book.add(&prefixes(prompt));
        let on_worker = |lease: &&mut Lease| lease.worker == worker;
        for lease in self.leases.iter_mut().filter(on_worker) {
            book.add(lease.counted());
        }
        if book.blocks() > room_blocks
            && let Some(p90) = p90
        {
            let limit = p90 + p90 / 4;
            let on_worker = |hop: &&Hop| hop.worker.is_none_or(|on| on == worker);
            let hops = self.hops.values().filter(on_worker);
            let hopping: HashSet<&str> = hops.filter_map(|hop| hop.session.as_deref()).collect();
            // The leases of the sessions that are away: when each session was last booked,
            // and the lease's place among the leases.
            let mut away: Vec<(Instant, usize)> = Vec::new();
            for (index, lease) in self.leases.iter().enumerate() {
                let other = lease.worker == worker && lease.session != session;
                let free = lease.asking.is_none() && !hopping.contains(lease.session.as_str());
                if other && free && now.saturating_duration_since(lease.seen) > limit {
                    away.push((lease.seen, index));
                }
            }
            away.sort_by_key(|&(seen, _)| seen);
            let mut gone = Vec::new();
            for &(seen, index) in away.iter().take(places) {
                if book.blocks() <= room_blocks {
                    break;
                }
                let lease = &self.leases[index];
                book.take(&lease.prefixes);
                carried.released.push((lease.session.clone(), Due::Away, 0));
                carried.gone.push(Gone::Away {
                    away: now.saturating_duration_since(seen),
                    limit,
                });
                gone.push(index);
            }
            self.leased.released += gone.len() as u64;
            gone.sort_unstable_by_key(|&index| Reverse(index));
            for index in gone {
                self.leases.remove(index);
            }
        }
        match book.blocks() <= room_blocks {
            true => Ok(()),
            false => Err(Withheld {
                book_blocks: book.blocks(),
                room_blocks,
                observations: 0,
                worth: None,
                least_worth: None,
            }),
        }
    }

    /// With `host_lease_room` `"worth"`: the router asks what it should count as cached for
    /// request `request_id`, whose prompt is `prompt`, so the request has arrived and is
    /// about to be placed. Every lease whose prompt it starts with expects it from now
    /// on: it may be the turn that the lease is held for. The query names no session, and
    /// a router asks only where its rule for prefilling a turn on its decode worker needs
    /// the answer: one that never asks leaves every lease without an expected request.
    fn arrives(&mut self, request_id: &str, prompt: &[u64], now: Instant) {
        if request_id.is_empty() {
            return;
        }
        let known = |(arrived, _): &&mut (String, Instant)| arrived == request_id;
        match self.arrived.iter_mut().find(known) {
            Some((_, at)) => *at = now,
            None => self.arrived.push_back((request_id.to_owned(), now)),
        }
        while self.arrived.len() > MAX_OPEN_REQUESTS {
            if let Some((oldest, _)) = self.arrived.pop_front() {
                self.unexpected(&oldest);
            }
        }
        for lease in &mut self.leases {
            let expected = lease.expected.iter().any(|waiting| waiting == request_id);
            if !expected && prompt.starts_with(&lease.prompt) {
                lease.expected.push(request_id.to_owned());
            }
        }
    }

    /// With `host_lease_room` `"worth"`: a booking of request `request_id`. If it had
    /// arrived, this is its first, and no lease expects it any longer.
    fn booked_first(&mut self, request_id: &str) {
        let arrived = |(arrived, _): &(String, Instant)| arrived == request_id;
        if let Some(index) = self.arrived.iter().position(arrived) {
            self.arrived.remove(index);
            self.unexpected(request_id);
        }
    }

    /// With `host_lease_room` `"worth"`: no lease expects request `request_id` any longer.
    fn unexpected(&mut self, request_id: &str) {
        for lease in &mut self.leases {
            lease.expected.retain(|waiting| waiting != request_id);
        }
    }

    /// With `host_lease`: how long a lease that a request booked on prefill worker `worker`
    /// asks for now is to last: `host_lease_ttl_ms` or five minutes, and with
    /// `host_lease_ttl_auto` what the gaps seen on that worker make of it.
    fn lease_time(&self, config: &Config, worker: usize) -> Duration {
        match config.host_lease_ttl_auto {
            true => self.workers[worker].gaps.ttl(config.lease_ttl()),
            false => config.lease_ttl(),
        }
    }

    /// With `host_lease`: the lease of `session` on prefill worker `worker`, for which a
    /// request with `prompt` has asked: its place among the leases, and whether it was
    /// remembered already. It lasts for `ttl` from `now` at least.
    fn lease_of(
        &mut self,
        session: &str,
        worker: usize,
        prompt: &[u64],
        ttl: Duration,
        now: Instant,
    ) -> (usize, bool) {
        let until = now + ttl;
        let found = self
            .leases
            .iter()
            .position(|lease| lease.session == session && lease.worker == worker);
        if let Some(index) = found {
            let lease = &mut self.leases[index];
            // An earlier turn of the session that is booked late asks for the same lease.
            // The longer prompt stays the one that a later request is compared with.
            if !(lease.prompt.len() > prompt.len() && lease.prompt.starts_with(prompt)) {
                lease.prompt = prompt.to_vec();
                lease.prefixes.clear();
            }
            // The host tier extends a lease that is live and never shortens it.
            lease.until = lease.until.max(until);
            lease.ttl = ttl;
            return (index, true);
        }
        while self.leases.len() >= MAX_LEASES {
            let nearest = (0..self.leases.len()).min_by_key(|&index| self.leases[index].until);
            self.leases.remove(nearest.unwrap_or(0));
            self.leased.forgotten += 1;
        }
        self.leases.push(Lease {
            session: session.to_owned(),
            worker,
            prompt: prompt.to_vec(),
            until,
            ttl,
            asking: None,
            due: None,
            prefixes: Vec::new(),
            seen: now,
            yielding: None,
            expected: Vec::new(),
        });
        (self.leases.len() - 1, false)
    }

    /// With `host_lease`: the leases that are remembered and what became of all of them,
    /// for the `leases` line. Of the `live` ones, `asking` wait for the end of the prefill
    /// hop of the request that asked, and `due` for a request to carry their release.
    /// `asked` are the bookings that carried `cpu.retain`, `renewed` those of them that
    /// asked again for a lease that was remembered, `released` the leases whose
    /// `cpu.release` a booking carried, `kept` the releases that were taken back because
    /// the session sent again, `lapsed` the leases whose time was over, and `forgotten`
    /// those that went because too many were remembered.
    ///
    /// With `host_lease_ttl_auto` the line goes on with each prefill worker: `ttl_s`, the
    /// seconds that a lease asked for there now would get, and `gaps`, how many gaps
    /// between a session's lease requests that figure rests on, `LEASE_GAPS` at most.
    /// With fewer than `MIN_LEASE_GAPS` the figure is the configured time.
    fn lease_line(&self, config: &Config) -> Option<String> {
        if !config.host_lease {
            return None;
        }
        let count = |of: fn(&Lease) -> bool| self.leases.iter().filter(|lease| of(lease)).count();
        let l = &self.leased;
        let line = format!(
            "live {} asking {} due {} | asked {} renewed {} released {} kept {} lapsed {} \
             forgotten {}",
            self.leases.len(),
            count(|lease| lease.asking.is_some()),
            count(|lease| lease.due.is_some()),
            l.asked,
            l.renewed,
            l.released,
            l.kept,
            l.lapsed,
            l.forgotten,
        );
        // Only with `host_lease_ttl_auto`, so that the line of an arm without it is unchanged.
        if !config.host_lease_ttl_auto {
            return Some(self.rooms(config, line));
        }
        let prefill = |(_, named): &(&Worker, &WorkerConfig)| named.role == Role::Prefill;
        let times: Vec<String> = self
            .workers
            .iter()
            .zip(&config.workers)
            .filter(prefill)
            .map(|(worker, named)| {
                format!(
                    "{} ttl_s {} gaps {}",
                    named.name,
                    worker.gaps.ttl(config.lease_ttl()).as_secs_f64(),
                    worker.gaps.seen.len()
                )
            })
            .collect();
        Some(self.rooms(config, format!("{line} | {}", times.join(", "))))
    }

    /// The `leases` line with what `host_lease_room` did after it, only with that parameter,
    /// so that the line of an arm without it is unchanged. It names the rule. `withheld`
    /// are the bookings of requests that announced a next turn and carried no `cpu.retain`.
    ///
    /// With the rule `"worth"` it says first the leases that were released, by their
    /// reason, where `room` are those that gave way to a prompt or went with a request of
    /// their own session that was left without `cpu.retain`. `over` are the bookings whose
    /// prompt did not fit beside the leases that were there, with or without leases
    /// giving way to it. Then each prefill worker: `observations`, the ended lease
    /// requests that its chances are taken from, of the `LEASE_REQUESTS` it keeps, and
    /// `room_blocks`, the blocks its host tier holds, with where the figure is from
    /// (`host_room`), 0 while it is unknown.
    ///
    /// With the rule `"book"`: `away`, the leases released because their session was
    /// away, and `aside`, the bookings at which the rule stood aside. Then each prefill
    /// worker: `tier`, the blocks its host tier holds and where the figure is from;
    /// `book`, the distinct blocks of the prompts of the leases remembered there; and
    /// `p90_gap_s`, the seconds of the 90th percentile of its gaps, `-` while too few are
    /// known.
    fn rooms(&self, config: &Config, line: String) -> String {
        let Some(rule) = config.room_rule() else {
            return line;
        };
        let l = &self.leased;
        let prefill = |worker: &usize| config.workers[*worker].role == Role::Prefill;
        let tiers: Vec<String> = (0..self.workers.len())
            .filter(prefill)
            .map(|worker| {
                let (room, source) = self.host_room(config, worker);
                let (name, room) = (&config.workers[worker].name, room.unwrap_or(0));
                match rule {
                    RoomRule::Worth => format!(
                        "{name} observations {}/{LEASE_REQUESTS} room_blocks {room}({source})",
                        self.workers[worker].requests.ended.len()
                    ),
                    RoomRule::Book => {
                        let mut book = Distinct::default();
                        let here = |lease: &&Lease| lease.worker == worker;
                        for lease in self.leases.iter().filter(here) {
                            book.add(&prefixes(&lease.prompt));
                        }
                        let p90 = self.workers[worker].gaps.p90();
                        let p90 = p90.map(|gap| gap.as_secs_f64());
                        format!(
                            "{name} tier={room}({source}) book={} p90_gap_s={}",
                            book.blocks(),
                            shown(p90)
                        )
                    }
                }
            })
            .collect();
        let did = match rule {
            RoomRule::Worth => format!(
                "released {} (ended {} served {} room {}) withheld {} over {}",
                l.released, l.ended, l.served, l.room, l.withheld, l.over
            ),
            RoomRule::Book => format!("withheld {} away {} aside {}", l.withheld, l.away, l.aside),
        };
        format!("{line} | room {} {did} | {}", rule.name(), tiers.join(", "))
    }

    /// `drops_in` with the block sets built for this call.
    #[cfg(test)]
    fn drops(
        &mut self,
        config: &Config,
        worker: usize,
        budget: &mut usize,
        now: Instant,
        actions: &mut Transfers,
    ) {
        let sets = self.sets(now);
        self.drops_in(config, worker, budget, now, &sets, actions);
    }

    /// With `session_end` and `announce_one_copy`: the blocks `worker`'s pool should drop
    /// because of what a harness said. The blocks of ended prompts, the tail of a prompt
    /// before its head, and never one that a waiting, booked or announced request needs or
    /// that bookings of two sessions have covered. With `announce_one_copy`, in a decode
    /// pool, the blocks of announced prompts that a prefill pool holds as well, unless a
    /// waiting or booked request needs them, and not those of the announcement that a
    /// prefill pool would give up first for a request that is here: they would then be
    /// in no pool.
    ///
    /// No block is dropped here that a booking covered within `drop_grace_ms`: a request
    /// booked with no prefill hop reads its prefix from the pools after the booking, its
    /// own pool's or the one its fetch names.
    ///
    /// A decode pool has not been sent an invalidation before, and one is confirmed only
    /// with its engine's next step. So these drops take at most half of the actions the
    /// worker gets in this round, and at most half of `max_inflight_blocks`: they cannot
    /// keep a waiting request's prefix from being sent for.
    fn drops_in(
        &mut self,
        config: &Config,
        worker: usize,
        budget: &mut usize,
        now: Instant,
        sets: &Sets,
        actions: &mut Transfers,
    ) {
        if config.workers[worker].pool_blocks == 0 || self.announced.is_empty() {
            return;
        }
        let mut share = *budget / 2;
        let dropping = self.transfers.values();
        let dropping = dropping.filter(|transfer| transfer.kind == Kind::Invalidate).count();
        let limit = self
            .allowance(config, share)
            .min((config.max_inflight_blocks / 2).saturating_sub(dropping));
        if limit == 0 {
            return;
        }
        // In this pool, and not on its way somewhere.
        let here = |hash: &u64| {
            self.workers[worker]
                .held
                .get(hash)
                .is_some_and(|held| held & POOL != 0)
                && !self.transfers.contains_key(hash)
        };
        // A booking covered it a moment ago: its request may still have to read it.
        let grace = Duration::from_millis(config.drop_grace_ms);
        let fresh = |hash: &u64| {
            self.meta.get(hash).is_some_and(|meta| {
                meta.owner != NOBODY && now.saturating_duration_since(meta.last_use) < grace
            })
        };
        let mut seen = HashSet::new();
        let mut ended = Vec::new();
        // With `reuse_limit_header`: how many of them are a tail's, and for the tests which.
        let mut tails = 0;
        #[cfg(test)]
        let mut of_tails = Vec::new();
        if config.session_end && !sets.doomed.is_empty() {
            for entry in self.announced.iter().filter(|entry| !entry.kept(now)) {
                for hash in entry.spoken().iter().rev() {
                    if ended.len() < limit
                        && sets.doomed.contains(hash)
                        && here(hash)
                        && !sets.needed.contains(hash)
                        && !fresh(hash)
                        && seen.insert(*hash)
                    {
                        ended.push(*hash);
                        if entry.tail() {
                            tails += 1;
                            #[cfg(test)]
                            of_tails.push(*hash);
                        }
                    }
                }
            }
        }
        self.heard.tail_dropped_blocks += tails;
        #[cfg(test)]
        self.harness_tail_dropped.extend(of_tails);
        let mut copies = Vec::new();
        if config.announce_one_copy && config.workers[worker].role == Role::Decode {
            let elsewhere = |hash: &u64| {
                (0..self.workers.len()).any(|peer| {
                    config.workers[peer].role == Role::Prefill && self.in_pool(peer, hash)
                })
            };
            // The announcement a prefill pool would give up first for a request that is
            // here, as `make_room` picks it. Its blocks keep their second copy.
            let first = self
                .giving_way(now)
                .find(|entry| entry.live() && entry.chain.iter().any(|hash| elsewhere(hash)));
            let next: HashSet<u64> = first
                .map(|entry| entry.chain.iter().copied().collect())
                .unwrap_or_default();
            // Not the copy of a prompt whose next turn stays on the decode worker.
            let announced = self.announced.iter();
            for entry in announced.filter(|entry| entry.live() && !entry.local()) {
                for hash in &entry.chain {
                    if ended.len() + copies.len() < limit
                        && here(hash)
                        && !sets.needed.contains(hash)
                        && !fresh(hash)
                        && !next.contains(hash)
                        && elsewhere(hash)
                        && seen.insert(*hash)
                    {
                        copies.push(*hash);
                    }
                }
            }
        }
        self.heard.ended_blocks += ended.len() as u64;
        self.heard.copy_blocks += copies.len() as u64;
        ended.extend(copies);
        #[cfg(test)]
        self.harness_dropped.extend(ended.iter().copied());
        let before = share;
        self.send(
            config,
            (Kind::Invalidate, worker, worker),
            ended,
            &mut share,
            now,
            actions,
        );
        *budget -= before - share;
    }

    /// With `no_retain`: the blocks `worker` should not store in its pool now. They are the
    /// known blocks of the ended prompts that were heard at a booking on it. Not a block
    /// that a waiting or booked request needs, that an announced prompt names, whatever
    /// its aim, or that bookings of two sessions have covered: a mark there would keep the
    /// worker from storing a block that somebody will ask for.
    ///
    /// An ended prompt is named from its booking on, also while `drop_grace_ms` keeps its
    /// blocks from being dropped: a mark removes nothing, and the turn's deposit comes
    /// within that time.
    fn unwanted(&self, config: &Config, worker: usize) -> HashSet<u64> {
        let named = |entry: &&Announced| entry.heard_on == Some(worker) && !entry.live();
        if config.workers[worker].pool_blocks == 0 || !self.announced.iter().any(|e| named(&e)) {
            return HashSet::new();
        }
        let needed = self.needed();
        let asked = self.announced.iter().filter(|entry| entry.live());
        let asked: HashSet<u64> = asked.flat_map(|entry| entry.chain.iter()).copied().collect();
        let shared = |hash: &u64| self.meta.get(hash).is_some_and(|meta| meta.shared);
        let named = self.announced.iter().filter(named);
        named
            .flat_map(|entry| entry.spoken().iter())
            .copied()
            .filter(|hash| !needed.contains(hash) && !asked.contains(hash) && !shared(hash))
            .collect()
    }

    /// With `no_retain`: what `worker` has to be told so that the blocks it does not store
    /// are the ones `unwanted` names: the marks to clear, then the marks to set, each in
    /// ascending order. They are recorded as told. Clearing comes first when one envelope
    /// cannot hold both: a mark that stays too long keeps a block out of the pool that
    /// somebody asks for, a mark that comes late only lets a block in that nobody does.
    fn remark(&mut self, config: &Config, worker: usize) -> Marks {
        if !config.no_retain {
            return Marks::default();
        }
        if self.workers[worker].marked.is_empty()
            && self.announced.iter().all(|entry| entry.live())
        {
            return Marks::default();
        }
        let wanted = self.unwanted(config, worker);
        let marked = &mut self.workers[worker].marked;
        let mut clear: Vec<u64> = marked.difference(&wanted).copied().collect();
        let mut set: Vec<u64> = wanted.difference(marked).copied().collect();
        clear.sort_unstable();
        set.sort_unstable();
        clear.truncate(MAX_ENVELOPE_BLOCKS);
        let room = MAX_MARKED.saturating_sub(marked.len() - clear.len());
        set.truncate(room.min(MAX_ENVELOPE_BLOCKS - clear.len()));
        for hash in &clear {
            marked.remove(hash);
        }
        marked.extend(set.iter().copied());
        self.heard.cleared_blocks += clear.len() as u64;
        self.heard.marked_blocks += set.len() as u64;
        #[cfg(test)]
        self.harness_marked.extend(set.iter().copied());
        Marks { clear, set }
    }

    /// Take back the marks of an envelope that `worker`'s socket refused, as if they had
    /// not been planned, so that the next round plans them again.
    fn unmark(&mut self, worker: usize, marks: &Marks) {
        let marked = &mut self.workers[worker].marked;
        for hash in &marks.set {
            marked.remove(hash);
        }
        marked.extend(marks.clear.iter().copied());
        let heard = &mut self.heard;
        heard.cleared_blocks = heard.cleared_blocks.saturating_sub(marks.clear.len() as u64);
        heard.marked_blocks = heard.marked_blocks.saturating_sub(marks.set.len() as u64);
        heard.refused_mark_frames += 1;
    }

    /// The engine hashes of a prompt's leading blocks, as far as their ancestry is known.
    fn chain(&self, config: &Config, prompt: impl IntoIterator<Item = u64>) -> Vec<u64> {
        let mut chain = Vec::new();
        let mut parent = None;
        for local in prompt.into_iter().take(config.max_prefix_blocks) {
            let Some(&hash) = self.children.get(&(parent, local)) else {
                break;
            };
            chain.push(hash);
            parent = Some(hash);
        }
        chain
    }

    /// A booked request's prompt covers `chain` now, when the request has no agent session.
    #[cfg(test)]
    fn touch(&mut self, chain: &[u64], now: Instant) {
        self.touch_for(chain, ANONYMOUS, now);
    }

    /// The prompt of a request booked for `owner` covers `chain` now. A block that a
    /// booking for somebody else has covered before is from now on a shared one.
    fn touch_for(&mut self, chain: &[u64], owner: u64, now: Instant) {
        for (depth, &hash) in chain.iter().enumerate() {
            let shared = self.meta.get(&hash).is_some_and(|meta| {
                meta.shared || (meta.owner != NOBODY && meta.owner != owner)
            });
            self.meta.insert(
                hash,
                Meta {
                    last_use: now,
                    depth: depth as u32,
                    root: chain[0],
                    owner,
                    shared,
                },
            );
        }
    }

    /// Whether a move or an invalidation is taking `hash` out of `worker`'s pool. KVCR then
    /// refuses to serve the block from that worker, whatever else holds it there.
    fn leaving(&self, worker: usize, hash: &u64) -> bool {
        self.transfers
            .get(hash)
            .is_some_and(|transfer| transfer.kind != Kind::Prefetch && transfer.from == worker)
    }

    /// Whether a peer can fetch `hash` from `worker`.
    fn copyable(&self, worker: usize, hash: &u64) -> bool {
        self.workers[worker]
            .held
            .get(hash)
            .is_some_and(|tiers| tiers & COPYABLE != 0)
            && !self.leaving(worker, hash)
    }

    fn in_pool(&self, worker: usize, hash: &u64) -> bool {
        self.workers[worker]
            .held
            .get(hash)
            .is_some_and(|tiers| tiers & POOL != 0)
            && !self.leaving(worker, hash)
    }

    /// The blocks that requests waiting for, or in, their prefill hop need. With
    /// `release_promoted`, not those of a request whose prefix the engine has taken up, and
    /// with `prefetch_booked`, not those of a request whose decode booking is overdue.
    fn needed(&self) -> HashSet<u64> {
        let hops = self.hops.values().filter(|hop| !hop.taken);
        self.waiting
            .iter()
            .flat_map(|waiting| waiting.chain.iter())
            .chain(hops.flat_map(|hop| hop.chain.iter()))
            .copied()
            .collect()
    }

    /// Whether a request that runs on prefill worker `worker` will find `hash` there, so that
    /// it need not be prefetched. By default any copy counts, the one on the GPU included.
    /// With `prefetch_over_gpu` only the copy in its pool counts: the GPU and the host
    /// tier drop theirs for the requests that run before this one. A block that a move has
    /// brought to its pool and that the pool has not reported yet is there as well.
    fn landed(&self, config: &Config, worker: usize, hash: &u64) -> bool {
        if self.arriving(config, worker, hash) {
            return true;
        }
        match config.prefetch_over_gpu {
            true => self.in_pool(worker, hash),
            false => self.workers[worker].held.contains_key(hash),
        }
    }

    /// With `prefetch_over_gpu` or `prefetch_booked`: whether a move has put `hash` into
    /// `worker`'s pool and that pool has not reported it yet. Those two switches keep the
    /// prefill pool full, so a slot that is counted free by mistake is filled at once, and
    /// KVCR then makes the room by dropping a prefix that is needed. Without them the plugin
    /// decides as it did before them, and does not look.
    fn arriving(&self, config: &Config, worker: usize, hash: &u64) -> bool {
        (config.prefetch_over_gpu || config.prefetch_booked)
            && self.landing.get(hash).is_some_and(|(to, _)| *to == worker)
    }

    /// How many leading blocks of `chain` `worker` would not have to compute, when it can fetch
    /// from `peer`; how many of those it holds itself; and how many of its own it holds only
    /// in its host tier and `peer` could not send again. An engine uses its GPU cache only for
    /// the blocks at the head of the prompt, then its host memory or a fetch, and its lookup
    /// stops at the first block it can get from neither.
    fn plan(&self, worker: usize, peer: Option<usize>, chain: &[u64]) -> (usize, usize, usize) {
        let (mut reach, mut own, mut exposed) = (0, 0, 0);
        let mut gpu_head = true;
        for hash in chain {
            let mut held = self.workers[worker].held.get(hash).copied().unwrap_or(0);
            if self.leaving(worker, hash) {
                held &= !POOL;
            }
            gpu_head &= held & GPU != 0;
            let offered = peer.is_some_and(|peer| self.copyable(peer, hash));
            if gpu_head || held & COPYABLE != 0 {
                own += 1;
                if !gpu_head && held & POOL == 0 && !offered {
                    exposed += 1;
                }
            } else if !offered {
                break;
            }
            reach += 1;
        }
        (reach, own, exposed)
    }

    /// Whether a fetch that adds `added` blocks is worth attaching to a request whose worker
    /// holds `exposed` blocks of the prefix only in its host tier, of which the peer has no
    /// copy. The request waits for the fetch without holding on to its own copies, and the host
    /// tier may drop them meanwhile, so the fetch must bring at least as much as it puts at
    /// risk. A block in the worker's pool can be read again, and one the peer holds too is
    /// named in the fetch and comes back with it.
    fn worth_fetching(config: &Config, added: usize, exposed: usize) -> bool {
        added >= config.min_fetch_blocks.max(exposed).max(1)
    }

    /// The peer `worker` should fetch `chain` from, with how far the prefix then reaches and
    /// how much of it `worker` holds itself. KVCR takes one source per request, so it is the
    /// peer that adds the most. Among peers that add about as much, a pool is preferred, then a
    /// decode worker's host tier, then the prefill worker's: a host tier is served through its
    /// engine's thread, and a prefill engine's steps are long.
    fn best_fetch(
        &self,
        config: &Config,
        worker: usize,
        chain: &[u64],
    ) -> Option<(usize, usize, usize)> {
        let offers: Vec<(usize, usize, usize)> = (0..self.workers.len())
            .filter(|&peer| peer != worker)
            .filter_map(|peer| {
                let (reach, own, exposed) = self.plan(worker, Some(peer), chain);
                Self::worth_fetching(config, reach - own, exposed).then_some((peer, reach, own))
            })
            .collect();
        let most = offers.iter().map(|&(_, reach, own)| reach - own).max()?;
        let source = |&(peer, reach, _): &(usize, usize, usize)| {
            let named = || chain[..reach].iter().filter(|hash| self.copyable(peer, hash));
            match config.workers[peer].role {
                _ if named().all(|hash| self.in_pool(peer, hash)) => 2,
                Role::Decode => 1,
                Role::Prefill => 0,
            }
        };
        offers
            .into_iter()
            .filter(|&(_, reach, own)| reach - own + config.min_fetch_blocks.max(1) > most)
            // The first of equals, so the choice does not depend on iteration order.
            .max_by_key(|offer| (source(offer), offer.1 - offer.2, Reverse(offer.0)))
    }

    /// The peer a request booked on `worker` should fetch from, the blocks to name in prompt
    /// order, and how many of them `worker` lacks. Blocks the worker holds are named as well: if
    /// it drops one while the request waits, the engine can still get it.
    fn fetch(
        &mut self,
        config: &Config,
        worker: usize,
        chain: &[u64],
    ) -> Option<(usize, Vec<u64>, usize)> {
        let Some((peer, reach, own)) = self.best_fetch(config, worker, chain) else {
            return self.insurance(config, worker, chain);
        };
        self.counters.fetch_hints += 1;
        self.counters.fetch_blocks += (reach - own) as u64;
        let named = chain[..reach]
            .iter()
            .copied()
            .filter(|hash| self.copyable(peer, hash))
            .collect();
        Some((peer, named, reach - own))
    }

    /// For a worker whose booking gets no fetch of its own: the peer holding most of the prefix
    /// the worker could then reuse, and those blocks, to name in case the worker drops its own
    /// copies before the request runs. The worker's copy on its GPU is the first to go while
    /// the request waits behind others in the engine, and its host tier is next. A few blocks
    /// the peer could add, too few to be worth a fetch by themselves, come along.
    fn insurance(
        &mut self,
        config: &Config,
        worker: usize,
        chain: &[u64],
    ) -> Option<(usize, Vec<u64>, usize)> {
        if !config.insure {
            return None;
        }
        let (peer, reach, own, blocks) = (0..self.workers.len())
            .filter(|&peer| peer != worker)
            .map(|peer| {
                let (reach, own, _) = self.plan(worker, Some(peer), chain);
                let blocks = chain[..reach]
                    .iter()
                    .filter(|hash| self.copyable(peer, hash))
                    .count();
                (peer, reach, own, blocks)
            })
            // A decode worker before a prefill worker, then the first of equals.
            .max_by_key(|&(peer, _, _, blocks)| {
                (
                    blocks,
                    config.workers[peer].role == Role::Decode,
                    Reverse(peer),
                )
            })?;
        if blocks < config.min_fetch_blocks.max(1) {
            return None;
        }
        self.counters.insure_hints += 1;
        self.counters.fetch_blocks += (reach - own) as u64;
        let named = chain[..reach]
            .iter()
            .copied()
            .filter(|hash| self.copyable(peer, hash))
            .collect();
        Some((peer, named, reach - own))
    }

    /// The configured decode worker the router calls `router_id`.
    fn decode_worker(&self, config: &Config, router_id: u64) -> Option<usize> {
        let decode = |worker: &usize| config.workers[*worker].role == Role::Decode;
        let known = (0..self.workers.len())
            .filter(decode)
            .find(|&worker| self.workers[worker].router_id == Some(router_id));
        // Until its first booking the only decode worker cannot be mistaken for another.
        known.or_else(|| {
            let mut all = (0..self.workers.len()).filter(decode);
            let only = all.next()?;
            all.next().is_none().then_some(only)
        })
    }

    /// How many leading blocks of `chain` `worker` would not have to compute: what it holds,
    /// its own KVCR pool included, and what the fetch its booking will carry brings.
    fn reach(&self, config: &Config, worker: usize, chain: &[u64]) -> usize {
        let own = self.plan(worker, None, chain).0;
        self.best_fetch(config, worker, chain)
            .map_or(own, |(_, fetched, _)| own.max(fetched))
    }

    /// What the router should count as cached for a request it is about to place. For the decode
    /// worker it previewed: tokens past the router's own figure that this worker would not
    /// have to compute, because they are in its KVCR pool, which the router's index does not
    /// hold, or come with the fetch its booking will carry. For the prefill worker: the same
    /// count over the whole prompt. Also notes a request that will take the prefill hop.
    fn credit(
        &mut self,
        config: &Config,
        query: &PeerCacheQuery<'_>,
        now: Instant,
    ) -> PeerCacheCredit {
        // With `host_lease_room` `"worth"`: the request has arrived, and the leases whose
        // prompt it starts with are told to expect it.
        if config.room_rule() == Some(RoomRule::Worth) {
            self.arrives(query.request_id, query.block_hashes, now);
        }
        let chain = self.chain(config, query.block_hashes.iter().copied());
        // The router does not say which prefill worker will run the request, so the least any
        // of them could reuse.
        let prefill = (0..self.workers.len())
            .filter(|&worker| config.workers[worker].role == Role::Prefill)
            .map(|worker| self.reach(config, worker, &chain))
            .min()
            .unwrap_or(0);
        let mut credit = PeerCacheCredit {
            decode_tokens: 0,
            prefill_cached_tokens: (prefill * config.block_size).min(query.prompt_tokens),
        };
        let Some(worker) = self.decode_worker(config, query.worker_id) else {
            return credit;
        };
        // Without a pool, what the decode worker holds itself is the router's to count.
        let reach = match config.workers[worker].pool_blocks {
            0 => self
                .best_fetch(config, worker, &chain)
                .map_or(0, |(_, fetched, _)| fetched),
            _ => self.reach(config, worker, &chain),
        };
        credit.decode_tokens = (reach * config.block_size).saturating_sub(query.cached_tokens);
        if credit.decode_tokens > 0 {
            self.counters.credits += 1;
            self.counters.credit_blocks += (credit.decode_tokens / config.block_size) as u64;
        }
        if let Some(threshold) = config.local_prefill_tokens {
            let cached = (query.cached_tokens + credit.decode_tokens).min(query.prompt_tokens);
            if query.prompt_tokens - cached >= threshold {
                // The prefill queue is told `prefill_cached_tokens` for this request, and a
                // shortest-first queue orders it by the prompt less the larger of that and
                // its own figure, floored at one token. Its own figure is the most any
                // prefill worker has cached, where the credit is the least any could reuse.
                // With one prefill worker the credit is the larger of the two.
                let own = (0..self.workers.len())
                    .filter(|&worker| config.workers[worker].role == Role::Prefill)
                    .map(|worker| self.plan(worker, None, &chain).0)
                    .max()
                    .unwrap_or(0);
                let own = (own * config.block_size).min(query.prompt_tokens);
                let cost = (query.prompt_tokens - credit.prefill_cached_tokens.max(own)).max(1);
                self.queued(query.request_id, chain, cost, now);
            }
        }
        credit
    }

    /// Remember a request that is going to wait for its prefill hop, when nothing is known of
    /// its place in the router's queue.
    #[cfg(test)]
    fn wait(&mut self, request_id: &str, chain: Vec<u64>, now: Instant) {
        self.queued(request_id, chain, 1, now);
    }

    /// Remember a request that is going to wait for its prefill hop, with the tokens a
    /// shortest-first router queue orders it by.
    fn queued(&mut self, request_id: &str, chain: Vec<u64>, cost: usize, now: Instant) {
        if request_id.is_empty()
            || chain.is_empty()
            || self
                .waiting
                .iter()
                .any(|waiting| waiting.request_id == request_id)
        {
            return;
        }
        self.counters.expected_hops += 1;
        self.waiting.push_back(Waiting {
            request_id: request_id.to_owned(),
            chain,
            at: now,
            cost,
        });
        while self.waiting.len() > MAX_OPEN_REQUESTS {
            self.waiting.pop_front();
        }
        // With `direct`, its prefix need not wait for the next round to be sent for.
        if let Some(sender) = &self.sender {
            sender.unpark();
        }
    }

    /// Remember a request booked on a prefill worker, and the prefix it needs there, until its
    /// decode booking, when neither the worker nor the rest of its prompt is known.
    #[cfg(test)]
    fn hop_started(&mut self, request_id: &str, chain: &[u64]) {
        self.hop_booked(request_id, chain, None, None, Instant::now());
    }

    /// Remember a request booked on prefill worker `worker` at `now`, and the prefix it needs
    /// there, until its decode booking. `next` is the block after that prefix in its prompt,
    /// as `children` keys it.
    fn hop_booked(
        &mut self,
        request_id: &str,
        chain: &[u64],
        worker: Option<usize>,
        next: Option<(Option<u64>, u64)>,
        now: Instant,
    ) {
        self.waiting
            .retain(|waiting| waiting.request_id != request_id);
        let hop = Hop {
            chain: chain.to_vec(),
            worker,
            next,
            // The prefix ends where the ancestry is no longer known, unless
            // `max_prefix_blocks` ended it first.
            cut: next.is_some_and(|next| self.children.contains_key(&next)),
            at: now,
            loaded: None,
            taken: false,
            withheld: false,
            session: None,
        };
        if request_id.is_empty() || self.hops.insert(request_id.to_owned(), hop).is_some() {
            return;
        }
        self.hop_order.push_back(request_id.to_owned());
        // A request that never reaches its decode booking is dropped here.
        while self.hop_order.len() > MAX_OPEN_REQUESTS {
            if let Some(oldest) = self.hop_order.pop_front() {
                self.hops.remove(&oldest);
            }
        }
    }

    /// Whether this decode booking follows a prefill hop. The prefill worker hands that
    /// request its KV, and the vLLM handler drops a hint on a handoff unless told otherwise.
    fn hop_finished(&mut self, request_id: &str) -> bool {
        if self.hops.remove(request_id).is_none() {
            return false;
        }
        self.hop_order.retain(|open| open != request_id);
        self.counters.decode_hops += 1;
        true
    }

    /// With `release_promoted`: `worker` has just reported that it stored `stored` on its GPU.
    /// A request booked on it whose prefix its engine has thereby taken up is marked, and its
    /// prefix is no longer kept in the pools or sent for.
    ///
    /// The sign is the block that follows the known prefix in the request's own prompt. An
    /// engine gives a GPU block its hash only for a request that has every block before it,
    /// and that hash covers the tokens of all of them, so this block is stored only by a
    /// request with this prefix and this next block, once its lookup is over and it computes.
    /// If the prompt has no full block after the prefix, the sign is the last block of the
    /// prefix, which the engine stores when it has loaded or computed it for a request that
    /// ends there or goes on.
    ///
    /// What is no sign: a block the worker held on its GPU before the booking, such as a
    /// prefix that was moved into its pool while its GPU still had it, because only stores
    /// reported after the booking are looked at and the engine reports none for a block it
    /// still has. A store in its host tier: a block read from the pool is staged there and
    /// may be dropped again before the GPU has it, and the engine then asks the pool again.
    /// An earlier block of the prefix, or its last block when the prompt goes on: another
    /// request that shares that much stores them too. A store on any other worker. The
    /// block after a prefix that `max_prefix_blocks` cut short: it was known before the
    /// booking, so any request that shares it stores it again once the GPU has dropped it.
    /// The prefix of such a request is kept until its decode booking.
    ///
    /// One store is one request's. Of two open requests with the same prompt it releases
    /// the one booked first, and the other keeps the prefix until the block is stored again
    /// or its decode booking comes.
    ///
    /// The sign comes when the request starts to compute, which is later than the engine
    /// has the prefix. The `released` line says how long after the booking it came, and how
    /// long after the worker first reported the prefix's last block on its GPU.
    fn taken_up(&mut self, config: &Config, worker: usize, stored: &[u64], now: Instant) {
        // A request of which nothing was known keeps nothing.
        let open = |hop: &Hop| !hop.taken && !hop.chain.is_empty() && hop.worker == Some(worker);
        if !self.hops.values().any(open) {
            return;
        }
        let stored: HashSet<&u64> = stored.iter().collect();
        // The signs that have released a request in this event.
        let mut used = HashSet::new();
        // Oldest booking first.
        for request_id in &self.hop_order {
            let Some(hop) = self.hops.get_mut(request_id) else {
                continue;
            };
            if !open(hop) {
                continue;
            }
            if hop.loaded.is_none() && hop.chain.last().is_some_and(|last| stored.contains(last)) {
                hop.loaded = Some(now);
            }
            if hop.cut {
                continue;
            }
            let sign = match &hop.next {
                Some(next) => self.children.get(next),
                None => hop.chain.last(),
            };
            let Some(&sign) = sign.filter(|hash| stored.contains(hash)) else {
                continue;
            };
            if !used.insert(sign) {
                continue;
            }
            hop.taken = true;
            self.counters.released_hops += 1;
            let (since_booking, since_loaded) = hop.waited(now);
            let since_loaded = since_loaded.map_or_else(|| "-".to_string(), |ms| ms.to_string());
            tracing::info!(
                request_id = request_id.as_str(),
                booked = %config.workers[worker].name,
                prefix_blocks = hop.chain.len(),
                released = self.counters.released_hops,
                since_booking_ms = since_booking,
                since_loaded_ms = %since_loaded,
                "kvcr-peer-fetch released"
            );
        }
    }

    /// Free slots in a worker's pool, counting blocks on their way in.
    fn room(&self, config: &Config, worker: usize) -> usize {
        config.workers[worker]
            .pool_blocks
            .saturating_sub(self.workers[worker].pool + self.promised(config, worker))
    }

    /// `room` before it is cut off at nothing: below zero by the blocks on their way into
    /// the pool that it has no free slot for. Only `room_counts_drops` reads it.
    fn slack(&self, config: &Config, worker: usize) -> i64 {
        // A count that the signed one cannot hold stops at its largest value.
        let signed = |count: usize| i64::try_from(count).unwrap_or(i64::MAX);
        // The free slots are cut off at nothing first. A pool whose inventory shows more
        // blocks than it has slots is full and no fuller: its stores were reported before
        // the evictions that made their room. Only what it is promised puts it below zero.
        let pool = &config.workers[worker];
        let free = pool.pool_blocks.saturating_sub(self.workers[worker].pool);
        signed(free) - signed(self.promised(config, worker))
    }

    /// The blocks on their way into a worker's pool, which its inventory does not show yet.
    fn promised(&self, config: &Config, worker: usize) -> usize {
        // A block named in a move to this pool may be in it already: a copy the move only
        // drops at its source, or a block that has landed while the source's drop is not
        // confirmed. The older modes count it a second time. That is one block there and a whole
        // prompt with `spill_whole_prompts`, and with `direct` it is looked at every round,
        // so the new modes count it once.
        let once = config.direct || config.spill_whole_prompts;
        let here = |hash: &u64| {
            self.workers[worker]
                .held
                .get(hash)
                .is_some_and(|held| held & POOL != 0)
        };
        let incoming = self
            .transfers
            .iter()
            .filter(|(hash, transfer)| {
                transfer.kind != Kind::Invalidate && transfer.to == worker && !(once && here(hash))
            })
            .count();
        // And the moved blocks that are here already but not reported yet.
        let landing = self
            .landing
            .keys()
            .filter(|hash| self.arriving(config, worker, hash))
            .count();
        incoming + landing
    }

    /// With `direct`: the blocks `worker`'s pool has been told to drop and has not yet
    /// reported as dropped.
    fn freeing(&self, worker: usize) -> usize {
        self.transfers
            .values()
            .filter(|transfer| transfer.kind == Kind::Invalidate && transfer.from == worker)
            .count()
    }

    /// The slots of `worker`'s pool that blocks may be sent into now: its free slots. With
    /// `room_counts_drops`, also the slots that its invalidations in flight are freeing, less
    /// the blocks on their way in that its free slots do not cover.
    fn fillable(&self, config: &Config, worker: usize) -> usize {
        match config.room_counts_drops {
            true => {
                let free = self.slack(config, worker) + self.freeing(worker) as i64;
                usize::try_from(free).unwrap_or(0)
            }
            false => self.room(config, worker),
        }
    }

    /// How many blocks one more round of actions may name.
    fn allowance(&self, config: &Config, budget: usize) -> usize {
        (budget * config.max_blocks_per_action)
            .min(config.max_inflight_blocks.saturating_sub(self.transfers.len()))
    }

    /// Split `hashes` into actions and record them as in flight.
    fn send(
        &mut self,
        config: &Config,
        (kind, from, to): (Kind, usize, usize),
        hashes: Vec<u64>,
        budget: &mut usize,
        now: Instant,
        actions: &mut Transfers,
    ) {
        for chunk in hashes.chunks(config.max_blocks_per_action) {
            if *budget == 0 {
                return;
            }
            *budget -= 1;
            for &hash in chunk {
                self.transfers.insert(
                    hash,
                    Transfer {
                        at: now,
                        from,
                        to,
                        kind,
                    },
                );
            }
            match kind {
                Kind::Move => {
                    self.counters.move_hints += 1;
                    self.counters.moved_blocks += chunk.len() as u64;
                }
                Kind::Prefetch => {
                    self.counters.prefetch_hints += 1;
                    self.counters.prefetch_blocks += chunk.len() as u64;
                }
                Kind::Invalidate => {
                    self.counters.invalidate_hints += 1;
                    self.counters.invalidated_blocks += chunk.len() as u64;
                }
            }
            actions.push((kind, to, chunk.to_vec()));
        }
    }

    /// Take back the transfers of an envelope that `worker`'s socket refused, as if they had
    /// not been planned, so that the next round can plan them again.
    fn undo(&mut self, worker: usize, transfers: &Transfers) {
        self.counters.refused_sends += 1;
        for (kind, to, hashes) in transfers {
            for hash in hashes {
                if self.transfers.get(hash).is_some_and(|transfer| {
                    transfer.kind == *kind && transfer.from == worker && transfer.to == *to
                }) {
                    self.transfers.remove(hash);
                    self.counters.undone_blocks += 1;
                }
            }
            let duplicates = match kind {
                Kind::Move => hashes.iter().filter(|hash| self.in_pool(*to, hash)).count(),
                _ => 0,
            };
            let counters = &mut self.counters;
            counters.moved_duplicates = counters.moved_duplicates.saturating_sub(duplicates as u64);
            let (hints, blocks) = match kind {
                Kind::Move => (&mut counters.move_hints, &mut counters.moved_blocks),
                Kind::Prefetch => (&mut counters.prefetch_hints, &mut counters.prefetch_blocks),
                Kind::Invalidate => (
                    &mut counters.invalidate_hints,
                    &mut counters.invalidated_blocks,
                ),
            };
            *hints = hints.saturating_sub(1);
            *blocks = blocks.saturating_sub(hashes.len() as u64);
        }
    }

    /// The moves, prefetches and invalidations `worker` should act on now: what a booking on
    /// it carries, or with `direct` what one round sends it.
    fn plan_transfers(&mut self, config: &Config, worker: usize, now: Instant) -> Transfers {
        let mut transfers = Transfers::new();
        let mut budget = config.max_actions_per_booking;
        // What requests need and what a harness spoke of, once for all that follows. None
        // of it reads them for a worker without a pool.
        let plans = config.session_end
            || config.announce_one_copy
            || config.prefetch
            || config.pool_headroom_blocks > 0
            || config.spill;
        let sets = match plans && config.workers[worker].pool_blocks > 0 {
            true => self.sets(now),
            false => Sets::default(),
        };
        // First what a harness said nobody will ask for: the room it leaves is then there
        // for what follows. It takes at most half of the actions.
        if config.session_end || config.announce_one_copy {
            self.drops_in(config, worker, &mut budget, now, &sets, &mut transfers);
        }
        if config.prefetch || config.pool_headroom_blocks > 0 {
            self.make_room_in(config, worker, &mut budget, now, &sets, &mut transfers);
        }
        if config.prefetch {
            self.prefetches(config, worker, &mut budget, now, &mut transfers);
        }
        if config.spill {
            self.spill_in(config, worker, &mut budget, now, &sets, &mut transfers);
        }
        transfers
    }

    /// The prefill pool that prefetched prefixes go to: with several, the one with the most
    /// free room, and the first of equals. Not one whose worker takes no envelope. With
    /// `room_counts_drops` the room a pool is making counts, so that the pool that was told
    /// to drop blocks for a prefix is the one the prefix is sent to.
    fn prefetch_target(&self, config: &Config) -> Option<usize> {
        (0..self.workers.len())
            .filter(|&worker| {
                config.workers[worker].role == Role::Prefill
                    && config.workers[worker].pool_blocks > 0
                    && !self.workers[worker].refusing
            })
            .max_by_key(|&worker| (self.fillable(config, worker), Reverse(worker)))
    }

    /// Blocks in `source`'s pool that requests waiting for their prefill hop will need on a
    /// prefill worker, oldest request first and in prompt order, as far as the target pool has
    /// free slots. With `prefetch_queue_order` the request with the fewest tokens to compute
    /// comes first, as in a shortest-first router queue. With `prefetch_booked`, before them
    /// what the requests already booked on a prefill worker need in that worker's pool, in
    /// the order they were booked: its engine runs them in that order, ahead of any request
    /// that still waits. The pools are sent for in the order their first block was picked.
    /// With `announce_ttl_ms`, after all of them the prompts a harness said will be
    /// continued, oldest announcement first: no request is here for them yet. Those are
    /// copied (`kv.prefetch`) also with `prefetch_moves`. A request's prefix can be moved
    /// because its request is known to run on a prefill worker. Of an announced prompt the
    /// plugin knows neither where the next turn will run, and the router prefills a turn
    /// with little that is new on its decode worker, nor whether the turn that announced it
    /// has read it yet. The decode pool's copy stays until KVCR evicts it, or until
    /// `announce_one_copy` drops it.
    ///
    /// With `next_turn_header`, a prompt whose next turn the harness said stays on the
    /// decode worker is not sent for at all. With `announce_moves`, one whose next turn it
    /// said takes the prefill hop is moved (`kv.move`), since then both of those doubts are
    /// answered: the harness has said where the next turn runs, and a block that a booking
    /// covered within `drop_grace_ms`, which the announcing turn may still be reading, is
    /// left for a later round with every block behind it: a prompt is moved head first or
    /// not yet, since its tail is of no use in the prefill pool without its head. A block
    /// that bookings of two sessions have covered is copied also then: the harness spoke
    /// for one of them, and the other's next request may start with the block on the
    /// decode worker.
    fn prefetches(
        &mut self,
        config: &Config,
        source: usize,
        budget: &mut usize,
        now: Instant,
        actions: &mut Transfers,
    ) {
        if config.workers[source].role != Role::Decode || config.workers[source].pool_blocks == 0 {
            return;
        }
        let prefills: Vec<usize> = (0..self.workers.len())
            .filter(|&worker| config.workers[worker].role == Role::Prefill)
            .collect();
        let moved = match config.prefetch_moves {
            true => Kind::Move,
            false => Kind::Prefetch,
        };
        // Each prefix in the order it is served, with the pool it goes to, for a booked
        // request the prefill worker it runs on, and the kind of action that sends it.
        let mut prefixes: Vec<(usize, Option<usize>, &[u64], Kind)> = Vec::new();
        if config.prefetch_booked {
            for hop in self.hop_order.iter().filter_map(|id| self.hops.get(id)) {
                // Not once the engine has taken the prefix up, and as for a waiting prefix
                // not into a pool whose worker takes no envelope.
                let pool = hop.worker.filter(|&worker| {
                    !hop.taken
                        && config.workers[worker].pool_blocks > 0
                        && !self.workers[worker].refusing
                });
                if let Some(worker) = pool {
                    prefixes.push((worker, Some(worker), &hop.chain, moved));
                }
            }
        }
        let target = self.prefetch_target(config);
        if let Some(target) = target {
            let mut waiting: Vec<&Waiting> = self.waiting.iter().collect();
            if config.prefetch_queue_order {
                // Requests that cost the same stay in the order they arrived, as in the queue.
                waiting.sort_by_key(|waiting| waiting.cost);
            }
            let waiting = waiting.into_iter();
            let waiting = waiting.map(|waiting| (target, None, waiting.chain.as_slice(), moved));
            prefixes.extend(waiting);
        }
        // From here on the prefixes are announced prompts, with no request here yet. Like a
        // waiting request's, one may run on any prefill worker when its request comes.
        let requests = prefixes.len();
        if let Some(target) = target {
            // Last those whose own request is in its prefill hop: that request has its
            // prefix, or is sent it above, and the turn after it is far away.
            for hopping in [false, true] {
                // Not a prompt whose next turn stays on the decode worker.
                let live = self.announced.iter();
                let live = live.filter(|entry| entry.live() && !entry.local());
                let announced = live.filter(|entry| entry.hopping == hopping);
                prefixes.extend(announced.map(|entry| {
                    let kind = match config.announce_moves && entry.aim == Aim::Hop {
                        true => Kind::Move,
                        false => Kind::Prefetch,
                    };
                    (target, None, entry.chain.as_slice(), kind)
                }));
            }
        }
        // Only into free slots: KVCR would make room by dropping the oldest prefix there, and
        // what leaves that pool is decided in `make_room`. With `room_counts_drops`, also
        // into the slots that `make_room` is freeing: the drop runs when the pool's KVCR
        // takes it, and only the event that reports it waits for the engine.
        let mut rooms: HashMap<usize, usize> = HashMap::new();
        let mut left = self.allowance(config, *budget);
        // The blocks for each pool, the pools in the order they were first picked for. One
        // action names blocks for one pool, so with several pools the actions may run out
        // before the blocks do: a block is picked only if an action is left to name it in,
        // or a later prefix would be sent for in the place of an earlier one. An action is
        // also of one kind, and an announced prompt is copied where a request's prefix is
        // moved.
        let mut picked: Vec<((usize, Kind), Vec<u64>)> = Vec::new();
        let mut spare = *budget;
        let mut seen = HashSet::new();
        // How many of the picked blocks are an announced prompt's.
        let mut announced = 0;
        // With `announce_moves`: the announced blocks picked for a move. A block that a
        // booking covered a moment ago is not among them.
        let mut announced_moves: Vec<u64> = Vec::new();
        let grace = Duration::from_millis(config.drop_grace_ms);
        let fresh = |hash: &u64| {
            self.meta.get(hash).is_some_and(|meta| {
                meta.owner != NOBODY && now.saturating_duration_since(meta.last_use) < grace
            })
        };
        let shared = |hash: &u64| self.meta.get(hash).is_some_and(|meta| meta.shared);
        for (index, (target, booked_on, chain, kind)) in prefixes.into_iter().enumerate() {
            let announced_move = index >= requests && kind == Kind::Move;
            // A waiting request may run on any prefill worker.
            let runs_on = match &booked_on {
                Some(worker) => std::slice::from_ref(worker),
                None => prefills.as_slice(),
            };
            let room = rooms
                .entry(target)
                .or_insert_with(|| self.fillable(config, target));
            // An announced prompt leaves the headroom free. `make_room` would restore it by
            // dropping announced blocks, the ones that had just been copied in.
            let floor = match index < requests {
                true => 0,
                false => config.pool_headroom_blocks,
            };
            for hash in chain {
                if left == 0 || *room <= floor {
                    break;
                }
                // Of an announced prompt that is moved, a block that a second session has
                // booked is copied: that session did not say where its next turn runs.
                let kind = match announced_move && shared(hash) {
                    true => Kind::Prefetch,
                    false => kind,
                };
                let moves_announced = announced_move && kind == Kind::Move;
                // The turn that announced it may still be reading it from the decode pool.
                // The blocks behind it wait with it: the prompt is moved head first.
                if moves_announced && fresh(hash) {
                    break;
                }
                // A prefill worker has it, or it is on its way somewhere.
                if runs_on
                    .iter()
                    .any(|&worker| self.landed(config, worker, hash))
                    || self.transfers.contains_key(hash)
                    || !seen.insert(*hash)
                {
                    continue;
                }
                if self.in_pool(source, hash) {
                    let at = picked.iter().position(|(to, _)| *to == (target, kind));
                    let named = at.map_or(0, |at| picked[at].1.len());
                    if named % config.max_blocks_per_action == 0 {
                        // This block starts an action for its pool. If none is left, the
                        // rest of this prefix waits too: it goes to the same pool.
                        if spare == 0 {
                            seen.remove(hash);
                            break;
                        }
                        spare -= 1;
                    }
                    match at {
                        Some(at) => picked[at].1.push(*hash),
                        None => picked.push(((target, kind), vec![*hash])),
                    }
                    left -= 1;
                    *room -= 1;
                    announced += u64::from(index >= requests);
                    if moves_announced {
                        announced_moves.push(*hash);
                    }
                } else if config.prefetch_over_gpu
                    && runs_on
                        .iter()
                        .any(|&worker| self.workers[worker].held.contains_key(hash))
                {
                    // Not in its pool, but on its GPU or in its host tier for now: the blocks
                    // behind it are of use for as long as it stays there.
                    continue;
                } else if !(0..self.workers.len()).any(|worker| self.copyable(worker, hash)) {
                    // Nobody can supply this block, so the ones behind it are of no use.
                    break;
                }
            }
        }
        self.heard.sent_blocks += announced;
        self.heard.moved_blocks += announced_moves.len() as u64;
        #[cfg(test)]
        self.harness_moved.extend(announced_moves);
        for ((target, kind), hashes) in picked {
            self.send(config, (kind, source, target), hashes, budget, now, actions);
        }
    }

    /// `make_room_in` with the block sets built for this call.
    #[cfg(test)]
    fn make_room(
        &mut self,
        config: &Config,
        worker: usize,
        budget: &mut usize,
        now: Instant,
        actions: &mut Transfers,
    ) {
        let sets = self.sets(now);
        self.make_room_in(config, worker, budget, now, &sets, actions);
    }

    /// Blocks to drop from the prefill worker's pool so that the prefixes of waiting requests
    /// fit and `pool_headroom_blocks` stay free: the ones no waiting or running request needs,
    /// oldest first. With `prefetch_booked` the prefixes of the requests booked on this worker
    /// are made room for as well.
    fn make_room_in(
        &mut self,
        config: &Config,
        worker: usize,
        budget: &mut usize,
        now: Instant,
        sets: &Sets,
        actions: &mut Transfers,
    ) {
        if config.workers[worker].role != Role::Prefill || config.workers[worker].pool_blocks == 0 {
            return;
        }
        // Waiting prefixes go to one prefill pool, so only that one makes room for them; any
        // prefill pool keeps its headroom.
        let target = self.prefetch_target(config) == Some(worker);
        let (needed, kept) = (&sets.needed, &sets.kept);
        // A block that is not on its way somewhere and that a decode pool could send.
        let sendable = |hash: &u64| {
            !self.transfers.contains_key(hash)
                && (0..self.workers.len()).any(|peer| {
                    config.workers[peer].role == Role::Decode && self.in_pool(peer, hash)
                })
        };
        // What the waiting requests still lack here and a decode pool could send.
        let mut wanted: HashSet<u64> = HashSet::new();
        if target {
            let waiting = self.waiting.iter().flat_map(|waiting| waiting.chain.iter());
            wanted.extend(waiting.copied().filter(|hash| {
                (0..self.workers.len()).all(|peer| match config.workers[peer].role {
                    Role::Prefill => !self.landed(config, peer, hash),
                    Role::Decode => true,
                }) && sendable(hash)
            }));
        }
        // And what the requests booked on this worker still lack in its pool, until the
        // engine has taken their prefix up. Not while its socket takes no envelope: nothing
        // is sent to its pool meanwhile, as for a waiting prefix.
        if config.prefetch_booked && !self.workers[worker].refusing {
            let booked = self
                .hops
                .values()
                .filter(|hop| !hop.taken && hop.worker == Some(worker));
            let booked = booked.flat_map(|hop| hop.chain.iter());
            wanted.extend(
                booked
                    .copied()
                    .filter(|hash| !self.landed(config, worker, hash) && sendable(hash)),
            );
        }
        // With `announce_ttl_ms`: what the announced prompts still lack here and a decode
        // pool could send. Room for these is made only from blocks nobody needs or announced,
        // so an announced prompt displaces neither a request's prefix nor another
        // announced prompt.
        let mut hoped: HashSet<u64> = HashSet::new();
        if target && config.prefetch {
            // Not for a prompt whose next turn stays on the decode worker.
            let announced = self.announced.iter();
            let announced = announced.filter(|entry| entry.live() && !entry.local());
            let announced = announced.flat_map(|entry| entry.chain.iter());
            hoped.extend(announced.copied().filter(|hash| {
                !wanted.contains(hash)
                    && (0..self.workers.len()).all(|peer| match config.workers[peer].role {
                        Role::Prefill => !self.landed(config, peer, hash),
                        Role::Decode => true,
                    })
                    && sendable(hash)
            }));
        }
        let wanted = wanted.len();
        // With `direct` this runs every round, not once per prefill booking, and the events
        // that confirm an invalidation come only with the prefill engine's next step. Until
        // then the blocks already being dropped here count as the room they will make, or
        // every round would name as many victims again.
        let freeing = match config.direct {
            true => self.freeing(worker),
            false => 0,
        };
        // With `room_counts_drops` a slot that is being freed may already be promised to a
        // block on its way in, so the room is not cut off at nothing before the two are
        // added: a pool that is promised more than its free slots drops that much more. Cut
        // off first, the promised slots would count as free a second time, too little would
        // be dropped, and KVCR would make the room by itself.
        let room = match config.room_counts_drops {
            true => self.slack(config, worker),
            false => self.room(config, worker) as i64,
        };
        let free = room + freeing as i64;
        let lacking = |want: usize| usize::try_from(want as i64 - free).unwrap_or(0);
        // What the requests that are here and the headroom lack, and with it what the
        // announced prompts lack.
        let short = lacking(wanted + config.pool_headroom_blocks);
        let hoped = lacking(wanted + hoped.len() + config.pool_headroom_blocks);
        let allowance = self.allowance(config, *budget);
        let limit = hoped.min(allowance);
        if limit == 0 {
            return;
        }
        let mut victims: Vec<(Instant, u64)> = self.workers[worker]
            .held
            .iter()
            .filter(|&(hash, &held)| {
                held & POOL != 0
                    && !needed.contains(hash)
                    && !kept.contains(hash)
                    && !self.transfers.contains_key(hash)
            })
            .filter_map(|(hash, _)| Some((self.meta.get(hash)?.last_use, *hash)))
            .collect();
        victims.sort_unstable();
        let mut dropped: Vec<u64> =
            victims.into_iter().take(limit).map(|(_, hash)| hash).collect();
        // If that is not enough for the requests that are here and the headroom, announced
        // blocks go: first those of a prompt whose own request is in its prefill hop, then
        // the newest announcement first, since the oldest is the next to be asked for.
        // Within a prompt the tail goes before the head, since a prefix is of use only from
        // its first block.
        let short = short.min(allowance);
        if dropped.len() < short {
            let before = dropped.len();
            let mut seen: HashSet<u64> = dropped.iter().copied().collect();
            let held = &self.workers[worker].held;
            for hash in self.giving_way(now).flat_map(|entry| entry.spoken().iter().rev()) {
                if dropped.len() == short {
                    break;
                }
                if held.get(hash).is_some_and(|held| held & POOL != 0)
                    && !needed.contains(hash)
                    && !self.transfers.contains_key(hash)
                    && seen.insert(*hash)
                {
                    dropped.push(*hash);
                }
            }
            // An announced prompt is copied here, so a decode pool may still hold the
            // block. If none does, it is in no pool once this pool has dropped it.
            let last_copies = dropped[before..]
                .iter()
                .filter(|hash| {
                    !(0..self.workers.len()).any(|peer| {
                        config.workers[peer].role == Role::Decode && self.in_pool(peer, hash)
                    })
                })
                .count();
            self.heard.displaced_blocks += (dropped.len() - before) as u64;
            self.heard.displaced_last_copies += last_copies as u64;
        }
        self.send(
            config,
            (Kind::Invalidate, worker, worker),
            dropped,
            budget,
            now,
            actions,
        );
    }

    /// `spill_in` with the block sets built for this call.
    #[cfg(test)]
    fn spill(
        &mut self,
        config: &Config,
        source: usize,
        budget: &mut usize,
        now: Instant,
        actions: &mut Transfers,
    ) {
        let sets = self.sets(now);
        self.spill_in(config, source, budget, now, &sets, actions);
    }

    /// The blocks a tight pool gives up, coldest first and within a prompt the tail before
    /// the head, each with the pool it goes to. Not a block a harness spoke of: an announced
    /// prompt is sent for by `prefetch`, in its order and without going into the headroom,
    /// and a block of an ended prompt is dropped where it is, not moved first.
    fn spill_in(
        &mut self,
        config: &Config,
        source: usize,
        budget: &mut usize,
        now: Instant,
        sets: &Sets,
        actions: &mut Transfers,
    ) {
        let capacity = config.workers[source].pool_blocks;
        // The prefill worker's pool is filled by moves and prefetches, and `make_room` empties
        // it. Without a first event from a worker its pool is unknown, not empty.
        if config.workers[source].role != Role::Decode
            || capacity == 0
            || self.workers[source].cursor.is_none()
        {
            return;
        }
        // What is already leaving this pool: its moves, and with `session_end` or
        // `announce_one_copy` the blocks it was told to drop, which no decode pool was
        // before.
        let leaving = self
            .transfers
            .values()
            .filter(|transfer| transfer.kind != Kind::Prefetch && transfer.from == source)
            .count();
        let occupancy = self.workers[source].pool.saturating_sub(leaving);
        let high = (config.high_watermark * capacity as f64) as usize;
        let low = (config.low_watermark * capacity as f64) as usize;
        if occupancy < high {
            return;
        }
        if config.spill_whole_prompts {
            let excess = occupancy - low;
            return self.spill_prompts(config, source, excess, budget, now, sets, actions);
        }
        let limit = (occupancy - low).min(self.allowance(config, *budget));
        let min_idle = Duration::from_millis(config.min_idle_ms);
        // A waiting request's prefix stays where a prefetch or a fetch can find it.
        let needed = &sets.needed;
        let spoken = |hash: &u64| sets.kept.contains(hash) || sets.doomed.contains(hash);
        let mut victims: Vec<(Instant, Reverse<u32>, u64)> = self.workers[source]
            .held
            .iter()
            .filter(|&(hash, &held)| {
                held & POOL != 0
                    && !self.transfers.contains_key(hash)
                    && !needed.contains(hash)
                    && !spoken(hash)
            })
            .filter_map(|(hash, _)| {
                let meta = self.meta.get(hash)?;
                (now.duration_since(meta.last_use) >= min_idle)
                    .then_some((meta.last_use, Reverse(meta.depth), *hash))
            })
            .collect();
        // One booking stamps a whole prompt, so a prompt's blocks are neighbours here and
        // leave together.
        victims.sort_unstable();
        let peers = self.destinations(config, source);
        let mut room = self.spare(config);
        let mut moves: BTreeMap<usize, Vec<u64>> = BTreeMap::new();
        let mut taken = 0;
        for (_, _, hash) in victims {
            if taken >= limit {
                break;
            }
            // A pool that already holds the block takes it for free: the move drops a duplicate.
            let target = match peers.iter().find(|&&peer| self.in_pool(peer, &hash)) {
                Some(&holder) => {
                    self.counters.moved_duplicates += 1;
                    holder
                }
                None => {
                    // Where the prompt's earlier blocks went, so that it stays in one piece.
                    let root = self.meta.get(&hash).map_or(hash, |meta| meta.root);
                    let home = self
                        .homes
                        .get(&root)
                        .copied()
                        .filter(|&peer| peers.contains(&peer) && room[peer] > 0);
                    let emptiest = || {
                        peers
                            .iter()
                            .copied()
                            .filter(|&peer| room[peer] > 0)
                            .max_by_key(|&peer| (room[peer], Reverse(peer)))
                    };
                    let Some(target) = home.or_else(emptiest) else {
                        // No room anywhere: left to KVCR's own eviction.
                        continue;
                    };
                    room[target] -= 1;
                    self.homes.insert(root, target);
                    target
                }
            };
            moves.entry(target).or_default().push(hash);
            taken += 1;
        }
        for (target, hashes) in moves {
            self.send(
                config,
                (Kind::Move, source, target),
                hashes,
                budget,
                now,
                actions,
            );
        }
    }

    /// The pools `source` may move blocks to: every other worker's, except a worker that takes
    /// no envelope. A move to it would be taken by the source and could only expire, and its
    /// blocks would count as leaving the source all that time.
    fn destinations(&self, config: &Config, source: usize) -> Vec<usize> {
        (0..self.workers.len())
            .filter(|&peer| {
                peer != source
                    && config.workers[peer].pool_blocks > 0
                    && !self.workers[peer].refusing
            })
            .collect()
    }

    /// How many more blocks each pool can take and stay at or below its low watermark. A
    /// destination is filled only up to there, or two tight pools would pass the same blocks
    /// back and forth.
    fn spare(&self, config: &Config) -> Vec<usize> {
        (0..self.workers.len())
            .map(|worker| {
                let low = (config.low_watermark * config.workers[worker].pool_blocks as f64) as usize;
                let used = config.workers[worker].pool_blocks - self.room(config, worker);
                low.saturating_sub(used)
            })
            .collect()
    }

    /// With `spill_whole_prompts`: the prompts a tight pool gives up until `excess` blocks
    /// have left, coldest first by the latest use of any of their blocks. A prompt is all the
    /// blocks of one session in this pool, and it leaves whole or stays: for a peer pool that
    /// holds it from its first block at least as far as this pool, which copies nothing and
    /// drops the copy here, or else for a pool that can take what it lacks of the prompt and
    /// stay at or below its low watermark. A prompt with a block a harness spoke of stays.
    #[allow(clippy::too_many_arguments)]
    fn spill_prompts(
        &mut self,
        config: &Config,
        source: usize,
        excess: usize,
        budget: &mut usize,
        now: Instant,
        sets: &Sets,
        actions: &mut Transfers,
    ) {
        let min_idle = Duration::from_millis(config.min_idle_ms);
        let needed = &sets.needed;
        let spoken = |hash: &u64| sets.kept.contains(hash) || sets.doomed.contains(hash);
        // Prompts with blocks on their way into this pool, such as a tail that follows its
        // head here. What the pool holds of one must not leave before the rest has arrived.
        let arriving: HashSet<u64> = self
            .transfers
            .iter()
            .filter(|(_, transfer)| transfer.kind != Kind::Invalidate && transfer.to == source)
            .filter_map(|(hash, _)| self.meta.get(hash).map(|meta| meta.root))
            .collect();
        // This pool by prompt: the latest use, whether the prompt has to stay, and its blocks
        // with their place in it.
        let mut prompts: HashMap<u64, (Instant, bool, Vec<(u32, u64)>)> = HashMap::new();
        for (hash, &held) in &self.workers[source].held {
            let Some(meta) = self.meta.get(hash).filter(|_| held & POOL != 0) else {
                continue;
            };
            let prompt = prompts.entry(meta.root).or_insert((
                meta.last_use,
                arriving.contains(&meta.root),
                Vec::new(),
            ));
            prompt.0 = prompt.0.max(meta.last_use);
            // A waiting or running request needs it, or part of it is on its way already,
            // or a harness spoke of it.
            prompt.1 |=
                needed.contains(hash) || self.transfers.contains_key(hash) || spoken(hash);
            prompt.2.push((meta.depth, *hash));
        }
        // A booking may have named this pool as the source of its fetch, which the engine
        // pulls only when it looks the prefix up: a prompt in use anywhere stays.
        let mut prompts: Vec<(Instant, u64, Vec<(u32, u64)>)> = prompts
            .into_iter()
            .filter(|(_, (used, stays, _))| !stays && now.duration_since(*used) >= min_idle)
            .map(|(root, (used, _, blocks))| (used, root, blocks))
            .collect();
        prompts.sort_unstable();
        let peers = self.destinations(config, source);
        let mut room = self.spare(config);
        let mut left = 0;
        for (_, root, mut blocks) in prompts {
            if left >= excess {
                break;
            }
            // The limits of this round do not cover all of it: not this round.
            if blocks.len() > self.allowance(config, *budget) {
                continue;
            }
            // Head first.
            blocks.sort_unstable();
            // How far this pool holds the prompt from its first block on.
            let mut run = 0;
            for &(depth, _) in &blocks {
                if depth > run {
                    break;
                }
                run = depth + 1;
            }
            let lacks = |peer: usize| {
                let held = |(_, hash): &&(u32, u64)| self.in_pool(peer, hash);
                blocks.len() - blocks.iter().filter(held).count()
            };
            let holds_run = |peer: usize| {
                let mut head = blocks.iter().take_while(|(depth, _)| *depth < run);
                run > 0 && head.all(|(_, hash)| self.in_pool(peer, hash))
            };
            let target = peers
                .iter()
                .copied()
                .filter(|&peer| lacks(peer) <= room[peer])
                // A tail whose head this pool has lost is of use only where the head is.
                .filter(|&peer| run > 0 || self.in_pool(peer, &root))
                // The first of equals.
                .max_by_key(|&peer| {
                    let head = self.in_pool(peer, &root);
                    (holds_run(peer), head, room[peer], Reverse(peer))
                });
            let Some(target) = target else {
                // No pool can take it whole: left to KVCR's own eviction.
                continue;
            };
            let copied = lacks(target);
            room[target] -= copied;
            self.counters.moved_duplicates += (blocks.len() - copied) as u64;
            left += blocks.len();
            let hashes = blocks.into_iter().map(|(_, hash)| hash).collect();
            self.send(
                config,
                (Kind::Move, source, target),
                hashes,
                budget,
                now,
                actions,
            );
        }
    }

    /// Apply one vLLM KV event from `worker`.
    fn apply(&mut self, config: &Config, worker: usize, event: RawKvEvent, now: Instant) {
        match event {
            RawKvEvent::BlockStored {
                block_hashes,
                parent_block_hash,
                token_ids,
                block_size,
                medium,
                lora_name,
                cache_namespace,
                block_mm_infos,
                is_eagle,
                group_idx,
                kv_cache_spec_kind,
                locality,
                ownership,
                ..
            } => {
                if !main_group(group_idx, kv_cache_spec_kind, locality) {
                    return;
                }
                let hashes: Vec<u64> = block_hashes.into_iter().map(|h| h.into_u64()).collect();
                // Any tier's store of a plain-text block teaches its ancestry. A block that
                // arrived from a peer can be announced without tokens and teaches nothing.
                let plain = lora_name.as_deref().is_none_or(str::is_empty)
                    && cache_namespace.as_deref().is_none_or(str::is_empty)
                    && block_mm_infos.is_none()
                    && !is_eagle.unwrap_or(false);
                if plain
                    && block_size == config.block_size
                    && token_ids.len() == hashes.len() * block_size
                {
                    let locals = compute_block_hash_for_seq(
                        &token_ids,
                        block_size as u32,
                        Default::default(),
                    );
                    let mut parent = parent_block_hash.map(|h| h.into_u64());
                    for (local, &hash) in locals.iter().zip(&hashes) {
                        self.children.insert((parent, local.0), hash);
                        if config.spill_whole_prompts
                            && let Some(parent) = parent
                        {
                            self.parents.insert(hash, parent);
                        }
                        parent = Some(hash);
                    }
                }
                if let Some(tier) = tier(ownership.as_deref(), medium.as_deref()) {
                    self.store(worker, &hashes, tier, now);
                    // Only what an engine stores on its GPU shows that it has a prefix.
                    if config.release_promoted && tier == GPU {
                        self.taken_up(config, worker, &hashes, now);
                    }
                }
            }
            RawKvEvent::BlockRemoved {
                block_hashes,
                medium,
                group_idx,
                kv_cache_spec_kind,
                locality,
                ownership,
                ..
            } => {
                if main_group(group_idx, kv_cache_spec_kind, locality)
                    && let Some(tier) = tier(ownership.as_deref(), medium.as_deref())
                {
                    let hashes: Vec<u64> = block_hashes.into_iter().map(|h| h.into_u64()).collect();
                    self.removed(worker, &hashes, tier, now);
                }
            }
            // A clear that names KVCR empties its pool. One that names no owner is the engine
            // resetting its own caches.
            RawKvEvent::AllBlocksCleared { ownership } => {
                if ownership.as_deref() == Some("kvcr") {
                    self.clear(worker, POOL);
                } else {
                    self.clear(worker, GPU | HOST);
                }
            }
            RawKvEvent::Ignored => {}
        }
    }

    fn summary(&self, config: &Config) -> String {
        let workers: Vec<String> = self
            .workers
            .iter()
            .zip(&config.workers)
            .map(|(worker, named)| {
                let count = |tiers: u8| {
                    worker
                        .held
                        .values()
                        .filter(|&&held| held & tiers != 0)
                        .count()
                };
                format!(
                    "{} gpu {} host {} pool {}/{}",
                    named.name,
                    count(GPU),
                    count(HOST),
                    worker.pool,
                    named.pool_blocks
                )
            })
            .collect();
        let c = &self.counters;
        let line = format!(
            "{} | bookings {} decode_hops {} fetch_hints {} fetch_blocks {} insure_hints {} credits {} \
             credit_blocks {} move_hints {} moved_blocks {} duplicates {} prefetch_hints {} \
             prefetch_blocks {} invalidate_hints {} invalidated_blocks {} confirmed {} expired {} \
             in_flight {} expected_hops {} waiting {} stream_resets {} late_joins {} \
             direct_frames {} refused_sends {} undone_blocks {} move_confirm_mean_ms {} \
             move_confirm_max_ms {} prefetch_confirm_mean_ms {} prefetch_confirm_max_ms {} \
             invalidate_confirm_mean_ms {} invalidate_confirm_max_ms {}",
            workers.join(", "),
            c.bookings,
            c.decode_hops,
            c.fetch_hints,
            c.fetch_blocks,
            c.insure_hints,
            c.credits,
            c.credit_blocks,
            c.move_hints,
            c.moved_blocks,
            c.moved_duplicates,
            c.prefetch_hints,
            c.prefetch_blocks,
            c.invalidate_hints,
            c.invalidated_blocks,
            c.confirmed_blocks,
            c.expired_blocks,
            self.transfers.len(),
            c.expected_hops,
            self.waiting.len(),
            c.stream_resets,
            c.late_joins,
            c.direct_frames,
            c.refused_sends,
            c.undone_blocks,
            c.move_wait.mean_ms(),
            c.move_wait.max_ms,
            c.prefetch_wait.mean_ms(),
            c.prefetch_wait.max_ms,
            c.invalidate_wait.mean_ms(),
            c.invalidate_wait.max_ms,
        );
        self.landings(config, line)
    }

    /// The inventory line with what became of the moved blocks after it, only with
    /// `landing_timeout_ms`, so that the line of an arm without it is unchanged. `landing`
    /// are the moved blocks that count as in the pool they went to and are not reported
    /// there yet. `landed` were reported, the times are from their source pool's drop to that
    /// report, and `landing_expired` were forgotten unreported. `prefill_unasked_drops` are
    /// the blocks that prefill pools dropped and no action in flight had named: with a
    /// prefill worker that stores nothing itself, what KVCR evicted from a pool that was
    /// sent more than it had room for.
    fn landings(&self, config: &Config, line: String) -> String {
        if config.landing_timeout_ms.is_none() {
            return line;
        }
        let prefill = self.workers.iter().zip(&config.workers);
        let prefill = prefill.filter(|(_, named)| named.role == Role::Prefill);
        let unasked: u64 = prefill.map(|(worker, _)| worker.unasked).sum();
        let c = &self.counters;
        format!(
            "{line} landing {} landed {} landing_expired {} landing_mean_ms {} \
             landing_max_ms {} prefill_unasked_drops {unasked}",
            self.landing.len(),
            c.landing_wait.blocks,
            c.landing_expired,
            c.landing_wait.mean_ms(),
            c.landing_wait.max_ms,
        )
    }

    /// How many of `blocks` a prefill worker's pool holds, how many a decode worker's, and
    /// how many are in no pool.
    fn pooled<'a>(
        &self,
        config: &Config,
        blocks: impl IntoIterator<Item = &'a u64>,
    ) -> (usize, usize, usize) {
        let in_pool_of = |role: Role, hash: &u64| {
            (0..self.workers.len())
                .any(|worker| config.workers[worker].role == role && self.in_pool(worker, hash))
        };
        let (mut prefill, mut decode, mut neither) = (0, 0, 0);
        for hash in blocks {
            let (there, here) = (in_pool_of(Role::Prefill, hash), in_pool_of(Role::Decode, hash));
            prefill += usize::from(there);
            decode += usize::from(here);
            neither += usize::from(!there && !here);
        }
        (prefill, decode, neither)
    }

    /// With `announce_ttl_ms`, `session_end` or `announce_one_copy`: what is kept and
    /// remembered because of what a harness said, where the kept blocks are, and what became
    /// of the harness's words, for the `sessions` line.
    fn sessions(&self, config: &Config, now: Instant) -> Option<String> {
        if config.announce_ttl_ms == 0 && !config.session_end {
            return None;
        }
        let live = self.announced.iter().filter(|entry| entry.live()).count();
        let kept = self.kept(now);
        let (in_prefill_pools, in_decode_pools, in_no_pool) = self.pooled(config, &kept);
        let h = &self.heard;
        let line = format!(
            "live {} kept_blocks {} kept_in_prefill_pools {} kept_in_decode_pools {} \
             kept_in_no_pool {} ended {} | announced {} replaced {} rewritten {} expired {} \
             forgotten {} sent_blocks {} displaced_blocks {} displaced_last_copies {} \
             ended_sessions {} revived {} ended_blocks {} copy_blocks {}",
            live,
            kept.len(),
            in_prefill_pools,
            in_decode_pools,
            in_no_pool,
            self.announced.len() - live,
            h.announced,
            h.replaced,
            h.rewritten,
            h.expired,
            h.forgotten,
            h.sent_blocks,
            h.displaced_blocks,
            h.displaced_last_copies,
            h.ended_sessions,
            h.revived,
            h.ended_blocks,
            h.copy_blocks,
        );
        // Only with `next_turn_header` or `no_retain`, so that the line of an arm without them
        // is unchanged.
        if config.next_turn_header.is_empty() && !config.no_retain {
            return Some(self.limits(config, line));
        }
        // The prompts whose next turn stays on the decode worker: they are among the live
        // ones above and not among the kept ones.
        let local = || self.announced.iter().filter(|entry| entry.local());
        let local_blocks: HashSet<u64> =
            local().flat_map(|entry| entry.chain.iter()).copied().collect();
        let (local_in_prefill_pools, local_in_decode_pools, _) = self.pooled(config, &local_blocks);
        let marks: usize = self.workers.iter().map(|worker| worker.marked.len()).sum();
        let line = format!(
            "{line} | aimed_hop {} aimed_local {} unaimed {} local {} local_blocks {} \
             local_in_prefill_pools {} local_in_decode_pools {} moved_blocks {} marks {} \
             marked_blocks {} cleared_blocks {} marked_on_bookings {} repeated_clears {} \
             mark_frames {} refused_mark_frames {}",
            h.aimed_hop,
            h.aimed_local,
            h.unaimed,
            local().count(),
            local_blocks.len(),
            local_in_prefill_pools,
            local_in_decode_pools,
            h.moved_blocks,
            marks,
            h.marked_blocks,
            h.cleared_blocks,
            h.marked_on_bookings,
            h.repeated_clears,
            h.mark_frames,
            h.refused_mark_frames,
        );
        Some(self.limits(config, line))
    }

    /// The `sessions` line with what became of the reuse limits after it, only with
    /// `reuse_limit_header`, so that the line of an arm without it is unchanged. `tails`
    /// are remembered now and are among `ended`; `distrusted` are the sessions whose limit
    /// is read no more; the others count since the start.
    fn limits(&self, config: &Config, line: String) -> String {
        if config.reuse_limit_header.is_empty() {
            return line;
        }
        let h = &self.heard;
        format!(
            "{line} | limited {} tail_blocks {} tail_dropped_blocks {} limit_overruns {} \
             limits_unread {} limits_distrusted {} tails {} distrusted {}",
            h.limited,
            h.tail_blocks,
            h.tail_dropped_blocks,
            h.limit_overruns,
            h.limits_unread,
            h.limits_distrusted,
            self.announced.iter().filter(|entry| entry.tail()).count(),
            self.distrusted.len(),
        )
    }

    /// What the `plan` line says of a booking of `chain` on `worker`, given the fetch it got.
    /// Without a fetch, the peer is the one that came closest to one and `added` is what it
    /// would have added.
    fn explain(
        &self,
        config: &Config,
        worker: usize,
        chain: &[u64],
        fetch: Option<&(usize, Vec<u64>, usize)>,
        handoff: bool,
    ) -> Plan {
        let held = |hash: &u64| self.workers[worker].held.get(hash).copied().unwrap_or(0);
        let count = |tier: u8| chain.iter().filter(|hash| held(hash) & tier != 0).count();
        let offers = |peer: usize| chain.iter().filter(|hash| self.copyable(peer, hash)).count();
        let closest = || {
            (0..self.workers.len())
                .filter(|&peer| peer != worker)
                .map(|peer| {
                    let (reach, own, _) = self.plan(worker, Some(peer), chain);
                    (reach - own, offers(peer), Reverse(peer))
                })
                .max()
                .filter(|&(_, blocks, _)| blocks > 0)
        };
        let (peer, named, added, reason) = match fetch {
            Some((peer, named, added)) => (Some(*peer), named.len(), *added, "-"),
            None if handoff => (None, 0, 0, "handoff"),
            None => match closest() {
                None => (None, 0, 0, "no_peer_holds_it"),
                Some((0, _, Reverse(peer))) => (Some(peer), 0, 0, "nothing_to_add"),
                Some((added, _, Reverse(peer))) if added < config.min_fetch_blocks => {
                    (Some(peer), 0, added, "below_min_fetch_blocks")
                }
                // Enough to fetch, but less than the worker's own copies it would put at risk.
                Some((added, _, Reverse(peer))) => (Some(peer), 0, added, "exposed"),
            },
        };
        Plan {
            known: chain.len(),
            gpu_head: chain.iter().take_while(|hash| held(hash) & GPU != 0).count(),
            host: count(HOST),
            pool: count(POOL),
            peer,
            peer_blocks: peer.map_or(0, |peer| offers(peer)),
            named,
            added,
            reason,
        }
    }
}

/// What a booking found, for its `plan` line: how much of the prompt's ancestry is known, what
/// the booked worker holds of it at the head of its GPU cache, in its host tier and in its
/// pool, the peer and how many of the blocks it can send, what the fetch names and is expected
/// to add, and without a fetch the reason.
#[derive(Debug, PartialEq, Eq)]
struct Plan {
    known: usize,
    gpu_head: usize,
    host: usize,
    pool: usize,
    peer: Option<usize>,
    peer_blocks: usize,
    named: usize,
    added: usize,
    reason: &'static str,
}

/// The model's main attention group on this worker, which is all the plugin tracks. A model with
/// multi-head latent attention reports its one group as `MlaAttention`.
fn main_group(
    group_idx: Option<u32>,
    kind: Option<KvCacheSpecKind>,
    locality: Option<Locality>,
) -> bool {
    matches!(group_idx, None | Some(0))
        && matches!(
            kind,
            None | Some(KvCacheSpecKind::FullAttention | KvCacheSpecKind::MlaAttention)
        )
        && matches!(locality, None | Some(Locality::Local))
}

/// Which of a worker's tiers an event is about. vLLM labels its GPU cache with no medium or
/// `GPU`, its own host tier `CPU` with no owner, and a KVCR-owned pool `CPU` with
/// `ownership=kvcr`. Other media, such as disk, are not tracked.
fn tier(ownership: Option<&str>, medium: Option<&str>) -> Option<u8> {
    match (medium, ownership) {
        (None | Some("GPU" | "DEVICE"), _) => Some(GPU),
        (Some("CPU" | "CPU_PINNED" | "CPU_TIER1"), Some("kvcr")) => Some(POOL),
        (Some("CPU" | "CPU_PINNED" | "CPU_TIER1"), _) => Some(HOST),
        _ => None,
    }
}

/// Who a booking is for, as `Meta` keeps it: a request's agent session as a number, or
/// `ANONYMOUS` for a request without one.
fn owner(session: Option<&str>) -> u64 {
    let Some(session) = session else {
        return ANONYMOUS;
    };
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    session.hash(&mut hasher);
    hasher.finish().max(ANONYMOUS + 1)
}

/// With `host_lease`: the name of a session's lease in a host tier, the same on every
/// request of the session. A name beyond what the tier takes is cut and ends with a number
/// made from the whole session, so that two sessions that differ only after the cut still
/// have two leases.
fn lease_id(session: &str) -> String {
    let id = format!("{TYPE}:{session}");
    if id.chars().count() <= MAX_LEASE_ID {
        return id;
    }
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    session.hash(&mut hasher);
    let tail = format!("#{:016x}", hasher.finish());
    let head: String = id.chars().take(MAX_LEASE_ID - tail.len()).collect();
    head + &tail
}

/// With `host_lease_room`: a worth for a log line, and `-` where there is none.
fn shown(worth: Option<f64>) -> String {
    worth.map_or_else(|| "-".to_string(), |worth| worth.to_string())
}

/// With `host_lease`: an action of vLLM's host tier, `@1.0`, for the lease of `session`:
/// `cpu.retain` with the seconds the lease is to last, or `cpu.release` with none.
fn lease_action(session: &str, ttl: Option<Duration>) -> KvHintAction {
    let mut payload =
        BTreeMap::from([("lease_id".to_string(), serde_json::json!(lease_id(session)))]);
    let action_type = match ttl {
        Some(ttl) => {
            payload.insert("ttl_s".to_string(), serde_json::json!(ttl.as_secs_f64()));
            "cpu.retain"
        }
        None => "cpu.release",
    };
    KvHintAction::unnumbered(action_type, "1.0", payload)
}

/// A KVCR `@1.0` action naming a peer and blocks by the engine's hashes.
fn action(action_type: &str, peer_key: &str, peer: &str, hashes: &[u64]) -> KvHintAction {
    KvHintAction::unnumbered(
        action_type,
        "1.0",
        BTreeMap::from([
            (peer_key.to_string(), serde_json::json!(peer)),
            ("block_hashes".to_string(), serde_json::json!(hashes)),
        ]),
    )
}

struct Shared {
    config: Config,
    state: Mutex<State>,
}

impl Shared {
    /// The actions of a booking whose request has no agent session.
    #[cfg(test)]
    fn actions(
        &self,
        booked_on: Option<&str>,
        router_id: u64,
        request_id: &str,
        prompt: impl IntoIterator<Item = u64>,
    ) -> Vec<KvHintAction> {
        self.booked(booked_on, router_id, request_id, prompt, None)
    }

    /// The actions of a booking whose harness says nothing of the next turn's size.
    #[cfg(test)]
    fn booked(
        &self,
        booked_on: Option<&str>,
        router_id: u64,
        request_id: &str,
        prompt: impl IntoIterator<Item = u64>,
        session: Option<(&str, Option<bool>)>,
    ) -> Vec<KvHintAction> {
        let words = session.map(|(session, last)| Words {
            session,
            last,
            next_tokens: None,
        });
        self.book(booked_on, router_id, request_id, prompt, words)
    }

    /// The actions a booking carries: at most one fetch for the request itself, then prefetches
    /// and moves of other requests' blocks out of the booked worker's pool. With `direct` it
    /// carries the fetch alone. `words` is the request's agent session and what its harness
    /// said: `x-dynamo-session-final`, which `announce_ttl_ms` and `session_end` read, and
    /// the next turn's new input tokens, which `next_turn_header` reads.
    ///
    /// With `no_retain`, a decode booking also carries the marks its worker is due
    /// (`kv.no_retain`), also with `direct`: KVCR applies a mark when the request enters the
    /// worker, which is before the worker stores anything of the turn. A handoff carries
    /// them only when the decode workers act on its hint; otherwise the next round sends
    /// them.
    #[cfg(test)]
    fn book(
        &self,
        booked_on: Option<&str>,
        router_id: u64,
        request_id: &str,
        prompt: impl IntoIterator<Item = u64>,
        words: Option<Words<'_>>,
    ) -> Vec<KvHintAction> {
        self.book_with(booked_on, router_id, request_id, prompt, words, None)
    }

    /// `book` with, for `reuse_limit_header`, the number of leading tokens of the prompt
    /// that the request's harness says a later request will start with. Any booking takes
    /// back the tails that its prompt runs past, before its harness is listened to; a
    /// decode booking then makes the request's own tail, and with `no_retain` carries the
    /// marks for what is known of it.
    fn book_with(
        &self,
        booked_on: Option<&str>,
        router_id: u64,
        request_id: &str,
        prompt: impl IntoIterator<Item = u64>,
        words: Option<Words<'_>>,
        limit: Option<u64>,
    ) -> Vec<KvHintAction> {
        let Some(worker) = self
            .config
            .workers
            .iter()
            .position(|worker| booked_on == Some(worker.control.as_str()))
        else {
            return Vec::new();
        };
        let config = &self.config;
        let now = Instant::now();
        let prompt: Vec<u64> = prompt.into_iter().collect();
        let mut actions = Vec::new();
        let mut transfers = Transfers::new();
        let (plan, summary, said, pools, marks, overruns, leases) = {
            let mut state = self.state.lock();
            state.expire(config, now);
            state.workers[worker].router_id = Some(router_id);
            let chain = state.chain(config, prompt.iter().copied());
            state.touch_for(&chain, owner(words.map(|words| words.session)), now);
            // With `host_lease`: the prefill worker of the hop that this booking ends, if
            // it ends one. That worker's host tier holds what the request asked for. With
            // `host_lease_room` it may have been asked for nothing.
            let (hopped_on, withheld) = match state.hops.get(request_id) {
                Some(hop) if config.host_lease => (hop.worker, hop.withheld),
                _ => (None, false),
            };
            let mut handoff = false;
            match config.workers[worker].role {
                Role::Prefill => {
                    // The first block of the prompt after its known prefix, as its store
                    // will name it: by the block before it and its own tokens.
                    let next = prompt.get(chain.len());
                    let next = next.map(|&local| (chain.last().copied(), local));
                    state.hop_booked(request_id, &chain, Some(worker), next, now);
                    // With `prefetch_booked` and `direct`, its prefix need not wait for the
                    // next round to be sent for. A request that the plugin did not expect
                    // to take the hop has woken the sender for nothing before.
                    if config.prefetch_booked
                        && !chain.is_empty()
                        && let Some(sender) = &state.sender
                    {
                        sender.unpark();
                    }
                }
                Role::Decode => {
                    handoff = state.hop_finished(request_id);
                    if !handoff && config.forget_local_turns {
                        // A request this plugin expected on the prefill hop that the router
                        // prefills on its decode worker instead, as conditional
                        // disaggregation's `isl_or_wait` does under load: it waits for no
                        // prefill worker, so its prefix is not kept or sent for.
                        state
                            .waiting
                            .retain(|waiting| waiting.request_id != request_id);
                    }
                }
            }
            if !handoff {
                state.counters.bookings += 1;
            }
            // With `reuse_limit_header`: a request that runs past an earlier request's
            // limit takes that tail back, whoever it is from.
            let overruns = state.overrun(config, request_id, &prompt);
            // What the request's harness says of its session, if it says anything and a
            // parameter listens.
            let said = match words {
                Some(words) if config.announce_ttl_ms > 0 || config.session_end => {
                    let booked = match (config.workers[worker].role, handoff) {
                        (Role::Prefill, _) => Booked::Prefill,
                        (Role::Decode, true) => Booked::Handoff,
                        (Role::Decode, false) => Booked::Decode,
                    };
                    let at = (booked, Some(worker));
                    state.listen_to(config, at, words, (request_id, limit), &prompt, &chain, now)
                }
                _ => Said::default(),
            };
            // With `no_retain`: what this worker is due after what was just said, on the
            // booking itself where the worker acts on it.
            let carries = !handoff || config.hop_carriers;
            let marks = match config.no_retain && config.workers[worker].role == Role::Decode {
                true if carries => state.remark(config, worker),
                _ => Marks::default(),
            };
            state.heard.marked_on_bookings += marks.set.len() as u64;
            // A clearing is said again in the next round, and not before a mark that rode
            // on a booking a moment ago has had the time to arrive. The marks of this
            // booking are remembered for that time in turn.
            let held = &mut state.workers[worker];
            if !marks.is_empty() {
                held.rode.retain(|_, at| *at + MARK_SETTLE > now);
            }
            for hash in &marks.clear {
                let due = held.rode.get(hash).map_or(now, |at| *at + MARK_SETTLE);
                // Bounded like the marks themselves, for a worker whose socket stays shut.
                if held.said_again.len() < MAX_MARKED {
                    held.said_again.insert(*hash, due);
                }
            }
            for hash in &marks.set {
                held.rode.insert(*hash, now);
            }
            // For the `announced` line: where the request's prompt is at this moment.
            let pools = said.announced.or(said.covered).map(|_| state.pooled(config, &chain));
            // A handed-off request gets its KV from the prefill worker, so it fetches nothing.
            let fetch = match handoff {
                true => None,
                false => state.fetch(config, worker, &chain),
            };
            if let Some((peer, named, added)) = &fetch {
                tracing::info!(
                    request_id,
                    booked = %config.workers[worker].name,
                    source = %config.workers[*peer].name,
                    fetch_blocks = named.len(),
                    added_blocks = *added,
                    "kvcr-peer-fetch hint"
                );
                actions.push(action(
                    "kv.fetch",
                    "source_control_endpoint",
                    &config.workers[*peer].control,
                    named,
                ));
            }
            let plan = state.explain(config, worker, &chain, fetch.as_ref(), handoff);
            // With `direct` the sender thread plans these, for every worker. A handoff carries
            // them only when the decode workers act on its hint.
            if !config.direct && (!handoff || config.hop_carriers) {
                transfers = state.plan_transfers(config, worker, now);
            }
            let summary = (!transfers.is_empty()).then(|| state.summary(config));
            // With `host_lease`: what the request's word does to its session's leases, and
            // the lease actions this booking carries beside the others, where they fit.
            let leases = match config.host_lease {
                true => {
                    let at = match (config.workers[worker].role, handoff) {
                        (Role::Prefill, _) => (Booked::Prefill, Some(worker)),
                        (Role::Decode, true) => (Booked::Handoff, hopped_on),
                        (Role::Decode, false) => (Booked::Decode, None),
                    };
                    let others = actions.len()
                        + usize::from(!marks.clear.is_empty())
                        + usize::from(!marks.set.is_empty())
                        + transfers.len();
                    let room = MAX_HINT_ACTIONS.saturating_sub(others);
                    let said = (words, request_id);
                    state
                        .lease_booked_with(config, at, said.0, said.1, &prompt, room, now, withheld)
                }
                false => Carried::default(),
            };
            (plan, summary, said, pools, marks, overruns, leases)
        };
        let next_tokens = words.and_then(|words| words.next_tokens);
        let session = words.map_or("-", |words| words.session);
        for (no_retain, hashes) in [(false, &marks.clear), (true, &marks.set)] {
            if hashes.is_empty() {
                continue;
            }
            actions.push(KvHintAction::unnumbered(
                "kv.no_retain",
                "1.0",
                BTreeMap::from([
                    ("block_hashes".to_string(), serde_json::json!(hashes)),
                    ("no_retain".to_string(), serde_json::json!(no_retain)),
                ]),
            ));
        }
        if !marks.is_empty() {
            tracing::info!(
                session,
                request_id,
                booked = %config.workers[worker].name,
                set_blocks = marks.set.len(),
                cleared_blocks = marks.clear.len(),
                on_booking = true,
                "kvcr-peer-fetch marked"
            );
        }
        // One line for every decode booking that said its session continues. `covered` says
        // that nothing new is kept for it: a longer prompt of its session is remembered.
        if let Some((prompt_blocks, known_blocks)) = said.announced.or(said.covered) {
            let (prefill_pool_blocks, decode_pool_blocks, _) = pools.unwrap_or_default();
            if config.next_turn_header.is_empty() {
                tracing::info!(
                    session,
                    request_id,
                    booked = %config.workers[worker].name,
                    prompt_blocks,
                    known_blocks,
                    prefill_pool_blocks,
                    decode_pool_blocks,
                    covered = said.covered.is_some(),
                    "kvcr-peer-fetch announced"
                );
            } else {
                // The same line with what the harness said of the next turn and what the
                // plugin made of it.
                let next_tokens = next_tokens.map_or_else(|| "-".to_string(), |n| n.to_string());
                tracing::info!(
                    session,
                    request_id,
                    booked = %config.workers[worker].name,
                    prompt_blocks,
                    known_blocks,
                    prefill_pool_blocks,
                    decode_pool_blocks,
                    covered = said.covered.is_some(),
                    next_tokens = %next_tokens,
                    aim = said.aim.name(),
                    "kvcr-peer-fetch announced"
                );
            }
        }
        if let Some((entries, blocks)) = said.ended {
            tracing::info!(
                session,
                request_id,
                booked = %config.workers[worker].name,
                entries,
                blocks,
                "kvcr-peer-fetch ended"
            );
        }
        // With `reuse_limit_header`: one line for every decode booking whose limit is below
        // its prompt, and one for every tail a booking took back.
        if let Some((limit_blocks, tail_blocks, known_tail_blocks)) = said.limited {
            tracing::info!(
                session,
                request_id,
                booked = %config.workers[worker].name,
                prompt_blocks = limit_blocks + tail_blocks,
                limit_tokens = limit.unwrap_or(0),
                limit_blocks,
                tail_blocks,
                known_tail_blocks,
                "kvcr-peer-fetch limited"
            );
        }
        for taken in &overruns {
            tracing::info!(
                session = %taken.session,
                request_id,
                booked = %config.workers[worker].name,
                tail_request_id = %taken.request_id,
                limit_blocks = taken.limit_blocks,
                tail_blocks = taken.tail_blocks,
                proven = taken.proven,
                "kvcr-peer-fetch overrun"
            );
        }
        let peer = plan.peer.map_or("-", |peer| config.workers[peer].name.as_str());
        tracing::info!(
            request_id,
            booked = %config.workers[worker].name,
            prompt_blocks = prompt.len(),
            known_blocks = plan.known,
            gpu_head_blocks = plan.gpu_head,
            host_blocks = plan.host,
            pool_blocks = plan.pool,
            %peer,
            peer_blocks = plan.peer_blocks,
            named_blocks = plan.named,
            added_blocks = plan.added,
            reason = %plan.reason,
            "kvcr-peer-fetch plan"
        );
        if let Some(summary) = summary {
            tracing::info!(
                request_id,
                booked = %config.workers[worker].name,
                move_blocks = named(&transfers, Kind::Move),
                prefetch_blocks = named(&transfers, Kind::Prefetch),
                invalidate_blocks = named(&transfers, Kind::Invalidate),
                %summary,
                "kvcr-peer-fetch transfers"
            );
        }
        for (kind, target, hashes) in &transfers {
            let name = match kind {
                Kind::Move => "kv.move",
                Kind::Prefetch => "kv.prefetch",
                Kind::Invalidate => {
                    actions.push(KvHintAction::unnumbered(
                        "kv.invalidate",
                        "1.0",
                        BTreeMap::from([(
                            "block_hashes".to_string(),
                            serde_json::json!(hashes),
                        )]),
                    ));
                    continue;
                }
            };
            actions.push(action(
                name,
                "destination_control_endpoint",
                &config.workers[*target].control,
                hashes,
            ));
        }
        // With `host_lease`: the lease actions come last, the releases before the booked
        // request's own `cpu.retain`. The host tier ends a released lease when the request
        // enters its engine, and grants the request's own when the request ends.
        // With `host_lease_room`: the last of them are the ones that the rule chose at
        // this booking, and their lines go on with what the rule says of each.
        let chosen = leases.released.len() - leases.gone.len();
        for (index, (released, why, due_ms)) in leases.released.iter().enumerate() {
            match index.checked_sub(chosen).map(|index| &leases.gone[index]) {
                None => tracing::info!(
                    session = %released,
                    request_id,
                    booked = %config.workers[worker].name,
                    lease_id = %lease_id(released),
                    reason = why.name(),
                    due_ms,
                    "kvcr-peer-fetch lease-release"
                ),
                Some(Gone::Worth {
                    worth,
                    newcomer_worth,
                    age,
                }) => tracing::info!(
                    session = %released,
                    request_id,
                    booked = %config.workers[worker].name,
                    lease_id = %lease_id(released),
                    reason = why.name(),
                    due_ms,
                    worth = %shown(*worth),
                    newcomer_worth,
                    age_s = age.as_secs_f64(),
                    "kvcr-peer-fetch lease-release"
                ),
                Some(Gone::Away { away, limit }) => tracing::info!(
                    session = %released,
                    request_id,
                    booked = %config.workers[worker].name,
                    lease_id = %lease_id(released),
                    reason = why.name(),
                    due_ms,
                    away_ms = away.as_millis() as u64,
                    limit_ms = limit.as_millis() as u64,
                    "kvcr-peer-fetch lease-release"
                ),
            }
            actions.push(lease_action(released, None));
        }
        if let Some(renewed) = leases.asked {
            let ttl = leases.ttl;
            tracing::info!(
                session,
                request_id,
                booked = %config.workers[worker].name,
                lease_id = %lease_id(session),
                ttl_s = ttl.as_secs_f64(),
                prompt_blocks = prompt.len().min(config.max_prefix_blocks),
                renewed,
                "kvcr-peer-fetch lease"
            );
            actions.push(lease_action(session, Some(ttl)));
        }
        // With `host_lease_room`: one line for every request that announced a next turn and
        // carries no `cpu.retain`, in the place of its `lease` line.
        if let Some(withheld) = &leases.withheld {
            match config.room_rule() {
                Some(RoomRule::Worth) => tracing::info!(
                    session,
                    request_id,
                    booked = %config.workers[worker].name,
                    prompt_blocks = prompt.len().min(config.max_prefix_blocks),
                    book_blocks = withheld.book_blocks,
                    room_blocks = withheld.room_blocks,
                    worth = %shown(withheld.worth),
                    least_worth = %shown(withheld.least_worth),
                    observations = withheld.observations,
                    "kvcr-peer-fetch lease-withheld"
                ),
                _ => tracing::info!(
                    session,
                    request_id,
                    booked = %config.workers[worker].name,
                    prompt_blocks = prompt.len().min(config.max_prefix_blocks),
                    book_blocks = withheld.book_blocks,
                    tier_blocks = withheld.room_blocks,
                    over_blocks = withheld.book_blocks - withheld.room_blocks,
                    "kvcr-peer-fetch lease-withheld"
                ),
            }
        }
        actions
    }

    /// With `direct`: what the sender found when it looked at every worker's socket, which it
    /// does before each round: whether the socket would take an envelope now. A worker whose
    /// socket would not is marked, so that the round moves and prefetches nothing to it. A
    /// refused send alone would not show a worker that is gone but is sent nothing itself,
    /// and a move to it, sent to its live source, could only expire.
    fn reach(&self, open: &[bool]) {
        let config = &self.config;
        let mut turned = Vec::new();
        {
            let mut state = self.state.lock();
            for (worker, &open) in open.iter().enumerate().take(config.workers.len()) {
                if std::mem::replace(&mut state.workers[worker].refusing, !open) == open {
                    turned.push((worker, open));
                }
            }
        }
        // Said once each way. The installed plugin starts with no worker taking envelopes, so
        // every worker is said to take them once, when its KVCR is first seen connected.
        for (worker, open) in turned {
            let name = &config.workers[worker].name;
            let endpoint = &config.workers[worker].control;
            match open {
                false => tracing::warn!(
                    worker = %name,
                    %endpoint,
                    "kvcr-peer-fetch direct socket takes no envelope; nothing is moved or \
                     prefetched to this worker meanwhile"
                ),
                true => tracing::info!(
                    worker = %name,
                    %endpoint,
                    "kvcr-peer-fetch direct socket takes envelopes"
                ),
            }
        }
    }

    /// With `direct`: one round of moves, prefetches and invalidations. Every worker is planned
    /// for under the state lock, as a booking on it would be, and its envelope is handed to
    /// `send` without the lock. `send` says whether the worker's socket took the envelope. One
    /// it refused is not sent again: its transfers are taken back, and the next round plans
    /// from what the inventory then says. Returns what was sent, by worker.
    ///
    /// With `no_retain`, each worker is first sent the marks it is due, in an envelope of
    /// their own: a mark is confirmed by no event, so it is not a transfer and takes no
    /// part in `max_inflight_blocks`.
    fn round(
        &self,
        stamp: u64,
        send: &mut dyn FnMut(usize, &[u8]) -> bool,
    ) -> Vec<(usize, Transfers)> {
        let config = &self.config;
        let mut sent = Vec::new();
        for worker in 0..config.workers.len() {
            if config.no_retain {
                self.mark(stamp, worker, send);
            }
            let name = &config.workers[worker].name;
            let now = Instant::now();
            let (message_id, transfers) = {
                let mut state = self.state.lock();
                state.expire(config, now);
                let transfers = state.plan_transfers(config, worker, now);
                if transfers.is_empty() {
                    continue;
                }
                state.messages += 1;
                (format!("{TYPE}-{stamp}-{}", state.messages), transfers)
            };
            let taken = send(worker, &envelope(config, &message_id, &transfers));
            let (turned, summary) = {
                let mut state = self.state.lock();
                match taken {
                    true => state.counters.direct_frames += 1,
                    false => state.undo(worker, &transfers),
                }
                let refused = std::mem::replace(&mut state.workers[worker].refusing, !taken);
                (refused == taken, taken.then(|| state.summary(config)))
            };
            // Said once when a worker stops taking envelopes and once when it takes them again.
            match (turned, taken) {
                (true, false) => tracing::warn!(
                    worker = %name,
                    endpoint = %config.workers[worker].control,
                    %message_id,
                    "kvcr-peer-fetch direct send refused; its transfers are taken back and \
                     planned again"
                ),
                (true, true) => tracing::info!(
                    worker = %name,
                    "kvcr-peer-fetch direct sends are taken again"
                ),
                _ => {}
            }
            let Some(summary) = summary else {
                continue;
            };
            // The line a booking logs for the transfers it carries, with the worker the
            // envelope went to in the booked worker's place.
            tracing::info!(
                %message_id,
                booked = %name,
                move_blocks = named(&transfers, Kind::Move),
                prefetch_blocks = named(&transfers, Kind::Prefetch),
                invalidate_blocks = named(&transfers, Kind::Invalidate),
                %summary,
                "kvcr-peer-fetch transfers"
            );
            sent.push((worker, transfers));
        }
        sent
    }
}

impl Shared {
    /// With `no_retain` and `direct`: send `worker` the marks it is due, if any, in one
    /// envelope, and with them once more the clearings that a booking on it carried since
    /// the last round. Marks that its socket refuses are taken back and planned again.
    /// Nothing is sent to a worker whose socket takes no envelope. Returns what was sent.
    fn mark(&self, stamp: u64, worker: usize, send: &mut dyn FnMut(usize, &[u8]) -> bool) -> Marks {
        let config = &self.config;
        let (message_id, marks, again, told) = {
            let mut state = self.state.lock();
            if state.workers[worker].refusing {
                return Marks::default();
            }
            let now = Instant::now();
            state.expire(config, now);
            let marks = state.remark(config, worker);
            let held = &mut state.workers[worker];
            // A clearing by frame may overtake a mark that rode on a request: the worker's
            // KVCR would then keep the mark, and the books here would say it is gone. So
            // the clearing of a mark that a booking carried less than `MARK_SETTLE` ago is
            // said once more when that time is over.
            for hash in &marks.clear {
                if let Some(at) = held.rode.get(hash).filter(|at| **at + MARK_SETTLE > now) {
                    held.said_again.insert(*hash, *at + MARK_SETTLE);
                }
            }
            held.rode.retain(|_, at| *at + MARK_SETTLE > now);
            // What is due to be said again. Not a block that has been marked again
            // meanwhile, and no more than the envelope still holds: the rest waits for the
            // next round.
            let due = held.said_again.iter().filter(|(_, due)| **due <= now);
            let due = due.map(|(hash, _)| *hash);
            let mut again: Vec<u64> = due.filter(|hash| !held.marked.contains(hash)).collect();
            again.sort_unstable();
            again.truncate(MAX_ENVELOPE_BLOCKS - marks.clear.len() - marks.set.len());
            let sent: HashSet<u64> = again.iter().copied().collect();
            held.said_again
                .retain(|hash, _| !held.marked.contains(hash) && !sent.contains(hash));
            if marks.is_empty() && again.is_empty() {
                return marks;
            }
            let mut clear: Vec<u64> = marks.clear.iter().chain(&again).copied().collect();
            clear.sort_unstable();
            clear.dedup();
            let told = Marks {
                clear,
                set: marks.set.clone(),
            };
            state.messages += 1;
            (format!("{TYPE}-{stamp}-{}", state.messages), marks, again, told)
        };
        let taken = send(worker, &mark_envelope(&message_id, &told));
        {
            let mut state = self.state.lock();
            match taken {
                true => {
                    state.heard.mark_frames += 1;
                    state.heard.repeated_clears += again.len() as u64;
                }
                false => {
                    state.unmark(worker, &marks);
                    let now = Instant::now();
                    let held = &mut state.workers[worker];
                    held.said_again.extend(again.iter().map(|hash| (*hash, now)));
                }
            }
        }
        if !taken {
            return Marks::default();
        }
        tracing::info!(
            %message_id,
            booked = %config.workers[worker].name,
            set_blocks = told.set.len(),
            cleared_blocks = told.clear.len(),
            on_booking = false,
            "kvcr-peer-fetch marked"
        );
        told
    }
}

/// How many blocks `transfers` names in actions of one kind.
fn named(transfers: &Transfers, kind: Kind) -> usize {
    transfers
        .iter()
        .filter(|(sent, _, _)| *sent == kind)
        .map(|(_, _, hashes)| hashes.len())
        .sum()
}

/// MessagePack, as far as an envelope needs it: a string, an unsigned integer in its shortest
/// form, and the head of an array.
fn pack_str(out: &mut Vec<u8>, text: &str) {
    match text.len() {
        len @ 0..=31 => out.push(0xa0 | len as u8),
        len @ 32..=0xff => out.extend([0xd9, len as u8]),
        len @ 0x100..=0xffff => {
            out.push(0xda);
            out.extend((len as u16).to_be_bytes());
        }
        len => {
            out.push(0xdb);
            out.extend((len as u32).to_be_bytes());
        }
    }
    out.extend(text.as_bytes());
}

fn pack_uint(out: &mut Vec<u8>, value: u64) {
    match value {
        0..=0x7f => out.push(value as u8),
        0x80..=0xff => out.extend([0xcc, value as u8]),
        0x100..=0xffff => {
            out.push(0xcd);
            out.extend((value as u16).to_be_bytes());
        }
        0x1_0000..=0xffff_ffff => {
            out.push(0xce);
            out.extend((value as u32).to_be_bytes());
        }
        _ => {
            out.push(0xcf);
            out.extend(value.to_be_bytes());
        }
    }
}

fn pack_array(out: &mut Vec<u8>, len: usize) {
    match len {
        0..=15 => out.push(0x90 | len as u8),
        16..=0xffff => {
            out.push(0xdc);
            out.extend((len as u16).to_be_bytes());
        }
        _ => {
            out.push(0xdd);
            out.extend((len as u32).to_be_bytes());
        }
    }
}

/// The envelope that carries `transfers` to a worker's KVCR control endpoint: one MessagePack
/// map of `protocol_version`, `message_id` and `actions`, which is what a booking's hint holds.
/// It has no `type` key, by which KVCR tells its peers' messages from an envelope. An action
/// is a map of `action_id`, `action_type`, `action_version` and `payload`. The IDs are `a1`,
/// `a2` and so on, as the router numbers the actions of a booking, and KVCR rejects an action
/// whose ID is not a string. The payload is the one a booking carries: the blocks by the
/// engine's hashes, as unsigned integers, and for a move or a prefetch the destination.
fn envelope(config: &Config, message_id: &str, transfers: &Transfers) -> Vec<u8> {
    let mut out = vec![0x83];
    pack_str(&mut out, "protocol_version");
    pack_str(&mut out, "0.1");
    pack_str(&mut out, "message_id");
    pack_str(&mut out, message_id);
    pack_str(&mut out, "actions");
    pack_array(&mut out, transfers.len());
    for (index, (kind, target, hashes)) in transfers.iter().enumerate() {
        let (action_type, destination) = match kind {
            Kind::Move => ("kv.move", Some(target)),
            Kind::Prefetch => ("kv.prefetch", Some(target)),
            Kind::Invalidate => ("kv.invalidate", None),
        };
        out.push(0x84);
        pack_str(&mut out, "action_id");
        pack_str(&mut out, &format!("a{}", index + 1));
        pack_str(&mut out, "action_type");
        pack_str(&mut out, action_type);
        pack_str(&mut out, "action_version");
        pack_str(&mut out, "1.0");
        pack_str(&mut out, "payload");
        out.push(0x81 + destination.is_some() as u8);
        pack_str(&mut out, "block_hashes");
        pack_array(&mut out, hashes.len());
        for &hash in hashes {
            pack_uint(&mut out, hash);
        }
        if let Some(&target) = destination {
            pack_str(&mut out, "destination_control_endpoint");
            pack_str(&mut out, &config.workers[target].control);
        }
    }
    out
}

/// The envelope that carries `marks` to a worker's KVCR control endpoint, in the form of
/// `envelope`: at most two `kv.no_retain` actions, first the blocks the worker may store
/// again (`"no_retain": false`), then the blocks it is not to store (`true`). The payload is a
/// map of the blocks and that boolean. KVCR applies such an action while it parses the
/// envelope and reports nothing.
fn mark_envelope(message_id: &str, marks: &Marks) -> Vec<u8> {
    let actions: Vec<(bool, &Vec<u64>)> = [(false, &marks.clear), (true, &marks.set)]
        .into_iter()
        .filter(|(_, hashes)| !hashes.is_empty())
        .collect();
    let mut out = vec![0x83];
    pack_str(&mut out, "protocol_version");
    pack_str(&mut out, "0.1");
    pack_str(&mut out, "message_id");
    pack_str(&mut out, message_id);
    pack_str(&mut out, "actions");
    pack_array(&mut out, actions.len());
    for (index, (no_retain, hashes)) in actions.into_iter().enumerate() {
        out.push(0x84);
        pack_str(&mut out, "action_id");
        pack_str(&mut out, &format!("a{}", index + 1));
        pack_str(&mut out, "action_type");
        pack_str(&mut out, "kv.no_retain");
        pack_str(&mut out, "action_version");
        pack_str(&mut out, "1.0");
        pack_str(&mut out, "payload");
        out.push(0x82);
        pack_str(&mut out, "block_hashes");
        pack_array(&mut out, hashes.len());
        for &hash in hashes {
            pack_uint(&mut out, hash);
        }
        pack_str(&mut out, "no_retain");
        out.push(0xc2 + no_retain as u8);
    }
    out
}

/// The installed plugin. A frontend routes one model with this proof of concept, so one slot.
static ACTIVE: RwLock<Option<Arc<Shared>>> = RwLock::new(None);

/// Follow one worker's KV-event stream until the plugin is replaced. A stream that skips resets
/// that worker's inventory and carries on.
fn observe(shared: Weak<Shared>, worker: usize) {
    let (name, endpoint, topic) = match shared.upgrade() {
        Some(shared) => {
            let config = &shared.config.workers[worker];
            (
                config.name.clone(),
                config.events.clone(),
                config.topic.clone(),
            )
        }
        None => return,
    };
    let context = zmq::Context::new();
    let subscribe = || -> Result<zmq::Socket, zmq::Error> {
        let socket = context.socket(zmq::SUB)?;
        // Never drop events here: a dropped batch costs the whole inventory.
        socket.set_rcvhwm(0)?;
        socket.set_subscribe(topic.as_bytes())?;
        socket.connect(&endpoint)?;
        Ok(socket)
    };
    let socket = match subscribe() {
        Ok(socket) => socket,
        Err(error) => {
            tracing::error!(
                worker = %name,
                %endpoint,
                %error,
                "kvcr-peer-fetch cannot follow KV events"
            );
            return;
        }
    };
    let mut last_summary = Instant::now();
    loop {
        let readable = socket.poll(zmq::POLLIN, POLL_MS).unwrap_or(0) > 0;
        let Some(shared) = shared.upgrade() else {
            return;
        };
        if worker == 0 && last_summary.elapsed() >= Duration::from_secs(30) {
            last_summary = Instant::now();
            let (summary, sessions, leases) = {
                let state = shared.state.lock();
                (
                    state.summary(&shared.config),
                    state.sessions(&shared.config, last_summary),
                    state.lease_line(&shared.config),
                )
            };
            tracing::info!(%summary, "kvcr-peer-fetch inventory");
            if let Some(sessions) = sessions {
                tracing::info!(%sessions, "kvcr-peer-fetch sessions");
            }
            // Only with `host_lease`, so that the lines of an arm without it are unchanged.
            if let Some(leases) = leases {
                tracing::info!(%leases, "kvcr-peer-fetch leases");
            }
        }
        if !readable {
            continue;
        }
        let Ok(frames) = socket.recv_multipart(0) else {
            continue;
        };
        let [frame_topic, seq, payload] = frames.as_slice() else {
            continue;
        };
        let Ok(seq) = <[u8; 8]>::try_from(seq.as_slice()).map(u64::from_be_bytes) else {
            continue;
        };
        if frame_topic.as_slice() != topic.as_bytes() {
            continue;
        }
        let batch = match decode_event_batch(payload) {
            Ok(batch) => batch,
            Err(error) => {
                tracing::warn!(
                    worker = %name,
                    %error,
                    "kvcr-peer-fetch cannot decode a KV event batch"
                );
                shared.state.lock().unread(worker);
                continue;
            }
        };
        // One inventory per worker: other DP ranks publish on their own endpoints.
        if batch.data_parallel_rank.unwrap_or(0) != 0 {
            continue;
        }
        let now = Instant::now();
        let mut state = shared.state.lock();
        let (skipped, late) = state.sequenced(worker, seq);
        if let Some(expected) = skipped {
            tracing::warn!(
                worker = %name,
                expected,
                seq,
                "kvcr-peer-fetch KV event stream skipped; resetting that worker's inventory"
            );
        }
        if late {
            tracing::warn!(
                worker = %name,
                seq,
                "kvcr-peer-fetch joined a KV event stream late; its inventory starts incomplete"
            );
        }
        for event in batch.events {
            state.apply(&shared.config, worker, event, now);
        }
        state.forget_unheld();
    }
}

/// A PUSH socket to a worker's KVCR control endpoint, where KVCR listens with a PULL socket.
/// It queues nothing for a worker it is not connected to and little for one that is, so a
/// send that cannot go out is refused at once.
fn push(context: &zmq::Context, endpoint: &str) -> Result<zmq::Socket, zmq::Error> {
    let socket = context.socket(zmq::PUSH)?;
    socket.set_sndhwm(SEND_HWM)?;
    socket.set_immediate(true)?;
    socket.set_linger(0)?;
    socket.connect(endpoint)?;
    Ok(socket)
}

/// Whether a direct socket would take an envelope now: its worker's KVCR is connected, and
/// fewer than `SEND_HWM` envelopes wait for it.
fn takes(socket: &zmq::Socket) -> bool {
    socket
        .get_events()
        .is_ok_and(|events| events.contains(zmq::POLLOUT))
}

/// With `direct`: send every worker its moves, prefetches and invalidations until the plugin
/// is replaced, one round every `direct_tick_ms` and one whenever a request starts waiting for
/// its prefill hop. Before each round it looks which workers' sockets take envelopes.
fn send_direct(shared: Weak<Shared>) {
    let (endpoints, tick) = match shared.upgrade() {
        Some(shared) => {
            let workers = shared.config.workers.iter();
            (
                workers.map(|worker| worker.control.clone()).collect::<Vec<_>>(),
                Duration::from_millis(shared.config.direct_tick_ms),
            )
        }
        None => return,
    };
    let context = zmq::Context::new();
    let sockets: Vec<Option<zmq::Socket>> = endpoints
        .iter()
        .map(|endpoint| {
            push(&context, endpoint)
                .inspect_err(|error| {
                    tracing::error!(
                        %endpoint,
                        %error,
                        "kvcr-peer-fetch cannot open a direct socket"
                    )
                })
                .ok()
        })
        .collect();
    // Message IDs must differ between runs of the router: a worker's log outlives one.
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_millis() as u64);
    loop {
        // `wait` ends this early, but not before the router has had the state to itself for a
        // moment, however many requests start waiting.
        std::thread::sleep(ROUND_GAP.min(tick));
        std::thread::park_timeout(tick.saturating_sub(ROUND_GAP));
        let Some(shared) = shared.upgrade() else {
            return;
        };
        let open: Vec<bool> = sockets
            .iter()
            .map(|socket| socket.as_ref().is_some_and(takes))
            .collect();
        shared.reach(&open);
        shared.round(stamp, &mut |worker, envelope| {
            sockets[worker]
                .as_ref()
                .is_some_and(|socket| socket.send(envelope, zmq::DONTWAIT).is_ok())
        });
    }
}

/// Install the plugin for `config`, or return the one already installed for the same
/// parameters: both roles list the hint with them.
fn install(config: Config) -> Result<Arc<Shared>, String> {
    config.validate()?;
    let mut active = ACTIVE
        .write()
        .map_err(|_| "kvcr-peer-fetch state is poisoned".to_string())?;
    if let Some(shared) = active.as_ref()
        && shared.config == config
    {
        return Ok(Arc::clone(shared));
    }
    let workers = config.workers.len();
    let mut state = State::new(workers);
    // With `direct`, nothing is moved or prefetched to a worker before the sender has seen
    // its socket take envelopes.
    for worker in &mut state.workers {
        worker.refusing = config.direct;
    }
    let shared = Arc::new(Shared {
        config,
        state: Mutex::new(state),
    });
    for worker in 0..workers {
        let weak = Arc::downgrade(&shared);
        std::thread::Builder::new()
            .name(format!("kvcr-peer-{worker}"))
            .spawn(move || observe(weak, worker))
            .map_err(|error| error.to_string())?;
    }
    if shared.config.direct {
        let weak = Arc::downgrade(&shared);
        let sender = std::thread::Builder::new()
            .name("kvcr-peer-send".to_string())
            .spawn(move || send_direct(weak))
            .map_err(|error| error.to_string())?;
        shared.state.lock().sender = Some(sender.thread().clone());
    }
    // Replacing the slot drops the previous plugin, whose observers then stop.
    let credit = Arc::downgrade(&shared);
    set_peer_cached_tokens(Some(Arc::new(move |query: &PeerCacheQuery<'_>| {
        credit
            .upgrade()
            .map_or_else(PeerCacheCredit::default, |shared| {
                shared
                    .state
                    .lock()
                    .credit(&shared.config, query, Instant::now())
            })
    })));
    *active = Some(Arc::clone(&shared));
    tracing::info!(
        workers,
        spill = shared.config.spill,
        prefetch = shared.config.prefetch,
        direct = shared.config.direct,
        spill_whole_prompts = shared.config.spill_whole_prompts,
        prefetch_over_gpu = shared.config.prefetch_over_gpu,
        prefetch_booked = shared.config.prefetch_booked,
        prefetch_queue_order = shared.config.prefetch_queue_order,
        release_promoted = shared.config.release_promoted,
        "kvcr-peer-fetch installed"
    );
    // Only when a parameter listens to a harness, so that the lines of an arm without them
    // are unchanged.
    if shared.config.announce_ttl_ms > 0 || shared.config.session_end {
        tracing::info!(
            announce_ttl_ms = shared.config.announce_ttl_ms,
            session_end = shared.config.session_end,
            announce_one_copy = shared.config.announce_one_copy,
            drop_grace_ms = shared.config.drop_grace_ms,
            "kvcr-peer-fetch harness"
        );
    }
    // Only with `next_turn_header` or `no_retain`.
    if !shared.config.next_turn_header.is_empty() || shared.config.no_retain {
        tracing::info!(
            next_turn_header = %shared.config.next_turn_header,
            local_prefill_tokens = shared.config.local_prefill_tokens.unwrap_or(0),
            announce_moves = shared.config.announce_moves,
            no_retain = shared.config.no_retain,
            "kvcr-peer-fetch next-turn"
        );
    }
    // Only with `reuse_limit_header`.
    if !shared.config.reuse_limit_header.is_empty() {
        tracing::info!(
            reuse_limit_header = %shared.config.reuse_limit_header,
            block_size = shared.config.block_size,
            drop_grace_ms = shared.config.drop_grace_ms,
            no_retain = shared.config.no_retain,
            "kvcr-peer-fetch reuse-limit"
        );
    }
    Ok(shared)
}

/// The value of the header `next_turn_header` names, as the frontend captured it: the new
/// input tokens of the session's next request. `None` unless the header came once with a
/// whole number: the plugin then knows nothing of the next turn, as without the header.
fn next_turn_tokens(values: Option<&Vec<String>>) -> Option<u64> {
    match values?.as_slice() {
        // Digits only: the number parser would also take a sign.
        [value] => Some(value.trim())
            .filter(|digits| digits.bytes().all(|byte| byte.is_ascii_digit()))
            .and_then(|digits| digits.parse().ok()),
        _ => None,
    }
}

/// What a request's harness says, from the session the router hands a hint policy at a
/// booking: the agent session and its `x-dynamo-session-final`, and with `next_turn_header`
/// the value of the header `header` names, which the frontend captures with the session.
/// `None` for a request without an agent session.
fn harness_words<'a>(header: &str, session: Option<&'a SessionContext>) -> Option<Words<'a>> {
    let session = session.filter(|session| !session.session_id().is_empty())?;
    Some(Words {
        session: session.session_id(),
        last: session.session_final(),
        next_tokens: match header.is_empty() {
            true => None,
            false => next_turn_tokens(session.agent_headers().get(header)),
        },
    })
}

/// With `reuse_limit_header`: the value of the header `header` names, as the frontend
/// captured it with the request's agent session: the number of leading tokens of the
/// request's prompt that a later request will start with. `None` without the parameter,
/// for a request without an agent session, and unless the header came once with a whole
/// number: the request is then handled as without the parameter.
fn reuse_limit(header: &str, session: Option<&SessionContext>) -> Option<u64> {
    if header.is_empty() {
        return None;
    }
    let session = session.filter(|session| !session.session_id().is_empty())?;
    next_turn_tokens(session.agent_headers().get(header))
}

/// After worker selection, hand the booked request its actions.
struct PeerFetch(Arc<Shared>);

impl HintPolicy for PeerFetch {
    fn build_hints(&self, context: &HintContext<'_>) -> Result<Vec<KvHintAction>, HintPolicyError> {
        // The request's agent session and its `x-dynamo-session-final`, which the router
        // hands every hint policy at every booking. With `next_turn_header`, also the value
        // of that header, which the frontend captures with the session: a whole number of
        // tokens, or it is as if the header were not there.
        let header = self.0.config.next_turn_header.as_str();
        let words = harness_words(header, context.session_context());
        // With `reuse_limit_header`, the value of that header in the same way.
        let header = self.0.config.reuse_limit_header.as_str();
        let limit = reuse_limit(header, context.session_context());
        Ok(self.0.book_with(
            context.worker_control_endpoint(),
            context.worker().worker_id,
            context.request_id(),
            context.routing_hashes().iter().map(|hash| hash.0),
            words,
            limit,
        ))
    }
}

pub(super) fn register(
    registry: &mut RouterPluginRegistry,
) -> Result<(), RouterPluginRegistryError> {
    // No default hosts: the hint runs only for the roles that list it.
    registry.register_hint_policy(
        TYPE,
        Arc::new(|parameters| {
            let config: Config = parameters.deserialize()?;
            let shared = install(config).map_err(HintPolicyProviderError::new)?;
            Ok(HintPolicyConstructor::shared(PeerFetch(shared)))
        }),
        std::iter::empty::<HintHost>(),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use dynamo_kv_router::plugins::experimental::kv_events::BlockHashValue;

    use super::*;

    const P: usize = 0;
    const D: usize = 1;
    const D1: usize = 2;

    fn parameters(decodes: usize, pool_blocks: usize) -> serde_json::Value {
        let mut workers = vec![serde_json::json!({
            "name": "prefill", "role": "prefill", "control": "tcp://p:1",
            "events": "tcp://p:2", "topic": "p", "pool_blocks": pool_blocks,
        })];
        for index in 0..decodes {
            workers.push(serde_json::json!({
                "name": format!("decode{index}"), "role": "decode",
                "control": format!("tcp://d{index}:1"), "events": format!("tcp://d{index}:2"),
                "topic": format!("d{index}"), "pool_blocks": pool_blocks,
            }));
        }
        serde_json::json!({"block_size": 4, "workers": workers})
    }

    /// One prefill worker and `decodes` decode workers without pools.
    fn config(decodes: usize) -> Config {
        let config: Config = serde_json::from_value(parameters(decodes, 0)).unwrap();
        config.validate().unwrap();
        config
    }

    /// The same with a pool of ten slots on every worker, moving at 9 down to 7, no idle wait.
    fn pooled(decodes: usize) -> Config {
        let mut value = parameters(decodes, 10);
        value["spill"] = true.into();
        value["prefetch"] = true.into();
        value["local_prefill_tokens"] = 8.into();
        value["high_watermark"] = 0.9.into();
        value["low_watermark"] = 0.7.into();
        value["min_idle_ms"] = 0.into();
        let config: Config = serde_json::from_value(value).unwrap();
        config.validate().unwrap();
        config
    }

    /// A state that knows the ancestry of `sessions` prompts of `len` blocks. Session `s` block
    /// `i` has engine hash `s * 100 + i` and token-block hash `s * 1000 + i`.
    fn known(config: &Config, sessions: u64, len: u64) -> State {
        let mut state = State::new(config.workers.len());
        for worker in &mut state.workers {
            worker.cursor = Some(1);
        }
        for s in 1..=sessions {
            let mut parent = None;
            for i in 0..len {
                state.children.insert((parent, s * 1000 + i), s * 100 + i);
                parent = Some(s * 100 + i);
            }
        }
        state
    }

    fn prompt(session: u64, len: u64) -> Vec<u64> {
        (0..len).map(|i| session * 1000 + i).collect()
    }

    fn blocks(session: u64, range: std::ops::Range<u64>) -> Vec<u64> {
        range.map(|i| session * 100 + i).collect()
    }

    fn fetch(
        state: &mut State,
        config: &Config,
        worker: usize,
        prompt: Vec<u64>,
    ) -> Option<(usize, Vec<u64>, usize)> {
        let chain = state.chain(config, prompt);
        state.fetch(config, worker, &chain)
    }

    fn query<'a>(
        id: &'a str,
        worker_id: u64,
        prompt: &'a [u64],
        cached: usize,
    ) -> PeerCacheQuery<'a> {
        PeerCacheQuery {
            request_id: id,
            worker_id,
            block_hashes: prompt,
            prompt_tokens: prompt.len() * 4,
            cached_tokens: cached,
        }
    }

    fn secs(seconds: u64) -> Duration {
        Duration::from_secs(seconds)
    }

    fn stored_event(
        hashes: &[u64],
        parent: Option<u64>,
        tokens: Vec<u32>,
        medium: Option<&str>,
        ownership: Option<&str>,
    ) -> RawKvEvent {
        RawKvEvent::BlockStored {
            block_hashes: hashes
                .iter()
                .copied()
                .map(BlockHashValue::Unsigned)
                .collect(),
            parent_block_hash: parent.map(BlockHashValue::Unsigned),
            block_size: if tokens.is_empty() { 0 } else { 4 },
            token_ids: tokens,
            medium: medium.map(str::to_owned),
            lora_name: None,
            cache_namespace: None,
            block_mm_infos: None,
            is_eagle: None,
            group_idx: Some(0),
            kv_cache_spec_kind: Some(KvCacheSpecKind::FullAttention),
            kv_cache_spec_sliding_window: None,
            locality: None,
            ownership: ownership.map(str::to_owned),
            session_id: None,
        }
    }

    fn removed_event(hashes: &[u64], medium: Option<&str>, ownership: Option<&str>) -> RawKvEvent {
        RawKvEvent::BlockRemoved {
            block_hashes: hashes
                .iter()
                .copied()
                .map(BlockHashValue::Unsigned)
                .collect(),
            medium: medium.map(str::to_owned),
            group_idx: Some(0),
            kv_cache_spec_kind: None,
            kv_cache_spec_sliding_window: None,
            locality: None,
            ownership: ownership.map(str::to_owned),
        }
    }

    #[test]
    fn a_prefill_booking_fetches_the_prefix_a_decode_worker_holds_in_host_memory() {
        let config = config(1);
        let now = Instant::now();
        let mut state = known(&config, 1, 6);
        state.store(D, &blocks(1, 0..4), HOST, now);
        assert_eq!(
            fetch(&mut state, &config, P, prompt(1, 6)),
            Some((D, blocks(1, 0..4), 4))
        );
        assert_eq!(state.counters.fetch_hints, 1);
        assert_eq!(state.counters.fetch_blocks, 4);
    }

    #[test]
    fn a_decode_booking_fetches_from_the_prefill_worker_the_same_way() {
        let config = config(1);
        let now = Instant::now();
        let mut state = known(&config, 1, 6);
        state.store(P, &blocks(1, 0..3), POOL, now);
        state.store(D, &blocks(1, 0..1), GPU, now);
        // Block 0 is named too: decode may have dropped it by the time the request runs.
        assert_eq!(
            fetch(&mut state, &config, D, prompt(1, 6)),
            Some((P, blocks(1, 0..3), 2))
        );
    }

    #[test]
    fn the_peer_that_adds_the_most_is_the_one_source() {
        let config = config(3);
        let now = Instant::now();
        let mut state = known(&config, 1, 8);
        state.store(D, &blocks(1, 0..3), HOST, now);
        state.store(D1, &blocks(1, 0..6), HOST, now);
        // A third decode worker fetches from the peer that reaches furthest, not from both.
        assert_eq!(
            fetch(&mut state, &config, 3, prompt(1, 8)),
            Some((D1, blocks(1, 0..6), 6))
        );
        // Equal peers: the first one.
        state.store(D, &blocks(1, 3..6), HOST, now);
        assert_eq!(fetch(&mut state, &config, 3, prompt(1, 8)).unwrap().0, D);
        // A decode worker's host tier before the prefill worker's, although prefill comes first.
        state.store(P, &blocks(1, 0..6), HOST, now);
        assert_eq!(fetch(&mut state, &config, 3, prompt(1, 8)).unwrap().0, D);
        // A pool before either, even one block short, but not when it adds much less.
        let mut config = config;
        config.min_fetch_blocks = 2;
        state.store(D1, &blocks(1, 0..5), POOL, now);
        state.remove(D1, &blocks(1, 5..6), HOST);
        state.remove(D1, &blocks(1, 0..5), HOST);
        assert_eq!(
            fetch(&mut state, &config, 3, prompt(1, 8)),
            Some((D1, blocks(1, 0..5), 5))
        );
        state.remove(D1, &blocks(1, 3..5), POOL);
        assert_eq!(fetch(&mut state, &config, 3, prompt(1, 8)).unwrap().0, D);
    }

    #[test]
    fn a_block_only_on_the_peers_gpu_cannot_be_fetched() {
        let config = config(1);
        let now = Instant::now();
        let mut state = known(&config, 1, 4);
        state.store(D, &blocks(1, 0..2), GPU, now);
        assert_eq!(fetch(&mut state, &config, P, prompt(1, 4)), None);
        state.store(D, &blocks(1, 0..1), HOST, now);
        assert_eq!(
            fetch(&mut state, &config, P, prompt(1, 4)),
            Some((D, blocks(1, 0..1), 1))
        );
    }

    #[test]
    fn blocks_behind_a_gap_are_not_fetched_and_the_bookers_own_host_blocks_bridge_one() {
        let config = config(1);
        let now = Instant::now();
        let mut state = known(&config, 1, 6);
        state.store(D, &[100, 102, 103], HOST, now);
        // 101 is on neither worker, so the engine's lookup stops there.
        assert_eq!(
            fetch(&mut state, &config, P, prompt(1, 6)),
            Some((D, vec![100], 1))
        );
        // A GPU block behind a missing one is no use to the engine: its GPU cache serves only
        // the head of a prompt.
        state.store(P, &[101], GPU, now);
        assert_eq!(
            fetch(&mut state, &config, P, prompt(1, 6)),
            Some((D, vec![100], 1))
        );
        // With 101 in the booked worker's host memory the lookup carries on to what the peer
        // holds.
        state.store(P, &[101], HOST, now);
        assert_eq!(
            fetch(&mut state, &config, P, prompt(1, 6)),
            Some((D, vec![100, 102, 103], 3))
        );
    }

    #[test]
    fn a_fetch_must_bring_at_least_as_much_as_it_puts_at_risk() {
        let config = config(1);
        let now = Instant::now();
        let mut state = known(&config, 1, 8);
        // Prefill holds six of the eight in its host tier and decode holds only the last two:
        // two more are not worth putting those six at risk.
        state.store(D, &blocks(1, 6..8), HOST, now);
        state.store(P, &blocks(1, 0..6), HOST, now);
        assert_eq!(fetch(&mut state, &config, P, prompt(1, 8)), None);
        // When decode holds the six as well they are named and come back with the fetch if
        // prefill drops them, so the two are fetched.
        state.store(D, &blocks(1, 0..6), HOST, now);
        assert_eq!(
            fetch(&mut state, &config, P, prompt(1, 8)),
            Some((D, blocks(1, 0..8), 2))
        );
        // Holding two, it fetches, and its own two are named with the rest.
        let mut state = known(&config, 1, 8);
        state.store(D, &blocks(1, 0..8), HOST, now);
        state.store(P, &blocks(1, 0..2), GPU, now);
        assert_eq!(
            fetch(&mut state, &config, P, prompt(1, 8)),
            Some((D, blocks(1, 0..8), 6))
        );
        // Six in its own pool are not at risk: it can read them again.
        let mut state = known(&config, 1, 8);
        state.store(D, &blocks(1, 0..8), HOST, now);
        state.store(P, &blocks(1, 0..6), POOL, now);
        assert_eq!(
            fetch(&mut state, &config, P, prompt(1, 8)),
            Some((D, blocks(1, 0..8), 2))
        );
    }

    #[test]
    fn insurance_names_a_peers_copy_of_a_prefix_the_worker_holds_itself() {
        let mut config = config(2);
        let now = Instant::now();
        let mut state = known(&config, 1, 6);
        state.store(D, &blocks(1, 0..4), HOST, now);
        state.store(D1, &blocks(1, 0..4), HOST, now);
        // Off unless asked for: the worker holds all there is.
        assert_eq!(fetch(&mut state, &config, D, prompt(1, 6)), None);
        config.insure = true;
        assert_eq!(
            fetch(&mut state, &config, D, prompt(1, 6)),
            Some((D1, blocks(1, 0..4), 0))
        );
        assert_eq!((state.counters.insure_hints, state.counters.fetch_hints), (1, 0));
        // A peer that could add a block, too few for a fetch of its own, is named all the
        // same, and the block comes along.
        config.min_fetch_blocks = 2;
        state.store(D1, &blocks(1, 4..5), HOST, now);
        assert_eq!(
            fetch(&mut state, &config, D, prompt(1, 6)),
            Some((D1, blocks(1, 0..5), 1))
        );
        assert_eq!((state.counters.insure_hints, state.counters.fetch_hints), (2, 0));
        // A prefix the worker holds only on its GPU is insured too: the requests ahead of this
        // one in the engine can push it out.
        let mut state = known(&config, 1, 6);
        state.store(P, &blocks(1, 0..4), GPU, now);
        state.store(D, &blocks(1, 0..4), POOL, now);
        assert_eq!(
            fetch(&mut state, &config, P, prompt(1, 6)),
            Some((D, blocks(1, 0..4), 0))
        );
        // A decode worker before a prefill worker when both hold as much.
        state.store(D1, &blocks(1, 0..4), GPU, now);
        state.store(P, &blocks(1, 0..4), HOST, now);
        assert_eq!(fetch(&mut state, &config, D1, prompt(1, 6)).unwrap().0, D);
        // Too little to name.
        config.min_fetch_blocks = 5;
        assert_eq!(fetch(&mut state, &config, D1, prompt(1, 6)), None);
    }

    /// Two prefill workers (0 and 1) and one decode worker (2), each with `pool_blocks` slots.
    fn two_prefill(pool_blocks: usize) -> Config {
        let worker = |name: &str, role: &str| {
            serde_json::json!({
                "name": name, "role": role, "control": format!("tcp://{name}:1"),
                "events": format!("tcp://{name}:2"), "topic": name, "pool_blocks": pool_blocks,
            })
        };
        let mut value = serde_json::json!({"block_size": 4, "workers": [
            worker("prefill", "prefill"), worker("prefill1", "prefill"), worker("decode", "decode"),
        ]});
        if pool_blocks > 0 {
            value["prefetch"] = true.into();
            value["local_prefill_tokens"] = 8.into();
        }
        let config: Config = serde_json::from_value(value).unwrap();
        config.validate().unwrap();
        config
    }

    #[test]
    fn with_two_prefill_workers_the_queue_is_credited_with_the_least_either_could_reuse() {
        let config = two_prefill(0);
        let now = Instant::now();
        let mut state = known(&config, 1, 6);
        let prompt = prompt(1, 6);
        // The first prefill worker has four blocks on its GPU, which the second cannot fetch.
        state.store(0, &blocks(1, 0..4), GPU, now);
        let credit = state.credit(&config, &query("a", 7, &prompt, 0), now);
        assert_eq!(credit.prefill_cached_tokens, 0);
        // Three in the decode worker's host tier are within reach of both.
        state.store(2, &blocks(1, 0..3), HOST, now);
        let credit = state.credit(&config, &query("a", 7, &prompt, 12), now);
        assert_eq!(credit.prefill_cached_tokens, 12);
        // Each booking still gets the fetch for the worker it is booked on.
        assert_eq!(fetch(&mut state, &config, 0, prompt.clone()), None);
        assert_eq!(
            fetch(&mut state, &config, 1, prompt),
            Some((2, blocks(1, 0..3), 3))
        );
    }

    #[test]
    fn with_two_prefill_pools_waiting_prefixes_go_to_the_one_with_more_room() {
        let config = two_prefill(10);
        let start = Instant::now();
        let mut state = known(&config, 2, 6);
        state.workers[2].router_id = Some(71);
        state.store(2, &blocks(1, 0..3), POOL, start);
        state.store(2, &blocks(2, 0..3), POOL, start);
        // The first prefill pool is nearly full of blocks nobody waits for; the second is empty.
        state.store(0, &[901, 902, 903, 904, 905, 906, 907, 908], POOL, start);
        let (first, second) = (prompt(1, 6), prompt(2, 6));
        state.credit(&config, &query("a", 71, &first, 0), start);
        state.credit(&config, &query("b", 71, &second, 0), start);
        assert_eq!(state.waiting.len(), 2);
        let (mut budget, mut actions) = (4, Transfers::new());
        state.prefetches(&config, 2, &mut budget, start, &mut actions);
        let six: Vec<u64> = blocks(1, 0..3).into_iter().chain(blocks(2, 0..3)).collect();
        assert_eq!(actions, vec![(Kind::Prefetch, 1, six)]);
        // Neither pool makes room: the second has it, and the first is not where they go.
        actions.clear();
        state.make_room(&config, 0, &mut budget, start, &mut actions);
        state.make_room(&config, 1, &mut budget, start, &mut actions);
        assert!(actions.is_empty());
        // A prefix that one prefill worker holds is not sent to the other.
        let mut state = known(&config, 1, 6);
        state.workers[2].router_id = Some(71);
        state.store(2, &blocks(1, 0..3), POOL, start);
        state.store(0, &blocks(1, 0..3), HOST, start);
        state.credit(&config, &query("a", 71, &first, 0), start);
        state.prefetches(&config, 2, &mut budget, start, &mut actions);
        assert!(actions.is_empty());
    }

    #[test]
    fn min_fetch_blocks_keeps_small_fetches_out() {
        let mut config = config(1);
        config.min_fetch_blocks = 3;
        let now = Instant::now();
        let mut state = known(&config, 1, 4);
        state.store(D, &blocks(1, 0..2), HOST, now);
        assert_eq!(fetch(&mut state, &config, P, prompt(1, 4)), None);
        state.store(D, &blocks(1, 2..3), HOST, now);
        assert_eq!(
            fetch(&mut state, &config, P, prompt(1, 4)),
            Some((D, blocks(1, 0..3), 3))
        );
        assert_eq!(state.counters.fetch_hints, 1);
    }

    #[test]
    fn credit_is_what_the_previewed_decode_worker_can_fetch_past_the_routers_figure() {
        let config = config(2);
        let now = Instant::now();
        let mut state = known(&config, 1, 8);
        state.workers[D].router_id = Some(71);
        state.workers[D1].router_id = Some(72);
        // The first decode worker holds two blocks, which the router credits as 8 tokens. The
        // second holds five.
        state.store(D, &blocks(1, 0..2), HOST, now);
        state.store(D1, &blocks(1, 0..5), HOST, now);
        let prompt = prompt(1, 8);
        let credit = state.credit(&config, &query("r", 71, &prompt, 8), now);
        assert_eq!(credit.decode_tokens, 12);
        // The prefill worker could fetch the same five blocks if the request went there.
        assert_eq!(credit.prefill_cached_tokens, 20);
        assert_eq!(state.counters.credits, 1);
        assert_eq!(state.counters.credit_blocks, 3);
        // The router may credit more than this inventory reaches; credit never goes negative.
        let decode = |state: &mut State, worker_id: u64, cached: usize| {
            state
                .credit(&config, &query("r", worker_id, &prompt, cached), now)
                .decode_tokens
        };
        assert_eq!(decode(&mut state, 71, 40), 0);
        // The worker that holds the five has nothing to fetch, and an unknown worker gets none.
        assert_eq!(decode(&mut state, 72, 20), 0);
        assert_eq!(decode(&mut state, 99, 0), 0);
        assert_eq!(state.counters.credits, 1);
        // The booking carries the fetch the credit stood for.
        assert_eq!(
            fetch(&mut state, &config, D, prompt.clone()),
            Some((D1, blocks(1, 0..5), 3))
        );
    }

    #[test]
    fn a_single_decode_worker_is_credited_before_its_first_booking() {
        let config = config(1);
        let now = Instant::now();
        let mut state = known(&config, 1, 4);
        state.store(P, &blocks(1, 0..4), HOST, now);
        let prompt = prompt(1, 4);
        let credit = state.credit(&config, &query("r", 5, &prompt, 0), now);
        assert_eq!((credit.decode_tokens, credit.prefill_cached_tokens), (16, 16));
        // No fetch, no credit: what prefill holds only on its GPU cannot be fetched, and what
        // decode holds itself outside a pool is the router's to count.
        let mut state = known(&config, 1, 4);
        state.store(P, &blocks(1, 0..2), GPU, now);
        state.store(D, &blocks(1, 0..4), HOST, now);
        let credit = state.credit(&config, &query("r", 5, &prompt, 0), now);
        assert_eq!(credit.decode_tokens, 0);
        // On the prefill hop, prefill holds two blocks itself and can fetch the other two.
        assert_eq!(credit.prefill_cached_tokens, 16);
    }

    #[test]
    fn a_decode_workers_own_pool_is_credited_because_the_router_does_not_see_it() {
        let config = pooled(1);
        let now = Instant::now();
        let mut state = known(&config, 1, 6);
        state.store(D, &blocks(1, 0..2), GPU, now);
        state.store(D, &blocks(1, 0..5), POOL, now);
        // The router counted the two GPU blocks; three more are in the pool.
        let prompt = prompt(1, 6);
        let credit = state.credit(&config, &query("r", 5, &prompt, 8), now);
        assert_eq!(credit.decode_tokens, 12);
        // 24 - 20 = 4 tokens to compute is under the threshold of 8: no prefill hop expected.
        assert!(state.waiting.is_empty());
    }

    #[test]
    fn with_forget_local_turns_a_waiting_request_prefilled_on_its_decode_worker_waits_no_longer() {
        let now = Instant::now();
        let prompt = prompt(1, 6);
        // Three of six blocks cached: 12 new tokens, over the threshold of 8, so the plugin
        // expects the prefill hop and keeps the request's blocks for it.
        let expected_on_the_hop = |forget: bool| {
            let mut config = pooled(1);
            config.forget_local_turns = forget;
            config.validate().unwrap();
            let mut state = known(&config, 1, 6);
            state.workers[D].router_id = Some(71);
            state.store(D, &blocks(1, 0..3), POOL, now);
            state.credit(&config, &query("large", 71, &prompt, 0), now);
            assert_eq!(state.waiting.len(), 1);
            assert_eq!(state.needed().len(), 6);
            Shared {
                config,
                state: Mutex::new(state),
            }
        };
        // The router prefills it on the decode worker after all: a decode booking with no
        // prefill booking before it. Without the switch the plugin goes on waiting for it
        // and keeps its prefix, as it did before the switch.
        let shared = expected_on_the_hop(false);
        shared.booked(Some("tcp://d0:1"), 71, "large", prompt.clone(), None);
        {
            let state = shared.state.lock();
            assert_eq!(state.waiting.len(), 1);
            assert_eq!(state.needed().len(), 6);
        }
        // With it nothing waits for a prefill worker any more.
        let shared = expected_on_the_hop(true);
        shared.booked(Some("tcp://d0:1"), 71, "large", prompt.clone(), None);
        {
            let state = shared.state.lock();
            assert!(state.waiting.is_empty());
            assert!(state.needed().is_empty());
        }
        // Off unless asked for, a switch, and read only by a plugin that knows the router's
        // threshold and so notes which requests will take the hop.
        assert!(!pooled(1).forget_local_turns);
        assert!(check(|v| v["forget_local_turns"] = 1.into()).is_err());
        assert_eq!(
            check(|v| v["forget_local_turns"] = true.into()),
            Err("forget_local_turns needs local_prefill_tokens".to_string())
        );
        assert!(
            check(|v| {
                v["local_prefill_tokens"] = 8.into();
                v["forget_local_turns"] = true.into();
            })
            .is_ok()
        );

        // A request that takes the hop is untouched: its prefill booking ends the wait and
        // its decode booking is the hand-off.
        shared
            .state
            .lock()
            .credit(&shared.config, &query("hop", 71, &prompt, 0), now);
        assert_eq!(shared.state.lock().waiting.len(), 1);
        shared.booked(Some("tcp://p:1"), 1, "hop", prompt.clone(), None);
        assert!(shared.state.lock().waiting.is_empty());
        assert_eq!(shared.state.lock().hops.len(), 1);
        shared.booked(Some("tcp://d0:1"), 71, "hop", prompt, None);
        assert!(shared.state.lock().hops.is_empty());
    }

    #[test]
    fn a_request_that_will_take_the_prefill_hop_has_its_prefix_prefetched() {
        let config = pooled(2);
        let start = Instant::now();
        let mut state = known(&config, 2, 6);
        state.workers[D].router_id = Some(71);
        state.workers[D1].router_id = Some(72);
        state.store(D, &blocks(1, 0..3), POOL, start);
        state.store(D1, &blocks(2, 0..4), POOL, start);
        // Session 1 has three of six blocks cached: 12 new tokens, over the threshold of 8.
        let first = prompt(1, 6);
        let credit = state.credit(&config, &query("a", 71, &first, 0), start);
        assert_eq!((credit.decode_tokens, credit.prefill_cached_tokens), (12, 12));
        let second = prompt(2, 6);
        state.credit(&config, &query("b", 72, &second, 0), start);
        // Seen twice, counted once.
        state.credit(&config, &query("b", 72, &second, 0), start);
        assert_eq!(state.waiting.len(), 2);
        assert_eq!(state.counters.expected_hops, 2);

        // Each decode worker is told to copy what it holds of the waiting prefixes.
        let (mut budget, mut actions) = (4, Transfers::new());
        state.prefetches(&config, D, &mut budget, start, &mut actions);
        assert_eq!(actions, vec![(Kind::Prefetch, P, blocks(1, 0..3))]);
        // Blocks on their way are not named again, and prefill itself is never a source.
        state.prefetches(&config, D, &mut budget, start, &mut actions);
        state.prefetches(&config, P, &mut budget, start, &mut actions);
        assert_eq!(actions.len(), 1);
        state.prefetches(&config, D1, &mut budget, start, &mut actions);
        assert_eq!(actions[1], (Kind::Prefetch, P, blocks(2, 0..4)));
        assert_eq!(state.counters.prefetch_blocks, 7);

        // Their arrival in prefill's pool confirms them, and the prefill booking ends the wait.
        state.store(P, &blocks(1, 0..3), POOL, start);
        assert_eq!(state.counters.confirmed_blocks, 3);
        assert_eq!(state.transfers.len(), 4);
        state.hop_started("a", &[]);
        assert_eq!(state.waiting.len(), 1);
        // The prefill booking then finds the prefix in its own pool and fetches nothing.
        assert_eq!(fetch(&mut state, &config, P, first), None);
    }

    #[test]
    fn spill_leaves_waiting_prefixes_and_the_prefill_pool_alone() {
        let config = pooled(1);
        let start = Instant::now();
        let mut state = known(&config, 3, 8);
        for session in 1..=3 {
            state.store(D, &blocks(session, 0..3), POOL, start);
        }
        // The first session's next request will take the prefill hop.
        let waiting = prompt(1, 8);
        state.credit(&config, &query("a", 5, &waiting, 0), start);
        assert_eq!(state.waiting.len(), 1);
        let (mut budget, mut actions) = (4, Transfers::new());
        state.spill(&config, D, &mut budget, start + secs(10), &mut actions);
        // Its prefix stays where a prefetch or a fetch can find it; other blocks go.
        assert_eq!(actions, vec![(Kind::Move, P, vec![200, 201])]);
        // A block on its way out is no longer on offer to a peer.
        assert!(!state.copyable(D, &200) && !state.in_pool(D, &200));
        assert!(state.copyable(D, &202));
        // The prefill worker's own pool is never spilled, however full.
        let full: Vec<u64> = (900..910).collect();
        state.store(P, &full, POOL, start);
        actions.clear();
        state.spill(&config, P, &mut budget, start + secs(60), &mut actions);
        assert!(actions.is_empty());
    }

    #[test]
    fn waiting_prefixes_can_go_by_move_which_frees_the_decode_pool() {
        let mut config = pooled(1);
        config.prefetch_moves = true;
        let now = Instant::now();
        let mut state = known(&config, 1, 8);
        state.store(D, &blocks(1, 0..4), POOL, now);
        let waiting = prompt(1, 8);
        state.credit(&config, &query("a", 5, &waiting, 0), now);
        let (mut budget, mut actions) = (4, Transfers::new());
        state.prefetches(&config, D, &mut budget, now, &mut actions);
        assert_eq!(actions, vec![(Kind::Move, P, blocks(1, 0..4))]);
        assert_eq!((state.counters.moved_blocks, state.counters.prefetch_blocks), (4, 0));
        // The source dropping them confirms it, and they count as gone from its pool before.
        assert_eq!(state.room(&config, P), 6);
        state.remove(D, &blocks(1, 0..4), POOL);
        assert_eq!(state.counters.confirmed_blocks, 4);
        assert_eq!(state.workers[D].pool, 0);
    }

    #[test]
    fn the_prefill_pool_drops_what_nobody_needs_and_takes_blocks_only_into_free_slots() {
        let config = pooled(1);
        let start = Instant::now();
        let mut state = known(&config, 4, 8);
        for session in 1..=3 {
            state.store(D, &blocks(session, 0..4), POOL, start);
        }
        // Prefill's pool of ten is full: four blocks of a request running there, and six that
        // nobody is waiting for, two of them older.
        state.store(P, &blocks(4, 0..4), POOL, start);
        state.hop_started("running", &blocks(4, 0..4));
        state.store(P, &[901, 902], POOL, start);
        state.store(P, &[903, 904, 905, 906], POOL, start + secs(5));
        let (first, second) = (prompt(1, 8), prompt(2, 8));
        state.credit(&config, &query("a", 5, &first, 0), start + secs(6));
        state.credit(&config, &query("b", 5, &second, 0), start + secs(6));
        // No free slot, so nothing is prefetched: KVCR would evict the running request's prefix.
        let (mut budget, mut actions) = (4, Transfers::new());
        state.prefetches(&config, D, &mut budget, start + secs(7), &mut actions);
        assert!(actions.is_empty());
        // A prefill booking drops what nobody needs, oldest first: eight blocks are wanted and
        // only six can go.
        state.make_room(&config, P, &mut budget, start + secs(7), &mut actions);
        assert_eq!(
            actions,
            vec![(Kind::Invalidate, P, vec![901, 902, 903, 904, 905, 906])]
        );
        assert_eq!(state.counters.invalidated_blocks, 6);
        // Named blocks are not named twice, and a decode worker's pool is never managed.
        state.make_room(&config, P, &mut budget, start + secs(7), &mut actions);
        state.make_room(&config, D, &mut budget, start + secs(7), &mut actions);
        assert_eq!(actions.len(), 1);
        // Their removal confirms it and frees six slots, which the oldest waiting request gets
        // first.
        state.remove(P, &[901, 902, 903, 904, 905, 906], POOL);
        assert_eq!(state.counters.confirmed_blocks, 6);
        actions.clear();
        state.prefetches(&config, D, &mut budget, start + secs(8), &mut actions);
        let six: Vec<u64> = blocks(1, 0..4).into_iter().chain(blocks(2, 0..2)).collect();
        assert_eq!(actions, vec![(Kind::Prefetch, P, six)]);
    }

    #[test]
    fn headroom_in_the_prefill_pool_is_made_from_blocks_nobody_needs() {
        let mut config = pooled(1);
        config.pool_headroom_blocks = 3;
        let start = Instant::now();
        let mut state = known(&config, 1, 4);
        // Prefill's pool of ten is full: four blocks of a request running there and six others.
        state.store(P, &blocks(1, 0..4), POOL, start);
        state.hop_started("running", &blocks(1, 0..4));
        state.store(P, &[901, 902, 903], POOL, start);
        state.store(P, &[904, 905, 906], POOL, start + secs(5));
        let (mut budget, mut actions) = (4, Transfers::new());
        state.make_room(&config, P, &mut budget, start + secs(7), &mut actions);
        assert_eq!(actions, vec![(Kind::Invalidate, P, vec![901, 902, 903])]);
        // With the headroom there, nothing more goes.
        state.remove(P, &[901, 902, 903], POOL);
        actions.clear();
        state.make_room(&config, P, &mut budget, start + secs(8), &mut actions);
        assert!(actions.is_empty());
    }

    #[test]
    fn a_tight_pool_moves_its_coldest_blocks_tail_first_to_the_pool_with_most_room() {
        let config = pooled(2);
        let start = Instant::now();
        let mut state = known(&config, 3, 3);
        // The first decode worker's pool of ten holds nine blocks: three prompts.
        for session in 1..=3 {
            state.store(D, &blocks(session, 0..3), POOL, start);
            let chain = state.chain(&config, prompt(session, 3));
            state.touch(&chain, start + secs(session));
        }
        // The other decode worker's pool is half full, prefill's is empty.
        state.store(D1, &[901, 902, 903, 904, 905], POOL, start);
        let (mut budget, mut actions) = (4, Transfers::new());
        state.spill(&config, D, &mut budget, start + secs(10), &mut actions);
        // Nine down to seven: the oldest prompt's tail goes first, to the emptiest pool.
        assert_eq!(actions, vec![(Kind::Move, P, vec![102, 101])]);
        assert_eq!(state.counters.moved_blocks, 2);
        // Named blocks count as gone, so nothing more moves until the pool fills again.
        state.spill(&config, D, &mut budget, start + secs(10), &mut actions);
        assert_eq!(actions.len(), 1);
        // The source dropping them confirms the move.
        state.remove(D, &[102, 101], POOL);
        assert_eq!(state.counters.confirmed_blocks, 2);
        assert!(state.transfers.is_empty());
        assert_eq!(state.workers[D].pool, 7);
    }

    #[test]
    fn a_block_another_pool_already_holds_moves_there_for_free() {
        let config = pooled(2);
        let start = Instant::now();
        let mut state = known(&config, 3, 3);
        for session in 1..=3 {
            state.store(D, &blocks(session, 0..3), POOL, start);
            let chain = state.chain(&config, prompt(session, 3));
            state.touch(&chain, start + secs(session));
        }
        // The other decode worker's pool is full and holds a copy of the oldest prompt's tail.
        state.store(
            D1,
            &[102, 911, 912, 913, 914, 915, 916, 917, 918, 919],
            POOL,
            start,
        );
        // Prefill's pool has room for two more below its low watermark.
        state.store(P, &[921, 922, 923, 924, 925], POOL, start);
        let (mut budget, mut actions) = (4, Transfers::new());
        state.spill(&config, D, &mut budget, start + secs(10), &mut actions);
        assert_eq!(
            actions,
            vec![(Kind::Move, P, vec![101]), (Kind::Move, D1, vec![102])]
        );
        assert_eq!(state.counters.moved_duplicates, 1);
    }

    #[test]
    fn a_prompts_blocks_follow_the_ones_that_moved_before() {
        let config = pooled(2);
        let start = Instant::now();
        let mut state = known(&config, 3, 3);
        for session in 1..=3 {
            state.store(D, &blocks(session, 0..3), POOL, start);
            let chain = state.chain(&config, prompt(session, 3));
            state.touch(&chain, start + secs(session));
        }
        let (mut budget, mut actions) = (4, Transfers::new());
        state.spill(&config, D, &mut budget, start + secs(10), &mut actions);
        assert_eq!(actions, vec![(Kind::Move, P, vec![102, 101])]);
        state.remove(D, &[102, 101], POOL);
        state.store(P, &[102, 101], POOL, start + secs(11));
        // Prefill's pool fills up with other blocks, so the other decode worker's pool is now
        // the emptier one. The first prompt's last block still goes where its others went.
        state.store(P, &[921, 922, 923], POOL, start);
        state.store(D, &blocks(2, 0..3), POOL, start);
        state.store(D, &[931, 932], POOL, start + secs(20));
        actions.clear();
        state.spill(&config, D, &mut budget, start + secs(30), &mut actions);
        assert_eq!(
            actions,
            vec![(Kind::Move, P, vec![100]), (Kind::Move, D1, vec![202])]
        );
    }

    #[test]
    fn nothing_moves_below_the_high_watermark_or_within_the_idle_time_or_without_room() {
        let mut config = pooled(1);
        let start = Instant::now();
        let mut state = known(&config, 3, 3);
        state.store(D, &blocks(1, 0..3), POOL, start);
        state.store(D, &blocks(2, 0..3), POOL, start);
        let (mut budget, mut actions) = (4, Transfers::new());
        state.spill(&config, D, &mut budget, start + secs(10), &mut actions);
        assert!(actions.is_empty());
        state.store(D, &blocks(3, 0..3), POOL, start);
        // Used a moment ago.
        config.min_idle_ms = 30_000;
        state.spill(&config, D, &mut budget, start + secs(10), &mut actions);
        assert!(actions.is_empty());
        // Idle long enough, but the only other pool is full of other blocks.
        let full: Vec<u64> = (900..910).collect();
        state.store(P, &full, POOL, start);
        state.spill(&config, D, &mut budget, start + secs(60), &mut actions);
        assert!(actions.is_empty());
        // A worker that has not been heard from is not spilled.
        state.remove(P, &full, POOL);
        state.workers[D].cursor = None;
        state.spill(&config, D, &mut budget, start + secs(60), &mut actions);
        assert!(actions.is_empty());
    }

    #[test]
    fn unconfirmed_transfers_and_waits_expire() {
        let config = pooled(1);
        let start = Instant::now();
        let mut state = known(&config, 3, 3);
        for session in 1..=3 {
            state.store(D, &blocks(session, 0..3), POOL, start);
        }
        let (mut budget, mut actions) = (4, Transfers::new());
        state.spill(&config, D, &mut budget, start + secs(1), &mut actions);
        assert_eq!(state.transfers.len(), 2);
        state.wait("a", vec![101], start);
        state.expire(&config, start + secs(20));
        assert_eq!((state.transfers.len(), state.waiting.len()), (2, 1));
        state.expire(&config, start + secs(40));
        assert_eq!((state.transfers.len(), state.waiting.len()), (0, 1));
        assert_eq!(state.counters.expired_blocks, 2);
        state.expire(&config, start + secs(400));
        assert!(state.waiting.is_empty());
    }

    #[test]
    fn events_teach_ancestry_place_blocks_by_tier_and_count_the_pool() {
        let config = config(1);
        let now = Instant::now();
        let mut state = State::new(2);
        let tokens: Vec<u32> = (0..8).collect();
        let locals = compute_block_hash_for_seq(&tokens, 4, Default::default());
        // The GPU store teaches both blocks; the host store that follows carries tokens too.
        state.apply(
            &config,
            P,
            stored_event(&[11, 12], None, tokens.clone(), None, None),
            now,
        );
        assert_eq!(state.children[&(None, locals[0].0)], 11);
        assert_eq!(state.children[&(Some(11), locals[1].0)], 12);
        assert_eq!(state.workers[P].held[&11], GPU);
        state.apply(
            &config,
            P,
            stored_event(&[11, 12], None, tokens, Some("CPU"), None),
            now,
        );
        assert_eq!(state.workers[P].held[&11], GPU | HOST);
        assert_eq!(state.workers[P].pool, 0);
        // A block that arrived from a peer is announced without tokens.
        for _ in 0..2 {
            state.apply(
                &config,
                D,
                stored_event(&[11], None, Vec::new(), Some("CPU"), Some("kvcr")),
                now,
            );
        }
        assert_eq!(state.workers[D].held[&11], POOL);
        assert_eq!(state.workers[D].pool, 1);
        assert_eq!(
            fetch(&mut state, &config, D, vec![locals[0].0, locals[1].0]),
            Some((P, vec![11, 12], 1))
        );

        // Each tier is dropped on its own.
        state.apply(&config, P, removed_event(&[11], None, None), now);
        assert_eq!(state.workers[P].held[&11], HOST);
        state.apply(&config, P, removed_event(&[11], Some("CPU"), None), now);
        assert!(!state.workers[P].held.contains_key(&11));
        state.apply(
            &config,
            D,
            removed_event(&[11], Some("CPU"), Some("kvcr")),
            now,
        );
        assert!(state.workers[D].held.is_empty());
        assert_eq!(state.workers[D].pool, 0);
        // Disk is not tracked.
        state.apply(
            &config,
            D,
            stored_event(&[12], None, Vec::new(), Some("DISK"), None),
            now,
        );
        assert!(state.workers[D].held.is_empty());
    }

    #[test]
    fn a_clear_forgets_the_tiers_it_names() {
        let config = config(1);
        let now = Instant::now();
        let mut state = known(&config, 1, 2);
        state.store(D, &[100], GPU | HOST | POOL, now);
        state.store(D, &[101], POOL, now);
        state.apply(
            &config,
            D,
            RawKvEvent::AllBlocksCleared { ownership: None },
            now,
        );
        assert_eq!(state.workers[D].held[&100], POOL);
        assert_eq!(state.workers[D].pool, 2);
        state.apply(
            &config,
            D,
            RawKvEvent::AllBlocksCleared {
                ownership: Some("kvcr".to_string()),
            },
            now,
        );
        assert!(state.workers[D].held.is_empty());
        assert_eq!(state.workers[D].pool, 0);
    }

    #[test]
    fn a_booking_carries_its_fetch_then_other_requests_transfers() {
        let config = pooled(1);
        let start = Instant::now();
        let mut state = known(&config, 4, 3);
        // Decode's pool is full of three cold prompts; prefill holds a fourth one.
        for session in 1..=3 {
            state.store(D, &blocks(session, 0..3), POOL, start);
        }
        state.store(P, &blocks(4, 0..3), HOST, start);
        let shared = Shared {
            config,
            state: Mutex::new(state),
        };
        // A request for the fourth prompt skips the prefill hop: it fetches from prefill and
        // its booking carries a move out of decode's pool.
        let actions = shared.actions(Some("tcp://d0:1"), 7, "r1", prompt(4, 3));
        assert_eq!(actions.len(), 2);
        assert_eq!(
            (actions[0].action_type.as_str(), actions[0].action_version.as_str()),
            ("kv.fetch", "1.0")
        );
        assert_eq!(
            serde_json::to_value(&actions[0].payload).unwrap(),
            serde_json::json!({"block_hashes": [400, 401, 402], "source_control_endpoint": "tcp://p:1"})
        );
        assert_eq!(actions[1].action_type.as_str(), "kv.move");
        let moved = serde_json::to_value(&actions[1].payload).unwrap();
        assert_eq!(moved["destination_control_endpoint"], "tcp://p:1");
        assert_eq!(moved["block_hashes"].as_array().unwrap().len(), 2);
        assert_eq!(shared.state.lock().workers[D].router_id, Some(7));

        assert!(shared.actions(Some("tcp://x:1"), 7, "r2", prompt(4, 3)).is_empty());
        assert!(shared.actions(None, 7, "r3", prompt(4, 3)).is_empty());
    }

    #[test]
    fn a_decode_booking_after_a_prefill_hop_carries_nothing() {
        let config = config(1);
        let now = Instant::now();
        let mut state = known(&config, 1, 3);
        state.store(P, &blocks(1, 0..3), HOST, now);
        let shared = Shared {
            config,
            state: Mutex::new(state),
        };
        // The request is booked on prefill first, which holds its prefix, then on decode.
        assert!(shared.actions(Some("tcp://p:1"), 1, "hop", prompt(1, 3)).is_empty());
        assert!(shared.actions(Some("tcp://d0:1"), 2, "hop", prompt(1, 3)).is_empty());
        {
            let state = shared.state.lock();
            assert_eq!(state.counters.decode_hops, 1);
            assert_eq!(state.counters.bookings, 1);
            assert!(state.hops.is_empty() && state.hop_order.is_empty());
        }
        // The same request booked on decode again is no longer a hop.
        assert_eq!(shared.actions(Some("tcp://d0:1"), 2, "hop", prompt(1, 3)).len(), 1);
    }

    #[test]
    fn with_hop_carriers_a_handoff_carries_transfers_but_no_fetch() {
        let mut config = pooled(1);
        config.hop_carriers = true;
        let start = Instant::now();
        let mut state = known(&config, 4, 3);
        for session in 1..=3 {
            state.store(D, &blocks(session, 0..3), POOL, start);
        }
        state.store(P, &blocks(4, 0..3), HOST, start);
        let shared = Shared {
            config,
            state: Mutex::new(state),
        };
        assert!(shared.actions(Some("tcp://p:1"), 1, "hop", prompt(4, 3)).is_empty());
        let actions = shared.actions(Some("tcp://d0:1"), 2, "hop", prompt(4, 3));
        assert_eq!(actions.len(), 1);
        assert_eq!(actions[0].action_type.as_str(), "kv.move");
        let state = shared.state.lock();
        assert_eq!((state.counters.decode_hops, state.counters.bookings), (1, 1));
        assert_eq!(state.counters.fetch_hints, 0);
    }

    fn check(edit: impl Fn(&mut serde_json::Value)) -> Result<(), String> {
        let mut value = parameters(1, 10);
        edit(&mut value);
        serde_json::from_value::<Config>(value)
            .map_err(|error| error.to_string())
            .and_then(|config| config.validate())
    }

    #[test]
    fn rejects_parameters_that_cannot_work() {
        assert!(check(|_| {}).is_ok());
        assert!(check(|v| v["block_size"] = 0.into()).is_err());
        assert!(check(|v| v["workers"][1]["control"] = "tcp://p:1".into()).is_err());
        assert!(check(|v| v["workers"][1]["role"] = "prefill".into()).is_err());
        assert!(check(|v| v["workers"][1]["topic"] = "".into()).is_err());
        assert!(check(|v| v["unknown"] = 1.into()).is_err());
        // Moving needs two pools, and prefetching needs the router's threshold.
        assert!(check(|v| v["spill"] = true.into()).is_ok());
        assert!(
            check(|v| {
                v["spill"] = true.into();
                v["workers"][0]["pool_blocks"] = 0.into();
            })
            .is_err()
        );
        assert!(
            check(|v| {
                v["spill"] = true.into();
                v["low_watermark"] = 0.95.into();
            })
            .is_err()
        );
        assert!(check(|v| v["prefetch"] = true.into()).is_err());
        assert!(
            check(|v| {
                v["prefetch"] = true.into();
                v["local_prefill_tokens"] = 2048.into();
            })
            .is_ok()
        );
    }

    #[test]
    fn direct_and_whole_prompts_are_off_unless_asked_for_and_checked_when_they_are() {
        let config: Config = serde_json::from_value(parameters(1, 10)).unwrap();
        assert!(!config.direct && !config.spill_whole_prompts);
        assert_eq!(config.direct_tick_ms, 200);
        assert!(check(|v| v["direct"] = true.into()).is_ok());
        assert!(
            check(|v| {
                v["direct"] = true.into();
                v["direct_tick_ms"] = 0.into();
            })
            .is_err()
        );
        // One round for one worker must fit the envelope KVCR dispatches in one poll.
        assert!(
            check(|v| {
                v["direct"] = true.into();
                v["max_blocks_per_action"] = 4096.into();
            })
            .is_err()
        );
        assert!(check(|v| v["max_blocks_per_action"] = 4096.into()).is_ok());
        assert!(check(|v| v["spill_whole_prompts"] = true.into()).is_err());
        assert!(
            check(|v| {
                v["spill"] = true.into();
                v["spill_whole_prompts"] = true.into();
            })
            .is_ok()
        );
    }

    #[test]
    fn the_arms_of_the_hand_over_note_are_parameters_the_plugin_takes() {
        // What the launcher passes for one prefill worker and `decodes` decode workers with
        // these pools, and an arm's `PEER_PARAMETERS` on top of it.
        let launched = |decodes: usize, (prefill, decode): (usize, usize), arm: &str| {
            let mut value = parameters(decodes, decode);
            value["workers"][0]["pool_blocks"] = prefill.into();
            value["min_fetch_blocks"] = 14.into();
            value["local_prefill_tokens"] = 3830.into();
            value["hop_carriers"] = true.into();
            let arm: serde_json::Value = serde_json::from_str(arm).unwrap();
            for (key, setting) in arm.as_object().unwrap() {
                value[key.as_str()] = setting.clone();
            }
            let config: Config = serde_json::from_value(value).unwrap();
            config.validate().map(|()| config)
        };
        // Eight GPUs: fetches alone, whole prompts moved between decode pools, and prefixes
        // sent ahead into a pool on prefill. Each also runs without `direct`, for comparison.
        let fetch = r#"{"insure":true,"direct":true}"#;
        let spill = concat!(
            r#"{"insure":true,"spill":true,"spill_whole_prompts":true,"high_watermark":0.9,"#,
            r#""low_watermark":0.8,"min_idle_ms":30000,"max_actions_per_booking":8,"#,
            r#""max_inflight_blocks":1024,"direct":true}"#,
        );
        let landing = concat!(
            r#"{"insure":true,"prefetch":true,"pool_headroom_blocks":128,"#,
            r#""max_actions_per_booking":8,"max_inflight_blocks":1024,"direct":true}"#,
        );
        for (arm, pools) in [
            (fetch, (0, 1536)),
            (spill, (0, 1536)),
            (landing, (768, 1536)),
        ] {
            let config = launched(7, pools, arm).unwrap();
            assert!(config.direct && config.insure);
            let carried = launched(7, pools, &arm.replace(r#","direct":true"#, "")).unwrap();
            assert!(!carried.direct && carried.hop_carriers);
            assert_eq!(carried.spill_whole_prompts, config.spill_whole_prompts);
        }
        // Two GPUs: the functional checks.
        let moves = concat!(
            r#"{"min_fetch_blocks":1,"spill":true,"spill_whole_prompts":true,"#,
            r#""high_watermark":0.6,"low_watermark":0.4,"min_idle_ms":1000,"#,
            r#""max_actions_per_booking":8,"max_inflight_blocks":1024,"direct":true}"#,
        );
        let invalidate = r#"{"min_fetch_blocks":1,"pool_headroom_blocks":896,"direct":true}"#;
        let nothing = r#"{"min_fetch_blocks":1,"direct":true}"#;
        for (arm, pools) in [
            (moves, (1024, 512)),
            (invalidate, (1024, 0)),
            (nothing, (0, 0)),
        ] {
            let config = launched(1, pools, arm).unwrap();
            assert!(config.direct && config.min_fetch_blocks == 1);
        }
        // Sending prefixes ahead needs a pool on prefill, and whole prompts need two pools.
        assert!(launched(7, (0, 1536), landing).is_err());
        assert!(launched(1, (0, 512), moves).is_err());
    }

    /// `pooled`, sending moves, prefetches and invalidations directly.
    fn direct(decodes: usize) -> Config {
        let mut config = pooled(decodes);
        config.direct = true;
        config.validate().unwrap();
        config
    }

    /// The envelope of `the_envelope_is_the_one_kvcr_parses`, in hex. KVCR's own decoder,
    /// parser and dispatcher at the head of its pull request 196 (3aefcfc) take these bytes as
    /// one move, one prefetch and one invalidation, and its MessagePack encoder gives the same
    /// bytes for the same envelope. The check is a script kept outside this repository: it
    /// reads this constant and gives the bytes to KVCR's decoder, parser and dispatcher.
    const GOLDEN: &str = "\
        83b070726f746f636f6c5f76657273696f6ea3302e31aa6d6573736167655f6964bf6b7663722d706565722d\
        66657463682d313736353332343830303030302d31a7616374696f6e739384a9616374696f6e5f6964a26131\
        ab616374696f6e5f74797065a76b762e6d6f7665ae616374696f6e5f76657273696f6ea3312e30a77061796c\
        6f616482ac626c6f636b5f6861736865739507ccc8cd1234ce12345678cffffffffffffffffbbc6465737469\
        6e6174696f6e5f636f6e74726f6c5f656e64706f696e74d92b7463703a2f2f70726566696c6c2d302e6b7663\
        722e6578616d706c652e696e7465726e616c3a323030303184a9616374696f6e5f6964a26132ab616374696f\
        6e5f74797065ab6b762e7072656665746368ae616374696f6e5f76657273696f6ea3312e30a77061796c6f61\
        6482ac626c6f636b5f686173686573dc00100102030405060708090a0b0c0d0e0f10bc64657374696e617469\
        6f6e5f636f6e74726f6c5f656e64706f696e74aa7463703a2f2f64303a3184a9616374696f6e5f6964a26133\
        ab616374696f6e5f74797065ad6b762e696e76616c6964617465ae616374696f6e5f76657273696f6ea3312e\
        30a77061796c6f616481ac626c6f636b5f6861736865739209cf8000000000000000";

    #[test]
    fn the_envelope_is_the_one_kvcr_parses() {
        let mut value = parameters(1, 10);
        value["workers"][0]["control"] = "tcp://prefill-0.kvcr.example.internal:20001".into();
        let config: Config = serde_json::from_value(value).unwrap();
        // One action of each kind, hashes of every width, a list too long for the short form
        // of an array and an endpoint too long for the short form of a string.
        let transfers: Transfers = vec![
            (
                Kind::Move,
                P,
                vec![7, 200, 0x1234, 0x1234_5678, u64::MAX - 4],
            ),
            (Kind::Prefetch, D, (1..=16).collect()),
            (Kind::Invalidate, P, vec![9, 1 << 63]),
        ];
        let envelope = envelope(&config, "kvcr-peer-fetch-1765324800000-1", &transfers);
        let hex: String = envelope.iter().map(|byte| format!("{byte:02x}")).collect();
        assert_eq!(hex, GOLDEN);
    }

    #[test]
    fn with_direct_a_booking_carries_only_its_fetch_and_a_round_sends_the_rest() {
        // The state of `a_booking_carries_its_fetch_then_other_requests_transfers`.
        let state = |config: &Config| {
            let start = Instant::now();
            let mut state = known(config, 4, 3);
            for session in 1..=3 {
                state.store(D, &blocks(session, 0..3), POOL, start);
            }
            state.store(P, &blocks(4, 0..3), HOST, start);
            Mutex::new(state)
        };
        let config = pooled(1);
        let booked = Shared {
            state: state(&config),
            config,
        };
        let carried = booked.actions(Some("tcp://d0:1"), 7, "r1", prompt(4, 3));
        assert_eq!(carried.len(), 2);

        // The same booking carries the same fetch and nothing else, and plans nothing.
        let config = direct(1);
        let shared = Shared {
            state: state(&config),
            config,
        };
        let actions = shared.actions(Some("tcp://d0:1"), 7, "r1", prompt(4, 3));
        assert_eq!(actions[..], carried[..1]);
        assert!(shared.state.lock().transfers.is_empty());

        // A round sends decode the move the booking would have carried.
        let moved = serde_json::to_value(&carried[1].payload).unwrap();
        assert_eq!(carried[1].action_type.as_str(), "kv.move");
        assert_eq!(moved["destination_control_endpoint"], "tcp://p:1");
        let hashes: Vec<u64> = serde_json::from_value(moved["block_hashes"].clone()).unwrap();
        let mut envelopes = Vec::new();
        let sent = shared.round(5, &mut |worker, envelope| {
            // The state is not locked while an envelope is sent.
            assert!(shared.state.try_lock().is_some());
            envelopes.push((worker, envelope.to_vec()));
            true
        });
        assert_eq!(sent, vec![(D, vec![(Kind::Move, P, hashes)])]);
        let expected = envelope(&shared.config, "kvcr-peer-fetch-5-1", &sent[0].1);
        assert_eq!(envelopes, vec![(D, expected)]);
        {
            let state = shared.state.lock();
            assert_eq!(state.transfers.len(), 2);
            assert_eq!(
                (state.counters.direct_frames, state.counters.refused_sends),
                (1, 0)
            );
        }
        // What is on its way is not sent for again.
        assert!(shared.round(5, &mut |_, _| true).is_empty());
        // A handoff carries nothing either, whatever `hop_carriers` says.
        let mut config = direct(1);
        config.hop_carriers = true;
        let shared = Shared {
            state: state(&config),
            config,
        };
        assert!(shared.actions(Some("tcp://p:1"), 1, "hop", prompt(4, 3)).is_empty());
        assert!(shared.actions(Some("tcp://d0:1"), 2, "hop", prompt(4, 3)).is_empty());
        assert!(shared.state.lock().transfers.is_empty());
    }

    #[test]
    fn a_refused_direct_send_takes_its_transfers_back() {
        let config = direct(1);
        let start = Instant::now();
        let mut state = known(&config, 3, 3);
        for session in 1..=3 {
            state.store(D, &blocks(session, 0..3), POOL, start);
        }
        // Prefill's pool holds a copy of one of the two blocks that will be moved.
        state.store(P, &[100], POOL, start);
        let shared = Shared {
            config,
            state: Mutex::new(state),
        };
        // Decode's socket does not take the envelope.
        assert!(shared.round(5, &mut |_, _| false).is_empty());
        {
            let state = shared.state.lock();
            let c = &state.counters;
            assert_eq!((c.refused_sends, c.undone_blocks, c.direct_frames), (1, 2, 0));
            assert_eq!((c.move_hints, c.moved_blocks, c.moved_duplicates), (0, 0, 0));
            // The blocks are not on their way, so a peer can still fetch them from decode.
            assert!(state.transfers.is_empty() && state.copyable(D, &100));
            assert!(state.workers[D].refusing);
        }
        // Nothing was kept to send again: the next round plans afresh, under a new message ID.
        let mut envelopes = Vec::new();
        let sent = shared.round(5, &mut |_, envelope| {
            envelopes.push(envelope.to_vec());
            true
        });
        assert_eq!(sent, vec![(D, vec![(Kind::Move, P, vec![100, 101])])]);
        let expected = envelope(&shared.config, "kvcr-peer-fetch-5-2", &sent[0].1);
        assert_eq!(envelopes, vec![expected]);
        let state = shared.state.lock();
        let c = &state.counters;
        assert_eq!((c.refused_sends, c.undone_blocks, c.direct_frames), (1, 2, 1));
        assert_eq!((c.move_hints, c.moved_blocks, c.moved_duplicates), (1, 2, 1));
        assert_eq!(state.transfers.len(), 2);
        assert!(!state.workers[D].refusing);
    }

    #[test]
    fn a_round_plans_for_a_worker_no_request_is_booked_on() {
        let config = direct(2);
        let start = Instant::now();
        let mut state = known(&config, 3, 6);
        state.workers[D].router_id = Some(71);
        // The second decode worker has had no booking. Its pool is tight.
        for session in 1..=3 {
            state.store(D1, &blocks(session, 0..3), POOL, start);
        }
        // The sender, here this thread, is woken when a request starts waiting for its prefill
        // hop: one for the first session, previewed on the other decode worker.
        state.sender = Some(std::thread::current());
        let first = prompt(1, 6);
        state.credit(&config, &query("a", 71, &first, 0), start);
        assert_eq!(state.waiting.len(), 1);
        std::thread::park_timeout(secs(60));
        assert!(start.elapsed() < secs(30));
        let shared = Shared {
            config,
            state: Mutex::new(state),
        };
        // The idle worker is told to copy the waiting prefix to prefill and to move its
        // coldest other blocks to the emptiest pool.
        let sent = shared.round(5, &mut |_, _| true);
        assert_eq!(
            sent,
            vec![(
                D1,
                vec![
                    (Kind::Prefetch, P, blocks(1, 0..3)),
                    (Kind::Move, D, vec![200, 201]),
                ]
            )]
        );
        assert_eq!(shared.state.lock().counters.bookings, 0);
    }

    #[test]
    fn with_direct_blocks_a_prefill_pool_is_already_dropping_count_as_the_room_they_make() {
        // The state of `headroom_in_the_prefill_pool_is_made_from_blocks_nobody_needs`:
        // prefill's pool of ten is full, and three slots are to be kept free.
        let start = Instant::now();
        let full = |config: &Config| {
            let mut state = known(config, 1, 4);
            state.store(P, &blocks(1, 0..4), POOL, start);
            state.hop_started("running", &blocks(1, 0..4));
            state.store(P, &[901, 902, 903], POOL, start);
            state.store(P, &[904, 905, 906], POOL, start + secs(5));
            state
        };
        let mut config = direct(1);
        config.pool_headroom_blocks = 3;
        let shared = Shared {
            state: Mutex::new(full(&config)),
            config,
        };
        let sent = shared.round(5, &mut |_, _| true);
        assert_eq!(
            sent,
            vec![(P, vec![(Kind::Invalidate, P, vec![901, 902, 903])])]
        );
        // The events that confirm it come only with the prefill engine's next step. The
        // rounds until then name nothing more.
        for _ in 0..3 {
            assert!(shared.round(5, &mut |_, _| true).is_empty());
        }
        {
            let mut state = shared.state.lock();
            assert_eq!(state.counters.invalidated_blocks, 3);
            // Nothing may be prefetched into those slots before they are free.
            assert_eq!(state.room(&shared.config, P), 0);
            state.remove(P, &[901, 902, 903], POOL);
            assert_eq!(state.room(&shared.config, P), 3);
        }
        assert!(shared.round(5, &mut |_, _| true).is_empty());

        // On bookings the count is the older one: a second prefill booking before the
        // events names three more.
        let mut config = pooled(1);
        config.pool_headroom_blocks = 3;
        let mut state = full(&config);
        let (mut budget, mut actions) = (4, Transfers::new());
        state.make_room(&config, P, &mut budget, start + secs(7), &mut actions);
        state.make_room(&config, P, &mut budget, start + secs(7), &mut actions);
        assert_eq!(
            actions,
            vec![
                (Kind::Invalidate, P, vec![901, 902, 903]),
                (Kind::Invalidate, P, vec![904, 905, 906]),
            ]
        );
    }

    #[test]
    fn with_direct_room_for_a_waiting_prefix_is_made_once_and_then_filled() {
        let config = direct(1);
        let now = Instant::now();
        let mut state = known(&config, 1, 8);
        // Decode's pool holds four blocks of a prompt whose request waits for its prefill
        // hop. Prefill's pool is full of blocks nobody needs.
        state.store(D, &blocks(1, 0..4), POOL, now);
        let others: Vec<u64> = (901..=910).collect();
        state.store(P, &others, POOL, now);
        let waiting = prompt(1, 8);
        state.credit(&config, &query("a", 5, &waiting, 0), now);
        assert_eq!(state.waiting.len(), 1);
        let shared = Shared {
            config,
            state: Mutex::new(state),
        };
        // Four slots are wanted, and four blocks are dropped for them: once, however many
        // rounds pass before the removal shows.
        let sent = shared.round(5, &mut |_, _| true);
        assert_eq!(
            sent,
            vec![(P, vec![(Kind::Invalidate, P, vec![901, 902, 903, 904])])]
        );
        assert!(shared.round(5, &mut |_, _| true).is_empty());
        assert!(shared.round(5, &mut |_, _| true).is_empty());
        // With the slots free the prefix is sent for, and nothing more is dropped for it.
        shared.state.lock().remove(P, &[901, 902, 903, 904], POOL);
        let sent = shared.round(5, &mut |_, _| true);
        assert_eq!(sent, vec![(D, vec![(Kind::Prefetch, P, blocks(1, 0..4))])]);
        assert!(shared.round(5, &mut |_, _| true).is_empty());
        let landed = Instant::now();
        shared.state.lock().store(P, &blocks(1, 0..4), POOL, landed);
        assert!(shared.round(5, &mut |_, _| true).is_empty());
        let state = shared.state.lock();
        let c = &state.counters;
        assert_eq!((c.invalidated_blocks, c.prefetch_blocks), (4, 4));
        assert_eq!((c.confirmed_blocks, state.transfers.len()), (8, 0));
    }

    #[test]
    fn nothing_is_moved_or_prefetched_to_a_worker_whose_socket_takes_no_envelope() {
        let start = Instant::now();
        // The first decode worker's pool is tight. The other decode worker's pool is empty
        // and prefill's has room for two more blocks below its low watermark.
        let config = direct(2);
        let tight = || {
            let mut state = known(&config, 3, 3);
            for session in 1..=3 {
                state.store(D, &blocks(session, 0..3), POOL, start);
            }
            state.store(P, &[921, 922, 923, 924, 925], POOL, start);
            Shared {
                config: config.clone(),
                state: Mutex::new(state),
            }
        };
        // A worker that is sent nothing itself never refuses a send, so a round alone goes
        // on moving blocks to it when it is gone.
        let shared = tight();
        let sent = shared.round(5, &mut |_, _| true);
        assert_eq!(sent, vec![(D, vec![(Kind::Move, D1, vec![100, 101])])]);
        // The sender looks at every socket before a round. The emptiest pool's worker takes
        // no envelope: the blocks go to the pool that is left.
        let shared = tight();
        shared.reach(&[true, true, false]);
        assert!(shared.state.lock().workers[D1].refusing);
        let sent = shared.round(5, &mut |_, _| true);
        assert_eq!(sent, vec![(D, vec![(Kind::Move, P, vec![100, 101])])]);
        // Nor is a block dropped for the copy such a worker holds, and with no pool left
        // nothing moves at all.
        let shared = tight();
        shared.state.lock().store(D1, &[100], POOL, start);
        shared.reach(&[true, true, false]);
        let sent = shared.round(5, &mut |_, _| true);
        assert_eq!(sent, vec![(D, vec![(Kind::Move, P, vec![100, 101])])]);
        assert_eq!(shared.state.lock().counters.moved_duplicates, 0);
        let shared = tight();
        shared.reach(&[false, true, false]);
        assert!(shared.round(5, &mut |_, _| true).is_empty());
        // A worker that takes envelopes again is a destination again.
        shared.reach(&[true, true, true]);
        assert!(!shared.state.lock().workers[D1].refusing);
        let sent = shared.round(5, &mut |_, _| true);
        assert_eq!(sent, vec![(D, vec![(Kind::Move, D1, vec![100, 101])])]);

        // Whole prompts: the other decode worker's pool holds the coldest prompt as far as
        // this one does, but its worker is gone. The copy here is not dropped for it: the
        // prompt goes, with its data, to the pool that is left.
        let mut config = whole(2);
        config.direct = true;
        let mut state = known(&config, 3, 6);
        for (session, held) in [(1, 0..4), (2, 0..3), (3, 0..2)] {
            hold(&mut state, &config, D, session, held, start + secs(session));
        }
        state.store(D1, &blocks(1, 0..4), POOL, start);
        state.workers[D1].refusing = true;
        let (mut budget, mut actions) = (4, Transfers::new());
        state.spill(&config, D, &mut budget, start + secs(10), &mut actions);
        assert_eq!(actions, vec![(Kind::Move, P, blocks(1, 0..4))]);
        assert_eq!(state.counters.moved_duplicates, 0);

        // Waiting prefixes go to the prefill pool whose worker takes envelopes, not to the
        // one with more room, and nowhere when neither does.
        let mut config = two_prefill(10);
        config.direct = true;
        let mut state = known(&config, 1, 6);
        state.workers[2].router_id = Some(71);
        state.store(2, &blocks(1, 0..3), POOL, start);
        state.store(0, &[901, 902, 903, 904, 905, 906, 907, 908], POOL, start);
        let waiting = prompt(1, 6);
        state.credit(&config, &query("a", 71, &waiting, 0), start);
        assert_eq!(state.prefetch_target(&config), Some(1));
        state.workers[1].refusing = true;
        assert_eq!(state.prefetch_target(&config), Some(0));
        let (mut budget, mut actions) = (4, Transfers::new());
        state.prefetches(&config, 2, &mut budget, start, &mut actions);
        assert_eq!(actions, vec![(Kind::Prefetch, 0, vec![100, 101])]);
        state.workers[0].refusing = true;
        actions.clear();
        state.prefetches(&config, 2, &mut budget, start, &mut actions);
        assert!(actions.is_empty());
    }

    #[test]
    fn a_direct_socket_shows_whether_its_worker_would_take_an_envelope() {
        let context = zmq::Context::new();
        // A port nobody listens on.
        let free = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let nobody = format!("tcp://{}", free.local_addr().unwrap());
        drop(free);
        assert!(!takes(&push(&context, &nobody).unwrap()));
        // A worker's control endpoint, in a context of its own as in a process of its own.
        // It shows once the connection stands, with nothing sent to it.
        let theirs = zmq::Context::new();
        let worker = theirs.socket(zmq::PULL).unwrap();
        worker.bind("tcp://127.0.0.1:*").unwrap();
        let endpoint = worker.get_last_endpoint().unwrap().unwrap();
        let socket = push(&context, &endpoint).unwrap();
        let until = |wanted: bool| {
            let start = Instant::now();
            while takes(&socket) != wanted {
                assert!(start.elapsed() < secs(30));
                std::thread::sleep(Duration::from_millis(10));
            }
        };
        until(true);
        assert_eq!(worker.poll(zmq::POLLIN, 100).unwrap(), 0);
        // The worker goes away, and comes back on the same endpoint once its port is free.
        drop(worker);
        until(false);
        let worker = theirs.socket(zmq::PULL).unwrap();
        let start = Instant::now();
        while worker.bind(&endpoint).is_err() {
            assert!(start.elapsed() < secs(30));
            std::thread::sleep(Duration::from_millis(10));
        }
        until(true);
    }

    #[test]
    fn a_direct_socket_refuses_at_once_when_nobody_listens_and_delivers_otherwise() {
        let context = zmq::Context::new();
        // A port nobody listens on.
        let free = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let nobody = format!("tcp://{}", free.local_addr().unwrap());
        drop(free);
        let socket = push(&context, &nobody).unwrap();
        assert_eq!(
            socket.send(&b"envelope"[..], zmq::DONTWAIT),
            Err(zmq::Error::EAGAIN)
        );
        // A PULL socket, as KVCR binds on a worker's control endpoint.
        let worker = context.socket(zmq::PULL).unwrap();
        worker.bind("tcp://127.0.0.1:*").unwrap();
        let endpoint = worker.get_last_endpoint().unwrap().unwrap();
        let socket = push(&context, &endpoint).unwrap();
        let config = direct(1);
        let envelope = envelope(&config, "m", &vec![(Kind::Invalidate, P, vec![9])]);
        // Refused until the connection stands, then taken once.
        let start = Instant::now();
        while socket.send(&envelope[..], zmq::DONTWAIT).is_err() {
            assert!(start.elapsed() < secs(30));
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(worker.poll(zmq::POLLIN, 30_000).unwrap() > 0);
        assert_eq!(worker.recv_bytes(0).unwrap(), envelope);
        assert_eq!(worker.poll(zmq::POLLIN, 100).unwrap(), 0);
    }

    #[test]
    fn the_sender_thread_pushes_a_workers_envelope_and_stops_with_the_plugin() {
        // Two workers' control endpoints, as KVCR binds them.
        let context = zmq::Context::new();
        let bind = || {
            let socket = context.socket(zmq::PULL).unwrap();
            socket.bind("tcp://127.0.0.1:*").unwrap();
            let endpoint = socket.get_last_endpoint().unwrap().unwrap();
            (socket, endpoint)
        };
        let ((prefill, prefill_control), (decode, decode_control)) = (bind(), bind());
        let mut value = parameters(1, 10);
        value["workers"][P]["control"] = prefill_control.into();
        value["workers"][D]["control"] = decode_control.into();
        value["spill"] = true.into();
        value["high_watermark"] = 0.9.into();
        value["min_idle_ms"] = 0.into();
        value["direct"] = true.into();
        value["direct_tick_ms"] = 20.into();
        let config: Config = serde_json::from_value(value).unwrap();
        config.validate().unwrap();
        // Decode's pool is tight and no request is booked anywhere.
        let mut state = known(&config, 3, 3);
        for session in 1..=3 {
            state.store(D, &blocks(session, 0..3), POOL, Instant::now());
        }
        let shared = Arc::new(Shared {
            config,
            state: Mutex::new(state),
        });
        let weak = Arc::downgrade(&shared);
        let sender = std::thread::spawn(move || send_direct(weak));
        // Its move arrives once the socket is connected, whatever was refused before. Only
        // the message ID is not known here.
        assert!(decode.poll(zmq::POLLIN, 30_000).unwrap() > 0);
        let actions = |envelope: &[u8]| {
            let at = envelope.windows(7).position(|bytes| bytes == b"actions");
            envelope[at.unwrap()..].to_vec()
        };
        let expected = envelope(&shared.config, "", &vec![(Kind::Move, P, vec![100, 101])]);
        assert_eq!(actions(&decode.recv_bytes(0).unwrap()), actions(&expected));
        // Nothing follows while the move is on its way, and prefill is sent nothing.
        assert_eq!(decode.poll(zmq::POLLIN, 200).unwrap(), 0);
        assert_eq!(prefill.poll(zmq::POLLIN, 0).unwrap(), 0);
        {
            let state = shared.state.lock();
            assert_eq!(state.counters.direct_frames, 1);
            assert_eq!((state.transfers.len(), state.counters.moved_blocks), (2, 2));
            // Prefill, which is sent nothing, was seen to take envelopes: the move names it.
            assert!(!state.workers[P].refusing);
        }
        // Prefill goes away. The sender sees it in the socket, with nothing sent.
        drop(prefill);
        let start = Instant::now();
        while !shared.state.lock().workers[P].refusing {
            assert!(start.elapsed() < secs(30));
            std::thread::sleep(Duration::from_millis(10));
        }
        drop(shared);
        sender.join().unwrap();
    }

    #[test]
    fn confirmations_are_timed_from_the_action_that_named_the_block() {
        let config = pooled(1);
        let start = Instant::now();
        let mut state = known(&config, 1, 3);
        state.store(D, &blocks(1, 0..3), POOL, start);
        state.store(P, &[900], POOL, start);
        let (mut budget, mut actions) = (4, Transfers::new());
        let mut send = |state: &mut State, kind: Kind, from: usize, hashes: Vec<u64>| {
            state.send(&config, (kind, from, P), hashes, &mut budget, start, &mut actions);
        };
        send(&mut state, Kind::Prefetch, D, vec![100, 101]);
        send(&mut state, Kind::Move, D, vec![102]);
        send(&mut state, Kind::Invalidate, P, vec![900]);
        // A prefetch shows as the block arriving, a move and an invalidation as it leaving.
        state.store(P, &[100], POOL, start + secs(2));
        state.store(P, &[101], POOL, start + secs(4));
        let left = |hash: u64| removed_event(&[hash], Some("CPU"), Some("kvcr"));
        state.apply(&config, D, left(102), start + secs(6));
        state.apply(&config, P, left(900), start + secs(1));
        assert_eq!(state.counters.confirmed_blocks, 4);
        assert!(state.transfers.is_empty());
        // The new fields follow the old ones on the inventory line.
        let summary = state.summary(&config);
        assert!(
            summary.ends_with(
                " stream_resets 0 late_joins 0 direct_frames 0 refused_sends 0 undone_blocks 0 \
                 move_confirm_mean_ms 6000 move_confirm_max_ms 6000 \
                 prefetch_confirm_mean_ms 3000 prefetch_confirm_max_ms 4000 \
                 invalidate_confirm_mean_ms 1000 invalidate_confirm_max_ms 1000"
            ),
            "{summary}"
        );
    }

    #[test]
    fn the_plan_line_says_what_a_booking_found_and_why_it_got_no_fetch() {
        let mut config = config(2);
        let now = Instant::now();
        let mut state = known(&config, 1, 8);
        let chain = state.chain(&config, prompt(1, 8));
        let explain = |state: &mut State, config: &Config| {
            let fetch = state.fetch(config, P, &chain);
            state.explain(config, P, &chain, fetch.as_ref(), false)
        };
        let nothing = Plan {
            known: 8,
            gpu_head: 0,
            host: 0,
            pool: 0,
            peer: None,
            peer_blocks: 0,
            named: 0,
            added: 0,
            reason: "no_peer_holds_it",
        };
        assert_eq!(explain(&mut state, &config), nothing);
        // Prefill holds five blocks: two at the head of its GPU cache, three in its host tier
        // and two in its pool. A decode worker holds the first three, which adds nothing.
        state.store(P, &blocks(1, 0..2), GPU, now);
        state.store(P, &blocks(1, 0..3), HOST, now);
        state.store(P, &blocks(1, 3..5), POOL, now);
        state.store(D, &blocks(1, 0..3), HOST, now);
        let held = Plan {
            gpu_head: 2,
            host: 3,
            pool: 2,
            peer: Some(D),
            peer_blocks: 3,
            reason: "nothing_to_add",
            ..nothing
        };
        assert_eq!(explain(&mut state, &config), held);
        // With the sixth block there too, the fetch names the peer's four and adds one.
        state.store(D, &blocks(1, 5..6), HOST, now);
        let fetched = Plan {
            peer_blocks: 4,
            named: 4,
            added: 1,
            reason: "-",
            ..held
        };
        assert_eq!(explain(&mut state, &config), fetched);
        // One block is too few when three are asked for.
        config.min_fetch_blocks = 3;
        let few = Plan {
            named: 0,
            reason: "below_min_fetch_blocks",
            ..fetched
        };
        assert_eq!(explain(&mut state, &config), few);
        // Two blocks that would put six of the worker's own at risk.
        config.min_fetch_blocks = 1;
        let mut state = known(&config, 1, 8);
        state.store(P, &blocks(1, 0..6), HOST, now);
        state.store(D1, &blocks(1, 6..8), HOST, now);
        let exposed = Plan {
            host: 6,
            peer: Some(D1),
            peer_blocks: 2,
            added: 2,
            reason: "exposed",
            ..nothing
        };
        assert_eq!(explain(&mut state, &config), exposed);
        // A request handed off by a prefill worker fetches nothing.
        let handoff = state.explain(&config, D, &chain, None, true);
        assert_eq!((handoff.peer, handoff.reason), (None, "handoff"));
    }

    /// `pooled`, spilling whole prompts.
    fn whole(decodes: usize) -> Config {
        let mut config = pooled(decodes);
        config.spill_whole_prompts = true;
        config.validate().unwrap();
        config
    }

    /// `worker`'s pool takes blocks `held` of `session`, whose prompt a booking covers at `used`.
    fn hold(
        state: &mut State,
        config: &Config,
        worker: usize,
        session: u64,
        held: std::ops::Range<u64>,
        used: Instant,
    ) {
        state.store(worker, &blocks(session, held), POOL, used);
        let chain = state.chain(config, prompt(session, 16));
        state.touch(&chain, used);
    }

    /// The first decode worker's pool of ten with nine blocks of three prompts in it, the
    /// first prompt the coldest.
    fn tight(config: &Config, start: Instant, held: [std::ops::Range<u64>; 3]) -> State {
        let mut state = known(config, 3, 6);
        for (session, held) in (1..).zip(held) {
            hold(&mut state, config, D, session, held, start + secs(session));
        }
        assert_eq!(state.workers[D].pool, 9);
        state
    }

    fn spilled(state: &mut State, config: &Config, budget: usize, now: Instant) -> Transfers {
        let (mut budget, mut actions) = (budget, Transfers::new());
        state.spill(config, D, &mut budget, now, &mut actions);
        actions
    }

    #[test]
    fn a_whole_prompt_is_dropped_only_for_a_peer_copy_at_least_as_long() {
        let config = whole(2);
        let start = Instant::now();
        // The other decode worker's pool is above its low watermark and holds the first `run`
        // blocks of the coldest prompt, of which this pool holds four. Prefill's pool is full.
        let peer_holds = |run: u64| {
            let mut state = tight(&config, start, [0..4, 0..3, 0..2]);
            state.store(D1, &blocks(1, 0..run), POOL, start);
            state.store(D1, &[911, 912, 913, 914, 915], POOL, start);
            let full: Vec<u64> = (920..930).collect();
            state.store(P, &full, POOL, start);
            state
        };
        // A shorter copy: nothing is dropped, and no part of the prompt moves either.
        let mut state = peer_holds(3);
        assert!(spilled(&mut state, &config, 4, start + secs(10)).is_empty());
        assert_eq!(state.counters.moved_duplicates, 0);
        // An equal or a longer one: all four go in one move that copies nothing.
        for run in [4, 5] {
            let mut state = peer_holds(run);
            assert_eq!(
                spilled(&mut state, &config, 4, start + secs(10)),
                vec![(Kind::Move, D1, blocks(1, 0..4))]
            );
            assert_eq!(state.counters.moved_duplicates, 4);
            // They count as gone, which is enough: nothing more leaves.
            assert!(spilled(&mut state, &config, 4, start + secs(10)).is_empty());
        }
    }

    #[test]
    fn whole_prompt_spill_never_takes_part_of_a_prompt() {
        let mut config = whole(2);
        config.max_blocks_per_action = 2;
        let start = Instant::now();
        // The coldest prompt has five blocks. Two actions of two blocks do not cover it, so
        // it stays whole and the next one goes, head first, to the first of two empty pools.
        let mut state = tight(&config, start, [0..5, 0..2, 0..2]);
        assert_eq!(
            spilled(&mut state, &config, 2, start + secs(10)),
            vec![(Kind::Move, P, blocks(2, 0..2))]
        );
        assert_eq!(state.transfers.len(), 2);
        // Three actions cover it: all of it goes, and that is enough for this round.
        let mut state = tight(&config, start, [0..5, 0..2, 0..2]);
        assert_eq!(
            spilled(&mut state, &config, 3, start + secs(10)),
            vec![
                (Kind::Move, P, blocks(1, 0..2)),
                (Kind::Move, P, blocks(1, 2..4)),
                (Kind::Move, P, blocks(1, 4..5)),
            ]
        );
        // The blocks that may be on their way at once bound it the same way.
        config.max_inflight_blocks = 4;
        let mut state = tight(&config, start, [0..5, 0..2, 0..2]);
        assert_eq!(
            spilled(&mut state, &config, 4, start + secs(10)),
            vec![(Kind::Move, P, blocks(2, 0..2))]
        );
        // A pool that could take only part of a prompt takes none of it: the others have
        // room for two blocks, which the smallest prompt fits.
        let mut state = tight(&config, start, [0..4, 0..3, 0..2]);
        state.store(D1, &[911, 912, 913, 914, 915], POOL, start);
        state.store(P, &[921, 922, 923, 924, 925], POOL, start);
        assert_eq!(
            spilled(&mut state, &config, 4, start + secs(10)),
            vec![(Kind::Move, P, blocks(3, 0..2))]
        );
    }

    #[test]
    fn whole_prompt_spill_skips_prompts_that_are_needed_or_were_used_a_moment_ago() {
        let mut config = whole(1);
        config.min_idle_ms = 30_000;
        let start = Instant::now();
        let mut state = known(&config, 4, 6);
        // Four prompts: one a request waits for its prefill hop with, one of a request in its
        // prefill hop, one booked eleven seconds ago, and one nobody has used for half a minute.
        hold(&mut state, &config, D, 1, 0..3, start);
        hold(&mut state, &config, D, 2, 0..2, start);
        hold(&mut state, &config, D, 3, 0..2, start + secs(20));
        hold(&mut state, &config, D, 4, 0..2, start + secs(1));
        let chain = state.chain(&config, prompt(1, 6));
        state.wait("a", chain, start);
        state.hop_started("b", &blocks(2, 0..2));
        assert_eq!(
            spilled(&mut state, &config, 4, start + secs(31)),
            vec![(Kind::Move, P, blocks(4, 0..2))]
        );
        // A prompt part of which is on its way stays as it is, too.
        let mut state = known(&config, 4, 6);
        hold(&mut state, &config, D, 1, 0..5, start);
        hold(&mut state, &config, D, 2, 0..4, start + secs(1));
        let (mut budget, mut actions) = (4, Transfers::new());
        let on_its_way = (Kind::Prefetch, D, P);
        state.send(&config, on_its_way, vec![100], &mut budget, start, &mut actions);
        assert_eq!(
            spilled(&mut state, &config, 4, start + secs(40)),
            vec![(Kind::Move, P, blocks(2, 0..4))]
        );
    }

    #[test]
    fn whole_prompt_spill_keeps_a_head_whose_tail_is_on_its_way_in() {
        let config = whole(2);
        let start = Instant::now();
        let now = start + secs(10);
        let mut state = known(&config, 3, 6);
        // This pool holds the head of the coldest prompt and has room for two more blocks.
        // The other decode worker's pool holds that prompt's tail and is tight: the tail
        // goes where the head is.
        hold(&mut state, &config, D, 1, 0..3, start);
        hold(&mut state, &config, D, 2, 0..2, start + secs(2));
        hold(&mut state, &config, D1, 1, 3..5, start);
        let others: Vec<u64> = (911..=917).collect();
        state.store(D1, &others, POOL, start + secs(3));
        let (mut budget, mut actions) = (4, Transfers::new());
        state.spill(&config, D1, &mut budget, now, &mut actions);
        assert_eq!(actions, vec![(Kind::Move, D, blocks(1, 3..5))]);
        // While the tail is on its way, a handoff fills this pool. Its coldest prompt is
        // that head, none of whose blocks is named in anything. It stays, or the head would
        // go to one pool while the tail arrives in this one. The next prompt goes.
        hold(&mut state, &config, D, 3, 0..4, start + secs(4));
        assert_eq!(state.workers[D].pool, 9);
        assert_eq!(
            spilled(&mut state, &config, 4, now),
            vec![(Kind::Move, P, blocks(2, 0..2))]
        );
        // With the tail here the prompt is whole again and leaves whole.
        state.remove(D, &blocks(2, 0..2), POOL);
        state.remove(D1, &blocks(1, 3..5), POOL);
        state.store(D, &blocks(1, 3..5), POOL, now);
        assert!(state.transfers.is_empty());
        assert_eq!(
            spilled(&mut state, &config, 4, now),
            vec![(Kind::Move, P, blocks(1, 0..5))]
        );
    }

    #[test]
    fn with_the_new_modes_a_block_named_to_a_pool_that_holds_it_takes_no_second_slot() {
        let start = Instant::now();
        // The other decode worker's pool of ten holds the two blocks of this pool's third
        // prompt, which this pool drops for that copy. Then two more blocks move there, and
        // one of them lands before the source's drop is confirmed. The room in that pool
        // after each step:
        let room = |config: &Config| {
            let mut state = tight(config, start, [0..4, 0..3, 0..2]);
            state.store(D1, &blocks(3, 0..2), POOL, start);
            let (mut budget, mut actions) = (4, Transfers::new());
            let mut name = |state: &mut State, hashes: Vec<u64>| {
                let to_peer = (Kind::Move, D, D1);
                state.send(config, to_peer, hashes, &mut budget, start, &mut actions);
                state.room(config, D1)
            };
            let dropped = name(&mut state, blocks(3, 0..2));
            let named = name(&mut state, blocks(2, 0..2));
            state.store(D1, &[200], POOL, start);
            (dropped, named, state.room(config, D1))
        };
        // The dropped copy takes no slot there, the two blocks on their way take two, and
        // the one that lands still takes one.
        for config in [whole(2), direct(2)] {
            assert_eq!(room(&config), (8, 6, 6));
        }
        // The older count has the two dropped blocks as still to arrive and the landed one
        // twice. Without the new modes that stays.
        assert_eq!(room(&pooled(2)), (6, 4, 3));

        // So a prefill pool that keeps headroom drops nothing because a decode pool drops a
        // prompt for the copy there.
        let mut config = whole(2);
        config.direct = true;
        config.pool_headroom_blocks = 3;
        let mut state = tight(&config, start, [0..4, 0..3, 0..2]);
        state.store(P, &blocks(1, 0..4), POOL, start);
        state.store(P, &[921, 922, 923], POOL, start);
        let (mut budget, mut actions) = (4, Transfers::new());
        state.spill(&config, D, &mut budget, start + secs(10), &mut actions);
        assert_eq!(actions, vec![(Kind::Move, P, blocks(1, 0..4))]);
        assert_eq!(state.counters.moved_duplicates, 4);
        assert_eq!(state.room(&config, P), 3);
        state.make_room(&config, P, &mut budget, start + secs(10), &mut actions);
        assert_eq!(actions.len(), 1);
    }

    #[test]
    fn a_whole_prompt_goes_where_its_head_is_or_else_where_the_most_room_is() {
        let config = whole(2);
        let (start, now) = (Instant::now(), Instant::now() + secs(10));
        let fill = |state: &mut State, worker: usize, others: u64| {
            let others: Vec<u64> = (0..others).map(|i| 900 + 10 * worker as u64 + i).collect();
            state.store(worker, &others, POOL, start);
        };
        // The other decode worker's pool holds the coldest prompt's first block and has room
        // for two more below its low watermark: the prompt goes there, not to the empty pool.
        let mut state = tight(&config, start, [0..3, 0..3, 0..3]);
        state.store(D1, &[100], POOL, start);
        fill(&mut state, D1, 4);
        assert_eq!(
            spilled(&mut state, &config, 4, now),
            vec![(Kind::Move, D1, blocks(1, 0..3))]
        );
        assert_eq!(state.counters.moved_duplicates, 1);
        // That pool cannot take the other two blocks: the whole prompt goes to the empty one.
        let mut state = tight(&config, start, [0..3, 0..3, 0..3]);
        state.store(D1, &[100], POOL, start);
        fill(&mut state, D1, 6);
        assert_eq!(
            spilled(&mut state, &config, 4, now),
            vec![(Kind::Move, P, blocks(1, 0..3))]
        );
        assert_eq!(state.counters.moved_duplicates, 0);
        // No pool holds its head: the one with the most free room.
        let mut state = tight(&config, start, [0..3, 0..3, 0..3]);
        fill(&mut state, P, 4);
        fill(&mut state, D1, 2);
        assert_eq!(
            spilled(&mut state, &config, 4, now),
            vec![(Kind::Move, D1, blocks(1, 0..3))]
        );
        // No pool has room: every prompt is left to KVCR's own eviction.
        let mut state = tight(&config, start, [0..3, 0..3, 0..3]);
        fill(&mut state, P, 7);
        fill(&mut state, D1, 7);
        assert!(spilled(&mut state, &config, 4, now).is_empty());
        // A tail whose head this pool has lost goes only where the head is.
        let mut state = tight(&config, start, [1..4, 0..3, 0..3]);
        assert_eq!(
            spilled(&mut state, &config, 4, now),
            vec![(Kind::Move, P, blocks(2, 0..3))]
        );
        let mut state = tight(&config, start, [1..4, 0..3, 0..3]);
        state.store(D1, &[100], POOL, start);
        assert_eq!(
            spilled(&mut state, &config, 4, now),
            vec![(Kind::Move, D1, blocks(1, 1..4))]
        );
    }

    #[test]
    fn a_block_arriving_in_a_pool_joins_the_prompt_of_the_block_before_it() {
        let now = Instant::now();
        let places = |config: &Config| {
            let mut state = State::new(2);
            // The GPU store teaches the ancestry of three blocks. They reach the pool one by
            // one, announced without tokens, the last before the middle one.
            let tokens: Vec<u32> = (0..12).collect();
            state.apply(config, D, stored_event(&[11, 12, 13], None, tokens, None, None), now);
            for hash in [11, 13, 12] {
                let arrived = stored_event(&[hash], None, Vec::new(), Some("CPU"), Some("kvcr"));
                state.apply(config, D, arrived, now);
            }
            [11, 12, 13].map(|hash| (state.meta[&hash].root, state.meta[&hash].depth))
        };
        assert_eq!(places(&whole(1)), [(11, 0), (11, 1), (11, 2)]);
        // Without whole prompts each stands for itself, as before.
        assert_eq!(places(&pooled(1)), [(11, 0), (12, 0), (13, 0)]);
    }

    /// `pooled`, with some of the four switches that change what prefetch sends and keeps.
    fn switched(decodes: usize, switch: impl Fn(&mut Config)) -> Config {
        let mut config = pooled(decodes);
        switch(&mut config);
        config.validate().unwrap();
        config
    }

    /// One waiting request whose prefix of four blocks is in the decode pool and still on the
    /// prefill worker's GPU, and a prefill pool full of blocks nobody needs. What the prefill
    /// pool is told to drop and the decode worker to send in two rounds, with the drops
    /// confirmed after each.
    fn sent_for_a_prefix_on_the_prefill_gpu(config: &Config) -> Transfers {
        let start = Instant::now();
        let mut state = known(config, 1, 6);
        state.store(D, &blocks(1, 0..4), POOL, start);
        state.store(P, &blocks(1, 0..4), GPU, start);
        let full: Vec<u64> = (901..=910).collect();
        state.store(P, &full, POOL, start);
        let waiting = prompt(1, 6);
        state.credit(config, &query("a", 5, &waiting, 0), start);
        assert_eq!(state.waiting.len(), 1);
        let (mut budget, mut actions) = (8, Transfers::new());
        for _ in 0..2 {
            let before = actions.len();
            state.make_room(config, P, &mut budget, start, &mut actions);
            state.prefetches(config, D, &mut budget, start, &mut actions);
            let dropped: Vec<u64> = actions[before..]
                .iter()
                .filter(|(kind, _, _)| *kind == Kind::Invalidate)
                .flat_map(|(_, _, hashes)| hashes.iter().copied())
                .collect();
            state.remove(P, &dropped, POOL);
        }
        actions
    }

    #[test]
    fn with_the_four_switches_off_a_prefix_on_the_prefill_gpu_is_left_out_as_before() {
        let config = pooled(1);
        assert!(!config.prefetch_over_gpu && !config.prefetch_booked);
        assert!(!config.prefetch_queue_order && !config.release_promoted);
        // As without the switches: the prefill worker has the prefix, if only on its GPU, so
        // nothing is sent and no room is made for it.
        assert_eq!(sent_for_a_prefix_on_the_prefill_gpu(&config), Transfers::new());
    }

    #[test]
    fn with_prefetch_over_gpu_a_prefix_the_prefill_gpu_still_holds_goes_to_its_pool() {
        let config = switched(1, |config| config.prefetch_over_gpu = true);
        // Room is made for the four blocks, and they are sent once it is there.
        assert_eq!(
            sent_for_a_prefix_on_the_prefill_gpu(&config),
            vec![
                (Kind::Invalidate, P, vec![901, 902, 903, 904]),
                (Kind::Prefetch, P, blocks(1, 0..4)),
            ]
        );
        // The decode pool lacks the third block. What a round sends when the prefill worker
        // holds `gpu` on its GPU and `pool` in its pool.
        let sent = |gpu: &[u64], pool: &[u64]| {
            let start = Instant::now();
            let mut state = known(&config, 1, 6);
            state.store(D, &[100, 101, 103], POOL, start);
            state.store(P, gpu, GPU, start);
            state.store(P, pool, POOL, start);
            let waiting = prompt(1, 6);
            state.credit(&config, &query("a", 5, &waiting, 0), start);
            assert_eq!(state.waiting.len(), 1);
            let (mut budget, mut actions) = (4, Transfers::new());
            state.prefetches(&config, D, &mut budget, start, &mut actions);
            actions
        };
        // A block that is in no pool but on the prefill GPU does not end the prefix: the block
        // behind it is of use while the GPU keeps that one, and is sent.
        assert_eq!(
            sent(&blocks(1, 0..4), &[]),
            vec![(Kind::Prefetch, P, vec![100, 101, 103])]
        );
        // A block that is nowhere ends it, as before.
        assert_eq!(
            sent(&[100, 101, 103], &[]),
            vec![(Kind::Prefetch, P, vec![100, 101])]
        );
        // What the prefill pool holds is there to stay and is not sent again.
        assert_eq!(
            sent(&blocks(1, 0..4), &[100, 101]),
            vec![(Kind::Prefetch, P, vec![103])]
        );
    }

    #[test]
    fn with_prefetch_booked_a_prefix_is_still_sent_for_after_the_prefill_booking() {
        let start = Instant::now();
        // Two requests with three blocks each in the decode pool, and a prefill pool full of
        // blocks nobody needs. The first request is booked on the prefill worker, the second
        // still waits. One round, with the pool's drops confirmed before the prefetch.
        let round = |config: &Config| {
            let mut state = known(config, 2, 6);
            state.store(D, &blocks(1, 0..3), POOL, start);
            state.store(D, &blocks(2, 0..3), POOL, start);
            let full: Vec<u64> = (901..=910).collect();
            state.store(P, &full, POOL, start);
            let (first, second) = (prompt(1, 6), prompt(2, 6));
            state.credit(config, &query("a", 5, &first, 0), start);
            state.credit(config, &query("b", 5, &second, 0), start);
            let chain = state.chain(config, first);
            state.hop_booked("a", &chain, Some(P), None, start);
            assert_eq!((state.waiting.len(), state.hops.len()), (1, 1));
            let (mut budget, mut actions) = (4, Transfers::new());
            state.make_room(config, P, &mut budget, start, &mut actions);
            let dropped = actions[0].2.clone();
            state.remove(P, &dropped, POOL);
            state.prefetches(config, D, &mut budget, start, &mut actions);
            actions
        };
        // Without the switch the booked request is out of it: room is made and filled for
        // the waiting one alone.
        assert_eq!(
            round(&pooled(1)),
            vec![
                (Kind::Invalidate, P, vec![901, 902, 903]),
                (Kind::Prefetch, P, blocks(2, 0..3)),
            ]
        );
        // With it room is made for both prefixes, and the booked request's goes first.
        let booked = switched(1, |config| config.prefetch_booked = true);
        let six: Vec<u64> = blocks(1, 0..3).into_iter().chain(blocks(2, 0..3)).collect();
        assert_eq!(
            round(&booked),
            vec![
                (Kind::Invalidate, P, vec![901, 902, 903, 904, 905, 906]),
                (Kind::Prefetch, P, six),
            ]
        );
        // Once its decode booking has ended the hop, nothing is sent for it.
        let mut state = known(&booked, 1, 6);
        state.store(D, &blocks(1, 0..3), POOL, start);
        let chain = state.chain(&booked, prompt(1, 6));
        state.hop_booked("a", &chain, Some(P), None, start);
        assert!(state.hop_finished("a"));
        let (mut budget, mut actions) = (4, Transfers::new());
        state.prefetches(&booked, D, &mut budget, start, &mut actions);
        assert!(actions.is_empty());

        // Two prefill pools, the first with two free slots and the second empty. The first
        // request is booked on the first prefill worker, the second request waits.
        let two_pools = |config: &Config| {
            let mut state = known(config, 2, 6);
            state.workers[2].router_id = Some(71);
            state.store(2, &blocks(1, 0..3), POOL, start);
            state.store(2, &blocks(2, 0..3), POOL, start);
            state.store(0, &[901, 902, 903, 904, 905, 906, 907, 908], POOL, start);
            let (first, second) = (prompt(1, 6), prompt(2, 6));
            state.credit(config, &query("b", 71, &second, 0), start);
            let chain = state.chain(config, first);
            state.hop_booked("a", &chain, Some(0), None, start);
            let (mut budget, mut actions) = (4, Transfers::new());
            state.prefetches(config, 2, &mut budget, start, &mut actions);
            actions
        };
        let mut pools = two_prefill(10);
        assert_eq!(two_pools(&pools), vec![(Kind::Prefetch, 1, blocks(2, 0..3))]);
        // A booked request's prefix goes to the pool of the worker it runs on, as far as
        // that pool has room, and a waiting one still to the pool with the most room.
        pools.prefetch_booked = true;
        pools.validate().unwrap();
        assert_eq!(
            two_pools(&pools),
            vec![
                (Kind::Prefetch, 0, vec![100, 101]),
                (Kind::Prefetch, 1, blocks(2, 0..3)),
            ]
        );
    }

    #[test]
    fn with_prefetch_queue_order_the_request_with_the_fewest_tokens_to_compute_goes_first() {
        let start = Instant::now();
        // Three requests arrive in this order: two with nine blocks to compute and one with
        // three. Each has three blocks in the decode pool, and the prefill pool has room for
        // two of the three prefixes. With `book`, the second request is booked on the prefill
        // worker before the round. The blocks the round sends, in the order it names them.
        let sent = |config: &Config, book: bool| {
            let mut state = known(config, 3, 3);
            for session in 1..=3 {
                state.store(D, &blocks(session, 0..3), POOL, start);
            }
            state.store(P, &[901, 902, 903, 904], POOL, start);
            let prompts = [prompt(1, 12), prompt(2, 12), prompt(3, 6)];
            for (id, asked) in ["a", "b", "c"].into_iter().zip(&prompts) {
                state.credit(config, &query(id, 5, asked, 0), start);
            }
            // The prompt less the three blocks a prefill worker could fetch, in tokens.
            let costs: Vec<usize> = state.waiting.iter().map(|waiting| waiting.cost).collect();
            assert_eq!(costs, [36, 36, 12]);
            if book {
                let chain = state.chain(config, prompts[1].clone());
                state.hop_booked("b", &chain, Some(P), None, start);
            }
            let (mut budget, mut actions) = (4, Transfers::new());
            state.prefetches(config, D, &mut budget, start, &mut actions);
            assert_eq!(actions.len(), 1);
            let (kind, target, hashes) = actions.remove(0);
            assert_eq!((kind, target), (Kind::Prefetch, P));
            hashes
        };
        let of = |sessions: [u64; 2]| -> Vec<u64> {
            let prefixes = sessions.into_iter().map(|session| blocks(session, 0..3));
            prefixes.flatten().collect()
        };
        let arrival = pooled(1);
        let queue = switched(1, |config| config.prefetch_queue_order = true);
        // Oldest first, as before. In queue order the short request first, and of the two
        // that cost the same the one that arrived first.
        assert_eq!(sent(&arrival, false), of([1, 2]));
        assert_eq!(sent(&queue, false), of([3, 1]));
        // A booked request has left the queue and is not sent for.
        assert_eq!(sent(&arrival, true), of([1, 3]));
        assert_eq!(sent(&queue, true), of([3, 1]));
        // With `prefetch_booked` it comes before any waiting request, which follow in
        // arrival order or in queue order.
        let booked = switched(1, |config| config.prefetch_booked = true);
        let both = switched(1, |config| {
            config.prefetch_booked = true;
            config.prefetch_queue_order = true;
        });
        assert_eq!(sent(&booked, true), of([2, 1]));
        assert_eq!(sent(&both, true), of([2, 3]));
    }

    /// The tokens of a prompt of four blocks, and the prompt as the router hashes it.
    fn spoken() -> (Vec<u32>, Vec<u64>) {
        let tokens: Vec<u32> = (0..16).collect();
        let hashes = compute_block_hash_for_seq(&tokens, 4, Default::default());
        (tokens, hashes.iter().map(|hash| hash.0).collect())
    }

    /// What a worker's engine announces when it puts blocks on its GPU.
    fn on_gpu(hashes: &[u64], parent: Option<u64>, tokens: &[u32]) -> RawKvEvent {
        stored_event(hashes, parent, tokens.to_vec(), None, None)
    }

    /// A request for the first `len` blocks of `spoken`, booked on the prefill worker. Its
    /// first three blocks, 11 to 13, are known: the decode pool holds them, and the prefill
    /// worker's GPU still has them from the session's last turn.
    fn booked_on_prefill(config: Config, len: usize) -> Shared {
        let start = Instant::now();
        let (tokens, prompt) = spoken();
        let mut state = State::new(2);
        let three = tokens[..12].to_vec();
        let pool = stored_event(&[11, 12, 13], None, three, Some("CPU"), Some("kvcr"));
        state.apply(&config, D, pool, start);
        state.apply(&config, P, on_gpu(&[11, 12, 13], None, &tokens[..12]), start);
        let shared = Shared {
            config,
            state: Mutex::new(state),
        };
        // Its GPU has the prefix, so the booking fetches nothing.
        let actions = shared.actions(Some("tcp://p:1"), 1, "hop", prompt[..len].to_vec());
        assert!(actions.is_empty());
        shared
    }

    #[test]
    fn with_release_promoted_a_prefix_is_kept_until_the_engine_has_it_on_its_gpu() {
        let start = Instant::now();
        let later = start + secs(3600);
        let (tokens, prompt) = spoken();
        let headroom = |release: bool| {
            switched(1, |config| {
                config.pool_headroom_blocks = 2;
                config.release_promoted = release;
            })
        };
        let prefix = HashSet::from([11, 12, 13]);

        let shared = booked_on_prefill(headroom(true), 4);
        let config = &shared.config;
        let mut state = shared.state.lock();
        // The prefix arrives in the prefill pool, beside seven newer blocks nobody needs.
        // The worker's GPU has held it since before the booking, which says nothing about
        // this request: its engine has not looked it up yet.
        state.store(P, &[11, 12, 13], POOL, start);
        state.store(P, &[901, 902, 903, 904, 905, 906, 907], POOL, later);
        assert_eq!(state.needed(), prefix);
        // The requests ahead of it push the prefix off the GPU.
        state.apply(config, P, removed_event(&[11, 12, 13], None, None), start);
        // Its lookup stages the prefix in the host tier, which may drop it again before the
        // GPU has it: no sign.
        let staged = stored_event(&[11, 12, 13], None, tokens[..12].to_vec(), Some("CPU"), None);
        state.apply(config, P, staged, start);
        // Nor is what another request could put on the GPU: one that shares the first two
        // blocks, or all three and then goes another way.
        state.apply(config, P, on_gpu(&[11, 12], None, &tokens[..8]), start);
        state.apply(config, P, on_gpu(&[13], Some(12), &tokens[8..12]), start);
        // Nor is the request's own next block on another worker's GPU, or in this worker's
        // host tier.
        state.apply(config, D, on_gpu(&[14], Some(13), &tokens[12..]), start);
        let next = stored_event(&[14], Some(13), tokens[12..].to_vec(), Some("CPU"), None);
        state.apply(config, P, next, start);
        assert_eq!(state.needed(), prefix);
        assert_eq!(state.counters.released_hops, 0);
        // So the pool keeps the prefix, its oldest blocks, and gives up newer ones for its
        // headroom.
        let (mut budget, mut actions) = (4, Transfers::new());
        state.make_room(config, P, &mut budget, later, &mut actions);
        assert_eq!(actions, vec![(Kind::Invalidate, P, vec![901, 902])]);

        // The prefill engine stores the block that follows the prefix in this request's
        // prompt: it has looked the request up and is computing it.
        state.apply(config, P, on_gpu(&[14], Some(13), &tokens[12..]), later);
        assert!(state.needed().is_empty());
        assert_eq!(state.counters.released_hops, 1);
        // Now the pool copy makes the room.
        actions.clear();
        state.make_room(config, P, &mut budget, later, &mut actions);
        assert_eq!(actions, vec![(Kind::Invalidate, P, vec![11, 12])]);
        // The decode booking is still this request's handoff.
        drop(state);
        assert!(shared.actions(Some("tcp://d0:1"), 2, "hop", prompt).is_empty());
        assert_eq!(shared.state.lock().counters.decode_hops, 1);

        // Without the switch the same store changes nothing: the prefix is kept until the
        // decode booking, as before.
        let shared = booked_on_prefill(headroom(false), 4);
        let mut state = shared.state.lock();
        state.store(P, &[11, 12, 13], POOL, start);
        state.apply(&shared.config, P, on_gpu(&[14], Some(13), &tokens[12..]), later);
        assert_eq!(state.needed(), prefix);
        assert_eq!(state.counters.released_hops, 0);
        assert!(state.hop_finished("hop"));
        assert!(state.needed().is_empty());
    }

    #[test]
    fn with_release_promoted_a_prompt_that_ends_with_its_prefix_is_released_by_its_last_block() {
        let start = Instant::now();
        let (tokens, _) = spoken();
        let config = switched(1, |config| config.release_promoted = true);
        let shared = booked_on_prefill(config, 3);
        let config = &shared.config;
        let mut state = shared.state.lock();
        // No block follows the three known ones in this prompt, so none can show that the
        // engine has it. The last of them was on the GPU before the booking and still is
        // when the prefix arrives in the pool and when the engine stores another request's
        // block: no sign.
        state.store(P, &[11, 12, 13], POOL, start);
        state.apply(config, P, on_gpu(&[21], None, &[100, 101, 102, 103]), start);
        assert_eq!(state.workers[P].held[&13], GPU | POOL);
        assert_eq!(state.needed().len(), 3);
        // The prefix off the GPU, then staged in the host tier, then its first two blocks
        // back on the GPU: no sign.
        state.apply(config, P, removed_event(&[11, 12, 13], None, None), start);
        let staged = stored_event(&[11, 12, 13], None, tokens[..12].to_vec(), Some("CPU"), None);
        state.apply(config, P, staged, start);
        state.apply(config, P, on_gpu(&[11, 12], None, &tokens[..8]), start);
        assert_eq!(state.needed().len(), 3);
        assert_eq!(state.counters.released_hops, 0);
        // Its last block back on the GPU: the engine has loaded the whole prefix.
        state.apply(config, P, on_gpu(&[13], Some(12), &tokens[8..12]), start);
        assert!(state.needed().is_empty());
        assert_eq!(state.counters.released_hops, 1);
    }

    #[test]
    fn with_release_promoted_a_booked_request_is_sent_nothing_once_its_prefix_is_taken_up() {
        let start = Instant::now();
        let (tokens, _) = spoken();
        let config = switched(1, |config| {
            config.prefetch_booked = true;
            config.release_promoted = true;
        });
        let shared = booked_on_prefill(config, 4);
        let config = &shared.config;
        let mut state = shared.state.lock();
        let off_gpu = || removed_event(&[11, 12, 13], None, None);
        let sent = |state: &mut State| {
            let (mut budget, mut actions) = (4, Transfers::new());
            state.prefetches(config, D, &mut budget, start, &mut actions);
            actions
        };
        // While the prefill GPU has the prefix nothing is sent for the booked request. When
        // the GPU has dropped it, it is.
        assert!(sent(&mut *state).is_empty());
        state.apply(config, P, off_gpu(), start);
        assert_eq!(sent(&mut *state), vec![(Kind::Prefetch, P, vec![11, 12, 13])]);
        state.store(P, &[11, 12, 13], POOL, start);
        assert!(state.transfers.is_empty());
        // The engine reads it back and computes on: one store names the prefix and the block
        // after it.
        state.apply(config, P, on_gpu(&[11, 12, 13, 14], None, &tokens), start);
        assert_eq!(state.counters.released_hops, 1);
        // Whatever the worker drops of the prefix from now on is not sent for again.
        state.remove(P, &[11, 12, 13], POOL);
        state.apply(config, P, off_gpu(), start);
        assert!(sent(&mut *state).is_empty());
    }

    #[test]
    fn a_direct_round_sends_for_a_booked_request_whose_prefix_the_prefill_gpu_still_holds() {
        let start = Instant::now();
        // A request booked on the prefill worker, which has the prefix on its GPU; the decode
        // pool holds it too. What one round sends.
        let round = |config: Config| {
            let mut state = known(&config, 1, 6);
            state.store(D, &blocks(1, 0..4), POOL, start);
            state.store(P, &blocks(1, 0..4), GPU, start);
            let shared = Shared {
                config,
                state: Mutex::new(state),
            };
            assert!(shared.actions(Some("tcp://p:1"), 1, "hop", prompt(1, 6)).is_empty());
            shared.round(1, &mut |_, _| true)
        };
        let mut config = direct(1);
        config.prefetch_moves = true;
        // As without the switches: nothing, the request is booked and its worker has the prefix.
        assert!(round(config.clone()).is_empty());
        // Both switches together, sent as a move: the prefix leaves the decode pool for the
        // prefill pool, where it outlasts the copy on the GPU.
        config.prefetch_over_gpu = true;
        config.prefetch_booked = true;
        config.validate().unwrap();
        assert_eq!(
            round(config),
            vec![(D, vec![(Kind::Move, P, blocks(1, 0..4))])]
        );
    }

    #[test]
    fn the_four_prefetch_switches_are_off_unless_asked_for_and_need_prefetch() {
        let config: Config = serde_json::from_value(parameters(1, 10)).unwrap();
        assert!(!config.prefetch_over_gpu && !config.prefetch_booked);
        assert!(!config.prefetch_queue_order && !config.release_promoted);
        let switches = [
            "prefetch_over_gpu",
            "prefetch_booked",
            "prefetch_queue_order",
            "release_promoted",
        ];
        for name in switches {
            // Refused by itself, and with everything but `prefetch`.
            assert_eq!(
                check(|v| v[name] = true.into()),
                Err(format!("{name} needs prefetch"))
            );
            assert_eq!(
                check(|v| {
                    v[name] = true.into();
                    v["spill"] = true.into();
                    v["local_prefill_tokens"] = 2048.into();
                    v["pool_headroom_blocks"] = 2.into();
                }),
                Err(format!("{name} needs prefetch"))
            );
            assert!(
                check(|v| {
                    v[name] = true.into();
                    v["prefetch"] = true.into();
                    v["local_prefill_tokens"] = 2048.into();
                })
                .is_ok()
            );
            // Only `true` and `false` are taken.
            assert!(check(|v| v[name] = 1.into()).is_err());
        }
        // All four in an arm's parameter string, on top of what the launcher passes.
        let arm = concat!(
            r#"{"insure":true,"prefetch":true,"prefetch_moves":true,"pool_headroom_blocks":128,"#,
            r#""waiting_ttl_ms":60000,"max_actions_per_booking":8,"max_inflight_blocks":1024,"#,
            r#""direct":true,"prefetch_over_gpu":true,"prefetch_booked":true,"#,
            r#""prefetch_queue_order":true,"release_promoted":true}"#,
        );
        let mut value = parameters(1, 674);
        value["local_prefill_tokens"] = 3830.into();
        let arm: serde_json::Value = serde_json::from_str(arm).unwrap();
        for (key, setting) in arm.as_object().unwrap() {
            value[key.as_str()] = setting.clone();
        }
        let config: Config = serde_json::from_value(value).unwrap();
        config.validate().unwrap();
        assert!(config.prefetch_over_gpu && config.prefetch_booked);
        assert!(config.prefetch_queue_order && config.release_promoted);
    }

    /// `direct` with prefixes sent as moves, which is how the four switches are meant to run.
    fn moving(decodes: usize, switch: impl Fn(&mut Config)) -> Config {
        let mut config = direct(decodes);
        config.prefetch_moves = true;
        switch(&mut config);
        config.validate().unwrap();
        config
    }

    /// A prefill pool of ten with six blocks that a request booked there needs, and two
    /// waiting requests with four blocks each in the decode pool. With `gpu`, the prefill
    /// worker's GPU still holds those eight.
    fn two_waiting_for_four_slots(config: Config, gpu: bool) -> Shared {
        let start = Instant::now();
        let mut state = known(&config, 3, 6);
        state.store(P, &blocks(3, 0..6), POOL, start);
        let chain = state.chain(&config, prompt(3, 6));
        state.hop_booked("running", &chain, Some(P), None, start);
        for session in 1..=2 {
            state.store(D, &blocks(session, 0..4), POOL, start);
            if gpu {
                state.store(P, &blocks(session, 0..4), GPU, start);
            }
        }
        let (first, second) = (prompt(1, 6), prompt(2, 6));
        state.credit(&config, &query("a", 5, &first, 0), start);
        state.credit(&config, &query("b", 5, &second, 0), start);
        assert_eq!(state.waiting.len(), 2);
        Shared {
            config,
            state: Mutex::new(state),
        }
    }

    #[test]
    fn with_either_switch_a_moved_block_keeps_its_slot_until_its_pool_reports_it() {
        let start = Instant::now();
        let first = vec![(D, vec![(Kind::Move, P, blocks(1, 0..4))])];
        let over_gpu = |config: &mut Config| config.prefetch_over_gpu = true;
        let booked = |config: &mut Config| config.prefetch_booked = true;
        // Either switch alone. Without `prefetch_over_gpu` a prefix on the prefill GPU is
        // not sent at all, so there the GPU holds nothing.
        let switches: [(&dyn Fn(&mut Config), bool); 2] = [(&over_gpu, true), (&booked, false)];
        for (switch, gpu) in switches {
            let shared = two_waiting_for_four_slots(moving(1, switch), gpu);
            let config = &shared.config;
            // The four free slots go to the first request.
            assert_eq!(shared.round(1, &mut |_, _| true), first);
            {
                // The decode worker's events come first: it has handed the blocks over and
                // dropped them, which confirms the move. The prefill pool has them and has
                // not said so yet.
                let mut state = shared.state.lock();
                state.removed(D, &blocks(1, 0..4), POOL, start);
                assert!(state.transfers.is_empty());
                assert_eq!((state.workers[P].pool, state.landing.len()), (6, 4));
                // They are in no pool's inventory, and their slots are taken all the same.
                assert_eq!(state.room(config, P), 0);
            }
            // So the round in between sends nothing for the second request.
            assert!(shared.round(1, &mut |_, _| true).is_empty());
            {
                let mut state = shared.state.lock();
                state.store(P, &blocks(1, 0..4), POOL, start);
                assert!(state.landing.is_empty());
                assert_eq!((state.workers[P].pool, state.room(config, P)), (10, 0));
            }
            assert!(shared.round(1, &mut |_, _| true).is_empty());
        }

        // A moved block that never arrives, because its source had lost it before it was
        // asked, gives its slot back after a few seconds.
        let shared = two_waiting_for_four_slots(moving(1, over_gpu), true);
        let config = &shared.config;
        assert_eq!(shared.round(1, &mut |_, _| true), first);
        let mut state = shared.state.lock();
        state.removed(D, &blocks(1, 0..4), POOL, start);
        state.expire(config, start + LANDING_TIMEOUT - secs(1));
        assert_eq!((state.landing.len(), state.room(config, P)), (4, 0));
        state.expire(config, start + LANDING_TIMEOUT);
        assert_eq!((state.landing.len(), state.room(config, P)), (0, 4));
        drop(state);

        // With the switches off the plugin does not look, as before them: the four slots are
        // given out a second time in between, and the pool of ten is named fourteen blocks.
        let shared = two_waiting_for_four_slots(moving(1, |_| {}), false);
        assert_eq!(shared.round(1, &mut |_, _| true), first);
        shared.state.lock().removed(D, &blocks(1, 0..4), POOL, start);
        assert_eq!(shared.state.lock().room(&shared.config, P), 4);
        assert_eq!(
            shared.round(1, &mut |_, _| true),
            vec![(D, vec![(Kind::Move, P, blocks(2, 0..4))])]
        );
    }

    #[test]
    fn with_prefetch_over_gpu_a_block_on_its_way_in_is_not_moved_from_a_second_pool() {
        let start = Instant::now();
        // Two decode pools hold the same two blocks of a waiting request's prefix. What two
        // rounds send, with the first pool's drop seen in between and the prefill pool's
        // store not yet. With `gpu`, the prefill worker's GPU holds the blocks.
        let rounds = |config: Config, gpu: bool| {
            let mut state = known(&config, 1, 6);
            state.workers[D].router_id = Some(5);
            state.store(D, &blocks(1, 0..2), POOL, start);
            state.store(D1, &blocks(1, 0..2), POOL, start);
            if gpu {
                state.store(P, &blocks(1, 0..2), GPU, start);
            }
            let asked = prompt(1, 6);
            state.credit(&config, &query("a", 5, &asked, 0), start);
            assert_eq!(state.waiting.len(), 1);
            let shared = Shared {
                config,
                state: Mutex::new(state),
            };
            let first = shared.round(1, &mut |_, _| true);
            assert_eq!(first, vec![(D, vec![(Kind::Move, P, blocks(1, 0..2))])]);
            shared.state.lock().removed(D, &blocks(1, 0..2), POOL, start);
            shared.round(1, &mut |_, _| true)
        };
        // The blocks are in the prefill pool, unreported: the second pool keeps its copy.
        let config = moving(2, |config| config.prefetch_over_gpu = true);
        assert!(rounds(config, true).is_empty());
        // As before them, with the switches off: the second pool is told to move them
        // as well, which copies nothing and costs it its copy.
        assert_eq!(
            rounds(moving(2, |_| {}), false),
            vec![(D1, vec![(Kind::Move, P, blocks(1, 0..2))])]
        );
    }

    #[test]
    fn with_two_prefill_workers_the_queue_order_counts_what_either_of_them_holds() {
        let start = Instant::now();
        // Two requests of seven blocks. "b" arrives first: two of its blocks are in the
        // decode pool, within reach of both prefill workers. Then "a": the first prefill
        // worker has five of its blocks on its GPU, which the second cannot fetch, and the
        // decode pool holds the sixth. What a round sends for them.
        let sent = |config: &Config| {
            let mut state = known(config, 2, 7);
            state.workers[2].router_id = Some(71);
            state.store(2, &blocks(2, 0..2), POOL, start);
            state.store(0, &blocks(1, 0..5), GPU, start);
            state.store(2, &blocks(1, 5..6), POOL, start);
            let (first, second) = (prompt(2, 7), prompt(1, 7));
            let credit = state.credit(config, &query("b", 71, &first, 0), start);
            assert_eq!(credit.prefill_cached_tokens, 8);
            // The queue is still credited with the least either could reuse, which is
            // nothing. But it orders by the most either has cached: the router's own figure
            // for the first prefill worker, five blocks.
            let credit = state.credit(config, &query("a", 71, &second, 0), start);
            assert_eq!(credit.prefill_cached_tokens, 0);
            let costs: Vec<usize> = state.waiting.iter().map(|waiting| waiting.cost).collect();
            assert_eq!(costs, [28 - 8, 28 - 20]);
            let (mut budget, mut actions) = (4, Transfers::new());
            state.prefetches(config, 2, &mut budget, start, &mut actions);
            actions
        };
        let mut config = two_prefill(10);
        // Oldest first, as before.
        assert_eq!(sent(&config), vec![(Kind::Prefetch, 0, vec![200, 201, 105])]);
        // In queue order "a" has the fewest tokens to compute and goes first.
        config.prefetch_queue_order = true;
        config.validate().unwrap();
        assert_eq!(sent(&config), vec![(Kind::Prefetch, 0, vec![105, 200, 201])]);
    }

    #[test]
    fn with_two_prefill_pools_a_booked_prefix_is_not_cut_short_for_one_booked_after_it() {
        let start = Instant::now();
        let mut config = two_prefill(10);
        config.prefetch_booked = true;
        config.max_blocks_per_action = 2;
        config.validate().unwrap();
        // "first" is booked on the second prefill worker and has three blocks in the decode
        // pool. "second" is booked after it on the first prefill worker and has one. What a
        // round with `budget` actions sends.
        let sent = |budget: usize| {
            let mut state = known(&config, 2, 6);
            state.store(2, &blocks(1, 0..3), POOL, start);
            state.store(2, &blocks(2, 0..1), POOL, start);
            let first = state.chain(&config, prompt(1, 6));
            let second = state.chain(&config, prompt(2, 6));
            state.hop_booked("first", &first, Some(1), None, start);
            state.hop_booked("second", &second, Some(0), None, start);
            let (mut budget, mut actions) = (budget, Transfers::new());
            state.prefetches(&config, 2, &mut budget, start, &mut actions);
            // Every block that was picked is sent and counts as in flight.
            let named: usize = actions.iter().map(|(_, _, hashes)| hashes.len()).sum();
            assert_eq!(state.transfers.len(), named);
            actions
        };
        // One action goes to one pool and names two blocks. With two actions both are the
        // first request's, whose pool is sent for first.
        assert_eq!(
            sent(2),
            vec![
                (Kind::Prefetch, 1, vec![100, 101]),
                (Kind::Prefetch, 1, vec![102]),
            ]
        );
        // The third action is the second request's.
        assert_eq!(
            sent(3),
            vec![
                (Kind::Prefetch, 1, vec![100, 101]),
                (Kind::Prefetch, 1, vec![102]),
                (Kind::Prefetch, 0, vec![200]),
            ]
        );
        assert_eq!(sent(1), vec![(Kind::Prefetch, 1, vec![100, 101])]);
    }

    #[test]
    fn with_prefetch_booked_no_room_is_made_on_a_worker_whose_socket_takes_no_envelope() {
        let start = Instant::now();
        let mut config = two_prefill(4);
        config.prefetch_booked = true;
        config.validate().unwrap();
        // A request booked on the first prefill worker, whose pool is full of blocks nobody
        // needs. Its three known blocks are in the decode pool. What one round plans.
        let planned = |refusing: bool| {
            let mut state = known(&config, 1, 6);
            state.store(2, &blocks(1, 0..3), POOL, start);
            state.store(0, &[901, 902, 903, 904], POOL, start);
            let chain = state.chain(&config, prompt(1, 6));
            state.hop_booked("a", &chain, Some(0), None, start);
            state.workers[0].refusing = refusing;
            let (mut budget, mut actions) = (4, Transfers::new());
            state.make_room(&config, 0, &mut budget, start, &mut actions);
            state.prefetches(&config, 2, &mut budget, start, &mut actions);
            actions
        };
        // Room is made in the pool of the worker it is booked on, which is not the pool a
        // waiting prefix would go to.
        assert_eq!(
            planned(false),
            vec![(Kind::Invalidate, 0, vec![901, 902, 903])]
        );
        // While that worker's socket takes no envelope nothing is sent to its pool, so
        // nothing is dropped from it either.
        assert_eq!(planned(true), Transfers::new());
    }

    #[test]
    fn with_prefetch_booked_a_request_whose_decode_booking_is_overdue_is_given_up() {
        let start = Instant::now();
        // A request is booked on the prefill worker, and its decode booking does not come:
        // its client gave up. `age` later another request starts waiting. Three blocks of
        // each are in the decode pool, and the prefill pool has three free slots. What the
        // round sends, whether the first request's prefix is still kept, and whether a
        // decode booking would still be its handoff.
        let planned = |config: &Config, age: Duration| {
            let mut state = known(config, 2, 6);
            state.store(D, &blocks(1, 0..3), POOL, start);
            state.store(D, &blocks(2, 0..3), POOL, start);
            state.store(P, &[901, 902, 903, 904, 905, 906, 907], POOL, start);
            let chain = state.chain(config, prompt(1, 6));
            state.hop_booked("gone", &chain, Some(P), None, start);
            let now = start + age;
            let live = prompt(2, 6);
            state.credit(config, &query("live", 5, &live, 0), now);
            state.expire(config, now);
            assert_eq!((state.waiting.len(), state.hops.len()), (1, 1));
            let (mut budget, mut actions) = (4, Transfers::new());
            state.prefetches(config, D, &mut budget, now, &mut actions);
            let needed = state.needed();
            let kept = blocks(1, 0..3).iter().all(|hash| needed.contains(hash));
            (actions, kept, state.hop_finished("gone"))
        };
        let sent = |session: u64| vec![(Kind::Prefetch, P, blocks(session, 0..3))];
        let booked = switched(1, |config| config.prefetch_booked = true);
        // Until ten minutes after its booking it comes before the request that waits.
        assert_eq!(
            planned(&booked, HOP_TIMEOUT - secs(1)),
            (sent(1), true, true)
        );
        // From then on nothing is sent or kept for it, and the waiting request is served.
        assert_eq!(planned(&booked, HOP_TIMEOUT), (sent(2), false, true));
        // Without the switch nothing is sent for a booked request, and its prefix is kept
        // however old the booking, as before the switch.
        assert_eq!(planned(&pooled(1), secs(3600)), (sent(2), true, true));
    }

    #[test]
    fn with_prefetch_booked_a_prefill_booking_wakes_the_direct_sender() {
        let start = Instant::now();
        let mut config = direct(1);
        config.prefetch_booked = true;
        config.validate().unwrap();
        let mut state = known(&config, 1, 6);
        state.store(D, &blocks(1, 0..3), POOL, start);
        // The sender, here this thread. The plugin has not seen this request wait, so
        // nothing has woken the sender for it before its booking.
        state.sender = Some(std::thread::current());
        let shared = Shared {
            config,
            state: Mutex::new(state),
        };
        shared.actions(Some("tcp://p:1"), 1, "hop", prompt(1, 6));
        std::thread::park_timeout(secs(10));
        assert!(start.elapsed() < secs(5));
        // The round that follows sends its prefix.
        assert_eq!(
            shared.round(1, &mut |_, _| true),
            vec![(D, vec![(Kind::Prefetch, P, blocks(1, 0..3))])]
        );
    }

    #[test]
    fn with_release_promoted_a_prefix_cut_by_max_prefix_blocks_waits_for_the_decode_booking() {
        let start = Instant::now();
        let (tokens, prompt) = spoken();
        // Two blocks are matched per request. The first `known` blocks of the prompt are
        // known: the decode pool holds them, and so does the prefill GPU. Then the request
        // is booked on the prefill worker.
        let four = [11, 12, 13, 14];
        let booked = |known: usize| {
            let mut config = switched(1, |config| config.release_promoted = true);
            config.max_prefix_blocks = 2;
            let (hashes, told) = (&four[..known], &tokens[..known * 4]);
            let mut state = State::new(2);
            let pool = stored_event(hashes, None, told.to_vec(), Some("CPU"), Some("kvcr"));
            state.apply(&config, D, pool, start);
            state.apply(&config, P, on_gpu(hashes, None, told), start);
            let shared = Shared {
                config,
                state: Mutex::new(state),
            };
            shared.actions(Some("tcp://p:1"), 1, "hop", prompt.clone());
            shared
        };
        let third = || on_gpu(&[13], Some(12), &tokens[8..12]);

        // All four blocks were known, so the block after the two that count was on the GPU
        // before the booking.
        let shared = booked(4);
        let mut state = shared.state.lock();
        assert_eq!(state.hops["hop"].chain, [11, 12]);
        assert!(state.hops["hop"].cut);
        // The GPU drops it and stores it again, as any request of this session makes it do:
        // no sign.
        state.apply(&shared.config, P, removed_event(&[13, 14], None, None), start);
        state.apply(&shared.config, P, third(), start);
        assert_eq!(state.counters.released_hops, 0);
        assert_eq!(state.needed(), HashSet::from([11, 12]));
        // The prefix is kept until the decode booking, as without the switch.
        assert!(state.hop_finished("hop"));
        assert!(state.needed().is_empty());
        drop(state);

        // Only two blocks were known, so the third is stored for the first time by a
        // request with this prefix: the sign, as ever.
        let shared = booked(2);
        let mut state = shared.state.lock();
        assert!(!state.hops["hop"].cut);
        state.apply(&shared.config, P, third(), start);
        assert_eq!(state.counters.released_hops, 1);
        assert!(state.needed().is_empty());
    }

    #[test]
    fn with_release_promoted_one_store_releases_one_of_two_requests_with_the_same_prompt() {
        let start = Instant::now();
        let (tokens, prompt) = spoken();
        let config = switched(1, |config| config.release_promoted = true);
        let shared = booked_on_prefill(config, 4);
        // The same prompt again under another ID, booked after the first.
        assert!(shared.actions(Some("tcp://p:1"), 1, "again", prompt).is_empty());
        let config = &shared.config;
        let mut state = shared.state.lock();
        let next = || on_gpu(&[14], Some(13), &tokens[12..]);
        // The engine computes the block after the prefix once, for one of the two, and the
        // other finds it on the GPU if it runs soon enough. The request booked first is
        // released. The prefix is kept for the other, which may run after the GPU has
        // dropped it.
        state.apply(config, P, next(), start);
        assert_eq!(state.counters.released_hops, 1);
        assert!(state.hops["hop"].taken && !state.hops["again"].taken);
        assert_eq!(state.needed(), HashSet::from([11, 12, 13]));
        // The GPU drops the block and the engine stores it again: for the second request.
        state.apply(config, P, removed_event(&[14], None, None), start);
        state.apply(config, P, next(), start);
        assert_eq!(state.counters.released_hops, 2);
        assert!(state.needed().is_empty());
    }

    #[test]
    fn with_release_promoted_the_released_line_times_the_sign_from_the_booking_and_the_load() {
        let start = Instant::now();
        let (tokens, _) = spoken();
        let config = switched(1, |config| config.release_promoted = true);
        let shared = booked_on_prefill(config, 4);
        let config = &shared.config;
        let mut state = shared.state.lock();
        state.hops.get_mut("hop").unwrap().at = start;
        state.store(P, &[11, 12, 13], POOL, start);
        // The GPU drops the prefix. Four seconds after the booking the engine looks the
        // request up and stages the prefix in its host tier, and a second later the load
        // has put all of it back on the GPU.
        state.apply(config, P, removed_event(&[11, 12, 13], None, None), start);
        let staged = stored_event(&[11, 12, 13], None, tokens[..12].to_vec(), Some("CPU"), None);
        state.apply(config, P, staged, start + secs(4));
        assert_eq!(state.hops["hop"].loaded, None);
        state.apply(config, P, on_gpu(&[11, 12, 13], None, &tokens[..12]), start + secs(5));
        assert_eq!(state.hops["hop"].loaded, Some(start + secs(5)));
        // The engine has the prefix now, but the request has not computed a block yet, and
        // until it does the prefix is kept: the sign is the request's own compute, which
        // comes when its turn does.
        assert_eq!(state.counters.released_hops, 0);
        assert_eq!(state.needed().len(), 3);
        assert_eq!(state.hops["hop"].waited(start + secs(8)), (8000, Some(3000)));
        // Nine seconds after the booking it computes its next block and is released. The
        // line then says 9,000 ms since the booking and 4,000 ms since the load.
        state.apply(config, P, on_gpu(&[14], Some(13), &tokens[12..]), start + secs(9));
        assert_eq!(state.counters.released_hops, 1);
        assert!(state.needed().is_empty());
        assert_eq!(state.hops["hop"].waited(start + secs(9)), (9000, Some(4000)));

        // A prefix that never left the GPU has no load to time: the request computes on from
        // the copy the GPU held before the booking.
        let shared = booked_on_prefill(switched(1, |config| config.release_promoted = true), 4);
        let mut state = shared.state.lock();
        state.hops.get_mut("hop").unwrap().at = start;
        state.apply(&shared.config, P, on_gpu(&[14], Some(13), &tokens[12..]), start + secs(2));
        assert_eq!(state.counters.released_hops, 1);
        assert_eq!(state.hops["hop"].waited(start + secs(2)), (2000, None));
    }

    // What an agent harness says: `announce_ttl_ms`, `session_end` and `announce_one_copy`.

    /// What a request says of its session in `x-dynamo-session-final`.
    const CONTINUES: Option<bool> = Some(false);
    const FINAL: Option<bool> = Some(true);

    /// `pooled` without spill, listening to a harness: an announced prompt is kept for five
    /// minutes, and a final request ends its session.
    fn harness(decodes: usize, switch: impl Fn(&mut Config)) -> Config {
        let mut config = pooled(decodes);
        config.spill = false;
        config.announce_ttl_ms = 300_000;
        config.session_end = true;
        switch(&mut config);
        config.validate().unwrap();
        config
    }

    /// What the plugin hears at a booking of `prompt` whose harness said `words` of its
    /// session, as `Shared::booked` passes it on.
    fn say(
        state: &mut State,
        config: &Config,
        booked: Booked,
        words: (&str, Option<bool>),
        prompt: Vec<u64>,
        now: Instant,
    ) -> Said {
        let chain = state.chain(config, prompt.iter().copied());
        state.heard(config, booked, words, &prompt, &chain, now)
    }

    /// Teach `state` a prompt of `len` blocks that shares its first `shared` blocks with
    /// session 1's prompt and then goes its own way, with engine hashes 500 + i. Returns its
    /// token-block hashes.
    fn forked(state: &mut State, shared: u64, len: u64) -> Vec<u64> {
        let mut parent = shared.checked_sub(1).map(|i| 100 + i);
        let mut prompt = prompt(1, shared);
        for i in shared..len {
            state.children.insert((parent, 5000 + i), 500 + i);
            parent = Some(500 + i);
            prompt.push(5000 + i);
        }
        prompt
    }

    /// The blocks kept at `now` for what was announced, in order.
    fn kept(state: &State, now: Instant) -> Vec<u64> {
        let mut kept: Vec<u64> = state.kept(now).into_iter().collect();
        kept.sort_unstable();
        kept
    }

    /// The blocks a booking's `kv.fetch` names.
    fn fetched(actions: &[KvHintAction]) -> Vec<u64> {
        let mut hashes = Vec::new();
        for action in actions.iter().filter(|action| action.action_type == "kv.fetch") {
            let payload = serde_json::to_value(&action.payload).unwrap();
            let named: Vec<u64> = serde_json::from_value(payload["block_hashes"].clone()).unwrap();
            hashes.extend(named);
        }
        hashes
    }

    /// The blocks a round names for `worker` in actions of one kind.
    fn told(sent: &[(usize, Transfers)], worker: usize, kind: Kind) -> Vec<u64> {
        sent.iter()
            .filter(|(to, _)| *to == worker)
            .flat_map(|(_, transfers)| transfers.iter())
            .filter(|(sent, _, _)| *sent == kind)
            .flat_map(|(_, _, hashes)| hashes.iter().copied())
            .collect()
    }

    /// Let `by` pass since the bookings so far and since what a harness said so far.
    fn age(state: &mut State, by: Duration) {
        for meta in state.meta.values_mut() {
            meta.last_use -= by;
        }
        for entry in &mut state.announced {
            entry.at -= by;
            entry.ended = entry.ended.map(|from| from - by);
        }
    }

    #[test]
    fn with_the_harness_parameters_off_a_session_and_its_final_flag_change_nothing() {
        let start = Instant::now();
        // The same four bookings, with what each one's harness says of its session.
        let run = |words: [Option<(&str, Option<bool>)>; 4]| {
            let config = pooled(1);
            assert!(config.announce_ttl_ms == 0 && !config.session_end);
            assert!(!config.announce_one_copy);
            let mut state = known(&config, 3, 6);
            for session in 1..=3 {
                state.store(D, &blocks(session, 0..3), POOL, start);
            }
            state.store(P, &[901, 902], POOL, start);
            let waiting = prompt(1, 6);
            state.credit(&config, &query("a", 5, &waiting, 0), start);
            let shared = Shared {
                config,
                state: Mutex::new(state),
            };
            let carried = vec![
                shared.booked(Some("tcp://p:1"), 1, "a", prompt(1, 6), words[0]),
                shared.booked(Some("tcp://d0:1"), 2, "a", prompt(1, 6), words[1]),
                shared.booked(Some("tcp://d0:1"), 2, "b", prompt(2, 6), words[2]),
                shared.booked(Some("tcp://p:1"), 1, "c", prompt(3, 6), words[3]),
            ];
            let state = shared.state.lock();
            assert!(state.announced.is_empty());
            assert_eq!(state.sessions(&shared.config, start), None);
            let mut needed: Vec<u64> = state.needed().into_iter().collect();
            needed.sort_unstable();
            let mut flying: Vec<u64> = state.transfers.keys().copied().collect();
            flying.sort_unstable();
            let summary = state.summary(&shared.config);
            let summary = summary.split(" move_confirm_mean_ms").next().unwrap();
            (carried, needed, flying, summary.to_string())
        };
        // Without a session, as `actions` books.
        let plain = run([None; 4]);
        assert!(plain.0.iter().any(|actions| !actions.is_empty()));
        assert!(!plain.2.is_empty());
        // With sessions that continue and sessions that end, and with one that says nothing.
        let spoken = [
            Some(("s1", CONTINUES)),
            Some(("s1", CONTINUES)),
            Some(("s2", FINAL)),
            Some(("s3", FINAL)),
        ];
        assert_eq!(run(spoken), plain);
        assert_eq!(run([Some(("s1", None)); 4]), plain);
    }

    #[test]
    fn a_decode_booking_that_says_the_session_continues_keeps_its_prompt() {
        let config = harness(1, |_| {});
        let start = Instant::now();
        // The prefill pool of ten is full: four blocks of session 1, the oldest in it, and
        // six that nobody needs. With `announce`, session 1's turn was handed off with the
        // word that the session continues. Then session 2's request starts waiting, with
        // four blocks in the decode pool, and the prefill pool makes room for them.
        let full = |announce: bool| {
            let mut state = known(&config, 2, 6);
            state.store(P, &blocks(1, 0..4), POOL, start);
            state.store(P, &[901, 902, 903, 904, 905, 906], POOL, start + secs(5));
            state.store(D, &blocks(2, 0..4), POOL, start);
            if announce {
                let words = ("s1", CONTINUES);
                let at = start + secs(6);
                let said = say(&mut state, &config, Booked::Handoff, words, prompt(1, 4), at);
                assert_eq!(
                    said,
                    Said {
                        announced: Some((4, 4)),
                        ..Said::default()
                    }
                );
            }
            let waiting = prompt(2, 6);
            state.credit(&config, &query("b", 5, &waiting, 0), start + secs(7));
            assert_eq!(state.waiting.len(), 1);
            let (mut budget, mut actions) = (4, Transfers::new());
            state.make_room(&config, P, &mut budget, start + secs(7), &mut actions);
            (state, actions)
        };
        // Without the word the oldest blocks go, which are session 1's.
        let (state, actions) = full(false);
        assert_eq!(actions, vec![(Kind::Invalidate, P, blocks(1, 0..4))]);
        assert!(kept(&state, start + secs(7)).is_empty());
        // With it they are kept, and other blocks go.
        let (state, actions) = full(true);
        assert_eq!(
            actions,
            vec![(Kind::Invalidate, P, vec![901, 902, 903, 904])]
        );
        assert_eq!(kept(&state, start + secs(7)), blocks(1, 0..4));
        assert_eq!(state.heard.announced, 1);
        // No request is behind the announced prompt: what requests need is as before.
        let mut needed: Vec<u64> = state.needed().into_iter().collect();
        needed.sort_unstable();
        assert_eq!(needed, blocks(2, 0..6));
        assert_eq!(state.counters.expected_hops, 1);
    }

    #[test]
    fn an_announced_prefix_is_copied_to_the_prefill_pool_once_the_decode_pool_has_it() {
        let start = Instant::now();
        // A turn of six blocks is handed off and its harness says that the session
        // continues. With `gpu` the prefill worker still has the turn on its GPU. What the
        // decode worker is told to send, before and after it has put the turn in its pool.
        let sent = |config: &Config, gpu: bool| {
            let mut state = known(config, 1, 6);
            if gpu {
                state.store(P, &blocks(1, 0..6), GPU, start);
            }
            let words = ("s1", CONTINUES);
            let said = say(&mut state, config, Booked::Handoff, words, prompt(1, 6), start);
            assert_eq!(said.announced, (config.announce_ttl_ms > 0).then_some((6, 6)));
            let (mut budget, mut actions) = (4, Transfers::new());
            state.prefetches(config, D, &mut budget, start, &mut actions);
            assert!(actions.is_empty());
            state.store(D, &blocks(1, 0..6), POOL, start + secs(1));
            state.prefetches(config, D, &mut budget, start + secs(1), &mut actions);
            // What is on its way is not sent for again, and a prefill worker is no source.
            state.prefetches(config, D, &mut budget, start + secs(1), &mut actions);
            state.prefetches(config, P, &mut budget, start + secs(1), &mut actions);
            (state, actions)
        };
        let copied = harness(1, |_| {});
        let (mut state, actions) = sent(&copied, false);
        assert_eq!(actions, vec![(Kind::Prefetch, P, blocks(1, 0..6))]);
        assert_eq!(state.heard.sent_blocks, 6);
        // No request waits or is booked: the announcement alone sent for the prefix.
        assert!(state.needed().is_empty() && state.waiting.is_empty());
        // Once the prefill pool has it, nothing more is sent.
        state.store(P, &blocks(1, 0..6), POOL, start + secs(2));
        let (mut budget, mut actions) = (4, Transfers::new());
        state.prefetches(&copied, D, &mut budget, start + secs(2), &mut actions);
        assert!(actions.is_empty());
        // It is copied also where a waiting prefix is moved: the turn that announced it may
        // still have to read it, and the next turn may run on the decode worker.
        let moved = harness(1, |config| config.prefetch_moves = true);
        assert_eq!(
            sent(&moved, false).1,
            vec![(Kind::Prefetch, P, blocks(1, 0..6))]
        );
        // As for a waiting prefix, a copy on the prefill worker's GPU counts as there, and
        // with `prefetch_over_gpu` only one in its pool does.
        assert_eq!(sent(&copied, true).1, Transfers::new());
        let over = harness(1, |config| config.prefetch_over_gpu = true);
        assert_eq!(
            sent(&over, true).1,
            vec![(Kind::Prefetch, P, blocks(1, 0..6))]
        );
        // Without the parameter the word is not listened to and nothing is sent.
        let off = harness(1, |config| config.announce_ttl_ms = 0);
        let (state, actions) = sent(&off, false);
        assert!(actions.is_empty() && state.announced.is_empty());
    }

    #[test]
    fn waiting_prefixes_are_sent_for_before_announced_ones_and_older_announcements_first() {
        let config = harness(1, |_| {});
        let start = Instant::now();
        // The decode pool holds three blocks of each of three sessions, and the prefill pool
        // has six free slots. `first` and `second` are announced in this order, then
        // session 3's request starts waiting.
        let sent = |first: u64, second: u64| {
            let mut state = known(&config, 3, 6);
            for session in 1..=3 {
                state.store(D, &blocks(session, 0..3), POOL, start);
            }
            state.store(P, &[901, 902, 903, 904], POOL, start);
            for (session, at) in [(first, secs(1)), (second, secs(2))] {
                let name = format!("s{session}");
                let words = (name.as_str(), CONTINUES);
                say(&mut state, &config, Booked::Handoff, words, prompt(session, 3), start + at);
            }
            let third = prompt(3, 6);
            state.credit(&config, &query("c", 5, &third, 0), start + secs(3));
            assert_eq!(state.waiting.len(), 1);
            let (mut budget, mut actions) = (4, Transfers::new());
            state.prefetches(&config, D, &mut budget, start + secs(3), &mut actions);
            assert_eq!(actions.len(), 1);
            // Three of the six blocks are an announced prompt's, three a request's.
            assert_eq!(state.heard.sent_blocks, 3);
            let (kind, target, hashes) = actions.remove(0);
            assert_eq!((kind, target), (Kind::Prefetch, P));
            hashes
        };
        let of = |sessions: [u64; 2]| -> Vec<u64> {
            let prefixes = sessions.into_iter().map(|session| blocks(session, 0..3));
            prefixes.flatten().collect()
        };
        // The request that is here first, although it came last. Then the announcement
        // that was made first: it is the next to be asked for. The other finds no room.
        assert_eq!(sent(1, 2), of([3, 1]));
        assert_eq!(sent(2, 1), of([3, 2]));
    }

    #[test]
    fn the_next_decode_booking_that_continues_the_prompt_replaces_its_announcement() {
        let config = harness(1, |_| {});
        let start = Instant::now();
        let mut state = known(&config, 1, 8);
        let aside = forked(&mut state, 2, 4);
        let first = ("s1", CONTINUES);
        say(&mut state, &config, Booked::Handoff, first, prompt(1, 4), start);
        assert_eq!(state.announced.len(), 1);
        // A one-off call of the session between two turns shares the first two blocks and
        // goes its own way. It is not the announced turn, at neither of its bookings.
        let quiet = ("s1", None);
        say(&mut state, &config, Booked::Prefill, quiet, aside.clone(), start + secs(1));
        say(&mut state, &config, Booked::Handoff, quiet, aside, start + secs(2));
        assert_eq!((state.announced.len(), state.heard.replaced), (1, 0));
        assert_eq!(state.announced[0].at, start);
        // Nor is a request of another session with the same prompt.
        let other = ("s2", None);
        say(&mut state, &config, Booked::Handoff, other, prompt(1, 6), start + secs(2));
        assert_eq!((state.announced.len(), state.heard.replaced), (1, 0));
        // The announced turn comes. Its prefill booking restarts the time of the
        // announcement and leaves it in place.
        say(&mut state, &config, Booked::Prefill, first, prompt(1, 6), start + secs(3));
        assert_eq!(state.announced.len(), 1);
        assert_eq!(state.announced[0].at, start + secs(3));
        assert_eq!(state.announced[0].chain, blocks(1, 0..4));
        // Its decode booking releases it and announces the longer prompt.
        let said = say(&mut state, &config, Booked::Handoff, first, prompt(1, 6), start + secs(4));
        assert_eq!(said.announced, Some((6, 6)));
        assert_eq!(state.announced.len(), 1);
        assert_eq!(state.announced[0].chain, blocks(1, 0..6));
        assert_eq!((state.heard.announced, state.heard.replaced), (2, 1));
        // An earlier turn of the session whose decode booking comes late: two requests of
        // a session can be on their way at once. The longer prompt stays announced, the
        // shorter one is not announced beside it, and its prefill booking restarts nothing.
        say(&mut state, &config, Booked::Prefill, first, prompt(1, 4), start + secs(5));
        let said = say(&mut state, &config, Booked::Handoff, first, prompt(1, 4), start + secs(5));
        assert_eq!(
            said,
            Said {
                covered: Some((4, 4)),
                ..Said::default()
            }
        );
        assert_eq!(state.announced.len(), 1);
        assert_eq!(state.announced[0].chain, blocks(1, 0..6));
        assert_eq!(state.announced[0].at, start + secs(4));
        assert_eq!((state.heard.announced, state.heard.replaced), (2, 1));
        // The same prompt again, a retry, is the announced turn: it takes the place of
        // its announcement.
        let said = say(&mut state, &config, Booked::Handoff, first, prompt(1, 6), start + secs(5));
        assert_eq!(said.announced, Some((6, 6)));
        assert_eq!((state.announced.len(), state.heard.replaced), (1, 2));
        // A turn that says nothing releases the announcement and makes none, also when it
        // is prefilled on its decode worker.
        let said = say(&mut state, &config, Booked::Decode, quiet, prompt(1, 8), start + secs(6));
        assert_eq!(said, Said::default());
        assert!(state.announced.is_empty());
        assert_eq!((state.heard.announced, state.heard.replaced), (3, 3));
        assert!(kept(&state, start + secs(6)).is_empty());
    }

    #[test]
    fn an_announcement_that_never_comes_true_is_dropped_after_announce_ttl_ms() {
        let config = harness(1, |_| {});
        assert_eq!(config.announce_ttl_ms, 300_000);
        let start = Instant::now();
        let mut state = known(&config, 2, 6);
        let words = ("s1", CONTINUES);
        say(&mut state, &config, Booked::Handoff, words, prompt(1, 4), start);
        let other = ("s2", CONTINUES);
        say(&mut state, &config, Booked::Handoff, other, prompt(2, 4), start);
        state.expire(&config, start + secs(299));
        assert_eq!(state.announced.len(), 2);
        // A prefill booking of the request that continues session 1's prompt restarts its
        // time: the request is in the engine now, and its decode booking is still to come.
        say(&mut state, &config, Booked::Prefill, words, prompt(1, 6), start + secs(299));
        // Nothing came for session 2: after five minutes its blocks are ordinary again.
        state.expire(&config, start + secs(300));
        assert_eq!(state.announced.len(), 1);
        assert_eq!(kept(&state, start + secs(300)), blocks(1, 0..4));
        assert_eq!(state.heard.expired, 1);
        state.expire(&config, start + secs(598));
        assert_eq!(state.announced.len(), 1);
        state.expire(&config, start + secs(599));
        assert!(state.announced.is_empty());
        assert_eq!(state.heard.expired, 2);
        assert!(kept(&state, start + secs(599)).is_empty());
        // An expired prompt is dropped from the prefill pool like any block nobody needs.
        let mut config = config;
        config.pool_headroom_blocks = 8;
        let mut state = known(&config, 1, 6);
        state.store(P, &blocks(1, 0..4), POOL, start);
        say(&mut state, &config, Booked::Handoff, words, prompt(1, 4), start);
        state.expire(&config, start + secs(300));
        let (mut budget, mut actions) = (4, Transfers::new());
        state.make_room(&config, P, &mut budget, start + secs(300), &mut actions);
        assert_eq!(actions, vec![(Kind::Invalidate, P, vec![100, 101])]);
        assert_eq!(state.heard.displaced_blocks, 0);
    }

    #[test]
    fn an_announced_chain_grows_when_events_teach_the_rest_of_the_prompt() {
        let config = harness(1, |_| {});
        let start = Instant::now();
        let (tokens, spoken) = spoken();
        // A turn of four blocks is prefilled on its decode worker with no prefill hop: at
        // its only booking the last two blocks have not been computed, so no worker has
        // stored them and their engine hashes are unknown.
        let mut state = State::new(2);
        state.apply(&config, D, on_gpu(&[11, 12], None, &tokens[..8]), start);
        let words = ("s1", CONTINUES);
        let said = say(&mut state, &config, Booked::Decode, words, spoken.clone(), start);
        assert_eq!(said.announced, Some((4, 2)));
        assert_eq!(kept(&state, start), vec![11, 12]);
        // The decode worker computes them and stores them. The announced prompt reaches as
        // far as is known whenever the plugin looks.
        state.apply(&config, D, on_gpu(&[13], Some(12), &tokens[8..12]), start + secs(1));
        state.expire(&config, start + secs(1));
        assert_eq!(kept(&state, start + secs(1)), vec![11, 12, 13]);
        state.apply(&config, D, on_gpu(&[14], Some(13), &tokens[12..]), start + secs(2));
        state.expire(&config, start + secs(2));
        assert_eq!(state.announced[0].chain, vec![11, 12, 13, 14]);
        // Its deposit in the decode pool is then sent for in full.
        let pool = stored_event(&[11, 12, 13, 14], None, tokens.clone(), Some("CPU"), Some("kvcr"));
        state.apply(&config, D, pool, start + secs(3));
        state.apply(&config, D, removed_event(&[11, 12, 13, 14], None, None), start + secs(3));
        let (mut budget, mut actions) = (4, Transfers::new());
        state.prefetches(&config, D, &mut budget, start + secs(3), &mut actions);
        assert_eq!(actions, vec![(Kind::Prefetch, P, vec![11, 12, 13, 14])]);

        // A prompt of which nothing is known when it is announced grows from its first
        // block. `max_prefix_blocks` bounds what is kept of it.
        let mut config = config;
        config.max_prefix_blocks = 3;
        let mut state = State::new(2);
        let said = say(&mut state, &config, Booked::Decode, words, spoken, start);
        assert_eq!(said.announced, Some((3, 0)));
        assert!(kept(&state, start).is_empty());
        state.apply(&config, D, on_gpu(&[11, 12, 13, 14], None, &tokens), start);
        state.expire(&config, start + secs(1));
        assert_eq!(state.announced[0].chain, vec![11, 12, 13]);
    }

    #[test]
    fn a_waiting_request_displaces_announced_blocks_newest_first_and_tail_first() {
        let start = Instant::now();
        // The prefill pool of ten is full: sessions 1 and 2, announced in this order with
        // four blocks each, and two blocks nobody needs. The decode pool holds session 3's
        // blocks.
        let full = |config: &Config| {
            let mut state = known(config, 3, 8);
            state.store(P, &blocks(1, 0..4), POOL, start);
            state.store(P, &blocks(2, 0..4), POOL, start);
            state.store(P, &[901, 902], POOL, start + secs(1));
            state.store(D, &blocks(3, 0..5), POOL, start);
            for (session, at) in [(1, secs(2)), (2, secs(3))] {
                let name = format!("s{session}");
                let words = (name.as_str(), CONTINUES);
                say(&mut state, config, Booked::Handoff, words, prompt(session, 4), start + at);
            }
            state
        };
        let config = harness(1, |_| {});
        let mut state = full(&config);
        // Nothing waits: nothing is dropped, however full the pool.
        let (mut budget, mut actions) = (4, Transfers::new());
        state.make_room(&config, P, &mut budget, start + secs(4), &mut actions);
        assert!(actions.is_empty());
        // Session 3's request starts waiting for its five blocks. The two blocks nobody
        // needs go first. For the other three the announcement made last gives way, from
        // its tail: a prefix is of use only from its first block.
        let third = prompt(3, 8);
        state.credit(&config, &query("c", 5, &third, 0), start + secs(4));
        assert_eq!(state.waiting.len(), 1);
        state.make_room(&config, P, &mut budget, start + secs(4), &mut actions);
        assert_eq!(
            actions,
            vec![(Kind::Invalidate, P, vec![901, 902, 203, 202, 201])]
        );
        assert_eq!(state.heard.displaced_blocks, 3);
        // Their removal makes the room, and the waiting prefix is sent into it.
        state.remove(P, &[901, 902, 203, 202, 201], POOL);
        actions.clear();
        state.make_room(&config, P, &mut budget, start + secs(5), &mut actions);
        state.prefetches(&config, D, &mut budget, start + secs(5), &mut actions);
        assert_eq!(actions, vec![(Kind::Prefetch, P, blocks(3, 0..5))]);

        // The headroom is kept free of announced blocks the same way: a prefill worker
        // that keeps what it computes is about to store there.
        let config = harness(1, |config| config.pool_headroom_blocks = 3);
        let mut state = full(&config);
        let (mut budget, mut actions) = (4, Transfers::new());
        state.make_room(&config, P, &mut budget, start + secs(4), &mut actions);
        assert_eq!(actions, vec![(Kind::Invalidate, P, vec![901, 902, 203])]);
        assert_eq!(state.heard.displaced_blocks, 1);
    }

    #[test]
    fn announced_prefixes_never_displace_each_other_or_a_needed_block() {
        let start = Instant::now();
        // The prefill pool of ten is full: session 1, announced, four blocks; a request of
        // session 4 running there, four blocks; and two blocks nobody needs. Session 2 is
        // announced next, with four blocks in the decode pool.
        let full = |config: &Config| {
            let mut state = known(config, 4, 6);
            state.store(P, &blocks(1, 0..4), POOL, start);
            state.store(P, &blocks(4, 0..4), POOL, start);
            state.hop_started("running", &blocks(4, 0..4));
            state.store(P, &[901, 902], POOL, start + secs(1));
            state.store(D, &blocks(2, 0..4), POOL, start);
            for (session, at) in [(1, secs(2)), (2, secs(3))] {
                let name = format!("s{session}");
                let words = (name.as_str(), CONTINUES);
                say(&mut state, config, Booked::Handoff, words, prompt(session, 4), start + at);
            }
            state
        };
        let config = harness(1, |_| {});
        let mut state = full(&config);
        // Room is made for session 2 only from the blocks nobody needs or announced.
        let (mut budget, mut actions) = (4, Transfers::new());
        state.make_room(&config, P, &mut budget, start + secs(4), &mut actions);
        assert_eq!(actions, vec![(Kind::Invalidate, P, vec![901, 902])]);
        assert_eq!(state.heard.displaced_blocks, 0);
        state.remove(P, &[901, 902], POOL);
        // Its first two blocks go into those slots. For the others nothing more is dropped.
        actions.clear();
        state.make_room(&config, P, &mut budget, start + secs(5), &mut actions);
        state.prefetches(&config, D, &mut budget, start + secs(5), &mut actions);
        assert_eq!(actions, vec![(Kind::Prefetch, P, vec![200, 201])]);
        state.store(P, &[200, 201], POOL, start + secs(6));
        actions.clear();
        state.make_room(&config, P, &mut budget, start + secs(6), &mut actions);
        state.prefetches(&config, D, &mut budget, start + secs(6), &mut actions);
        assert!(actions.is_empty());
        assert_eq!(state.workers[P].pool, 10);

        // An announced prompt is not sent into the headroom either: it would be dropped
        // from there again. With three slots to keep free, room is made for the headroom
        // and for session 2 from the two blocks nobody needs, then the headroom takes one
        // announced block, and nothing of session 2 is sent while no slot beyond it is free.
        let config = harness(1, |config| config.pool_headroom_blocks = 3);
        let mut state = full(&config);
        let (mut budget, mut actions) = (4, Transfers::new());
        state.make_room(&config, P, &mut budget, start + secs(4), &mut actions);
        assert_eq!(actions, vec![(Kind::Invalidate, P, vec![901, 902, 103])]);
        state.remove(P, &[901, 902, 103], POOL);
        actions.clear();
        state.make_room(&config, P, &mut budget, start + secs(5), &mut actions);
        state.prefetches(&config, D, &mut budget, start + secs(5), &mut actions);
        assert!(actions.is_empty());
        assert_eq!(state.room(&config, P), 3);
    }

    /// One prefill and one decode worker with pools, sending directly. Session 1's turn of
    /// four blocks was handed off with the word that the session continues. The prefill pool
    /// holds its first two blocks and the decode pool all four.
    fn announced_in_both_pools(config: Config) -> Shared {
        let start = Instant::now();
        let mut state = known(&config, 2, 6);
        state.store(P, &blocks(1, 0..2), POOL, start);
        state.store(D, &blocks(1, 0..4), POOL, start);
        let words = ("s1", CONTINUES);
        say(&mut state, &config, Booked::Handoff, words, prompt(1, 4), start);
        Shared {
            config,
            state: Mutex::new(state),
        }
    }

    #[test]
    fn a_final_request_ends_its_session_and_its_blocks_are_dropped_from_both_pools() {
        // No grace here: a block may be dropped the moment its session has ended.
        let config = harness(1, |config| {
            config.direct = true;
            config.drop_grace_ms = 0;
        });
        let shared = announced_in_both_pools(config);
        let config = &shared.config;
        let last = Some(("s1", FINAL));
        // The session's last request, six blocks, is booked on the prefill worker. The
        // session has not ended: the request may fail in its hop and be sent again. What
        // was announced stays kept, and the rest of it is still sent for.
        shared.booked(Some("tcp://p:1"), 1, "last", prompt(1, 6), last);
        {
            let state = shared.state.lock();
            assert_eq!(kept(&state, Instant::now()), blocks(1, 0..4));
            assert_eq!(state.needed().len(), 6);
            assert_eq!(state.heard.ended_sessions, 0);
        }
        let sent = shared.round(5, &mut |_, _| true);
        assert_eq!(sent, vec![(D, vec![(Kind::Prefetch, P, vec![102, 103])])]);
        shared.state.lock().store(P, &[102, 103], POOL, Instant::now());
        // Its decode booking ends the hop, and with it the session.
        shared.booked(Some("tcp://d0:1"), 2, "last", prompt(1, 6), last);
        assert_eq!(shared.state.lock().heard.ended_sessions, 1);
        // The prefill pool is told to drop what it holds of the prompt, the tail first. A
        // block is named in one action at a time, so the decode pool's copies of those
        // blocks wait for that to be confirmed.
        let sent = shared.round(5, &mut |_, _| true);
        assert_eq!(
            sent,
            vec![(P, vec![(Kind::Invalidate, P, vec![103, 102, 101, 100])])]
        );
        // What is being dropped is not named again, and that pool no longer offers it.
        assert!(shared.round(5, &mut |_, _| true).is_empty());
        {
            let mut state = shared.state.lock();
            assert!(!state.copyable(P, &100) && state.copyable(D, &100));
            // The pool's removal events confirm it: the two copied blocks and these four.
            let gone = removed_event(&[103, 102, 101, 100], Some("CPU"), Some("kvcr"));
            state.apply(config, P, gone, Instant::now());
            assert_eq!(state.counters.confirmed_blocks, 6);
            assert!(state.transfers.is_empty());
        }
        let sent = shared.round(5, &mut |_, _| true);
        assert_eq!(
            sent,
            vec![(D, vec![(Kind::Invalidate, D, vec![103, 102, 101, 100])])]
        );
        {
            let mut state = shared.state.lock();
            let gone = removed_event(&[103, 102, 101, 100], Some("CPU"), Some("kvcr"));
            state.apply(config, D, gone, Instant::now());
            assert_eq!(state.counters.confirmed_blocks, 10);
            assert_eq!((state.workers[P].pool, state.workers[D].pool), (0, 0));
            assert_eq!(state.heard.ended_blocks, 8);
            // The decode worker deposits the last turn in its pool a moment later.
            state.store(D, &blocks(1, 0..6), POOL, Instant::now());
        }
        // That is dropped too, while the ended prompt is remembered.
        let sent = shared.round(5, &mut |_, _| true);
        assert_eq!(
            sent,
            vec![(D, vec![(Kind::Invalidate, D, vec![105, 104, 103, 102, 101, 100])])]
        );
        assert_eq!(shared.state.lock().heard.ended_blocks, 14);
    }

    #[test]
    fn a_final_requests_own_prefix_stays_until_its_decode_booking() {
        let start = Instant::now();
        let config = harness(1, |_| {});
        // Session 1's four blocks are in both pools, announced. Its final request is
        // prefilled on its decode worker with no prefill hop, and reads them after its
        // only booking.
        let mut state = known(&config, 2, 6);
        state.store(P, &blocks(1, 0..4), POOL, start);
        state.store(D, &blocks(1, 0..4), POOL, start);
        let words = ("s1", CONTINUES);
        say(&mut state, &config, Booked::Handoff, words, prompt(1, 4), start);
        let said = say(&mut state, &config, Booked::Decode, ("s1", FINAL), prompt(1, 6), start);
        assert_eq!(
            said,
            Said {
                ended: Some((1, 6)),
                ..Said::default()
            }
        );
        // The announcement is released, and the request's own prompt is kept for the
        // moment it takes the request to read it: neither pool drops it, for an ended
        // session or for room.
        assert_eq!((state.heard.replaced, state.heard.ended_sessions), (1, 1));
        assert_eq!(kept(&state, start + secs(4)), blocks(1, 0..6));
        for worker in [P, D] {
            assert!(state.plan_transfers(&config, worker, start + secs(4)).is_empty());
        }
        // Then it is dropped from both.
        let late = start + Duration::from_millis(config.drop_grace_ms);
        assert!(kept(&state, late).is_empty());
        assert_eq!(
            state.plan_transfers(&config, P, late),
            vec![(Kind::Invalidate, P, vec![103, 102, 101, 100])]
        );
        state.remove(P, &blocks(1, 0..4), POOL);
        assert_eq!(
            state.plan_transfers(&config, D, late),
            vec![(Kind::Invalidate, D, vec![103, 102, 101, 100])]
        );

        // A final request that is waiting for its prefill hop, or in it, keeps its prefix
        // through the hop: its session ends at its decode booking.
        let mut state = known(&config, 2, 6);
        state.store(D, &blocks(1, 0..4), POOL, start);
        say(&mut state, &config, Booked::Handoff, words, prompt(1, 4), start);
        let chain = state.chain(&config, prompt(1, 6));
        state.hop_booked("last", &chain, Some(P), None, start + secs(1));
        let said = say(&mut state, &config, Booked::Prefill, ("s1", FINAL), prompt(1, 6), start + secs(1));
        assert_eq!(said, Said::default());
        let (mut budget, mut actions) = (4, Transfers::new());
        state.drops(&config, D, &mut budget, start + secs(60), &mut actions);
        assert!(actions.is_empty());
        assert!(state.hop_finished("last"));
        let said = say(&mut state, &config, Booked::Handoff, ("s1", FINAL), prompt(1, 6), start + secs(61));
        assert_eq!(said.ended, Some((1, 6)));
        state.drops(&config, D, &mut budget, start + secs(61), &mut actions);
        assert_eq!(actions, vec![(Kind::Invalidate, D, vec![103, 102, 101, 100])]);
    }

    #[test]
    fn a_block_another_live_session_shares_is_not_dropped_when_a_session_ends() {
        let config = harness(1, |_| {});
        let start = Instant::now();
        let mut state = known(&config, 2, 6);
        // Sessions 1 and 2 share their first two blocks, a common system prompt, and each
        // goes on with two of its own. The decode pool holds both prompts, and both are
        // announced.
        let second = forked(&mut state, 2, 4);
        state.store(D, &blocks(1, 0..4), POOL, start);
        state.store(D, &[502, 503], POOL, start);
        say(&mut state, &config, Booked::Handoff, ("s1", CONTINUES), prompt(1, 4), start);
        say(&mut state, &config, Booked::Handoff, ("s2", CONTINUES), second.clone(), start);
        assert_eq!(kept(&state, start), vec![100, 101, 102, 103, 502, 503]);
        // Session 2 ends. The engine's hash of a block covers every token before it, so
        // the shared blocks are the same blocks in both prompts: they stay for session 1,
        // and only session 2's own are dropped.
        let mut longer = second.clone();
        longer.push(5004);
        state.children.insert((Some(503), 5004), 504);
        state.store(D, &[504], POOL, start);
        let said = say(&mut state, &config, Booked::Handoff, ("s2", FINAL), longer, start + secs(1));
        assert_eq!(said.ended, Some((1, 5)));
        let (mut budget, mut actions) = (4, Transfers::new());
        state.drops(&config, D, &mut budget, start + secs(1), &mut actions);
        assert_eq!(actions, vec![(Kind::Invalidate, D, vec![504, 503, 502])]);
        assert_eq!(kept(&state, start + secs(1)), blocks(1, 0..4));

        // A block that a waiting or booked request needs stays as well, whoever it is.
        let mut state = known(&config, 2, 6);
        let second = forked(&mut state, 2, 4);
        state.store(D, &blocks(1, 0..4), POOL, start);
        state.store(D, &[502, 503], POOL, start);
        state.wait("w", vec![100, 101, 502], start);
        say(&mut state, &config, Booked::Handoff, ("s2", FINAL), second, start + secs(1));
        let (mut budget, mut actions) = (4, Transfers::new());
        state.drops(&config, D, &mut budget, start + secs(1), &mut actions);
        assert_eq!(actions, vec![(Kind::Invalidate, D, vec![503])]);
        // Blocks that are not in the ended prompt are not looked at.
        assert!(state.in_pool(D, &102) && state.in_pool(D, &103));

        // What this does not cover: a session the plugin holds nothing for and has seen no
        // booking of. Session 1 said nothing and none of its requests was booked since the
        // plugin started, so the blocks it shares with session 2 go with session 2, and
        // its next request computes them. One booking of session 1 is enough to keep them:
        // `a_block_that_two_sessions_have_booked_is_not_dropped_when_one_ends`.
        let mut state = known(&config, 2, 6);
        let second = forked(&mut state, 2, 4);
        state.store(D, &blocks(1, 0..4), POOL, start);
        state.store(D, &[502, 503], POOL, start);
        say(&mut state, &config, Booked::Handoff, ("s2", FINAL), second, start + secs(1));
        let (mut budget, mut actions) = (4, Transfers::new());
        state.drops(&config, D, &mut budget, start + secs(1), &mut actions);
        assert_eq!(actions, vec![(Kind::Invalidate, D, vec![503, 502, 101, 100])]);
    }

    #[test]
    fn a_session_that_sends_again_after_its_end_is_alive_again() {
        let config = harness(1, |_| {});
        let start = Instant::now();
        let mut state = known(&config, 1, 8);
        state.store(D, &blocks(1, 0..4), POOL, start);
        let said = say(&mut state, &config, Booked::Handoff, ("s1", FINAL), prompt(1, 4), start);
        assert_eq!(said.ended, Some((1, 4)));
        // The harness was wrong: the session's next request is booked before anything was
        // dropped. Nothing of the session is dropped from then on.
        let said = say(&mut state, &config, Booked::Prefill, ("s1", None), prompt(1, 6), start + secs(1));
        assert_eq!(said, Said::default());
        assert!(state.announced.is_empty());
        assert_eq!(state.heard.revived, 1);
        let (mut budget, mut actions) = (4, Transfers::new());
        state.drops(&config, D, &mut budget, start + secs(1), &mut actions);
        assert!(actions.is_empty());
        // Its decode booking announces it like any other turn.
        let said = say(&mut state, &config, Booked::Handoff, ("s1", CONTINUES), prompt(1, 6), start + secs(2));
        assert_eq!(said.announced, Some((6, 6)));
        assert_eq!(kept(&state, start + secs(2)), blocks(1, 0..6));

        // If its blocks were dropped meanwhile, the request computes them: the plugin
        // names them in nothing, so the cost is a prefill and never a wrong answer.
        let mut state = known(&config, 1, 8);
        state.store(D, &blocks(1, 0..4), POOL, start);
        say(&mut state, &config, Booked::Handoff, ("s1", FINAL), prompt(1, 4), start);
        let (mut budget, mut actions) = (4, Transfers::new());
        state.drops(&config, D, &mut budget, start + secs(1), &mut actions);
        assert_eq!(actions, vec![(Kind::Invalidate, D, vec![103, 102, 101, 100])]);
        state.remove(D, &blocks(1, 0..4), POOL);
        say(&mut state, &config, Booked::Prefill, ("s1", None), prompt(1, 6), start + secs(2));
        assert_eq!(fetch(&mut state, &config, P, prompt(1, 6)), None);
        assert_eq!(state.heard.revived, 1);

        // An earlier turn of the ended session whose decode booking comes after the end is
        // no sign of life: the ended prompt starts with its prompt and goes on. It announces
        // nothing, and the session's blocks are dropped as before.
        let mut state = known(&config, 1, 8);
        state.store(D, &blocks(1, 0..6), POOL, start);
        say(&mut state, &config, Booked::Handoff, ("s1", FINAL), prompt(1, 6), start);
        let said = say(&mut state, &config, Booked::Handoff, ("s1", CONTINUES), prompt(1, 4), start + secs(1));
        assert_eq!(said.covered, Some((4, 4)));
        assert_eq!((said.announced, state.heard.revived, state.announced.len()), (None, 0, 1));
        let (mut budget, mut actions) = (4, Transfers::new());
        state.drops(&config, D, &mut budget, start + secs(1), &mut actions);
        assert_eq!(
            actions,
            vec![(Kind::Invalidate, D, vec![105, 104, 103, 102, 101, 100])]
        );
    }

    #[test]
    fn ended_entries_are_forgotten_after_the_linger() {
        let config = harness(1, |_| {});
        let start = Instant::now();
        let mut state = known(&config, 1, 6);
        say(&mut state, &config, Booked::Handoff, ("s1", FINAL), prompt(1, 4), start);
        state.expire(&config, start + ENDED_LINGER - secs(1));
        assert_eq!(state.announced.len(), 1);
        // A block of it that reaches a pool within that time is dropped.
        state.store(D, &[100], POOL, start + secs(100));
        let (mut budget, mut actions) = (4, Transfers::new());
        state.drops(&config, D, &mut budget, start + secs(100), &mut actions);
        assert_eq!(actions, vec![(Kind::Invalidate, D, vec![100])]);
        // After it the prompt is forgotten, and a block of it is an ordinary block.
        state.expire(&config, start + ENDED_LINGER);
        assert!(state.announced.is_empty());
        state.store(D, &[101], POOL, start + secs(130));
        actions.clear();
        state.drops(&config, D, &mut budget, start + secs(130), &mut actions);
        assert!(actions.is_empty());
        // That time is not `announce_ttl_ms`: an ended prompt is forgotten after it also
        // when announcements are kept longer or not at all.
        let alone = harness(1, |config| config.announce_ttl_ms = 0);
        let mut state = known(&alone, 1, 6);
        say(&mut state, &alone, Booked::Handoff, ("s1", FINAL), prompt(1, 4), start);
        state.expire(&alone, start + secs(1));
        assert_eq!(state.announced.len(), 1);
        state.expire(&alone, start + ENDED_LINGER);
        assert!(state.announced.is_empty());
        assert_eq!(state.heard.expired, 0);
    }

    #[test]
    fn the_harness_parameters_are_off_unless_asked_for_and_are_checked() {
        let config: Config = serde_json::from_value(parameters(1, 10)).unwrap();
        assert_eq!(config.announce_ttl_ms, 0);
        assert!(!config.session_end && !config.announce_one_copy);
        assert_eq!(config.drop_grace_ms, 5_000);
        // The grace is a whole number of milliseconds, and 0 is none.
        assert!(check(|v| v["drop_grace_ms"] = 0.into()).is_ok());
        assert!(check(|v| v["drop_grace_ms"] = true.into()).is_err());
        // The drops take at most half of a round's actions, so a round needs two.
        for name in ["session_end", "announce_one_copy"] {
            assert_eq!(
                check(|v| {
                    v[name] = true.into();
                    v["announce_ttl_ms"] = 300_000.into();
                    v["prefetch"] = true.into();
                    v["local_prefill_tokens"] = 2048.into();
                    v["max_actions_per_booking"] = 1.into();
                }),
                Err(
                    "session_end and announce_one_copy need max_actions_per_booking of at least 2"
                        .to_string()
                )
            );
        }
        let prefetch = |v: &mut serde_json::Value| {
            v["prefetch"] = true.into();
            v["local_prefill_tokens"] = 2048.into();
        };
        // An announced prompt is read by `prefetch` or by the headroom.
        assert_eq!(
            check(|v| v["announce_ttl_ms"] = 300_000.into()),
            Err("announce_ttl_ms needs prefetch or pool_headroom_blocks".to_string())
        );
        assert!(
            check(|v| {
                v["announce_ttl_ms"] = 300_000.into();
                v["pool_headroom_blocks"] = 128.into();
            })
            .is_ok()
        );
        assert!(
            check(|v| {
                v["announce_ttl_ms"] = 300_000.into();
                prefetch(v);
            })
            .is_ok()
        );
        // 0 is off, and only a whole number of milliseconds is taken.
        assert!(check(|v| v["announce_ttl_ms"] = 0.into()).is_ok());
        assert!(check(|v| v["announce_ttl_ms"] = true.into()).is_err());
        assert!(check(|v| v["announce_ttl_ms"] = (-1).into()).is_err());
        assert!(check(|v| v["announce_ttl_ms"] = 1.5.into()).is_err());
        // An ended session's blocks are dropped from pools.
        assert!(check(|v| v["session_end"] = true.into()).is_ok());
        assert!(check(|v| v["session_end"] = 1.into()).is_err());
        let no_pool = |edit: &dyn Fn(&mut serde_json::Value)| {
            let mut value = parameters(1, 0);
            edit(&mut value);
            let config: Config = serde_json::from_value(value).unwrap();
            config.validate()
        };
        assert!(no_pool(&|_| {}).is_ok());
        assert_eq!(
            no_pool(&|v| v["session_end"] = true.into()),
            Err("session_end needs a pool (pool_blocks) on a worker".to_string())
        );
        // One copy is one of an announced prompt, in a prefill pool, dropped from a decode
        // pool.
        assert_eq!(
            check(|v| v["announce_one_copy"] = true.into()),
            Err("announce_one_copy needs announce_ttl_ms".to_string())
        );
        assert!(
            check(|v| {
                v["announce_one_copy"] = true.into();
                v["announce_ttl_ms"] = 300_000.into();
                prefetch(v);
            })
            .is_ok()
        );
        assert_eq!(
            check(|v| {
                v["announce_one_copy"] = true.into();
                v["announce_ttl_ms"] = 300_000.into();
                v["pool_headroom_blocks"] = 128.into();
                v["workers"][1]["pool_blocks"] = 0.into();
            }),
            Err(
                "announce_one_copy needs a pool on the prefill worker and on a decode worker"
                    .to_string()
            )
        );
        assert!(check(|v| v["announce_one_copy"] = 1.into()).is_err());
        assert!(check(|v| v["announce_ttl"] = 300_000.into()).is_err());
        // Parameter strings as a launcher passes them, on top of its own: move on request
        // with the two parameters, with the third, each alone, and the reserve layout.
        let land = concat!(
            r#"{"insure":true,"prefetch":true,"prefetch_moves":true,"pool_headroom_blocks":128,"#,
            r#""waiting_ttl_ms":600000,"max_actions_per_booking":8,"max_inflight_blocks":1024,"#,
            r#""direct":true,"prefetch_over_gpu":true,"prefetch_booked":true,"#,
            r#""prefetch_queue_order":true,"release_promoted":true"#,
        );
        let reserve = concat!(
            r#"{"insure":true,"spill":true,"spill_whole_prompts":true,"high_watermark":0.9,"#,
            r#""low_watermark":0.8,"min_idle_ms":2000,"max_actions_per_booking":8,"#,
            r#""max_inflight_blocks":1024,"direct":true,"session_end":true}"#,
        );
        let arms = [
            (format!(r#"{land},"announce_ttl_ms":300000,"session_end":true}}"#), (300_000, true, false)),
            (
                format!(r#"{land},"announce_ttl_ms":300000,"session_end":true,"announce_one_copy":true}}"#),
                (300_000, true, true),
            ),
            (format!(r#"{land},"announce_ttl_ms":300000}}"#), (300_000, false, false)),
            (format!(r#"{land},"session_end":true}}"#), (0, true, false)),
            (reserve.to_string(), (0, true, false)),
        ];
        for (arm, expected) in arms {
            let mut value = parameters(1, 2831);
            value["workers"][0]["pool_blocks"] = 2696.into();
            value["local_prefill_tokens"] = 4332.into();
            let arm: serde_json::Value = serde_json::from_str(&arm).unwrap();
            for (key, setting) in arm.as_object().unwrap() {
                value[key.as_str()] = setting.clone();
            }
            let config: Config = serde_json::from_value(value).unwrap();
            config.validate().unwrap();
            assert_eq!(
                (config.announce_ttl_ms, config.session_end, config.announce_one_copy),
                expected
            );
        }
    }

    #[test]
    fn with_direct_a_round_sends_a_decode_worker_its_invalidations() {
        // Session 1's four blocks are in the decode pool only. The session ends with a
        // turn that is handed off, or with `hop` false with one prefilled on its decode
        // worker.
        let ended = |hop: bool| {
            // After a hop, with no grace: the blocks may go in the round that follows.
            let config = harness(1, |config| {
                config.direct = true;
                config.drop_grace_ms = if hop { 0 } else { 5_000 };
            });
            let mut state = known(&config, 1, 6);
            state.store(D, &blocks(1, 0..4), POOL, Instant::now());
            let shared = Shared {
                config,
                state: Mutex::new(state),
            };
            let last = Some(("s1", FINAL));
            if hop {
                shared.booked(Some("tcp://p:1"), 1, "last", prompt(1, 4), last);
            }
            shared.booked(Some("tcp://d0:1"), 2, "last", prompt(1, 4), last);
            shared
        };
        let shared = ended(true);
        let mut envelopes = Vec::new();
        let sent = shared.round(7, &mut |worker, envelope| {
            envelopes.push((worker, envelope.to_vec()));
            true
        });
        // A decode worker's pool has not been told to drop a block before. Its envelope is
        // the one a prefill worker gets: `kv.invalidate`, the blocks, and no destination.
        let dropped: Transfers = vec![(Kind::Invalidate, D, vec![103, 102, 101, 100])];
        assert_eq!(sent, vec![(D, dropped.clone())]);
        let expected = envelope(&shared.config, "kvcr-peer-fetch-7-1", &dropped);
        assert_eq!(envelopes, vec![(D, expected.clone())]);
        let text = String::from_utf8_lossy(&expected);
        assert!(text.contains("kv.invalidate") && text.contains("block_hashes"));
        assert!(!text.contains("destination_control_endpoint") && !text.contains("tcp://"));
        {
            let state = shared.state.lock();
            assert_eq!(state.counters.direct_frames, 1);
            assert_eq!(state.counters.invalidated_blocks, 4);
            assert!(state.transfers.values().all(|t| t.kind == Kind::Invalidate && t.from == D));
        }

        // A turn booked with no prefill hop reads its prefix after the booking: its prompt
        // is dropped a moment later, not in the round that follows.
        let shared = ended(false);
        assert!(shared.round(7, &mut |_, _| true).is_empty());
        age(&mut shared.state.lock(), secs(5));
        // A decode worker whose socket refuses the envelope is planned for again.
        assert!(shared.round(7, &mut |_, _| false).is_empty());
        {
            let state = shared.state.lock();
            assert_eq!(state.counters.refused_sends, 1);
            assert!(state.transfers.is_empty() && state.copyable(D, &100));
            assert_eq!(state.counters.invalidated_blocks, 0);
        }
        assert_eq!(shared.round(7, &mut |_, _| true), vec![(D, dropped)]);
    }

    #[test]
    fn at_most_max_announced_entries_are_kept() {
        let config = harness(1, |_| {});
        let start = Instant::now();
        let mut state = known(&config, 1, 2);
        // An ended prompt, then announcements up to the bound. Every session has its own
        // prompt of one block.
        say(&mut state, &config, Booked::Handoff, ("gone", FINAL), vec![60_000], start);
        let announce = |state: &mut State, session: usize| {
            let name = format!("s{session}");
            let prompt = vec![70_000 + session as u64];
            say(state, &config, Booked::Decode, (name.as_str(), CONTINUES), prompt, start);
        };
        for session in 0..MAX_ANNOUNCED - 1 {
            announce(&mut state, session);
        }
        assert_eq!((state.announced.len(), state.heard.forgotten), (MAX_ANNOUNCED, 0));
        // One more: the ended prompt is forgotten, not an announcement. Its blocks are
        // then left to KVCR's own eviction.
        announce(&mut state, MAX_ANNOUNCED);
        assert_eq!((state.announced.len(), state.heard.forgotten), (MAX_ANNOUNCED, 1));
        assert!(state.announced.iter().all(|entry| entry.live()));
        assert_eq!(state.announced[0].session, "s0");
        // With no ended prompt left, the oldest announcement goes. Each one is counted.
        for session in MAX_ANNOUNCED + 1..MAX_ANNOUNCED + 5 {
            announce(&mut state, session);
        }
        assert_eq!(state.announced.len(), MAX_ANNOUNCED);
        assert_eq!(state.announced[0].session, "s4");
        assert_eq!(state.heard.forgotten, 5);
        assert_eq!(state.heard.announced, MAX_ANNOUNCED as u64 + 4);
        let line = state.sessions(&config, start).unwrap();
        assert!(line.contains(" forgotten 5 "), "{line}");
    }

    #[test]
    fn with_announce_one_copy_a_decode_pool_drops_what_a_prefill_pool_holds() {
        let start = Instant::now();
        // A round may name two actions of two blocks. Session 1's four blocks are
        // announced first: the prefill pool holds the first two and the decode pool all
        // four, since a turn's deposit is the whole context again. Session 2's four blocks
        // are announced after it, and both pools hold them. Session 3 said nothing.
        let both = |config: &Config| {
            let mut state = known(config, 3, 6);
            state.store(P, &blocks(1, 0..2), POOL, start);
            state.store(D, &blocks(1, 0..4), POOL, start);
            state.store(P, &blocks(2, 0..4), POOL, start);
            state.store(D, &blocks(2, 0..4), POOL, start);
            state.store(D, &blocks(3, 0..2), POOL, start);
            say(&mut state, config, Booked::Handoff, ("s1", CONTINUES), prompt(1, 4), start);
            say(&mut state, config, Booked::Handoff, ("s2", CONTINUES), prompt(2, 4), start);
            state
        };
        let small = |config: &mut Config| {
            config.max_actions_per_booking = 2;
            config.max_blocks_per_action = 2;
        };
        let config = harness(1, |config| {
            small(config);
            config.announce_one_copy = true;
        });
        let mut state = both(&config);
        // The decode pool gives up its second copies of session 1's blocks and sends the
        // prefill pool the rest of that prompt. Session 2's stay in both pools: its
        // announcement is the newest, so it is what the prefill pool would give up first
        // for a request that is here, and its blocks would then be in no pool.
        assert_eq!(
            state.plan_transfers(&config, D, start + secs(1)),
            vec![
                (Kind::Invalidate, D, vec![100, 101]),
                (Kind::Prefetch, P, vec![102, 103]),
            ]
        );
        assert_eq!((state.heard.copy_blocks, state.heard.ended_blocks), (2, 0));
        // The prefill pool keeps its copy, and what is on its way is not named again.
        assert!(state.plan_transfers(&config, P, start + secs(1)).is_empty());
        assert!(state.plan_transfers(&config, D, start + secs(1)).is_empty());
        // Without the parameter the second copies stay until KVCR evicts them.
        let plain = harness(1, |config| small(config));
        let mut state = both(&plain);
        assert_eq!(
            state.plan_transfers(&plain, D, start + secs(1)),
            vec![(Kind::Prefetch, P, vec![102, 103])]
        );
        // When session 1's own request is in its prefill hop, session 1's prompt is the
        // first to give way, and session 2's second copies go.
        let mut state = both(&config);
        say(&mut state, &config, Booked::Prefill, ("s1", CONTINUES), prompt(1, 6), start);
        let (mut budget, mut actions) = (4, Transfers::new());
        state.drops(&config, D, &mut budget, start + secs(1), &mut actions);
        assert_eq!(
            actions,
            vec![
                (Kind::Invalidate, D, vec![200, 201]),
                (Kind::Invalidate, D, vec![202, 203]),
            ]
        );
        // A single announced prompt is the first in line and keeps both copies.
        let mut state = both(&config);
        state.announced.pop();
        let (mut budget, mut actions) = (4, Transfers::new());
        state.drops(&config, D, &mut budget, start + secs(1), &mut actions);
        assert!(actions.is_empty());
        // A copy on the prefill worker's GPU or in its host tier is none: those are pushed
        // out by the requests that run. Nor is a block that is leaving the prefill pool.
        let mut state = both(&config);
        state.remove(P, &blocks(1, 0..2), POOL);
        state.store(P, &blocks(1, 0..2), GPU | HOST, start);
        let (mut budget, mut actions) = (4, Transfers::new());
        state.drops(&config, D, &mut budget, start + secs(1), &mut actions);
        assert!(actions.is_empty());
        let mut state = both(&config);
        state.send(&config, (Kind::Invalidate, P, P), vec![100], &mut budget, start, &mut actions);
        actions.clear();
        state.drops(&config, D, &mut budget, start + secs(1), &mut actions);
        assert_eq!(actions, vec![(Kind::Invalidate, D, vec![101])]);
        // What a waiting or booked request needs keeps both copies, as before, and a
        // prompt nobody announced is not looked at.
        let mut state = both(&config);
        state.store(P, &blocks(3, 0..2), POOL, start);
        state.wait("w", vec![100], start);
        actions.clear();
        state.drops(&config, D, &mut budget, start + secs(1), &mut actions);
        assert_eq!(actions, vec![(Kind::Invalidate, D, vec![101])]);
        // A block that a booking covered within `drop_grace_ms` keeps its second copy too:
        // a turn booked on its decode worker with no prefill hop reads its own pool.
        let mut state = both(&config);
        let chain = state.chain(&config, prompt(1, 1));
        state.touch_for(&chain, owner(Some("s1")), start);
        let (mut budget, mut actions) = (4, Transfers::new());
        state.drops(&config, D, &mut budget, start + secs(4), &mut actions);
        assert_eq!(actions, vec![(Kind::Invalidate, D, vec![101])]);
        actions.clear();
        state.drops(&config, D, &mut budget, start + secs(5), &mut actions);
        assert_eq!(actions, vec![(Kind::Invalidate, D, vec![100])]);
    }

    #[test]
    fn harness_drops_take_at_most_half_of_what_may_be_in_flight() {
        let start = Instant::now();
        let mut config = harness(1, |_| {});
        config.max_inflight_blocks = 6;
        let mut state = known(&config, 1, 8);
        state.store(D, &blocks(1, 0..8), POOL, start);
        say(&mut state, &config, Booked::Handoff, ("s1", FINAL), prompt(1, 8), start);
        // Eight blocks to drop. A decode pool's drops are confirmed only with its engine's
        // next step, and until then they must not take up what moves need.
        let (mut budget, mut actions) = (4, Transfers::new());
        state.drops(&config, D, &mut budget, start, &mut actions);
        assert_eq!(actions, vec![(Kind::Invalidate, D, vec![107, 106, 105])]);
        state.drops(&config, D, &mut budget, start, &mut actions);
        assert_eq!(actions.len(), 1);
        assert_eq!(state.allowance(&config, 4), 3);
        // Each confirmed block lets the next one go.
        state.remove(D, &[107, 106], POOL);
        actions.clear();
        state.drops(&config, D, &mut budget, start, &mut actions);
        assert_eq!(actions, vec![(Kind::Invalidate, D, vec![104, 103])]);
    }

    #[test]
    fn with_one_of_the_two_parameters_the_other_word_is_not_listened_to() {
        let start = Instant::now();
        // Announcements alone: a final request releases what was announced, as any request
        // that continues it does, and ends nothing.
        let announce = harness(1, |config| config.session_end = false);
        let mut state = known(&announce, 1, 6);
        state.store(D, &blocks(1, 0..6), POOL, start);
        say(&mut state, &announce, Booked::Handoff, ("s1", CONTINUES), prompt(1, 4), start);
        let said = say(&mut state, &announce, Booked::Handoff, ("s1", FINAL), prompt(1, 6), start);
        assert_eq!(said, Said::default());
        assert!(state.announced.is_empty());
        assert_eq!((state.heard.replaced, state.heard.ended_sessions), (1, 0));
        assert!(state.plan_transfers(&announce, D, start + secs(1)).is_empty());
        // Session ends alone: nothing is announced or sent for, and an ended prompt is
        // dropped.
        let end = harness(1, |config| config.announce_ttl_ms = 0);
        let mut state = known(&end, 1, 6);
        state.store(D, &blocks(1, 0..6), POOL, start);
        let said = say(&mut state, &end, Booked::Handoff, ("s1", CONTINUES), prompt(1, 4), start);
        assert_eq!(said, Said::default());
        assert!(state.plan_transfers(&end, D, start + secs(1)).is_empty());
        let said = say(&mut state, &end, Booked::Handoff, ("s1", FINAL), prompt(1, 6), start);
        assert_eq!(said.ended, Some((1, 6)));
        assert_eq!(
            state.plan_transfers(&end, D, start + secs(1)),
            vec![(Kind::Invalidate, D, vec![105, 104, 103, 102, 101, 100])]
        );
        // It needs no `prefetch` and no headroom, only a pool: the reserve layout.
        let mut value = parameters(1, 10);
        value["session_end"] = true.into();
        let reserve: Config = serde_json::from_value(value).unwrap();
        reserve.validate().unwrap();
        let mut state = known(&reserve, 1, 6);
        state.store(P, &blocks(1, 0..4), POOL, start);
        say(&mut state, &reserve, Booked::Handoff, ("s1", FINAL), prompt(1, 4), start);
        assert_eq!(
            state.plan_transfers(&reserve, P, start + secs(1)),
            vec![(Kind::Invalidate, P, vec![103, 102, 101, 100])]
        );
    }

    #[test]
    fn what_a_harness_says_reaches_the_plugin_at_a_booking_and_wakes_the_direct_sender() {
        let start = Instant::now();
        let config = harness(1, |config| config.direct = true);
        let mut state = known(&config, 1, 6);
        state.store(D, &blocks(1, 0..4), POOL, start);
        // The sender, here this thread.
        state.sender = Some(std::thread::current());
        let shared = Shared {
            config,
            state: Mutex::new(state),
        };
        // A turn prefilled on its decode worker says that its session continues. The
        // sender is woken, and its round sends for the prompt.
        let session = Some(("s1", CONTINUES));
        shared.booked(Some("tcp://d0:1"), 2, "turn", prompt(1, 4), session);
        std::thread::park_timeout(secs(10));
        assert!(start.elapsed() < secs(5));
        {
            let state = shared.state.lock();
            assert_eq!(state.announced.len(), 1);
            assert_eq!(state.announced[0].session, "s1");
            let line = state.sessions(&shared.config, Instant::now()).unwrap();
            assert_eq!(
                line,
                "live 1 kept_blocks 4 kept_in_prefill_pools 0 kept_in_decode_pools 4 \
                 kept_in_no_pool 0 ended 0 | announced 1 replaced 0 rewritten 0 expired 0 \
                 forgotten 0 sent_blocks 0 displaced_blocks 0 displaced_last_copies 0 \
                 ended_sessions 0 revived 0 ended_blocks 0 copy_blocks 0"
            );
        }
        assert_eq!(
            shared.round(1, &mut |_, _| true),
            vec![(D, vec![(Kind::Prefetch, P, blocks(1, 0..4))])]
        );
        assert_eq!(shared.state.lock().heard.sent_blocks, 4);
        // A booking on a worker the plugin does not know, one without a session and one
        // with a session that says nothing change nothing.
        shared.booked(Some("tcp://x:1"), 9, "stray", prompt(1, 6), Some(("s1", FINAL)));
        shared.booked(Some("tcp://d0:1"), 2, "other", vec![1, 2, 3], None);
        shared.booked(Some("tcp://d0:1"), 2, "other", vec![1, 2, 3], Some(("s9", None)));
        assert_eq!(shared.state.lock().announced.len(), 1);
        // The final request of the session wakes the sender too.
        shared.booked(Some("tcp://d0:1"), 2, "last", prompt(1, 6), Some(("s1", FINAL)));
        let woken = Instant::now();
        std::thread::park_timeout(secs(10));
        assert!(woken.elapsed() < secs(5));
        let state = shared.state.lock();
        assert_eq!((state.heard.replaced, state.heard.ended_sessions), (1, 1));
        assert!(state.announced.iter().all(|entry| !entry.live()));
    }

    // Tests added after a code review of the session parameters: one for each finding that
    // no test above shows.

    #[test]
    fn a_block_a_booking_has_just_covered_is_not_dropped_for_an_ended_session() {
        // Session 2 shares its first two blocks with session 1 and goes its own way. The
        // prefill pool holds both prompts. Session 1's final request was handed off, so its
        // prompt has ended. Then a request of session 2, which says nothing, is booked on
        // its decode worker with no prefill hop: it is told to fetch its prefix from the
        // prefill pool, and reads it after the booking.
        let run = |grace: u64| {
            let config = harness(1, |config| {
                config.direct = true;
                config.drop_grace_ms = grace;
            });
            let start = Instant::now();
            let mut state = known(&config, 2, 6);
            let second = forked(&mut state, 2, 4);
            state.store(P, &blocks(1, 0..4), POOL, start);
            state.store(P, &[502, 503], POOL, start);
            say(&mut state, &config, Booked::Handoff, ("s1", FINAL), prompt(1, 4), start);
            let shared = Shared {
                config,
                state: Mutex::new(state),
            };
            let actions = shared.booked(Some("tcp://d0:1"), 2, "x", second, Some(("s2", None)));
            assert_eq!(fetched(&actions), vec![100, 101, 502, 503]);
            let sent = shared.round(5, &mut |_, _| true);
            (shared, told(&sent, P, Kind::Invalidate))
        };
        // The round that follows drops what the request does not read, and not the two
        // blocks of the ended prompt that its fetch names.
        let (shared, dropped) = run(5_000);
        assert_eq!(dropped, vec![103, 102]);
        // They go when the grace is over: session 2 said nothing, and only its own
        // booking has covered them.
        age(&mut shared.state.lock(), secs(5));
        let sent = shared.round(5, &mut |_, _| true);
        assert_eq!(told(&sent, P, Kind::Invalidate), vec![101, 100]);
        // With no grace all four go in the round after the booking, and the request
        // computes its whole prompt.
        assert_eq!(run(0).1, vec![103, 102, 101, 100]);

        // The same for an earlier turn of the ended session that is booked after the
        // final one. The replay client can send the two in that order.
        let config = harness(1, |config| config.direct = true);
        let start = Instant::now();
        let mut state = known(&config, 1, 8);
        state.store(P, &blocks(1, 0..6), POOL, start);
        say(&mut state, &config, Booked::Handoff, ("s1", FINAL), prompt(1, 6), start);
        let shared = Shared {
            config,
            state: Mutex::new(state),
        };
        let early = Some(("s1", CONTINUES));
        let actions = shared.booked(Some("tcp://d0:1"), 2, "early", prompt(1, 4), early);
        assert_eq!(fetched(&actions), blocks(1, 0..4));
        let sent = shared.round(5, &mut |_, _| true);
        assert_eq!(told(&sent, P, Kind::Invalidate), vec![105, 104]);
        age(&mut shared.state.lock(), secs(5));
        let sent = shared.round(5, &mut |_, _| true);
        assert_eq!(told(&sent, P, Kind::Invalidate), vec![103, 102, 101, 100]);
        let state = shared.state.lock();
        assert_eq!((state.heard.revived, state.heard.announced), (0, 0));
    }

    #[test]
    fn an_announced_prompt_is_copied_also_where_a_requests_prefix_is_moved() {
        let start = Instant::now();
        // The decode pool holds three blocks of sessions 1 and 2. Session 1's turn was
        // handed off with the word that the session continues, and session 2's request is
        // waiting for its prefill hop. Prefixes are sent with `kv.move`.
        let config = harness(1, |config| config.prefetch_moves = true);
        let mut state = known(&config, 2, 6);
        state.store(D, &blocks(1, 0..3), POOL, start);
        state.store(D, &blocks(2, 0..3), POOL, start);
        say(&mut state, &config, Booked::Handoff, ("s1", CONTINUES), prompt(1, 3), start);
        let waiting = prompt(2, 6);
        state.credit(&config, &query("w", 5, &waiting, 0), start + secs(1));
        assert_eq!(state.waiting.len(), 1);
        let (mut budget, mut actions) = (4, Transfers::new());
        state.prefetches(&config, D, &mut budget, start + secs(1), &mut actions);
        // The request's prefix is moved: the request is known to run on the prefill
        // worker. The announced prompt is copied, in an action of its own.
        assert_eq!(
            actions,
            vec![
                (Kind::Move, P, blocks(2, 0..3)),
                (Kind::Prefetch, P, blocks(1, 0..3)),
            ]
        );
        assert_eq!(state.heard.sent_blocks, 3);
        // The decode pool no longer serves a block that is being moved out of it. It
        // serves one that is being copied.
        assert!(!state.copyable(D, &200) && state.copyable(D, &100));

        // So a turn booked on its decode worker with no prefill hop, which gets no fetch
        // because its own pool holds its prefix, still finds the prefix there after the
        // round that follows its announcement. And the next turn, booked the same way,
        // reads its own pool again and fetches nothing back.
        let run = |announce_ttl_ms: u64| {
            let config = harness(1, |config| {
                config.direct = true;
                config.prefetch_moves = true;
                config.announce_ttl_ms = announce_ttl_ms;
            });
            let mut state = known(&config, 1, 8);
            state.store(D, &blocks(1, 0..4), POOL, start);
            let shared = Shared {
                config,
                state: Mutex::new(state),
            };
            let words = Some(("s1", CONTINUES));
            let first = shared.booked(Some("tcp://d0:1"), 2, "n", prompt(1, 4), words);
            let sent = shared.round(5, &mut |_, _| true);
            let served = {
                let mut state = shared.state.lock();
                let served = blocks(1, 0..4).iter().all(|hash| state.copyable(D, hash));
                // The copy lands in the prefill pool.
                state.store(P, &told(&sent, D, Kind::Prefetch), POOL, Instant::now());
                served
            };
            let next = shared.booked(Some("tcp://d0:1"), 2, "n1", prompt(1, 5), words);
            (fetched(&first), sent, served, fetched(&next))
        };
        let copy: Transfers = vec![(Kind::Prefetch, P, blocks(1, 0..4))];
        assert_eq!(run(300_000), (vec![], vec![(D, copy)], true, vec![]));
        assert_eq!(run(0), (vec![], vec![], true, vec![]));
    }

    #[test]
    fn a_block_that_two_sessions_have_booked_is_not_dropped_when_one_ends() {
        // Two prompts with the same first two blocks, a system prompt, in the decode
        // pool. A request with the first prompt is booked, or with `first` none is. Then
        // session 2's final request with the second prompt is booked, and a round
        // follows. No grace, so that what is to be dropped is dropped in that round.
        let ended = |first: Option<Option<(&str, Option<bool>)>>| {
            let config = harness(1, |config| {
                config.direct = true;
                config.drop_grace_ms = 0;
            });
            let start = Instant::now();
            let mut state = known(&config, 2, 6);
            let second = forked(&mut state, 2, 4);
            state.store(D, &blocks(1, 0..4), POOL, start);
            state.store(D, &[502, 503], POOL, start);
            let shared = Shared {
                config,
                state: Mutex::new(state),
            };
            if let Some(session) = first {
                shared.booked(Some("tcp://d0:1"), 2, "a", prompt(1, 4), session);
            }
            shared.booked(Some("tcp://d0:1"), 2, "b", second, Some(("s2", FINAL)));
            let sent = shared.round(5, &mut |_, _| true);
            let shared_blocks = {
                let state = shared.state.lock();
                let marked = |hash: &u64| state.meta.get(hash).is_some_and(|meta| meta.shared);
                [100, 101, 102, 103, 502, 503].iter().filter(|hash| marked(hash)).count()
            };
            (told(&sent, D, Kind::Invalidate), shared_blocks)
        };
        // Session 1 says nothing, so nothing is announced for it. That one of its
        // requests was booked is enough: the two blocks stay, and only session 2's own go.
        assert_eq!(ended(Some(Some(("s1", None)))), (vec![503, 502], 2));
        // So is the booking of a request that has no session at all.
        assert_eq!(ended(Some(None)), (vec![503, 502], 2));
        // An earlier request of the ended session itself is no second session.
        assert_eq!(ended(Some(Some(("s2", None)))), (vec![503, 502, 101, 100], 0));
        // And blocks that no other booking has covered go, whoever put them there.
        assert_eq!(ended(None), (vec![503, 502, 101, 100], 0));
    }

    /// This is a limit, not a fix: the plugin is for clients that trust each other.
    #[test]
    fn the_plugin_trusts_the_session_id_and_the_word_of_any_request() {
        let config = harness(1, |_| {});
        let start = Instant::now();
        let mut state = known(&config, 2, 6);
        state.store(P, &blocks(1, 0..4), POOL, start);
        state.store(D, &blocks(1, 0..4), POOL, start);
        say(&mut state, &config, Booked::Handoff, ("s1", CONTINUES), prompt(1, 4), start);
        assert_eq!(kept(&state, start), blocks(1, 0..4));
        // One block of an unrelated prompt, sent with the ID "s1" and `true`, ends
        // session 1: its announced prompt stops being kept and the pools drop it. The
        // session computes its prompt again at its next request, which revives it.
        let said = say(&mut state, &config, Booked::Decode, ("s1", FINAL), prompt(2, 1), start + secs(1));
        assert_eq!(said.ended, Some((2, 5)));
        assert_eq!(kept(&state, start + secs(1)), vec![200]);
        assert_eq!(
            state.plan_transfers(&config, P, start + secs(1)),
            vec![(Kind::Invalidate, P, vec![103, 102, 101, 100])]
        );
        let said = say(&mut state, &config, Booked::Prefill, ("s1", CONTINUES), prompt(1, 6), start + secs(2));
        assert_eq!((said, state.heard.revived), (Said::default(), 1));
        assert!(state.announced.is_empty());
    }

    #[test]
    fn a_displaced_announced_block_is_still_in_the_decode_pool() {
        let start = Instant::now();
        // Session 1's four blocks are announced and copied into the prefill pool, where a
        // running request takes the other six slots. Then session 2's request starts
        // waiting with three blocks in the decode pool, and three announced blocks give
        // way. With `evicted` the decode pool has dropped the last one by itself meanwhile.
        let displaced = |evicted: bool| {
            let config = harness(1, |config| config.prefetch_moves = true);
            let mut state = known(&config, 3, 8);
            state.store(D, &blocks(1, 0..4), POOL, start);
            say(&mut state, &config, Booked::Handoff, ("s1", CONTINUES), prompt(1, 4), start);
            let (mut budget, mut actions) = (4, Transfers::new());
            state.prefetches(&config, D, &mut budget, start, &mut actions);
            assert_eq!(actions, vec![(Kind::Prefetch, P, blocks(1, 0..4))]);
            state.store(P, &blocks(1, 0..4), POOL, start + secs(1));
            if evicted {
                state.remove(D, &[103], POOL);
            }
            state.store(P, &[901, 902, 903, 904, 905, 906], POOL, start + secs(1));
            state.hop_started("running", &[901, 902, 903, 904, 905, 906]);
            state.store(D, &blocks(2, 0..3), POOL, start + secs(2));
            let waiting = prompt(2, 8);
            state.credit(&config, &query("c", 5, &waiting, 0), start + secs(2));
            let (mut budget, mut actions) = (4, Transfers::new());
            state.make_room(&config, P, &mut budget, start + secs(2), &mut actions);
            assert_eq!(actions, vec![(Kind::Invalidate, P, vec![103, 102, 101])]);
            state.remove(P, &[103, 102, 101], POOL);
            let in_decode_pool = [101, 102, 103].iter().filter(|hash| state.in_pool(D, hash)).count();
            let line = state.sessions(&config, start + secs(3)).unwrap();
            let in_no_pool = line.split(" kept_in_no_pool ").nth(1).unwrap();
            let in_no_pool: usize = in_no_pool.split(' ').next().unwrap().parse().unwrap();
            (
                (state.heard.displaced_blocks, state.heard.displaced_last_copies),
                in_decode_pool,
                in_no_pool,
            )
        };
        // The decode pool still has them: a turn prefilled there reads them, and they
        // can be sent again when the prefill pool has room.
        assert_eq!(displaced(false), ((3, 0), 3, 0));
        // What the decode pool has evicted meanwhile is counted as a last copy, and as a
        // kept block in no pool.
        assert_eq!(displaced(true), ((3, 1), 2, 1));
    }

    #[test]
    fn a_turn_that_rewrites_its_history_takes_the_place_of_its_announcement() {
        let config = harness(1, |_| {});
        let start = Instant::now();
        let mut state = known(&config, 1, 8);
        let first = prompt(1, 4);
        // The second turn keeps the first two blocks of the first and goes on differently,
        // the third keeps only the first block.
        let second = forked(&mut state, 2, 5);
        let mut third = prompt(1, 1);
        let mut parent = Some(100);
        for i in 1..4 {
            state.children.insert((parent, 7000 + i), 700 + i);
            parent = Some(700 + i);
            third.push(7000 + i);
        }
        let words = ("s1", CONTINUES);
        say(&mut state, &config, Booked::Handoff, words, first, start);
        // A request of another session with the same first blocks, a common system
        // prompt, is a conversation of its own.
        say(&mut state, &config, Booked::Handoff, ("s2", CONTINUES), second.clone(), start);
        assert_eq!((state.announced.len(), state.heard.rewritten), (2, 0));
        // One of the session that says nothing is a one-off call and leaves it alone.
        say(&mut state, &config, Booked::Handoff, ("s1", None), second.clone(), start);
        assert_eq!((state.announced.len(), state.heard.rewritten), (2, 0));
        // One that says the session continues is the session's history from now on: its
        // prompt is announced in the place of the older one, whose first blocks it has.
        say(&mut state, &config, Booked::Handoff, words, second, start + secs(1));
        assert_eq!(
            (state.announced.len(), state.heard.rewritten, state.heard.replaced),
            (2, 1, 0)
        );
        say(&mut state, &config, Booked::Handoff, words, third, start + secs(2));
        assert_eq!(
            (state.announced.len(), state.heard.rewritten, state.heard.replaced),
            (2, 2, 0)
        );
        let mine: Vec<&Announced> = state.announced.iter().filter(|e| e.session == "s1").collect();
        assert_eq!(mine.len(), 1);
        assert_eq!(mine[0].chain, vec![100, 701, 702, 703]);
        assert_eq!(
            kept(&state, start + secs(2)),
            vec![100, 101, 502, 503, 504, 701, 702, 703]
        );
        // Nothing of session 1 is left to run out later.
        state.expire(&config, start + secs(301));
        assert_eq!((state.announced.len(), state.heard.expired), (1, 1));
        assert_eq!(state.announced[0].session, "s1");
    }

    #[test]
    fn harness_drops_take_at_most_half_of_the_actions_of_a_round() {
        let start = Instant::now();
        // A round may name two actions of two blocks. The decode pool holds four blocks
        // of session 1, which has ended, and four of session 2, whose request is waiting
        // for its prefill hop.
        let plan = |session_end: bool| {
            let config = harness(1, |config| {
                config.session_end = session_end;
                config.max_actions_per_booking = 2;
                config.max_blocks_per_action = 2;
            });
            let mut state = known(&config, 2, 6);
            state.store(D, &blocks(1, 0..4), POOL, start);
            state.store(D, &blocks(2, 0..4), POOL, start);
            say(&mut state, &config, Booked::Handoff, ("s1", FINAL), prompt(1, 4), start);
            let waiting = prompt(2, 6);
            state.credit(&config, &query("w", 5, &waiting, 0), start + secs(1));
            assert_eq!(state.waiting.len(), 1);
            state.plan_transfers(&config, D, start + secs(1))
        };
        // One action drops ended blocks, and the other sends for the waiting prefix.
        assert_eq!(
            plan(true),
            vec![
                (Kind::Invalidate, D, vec![103, 102]),
                (Kind::Prefetch, P, vec![200, 201]),
            ]
        );
        assert_eq!(
            plan(false),
            vec![
                (Kind::Prefetch, P, vec![200, 201]),
                (Kind::Prefetch, P, vec![202, 203]),
            ]
        );
    }

    #[test]
    fn an_announced_prompt_whose_request_is_in_its_hop_gives_way_first() {
        // The prefill pool of ten is full: four blocks of session 1, four of session 2
        // and two of a request that runs. Session 1's turn is announced, then its next
        // request is booked on the prefill worker and its engine takes the prefix up.
        // Session 2's turn is announced after that. Then a request of session 3 starts
        // waiting for three blocks.
        let run = |announce_ttl_ms: u64| {
            let config = harness(1, |config| {
                config.direct = true;
                config.release_promoted = true;
                config.announce_ttl_ms = announce_ttl_ms;
            });
            let start = Instant::now();
            let mut state = known(&config, 3, 8);
            state.store(P, &blocks(1, 0..4), POOL, start);
            state.store(P, &blocks(2, 0..4), POOL, start);
            state.store(P, &[901, 902], POOL, start);
            state.hop_started("running", &[901, 902]);
            state.store(D, &blocks(3, 0..3), POOL, start);
            let shared = Shared {
                config,
                state: Mutex::new(state),
            };
            shared.booked(Some("tcp://d0:1"), 2, "a1", prompt(1, 4), Some(("s1", CONTINUES)));
            shared.booked(Some("tcp://p:1"), 1, "a2", prompt(1, 6), Some(("s1", CONTINUES)));
            shared.state.lock().hops.get_mut("a2").unwrap().taken = true;
            shared.booked(Some("tcp://d0:1"), 2, "b1", prompt(2, 4), Some(("s2", CONTINUES)));
            let mut state = shared.state.lock();
            let waiting = prompt(3, 8);
            let now = Instant::now();
            state.credit(&shared.config, &query("c", 5, &waiting, 0), now);
            assert_eq!(state.waiting.len(), 1);
            let (mut budget, mut actions) = (4, Transfers::new());
            state.make_room(&shared.config, P, &mut budget, now, &mut actions);
            actions
        };
        // With the parameter off: the prefix the engine has taken up goes.
        assert_eq!(run(0), vec![(Kind::Invalidate, P, vec![100, 101, 102])]);
        // With the parameter it is still session 1's prompt that goes, the tail first, and
        // not the prompt of session 2, whose next request has yet to come. Session 2's
        // announcement is the newer one, but session 1's next turn is further away.
        assert_eq!(run(300_000), vec![(Kind::Invalidate, P, vec![103, 102, 101])]);
    }

    #[test]
    fn the_grace_before_a_drop_is_a_parameter() {
        let start = Instant::now();
        // A final request booked on its decode worker with no prefill hop, whose prompt
        // the decode pool holds: whether the pool is told to drop it `after` the booking.
        let dropped = |grace: u64, after: Duration| {
            let config = harness(1, |config| config.drop_grace_ms = grace);
            let mut state = known(&config, 1, 6);
            state.store(D, &blocks(1, 0..4), POOL, start);
            let chain = state.chain(&config, prompt(1, 4));
            state.touch_for(&chain, owner(Some("s1")), start);
            say(&mut state, &config, Booked::Decode, ("s1", FINAL), prompt(1, 4), start);
            !state.plan_transfers(&config, D, start + after).is_empty()
        };
        assert!(!dropped(5_000, secs(4)) && dropped(5_000, secs(5)));
        assert!(!dropped(30_000, secs(29)) && dropped(30_000, secs(30)));
        assert!(dropped(0, secs(0)));
    }

    #[test]
    fn a_session_ends_at_the_decode_booking_of_its_final_request() {
        let config = harness(1, |_| {});
        let start = Instant::now();
        let mut state = known(&config, 1, 8);
        state.store(P, &blocks(1, 0..4), POOL, start);
        say(&mut state, &config, Booked::Handoff, ("s1", CONTINUES), prompt(1, 4), start);
        // The final request is booked on the prefill worker. Nothing has ended: what was
        // announced stays kept, its time starts anew, and no pool drops anything.
        let last = ("s1", FINAL);
        let said = say(&mut state, &config, Booked::Prefill, last, prompt(1, 6), start + secs(100));
        assert_eq!(said, Said::default());
        assert_eq!(state.heard.ended_sessions, 0);
        assert_eq!(kept(&state, start + secs(100)), blocks(1, 0..4));
        assert_eq!(state.announced[0].at, start + secs(100));
        assert!(state.announced[0].hopping);
        assert!(state.plan_transfers(&config, P, start + secs(101)).is_empty());
        // The request fails in its hop and is sent again 250 s later. The prefix is
        // still kept for it.
        state.expire(&config, start + secs(350));
        assert_eq!(kept(&state, start + secs(350)), blocks(1, 0..4));
        say(&mut state, &config, Booked::Prefill, last, prompt(1, 6), start + secs(350));
        // Its decode booking ends the session.
        let said = say(&mut state, &config, Booked::Handoff, last, prompt(1, 6), start + secs(351));
        assert_eq!(said.ended, Some((1, 6)));
        assert_eq!((state.heard.replaced, state.heard.ended_sessions), (1, 1));
        assert_eq!(
            state.plan_transfers(&config, P, start + secs(351)),
            vec![(Kind::Invalidate, P, vec![103, 102, 101, 100])]
        );

        // A prefill booking restarts the time of what it continues once. If no decode
        // booking follows, the announcement runs out `announce_ttl_ms` after it.
        let mut state = known(&config, 1, 8);
        say(&mut state, &config, Booked::Handoff, ("s1", CONTINUES), prompt(1, 4), start);
        say(&mut state, &config, Booked::Prefill, last, prompt(1, 6), start + secs(100));
        state.expire(&config, start + secs(399));
        assert_eq!(state.announced.len(), 1);
        state.expire(&config, start + secs(400));
        assert!(state.announced.is_empty());
        assert_eq!(state.heard.expired, 1);
    }

    #[test]
    fn the_block_sets_are_built_once_for_each_worker_that_is_planned_for() {
        let config = harness(1, |config| config.pool_headroom_blocks = 2);
        let start = Instant::now();
        let mut state = known(&config, 2, 6);
        // The prefill pool of ten is full and is to keep two slots free. It holds an
        // ended prompt, an announced one and two blocks nobody needs, so both the drops
        // for the ended session and the room for the headroom read the sets.
        state.store(P, &blocks(1, 0..4), POOL, start);
        state.store(P, &blocks(2, 0..4), POOL, start);
        state.store(P, &[901, 902], POOL, start);
        say(&mut state, &config, Booked::Handoff, ("s1", FINAL), prompt(1, 4), start);
        say(&mut state, &config, Booked::Handoff, ("s2", CONTINUES), prompt(2, 4), start);
        assert_eq!(
            state.plan_transfers(&config, P, start + secs(1)),
            vec![
                (Kind::Invalidate, P, vec![103, 102, 101, 100]),
                (Kind::Invalidate, P, vec![901, 902]),
            ]
        );
        assert_eq!(state.built, 1);
        // For a worker without a pool nothing reads them, and they are not built.
        let mut value = parameters(1, 10);
        value["workers"][1]["pool_blocks"] = 0.into();
        value["session_end"] = true.into();
        let lone: Config = serde_json::from_value(value).unwrap();
        lone.validate().unwrap();
        let mut state = known(&lone, 1, 4);
        say(&mut state, &lone, Booked::Handoff, ("s1", FINAL), prompt(1, 4), start);
        assert!(state.plan_transfers(&lone, D, start + secs(1)).is_empty());
        assert_eq!(state.built, 0);
    }

    /// This is a limit: the plugin hears of a turn at its bookings only.
    #[test]
    fn what_is_announced_is_the_prompt_in_full_blocks_and_not_what_the_turn_adds() {
        let config = harness(1, |_| {});
        let start = Instant::now();
        let (tokens, spoken) = spoken();
        // A turn whose prompt is three full blocks. What it adds fills a fourth, which
        // the decode worker stores in its pool with the rest after the turn.
        let turn = |words: Option<bool>| {
            let mut state = State::new(2);
            state.apply(&config, D, on_gpu(&[11, 12, 13], None, &tokens[..12]), start);
            let said = say(&mut state, &config, Booked::Handoff, ("s1", words), spoken[..3].to_vec(), start);
            let pool = stored_event(&[11, 12, 13, 14], None, tokens.clone(), Some("CPU"), Some("kvcr"));
            state.apply(&config, D, pool, start + secs(1));
            state.expire(&config, start + secs(1));
            (state, said)
        };
        // Announced: the three blocks of the prompt. The fourth, which the next prompt
        // starts with too, is not kept.
        let (state, said) = turn(CONTINUES);
        assert_eq!(said.announced, Some((3, 3)));
        assert_eq!(kept(&state, start + secs(1)), vec![11, 12, 13]);
        // Ended: the three blocks are dropped. The fourth is in no ended prompt and stays
        // until KVCR evicts it.
        let (mut state, said) = turn(FINAL);
        assert_eq!(said.ended, Some((1, 3)));
        assert_eq!(
            state.plan_transfers(&config, D, start + secs(1)),
            vec![(Kind::Invalidate, D, vec![13, 12, 11])]
        );
        assert!(state.in_pool(D, &14));
    }

    #[test]
    fn spill_leaves_alone_what_a_harness_spoke_of() {
        let start = Instant::now();
        // The decode pool of ten holds nine blocks, three of each of three sessions, and
        // is tight: it is to give up two. Session 1's are the coldest, session 3's the
        // warmest. With `spoken`, session 1 has ended and session 2 continues.
        let tight = |config: &Config, spoken: bool| {
            let mut state = known(config, 3, 6);
            for session in 1..=3 {
                let at = start + secs(session);
                state.store(D, &blocks(session, 0..3), POOL, at);
                let chain = state.chain(config, prompt(session, 3));
                state.touch(&chain, at);
            }
            if spoken {
                let at = start + secs(4);
                say(&mut state, config, Booked::Handoff, ("s1", FINAL), prompt(1, 3), at);
                say(&mut state, config, Booked::Handoff, ("s2", CONTINUES), prompt(2, 3), at);
            }
            state
        };
        let spilled = |config: &Config, spoken: bool| {
            let mut state = tight(config, spoken);
            let (mut budget, mut actions) = (4, Transfers::new());
            state.spill(config, D, &mut budget, start + secs(10), &mut actions);
            actions
        };
        let mut config = pooled(1);
        config.session_end = true;
        config.announce_ttl_ms = 300_000;
        config.validate().unwrap();
        // Nothing said, or no harness parameter: the coldest blocks go, which are session 1's.
        assert_eq!(spilled(&pooled(1), false), vec![(Kind::Move, P, vec![102, 101])]);
        assert_eq!(spilled(&config, false), vec![(Kind::Move, P, vec![102, 101])]);
        // An ended block is not moved to another pool to be dropped there, and an
        // announced one is left to `prefetch`: session 3's go.
        assert_eq!(spilled(&config, true), vec![(Kind::Move, P, vec![302, 301])]);
        // In a round the ended blocks are dropped where they are and the announced prompt
        // is copied. The blocks that are being dropped count as leaving the pool, so it
        // is not tight any more and nothing is moved.
        let mut state = tight(&config, true);
        assert_eq!(
            state.plan_transfers(&config, D, start + secs(10)),
            vec![
                (Kind::Invalidate, D, vec![102, 101, 100]),
                (Kind::Prefetch, P, blocks(2, 0..3)),
            ]
        );
        // With whole prompts: a prompt with a block a harness spoke of stays.
        let mut whole = pooled(1);
        whole.spill_whole_prompts = true;
        whole.validate().unwrap();
        assert_eq!(spilled(&whole, false), vec![(Kind::Move, P, blocks(1, 0..3))]);
        whole.session_end = true;
        whole.announce_ttl_ms = 300_000;
        whole.validate().unwrap();
        assert_eq!(spilled(&whole, true), vec![(Kind::Move, P, blocks(3, 0..3))]);
    }

    // `next_turn_header`, `announce_moves` and `no_retain`.

    /// The header these tests name: the new input tokens of the session's next request.
    const NEXT: &str = "x-claude-code-next-input-tokens";

    /// `harness` with the next turn's size listened to. The router's threshold is two blocks,
    /// eight tokens (`pooled`).
    fn aimed(decodes: usize, switch: impl Fn(&mut Config)) -> Config {
        harness(decodes, |config| {
            config.next_turn_header = NEXT.to_string();
            switch(config);
        })
    }

    /// `aimed` with marks, and with `direct`, which they need.
    fn marking(decodes: usize, switch: impl Fn(&mut Config)) -> Config {
        aimed(decodes, |config| {
            config.direct = true;
            config.no_retain = true;
            switch(config);
        })
    }

    /// What a request's harness says: its session, `x-dynamo-session-final`, and the new input
    /// tokens of the session's next request.
    fn words(session: &str, last: Option<bool>, next_tokens: Option<u64>) -> Option<Words<'_>> {
        Some(Words {
            session,
            last,
            next_tokens,
        })
    }

    /// What the plugin hears at a booking of `prompt` on `worker`, as `Shared::book` passes
    /// it on.
    fn tell(
        state: &mut State,
        config: &Config,
        (booked, worker): (Booked, usize),
        said: Option<Words<'_>>,
        prompt: Vec<u64>,
        now: Instant,
    ) -> Said {
        let chain = state.chain(config, prompt.iter().copied());
        state.listen(config, (booked, Some(worker)), said.unwrap(), &prompt, &chain, now)
    }

    /// The `kv.no_retain` actions of a booking: the boolean and the blocks of each, and
    /// nothing else in the payload.
    fn marks_of(actions: &[KvHintAction]) -> Vec<(bool, Vec<u64>)> {
        let marks = actions.iter().filter(|action| action.action_type == "kv.no_retain");
        marks
            .map(|action| {
                assert_eq!(action.action_version, "1.0");
                let payload = serde_json::to_value(&action.payload).unwrap();
                assert_eq!(payload.as_object().unwrap().len(), 2);
                let hashes = serde_json::from_value(payload["block_hashes"].clone()).unwrap();
                (payload["no_retain"].as_bool().unwrap(), hashes)
            })
            .collect()
    }

    /// The blocks `worker` has been told not to store, in order.
    fn marked(state: &State, worker: usize) -> Vec<u64> {
        let mut marked: Vec<u64> = state.workers[worker].marked.iter().copied().collect();
        marked.sort_unstable();
        marked
    }

    /// One round in which every socket takes its envelope: the envelopes, and what `round`
    /// returns.
    fn rounded(shared: &Shared) -> (Vec<(usize, Vec<u8>)>, Vec<(usize, Transfers)>) {
        let mut envelopes = Vec::new();
        let sent = shared.round(7, &mut |worker, envelope| {
            envelopes.push((worker, envelope.to_vec()));
            true
        });
        (envelopes, sent)
    }

    /// Let `by` pass for the marks that rode on bookings and for the clearings that wait to
    /// be said again (`age` is for the bookings and the announcements).
    fn settle(state: &mut State, by: Duration) {
        for worker in &mut state.workers {
            for at in worker.rode.values_mut().chain(worker.said_again.values_mut()) {
                *at -= by;
            }
        }
    }

    #[test]
    fn the_next_turn_parameters_are_off_unless_asked_for_and_are_checked() {
        let config: Config = serde_json::from_value(parameters(1, 10)).unwrap();
        assert!(config.next_turn_header.is_empty());
        assert!(!config.announce_moves && !config.no_retain);
        let announce = |v: &mut serde_json::Value| {
            v["prefetch"] = true.into();
            v["local_prefill_tokens"] = 2048.into();
            v["announce_ttl_ms"] = 300_000.into();
        };
        // The header is named, and the name is one the frontend captures.
        for name in [NEXT, "x-codex-next-turn", "x-claude-code-next2", ""] {
            assert!(
                check(|v| {
                    announce(v);
                    v["next_turn_header"] = name.into();
                })
                .is_ok(),
                "{name}"
            );
        }
        for name in [
            "x-dynamo-kv-next-tokens",
            "X-Claude-Code-Next",
            "x-claude-code-",
            "x-codex-",
            "next",
            "x-claude-code-next tokens",
            "x-claude-code-next_tokens",
        ] {
            assert_eq!(
                check(|v| {
                    announce(v);
                    v["next_turn_header"] = name.into();
                }),
                Err("next_turn_header must be a header the frontend captures: lower case, \
                     x-claude-code-... or x-codex-..."
                    .to_string()),
                "{name}"
            );
        }
        assert!(
            check(|v| {
                announce(v);
                v["next_turn_header"] = true.into();
            })
            .is_err()
        );
        // Not a header of those families that the frontend reads the session from.
        for name in SESSION_HEADERS {
            assert_eq!(
                check(|v| {
                    announce(v);
                    v["next_turn_header"] = name.into();
                }),
                Err("next_turn_header must not be a header the frontend reads the session from"
                    .to_string()),
                "{name}"
            );
        }
        // The size of the next turn says something of an announced prompt only, and only
        // beside the router's threshold.
        assert_eq!(
            check(|v| v["next_turn_header"] = NEXT.into()),
            Err("next_turn_header needs announce_ttl_ms".to_string())
        );
        let headroom = |v: &mut serde_json::Value| {
            v["announce_ttl_ms"] = 300_000.into();
            v["pool_headroom_blocks"] = 4.into();
            v["next_turn_header"] = NEXT.into();
        };
        assert_eq!(
            check(&headroom),
            Err("next_turn_header needs local_prefill_tokens".to_string())
        );
        assert!(
            check(|v| {
                headroom(v);
                v["local_prefill_tokens"] = 2048.into();
            })
            .is_ok()
        );
        // A move is for a prompt the harness said takes the prefill hop, and `prefetch`
        // sends it.
        assert_eq!(
            check(|v| {
                announce(v);
                v["announce_moves"] = true.into();
            }),
            Err("announce_moves needs next_turn_header".to_string())
        );
        assert_eq!(
            check(|v| {
                headroom(v);
                v["local_prefill_tokens"] = 2048.into();
                v["announce_moves"] = true.into();
            }),
            Err("announce_moves needs prefetch".to_string())
        );
        assert!(
            check(|v| {
                announce(v);
                v["next_turn_header"] = NEXT.into();
                v["announce_moves"] = true.into();
            })
            .is_ok()
        );
        assert!(check(|v| v["announce_moves"] = 1.into()).is_err());
        // A mark names the prompt of a session that has ended, goes to a decode worker's
        // pool, and is cleared with no request to carry it.
        assert_eq!(
            check(|v| {
                v["direct"] = true.into();
                v["no_retain"] = true.into();
            }),
            Err("no_retain needs session_end".to_string())
        );
        // The next turn's size alone names no such prompt.
        assert_eq!(
            check(|v| {
                announce(v);
                v["next_turn_header"] = NEXT.into();
                v["direct"] = true.into();
                v["no_retain"] = true.into();
            }),
            Err("no_retain needs session_end".to_string())
        );
        assert_eq!(
            check(|v| {
                v["session_end"] = true.into();
                v["no_retain"] = true.into();
            }),
            Err("no_retain needs direct".to_string())
        );
        assert_eq!(
            check(|v| {
                v["session_end"] = true.into();
                v["direct"] = true.into();
                v["no_retain"] = true.into();
                v["workers"][1]["pool_blocks"] = 0.into();
            }),
            Err("no_retain needs a pool (pool_blocks) on a decode worker".to_string())
        );
        assert!(
            check(|v| {
                v["session_end"] = true.into();
                v["direct"] = true.into();
                v["no_retain"] = true.into();
            })
            .is_ok()
        );
        assert!(
            check(|v| {
                announce(v);
                v["next_turn_header"] = NEXT.into();
                v["session_end"] = true.into();
                v["direct"] = true.into();
                v["no_retain"] = true.into();
            })
            .is_ok()
        );
        assert!(check(|v| v["no_retain"] = 1.into()).is_err());
        assert!(check(|v| v["end_no_retain"] = true.into()).is_err());
        // Parameter strings as a launcher passes them, on top of its own: the move layout
        // with the aim; with the aim and moves; with those and marks; with marks for ended
        // sessions alone; with the aim and one copy; and the reserve layout with marks, with
        // announcements alone, and with announcements, the aim and marks.
        let land = concat!(
            r#"{"insure":true,"prefetch":true,"prefetch_moves":true,"pool_headroom_blocks":128,"#,
            r#""waiting_ttl_ms":600000,"max_actions_per_booking":8,"max_inflight_blocks":1024,"#,
            r#""direct":true,"prefetch_over_gpu":true,"prefetch_booked":true,"#,
            r#""prefetch_queue_order":true,"release_promoted":true,"#,
            r#""announce_ttl_ms":300000,"session_end":true"#,
        );
        let reserve = concat!(
            r#"{"insure":true,"spill":true,"spill_whole_prompts":true,"high_watermark":0.9,"#,
            r#""low_watermark":0.8,"min_idle_ms":2000,"max_actions_per_booking":8,"#,
            r#""max_inflight_blocks":1024,"direct":true,"session_end":true"#,
        );
        let next = r#""next_turn_header":"x-claude-code-next-input-tokens""#;
        let arms = [
            (format!("{land},{next}}}"), (true, false, false)),
            (format!(r#"{land},{next},"announce_moves":true}}"#), (true, true, false)),
            (
                format!(r#"{land},{next},"announce_moves":true,"no_retain":true}}"#),
                (true, true, true),
            ),
            (format!(r#"{land},"no_retain":true}}"#), (false, false, true)),
            (format!(r#"{land},"announce_one_copy":true,{next}}}"#), (true, false, false)),
            (
                format!(r#"{land},"announce_one_copy":true,{next},"no_retain":true}}"#),
                (true, false, true),
            ),
            (format!(r#"{reserve},"no_retain":true}}"#), (false, false, true)),
            // The reserve layout with a headroom and announcements, without the next turn's
            // size (the twin of the string below).
            (
                format!(r#"{reserve},"pool_headroom_blocks":128,"announce_ttl_ms":300000}}"#),
                (false, false, false),
            ),
            (
                format!(r#"{reserve},"pool_headroom_blocks":128,"announce_ttl_ms":300000,{next}}}"#),
                (true, false, false),
            ),
            (
                format!(
                    r#"{reserve},"pool_headroom_blocks":128,"announce_ttl_ms":300000,{next},"no_retain":true}}"#
                ),
                (true, false, true),
            ),
        ];
        for (arm, expected) in arms {
            let mut value = parameters(1, 2831);
            value["workers"][0]["pool_blocks"] = 2696.into();
            value["local_prefill_tokens"] = 4332.into();
            value["hop_carriers"] = true.into();
            let arm: serde_json::Value = serde_json::from_str(&arm).unwrap();
            for (key, setting) in arm.as_object().unwrap() {
                value[key.as_str()] = setting.clone();
            }
            let config: Config = serde_json::from_value(value).unwrap();
            config.validate().unwrap();
            assert_eq!(
                (
                    config.next_turn_header == NEXT,
                    config.announce_moves,
                    config.no_retain
                ),
                expected
            );
        }
    }

    #[test]
    fn with_the_next_turn_parameters_off_the_next_turns_size_changes_nothing() {
        let start = Instant::now();
        // The same bookings and rounds with and without a number for the next turn, in a
        // plugin that listens to `x-dynamo-session-final` and not to the number.
        let run = |next: [Option<u64>; 3]| {
            let config = harness(1, |config| {
                config.direct = true;
                config.announce_one_copy = true;
                config.drop_grace_ms = 0;
            });
            let mut state = known(&config, 3, 6);
            for session in 1..=3 {
                state.store(D, &blocks(session, 0..4), POOL, start);
            }
            let shared = Shared {
                config,
                state: Mutex::new(state),
            };
            let mut out = Vec::new();
            let say = [
                ("tcp://d0:1", "a", 1, words("s1", CONTINUES, next[0])),
                ("tcp://d0:1", "b", 2, words("s2", CONTINUES, next[1])),
                ("tcp://p:1", "c", 3, words("s3", FINAL, next[2])),
                ("tcp://d0:1", "c", 3, words("s3", FINAL, next[2])),
            ];
            for (control, id, session, said) in say {
                let router_id = if control == "tcp://p:1" { 1 } else { 2 };
                out.push(format!(
                    "{:?}",
                    shared.book(Some(control), router_id, id, prompt(session, 4), said)
                ));
                let (envelopes, sent) = rounded(&shared);
                out.push(format!("{envelopes:?} {sent:?}"));
            }
            let state = shared.state.lock();
            let entries: Vec<(String, Aim, Option<usize>)> = state
                .announced
                .iter()
                .map(|entry| (entry.session.clone(), entry.aim, entry.heard_on))
                .collect();
            assert!(entries.iter().all(|(_, aim, on)| *aim == Aim::Unknown && *on == Some(D)));
            assert!(state.workers.iter().all(|worker| worker.marked.is_empty()));
            out.push(state.sessions(&shared.config, start).unwrap());
            out.push(format!("{entries:?}"));
            out
        };
        let plain = run([None; 3]);
        assert_eq!(run([Some(0), Some(100), Some(3)]), plain);
        assert_eq!(run([Some(8), None, Some(u64::MAX)]), plain);
        // The line as it is without the parameters, to its last field, and no action that
        // is not sent without them.
        assert!(plain.iter().any(|line| line.contains("kv.invalidate") || line.contains("Invalidate")));
        assert!(!plain.iter().any(|line| line.contains("kv.no_retain")));
        let line = &plain[plain.len() - 2];
        assert_eq!(line.rsplit(' ').nth(1), Some("copy_blocks"), "{line}");
        assert!(!line.contains("aimed_") && !line.contains("marks"), "{line}");
    }

    #[test]
    fn with_next_turn_header_an_announced_prompt_gets_its_aim_from_the_next_turns_size() {
        let start = Instant::now();
        let config = aimed(1, |_| {});
        assert_eq!(config.local_prefill_tokens, Some(8));
        let mut state = known(&config, 5, 6);
        let at = (Booked::Handoff, D);
        // At the router's threshold and above it the next turn takes the prefill hop.
        let said = tell(&mut state, &config, at, words("s1", CONTINUES, Some(8)), prompt(1, 4), start);
        assert_eq!((said.announced, said.aim), (Some((4, 4)), Aim::Hop));
        let said = tell(&mut state, &config, at, words("s2", CONTINUES, Some(7)), prompt(2, 4), start);
        assert_eq!((said.announced, said.aim), (Some((4, 4)), Aim::Local));
        // No number: as without the header.
        let said = tell(&mut state, &config, at, words("s3", CONTINUES, None), prompt(3, 4), start);
        assert_eq!((said.announced, said.aim), (Some((4, 4)), Aim::Unknown));
        let said = tell(&mut state, &config, at, words("s4", CONTINUES, Some(0)), prompt(4, 4), start);
        assert_eq!(said.aim, Aim::Local);
        // A request that says nothing of its session, or that it is over, announces
        // nothing, whatever the number.
        let said = tell(&mut state, &config, at, words("s5", None, Some(100)), prompt(5, 4), start);
        assert_eq!(said, Said::default());
        let aims: Vec<(Aim, Option<usize>)> =
            state.announced.iter().map(|entry| (entry.aim, entry.heard_on)).collect();
        assert_eq!(
            aims,
            vec![
                (Aim::Hop, Some(D)),
                (Aim::Local, Some(D)),
                (Aim::Unknown, Some(D)),
                (Aim::Local, Some(D)),
            ]
        );
        let heard = &state.heard;
        assert_eq!((heard.aimed_hop, heard.aimed_local, heard.unaimed), (1, 2, 1));
        // Kept are the two that a prefill pool may be asked for.
        assert_eq!(kept(&state, start), [blocks(1, 0..4), blocks(3, 0..4)].concat());
        // Without the parameter the number is not listened to.
        let off = harness(1, |_| {});
        let mut state = known(&off, 1, 6);
        let said = tell(&mut state, &off, at, words("s1", CONTINUES, Some(0)), prompt(1, 4), start);
        assert_eq!((said.announced, said.aim), (Some((4, 4)), Aim::Unknown));
        assert_eq!(kept(&state, start), blocks(1, 0..4));
        let heard = &state.heard;
        assert_eq!(heard.aimed_hop + heard.aimed_local + heard.unaimed, 0);
    }

    #[test]
    fn the_next_turns_size_is_one_whole_number_or_nothing() {
        let values = |values: &[&str]| -> Vec<String> {
            values.iter().map(|value| value.to_string()).collect()
        };
        let one = |value: &str| values(&[value]);
        assert_eq!(next_turn_tokens(Some(&one("4332"))), Some(4332));
        assert_eq!(next_turn_tokens(Some(&one(" 12 "))), Some(12));
        assert_eq!(next_turn_tokens(Some(&one("0"))), Some(0));
        for value in ["", "many", "-1", "+4332", "+0", "1.5", "1e3", "0x10", "18446744073709551616"] {
            assert_eq!(next_turn_tokens(Some(&one(value))), None, "{value}");
        }
        // Said twice, it is not known which one holds.
        assert_eq!(next_turn_tokens(Some(&values(&["1", "1"]))), None);
        assert_eq!(next_turn_tokens(Some(&values(&[]))), None);
        assert_eq!(next_turn_tokens(None), None);
    }

    #[test]
    fn a_prompt_whose_next_turn_stays_on_the_decode_worker_is_not_sent_for() {
        let start = Instant::now();
        // The decode pool holds four blocks of each of two sessions and the prefill pool is
        // empty. Session 1's next turn is large, session 2's is small.
        let sent = |config: &Config| {
            let mut state = known(config, 2, 6);
            for session in 1..=2 {
                state.store(D, &blocks(session, 0..4), POOL, start);
            }
            let at = (Booked::Handoff, D);
            tell(&mut state, config, at, words("s1", CONTINUES, Some(100)), prompt(1, 4), start);
            tell(&mut state, config, at, words("s2", CONTINUES, Some(4)), prompt(2, 4), start);
            let (mut budget, mut actions) = (4, Transfers::new());
            state.prefetches(config, D, &mut budget, start, &mut actions);
            // No room is made for it in the prefill pool either.
            state.make_room(config, P, &mut budget, start, &mut actions);
            (state, actions)
        };
        let config = aimed(1, |_| {});
        let (state, actions) = sent(&config);
        assert_eq!(actions, vec![(Kind::Prefetch, P, blocks(1, 0..4))]);
        assert_eq!(state.heard.sent_blocks, 4);
        assert_eq!(kept(&state, start), blocks(1, 0..4));
        // It is remembered, and counted apart from the kept ones.
        let line = state.sessions(&config, start).unwrap();
        assert!(line.starts_with("live 2 kept_blocks 4 "), "{line}");
        assert!(
            line.ends_with(
                " | aimed_hop 1 aimed_local 1 unaimed 0 local 1 local_blocks 4 \
                 local_in_prefill_pools 0 local_in_decode_pools 4 moved_blocks 0 marks 0 \
                 marked_blocks 0 cleared_blocks 0 marked_on_bookings 0 repeated_clears 0 \
                 mark_frames 0 refused_mark_frames 0"
            ),
            "{line}"
        );
        // Without `next_turn_header` the next turn's size is not known: both are sent for.
        let (state, actions) = sent(&harness(1, |_| {}));
        assert_eq!(
            actions,
            vec![(Kind::Prefetch, P, [blocks(1, 0..4), blocks(2, 0..4)].concat())]
        );
        assert_eq!(state.heard.sent_blocks, 8);
    }

    #[test]
    fn the_prefill_pool_gives_up_a_local_prompt_before_any_kept_one() {
        let start = Instant::now();
        // The prefill pool of ten holds four blocks of each of two announced sessions, the
        // decode pool four blocks of a third whose request starts waiting: two slots are
        // short. Session 1 was announced first; session 2's next turn is small.
        let dropped = |config: &Config| {
            let mut state = known(config, 3, 6);
            state.store(P, &blocks(1, 0..4), POOL, start);
            state.store(P, &blocks(2, 0..4), POOL, start);
            state.store(D, &blocks(3, 0..4), POOL, start);
            let at = (Booked::Handoff, D);
            tell(&mut state, config, at, words("s1", CONTINUES, Some(100)), prompt(1, 4), start);
            tell(&mut state, config, at, words("s2", CONTINUES, Some(4)), prompt(2, 4), start);
            let chain = state.chain(config, prompt(3, 4));
            state.wait("c", chain, start);
            let (mut budget, mut actions) = (4, Transfers::new());
            state.make_room(config, P, &mut budget, start, &mut actions);
            (actions, state.heard.displaced_blocks)
        };
        // With the aim, session 2's blocks are blocks nobody asked the pool to keep: they
        // go first, oldest first, and no announced block is displaced.
        assert_eq!(
            dropped(&aimed(1, |_| {})),
            (vec![(Kind::Invalidate, P, vec![200, 201])], 0)
        );
        // Without the header both are kept and the newer announcement gives way, the tail first.
        assert_eq!(
            dropped(&harness(1, |_| {})),
            (vec![(Kind::Invalidate, P, vec![203, 202])], 2)
        );
    }

    #[test]
    fn announce_one_copy_leaves_the_decode_copy_of_a_local_prompt() {
        let start = Instant::now();
        // Two announced sessions, each with two blocks in the prefill pool and four in the
        // decode pool. Session 2 was announced last and is the one the prefill pool would
        // give up first, so its second copies stay in any case. Session 1's next turn is
        // `next` tokens long.
        let dropped = |next: Option<u64>| {
            let config = aimed(1, |config| config.announce_one_copy = true);
            let mut state = known(&config, 2, 6);
            for session in 1..=2 {
                state.store(P, &blocks(session, 0..2), POOL, start);
                state.store(D, &blocks(session, 0..4), POOL, start);
            }
            let at = (Booked::Handoff, D);
            tell(&mut state, &config, at, words("s1", CONTINUES, next), prompt(1, 4), start);
            tell(&mut state, &config, at, words("s2", CONTINUES, Some(100)), prompt(2, 4), start);
            let (mut budget, mut actions) = (4, Transfers::new());
            state.drops(&config, D, &mut budget, start, &mut actions);
            (actions, state.heard.copy_blocks)
        };
        // A prefill hop ahead, or nothing known: the second copies go, as without the header.
        let copies: Transfers = vec![(Kind::Invalidate, D, vec![100, 101])];
        assert_eq!(dropped(Some(100)), (copies.clone(), 2));
        assert_eq!(dropped(None), (copies, 2));
        // The next turn stays on the decode worker: its copy there is left alone.
        assert_eq!(dropped(Some(4)), (Transfers::new(), 0));
    }

    #[test]
    fn a_local_prompt_is_released_by_the_turn_that_continues_it_or_expires() {
        let start = Instant::now();
        let config = aimed(1, |_| {});
        let mut state = known(&config, 2, 8);
        let at = (Booked::Decode, D);
        tell(&mut state, &config, at, words("s1", CONTINUES, Some(0)), prompt(1, 4), start);
        tell(&mut state, &config, at, words("s2", CONTINUES, Some(0)), prompt(2, 4), start);
        assert!(state.announced.iter().all(|entry| entry.local() && entry.live()));
        // Session 1's next turn comes, on its decode worker as its harness said, and this
        // time a large turn is ahead: the longer prompt takes the place of the local one.
        let later = start + secs(40);
        let said = tell(&mut state, &config, at, words("s1", CONTINUES, Some(100)), prompt(1, 5), later);
        assert_eq!((said.announced, said.aim), (Some((5, 5)), Aim::Hop));
        assert_eq!(state.heard.replaced, 1);
        assert_eq!(kept(&state, later), blocks(1, 0..5));
        // The hint that never comes true: session 2's next turn does not come, and its
        // prompt is forgotten after `announce_ttl_ms` like any announcement.
        state.expire(&config, start + secs(299));
        assert_eq!(state.announced.len(), 2);
        state.expire(&config, start + secs(300));
        let sessions: Vec<&str> = state.announced.iter().map(|e| e.session.as_str()).collect();
        assert_eq!(sessions, vec!["s1"]);
        assert_eq!(state.heard.expired, 1);
    }

    #[test]
    fn with_announce_moves_a_prompt_with_a_prefill_hop_ahead_is_moved_after_the_grace() {
        let start = Instant::now();
        // The decode pool holds three blocks of each of three sessions, which bookings
        // have just covered. Session 1's next turn is large, of session 2's nothing is
        // known, session 3's is small.
        let told = |config: &Config| {
            let mut state = known(config, 3, 6);
            for (session, next) in [(1, Some(100)), (2, None), (3, Some(0))] {
                state.store(D, &blocks(session, 0..3), POOL, start);
                let name = format!("s{session}");
                let chain = state.chain(config, prompt(session, 3));
                state.touch_for(&chain, owner(Some(name.as_str())), start);
                let said = words(&name, CONTINUES, next);
                tell(&mut state, config, (Booked::Decode, D), said, prompt(session, 3), start);
            }
            state
        };
        let sent = |state: &mut State, config: &Config, now: Instant| {
            let (mut budget, mut actions) = (4, Transfers::new());
            state.prefetches(config, D, &mut budget, now, &mut actions);
            actions
        };
        let config = aimed(1, |config| config.announce_moves = true);
        let mut state = told(&config);
        // Within the grace the turn that announced session 1's prompt may still be reading
        // it from the decode pool: it is not moved. A copy takes nothing away, so session
        // 2's prompt is copied at once, as without `announce_moves`. Session 3's is not sent for.
        assert_eq!(
            sent(&mut state, &config, start + secs(1)),
            vec![(Kind::Prefetch, P, blocks(2, 0..3))]
        );
        assert!(state.harness_moved.is_empty());
        // After it, session 1's prompt is moved.
        let moved: Transfers = vec![(Kind::Move, P, blocks(1, 0..3))];
        assert_eq!(sent(&mut state, &config, start + secs(5)), moved);
        assert_eq!(state.harness_moved, blocks(1, 0..3));
        assert_eq!((state.heard.sent_blocks, state.heard.moved_blocks), (6, 3));
        assert!(sent(&mut state, &config, start + secs(6)).is_empty());
        // A worker that does not confirm: the move expires after `transfer_timeout_ms` and
        // is planned again.
        state.expire(&config, start + secs(36));
        assert_eq!(state.counters.expired_blocks, 6);
        assert_eq!(
            sent(&mut state, &config, start + secs(36)),
            vec![
                (Kind::Move, P, blocks(1, 0..3)),
                (Kind::Prefetch, P, blocks(2, 0..3)),
            ]
        );
        // A worker that does: the decode pool drops the blocks, the prefill pool reports
        // them, and the prompt is kept there, in one copy.
        let now = start + secs(37);
        state.removed(D, &blocks(1, 0..3), POOL, now);
        state.store(P, &blocks(1, 0..3), POOL, now);
        assert_eq!(state.pooled(&config, &blocks(1, 0..3)), (3, 0, 0));
        let line = state.sessions(&config, now).unwrap();
        assert!(line.contains(" moved_blocks 6 "), "{line}");
        // Without the parameter both are copied, in one action, with no wait.
        let config = aimed(1, |_| {});
        let mut state = told(&config);
        assert_eq!(
            sent(&mut state, &config, start + secs(1)),
            vec![(Kind::Prefetch, P, [blocks(1, 0..3), blocks(2, 0..3)].concat())]
        );
        assert_eq!(state.heard.moved_blocks, 0);
        // With no grace the move goes in the first round.
        let config = aimed(1, |config| {
            config.announce_moves = true;
            config.drop_grace_ms = 0;
        });
        let mut state = told(&config);
        assert_eq!(
            sent(&mut state, &config, start),
            vec![
                (Kind::Move, P, blocks(1, 0..3)),
                (Kind::Prefetch, P, blocks(2, 0..3)),
            ]
        );
    }

    #[test]
    fn a_moved_announced_block_that_gives_way_to_a_request_is_a_last_copy() {
        let start = Instant::now();
        // The pool is full: session 1's announced prompt was moved into the prefill pool of
        // ten, which holds nothing else, and a request with an eight-block prefix in the
        // decode pool starts waiting. Two announced blocks give way, the tail first, and
        // no decode pool holds them: the price of one copy, which the counters show.
        let config = aimed(1, |config| config.announce_moves = true);
        let mut state = known(&config, 3, 8);
        state.store(P, &blocks(1, 0..4), POOL, start);
        state.store(D, &blocks(3, 0..8), POOL, start);
        let said = words("s1", CONTINUES, Some(100));
        tell(&mut state, &config, (Booked::Handoff, D), said, prompt(1, 4), start);
        let chain = state.chain(&config, prompt(3, 8));
        state.wait("c", chain, start);
        let (mut budget, mut actions) = (4, Transfers::new());
        state.make_room(&config, P, &mut budget, start, &mut actions);
        assert_eq!(actions, vec![(Kind::Invalidate, P, vec![103, 102])]);
        assert_eq!((state.heard.displaced_blocks, state.heard.displaced_last_copies), (2, 2));
        // The request's own prefix is still served: it is sent into the six free slots.
        state.prefetches(&config, D, &mut budget, start, &mut actions);
        assert_eq!(actions[1], (Kind::Prefetch, P, blocks(3, 0..6)));
    }

    /// The envelope of `the_envelope_of_marks_is_the_one_kvcr_parses`, in hex. KVCR's own
    /// decoder, parser and dispatcher at the head of its pull request 196 (3aefcfc) take
    /// these bytes as two `kv.no_retain` actions, and its MessagePack encoder gives the same
    /// bytes for the same envelope. The check is a script kept outside this repository: it
    /// reads this constant.
    const GOLDEN_MARKS: &str = "\
        83b070726f746f636f6c5f76657273696f6ea3302e31aa6d6573736167655f6964bf6b7663722d706565722d\
        66657463682d313736353332343830303030302d37a7616374696f6e739284a9616374696f6e5f6964a26131\
        ab616374696f6e5f74797065ac6b762e6e6f5f72657461696eae616374696f6e5f76657273696f6ea3312e30\
        a77061796c6f616482ac626c6f636b5f6861736865739307ccc8cd1234a96e6f5f72657461696ec284a96163\
        74696f6e5f6964a26132ab616374696f6e5f74797065ac6b762e6e6f5f72657461696eae616374696f6e5f76\
        657273696f6ea3312e30a77061796c6f616482ac626c6f636b5f686173686573dc0012010203040506070809\
        0a0b0c0d0e0f10ce12345678cffffffffffffffffba96e6f5f72657461696ec3";

    #[test]
    fn the_envelope_of_marks_is_the_one_kvcr_parses() {
        // Marks to clear and marks to set, hashes of every width and a list too long for
        // the short form of an array.
        let mut set: Vec<u64> = (1..=16).collect();
        set.extend([0x1234_5678, u64::MAX - 4]);
        let marks = Marks {
            clear: vec![7, 200, 0x1234],
            set,
        };
        let envelope = mark_envelope("kvcr-peer-fetch-1765324800000-7", &marks);
        let hex: String = envelope.iter().map(|byte| format!("{byte:02x}")).collect();
        assert_eq!(hex, GOLDEN_MARKS.replace(char::is_whitespace, ""));
        // Only marks to set: one action, numbered a1, and the boolean is `true`.
        let only = Marks {
            clear: Vec::new(),
            set: vec![9],
        };
        let envelope = mark_envelope("m", &only);
        let text = String::from_utf8_lossy(&envelope);
        assert_eq!(text.matches("kv.no_retain").count(), 1);
        assert!(text.contains("a1") && !text.contains("a2"));
        assert_eq!(envelope.last(), Some(&0xc3));
        assert!(!text.contains("control_endpoint"));
    }

    #[test]
    fn with_no_retain_a_final_requests_decode_booking_carries_the_mark() {
        // Session 1's first four blocks are in the decode pool. Its last turn, six blocks,
        // is prefilled on its decode worker with no prefill hop.
        let config = marking(1, |_| {});
        let mut state = known(&config, 1, 6);
        state.store(D, &blocks(1, 0..4), POOL, Instant::now());
        let shared = Shared {
            config,
            state: Mutex::new(state),
        };
        let last = words("s1", FINAL, None);
        let actions = shared.book(Some("tcp://d0:1"), 2, "last", prompt(1, 6), last);
        // The booking itself tells the worker not to store the prompt, also with `direct`:
        // the worker stores the turn less than a second later, before a round would come.
        // The whole known prompt is named, the blocks the pool holds included: a mark
        // removes nothing.
        assert_eq!(marks_of(&actions), vec![(true, blocks(1, 0..6))]);
        assert_eq!(actions.len(), 1);
        {
            let state = shared.state.lock();
            assert_eq!(marked(&state, D), blocks(1, 0..6));
            assert!(state.workers[P].marked.is_empty());
            let heard = &state.heard;
            assert_eq!((heard.marked_blocks, heard.marked_on_bookings), (6, 6));
            // A mark is no transfer: nothing is in flight for it.
            assert!(state.transfers.is_empty());
        }
        // The round that follows has nothing to add: the mark is set, and the blocks are
        // not dropped while the request may still be reading them.
        let (envelopes, sent) = rounded(&shared);
        assert!(envelopes.is_empty() && sent.is_empty());
        // After the grace `session_end` drops what the pool holds, marked or not.
        age(&mut shared.state.lock(), secs(5));
        let (envelopes, sent) = rounded(&shared);
        assert_eq!(sent, vec![(D, vec![(Kind::Invalidate, D, vec![103, 102, 101, 100])])]);
        assert_eq!(envelopes.len(), 1);
        let state = shared.state.lock();
        assert_eq!(marked(&state, D), blocks(1, 0..6));
        let line = state.sessions(&shared.config, Instant::now()).unwrap();
        assert!(
            line.contains(
                " marks 6 marked_blocks 6 cleared_blocks 0 marked_on_bookings 6 repeated_clears 0 \
                 mark_frames 0 "
            ),
            "{line}"
        );
    }

    #[test]
    fn after_a_prefill_hop_the_mark_rides_on_the_handoff_or_in_the_next_round() {
        // Session 1's last turn takes the prefill hop. `carriers` says whether the decode
        // workers act on a hint that a handed-off request carries.
        let ended = |carriers: bool| {
            let config = marking(1, |config| config.hop_carriers = carriers);
            let state = known(&config, 1, 6);
            let shared = Shared {
                config,
                state: Mutex::new(state),
            };
            let last = words("s1", FINAL, None);
            // Nothing is marked at the prefill booking: the session has not ended.
            let actions = shared.book(Some("tcp://p:1"), 1, "last", prompt(1, 6), last);
            assert!(marks_of(&actions).is_empty());
            assert!(shared.state.lock().workers.iter().all(|worker| worker.marked.is_empty()));
            let actions = shared.book(Some("tcp://d0:1"), 2, "last", prompt(1, 6), last);
            (shared, actions)
        };
        // The handoff carries it: at this booking the whole prompt is known.
        let (shared, actions) = ended(true);
        assert_eq!(marks_of(&actions), vec![(true, blocks(1, 0..6))]);
        let (envelopes, _) = rounded(&shared);
        assert!(envelopes.is_empty());
        assert_eq!(shared.state.lock().heard.marked_on_bookings, 6);
        // A handoff that carries nothing: the next round sends the mark to the decode
        // worker, in an envelope of its own.
        let (shared, actions) = ended(false);
        assert!(actions.is_empty());
        assert!(shared.state.lock().workers[D].marked.is_empty());
        let (envelopes, sent) = rounded(&shared);
        let expected = Marks {
            clear: Vec::new(),
            set: blocks(1, 0..6),
        };
        assert_eq!(envelopes, vec![(D, mark_envelope("kvcr-peer-fetch-7-1", &expected))]);
        assert!(sent.is_empty());
        let state = shared.state.lock();
        assert_eq!(marked(&state, D), blocks(1, 0..6));
        let heard = &state.heard;
        assert_eq!((heard.marked_blocks, heard.marked_on_bookings, heard.mark_frames), (6, 0, 1));
        // The envelope of marks is not counted as one of transfers.
        assert_eq!(state.counters.direct_frames, 0);
    }

    #[test]
    fn a_mark_is_cleared_when_its_session_sends_again_and_after_the_linger() {
        let config = marking(1, |_| {});
        let ended = || {
            let state = known(&config, 1, 8);
            let shared = Shared {
                config: config.clone(),
                state: Mutex::new(state),
            };
            let last = words("s1", FINAL, None);
            shared.book(Some("tcp://d0:1"), 2, "last", prompt(1, 6), last);
            assert_eq!(marked(&shared.state.lock(), D), blocks(1, 0..6));
            shared
        };
        // A stream that continues after it said it was over: its next booking on the
        // worker carries the clearing, before the worker stores that turn.
        let shared = ended();
        let again = words("s1", None, None);
        let actions = shared.book(Some("tcp://d0:1"), 2, "again", prompt(1, 8), again);
        assert_eq!(marks_of(&actions), vec![(false, blocks(1, 0..6))]);
        {
            let state = shared.state.lock();
            assert!(state.workers[D].marked.is_empty());
            assert_eq!((state.heard.revived, state.heard.cleared_blocks), (1, 6));
        }
        // Nothing confirms a mark, and one that stays keeps its block out of the pool for
        // good. So what a booking cleared is said once more by direct frame, in case the
        // request never reached the worker. Not while the mark itself, which left on a
        // request a moment ago, may still be on its way: the frame could overtake it. Once
        // it has had `MARK_SETTLE`, in the next round whose envelope the socket takes, and
        // then no more.
        let expected = Marks {
            clear: blocks(1, 0..6),
            set: Vec::new(),
        };
        assert!(rounded(&shared).0.is_empty());
        settle(&mut shared.state.lock(), MARK_SETTLE);
        assert!(shared.round(7, &mut |_, _| false).is_empty());
        assert_eq!(shared.state.lock().heard.repeated_clears, 0);
        let (envelopes, _) = rounded(&shared);
        assert_eq!(envelopes, vec![(D, mark_envelope("kvcr-peer-fetch-7-2", &expected))]);
        assert!(rounded(&shared).0.is_empty());
        {
            let state = shared.state.lock();
            let heard = &state.heard;
            assert_eq!((heard.repeated_clears, heard.cleared_blocks, heard.mark_frames), (6, 6, 1));
            assert!(state.workers[D].said_again.is_empty());
        }
        // If it comes back through the prefill worker, the next round clears the mark on
        // the decode worker, long before the handoff.
        let shared = ended();
        let actions = shared.book(Some("tcp://p:1"), 1, "again", prompt(1, 8), again);
        assert!(marks_of(&actions).is_empty());
        let (envelopes, _) = rounded(&shared);
        assert_eq!(envelopes, vec![(D, mark_envelope("kvcr-peer-fetch-7-1", &expected))]);
        assert!(shared.state.lock().workers[D].marked.is_empty());
        // That clearing went by frame a moment after the mark had left on a request, and
        // may have overtaken it: it is said once more when the mark has had its time.
        assert!(rounded(&shared).0.is_empty());
        settle(&mut shared.state.lock(), MARK_SETTLE);
        let (envelopes, _) = rounded(&shared);
        assert_eq!(envelopes, vec![(D, mark_envelope("kvcr-peer-fetch-7-2", &expected))]);
        assert!(rounded(&shared).0.is_empty());
        assert_eq!(shared.state.lock().heard.repeated_clears, 6);
        // A session that stays over: the ended prompt is forgotten after the linger, and
        // with it the worker's marks, which KVCR would otherwise keep for good.
        let shared = ended();
        age(&mut shared.state.lock(), ENDED_LINGER - secs(1));
        settle(&mut shared.state.lock(), ENDED_LINGER - secs(1));
        assert!(rounded(&shared).0.is_empty());
        age(&mut shared.state.lock(), secs(1));
        let (envelopes, _) = rounded(&shared);
        assert_eq!(envelopes, vec![(D, mark_envelope("kvcr-peer-fetch-7-1", &expected))]);
        let state = shared.state.lock();
        assert!(state.workers[D].marked.is_empty() && state.announced.is_empty());
        // That mark had long arrived: its clearing is said once.
        assert!(state.workers[D].said_again.is_empty() && state.workers[D].rode.is_empty());
    }

    #[test]
    fn a_block_two_sessions_have_booked_is_not_marked_and_a_mark_on_it_is_cleared() {
        // Sessions 1 and 2 start with the same two blocks, a system prompt, and then go
        // their own ways (`forked`).
        let config = marking(1, |_| {});
        let mut state = known(&config, 1, 6);
        let other = forked(&mut state, 2, 6);
        let shared = Shared {
            config,
            state: Mutex::new(state),
        };
        // Session 2 has been booked before session 1 ends: the two blocks are shared and
        // session 1's end marks only its own four.
        let at = Some("tcp://d0:1");
        shared.book(at, 2, "b", other.clone(), words("s2", None, None));
        let actions = shared.book(at, 2, "a", prompt(1, 6), words("s1", FINAL, None));
        assert_eq!(marks_of(&actions), vec![(true, blocks(1, 2..6))]);
        assert_eq!(marked(&shared.state.lock(), D), blocks(1, 2..6));

        // The other order: session 1 ends before the plugin has seen a booking of session
        // 2, so all six blocks are marked. Session 2's first booking makes two of them
        // shared, and the same booking tells the worker that it may store them again.
        let mut state = known(&shared.config, 1, 6);
        let other = forked(&mut state, 2, 6);
        let shared = Shared {
            config: shared.config.clone(),
            state: Mutex::new(state),
        };
        let actions = shared.book(at, 2, "a", prompt(1, 6), words("s1", FINAL, None));
        assert_eq!(marks_of(&actions), vec![(true, blocks(1, 0..6))]);
        let actions = shared.book(at, 2, "b", other, words("s2", None, None));
        assert_eq!(marks_of(&actions), vec![(false, blocks(1, 0..2))]);
        assert_eq!(marked(&shared.state.lock(), D), blocks(1, 2..6));
        // A request without a session that covers a marked block does the same.
        let actions = shared.book(at, 2, "c", prompt(1, 3), None);
        assert_eq!(marks_of(&actions), vec![(false, vec![102])]);
        assert_eq!(marked(&shared.state.lock(), D), blocks(1, 3..6));
    }

    #[test]
    fn a_block_that_a_request_needs_or_an_announced_prompt_keeps_is_not_marked() {
        let start = Instant::now();
        let config = marking(1, |_| {});
        // Session 1 has ended on the decode worker; all eight blocks of its prompt are
        // known. What is marked, given who else asks for some of them.
        let wanted = |asks: &dyn Fn(&mut State)| {
            let mut state = known(&config, 1, 8);
            tell(&mut state, &config, (Booked::Handoff, D), words("s1", FINAL, None), prompt(1, 8), start);
            asks(&mut state);
            let mut wanted: Vec<u64> = state.unwanted(&config, D).into_iter().collect();
            wanted.sort_unstable();
            wanted
        };
        assert_eq!(wanted(&|_| {}), blocks(1, 0..8));
        // A request that waits for its prefill hop needs the first three.
        assert_eq!(
            wanted(&|state| state.wait("w", blocks(1, 0..3), start)),
            blocks(1, 3..8)
        );
        // A request in its prefill hop needs the first five.
        assert_eq!(
            wanted(&|state| state.hop_started("h", &blocks(1, 0..5))),
            blocks(1, 5..8)
        );
        // Another session's announced prompt names the first four, whatever is known of
        // its next turn: also one that stays on the decode worker has a later turn that
        // may ask a pool for it.
        for next in [Some(100), None, Some(0)] {
            let announce = |state: &mut State| {
                let said = words("other", CONTINUES, next);
                tell(state, &config, (Booked::Handoff, D), said, prompt(1, 4), start);
            };
            assert_eq!(wanted(&announce), blocks(1, 4..8));
        }
        // Nothing is marked on a worker the prompt was not heard at, or on one with no
        // pool.
        let state = {
            let mut state = known(&config, 1, 8);
            tell(&mut state, &config, (Booked::Handoff, D), words("s1", FINAL, None), prompt(1, 8), start);
            state
        };
        assert!(state.unwanted(&config, P).is_empty());
        let mut bare = config.clone();
        bare.workers[D].pool_blocks = 0;
        assert!(state.unwanted(&bare, D).is_empty());
    }

    #[test]
    fn a_prompt_whose_next_turn_stays_on_the_decode_worker_is_not_marked() {
        let config = marking(1, |_| {});
        let state = known(&config, 1, 8);
        let shared = Shared {
            config,
            state: Mutex::new(state),
        };
        let at = Some("tcp://d0:1");
        // A turn whose harness says that the next turn is small. The next turn will read
        // the decode worker's GPU and no pool, but the turn after it may be a large one,
        // and vLLM offers a block to its KVCR tier only when it writes the block into its
        // host tier: a deposit that was refused is not made again while the host tier
        // still has the block. So the decode pool keeps taking the prompt, and only an
        // ended session's prompt is marked.
        let actions = shared.book(at, 2, "t1", prompt(1, 4), words("s1", CONTINUES, Some(0)));
        assert!(marks_of(&actions).is_empty());
        let actions = shared.book(at, 2, "t2", prompt(1, 6), words("s1", CONTINUES, Some(100)));
        assert!(marks_of(&actions).is_empty());
        assert!(rounded(&shared).0.is_empty());
        {
            let state = shared.state.lock();
            assert!(state.workers[D].marked.is_empty());
            assert_eq!((state.heard.aimed_local, state.heard.aimed_hop), (1, 1));
        }
        // The session's end is marked.
        let actions = shared.book(at, 2, "t3", prompt(1, 8), words("s1", FINAL, None));
        assert_eq!(marks_of(&actions), vec![(true, blocks(1, 0..8))]);
    }

    #[test]
    fn a_turn_that_takes_the_hop_although_its_harness_said_it_would_not_is_served() {
        // The harness was wrong, or the decode worker lost the prompt: session 1's next
        // turn, said to be small, is expected to take the prefill hop. Its prefix is in
        // the decode pool.
        let config = aimed(1, |config| {
            config.direct = true;
            config.prefetch_moves = true;
        });
        let mut state = known(&config, 1, 6);
        state.store(D, &blocks(1, 0..4), POOL, Instant::now());
        let shared = Shared {
            config,
            state: Mutex::new(state),
        };
        let at = Some("tcp://d0:1");
        shared.book(at, 2, "t1", prompt(1, 4), words("s1", CONTINUES, Some(0)));
        // Nothing is sent for the prompt while it is only announced.
        assert!(rounded(&shared).1.is_empty());
        assert_eq!(shared.state.lock().heard.sent_blocks, 0);
        // The request arrives and will take the hop: it is here like any other, and the
        // round moves its prefix to the prefill pool. The turn costs what it costs
        // without harness information, and no more.
        let next = prompt(1, 6);
        shared.state.lock().credit(&shared.config, &query("t2", 2, &next, 0), Instant::now());
        assert_eq!(shared.state.lock().waiting.len(), 1);
        let (_, sent) = rounded(&shared);
        assert_eq!(sent, vec![(D, vec![(Kind::Move, P, blocks(1, 0..4))])]);
        // Its prefill booking leaves the announcement in place, as for any prompt, and
        // its decode booking releases it.
        shared.book(Some("tcp://p:1"), 1, "t2", prompt(1, 6), words("s1", CONTINUES, Some(100)));
        assert!(shared.state.lock().announced[0].hopping);
        shared.book(at, 2, "t2", prompt(1, 6), words("s1", CONTINUES, Some(100)));
        let state = shared.state.lock();
        assert_eq!(state.heard.replaced, 1);
        assert_eq!(state.announced[0].aim, Aim::Hop);
    }

    #[test]
    fn marks_that_a_socket_refuses_are_planned_again_and_none_go_to_a_closed_one() {
        let config = marking(1, |_| {});
        let state = known(&config, 1, 6);
        let shared = Shared {
            config,
            state: Mutex::new(state),
        };
        // An ended prompt whose handoff carried nothing: the round has six marks to send.
        shared.book(Some("tcp://p:1"), 1, "last", prompt(1, 6), words("s1", FINAL, None));
        shared.book(Some("tcp://d0:1"), 2, "last", prompt(1, 6), words("s1", FINAL, None));
        // The worker's socket refuses the envelope: nothing counts as told.
        let mut tries = 0;
        shared.round(7, &mut |_, _| {
            tries += 1;
            false
        });
        assert_eq!(tries, 1);
        {
            let state = shared.state.lock();
            assert!(state.workers[D].marked.is_empty());
            let heard = &state.heard;
            assert_eq!((heard.marked_blocks, heard.mark_frames, heard.refused_mark_frames), (0, 0, 1));
            // A refused envelope of marks is not a refused envelope of transfers.
            assert_eq!(state.counters.refused_sends, 0);
        }
        // A worker whose socket is known to take no envelope is sent none.
        shared.reach(&[true, false]);
        assert!(rounded(&shared).0.is_empty());
        // Once it takes envelopes again, the same marks go out.
        shared.reach(&[true, true]);
        let (envelopes, _) = rounded(&shared);
        let expected = Marks {
            clear: Vec::new(),
            set: blocks(1, 0..6),
        };
        assert_eq!(envelopes, vec![(D, mark_envelope("kvcr-peer-fetch-7-2", &expected))]);
        let state = shared.state.lock();
        assert_eq!(marked(&state, D), blocks(1, 0..6));
        assert_eq!((state.heard.marked_blocks, state.heard.mark_frames), (6, 1));
    }

    #[test]
    fn blocks_learned_after_the_booking_are_marked_in_the_next_round() {
        // A final turn prefilled on its decode worker: at its only booking the plugin
        // knows the first four blocks of its six. The worker's stores teach the other two.
        let config = marking(1, |_| {});
        let state = known(&config, 1, 4);
        let shared = Shared {
            config,
            state: Mutex::new(state),
        };
        let last = words("s1", FINAL, None);
        let actions = shared.book(Some("tcp://d0:1"), 2, "last", prompt(1, 6), last);
        assert_eq!(marks_of(&actions), vec![(true, blocks(1, 0..4))]);
        {
            let mut state = shared.state.lock();
            state.children.insert((Some(103), 1004), 104);
            state.children.insert((Some(104), 1005), 105);
        }
        // The round marks them. Whether that is before the worker deposits them is a race
        // the plugin cannot close: `session_end` drops what got through.
        let (envelopes, _) = rounded(&shared);
        let expected = Marks {
            clear: Vec::new(),
            set: vec![104, 105],
        };
        assert_eq!(envelopes, vec![(D, mark_envelope("kvcr-peer-fetch-7-1", &expected))]);
        assert_eq!(marked(&shared.state.lock(), D), blocks(1, 0..6));
    }

    #[test]
    fn at_most_max_marked_blocks_are_marked_on_a_worker_and_an_envelope_is_bounded() {
        let start = Instant::now();
        let config = marking(1, |config| config.max_prefix_blocks = 1 << 17);
        let mut state = State::new(config.workers.len());
        // One ended prompt of more blocks than a worker may be told not to store.
        let len = MAX_MARKED as u64 + 100;
        let mut parent = None;
        for i in 0..len {
            state.children.insert((parent, 1_000_000 + i), 2_000_000 + i);
            parent = Some(2_000_000 + i);
        }
        let prompt: Vec<u64> = (0..len).map(|i| 1_000_000 + i).collect();
        tell(&mut state, &config, (Booked::Handoff, D), words("s1", FINAL, None), prompt, start);
        // One call names what one envelope may hold, lowest hash first.
        let marks = state.remark(&config, D);
        assert_eq!(marks.set.len(), MAX_ENVELOPE_BLOCKS);
        assert_eq!(marks.set[0], 2_000_000);
        let mut rounds = 1;
        while !state.remark(&config, D).is_empty() {
            rounds += 1;
        }
        assert_eq!(rounds, MAX_MARKED / MAX_ENVELOPE_BLOCKS);
        assert_eq!(state.workers[D].marked.len(), MAX_MARKED);
        // When the prompt is forgotten everything is cleared again, an envelope at a time.
        age(&mut state, ENDED_LINGER);
        state.expire(&config, Instant::now());
        let marks = state.remark(&config, D);
        assert_eq!((marks.clear.len(), marks.set.len()), (MAX_ENVELOPE_BLOCKS, 0));
        while !state.remark(&config, D).is_empty() {}
        assert!(state.workers[D].marked.is_empty());
        assert_eq!(state.heard.cleared_blocks, MAX_MARKED as u64);
    }

    #[test]
    fn without_no_retain_nothing_is_marked() {
        // The bookings of the tests above, in a plugin that listens to everything else.
        let config = aimed(1, |config| {
            config.direct = true;
            config.announce_moves = true;
            config.hop_carriers = true;
        });
        let state = known(&config, 2, 8);
        let shared = Shared {
            config,
            state: Mutex::new(state),
        };
        let at = Some("tcp://d0:1");
        let mut actions = shared.book(at, 2, "t1", prompt(1, 4), words("s1", CONTINUES, Some(0)));
        actions.extend(shared.book(at, 2, "t2", prompt(1, 6), words("s1", FINAL, None)));
        actions.extend(shared.book(Some("tcp://p:1"), 1, "u", prompt(2, 6), words("s2", FINAL, None)));
        actions.extend(shared.book(at, 2, "u", prompt(2, 6), words("s2", FINAL, None)));
        assert!(marks_of(&actions).is_empty());
        let (envelopes, _) = rounded(&shared);
        for (_, envelope) in &envelopes {
            assert!(!String::from_utf8_lossy(envelope).contains("kv.no_retain"));
        }
        let mut state = shared.state.lock();
        assert!(state.workers.iter().all(|worker| worker.marked.is_empty()));
        assert_eq!(state.heard.marked_blocks + state.heard.mark_frames, 0);
        assert_eq!(state.remark(&shared.config, D), Marks::default());
    }

    #[test]
    fn with_several_decode_workers_a_mark_goes_to_the_one_the_prompt_was_heard_at() {
        let config = marking(2, |_| {});
        let state = known(&config, 2, 6);
        let shared = Shared {
            config,
            state: Mutex::new(state),
        };
        // Session 1 ends on the first decode worker, session 2 on the second.
        let actions = shared.book(Some("tcp://d0:1"), 2, "a", prompt(1, 6), words("s1", FINAL, None));
        assert_eq!(marks_of(&actions), vec![(true, blocks(1, 0..6))]);
        let actions = shared.book(Some("tcp://d1:1"), 3, "b", prompt(2, 6), words("s2", FINAL, None));
        assert_eq!(marks_of(&actions), vec![(true, blocks(2, 0..6))]);
        let state = shared.state.lock();
        assert_eq!(marked(&state, D), blocks(1, 0..6));
        assert_eq!(marked(&state, D1), blocks(2, 0..6));
        assert!(state.workers[P].marked.is_empty());
    }

    // Tests added after a code review of these three parameters: one per finding.

    /// Sub-agent streams of one trace start with the same blocks, and each is a
    /// session of its own. The harness spoke for one of them.
    #[test]
    fn with_announce_moves_a_block_two_sessions_have_booked_is_copied() {
        let start = Instant::now();
        let told = |config: &Config| {
            let mut state = known(config, 1, 6);
            // Session 2 starts with session 1's first two blocks and goes its own way.
            let other = forked(&mut state, 2, 6);
            state.store(D, &blocks(1, 0..6), POOL, start);
            // Both have been booked on the decode worker: blocks 100 and 101 are shared.
            let chain = state.chain(config, prompt(1, 6));
            state.touch_for(&chain, owner(Some("s1")), start);
            let chain = state.chain(config, other);
            assert_eq!(chain[..2], [100, 101]);
            state.touch_for(&chain, owner(Some("s2")), start);
            assert!(state.meta[&100].shared && state.meta[&101].shared);
            assert!(!state.meta[&102].shared);
            // Session 1 says that a large turn follows.
            let said = words("s1", CONTINUES, Some(100));
            tell(&mut state, config, (Booked::Decode, D), said, prompt(1, 6), start);
            state
        };
        let sent = |state: &mut State, config: &Config, now: Instant| {
            let (mut budget, mut actions) = (4, Transfers::new());
            state.prefetches(config, D, &mut budget, now, &mut actions);
            actions
        };
        let config = aimed(1, |config| config.announce_moves = true);
        let mut state = told(&config);
        // The two shared blocks are copied, and at once: a copy takes nothing from a turn
        // that may still be reading them. Session 1's own blocks wait for the grace.
        assert_eq!(
            sent(&mut state, &config, start + secs(1)),
            vec![(Kind::Prefetch, P, vec![100, 101])]
        );
        assert!(state.harness_moved.is_empty());
        // Then they are moved, and the decode pool keeps the two blocks that session 2's
        // next request starts with.
        assert_eq!(
            sent(&mut state, &config, start + secs(5)),
            vec![(Kind::Move, P, blocks(1, 2..6))]
        );
        assert_eq!(state.harness_moved, blocks(1, 2..6));
        assert_eq!((state.heard.sent_blocks, state.heard.moved_blocks), (6, 4));
        // With no grace: one round, the copy before the move.
        let config = aimed(1, |config| {
            config.announce_moves = true;
            config.drop_grace_ms = 0;
        });
        let mut state = told(&config);
        assert_eq!(
            sent(&mut state, &config, start),
            vec![
                (Kind::Prefetch, P, vec![100, 101]),
                (Kind::Move, P, blocks(1, 2..6)),
            ]
        );
        // Without the parameter the whole prompt is copied.
        let config = aimed(1, |_| {});
        let mut state = told(&config);
        assert_eq!(
            sent(&mut state, &config, start + secs(1)),
            vec![(Kind::Prefetch, P, blocks(1, 0..6))]
        );
    }

    /// A block that arrives in a pool before any booking covered it has no
    /// booking's time, so the grace alone would let the blocks a turn computed itself go
    /// ahead of the head of their prompt.
    #[test]
    fn with_announce_moves_a_prompt_is_moved_head_first_or_not_yet() {
        let start = Instant::now();
        let config = aimed(1, |config| config.announce_moves = true);
        // The plugin knows the first four blocks of a six-block prompt, and the decode
        // pool holds them.
        let mut state = known(&config, 1, 4);
        state.store(D, &blocks(1, 0..4), POOL, start);
        let chain = state.chain(&config, prompt(1, 6));
        assert_eq!(chain, blocks(1, 0..4));
        // The turn is prefilled on its decode worker, with no hop, and says that a large
        // turn follows.
        state.touch_for(&chain, owner(Some("s1")), start);
        let said = words("s1", CONTINUES, Some(100));
        let said = tell(&mut state, &config, (Booked::Decode, D), said, prompt(1, 6), start);
        assert_eq!(said.aim, Aim::Hop);
        // The worker computes the last two blocks and deposits them a second later.
        state.children.insert((Some(103), 1004), 104);
        state.children.insert((Some(104), 1005), 105);
        let now = start + secs(1);
        state.store(D, &[104, 105], POOL, now);
        state.expire(&config, now);
        assert_eq!(state.announced[0].chain, blocks(1, 0..6));
        let (mut budget, mut actions) = (4, Transfers::new());
        state.prefetches(&config, D, &mut budget, now, &mut actions);
        // Within the grace nothing is moved, also not the two blocks that no booking has
        // covered: without the four before them they are of no use in the prefill pool.
        assert!(actions.is_empty(), "{actions:?}");
        assert!(state.harness_moved.is_empty());
        // After the grace the prompt goes in one piece, head first.
        state.prefetches(&config, D, &mut budget, start + secs(5), &mut actions);
        assert_eq!(actions, vec![(Kind::Move, P, blocks(1, 0..6))]);
        assert_eq!(state.heard.moved_blocks, 6);
    }

    /// A request's hint and a frame on the control socket reach a worker's KVCR
    /// by two ways that are not ordered.
    #[test]
    fn a_clearing_that_may_overtake_a_mark_on_a_request_is_said_again() {
        let config = marking(1, |_| {});
        let ended = || {
            let state = known(&config, 1, 6);
            let shared = Shared {
                config: config.clone(),
                state: Mutex::new(state),
            };
            // Session 1's final request, with no prefill hop: the marks ride on the request.
            let last = words("s1", FINAL, None);
            let actions = shared.book(Some("tcp://d0:1"), 2, "last", prompt(1, 6), last);
            assert_eq!(marks_of(&actions), vec![(true, blocks(1, 0..6))]);
            shared
        };
        let cleared = Marks {
            clear: blocks(1, 0..3),
            set: Vec::new(),
        };
        // While that request is on its way to the worker, a request that starts with the
        // first three blocks begins to wait for its prefill hop, and the next round clears
        // the three by direct frame.
        let shared = ended();
        shared.state.lock().wait("w", blocks(1, 0..3), Instant::now());
        let (envelopes, _) = rounded(&shared);
        assert_eq!(envelopes, vec![(D, mark_envelope("kvcr-peer-fetch-7-1", &cleared))]);
        assert_eq!(marked(&shared.state.lock(), D), blocks(1, 3..6));
        // If the frame reaches the worker's KVCR before the request does, the mark is set
        // after it was cleared, and stays. Nothing more is said while the request may be on
        // its way.
        assert!(rounded(&shared).0.is_empty());
        assert_eq!(shared.state.lock().heard.repeated_clears, 0);
        // When it has had `MARK_SETTLE`, the clearing is said once more, and then no more.
        settle(&mut shared.state.lock(), MARK_SETTLE);
        let (envelopes, _) = rounded(&shared);
        assert_eq!(envelopes, vec![(D, mark_envelope("kvcr-peer-fetch-7-2", &cleared))]);
        assert!(rounded(&shared).0.is_empty());
        {
            let state = shared.state.lock();
            assert_eq!(state.heard.repeated_clears, 3);
            assert!(state.workers[D].said_again.is_empty() && state.workers[D].rode.is_empty());
            assert_eq!(marked(&state, D), blocks(1, 3..6));
        }
        // A mark that had that time before it was cleared has arrived: one clearing.
        let shared = ended();
        settle(&mut shared.state.lock(), MARK_SETTLE);
        shared.state.lock().wait("w", blocks(1, 0..3), Instant::now());
        let (envelopes, _) = rounded(&shared);
        assert_eq!(envelopes, vec![(D, mark_envelope("kvcr-peer-fetch-7-1", &cleared))]);
        settle(&mut shared.state.lock(), MARK_SETTLE);
        assert!(rounded(&shared).0.is_empty());
        assert_eq!(shared.state.lock().heard.repeated_clears, 0);
        // A frame that the socket refuses is planned again, and its clearing is still
        // said again afterwards.
        let shared = ended();
        shared.state.lock().wait("w", blocks(1, 0..3), Instant::now());
        assert!(shared.round(7, &mut |_, _| false).is_empty());
        assert_eq!(marked(&shared.state.lock(), D), blocks(1, 0..6));
        let (envelopes, _) = rounded(&shared);
        assert_eq!(envelopes, vec![(D, mark_envelope("kvcr-peer-fetch-7-2", &cleared))]);
        settle(&mut shared.state.lock(), MARK_SETTLE);
        let (envelopes, _) = rounded(&shared);
        assert_eq!(envelopes, vec![(D, mark_envelope("kvcr-peer-fetch-7-3", &cleared))]);
    }

    /// A clearing that waits to be said again is dropped when
    /// its block is marked again. Said after the new mark, it would take that away.
    #[test]
    fn a_clearing_is_not_said_again_for_a_block_that_was_marked_again() {
        let config = marking(1, |_| {});
        let state = known(&config, 1, 8);
        let shared = Shared {
            config,
            state: Mutex::new(state),
        };
        let at = Some("tcp://d0:1");
        // The stream ends, sends again, which clears its marks on that booking, and ends
        // again before the next round: its blocks are marked once more.
        shared.book(at, 2, "last", prompt(1, 6), words("s1", FINAL, None));
        let actions = shared.book(at, 2, "again", prompt(1, 8), words("s1", None, None));
        assert_eq!(marks_of(&actions), vec![(false, blocks(1, 0..6))]);
        assert_eq!(shared.state.lock().workers[D].said_again.len(), 6);
        let actions = shared.book(at, 2, "over", prompt(1, 8), words("s1", FINAL, None));
        assert_eq!(marks_of(&actions), vec![(true, blocks(1, 0..8))]);
        settle(&mut shared.state.lock(), MARK_SETTLE);
        assert!(rounded(&shared).0.is_empty());
        let state = shared.state.lock();
        assert_eq!(marked(&state, D), blocks(1, 0..8));
        assert_eq!(state.heard.repeated_clears, 0);
        assert!(state.workers[D].said_again.is_empty());
    }

    /// A worker that restarts has no marks, and the plugin learns of a restart
    /// only from its event stream, which skips.
    #[test]
    fn after_a_workers_inventory_is_reset_its_marks_are_sent_again() {
        let config = marking(1, |_| {});
        let state = known(&config, 1, 6);
        let shared = Shared {
            config,
            state: Mutex::new(state),
        };
        let last = words("s1", FINAL, None);
        // After a hop whose handoff carries nothing: the round sends the marks.
        shared.book(Some("tcp://p:1"), 1, "last", prompt(1, 6), last);
        shared.book(Some("tcp://d0:1"), 2, "last", prompt(1, 6), last);
        let set = Marks {
            clear: Vec::new(),
            set: blocks(1, 0..6),
        };
        let (envelopes, _) = rounded(&shared);
        assert_eq!(envelopes, vec![(D, mark_envelope("kvcr-peer-fetch-7-1", &set))]);
        assert!(rounded(&shared).0.is_empty());
        // The decode worker's event stream skips (what `observe` does then): none of its
        // marks counts as told any more, and the next round marks again what is still not
        // to be stored.
        shared.state.lock().clear(D, GPU | HOST | POOL);
        assert!(marked(&shared.state.lock(), D).is_empty());
        let (envelopes, _) = rounded(&shared);
        assert_eq!(envelopes, vec![(D, mark_envelope("kvcr-peer-fetch-7-2", &set))]);
        assert_eq!(marked(&shared.state.lock(), D), blocks(1, 0..6));
        assert!(rounded(&shared).0.is_empty());
        // If the worker did not restart, its KVCR still has every mark. One that was due
        // to be cleared when the stream skipped is cleared in the same envelope: here the
        // three blocks that a request has begun to wait for.
        shared.state.lock().wait("w", blocks(1, 0..3), Instant::now());
        shared.state.lock().clear(D, GPU | HOST | POOL);
        let both = Marks {
            clear: blocks(1, 0..3),
            set: blocks(1, 3..6),
        };
        let (envelopes, _) = rounded(&shared);
        assert_eq!(envelopes, vec![(D, mark_envelope("kvcr-peer-fetch-7-3", &both))]);
        assert_eq!(marked(&shared.state.lock(), D), blocks(1, 3..6));
        // A reset of the engine's own tiers alone leaves the marks: they are KVCR's.
        shared.state.lock().clear(D, GPU | HOST);
        assert_eq!(marked(&shared.state.lock(), D), blocks(1, 3..6));
        assert!(rounded(&shared).0.is_empty());
    }

    /// `a_prompt_whose_next_turn_stays_on_the_decode_worker_is_not_sent_for`
    /// asks an empty prefill pool, where no room has to be made for anything.
    #[test]
    fn no_room_is_made_in_a_full_prefill_pool_for_a_local_prompt() {
        let start = Instant::now();
        // The prefill pool of ten is full of blocks nobody asks for, and the decode pool
        // holds the four blocks of session 2's announced prompt.
        let dropped = |next: Option<u64>| {
            let config = aimed(1, |_| {});
            let mut state = known(&config, 3, 10);
            state.store(P, &blocks(3, 0..10), POOL, start);
            state.store(D, &blocks(2, 0..4), POOL, start);
            let said = words("s2", CONTINUES, next);
            tell(&mut state, &config, (Booked::Handoff, D), said, prompt(2, 4), start);
            let (mut budget, mut actions) = (4, Transfers::new());
            state.make_room(&config, P, &mut budget, start, &mut actions);
            actions
        };
        // A prefill hop ahead, or nothing known: room is made for the four blocks, as without
        // the header.
        let room: Transfers = vec![(Kind::Invalidate, P, blocks(3, 0..4))];
        assert_eq!(dropped(Some(100)), room);
        assert_eq!(dropped(None), room);
        // The next turn stays on the decode worker: the prompt is not sent here, and
        // nothing is dropped for it.
        assert!(dropped(Some(4)).is_empty());
    }

    /// With `announce_one_copy`, the announcement that the
    /// prefill pool would give up first keeps its second copy in the decode pool.
    #[test]
    fn a_local_prompt_is_not_the_announcement_that_keeps_its_second_copy() {
        let start = Instant::now();
        // Three announced sessions, each with two blocks in the prefill pool and four in
        // the decode pool. Sessions 1 and 2 have a prefill hop ahead; session 3, announced
        // last, stays on the decode worker.
        let config = aimed(1, |config| config.announce_one_copy = true);
        let mut state = known(&config, 3, 6);
        for session in 1..=3 {
            state.store(P, &blocks(session, 0..2), POOL, start);
            state.store(D, &blocks(session, 0..4), POOL, start);
        }
        let at = (Booked::Handoff, D);
        tell(&mut state, &config, at, words("s1", CONTINUES, Some(100)), prompt(1, 4), start);
        tell(&mut state, &config, at, words("s2", CONTINUES, Some(100)), prompt(2, 4), start);
        tell(&mut state, &config, at, words("s3", CONTINUES, Some(4)), prompt(3, 4), start);
        let (mut budget, mut actions) = (4, Transfers::new());
        state.drops(&config, D, &mut budget, start, &mut actions);
        // Session 3's prompt is not kept in the prefill pool, so it is not the one that
        // gives way there first: that is session 2's, the newest that is kept, and session
        // 2 keeps its second copies. Session 1's go. Session 3's copy on the decode worker
        // is left alone.
        assert_eq!(actions, vec![(Kind::Invalidate, D, vec![100, 101])]);
        assert_eq!(state.heard.copy_blocks, 2);
    }

    /// A prompt whose next turn stays on the decode worker
    /// is an ordinary prompt for every pool, the decode pool included: `spill` moves it out
    /// of a tight decode pool like a prompt nobody announced. Without the aim every announced
    /// prompt is left in place.
    #[test]
    fn spill_treats_a_local_prompt_as_one_nobody_announced() {
        let start = Instant::now();
        let spilled = |next: Option<u64>| {
            let config = aimed(1, |config| config.spill = true);
            let mut state = known(&config, 1, 9);
            // Nine of the decode pool's ten slots: at the high watermark.
            state.store(D, &blocks(1, 0..9), POOL, start);
            let chain = state.chain(&config, prompt(1, 9));
            state.touch_for(&chain, owner(Some("s1")), start);
            let said = words("s1", CONTINUES, next);
            tell(&mut state, &config, (Booked::Decode, D), said, prompt(1, 9), start);
            let (mut budget, mut actions) = (4, Transfers::new());
            state.spill(&config, D, &mut budget, start + secs(1), &mut actions);
            actions
        };
        // Nothing known of the next turn, or a prefill hop ahead: the announced prompt
        // stays where it is.
        assert!(spilled(None).is_empty());
        assert!(spilled(Some(100)).is_empty());
        // The next turn stays on the decode worker: the prompt's tail is moved to the
        // prefill pool, as that of a prompt nobody announced would be.
        let actions = spilled(Some(0));
        assert_eq!(actions.len(), 1, "{actions:?}");
        let (kind, target, hashes) = &actions[0];
        assert_eq!((*kind, *target), (Kind::Move, P));
        assert!(!hashes.is_empty() && hashes.iter().all(|hash| blocks(1, 0..9).contains(hash)));
    }

    /// `build_hints` reads a request's words with `harness_words` from the
    /// session the router hands it, and no test can build that booking's context outside
    /// the router. This is the path from the headers the frontend captured to `Words`.
    #[test]
    fn the_next_turns_size_is_read_from_the_headers_the_frontend_captured() {
        let session = |id: &str, last: Option<bool>, headers: Vec<(&str, Vec<&str>)>| {
            let headers: BTreeMap<String, Vec<String>> = headers
                .into_iter()
                .map(|(name, values)| {
                    (name.to_string(), values.into_iter().map(str::to_string).collect())
                })
                .collect();
            SessionContext::new(id.to_string(), None, last, None).with_agent_headers(Arc::new(headers))
        };
        let read = |header: &str, session: &SessionContext| {
            harness_words(header, Some(session))
                .map(|words| (words.session.to_string(), words.last, words.next_tokens))
        };
        let name = "s1".to_string();
        // The frontend hands over every header of the two families, lower case.
        let said = session(
            "s1",
            CONTINUES,
            vec![(NEXT, vec!["30016"]), ("x-claude-code-session-id", vec!["abc"])],
        );
        assert_eq!(read(NEXT, &said), Some((name.clone(), CONTINUES, Some(30016))));
        // Without the parameter the header is not read.
        assert_eq!(read("", &said), Some((name.clone(), CONTINUES, None)));
        // A header that did not come, one said twice, a value that is no number, and a
        // session with no captured headers: the session and its word, and no size.
        assert_eq!(read("x-claude-code-next", &said), Some((name.clone(), CONTINUES, None)));
        let twice = session("s1", FINAL, vec![(NEXT, vec!["1", "2"])]);
        assert_eq!(read(NEXT, &twice), Some((name.clone(), FINAL, None)));
        let word = session("s1", None, vec![(NEXT, vec!["many"])]);
        assert_eq!(read(NEXT, &word), Some((name.clone(), None, None)));
        let bare = SessionContext::new("s1".to_string(), None, CONTINUES, None);
        assert_eq!(read(NEXT, &bare), Some((name, CONTINUES, None)));
        // A request without an agent session says nothing.
        assert!(harness_words(NEXT, None).is_none());
        let nameless = session("", CONTINUES, vec![(NEXT, vec!["5"])]);
        assert!(harness_words(NEXT, Some(&nameless)).is_none());
    }

    // `reuse_limit_header`.

    /// The header these tests name: the leading tokens of a prompt that a later request
    /// will start with.
    const LIMIT: &str = "x-claude-code-reuse-prefix-tokens";

    /// `harness` with the reuse limit listened to. A block is four tokens (`parameters`).
    fn limited(decodes: usize, switch: impl Fn(&mut Config)) -> Config {
        harness(decodes, |config| {
            config.reuse_limit_header = LIMIT.to_string();
            switch(config);
        })
    }

    /// What the plugin hears at a booking of the request `id` with `prompt` on `worker`,
    /// whose harness said `said` and gave the reuse limit `limit` in tokens, as
    /// `Shared::book_with` passes it on: first the tails the prompt runs past are taken
    /// back, then the harness is listened to.
    fn hear(
        state: &mut State,
        config: &Config,
        (booked, worker): (Booked, usize),
        said: Option<Words<'_>>,
        (id, limit): (&str, Option<u64>),
        prompt: Vec<u64>,
        now: Instant,
    ) -> Said {
        let chain = state.chain(config, prompt.iter().copied());
        state.overrun(config, id, &prompt);
        state.listen_to(config, (booked, Some(worker)), said.unwrap(), (id, limit), &prompt, &chain, now)
    }

    /// The tails that are remembered: the request each is of, its limit in blocks, and the
    /// blocks it speaks of.
    fn tails(state: &State) -> Vec<(String, usize, Vec<u64>)> {
        let tails = state.announced.iter().filter(|entry| entry.tail());
        tails
            .map(|entry| {
                (entry.tail_of.clone().unwrap(), entry.dead_from, entry.spoken().to_vec())
            })
            .collect()
    }

    /// What `worker`'s pool is told to drop at `now` because of what a harness said.
    fn dropped(state: &mut State, config: &Config, worker: usize, now: Instant) -> Vec<u64> {
        let (mut budget, mut actions) = (4, Transfers::new());
        state.drops(config, worker, &mut budget, now, &mut actions);
        actions.into_iter().flat_map(|(_, _, hashes)| hashes).collect()
    }

    #[test]
    fn the_reuse_limit_parameter_is_off_unless_asked_for_and_is_checked() {
        let config: Config = serde_json::from_value(parameters(1, 10)).unwrap();
        assert!(config.reuse_limit_header.is_empty());
        let end = |v: &mut serde_json::Value| v["session_end"] = true.into();
        // The header is named, and the name is one the frontend captures.
        for name in [LIMIT, "x-codex-reuse-prefix", "x-claude-code-keep2", ""] {
            assert!(
                check(|v| {
                    end(v);
                    v["reuse_limit_header"] = name.into();
                })
                .is_ok(),
                "{name}"
            );
        }
        for name in [
            "x-dynamo-kv-reuse-tokens",
            "X-Claude-Code-Reuse",
            "x-claude-code-",
            "x-codex-",
            "reuse",
            "x-claude-code-reuse tokens",
            "x-claude-code-reuse_tokens",
        ] {
            assert_eq!(
                check(|v| {
                    end(v);
                    v["reuse_limit_header"] = name.into();
                }),
                Err("reuse_limit_header must be a header the frontend captures: lower case, \
                     x-claude-code-... or x-codex-..."
                    .to_string()),
                "{name}"
            );
        }
        assert!(
            check(|v| {
                end(v);
                v["reuse_limit_header"] = 1.into();
            })
            .is_err()
        );
        // Not a header of those families that the frontend reads the session from.
        for name in SESSION_HEADERS {
            assert_eq!(
                check(|v| {
                    end(v);
                    v["reuse_limit_header"] = name.into();
                }),
                Err("reuse_limit_header must not be a header the frontend reads the session from"
                    .to_string()),
                "{name}"
            );
        }
        // The tail is dropped by the code that drops an ended prompt: without `session_end`
        // the header would be read and nothing dropped. Announcements alone are not enough.
        assert_eq!(
            check(|v| v["reuse_limit_header"] = LIMIT.into()),
            Err("reuse_limit_header needs session_end".to_string())
        );
        let announce = |v: &mut serde_json::Value| {
            v["prefetch"] = true.into();
            v["local_prefill_tokens"] = 2048.into();
            v["announce_ttl_ms"] = 300_000.into();
        };
        assert_eq!(
            check(|v| {
                announce(v);
                v["reuse_limit_header"] = LIMIT.into();
            }),
            Err("reuse_limit_header needs session_end".to_string())
        );
        // One header cannot say two things.
        assert_eq!(
            check(|v| {
                announce(v);
                end(v);
                v["next_turn_header"] = NEXT.into();
                v["reuse_limit_header"] = NEXT.into();
            }),
            Err("reuse_limit_header must not be next_turn_header's name".to_string())
        );
        // It needs none of the other harness parameters and refuses none of them.
        assert!(
            check(|v| {
                announce(v);
                end(v);
                v["next_turn_header"] = NEXT.into();
                v["announce_moves"] = true.into();
                v["announce_one_copy"] = true.into();
                v["direct"] = true.into();
                v["no_retain"] = true.into();
                v["reuse_limit_header"] = LIMIT.into();
            })
            .is_ok()
        );
        assert!(check(|v| v["reuse_limit_headers"] = LIMIT.into()).is_err());
        // Parameter strings as a launcher passes them, each with the parameter added. The
        // move layout with stream over alone, with the aimed copy, the aimed move and marks;
        // and the reserve layout with stream over, and with announcements, the aim and marks.
        let land = concat!(
            r#"{"insure":true,"prefetch":true,"prefetch_moves":true,"pool_headroom_blocks":128,"#,
            r#""waiting_ttl_ms":600000,"max_actions_per_booking":8,"max_inflight_blocks":1024,"#,
            r#""direct":true,"prefetch_over_gpu":true,"prefetch_booked":true,"#,
            r#""prefetch_queue_order":true,"release_promoted":true"#,
        );
        let reserve = concat!(
            r#"{"insure":true,"spill":true,"spill_whole_prompts":true,"high_watermark":0.9,"#,
            r#""low_watermark":0.8,"min_idle_ms":2000,"max_actions_per_booking":8,"#,
            r#""max_inflight_blocks":1024,"direct":true,"session_end":true"#,
        );
        let both = r#""announce_ttl_ms":300000,"session_end":true"#;
        let next = r#""next_turn_header":"x-claude-code-next-input-tokens""#;
        let limit = r#""reuse_limit_header":"x-claude-code-reuse-prefix-tokens""#;
        let arms = [
            format!(r#"{land},"session_end":true,{limit}}}"#),
            format!(r#"{land},{both},{limit}}}"#),
            format!(r#"{land},{both},{next},{limit}}}"#),
            format!(r#"{land},{both},{next},"announce_moves":true,{limit}}}"#),
            format!(r#"{land},{both},{next},"announce_moves":true,"no_retain":true,{limit}}}"#),
            format!(r#"{reserve},{limit}}}"#),
            format!(
                r#"{reserve},"pool_headroom_blocks":128,"announce_ttl_ms":300000,{next},"no_retain":true,{limit}}}"#
            ),
        ];
        for arm in arms {
            let mut value = parameters(1, 2831);
            value["workers"][0]["pool_blocks"] = 2696.into();
            value["local_prefill_tokens"] = 4332.into();
            value["hop_carriers"] = true.into();
            let arm: serde_json::Value = serde_json::from_str(&arm).unwrap();
            for (key, setting) in arm.as_object().unwrap() {
                value[key.as_str()] = setting.clone();
            }
            let config: Config = serde_json::from_value(value).unwrap();
            config.validate().unwrap();
            assert_eq!(config.reuse_limit_header, LIMIT);
        }
    }

    #[test]
    fn with_the_reuse_limit_parameter_off_the_reuse_limit_changes_nothing() {
        let start = Instant::now();
        // The same bookings and rounds with and without a limit, in a plugin that has every
        // other harness parameter on and does not listen to the limit.
        let run = |limit: [Option<u64>; 4]| {
            let config = marking(1, |config| {
                config.announce_moves = true;
                config.drop_grace_ms = 0;
            });
            assert!(config.reuse_limit_header.is_empty());
            let mut state = known(&config, 3, 6);
            for session in 1..=3 {
                state.store(D, &blocks(session, 0..4), POOL, start);
            }
            let shared = Shared {
                config,
                state: Mutex::new(state),
            };
            let mut out = Vec::new();
            let say = [
                ("tcp://d0:1", "a", 1, words("s1", CONTINUES, Some(8)), limit[0]),
                ("tcp://p:1", "b", 2, words("s2", None, None), limit[1]),
                ("tcp://d0:1", "b", 2, words("s2", None, None), limit[1]),
                ("tcp://d0:1", "c", 3, words("s3", FINAL, None), limit[2]),
                ("tcp://d0:1", "d", 1, words("s1", CONTINUES, Some(0)), limit[3]),
            ];
            for (control, id, session, said, limit) in say {
                let router_id = if control == "tcp://p:1" { 1 } else { 2 };
                let prompt = prompt(session, if id == "d" { 6 } else { 4 });
                out.push(format!(
                    "{:?}",
                    shared.book_with(Some(control), router_id, id, prompt, said, limit)
                ));
                let (envelopes, sent) = rounded(&shared);
                out.push(format!("{envelopes:?} {sent:?}"));
            }
            let state = shared.state.lock();
            let entries: Vec<(String, Vec<u64>, Vec<u64>, bool, usize, bool)> = state
                .announced
                .iter()
                .map(|entry| {
                    let (prompt, chain) = (entry.prompt.clone(), entry.chain.clone());
                    (entry.session.clone(), prompt, chain, entry.live(), entry.dead_from, entry.tail())
                })
                .collect();
            assert!(entries.iter().all(|entry| entry.4 == 0 && !entry.5));
            assert!(state.distrusted.is_empty() && state.distrust_order.is_empty());
            let heard = &state.heard;
            assert_eq!((heard.limited, heard.limits_unread, heard.limit_overruns), (0, 0, 0));
            out.push(state.sessions(&shared.config, start).unwrap());
            out.push(format!("{entries:?}"));
            out
        };
        let plain = run([None; 4]);
        assert_eq!(run([Some(0), Some(4), Some(8), Some(0)]), plain);
        assert_eq!(run([Some(8), None, Some(u64::MAX), Some(100)]), plain);
        // The line as it is without the parameter, to its last field, with something in it.
        assert!(plain.iter().any(|line| line.contains("kv.no_retain")));
        let line = &plain[plain.len() - 2];
        assert_eq!(line.rsplit(' ').nth(1), Some("refused_mark_frames"), "{line}");
        assert!(!line.contains("limit") && !line.contains("tail"), "{line}");
    }

    #[test]
    fn with_reuse_limit_header_a_request_that_continues_announces_its_prompt_as_far_as_the_limit() {
        let start = Instant::now();
        let config = limited(1, |_| {});
        let mut state = known(&config, 6, 6);
        let at = (Booked::Handoff, D);
        // A later request starts with the first three blocks, twelve tokens, of this prompt
        // of six: those are announced and kept, and no more.
        let said = hear(&mut state, &config, at, words("s1", CONTINUES, None), ("a", Some(12)), prompt(1, 6), start);
        assert_eq!((said.announced, said.limited), (Some((3, 3)), Some((3, 3, 3))));
        assert_eq!(kept(&state, start), blocks(1, 0..3));
        let live: Vec<&Announced> = state.announced.iter().filter(|entry| entry.live()).collect();
        assert_eq!(live.len(), 1);
        assert_eq!((&live[0].prompt, &live[0].chain), (&prompt(1, 3), &blocks(1, 0..3)));
        assert_eq!((live[0].dead_from, live[0].tail()), (0, false));
        // A limit that cuts a block keeps the block: thirteen tokens are four blocks.
        let said = hear(&mut state, &config, at, words("s2", CONTINUES, None), ("b", Some(13)), prompt(2, 6), start);
        assert_eq!((said.announced, said.limited), (Some((4, 4)), Some((4, 2, 2))));
        // The whole prompt, or more than it: as without a limit, and nothing is a tail.
        for (session, id, tokens) in [("s3", "c", 24), ("s4", "d", 1000)] {
            let number = session[1..].parse().unwrap();
            let said = hear(&mut state, &config, at, words(session, CONTINUES, None), (id, Some(tokens)), prompt(number, 6), start);
            assert_eq!((said.announced, said.limited), (Some((6, 6)), None));
        }
        // "Next turn coming" with a limit of 0: the number says which blocks, and it says
        // none. Nothing is announced and the whole prompt is a tail.
        let said = hear(&mut state, &config, at, words("s5", CONTINUES, None), ("e", Some(0)), prompt(5, 6), start);
        assert_eq!((said.announced, said.limited), (None, Some((0, 6, 6))));
        // No number: as without the parameter, and counted.
        let said = hear(&mut state, &config, at, words("s6", CONTINUES, None), ("f", None), prompt(6, 6), start);
        assert_eq!((said.announced, said.limited), (Some((6, 6)), None));
        let heard = &state.heard;
        assert_eq!((heard.announced, heard.limited, heard.tail_blocks), (5, 3, 11));
        assert_eq!((heard.limits_unread, heard.limits_distrusted), (1, 0));
        assert_eq!(
            tails(&state),
            vec![
                ("a".to_string(), 3, blocks(1, 3..6)),
                ("b".to_string(), 4, blocks(2, 4..6)),
                ("e".to_string(), 0, blocks(5, 0..6)),
            ]
        );
        // Only the announced blocks are sent to the prefill pool: the decode pool holds all
        // six of session 1's, and three are copied.
        state.store(D, &blocks(1, 0..6), POOL, start);
        let (mut budget, mut actions) = (4, Transfers::new());
        state.prefetches(&config, D, &mut budget, start, &mut actions);
        assert_eq!(actions, vec![(Kind::Prefetch, P, blocks(1, 0..3))]);
        // The announcement is released by the session's next decode booking whose prompt
        // starts with what was announced, which is now the three blocks: a turn that goes
        // its own way after them continues it, and runs past no limit.
        let next = forked(&mut state, 3, 5);
        let said = hear(&mut state, &config, at, words("s1", None, None), ("g", Some(0)), next, start + secs(1));
        assert_eq!(said.announced, None);
        assert_eq!((state.heard.replaced, state.heard.limit_overruns), (1, 0));
        assert!(!state.announced.iter().any(|entry| entry.live() && entry.session == "s1"));
        // Without the parameter the same words announce the whole prompt.
        let plain = harness(1, |_| {});
        let mut state = known(&plain, 1, 6);
        let said = hear(&mut state, &plain, at, words("s1", CONTINUES, None), ("a", Some(12)), prompt(1, 6), start);
        assert_eq!((said.announced, said.limited), (Some((6, 6)), None));
        assert!(tails(&state).is_empty());
    }

    #[test]
    fn the_blocks_beyond_the_limit_are_dropped_from_every_pool_after_the_grace() {
        let config = limited(1, |config| config.direct = true);
        let start = Instant::now();
        let mut state = known(&config, 1, 6);
        // Session 1 has announced a prompt of four blocks: two that its other requests
        // share and two of its own (`forked`). Both pools hold it, and six blocks of
        // another request of the session that starts with the same two.
        let turn = forked(&mut state, 2, 4);
        for worker in [P, D] {
            state.store(worker, &blocks(1, 0..6), POOL, start);
            state.store(worker, &[502, 503], POOL, start);
        }
        let at = (Booked::Handoff, D);
        let said = hear(&mut state, &config, at, words("s1", CONTINUES, None), ("t", Some(16)), turn, start);
        assert_eq!((said.announced, said.limited), (Some((4, 4)), None));
        let shared = Shared {
            config,
            state: Mutex::new(state),
        };
        let config = &shared.config;
        // A one-off call of the session, six blocks, booked on its decode worker with no
        // prefill hop. Its harness says nothing of the session and that a later request
        // starts with its first two blocks.
        let call = words("s1", None, None);
        let actions = shared.book_with(Some("tcp://d0:1"), 2, "a", prompt(1, 6), call, Some(8));
        assert!(actions.is_empty());
        {
            let state = shared.state.lock();
            assert_eq!(tails(&state), vec![("a".to_string(), 2, blocks(1, 2..6))]);
            let heard = &state.heard;
            assert_eq!((heard.limited, heard.tail_blocks, heard.ended_sessions), (1, 4, 0));
            // The session's announcement is left alone, which `true` would have ended.
            assert_eq!(state.announced.iter().filter(|entry| entry.live()).count(), 1);
            // With no hop the request still reads its prefix from the pools: the tail is
            // kept for the grace like the prompt of a final request.
            assert_eq!(kept(&state, Instant::now()), vec![100, 101, 102, 103, 104, 105, 502, 503]);
        }
        assert!(shared.round(5, &mut |_, _| true).is_empty());
        // When the grace is over the prefill pool is told to drop the tail, the last block
        // first, and not the two blocks below the limit. The decode pool's copies wait for
        // that to be confirmed: a block is named in one action at a time.
        age(&mut shared.state.lock(), secs(5));
        let sent = shared.round(5, &mut |_, _| true);
        assert_eq!(sent, vec![(P, vec![(Kind::Invalidate, P, vec![105, 104, 103, 102])])]);
        assert!(shared.round(5, &mut |_, _| true).is_empty());
        {
            let mut state = shared.state.lock();
            let gone = removed_event(&[105, 104, 103, 102], Some("CPU"), Some("kvcr"));
            state.apply(config, P, gone, Instant::now());
        }
        let sent = shared.round(5, &mut |_, _| true);
        assert_eq!(sent, vec![(D, vec![(Kind::Invalidate, D, vec![105, 104, 103, 102])])]);
        {
            let mut state = shared.state.lock();
            let gone = removed_event(&[105, 104, 103, 102], Some("CPU"), Some("kvcr"));
            state.apply(config, D, gone, Instant::now());
            assert_eq!((state.workers[P].pool, state.workers[D].pool), (4, 4));
            let heard = &state.heard;
            assert_eq!((heard.tail_dropped_blocks, heard.ended_blocks), (8, 8));
            // A block of the tail that reaches a pool later is dropped as well, while the
            // tail is remembered.
            state.store(D, &[104, 105], POOL, Instant::now());
        }
        let sent = shared.round(5, &mut |_, _| true);
        assert_eq!(sent, vec![(D, vec![(Kind::Invalidate, D, vec![105, 104])])]);
        let state = shared.state.lock();
        assert_eq!(kept(&state, Instant::now()), vec![100, 101, 502, 503]);
        let line = state.sessions(config, Instant::now()).unwrap();
        assert!(
            line.ends_with(
                " | limited 1 tail_blocks 4 tail_dropped_blocks 10 limit_overruns 0 \
                 limits_unread 0 limits_distrusted 0 tails 1 distrusted 0"
            ),
            "{line}"
        );
        drop(state);

        // After a prefill hop the request has read its prompt when it is booked on its
        // decode worker: the tail is not kept from that booking on.
        let config = limited(1, |_| {});
        let mut state = known(&config, 1, 6);
        state.store(D, &blocks(1, 0..6), POOL, start);
        hear(&mut state, &config, at, words("s1", None, None), ("b", Some(8)), prompt(1, 6), start);
        assert!(kept(&state, start).is_empty());
        assert_eq!(dropped(&mut state, &config, D, start), vec![105, 104, 103, 102]);
        // With no hop it is kept for `drop_grace_ms` and dropped then.
        let mut state = known(&config, 1, 6);
        state.store(D, &blocks(1, 0..6), POOL, start);
        let at = (Booked::Decode, D);
        hear(&mut state, &config, at, words("s1", None, None), ("c", Some(8)), prompt(1, 6), start);
        assert_eq!(kept(&state, start + secs(4)), blocks(1, 2..6));
        assert!(dropped(&mut state, &config, D, start + secs(4)).is_empty());
        assert_eq!(dropped(&mut state, &config, D, start + secs(5)), vec![105, 104, 103, 102]);
    }

    #[test]
    fn a_tail_block_that_is_needed_announced_or_shared_is_not_dropped() {
        let start = Instant::now();
        let at = (Booked::Handoff, D);
        let call = |state: &mut State, config: &Config| {
            let said = words("s1", None, None);
            hear(state, config, at, said, ("a", Some(8)), prompt(1, 6), start)
        };
        // A request that waits for its prefill hop needs two blocks of the tail.
        let config = limited(1, |_| {});
        let mut state = known(&config, 1, 6);
        state.store(D, &blocks(1, 0..6), POOL, start);
        call(&mut state, &config);
        state.wait("w", vec![100, 101, 102, 103], start);
        assert_eq!(dropped(&mut state, &config, D, start), vec![105, 104]);

        // A live announcement names two blocks of the tail, and it is one whose next turn
        // stays on the decode worker: such a prompt is not among the kept blocks, which is
        // right for an ended session and would not be for a session that goes on.
        let config = limited(1, |config| config.next_turn_header = NEXT.to_string());
        let mut state = known(&config, 1, 6);
        let other = forked(&mut state, 4, 6);
        state.store(D, &blocks(1, 0..6), POOL, start);
        let said = hear(&mut state, &config, at, words("s2", CONTINUES, Some(0)), ("o", Some(24)), other, start);
        assert_eq!(said.aim, Aim::Local);
        assert!(kept(&state, start).is_empty());
        call(&mut state, &config);
        assert_eq!(dropped(&mut state, &config, D, start), vec![105, 104]);
        // Nor is such a block marked.
        let unwanted = state.unwanted(&config, D);
        assert!(!unwanted.contains(&102) && !unwanted.contains(&103) && unwanted.contains(&105));
        // When that prompt is released they go too. Here session 2 rewrites its history
        // after its first block: its new prompt takes the place of the announcement, and
        // runs past no limit.
        for hash in [105, 104] {
            state.transfers.remove(&hash);
        }
        let rewritten = forked(&mut state, 1, 3);
        hear(&mut state, &config, at, words("s2", CONTINUES, Some(0)), ("p", Some(12)), rewritten, start + secs(1));
        assert_eq!((state.heard.rewritten, state.heard.limit_overruns), (1, 0));
        assert_eq!(dropped(&mut state, &config, D, start + secs(1)), vec![105, 104, 103, 102]);

        // Bookings of two sessions have covered the first block of the tail.
        let config = limited(1, |_| {});
        let mut state = known(&config, 1, 6);
        state.store(D, &blocks(1, 0..6), POOL, start);
        state.touch_for(&blocks(1, 0..6), owner(Some("s1")), start);
        state.touch_for(&blocks(1, 0..3), owner(Some("s2")), start);
        call(&mut state, &config);
        assert_eq!(dropped(&mut state, &config, D, start + secs(5)), vec![105, 104, 103]);
        assert!(!state.unwanted(&config, D).contains(&102));
    }

    #[test]
    fn no_tail_is_made_at_a_prefill_booking_and_the_limit_of_a_final_request_is_not_read() {
        let start = Instant::now();
        let config = limited(1, |_| {});
        let mut state = known(&config, 2, 6);
        state.store(D, &blocks(1, 0..6), POOL, start);
        state.store(D, &blocks(2, 0..6), POOL, start);
        // A request that fails in its hop is sent again and must find its prefix: nothing
        // is read at the prefill booking.
        let said = words("s1", None, None);
        let heard = hear(&mut state, &config, (Booked::Prefill, P), said, ("a", Some(8)), prompt(1, 6), start);
        assert_eq!(heard, Said::default());
        assert!(state.announced.is_empty());
        assert_eq!((state.heard.limited, state.heard.limits_unread), (0, 0));
        assert!(dropped(&mut state, &config, D, start + secs(60)).is_empty());
        // Its decode booking makes the tail.
        let heard = hear(&mut state, &config, (Booked::Handoff, D), said, ("a", Some(8)), prompt(1, 6), start);
        assert_eq!(heard.limited, Some((2, 4, 4)));
        // A request that says its session is over is handled by `session_end`, whatever
        // limit it gives: the whole prompt ends with the session, and the entry is no tail.
        let last = words("s2", FINAL, None);
        let heard = hear(&mut state, &config, (Booked::Handoff, D), last, ("z", Some(8)), prompt(2, 6), start);
        assert_eq!((heard.ended, heard.limited), (Some((1, 6)), None));
        assert_eq!(tails(&state).len(), 1);
        assert_eq!((state.heard.limited, state.heard.limits_unread), (1, 0));
        let gone = dropped(&mut state, &config, D, start);
        assert_eq!(gone, vec![105, 104, 103, 102, 205, 204, 203, 202, 201, 200]);
    }

    #[test]
    fn a_request_that_runs_past_an_earlier_limit_takes_the_tail_back_and_its_session_is_not_believed_again() {
        let start = Instant::now();
        let config = limited(1, |_| {});
        let at = (Booked::Handoff, D);
        let mut state = known(&config, 3, 8);
        state.store(D, &blocks(1, 0..8), POOL, start);
        // Two requests of session 1 leave a tail: "a" beyond its first two blocks, and "b",
        // a prompt of its own, in full. Session 3 leaves one too.
        hear(&mut state, &config, at, words("s1", None, None), ("a", Some(8)), prompt(1, 6), start);
        hear(&mut state, &config, at, words("s1", None, None), ("b", Some(0)), prompt(2, 4), start);
        hear(&mut state, &config, at, words("s3", None, None), ("c", Some(4)), prompt(3, 4), start);
        assert_eq!(tails(&state).len(), 3);
        // A handoff of "a" that is booked again is no later request.
        assert!(state.overrun(&config, "a", &prompt(1, 6)).is_empty());
        // Nor is a prompt that shares the blocks below the limit and then goes its own
        // way, or one that ends at the limit.
        let other = forked(&mut state, 2, 5);
        assert!(state.overrun(&config, "d", &other).is_empty());
        assert!(state.overrun(&config, "d", &prompt(1, 2)).is_empty());
        assert_eq!((tails(&state).len(), state.heard.limit_overruns), (3, 0));
        // A request that starts with three blocks of "a"'s prompt runs past its limit: the
        // harness of session 1 said too little. The tail is taken back at that booking,
        // which may be on a prefill worker and of any session, and with it the session's
        // other tail. Session 3's stays.
        let taken = state.overrun(&config, "e", &prompt(1, 3));
        assert_eq!(
            taken,
            vec![
                Overrun {
                    session: "s1".to_string(),
                    request_id: "a".to_string(),
                    limit_blocks: 2,
                    tail_blocks: 4,
                    proven: true,
                },
                Overrun {
                    session: "s1".to_string(),
                    request_id: "b".to_string(),
                    limit_blocks: 0,
                    tail_blocks: 4,
                    proven: false,
                },
            ]
        );
        assert_eq!(tails(&state), vec![("c".to_string(), 1, blocks(3, 1..4))]);
        assert_eq!(state.heard.limit_overruns, 1);
        // Nothing more of it is dropped.
        assert!(dropped(&mut state, &config, D, start + secs(6)).is_empty());
        // One strike: the limit of that session is not read again, and its requests are
        // handled as without the parameter.
        let said = hear(&mut state, &config, at, words("s1", CONTINUES, None), ("f", Some(4)), prompt(1, 8), start + secs(7));
        assert_eq!((said.announced, said.limited), (Some((8, 8)), None));
        assert_eq!((state.heard.limits_distrusted, state.heard.limited), (1, 3));
        // Another session is still believed.
        let said = hear(&mut state, &config, at, words("s2", None, None), ("g", Some(4)), prompt(2, 4), start + secs(7));
        assert_eq!(said.limited, Some((1, 3, 3)));
        let line = state.sessions(&config, start + secs(7)).unwrap();
        assert!(
            line.ends_with(
                " | limited 4 tail_blocks 14 tail_dropped_blocks 0 limit_overruns 1 \
                 limits_unread 0 limits_distrusted 1 tails 2 distrusted 1"
            ),
            "{line}"
        );

        // Through a booking: a request without an agent session, on the prefill worker.
        let mut state = known(&config, 1, 8);
        state.store(D, &blocks(1, 0..8), POOL, start);
        hear(&mut state, &config, at, words("s1", None, None), ("a", Some(8)), prompt(1, 6), start);
        let shared = Shared {
            config: config.clone(),
            state: Mutex::new(state),
        };
        shared.book_with(Some("tcp://p:1"), 1, "x", prompt(1, 4), None, None);
        let state = shared.state.lock();
        assert!(tails(&state).is_empty());
        assert_eq!(state.heard.limit_overruns, 1);
        assert!(state.distrusted.contains("s1"));
    }

    #[test]
    fn a_session_that_sends_again_keeps_its_tails_and_an_earlier_turn_is_not_measured_against_them() {
        let start = Instant::now();
        let config = limited(1, |_| {});
        let at = (Booked::Handoff, D);
        let mut state = known(&config, 1, 8);
        state.store(D, &blocks(1, 0..8), POOL, start);
        hear(&mut state, &config, at, words("s1", None, None), ("a", Some(8)), prompt(1, 6), start);
        // The session's next turn has the two blocks below the limit and says that it
        // continues. A remembered prompt of the session starts with it and goes on, but
        // that one is a tail, not a later turn of the session booked early: the turn is
        // announced like any other.
        let said = hear(&mut state, &config, at, words("s1", CONTINUES, None), ("b", Some(8)), prompt(1, 2), start + secs(1));
        assert_eq!((said.announced, said.covered), (Some((2, 2)), None));
        // A session that sends again after a tail has not come back from its end: the
        // tail stays, and so does what it drops.
        let other = forked(&mut state, 2, 4);
        hear(&mut state, &config, at, words("s1", None, None), ("c", None), other, start + secs(2));
        assert_eq!(state.heard.revived, 0);
        assert_eq!(tails(&state), vec![("a".to_string(), 2, blocks(1, 2..6))]);
        assert_eq!(dropped(&mut state, &config, D, start + secs(2)), vec![105, 104, 103, 102]);
        // A session that did end and sends again is alive again as before, and keeps its
        // tails then too.
        let mut state = known(&config, 2, 8);
        hear(&mut state, &config, at, words("s1", None, None), ("a", Some(8)), prompt(1, 6), start);
        hear(&mut state, &config, at, words("s1", FINAL, None), ("z", None), prompt(2, 4), start);
        assert_eq!(state.announced.len(), 2);
        let other = forked(&mut state, 1, 3);
        hear(&mut state, &config, at, words("s1", None, None), ("c", Some(12)), other, start + secs(1));
        assert_eq!(state.heard.revived, 1);
        assert_eq!(tails(&state), vec![("a".to_string(), 2, blocks(1, 2..6))]);
        assert_eq!(state.announced.len(), 1);
    }

    #[test]
    fn with_no_retain_the_known_tail_is_marked_on_the_decode_booking_and_cleared_when_it_is_taken_back() {
        let config = limited(1, |config| {
            config.direct = true;
            config.no_retain = true;
        });
        let booked = || {
            let mut state = known(&config, 1, 8);
            state.store(D, &blocks(1, 0..4), POOL, Instant::now());
            let shared = Shared {
                config: config.clone(),
                state: Mutex::new(state),
            };
            // A one-off call with no prefill hop: the booking itself tells the decode
            // worker not to store the tail, before the turn is stored. Not the blocks
            // below the limit.
            let call = words("s1", None, None);
            let actions = shared.book_with(Some("tcp://d0:1"), 2, "a", prompt(1, 6), call, Some(8));
            assert_eq!(marks_of(&actions), vec![(true, blocks(1, 2..6))]);
            assert_eq!(marked(&shared.state.lock(), D), blocks(1, 2..6));
            shared
        };
        // The invalidation is still sent when the grace is over, for what the pool holds:
        // nothing confirms a mark.
        let shared = booked();
        assert!(rounded(&shared).1.is_empty());
        age(&mut shared.state.lock(), secs(5));
        let (_, sent) = rounded(&shared);
        assert_eq!(sent, vec![(D, vec![(Kind::Invalidate, D, vec![103, 102])])]);
        // A later request of the session runs past the limit: its booking on the worker
        // carries the clearing, before the worker stores that turn.
        let shared = booked();
        let more = words("s1", CONTINUES, None);
        let actions = shared.book_with(Some("tcp://d0:1"), 2, "b", prompt(1, 8), more, Some(32));
        assert_eq!(marks_of(&actions), vec![(false, blocks(1, 2..6))]);
        {
            let state = shared.state.lock();
            assert!(state.workers[D].marked.is_empty() && tails(&state).is_empty());
            assert_eq!((state.heard.limit_overruns, state.heard.cleared_blocks), (1, 4));
        }
        // If that request comes through the prefill worker, the next round clears the
        // marks on the decode worker.
        let shared = booked();
        let actions = shared.book_with(Some("tcp://p:1"), 1, "b", prompt(1, 8), more, Some(32));
        assert!(marks_of(&actions).is_empty());
        let expected = Marks {
            clear: blocks(1, 2..6),
            set: Vec::new(),
        };
        let (envelopes, _) = rounded(&shared);
        assert_eq!(envelopes, vec![(D, mark_envelope("kvcr-peer-fetch-7-1", &expected))]);
        // A limit that was right: the tail is forgotten after the linger, and the marks
        // are cleared with it, which KVCR would otherwise keep for good.
        let shared = booked();
        age(&mut shared.state.lock(), ENDED_LINGER);
        settle(&mut shared.state.lock(), ENDED_LINGER);
        let (envelopes, _) = rounded(&shared);
        assert_eq!(envelopes, vec![(D, mark_envelope("kvcr-peer-fetch-7-1", &expected))]);
        let state = shared.state.lock();
        assert!(state.workers[D].marked.is_empty() && state.announced.is_empty());
        // Without `no_retain` the same booking marks nothing.
        drop(state);
        let plain = limited(1, |config| config.direct = true);
        let shared = Shared {
            state: Mutex::new(known(&plain, 1, 8)),
            config: plain,
        };
        let call = words("s1", None, None);
        let actions = shared.book_with(Some("tcp://d0:1"), 2, "a", prompt(1, 6), call, Some(8));
        assert!(marks_of(&actions).is_empty());
        assert!(rounded(&shared).0.is_empty());
    }

    #[test]
    fn a_tail_grows_as_its_blocks_are_learned_and_is_forgotten_after_the_linger() {
        let start = Instant::now();
        let config = limited(1, |_| {});
        let at = (Booked::Decode, D);
        // The request is prefilled on its decode worker: its last two blocks have no hash
        // at the booking.
        let mut state = known(&config, 1, 4);
        let said = hear(&mut state, &config, at, words("s1", None, None), ("a", Some(8)), prompt(1, 6), start);
        assert_eq!(said.limited, Some((2, 4, 2)));
        // The worker stores them a moment later, and the pool has them.
        state.children.insert((Some(103), 1004), 104);
        state.children.insert((Some(104), 1005), 105);
        state.store(D, &[104, 105], POOL, start + secs(10));
        state.expire(&config, start + secs(10));
        assert_eq!(tails(&state), vec![("a".to_string(), 2, blocks(1, 2..6))]);
        assert_eq!(dropped(&mut state, &config, D, start + secs(10)), vec![105, 104]);
        // The tail is remembered as long as an ended prompt and no longer, whatever
        // `announce_ttl_ms` is. It is not counted as an announcement that expired.
        state.expire(&config, start + ENDED_LINGER - secs(1));
        assert_eq!(tails(&state).len(), 1);
        state.expire(&config, start + ENDED_LINGER);
        assert!(state.announced.is_empty());
        assert_eq!(state.heard.expired, 0);
        state.store(D, &[103], POOL, start + secs(130));
        assert!(dropped(&mut state, &config, D, start + secs(130)).is_empty());

        // Beyond the bound of remembered prompts a tail is forgotten before any
        // announcement: its blocks are then left to KVCR's own eviction.
        let mut state = known(&config, 1, 2);
        hear(&mut state, &config, at, words("gone", None, None), ("a", Some(0)), vec![60_000], start);
        for session in 0..MAX_ANNOUNCED {
            let name = format!("s{session}");
            let said = words(name.as_str(), CONTINUES, None);
            let prompt = vec![70_000 + session as u64];
            hear(&mut state, &config, at, said, ("r", Some(4)), prompt, start);
        }
        assert_eq!((state.announced.len(), state.heard.forgotten), (MAX_ANNOUNCED, 1));
        assert!(tails(&state).is_empty());
    }

    #[test]
    fn the_reuse_limit_is_read_from_the_headers_the_frontend_captured() {
        let session = |id: &str, headers: Vec<(&str, Vec<&str>)>| {
            let headers: BTreeMap<String, Vec<String>> = headers
                .into_iter()
                .map(|(name, values)| {
                    (name.to_string(), values.into_iter().map(str::to_string).collect())
                })
                .collect();
            SessionContext::new(id.to_string(), None, None, None).with_agent_headers(Arc::new(headers))
        };
        // The frontend hands over every header of the two families, lower case: the limit
        // beside the next turn's size.
        let said = session("s1", vec![(LIMIT, vec!["2048"]), (NEXT, vec!["30016"])]);
        assert_eq!(reuse_limit(LIMIT, Some(&said)), Some(2048));
        assert_eq!(harness_words(NEXT, Some(&said)).unwrap().next_tokens, Some(30016));
        // Nothing later starts with this prompt.
        assert_eq!(reuse_limit(LIMIT, Some(&session("s1", vec![(LIMIT, vec!["0"])]))), Some(0));
        // Without the parameter the header is not read.
        assert_eq!(reuse_limit("", Some(&said)), None);
        // A header that did not come, one said twice, a value that is no whole number, a
        // session with no captured headers, a request without an agent session.
        assert_eq!(reuse_limit("x-claude-code-reuse", Some(&said)), None);
        for values in [vec!["1", "2"], vec!["many"], vec!["+8"], vec!["-1"], vec!["1.5"], vec![""]] {
            let wrong = session("s1", vec![(LIMIT, values.clone())]);
            assert_eq!(reuse_limit(LIMIT, Some(&wrong)), None, "{values:?}");
        }
        let bare = SessionContext::new("s1".to_string(), None, None, None);
        assert_eq!(reuse_limit(LIMIT, Some(&bare)), None);
        assert_eq!(reuse_limit(LIMIT, None), None);
        let nameless = session("", vec![(LIMIT, vec!["8"])]);
        assert_eq!(reuse_limit(LIMIT, Some(&nameless)), None);
        // A request whose limit is not read is handled as without the parameter, and counted: its
        // prompt is announced whole, nothing of it is dropped.
        let start = Instant::now();
        let config = limited(1, |_| {});
        let mut state = known(&config, 1, 6);
        state.store(D, &blocks(1, 0..6), POOL, start);
        let at = (Booked::Handoff, D);
        let said = hear(&mut state, &config, at, words("s1", CONTINUES, None), ("a", None), prompt(1, 6), start);
        assert_eq!((said.announced, said.limited), (Some((6, 6)), None));
        hear(&mut state, &config, at, words("s2", None, None), ("b", None), prompt(1, 6), start);
        assert_eq!((state.heard.limits_unread, state.heard.limited), (2, 0));
        assert!(tails(&state).is_empty());
        assert!(dropped(&mut state, &config, D, start + secs(60)).is_empty());
    }

    #[test]
    fn at_most_max_distrusted_sessions_are_remembered() {
        let config = limited(1, |_| {});
        let mut state = known(&config, 1, 2);
        for session in 0..MAX_DISTRUSTED + 3 {
            state.distrust(&format!("s{session}"));
            state.distrust(&format!("s{session}"));
        }
        assert_eq!((state.distrusted.len(), state.distrust_order.len()), (MAX_DISTRUSTED, MAX_DISTRUSTED));
        // The ones found out first are believed again.
        assert!(!state.distrusted.contains("s2") && state.distrusted.contains("s3"));
        let said = words("s2", None, None);
        let limit = state.limit(&config, Booked::Decode, said.unwrap(), Some(4), 6);
        assert_eq!(limit, Some(1));
        let said = words("s3", None, None);
        assert_eq!(state.limit(&config, Booked::Decode, said.unwrap(), Some(4), 6), None);
        assert_eq!(state.heard.limits_distrusted, 1);
    }

    #[test]
    fn a_tail_drop_that_a_socket_refuses_or_no_event_confirms_is_planned_again() {
        let config = limited(1, |config| {
            config.direct = true;
            config.drop_grace_ms = 0;
        });
        let start = Instant::now();
        let mut state = known(&config, 1, 6);
        state.store(D, &blocks(1, 0..6), POOL, start);
        let at = (Booked::Handoff, D);
        hear(&mut state, &config, at, words("s1", None, None), ("a", Some(8)), prompt(1, 6), start);
        let shared = Shared {
            config,
            state: Mutex::new(state),
        };
        let tail = vec![(D, vec![(Kind::Invalidate, D, vec![105, 104, 103, 102])])];
        // A worker that does not take the envelope: the drop is taken back, and the next
        // round plans it again.
        assert!(shared.round(5, &mut |_, _| false).is_empty());
        assert!(shared.state.lock().transfers.is_empty());
        assert_eq!(shared.round(5, &mut |_, _| true), tail);
        // A worker that takes it and confirms nothing: the drop is in flight and is not
        // named again, until it expires after `transfer_timeout_ms`. Then it is named
        // again, for as long as the tail is remembered.
        assert!(shared.round(5, &mut |_, _| true).is_empty());
        {
            let mut state = shared.state.lock();
            let timeout = Duration::from_millis(shared.config.transfer_timeout_ms);
            for transfer in state.transfers.values_mut() {
                transfer.at -= timeout;
            }
        }
        assert_eq!(shared.round(5, &mut |_, _| true), tail);
        assert_eq!(shared.state.lock().counters.expired_blocks, 4);
        // When the tail is forgotten the blocks are left where they are, as today: to
        // KVCR's own eviction.
        {
            let mut state = shared.state.lock();
            state.transfers.clear();
            age(&mut state, ENDED_LINGER);
        }
        assert!(shared.round(5, &mut |_, _| true).is_empty());
        assert!(shared.state.lock().in_pool(D, &105));
    }

    #[test]
    fn tail_drops_take_at_most_half_of_a_round_and_leave_a_waiting_prefix_its_actions() {
        // A round may name two actions of two blocks. The decode pool holds a tail of four
        // blocks and the prefix of a request that waits for its prefill hop.
        let config = limited(1, |config| {
            config.direct = true;
            config.drop_grace_ms = 0;
            config.max_actions_per_booking = 2;
            config.max_blocks_per_action = 2;
        });
        let start = Instant::now();
        let mut state = known(&config, 2, 6);
        state.store(D, &blocks(1, 0..6), POOL, start);
        state.store(D, &blocks(2, 0..4), POOL, start);
        let at = (Booked::Handoff, D);
        hear(&mut state, &config, at, words("s1", None, None), ("a", Some(8)), prompt(1, 6), start);
        state.wait("w", blocks(2, 0..4), start);
        let transfers = state.plan_transfers(&config, D, start);
        assert_eq!(
            transfers,
            vec![
                (Kind::Invalidate, D, vec![105, 104]),
                (Kind::Prefetch, P, vec![200, 201]),
            ]
        );
        assert_eq!(state.heard.tail_dropped_blocks, 2);
    }

    #[test]
    fn in_the_reserve_layout_the_tail_leaves_the_prefill_pool_and_is_not_spilled() {
        // The reserve arms: the prefill worker keeps what it computes in its pool, the
        // decode pool spills to it, and nothing is prefetched. A request that took the
        // prefill hop leaves its whole prompt in the prefill pool, the tail included: no
        // mark can keep it out, and the invalidation takes it out.
        let mut value = parameters(1, 10);
        value["spill"] = true.into();
        value["spill_whole_prompts"] = true.into();
        value["high_watermark"] = 0.9.into();
        value["low_watermark"] = 0.7.into();
        value["min_idle_ms"] = 0.into();
        value["local_prefill_tokens"] = 8.into();
        value["session_end"] = true.into();
        value["drop_grace_ms"] = 0.into();
        value["reuse_limit_header"] = LIMIT.into();
        let config: Config = serde_json::from_value(value).unwrap();
        config.validate().unwrap();
        let start = Instant::now();
        let mut state = known(&config, 2, 6);
        state.store(P, &blocks(1, 0..6), POOL, start);
        let at = (Booked::Handoff, D);
        let said = hear(&mut state, &config, at, words("s1", None, None), ("a", Some(8)), prompt(1, 6), start);
        // Nothing is announced in this layout; the tail is made all the same.
        assert_eq!((said.announced, said.limited), (None, Some((2, 4, 4))));
        assert_eq!(
            state.plan_transfers(&config, P, start),
            vec![(Kind::Invalidate, P, vec![105, 104, 103, 102])]
        );
        state.remove(P, &blocks(1, 2..6), POOL);
        assert_eq!(state.workers[P].pool, 2);
        // A decode pool that is tight spills its coldest prompt and leaves the tail where
        // it is: a block of it is dropped, not moved first.
        let mut state = known(&config, 2, 6);
        state.store(D, &blocks(1, 0..6), POOL, start);
        state.store(D, &blocks(2, 0..4), POOL, start + secs(1));
        state.touch_for(&blocks(1, 0..6), owner(Some("s1")), start);
        state.touch_for(&blocks(2, 0..4), owner(Some("s2")), start + secs(1));
        let later = start + secs(2);
        hear(&mut state, &config, at, words("s1", None, None), ("a", Some(8)), prompt(1, 6), later);
        let transfers = state.plan_transfers(&config, D, later);
        assert_eq!(transfers[0], (Kind::Invalidate, D, vec![105, 104, 103, 102]));
        let moved: Vec<u64> = transfers[1..].iter().flat_map(|(_, _, hashes)| hashes.clone()).collect();
        assert!(moved.iter().all(|hash| !blocks(1, 2..6).contains(hash)), "{transfers:?}");
    }

    // Tests added after a code review of `reuse_limit_header`: one per finding.

    #[test]
    fn a_request_that_says_nothing_leaves_alone_an_announcement_that_a_limit_cut_short() {
        let start = Instant::now();
        let at = (Booked::Handoff, D);
        let config = limited(1, |_| {});
        // The turn: six blocks, "next turn coming", and a later request starts with its
        // first three. Those three are announced: the head of the prompt.
        let turn = |state: &mut State| {
            let said = words("s1", CONTINUES, None);
            hear(state, &config, at, said, ("t1", Some(12)), prompt(1, 6), start);
            assert_eq!(kept(state, start), blocks(1, 0..3));
            assert!(state.announced.iter().any(|entry| entry.live() && entry.cut));
        };
        let live = |state: &State| state.announced.iter().filter(|entry| entry.live()).count();
        // A one-off call of the session before the turn that was announced: the same three
        // blocks and two of its own. It says nothing of the session, and its own limit
        // says that a later request starts with those three. The head stays kept for the
        // turn, as a whole prompt is left alone that such a call shares only its
        // first blocks with.
        let mut state = known(&config, 1, 6);
        turn(&mut state);
        let call = forked(&mut state, 3, 5);
        let said = hear(&mut state, &config, at, words("s1", None, None), ("x", Some(12)), call.clone(), start + secs(1));
        assert_eq!((said.announced, said.limited), (None, Some((3, 2, 2))));
        assert_eq!(kept(&state, start + secs(1)), blocks(1, 0..3));
        assert_eq!((live(&state), state.heard.replaced), (1, 0));
        // The same for a request that is the head and no more, whose limit is the head,
        // lies beyond it, or is no number: its harness does not say that the head is done
        // with.
        for limit in [Some(12), Some(16), Some(1000), None] {
            hear(&mut state, &config, at, words("s1", None, None), ("y", limit), prompt(1, 3), start + secs(2));
            assert_eq!((live(&state), state.heard.replaced), (1, 0), "{limit:?}");
        }
        // Such a request that takes the prefill hop puts the head last in line for its hop
        // (`Announced::hopping`); its decode booking ends that.
        hear(&mut state, &config, (Booked::Prefill, P), words("s1", None, None), ("z", Some(12)), prompt(1, 3), start + secs(3));
        assert!(state.announced.iter().any(|entry| entry.live() && entry.hopping));
        hear(&mut state, &config, at, words("s1", None, None), ("z", Some(12)), prompt(1, 3), start + secs(4));
        assert!(state.announced.iter().any(|entry| entry.live() && !entry.hopping));
        assert_eq!((live(&state), state.heard.replaced, state.heard.limit_overruns), (1, 0, 0));
        // The turn that was announced: the head and three blocks of its own. It says that
        // it continues, and its prompt takes the announcement's place.
        let mut next = prompt(1, 3);
        let mut parent = Some(102);
        for i in 3..6u64 {
            state.children.insert((parent, 7000 + i), 700 + i);
            parent = Some(700 + i);
            next.push(7000 + i);
        }
        let said = hear(&mut state, &config, at, words("s1", CONTINUES, None), ("t2", Some(24)), next, start + secs(5));
        assert_eq!((said.announced, state.heard.replaced, live(&state)), (Some((6, 6)), 1, 1));
        assert!(state.announced.iter().all(|entry| !entry.cut));

        // A request that starts with the head and whose own limit is below it: by its
        // harness nothing later starts with all of the head. The announcement is released.
        let mut state = known(&config, 1, 6);
        turn(&mut state);
        let call = forked(&mut state, 3, 5);
        hear(&mut state, &config, at, words("s1", None, None), ("x", Some(8)), call.clone(), start + secs(1));
        assert_eq!((live(&state), state.heard.replaced), (0, 1));
        assert!(kept(&state, start + secs(1)).is_empty());
        // One that says its session is over ends the announcement with the session.
        let mut state = known(&config, 1, 6);
        turn(&mut state);
        let call = forked(&mut state, 3, 5);
        let said = hear(&mut state, &config, at, words("s1", FINAL, None), ("x", Some(12)), call.clone(), start + secs(1));
        assert_eq!((live(&state), state.heard.replaced, said.ended), (0, 1, Some((1, 5))));
        // A session whose limits are believed no more: the cut was made on its harness's
        // word, and a request that starts with the head releases it, as before.
        let mut state = known(&config, 1, 6);
        turn(&mut state);
        let call = forked(&mut state, 3, 5);
        state.distrust("s1");
        hear(&mut state, &config, at, words("s1", None, None), ("x", Some(12)), call.clone(), start + secs(1));
        assert_eq!((live(&state), state.heard.replaced), (0, 1));
        // Another session's request that starts with the head never releases it.
        let mut state = known(&config, 1, 6);
        turn(&mut state);
        let call = forked(&mut state, 3, 5);
        hear(&mut state, &config, at, words("s2", None, None), ("x", Some(0)), call.clone(), start + secs(1));
        assert_eq!((live(&state), state.heard.replaced), (1, 0));

        // An announcement that no limit cut is released by any request of its session
        // that starts with it, as without a limit: here the whole prompt was announced.
        let mut state = known(&config, 1, 6);
        hear(&mut state, &config, at, words("s1", CONTINUES, None), ("t1", Some(24)), prompt(1, 3), start);
        assert!(state.announced.iter().all(|entry| !entry.cut));
        let call = forked(&mut state, 3, 5);
        hear(&mut state, &config, at, words("s1", None, None), ("x", Some(12)), call.clone(), start + secs(1));
        assert_eq!((live(&state), state.heard.replaced), (0, 1));
        // And without the parameter the whole prompt is announced, and the call, which
        // shares only its first three blocks, leaves it alone.
        let plain = harness(1, |_| {});
        let mut state = known(&plain, 1, 6);
        hear(&mut state, &plain, at, words("s1", CONTINUES, None), ("t1", Some(12)), prompt(1, 6), start);
        let call = forked(&mut state, 3, 5);
        hear(&mut state, &plain, at, words("s1", None, None), ("x", Some(12)), call, start + secs(1));
        assert_eq!(kept(&state, start + secs(1)), blocks(1, 0..6));
        assert_eq!((live(&state), state.heard.replaced), (1, 0));
        assert!(state.announced.iter().all(|entry| !entry.cut));
    }

    #[test]
    fn a_request_that_is_booked_again_has_one_tail_and_is_counted_once() {
        let start = Instant::now();
        let config = limited(1, |_| {});
        let mut state = known(&config, 1, 6);
        state.store(D, &blocks(1, 0..6), POOL, start);
        let at = (Booked::Handoff, D);
        let said = hear(&mut state, &config, at, words("s1", None, None), ("a", Some(8)), prompt(1, 6), start);
        assert_eq!(said.limited, Some((2, 4, 4)));
        // The same request is booked on its decode worker once more (a handoff that is sent
        // again). Its tail is the one of the last booking, not a second one, and the
        // request is counted once and gets no second `limited` line: a report lays these
        // beside the client's ledger, which has requests.
        let said = hear(&mut state, &config, at, words("s1", None, None), ("a", Some(8)), prompt(1, 6), start + secs(1));
        assert_eq!(said.limited, None);
        assert_eq!(tails(&state), vec![("a".to_string(), 2, blocks(1, 2..6))]);
        let of_a: Vec<&Announced> = state.announced.iter().filter(|entry| entry.tail()).collect();
        assert_eq!((of_a.len(), of_a[0].at), (1, start + secs(1)));
        assert_eq!((state.heard.limited, state.heard.tail_blocks), (1, 4));
        assert_eq!(dropped(&mut state, &config, D, start + secs(1)), vec![105, 104, 103, 102]);
        // Another request of the session, which shares the two blocks below that limit, is
        // another tail, and is counted.
        let other = forked(&mut state, 2, 5);
        let said = hear(&mut state, &config, at, words("s1", None, None), ("b", Some(8)), other, start + secs(2));
        assert_eq!(said.limited, Some((2, 3, 3)));
        assert_eq!((tails(&state).len(), state.heard.limited, state.heard.tail_blocks), (2, 2, 7));
        // Through bookings: the prefill booking, the handoff, and the handoff once more.
        let mut state = known(&config, 1, 6);
        state.store(D, &blocks(1, 0..6), POOL, start);
        let shared = Shared {
            config: config.clone(),
            state: Mutex::new(state),
        };
        let call = words("s1", None, None);
        shared.book_with(Some("tcp://p:1"), 1, "a", prompt(1, 6), call, Some(8));
        shared.book_with(Some("tcp://d0:1"), 2, "a", prompt(1, 6), call, Some(8));
        shared.book_with(Some("tcp://d0:1"), 2, "a", prompt(1, 6), call, Some(8));
        let state = shared.state.lock();
        assert_eq!(tails(&state), vec![("a".to_string(), 2, blocks(1, 2..6))]);
        let line = state.sessions(&shared.config, Instant::now()).unwrap();
        assert!(line.contains(" | limited 1 tail_blocks 4 ") && line.ends_with(" tails 1 distrusted 0"), "{line}");
    }

    #[test]
    fn a_tail_in_its_grace_gives_way_with_the_blocks_beyond_its_limit_only() {
        let start = Instant::now();
        let config = limited(1, |_| {});
        let mut state = known(&config, 3, 8);
        // The prefill pool of ten is full: six blocks of a prompt of session 1 and four of
        // session 2's. Another session announced the first two blocks of the first prompt,
        // and session 2 its own prompt.
        state.store(P, &blocks(1, 0..6), POOL, start);
        state.store(P, &blocks(2, 0..4), POOL, start);
        state.store(D, &blocks(3, 0..5), POOL, start);
        let at = (Booked::Handoff, D);
        hear(&mut state, &config, at, words("s9", CONTINUES, None), ("t", Some(8)), prompt(1, 2), start);
        hear(&mut state, &config, at, words("s2", CONTINUES, None), ("u", Some(16)), prompt(2, 4), start);
        // A one-off call of session 1 with the six blocks, booked with no prefill hop: a
        // later request starts with its first two. The four blocks beyond that limit are
        // kept for the grace, since the call still reads them, and are the tail's to give.
        let call = (Booked::Decode, D);
        hear(&mut state, &config, call, words("s1", None, None), ("a", Some(8)), prompt(1, 6), start + secs(1));
        assert_eq!(kept(&state, start + secs(2)).len(), 10);
        // A request of session 3 starts waiting for five blocks. Nothing in the pool is
        // free to go, so what was kept last gives way first: the tail, with its four
        // blocks and not the two below its limit, which are the announcement's; then the
        // newest announcement, from its last block.
        let third = prompt(3, 8);
        state.credit(&config, &query("c", 5, &third, 0), start + secs(2));
        assert_eq!(state.waiting.len(), 1);
        let (mut budget, mut actions) = (4, Transfers::new());
        state.make_room(&config, P, &mut budget, start + secs(2), &mut actions);
        assert_eq!(actions, vec![(Kind::Invalidate, P, vec![105, 104, 103, 102, 203])]);
    }

    #[test]
    fn a_tail_dooms_no_block_below_its_limit_and_the_head_can_still_be_spilled() {
        // The reserve arms, as in the test above them: the decode pool spills whole
        // prompts to the prefill pool.
        let mut value = parameters(1, 10);
        value["spill"] = true.into();
        value["spill_whole_prompts"] = true.into();
        value["high_watermark"] = 0.9.into();
        value["low_watermark"] = 0.7.into();
        value["min_idle_ms"] = 0.into();
        value["local_prefill_tokens"] = 8.into();
        value["session_end"] = true.into();
        value["drop_grace_ms"] = 0.into();
        value["reuse_limit_header"] = LIMIT.into();
        let config: Config = serde_json::from_value(value).unwrap();
        config.validate().unwrap();
        let start = Instant::now();
        let mut state = known(&config, 3, 6);
        state.store(D, &blocks(1, 0..6), POOL, start);
        state.touch_for(&blocks(1, 0..6), owner(Some("s1")), start);
        let at = (Booked::Handoff, D);
        hear(&mut state, &config, at, words("s1", None, None), ("a", Some(8)), prompt(1, 6), start);
        // What the tail dooms is the blocks from its limit on. The two below it are no
        // block a harness spoke of: they are not the tail's to drop, and `spill` and
        // `spill_prompts` leave alone every block that is kept or doomed.
        let mut doomed: Vec<u64> = state.sets(start).doomed.into_iter().collect();
        doomed.sort_unstable();
        assert_eq!(doomed, blocks(1, 2..6));
        assert!(state.sets(start).kept.is_empty());
        // The pool drops the tail. Two more prompts fill it, and it is tight: it spills
        // its coldest prompt, which is what is left of the first one, its head.
        let transfers = state.plan_transfers(&config, D, start);
        assert_eq!(transfers, vec![(Kind::Invalidate, D, vec![105, 104, 103, 102])]);
        let gone = removed_event(&[105, 104, 103, 102], Some("CPU"), Some("kvcr"));
        state.apply(&config, D, gone, start);
        for (session, at) in [(2, secs(1)), (3, secs(2))] {
            let name = format!("s{session}");
            state.store(D, &blocks(session, 0..4), POOL, start + at);
            state.touch_for(&blocks(session, 0..4), owner(Some(name.as_str())), start + at);
        }
        assert_eq!(state.workers[D].pool, 10);
        let transfers = state.plan_transfers(&config, D, start + secs(3));
        assert_eq!(transfers.first(), Some(&(Kind::Move, P, blocks(1, 0..2))), "{transfers:?}");
        assert_eq!(tails(&state).len(), 1);
    }

    #[test]
    fn a_limit_beyond_the_blocks_that_are_known_drops_nothing_until_they_are() {
        let start = Instant::now();
        let config = limited(1, |_| {});
        // The request is prefilled on its decode worker, and only the first four of its
        // eight blocks have a hash at the booking. Its harness says that a later request
        // starts with six of them: the limit lies beyond what is known.
        let mut state = known(&config, 1, 4);
        state.store(D, &blocks(1, 0..4), POOL, start);
        let at = (Booked::Decode, D);
        let said = hear(&mut state, &config, at, words("s1", None, None), ("a", Some(24)), prompt(1, 8), start);
        assert_eq!(said.limited, Some((6, 2, 0)));
        // The tail speaks of no block yet: nothing is kept, doomed, marked or dropped, in
        // the grace and after it, and nothing below the limit ever is.
        assert_eq!(tails(&state), vec![("a".to_string(), 6, Vec::new())]);
        for later in [secs(0), secs(6)] {
            let sets = state.sets(start + later);
            assert!(sets.kept.is_empty() && sets.doomed.is_empty());
            assert!(state.unwanted(&config, D).is_empty());
            assert!(dropped(&mut state, &config, D, start + later).is_empty());
        }
        // The worker stores the turn: the blocks get their hashes, and the pool has them.
        // A tail that has learned only blocks below its limit still speaks of none.
        for i in 4..6u64 {
            state.children.insert((Some(100 + i - 1), 1000 + i), 100 + i);
        }
        state.expire(&config, start + secs(7));
        assert_eq!(tails(&state), vec![("a".to_string(), 6, Vec::new())]);
        for i in 6..8u64 {
            state.children.insert((Some(100 + i - 1), 1000 + i), 100 + i);
        }
        state.store(D, &blocks(1, 4..8), POOL, start + secs(7));
        state.expire(&config, start + secs(7));
        assert_eq!(tails(&state), vec![("a".to_string(), 6, blocks(1, 6..8))]);
        assert_eq!(dropped(&mut state, &config, D, start + secs(20)), vec![107, 106]);
    }

    // `landing_timeout_ms` and `room_counts_drops`.

    /// `moving` with a prefill pool that is sent into the room its drops in flight are
    /// making, and the landing time that this needs.
    fn ahead(decodes: usize, switch: impl Fn(&mut Config)) -> Config {
        moving(decodes, |config| {
            config.prefetch_over_gpu = true;
            config.landing_timeout_ms = Some(config.transfer_timeout_ms);
            config.room_counts_drops = true;
            switch(config);
        })
    }

    #[test]
    fn the_landing_time_and_room_counts_drops_are_off_unless_asked_for_and_are_checked() {
        let config: Config = serde_json::from_value(parameters(1, 10)).unwrap();
        assert_eq!(config.landing_timeout_ms, None);
        assert!(!config.room_counts_drops);
        assert_eq!(config.landing(), LANDING_TIMEOUT);
        // Prefixes sent ahead, straight to KVCR, also when the prefill GPU holds them.
        let sends = |v: &mut serde_json::Value| {
            v["prefetch"] = true.into();
            v["local_prefill_tokens"] = 2048.into();
            v["direct"] = true.into();
            v["prefetch_over_gpu"] = true.into();
        };
        // The landing time is read only where a moved block counts as landing, and it is a
        // whole number of milliseconds above 0.
        assert_eq!(
            check(|v| v["landing_timeout_ms"] = 30_000.into()),
            Err("landing_timeout_ms needs prefetch_over_gpu or prefetch_booked".to_string())
        );
        for switch in ["prefetch_over_gpu", "prefetch_booked"] {
            assert!(
                check(|v| {
                    sends(v);
                    v["prefetch_over_gpu"] = false.into();
                    v[switch] = true.into();
                    v["landing_timeout_ms"] = 30_000.into();
                })
                .is_ok()
            );
        }
        assert_eq!(
            check(|v| {
                sends(v);
                v["landing_timeout_ms"] = 0.into();
            }),
            Err("landing_timeout_ms must be positive".to_string())
        );
        for wrong in [
            serde_json::json!(true),
            serde_json::json!(-1),
            serde_json::json!(1.5),
        ] {
            assert!(
                check(|v| {
                    sends(v);
                    v["landing_timeout_ms"] = wrong.clone();
                })
                .is_err()
            );
        }
        // It is never longer than a transfer is waited for, as before.
        let landing = |landing: Option<u64>, timeout: u64| {
            let mut config: Config = serde_json::from_value(parameters(1, 10)).unwrap();
            config.landing_timeout_ms = landing;
            config.transfer_timeout_ms = timeout;
            config.landing()
        };
        assert_eq!(landing(Some(20_000), 30_000), secs(20));
        assert_eq!(landing(Some(60_000), 30_000), secs(30));
        assert_eq!(landing(None, 2_000), secs(2));

        // Room counted from drops in flight needs prefixes that are sent ahead, straight to
        // KVCR.
        assert_eq!(
            check(|v| v["room_counts_drops"] = true.into()),
            Err("room_counts_drops needs prefetch".to_string())
        );
        assert_eq!(
            check(|v| {
                sends(v);
                v["direct"] = false.into();
                v["landing_timeout_ms"] = 30_000.into();
                v["room_counts_drops"] = true.into();
            }),
            Err("room_counts_drops needs direct".to_string())
        );
        // And never a landing time below the transfer timeout: not the five seconds of a
        // plugin that is told nothing, and not a time that the transfer timeout was raised
        // above.
        let short = |timeout: u64| {
            Err(format!(
                "room_counts_drops needs landing_timeout_ms of at least transfer_timeout_ms \
                 ({timeout})"
            ))
        };
        assert_eq!(
            check(|v| {
                sends(v);
                v["room_counts_drops"] = true.into();
            }),
            short(30_000)
        );
        assert_eq!(
            check(|v| {
                sends(v);
                v["landing_timeout_ms"] = 29_999.into();
                v["room_counts_drops"] = true.into();
            }),
            short(30_000)
        );
        assert_eq!(
            check(|v| {
                sends(v);
                v["landing_timeout_ms"] = 30_000.into();
                v["transfer_timeout_ms"] = 60_000.into();
                v["room_counts_drops"] = true.into();
            }),
            short(60_000)
        );
        assert!(
            check(|v| {
                sends(v);
                v["landing_timeout_ms"] = 30_000.into();
                v["room_counts_drops"] = true.into();
            })
            .is_ok()
        );
        // Only `true` and `false` are taken.
        assert!(check(|v| v["room_counts_drops"] = 1.into()).is_err());
        // Both in a parameter string as a launcher passes it, on top of its own.
        let arm = concat!(
            r#"{"insure":true,"prefetch":true,"prefetch_moves":true,"pool_headroom_blocks":128,"#,
            r#""waiting_ttl_ms":600000,"max_actions_per_booking":8,"max_inflight_blocks":1024,"#,
            r#""direct":true,"prefetch_over_gpu":true,"prefetch_booked":true,"#,
            r#""release_promoted":true,"landing_timeout_ms":30000,"room_counts_drops":true}"#,
        );
        let mut value = parameters(1, 404);
        value["workers"][0]["pool_blocks"] = 5252.into();
        value["local_prefill_tokens"] = 4332.into();
        let arm: serde_json::Value = serde_json::from_str(arm).unwrap();
        for (key, setting) in arm.as_object().unwrap() {
            value[key.as_str()] = setting.clone();
        }
        let config: Config = serde_json::from_value(value).unwrap();
        config.validate().unwrap();
        assert!(config.room_counts_drops);
        assert_eq!(config.landing(), secs(30));
    }

    #[test]
    fn the_landing_time_is_a_parameter() {
        let start = Instant::now();
        let first = vec![(D, vec![(Kind::Move, P, blocks(1, 0..4))])];
        // The state of `with_either_switch_a_moved_block_keeps_its_slot_until_its_pool_reports_it`:
        // four moved blocks that the decode pool has dropped and the prefill pool has not
        // reported, with a second request waiting for their slots. Whether the slots are
        // still taken `before` and are given back `after`.
        let gives_back = |landing: Option<u64>, timeout: u64, (before, after): (u64, u64)| {
            let config = moving(1, |config| {
                config.prefetch_over_gpu = true;
                config.landing_timeout_ms = landing;
                config.transfer_timeout_ms = timeout;
            });
            let shared = two_waiting_for_four_slots(config, true);
            let config = &shared.config;
            assert_eq!(shared.round(1, &mut |_, _| true), first);
            let mut state = shared.state.lock();
            state.removed(D, &blocks(1, 0..4), POOL, start);
            state.expire(config, start + Duration::from_millis(before));
            let taken = (state.landing.len(), state.room(config, P)) == (4, 0);
            let none_yet = state.counters.landing_expired == 0;
            state.expire(config, start + Duration::from_millis(after));
            let given = (state.landing.len(), state.room(config, P)) == (0, 4);
            taken && none_yet && given && state.counters.landing_expired == 4
        };
        // Told nothing, or told five seconds: as before.
        assert!(gives_back(None, 30_000, (4_999, 5_000)));
        assert!(gives_back(Some(5_000), 30_000, (4_999, 5_000)));
        // For a prefill pool whose store events can come later than that.
        assert!(gives_back(Some(30_000), 30_000, (29_999, 30_000)));
        assert!(gives_back(Some(1_000), 30_000, (999, 1_000)));
        // Never longer than a transfer is waited for.
        assert!(gives_back(Some(60_000), 30_000, (29_999, 30_000)));
        assert!(gives_back(None, 2_000, (1_999, 2_000)));
    }

    #[test]
    fn with_a_landing_time_the_inventory_line_says_what_became_of_the_moved_blocks() {
        let start = Instant::now();
        // Four blocks are moved into the prefill pool. The decode pool reports the drop, the
        // prefill pool reports two of them two seconds later and the other two never, and it
        // drops a block that no action named. The inventory line four seconds after the
        // drop and thirty seconds after it.
        let lines = |landing: Option<u64>| {
            let config = moving(1, |config| {
                config.prefetch_over_gpu = true;
                config.landing_timeout_ms = landing;
            });
            let shared = two_waiting_for_four_slots(config, true);
            let config = &shared.config;
            assert_eq!(shared.round(1, &mut |_, _| true).len(), 1);
            let mut state = shared.state.lock();
            state.removed(D, &blocks(1, 0..4), POOL, start);
            state.store(P, &blocks(1, 0..2), POOL, start + secs(2));
            state.removed(P, &blocks(3, 5..6), POOL, start + secs(3));
            state.expire(config, start + secs(4));
            let early = state.summary(config);
            state.expire(config, start + secs(30));
            (early, state.summary(config))
        };
        // Without the parameter the line is the one it was.
        let (early, late) = lines(None);
        assert!(early.ends_with(" invalidate_confirm_mean_ms 0 invalidate_confirm_max_ms 0"));
        // With it the new fields follow the old ones: two blocks are landing still, two
        // have landed after two seconds, and the prefill pool dropped one block unasked.
        let landing = "landing_mean_ms 2000 landing_max_ms 2000 prefill_unasked_drops 1";
        assert_eq!(
            lines(Some(30_000)).0,
            format!("{early} landing 2 landed 2 landing_expired 0 {landing}")
        );
        // The two that never came are forgotten when the landing time is over.
        assert_eq!(
            lines(Some(30_000)).1,
            format!("{late} landing 0 landed 2 landing_expired 2 {landing}")
        );
        assert_eq!(
            lines(Some(5_000)).1,
            format!("{late} landing 0 landed 2 landing_expired 2 {landing}")
        );
    }

    #[test]
    fn with_room_counts_drops_a_prefix_is_sent_in_the_round_that_makes_its_room() {
        // The state of `with_direct_room_for_a_waiting_prefix_is_made_once_and_then_filled`:
        // a waiting request's four blocks in the decode pool, and a prefill pool full of
        // blocks nobody needs.
        let waiting_for_a_full_pool = |config: Config| {
            let now = Instant::now();
            let mut state = known(&config, 1, 8);
            state.store(D, &blocks(1, 0..4), POOL, now);
            let others: Vec<u64> = (901..=910).collect();
            state.store(P, &others, POOL, now);
            let waiting = prompt(1, 8);
            state.credit(&config, &query("a", 5, &waiting, 0), now);
            assert_eq!(state.waiting.len(), 1);
            Shared {
                config,
                state: Mutex::new(state),
            }
        };
        let drops = (P, vec![(Kind::Invalidate, P, vec![901, 902, 903, 904])]);
        let moves = (D, vec![(Kind::Move, P, blocks(1, 0..4))]);
        // Without the switch the prefix waits for the event that reports the drop.
        let shared = waiting_for_a_full_pool(moving(1, |config| config.prefetch_over_gpu = true));
        assert_eq!(shared.round(5, &mut |_, _| true), vec![drops.clone()]);
        assert!(shared.round(5, &mut |_, _| true).is_empty());
        shared.state.lock().remove(P, &[901, 902, 903, 904], POOL);
        assert_eq!(shared.round(5, &mut |_, _| true), vec![moves.clone()]);

        // With it the prefill pool is told to drop four blocks, and in the same round the
        // decode pool is told to move the prefix into the slots they leave.
        let shared = waiting_for_a_full_pool(ahead(1, |_| {}));
        let config = &shared.config;
        assert_eq!(shared.round(5, &mut |_, _| true), vec![drops, moves]);
        // The four slots are made once and filled once, however many rounds pass before
        // the events come and in whatever order they do.
        assert!(shared.round(5, &mut |_, _| true).is_empty());
        shared.state.lock().remove(P, &[901, 902, 903, 904], POOL);
        assert!(shared.round(5, &mut |_, _| true).is_empty());
        let now = Instant::now();
        shared.state.lock().removed(D, &blocks(1, 0..4), POOL, now);
        assert_eq!(shared.state.lock().landing.len(), 4);
        assert!(shared.round(5, &mut |_, _| true).is_empty());
        shared.state.lock().store(P, &blocks(1, 0..4), POOL, now);
        assert!(shared.round(5, &mut |_, _| true).is_empty());
        let state = shared.state.lock();
        let c = &state.counters;
        assert_eq!((c.invalidated_blocks, c.moved_blocks), (4, 4));
        assert_eq!((c.confirmed_blocks, state.transfers.len()), (8, 0));
        assert_eq!((state.workers[P].pool, state.slack(config, P)), (10, 0));
        assert_eq!(state.workers[P].unasked, 0);
    }

    #[test]
    fn with_room_counts_drops_a_slot_promised_to_a_block_on_its_way_in_is_not_free_again() {
        let config = ahead(1, |_| {});
        let now = Instant::now();
        // Two prefixes of four blocks in the decode pool, and a prefill pool full of blocks
        // nobody needs. The first request waits.
        let mut state = known(&config, 2, 8);
        state.store(D, &blocks(1, 0..4), POOL, now);
        state.store(D, &blocks(2, 0..4), POOL, now);
        let others: Vec<u64> = (901..=910).collect();
        state.store(P, &others, POOL, now);
        let (first, second) = (prompt(1, 8), prompt(2, 8));
        state.credit(&config, &query("a", 5, &first, 0), now);
        let shared = Shared {
            config,
            state: Mutex::new(state),
        };
        let config = &shared.config;
        // Four blocks are dropped for it, and its four are sent into their slots.
        assert_eq!(shared.round(5, &mut |_, _| true).len(), 2);
        {
            let mut state = shared.state.lock();
            // No event has come. The pool has no slot to give, and the four that are being
            // freed are promised: it is four short, not level.
            assert_eq!((state.room(config, P), state.freeing(P)), (0, 4));
            assert_eq!((state.slack(config, P), state.fillable(config, P)), (-4, 0));
            // The second request starts to wait.
            state.credit(config, &query("b", 5, &second, 0), now);
            assert_eq!(state.waiting.len(), 2);
        }
        // Its four blocks need four slots more. Counted from a room cut off at nothing, the
        // four slots being freed would look free again, nothing would be dropped for them,
        // and eight blocks would be sent into four slots.
        let sent = shared.round(5, &mut |_, _| true);
        assert_eq!(
            sent,
            vec![
                (P, vec![(Kind::Invalidate, P, vec![905, 906, 907, 908])]),
                (D, vec![(Kind::Move, P, blocks(2, 0..4))]),
            ]
        );
        assert!(shared.round(5, &mut |_, _| true).is_empty());
        // When every event has come the pool is full to the slot, and KVCR had nothing to
        // evict by itself.
        let mut state = shared.state.lock();
        state.remove(P, &[901, 902, 903, 904, 905, 906, 907, 908], POOL);
        for session in 1..=2 {
            state.removed(D, &blocks(session, 0..4), POOL, now);
            state.store(P, &blocks(session, 0..4), POOL, now);
        }
        assert!(state.transfers.is_empty() && state.landing.is_empty());
        assert_eq!((state.workers[P].pool, state.slack(config, P)), (10, 0));
        assert_eq!(state.workers[P].unasked, 0);
    }

    #[test]
    fn with_room_counts_drops_a_moved_block_whose_store_event_is_late_keeps_its_slot() {
        let start = Instant::now();
        let first = vec![(D, vec![(Kind::Move, P, blocks(1, 0..4))])];
        // Four moved blocks that the decode pool dropped six seconds ago and the prefill
        // pool has not reported, and a second request waiting for four slots. What the
        // next round sends.
        let six_seconds_on = |config: Config| {
            let shared = two_waiting_for_four_slots(config, true);
            assert_eq!(shared.round(1, &mut |_, _| true), first);
            {
                let mut state = shared.state.lock();
                state.removed(D, &blocks(1, 0..4), POOL, start);
                state.expire(&shared.config, start + secs(6));
            }
            shared.round(1, &mut |_, _| true)
        };
        // The blocks are in the prefill pool, unreported: nothing is sent into their slots.
        assert!(six_seconds_on(ahead(1, |_| {})).is_empty());
        // What `validate` keeps out. With the five seconds of a plugin that is told nothing
        // the slots look free and are filled at once: a pool of ten is named fourteen blocks.
        let mut config = ahead(1, |_| {});
        config.landing_timeout_ms = None;
        assert!(config.validate().is_err());
        assert_eq!(
            six_seconds_on(config),
            vec![(D, vec![(Kind::Move, P, blocks(2, 0..4))])]
        );
    }

    #[test]
    fn with_room_counts_drops_a_prefix_goes_to_the_prefill_pool_that_is_making_room() {
        let start = Instant::now();
        // Two prefill pools of ten (0 and 1) and a decode pool (2) that holds a waiting
        // request's four blocks. The first prefill pool is full and has been told to drop
        // five blocks, which it has not reported. The second has one free slot. What a
        // round sends.
        let sent = |counts_drops: bool| {
            let mut config = two_prefill(10);
            config.direct = true;
            config.prefetch_over_gpu = true;
            if counts_drops {
                config.landing_timeout_ms = Some(config.transfer_timeout_ms);
                config.room_counts_drops = true;
            }
            config.validate().unwrap();
            let mut state = known(&config, 1, 6);
            state.workers[2].router_id = Some(71);
            state.store(2, &blocks(1, 0..4), POOL, start);
            let full: Vec<u64> = (901..=910).collect();
            state.store(0, &full, POOL, start);
            let nearly: Vec<u64> = (921..=929).collect();
            state.store(1, &nearly, POOL, start);
            let (mut budget, mut actions) = (4, Transfers::new());
            let dropping: Vec<u64> = (901..=905).collect();
            state.send(
                &config,
                (Kind::Invalidate, 0, 0),
                dropping,
                &mut budget,
                start,
                &mut actions,
            );
            let asked = prompt(1, 6);
            state.credit(&config, &query("a", 71, &asked, 0), start);
            assert_eq!(state.waiting.len(), 1);
            let shared = Shared {
                config,
                state: Mutex::new(state),
            };
            shared.round(1, &mut |_, _| true)
        };
        // Without the switch the pool with the free slot is the one with the most room: it
        // is told to drop three blocks more, and one block is sent.
        assert_eq!(
            sent(false),
            vec![
                (1, vec![(Kind::Invalidate, 1, vec![921, 922, 923])]),
                (2, vec![(Kind::Prefetch, 1, blocks(1, 0..1))]),
            ]
        );
        // With it the prefix goes whole to the pool that is making the room, and nothing
        // more is dropped anywhere.
        assert_eq!(
            sent(true),
            vec![(2, vec![(Kind::Prefetch, 0, blocks(1, 0..4))])]
        );
    }

    /// A pool with more slots than a signed 64-bit count holds: no real pool, but a size
    /// the parameter takes. Its room is counted without a sign, as it was before the signed
    /// count that `room_counts_drops` reads, and that count stops at its largest value.
    #[test]
    fn the_room_of_a_pool_larger_than_a_signed_count_is_what_it_was() {
        for pool_blocks in [1usize << 63, usize::MAX] {
            let mut value = parameters(1, 10);
            value["workers"][0]["pool_blocks"] = (pool_blocks as u64).into();
            let config: Config = serde_json::from_value(value).unwrap();
            config.validate().unwrap();
            let mut state = known(&config, 1, 8);
            state.store(P, &blocks(1, 0..4), POOL, Instant::now());
            assert_eq!(state.room(&config, P), pool_blocks - 4);
            assert!(state.slack(&config, P) >= i64::MAX - 4);
            assert_eq!(state.fillable(&config, P), pool_blocks - 4);
        }
    }

    #[test]
    fn with_room_counts_drops_a_pool_that_only_looks_over_full_drops_nothing() {
        // A prefill pool of ten whose inventory shows twelve blocks: KVCR made the room for
        // two stores by evicting two blocks, and the stores were reported first. Nothing
        // waits and nothing is on its way in. What a round sends, and the signed count.
        let sent = |config: Config| {
            let now = Instant::now();
            let mut state = known(&config, 1, 8);
            let others: Vec<u64> = (901..=912).collect();
            state.store(P, &others, POOL, now);
            assert_eq!(state.workers[P].pool, 12);
            let slack = state.slack(&config, P);
            let shared = Shared {
                config,
                state: Mutex::new(state),
            };
            let sent = shared.round(1, &mut |_, _| true);
            let dropped = shared.state.lock().counters.invalidated_blocks;
            (sent, dropped, slack)
        };
        // Without the switch the pool has no room, and nothing is dropped.
        let (plain, dropped, _) = sent(moving(1, |config| config.prefetch_over_gpu = true));
        assert!(plain.is_empty(), "{plain:?}");
        assert_eq!(dropped, 0);
        // With it the pool is as full as it can be and no fuller: it is short only by what
        // it is promised, which is nothing, so it is not told to drop the two.
        let (ahead_of_events, dropped, slack) = sent(ahead(1, |_| {}));
        assert!(ahead_of_events.is_empty(), "{ahead_of_events:?}");
        assert_eq!(dropped, 0);
        assert_eq!(slack, 0);
    }

    // The host-tier lease (`host_lease`).

    /// `config` without pools, asking the prefill workers' host tiers to hold what a
    /// harness announces.
    fn leasing(decodes: usize, switch: impl Fn(&mut Config)) -> Config {
        let mut config = config(decodes);
        config.host_lease = true;
        switch(&mut config);
        config.validate().unwrap();
        config
    }

    /// A plugin that no worker has sent an event yet: of a prompt it knows only what the
    /// request itself brings.
    fn unseen(config: Config) -> Shared {
        let state = State::new(config.workers.len());
        Shared {
            config,
            state: Mutex::new(state),
        }
    }

    /// Lease actions in the order a booking carries them: the action, the lease's name, and
    /// for a `cpu.retain` the seconds the lease is to last.
    type LeaseActions = Vec<(String, String, Option<f64>)>;

    /// The lease actions among a booking's actions.
    fn leased(actions: &[KvHintAction]) -> LeaseActions {
        let of_tier = |action: &&KvHintAction| action.action_type.starts_with("cpu.");
        actions
            .iter()
            .filter(of_tier)
            .map(|action| {
                assert_eq!(action.action_version, "1.0");
                let name = action.payload["lease_id"].as_str().unwrap().to_string();
                let ttl = action.payload.get("ttl_s").map(|ttl| ttl.as_f64().unwrap());
                assert_eq!(action.payload.len(), 1 + usize::from(ttl.is_some()));
                (action.action_type.clone(), name, ttl)
            })
            .collect()
    }

    fn retain(session: &str) -> (String, String, Option<f64>) {
        let name = format!("kvcr-peer-fetch:{session}");
        ("cpu.retain".to_string(), name, Some(300.0))
    }

    fn release(session: &str) -> (String, String, Option<f64>) {
        let name = format!("kvcr-peer-fetch:{session}");
        ("cpu.release".to_string(), name, None)
    }

    /// The leases the plugin remembers: the session, the prefill worker, the blocks of the
    /// prompt that was asked for, whether the request that asked is in its hop, and why a
    /// release is due.
    fn leases(shared: &Shared) -> Vec<(String, usize, usize, bool, Option<Due>)> {
        let state = shared.state.lock();
        let leases = state.leases.iter();
        leases
            .map(|lease| {
                let due = lease.due.map(|(_, why)| why);
                let asking = lease.asking.is_some();
                (
                    lease.session.clone(),
                    lease.worker,
                    lease.prompt.len(),
                    asking,
                    due,
                )
            })
            .collect()
    }

    /// Let `by` pass for the leases.
    fn later(shared: &Shared, by: Duration) {
        for lease in &mut shared.state.lock().leases {
            lease.until -= by;
            if let Some((since, _)) = &mut lease.due {
                *since -= by;
            }
        }
    }

    /// A turn that takes the prefill hop: the lease actions of its prefill booking and of
    /// its decode booking.
    fn hop(
        shared: &Shared,
        id: &str,
        (session, word): (&str, Option<bool>),
        prompt: Vec<u64>,
    ) -> (LeaseActions, LeaseActions) {
        let said = Some((session, word));
        let on_prefill = shared.booked(Some("tcp://p:1"), 1, id, prompt.clone(), said);
        let on_decode = shared.booked(Some("tcp://d0:1"), 2, id, prompt, said);
        (leased(&on_prefill), leased(&on_decode))
    }

    /// A turn that the router prefills on its decode worker: the lease actions of its one
    /// booking.
    fn local(
        shared: &Shared,
        id: &str,
        (session, word): (&str, Option<bool>),
        prompt: Vec<u64>,
    ) -> LeaseActions {
        leased(&shared.booked(Some("tcp://d0:1"), 2, id, prompt, Some((session, word))))
    }

    /// The lease actions that the prefill booking of a request without a session carries.
    fn carrier(shared: &Shared, id: &str) -> LeaseActions {
        leased(&shared.actions(Some("tcp://p:1"), 1, id, vec![9001, 9002]))
    }

    #[test]
    fn the_host_lease_is_off_unless_asked_for_and_is_checked() {
        let config: Config = serde_json::from_value(parameters(1, 0)).unwrap();
        assert!(!config.host_lease);
        assert_eq!(config.host_lease_ttl_ms, None);
        // Workers without pools, as a launcher that wants no pool traffic passes them.
        let poolless = |edit: &dyn Fn(&mut serde_json::Value)| {
            let mut value = parameters(1, 0);
            edit(&mut value);
            let config: Config =
                serde_json::from_value(value).map_err(|error| error.to_string())?;
            config.validate().map(|()| config)
        };
        // The switch is enough: no pool, no threshold and no other parameter. A lease then
        // lasts five minutes.
        let config = poolless(&|v| v["host_lease"] = true.into()).unwrap();
        assert!(config.host_lease);
        assert_eq!(config.lease_ttl(), secs(300));
        let config = poolless(&|v| {
            v["host_lease"] = true.into();
            v["host_lease_ttl_ms"] = 150_000.into();
        })
        .unwrap();
        assert_eq!(config.lease_ttl(), secs(150));
        // The time is read only where a lease is asked for.
        for switch in [None, Some(false)] {
            assert_eq!(
                check(|v| {
                    if let Some(switch) = switch {
                        v["host_lease"] = switch.into();
                    }
                    v["host_lease_ttl_ms"] = 300_000.into();
                }),
                Err("host_lease_ttl_ms needs host_lease".to_string())
            );
        }
        // It is a whole number of milliseconds above 0, and no more than the host tier takes.
        let timed = |ttl: serde_json::Value| {
            check(|v| {
                v["host_lease"] = true.into();
                v["host_lease_ttl_ms"] = ttl.clone();
            })
        };
        assert_eq!(
            timed(0.into()),
            Err("host_lease_ttl_ms must be positive".to_string())
        );
        assert!(timed(1.into()).is_ok());
        assert!(timed(3_600_000.into()).is_ok());
        assert_eq!(
            timed(3_600_001.into()),
            Err(
                "host_lease_ttl_ms must be at most 3600000: the host tier keeps no lease longer"
                    .to_string()
            )
        );
        for wrong in [
            serde_json::json!(true),
            serde_json::json!(-1),
            serde_json::json!(1.5),
            serde_json::json!("300000"),
        ] {
            assert!(timed(wrong).is_err());
        }
        // Only `true` and `false` are taken.
        assert!(check(|v| v["host_lease"] = 1.into()).is_err());
        // A booking's fetch and its `cpu.retain` have to fit beside the moves and prefetches
        // that it carries without `direct`.
        assert_eq!(MAX_HINT_ACTIONS, dynamo_kv_hints::MAX_KV_HINT_ACTIONS);
        let carrying = |actions: usize, direct: bool| {
            check(|v| {
                v["host_lease"] = true.into();
                v["max_actions_per_booking"] = actions.into();
                v["max_blocks_per_action"] = 8.into();
                v["direct"] = direct.into();
            })
        };
        assert!(carrying(30, false).is_ok());
        assert_eq!(
            carrying(31, false),
            Err(
                "host_lease needs max_actions_per_booking of at most 30 without direct".to_string()
            )
        );
        assert!(carrying(31, true).is_ok());
        // The parameters of the preset that holds on announcement, on top of what a launcher
        // passes for one prefill and one decode worker without pools.
        let arm = r#"{"host_lease":true,"host_lease_ttl_ms":300000,"min_fetch_blocks":1000000}"#;
        let arm: serde_json::Value = serde_json::from_str(arm).unwrap();
        let config = poolless(&|v| {
            v["min_fetch_blocks"] = 16.into();
            v["local_prefill_tokens"] = 4332.into();
            for (key, setting) in arm.as_object().unwrap() {
                v[key.as_str()] = setting.clone();
            }
        })
        .unwrap();
        assert!(config.host_lease && config.min_fetch_blocks > config.max_prefix_blocks);
        assert!(!config.spill && !config.prefetch && !config.direct && !config.session_end);
        assert_eq!(config.announce_ttl_ms, 0);
        assert!(config.workers.iter().all(|worker| worker.pool_blocks == 0));
    }

    #[test]
    fn with_host_lease_off_no_lease_action_is_sent_and_the_bookings_are_as_before() {
        // Two turns of session 1 that take the prefill hop, a turn of session 2 on its decode
        // worker, and a request without a session, with what each one's harness says. The
        // decode worker's host tier holds the head of session 1's prompt, so that a
        // prefill booking carries a fetch.
        let run = |lease: bool, words: [Option<(&str, Option<bool>)>; 5]| {
            let mut config = config(1);
            config.host_lease = lease;
            config.validate().unwrap();
            let now = Instant::now();
            let mut state = known(&config, 2, 6);
            state.store(D, &blocks(1, 0..4), HOST, now);
            let shared = Shared {
                config,
                state: Mutex::new(state),
            };
            let carried = vec![
                shared.booked(Some("tcp://p:1"), 1, "a", prompt(1, 4), words[0]),
                shared.booked(Some("tcp://d0:1"), 2, "a", prompt(1, 4), words[1]),
                shared.booked(Some("tcp://p:1"), 1, "b", prompt(1, 6), words[2]),
                shared.booked(Some("tcp://d0:1"), 2, "b", prompt(1, 6), words[3]),
                shared.booked(Some("tcp://d0:1"), 2, "c", prompt(2, 6), words[4]),
                shared.actions(Some("tcp://p:1"), 1, "d", prompt(2, 3)),
            ];
            let state = shared.state.lock();
            let line = state.lease_line(&shared.config);
            (
                carried,
                state.leases.len(),
                line,
                state.summary(&shared.config),
            )
        };
        let spoken = [
            Some(("s1", CONTINUES)),
            Some(("s1", CONTINUES)),
            Some(("s1", FINAL)),
            Some(("s1", FINAL)),
            Some(("s2", CONTINUES)),
        ];
        // Without a session, as `actions` books: two fetches and nothing else.
        let plain = run(false, [None; 5]);
        let fetches = |carried: &[Vec<KvHintAction>]| {
            let sent = carried.iter().flatten();
            sent.filter(|action| action.action_type == "kv.fetch")
                .count()
        };
        assert_eq!((fetches(&plain.0), plain.0.concat().len()), (2, 2));
        assert_eq!((plain.1, &plain.2), (0, &None));
        // With the switch off, what a harness says changes nothing: no action, nothing
        // remembered, no `leases` line, and the inventory line is the one it was.
        assert_eq!(run(false, spoken), plain);
        assert_eq!(run(false, [Some(("s1", None)); 5]), plain);
        // With it on and nothing announced, the bookings carry what they carried.
        let silent = run(true, [None; 5]);
        assert_eq!((&silent.0, silent.1, &silent.3), (&plain.0, 0, &plain.3));
        assert_eq!(run(true, [Some(("s1", None)); 5]).0, plain.0);
        // With it on and a harness that speaks, the lease actions are added to them: one
        // lease asked for and one released.
        let on = run(true, spoken);
        let added: Vec<_> = on.0.iter().map(|actions| leased(actions)).collect();
        let none = Vec::new;
        assert_eq!(
            added,
            vec![
                vec![retain("s1")],
                none(),
                none(),
                none(),
                none(),
                vec![release("s1")]
            ]
        );
        let others: Vec<Vec<KvHintAction>> =
            on.0.iter()
                .map(|actions| {
                    let of_kvcr = |action: &&KvHintAction| !action.action_type.starts_with("cpu.");
                    actions.iter().filter(of_kvcr).cloned().collect()
                })
                .collect();
        assert_eq!((&others, &on.3), (&plain.0, &plain.3));
    }

    #[test]
    fn a_prefill_booking_of_a_request_that_announces_a_next_turn_asks_for_its_sessions_lease() {
        let shared = unseen(leasing(1, |_| {}));
        let turn = prompt(1, 6);
        let said = Some(("s1", CONTINUES));
        let actions = shared.booked(Some("tcp://p:1"), 1, "t1", turn.clone(), said);
        assert_eq!(actions.len(), 1);
        assert_eq!(
            (
                actions[0].action_type.as_str(),
                actions[0].action_version.as_str()
            ),
            ("cpu.retain", "1.0")
        );
        assert_eq!(
            serde_json::to_value(&actions[0].payload).unwrap(),
            serde_json::json!({"lease_id": "kvcr-peer-fetch:s1", "ttl_s": 300.0})
        );
        {
            // The lease is remembered with the request's own blocks: no worker has
            // reported one of them, and nothing is known of their ancestry.
            let state = shared.state.lock();
            assert!(state.children.is_empty() && state.meta.is_empty());
            assert_eq!(state.leases.len(), 1);
            let lease = &state.leases[0];
            assert_eq!((lease.session.as_str(), lease.worker), ("s1", P));
            assert_eq!(lease.prompt, turn);
            assert_eq!(lease.asking.as_deref(), Some("t1"));
            assert!(lease.due.is_none());
        }
        // The request's decode booking carries nothing: the lease is the prefill worker's.
        assert!(
            shared
                .booked(Some("tcp://d0:1"), 2, "t1", turn, said)
                .is_empty()
        );
        // Nothing is asked for a request that says nothing, one that says its session is
        // over, and one without a session.
        for (id, said) in [
            ("n", Some(("s2", None))),
            ("f", Some(("s3", FINAL))),
            ("x", None),
        ] {
            assert!(
                shared
                    .booked(Some("tcp://p:1"), 1, id, prompt(2, 6), said)
                    .is_empty()
            );
        }
        // Nor on a decode worker, for a turn it prefills itself, nor for a prompt without a
        // full block, nor on a worker the plugin does not know.
        assert!(local(&shared, "l", ("s4", CONTINUES), prompt(2, 6)).is_empty());
        let said = Some(("s5", CONTINUES));
        assert!(
            shared
                .booked(Some("tcp://p:1"), 1, "e", Vec::new(), said)
                .is_empty()
        );
        let said = Some(("s6", CONTINUES));
        assert!(
            shared
                .booked(Some("tcp://x:1"), 9, "u", prompt(2, 6), said)
                .is_empty()
        );
        assert_eq!(leases(&shared), vec![("s1".to_string(), P, 6, false, None)]);
        let state = shared.state.lock();
        assert_eq!(
            state.lease_line(&shared.config).unwrap(),
            "live 1 asking 0 due 0 | asked 1 renewed 0 released 0 kept 0 lapsed 0 forgotten 0"
        );
        // A prompt is remembered as far as `max_prefix_blocks` reaches, like every prompt.
        drop(state);
        let shared = unseen(leasing(1, |config| config.max_prefix_blocks = 4));
        hop(&shared, "t1", ("s1", CONTINUES), prompt(1, 6));
        assert_eq!(shared.state.lock().leases[0].prompt, prompt(1, 4));
    }

    #[test]
    fn a_sessions_lease_has_one_name_on_every_request() {
        let shared = unseen(leasing(1, |_| {}));
        let first = hop(&shared, "t1", ("s1", CONTINUES), prompt(1, 4));
        assert_eq!(first, (vec![retain("s1")], Vec::new()));
        assert_eq!(hop(&shared, "t2", ("s1", CONTINUES), prompt(1, 6)), first);
        // Another session has another, and a release names the lease as its retain did.
        let other = hop(&shared, "u1", ("s2", CONTINUES), prompt(2, 4));
        assert_eq!(other.0, vec![retain("s2")]);
        assert!(local(&shared, "t3", ("s1", FINAL), prompt(1, 8)).is_empty());
        assert_eq!(carrier(&shared, "o"), vec![release("s1")]);
        assert_eq!(lease_id("s1"), "kvcr-peer-fetch:s1");
        // The host tier takes a name of 256 characters. A longer one is cut, and two
        // sessions that differ only beyond the cut still have two leases.
        let fits = "y".repeat(240);
        assert_eq!(lease_id(&fits), format!("kvcr-peer-fetch:{fits}"));
        let (one, other) = (format!("{fits}a"), format!("{fits}b"));
        for name in [lease_id(&one), lease_id(&other)] {
            assert_eq!(name.chars().count(), 256);
            assert!(name.starts_with("kvcr-peer-fetch:yyyy"));
        }
        assert_ne!(lease_id(&one), lease_id(&other));
        assert_eq!(lease_id(&one), lease_id(&one));
        // Characters, as the host tier counts them, not bytes.
        let wide = "é".repeat(240);
        assert_eq!(lease_id(&wide), format!("kvcr-peer-fetch:{wide}"));
        assert_eq!(lease_id(&"é".repeat(300)).chars().count(), 256);
    }

    #[test]
    fn a_lease_is_released_after_the_hop_of_a_turn_that_announces_no_other() {
        let shared = unseen(leasing(1, |_| {}));
        let first = hop(&shared, "t1", ("s1", CONTINUES), prompt(1, 4));
        assert_eq!(first, (vec![retain("s1")], Vec::new()));
        // Another request on the prefill worker carries nothing for it meanwhile.
        assert!(carrier(&shared, "o1").is_empty());
        // The turn that was announced starts with the leased prompt and says nothing. Its
        // prefill booking carries no lease action: it asks for nothing, and the release of
        // its own lease does not ride on it.
        let said = Some(("s1", None));
        assert!(
            shared
                .booked(Some("tcp://p:1"), 1, "t2", prompt(1, 6), said)
                .is_empty()
        );
        // Nor on another request while the turn is in its hop.
        assert!(carrier(&shared, "o2").is_empty());
        assert_eq!(leases(&shared), vec![("s1".to_string(), P, 4, false, None)]);
        // Its decode booking: the hop is over. The release is due, and this booking, which
        // is on a decode worker, does not carry it.
        assert!(
            shared
                .booked(Some("tcp://d0:1"), 2, "t2", prompt(1, 6), said)
                .is_empty()
        );
        let due = Some(Due::Served);
        assert_eq!(leases(&shared), vec![("s1".to_string(), P, 4, false, due)]);
        assert!(local(&shared, "o3", ("s2", None), prompt(2, 4)).is_empty());
        // The next request booked on the prefill worker carries it, whatever its session,
        // and the lease is forgotten. It is said once.
        assert_eq!(carrier(&shared, "o4"), vec![release("s1")]);
        assert!(leases(&shared).is_empty());
        assert!(carrier(&shared, "o5").is_empty());
        let state = shared.state.lock();
        assert_eq!(
            state.lease_line(&shared.config).unwrap(),
            "live 0 asking 0 due 0 | asked 1 renewed 0 released 1 kept 0 lapsed 0 forgotten 0"
        );
    }

    #[test]
    fn a_lease_is_released_at_the_decode_booking_of_a_request_that_ends_its_session() {
        let shared = unseen(leasing(1, |_| {}));
        hop(&shared, "t1", ("s1", CONTINUES), prompt(1, 4));
        hop(&shared, "u1", ("s2", CONTINUES), prompt(2, 4));
        // Session 1's final request takes the prefill hop. Its prefill booking releases
        // nothing: the request has yet to read its prompt there, and it may fail in its hop
        // and be sent again.
        let said = Some(("s1", FINAL));
        assert!(
            shared
                .booked(Some("tcp://p:1"), 1, "t2", prompt(1, 6), said)
                .is_empty()
        );
        assert!(leases(&shared).iter().all(|lease| lease.4.is_none()));
        // At its decode booking the session is over.
        assert!(
            shared
                .booked(Some("tcp://d0:1"), 2, "t2", prompt(1, 6), said)
                .is_empty()
        );
        assert_eq!(
            leases(&shared),
            vec![
                ("s1".to_string(), P, 4, false, Some(Due::Ended)),
                ("s2".to_string(), P, 4, false, None),
            ]
        );
        // The next prefill booking is session 2's own next turn: it carries the release of
        // session 1's lease, and after it the retain of its own.
        let said = Some(("s2", CONTINUES));
        let actions = shared.booked(Some("tcp://p:1"), 1, "u2", prompt(2, 6), said);
        assert_eq!(leased(&actions), vec![release("s1"), retain("s2")]);
        assert_eq!(leases(&shared), vec![("s2".to_string(), P, 6, true, None)]);
        assert!(
            shared
                .booked(Some("tcp://d0:1"), 2, "u2", prompt(2, 6), said)
                .is_empty()
        );
        // A final request ends its session whatever its prompt is, here one that does not
        // start with the leased one, and also when its decode worker prefills it.
        assert!(local(&shared, "u3", ("s2", FINAL), prompt(3, 2)).is_empty());
        assert_eq!(
            leases(&shared),
            vec![("s2".to_string(), P, 6, false, Some(Due::Ended))]
        );
        assert_eq!(carrier(&shared, "o"), vec![release("s2")]);
        let state = shared.state.lock();
        assert_eq!(
            state.lease_line(&shared.config).unwrap(),
            "live 0 asking 0 due 0 | asked 3 renewed 1 released 2 kept 0 lapsed 0 forgotten 0"
        );
    }

    #[test]
    fn a_turn_that_announces_again_renews_the_lease_and_nothing_is_released() {
        let shared = unseen(leasing(1, |_| {}));
        hop(&shared, "t1", ("s1", CONTINUES), prompt(1, 4));
        // The announced turn says `false` again: it asks under the same name, and from now
        // on its prompt is the leased one.
        let second = hop(&shared, "t2", ("s1", CONTINUES), prompt(1, 6));
        assert_eq!(second, (vec![retain("s1")], Vec::new()));
        assert_eq!(leases(&shared), vec![("s1".to_string(), P, 6, false, None)]);
        assert!(carrier(&shared, "o1").is_empty());
        // An earlier turn of the session that is booked late asks as well, since it too
        // says that a turn is coming. The longer prompt stays the leased one.
        let early = hop(&shared, "t0", ("s1", CONTINUES), prompt(1, 2));
        assert_eq!(early, (vec![retain("s1")], Vec::new()));
        assert_eq!(shared.state.lock().leases[0].prompt, prompt(1, 6));
        // A turn that rewrote its history shares only the first blocks: its prompt takes
        // the place of the leased one.
        let rewritten = vec![1000, 1001, 7002, 7003];
        hop(&shared, "t3", ("s1", CONTINUES), rewritten.clone());
        assert_eq!(shared.state.lock().leases[0].prompt, rewritten);
        assert!(carrier(&shared, "o2").is_empty());
        let state = shared.state.lock();
        assert_eq!(
            state.lease_line(&shared.config).unwrap(),
            "live 1 asking 0 due 0 | asked 4 renewed 3 released 0 kept 0 lapsed 0 forgotten 0"
        );
    }

    #[test]
    fn a_turn_that_its_decode_worker_prefills_still_ends_the_lease() {
        // The announced turn is prefilled on its decode worker, with no prefill booking. It
        // says nothing, or that the session is over: the lease on the prefill worker is
        // released by the next request booked there, as after a hop.
        for (word, why) in [(None, Due::Served), (FINAL, Due::Ended)] {
            let shared = unseen(leasing(1, |_| {}));
            hop(&shared, "t1", ("s1", CONTINUES), prompt(1, 4));
            assert!(local(&shared, "t2", ("s1", word), prompt(1, 6)).is_empty());
            assert_eq!(
                leases(&shared),
                vec![("s1".to_string(), P, 4, false, Some(why))]
            );
            assert_eq!(carrier(&shared, "o"), vec![release("s1")]);
            assert!(leases(&shared).is_empty());
        }
        // It says `false`: nothing is asked of the decode worker, and the lease stays as it
        // is. Its time is not started anew, since only a request on the prefill worker can.
        let shared = unseen(leasing(1, |_| {}));
        hop(&shared, "t1", ("s1", CONTINUES), prompt(1, 4));
        let until = shared.state.lock().leases[0].until;
        assert!(local(&shared, "t2", ("s1", CONTINUES), prompt(1, 6)).is_empty());
        {
            let state = shared.state.lock();
            let lease = &state.leases[0];
            assert_eq!((lease.until, lease.due.is_none()), (until, true));
            assert_eq!(lease.prompt, prompt(1, 4));
            assert_eq!((state.leased.asked, state.leased.renewed), (1, 0));
        }
        assert!(carrier(&shared, "o1").is_empty());
        // The turn after it takes the hop and says nothing: the lease is released after it.
        let third = hop(&shared, "t3", ("s1", None), prompt(1, 8));
        assert_eq!(third, (Vec::new(), Vec::new()));
        assert_eq!(carrier(&shared, "o2"), vec![release("s1")]);

        // A router whose rule prefills a large turn on its decode worker when the prefill
        // worker is busy: the plugin expected the turn on the prefill hop. Its decode
        // booking ends the wait and, with the session, the lease.
        let config = leasing(1, |config| {
            config.local_prefill_tokens = Some(8);
            config.forget_local_turns = true;
        });
        let shared = Shared {
            state: Mutex::new(known(&config, 1, 8)),
            config,
        };
        hop(&shared, "t1", ("s1", CONTINUES), prompt(1, 4));
        let large = prompt(1, 8);
        let now = Instant::now();
        let mut state = shared.state.lock();
        state.credit(&shared.config, &query("t2", 2, &large, 16), now);
        assert_eq!(state.waiting.len(), 1);
        drop(state);
        assert!(local(&shared, "t2", ("s1", FINAL), large).is_empty());
        assert!(shared.state.lock().waiting.is_empty());
        assert_eq!(
            leases(&shared),
            vec![("s1".to_string(), P, 4, false, Some(Due::Ended))]
        );
        assert_eq!(carrier(&shared, "o"), vec![release("s1")]);
    }

    #[test]
    fn a_lease_is_forgotten_when_its_time_is_over() {
        let shared = unseen(leasing(1, |_| {}));
        let ttl = secs(300);
        let said = Some(("s1", CONTINUES));
        // From the prefill booking the lease is remembered for its time.
        let before = Instant::now();
        shared.booked(Some("tcp://p:1"), 1, "t1", prompt(1, 4), said);
        let asked = shared.state.lock().leases[0].until;
        assert!(before + ttl <= asked && asked <= Instant::now() + ttl);
        // The hop takes 100 s. At the decode booking the host tier has granted the lease,
        // and its time starts there.
        later(&shared, secs(100));
        let before = Instant::now();
        shared.booked(Some("tcp://d0:1"), 2, "t1", prompt(1, 4), said);
        let granted = shared.state.lock().leases[0].until;
        assert!(before + ttl <= granted && granted <= Instant::now() + ttl);
        // A second before its end it is remembered, and at its end it is not.
        later(&shared, secs(299));
        let mut state = shared.state.lock();
        state.expire(&shared.config, Instant::now());
        assert_eq!((state.leases.len(), state.leased.lapsed), (1, 0));
        drop(state);
        later(&shared, secs(1));
        let mut state = shared.state.lock();
        state.expire(&shared.config, Instant::now());
        assert_eq!((state.leases.len(), state.leased.lapsed), (0, 1));
        drop(state);
        // The session ends after that: there is no lease to release.
        assert!(local(&shared, "t2", ("s1", FINAL), prompt(1, 6)).is_empty());
        assert!(carrier(&shared, "o1").is_empty());
        // A release that no request carried before the lease's end is not sent either.
        hop(&shared, "u1", ("s2", CONTINUES), prompt(2, 4));
        local(&shared, "u2", ("s2", FINAL), prompt(2, 6));
        assert_eq!(
            leases(&shared),
            vec![("s2".to_string(), P, 4, false, Some(Due::Ended))]
        );
        later(&shared, ttl);
        assert!(carrier(&shared, "o2").is_empty());
        let state = shared.state.lock();
        assert_eq!(
            state.lease_line(&shared.config).unwrap(),
            "live 0 asking 0 due 0 | asked 2 renewed 0 released 0 kept 0 lapsed 2 forgotten 0"
        );
        drop(state);
        // A request that asks again restarts the time of a lease that is running out.
        hop(&shared, "v1", ("s3", CONTINUES), prompt(3, 4));
        later(&shared, secs(299));
        let before = Instant::now();
        hop(&shared, "v2", ("s3", CONTINUES), prompt(3, 6));
        assert!(shared.state.lock().leases[0].until >= before + ttl);

        // The time is a parameter, and the host tier is told it in seconds.
        let shared = unseen(leasing(1, |config| config.host_lease_ttl_ms = Some(1_500)));
        let before = Instant::now();
        let asked = hop(&shared, "t1", ("s1", CONTINUES), prompt(1, 4)).0;
        let name = "kvcr-peer-fetch:s1".to_string();
        assert_eq!(asked, vec![("cpu.retain".to_string(), name, Some(1.5))]);
        let until = shared.state.lock().leases[0].until;
        let ttl = Duration::from_millis(1_500);
        assert!(before + ttl <= until && until <= Instant::now() + ttl);
    }

    #[test]
    fn a_session_that_sends_again_takes_back_a_release_that_was_not_sent() {
        let shared = unseen(leasing(1, |_| {}));
        hop(&shared, "t1", ("s1", CONTINUES), prompt(1, 4));
        local(&shared, "t2", ("s1", None), prompt(1, 6));
        let due = |shared: &Shared| leases(shared)[0].4;
        assert_eq!(due(&shared), Some(Due::Served));
        // The session's next request is the first to be booked on the prefill worker since.
        // It does not carry the release of its own session's lease, which the host tier
        // would apply before the request has read its prompt, and the release is due no
        // more: not for the next request either, while this one is in its hop.
        let said = Some(("s1", None));
        assert!(
            shared
                .booked(Some("tcp://p:1"), 1, "t3", prompt(1, 8), said)
                .is_empty()
        );
        assert_eq!(due(&shared), None);
        assert!(carrier(&shared, "o1").is_empty());
        // Its decode booking makes the release due again: it too continues the prompt and
        // says nothing.
        shared.booked(Some("tcp://d0:1"), 2, "t3", prompt(1, 8), said);
        assert_eq!(due(&shared), Some(Due::Served));
        // A turn on the decode worker that says `false` takes it back as well: the session
        // goes on.
        assert!(local(&shared, "t4", ("s1", CONTINUES), prompt(1, 10)).is_empty());
        assert_eq!(due(&shared), None);
        assert!(carrier(&shared, "o2").is_empty());
        // And a session that said it was over and sends again is alive again: its request
        // on the prefill worker asks for the lease anew.
        local(&shared, "t5", ("s1", FINAL), prompt(1, 10));
        assert_eq!(due(&shared), Some(Due::Ended));
        let again = hop(&shared, "t6", ("s1", CONTINUES), prompt(1, 12));
        assert_eq!(again, (vec![retain("s1")], Vec::new()));
        assert_eq!(
            leases(&shared),
            vec![("s1".to_string(), P, 12, false, None)]
        );
        assert!(carrier(&shared, "o3").is_empty());
        let state = shared.state.lock();
        assert_eq!(
            state.lease_line(&shared.config).unwrap(),
            "live 1 asking 0 due 0 | asked 2 renewed 1 released 0 kept 3 lapsed 0 forgotten 0"
        );
    }

    #[test]
    fn a_request_that_says_nothing_releases_only_the_lease_whose_turn_it_is() {
        let shared = unseen(leasing(1, |_| {}));
        hop(&shared, "t1", ("s1", CONTINUES), prompt(1, 4));
        let untouched = vec![("s1".to_string(), P, 4, false, None)];
        // A one-off call of the session that shares only the first two blocks, on either
        // worker: the lease is for the turn that is still to come.
        let one_off = vec![1000, 1001, 7002];
        assert!(local(&shared, "c1", ("s1", None), one_off.clone()).is_empty());
        assert_eq!(
            hop(&shared, "c2", ("s1", None), one_off),
            (Vec::new(), Vec::new())
        );
        // An earlier turn of the session, booked late: the leased prompt goes on from it.
        local(&shared, "c3", ("s1", None), prompt(1, 3));
        // A request of another session with the same prompt.
        local(&shared, "c4", ("s2", None), prompt(1, 6));
        assert_eq!(leases(&shared), untouched);
        assert!(carrier(&shared, "o1").is_empty());
        // While a request of the session that asked for the lease is in its prefill hop,
        // the host tier has not granted what it asked for. A release would cancel it, so a
        // request that continues the prompt and says nothing releases nothing yet.
        let said = Some(("s1", CONTINUES));
        shared.booked(Some("tcp://p:1"), 1, "t2", prompt(1, 6), said);
        local(&shared, "t3", ("s1", None), prompt(1, 8));
        assert_eq!(leases(&shared), vec![("s1".to_string(), P, 6, true, None)]);
        // Once that hop is over, such a request does.
        shared.booked(Some("tcp://d0:1"), 2, "t2", prompt(1, 6), said);
        local(&shared, "t4", ("s1", None), prompt(1, 8));
        assert_eq!(
            leases(&shared),
            vec![("s1".to_string(), P, 6, false, Some(Due::Served))]
        );
        assert_eq!(carrier(&shared, "o2"), vec![release("s1")]);
    }

    #[test]
    fn a_booking_carries_at_most_eight_releases_the_longest_due_first() {
        let shared = unseen(leasing(1, |_| {}));
        let name = |session: u64| format!("s{session}");
        for session in 1..=10 {
            hop(
                &shared,
                &format!("a{session}"),
                (&name(session), CONTINUES),
                prompt(session, 4),
            );
        }
        // Ten sessions end, the tenth first and a second apart.
        for session in (1..=10).rev() {
            local(
                &shared,
                &format!("z{session}"),
                (&name(session), FINAL),
                prompt(session, 4),
            );
            later(&shared, secs(1));
        }
        let first: Vec<_> = (3..=10)
            .rev()
            .map(|session| release(&name(session)))
            .collect();
        assert_eq!(carrier(&shared, "o1"), first);
        assert_eq!(carrier(&shared, "o2"), vec![release("s2"), release("s1")]);
        assert!(carrier(&shared, "o3").is_empty());
        assert_eq!(shared.state.lock().leased.released, 10);

        // A booking's hint takes so many actions and no more. With no room left an
        // announcing request asks for nothing, nothing is released, and the books say so.
        let config = leasing(1, |_| {});
        let now = Instant::now();
        let mut state = State::new(config.workers.len());
        let on_prefill = (Booked::Prefill, Some(P));
        for word in [CONTINUES, FINAL] {
            for session in 1..=3 {
                let (id, turn) = (name(session), prompt(session, 4));
                let at = match word == FINAL {
                    true => (Booked::Decode, None),
                    false => on_prefill,
                };
                state.lease_booked(&config, at, words(&id, word, None), &id, &turn, 32, now);
            }
        }
        let asks = words("s9", CONTINUES, None);
        let full = state.lease_booked(&config, on_prefill, asks, "r", &prompt(9, 4), 0, now);
        assert_eq!(full, Carried::default());
        assert_eq!(
            (
                state.leases.len(),
                state.leased.asked,
                state.leased.released
            ),
            (3, 3, 0)
        );
        // With room for two, its own retain comes first and one release rides with it.
        let two = state.lease_booked(&config, on_prefill, asks, "r", &prompt(9, 4), 2, now);
        assert_eq!(two.asked, Some(false));
        assert_eq!(two.released, vec![("s1".to_string(), Due::Ended, 0)]);
        assert_eq!(
            (
                state.leases.len(),
                state.leased.asked,
                state.leased.released
            ),
            (3, 4, 1)
        );
    }

    #[test]
    fn the_lease_actions_ride_beside_a_fetch_in_the_hint_the_host_tier_parses() {
        let config = leasing(1, |_| {});
        let now = Instant::now();
        let mut state = known(&config, 2, 6);
        state.store(D, &blocks(1, 0..4), HOST, now);
        let shared = Shared {
            config,
            state: Mutex::new(state),
        };
        // Session 2 has ended, and the release of its lease is due.
        hop(&shared, "u1", ("s2", CONTINUES), prompt(2, 4));
        local(&shared, "u2", ("s2", FINAL), prompt(2, 6));
        // Session 1's turn is booked on the prefill worker. The decode worker's host tier
        // holds four blocks of its prompt: the booking's fetch names them, and the two
        // lease actions follow it, the release first.
        let said = Some(("s1", CONTINUES));
        let actions = shared.booked(Some("tcp://p:1"), 1, "t1", prompt(1, 6), said);
        assert_eq!(fetched(&actions), blocks(1, 0..4));
        // The hint as the router sends it to the worker: it numbers the actions and names
        // the message after the request.
        let mut hint = dynamo_kv_hints::KvHint::for_request("t1");
        hint.append_numbered(actions).unwrap();
        let wire = serde_json::json!({
            "protocol_version": "0.1",
            "message_id": "t1",
            "actions": [
                {"action_id": "a1", "action_type": "kv.fetch", "action_version": "1.0",
                 "payload": {"source_control_endpoint": "tcp://d0:1",
                             "block_hashes": [100, 101, 102, 103]}},
                {"action_id": "a2", "action_type": "cpu.release", "action_version": "1.0",
                 "payload": {"lease_id": "kvcr-peer-fetch:s2"}},
                {"action_id": "a3", "action_type": "cpu.retain", "action_version": "1.0",
                 "payload": {"lease_id": "kvcr-peer-fetch:s1", "ttl_s": 300.0}},
            ],
        });
        assert_eq!(serde_json::to_value(&hint).unwrap(), wire);
        // The seconds are a number with a fraction on the wire, which the host tier takes.
        assert!(
            serde_json::to_string(&hint)
                .unwrap()
                .contains(r#""ttl_s":300.0"#)
        );
    }

    #[test]
    fn with_two_prefill_workers_a_lease_is_released_on_the_worker_that_holds_it() {
        let mut config = two_prefill(0);
        config.host_lease = true;
        config.validate().unwrap();
        let shared = unseen(config);
        let (first, second, decode) = ("tcp://prefill:1", "tcp://prefill1:1", "tcp://decode:1");
        let turn = |id: &str, prefill: &str, said: (&str, Option<bool>), len: u64| {
            let on_prefill = shared.booked(Some(prefill), 1, id, prompt(1, len), Some(said));
            shared.booked(Some(decode), 3, id, prompt(1, len), Some(said));
            leased(&on_prefill)
        };
        // Two turns of one session run on the two prefill workers: each worker's host tier
        // is asked for a lease of the session's name.
        assert_eq!(turn("t1", first, ("s1", CONTINUES), 4), vec![retain("s1")]);
        assert_eq!(turn("t2", second, ("s1", CONTINUES), 6), vec![retain("s1")]);
        assert_eq!(
            leases(&shared),
            vec![
                ("s1".to_string(), 0, 4, false, None),
                ("s1".to_string(), 1, 6, false, None)
            ]
        );
        // The session ends on its decode worker: both are due.
        let said = Some(("s1", FINAL));
        let ended = shared.booked(Some(decode), 3, "t3", prompt(1, 8), said);
        assert!(ended.is_empty());
        let due = |shared: &Shared| {
            let leases = leases(shared);
            leases.iter().filter(|lease| lease.4.is_some()).count()
        };
        assert_eq!(due(&shared), 2);
        // It sends again and says `false`: the release is taken back on both workers, not
        // only on the one that the request is booked on.
        assert_eq!(turn("t4", second, ("s1", CONTINUES), 8), vec![retain("s1")]);
        assert_eq!((due(&shared), shared.state.lock().leased.kept), (0, 2));
        // It ends again, and each lease is released by a request that is booked on the
        // worker that holds it.
        let ended = shared.booked(Some(decode), 3, "t5", prompt(1, 8), said);
        assert!(ended.is_empty());
        assert_eq!(due(&shared), 2);
        let on_second = shared.actions(Some(second), 2, "o1", vec![9001]);
        assert_eq!(leased(&on_second), vec![release("s1")]);
        assert_eq!(
            leases(&shared),
            vec![("s1".to_string(), 0, 4, false, Some(Due::Ended))]
        );
        assert!(leased(&shared.actions(Some(second), 2, "o2", vec![9001])).is_empty());
        let on_first = shared.actions(Some(first), 1, "o3", vec![9001]);
        assert_eq!(leased(&on_first), vec![release("s1")]);
        assert!(leases(&shared).is_empty());
    }

    #[test]
    fn at_most_max_leases_are_remembered() {
        let config = leasing(1, |_| {});
        let start = Instant::now();
        let mut state = State::new(config.workers.len());
        let on_prefill = (Booked::Prefill, Some(P));
        // One session more than the bound asks, each a millisecond after the one before.
        for session in 0..=MAX_LEASES as u64 {
            let id = format!("s{session}");
            let said = words(&id, CONTINUES, None);
            let now = start + Duration::from_millis(session);
            let carried = state.lease_booked(&config, on_prefill, said, &id, &[session], 32, now);
            assert_eq!(carried.asked, Some(false));
        }
        // The lease nearest its end went, which is the first one, and the host tier ends it
        // by itself when its time is over.
        assert_eq!(
            (state.leases.len(), state.leased.forgotten),
            (MAX_LEASES, 1)
        );
        assert!(state.leases.iter().all(|lease| lease.session != "s0"));
        assert_eq!(state.leases[0].session, "s1");
        assert_eq!(state.leased.asked, MAX_LEASES as u64 + 1);
    }

    // The lease's time from the gaps between a session's lease requests
    // (`host_lease_ttl_auto`).

    /// `leasing` with one decode worker and the lease's time taken from the gaps that the
    /// plugin sees.
    fn gauging(switch: impl Fn(&mut Config)) -> Config {
        leasing(1, |config| {
            config.host_lease_ttl_auto = true;
            switch(config);
        })
    }

    /// A request of `session` that says `false` is booked on prefill worker `worker` at
    /// `at`: how long its `cpu.retain` asks the lease for.
    fn asks(
        state: &mut State,
        config: &Config,
        session: &str,
        worker: usize,
        at: Instant,
    ) -> Duration {
        let said = words(session, CONTINUES, None);
        let on = (Booked::Prefill, Some(worker));
        let carried = state.lease_booked(config, on, said, session, &[1], 32, at);
        assert!(carried.asked.is_some());
        carried.ttl
    }

    /// The decode booking of that request at `at`, which stands in for the request's end.
    fn ends(state: &mut State, config: &Config, session: &str, worker: usize, at: Instant) {
        let said = words(session, CONTINUES, None);
        let on = (Booked::Handoff, Some(worker));
        let carried = state.lease_booked(config, on, said, session, &[1], 32, at);
        assert_eq!(carried, Carried::default());
    }

    /// After its request at `from`, `session` asks on prefill worker `worker` again and
    /// again, each time so many milliseconds after its last request as `gaps` says: how
    /// long each of these requests asks for, and when the last one was booked.
    fn spaced(
        state: &mut State,
        config: &Config,
        (session, worker): (&str, usize),
        from: Instant,
        gaps: &[u64],
    ) -> (Vec<Duration>, Instant) {
        let mut at = from;
        let asked = gaps.iter().map(|&gap| {
            at += Duration::from_millis(gap);
            asks(state, config, session, worker, at)
        });
        (asked.collect(), at)
    }

    /// The gaps that prefill worker `worker` has seen, in whole seconds, oldest first.
    fn seen(state: &State, worker: usize) -> Vec<u64> {
        let gaps = state.workers[worker].gaps.seen.iter();
        gaps.map(Duration::as_secs).collect()
    }

    #[test]
    fn the_lease_time_from_gaps_is_off_unless_asked_for_and_is_checked() {
        let config: Config = serde_json::from_value(parameters(1, 0)).unwrap();
        assert!(!config.host_lease_ttl_auto);
        let poolless = |edit: &dyn Fn(&mut serde_json::Value)| {
            let mut value = parameters(1, 0);
            edit(&mut value);
            let config: Config =
                serde_json::from_value(value).map_err(|error| error.to_string())?;
            config.validate().map(|()| config)
        };
        // With the lease it needs nothing else, and the configured time stays what it was:
        // the least time now, and the time to start with.
        let config = poolless(&|v| {
            v["host_lease"] = true.into();
            v["host_lease_ttl_auto"] = true.into();
        })
        .unwrap();
        assert!(config.host_lease && config.host_lease_ttl_auto);
        assert_eq!(config.lease_ttl(), secs(300));
        let config = poolless(&|v| {
            v["host_lease"] = true.into();
            v["host_lease_ttl_ms"] = 150_000.into();
            v["host_lease_ttl_auto"] = true.into();
        })
        .unwrap();
        assert!(config.host_lease_ttl_auto);
        assert_eq!(config.lease_ttl(), secs(150));
        // The gaps are read only where a lease is asked for.
        for switch in [None, Some(false)] {
            assert_eq!(
                check(|v| {
                    if let Some(switch) = switch {
                        v["host_lease"] = switch.into();
                    }
                    v["host_lease_ttl_auto"] = true.into();
                }),
                Err("host_lease_ttl_auto needs host_lease".to_string())
            );
        }
        // Said to be off, it is as if it were not said, with the lease and without it.
        for lease in [false, true] {
            let config = poolless(&|v| {
                v["host_lease"] = lease.into();
                v["host_lease_ttl_auto"] = false.into();
            })
            .unwrap();
            assert!(!config.host_lease_ttl_auto);
        }
        // Only `true` and `false` are taken: no number, such as a time or a factor, no word
        // and no nothing.
        for wrong in [
            serde_json::json!(1),
            serde_json::json!(0),
            serde_json::json!(1.25),
            serde_json::json!(300_000),
            serde_json::json!("true"),
            serde_json::json!("auto"),
            serde_json::json!(null),
        ] {
            let refused = check(|v| {
                v["host_lease"] = true.into();
                v["host_lease_ttl_auto"] = wrong.clone();
            });
            let refused = refused.unwrap_err();
            assert!(refused.contains("expected a boolean"), "{refused}");
        }
        // A name that is nearly right is refused as well, like every unknown parameter.
        let refused = check(|v| {
            v["host_lease"] = true.into();
            v["host_lease_auto_ttl"] = true.into();
        });
        assert!(refused.unwrap_err().contains("unknown field"));
        // The parameters of the preset that holds on announcement with the switch added.
        let arm = serde_json::json!({
            "host_lease": true, "host_lease_ttl_ms": 300_000, "host_lease_ttl_auto": true,
            "min_fetch_blocks": 1_000_000,
        });
        let config = poolless(&|v| {
            v["local_prefill_tokens"] = 4332.into();
            for (key, setting) in arm.as_object().unwrap() {
                v[key.as_str()] = setting.clone();
            }
        })
        .unwrap();
        assert!(config.host_lease && config.host_lease_ttl_auto);
        assert_eq!(config.lease_ttl(), secs(300));
    }

    #[test]
    fn with_the_switch_off_every_lease_gets_the_configured_time_and_no_gap_is_kept() {
        // Two sessions take the prefill hop in turn, twelve times each and a thousand
        // seconds after their last turn, far beyond any configured time here. Each hop
        // lasts fifty seconds. For every request: the time it asks for, and for how long
        // after its end the plugin then keeps the lease.
        let run = |config: &Config| {
            let mut state = State::new(config.workers.len());
            let start = Instant::now();
            let mut times = Vec::new();
            for turn in 0..12 {
                for (session, offset) in [("s1", 0), ("s2", 500)] {
                    let at = start + secs(turn * 1_000 + offset);
                    times.push(asks(&mut state, config, session, P, at));
                    let end = at + secs(50);
                    ends(&mut state, config, session, P, end);
                    let of_session = |lease: &&Lease| lease.session == session;
                    let lease = state.leases.iter().find(of_session).unwrap();
                    times.push(lease.until - end);
                }
            }
            let line = state.lease_line(config).unwrap();
            let gaps = &state.workers[P].gaps;
            (times, line, gaps.asked.len(), gaps.seen.len())
        };
        let counted =
            "live 2 asking 0 due 0 | asked 24 renewed 22 released 0 kept 0 lapsed 0 forgotten 0";
        for configured in [None, Some(150_000), Some(1_500)] {
            // Without the switch: the configured time on every request and in the plugin's
            // books, no session and no gap remembered, and the `leases` line as it was.
            let off = leasing(1, |config| config.host_lease_ttl_ms = configured);
            assert!(!off.host_lease_ttl_auto);
            let least = off.lease_ttl();
            assert_eq!(run(&off), (vec![least; 48], counted.to_string(), 0, 0));
            // The same turns with it: the tenth request closes the eighth gap, and from
            // there on a lease gets that gap multiplied by 1.25, on the request and in the
            // books.
            let on = gauging(|config| config.host_lease_ttl_ms = configured);
            let (times, line, sessions, gaps) = run(&on);
            assert_eq!(times[..18], vec![least; 18]);
            assert_eq!(times[18..], vec![secs(1_250); 30]);
            assert_eq!((sessions, gaps), (2, 22));
            assert_eq!(line, format!("{counted} | prefill ttl_s 1250 gaps 22"));
        }
    }

    #[test]
    fn until_a_worker_has_shown_eight_gaps_its_leases_get_the_configured_time() {
        for (configured, least) in [(None, 300), (Some(150_000), 150)] {
            let config = gauging(|config| config.host_lease_ttl_ms = configured);
            let mut state = State::new(config.workers.len());
            let start = Instant::now();
            // A session's first request has no gap behind it.
            assert_eq!(asks(&mut state, &config, "s1", P, start), secs(least));
            assert!(seen(&state, P).is_empty());
            // Its next seven come a thousand seconds after one another: seven gaps, each
            // far longer than the configured time, which is still what every request asks
            // for.
            let (asked, at) = spaced(&mut state, &config, ("s1", P), start, &[1_000_000; 7]);
            assert_eq!(asked, vec![secs(least); 7]);
            assert_eq!(seen(&state, P), vec![1_000; 7]);
            assert_eq!(
                state.lease_line(&config).unwrap(),
                format!(
                    "live 1 asking 1 due 0 | asked 8 renewed 7 released 0 kept 0 lapsed 0 \
                     forgotten 0 | prefill ttl_s {least} gaps 7"
                )
            );
            // The request that closes the eighth gap asks for that gap multiplied by 1.25:
            // its own gap is counted before its time is worked out.
            let (asked, _) = spaced(&mut state, &config, ("s1", P), at, &[1_000_000]);
            assert_eq!(asked, vec![secs(1_250)]);
            assert_eq!(
                state.lease_line(&config).unwrap(),
                "live 1 asking 1 due 0 | asked 9 renewed 8 released 0 kept 0 lapsed 0 \
                 forgotten 0 | prefill ttl_s 1250 gaps 8"
            );
        }
    }

    #[test]
    fn the_lease_time_is_a_quarter_more_than_the_90th_percentile_of_the_gaps_by_nearest_rank() {
        // The configured time is a millisecond here, so that it hides no figure.
        let config = gauging(|config| config.host_lease_ttl_ms = Some(1));
        // What the request that closes the last of `gaps`, in seconds, asks for.
        let figure = |gaps: &[u64]| {
            let mut state = State::new(config.workers.len());
            let start = Instant::now();
            asks(&mut state, &config, "s1", P, start);
            let gaps: Vec<u64> = gaps.iter().map(|gap| gap * 1_000).collect();
            let (asked, _) = spaced(&mut state, &config, ("s1", P), start, &gaps);
            assert_eq!(seen(&state, P).len(), gaps.len());
            *asked.last().unwrap()
        };
        let quarter_more = |seconds: u64| Duration::from_millis(seconds * 1_250);
        // Of 8 gaps the place is 7.2, rounded up: the eighth, which is the longest. Of 9
        // it is 8.1, rounded up: the ninth, the longest again.
        assert_eq!(figure(&[10, 20, 30, 40, 50, 60, 70, 80]), quarter_more(80));
        assert_eq!(
            figure(&[10, 20, 30, 40, 50, 60, 70, 80, 90]),
            quarter_more(90)
        );
        // An even count. Of 10 gaps the place is 9 exactly: the ninth gap as it is, and no
        // value between the ninth and the tenth.
        let ten = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100];
        assert_eq!(figure(&ten), quarter_more(90));
        // Of 11 the place is 9.9: the tenth. Of 20 it is the 18th, of 30 the 27th.
        let first = |count: u64| -> Vec<u64> { (1..=count).map(|place| place * 10).collect() };
        assert_eq!(figure(&first(11)), quarter_more(100));
        assert_eq!(figure(&first(20)), quarter_more(180));
        assert_eq!(figure(&first(30)), quarter_more(270));
        // Of 64, which is all that are kept, the 58th.
        assert_eq!(figure(&first(64)), quarter_more(580));
        // The order in which the gaps came does not matter.
        assert_eq!(
            figure(&[100, 30, 80, 10, 60, 90, 20, 70, 50, 40]),
            quarter_more(90)
        );
        let backwards: Vec<u64> = first(64).into_iter().rev().collect();
        assert_eq!(figure(&backwards), quarter_more(580));
        // Ties. Nine equal gaps and one long one: the ninth is one of the nine. Eight and
        // two long ones: the ninth is a long one. All equal: that gap.
        assert_eq!(
            figure(&[40, 40, 40, 40, 90, 40, 40, 40, 40, 40]),
            quarter_more(40)
        );
        assert_eq!(
            figure(&[40, 40, 90, 40, 40, 40, 40, 90, 40, 40]),
            quarter_more(90)
        );
        assert_eq!(figure(&[40; 10]), quarter_more(40));
        assert_eq!(figure(&[40; 64]), quarter_more(40));
        // A gap is counted as the plugin's clock has it, and multiplied by 1.25 it need be
        // no whole second: the `leases` line says the seconds as the `lease` line does.
        let mut state = State::new(config.workers.len());
        let start = Instant::now();
        asks(&mut state, &config, "s1", P, start);
        let (asked, _) = spaced(&mut state, &config, ("s1", P), start, &[1_001; 8]);
        assert_eq!(asked[7], Duration::from_micros(1_251_250));
        let line = state.lease_line(&config).unwrap();
        assert!(line.ends_with(" | prefill ttl_s 1.25125 gaps 8"), "{line}");
    }

    #[test]
    fn the_lease_time_follows_the_last_64_gaps_seen_on_its_own_prefill_worker() {
        let config = gauging(|_| {});
        let mut state = State::new(config.workers.len());
        let start = Instant::now();
        // 64 gaps of a thousand seconds: from the eighth on, a lease gets `secs(1_250)`.
        asks(&mut state, &config, "s1", P, start);
        let (asked, at) = spaced(&mut state, &config, ("s1", P), start, &[1_000_000; 64]);
        assert_eq!(asked[7..], vec![secs(1_250); 57]);
        // Gaps of `secs(400)` then push them out, one each. The 58th of the 64 in ascending
        // order is a long one until 58 short ones are among them.
        let (asked, at) = spaced(&mut state, &config, ("s1", P), at, &[400_000; 64]);
        assert_eq!(asked[..57], vec![secs(1_250); 57]);
        assert_eq!(asked[57..], vec![secs(500); 7]);
        // No more than 64 are kept, and every long one has gone.
        assert_eq!(seen(&state, P), vec![400; LEASE_GAPS]);
        let (asked, _) = spaced(&mut state, &config, ("s1", P), at, &[900_000; 7]);
        assert_eq!(asked[..6], vec![secs(500); 6]);
        assert_eq!(asked[6], secs(1_125));
        assert_eq!(seen(&state, P).len(), LEASE_GAPS);
        assert_eq!(state.workers[P].gaps.asked.len(), 1);
        // The decode worker, where no lease is asked for, has seen nothing.
        assert!(seen(&state, D).is_empty() && state.workers[D].gaps.asked.is_empty());

        // Two prefill workers. The turns of session 1 run on the first and are ten minutes
        // apart, those of session 2 run on the second and are a minute apart. A lease lives
        // in one worker's host tier, so each worker's leases follow the gaps seen on that
        // worker.
        let mut config = two_prefill(0);
        config.host_lease = true;
        config.host_lease_ttl_auto = true;
        config.validate().unwrap();
        let mut state = State::new(config.workers.len());
        let start = Instant::now();
        asks(&mut state, &config, "s1", 0, start);
        asks(&mut state, &config, "s2", 1, start);
        let (first, _) = spaced(&mut state, &config, ("s1", 0), start, &[600_000; 8]);
        let (second, _) = spaced(&mut state, &config, ("s2", 1), start, &[60_000; 8]);
        assert_eq!(first[7], secs(750));
        assert_eq!(second, vec![secs(300); 8]);
        assert_eq!(
            (seen(&state, 0), seen(&state, 1)),
            (vec![600; 8], vec![60; 8])
        );
        let line = state.lease_line(&config).unwrap();
        let times = " | prefill ttl_s 750 gaps 8, prefill1 ttl_s 300 gaps 8";
        assert!(line.ends_with(times), "{line}");
        // A session whose turns run now on one and now on the other: a gap is the time
        // between two of its requests on the same worker, here `secs(700)` on the first,
        // and its one request on the second has no gap behind it.
        let then = start + secs(10_000);
        asks(&mut state, &config, "s3", 0, then);
        asks(&mut state, &config, "s3", 1, then + secs(100));
        asks(&mut state, &config, "s3", 0, then + secs(700));
        assert_eq!(seen(&state, 0).last(), Some(&700));
        assert_eq!((seen(&state, 0).len(), seen(&state, 1).len()), (9, 8));
    }

    #[test]
    fn the_lease_time_is_never_under_the_configured_time_and_never_over_an_hour() {
        // Gaps of `secs(200)` give `secs(250)`. That is under five minutes, so five minutes
        // it stays. A shorter configured time is passed, and a longer one by a millisecond
        // is kept.
        for (configured, least, wanted) in [
            (None, 300_000, 300_000),
            (Some(150_000), 150_000, 250_000),
            (Some(250_000), 250_000, 250_000),
            (Some(250_001), 250_001, 250_001),
        ] {
            let config = gauging(|config| config.host_lease_ttl_ms = configured);
            let mut state = State::new(config.workers.len());
            let start = Instant::now();
            let first = asks(&mut state, &config, "s1", P, start);
            let (asked, _) = spaced(&mut state, &config, ("s1", P), start, &[200_000; 12]);
            let least = Duration::from_millis(least);
            assert_eq!((first, &asked[..7]), (least, &[least; 7][..]));
            assert_eq!(asked[7..], vec![Duration::from_millis(wanted); 5]);
        }
        // Gaps of fifty minutes give more than an hour. The host tier keeps no lease for
        // longer, and is asked for no more.
        let config = gauging(|_| {});
        let mut state = State::new(config.workers.len());
        let start = Instant::now();
        asks(&mut state, &config, "s1", P, start);
        let (asked, at) = spaced(&mut state, &config, ("s1", P), start, &[3_000_000; 8]);
        assert_eq!(asked[7], secs(3_600));
        let line = state.lease_line(&config).unwrap();
        assert!(line.ends_with(" | prefill ttl_s 3600 gaps 8"), "{line}");
        // A gap of an hour is counted. One of a millisecond more is not: no lease covers
        // it. The request asks all the same, and the session counts as new: the time to
        // its next request is a gap again.
        let (asked, at) = spaced(&mut state, &config, ("s1", P), at, &[3_600_000]);
        assert_eq!((asked, seen(&state, P).len()), (vec![secs(3_600)], 9));
        assert_eq!(seen(&state, P).last(), Some(&3_600));
        let (asked, at) = spaced(&mut state, &config, ("s1", P), at, &[3_600_001]);
        assert_eq!((asked, seen(&state, P).len()), (vec![secs(3_600)], 9));
        spaced(&mut state, &config, ("s1", P), at, &[100_000]);
        assert_eq!(seen(&state, P).len(), 10);
        assert_eq!(seen(&state, P).last(), Some(&100));
        // With the tier's hour as the configured time, an hour is all a lease can get.
        let config = gauging(|config| config.host_lease_ttl_ms = Some(MAX_LEASE_TTL_MS));
        for gap in [10_000, 3_000_000] {
            let mut state = State::new(config.workers.len());
            let start = Instant::now();
            asks(&mut state, &config, "s1", P, start);
            let (asked, _) = spaced(&mut state, &config, ("s1", P), start, &[gap; 9]);
            assert_eq!(asked, vec![secs(3_600); 9]);
        }
    }

    #[test]
    fn a_lease_ends_by_the_time_its_own_request_carried_and_a_renewal_carries_the_newest() {
        let config = gauging(|_| {});
        let mut state = State::new(config.workers.len());
        let start = Instant::now();
        let at = |seconds: u64| start + secs(seconds);
        // Until when the plugin keeps the lease of a session, and the time it counts with.
        let kept = |state: &State, session: &str| {
            let of_session = |lease: &&Lease| lease.session == session;
            let lease = state.leases.iter().find(of_session);
            lease.map(|lease| (lease.until, lease.ttl))
        };
        // Session 1's turns are `secs(400)` apart. With seven gaps known its leases get the
        // configured five minutes, counted from the end of the request that asked.
        asks(&mut state, &config, "s1", P, at(0));
        let (asked, _) = spaced(&mut state, &config, ("s1", P), at(0), &[400_000; 7]);
        assert_eq!(asked, vec![secs(300); 7]);
        ends(&mut state, &config, "s1", P, at(2_950));
        assert_eq!(kept(&state, "s1"), Some((at(3_250), secs(300))));
        // Session 2's first request asks for five minutes as well.
        assert_eq!(asks(&mut state, &config, "s2", P, at(3_190)), secs(300));
        assert_eq!(kept(&state, "s2"), Some((at(3_490), secs(300))));
        // Session 1's next turn closes the eighth gap, and from now on a lease gets that
        // gap multiplied by 1.25, `secs(500)`. It renews its lease, which was to end at
        // `at(3_250)`, with that time.
        assert_eq!(asks(&mut state, &config, "s1", P, at(3_200)), secs(500));
        assert_eq!(kept(&state, "s1"), Some((at(3_700), secs(500))));
        assert_eq!((state.leased.asked, state.leased.renewed), (10, 8));
        // Two leases that were sent two times. Each request ends, and its lease is kept
        // from there for the time that its own `cpu.retain` carried: five minutes for
        // session 2, although a lease that is asked for now gets `secs(500)`.
        ends(&mut state, &config, "s2", P, at(3_250));
        ends(&mut state, &config, "s1", P, at(3_260));
        assert_eq!(kept(&state, "s2"), Some((at(3_550), secs(300))));
        assert_eq!(kept(&state, "s1"), Some((at(3_760), secs(500))));
        let line = state.lease_line(&config).unwrap();
        assert!(line.ends_with(" | prefill ttl_s 500 gaps 8"), "{line}");
        // Each is forgotten when its own time is over.
        let live = |state: &mut State, seconds: u64| {
            state.expire(&config, at(seconds));
            let sessions = state.leases.iter();
            let sessions: Vec<String> = sessions.map(|lease| lease.session.clone()).collect();
            (sessions.join(" "), state.leased.lapsed)
        };
        assert_eq!(live(&mut state, 3_549), ("s1 s2".to_string(), 0));
        assert_eq!(live(&mut state, 3_550), ("s1".to_string(), 1));
        assert_eq!(live(&mut state, 3_759), ("s1".to_string(), 1));
        assert_eq!(live(&mut state, 3_760), (String::new(), 2));

        // A renewal carries the newest figure, also when that is the shorter one. Session
        // 3 asks while a lease gets `secs(500)`.
        assert_eq!(asks(&mut state, &config, "s3", P, at(4_000)), secs(500));
        assert_eq!(kept(&state, "s3"), Some((at(4_500), secs(500))));
        // 64 gaps of a second, of another session, push the long ones out, and a lease
        // gets the configured time again.
        asks(&mut state, &config, "s4", P, at(4_000));
        let (asked, _) = spaced(&mut state, &config, ("s4", P), at(4_000), &[1_000; 64]);
        assert_eq!((asked[56], asked[57]), (secs(500), secs(300)));
        // Session 3's next request asks for those five minutes. The host tier extends a
        // lease that is live and never shortens it, so the lease still lasts until
        // `at(4_500)`, as the first request had it: not until `at(4_400)`, and not until
        // `at(4_450)` when the request has ended.
        assert_eq!(asks(&mut state, &config, "s3", P, at(4_100)), secs(300));
        assert_eq!(kept(&state, "s3"), Some((at(4_500), secs(300))));
        ends(&mut state, &config, "s3", P, at(4_150));
        assert_eq!(kept(&state, "s3"), Some((at(4_500), secs(300))));
        state.expire(&config, at(4_499));
        assert!(kept(&state, "s3").is_some());
        state.expire(&config, at(4_500));
        assert!(kept(&state, "s3").is_none());
        // A request that ends later than that is counted with its five minutes.
        assert_eq!(asks(&mut state, &config, "s3", P, at(4_600)), secs(300));
        ends(&mut state, &config, "s3", P, at(4_800));
        assert_eq!(kept(&state, "s3"), Some((at(5_100), secs(300))));

        // A hop that outlasts the lease's time. The plugin forgets the lease while its
        // request is still on the prefill worker, and remembers it again when the request
        // ends, for the time that a request booked then would ask for.
        let mut state = State::new(config.workers.len());
        asks(&mut state, &config, "s1", P, at(0));
        let (asked, _) = spaced(&mut state, &config, ("s1", P), at(0), &[400_000; 8]);
        assert_eq!(asked[7], secs(500));
        state.expire(&config, at(3_700));
        assert_eq!((state.leases.len(), state.leased.lapsed), (0, 1));
        ends(&mut state, &config, "s1", P, at(3_710));
        assert_eq!(kept(&state, "s1"), Some((at(4_210), secs(500))));
    }

    #[test]
    fn a_gap_is_one_sessions_own_and_the_sessions_of_a_worker_share_its_gaps() {
        let config = gauging(|_| {});
        let mut state = State::new(config.workers.len());
        let start = Instant::now();
        // Three sessions, whose first requests are ten seconds apart, and whose turns are
        // `secs(400)`, `secs(500)` and `secs(700)` apart: four turns each, in the order of
        // their time.
        let mut turns: Vec<(u64, &str)> = Vec::new();
        for (session, first, every) in [("s1", 0, 400), ("s2", 10, 500), ("s3", 20, 700)] {
            turns.extend((0..4).map(|turn| (first + turn * every, session)));
        }
        turns.sort_unstable();
        let asked: Vec<Duration> = turns
            .iter()
            .map(|&(seconds, session)| asks(&mut state, &config, session, P, start + secs(seconds)))
            .collect();
        // Nine gaps, each the time since the same session's last request and none the time
        // since another session's, in the order in which they closed.
        assert_eq!(
            seen(&state, P),
            vec![400, 500, 700, 400, 500, 400, 700, 500, 700]
        );
        assert_eq!(state.workers[P].gaps.asked.len(), 3);
        // The eleventh request closes the eighth gap. Of those eight the longest is
        // `secs(700)`, and of all nine the ninth is: `secs(875)` for whichever session asks.
        assert_eq!(asked[..10], vec![secs(300); 10]);
        assert_eq!(asked[10..], vec![secs(875); 2]);
        assert_eq!((turns[10].1, turns[11].1), ("s2", "s3"));
    }

    #[test]
    fn a_session_that_ends_is_forgotten_and_one_that_asks_under_its_name_later_is_new() {
        let config = gauging(|_| {});
        let mut state = State::new(config.workers.len());
        let start = Instant::now();
        let at = |seconds: u64| start + secs(seconds);
        // The sessions whose last lease request on the prefill worker is remembered.
        let known = |state: &State| {
            let mut sessions: Vec<&str> = Vec::new();
            sessions.extend(state.workers[P].gaps.asked.keys().map(String::as_str));
            sessions.sort_unstable();
            sessions.join(" ")
        };
        let on_prefill = (Booked::Prefill, Some(P));
        asks(&mut state, &config, "s1", P, at(0));
        asks(&mut state, &config, "s2", P, at(0));
        asks(&mut state, &config, "s1", P, at(400));
        assert_eq!(
            (known(&state), seen(&state, P)),
            ("s1 s2".to_string(), vec![400])
        );
        // Session 1's last request says `true` and takes the prefill hop. Its prefill
        // booking leaves the session as it is: the request may fail in its hop and be sent
        // again. Its decode booking ends the session.
        let last = words("s1", FINAL, None);
        let carried = state.lease_booked(&config, on_prefill, last, "f", &[1], 32, at(800));
        assert_eq!((carried.asked, known(&state)), (None, "s1 s2".to_string()));
        let on_decode = (Booked::Handoff, Some(P));
        state.lease_booked(&config, on_decode, last, "f", &[1], 32, at(810));
        assert_eq!(
            (known(&state), seen(&state, P)),
            ("s2".to_string(), vec![400])
        );
        // Whatever became of a lease, the time to the session's next lease request is a
        // gap. Session 2's lease ended by its time long ago, and its request `secs(900)`
        // after the first asks for a new one.
        state.expire(&config, at(900));
        assert_eq!((state.leases.len(), state.leased.lapsed), (0, 2));
        let said = words("s2", CONTINUES, None);
        let carried = state.lease_booked(&config, on_prefill, said, "s2", &[1], 32, at(900));
        assert_eq!(
            (carried.asked, seen(&state, P)),
            (Some(false), vec![400, 900])
        );
        // That lease is released: the announced turn comes, says nothing and stays on its
        // decode worker, and the next request on the prefill worker carries the release.
        // The session has not said that it is over, so it is still remembered.
        ends(&mut state, &config, "s2", P, at(920));
        let silent = words("s2", None, None);
        state.lease_booked(
            &config,
            (Booked::Decode, None),
            silent,
            "n",
            &[1, 2],
            32,
            at(950),
        );
        let carried = state.lease_booked(&config, on_prefill, None, "o", &[9], 32, at(960));
        assert_eq!(
            carried.released,
            vec![("s2".to_string(), Due::Served, 10_000)]
        );
        assert_eq!((state.leases.len(), known(&state)), (0, "s2".to_string()));
        asks(&mut state, &config, "s2", P, at(1_300));
        assert_eq!(seen(&state, P), vec![400, 900, 400]);
        // Session 1 sends again under its old name, a thousand seconds after its last
        // lease request. It is a new session: that time is no gap, and the time to its
        // next request is.
        asks(&mut state, &config, "s1", P, at(1_400));
        assert_eq!(seen(&state, P), vec![400, 900, 400]);
        asks(&mut state, &config, "s1", P, at(1_900));
        assert_eq!(seen(&state, P), vec![400, 900, 400, 500]);
        // A session that ends at a turn its decode worker prefills is forgotten as well.
        let last = words("s1", FINAL, None);
        state.lease_booked(
            &config,
            (Booked::Decode, None),
            last,
            "g",
            &[1],
            32,
            at(1_950),
        );
        assert_eq!(known(&state), "s2");
    }

    #[test]
    fn at_most_max_leases_sessions_are_remembered_for_their_gaps() {
        let config = gauging(|_| {});
        let start = Instant::now();
        let mut state = State::new(config.workers.len());
        // One session more than the bound asks, each a millisecond after the one before,
        // and none says that it is over.
        for session in 0..=MAX_LEASES as u64 {
            let at = start + Duration::from_millis(session);
            asks(&mut state, &config, &format!("s{session}"), P, at);
        }
        // The one that asked longest ago went.
        let gaps = &state.workers[P].gaps;
        assert_eq!((gaps.asked.len(), gaps.seen.len()), (MAX_LEASES, 0));
        assert!(!gaps.asked.contains_key("s0") && gaps.asked.contains_key("s1"));
        // It counts as new when it asks again, which sends the next oldest away. A session
        // that stayed has its gap.
        asks(&mut state, &config, "s0", P, start + secs(100));
        let gaps = &state.workers[P].gaps;
        assert_eq!((gaps.asked.len(), gaps.seen.len()), (MAX_LEASES, 0));
        assert!(gaps.asked.contains_key("s0") && !gaps.asked.contains_key("s1"));
        asks(&mut state, &config, "s2", P, start + secs(200));
        assert_eq!(seen(&state, P), vec![199]);
        assert_eq!(state.workers[P].gaps.asked.len(), MAX_LEASES);
    }

    #[test]
    fn the_cpu_retain_of_a_booking_carries_the_time_that_the_gaps_give() {
        // The configured time is a second, and the turns of a session are two seconds
        // apart, so that little time has to pass here.
        let shared = unseen(gauging(|config| config.host_lease_ttl_ms = Some(1_000)));
        // Let `by` pass for the leases and for the sessions' last lease requests.
        let passes = |by: Duration| {
            later(&shared, by);
            for worker in &mut shared.state.lock().workers {
                for at in worker.gaps.asked.values_mut() {
                    *at -= by;
                }
            }
        };
        let name = "kvcr-peer-fetch:s1".to_string();
        // The session's first turn and seven more: seven gaps, and every `cpu.retain` asks
        // for the configured second. Each lease is over before the next turn comes.
        for turn in 0..8 {
            let id = format!("t{turn}");
            let (on_prefill, on_decode) = hop(&shared, &id, ("s1", CONTINUES), prompt(1, 4 + turn));
            assert_eq!(
                on_prefill,
                vec![("cpu.retain".to_string(), name.clone(), Some(1.0))]
            );
            assert!(on_decode.is_empty());
            passes(secs(2));
        }
        // The ninth turn closes the eighth gap. Its `cpu.retain` asks for the longest of
        // the eight multiplied by 1.25, each of which is two seconds and the little time
        // that this test took between two bookings.
        let said = Some(("s1", CONTINUES));
        let before = Instant::now();
        let on_prefill = shared.booked(Some("tcp://p:1"), 1, "t8", prompt(1, 12), said);
        let asked = leased(&on_prefill);
        assert_eq!(asked.len(), 1);
        assert_eq!((asked[0].0.as_str(), &asked[0].1), ("cpu.retain", &name));
        let ttl_s = asked[0].2.unwrap();
        let state = shared.state.lock();
        let longest = *state.workers[P].gaps.seen.iter().max().unwrap();
        assert!(longest >= secs(2));
        assert_eq!(ttl_s, (longest + longest / 4).as_secs_f64());
        // The plugin's books have the same time, counted from the booking, and so has the
        // `leases` line.
        assert_eq!((state.leases.len(), state.leased.lapsed), (1, 8));
        let lease = &state.leases[0];
        assert_eq!(lease.ttl.as_secs_f64(), ttl_s);
        assert!(before + lease.ttl <= lease.until && lease.until <= Instant::now() + lease.ttl);
        let line = state.lease_line(&shared.config).unwrap();
        let counted =
            "live 1 asking 1 due 0 | asked 9 renewed 0 released 0 kept 0 lapsed 8 forgotten 0";
        assert_eq!(line, format!("{counted} | prefill ttl_s {ttl_s} gaps 8"));
    }

    #[test]
    fn with_two_prefill_workers_a_lease_ends_by_its_own_workers_time_and_a_session_ends_on_both() {
        let mut config = two_prefill(0);
        config.host_lease = true;
        config.host_lease_ttl_auto = true;
        config.validate().unwrap();
        let mut state = State::new(config.workers.len());
        let start = Instant::now();
        let at = |seconds: u64| start + secs(seconds);
        // Until when the plugin keeps the lease of a session on a worker, and the time it
        // counts with.
        let kept = |state: &State, session: &str, worker: usize| {
            let held = |lease: &&Lease| lease.session == session && lease.worker == worker;
            let lease = state.leases.iter().find(held);
            lease.map(|lease| (lease.until, lease.ttl))
        };
        // The first prefill worker has shown eight gaps of `secs(400)`, the second none: a
        // lease gets `secs(500)` on the first and the configured five minutes on the second.
        asks(&mut state, &config, "s1", 0, at(0));
        spaced(&mut state, &config, ("s1", 0), at(0), &[400_000; 8]);
        // Session 2 has a request in its hop on each of them, the second worker's first.
        assert_eq!(asks(&mut state, &config, "s2", 1, at(3_300)), secs(300));
        assert_eq!(asks(&mut state, &config, "s2", 0, at(3_310)), secs(500));
        // Each request ends, and its lease is kept for the time that the `cpu.retain` on
        // its own worker carried, not for the time of the session's lease on the other.
        ends(&mut state, &config, "s2", 0, at(3_320));
        ends(&mut state, &config, "s2", 1, at(3_330));
        assert_eq!(kept(&state, "s2", 0), Some((at(3_820), secs(500))));
        assert_eq!(kept(&state, "s2", 1), Some((at(3_630), secs(300))));
        // Both workers remember when the session last asked there, until a request says
        // that the session is over: then neither does.
        let known =
            |state: &State, worker: usize| state.workers[worker].gaps.asked.contains_key("s2");
        assert!(known(&state, 0) && known(&state, 1));
        let last = words("s2", FINAL, None);
        state.lease_booked(
            &config,
            (Booked::Decode, None),
            last,
            "f",
            &[1],
            32,
            at(3_400),
        );
        assert!(!known(&state, 0) && !known(&state, 1));
        assert!(state.workers[0].gaps.asked.contains_key("s1"));
    }

    #[test]
    fn a_booking_that_carries_no_cpu_retain_closes_no_gap() {
        let config = gauging(|_| {});
        let mut state = State::new(config.workers.len());
        let start = Instant::now();
        let at = |seconds: u64| start + secs(seconds);
        let said = words("s1", CONTINUES, None);
        let on_prefill = (Booked::Prefill, Some(P));
        asks(&mut state, &config, "s1", P, at(0));
        // A request that says `false` whose hint has no room for a lease action, and one
        // whose prompt has no full block: neither carries `cpu.retain`, so neither closes a
        // gap, and neither is the booking from which the next gap is counted.
        let carried = state.lease_booked(&config, on_prefill, said, "full", &[1], 0, at(400));
        assert_eq!((carried.asked, seen(&state, P)), (None, vec![]));
        let carried = state.lease_booked(&config, on_prefill, said, "short", &[], 32, at(500));
        assert_eq!((carried.asked, seen(&state, P)), (None, vec![]));
        // So does a request of the session that says nothing.
        let silent = words("s1", None, None);
        let carried = state.lease_booked(&config, on_prefill, silent, "silent", &[1], 32, at(600));
        assert_eq!((carried.asked, seen(&state, P)), (None, vec![]));
        // The next request that carries one closes the gap since the last that did.
        asks(&mut state, &config, "s1", P, at(900));
        assert_eq!(seen(&state, P), vec![900]);
    }

    // The room of a prefill worker's host tier (`host_lease_room`).

    /// The words of the two rules.
    const RULES: [&str; 2] = ["worth", "book"];

    /// `leasing` with one decode worker and the rule that `rule` names, for a prefill worker
    /// whose host tier holds `host_blocks` blocks. 0 leaves the size to be learned.
    fn rooming(rule: &str, host_blocks: usize, switch: impl Fn(&mut Config)) -> Config {
        leasing(1, |config| {
            config.host_lease_room = Some(rule.to_string());
            config.host_blocks = host_blocks;
            switch(config);
        })
    }

    /// A request `id` of `session` that says `false` is booked on the prefill worker at
    /// `at` with the prompt `turn`: what the booking carries for the leases.
    fn announces(
        state: &mut State,
        config: &Config,
        (session, id): (&str, &str),
        turn: &[u64],
        at: Instant,
    ) -> Carried {
        let said = words(session, CONTINUES, None);
        state.lease_booked(config, (Booked::Prefill, Some(P)), said, id, turn, 32, at)
    }

    #[test]
    fn the_room_rule_is_off_unless_asked_for_and_is_checked() {
        let config: Config = serde_json::from_value(parameters(1, 0)).unwrap();
        assert_eq!(
            (config.host_lease_room.as_deref(), config.room_rule()),
            (None, None)
        );
        assert_eq!(config.host_blocks, 0);
        assert!(config.workers.iter().all(|worker| worker.host_blocks == 0));
        let poolless = |edit: &dyn Fn(&mut serde_json::Value)| {
            let mut value = parameters(1, 0);
            edit(&mut value);
            let config: Config =
                serde_json::from_value(value).map_err(|error| error.to_string())?;
            config.validate().map(|()| config)
        };
        for (word, rule) in [("worth", RoomRule::Worth), ("book", RoomRule::Book)] {
            // With the lease, the word is enough: the size of the host tier is then learned.
            let config = poolless(&|v| {
                v["host_lease"] = true.into();
                v["host_lease_room"] = word.into();
            })
            .unwrap();
            assert_eq!((config.room_rule(), rule.name()), (Some(rule), word));
            assert_eq!(config.host_blocks, 0);
            // The rule decides whether a lease is asked for, so it needs the lease.
            for switch in [None, Some(false)] {
                assert_eq!(
                    check(|v| {
                        if let Some(switch) = switch {
                            v["host_lease"] = switch.into();
                        }
                        v["host_lease_room"] = word.into();
                    }),
                    Err("host_lease_room needs host_lease".to_string())
                );
            }
        }
        // A word that names no rule is refused by the parameter's name, with the two that do.
        for wrong in ["value", "Worth", "BOOK", "book ", "true", "on", ""] {
            let refused = check(|v| {
                v["host_lease"] = true.into();
                v["host_lease_room"] = wrong.into();
            });
            let message = format!("host_lease_room must be \"worth\" or \"book\", not {wrong:?}");
            assert_eq!(refused, Err(message));
        }
        // What is no word at all is refused when the parameters are read.
        for wrong in [
            serde_json::json!(true),
            serde_json::json!(1),
            serde_json::json!(["worth"]),
        ] {
            let refused = check(|v| {
                v["host_lease"] = true.into();
                v["host_lease_room"] = wrong.clone();
            });
            let refused = refused.unwrap_err();
            assert!(refused.contains("expected a string"), "{refused}");
        }
        // Said to be nothing, it is as if it were not said.
        let config = poolless(&|v| {
            v["host_lease"] = true.into();
            v["host_lease_room"] = serde_json::Value::Null;
        })
        .unwrap();
        assert_eq!(config.room_rule(), None);
        // A name that is nearly right is refused as well, like every unknown parameter.
        for name in ["host_lease_worth", "host_lease_book", "host_room"] {
            let refused = check(|v| {
                v["host_lease"] = true.into();
                v[name] = true.into();
            });
            assert!(refused.unwrap_err().contains("unknown field"));
        }

        // The size of the host tier: one figure for every prefill worker.
        let sized = |edit: &dyn Fn(&mut serde_json::Value)| {
            poolless(&|v| {
                v["host_lease"] = true.into();
                v["host_lease_room"] = "worth".into();
                edit(v);
            })
        };
        let config = sized(&|v| v["host_blocks"] = 5_000.into()).unwrap();
        assert_eq!(
            (config.host_blocks, config.workers[P].host_blocks),
            (5_000, 0)
        );
        // Or a prefill worker's own, in its entry of `workers`.
        let config = sized(&|v| v["workers"][P]["host_blocks"] = 6_000.into()).unwrap();
        assert_eq!(
            (config.host_blocks, config.workers[P].host_blocks),
            (0, 6_000)
        );
        assert!(
            sized(&|v| {
                v["host_blocks"] = 5_000.into();
                v["workers"][P]["host_blocks"] = 6_000.into();
            })
            .is_ok()
        );
        // 0 is to learn it, as if nothing were said.
        let config = sized(&|v| v["host_blocks"] = 0.into()).unwrap();
        assert_eq!(config.host_blocks, 0);
        // A decode worker's host tier is asked for no lease, so its size would not be read.
        assert_eq!(
            sized(&|v| v["workers"][D]["host_blocks"] = 6_000.into()).map(|_| ()),
            Err(
                "host_blocks of worker decode0 would not be read: only a prefill worker's host \
                 tier holds leases"
                    .to_string()
            )
        );
        // Only the rule reads the size.
        for lease in [false, true] {
            for of_worker in [false, true] {
                let refused = poolless(&|v| {
                    v["host_lease"] = lease.into();
                    match of_worker {
                        true => v["workers"][P]["host_blocks"] = 5_000.into(),
                        false => v["host_blocks"] = 5_000.into(),
                    }
                });
                assert_eq!(
                    refused.map(|_| ()),
                    Err("host_blocks needs host_lease_room".to_string())
                );
            }
        }
        // It is a whole number of blocks.
        for wrong in [
            serde_json::json!(-1),
            serde_json::json!(1.5),
            serde_json::json!("5000"),
            serde_json::json!(true),
        ] {
            assert!(sized(&|v| v["host_blocks"] = wrong.clone()).is_err());
            assert!(sized(&|v| v["workers"][P]["host_blocks"] = wrong.clone()).is_err());
        }
        // What a launcher passes for one prefill and one decode worker without pools, with
        // the parameters of the hold on announcement and the rule laid over its top level:
        // the worker list is the launcher's own and need not be said again.
        let over = serde_json::json!({
            "host_lease": true, "host_lease_ttl_ms": 300_000, "min_fetch_blocks": 1_000_000,
            "host_lease_room": "book", "host_blocks": 5_000,
        });
        let config = poolless(&|v| {
            v["local_prefill_tokens"] = 4332.into();
            for (key, setting) in over.as_object().unwrap() {
                v[key.as_str()] = setting.clone();
            }
        })
        .unwrap();
        assert_eq!(config.room_rule(), Some(RoomRule::Book));
        let state = State::new(config.workers.len());
        assert_eq!(state.host_room(&config, P), (Some(5_000), "configured"));
    }

    #[test]
    fn a_host_tiers_size_is_its_workers_own_figure_before_the_one_for_all_prefill_workers() {
        let mut config = two_prefill(0);
        config.host_lease = true;
        config.host_lease_room = Some("worth".to_string());
        config.validate().unwrap();
        let state = State::new(config.workers.len());
        // Nothing is said and nothing was seen.
        assert_eq!(state.host_room(&config, 0), (None, "unknown"));
        assert_eq!(state.host_room(&config, 1), (None, "unknown"));
        // One figure for all.
        config.host_blocks = 100;
        assert_eq!(state.host_room(&config, 0), (Some(100), "configured"));
        assert_eq!(state.host_room(&config, 1), (Some(100), "configured"));
        // A worker's own figure takes its place for that worker.
        config.workers[1].host_blocks = 60;
        config.validate().unwrap();
        assert_eq!(state.host_room(&config, 0), (Some(100), "configured"));
        assert_eq!(state.host_room(&config, 1), (Some(60), "configured"));
        // With only that one said, the other worker's size is learned.
        config.host_blocks = 0;
        assert_eq!(state.host_room(&config, 0), (None, "unknown"));
        assert_eq!(state.host_room(&config, 1), (Some(60), "configured"));
        let line = state.lease_line(&config).unwrap();
        assert!(line.contains(" | room worth "), "{line}");
        assert!(line.contains("room_blocks 0(unknown), prefill1 "), "{line}");
        assert!(line.ends_with("room_blocks 60(configured)"), "{line}");
    }

    #[test]
    fn the_blocks_in_a_host_tier_are_counted_as_the_blocks_in_a_pool_are() {
        let config = config(1);
        let now = Instant::now();
        let mut state = State::new(config.workers.len());
        // The blocks in the prefill worker's host tier, the most there have been, and
        // whether the tier has dropped one.
        let tier = |state: &State| {
            let worker = &state.workers[P];
            (worker.host, worker.host_max, worker.host_evicted)
        };
        // A block counts once, however often it is stored, and only in the host tier.
        state.store(P, &[1, 2, 3], HOST, now);
        state.store(P, &[3, 4], HOST, now);
        state.store(P, &[4, 5], GPU, now);
        state.store(P, &[6], POOL, now);
        assert_eq!(tier(&state), (4, 4, false));
        // A block that leaves another tier, or one that the tier was never seen to hold, is
        // no drop of the host tier.
        state.removed(P, &[4, 5], GPU, now);
        state.removed(P, &[6], POOL, now);
        state.removed(P, &[9], HOST, now);
        assert_eq!(tier(&state), (4, 4, false));
        // A block that leaves the host tier is. The most it has held stays.
        state.removed(P, &[1, 2], HOST, now);
        assert_eq!(tier(&state), (2, 4, true));
        state.store(P, &[7], HOST, now);
        assert_eq!(tier(&state), (3, 4, true));
        // Each worker has its own figures.
        let other = &state.workers[D];
        assert_eq!(
            (other.host, other.host_max, other.host_evicted),
            (0, 0, false)
        );
        // A pool that is cleared leaves them. A host tier that is cleared starts anew.
        state.clear(P, POOL);
        assert_eq!(tier(&state), (3, 4, true));
        state.clear(P, GPU | HOST);
        assert_eq!(tier(&state), (0, 0, false));
        state.store(P, &[1, 2], HOST, now);
        assert_eq!(tier(&state), (2, 2, false));
    }

    #[test]
    fn a_host_tiers_size_is_learned_once_it_has_dropped_a_block() {
        let config = rooming("worth", 0, |_| {});
        let now = Instant::now();
        let mut state = State::new(config.workers.len());
        // The stream's first batch is numbered 0: it is followed from its start.
        assert_eq!(state.sequenced(P, 0), (None, false));
        state.store(P, &[1, 2, 3, 4, 5, 6], HOST, now);
        // The tier has dropped nothing: it may hold more than it has shown.
        assert_eq!(state.host_room(&config, P), (None, "unknown"));
        // It drops a block for the next one it takes: it is full, and the most it has
        // shown is its size.
        assert_eq!(state.sequenced(P, 1), (None, false));
        state.removed(P, &[1], HOST, now);
        state.store(P, &[7], HOST, now);
        assert_eq!(state.host_room(&config, P), (Some(6), "seen"));
        // What it holds later changes nothing.
        state.removed(P, &[2, 3], HOST, now);
        assert_eq!(state.host_room(&config, P), (Some(6), "seen"));
        let line = state.lease_line(&config).unwrap();
        assert!(line.ends_with("room_blocks 6(seen)"), "{line}");
        // The decode worker's stream was not followed, and its tier holds no lease.
        assert_eq!(state.host_room(&config, D), (None, "unknown"));
    }

    #[test]
    fn a_host_tier_is_not_sized_by_an_inventory_that_missed_a_batch() {
        let config = rooming("worth", 0, |_| {});
        let now = Instant::now();
        // What the events of a tier of four blocks show when it is full and takes one more.
        let fills = |state: &mut State| {
            state.store(P, &[1, 2, 3, 4], HOST, now);
            state.removed(P, &[1], HOST, now);
            state.store(P, &[5], HOST, now);
        };
        let unknown = (None, "unknown");
        // A stream that is joined after its first batch: the tier may hold blocks that
        // were stored before, so the most that was seen is not its size. Batches that
        // follow in order do not mend that.
        let mut state = State::new(config.workers.len());
        assert_eq!(state.sequenced(P, 7), (None, true));
        fills(&mut state);
        let seen = &state.workers[P];
        assert_eq!((seen.host_max, seen.host_evicted), (4, true));
        assert_eq!(state.host_room(&config, P), unknown);
        assert_eq!(state.sequenced(P, 8), (None, false));
        assert_eq!(state.host_room(&config, P), unknown);
        assert_eq!(
            (state.counters.late_joins, state.counters.stream_resets),
            (1, 0)
        );
        // A stream that is followed from its start and then skips a number: the inventory
        // is reset, and what the tier shows from there on is not all it holds.
        let mut state = State::new(config.workers.len());
        assert_eq!(state.sequenced(P, 0), (None, false));
        fills(&mut state);
        assert_eq!(state.host_room(&config, P), (Some(4), "seen"));
        assert_eq!(state.sequenced(P, 3), (Some(1), false));
        let seen = &state.workers[P];
        assert_eq!((seen.host, seen.host_max, seen.host_evicted), (0, 0, false));
        assert_eq!(state.counters.stream_resets, 1);
        fills(&mut state);
        assert_eq!(state.sequenced(P, 4), (None, false));
        assert_eq!(state.host_room(&config, P), unknown);
        // The worker restarts: its stream numbers from 0 again, which is one more skip,
        // and from there the inventory is whole. The size is learned as at the start.
        assert_eq!(state.sequenced(P, 0), (Some(5), false));
        assert_eq!(state.host_room(&config, P), unknown);
        fills(&mut state);
        assert_eq!(state.host_room(&config, P), (Some(4), "seen"));
        // A batch that cannot be read resets the inventory as a skipped one does.
        state.unread(P);
        assert_eq!(state.counters.stream_resets, 3);
        assert_eq!(state.sequenced(P, 1), (None, false));
        fills(&mut state);
        assert_eq!(state.host_room(&config, P), unknown);
        // With `host_blocks` the size is the operator's, whatever the stream did.
        let config = rooming("worth", 9, |_| {});
        let mut state = State::new(config.workers.len());
        assert_eq!(state.sequenced(P, 7), (None, true));
        fills(&mut state);
        assert_eq!(state.host_room(&config, P), (Some(9), "configured"));
    }

    #[test]
    fn a_block_that_a_host_tier_was_not_seen_to_hold_is_not_counted_when_it_leaves() {
        let config = config(1);
        let now = Instant::now();
        let mut state = State::new(config.workers.len());
        let tier = |state: &State| {
            let worker = &state.workers[P];
            (worker.host, worker.host_max, worker.host_evicted)
        };
        // Two blocks in the prefill worker's host tier, one that the worker holds on its
        // GPU only, and one that it holds in its pool only.
        state.store(P, &[1, 2], HOST, now);
        state.store(P, &[3], GPU, now);
        state.store(P, &[4], POOL, now);
        assert_eq!(tier(&state), (2, 2, false));
        // The worker says that the last two have left its host tier, where the plugin
        // never saw them: the count stays what it was, and no drop is noted, so nothing
        // is learned of the tier's size.
        state.removed(P, &[3, 4], HOST, now);
        assert_eq!(tier(&state), (2, 2, false));
        let held = &state.workers[P].held;
        assert_eq!((held.get(&3), held.get(&4)), (Some(&GPU), Some(&POOL)));
        // With no block in the count, one that leaves unseen takes none from it.
        state.removed(P, &[1, 2], HOST, now);
        assert_eq!(tier(&state), (0, 2, true));
        state.removed(P, &[3], HOST, now);
        assert_eq!(tier(&state), (0, 2, true));
    }

    #[test]
    fn a_batch_that_cannot_be_read_resets_what_a_host_tier_has_shown() {
        let config = rooming("worth", 0, |_| {});
        let now = Instant::now();
        let mut state = State::new(config.workers.len());
        // A tier of four blocks that is full and takes one more, on a stream that is
        // followed from its first batch: its size is known.
        assert_eq!(state.sequenced(P, 0), (None, false));
        state.store(P, &[1, 2, 3, 4], HOST, now);
        state.store(P, &[4, 5], GPU, now);
        state.removed(P, &[1], HOST, now);
        state.store(P, &[6], HOST, now);
        assert_eq!(state.host_room(&config, P), (Some(4), "seen"));
        // The next batch cannot be read. What it said of the tier is lost, so the whole
        // inventory of the worker is forgotten, its host tier's with the rest, and the
        // tier's figures start anew.
        state.unread(P);
        let seen = &state.workers[P];
        assert!(seen.held.is_empty());
        assert_eq!((seen.host, seen.host_max, seen.host_evicted), (0, 0, false));
        assert_eq!(state.counters.stream_resets, 1);
        // The stream is not followed whole from here on, also when the tier fills and
        // drops a block again: the size stays unknown until the worker restarts.
        state.store(P, &[2, 3, 4, 6], HOST, now);
        state.removed(P, &[2], HOST, now);
        assert_eq!(state.host_room(&config, P), (None, "unknown"));
    }

    #[test]
    fn a_block_is_counted_once_for_all_the_prompts_that_agree_on_everything_up_to_it() {
        // Session 1 has asked for a lease with a prompt of four blocks. A request of
        // session 2 then announces with `turn`: whether it carries `cpu.retain` on a host
        // tier of `host_blocks`, and if not how many blocks were counted.
        let fits = |rule: &str, host_blocks: usize, turn: &[u64]| {
            let config = rooming(rule, host_blocks, |_| {});
            let mut state = State::new(config.workers.len());
            let now = Instant::now();
            let first = announces(&mut state, &config, ("s1", "a"), &[11, 12, 13, 14], now);
            assert_eq!(first.asked, Some(false));
            let carried = announces(&mut state, &config, ("s2", "b"), turn, now);
            let counted = carried.withheld.map(|withheld| withheld.book_blocks);
            (carried.asked.is_some(), counted)
        };
        for rule in RULES {
            // No block in common: eight blocks.
            assert_eq!(fits(rule, 8, &[21, 22, 23, 24]), (true, None));
            assert_eq!(fits(rule, 7, &[21, 22, 23, 24]), (false, Some(8)));
            // The first two blocks in common: they are counted once, six blocks.
            assert_eq!(fits(rule, 6, &[11, 12, 23, 24]), (true, None));
            assert_eq!(fits(rule, 5, &[11, 12, 23, 24]), (false, Some(6)));
            // The same prompt, and one that goes on from it.
            assert_eq!(fits(rule, 4, &[11, 12, 13, 14]), (true, None));
            assert_eq!(fits(rule, 6, &[11, 12, 13, 14, 15, 16]), (true, None));
            assert_eq!(fits(rule, 5, &[11, 12, 13, 14, 15, 16]), (false, Some(6)));
            // The same three token-block hashes at the same places after another first
            // block: the tokens are the same and the blocks are not, since a block holds
            // what its tokens are after everything before them. Eight blocks.
            assert_eq!(fits(rule, 8, &[99, 12, 13, 14]), (true, None));
            assert_eq!(fits(rule, 7, &[99, 12, 13, 14]), (false, Some(8)));
            // The first block in common and another second one: seven.
            assert_eq!(fits(rule, 7, &[11, 99, 13, 14]), (true, None));
            assert_eq!(fits(rule, 6, &[11, 99, 13, 14]), (false, Some(7)));
            // The same hashes in another order, and one hash four times: eight each.
            assert_eq!(fits(rule, 7, &[12, 11, 13, 14]), (false, Some(8)));
            assert_eq!(fits(rule, 7, &[21, 21, 21, 21]), (false, Some(8)));
        }
        // The running numbers themselves: one for each block, the same for two prompts as
        // far as they agree, and none the same after that.
        let (one, other) = (prefixes(&[11, 12, 13, 14]), prefixes(&[11, 12, 99, 14]));
        assert_eq!((one.len(), other.len()), (4, 4));
        assert_eq!(one[..2], other[..2]);
        assert!(one[2] != other[2] && one[3] != other[3]);
        assert!(prefixes(&[]).is_empty());
    }

    #[test]
    fn a_leases_blocks_are_counted_anew_when_its_prompt_changes() {
        for rule in RULES {
            let (roomy, tight) = (rooming(rule, 100, |_| {}), rooming(rule, 7, |_| {}));
            let mut state = State::new(roomy.workers.len());
            let now = Instant::now();
            announces(&mut state, &roomy, ("s1", "a"), &[11, 12, 13, 14], now);
            // A request of session 2 is counted beside session 1's lease, whose blocks are
            // kept with the lease from here on. It does not fit a tier of seven blocks.
            let second = announces(&mut state, &tight, ("s2", "b"), &[21, 22, 23, 24], now);
            let counted = second.withheld.map(|withheld| withheld.book_blocks);
            assert_eq!((second.asked, counted), (None, Some(8)));
            // Session 1 asks again with a prompt that was rewritten from its first block
            // and is as long as the one before.
            let renewed = announces(&mut state, &roomy, ("s1", "c"), &[31, 32, 33, 34], now);
            assert_eq!(renewed.asked, Some(true));
            // A request of session 3 with session 1's first prompt is counted beside the
            // new one: eight blocks, and not the four of two prompts that are the same.
            let third = announces(&mut state, &tight, ("s3", "d"), &[11, 12, 13, 14], now);
            let counted = third.withheld.map(|withheld| withheld.book_blocks);
            assert_eq!((third.asked, counted), (None, Some(8)));
            // One with the new prompt shares all of it.
            let fourth = announces(&mut state, &tight, ("s4", "e"), &[31, 32, 33, 34], now);
            assert_eq!((fourth.asked, fourth.withheld), (Some(false), None));
        }
    }

    #[test]
    fn a_request_whose_prompt_does_not_fit_the_host_tier_carries_no_cpu_retain() {
        for rule in RULES {
            // A host tier of eight blocks, and the first turns of three sessions with four
            // blocks each. Two fit.
            let shared = unseen(rooming(rule, 8, |_| {}));
            let first = hop(&shared, "a1", ("s1", CONTINUES), prompt(1, 4));
            assert_eq!(first, (vec![retain("s1")], Vec::new()));
            let second = hop(&shared, "a2", ("s2", CONTINUES), prompt(2, 4));
            assert_eq!(second, (vec![retain("s2")], Vec::new()));
            // The third does not: its prefill booking carries nothing, no lease is
            // remembered for it, and its hop is marked.
            let said = Some(("s3", CONTINUES));
            let on_prefill = shared.booked(Some("tcp://p:1"), 1, "a3", prompt(3, 4), said);
            assert!(on_prefill.is_empty());
            let two = vec![
                ("s1".to_string(), P, 4, false, None),
                ("s2".to_string(), P, 4, false, None),
            ];
            assert_eq!(leases(&shared), two);
            {
                let state = shared.state.lock();
                assert!(state.hops["a3"].withheld);
                let counted = &state.leased;
                assert_eq!((counted.asked, counted.withheld), (2, 1));
            }
            // Its decode booking ends the hop of a request that asked for nothing: no
            // lease is remembered there either.
            let on_decode = shared.booked(Some("tcp://d0:1"), 2, "a3", prompt(3, 4), said);
            assert!(on_decode.is_empty());
            assert_eq!(leases(&shared), two);
            // No release follows: not on the next request on the prefill worker, and not
            // when the session ends.
            assert!(carrier(&shared, "o1").is_empty());
            assert!(local(&shared, "b3", ("s3", FINAL), prompt(3, 6)).is_empty());
            assert!(carrier(&shared, "o2").is_empty());
            assert_eq!(leases(&shared), two);
            // The `leases` line is the one it was, and goes on with the rule's name and
            // what the rule did.
            let state = shared.state.lock();
            let line = state.lease_line(&shared.config).unwrap();
            let head =
                "live 2 asking 0 due 0 | asked 2 renewed 0 released 0 kept 0 lapsed 0 forgotten 0";
            assert!(
                line.starts_with(&format!("{head} | room {rule} ")),
                "{line}"
            );
            assert!(line.contains(" withheld 1 "), "{line}");
        }
    }

    #[test]
    fn a_withheld_booking_says_how_many_blocks_were_counted_against_how_many_the_tier_holds() {
        for rule in RULES {
            let config = rooming(rule, 8, |_| {});
            let mut state = State::new(config.workers.len());
            let now = Instant::now();
            for (session, id, turn) in [("s1", "a1", prompt(1, 4)), ("s2", "a2", prompt(2, 4))] {
                let carried = announces(&mut state, &config, (session, id), &turn, now);
                assert_eq!((carried.asked, carried.withheld), (Some(false), None));
            }
            let carried = announces(&mut state, &config, ("s3", "a3"), &prompt(3, 4), now);
            assert_eq!((carried.asked, carried.released.len()), (None, 0));
            let withheld = carried.withheld.unwrap();
            assert_eq!((withheld.book_blocks, withheld.room_blocks), (12, 8));
            // A prompt of five blocks is counted with its five.
            let carried = announces(&mut state, &config, ("s4", "a4"), &prompt(4, 5), now);
            let withheld = carried.withheld.unwrap();
            assert_eq!((withheld.book_blocks, withheld.room_blocks), (13, 8));
            assert_eq!(state.leased.withheld, 2);
            // Nothing is asked of the rule for a request that announces nothing, that
            // ends its session, that has no full block or whose hint has no room.
            let on_prefill = (Booked::Prefill, Some(P));
            for (said, turn, room) in [
                (words("s5", None, None), prompt(5, 4), 32),
                (words("s5", FINAL, None), prompt(5, 4), 32),
                (words("s5", CONTINUES, None), Vec::new(), 32),
                (words("s5", CONTINUES, None), prompt(5, 4), 0),
                (None, prompt(5, 4), 32),
            ] {
                let carried = state.lease_booked(&config, on_prefill, said, "n", &turn, room, now);
                assert_eq!(carried, Carried::default());
            }
            assert_eq!((state.leases.len(), state.leased.withheld), (2, 2));
        }
    }

    #[test]
    fn with_the_room_rule_off_bookings_that_overflow_a_host_tier_carry_what_they_carried() {
        // The first turns of four sessions with four blocks each, a second turn of the
        // first, the second session's announced turn on its decode worker, one more
        // session, the end of the third, a request without a session, and a turn of the
        // fourth. For every booking the hint as the router sends it, then the `leases`
        // line and the leases that are remembered.
        let run = |config: Config| {
            let shared = unseen(config);
            let mut sent = Vec::new();
            let mut book = |on: &str, id: &str, turn: Vec<u64>, said: Option<(&str, _)>| {
                let router_id = if on == "tcp://p:1" { 1 } else { 2 };
                let actions = shared.booked(Some(on), router_id, id, turn, said);
                let mut hint = dynamo_kv_hints::KvHint::for_request(id);
                hint.append_numbered(actions).unwrap();
                sent.push(serde_json::to_string(&hint).unwrap());
            };
            let (p, d) = ("tcp://p:1", "tcp://d0:1");
            for session in 1..=4 {
                let (name, id) = (format!("s{session}"), format!("a{session}"));
                book(p, &id, prompt(session, 4), Some((name.as_str(), CONTINUES)));
                book(d, &id, prompt(session, 4), Some((name.as_str(), CONTINUES)));
            }
            book(p, "b1", prompt(1, 6), Some(("s1", CONTINUES)));
            book(d, "b1", prompt(1, 6), Some(("s1", CONTINUES)));
            book(d, "b2", prompt(2, 6), Some(("s2", None)));
            book(p, "a5", prompt(5, 4), Some(("s5", CONTINUES)));
            book(d, "a5", prompt(5, 4), Some(("s5", CONTINUES)));
            book(d, "b3", prompt(3, 6), Some(("s3", FINAL)));
            book(p, "o1", vec![9001, 9002], None);
            book(p, "b4", prompt(4, 8), Some(("s4", CONTINUES)));
            book(d, "b4", prompt(4, 8), Some(("s4", CONTINUES)));
            let line = shared.state.lock().lease_line(&shared.config).unwrap();
            (sent, line, leases(&shared))
        };
        // What the plugin sent for these bookings before it had the parameter, byte for
        // byte.
        let hint = |id: &str, actions: &[String]| {
            let actions = actions.join(",");
            format!(r#"{{"protocol_version":"0.1","message_id":"{id}","actions":[{actions}]}}"#)
        };
        let action = |number: usize, kind: &str, payload: String| {
            let head = format!(r#"{{"action_id":"a{number}","action_type":"{kind}","#);
            format!(r#"{head}"action_version":"1.0","payload":{{{payload}}}}}"#)
        };
        let retains = |number: usize, session: &str| {
            let payload = format!(r#""lease_id":"kvcr-peer-fetch:{session}","ttl_s":300.0"#);
            action(number, "cpu.retain", payload)
        };
        let releases = |number: usize, session: &str| {
            let payload = format!(r#""lease_id":"kvcr-peer-fetch:{session}""#);
            action(number, "cpu.release", payload)
        };
        let before = vec![
            hint("a1", &[retains(1, "s1")]),
            hint("a1", &[]),
            hint("a2", &[retains(1, "s2")]),
            hint("a2", &[]),
            hint("a3", &[retains(1, "s3")]),
            hint("a3", &[]),
            hint("a4", &[retains(1, "s4")]),
            hint("a4", &[]),
            hint("b1", &[retains(1, "s1")]),
            hint("b1", &[]),
            hint("b2", &[]),
            hint("a5", &[releases(1, "s2"), retains(2, "s5")]),
            hint("a5", &[]),
            hint("b3", &[]),
            hint("o1", &[releases(1, "s3")]),
            hint("b4", &[retains(1, "s4")]),
            hint("b4", &[]),
        ];
        // One of them whole, as it was taken down.
        let whole = [
            r#"{"protocol_version":"0.1","message_id":"a5","actions":["#,
            r#"{"action_id":"a1","action_type":"cpu.release","action_version":"1.0","#,
            r#""payload":{"lease_id":"kvcr-peer-fetch:s2"}},"#,
            r#"{"action_id":"a2","action_type":"cpu.retain","action_version":"1.0","#,
            r#""payload":{"lease_id":"kvcr-peer-fetch:s5","ttl_s":300.0}}]}"#,
        ];
        assert_eq!(before[11], whole.concat());
        let line =
            "live 3 asking 0 due 0 | asked 7 renewed 2 released 2 kept 0 lapsed 0 forgotten 0";
        let remembered = vec![
            ("s1".to_string(), P, 6, false, None),
            ("s4".to_string(), P, 8, false, None),
            ("s5".to_string(), P, 4, false, None),
        ];
        // Without the parameter: those hints, that line and those leases.
        let off = run(leasing(1, |_| {}));
        assert_eq!(off, (before.clone(), line.to_string(), remembered.clone()));
        for rule in RULES {
            // With a rule and a host tier whose size is not known, or one that holds all of
            // it: the same hints and leases, and the line goes on.
            for host_blocks in [0, 28] {
                let (sent, said, leases) = run(rooming(rule, host_blocks, |_| {}));
                assert_eq!((&sent, &leases), (&before, &remembered));
                assert!(
                    said.starts_with(&format!("{line} | room {rule} ")),
                    "{said}"
                );
            }
            // With a rule and a host tier of eight blocks, the third session's first turn
            // is the first booking that carries something else: nothing.
            let (sent, _, _) = run(rooming(rule, 8, |_| {}));
            assert_eq!(sent[..4], before[..4]);
            assert_eq!(sent[4], hint("a3", &[]));
            assert_ne!(sent, before);
        }
    }

    #[test]
    fn with_the_room_rule_one_action_is_kept_for_the_cpu_retain_and_releases_take_the_rest() {
        for rule in RULES {
            let config = rooming(rule, 100, |_| {});
            let now = Instant::now();
            let mut state = State::new(config.workers.len());
            let on_prefill = (Booked::Prefill, Some(P));
            // Three sessions ask and then end.
            for word in [CONTINUES, FINAL] {
                for session in 1..=3 {
                    let (id, turn) = (format!("s{session}"), prompt(session, 4));
                    let at = match word == FINAL {
                        true => (Booked::Decode, None),
                        false => on_prefill,
                    };
                    state.lease_booked(&config, at, words(&id, word, None), &id, &turn, 32, now);
                }
            }
            let asks = words("s9", CONTINUES, None);
            // A hint with no room: the request asks for nothing and nothing is released.
            let full = state.lease_booked(&config, on_prefill, asks, "r", &prompt(9, 4), 0, now);
            assert_eq!(full, Carried::default());
            // Room for one action: the request's own retain.
            let one = state.lease_booked(&config, on_prefill, asks, "r", &prompt(9, 4), 1, now);
            assert_eq!((one.asked, one.released.len()), (Some(false), 0));
            // Room for two: one release rides with it, the one that is due longest.
            let two = state.lease_booked(&config, on_prefill, asks, "r", &prompt(9, 4), 2, now);
            assert_eq!(two.asked, Some(true));
            assert_eq!(two.released, vec![("s1".to_string(), Due::Ended, 0)]);
            // A request that asks for nothing leaves every action to the releases.
            let silent = state.lease_booked(&config, on_prefill, None, "o", &[9], 2, now);
            assert_eq!(silent.asked, None);
            let gone: Vec<&str> = silent.released.iter().map(|gone| gone.0.as_str()).collect();
            assert_eq!(gone, ["s2", "s3"]);
            assert_eq!((state.leases.len(), state.leased.released), (1, 3));
        }
    }

    #[test]
    fn a_booking_that_the_room_rule_leaves_without_cpu_retain_still_closes_a_gap() {
        for rule in RULES {
            let config = rooming(rule, 4, |config| config.host_lease_ttl_auto = true);
            let mut state = State::new(config.workers.len());
            let start = Instant::now();
            let at = |seconds: u64| start + secs(seconds);
            // Session 1's prompt fills the tier.
            let first = announces(&mut state, &config, ("s1", "a"), &prompt(1, 4), at(0));
            assert_eq!(first.asked, Some(false));
            // Session 2's turns, `secs(400)` apart, do not fit beside it and carry no
            // `cpu.retain`. Each is a lease request of the session all the same: the time
            // between two of them is the gap that a lease of the session has to last.
            for turn in 0..3 {
                let then = at(10 + 400 * turn);
                let carried = announces(&mut state, &config, ("s2", "b"), &prompt(2, 4), then);
                assert_eq!((carried.asked, carried.withheld.is_some()), (None, true));
            }
            assert_eq!(seen(&state, P), vec![400, 400]);
            assert_eq!(state.workers[P].gaps.asked.len(), 2);
        }
    }

    #[test]
    fn with_the_room_rule_a_request_that_says_nothing_takes_back_its_sessions_release_there() {
        for rule in RULES {
            let shared = unseen(rooming(rule, 100, |_| {}));
            hop(&shared, "a1", ("s1", CONTINUES), prompt(1, 4));
            // A request of the session that its decode worker prefills says that the
            // session is over: the release of its lease is due.
            local(&shared, "b1", ("s1", FINAL), prompt(1, 4));
            let due = |shared: &Shared| leases(shared)[0].4;
            assert_eq!(due(&shared), Some(Due::Ended));
            // The session sends again all the same, a request that says nothing and is
            // booked on the prefill worker. It is about to read its prompt there: it does
            // not carry the release of its own session's lease, and the release is due
            // no more, as without the rule.
            let said = Some(("s1", None));
            let on_prefill = shared.booked(Some("tcp://p:1"), 1, "c1", prompt(1, 5), said);
            assert!(on_prefill.is_empty());
            assert_eq!(due(&shared), None);
            assert_eq!(shared.state.lock().leased.kept, 1);
            // Nor does the next request of no session carry it.
            assert!(carrier(&shared, "o1").is_empty());
            assert_eq!(leases(&shared).len(), 1);
        }
    }

    // Leases by worth (`host_lease_room` `"worth"`).

    /// The plugin's lease book driven at chosen times, in milliseconds after its start, in
    /// the order in which `Shared::book_with` and the router's credit query reach it.
    struct Timed {
        config: Config,
        state: State,
        start: Instant,
    }

    impl Timed {
        fn new(config: Config) -> Self {
            let state = State::new(config.workers.len());
            let start = Instant::now();
            Self {
                config,
                state,
                start,
            }
        }

        fn at(&self, ms: u64) -> Instant {
            self.start + Duration::from_millis(ms)
        }

        /// The router asks what it should count as cached for request `id`: it has arrived.
        fn arrives(&mut self, ms: u64, id: &str, turn: &[u64]) {
            let now = self.at(ms);
            self.state.credit(&self.config, &query(id, 2, turn, 0), now);
        }

        /// A booking of request `id` with the prompt `turn`: `p` on the prefill worker, `h`
        /// the decode booking that ends that hop, `d` a decode booking with no hop. `said`
        /// is its session and what it says of a next turn. What it carries for the leases.
        fn books(
            &mut self,
            ms: u64,
            kind: char,
            id: &str,
            said: Option<(&str, Option<bool>)>,
            turn: &[u64],
        ) -> Carried {
            let now = self.at(ms);
            let (config, state) = (&self.config, &mut self.state);
            state.expire(config, now);
            let withheld = state.hops.get(id).is_some_and(|hop| hop.withheld);
            let on = match kind {
                'p' => {
                    state.hop_booked(id, &[], Some(P), None, now);
                    (Booked::Prefill, Some(P))
                }
                'h' => {
                    assert!(state.hop_finished(id), "{id} has no hop to end");
                    (Booked::Handoff, Some(P))
                }
                _ => (Booked::Decode, None),
            };
            let said = said.and_then(|(session, last)| words(session, last, None));
            let room = MAX_HINT_ACTIONS;
            state.lease_booked_with(config, on, said, id, turn, room, now, withheld)
        }

        /// A turn of `session` that says `false` and takes the prefill hop: booked on the
        /// prefill worker at `ms` and on its decode worker a second later. What its prefill
        /// booking carries.
        fn turn(&mut self, ms: u64, id: &str, session: &str, turn: &[u64]) -> Carried {
            let said = Some((session, CONTINUES));
            let carried = self.books(ms, 'p', id, said, turn);
            assert_eq!(
                self.books(ms + 1_000, 'h', id, said, turn),
                Carried::default()
            );
            carried
        }

        /// The leases that are remembered, by session, each with why its release is due.
        fn leases(&self) -> Vec<(&str, Option<Due>)> {
            let leases = self.state.leases.iter();
            leases
                .map(|lease| (lease.session.as_str(), lease.due.map(|(_, why)| why)))
                .collect()
        }

        /// The lease requests that have ended on the prefill worker, oldest first: for how
        /// many milliseconds each was open and whether it ended in a use.
        fn ended(&self) -> Vec<(u64, bool)> {
            let ended = self.state.workers[P].requests.ended.iter();
            ended
                .map(|(lasted, used)| (lasted.as_millis() as u64, *used))
                .collect()
        }

        /// The sessions whose lease request is open on the prefill worker, in the order in
        /// which they asked.
        fn open(&self) -> Vec<&str> {
            let open = self.state.workers[P].requests.open.iter();
            open.map(|open| open.session.as_str()).collect()
        }

        /// The prefill worker has shown these ended lease requests and no others: for how
        /// many seconds each was open and whether it ended in a use.
        fn has_seen(&mut self, ended: &[(u64, bool)]) {
            let ended = ended.iter().map(|&(seconds, used)| (secs(seconds), used));
            self.state.workers[P].requests.ended = ended.collect();
        }
    }

    /// What a booking carries, in short: the sessions whose leases it releases, each with
    /// the reason, then whether its request carries `cpu.retain`.
    fn carries(carried: &Carried) -> (Vec<(&str, Due)>, bool) {
        let released = carried.released.iter();
        let released = released.map(|(session, why, _)| (session.as_str(), *why));
        (released.collect(), carried.asked.is_some())
    }

    /// A prefill worker with a host tier of eight blocks under the rule `"worth"`, on which session
    /// 1 at `secs(0)` and session 2 at `secs(60)` have asked for leases of four blocks each, and
    /// which has shown eight ended lease requests: four that ended in a use after `secs(20)`, and
    /// after `secs(50)` and after `secs(100)` one that did and one that did not.
    fn weighed() -> Timed {
        let mut run = Timed::new(rooming("worth", 8, |_| {}));
        assert_eq!(run.turn(0, "a1", "s1", &prompt(1, 4)).asked, Some(false));
        assert_eq!(
            run.turn(60_000, "a2", "s2", &prompt(2, 4)).asked,
            Some(false)
        );
        run.has_seen(&[
            (20, true),
            (20, true),
            (20, true),
            (20, true),
            (50, true),
            (50, false),
            (100, true),
            (100, false),
        ]);
        run
    }

    #[test]
    fn the_chance_of_a_lease_is_the_share_of_longer_lease_requests_that_ended_in_a_use_in_time() {
        let mut requests = Requests::default();
        // Nothing has ended: there is no chance to speak of.
        assert_eq!(requests.chance(Duration::ZERO, secs(300)), None);
        let seen = [
            (20, true),
            (20, true),
            (50, true),
            (50, false),
            (100, true),
            (100, false),
        ];
        requests.ended = seen.iter().map(|&(s, used)| (secs(s), used)).collect();
        // A lease that is asked for now and lasts `secs(300)`: all six were open for longer than
        // no time, and four ended in a use within `secs(300)`.
        assert_eq!(requests.chance(Duration::ZERO, secs(300)), Some(4.0 / 6.0));
        // One that lasts `secs(30)`: only the two uses after `secs(20)` fall within it, one after
        // `secs(50)` does too when it lasts that long, to the second.
        assert_eq!(requests.chance(Duration::ZERO, secs(30)), Some(2.0 / 6.0));
        assert_eq!(requests.chance(Duration::ZERO, secs(50)), Some(3.0 / 6.0));
        assert_eq!(
            requests.chance(Duration::ZERO, Duration::from_millis(49_999)),
            Some(2.0 / 6.0)
        );
        // A lease whose session asked `secs(30)` ago: the four that were open for longer count,
        // those that ended after `secs(20)` say nothing of it. With `secs(100)` to go, both uses
        // fall within its time; with `secs(20)` to go, the one after `secs(50)`; with `secs(10)`,
        // none.
        assert_eq!(requests.chance(secs(30), secs(100)), Some(2.0 / 4.0));
        assert_eq!(requests.chance(secs(30), secs(20)), Some(1.0 / 4.0));
        assert_eq!(requests.chance(secs(30), secs(10)), Some(0.0));
        // Longer, not as long: a session that asked `secs(20)` ago is not told by those that came
        // back after `secs(20)`, and one that asked `secs(50)` ago only by the two after
        // `secs(100)`.
        assert_eq!(requests.chance(secs(20), secs(300)), Some(2.0 / 4.0));
        assert_eq!(requests.chance(secs(50), secs(300)), Some(1.0 / 2.0));
        // A session that asked longer ago than any lease request was open: no chance.
        assert_eq!(requests.chance(secs(100), secs(300)), None);
        assert_eq!(requests.chance(secs(101), secs(300)), None);
    }

    #[test]
    fn a_lease_that_is_worth_less_than_the_prompt_gives_way_on_the_booking() {
        // Session 3 asks at `secs(70)` with four blocks, which do not fit beside the eight of
        // sessions 1 and 2. Its worth: of the eight ended lease requests six ended in a use within
        // `secs(300)`, so four blocks are worth 3. Session 1 asked `secs(70)` ago: of the two that
        // were open for longer one ended in a use, so its four blocks are worth 2. Session 2 asked
        // `secs(10)` ago: all eight were open for longer, six ended in a use, 3. Session 1's lease
        // is worth less than the prompt: it is released, and with it gone the prompt fits.
        let mut run = weighed();
        let carried = run.books(70_000, 'p', "a3", Some(("s3", CONTINUES)), &prompt(3, 4));
        assert_eq!(carries(&carried), (vec![("s1", Due::Room)], true));
        assert_eq!(carried.released[0].2, 0);
        assert_eq!(
            carried.gone,
            vec![Gone::Worth {
                worth: Some(2.0),
                newcomer_worth: 3.0,
                age: secs(70),
            }]
        );
        assert_eq!(carried.withheld, None);
        assert_eq!(run.leases(), vec![("s2", None), ("s3", None)]);
        // The released lease's request stays open: if session 1 comes back, that says of
        // a lease what it would have said had the lease stayed.
        assert_eq!(run.open(), vec!["s1", "s2", "s3"]);
        let counted = &run.state.leased;
        assert_eq!(
            (
                counted.released,
                counted.room,
                counted.over,
                counted.withheld
            ),
            (1, 1, 1, 0)
        );

        // A prompt of eight blocks is worth 6 and needs the room of both: both are worth
        // less and go, the least worth first.
        let mut run = weighed();
        let carried = run.books(70_000, 'p', "a3", Some(("s3", CONTINUES)), &prompt(3, 8));
        assert_eq!(
            carries(&carried),
            (vec![("s1", Due::Room), ("s2", Due::Room)], true)
        );
        let worths: Vec<Gone> = vec![
            Gone::Worth {
                worth: Some(2.0),
                newcomer_worth: 6.0,
                age: secs(70),
            },
            Gone::Worth {
                worth: Some(3.0),
                newcomer_worth: 6.0,
                age: secs(10),
            },
        ];
        assert_eq!(carried.gone, worths);
        assert_eq!(run.leases(), vec![("s3", None)]);
    }

    #[test]
    fn a_prompt_that_is_worth_no_more_than_the_least_lease_goes_without_and_nothing_is_released() {
        // Two blocks more than the tier holds. They are worth 1.5, less than either lease.
        let mut run = weighed();
        let carried = run.books(70_000, 'p', "a3", Some(("s3", CONTINUES)), &prompt(3, 2));
        assert_eq!(carries(&carried), (Vec::new(), false));
        let withheld = carried.withheld.unwrap();
        assert_eq!((withheld.book_blocks, withheld.room_blocks), (10, 8));
        assert_eq!(
            (withheld.observations, withheld.worth, withheld.least_worth),
            (8, Some(1.5), Some(2.0))
        );
        assert!(carried.gone.is_empty());
        assert_eq!(run.leases(), vec![("s1", None), ("s2", None)]);
        assert_eq!((run.state.leased.over, run.state.leased.withheld), (1, 1));

        // Worth as much is not worth less. Every lease request ended in a use after `secs(20)`.
        // At `secs(70)` session 2 asked `secs(10)` ago, so its lease is worth its four blocks.
        // Session 1 asked longer ago than any lease request was open: it has no worth and
        // goes before all others. A prompt of four blocks fits when it has gone.
        let mut run = weighed();
        run.has_seen(&[(20, true); 8]);
        let carried = run.books(70_000, 'p', "a3", Some(("s3", CONTINUES)), &prompt(3, 4));
        assert_eq!(carries(&carried), (vec![("s1", Due::Room)], true));
        assert_eq!(
            carried.gone,
            vec![Gone::Worth {
                worth: None,
                newcomer_worth: 4.0,
                age: secs(70),
            }]
        );
        // The next prompt of four blocks is worth what session 2's lease is worth, and
        // session 3's is asked for by a request in its hop: nothing gives way to it.
        let carried = run.books(72_000, 'p', "a4", Some(("s4", CONTINUES)), &prompt(4, 4));
        assert_eq!(carries(&carried), (Vec::new(), false));
        let withheld = carried.withheld.unwrap();
        assert_eq!(
            (withheld.observations, withheld.worth, withheld.least_worth),
            (8, Some(4.0), Some(4.0))
        );
        assert_eq!(run.leases(), vec![("s2", None), ("s3", None)]);
        assert_eq!((run.state.leased.over, run.state.leased.withheld), (2, 1));
    }

    #[test]
    fn of_two_leases_with_the_same_worth_the_one_whose_session_asked_longer_ago_goes() {
        // A tier of nine blocks. Sessions 1 and 2 asked at `secs(0)` and at `secs(5)`, and every
        // ended lease request was open for `secs(20)` or more: at `secs(15)` both leases have the
        // same chance, seven in eight.
        let mut run = Timed::new(rooming("worth", 9, |_| {}));
        run.turn(5_000, "a2", "s2", &prompt(2, 4));
        run.turn(0, "a1", "s1", &prompt(1, 4));
        run.has_seen(&[
            (20, true),
            (20, true),
            (20, true),
            (20, false),
            (50, true),
            (50, true),
            (50, true),
            (50, true),
        ]);
        // A prompt of five blocks is worth 4.375 and each lease 3.5. One has to go: the
        // one that asked first, though it is the second in the plugin's books.
        let carried = run.books(15_000, 'p', "a3", Some(("s3", CONTINUES)), &prompt(3, 5));
        assert_eq!(carries(&carried), (vec![("s1", Due::Room)], true));
        assert_eq!(
            carried.gone,
            vec![Gone::Worth {
                worth: Some(3.5),
                newcomer_worth: 4.375,
                age: secs(15),
            }]
        );
    }

    #[test]
    fn until_eight_lease_requests_have_ended_a_prompt_that_does_not_fit_goes_without() {
        let mut run = Timed::new(rooming("worth", 8, |_| {}));
        run.turn(0, "a1", "s1", &prompt(1, 4));
        run.turn(1_000, "a2", "s2", &prompt(2, 4));
        // Seven have ended, all unused and long ago: either lease would be worth nothing.
        run.has_seen(&[(1, false); 7]);
        let carried = run.books(10_000, 'p', "a3", Some(("s3", CONTINUES)), &prompt(3, 4));
        assert_eq!(carries(&carried), (Vec::new(), false));
        let withheld = carried.withheld.unwrap();
        assert_eq!(
            (withheld.observations, withheld.worth, withheld.least_worth),
            (7, None, None)
        );
        assert_eq!((run.state.leased.over, run.state.leased.withheld), (1, 1));
        // With the eighth, the leases are weighed: both sessions asked longer ago than any
        // lease request was open, so the older goes first.
        run.has_seen(&[(1, false); 8]);
        let carried = run.books(11_000, 'p', "b3", Some(("s3", CONTINUES)), &prompt(3, 4));
        assert_eq!(carries(&carried), (vec![("s1", Due::Room)], true));
        assert_eq!(MIN_LEASE_REQUESTS, 8);
    }

    #[test]
    fn a_session_whose_request_went_without_gives_up_its_lease_after_that_requests_hop() {
        // Through the bookings as the router makes them. A tier of eight blocks; sessions
        // 1 and 2 hold four each.
        let shared = unseen(rooming("worth", 8, |_| {}));
        hop(&shared, "a1", ("s1", CONTINUES), prompt(1, 4));
        hop(&shared, "a2", ("s2", CONTINUES), prompt(2, 4));
        // Session 1's next turn has five blocks: nine with session 2's. No lease request
        // but its own has ended, so nothing is weighed: the request carries no
        // `cpu.retain`.
        let said = Some(("s1", CONTINUES));
        let on_prefill = shared.booked(Some("tcp://p:1"), 1, "b1", prompt(1, 5), said);
        assert!(on_prefill.is_empty());
        // Its lease holds the earlier prompt and stays until the request has ended: the
        // request may still read it. It yields from now on, and no release is due yet.
        assert_eq!(
            leases(&shared),
            vec![
                ("s1".to_string(), P, 4, false, None),
                ("s2".to_string(), P, 4, false, None)
            ]
        );
        assert_eq!(
            shared.state.lock().leases[0].yielding.as_deref(),
            Some("b1")
        );
        assert!(carrier(&shared, "o1").is_empty());
        // At the request's decode booking the release is due, for room. The request's own
        // `false` does not take it back, and no lease is remembered for its prompt.
        let on_decode = shared.booked(Some("tcp://d0:1"), 2, "b1", prompt(1, 5), said);
        assert!(on_decode.is_empty());
        assert_eq!(
            leases(&shared),
            vec![
                ("s1".to_string(), P, 4, false, Some(Due::Room)),
                ("s2".to_string(), P, 4, false, None)
            ]
        );
        assert_eq!(shared.state.lock().leases[0].yielding, None);
        // The next request of another session on the prefill worker carries it.
        assert_eq!(carrier(&shared, "o2"), vec![release("s1")]);
        assert_eq!(leases(&shared), vec![("s2".to_string(), P, 4, false, None)]);
        assert!(carrier(&shared, "o3").is_empty());
        let state = shared.state.lock();
        let line = state.lease_line(&shared.config).unwrap();
        assert_eq!(
            line,
            "live 1 asking 0 due 0 | asked 2 renewed 0 released 1 kept 0 lapsed 0 forgotten 0 \
             | room worth released 1 (ended 0 served 0 room 1) withheld 1 over 1 \
             | prefill observations 1/64 room_blocks 8(configured)"
        );
    }

    #[test]
    fn a_session_that_books_again_on_the_prefill_worker_takes_back_the_release_for_room() {
        let shared = unseen(rooming("worth", 8, |_| {}));
        hop(&shared, "a1", ("s1", CONTINUES), prompt(1, 4));
        hop(&shared, "a2", ("s2", CONTINUES), prompt(2, 4));
        let due = |shared: &Shared| leases(shared)[0].4;
        let withheld = hop(&shared, "b1", ("s1", CONTINUES), prompt(1, 5));
        assert_eq!(withheld, (Vec::new(), Vec::new()));
        assert_eq!(due(&shared), Some(Due::Room));
        // The session's next request on the prefill worker is the first to be booked
        // there since. It takes the release back, as it takes back any, and its prompt of
        // four blocks fits: it asks for the lease anew.
        let again = hop(&shared, "c1", ("s1", CONTINUES), prompt(1, 4));
        assert_eq!(again, (vec![retain("s1")], Vec::new()));
        assert_eq!(due(&shared), None);
        assert!(carrier(&shared, "o1").is_empty());
        // Once more without. A later turn of the session on its decode worker that says
        // `false` takes the release back as well: the session goes on.
        hop(&shared, "d1", ("s1", CONTINUES), prompt(1, 5));
        assert_eq!(due(&shared), Some(Due::Room));
        assert!(local(&shared, "e1", ("s1", CONTINUES), prompt(1, 6)).is_empty());
        assert_eq!(due(&shared), None);
        assert_eq!(shared.state.lock().leased.kept, 2);
        // A release that was due already keeps its reason: the session had said that it
        // was over, and a request of it that went without ends its hop.
        let said = Some(("s1", CONTINUES));
        shared.booked(Some("tcp://p:1"), 1, "f1", prompt(1, 5), said);
        local(&shared, "g1", ("s1", FINAL), prompt(1, 6));
        assert_eq!(due(&shared), Some(Due::Ended));
        shared.booked(Some("tcp://d0:1"), 2, "f1", prompt(1, 5), said);
        assert_eq!(due(&shared), Some(Due::Ended));
        assert_eq!(carrier(&shared, "o2"), vec![release("s1")]);
    }

    #[test]
    fn a_withheld_request_whose_session_has_another_asking_makes_no_release_due() {
        let mut run = Timed::new(rooming("worth", 8, |_| {}));
        run.turn(0, "a1", "s1", &prompt(1, 4));
        run.turn(1_000, "a2", "s2", &prompt(2, 4));
        let said = Some(("s1", CONTINUES));
        // Two requests of session 1 are in their hops at once. The first has five blocks
        // and goes without. The second has four, fits and asks: the lease waits for the
        // end of that request, when the host tier grants what it asked for.
        let first = run.books(10_000, 'p', "b1", said, &prompt(1, 5));
        assert_eq!((first.asked, first.withheld.is_some()), (None, true));
        let second = run.books(11_000, 'p', "c1", said, &prompt(1, 4));
        assert_eq!(second.asked, Some(true));
        assert_eq!(run.state.leases[0].asking.as_deref(), Some("c1"));
        // The first ends its hop. A release now would reach the tier before the second
        // request has ended and cancel what that one asked for: nothing becomes due.
        run.books(12_000, 'h', "b1", said, &prompt(1, 5));
        assert_eq!(run.leases(), vec![("s1", None), ("s2", None)]);
        let on_prefill = run.books(13_000, 'p', "o1", None, &[9001]);
        assert_eq!(on_prefill, Carried::default());
        // The second ends its hop, and the lease is the session's as before.
        run.books(14_000, 'h', "c1", said, &prompt(1, 4));
        assert_eq!(run.leases(), vec![("s1", None), ("s2", None)]);
        assert_eq!(run.state.leases[0].asking, None);
        assert_eq!(
            run.books(15_000, 'p', "o2", None, &[9001]),
            Carried::default()
        );
    }

    #[test]
    fn a_lease_that_a_request_in_its_hop_asked_for_does_not_give_way() {
        // Every lease request that has ended was open for `secs(5)`. At `secs(70)` sessions 1 and 2
        // asked longer ago than that: each would go before all others, the older first.
        let short = [(5, true); 8];
        let newcomer = Some(("s3", CONTINUES));
        let mut run = weighed();
        run.has_seen(&short);
        let carried = run.books(70_000, 'p', "a3", newcomer, &prompt(3, 4));
        assert_eq!(carries(&carried), (vec![("s1", Due::Room)], true));
        // A request of session 1 is in its hop and has asked for the lease: the tier
        // grants at that request's end, and a release before it would cancel the grant.
        // Session 2's lease goes in its place.
        let mut run = weighed();
        let renews = run.books(69_000, 'p', "b1", Some(("s1", CONTINUES)), &prompt(1, 4));
        assert_eq!(renews.asked, Some(true));
        run.has_seen(&short);
        let carried = run.books(70_000, 'p', "a3", newcomer, &prompt(3, 4));
        assert_eq!(carries(&carried), (vec![("s2", Due::Room)], true));
        // So when the plugin no longer remembers that request's hop, as when more than
        // `MAX_OPEN_REQUESTS` are open: the lease waits for the request's end all the same.
        // A prompt of eight blocks needs both leases gone and is worth more than either.
        // Session 1's cannot go, so the prompt cannot fit, and nothing is released.
        let mut run = weighed();
        run.books(69_000, 'p', "b1", Some(("s1", CONTINUES)), &prompt(1, 4));
        assert!(run.state.hops.remove("b1").is_some());
        run.has_seen(&short);
        let carried = run.books(70_000, 'p', "a3", newcomer, &prompt(3, 8));
        assert_eq!(carries(&carried), (Vec::new(), false));
        let withheld = carried.withheld.unwrap();
        assert_eq!((withheld.worth, withheld.least_worth), (Some(8.0), None));
        // With both asked for by requests in their hops, no lease can give way.
        let mut run = weighed();
        run.books(68_000, 'p', "b1", Some(("s1", CONTINUES)), &prompt(1, 4));
        run.books(69_000, 'p', "b2", Some(("s2", CONTINUES)), &prompt(2, 4));
        run.has_seen(&short);
        let carried = run.books(70_000, 'p', "a3", newcomer, &prompt(3, 4));
        assert_eq!(carries(&carried), (Vec::new(), false));
        let withheld = carried.withheld.unwrap();
        assert_eq!((withheld.worth, withheld.least_worth), (Some(4.0), None));
        // Once the first of those hops is over, its lease can.
        run.books(71_000, 'h', "b1", Some(("s1", CONTINUES)), &prompt(1, 4));
        let carried = run.books(80_000, 'p', "b3", newcomer, &prompt(3, 4));
        assert_eq!(carries(&carried), (vec![("s1", Due::Room)], true));
    }

    #[test]
    fn a_lease_whose_session_has_a_request_that_says_nothing_in_its_hop_does_not_give_way() {
        let mut run = weighed();
        // A request of session 1 that says nothing is booked on the prefill worker. It
        // asks for nothing, so the lease is not waiting for it, but it is about to read
        // its prompt there, and the tier applies a release when its carrier enters the
        // engine.
        let silent = Some(("s1", None));
        let one_off = [1000, 1001, 7002];
        assert_eq!(
            run.books(69_000, 'p', "n1", silent, &one_off),
            Carried::default()
        );
        assert_eq!(run.state.leases[0].asking, None);
        assert_eq!(run.state.hops["n1"].session.as_deref(), Some("s1"));
        run.has_seen(&[(5, true); 8]);
        // A prompt of eight blocks needs both leases gone and is worth more than either.
        // Session 1's cannot go, so the prompt cannot fit, and nothing is released.
        let newcomer = Some(("s3", CONTINUES));
        let carried = run.books(70_000, 'p', "a3", newcomer, &prompt(3, 8));
        assert_eq!(carries(&carried), (Vec::new(), false));
        // A prompt of four needs one gone: session 2's goes.
        let carried = run.books(71_000, 'p', "b3", newcomer, &prompt(3, 4));
        assert_eq!(carries(&carried), (vec![("s2", Due::Room)], true));
        // A request without a session in its hop guards no lease.
        assert_eq!(
            run.books(72_000, 'p', "x", None, &[9001]),
            Carried::default()
        );
        assert_eq!(run.state.hops["x"].session, None);
        // When session 1's request has ended its hop, the lease can give way.
        assert_eq!(
            run.books(73_000, 'h', "n1", silent, &one_off),
            Carried::default()
        );
        let carried = run.books(80_000, 'p', "a4", Some(("s4", CONTINUES)), &prompt(4, 4));
        assert_eq!(carries(&carried), (vec![("s1", Due::Room)], true));
    }

    #[test]
    fn a_lease_whose_prompt_a_request_that_has_arrived_starts_with_does_not_give_way() {
        let mut run = weighed();
        run.has_seen(&[(5, true); 8]);
        // The router asks for the cache credit of three requests it is about to place:
        // one that starts with session 1's leased prompt, one that shares its first two
        // blocks, and one that is shorter than it. The query names no session.
        run.arrives(65_000, "b1", &prompt(1, 6));
        run.arrives(65_000, "x1", &[1000, 1001, 7002, 7003, 7004]);
        run.arrives(65_000, "y1", &prompt(1, 3));
        let expected = |run: &Timed| -> Vec<Vec<String>> {
            let leases = run.state.leases.iter();
            leases.map(|lease| lease.expected.clone()).collect()
        };
        assert_eq!(expected(&run), vec![vec!["b1".to_string()], Vec::new()]);
        assert_eq!(run.state.arrived.len(), 3);
        // Asked again for the same request, as a router that previews several decode
        // workers does, it is one request.
        run.arrives(66_000, "b1", &prompt(1, 6));
        assert_eq!(expected(&run), vec![vec!["b1".to_string()], Vec::new()]);
        assert_eq!(run.state.arrived.len(), 3);
        // The turn that session 1's lease is held for may be that request: the lease does
        // not give way, and session 2's goes in its place.
        let newcomer = Some(("s3", CONTINUES));
        let carried = run.books(70_000, 'p', "a3", newcomer, &prompt(3, 4));
        assert_eq!(carries(&carried), (vec![("s2", Due::Room)], true));
        // The request is booked, here on its decode worker: it has arrived, and the lease
        // expects it no longer. The others wait on.
        run.books(71_000, 'd', "b1", Some(("s1", CONTINUES)), &prompt(1, 6));
        assert_eq!(expected(&run), vec![Vec::<String>::new(), Vec::new()]);
        assert_eq!(run.state.arrived.len(), 2);
        let carried = run.books(72_000, 'p', "a4", Some(("s4", CONTINUES)), &prompt(4, 4));
        assert_eq!(carries(&carried), (vec![("s1", Due::Room)], true));

        // A request that is never booked is expected for `waiting_ttl_ms` and no longer.
        // (The lease lasts an hour here, so that it outlives the wait.)
        let hour = |config: &mut Config| config.host_lease_ttl_ms = Some(MAX_LEASE_TTL_MS);
        let mut run = Timed::new(rooming("worth", 8, hour));
        run.turn(0, "a1", "s1", &prompt(1, 4));
        run.arrives(65_000, "b1", &prompt(1, 6));
        let waited = 65_000 + run.config.waiting_ttl_ms;
        run.books(waited - 1, 'd', "o1", None, &[9001]);
        assert_eq!(expected(&run), vec![vec!["b1".to_string()]]);
        run.books(waited, 'd', "o2", None, &[9001]);
        assert_eq!(expected(&run), vec![Vec::<String>::new()]);
        assert!(run.state.arrived.is_empty());

        // A router that never asks leaves every lease without an expected request, and
        // the rule decides without them.
        let mut run = weighed();
        run.has_seen(&[(5, true); 8]);
        let carried = run.books(70_000, 'p', "a3", newcomer, &prompt(3, 4));
        assert_eq!(carries(&carried), (vec![("s1", Due::Room)], true));
        assert!(run.state.arrived.is_empty());
        // Without the rule, and with the other rule, a query notes nothing.
        for config in [leasing(1, |_| {}), rooming("book", 8, |_| {})] {
            let mut run = Timed::new(config);
            run.turn(0, "a1", "s1", &prompt(1, 4));
            run.arrives(5_000, "b1", &prompt(1, 6));
            assert!(run.state.arrived.is_empty());
            assert!(run.state.leases[0].expected.is_empty());
        }
    }

    #[test]
    fn a_booking_that_has_no_place_for_the_releases_a_prompt_needs_releases_none_for_it() {
        // Ten sessions hold one block each in a tier of twelve, and every lease request
        // that has ended was shorter than any of them has been away.
        let filled = || {
            let mut run = Timed::new(rooming("worth", 12, |_| {}));
            for session in 0..10 {
                let (name, turn) = (format!("s{session}"), [100 + session]);
                run.turn(session * 1_000, &name, &name, &turn);
            }
            run.has_seen(&[(1, true); 8]);
            run
        };
        let newcomer = Some(("n", CONTINUES));
        // A prompt of ten blocks needs eight of them gone, and a booking carries eight
        // releases: they go, the oldest first.
        let mut run = filled();
        let carried = run.books(60_000, 'p', "a", newcomer, &prompt(7, 10));
        let (released, asked) = carries(&carried);
        assert!(asked && released.iter().all(|gone| gone.1 == Due::Room));
        let gone: Vec<&str> = released.iter().map(|gone| gone.0).collect();
        assert_eq!(gone, ["s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7"]);
        assert_eq!(MAX_RELEASES_PER_BOOKING, 8);
        // A prompt of eleven needs nine: more than the booking has places for. It goes
        // without, and not one lease is released for it.
        let mut run = filled();
        let carried = run.books(60_000, 'p', "a", newcomer, &prompt(7, 11));
        assert_eq!(carries(&carried), (Vec::new(), false));
        assert_eq!(carried.withheld.unwrap().book_blocks, 21);
        assert_eq!(run.state.leases.len(), 10);
        // Three of the ten have ended, and their releases ride first. Their leases are
        // not counted. A prompt of ten then needs five more gone and has places for five.
        let ending = |run: &mut Timed, sessions: std::ops::Range<u64>| {
            for session in sessions {
                let name = format!("s{session}");
                run.books(50_000, 'd', "z", Some((&name, FINAL)), &[100 + session, 7]);
            }
        };
        let mut run = filled();
        ending(&mut run, 7..10);
        let carried = run.books(60_000, 'p', "a", newcomer, &prompt(7, 10));
        let (released, asked) = carries(&carried);
        let reasons: Vec<Due> = released.iter().map(|gone| gone.1).collect();
        assert!(asked);
        assert_eq!(reasons[..3], [Due::Ended; 3]);
        assert_eq!(reasons[3..], [Due::Room; 5]);
        assert_eq!(carried.gone.len(), 5);
        // With six ended, six releases ride and two places are left. A prompt of eleven
        // would need three of the four other leases gone: it goes without, the six
        // releases that were due ride all the same, and no lease is released for it.
        let mut run = filled();
        ending(&mut run, 4..10);
        let carried = run.books(60_000, 'p', "a", newcomer, &prompt(7, 11));
        let (released, asked) = carries(&carried);
        assert!(!asked && released.len() == 6);
        assert!(released.iter().all(|gone| gone.1 == Due::Ended));
        assert!(carried.gone.is_empty() && carried.withheld.is_some());
        assert_eq!(run.state.leases.len(), 4);
        // One action of the hint is kept for the request's `cpu.retain`, as before.
        let mut run = filled();
        let now = run.at(60_000);
        let said = words("n", CONTINUES, None);
        let on = (Booked::Prefill, Some(P));
        let (config, state) = (&run.config, &mut run.state);
        let carried = state.lease_booked_with(config, on, said, "a", &prompt(7, 4), 3, now, false);
        assert_eq!((carried.released.len(), carried.asked), (2, Some(false)));
        let carried = state.lease_booked_with(config, on, said, "b", &prompt(8, 10), 3, now, false);
        assert_eq!((carried.released.len(), carried.asked), (0, None));
    }

    #[test]
    fn a_lease_whose_release_is_due_and_one_that_yields_are_not_counted_beside_a_prompt() {
        let mut run = Timed::new(rooming("worth", 8, |_| {}));
        run.turn(0, "a1", "s1", &prompt(1, 4));
        run.turn(1_000, "a2", "s2", &prompt(2, 4));
        // Session 1's request with five blocks goes without and is in its hop: its lease
        // yields. A request of session 3 with four blocks is counted beside session 2's
        // lease alone, and fits.
        let said = Some(("s1", CONTINUES));
        assert!(
            run.books(10_000, 'p', "b1", said, &prompt(1, 5))
                .withheld
                .is_some()
        );
        let third = run.books(11_000, 'p', "a3", Some(("s3", CONTINUES)), &prompt(3, 4));
        assert_eq!(carries(&third), (Vec::new(), true));
        // At the end of that hop session 1's release is due. This booking carries it.
        run.books(12_000, 'h', "b1", said, &prompt(1, 5));
        assert_eq!(run.leases()[0], ("s1", Some(Due::Room)));
        let carried = run.books(13_000, 'h', "a3", Some(("s3", CONTINUES)), &prompt(3, 4));
        assert_eq!(carried, Carried::default());
        // Sessions 2 and 3 fill the tier, and session 1's lease, which is due and has not
        // ridden yet because only decode bookings came, is in the books beside them. A
        // release that is due is not waited for: a booking whose hint has room for its
        // own `cpu.retain` and no release counts the prompt beside the others only.
        let now = run.at(14_000);
        let (config, state) = (&run.config, &mut run.state);
        let said = words("s2", CONTINUES, None);
        let on = (Booked::Prefill, Some(P));
        let carried = state.lease_booked_with(config, on, said, "b2", &prompt(2, 4), 1, now, false);
        assert_eq!((carried.released.len(), carried.asked), (0, Some(true)));
        assert_eq!(carried.withheld, None);
        assert_eq!(run.leases()[0], ("s1", Some(Due::Room)));
    }

    #[test]
    fn a_booking_on_a_prefill_worker_ends_lease_requests_and_an_announcing_one_opens_its_sessions()
    {
        let mut run = Timed::new(rooming("worth", 100, |_| {}));
        // A session's first lease request is open from its booking, for the lease's time.
        run.turn(0, "a1", "s1", &prompt(1, 4));
        assert_eq!((run.open(), run.ended()), (vec!["s1"], Vec::new()));
        let open = |run: &Timed, session: &str| {
            let requests = &run.state.workers[P].requests;
            let open = requests.open.iter().find(|open| open.session == session);
            open.map(|open| (open.asked, open.until))
        };
        // Its end is the lease's: `secs(300)` after the request's decode booking.
        assert_eq!(open(&run, "s1"), Some((run.at(0), run.at(301_000))));
        // The session's next request on the prefill worker ends it in a use, after the
        // time since it asked, and opens the next. Whatever that request says: one that
        // says nothing ends it too, and opens none.
        run.turn(40_000, "b1", "s1", &prompt(1, 5));
        assert_eq!(run.ended(), vec![(40_000, true)]);
        assert_eq!(open(&run, "s1"), Some((run.at(40_000), run.at(341_000))));
        run.books(70_000, 'p', "c1", Some(("s1", None)), &[1000, 7001]);
        assert_eq!(run.ended(), vec![(40_000, true), (30_000, true)]);
        assert_eq!(run.open(), Vec::<&str>::new());
        run.books(71_000, 'h', "c1", Some(("s1", None)), &[1000, 7001]);
        // A turn on its decode worker ends no lease request and opens none.
        run.turn(80_000, "a2", "s2", &prompt(2, 4));
        run.books(90_000, 'd', "b2", Some(("s2", CONTINUES)), &prompt(2, 5));
        assert_eq!((run.open(), run.ended().len()), (vec!["s2"], 2));
        // A session that says it is over: the booking that carries its release ends its
        // lease request unused, after the time it was open.
        run.books(100_000, 'd', "c2", Some(("s2", FINAL)), &prompt(2, 6));
        assert_eq!(run.ended().len(), 2);
        let carried = run.books(110_000, 'p', "o1", None, &[9001]);
        assert_eq!(carries(&carried), (vec![("s2", Due::Ended)], false));
        assert_eq!(run.ended()[2..], [(30_000, false)]);
        // So with a lease that was served.
        run.turn(120_000, "a3", "s3", &prompt(3, 4));
        run.books(130_000, 'd', "b3", Some(("s3", None)), &prompt(3, 5));
        let carried = run.books(135_000, 'p', "o2", None, &[9001]);
        assert_eq!(carries(&carried), (vec![("s3", Due::Served)], false));
        assert_eq!(run.ended()[3..], [(15_000, false)]);
        // A lease request whose time is over ends unused at the next booking on the
        // prefill worker, whenever that comes, after the time its lease lasted: here
        // `secs(301)`, the hop's second and the lease's `secs(300)`.
        run.turn(200_000, "a4", "s4", &prompt(4, 4));
        run.books(501_000 - 1, 'p', "o3", None, &[9001]);
        assert_eq!((run.open(), run.ended().len()), (vec!["s4"], 4));
        run.books(600_000, 'p', "o4", None, &[9001]);
        assert_eq!(run.open(), Vec::<&str>::new());
        assert_eq!(run.ended()[4..], [(301_000, false)]);
        // Not the booked session's own: it came back, late, and that is a use after the
        // time since it asked. Whether the lease would still have been there is for
        // `Requests::chance` to say.
        run.turn(700_000, "a5", "s5", &prompt(5, 4));
        run.turn(1_100_000, "b5", "s5", &prompt(5, 4));
        assert_eq!(run.ended()[5..], [(400_000, true)]);
        // A request without a full block asks for nothing and opens none.
        let said = Some(("s6", CONTINUES));
        assert_eq!(
            run.books(1_101_000, 'p', "a6", said, &[]),
            Carried::default()
        );
        assert_eq!(run.open(), vec!["s5"]);
    }

    #[test]
    fn a_request_that_goes_without_and_a_lease_released_for_room_keep_their_lease_request_open() {
        let mut run = weighed();
        // Session 3's request at `secs(70)` goes without `cpu.retain` (two blocks too many,
        // worth less than the leases): it has asked all the same.
        let carried = run.turn(70_000, "a3", "s3", &prompt(3, 2));
        assert!(carried.withheld.is_some());
        assert_eq!(run.open(), vec!["s1", "s2", "s3"]);
        // When it comes back at `secs(90)`, that lease request ends in a use after `secs(20)`.
        let before = run.ended().len();
        let carried = run.turn(90_000, "b3", "s3", &prompt(3, 8));
        // Eight blocks are worth more than both leases: both go. Their lease requests
        // stay open.
        assert_eq!(
            carries(&carried).0,
            vec![("s1", Due::Room), ("s2", Due::Room)]
        );
        assert_eq!(run.ended()[before..], [(20_000, true)]);
        assert_eq!(run.open(), vec!["s1", "s2", "s3"]);
        // Session 2 comes back at `secs(100)`: `secs(40)` after it asked, in a use.
        run.turn(100_000, "b2", "s2", &prompt(2, 1));
        assert_eq!(run.ended()[before + 1..], [(40_000, true)]);
        // Session 1 never does: its lease request ends unused when its time is over,
        // after the `secs(301)` that its lease would have lasted.
        run.books(301_000, 'p', "o", None, &[9001]);
        assert_eq!(run.ended()[before + 2..], [(301_000, false)]);
    }

    #[test]
    fn at_most_64_ended_lease_requests_are_kept_and_the_oldest_leaves() {
        let mut run = Timed::new(rooming("worth", 100, |_| {}));
        // One session comes back seventy times, a second longer each time.
        let mut at = 0;
        run.turn(at, "a", "s1", &prompt(1, 4));
        for gap in 1..=70 {
            at += gap * 1_000;
            run.turn(at, "a", "s1", &prompt(1, 4));
        }
        let ended = run.ended();
        assert_eq!((ended.len(), LEASE_REQUESTS), (64, 64));
        let lasted: Vec<u64> = ended.iter().map(|ended| ended.0 / 1_000).collect();
        assert_eq!(lasted, (7..=70).collect::<Vec<u64>>());
        let line = run.state.lease_line(&run.config).unwrap();
        assert!(line.ends_with(" | prefill observations 64/64 room_blocks 100(configured)"));
    }

    #[test]
    fn the_state_of_the_worth_rule_stays_bounded() {
        let config = rooming("worth", 4, |config| config.waiting_ttl_ms = u64::MAX / 2);
        let start = Instant::now();
        let mut state = State::new(config.workers.len());
        let on_prefill = (Booked::Prefill, Some(P));
        // One session more than the bound asks, each a millisecond after the one before
        // and for a lease that ends a millisecond later. The first fills the tier; the
        // others go without and have a lease request all the same.
        for session in 0..=MAX_LEASES as u64 {
            let id = format!("s{session}");
            let said = words(&id, CONTINUES, None);
            let now = start + Duration::from_millis(session);
            state.hop_booked(&id, &[], Some(P), None, now);
            let turn = [session, 1, 2, 3];
            let carried =
                state.lease_booked_with(&config, on_prefill, said, &id, &turn, 32, now, false);
            assert_eq!(carried.asked.is_some(), session == 0);
        }
        // The lease request nearest its end went, with no word on how it ended.
        let requests = &state.workers[P].requests;
        assert_eq!((requests.open.len(), requests.ended.len()), (MAX_LEASES, 0));
        assert_eq!(requests.open[0].session, "s1");
        assert_eq!(
            (state.leases.len(), state.leased.withheld),
            (1, MAX_LEASES as u64)
        );
        // The hops are bounded as before, each with its session.
        assert_eq!(state.hops.len(), MAX_LEASES + 1);
        assert!(state.hops.len() <= MAX_OPEN_REQUESTS);
        assert!(state.hops.values().all(|hop| hop.session.is_some()));
        // One request more than the bound arrives, each starting with the leased prompt.
        // The oldest is expected no longer, by the router's list or by the lease.
        let leased = [0, 1, 2, 3, 4];
        for request in 0..=MAX_OPEN_REQUESTS {
            let id = format!("r{request}");
            state.credit(&config, &query(&id, 2, &leased, 0), start + secs(10));
        }
        assert_eq!(state.arrived.len(), MAX_OPEN_REQUESTS);
        assert_eq!(state.arrived[0].0, "r1");
        let expected = &state.leases[0].expected;
        assert_eq!(
            (expected.len(), expected[0].as_str()),
            (MAX_OPEN_REQUESTS, "r1")
        );
        // A lease that is forgotten takes what it expected with it.
        state.expire(&config, start + secs(1_000));
        assert!(state.leases.is_empty());
        assert_eq!(state.arrived.len(), MAX_OPEN_REQUESTS);
    }

    #[test]
    fn with_the_lease_time_from_gaps_a_lease_is_weighed_by_the_time_its_booking_carries() {
        // The turns of session 1 are `secs(400)` apart: from the eighth gap on a lease gets
        // `secs(500)`, on its `cpu.retain`, in the plugin's books and for its lease request.
        let config = rooming("worth", 8, |config| config.host_lease_ttl_auto = true);
        let mut run = Timed::new(config);
        let mut at = 0;
        for turn in 0..9 {
            at = turn * 400_000;
            let carried = run.turn(at, "a", "s1", &prompt(1, 4));
            let asked = if turn < 8 { secs(300) } else { secs(500) };
            assert_eq!((carried.asked.is_some(), carried.ttl), (true, asked));
        }
        assert_eq!(seen(&run.state, P), vec![400; 8]);
        let requests = &run.state.workers[P].requests;
        assert_eq!(requests.open[0].until, run.at(at + 501_000));
        // Every lease request ended in a use after `secs(400)`: with a lease of `secs(300)` none of
        // those uses would have found its lease, with one of `secs(500)` all do.
        assert_eq!(run.ended(), vec![(400_000, true); 8]);
        assert_eq!(requests.chance(Duration::ZERO, secs(300)), Some(0.0));
        assert_eq!(requests.chance(Duration::ZERO, secs(500)), Some(1.0));
        // Session 2 holds the other four blocks; session 3 asks with four and does not
        // fit. Its worth is counted with the `secs(500)` that its lease would get: four. The
        // leases of sessions 1 and 2 are worth four as well, so it goes without.
        let carried = run.turn(at + 10_000, "a2", "s2", &prompt(2, 4));
        assert_eq!(carried.ttl, secs(500));
        let said = Some(("s3", CONTINUES));
        let carried = run.books(at + 20_000, 'p', "a3", said, &prompt(3, 4));
        let withheld = carried.withheld.unwrap();
        assert_eq!(
            (withheld.worth, withheld.least_worth),
            (Some(4.0), Some(4.0))
        );
        // That booking counts for the gaps and has its lease request, to the time that
        // its `cpu.retain` would have carried.
        let requests = &run.state.workers[P].requests;
        let open = requests
            .open
            .iter()
            .find(|open| open.session == "s3")
            .unwrap();
        assert_eq!(open.until, run.at(at + 520_000));
        run.books(at + 21_000, 'h', "a3", said, &prompt(3, 4));
        let carried = run.books(at + 420_000, 'p', "b3", said, &prompt(3, 4));
        assert_eq!(seen(&run.state, P), vec![400; 9]);
        // By then session 1's lease, `secs(420)` after it was asked for, is older than every
        // lease request that has ended, and gives way.
        assert_eq!(carries(&carried), (vec![("s1", Due::Room)], true));
        assert_eq!(carried.ttl, secs(500));
        let line = run.state.lease_line(&run.config).unwrap();
        assert!(
            line.ends_with(
                " | prefill ttl_s 500 gaps 9 | room worth released 1 (ended 0 served 0 room 1) \
                 withheld 1 over 2 | prefill observations 9/64 room_blocks 8(configured)"
            ),
            "{line}"
        );
    }

    #[test]
    fn with_two_prefill_workers_each_weighs_its_own_leases_by_its_own_lease_requests() {
        // The first prefill worker's host tier holds eight blocks, the second's four.
        let mut config = two_prefill(0);
        config.host_lease = true;
        config.host_lease_room = Some("worth".to_string());
        config.host_blocks = 8;
        config.workers[1].host_blocks = 4;
        config.validate().unwrap();
        let mut state = State::new(config.workers.len());
        let start = Instant::now();
        let at = |seconds: u64| start + secs(seconds);
        // A booking of request `id` on prefill worker `worker` (`p`), or the decode
        // booking that ends its hop there (`h`): what it carries for the leases.
        let book =
            |state: &mut State, kind: char, worker: usize, id: &str, said, turn: &[u64], now| {
                let withheld = state.hops.get(id).is_some_and(|hop| hop.withheld);
                let on = match kind {
                    'p' => {
                        state.hop_booked(id, &[], Some(worker), None, now);
                        (Booked::Prefill, Some(worker))
                    }
                    _ => {
                        assert!(state.hop_finished(id));
                        (Booked::Handoff, Some(worker))
                    }
                };
                let said: (&str, Option<bool>) = said;
                let said = words(said.0, said.1, None);
                state.lease_booked_with(&config, on, said, id, turn, 32, now, withheld)
            };
        let asks = ("s1", CONTINUES);
        // Session 1 holds four blocks on each worker, which fills the second. On the
        // first, session 2 holds four more.
        for (worker, id, second) in [(0, "a1", 0), (1, "b1", 2)] {
            let on_prefill = book(&mut state, 'p', worker, id, asks, &prompt(1, 4), at(second));
            assert_eq!(carries(&on_prefill), (Vec::new(), true));
            book(
                &mut state,
                'h',
                worker,
                id,
                asks,
                &prompt(1, 4),
                at(second + 1),
            );
        }
        let second = book(
            &mut state,
            'p',
            0,
            "a2",
            ("s2", CONTINUES),
            &prompt(2, 4),
            at(4),
        );
        assert_eq!(carries(&second), (Vec::new(), true));
        book(
            &mut state,
            'h',
            0,
            "a2",
            ("s2", CONTINUES),
            &prompt(2, 4),
            at(5),
        );
        // A request of session 3 on the second worker is counted against that worker's
        // four blocks and beside its one lease: it goes without. The first worker has
        // heard nothing of it.
        let asks = ("s3", CONTINUES);
        let third = book(&mut state, 'p', 1, "a3", asks, &prompt(3, 4), at(6));
        let withheld = third.withheld.unwrap();
        assert_eq!((withheld.book_blocks, withheld.room_blocks), (8, 4));
        book(&mut state, 'h', 1, "a3", asks, &prompt(3, 4), at(7));
        let open = |state: &State, worker: usize| -> Vec<String> {
            let open = state.workers[worker].requests.open.iter();
            open.map(|open| open.session.clone()).collect()
        };
        assert_eq!(open(&state, 0), ["s1", "s2"]);
        assert_eq!(open(&state, 1), ["s1", "s3"]);
        assert!(state.workers[2].requests.open.is_empty());
        // The second worker has shown eight lease requests that ended sooner than session
        // 1 has been away there, the first worker none. Session 3 asks again on each. On
        // the second, session 1's lease there gives way. On the first nothing is weighed,
        // and the request goes without.
        let short: VecDeque<(Duration, bool)> = (0..8).map(|_| (secs(1), true)).collect();
        state.workers[1].requests.ended = short.clone();
        let on_second = book(&mut state, 'p', 1, "b3", asks, &prompt(3, 4), at(60));
        assert_eq!(carries(&on_second), (vec![("s1", Due::Room)], true));
        book(&mut state, 'h', 1, "b3", asks, &prompt(3, 4), at(61));
        let on_first = book(&mut state, 'p', 0, "c3", asks, &prompt(3, 4), at(62));
        assert_eq!(carries(&on_first), (Vec::new(), false));
        assert_eq!(on_first.withheld.unwrap().observations, 0);
        book(&mut state, 'h', 0, "c3", asks, &prompt(3, 4), at(63));
        let held = |state: &State| -> Vec<(String, usize)> {
            let leases = state.leases.iter();
            leases
                .map(|lease| (lease.session.clone(), lease.worker))
                .collect()
        };
        let name = |session: &str, worker: usize| (session.to_string(), worker);
        assert_eq!(held(&state), [name("s1", 0), name("s2", 0), name("s3", 1)]);
        // Requests that say nothing are in their hops on the second worker: one of
        // session 3, whose lease is there, and one of session 1, whose lease is on the
        // first worker. Both workers have shown short lease requests only. A request of
        // session 4 on the second worker finds session 3's lease guarded by that hop and
        // goes without. On the first worker session 1's lease gives way to it: the hop
        // of session 1's request is on the other worker, whose tier is not this one.
        book(&mut state, 'p', 1, "n3", ("s3", None), &[3000, 9], at(70));
        book(&mut state, 'p', 1, "n1", ("s1", None), &[1000, 9], at(71));
        state.workers[0].requests.ended = short.clone();
        state.workers[1].requests.ended = short;
        let asks = ("s4", CONTINUES);
        let on_second = book(&mut state, 'p', 1, "a4", asks, &prompt(4, 4), at(200));
        assert_eq!(carries(&on_second), (Vec::new(), false));
        let on_first = book(&mut state, 'p', 0, "b4", asks, &prompt(4, 4), at(201));
        assert_eq!(carries(&on_first), (vec![("s1", Due::Room)], true));
        assert_eq!(held(&state), [name("s2", 0), name("s3", 1), name("s4", 0)]);
        let line = state.lease_line(&config).unwrap();
        let tiers = "| prefill observations 8/64 room_blocks 8(configured), prefill1 observations";
        assert!(line.contains(tiers), "{line}");
        assert!(line.ends_with("/64 room_blocks 4(configured)"), "{line}");
    }

    #[test]
    fn a_rule_acts_once_the_size_of_the_host_tier_is_learned() {
        for rule in RULES {
            let mut run = Timed::new(rooming(rule, 0, |_| {}));
            let now = run.at(0);
            assert_eq!(run.state.sequenced(P, 0), (None, false));
            // The tier holds eight blocks and has not dropped one: every request asks.
            run.state.store(P, &[1, 2, 3, 4, 5, 6, 7, 8], HOST, now);
            for session in 1..=3 {
                let name = format!("s{session}");
                let carried = run.turn(session * 1_000, &name, &name, &prompt(session, 4));
                assert_eq!((carried.asked, carried.withheld), (Some(false), None));
            }
            // It drops one for another: it holds eight, and twelve are asked of it.
            run.state.removed(P, &[1], HOST, now);
            run.state.store(P, &[9], HOST, now);
            let carried = run.turn(10_000, "a4", "s4", &prompt(4, 4));
            let withheld = carried.withheld.unwrap();
            assert_eq!((withheld.book_blocks, withheld.room_blocks), (16, 8));
            // The stream skips a batch: the size is unknown again, and every request asks.
            assert_eq!(run.state.sequenced(P, 5), (Some(1), false));
            let carried = run.turn(11_000, "b4", "s4", &prompt(4, 4));
            assert_eq!((carried.asked, carried.withheld), (Some(false), None));
        }
    }

    #[test]
    fn a_block_that_a_lease_which_gives_way_shares_with_another_stays_counted() {
        // Sessions 1 and 2 hold four blocks each, of which the first two are the same:
        // six blocks in a tier of seven. Every lease request that ended was open for
        // `secs(5)`, so both leases are older than anything seen and go before all others.
        let mut run = Timed::new(rooming("worth", 7, |_| {}));
        assert_eq!(
            run.turn(0, "a1", "s1", &[11, 12, 13, 14]).asked,
            Some(false)
        );
        assert_eq!(
            run.turn(10_000, "a2", "s2", &[11, 12, 23, 24]).asked,
            Some(false)
        );
        run.has_seen(&[(5, true); 8]);
        // A prompt of four blocks of its own makes ten. Session 1's lease goes and takes
        // with it only the two blocks that no other prompt has: eight are left, one too
        // many, so session 2's lease goes as well.
        let newcomer = Some(("s3", CONTINUES));
        let carried = run.books(70_000, 'p', "a3", newcomer, &[31, 32, 33, 34]);
        assert_eq!(
            carries(&carried),
            (vec![("s1", Due::Room), ("s2", Due::Room)], true)
        );
        assert_eq!(run.leases(), vec![("s3", None)]);
    }

    #[test]
    fn a_lease_is_weighed_by_the_time_that_is_left_of_it() {
        // Leases last `secs(100)` here. Session 1 asked at `secs(0)` and its request ended
        // a second later, so its lease ends at `secs(101)`. Session 2 asked at `secs(60)`.
        // Of the eight lease requests that ended, four ended in a use after `secs(20)` and
        // four after `secs(150)`.
        let short = |config: &mut Config| config.host_lease_ttl_ms = Some(100_000);
        let mut run = Timed::new(rooming("worth", 8, short));
        run.turn(0, "a1", "s1", &prompt(1, 4));
        run.turn(60_000, "a2", "s2", &prompt(2, 4));
        let seen: Vec<(u64, bool)> = [20, 150].iter().flat_map(|&s| [(s, true); 4]).collect();
        run.has_seen(&seen);
        // Session 3 asks at `secs(70)`. A lease that is asked for now covers the four uses
        // after `secs(20)` of eight: its four blocks are worth 2. So are session 2's.
        // Session 1 asked `secs(70)` ago, and only the four that came back after
        // `secs(150)` were open for longer. Its lease ends `secs(101)` after it asked,
        // before any of them came back: it is worth nothing and gives way, though a lease
        // that lasted `secs(100)` from now would cover all four.
        let newcomer = Some(("s3", CONTINUES));
        let carried = run.books(70_000, 'p', "a3", newcomer, &prompt(3, 4));
        assert_eq!(carries(&carried), (vec![("s1", Due::Room)], true));
        assert_eq!(
            carried.gone,
            vec![Gone::Worth {
                worth: Some(0.0),
                newcomer_worth: 2.0,
                age: secs(70),
            }]
        );
    }

    #[test]
    fn a_prompt_is_worth_nothing_when_no_lease_request_was_open_for_any_time() {
        // The eight lease requests that ended were open for no time at all, so none tells
        // of a lease that is asked for now: the prompt has no chance and is worth
        // nothing. The leases are older than every one of them and go first all the same.
        let mut run = weighed();
        run.has_seen(&[(0, true); 8]);
        let newcomer = Some(("s3", CONTINUES));
        let carried = run.books(70_000, 'p', "a3", newcomer, &prompt(3, 4));
        assert_eq!(carries(&carried), (vec![("s1", Due::Room)], true));
        assert_eq!(
            carried.gone,
            vec![Gone::Worth {
                worth: None,
                newcomer_worth: 0.0,
                age: secs(70),
            }]
        );
    }

    #[test]
    fn a_lease_that_yields_counts_again_once_its_session_is_booked_on_the_worker_again() {
        // A tier of eight blocks, of which sessions 1 and 2 hold four each. A request of
        // session 1 with six blocks does not fit beside session 2's lease and goes
        // without: session 1's lease yields from here to that request's decode booking.
        let filled = || {
            let mut run = Timed::new(rooming("worth", 8, |_| {}));
            run.turn(0, "a1", "s1", &prompt(1, 4));
            run.turn(10_000, "a2", "s2", &prompt(2, 4));
            let said = Some(("s1", CONTINUES));
            let carried = run.books(20_000, 'p', "b1", said, &prompt(1, 6));
            assert_eq!((carried.asked, carried.withheld.is_some()), (None, true));
            assert_eq!(run.state.leases[0].yielding.as_deref(), Some("b1"));
            run
        };
        let newcomer = Some(("s3", CONTINUES));
        // While it yields it is not counted: four blocks fit beside session 2's four.
        let mut run = filled();
        let carried = run.books(21_000, 'p', "a3", newcomer, &prompt(3, 4));
        assert_eq!((carried.asked, carried.withheld), (Some(false), None));
        // Another request of session 1, one that says nothing, is booked on the prefill
        // worker meanwhile and is about to read its prompt there. The lease yields no
        // more and is counted again: twelve blocks, and the newcomer goes without.
        let mut run = filled();
        let silent = Some(("s1", None));
        assert_eq!(
            run.books(20_500, 'p', "c1", silent, &prompt(1, 4)),
            Carried::default()
        );
        assert_eq!(run.state.leases[0].yielding, None);
        let carried = run.books(21_000, 'p', "a3", newcomer, &prompt(3, 4));
        let counted = carried.withheld.map(|withheld| withheld.book_blocks);
        assert_eq!((carried.asked, counted), (None, Some(12)));
    }

    #[test]
    fn a_request_that_is_booked_on_the_prefill_worker_is_expected_no_longer() {
        let mut run = weighed();
        run.has_seen(&[(5, true); 8]);
        // A request of no session that starts with session 1's leased prompt arrives at
        // the router: the lease expects it.
        run.arrives(65_000, "b1", &prompt(1, 6));
        assert_eq!(run.state.leases[0].expected, vec!["b1".to_string()]);
        // It is booked on the prefill worker: it has arrived there, and no lease waits
        // for it any longer.
        let carried = run.books(66_000, 'p', "b1", None, &prompt(1, 6));
        assert_eq!(carried, Carried::default());
        assert!(run.state.leases[0].expected.is_empty());
        assert!(run.state.arrived.is_empty());
        // So session 1's lease, the older of the two, is the one that gives way.
        let newcomer = Some(("s3", CONTINUES));
        let carried = run.books(70_000, 'p', "a3", newcomer, &prompt(3, 4));
        assert_eq!(carries(&carried), (vec![("s1", Due::Room)], true));
    }

    #[test]
    fn a_request_that_the_router_asks_for_again_is_expected_from_the_last_query_on() {
        // (The lease lasts an hour here, so that it outlives the wait.)
        let hour = |config: &mut Config| config.host_lease_ttl_ms = Some(MAX_LEASE_TTL_MS);
        let mut run = Timed::new(rooming("worth", 8, hour));
        run.turn(0, "a1", "s1", &prompt(1, 4));
        let expected = |run: &Timed| run.state.leases[0].expected.clone();
        // A query that names no request notes nothing: no booking could end its wait.
        run.arrives(60_000, "", &prompt(1, 6));
        assert!(run.state.arrived.is_empty());
        assert!(expected(&run).is_empty());
        // The router asks for a request at `secs(65)` and again at `secs(100)`. The
        // request is expected for `waiting_ttl_ms` from the second query: that long after
        // the first it is still waited for.
        run.arrives(65_000, "b1", &prompt(1, 6));
        run.arrives(100_000, "b1", &prompt(1, 6));
        let waited = run.config.waiting_ttl_ms;
        run.books(65_000 + waited, 'd', "o1", None, &[9001]);
        assert_eq!(expected(&run), vec!["b1".to_string()]);
        run.books(100_000 + waited - 1, 'd', "o2", None, &[9001]);
        assert_eq!(expected(&run), vec!["b1".to_string()]);
        run.books(100_000 + waited, 'd', "o3", None, &[9001]);
        assert!(expected(&run).is_empty());
        assert!(run.state.arrived.is_empty());
    }

    #[test]
    fn a_request_that_went_without_makes_only_the_lease_on_its_own_prefill_worker_due() {
        // Two prefill workers whose host tiers hold eight blocks each.
        let mut config = two_prefill(0);
        config.host_lease = true;
        config.host_lease_room = Some("worth".to_string());
        config.host_blocks = 8;
        config.validate().unwrap();
        let mut state = State::new(config.workers.len());
        let start = Instant::now();
        let at = |seconds: u64| start + secs(seconds);
        // A turn of `session` that says `false` on prefill worker `worker`: its prefill
        // booking at `second` and the decode booking that ends its hop a second later.
        // What its prefill booking carries.
        let turn = |state: &mut State, worker: usize, id: &str, session: &str, len, second| {
            let said = words(session, CONTINUES, None);
            let turn = prompt(session[1..].parse().unwrap(), len);
            state.hop_booked(id, &[], Some(worker), None, at(second));
            let on = (Booked::Prefill, Some(worker));
            let carried =
                state.lease_booked_with(&config, on, said, id, &turn, 32, at(second), false);
            let withheld = state.hops.get(id).is_some_and(|hop| hop.withheld);
            assert!(state.hop_finished(id));
            let on = (Booked::Handoff, Some(worker));
            let ended = at(second + 1);
            let handoff =
                state.lease_booked_with(&config, on, said, id, &turn, 32, ended, withheld);
            assert_eq!(handoff, Carried::default());
            carried
        };
        // Session 1 holds four blocks on each worker, session 2 four more on the first.
        assert_eq!(turn(&mut state, 0, "a1", "s1", 4, 0).asked, Some(false));
        assert_eq!(turn(&mut state, 1, "b1", "s1", 4, 2).asked, Some(false));
        assert_eq!(turn(&mut state, 0, "a2", "s2", 4, 4).asked, Some(false));
        // A request of session 1 with six blocks on the first worker does not fit beside
        // session 2's lease there and goes without. When its hop ends, the session's
        // lease on that worker is due to go. Its lease on the second worker holds what
        // that worker was asked for, and the request had nothing to do with it.
        let withheld = turn(&mut state, 0, "c1", "s1", 6, 6);
        assert_eq!((withheld.asked, withheld.withheld.is_some()), (None, true));
        let leases = state.leases.iter();
        let due: Vec<(&str, usize, Option<Due>)> = leases
            .map(|lease| {
                let why = lease.due.map(|(_, why)| why);
                (lease.session.as_str(), lease.worker, why)
            })
            .collect();
        assert_eq!(
            due,
            vec![("s1", 0, Some(Due::Room)), ("s1", 1, None), ("s2", 0, None)]
        );
    }

    /// The plugin's log events of one thread, as they are made: each is kept as its level,
    /// its message and its fields.
    struct Logged(Arc<Mutex<Vec<String>>>);

    struct LoggedFields(String);

    impl tracing::field::Visit for LoggedFields {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            use std::fmt::Write;
            write!(self.0, " {}={value:?}", field.name()).unwrap();
        }
    }

    impl tracing::Subscriber for Logged {
        fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
            true
        }
        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }
        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
        fn event(&self, event: &tracing::Event<'_>) {
            let mut fields = LoggedFields(String::new());
            event.record(&mut fields);
            let line = format!("{}{}", event.metadata().level(), fields.0);
            self.0.lock().push(line);
        }
        fn enter(&self, _: &tracing::span::Id) {}
        fn exit(&self, _: &tracing::span::Id) {}
    }

    /// The lines of the kind `name` among what the plugin logs while `bookings` runs.
    fn logged(name: &str, bookings: impl FnOnce()) -> Vec<String> {
        let lines = Arc::new(Mutex::new(Vec::new()));
        tracing::subscriber::with_default(Logged(lines.clone()), bookings);
        let message = format!("INFO message=kvcr-peer-fetch {name} ");
        let lines = lines.lock();
        let of_kind = lines.iter().filter(|line| line.starts_with(&message));
        of_kind.cloned().collect()
    }

    #[test]
    fn the_worth_rule_says_in_the_log_what_went_without_and_what_gave_way() {
        // A host tier of eight blocks. Sessions 1 and 2 take four each; session 3 does not
        // fit, and nothing can be weighed yet. Then the worker has shown eight short lease
        // requests, session 1 asked long ago, and session 4 asks: session 1's lease gives
        // way on that booking, before the request's own `cpu.retain`.
        let bookings = |shared: &Shared| {
            hop(shared, "a1", ("s1", CONTINUES), prompt(1, 4));
            hop(shared, "a2", ("s2", CONTINUES), prompt(2, 4));
            hop(shared, "a3", ("s3", CONTINUES), prompt(3, 4));
            let mut state = shared.state.lock();
            let requests = &mut state.workers[P].requests;
            requests.ended = (0..8).map(|_| (secs(1), true)).collect();
            requests.open[0].asked -= secs(100);
            drop(state);
            let said = Some(("s4", CONTINUES));
            let actions = shared.booked(Some("tcp://p:1"), 1, "a4", prompt(4, 4), said);
            assert_eq!(leased(&actions), vec![release("s1"), retain("s4")]);
        };
        let run = |kind: &str| {
            let shared = unseen(rooming("worth", 8, |_| {}));
            logged(kind, || bookings(&shared))
        };
        // One `lease` line for each request that asked, and none for session 3's, which has
        // its `lease-withheld` line: with no worth, since too few lease requests had ended.
        assert_eq!(run("lease").len(), 3);
        assert_eq!(
            run("lease-withheld"),
            [
                "INFO message=kvcr-peer-fetch lease-withheld session=\"s3\" request_id=\"a3\" \
              booked=prefill prompt_blocks=4 book_blocks=12 room_blocks=8 worth=- \
              least_worth=- observations=0"
            ]
        );
        // The release of session 1's lease: its reason, no time for which it was due, and
        // what the rule weighed. The lease is older than every lease request that ended,
        // so it has no worth.
        let released = run("lease-release");
        assert_eq!(released.len(), 1);
        let head = "INFO message=kvcr-peer-fetch lease-release session=s1 request_id=\"a4\" \
                    booked=prefill lease_id=kvcr-peer-fetch:s1 reason=\"room\" due_ms=0 worth=- \
                    newcomer_worth=4.0 age_s=100.";
        assert!(released[0].starts_with(head), "{}", released[0]);
    }

    // The room rules against their reference: a port of the plugin's lease book and of the
    // two rules, kept outside this repository, which decided on the sequences of bookings
    // below and on longer ones that are read from files.

    /// One event of a recorded sequence, with what the reference decided at it.
    struct Event {
        at: u64,
        kind: char,
        id: String,
        session: String,
        word: char,
        turn: Vec<u64>,
        decision: String,
    }

    /// The events of a recorded sequence that is written one event a line: its time in
    /// milliseconds; `a` for a request that arrives at the router, `p` for a prefill booking,
    /// `h` for the decode booking that ends its hop, `d` for a decode booking with no hop;
    /// the request; its session, `-` for none; `f` for `false`, `t` for `true`, `-` for
    /// nothing said; the blocks of its prompt with commas between them, `-` for none. Then,
    /// after ` = `, what the reference decided at a prefill booking: the releases that the
    /// booking carries, in their order, each with its reason, then `retain` or `withheld`
    /// for a request that announced a next turn with a prompt.
    fn recorded(text: &str) -> Vec<Event> {
        let lines = text.lines().map(str::trim);
        lines
            .filter(|line| !line.is_empty())
            .map(|line| {
                let (event, decision) = line.split_once(" = ").unwrap_or((line, ""));
                let fields: Vec<&str> = event.split(' ').collect();
                let [at, kind, id, session, word, turn] = fields[..] else {
                    panic!("an event has six fields: {line}");
                };
                let blocks = turn.split(',').filter(|block| *block != "-");
                Event {
                    at: at.parse().unwrap(),
                    kind: kind.chars().next().unwrap(),
                    id: id.to_string(),
                    session: session.trim_matches('-').to_string(),
                    word: word.chars().next().unwrap(),
                    turn: blocks.map(|block| block.parse().unwrap()).collect(),
                    decision: decision.to_string(),
                }
            })
            .collect()
    }

    /// What a booking carries for the leases, in the words of the reference.
    fn decided(carried: &Carried) -> String {
        let released = carried.released.iter();
        let mut parts: Vec<String> = released
            .map(|(session, why, _)| format!("release {session} {}", why.name()))
            .collect();
        match (carried.asked, &carried.withheld) {
            (Some(_), _) => parts.push("retain".to_string()),
            (None, Some(_)) => parts.push("withheld".to_string()),
            (None, None) => {}
        }
        parts.join(", ")
    }

    /// The events of a sequence through the plugin's books under `config`, each at its
    /// time: what the plugin decides at each, in the words of the reference.
    fn replayed(config: &Config, events: &[Event]) -> Vec<String> {
        let mut run = Timed::new(config.clone());
        let mut decisions = Vec::new();
        for event in events {
            if event.kind == 'a' {
                run.arrives(event.at, &event.id, &event.turn);
                decisions.push(String::new());
                continue;
            }
            let last = match event.word {
                'f' => CONTINUES,
                't' => FINAL,
                _ => None,
            };
            let said = (!event.session.is_empty()).then_some((event.session.as_str(), last));
            let carried = run.books(event.at, event.kind, &event.id, said, &event.turn);
            decisions.push(decided(&carried));
        }
        decisions
    }

    /// A recorded sequence through the plugin under `config`: the events at which the
    /// plugin does not decide as the reference did, each with its place, the request and
    /// the two decisions.
    fn differing(config: &Config, events: &[Event]) -> Vec<String> {
        let decisions = replayed(config, events).into_iter();
        let differ = decisions
            .zip(events)
            .enumerate()
            .filter_map(|(place, (got, event))| {
                let (id, want) = (&event.id, &event.decision);
                let says =
                    format!("event {place}, request {id}: reference [{want}], plugin [{got}]");
                (got != *want).then_some(says)
            });
        differ.collect()
    }

    /// How many prefill bookings of a recorded sequence the reference decided as `text`.
    fn decisions(events: &[Event], text: &str) -> usize {
        let decided = events.iter().filter(|event| event.decision == text);
        decided.count()
    }

    const BY_WORTH: &str = "
        0 p a1 s1 f 100,101,102,103 = retain
        1000 p a2 s2 f 200,201,202,203 = retain
        2000 h a1 s1 f 100,101,102,103
        2000 p a3 s3 f 300,301,302,303 = retain
        3000 h a2 s2 f 200,201,202,203
        4000 h a3 s3 f 300,301,302,303
        30000 p b1 s1 f 100,101,102,103 = retain
        31000 p b2 s2 f 200,201,202,203 = retain
        32000 h b1 s1 f 100,101,102,103
        32000 p b3 s3 f 300,301,302,303 = retain
        33000 h b2 s2 f 200,201,202,203
        34000 h b3 s3 f 300,301,302,303
        40000 p a4 s4 f 400,401,402,403 = withheld
        42000 h a4 s4 f 400,401,402,403
        60000 p c1 s1 f 100,101,102,103 = retain
        61000 p c2 s2 f 200,201,202,203 = retain
        62000 h c1 s1 f 100,101,102,103
        62000 p c3 s3 f 300,301,302,303 = retain
        63000 h c2 s2 f 200,201,202,203
        64000 h c3 s3 f 300,301,302,303
        70000 p b4 s4 f 400,401,402,403 = withheld
        72000 h b4 s4 f 400,401,402,403
        90000 p d1 s1 f 100,101,102,103 = retain
        91000 p d2 s2 f 200,201,202,203 = retain
        92000 h d1 s1 f 100,101,102,103
        93000 h d2 s2 f 200,201,202,203
        100000 p c4 s4 f 400,401,402,403 = release s3 room, retain
        102000 h c4 s4 f 400,401,402,403
        105000 p d3 s3 f 300,301,302,303 = withheld
        107000 h d3 s3 f 300,301,302,303
        110000 p e2 s2 f 200,201,202,203 = retain
        111000 p d4 s4 f 400,401,402,403 = retain
        112000 p e1 s1 f 100,101,102,103,104 = withheld
        113000 h e2 s2 f 200,201,202,203
        114000 h d4 s4 f 400,401,402,403
        115000 h e1 s1 f 100,101,102,103,104
        116000 p o1 - - 9101,9102 = release s1 room
        118000 h o1 - - 9101,9102
        120000 p e3 s3 f 300,301,302,303 = retain
        122000 h e3 s3 f 300,301,302,303
        130000 p f2 s2 f 200,201,202,203 = retain
        131000 p e4 s4 f 400,401,402,403 = retain
        132000 p f3 s3 f 300,301,302,303,304 = withheld
        133000 h f2 s2 f 200,201,202,203
        134000 h e4 s4 f 400,401,402,403
        135000 h f3 s3 f 300,301,302,303,304
        136000 p g3 s3 f 300,301,302,303 = retain
        138000 h g3 s3 f 300,301,302,303
        139000 p f4 s4 f 400,401,402,403 = retain
        140000 d t4 s4 t 400,401,402,403,404
        143000 h f4 s4 f 400,401,402,403
        150000 p w2 s2 t 200,201,202,203,204
        152000 h w2 s2 t 200,201,202,203,204
        152000 p o2 - - 9101,9102 = release s2 ended
        154000 h o2 - - 9101,9102
        155000 d x3 s3 t 300,301,302,303,304
        156000 p o3 - - 9101,9102 = release s3 ended
        158000 h o3 - - 9101,9102
        160000 p n4 s4 - 400,401,402,403,404
        162000 h n4 s4 - 400,401,402,403,404
        163000 d g4 s4 f 400,401,402,403,404,405
        164000 d z0 - - 9201
        165000 d y9 s9 - 900,901,902,903
        166000 d k4 s4 - 400,401,9301
        167000 d m4 s4 - 400,401,402,403,404,405
        168000 d p4 s4 f 400,401,402,403,404,405,406
        170000 p f1 s1 f 100,101,102,103 = retain
        171000 p g2 s2 f 200,201,202,203 = retain
        172000 h f1 s1 f 100,101,102,103
        173000 h g2 s2 f 200,201,202,203
        180000 a g1 - - 100,101,102,103,104
        181000 p n2 s2 - 200,201,9001
        182000 p h4 s4 f 400,401,402,403 = retain
        183000 p a5 s5 f 500,501,502,503 = withheld
        184000 h h4 s4 f 400,401,402,403
        185000 h a5 s5 f 500,501,502,503
        185000 h n2 s2 - 200,201,9001
        186000 d g1 s1 f 100,101,102,103,104
        190000 p b5 s5 f 500,501,502,503 = release s4 room, retain
        192000 h b5 s5 f 500,501,502,503
        195000 a lost - - 500,501,502,503,504,505
        800000 p o4 - - 9101,9102
        802000 h o4 - - 9101,9102
        810000 p a11 s11 f 1100 = retain
        811000 p a12 s12 f 1101 = retain
        812000 h a11 s11 f 1100
        812000 p a13 s13 f 1102 = retain
        813000 h a12 s12 f 1101
        813000 p a14 s14 f 1103 = retain
        814000 h a13 s13 f 1102
        814000 p a15 s15 f 1104 = retain
        815000 h a14 s14 f 1103
        815000 p a16 s16 f 1105 = retain
        816000 h a15 s15 f 1104
        816000 p a17 s17 f 1106 = retain
        817000 h a16 s16 f 1105
        817000 p a18 s18 f 1107 = retain
        818000 h a17 s17 f 1106
        818000 p a19 s19 f 1108 = retain
        819000 h a18 s18 f 1107
        819000 p a20 s20 f 1109 = retain
        820000 h a19 s19 f 1108
        820000 d z11 s11 t 1100,77
        821000 h a20 s20 f 1109
        821000 d z12 s12 t 1101,77
        822000 d z13 s13 t 1102,77
        823000 d z14 s14 t 1103,77
        824000 d z15 s15 t 1104,77
        825000 d z16 s16 t 1105,77
        826000 d z17 s17 t 1106,77
        827000 d z18 s18 t 1107,77
        828000 d z19 s19 t 1108,77
        830000 p a21 s21 f 2100,2101,2102,2103,2104,2105,2106,2107,2108,2109,2110,2111 = release s11 ended, release s12 ended, release s13 ended, release s14 ended, release s15 ended, release s16 ended, release s17 ended, release s18 ended, withheld
        831000 p o5 - - 9101,9102 = release s19 ended
        832000 h a21 s21 f 2100,2101,2102,2103,2104,2105,2106,2107,2108,2109,2110,2111
        833000 h o5 - - 9101,9102
    ";

    const UNSIZED: &str = "
        0 p a1 s1 f 100,101,102,103 = retain
        1000 p a2 s2 f 200,201,202,203 = retain
        2000 h a1 s1 f 100,101,102,103
        2000 p a3 s3 f 300,301,302,303 = retain
        3000 h a2 s2 f 200,201,202,203
        4000 h a3 s3 f 300,301,302,303
        10000 p a4 s4 f 400,401,402,403,404,405,406,407,408,409,410,411 = retain
        12000 h a4 s4 f 400,401,402,403,404,405,406,407,408,409,410,411
        20000 d d1 s1 t 100,101,102,103,104
        30000 p a5 s5 f 500,501,502,503,504,505,506,507,508,509,510,511 = release s1 ended, retain
        32000 h a5 s5 f 500,501,502,503,504,505,506,507,508,509,510,511
    ";

    #[test]
    fn the_plugin_gives_way_by_worth_as_the_reference_does() {
        // A sequence made to pass through every branch of the reference's rule, on a host
        // tier of twelve blocks with leases of `secs(300)`.
        let events = recorded(BY_WORTH);
        let config = rooming("worth", 12, |_| {});
        assert_eq!(differing(&config, &events), Vec::<String>::new());
        // The sequence does decide something: these are in it.
        assert_eq!(events.len(), 116);
        assert!(decisions(&events, "withheld") >= 5);
        assert_eq!(decisions(&events, "release s3 room, retain"), 1);
        assert_eq!(decisions(&events, "release s1 room"), 1);
        let places = |event: &&Event| event.decision.ends_with("ended, withheld");
        assert_eq!(events.iter().filter(places).count(), 1);
        // Under the other word, and under none, the plugin decides otherwise on it.
        assert!(!differing(&rooming("book", 12, |_| {}), &events).is_empty());
        assert!(!differing(&leasing(1, |_| {}), &events).is_empty());
    }

    #[test]
    fn a_rule_on_a_host_tier_of_unknown_size_asks_for_every_lease_as_the_reference_does() {
        let events = recorded(UNSIZED);
        for rule in RULES {
            let config = rooming(rule, 0, |_| {});
            assert_eq!(differing(&config, &events), Vec::<String>::new());
        }
        assert_eq!(
            differing(&leasing(1, |_| {}), &events),
            Vec::<String>::new()
        );
        let asked = events
            .iter()
            .filter(|event| event.decision.ends_with("retain"));
        assert_eq!(asked.count(), 5);
    }

    /// The plugin over the sequences in the files that the environment variable
    /// `KVCR_LEASE_REPLAY` names, separated by colons: each a JSON object with the rule, the
    /// host tier's blocks, the lease time, whether the time follows the gaps, and the
    /// events with what the reference decided. They are too long to be kept here.
    #[test]
    #[ignore = "reads the recorded sequences that KVCR_LEASE_REPLAY names"]
    fn the_plugin_decides_as_the_reference_on_recorded_bookings() {
        let files = std::env::var("KVCR_LEASE_REPLAY").expect("KVCR_LEASE_REPLAY names no file");
        for file in files.split(':').filter(|file| !file.is_empty()) {
            let text = std::fs::read_to_string(file).unwrap();
            let recorded: serde_json::Value = serde_json::from_str(&text).unwrap();
            let rule = recorded["rule"].as_str().unwrap();
            let host_blocks = recorded["host_blocks"].as_u64().unwrap_or(0) as usize;
            let config = rooming(rule, host_blocks, |config| {
                config.host_lease_ttl_ms = recorded["ttl_ms"].as_u64();
                config.host_lease_ttl_auto = recorded["auto"].as_bool().unwrap();
                config.waiting_ttl_ms = recorded["waiting_ttl_ms"].as_u64().unwrap();
            });
            let text = |event: &serde_json::Value, key: &str| -> String {
                event[key].as_str().unwrap_or("").to_string()
            };
            let first = |text: String| text.chars().next().unwrap_or('-');
            let events: Vec<Event> = recorded["events"]
                .as_array()
                .unwrap()
                .iter()
                .map(|event| {
                    let blocks = event["prompt"].as_array().unwrap().iter();
                    Event {
                        at: event["t"].as_u64().unwrap(),
                        kind: first(text(event, "kind")),
                        id: text(event, "id"),
                        session: text(event, "session"),
                        word: first(text(event, "word")),
                        turn: blocks.map(|block| block.as_u64().unwrap()).collect(),
                        decision: text(event, "decision"),
                    }
                })
                .collect();
            let differ = differing(&config, &events);
            let count = |word: &str| -> usize {
                let decisions = events.iter();
                decisions
                    .map(|event| event.decision.matches(word).count())
                    .sum()
            };
            println!(
                "replay {}: {} events, {} bookings with cpu.retain, {} without, {} leases \
                 released by the rule; {} events differ from the reference",
                recorded["name"].as_str().unwrap_or(file),
                events.len(),
                count("retain"),
                count("withheld"),
                count(" room") + count(" away"),
                differ.len(),
            );
            assert!(differ.is_empty(), "{file}: {}", differ.join("; "));
        }
    }

    // The room book (`host_lease_room` `"book"`).

    /// A prefill worker with a host tier of twelve blocks under the rule `"book"`. Sessions
    /// 1 and 2 hold `blocks` blocks each and have come back every `secs(10)`, nine times
    /// each, session 1 last at `secs(90)` and session 2 a second later: eighteen gaps of
    /// `secs(10)`, so that a session counts as away when it was last booked more than
    /// `secs(12.5)` ago, also after two longer gaps. Session 3 holds four blocks and was
    /// last booked at `secs(3)`, when its one request ended its hop.
    fn paced(blocks: u64, switch: impl Fn(&mut Config)) -> Timed {
        let mut run = Timed::new(rooming("book", 12, switch));
        for round in 0..10 {
            run.turn(round * 10_000, "a1", "s1", &prompt(1, blocks));
            run.turn(round * 10_000 + 1_000, "a2", "s2", &prompt(2, blocks));
            if round == 0 {
                run.turn(2_000, "a3", "s3", &prompt(3, 4));
            }
        }
        assert_eq!(seen(&run.state, P), vec![10; 18]);
        run
    }

    /// Sessions 1 and 2 of `paced` come back once more, at `ms` and a second later.
    fn pace(run: &mut Timed, ms: u64, blocks: u64) {
        run.turn(ms, "a1", "s1", &prompt(1, blocks));
        run.turn(ms + 1_000, "a2", "s2", &prompt(2, blocks));
    }

    #[test]
    fn the_lease_of_a_session_that_is_away_gives_way_on_the_booking() {
        // Session 4 asks at `secs(100)` with four blocks, which do not fit beside the
        // twelve of sessions 1 to 3. Sessions 1 and 2 were booked `secs(9)` and `secs(8)`
        // ago. Session 3 was last booked `secs(97)` ago, far longer than sessions stay
        // away here: its lease is released on this booking, and the prompt fits.
        let mut run = paced(4, |_| {});
        let carried = run.books(100_000, 'p', "a4", Some(("s4", CONTINUES)), &prompt(4, 4));
        assert_eq!(carries(&carried), (vec![("s3", Due::Away)], true));
        assert_eq!(carried.released[0].2, 0);
        assert_eq!(
            carried.gone,
            vec![Gone::Away {
                away: secs(97),
                limit: Duration::from_millis(12_500),
            }]
        );
        assert_eq!(carried.withheld, None);
        assert_eq!(run.leases(), vec![("s1", None), ("s2", None), ("s4", None)]);
        let counted = &run.state.leased;
        assert_eq!(
            (
                counted.released,
                counted.away,
                counted.withheld,
                counted.aside
            ),
            (1, 1, 0, 0)
        );
        let line = run.state.lease_line(&run.config).unwrap();
        assert!(
            line.ends_with(
                " | room book withheld 0 away 1 aside 0 \
                 | prefill tier=12(configured) book=12 p90_gap_s=10"
            ),
            "{line}"
        );
    }

    #[test]
    fn of_the_sessions_that_are_away_the_one_that_was_booked_longest_ago_goes_first() {
        // Sessions 1 and 2 hold two blocks each, sessions 3 and 5 four each. Session 5
        // was last booked at `secs(94)`, session 3 at `secs(3)`; 1 and 2 keep coming.
        let filled = || {
            let mut run = paced(2, |_| {});
            run.turn(93_000, "a5", "s5", &prompt(5, 4));
            pace(&mut run, 100_000, 2);
            pace(&mut run, 110_000, 2);
            run
        };
        let newcomer = Some(("s4", CONTINUES));
        // A prompt of four blocks needs the room of one lease: session 3's goes, and
        // session 5's stays, though that session is away as well.
        let mut run = filled();
        let carried = run.books(115_000, 'p', "a4", newcomer, &prompt(4, 4));
        assert_eq!(carries(&carried), (vec![("s3", Due::Away)], true));
        let held: Vec<&str> = run.leases().iter().map(|lease| lease.0).collect();
        assert_eq!(held, ["s1", "s2", "s5", "s4"]);
        // A prompt of eight blocks needs both: they go in that order.
        let mut run = filled();
        let carried = run.books(115_000, 'p', "a4", newcomer, &prompt(4, 8));
        assert_eq!(
            carries(&carried),
            (vec![("s3", Due::Away), ("s5", Due::Away)], true)
        );
        let limit = Duration::from_millis(12_500);
        assert_eq!(
            carried.gone,
            vec![
                Gone::Away {
                    away: secs(112),
                    limit,
                },
                Gone::Away {
                    away: secs(21),
                    limit,
                },
            ]
        );
        // A prompt of twelve blocks does not fit when both have gone, since sessions 1
        // and 2 are not away. The two leases stay released: their sessions were away all
        // the same. The request carries no `cpu.retain`.
        let mut run = filled();
        let carried = run.books(115_000, 'p', "a4", newcomer, &prompt(4, 12));
        assert_eq!(
            carries(&carried),
            (vec![("s3", Due::Away), ("s5", Due::Away)], false)
        );
        let withheld = carried.withheld.unwrap();
        assert_eq!((withheld.book_blocks, withheld.room_blocks), (16, 12));
        assert_eq!(run.leases(), vec![("s1", None), ("s2", None)]);
        let counted = &run.state.leased;
        assert_eq!((counted.away, counted.withheld), (2, 1));
    }

    #[test]
    fn a_session_is_away_only_after_more_than_the_time_that_sessions_stay_away() {
        // Sessions 1 and 2 hold two blocks each, sessions 3 and 5 four each: the twelve of
        // the tier. Session 5's one request ended its hop at `secs(94)`. A session is away
        // here when it was last booked more than `secs(12.5)` ago.
        let filled = || {
            let mut run = paced(2, |_| {});
            run.turn(93_000, "a5", "s5", &prompt(5, 4));
            pace(&mut run, 100_000, 2);
            run
        };
        let newcomer = Some(("s4", CONTINUES));
        // A prompt of eight blocks needs the room of both. At `secs(106.5)` session 5 was
        // last booked `secs(12.5)` ago, which is as long as sessions stay away and no
        // longer: session 3's lease goes alone, and the request goes without.
        let mut run = filled();
        let carried = run.books(106_500, 'p', "a4", newcomer, &prompt(4, 8));
        assert_eq!(carries(&carried), (vec![("s3", Due::Away)], false));
        // A millisecond later session 5 is away as well, and the prompt fits.
        let mut run = filled();
        let carried = run.books(106_501, 'p', "a4", newcomer, &prompt(4, 8));
        assert_eq!(
            carries(&carried),
            (vec![("s3", Due::Away), ("s5", Due::Away)], true)
        );
    }

    #[test]
    fn a_prompt_that_does_not_fit_beside_sessions_that_are_not_away_goes_without() {
        // Three sessions hold four blocks each and come back every `secs(10)`.
        let mut run = Timed::new(rooming("book", 12, |_| {}));
        for round in 0..5 {
            for session in 1..=3 {
                let name = format!("s{session}");
                let at = round * 10_000 + (session - 1) * 1_000;
                run.turn(at, &name, &name, &prompt(session, 4));
            }
        }
        assert_eq!(seen(&run.state, P), vec![10; 12]);
        // A fourth session: sixteen blocks, and nobody is away.
        let carried = run.turn(45_000, "a4", "s4", &prompt(4, 4));
        assert_eq!(carries(&carried), (Vec::new(), false));
        let withheld = carried.withheld.unwrap();
        assert_eq!((withheld.book_blocks, withheld.room_blocks), (16, 12));
        assert!(carried.gone.is_empty());
        // Session 1's next turn rewrote its prompt after the second block. The tier still
        // holds what its earlier request left, so the session's own old prompt counts
        // beside the new one: fourteen blocks, where the new prompt with the other
        // sessions' alone would be twelve. It goes without, and its lease is left as it
        // is: the prompt, the time and no release.
        let rewritten = [1000, 1001, 7002, 7003];
        let said = Some(("s1", CONTINUES));
        let until = run.state.leases[0].until;
        assert_eq!(until, run.at(341_000));
        let carried = run.books(50_000, 'p', "b1", said, &rewritten);
        assert_eq!(carries(&carried), (Vec::new(), false));
        assert_eq!(carried.withheld.unwrap().book_blocks, 14);
        let kept = |run: &Timed| {
            let lease = &run.state.leases[0];
            let due = lease.due.map(|(_, why)| why);
            (lease.prompt.clone(), lease.until, due, lease.asking.clone())
        };
        assert_eq!(kept(&run), (prompt(1, 4), until, None, None));
        // Its decode booking ends the hop of a request that asked for nothing: no time
        // starts and no prompt is remembered. A turn on the decode worker had said
        // meanwhile that the session was over; this request's `false` takes that back, as
        // it does without the rule.
        run.books(50_500, 'd', "t1", Some(("s1", FINAL)), &prompt(1, 5));
        assert_eq!(kept(&run).2, Some(Due::Ended));
        assert_eq!(
            run.books(51_000, 'h', "b1", said, &rewritten),
            Carried::default()
        );
        assert_eq!(kept(&run), (prompt(1, 4), until, None, None));
        assert_eq!(run.state.leased.kept, 1);
        // No release was made due: the next request on the prefill worker carries none.
        assert_eq!(
            run.books(52_000, 'p', "o", None, &[9001]),
            Carried::default()
        );
        assert_eq!(run.state.leases.len(), 3);
        assert_eq!((run.state.leased.withheld, run.state.leased.away), (2, 0));
    }

    #[test]
    fn a_lease_that_is_asked_for_or_whose_session_has_a_request_in_its_hop_does_not_go_as_away() {
        let newcomer = Some(("s4", CONTINUES));
        // Session 3's next request is booked at `secs(93)` and stays in its hop. It has
        // asked for the lease, and the tier grants at its end: at `secs(108)` the session
        // was last booked `secs(15)` ago, but its lease is not released, and session 4
        // goes without.
        let mut run = paced(4, |_| {});
        let said = Some(("s3", CONTINUES));
        let renews = run.books(93_000, 'p', "b3", said, &prompt(3, 4));
        assert_eq!(renews.asked, Some(true));
        pace(&mut run, 100_000, 4);
        let carried = run.books(108_000, 'p', "a4", newcomer, &prompt(4, 4));
        assert_eq!(carries(&carried), (Vec::new(), false));
        // The hop ends at `secs(109)`, which is a booking of the session: `secs(9)` later
        // it is not away.
        run.books(109_000, 'h', "b3", said, &prompt(3, 4));
        pace(&mut run, 110_000, 4);
        let carried = run.books(118_000, 'p', "b4", newcomer, &prompt(4, 4));
        assert_eq!(carries(&carried), (Vec::new(), false));
        // After `secs(19)` it is, and the lease goes.
        pace(&mut run, 120_000, 4);
        let carried = run.books(128_000, 'p', "c4", newcomer, &prompt(4, 4));
        assert_eq!(carries(&carried), (vec![("s3", Due::Away)], true));

        // So when the plugin no longer remembers the hop of the request that asked, as
        // when more than `MAX_OPEN_REQUESTS` are open.
        let mut run = paced(4, |_| {});
        run.books(93_000, 'p', "b3", said, &prompt(3, 4));
        assert!(run.state.hops.remove("b3").is_some());
        pace(&mut run, 100_000, 4);
        let carried = run.books(108_000, 'p', "a4", newcomer, &prompt(4, 4));
        assert_eq!(carries(&carried), (Vec::new(), false));

        // A request of session 3 that says nothing is in its hop from `secs(93)` on. It
        // asks for nothing, but it reads its prompt on that worker, and the tier applies
        // a release when its carrier enters the engine.
        let mut run = paced(4, |_| {});
        let silent = Some(("s3", None));
        assert_eq!(
            run.books(93_000, 'p', "n3", silent, &[3000, 9]),
            Carried::default()
        );
        assert_eq!(run.state.leases[2].asking, None);
        pace(&mut run, 100_000, 4);
        let carried = run.books(108_000, 'p', "a4", newcomer, &prompt(4, 4));
        assert_eq!(carries(&carried), (Vec::new(), false));
        assert_eq!(run.state.leased.away, 0);
        // Without that request, session 3's lease goes at the same booking.
        let mut run = paced(4, |_| {});
        pace(&mut run, 100_000, 4);
        let carried = run.books(108_000, 'p', "a4", newcomer, &prompt(4, 4));
        assert_eq!(carries(&carried), (vec![("s3", Due::Away)], true));
    }

    #[test]
    fn a_session_is_away_by_its_last_booking_of_any_kind() {
        let newcomer = Some(("s4", CONTINUES));
        // A turn of session 3 on its decode worker at `secs(95)`: the session was heard
        // of `secs(5)` before session 4 asks, and its lease stays.
        let mut run = paced(4, |_| {});
        run.books(95_000, 'd', "b3", Some(("s3", CONTINUES)), &prompt(3, 5));
        let carried = run.books(100_000, 'p', "a4", newcomer, &prompt(4, 4));
        assert_eq!(carries(&carried), (Vec::new(), false));
        // So after a request of it that says nothing, on either worker.
        for kind in ['d', 'p'] {
            let mut run = paced(4, |_| {});
            run.books(95_000, kind, "n3", Some(("s3", None)), &[3000, 9]);
            if kind == 'p' {
                run.books(96_000, 'h', "n3", Some(("s3", None)), &[3000, 9]);
            }
            let carried = run.books(100_000, 'p', "a4", newcomer, &prompt(4, 4));
            assert_eq!(carries(&carried), (Vec::new(), false));
        }
        // A booking of another session says nothing of it.
        let mut run = paced(4, |_| {});
        run.books(95_000, 'd', "x", Some(("s9", CONTINUES)), &prompt(3, 5));
        let carried = run.books(100_000, 'p', "a4", newcomer, &prompt(4, 4));
        assert_eq!(carries(&carried), (vec![("s3", Due::Away)], true));
    }

    #[test]
    fn until_a_worker_has_shown_eight_gaps_no_session_is_away_and_the_book_does_not_stand_aside() {
        // A host tier of fourteen blocks. Sessions 7 and 8 hold one block each and come
        // back every `secs(300)`, which is as long as a lease lasts. Sessions 1 to 3 take
        // the other twelve blocks shortly before the two come back for the fourth time.
        // Then session 9 asks with four blocks, after `gaps` gaps have been closed.
        let asked_after = |gaps: usize, ttl_ms: Option<u64>| {
            let mut run = Timed::new(rooming("book", 14, |config| {
                config.host_lease_ttl_ms = ttl_ms;
            }));
            for round in 0..4 {
                run.turn(round * 300_000, "s7", "s7", &prompt(7, 1));
                run.turn(round * 300_000 + 1_000, "s8", "s8", &prompt(8, 1));
            }
            for other in 1..=3 {
                let name = format!("s{other}");
                run.turn(1_190_000 + other * 1_000, &name, &name, &prompt(other, 4));
            }
            run.turn(1_200_000, "s7", "s7", &prompt(7, 1));
            if gaps == 8 {
                run.turn(1_201_000, "s8", "s8", &prompt(8, 1));
            }
            assert_eq!(seen(&run.state, P), vec![300; gaps]);
            let said = Some(("s9", CONTINUES));
            let at = if gaps == 8 { 1_202_500 } else { 1_201_500 };
            let carried = run.books(at, 'p', "a9", said, &prompt(9, 4));
            (carried, run)
        };
        // Seven gaps: nothing is known of how long sessions stay away. Session 8, whose
        // lease is about to end, was last booked almost `secs(300)` ago and does not count
        // as away; the lease time, a millisecond under the gaps, does not make the book
        // stand aside. Session 9's eighteen blocks do not fit, and it goes without.
        for ttl_ms in [None, Some(299_999)] {
            let (carried, run) = asked_after(7, ttl_ms);
            assert_eq!(carries(&carried), (Vec::new(), false));
            assert_eq!(carried.withheld.unwrap().book_blocks, 18);
            assert_eq!((run.state.leased.aside, run.state.leased.away), (0, 0));
        }
        // Eight gaps, of which the 90th percentile is `secs(300)`. A lease that lasts as
        // long is not shorter than the gaps: the book counts, nobody has been away for
        // longer than `secs(375)`, and session 9 goes without.
        let (carried, run) = asked_after(8, None);
        assert_eq!(carries(&carried), (Vec::new(), false));
        assert_eq!((run.state.leased.aside, run.state.leased.withheld), (0, 1));
        // A lease that is a millisecond shorter ends before a session comes back: the
        // book stands aside, at session 8's booking that closed the eighth gap and at
        // session 9's, which carries `cpu.retain` though the tier is then asked to hold
        // eighteen blocks.
        let (carried, run) = asked_after(8, Some(299_999));
        assert_eq!(carries(&carried), (Vec::new(), true));
        assert_eq!((run.state.leased.aside, run.state.leased.withheld), (2, 0));
        let line = run.state.lease_line(&run.config).unwrap();
        assert!(
            line.ends_with(
                " | room book withheld 0 away 0 aside 2 \
                 | prefill tier=14(configured) book=18 p90_gap_s=300"
            ),
            "{line}"
        );
    }

    #[test]
    fn the_book_releases_at_most_what_the_booking_has_places_for_and_a_lease_left_over_counts() {
        // Sessions 1 and 2 of `paced` hold one block each. Session 3 ends, and its release
        // rides. Ten more sessions take one block each from `secs(93)` on.
        let mut run = paced(1, |_| {});
        run.books(92_500, 'd', "z3", Some(("s3", FINAL)), &prompt(3, 5));
        let carried = run.books(92_600, 'p', "o", None, &[9001]);
        assert_eq!(carries(&carried), (vec![("s3", Due::Ended)], false));
        for session in 10..20 {
            let (name, turn) = (format!("s{session}"), [100 + session]);
            let said = Some((name.as_str(), CONTINUES));
            let at = 83_000 + session * 1_000;
            assert_eq!(run.books(at, 'p', &name, said, &turn).asked, Some(false));
            run.books(at + 500, 'h', &name, said, &turn);
        }
        assert_eq!(run.state.leases.len(), 12);
        pace(&mut run, 110_000, 1);
        pace(&mut run, 120_000, 1);
        // Nine of the ten end at `secs(123)`.
        for session in 10..19 {
            let name = format!("s{session}");
            run.books(
                123_000,
                'd',
                "z",
                Some((name.as_str(), FINAL)),
                &[100 + session, 7],
            );
        }
        // A prompt of twelve blocks at `secs(125)`. Eight releases that were due ride, and
        // the booking has no place for more. The ninth lease that is due still counts,
        // and so does the tenth session's, which is away and finds no place: sixteen
        // blocks with the two of sessions 1 and 2. The prompt goes without.
        let said = Some(("n", CONTINUES));
        let carried = run.books(125_000, 'p', "a", said, &prompt(7, 12));
        let (released, asked) = carries(&carried);
        assert!(!asked && released.len() == MAX_RELEASES_PER_BOOKING);
        assert!(released.iter().all(|gone| gone.1 == Due::Ended));
        assert!(carried.gone.is_empty());
        assert_eq!(carried.withheld.unwrap().book_blocks, 16);
        assert_eq!(run.state.leases.len(), 4);
        // Asked again a second later: the ninth release rides, then the tenth session's
        // lease goes as away. Sessions 1 and 2 are not away, so the prompt still does
        // not fit, and it goes without once more.
        let carried = run.books(126_000, 'p', "b", said, &prompt(7, 12));
        assert_eq!(
            carries(&carried),
            (vec![("s18", Due::Ended), ("s19", Due::Away)], false)
        );
        assert_eq!(carried.gone.len(), 1);
        assert_eq!(carried.withheld.unwrap().book_blocks, 14);
        // One action of the hint is kept for the request's `cpu.retain`: a booking whose
        // hint has room for one action releases nothing, also no lease that is away.
        let mut run = paced(4, |_| {});
        let now = run.at(100_000);
        let said = words("s4", CONTINUES, None);
        let on = (Booked::Prefill, Some(P));
        let (config, state) = (&run.config, &mut run.state);
        let carried = state.lease_booked_with(config, on, said, "a", &prompt(4, 4), 1, now, false);
        assert_eq!((carried.released.len(), carried.asked), (0, None));
        assert!(carried.withheld.is_some());
        let carried = state.lease_booked_with(config, on, said, "b", &prompt(4, 4), 2, now, false);
        assert_eq!(carries(&carried), (vec![("s3", Due::Away)], true));
    }

    #[test]
    fn a_lease_whose_release_is_due_counts_in_the_book_until_a_booking_carries_it() {
        let mut run = Timed::new(rooming("book", 12, |_| {}));
        for session in 1..=3 {
            let name = format!("s{session}");
            run.turn(session * 1_000, &name, &name, &prompt(session, 4));
        }
        // Session 3 has ended; the release of its lease is due.
        run.books(10_000, 'd', "z", Some(("s3", FINAL)), &prompt(3, 5));
        let now = run.at(20_000);
        let said = words("s4", CONTINUES, None);
        let on = (Booked::Prefill, Some(P));
        let (config, state) = (&run.config, &mut run.state);
        // A booking whose hint has room for its own `cpu.retain` alone cannot carry it:
        // the tier still holds that lease, so it counts, and the prompt does not fit.
        let carried = state.lease_booked_with(config, on, said, "a", &prompt(4, 4), 1, now, false);
        assert_eq!((carried.released.len(), carried.asked), (0, None));
        assert_eq!(carried.withheld.unwrap().book_blocks, 16);
        // A booking that carries the release counts without it, and the prompt fits.
        let carried = state.lease_booked_with(config, on, said, "b", &prompt(4, 4), 32, now, false);
        assert_eq!(carries(&carried), (vec![("s3", Due::Ended)], true));
    }

    #[test]
    fn the_book_reads_the_gaps_of_the_lease_time_rule_and_keeps_them_itself_without_it() {
        // Without `host_lease_ttl_auto` the book keeps the gaps between a session's lease
        // requests, and the lease time stays the configured one.
        let mut run = paced(4, |_| {});
        assert!(!run.config.host_lease_ttl_auto);
        let gaps = &run.state.workers[P].gaps;
        assert_eq!((gaps.seen.len(), gaps.asked.len()), (18, 3));
        assert_eq!(gaps.p90(), Some(secs(10)));
        let carried = run.turn(100_000, "a1", "s1", &prompt(1, 4));
        assert_eq!((carried.asked, carried.ttl), (Some(true), secs(300)));
        let line = run.state.lease_line(&run.config).unwrap();
        assert!(!line.contains("ttl_s"), "{line}");
        assert!(line.ends_with(" book=12 p90_gap_s=10"), "{line}");
        // A session that says it is over is forgotten there, as with that switch: the
        // time to a request that comes later under its name is no gap.
        run.books(101_000, 'd', "z1", Some(("s1", FINAL)), &prompt(1, 5));
        assert_eq!(run.state.workers[P].gaps.asked.len(), 2);
        run.turn(150_000, "b1", "s1", &prompt(1, 4));
        assert_eq!(seen(&run.state, P), vec![10; 19]);
        // The other rule and no rule keep no gaps without the switch.
        for config in [rooming("worth", 12, |_| {}), leasing(1, |_| {})] {
            let mut run = Timed::new(config);
            run.turn(0, "a1", "s1", &prompt(1, 4));
            run.turn(10_000, "a1", "s1", &prompt(1, 4));
            let gaps = &run.state.workers[P].gaps;
            assert!(gaps.seen.is_empty() && gaps.asked.is_empty());
        }

        // With the switch there is one window: each gap is in it once, the lease time
        // follows it, and the book reads the same figures. Session 1's turns are
        // `secs(400)` apart, so from the eighth gap on a lease gets `secs(500)`.
        let auto = |config: &mut Config| config.host_lease_ttl_auto = true;
        let mut run = Timed::new(rooming("book", 12, auto));
        let mut times = Vec::new();
        for turn in 0..9 {
            times.push(run.turn(turn * 400_000, "a1", "s1", &prompt(1, 4)).ttl);
        }
        assert_eq!(times[..8], vec![secs(300); 8]);
        assert_eq!(times[8], secs(500));
        assert_eq!(seen(&run.state, P), vec![400; 8]);
        let line = run.state.lease_line(&run.config).unwrap();
        assert!(
            line.ends_with(
                " | prefill ttl_s 500 gaps 8 | room book withheld 0 away 0 aside 0 \
                 | prefill tier=12(configured) book=4 p90_gap_s=400"
            ),
            "{line}"
        );
    }

    #[test]
    fn with_the_lease_time_from_gaps_the_book_does_not_stand_aside() {
        // The bookings of the test of eight gaps, to session 8's fifth request: the gaps
        // are `secs(320)`, longer than the configured lease time.
        let run_with = |auto: bool| {
            let mut run = Timed::new(rooming("book", 12, |config| {
                config.host_lease_ttl_auto = auto;
            }));
            for round in 0..4 {
                run.turn(round * 320_000, "s7", "s7", &prompt(7, 1));
                run.turn(round * 320_000 + 1_000, "s8", "s8", &prompt(8, 1));
            }
            for other in 1..=3 {
                let name = format!("s{other}");
                run.turn(1_270_000 + other * 1_000, &name, &name, &prompt(other, 4));
            }
            run.turn(1_280_000, "s7", "s7", &prompt(7, 1));
            let carried = run.turn(1_281_000, "s8", "s8", &prompt(8, 1));
            (carried, run)
        };
        // With the configured time the lease is shorter than the gaps, and the book stands
        // aside: the request asks.
        let (carried, run) = run_with(false);
        assert_eq!((carries(&carried).1, carried.ttl), (true, secs(300)));
        assert_eq!(run.state.leased.aside, 1);
        // With the time from the gaps a lease lasts `secs(400)`, which is longer than the
        // gaps: the book does not stand aside, and the request, whose block does not fit
        // beside sessions that are not away, goes without. The gap it closes is counted
        // once, for the lease time and for the book alike.
        let (carried, run) = run_with(true);
        assert_eq!(carries(&carried), (Vec::new(), false));
        assert_eq!((run.state.leased.aside, run.state.leased.withheld), (0, 2));
        assert_eq!(seen(&run.state, P), vec![320; 8]);
        assert_eq!(run.state.lease_time(&run.config, P), secs(400));
        // Short gaps under that switch: the lease time stays the configured one, a
        // session is away after `secs(12.5)`, and session 3's lease gives way.
        let mut run = paced(4, |config| config.host_lease_ttl_auto = true);
        let carried = run.books(100_000, 'p', "a4", Some(("s4", CONTINUES)), &prompt(4, 4));
        assert_eq!(carries(&carried), (vec![("s3", Due::Away)], true));
        assert_eq!(carried.ttl, secs(300));
        let line = run.state.lease_line(&run.config).unwrap();
        assert!(
            line.ends_with(
                " | prefill ttl_s 300 gaps 18 | room book withheld 0 away 1 aside 0 \
                 | prefill tier=12(configured) book=12 p90_gap_s=10"
            ),
            "{line}"
        );
    }

    #[test]
    fn with_two_prefill_workers_the_book_of_each_counts_its_own_leases_by_its_own_gaps() {
        let mut config = two_prefill(0);
        config.host_lease = true;
        config.host_lease_room = Some("book".to_string());
        config.host_blocks = 8;
        config.validate().unwrap();
        let mut state = State::new(config.workers.len());
        let start = Instant::now();
        let at = |seconds: u64| start + secs(seconds);
        // A turn of `session` with `turn` that takes the hop on prefill worker `worker`
        // at `second` and ends it a second later: what its prefill booking carries.
        let turn = |state: &mut State, worker: usize, session: &str, turn: &[u64], second: u64| {
            let said = words(session, CONTINUES, None);
            state.hop_booked(session, &[], Some(worker), None, at(second));
            let on = (Booked::Prefill, Some(worker));
            let now = at(second);
            let carried = state.lease_booked_with(&config, on, said, session, turn, 32, now, false);
            let withheld = state.hops.get(session).is_some_and(|hop| hop.withheld);
            assert!(state.hop_finished(session));
            let (on, now) = ((Booked::Handoff, Some(worker)), at(second + 1));
            state.lease_booked_with(&config, on, said, session, turn, 32, now, withheld);
            carried
        };
        // On the second worker sessions 1 and 2 come back every `secs(10)`; session 3 is
        // booked there once, at `secs(2)`, and holds four blocks beside their two each.
        for round in 0..10 {
            turn(&mut state, 1, "s1", &prompt(1, 2), round * 10);
            turn(&mut state, 1, "s2", &prompt(2, 2), round * 10 + 1);
        }
        turn(&mut state, 1, "s3", &prompt(3, 4), 2);
        assert_eq!(
            (seen(&state, 0), seen(&state, 1)),
            (Vec::new(), vec![10; 18])
        );
        // The first worker has shown no gap. Three sessions fill its eight blocks; one
        // more goes without there, however long the others have been away.
        turn(&mut state, 0, "s3", &prompt(3, 4), 3);
        turn(&mut state, 0, "s5", &prompt(5, 4), 4);
        let carried = turn(&mut state, 0, "s6", &prompt(6, 4), 95);
        assert_eq!(carries(&carried), (Vec::new(), false));
        // On the second worker session 3 would be away at `secs(105)`: its last booking
        // there was at `secs(3)`. But a session is away by its last booking anywhere, and
        // it was booked on the first worker at `secs(96)`: its lease on the second worker
        // stays, and session 4 goes without.
        turn(&mut state, 0, "s3", &prompt(3, 4), 96);
        turn(&mut state, 1, "s1", &prompt(1, 2), 100);
        turn(&mut state, 1, "s2", &prompt(2, 2), 101);
        let carried = turn(&mut state, 1, "s4", &prompt(4, 4), 105);
        assert_eq!(carries(&carried), (Vec::new(), false));
        // Later it is away on both. The second worker has the gaps to say so, and
        // releases the lease it holds; the first has none.
        turn(&mut state, 1, "s1", &prompt(1, 2), 110);
        turn(&mut state, 1, "s2", &prompt(2, 2), 111);
        let carried = turn(&mut state, 1, "s4", &prompt(4, 4), 115);
        assert_eq!(carries(&carried), (vec![("s3", Due::Away)], true));
        let carried = turn(&mut state, 0, "s6", &prompt(6, 4), 116);
        assert_eq!(carries(&carried), (Vec::new(), false));
        let line = state.lease_line(&config).unwrap();
        assert!(
            line.ends_with(
                "| prefill tier=8(configured) book=8 p90_gap_s=-, \
                 prefill1 tier=8(configured) book=8 p90_gap_s=10"
            ),
            "{line}"
        );
    }

    #[test]
    fn the_room_book_says_in_the_log_what_went_without_and_which_lease_went_as_away() {
        // A host tier of eight blocks. Sessions 1 and 2 take four each; session 3 does not
        // fit, and no gap is known yet. Then the worker has shown eight gaps of
        // `secs(10)`, session 1 was last booked long ago, and session 4 asks: session 1's
        // lease goes as away on that booking, before the request's own `cpu.retain`.
        let bookings = |shared: &Shared| {
            hop(shared, "a1", ("s1", CONTINUES), prompt(1, 4));
            hop(shared, "a2", ("s2", CONTINUES), prompt(2, 4));
            hop(shared, "a3", ("s3", CONTINUES), prompt(3, 4));
            let mut state = shared.state.lock();
            state.workers[P].gaps.seen = (0..8).map(|_| secs(10)).collect();
            state.leases[0].seen -= secs(100);
            drop(state);
            let said = Some(("s4", CONTINUES));
            let actions = shared.booked(Some("tcp://p:1"), 1, "a4", prompt(4, 4), said);
            assert_eq!(leased(&actions), vec![release("s1"), retain("s4")]);
        };
        let run = |kind: &str| {
            let shared = unseen(rooming("book", 8, |_| {}));
            logged(kind, || bookings(&shared))
        };
        // One `lease` line for each request that asked, and none for session 3's, which has
        // its `lease-withheld` line: the blocks in the book, the tier's, and how many over.
        assert_eq!(run("lease").len(), 3);
        assert_eq!(
            run("lease-withheld"),
            [
                "INFO message=kvcr-peer-fetch lease-withheld session=\"s3\" request_id=\"a3\" \
              booked=prefill prompt_blocks=4 book_blocks=12 tier_blocks=8 over_blocks=4"
            ]
        );
        // The release of session 1's lease: its reason, no time for which it was due, how
        // long the session has been away, which is the `secs(100)` and what the test
        // took, and from when a session counts as away.
        let released = run("lease-release");
        assert_eq!(released.len(), 1);
        let head = "INFO message=kvcr-peer-fetch lease-release session=s1 request_id=\"a4\" \
                    booked=prefill lease_id=kvcr-peer-fetch:s1 reason=\"away\" due_ms=0 \
                    away_ms=100";
        assert!(released[0].starts_with(head), "{}", released[0]);
        assert!(released[0].ends_with(" limit_ms=12500"), "{}", released[0]);
    }

    #[test]
    fn the_state_of_the_room_book_stays_bounded() {
        let config = rooming("book", 4, |_| {});
        let start = Instant::now();
        let mut state = State::new(config.workers.len());
        let on_prefill = (Booked::Prefill, Some(P));
        // One session more than the bound asks, each a millisecond after the one before.
        // The first fills the tier; the others go without, and their bookings are
        // remembered for their gaps all the same.
        for session in 0..=MAX_LEASES as u64 {
            let id = format!("s{session}");
            let said = words(&id, CONTINUES, None);
            let now = start + Duration::from_millis(session);
            let turn = [session, 1, 2, 3];
            let carried =
                state.lease_booked_with(&config, on_prefill, said, &id, &turn, 32, now, false);
            assert_eq!(carried.asked.is_some(), session == 0);
        }
        let gaps = &state.workers[P].gaps;
        assert_eq!((gaps.asked.len(), gaps.seen.len()), (MAX_LEASES, 0));
        assert!(!gaps.asked.contains_key("s0") && gaps.asked.contains_key("s1"));
        assert_eq!(
            (state.leases.len(), state.leased.withheld),
            (1, MAX_LEASES as u64)
        );
        // And no more gaps than the lease time rule keeps.
        for turn in 1..=100u64 {
            let now = start + secs(10 * turn);
            let said = words("s1", CONTINUES, None);
            state.lease_booked_with(
                &config,
                on_prefill,
                said,
                "r",
                &[1, 1, 2, 3],
                32,
                now,
                false,
            );
        }
        assert_eq!(state.workers[P].gaps.seen.len(), LEASE_GAPS);
        // The rule keeps nothing of what the other rule keeps.
        assert!(state.arrived.is_empty());
        let requests = &state.workers[P].requests;
        assert!(requests.open.is_empty() && requests.ended.is_empty());
    }

    #[test]
    fn the_two_rules_decide_differently_on_the_same_bookings() {
        // A host tier of eight blocks; sessions 1 and 2 hold four each. For every booking
        // the lease actions it carries, through the bookings as the router makes them.
        let run = |rule: &str, turn: Vec<u64>| {
            let shared = unseen(rooming(rule, 8, |_| {}));
            hop(&shared, "a1", ("s1", CONTINUES), prompt(1, 4));
            hop(&shared, "a2", ("s2", CONTINUES), prompt(2, 4));
            let (on_prefill, on_decode) = hop(&shared, "b1", ("s1", CONTINUES), turn);
            let later = carrier(&shared, "o");
            (on_prefill, on_decode, later, leases(&shared))
        };
        let none = Vec::new;
        // Session 1's next turn rewrote its prompt from the third block on. By worth,
        // the session's own lease is not counted, since the request asks for that very
        // lease: the four blocks fit beside session 2's. By the book, the tier still
        // holds the old prompt beside the new one: ten blocks, and the request goes
        // without `cpu.retain`.
        let rewritten = vec![1000, 1001, 7002, 7003];
        let by_worth = run("worth", rewritten.clone());
        assert_eq!(by_worth.0, vec![retain("s1")]);
        let by_book = run("book", rewritten);
        assert_eq!(by_book.0, none());
        // Its next turn goes on from its prompt with one block more: nine blocks by
        // either count, and the request goes without by both. By worth the session's
        // lease gives way after that request's hop, and the next request on the prefill
        // worker carries its release. By the book the lease is left as it is.
        let longer = prompt(1, 5);
        let by_worth = run("worth", longer.clone());
        assert_eq!(
            (&by_worth.0, &by_worth.1, &by_worth.2),
            (&none(), &none(), &vec![release("s1")])
        );
        assert_eq!(by_worth.3, vec![("s2".to_string(), P, 4, false, None)]);
        let by_book = run("book", longer);
        assert_eq!(
            (&by_book.0, &by_book.1, &by_book.2),
            (&none(), &none(), &none())
        );
        let both = vec![
            ("s1".to_string(), P, 4, false, None),
            ("s2".to_string(), P, 4, false, None),
        ];
        assert_eq!(by_book.3, both);
    }

    const BY_BOOK: &str = "
        0 p a1 s1 f 100,101,102,103 = retain
        1000 p a2 s2 f 200,201,202,203 = retain
        2000 h a1 s1 f 100,101,102,103
        2000 p a3 s3 f 300,301,302,303 = retain
        3000 h a2 s2 f 200,201,202,203
        4000 h a3 s3 f 300,301,302,303
        5000 a a4 - - 400,401,402,403
        6000 p a4 s4 f 400,401,402,403 = withheld
        8000 h a4 s4 f 400,401,402,403
        10000 p b1-1 s1 f 100,101,102,103 = retain
        11000 p b2-1 s2 f 200,201,202,203 = retain
        12000 h b1-1 s1 f 100,101,102,103
        12000 p b3-1 s3 f 300,301,302,303 = retain
        13000 h b2-1 s2 f 200,201,202,203
        14000 h b3-1 s3 f 300,301,302,303
        20000 p b1-2 s1 f 100,101,102,103 = retain
        21000 p b2-2 s2 f 200,201,202,203 = retain
        22000 h b1-2 s1 f 100,101,102,103
        22000 p b3-2 s3 f 300,301,302,303 = retain
        23000 h b2-2 s2 f 200,201,202,203
        24000 h b3-2 s3 f 300,301,302,303
        30000 p b1-3 s1 f 100,101,102,103 = retain
        31000 p b2-3 s2 f 200,201,202,203 = retain
        32000 h b1-3 s1 f 100,101,102,103
        33000 h b2-3 s2 f 200,201,202,203
        40000 p b1-4 s1 f 100,101,102,103 = retain
        41000 p b2-4 s2 f 200,201,202,203 = retain
        42000 h b1-4 s1 f 100,101,102,103
        43000 h b2-4 s2 f 200,201,202,203
        50000 p b1-5 s1 f 100,101,102,103 = retain
        51000 p b2-5 s2 f 200,201,202,203 = retain
        52000 h b1-5 s1 f 100,101,102,103
        53000 h b2-5 s2 f 200,201,202,203
        60000 p b1-6 s1 f 100,101,102,103 = retain
        61000 p b2-6 s2 f 200,201,202,203 = retain
        62000 h b1-6 s1 f 100,101,102,103
        63000 h b2-6 s2 f 200,201,202,203
        70000 p b1-7 s1 f 100,101,102,103 = retain
        71000 p b2-7 s2 f 200,201,202,203 = retain
        72000 h b1-7 s1 f 100,101,102,103
        73000 h b2-7 s2 f 200,201,202,203
        80000 p b1-8 s1 f 100,101,102,103 = retain
        81000 p b2-8 s2 f 200,201,202,203 = retain
        82000 h b1-8 s1 f 100,101,102,103
        83000 h b2-8 s2 f 200,201,202,203
        90000 p b1-9 s1 f 100,101,102,103 = retain
        91000 p b2-9 s2 f 200,201,202,203 = retain
        92000 h b1-9 s1 f 100,101,102,103
        93000 h b2-9 s2 f 200,201,202,203
        95000 p b4 s4 f 400,401,402,403 = release s3 away, retain
        97000 h b4 s4 f 400,401,402,403
        100000 p b1-10 s1 f 100,101,102,103 = retain
        101000 p b2-10 s2 f 200,201,202,203 = retain
        102000 h b1-10 s1 f 100,101,102,103
        103000 h b2-10 s2 f 200,201,202,203
        105000 p c3 s3 f 300,301,302,303 = withheld
        107000 h c3 s3 f 300,301,302,303
        110000 p b1-11 s1 f 100,101,102,103 = retain
        111000 p b2-11 s2 f 200,201,202,203 = retain
        112000 h b1-11 s1 f 100,101,102,103
        113000 h b2-11 s2 f 200,201,202,203
        115000 p c4 s4 f 400,401,450,451 = withheld
        116000 d t4 s4 t 400,401,402,403,404
        117000 h c4 s4 f 400,401,450,451
        120000 p b1-12 s1 f 100,101,102,103 = retain
        121000 p b2-12 s2 f 200,201,202,203 = retain
        122000 h b1-12 s1 f 100,101,102,103
        123000 h b2-12 s2 f 200,201,202,203
        130000 p b1-13 s1 f 100,101,102,103 = retain
        131000 p b2-13 s2 f 200,201,202,203 = retain
        132000 h b1-13 s1 f 100,101,102,103
        133000 h b2-13 s2 f 200,201,202,203
        135000 p a5 s5 f 500,501,502,503,504,505,506,507,508,509,510,511 = release s4 away, withheld
        137000 h a5 s5 f 500,501,502,503,504,505,506,507,508,509,510,511
        141000 p n2 s2 - 200,201,202,203,204
        142000 p f1 s1 f 100,101,102,103 = retain
        180000 p a6 s6 f 600,601,602,603,604,605,606,607 = withheld
        181000 h f1 s1 f 100,101,102,103
        182000 h a6 s6 f 600,601,602,603,604,605,606,607
        182000 h n2 s2 - 200,201,202,203,204
        183000 p g2 s2 f 200,201,202,203,204 = retain
        185000 h g2 s2 f 200,201,202,203,204
        186000 p w2 s2 t 200,201,202,203,204,205
        188000 h w2 s2 t 200,201,202,203,204,205
        190000 p b6 s6 f 600,601,602,603,604,605,606,607 = release s2 ended, retain
        192000 h b6 s6 f 600,601,602,603,604,605,606,607
        193000 d z0 - - 9201
        194000 d y9 s9 - 900,901,902,903
        195000 d k1 s1 - 100,101,9301
        196000 d m1 s1 - 100,101,102,103,104
        197000 d p1 s1 f 100,101,102,103,104,105
        240000 p a7 s7 f 700,701,702,703 = release s6 away, retain
        242000 h a7 s7 f 700,701,702,703
        800000 p o1 - - 9101,9102
        802000 h o1 - - 9101,9102
        810000 p a11 s11 f 1100 = retain
        811000 p a12 s12 f 1101 = retain
        812000 h a11 s11 f 1100
        812000 p a13 s13 f 1102 = retain
        813000 h a12 s12 f 1101
        813000 p a14 s14 f 1103 = retain
        814000 h a13 s13 f 1102
        814000 p a15 s15 f 1104 = retain
        815000 h a14 s14 f 1103
        815000 p a16 s16 f 1105 = retain
        816000 h a15 s15 f 1104
        816000 p a17 s17 f 1106 = retain
        817000 h a16 s16 f 1105
        817000 p a18 s18 f 1107 = retain
        818000 h a17 s17 f 1106
        818000 p a19 s19 f 1108 = retain
        819000 h a18 s18 f 1107
        819000 p a20 s20 f 1109 = retain
        820000 h a19 s19 f 1108
        820000 d z11 s11 t 1100,77
        821000 h a20 s20 f 1109
        821000 d z12 s12 t 1101,77
        822000 d z13 s13 t 1102,77
        823000 d z14 s14 t 1103,77
        824000 d z15 s15 t 1104,77
        825000 d z16 s16 t 1105,77
        826000 d z17 s17 t 1106,77
        827000 d z18 s18 t 1107,77
        828000 d z19 s19 t 1108,77
        900000 p a21 s21 f 2100,2101,2102,2103,2104,2105,2106,2107,2108,2109,2110,2111 = release s11 ended, release s12 ended, release s13 ended, release s14 ended, release s15 ended, release s16 ended, release s17 ended, release s18 ended, withheld
        902000 h a21 s21 f 2100,2101,2102,2103,2104,2105,2106,2107,2108,2109,2110,2111
        905000 p b21 s21 f 2100,2101,2102,2103,2104,2105,2106,2107,2108,2109,2110,2111 = release s19 ended, release s20 away, retain
        907000 h b21 s21 f 2100,2101,2102,2103,2104,2105,2106,2107,2108,2109,2110,2111
        1300000 p x30-0 s30 f 3000,3001,3002,3003,3004,3005 = retain
        1301000 p x31-0 s31 f 3100,3101,3102,3103,3104,3105 = retain
        1302000 h x30-0 s30 f 3000,3001,3002,3003,3004,3005
        1303000 h x31-0 s31 f 3100,3101,3102,3103,3104,3105
        1620000 p x30-1 s30 f 3000,3001,3002,3003,3004,3005 = retain
        1621000 p x31-1 s31 f 3100,3101,3102,3103,3104,3105 = retain
        1622000 h x30-1 s30 f 3000,3001,3002,3003,3004,3005
        1623000 h x31-1 s31 f 3100,3101,3102,3103,3104,3105
        1940000 p x30-2 s30 f 3000,3001,3002,3003,3004,3005 = retain
        1941000 p x31-2 s31 f 3100,3101,3102,3103,3104,3105 = retain
        1942000 h x30-2 s30 f 3000,3001,3002,3003,3004,3005
        1943000 h x31-2 s31 f 3100,3101,3102,3103,3104,3105
        2260000 p x30-3 s30 f 3000,3001,3002,3003,3004,3005 = retain
        2261000 p x31-3 s31 f 3100,3101,3102,3103,3104,3105 = retain
        2262000 h x30-3 s30 f 3000,3001,3002,3003,3004,3005
        2263000 h x31-3 s31 f 3100,3101,3102,3103,3104,3105
        2580000 p x30-4 s30 f 3000,3001,3002,3003,3004,3005 = retain
        2581000 p x31-4 s31 f 3100,3101,3102,3103,3104,3105 = retain
        2582000 h x30-4 s30 f 3000,3001,3002,3003,3004,3005
        2583000 h x31-4 s31 f 3100,3101,3102,3103,3104,3105
        2590000 p a32 s32 f 3200,3201,3202,3203,3204,3205,3206,3207,3208,3209,3210,3211 = retain
        2592000 h a32 s32 f 3200,3201,3202,3203,3204,3205,3206,3207,3208,3209,3210,3211
    ";

    #[test]
    fn the_plugin_keeps_the_room_book_as_the_reference_does() {
        // A sequence made to pass through every branch of the reference's rule, on a host
        // tier of twelve blocks with leases of `secs(300)`.
        let events = recorded(BY_BOOK);
        let config = rooming("book", 12, |_| {});
        assert_eq!(differing(&config, &events), Vec::<String>::new());
        // The sequence does decide something: these are in it.
        assert_eq!(events.len(), 150);
        assert!(decisions(&events, "withheld") >= 4);
        assert_eq!(decisions(&events, "release s3 away, retain"), 1);
        assert_eq!(decisions(&events, "release s4 away, withheld"), 1);
        let both = "release s19 ended, release s20 away, retain";
        assert_eq!(decisions(&events, both), 1);
        // Under the other word, and under none, the plugin decides otherwise on it, as it
        // does under this word on the other rule's sequence.
        assert!(!differing(&rooming("worth", 12, |_| {}), &events).is_empty());
        assert!(!differing(&leasing(1, |_| {}), &events).is_empty());
        assert!(!differing(&config, &recorded(BY_WORTH)).is_empty());
    }
}
