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
//! The plugin follows every worker's vLLM KV-event stream, because the router's index keeps
//! no engine hashes and drops KVCR-owned blocks. Events are also its only evidence that a move
//! or a prefetch finished.
//!
//! Every booking logs one `plan` line: what the booked worker holds of the prompt in each
//! tier, the peer and what it holds, what the fetch names and adds, or why there is no fetch.
//! The `inventory` line every 30 s ends with the direct sends taken and refused and with how
//! long moves, prefetches and invalidations took from being named to being confirmed.
//!
//! Scope of this proof of concept: one model per frontend, DP rank 0, plain-text prompts.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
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
/// went to. The two events come from two workers' streams, so the second can lag the first.
/// A block the source had lost before it was asked never shows, and is forgotten after this.
const LANDING_TIMEOUT: Duration = Duration::from_secs(5);
/// With `prefetch_booked`: how long a request may take from its prefill booking to its decode
/// booking and still be sent for and kept. Far longer than a hop is expected to take.
const HOP_TIMEOUT: Duration = Duration::from_secs(600);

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
        let waited = waited.as_millis() as u64;
        wait.blocks += 1;
        wait.total_ms += waited;
        wait.max_ms = wait.max_ms.max(waited);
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
}

#[derive(Default)]
struct Worker {
    /// Where this worker holds each block, by the engine's hash.
    held: HashMap<u64, u8>,
    /// Blocks in its KVCR pool.
    pool: usize,
    /// Next event sequence number; `None` until the first batch arrives.
    cursor: Option<u64>,
    /// The router's ID for this worker, learned from its first booking.
    router_id: Option<u64>,
    /// With `direct`: its socket takes no envelope. The sender has not seen it connected yet,
    /// or it had no connection or too many envelopes waiting when the sender last looked, or
    /// it refused the last envelope. Nothing is moved or prefetched to such a worker.
    refusing: bool,
}

/// When a booked request's prompt last covered a block, and where the block sits in it.
#[derive(Clone, Copy)]
struct Meta {
    last_use: Instant,
    depth: u32,
    /// The first block of that prompt, which stands for the session.
    root: u64,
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

/// Actions for blocks other than the carrying request's: what to send, the pool the blocks go
/// to, and the blocks.
type Transfers = Vec<(Kind, usize, Vec<u64>)>;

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
            landing: HashMap::new(),
            homes: HashMap::new(),
            parents: HashMap::new(),
            messages: 0,
            sender: None,
            counters: Counters::default(),
        }
    }

    fn store(&mut self, worker: usize, hashes: &[u64], tier: u8, now: Instant) {
        for &hash in hashes {
            let state = &mut self.workers[worker];
            let held = state.held.entry(hash).or_insert(0);
            let new_in_pool = tier & POOL != 0 && *held & POOL == 0;
            *held |= tier;
            if !new_in_pool {
                continue;
            }
            state.pool += 1;
            // A moved block that its source had dropped has now arrived.
            if self.landing.get(&hash).is_some_and(|(to, _)| *to == worker) {
                self.landing.remove(&hash);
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
                };
            }
            block = *parent;
        }
        Meta {
            last_use: now,
            depth: 0,
            root: hash,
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
            }
        }
    }

    /// Forget `tiers` of one worker: its engine cleared them, or its event stream skipped.
    /// Forgetting is the safe direction, because an unknown block is named in nothing.
    fn clear(&mut self, worker: usize, tiers: u8) {
        let state = &mut self.workers[worker];
        state.held.retain(|_, held| {
            *held &= !tiers;
            *held != 0
        });
        state.pool = state.held.values().filter(|&&held| held & POOL != 0).count();
        if tiers & POOL != 0 {
            self.transfers
                .retain(|_, transfer| transfer.from != worker && transfer.to != worker);
            self.landing.retain(|_, (to, _)| *to != worker);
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
        let landing = timeout.min(LANDING_TIMEOUT);
        self.landing
            .retain(|_, (_, at)| now.saturating_duration_since(*at) < landing);
        let ttl = Duration::from_millis(config.waiting_ttl_ms);
        while self
            .waiting
            .front()
            .is_some_and(|waiting| now.duration_since(waiting.at) >= ttl)
        {
            self.waiting.pop_front();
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

    /// A booked request's prompt covers `chain` now.
    fn touch(&mut self, chain: &[u64], now: Instant) {
        for (depth, &hash) in chain.iter().enumerate() {
            self.meta.insert(
                hash,
                Meta {
                    last_use: now,
                    depth: depth as u32,
                    root: chain[0],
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
        config.workers[worker]
            .pool_blocks
            .saturating_sub(self.workers[worker].pool + incoming + landing)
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
        if config.prefetch || config.pool_headroom_blocks > 0 {
            self.make_room(config, worker, &mut budget, now, &mut transfers);
        }
        if config.prefetch {
            self.prefetches(config, worker, &mut budget, now, &mut transfers);
        }
        if config.spill {
            self.spill(config, worker, &mut budget, now, &mut transfers);
        }
        transfers
    }

    /// The prefill pool that prefetched prefixes go to: with several, the one with the most
    /// free room, and the first of equals. Not one whose worker takes no envelope.
    fn prefetch_target(&self, config: &Config) -> Option<usize> {
        (0..self.workers.len())
            .filter(|&worker| {
                config.workers[worker].role == Role::Prefill
                    && config.workers[worker].pool_blocks > 0
                    && !self.workers[worker].refusing
            })
            .max_by_key(|&worker| (self.room(config, worker), Reverse(worker)))
    }

    /// Blocks in `source`'s pool that requests waiting for their prefill hop will need on a
    /// prefill worker, oldest request first and in prompt order, as far as the target pool has
    /// free slots. With `prefetch_queue_order` the request with the fewest tokens to compute
    /// comes first, as in a shortest-first router queue. With `prefetch_booked`, before them
    /// what the requests already booked on a prefill worker need in that worker's pool, in
    /// the order they were booked: its engine runs them in that order, ahead of any request
    /// that still waits. The pools are sent for in the order their first block was picked.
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
        // Each prefix in the order it is served, with the pool it goes to and, for a booked
        // request, the prefill worker it runs on.
        let mut prefixes: Vec<(usize, Option<usize>, &[u64])> = Vec::new();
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
                    prefixes.push((worker, Some(worker), &hop.chain));
                }
            }
        }
        if let Some(target) = self.prefetch_target(config) {
            let mut waiting: Vec<&Waiting> = self.waiting.iter().collect();
            if config.prefetch_queue_order {
                // Requests that cost the same stay in the order they arrived, as in the queue.
                waiting.sort_by_key(|waiting| waiting.cost);
            }
            let waiting = waiting.into_iter();
            prefixes.extend(waiting.map(|waiting| (target, None, waiting.chain.as_slice())));
        }
        // Only into free slots: KVCR would make room by dropping the oldest prefix there, and
        // what leaves that pool is decided in `make_room`.
        let mut rooms: HashMap<usize, usize> = HashMap::new();
        let mut left = self.allowance(config, *budget);
        // The blocks for each pool, the pools in the order they were first picked for. One
        // action names blocks for one pool, so with several pools the actions may run out
        // before the blocks do: a block is picked only if an action is left to name it in,
        // or a later prefix would be sent for in the place of an earlier one.
        let mut picked: Vec<(usize, Vec<u64>)> = Vec::new();
        let mut spare = *budget;
        let mut seen = HashSet::new();
        for (target, booked_on, chain) in prefixes {
            // A waiting request may run on any prefill worker.
            let runs_on = match &booked_on {
                Some(worker) => std::slice::from_ref(worker),
                None => prefills.as_slice(),
            };
            let room = rooms
                .entry(target)
                .or_insert_with(|| self.room(config, target));
            for hash in chain {
                if left == 0 || *room == 0 {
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
                    let at = picked.iter().position(|(pool, _)| *pool == target);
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
                        None => picked.push((target, vec![*hash])),
                    }
                    left -= 1;
                    *room -= 1;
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
        let kind = match config.prefetch_moves {
            true => Kind::Move,
            false => Kind::Prefetch,
        };
        for (target, hashes) in picked {
            self.send(config, (kind, source, target), hashes, budget, now, actions);
        }
    }

    /// Blocks to drop from the prefill worker's pool so that the prefixes of waiting requests
    /// fit and `pool_headroom_blocks` stay free: the ones no waiting or running request needs,
    /// oldest first. With `prefetch_booked` the prefixes of the requests booked on this worker
    /// are made room for as well.
    fn make_room(
        &mut self,
        config: &Config,
        worker: usize,
        budget: &mut usize,
        now: Instant,
        actions: &mut Transfers,
    ) {
        if config.workers[worker].role != Role::Prefill || config.workers[worker].pool_blocks == 0 {
            return;
        }
        // Waiting prefixes go to one prefill pool, so only that one makes room for them; any
        // prefill pool keeps its headroom.
        let target = self.prefetch_target(config) == Some(worker);
        let needed = self.needed();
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
        let wanted = wanted.len();
        // With `direct` this runs every round, not once per prefill booking, and the events
        // that confirm an invalidation come only with the prefill engine's next step. Until
        // then the blocks already being dropped here count as the room they will make, or
        // every round would name as many victims again.
        let freeing = match config.direct {
            true => self
                .transfers
                .values()
                .filter(|transfer| transfer.kind == Kind::Invalidate && transfer.from == worker)
                .count(),
            false => 0,
        };
        let short = (wanted + config.pool_headroom_blocks)
            .saturating_sub(self.room(config, worker) + freeing);
        let limit = short.min(self.allowance(config, *budget));
        if limit == 0 {
            return;
        }
        let mut victims: Vec<(Instant, u64)> = self.workers[worker]
            .held
            .iter()
            .filter(|&(hash, &held)| {
                held & POOL != 0 && !needed.contains(hash) && !self.transfers.contains_key(hash)
            })
            .filter_map(|(hash, _)| Some((self.meta.get(hash)?.last_use, *hash)))
            .collect();
        victims.sort_unstable();
        let dropped: Vec<u64> = victims.into_iter().take(limit).map(|(_, hash)| hash).collect();
        self.send(
            config,
            (Kind::Invalidate, worker, worker),
            dropped,
            budget,
            now,
            actions,
        );
    }

    /// The blocks a tight pool gives up, coldest first and within a prompt the tail before
    /// the head, each with the pool it goes to.
    fn spill(
        &mut self,
        config: &Config,
        source: usize,
        budget: &mut usize,
        now: Instant,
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
        let leaving = self
            .transfers
            .values()
            .filter(|transfer| transfer.kind == Kind::Move && transfer.from == source)
            .count();
        let occupancy = self.workers[source].pool.saturating_sub(leaving);
        let high = (config.high_watermark * capacity as f64) as usize;
        let low = (config.low_watermark * capacity as f64) as usize;
        if occupancy < high {
            return;
        }
        if config.spill_whole_prompts {
            return self.spill_prompts(config, source, occupancy - low, budget, now, actions);
        }
        let limit = (occupancy - low).min(self.allowance(config, *budget));
        let min_idle = Duration::from_millis(config.min_idle_ms);
        // A waiting request's prefix stays where a prefetch or a fetch can find it.
        let needed = self.needed();
        let mut victims: Vec<(Instant, Reverse<u32>, u64)> = self.workers[source]
            .held
            .iter()
            .filter(|&(hash, &held)| {
                held & POOL != 0 && !self.transfers.contains_key(hash) && !needed.contains(hash)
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
    /// stay at or below its low watermark.
    fn spill_prompts(
        &mut self,
        config: &Config,
        source: usize,
        excess: usize,
        budget: &mut usize,
        now: Instant,
        actions: &mut Transfers,
    ) {
        let min_idle = Duration::from_millis(config.min_idle_ms);
        let needed = self.needed();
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
            // A waiting or running request needs it, or part of it is on its way already.
            prompt.1 |= needed.contains(hash) || self.transfers.contains_key(hash);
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
        format!(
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
    /// The actions a booking carries: at most one fetch for the request itself, then prefetches
    /// and moves of other requests' blocks out of the booked worker's pool. With `direct` it
    /// carries the fetch alone.
    fn actions(
        &self,
        booked_on: Option<&str>,
        router_id: u64,
        request_id: &str,
        prompt: impl IntoIterator<Item = u64>,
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
        let (plan, summary) = {
            let mut state = self.state.lock();
            state.expire(config, now);
            state.workers[worker].router_id = Some(router_id);
            let chain = state.chain(config, prompt.iter().copied());
            state.touch(&chain, now);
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
                Role::Decode => handoff = state.hop_finished(request_id),
            }
            if !handoff {
                state.counters.bookings += 1;
            }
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
            (plan, (!transfers.is_empty()).then(|| state.summary(config)))
        };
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
    fn round(
        &self,
        stamp: u64,
        send: &mut dyn FnMut(usize, &[u8]) -> bool,
    ) -> Vec<(usize, Transfers)> {
        let config = &self.config;
        let mut sent = Vec::new();
        for worker in 0..config.workers.len() {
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
            let summary = shared.state.lock().summary(&shared.config);
            tracing::info!(%summary, "kvcr-peer-fetch inventory");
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
                let mut state = shared.state.lock();
                state.clear(worker, GPU | HOST | POOL);
                state.counters.stream_resets += 1;
                continue;
            }
        };
        // One inventory per worker: other DP ranks publish on their own endpoints.
        if batch.data_parallel_rank.unwrap_or(0) != 0 {
            continue;
        }
        let now = Instant::now();
        let mut state = shared.state.lock();
        if let Some(expected) = state.workers[worker].cursor
            && seq != expected
        {
            tracing::warn!(
                worker = %name,
                expected,
                seq,
                "kvcr-peer-fetch KV event stream skipped; resetting that worker's inventory"
            );
            state.clear(worker, GPU | HOST | POOL);
            state.counters.stream_resets += 1;
        }
        if state.workers[worker].cursor.is_none() && seq != 0 {
            // Blocks stored before this batch are unknown, so they are named in nothing.
            tracing::warn!(
                worker = %name,
                seq,
                "kvcr-peer-fetch joined a KV event stream late; its inventory starts incomplete"
            );
            state.counters.late_joins += 1;
        }
        state.workers[worker].cursor = Some(seq + 1);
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
    Ok(shared)
}

/// After worker selection, hand the booked request its actions.
struct PeerFetch(Arc<Shared>);

impl HintPolicy for PeerFetch {
    fn build_hints(&self, context: &HintContext<'_>) -> Result<Vec<KvHintAction>, HintPolicyError> {
        Ok(self.0.actions(
            context.worker_control_endpoint(),
            context.worker().worker_id,
            context.request_id(),
            context.routing_hashes().iter().map(|hash| hash.0),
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
}
