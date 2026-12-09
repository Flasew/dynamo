// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Use a decode worker's spare KVCR memory as overflow for a prefill worker's KV cache.
//!
//! One admission-control plugin, registered under [`TYPE`] as a request classifier and as a hint
//! policy. The classifier owns the policy and its state. The hint policy is how its decisions
//! leave the router: it runs after worker selection, for the prefill worker a request was just
//! booked on, and its actions ride on that request.
//!
//! The policy, per prefill booking:
//!
//! - **Spill.** When prefill's KVCR pool is at or above `high_watermark`, name its
//!   least-recently-requested blocks in `kv.move` actions addressed to decode, enough to bring the
//!   pool back to `low_watermark`. Occupancy counts the blocks booked requests are about to add,
//!   so room is made before KVCR has to evict, which would drop a block instead of moving it. A
//!   block is recent when a booked request's prompt covered it, so a prefix many sessions share
//!   stays where it is. Blocks a request still in its prefill hop needs are never named. A block
//!   decode already holds costs no transfer: KVCR only releases prefill's copy. Other blocks are
//!   limited by decode's free room.
//! - **Read back.** When decode holds part of the booked request's prefix, or a move is taking
//!   part of it there, attach a `kv.fetch` naming decode and those blocks. The engine fetches the
//!   ones it lacks when it looks them up.
//!
//! The router's own index does not hold KVCR-owned blocks without the state agent, so the plugin
//! follows both workers' vLLM KV-event streams itself. Events are also its only evidence that a
//! move finished: KVCR sends the router no receipt.
//!
//! Scope of this proof of concept: one prefill pool and one decode pool, named in the classifier's
//! parameters, one model per frontend, DP rank 0, plain-text prompts.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock, Weak};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use dynamo_kv_router::plugins::experimental::hint_policy::{
    HintContext, HintHost, HintPolicy, HintPolicyConstructor, HintPolicyError, KvHintAction,
};
use dynamo_kv_router::plugins::experimental::kv_events::{
    KvCacheSpecKind, Locality, RawKvEvent, compute_block_hash_for_seq, decode_event_batch,
};
use dynamo_kv_router::plugins::request_classifier::*;
use parking_lot::Mutex;
use serde::Deserialize;

/// Type name of both halves: `request_classifier.type` and a prefill role's `hints[].type`.
pub const TYPE: &str = "kvcr-decode-spill";

const PREFILL: usize = 0;
const DECODE: usize = 1;
const ROLES: [&str; 2] = ["prefill", "decode"];
/// How long an observer waits for an event before checking that the plugin is still installed.
const POLL_MS: i64 = 250;
/// Forget blocks neither pool holds once this many are tracked.
const FORGET_ABOVE_BLOCKS: usize = 1 << 20;

/// One worker's KVCR pool, as the launcher configured it.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PoolConfig {
    /// KVCR control endpoint, exactly as the worker advertises it to the router.
    control: String,
    /// vLLM KV-event publisher endpoint and topic.
    events: String,
    topic: String,
    /// Slots in the KVCR-owned pool (`secondary_g2_slots`).
    capacity_blocks: usize,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Mode {
    /// Move under pressure and read back.
    Spill,
    /// Read back what decode already holds; never move. The control that isolates what moves add.
    Readback,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    /// Tokens per KV block. The engine's offload chunk must be one block of this size.
    block_size: usize,
    prefill: PoolConfig,
    decode: PoolConfig,
    #[serde(default = "default_mode")]
    mode: Mode,
    /// Prefill pool occupancy at which spilling starts, and the occupancy it spills down to.
    #[serde(default = "default_high_watermark")]
    high_watermark: f64,
    #[serde(default = "default_low_watermark")]
    low_watermark: f64,
    /// Share of decode's pool that moved blocks may fill. Blocks decode already holds are free.
    #[serde(default = "default_decode_fill_limit")]
    decode_fill_limit: f64,
    #[serde(default = "default_max_blocks_per_action")]
    max_blocks_per_action: usize,
    #[serde(default = "default_max_actions_per_booking")]
    max_actions_per_booking: usize,
    /// Blocks named in moves that prefill has not yet reported gone.
    #[serde(default = "default_max_inflight_blocks")]
    max_inflight_blocks: usize,
    /// A block is movable once no booking has covered it for this long.
    #[serde(default = "default_min_idle_ms")]
    min_idle_ms: u64,
    /// A block decode does not hold is movable only once it has been idle this long, when that
    /// is longer than `min_idle_ms`. A decode worker that writes handed-off prompts into its own
    /// pool has a copy seconds after the handoff, and the move then needs no transfer.
    #[serde(default)]
    payload_min_idle_ms: u64,
    /// After this long an unconfirmed move is forgotten and its blocks can be named again.
    #[serde(default = "default_move_timeout_ms")]
    move_timeout_ms: u64,
    /// A request holds its prefix on prefill until its decode hop is dispatched, or this long.
    #[serde(default = "default_pin_ttl_ms")]
    pin_ttl_ms: u64,
    /// Blocks a fetch must add beyond prefill's pool before it is worth attaching.
    #[serde(default = "default_min_readback_blocks")]
    min_readback_blocks: usize,
    /// Prompt blocks matched per booking.
    #[serde(default = "default_max_prefix_blocks")]
    max_prefix_blocks: usize,
}

fn default_mode() -> Mode {
    Mode::Spill
}
fn default_high_watermark() -> f64 {
    0.85
}
fn default_low_watermark() -> f64 {
    0.70
}
fn default_decode_fill_limit() -> f64 {
    0.90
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
fn default_min_idle_ms() -> u64 {
    1_000
}
fn default_move_timeout_ms() -> u64 {
    30_000
}
fn default_pin_ttl_ms() -> u64 {
    60_000
}
fn default_min_readback_blocks() -> usize {
    1
}
fn default_max_prefix_blocks() -> usize {
    8_192
}

impl Config {
    fn validate(&self) -> Result<(), String> {
        let pools = [&self.prefill, &self.decode];
        if self.block_size == 0 {
            return Err("block_size must be positive".into());
        }
        if pools.iter().any(|pool| {
            pool.capacity_blocks == 0
                || pool.topic.is_empty()
                || !pool.control.starts_with("tcp://")
                || !pool.events.starts_with("tcp://")
        }) {
            return Err(
                "each pool needs tcp:// control and events endpoints, a topic and capacity_blocks"
                    .into(),
            );
        }
        if self.prefill.control == self.decode.control || self.prefill.events == self.decode.events
        {
            return Err("prefill and decode must name different endpoints".into());
        }
        if !(0.0 < self.low_watermark
            && self.low_watermark < self.high_watermark
            && self.high_watermark <= 1.0)
        {
            return Err("need 0 < low_watermark < high_watermark <= 1".into());
        }
        if !(0.0 < self.decode_fill_limit && self.decode_fill_limit <= 1.0) {
            return Err("decode_fill_limit must be in (0, 1]".into());
        }
        // One fetch plus the moves must fit a hint, which carries at most 32 actions.
        if self.max_blocks_per_action == 0 || !(1..=16).contains(&self.max_actions_per_booking) {
            return Err(
                "max_blocks_per_action must be positive and max_actions_per_booking 1..=16".into(),
            );
        }
        if self.max_inflight_blocks == 0 || self.max_prefix_blocks == 0 {
            return Err("max_inflight_blocks and max_prefix_blocks must be positive".into());
        }
        Ok(())
    }

    fn pool(&self, role: usize) -> &PoolConfig {
        [&self.prefill, &self.decode][role]
    }

    fn blocks_at(&self, share: f64, role: usize) -> usize {
        (share * self.pool(role).capacity_blocks as f64) as usize
    }
}

/// What the router knows about one block, keyed by the engine's hash.
struct Block {
    /// `(parent engine hash, token-block hash)`: where the block sits under its parent. `None`
    /// for a block seen only as a placeholder, such as one that arrived through a move.
    edge: Option<(Option<u64>, u64)>,
    /// Blocks before it in its prompt.
    depth: u32,
    /// When a booked request's prompt last covered it, or when a pool first stored it.
    last_use: Instant,
}

#[derive(Default)]
struct Pool {
    /// Engine hashes of the blocks in the KVCR-owned pool.
    resident: HashSet<u64>,
    /// Next event sequence number; `None` until the first batch arrives.
    cursor: Option<u64>,
}

#[derive(Default)]
struct Counters {
    bookings: u64,
    fetch_hints: u64,
    fetch_blocks: u64,
    move_hints: u64,
    moved_blocks: u64,
    moved_duplicates: u64,
    confirmed_blocks: u64,
    expired_blocks: u64,
    stream_resets: u64,
    /// Event streams joined after their first batch: that pool's inventory starts incomplete.
    late_joins: u64,
}

/// The actions one booking carries, as engine hashes.
#[derive(Debug, Default, PartialEq, Eq)]
struct Booking {
    /// Blocks of the request's prefix that decode holds or is receiving, in prompt order.
    fetch: Vec<u64>,
    /// One `kv.move` per entry.
    moves: Vec<Vec<u64>>,
}

/// A request booked on prefill whose prefill hop is not known to be over.
struct Booked {
    at: Instant,
    /// Engine hashes of the prefix it needs on prefill.
    chain: Vec<u64>,
    /// Its prompt as token-block hashes, to stamp the whole prefix once it has run.
    prompt: Vec<u64>,
    /// Blocks it is about to add to prefill's pool, by computing them or reading them back.
    incoming: usize,
}

#[derive(Default)]
struct State {
    pools: [Pool; 2],
    /// `(parent engine hash, token-block hash)` to the engine's hash for that block, learned from
    /// self-describing store events of either worker.
    children: HashMap<(Option<u64>, u64), u64>,
    blocks: HashMap<u64, Block>,
    /// Blocks named in a move that prefill has not reported gone, and when they were named.
    moving: HashMap<u64, Instant>,
    /// Booked requests still in their prefill hop.
    booked: HashMap<String, Booked>,
    /// How many booked requests need each block.
    pins: HashMap<u64, u32>,
    /// Blocks the booked requests are about to add to prefill's pool.
    incoming: usize,
    counters: Counters,
}

impl State {
    /// Record an ancestry edge from a self-describing store event.
    fn learn(&mut self, parent: Option<u64>, local: u64, hash: u64, now: Instant) {
        let edge = (parent, local);
        self.children.insert(edge, hash);
        let depth = parent
            .and_then(|parent| self.blocks.get(&parent))
            .map_or(0, |parent| parent.depth + 1);
        self.blocks
            .entry(hash)
            .and_modify(|block| {
                block.edge.get_or_insert(edge);
            })
            .or_insert(Block {
                edge: Some(edge),
                depth,
                last_use: now,
            });
    }

    /// A pool stored `hashes` in KVCR-owned memory.
    fn stored(&mut self, role: usize, hashes: &[u64], now: Instant) {
        for &hash in hashes {
            self.pools[role].resident.insert(hash);
            self.blocks.entry(hash).or_insert(Block {
                edge: None,
                depth: 0,
                last_use: now,
            });
        }
    }

    /// A pool dropped `hashes` from KVCR-owned memory. For prefill this is also the only sign
    /// that a move finished.
    fn removed(&mut self, role: usize, hashes: &[u64]) {
        for hash in hashes {
            self.pools[role].resident.remove(hash);
            if role == PREFILL && self.moving.remove(hash).is_some() {
                self.counters.confirmed_blocks += 1;
            }
        }
    }

    /// A pool's contents are unknown: its engine cleared them, or its event stream skipped.
    /// Forgetting them is the safe direction. An unknown prefill block is not named in a move,
    /// and an unknown decode block is not named in a fetch.
    fn reset(&mut self, role: usize) {
        self.pools[role].resident.clear();
        if role == PREFILL {
            self.moving.clear();
        }
        self.counters.stream_resets += 1;
    }

    /// Bound the ancestry kept for blocks neither pool holds.
    fn forget_unheld(&mut self) {
        if self.blocks.len() <= FORGET_ABOVE_BLOCKS {
            return;
        }
        let (pools, pins, moving) = (&self.pools, &self.pins, &self.moving);
        let children = &mut self.children;
        self.blocks.retain(|hash, block| {
            let keep = pools.iter().any(|pool| pool.resident.contains(hash))
                || pins.contains_key(hash)
                || moving.contains_key(hash);
            if !keep && let Some(edge) = block.edge {
                children.remove(&edge);
            }
            keep
        });
    }

    /// Stop holding a request's prefix on prefill and stop counting what it adds.
    fn unpin(&mut self, request_id: &str) -> Option<Booked> {
        let booked = self.booked.remove(request_id)?;
        self.incoming -= booked.incoming;
        for hash in &booked.chain {
            if let Some(count) = self.pins.get_mut(hash) {
                *count -= 1;
                if *count == 0 {
                    self.pins.remove(hash);
                }
            }
        }
        Some(booked)
    }

    fn pin(&mut self, request_id: &str, booked: Booked) {
        // A retry books the same request again.
        self.unpin(request_id);
        for &hash in &booked.chain {
            *self.pins.entry(hash).or_insert(0) += 1;
        }
        self.incoming += booked.incoming;
        self.booked.insert(request_id.to_owned(), booked);
    }

    /// A request's prefill hop is over. Its whole prefix, with the blocks it added, was used
    /// now: one time for the prompt, as KVCR stamps a sequence when its request finishes.
    fn release(&mut self, config: &Config, request_id: &str, now: Instant) {
        if let Some(booked) = self.unpin(request_id) {
            self.chain(config, booked.prompt, now);
        }
    }

    /// Drop bookkeeping whose completion signal never came.
    fn expire(&mut self, config: &Config, now: Instant) {
        let pin_ttl = Duration::from_millis(config.pin_ttl_ms);
        let stale: Vec<String> = self
            .booked
            .iter()
            .filter(|(_, booked)| now.duration_since(booked.at) >= pin_ttl)
            .map(|(request_id, _)| request_id.clone())
            .collect();
        for request_id in stale {
            self.unpin(&request_id);
        }
        let move_timeout = Duration::from_millis(config.move_timeout_ms);
        let before = self.moving.len();
        self.moving
            .retain(|_, named_at| now.duration_since(*named_at) < move_timeout);
        self.counters.expired_blocks += (before - self.moving.len()) as u64;
    }

    /// The engine hashes of a prompt's leading blocks, as far as their ancestry is known.
    fn chain(
        &mut self,
        config: &Config,
        prompt: impl IntoIterator<Item = u64>,
        now: Instant,
    ) -> Vec<u64> {
        let mut chain = Vec::new();
        let mut parent = None;
        for local in prompt.into_iter().take(config.max_prefix_blocks) {
            let Some(&hash) = self.children.get(&(parent, local)) else {
                break;
            };
            if let Some(block) = self.blocks.get_mut(&hash) {
                block.last_use = now;
                block.depth = chain.len() as u32;
            }
            chain.push(hash);
            parent = Some(hash);
        }
        chain
    }

    /// Decide what a request booked on prefill carries. `prompt` is its root-aligned
    /// token-block hashes and `prompt_blocks` its length in whole blocks.
    fn book(
        &mut self,
        config: &Config,
        request_id: &str,
        prompt: impl IntoIterator<Item = u64>,
        prompt_blocks: usize,
        now: Instant,
    ) -> Booking {
        self.counters.bookings += 1;
        self.expire(config, now);
        // A retry books the same request again; its first booking no longer counts.
        self.unpin(request_id);
        let prompt: Vec<u64> = prompt.into_iter().take(config.max_prefix_blocks).collect();
        let chain = self.chain(config, prompt.iter().copied(), now);

        let prefill = &self.pools[PREFILL].resident;
        let decode = &self.pools[DECODE].resident;
        let moving = &self.moving;
        // What the request adds to prefill's pool: every block it computes or reads back.
        // A block in a move counts as gone: if the request needs it, it reads it back.
        let held = chain
            .iter()
            .filter(|&hash| prefill.contains(hash) && !moving.contains_key(hash))
            .count();
        let incoming = prompt_blocks.max(chain.len()) - held;

        // Read back: name what decode holds and what a move is taking there. The engine asks
        // only for blocks it lacks when it looks them up, so naming one prefill still holds
        // costs nothing, and a block in a move may have left prefill by the time the request
        // runs.
        let named = |hash: &u64| decode.contains(hash) || moving.contains_key(hash);
        // A block in a move is still in prefill's inventory but on its way out.
        let adds =
            |hash: &u64| named(hash) && (!prefill.contains(hash) || moving.contains_key(hash));
        // The engine's lookup stops at the first block neither side holds, so only the blocks
        // before it count.
        let reach = chain
            .iter()
            .take_while(|&hash| prefill.contains(hash) || named(hash))
            .count();
        let added = chain[..reach].iter().filter(|&hash| adds(hash)).count();
        let fetch: Vec<u64> = if added >= config.min_readback_blocks.max(1) {
            self.counters.fetch_hints += 1;
            self.counters.fetch_blocks += added as u64;
            chain[..reach].iter().copied().filter(named).collect()
        } else {
            Vec::new()
        };

        // A request without an ID cannot be released later, so it is counted for this booking
        // only.
        let mut untracked = incoming;
        if !request_id.is_empty() {
            untracked = 0;
            self.pin(
                request_id,
                Booked {
                    at: now,
                    chain,
                    prompt,
                    incoming,
                },
            );
        }
        let moves = if config.mode == Mode::Spill {
            self.spill(config, untracked, now)
        } else {
            Vec::new()
        };
        Booking { fetch, moves }
    }

    /// Choose prefill's least-recently-requested blocks to move, when its pool is tight.
    fn spill(&mut self, config: &Config, untracked: usize, now: Instant) -> Vec<Vec<u64>> {
        // Without a first event from prefill its pool is unknown, not empty.
        if self.pools[PREFILL].cursor.is_none() {
            return Vec::new();
        }
        // Occupancy once the booked requests' blocks have landed. A request whose blocks have
        // landed but whose decode hop is not yet dispatched is counted twice for that moment,
        // which errs toward moving a block rather than letting KVCR drop one.
        let resident = self.pools[PREFILL].resident.len() + self.incoming + untracked;
        let high = (config.high_watermark * config.prefill.capacity_blocks as f64).ceil() as usize;
        if resident < high.max(1) {
            return Vec::new();
        }
        // Blocks already named are on their way out.
        let need = resident
            .saturating_sub(self.moving.len())
            .saturating_sub(config.blocks_at(config.low_watermark, PREFILL));
        let take = need
            .min(config.max_inflight_blocks.saturating_sub(self.moving.len()))
            .min(
                config
                    .max_blocks_per_action
                    .saturating_mul(config.max_actions_per_booking),
            );
        if take == 0 {
            return Vec::new();
        }

        let min_idle = Duration::from_millis(config.min_idle_ms);
        let payload_min_idle = min_idle.max(Duration::from_millis(config.payload_min_idle_ms));
        let decode = &self.pools[DECODE].resident;
        // Oldest use first. Within one prompt the tail goes before its head, as KVCR's own
        // eviction orders them, so what stays on prefill is still a usable prefix.
        let mut victims: Vec<(Instant, Reverse<u32>, u64)> = self.pools[PREFILL]
            .resident
            .iter()
            .filter(|&hash| !self.moving.contains_key(hash) && !self.pins.contains_key(hash))
            .filter_map(|hash| {
                let block = self.blocks.get(hash)?;
                let needed = if decode.contains(hash) {
                    min_idle
                } else {
                    payload_min_idle
                };
                (now.duration_since(block.last_use) >= needed).then_some((
                    block.last_use,
                    Reverse(block.depth),
                    *hash,
                ))
            })
            .collect();
        victims.sort_unstable();

        // A block decode already holds moves without payload and takes no room there. One it
        // lacks is passed over when decode has no room, so that it does not hold back the
        // younger blocks that can still move for free.
        let arriving = self
            .moving
            .keys()
            .filter(|&hash| !decode.contains(hash))
            .count();
        let mut room = config
            .blocks_at(config.decode_fill_limit, DECODE)
            .saturating_sub(decode.len() + arriving);
        let mut chosen = Vec::with_capacity(take.min(victims.len()));
        for (_, _, hash) in victims {
            if chosen.len() == take {
                break;
            }
            if decode.contains(&hash) {
                self.counters.moved_duplicates += 1;
            } else if room > 0 {
                room -= 1;
            } else {
                continue;
            }
            chosen.push(hash);
        }
        for &hash in &chosen {
            self.moving.insert(hash, now);
        }
        self.counters.moved_blocks += chosen.len() as u64;
        let moves: Vec<Vec<u64>> = chosen
            .chunks(config.max_blocks_per_action)
            .map(<[u64]>::to_vec)
            .collect();
        self.counters.move_hints += moves.len() as u64;
        moves
    }

    /// Apply one vLLM KV event from the worker in `role`.
    fn apply(&mut self, config: &Config, role: usize, event: RawKvEvent, now: Instant) {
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
                // arrived through a move is announced without tokens and teaches nothing.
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
                        self.learn(parent, local.0, hash, now);
                        parent = Some(hash);
                    }
                }
                if kvcr_pool(ownership.as_deref(), medium.as_deref()) {
                    self.stored(role, &hashes, now);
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
                    && kvcr_pool(ownership.as_deref(), medium.as_deref())
                {
                    let hashes: Vec<u64> = block_hashes.into_iter().map(|h| h.into_u64()).collect();
                    self.removed(role, &hashes);
                }
            }
            // A clear that names no owner is the engine resetting its own caches; the KVCR pool
            // keeps its blocks.
            RawKvEvent::AllBlocksCleared { ownership } => {
                if ownership.as_deref() == Some("kvcr") {
                    self.reset(role);
                }
            }
            RawKvEvent::Ignored => {}
        }
    }

    fn summary(&self, config: &Config) -> String {
        let c = &self.counters;
        format!(
            "prefill {}/{} decode {}/{} incoming {} moving {} pinned {} bookings {} \
             fetch_hints {} fetch_blocks {} move_hints {} moved_blocks {} duplicates {} \
             confirmed {} expired {} stream_resets {} late_joins {}",
            self.pools[PREFILL].resident.len(),
            config.prefill.capacity_blocks,
            self.pools[DECODE].resident.len(),
            config.decode.capacity_blocks,
            self.incoming,
            self.moving.len(),
            self.pins.len(),
            c.bookings,
            c.fetch_hints,
            c.fetch_blocks,
            c.move_hints,
            c.moved_blocks,
            c.moved_duplicates,
            c.confirmed_blocks,
            c.expired_blocks,
            c.stream_resets,
            c.late_joins,
        )
    }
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

/// vLLM labels a block in KVCR-owned host memory `medium=CPU, ownership=kvcr`. Its own host tier
/// carries no ownership, and KVCR's disk tier a different medium.
fn kvcr_pool(ownership: Option<&str>, medium: Option<&str>) -> bool {
    ownership == Some("kvcr") && matches!(medium, Some("CPU" | "CPU_PINNED"))
}

struct Shared {
    config: Config,
    state: Mutex<State>,
    /// Set once a booking on some other endpoint has been reported.
    warned_other_endpoint: AtomicBool,
}

impl Shared {
    /// The actions a booking carries: at most one fetch, then the moves.
    fn actions(
        &self,
        booked_on: Option<&str>,
        request_id: &str,
        prompt: impl IntoIterator<Item = u64>,
        isl_tokens: usize,
    ) -> Vec<KvHintAction> {
        // Both actions are addressed to prefill's KVCR. A booking anywhere else carries nothing,
        // which is also what a mistyped endpoint looks like, so say so once.
        if booked_on != Some(self.config.prefill.control.as_str()) {
            if !self.warned_other_endpoint.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    ?booked_on,
                    prefill = %self.config.prefill.control,
                    "kvcr-decode-spill attaches nothing to a booking on another endpoint"
                );
            }
            return Vec::new();
        }
        // Only whole blocks are cached, so a trailing partial block adds nothing to the pool.
        let prompt_blocks = isl_tokens / self.config.block_size;
        let (booking, summary) = {
            let mut state = self.state.lock();
            let booking = state.book(
                &self.config,
                request_id,
                prompt,
                prompt_blocks,
                Instant::now(),
            );
            let summary = (!booking.moves.is_empty() || !booking.fetch.is_empty())
                .then(|| state.summary(&self.config));
            (booking, summary)
        };
        if let Some(summary) = summary {
            tracing::info!(
                request_id,
                fetch_blocks = booking.fetch.len(),
                move_actions = booking.moves.len(),
                move_blocks = booking.moves.iter().map(Vec::len).sum::<usize>(),
                %summary,
                "kvcr-decode-spill hints"
            );
        }
        let decode = self.config.decode.control.as_str();
        let mut actions = Vec::with_capacity(1 + booking.moves.len());
        if !booking.fetch.is_empty() {
            actions.push(action(
                "kv.fetch",
                "source_control_endpoint",
                decode,
                &booking.fetch,
            ));
        }
        for hashes in &booking.moves {
            actions.push(action(
                "kv.move",
                "destination_control_endpoint",
                decode,
                hashes,
            ));
        }
        actions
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

/// The installed plugin. A frontend routes one model with this proof of concept, so one slot.
static ACTIVE: RwLock<Option<Arc<Shared>>> = RwLock::new(None);

fn active() -> Option<Arc<Shared>> {
    ACTIVE.read().ok().and_then(|active| active.clone())
}

/// Follow one worker's KV-event stream until the plugin is replaced. A stream that skips or
/// restarts resets that pool's inventory and carries on.
fn observe(shared: Weak<Shared>, role: usize) {
    let (endpoint, topic) = match shared.upgrade() {
        Some(shared) => {
            let pool = shared.config.pool(role);
            (pool.events.clone(), pool.topic.clone())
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
                role = ROLES[role],
                %endpoint,
                %error,
                "kvcr-decode-spill cannot follow KV events"
            );
            return;
        }
    };
    let mut last_summary = Instant::now();
    let mut warned_over_capacity = false;
    loop {
        let readable = socket.poll(zmq::POLLIN, POLL_MS).unwrap_or(0) > 0;
        let Some(shared) = shared.upgrade() else {
            return;
        };
        if role == PREFILL && last_summary.elapsed() >= Duration::from_secs(30) {
            last_summary = Instant::now();
            let summary = shared.state.lock().summary(&shared.config);
            tracing::info!(%summary, "kvcr-decode-spill inventory");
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
                    role = ROLES[role],
                    %error,
                    "kvcr-decode-spill cannot decode a KV event batch"
                );
                shared.state.lock().reset(role);
                continue;
            }
        };
        // One inventory per pool: other DP ranks publish on their own endpoints.
        if batch.data_parallel_rank.unwrap_or(0) != 0 {
            continue;
        }
        let now = Instant::now();
        let mut state = shared.state.lock();
        if let Some(expected) = state.pools[role].cursor
            && seq != expected
        {
            tracing::warn!(
                role = ROLES[role],
                expected,
                seq,
                "kvcr-decode-spill KV event stream skipped; resetting that pool's inventory"
            );
            state.reset(role);
        }
        if state.pools[role].cursor.is_none() && seq != 0 {
            // Blocks stored before this batch are unknown: occupancy reads low and nothing
            // stored earlier is moved or read back until it is stored again.
            tracing::warn!(
                role = ROLES[role],
                seq,
                "kvcr-decode-spill joined a KV event stream late; its inventory starts incomplete"
            );
            state.counters.late_joins += 1;
        }
        state.pools[role].cursor = Some(seq + 1);
        for event in batch.events {
            state.apply(&shared.config, role, event, now);
        }
        state.forget_unheld();
        // More blocks than slots means `capacity_blocks` does not describe this pool.
        let (held, capacity) = (
            state.pools[role].resident.len(),
            shared.config.pool(role).capacity_blocks,
        );
        if held > capacity && !warned_over_capacity {
            warned_over_capacity = true;
            tracing::warn!(
                role = ROLES[role],
                held,
                capacity,
                "kvcr-decode-spill sees more blocks in a pool than its configured capacity"
            );
        }
    }
}

/// The admission-control half: it learns from a request's lifecycle when its prefill hop is over,
/// which is when prefill no longer has to keep that request's prefix.
struct SpillClassifier(Arc<Shared>);

#[async_trait]
impl RequestClassifier for SpillClassifier {
    async fn on_event(&mut self, event: ClassifyEvent) {
        // The decode hop is dispatched after prefill answered, so `Sent` already ends the hold.
        let request_id = match &event {
            ClassifyEvent::Sent { request_id, .. }
            | ClassifyEvent::Completed { request_id, .. }
            | ClassifyEvent::Aborted { request_id, .. } => request_id,
            _ => return,
        };
        self.0
            .state
            .lock()
            .release(&self.0.config, request_id, Instant::now());
    }
}

/// The delivery half: after worker selection, hand the booked request the plugin's actions.
struct Piggyback;

impl HintPolicy for Piggyback {
    fn build_hints(&self, context: &HintContext<'_>) -> Result<Vec<KvHintAction>, HintPolicyError> {
        Ok(active().map_or_else(Vec::new, |shared| {
            shared.actions(
                context.worker_control_endpoint(),
                context.request_id(),
                context.routing_hashes().iter().map(|hash| hash.0),
                context.isl_tokens(),
            )
        }))
    }
}

fn classifier_provider(
    parameters: &RequestClassifierParameters,
) -> Result<RequestClassifierFactory, RequestClassifierProviderError> {
    let config: Config = parameters.deserialize()?;
    config
        .validate()
        .map_err(RequestClassifierProviderError::new)?;
    let shared = Arc::new(Shared {
        config,
        state: Mutex::new(State::default()),
        warned_other_endpoint: AtomicBool::new(false),
    });
    for role in [PREFILL, DECODE] {
        let shared = Arc::downgrade(&shared);
        std::thread::Builder::new()
            .name(format!("kvcr-spill-{}", ROLES[role]))
            .spawn(move || observe(shared, role))
            .map_err(|error| RequestClassifierProviderError::new(error.to_string()))?;
    }
    // Replacing the slot drops the previous plugin, whose observers then stop.
    *ACTIVE.write().map_err(|_| {
        RequestClassifierProviderError::new("kvcr-decode-spill state is poisoned")
    })? = Some(Arc::clone(&shared));
    Ok(Arc::new(move |_context| {
        Box::new(SpillClassifier(Arc::clone(&shared)))
    }))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NoParameters {}

pub(super) fn register(
    registry: &mut RouterPluginRegistry,
) -> Result<(), RouterPluginRegistryError> {
    registry.register_request_classifier(TYPE, Arc::new(classifier_provider))?;
    // No default hosts: the hint runs only for a role that lists it, which is the prefill role.
    registry.register_hint_policy(
        TYPE,
        Arc::new(|parameters| {
            let NoParameters {} = parameters.deserialize()?;
            Ok(HintPolicyConstructor::shared(Piggyback))
        }),
        std::iter::empty::<HintHost>(),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use dynamo_kv_router::plugins::experimental::kv_events::BlockHashValue;

    use super::*;

    /// Prefill has 10 slots (spill at 9, down to 7); decode has 100. No idle wait.
    fn config() -> Config {
        let config: Config = serde_json::from_value(parameters()).unwrap();
        config.validate().unwrap();
        config
    }

    fn parameters() -> serde_json::Value {
        serde_json::json!({
            "block_size": 4,
            "prefill": {"control": "tcp://p:1", "events": "tcp://p:2", "topic": "p",
                        "capacity_blocks": 10},
            "decode": {"control": "tcp://d:1", "events": "tcp://d:2", "topic": "d",
                       "capacity_blocks": 100},
            "min_idle_ms": 0,
        })
    }

    /// A state that has heard from prefill and holds `sessions` prompts of `len` blocks there,
    /// each private to its session. Session `s` block `i` has engine hash `s * 100 + i` and
    /// token-block hash `s * 1000 + i`.
    fn seeded(sessions: u64, len: u64, now: Instant) -> State {
        let mut state = State::default();
        state.pools[PREFILL].cursor = Some(1);
        for s in 1..=sessions {
            let mut parent = None;
            for i in 0..len {
                let hash = s * 100 + i;
                state.learn(parent, s * 1000 + i, hash, now);
                state.stored(PREFILL, &[hash], now);
                parent = Some(hash);
            }
        }
        state
    }

    fn prompt(session: u64, len: u64) -> Vec<u64> {
        (0..len).map(|i| session * 1000 + i).collect()
    }

    fn secs(seconds: u64) -> Duration {
        Duration::from_secs(seconds)
    }

    /// Book a request that adds no block of its own beyond its prompt's known prefix.
    fn book(
        state: &mut State,
        config: &Config,
        id: &str,
        prompt: Vec<u64>,
        at: Instant,
    ) -> Booking {
        state.book(config, id, prompt, 0, at)
    }

    fn stored_event(
        hashes: &[u64],
        parent: Option<u64>,
        tokens: Vec<u32>,
        medium: &str,
        ownership: Option<&str>,
    ) -> RawKvEvent {
        RawKvEvent::BlockStored {
            block_hashes: hashes
                .iter()
                .copied()
                .map(BlockHashValue::Unsigned)
                .collect(),
            parent_block_hash: parent.map(BlockHashValue::Unsigned),
            // vLLM announces a block it never stored itself with no tokens and size 0.
            block_size: if tokens.is_empty() { 0 } else { 4 },
            token_ids: tokens,
            medium: Some(medium.to_string()),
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

    fn removed_event(hashes: &[u64], ownership: Option<&str>) -> RawKvEvent {
        RawKvEvent::BlockRemoved {
            block_hashes: hashes
                .iter()
                .copied()
                .map(BlockHashValue::Unsigned)
                .collect(),
            medium: Some("CPU".to_string()),
            group_idx: Some(0),
            kv_cache_spec_kind: None,
            kv_cache_spec_sliding_window: None,
            locality: None,
            ownership: ownership.map(str::to_owned),
        }
    }

    #[test]
    fn nothing_moves_below_the_high_watermark() {
        let start = Instant::now();
        // 8 of 10 slots is below 85%.
        let mut state = seeded(2, 4, start);
        let booking = book(&mut state, &config(), "r", prompt(9, 2), start + secs(5));
        assert_eq!(booking, Booking::default());
    }

    #[test]
    fn spills_the_least_recently_requested_prompt_tail_first_down_to_the_low_watermark() {
        let start = Instant::now();
        let config = config();
        // Three prompts of three blocks: 9 of 10 slots.
        let mut state = seeded(3, 3, start);
        // Prompt 3 was requested after the others were stored, then prompt 2 is booked.
        state.chain(&config, prompt(3, 3), start + secs(1));
        let booking = book(&mut state, &config, "a", prompt(2, 3), start + secs(2));
        // Two blocks bring 9 down to 7. They come from prompt 1, deepest first.
        assert_eq!(booking.moves, vec![vec![102, 101]]);
        assert!(booking.fetch.is_empty());
        // Named blocks already count as leaving, so the next booking adds nothing.
        let booking = book(&mut state, &config, "b", prompt(3, 3), start + secs(3));
        assert!(booking.moves.is_empty());
        // Prefill reporting them gone is the confirmation.
        state.removed(PREFILL, &[102, 101]);
        assert!(state.moving.is_empty());
        assert_eq!(state.counters.confirmed_blocks, 2);
    }

    #[test]
    fn makes_room_for_the_blocks_booked_requests_are_about_to_add() {
        let start = Instant::now();
        let config = config();
        // Six of 10 slots: not tight until a request arrives that will add four.
        let mut state = seeded(2, 3, start);
        state.chain(&config, prompt(2, 3), start + secs(1));
        let booking = state.book(&config, "a", prompt(9, 4), 4, start + secs(2));
        // Six held plus four coming is 10; three leave to reach 7.
        assert_eq!(booking.moves, vec![vec![102, 101, 100]]);
        assert_eq!(state.incoming, 4);
        // A second request booked meanwhile sees the first one's blocks as already there: its
        // own two take the projection to 12, less the three already leaving.
        let booking = state.book(&config, "b", prompt(8, 2), 2, start + secs(3));
        assert_eq!(booking.moves, vec![vec![202, 201]]);
        // Once the first request's prefill hop is over its blocks are counted where they landed.
        state.release(&config, "a", start + secs(4));
        assert_eq!(state.incoming, 2);
    }

    #[test]
    fn a_retry_books_once_and_a_request_without_an_id_counts_for_its_own_booking_only() {
        let start = Instant::now();
        let config = config();
        // The same request booked twice holds its prefix once.
        let mut state = seeded(1, 2, start);
        state.book(&config, "a", prompt(1, 4), 4, start + secs(1));
        state.book(&config, "a", prompt(1, 4), 4, start + secs(2));
        assert_eq!(state.incoming, 2);
        assert_eq!(state.pins[&100], 1);
        // A request without an ID still makes room for its own blocks and leaves nothing behind.
        let mut state = seeded(2, 3, start);
        state.chain(&config, prompt(2, 3), start + secs(1));
        let booking = state.book(&config, "", prompt(9, 4), 4, start + secs(2));
        assert_eq!(booking.moves, vec![vec![102, 101, 100]]);
        assert_eq!(state.incoming, 0);
        assert!(state.booked.is_empty());
    }

    #[test]
    fn a_request_in_its_prefill_hop_keeps_its_prefix_however_old() {
        let start = Instant::now();
        let config = config();
        // Six blocks: below the watermark, so booking prompt 1 moves nothing.
        let mut state = seeded(3, 2, start);
        let booking = book(&mut state, &config, "s1", prompt(1, 2), start + secs(1));
        assert!(booking.moves.is_empty());
        // Unrelated blocks fill the pool while request s1 is still prefilling.
        state.stored(PREFILL, &[900, 901, 902], start + secs(2));
        state.chain(&config, prompt(2, 2), start + secs(3));
        let booking = book(&mut state, &config, "", prompt(9, 1), start + secs(20));
        // Prompt 3 is the oldest unpinned prompt, so it goes first.
        assert_eq!(booking.moves, vec![vec![301, 300]]);
        state.removed(PREFILL, &[301, 300]);
        // Refill. Prompt 1 is now the oldest, but s1 still needs it.
        state.stored(PREFILL, &[903, 904], start + secs(21));
        let booking = book(&mut state, &config, "", prompt(9, 1), start + secs(22));
        assert_eq!(booking.moves, vec![vec![900, 901]]);
        state.removed(PREFILL, &[900, 901]);
        // Without the hold, prompt 1 is what goes.
        state.unpin("s1");
        state.stored(PREFILL, &[905, 906], start + secs(23));
        let booking = book(&mut state, &config, "", prompt(9, 1), start + secs(24));
        assert_eq!(booking.moves, vec![vec![101, 100]]);
    }

    #[test]
    fn a_finished_prefill_hop_stamps_the_whole_prefix_with_one_time() {
        let start = Instant::now();
        let config = config();
        let mut state = seeded(1, 2, start);
        // The request's prompt is four blocks; only the first two exist yet.
        state.book(&config, "a", prompt(1, 4), 4, start + secs(1));
        assert_eq!(state.incoming, 2);
        // It computes the other two, which reach the pool at different times.
        state.learn(Some(101), 1002, 102, start + secs(2));
        state.stored(PREFILL, &[102], start + secs(2));
        state.learn(Some(102), 1003, 103, start + secs(3));
        state.stored(PREFILL, &[103], start + secs(3));
        state.release(&config, "a", start + secs(4));
        // The prompt now ages as one unit, deepest block first.
        for (depth, hash) in [100, 101, 102, 103].into_iter().enumerate() {
            assert_eq!(state.blocks[&hash].last_use, start + secs(4));
            assert_eq!(state.blocks[&hash].depth, depth as u32);
        }
        assert!(state.pins.is_empty());
    }

    #[test]
    fn an_unconfirmed_move_and_an_unreleased_request_both_expire() {
        let start = Instant::now();
        let config = config();
        let mut state = seeded(3, 3, start);
        state.chain(&config, prompt(3, 3), start + secs(1));
        let booking = book(&mut state, &config, "a", prompt(2, 3), start + secs(2));
        assert_eq!(booking.moves, vec![vec![102, 101]]);
        // Neither the removal nor the decode dispatch is ever observed.
        let booking = book(&mut state, &config, "b", prompt(9, 1), start + secs(120));
        assert_eq!(state.counters.expired_blocks, 2);
        assert!(!state.booked.contains_key("a"));
        // The same blocks are named again.
        assert_eq!(booking.moves, vec![vec![102, 101]]);
    }

    #[test]
    fn reads_back_the_part_of_a_prefix_that_decode_holds() {
        let start = Instant::now();
        let config = Config {
            mode: Mode::Readback,
            ..config()
        };
        let mut state = seeded(1, 4, start);
        // The tail left prefill and is on decode. The first block is on both.
        state.removed(PREFILL, &[102, 103]);
        state.stored(DECODE, &[100, 102, 103], start);
        let booking = book(&mut state, &config, "r", prompt(1, 4), start);
        // Everything decode holds is named, in prompt order. Block 101 is only on prefill.
        assert_eq!(booking.fetch, vec![100, 102, 103]);
        assert!(booking.moves.is_empty());
        // Nothing is read back when decode adds nothing to what prefill holds.
        let mut state = seeded(1, 4, start);
        state.stored(DECODE, &[100, 101], start);
        let booking = book(&mut state, &config, "r", prompt(1, 4), start);
        assert!(booking.fetch.is_empty());
    }

    #[test]
    fn blocks_behind_a_gap_do_not_justify_a_read_back() {
        let start = Instant::now();
        let config = Config {
            mode: Mode::Readback,
            ..config()
        };
        let mut state = seeded(1, 4, start);
        // Block 101 is gone from both pools, so the engine's lookup stops there: decode's
        // copies of 102 and 103 cannot be reached.
        state.removed(PREFILL, &[101, 102, 103]);
        state.stored(DECODE, &[102, 103], start);
        let booking = book(&mut state, &config, "r", prompt(1, 4), start);
        assert!(booking.fetch.is_empty());
        assert_eq!(state.counters.fetch_hints, 0);
    }

    #[test]
    fn readback_mode_never_moves() {
        let start = Instant::now();
        let config = Config {
            mode: Mode::Readback,
            ..config()
        };
        let mut state = seeded(3, 3, start);
        let booking = book(&mut state, &config, "a", prompt(9, 1), start + secs(5));
        assert!(booking.moves.is_empty());
    }

    #[test]
    fn blocks_decode_already_holds_move_for_free_and_the_rest_need_room() {
        let start = Instant::now();
        // Decode has 10 slots and may fill 9.
        let mut config = config();
        config.decode.capacity_blocks = 10;
        // Decode holds prompt 1 and five unrelated blocks: one slot of room.
        let mut state = seeded(3, 3, start);
        state.stored(DECODE, &[100, 101, 102, 900, 901, 902, 903, 904], start);
        state.chain(&config, prompt(2, 3), start + secs(1));
        let booking = book(&mut state, &config, "a", prompt(3, 3), start + secs(2));
        // Prompt 1 is already there, so both victims move without taking room.
        assert_eq!(booking.moves, vec![vec![102, 101]]);
        assert_eq!(state.counters.moved_duplicates, 2);
        // With eight unrelated blocks on decode, only one victim fits.
        let mut state = seeded(3, 3, start);
        state.stored(DECODE, &[900, 901, 902, 903, 904, 905, 906, 907], start);
        state.chain(&config, prompt(2, 3), start + secs(1));
        let booking = book(&mut state, &config, "a", prompt(3, 3), start + secs(2));
        assert_eq!(booking.moves, vec![vec![102]]);
    }

    #[test]
    fn older_blocks_decode_has_no_room_for_do_not_hold_back_free_moves() {
        let start = Instant::now();
        // Decode has 10 slots and may fill 9. It holds the tail of prompt 3 and seven unrelated
        // blocks, so it has no room left.
        let mut config = config();
        config.decode.capacity_blocks = 10;
        let mut state = seeded(3, 3, start);
        state.stored(
            DECODE,
            &[301, 302, 900, 901, 902, 903, 904, 905, 906],
            start,
        );
        // Prompt 1 is the oldest and decode lacks all of it.
        state.chain(&config, prompt(3, 3), start + secs(1));
        let booking = book(&mut state, &config, "a", prompt(2, 3), start + secs(2));
        assert_eq!(booking.moves, vec![vec![302, 301]]);
        assert_eq!(state.counters.moved_duplicates, 2);
    }

    #[test]
    fn a_block_decode_lacks_waits_longer_before_it_is_moved() {
        let start = Instant::now();
        let config = Config {
            payload_min_idle_ms: 10_000,
            ..config()
        };
        // Decode already holds the tail of prompt 1, not its first block.
        let mut state = seeded(3, 3, start);
        state.stored(DECODE, &[101, 102], start);
        state.chain(&config, prompt(2, 3), start + secs(1));
        state.chain(&config, prompt(3, 3), start + secs(1));
        // Five seconds on, only the blocks decode holds are named.
        let booking = book(&mut state, &config, "", prompt(9, 1), start + secs(5));
        assert_eq!(booking.moves, vec![vec![102, 101]]);
        state.removed(PREFILL, &[102, 101]);
        state.stored(PREFILL, &[900, 901], start + secs(5));
        // Once the rest has been idle long enough it moves with its payload.
        let booking = book(&mut state, &config, "", prompt(9, 1), start + secs(12));
        assert_eq!(booking.moves, vec![vec![100, 202]]);
    }

    #[test]
    fn a_block_in_a_move_is_named_for_read_back() {
        let start = Instant::now();
        let config = config();
        let mut state = seeded(3, 3, start);
        state.chain(&config, prompt(3, 3), start + secs(1));
        // Booking prompt 2 names 102 and 101 in a move. Decode holds neither yet.
        let booking = book(&mut state, &config, "a", prompt(2, 3), start + secs(2));
        assert_eq!(booking.moves, vec![vec![102, 101]]);
        // Prompt 1 returns while the move is in flight. Its blocks may be gone from prefill by
        // the time it runs, so they are named.
        let booking = book(&mut state, &config, "b", prompt(1, 3), start + secs(3));
        assert_eq!(booking.fetch, vec![101, 102]);
        // The move lands: the same blocks are named from decode's inventory.
        state.stored(DECODE, &[101, 102], start + secs(4));
        state.removed(PREFILL, &[101, 102]);
        let booking = book(&mut state, &config, "c", prompt(1, 3), start + secs(5));
        assert_eq!(booking.fetch, vec![101, 102]);
    }

    #[test]
    fn a_reset_stream_forgets_the_pool_instead_of_guessing() {
        let start = Instant::now();
        let config = config();
        let mut state = seeded(3, 3, start);
        state.stored(DECODE, &[100, 101, 102], start);
        state.removed(PREFILL, &[100, 101, 102]);
        state.reset(DECODE);
        // Decode's contents are unknown, so nothing is read back from it.
        let booking = book(&mut state, &config, "r", prompt(1, 3), start);
        assert!(booking.fetch.is_empty());
        state.moving.insert(200, start);
        state.reset(PREFILL);
        assert!(state.moving.is_empty());
        assert!(state.pools[PREFILL].resident.is_empty());
        assert_eq!(state.counters.stream_resets, 2);
    }

    #[test]
    fn a_pool_that_has_not_been_heard_from_is_not_spilled() {
        let start = Instant::now();
        let mut state = seeded(3, 3, start);
        state.pools[PREFILL].cursor = None;
        let booking = book(&mut state, &config(), "a", prompt(9, 1), start + secs(5));
        assert!(booking.moves.is_empty());
    }

    #[test]
    fn events_teach_ancestry_and_only_kvcr_owned_ones_change_a_pool() {
        let now = Instant::now();
        let config = config();
        let mut state = State::default();
        let tokens: Vec<u32> = (1..=8).collect();
        let prompt: Vec<u64> = compute_block_hash_for_seq(&tokens, 4, Default::default())
            .iter()
            .map(|hash| hash.0)
            .collect();
        // A GPU store of two blocks teaches their ancestry and is not pool residency.
        let gpu = stored_event(&[11, 12], None, tokens.clone(), "GPU", None);
        state.apply(&config, PREFILL, gpu, now);
        assert!(state.pools[PREFILL].resident.is_empty());
        assert_eq!(state.chain(&config, prompt.clone(), now), vec![11, 12]);
        // Neither is a store in vLLM's own host tier.
        let own_tier = stored_event(&[11], None, tokens[..4].to_vec(), "CPU", None);
        state.apply(&config, PREFILL, own_tier, now);
        assert!(state.pools[PREFILL].resident.is_empty());
        // The KVCR-owned stores are, one event per block, each naming its parent.
        let first = stored_event(&[11], None, tokens[..4].to_vec(), "CPU", Some("kvcr"));
        let second = stored_event(&[12], Some(11), tokens[4..].to_vec(), "CPU", Some("kvcr"));
        state.apply(&config, PREFILL, first, now);
        state.apply(&config, PREFILL, second, now);
        assert_eq!(state.pools[PREFILL].resident.len(), 2);
        // A block that reached decode through a move is announced without tokens.
        let moved_in = stored_event(&[12], None, Vec::new(), "CPU", Some("kvcr"));
        state.apply(&config, DECODE, moved_in, now);
        assert!(state.pools[DECODE].resident.contains(&12));
        assert_eq!(state.chain(&config, prompt, now), vec![11, 12]);
        // A removal from vLLM's own tier leaves the pool alone. A KVCR removal does not.
        state.apply(&config, PREFILL, removed_event(&[12], None), now);
        assert!(state.pools[PREFILL].resident.contains(&12));
        state.apply(&config, PREFILL, removed_event(&[12], Some("kvcr")), now);
        assert!(!state.pools[PREFILL].resident.contains(&12));
        // An engine cache reset names no owner and keeps the pool. A KVCR clear empties it.
        let engine_reset = RawKvEvent::AllBlocksCleared { ownership: None };
        state.apply(&config, PREFILL, engine_reset, now);
        assert!(state.pools[PREFILL].resident.contains(&11));
        let kvcr_clear = RawKvEvent::AllBlocksCleared {
            ownership: Some("kvcr".to_string()),
        };
        state.apply(&config, PREFILL, kvcr_clear, now);
        assert!(state.pools[PREFILL].resident.is_empty());
    }

    #[test]
    fn actions_use_the_kvcr_wire_shape_and_ride_only_on_prefill_bookings() {
        let start = Instant::now();
        let mut state = seeded(3, 3, start);
        // Prompt 3's first block lives only on decode; prompt 2 was requested after prompt 1.
        state.removed(PREFILL, &[300]);
        state.stored(DECODE, &[300], start);
        state.stored(PREFILL, &[400], start + secs(1));
        state.chain(&config(), prompt(2, 3), start + secs(1));
        let shared = Shared {
            config: config(),
            state: Mutex::new(state),
            warned_other_endpoint: AtomicBool::new(false),
        };
        let on_decode = shared.actions(Some("tcp://d:1"), "r", prompt(3, 3), 12);
        assert!(on_decode.is_empty());
        assert!(shared.actions(None, "r", prompt(3, 3), 12).is_empty());
        // Twelve tokens are three blocks, of which prefill holds two: one more is coming, so
        // three leave to bring 10 down to 7.
        let actions = shared.actions(Some("tcp://p:1"), "r", prompt(3, 3), 12);
        assert_eq!(actions.len(), 2);
        let (fetch, moved) = (&actions[0], &actions[1]);
        assert_eq!(
            (fetch.action_type.as_str(), fetch.action_version.as_str()),
            ("kv.fetch", "1.0")
        );
        assert_eq!(
            serde_json::to_value(&fetch.payload).unwrap(),
            serde_json::json!({"block_hashes": [300], "source_control_endpoint": "tcp://d:1"})
        );
        assert_eq!(
            (moved.action_type.as_str(), moved.action_version.as_str()),
            ("kv.move", "1.0")
        );
        assert_eq!(
            serde_json::to_value(&moved.payload).unwrap(),
            serde_json::json!({
                "block_hashes": [102, 101, 100],
                "destination_control_endpoint": "tcp://d:1",
            })
        );
    }

    #[test]
    fn rejects_parameters_that_cannot_work() {
        let with = |key: &str, value: serde_json::Value| {
            let mut parameters = parameters();
            parameters[key] = value;
            serde_json::from_value::<Config>(parameters)
                .map_err(|error| error.to_string())
                .and_then(|config| config.validate())
        };
        assert!(with("mode", serde_json::json!("spill")).is_ok());
        assert!(with("mode", serde_json::json!("readback")).is_ok());
        assert!(with("mode", serde_json::json!("pressure")).is_err());
        assert!(with("low_watermark", serde_json::json!(0.9)).is_err());
        assert!(with("max_actions_per_booking", serde_json::json!(32)).is_err());
        assert!(with("block_size", serde_json::json!(0)).is_err());
        assert!(with("unknown", serde_json::json!(1)).is_err());
    }
}
