// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Spill process-local prefill G2 into a compatible decode pool on booked prefill requests.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::error::Error;
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use dynamo_kv_router::plugins::experimental::booking_hint::{
    BookingHintCallback, KvHintAction, compute_block_hash_for_seq,
};
use dynamo_kv_router::plugins::experimental::kvcr_inventory::{
    KvCacheSpecKind, KvEventOwnership, Locality, RawKvEvent, decode_event_batch,
};
use dynamo_kv_router::plugins::request_classifier::*;
use parking_lot::Mutex;
use serde::Deserialize;

const PREFILL: usize = 0;
const DECODE: usize = 1;
const MAX_BATCH: usize = 8;
const RECENT_BOOKINGS: usize = 64;
const MAX_PREFIX_BLOCKS: usize = 512;
const RETRY_AFTER: Duration = Duration::from_secs(5);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pool {
    control: String,
    events: String,
    topic: String,
    capacity_blocks: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    prefill: Pool,
    decode: Pool,
    block_size: usize,
    #[serde(default)]
    min_readback_tokens: usize,
    #[serde(default = "default_enable_moves")]
    enable_moves: bool,
    // Opt into the original pressure-only PoC for its isolated positive controls.
    #[serde(default)]
    stage_on_first_use: bool,
}

impl Config {
    fn decode_ceiling(&self) -> usize {
        self.decode.capacity_blocks - self.decode.capacity_blocks.div_ceil(4)
    }
}

fn default_enable_moves() -> bool {
    true
}

#[derive(Default)]
struct Inventory {
    resident: BTreeSet<u64>,
    next_seq: u64,
}

#[derive(Default)]
struct State {
    pools: [Inventory; 2],
    failed: bool,
    pending: Option<(Instant, Vec<u64>)>,
    // Keep the token-to-engine hash translation while either pool (or a move)
    // owns the block. Identical token blocks under different parents are distinct.
    children: BTreeMap<(Option<u64>, u64), u64>,
    edges: BTreeMap<u64, (Option<u64>, u64)>,
    planned: Vec<u64>,
    // (Canonical local hashes, prefix shared with a different recent booking.)
    recent: VecDeque<(Vec<u64>, usize)>,
}

impl State {
    fn apply(
        &mut self,
        role: usize,
        event: RawKvEvent,
        block_size: usize,
    ) -> Result<bool, &'static str> {
        if event.ownership() != Ok(KvEventOwnership::Kvcr) {
            // An unscoped clear may affect either ownership domain.
            if matches!(event, RawKvEvent::AllBlocksCleared { ownership: None }) {
                return Err("unscoped cache reset");
            }
            return Ok(false);
        }
        if matches!(event, RawKvEvent::AllBlocksCleared { .. }) {
            let removed = std::mem::take(&mut self.pools[role].resident);
            for hash in removed {
                self.forget_if_unused(hash);
            }
            return Ok(true);
        }
        if !matches!(event.locality(), None | Some(Locality::Local))
            || !matches!(event.medium(), Some("CPU" | "CPU_PINNED"))
        {
            return Ok(false);
        }
        let (hashes, store) = match event {
            RawKvEvent::BlockStored {
                group_idx: Some(0),
                kv_cache_spec_kind: Some(KvCacheSpecKind::FullAttention),
                block_hashes,
                parent_block_hash,
                token_ids,
                lora_name,
                cache_namespace,
                block_mm_infos,
                is_eagle,
                block_size: observed,
                ..
            } if observed == block_size || observed == 0 => {
                // A remote fill may only have the external hash (size-zero placeholder).
                // It still occupies a managed slot and KVCR resolves moves by that hash.
                if observed == block_size
                    && token_ids.len() / block_size == block_hashes.len()
                    && token_ids.len().is_multiple_of(block_size)
                    && lora_name.as_deref().is_none_or(str::is_empty)
                    && cache_namespace.as_deref().is_none_or(str::is_empty)
                    && block_mm_infos.is_none()
                    && !is_eagle.unwrap_or(false)
                {
                    let local = compute_block_hash_for_seq(
                        &token_ids,
                        block_size as u32,
                        Default::default(),
                    );
                    let mut parent = parent_block_hash.map(|hash| hash.into_u64());
                    for (local, external) in local.iter().zip(&block_hashes) {
                        let hash = external.into_u64();
                        let edge = (parent, local.0);
                        if self
                            .children
                            .insert(edge, hash)
                            .is_some_and(|old| old != hash)
                            || self.edges.insert(hash, edge).is_some_and(|old| old != edge)
                        {
                            return Err("ambiguous managed block ancestry");
                        }
                        parent = Some(hash);
                    }
                }
                (block_hashes, true)
            }
            RawKvEvent::BlockRemoved {
                group_idx: Some(0),
                block_hashes,
                ..
            } => (block_hashes, false),
            _ => return Err("unsupported managed block geometry"),
        };
        for hash in hashes.into_iter().map(|h| h.into_u64()) {
            let resident = &mut self.pools[role].resident;
            if store {
                resident.insert(hash);
            } else {
                resident.remove(&hash);
            }
            if !store {
                self.forget_if_unused(hash);
            }
        }
        Ok(true)
    }

    fn forget_if_unused(&mut self, hash: u64) {
        if self.pools.iter().all(|p| !p.resident.contains(&hash))
            && !self
                .pending
                .as_ref()
                .is_some_and(|(_, hashes)| hashes.contains(&hash))
            && let Some(edge) = self.edges.remove(&hash)
        {
            self.children.remove(&edge);
        }
    }

    // Duplicates free prefill slots without needing spare decode slots. Verify
    // that the whole ancestry is already usable at decode, including the root.
    fn plan(&mut self, config: &Config) {
        self.planned.clear();
        let src = &self.pools[PREFILL].resident;
        let dst = &self.pools[DECODE].resident;
        if !config.enable_moves
            || src.len() < config.prefill.capacity_blocks - config.prefill.capacity_blocks / 5
        {
            return;
        }
        let children = |parent| {
            self.children
                .range((parent, 0)..=(parent, u64::MAX))
                .rev()
                .map(|(_, &hash)| hash)
        };
        let mut stack: Vec<_> = children(None).collect();
        let mut duplicates = Vec::new();
        while let Some(hash) = stack.pop() {
            if dst.contains(&hash) {
                if src.contains(&hash) && duplicates.len() < MAX_BATCH {
                    duplicates.push(hash);
                    if !config.stage_on_first_use && duplicates.len() == MAX_BATCH {
                        break;
                    }
                }
            } else if config.stage_on_first_use && src.contains(&hash) {
                self.planned.push(hash);
                if self.planned.len() == MAX_BATCH {
                    return;
                }
            } else {
                continue;
            }
            stack.extend(children(Some(hash)));
        }
        self.planned
            .extend(duplicates.into_iter().take(MAX_BATCH - self.planned.len()));
    }

    fn remember_booking(&mut self, prompt: &[u64]) {
        if prompt.is_empty() || self.recent.back().is_some_and(|(last, _)| last == prompt) {
            return;
        }
        // Identical inputs can be retries. Require a different booked sequence
        // sharing the prefix, as in a subsequent turn that extends an earlier one.
        let shared = self
            .recent
            .iter()
            .filter(|(old, _)| old != prompt)
            .map(|(old, _)| old.iter().zip(prompt).take_while(|(a, b)| a == b).count())
            .max()
            .unwrap_or(0);
        if self.recent.len() == RECENT_BOOKINGS {
            self.recent.pop_front();
        }
        self.recent.push_back((prompt.to_vec(), shared));
    }

    fn stage_reused_prefix(&self, config: &Config, prompt: &[u64]) -> Vec<u64> {
        let src = &self.pools[PREFILL].resident;
        let dst = &self.pools[DECODE].resident;
        let free = config.decode_ceiling().saturating_sub(dst.len());
        if free == 0 {
            return Vec::new();
        }
        let needed = config
            .min_readback_tokens
            .div_ceil(config.block_size)
            .max(1);
        // A newer turn might have just renewed its own prefix. Skip those
        // before probing inventory, and try a few alternatives if a path went cold.
        let candidates = self
            .recent
            .iter()
            .rev()
            .filter(|(booking, shared)| {
                *shared >= needed && !prompt.starts_with(&booking[..*shared])
            })
            .take(4);
        for (booking, shared) in candidates {
            let mut spare = free;
            let mut parent = None;
            let mut same_prefix = true;
            let mut remote = 0;
            let mut stage = Vec::new();
            for (i, local) in booking[..*shared].iter().enumerate() {
                let Some(&hash) = self.children.get(&(parent, *local)) else {
                    break;
                };
                same_prefix &= prompt.get(i) == Some(local);
                if !dst.contains(&hash) {
                    if !src.contains(&hash) || spare == 0 || same_prefix {
                        break;
                    }
                    spare -= 1;
                    remote += 1;
                    if stage.len() < MAX_BATCH {
                        stage.push(hash);
                    }
                } else if !src.contains(&hash) {
                    remote += 1;
                }
                parent = Some(hash);
                // Only stage a leading wave when this single observed chain can
                // reach the readback cutoff within the available decode headroom.
                if remote >= needed && stage.len() == MAX_BATCH {
                    break;
                }
            }
            if remote >= needed && !stage.is_empty() {
                return stage;
            }
        }
        Vec::new()
    }

    fn book(
        &mut self,
        config: &Config,
        source: &str,
        prompt: &[u64],
        now: Instant,
    ) -> Option<KvHintAction> {
        if self.failed
            || source != config.prefill.control
            || self.pools.iter().any(|p| p.next_seq == 0)
        {
            return None;
        }
        let prompt = &prompt[..prompt.len().min(MAX_PREFIX_BLOCKS)];
        if config.enable_moves && !config.stage_on_first_use {
            self.remember_booking(prompt);
        }
        let src = &self.pools[PREFILL].resident;
        let dst = &self.pools[DECODE].resident;
        // KVCR checks these external hashes against this request's actual engine keys.
        let mut parent = None;
        let mut fetch = Vec::new();
        let mut eligible = self.planned.clone();
        for local_hash in prompt {
            let Some(&hash) = self.children.get(&(parent, *local_hash)) else {
                break;
            };
            if !src.contains(&hash) {
                if !dst.contains(&hash) {
                    break;
                }
                fetch.push(hash);
            }
            eligible.retain(|&candidate| candidate != hash);
            parent = Some(hash);
        }
        // Price an actual read against its remote blocks. A staging batch can serve
        // several future prefix lengths, so it cannot determine this cutoff.
        if !fetch.is_empty()
            && fetch.len().saturating_mul(config.block_size) >= config.min_readback_tokens
        {
            tracing::debug!(%source, decode = %config.decode.control, blocks = fetch.len(), "fetching prefill prefix from decode");
            return Some(KvHintAction::unnumbered(
                "kv.fetch",
                "1.0",
                [
                    ("block_hashes".into(), serde_json::json!(fetch)),
                    (
                        "source_control_endpoint".into(),
                        serde_json::json!(config.decode.control),
                    ),
                ]
                .into(),
            ));
        }
        if !config.enable_moves
            || src.len() < config.prefill.capacity_blocks - config.prefill.capacity_blocks / 5
        {
            return None;
        }
        if let Some((submitted, hashes)) = &self.pending
            && now.duration_since(*submitted) < RETRY_AFTER
            && !hashes.iter().all(|h| !src.contains(h) && dst.contains(h))
        {
            return None;
        }
        let hashes = if config.stage_on_first_use {
            if eligible.len() != self.planned.len() {
                return None;
            }
            eligible.truncate(config.decode_ceiling().saturating_sub(dst.len()));
            eligible
        } else if !eligible.is_empty() {
            eligible
        } else {
            self.stage_reused_prefix(config, prompt)
        };
        if hashes.is_empty() {
            return None;
        }
        if let Some((_, old_hashes)) = self.pending.take() {
            for hash in old_hashes {
                self.forget_if_unused(hash);
            }
        }
        tracing::info!(source, destination = %config.decode.control, prefill_resident = self.pools[PREFILL].resident.len(),
            decode_resident = self.pools[DECODE].resident.len(), blocks = hashes.len(), ?hashes, "piggybacking kv.move");
        let action = KvHintAction::unnumbered(
            "kv.move",
            "1.0",
            [
                ("block_hashes".into(), serde_json::json!(hashes)),
                (
                    "destination_control_endpoint".into(),
                    serde_json::json!(config.decode.control),
                ),
            ]
            .into(),
        );
        self.pending = Some((now, hashes));
        Some(action)
    }
}

// Each subscriber only reads inventory. A missed prefix, gap or disconnect invalidates the
// estimate until the launcher restarts the frontend and both process-local pools together.
fn observe(state: &Weak<Mutex<State>>, role: usize, config: &Config) -> Result<(), Box<dyn Error>> {
    let pool = [&config.prefill, &config.decode][role];
    let ctx = zmq::Context::new();
    let sub = ctx.socket(zmq::SUB)?;
    let monitor = ctx.socket(zmq::PAIR)?;
    let disconnect = "inproc://disconnect";
    sub.monitor(
        disconnect,
        i32::from(zmq::SocketEvent::DISCONNECTED.to_raw()),
    )?;
    monitor.connect(disconnect)?;
    sub.set_subscribe(pool.topic.as_bytes())?;
    sub.connect(&pool.events)?;
    while state.strong_count() != 0 {
        let mut sockets = [
            sub.as_poll_item(zmq::POLLIN),
            monitor.as_poll_item(zmq::POLLIN),
        ];
        zmq::poll(&mut sockets, 250)?;
        if sockets[1].is_readable() {
            return Err("event publisher disconnected".into());
        }
        if !sockets[0].is_readable() {
            continue;
        }
        let frames = sub.recv_multipart(0)?;
        let [topic, seq, payload] = frames.as_slice() else {
            return Err("invalid event frames".into());
        };
        if topic.as_slice() != pool.topic.as_bytes() {
            continue;
        }
        let seq = u64::from_be_bytes(seq.as_slice().try_into()?);
        let batch = decode_event_batch(payload)?;
        let Some(state) = state.upgrade() else { break };
        let mut state = state.lock();
        if state.failed {
            break;
        }
        let next_seq = state.pools[role].next_seq;
        if seq != next_seq || batch.data_parallel_rank.unwrap_or(0) != 0 {
            state.failed = true;
            return Err(format!(
                "expected DP0 seq {next_seq}, got rank {:?} seq {seq}",
                batch.data_parallel_rank
            )
            .into());
        }
        let mut inventory_changed = false;
        for event in batch.events {
            match state.apply(role, event, config.block_size) {
                Ok(changed) => inventory_changed |= changed,
                Err(error) => {
                    state.failed = true;
                    return Err(error.into());
                }
            }
        }
        if state.pools[role].resident.len() > pool.capacity_blocks {
            state.failed = true;
            return Err("observed more managed blocks than slots".into());
        }
        state.pools[role].next_seq += 1;
        if inventory_changed {
            state.plan(config);
        }
    }
    Ok(())
}

struct Spill(BookingHintCallback);

impl RequestClassifier for Spill {
    fn booking_hint_callback(&self) -> Option<BookingHintCallback> {
        Some(self.0.clone())
    }
}

fn provider(
    parameters: &RequestClassifierParameters,
) -> Result<RequestClassifierFactory, RequestClassifierProviderError> {
    let config = Arc::new(parameters.deserialize::<Config>()?);
    let pools = [&config.prefill, &config.decode];
    if config.block_size == 0
        || config.prefill.control == config.decode.control
        || config.prefill.events == config.decode.events
        || pools.iter().any(|pool| {
            pool.capacity_blocks == 0
                || pool.topic.is_empty()
                || !pool.control.starts_with("tcp://")
                || !pool.events.starts_with("tcp://")
        })
    {
        return Err(RequestClassifierProviderError::new(
            "expected distinct prefill/decode TCP endpoints, exact topics, positive capacities and block_size",
        ));
    }

    let state = Arc::new(Mutex::new(State::default()));
    for role in [PREFILL, DECODE] {
        let shared = Arc::downgrade(&state);
        let config = config.clone();
        std::thread::Builder::new()
            .name("kvcr-inventory".into())
            .spawn(move || {
                if let Err(error) = observe(&shared, role, &config) {
                    if let Some(state) = shared.upgrade() {
                        state.lock().failed = true;
                    }
                    tracing::warn!(%error, role, "disabling decode spill after inventory failure");
                }
            })
            .map_err(|e| RequestClassifierProviderError::new(e.to_string()))?;
    }
    let callback: BookingHintCallback = Arc::new(move |source, prompt| {
        state
            .try_lock()?
            .book(&config, source, prompt, Instant::now())
    });
    Ok(Arc::new(move |_| Box::new(Spill(callback.clone()))))
}

pub(super) fn register(
    registry: &mut RouterPluginRegistry,
) -> Result<(), RequestClassifierRegistryError> {
    registry.register_request_classifier("kvcr-decode-spill", Arc::new(provider))
}
