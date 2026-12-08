// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Spill process-local prefill G2 into a compatible decode pool on booked prefill requests.

use std::collections::BTreeSet;
use std::error::Error;
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use dynamo_kv_router::plugins::experimental::booking_hint::{BookingHintCallback, KvHintAction};
use dynamo_kv_router::plugins::experimental::kvcr_inventory::{
    KvCacheSpecKind, KvEventOwnership, Locality, RawKvEvent, decode_event_batch,
};
use dynamo_kv_router::plugins::request_classifier::*;
use parking_lot::Mutex;
use serde::Deserialize;

const PREFILL: usize = 0;
const DECODE: usize = 1;
const MAX_BATCH: usize = 8;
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
    prefill_only: BTreeSet<u64>,
}

impl State {
    fn apply(
        &mut self,
        role: usize,
        event: RawKvEvent,
        block_size: usize,
    ) -> Result<(), &'static str> {
        if event.ownership() != Ok(KvEventOwnership::Kvcr) {
            // An unscoped clear may affect either ownership domain.
            if matches!(event, RawKvEvent::AllBlocksCleared { ownership: None }) {
                return Err("unscoped cache reset");
            }
            return Ok(());
        }
        if matches!(event, RawKvEvent::AllBlocksCleared { .. }) {
            self.pools[role].resident.clear();
            self.prefill_only.clone_from(&self.pools[PREFILL].resident);
            return Ok(());
        }
        if !matches!(event.locality(), None | Some(Locality::Local))
            || !matches!(event.medium(), Some("CPU" | "CPU_PINNED"))
        {
            return Ok(());
        }
        let (hashes, store) = match event {
            RawKvEvent::BlockStored {
                group_idx: Some(0),
                kv_cache_spec_kind: Some(KvCacheSpecKind::FullAttention),
                block_hashes,
                block_size: observed,
                ..
            } if observed == block_size || observed == 0 => {
                // A remote fill may only have the external hash (size-zero placeholder).
                // It still occupies a managed slot and KVCR resolves moves by that hash.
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
            if self.pools[PREFILL].resident.contains(&hash)
                && !self.pools[DECODE].resident.contains(&hash)
            {
                self.prefill_only.insert(hash);
            } else {
                self.prefill_only.remove(&hash);
            }
        }
        Ok(())
    }

    fn book(&mut self, config: &Config, source: &str, now: Instant) -> Option<KvHintAction> {
        if self.failed
            || source != config.prefill.control
            || self.pools.iter().any(|p| p.next_seq == 0)
        {
            return None;
        }
        let src = &self.pools[PREFILL].resident;
        let dst = &self.pools[DECODE].resident;
        let high_water = config.prefill.capacity_blocks - config.prefill.capacity_blocks / 5;
        // Keep 25% of decode G2 available for the decode worker's own deposits.
        let ceiling = config.decode.capacity_blocks - config.decode.capacity_blocks.div_ceil(4);
        let batch = MAX_BATCH.min(ceiling.saturating_sub(dst.len()));
        if src.len() < high_water || batch == 0 {
            return None;
        }
        if let Some((submitted, hashes)) = &self.pending
            && now.duration_since(*submitted) < RETRY_AFTER
            && !hashes.iter().all(|h| !src.contains(h) && dst.contains(h))
        {
            return None;
        }
        // Prefer a transfer that expands decode residency. When decode already has the
        // prompt (typical after normal disaggregated serving), a move still frees prefill G2.
        // The duplicate scan is reached only when fewer than one batch are source-only.
        let hashes: Vec<_> = self
            .prefill_only
            .iter()
            .chain(src.iter().filter(|hash| dst.contains(*hash)))
            .take(batch)
            .copied()
            .collect();
        if hashes.is_empty() {
            return None;
        }
        tracing::info!(source, destination = %config.decode.control, prefill_resident = src.len(),
            decode_resident = dst.len(), blocks = hashes.len(), ?hashes, "piggybacking kv.move");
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
        for event in batch.events {
            if let Err(error) = state.apply(role, event, config.block_size) {
                state.failed = true;
                return Err(error.into());
            }
        }
        if state.pools[role].resident.len() > pool.capacity_blocks {
            state.failed = true;
            return Err("observed more managed blocks than slots".into());
        }
        state.pools[role].next_seq += 1;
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
    let callback: BookingHintCallback =
        Arc::new(move |source| state.try_lock()?.book(&config, source, Instant::now()));
    Ok(Arc::new(move |_| Box::new(Spill(callback.clone()))))
}

pub(super) fn register(
    registry: &mut RouterPluginRegistry,
) -> Result<(), RequestClassifierRegistryError> {
    registry.register_request_classifier("kvcr-decode-spill", Arc::new(provider))
}
