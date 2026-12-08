// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The booking-time call into the hint stage, shared by selections and replayed reservations.

use super::*;
use crate::hint_policy::runtime::{BookedCopy, HintInputs, compose_kv_hint};
use crate::kv_hints::{KvCopySource, kv_copy_locations};

/// One booking's facts the hint stage reads.
pub(super) struct BookingHint<'a> {
    pub(super) request_id: &'a str,
    pub(super) worker: WorkerWithDpRank,
    pub(super) isl_tokens: usize,
    pub(super) admission_hashes: &'a [u64],
    pub(super) session_context: Option<&'a SessionContext>,
    /// The booked worker's best copy source, when selection found one. When the partition's
    /// selection commits copies, this is the selected worker's offer, and the booking commits to
    /// it.
    pub(super) kv_copy_source: Option<KvCopySource>,
    /// The request's retained block chain and cache-owner snapshot.
    pub(super) kv_transfer_candidates: Option<&'a KvTransferCandidates>,
}

/// Compose a booking's KV hint from the partition's hint policies before the booking is handed
/// off.
///
/// Fails, so the caller releases the booking, when the hint policy that sends committed copies
/// returns nothing for one. A committed copy the booked worker can no longer take, because its
/// source left or the worker stopped advertising `router_hint`, is dropped with a warning instead,
/// and the booking proceeds without it, as main proceeds without a fetch.
pub(super) fn booking_hint(
    entry: &SelectionEntry,
    booking: BookingHint<'_>,
) -> Result<Option<KvHint>, SelectionError> {
    let committed = entry.responsibilities.commit_kv_copy && booking.kv_copy_source.is_some();
    // No worker in the partition advertises `router_hint`, so the booked worker takes no hint.
    if !entry.hint_capable_workers.load(Ordering::Relaxed) {
        if committed {
            warn_dropped_copy(
                booking.request_id,
                booking.worker,
                "no worker advertises router_hint",
            );
        }
        return Ok(None);
    }
    let policies = &entry.responsibilities.run_hint_policies;
    let admission_hint = entry.scheduler.booking_hint_callback();
    if policies.is_empty() && admission_hint.is_none() {
        return Ok(None);
    }
    // Read the worker snapshot here and release its lock before any hint policy runs, so a slow
    // policy can't hold up worker updates for the partition.
    let (worker_accepts_hints, booked_copy, source_endpoint) = {
        let workers = entry.workers_tx.borrow();
        let metadata = workers.get(&booking.worker.worker_id).and_then(|config| {
            config.kv_hint_transfer_metadata_for_dp_rank(booking.worker.dp_rank)
        });
        let worker_accepts_hints = metadata.is_some();
        let source_endpoint = admission_hint
            .and(metadata)
            .and_then(|metadata| metadata.source_control_endpoint)
            .map(str::to_owned);
        let booked_copy = booking
            .kv_copy_source
            .filter(|_| worker_accepts_hints)
            .map(|copy| {
                let locations = booking
                    .kv_transfer_candidates
                    .and_then(|candidates| kv_copy_locations(&*workers, candidates, &copy));
                BookedCopy::new(copy, locations)
            });
        (worker_accepts_hints, booked_copy, source_endpoint)
    };
    if !worker_accepts_hints {
        if committed {
            warn_dropped_copy(
                booking.request_id,
                booking.worker,
                "the booked worker no longer advertises router_hint",
            );
        }
        return Ok(None);
    }
    // A selection that reads copy offers commits the booked worker to its offer, which the
    // role's copy consumer sends. Otherwise the copy source is best effort.
    let (committed_kv_copy, kv_copy_source) = if entry.responsibilities.commit_kv_copy {
        let committed_kv_copy = booked_copy.filter(|copy| copy.locations().is_some());
        if committed && committed_kv_copy.is_none() {
            warn_dropped_copy(
                booking.request_id,
                booking.worker,
                "its source is no longer reachable",
            );
        }
        (committed_kv_copy, None)
    } else {
        (None, booked_copy)
    };
    let inputs = HintInputs {
        request_id: booking.request_id,
        worker: booking.worker,
        isl_tokens: booking.isl_tokens,
        block_size: entry.block_size,
        worker_accepts_hints,
        session_context: booking.session_context,
        committed_kv_copy,
        kv_copy_source,
    };
    let mut hint = compose_kv_hint(policies, &inputs)
        .map_err(|error| SelectionError::Internal(error.to_string()))?;
    // Ordinary booking hints have priority. Leave the policy's pending work available
    // for another carrier if this envelope is already full.
    if let (Some(callback), Some(endpoint)) = (admission_hint, source_endpoint)
        && hint
            .as_ref()
            .is_none_or(|h| h.actions.len() < dynamo_kv_hints::MAX_KV_HINT_ACTIONS)
    {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            callback(&endpoint, booking.admission_hashes)
        })) {
            Ok(Some(action)) => {
                // KVCR accepts a single remote source per request. An existing
                // fetch keeps priority; request-independent moves can coexist.
                let fetch = |a: &dynamo_kv_hints::KvHintAction| {
                    matches!(a.action_type.as_str(), "kv.fetch" | "kv.evict_on_fetch")
                };
                if fetch(&action) && hint.as_ref().is_some_and(|h| h.actions.iter().any(fetch)) {
                    return Ok(hint);
                }
                hint.get_or_insert_with(|| KvHint::for_request(booking.request_id))
                    .append_numbered(vec![action])
                    .expect("one free action slot checked above");
            }
            Ok(None) => {}
            Err(_) => tracing::warn!(
                request_id = booking.request_id,
                "Admission booking hint callback panicked"
            ),
        }
    }
    Ok(hint)
}

/// Log a committed copy that a booking proceeds without.
fn warn_dropped_copy(request_id: &str, worker: WorkerWithDpRank, reason: &str) {
    tracing::warn!(
        request_id,
        worker_id = worker.worker_id,
        dp_rank = worker.dp_rank,
        reason,
        "Booking without its committed KV copy"
    );
}
