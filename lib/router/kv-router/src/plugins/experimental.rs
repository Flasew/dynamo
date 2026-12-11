// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Experimental router plugin APIs.
//!
//! Items here have no compatibility guarantee: Dynamo can change or remove one in any release,
//! without a deprecation period. Each API has its own submodule and is imported by name, so
//! that a plugin's dependence on it is visible where it is used:
//!
//! ```
//! use dynamo_kv_router::plugins::experimental::dispatch_gate::{DispatchDecision, DispatchGate};
//! ```
//!
//! An experimental API's names move into the module for its kind of plugin,
//! [`super::worker_selection`] or [`super::request_classifier`], when it is ready.

/// How a request classifier holds a queued request back from dispatch.
pub mod dispatch_gate {
    pub use dynamo_admission::{DispatchDecision, DispatchGate, DispatchHead, DispatchRecheck};
}

/// A hint policy: engine-directed KV actions for the worker a request was just booked on. The
/// only plugin hook that runs after worker selection and writes the request's KV hint, so it is
/// how a request-independent action such as KVCR's `kv.move` rides on a request.
pub mod hint_policy {
    pub use crate::plugins::hint_policy::{
        HintContext, HintHost, HintPolicy, HintPolicyConstructor, HintPolicyError,
        HintPolicyParameters, HintPolicyProvider, HintPolicyProviderError, HintPolicyRegistryError,
        KvHintAction,
    };
}

/// vLLM's KV-event wire format and the router's token-block hash, for a plugin that follows
/// worker event streams itself to keep an inventory the router's index does not hold, such as
/// KVCR-owned host blocks.
pub mod kv_events {
    pub use dynamo_kv_events::zmq_wire::{
        BlockHashValue, KvCacheSpecKind, Locality, RawKvEvent, decode_event_batch,
    };
    pub use dynamo_kv_hashing::routing::compute_block_hash_for_seq;
}

/// Per-rank resident block counts and cache-owner capacity, read by a worker-selection policy.
pub use dynamo_worker_selection::experimental::resident_blocks;

/// Credit the conditional-disaggregation decision with KV the decode worker could copy from
/// another worker, for a plugin that follows worker event streams and attaches the fetch itself.
pub use dynamo_worker_selection::experimental::peer_cache;

/// Live frontend-local decode progress, read by a worker-selection picker.
pub use dynamo_worker_selection::experimental::decode_progress;
