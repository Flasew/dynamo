// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unstable worker-selection extensions.
//!
//! Items in this module have no compatibility guarantee. They may change or be removed in any
//! release. Each extension lives in its own submodule.

pub mod decode_progress;
pub mod resident_blocks;

/// Credit the conditional-disaggregation decision with KV the decode worker could copy from
/// another worker.
pub mod peer_cache {
    pub use crate::conditional_disagg::{
        PeerCacheCredit, PeerCacheQuery, PeerCachedTokens, set_peer_cached_tokens,
    };
}
