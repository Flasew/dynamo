// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::sync::atomic::Ordering;

use anyhow::Result;
use dynamo_runtime::pipeline::SingleIn;
use dynamo_kv_hashing::routing::compute_block_hash_for_seq;
use dynamo_worker_selection::host::{
    ConditionalDisaggDecisionInput, LargeLocalCompute, credit_booking, credit_queue,
    peer_cached_tokens, take_booking_credit,
};

use super::PrefillRouter;
use crate::encoder_router::{INLINE_ENCODER_FALLBACK, InlineEncoderFallback};
use crate::routing_host::{RoutePlan, RoutePlanSignals, is_cancelled};
use dynamo_frontend_protocols::{
    request_state::tracker::RequestPhase, worker::llm_backend::PreprocessedRequest,
};

/// An admitted decode route selected by `RoutingHost` together with the
/// conditional-disagg policy's diagnostic signals.
pub(super) struct ConditionalDisaggDecodeDecision {
    pub plan: RoutePlan,
    pub overlap_tokens: usize,
    pub net_new_tokens: usize,
    pub(super) encoder_binding: Option<Arc<super::PrefillBinding>>,
    /// The decode worker's place for a large local compute, when this is one. Held until
    /// the request's first output.
    pub(super) large_local: Option<LargeLocalCompute>,
}

impl PrefillRouter {
    pub(super) fn allows_encoder_bypass(
        &self,
        expected: Option<&Arc<super::PrefillBinding>>,
    ) -> bool {
        expected.is_none_or(|expected| {
            matches!(self.activation_snapshot(), super::ActivationSnapshot::Active(current)
                if Arc::ptr_eq(&current, expected))
        })
    }
}

fn decode_gate_allows_bypass(
    policy_says_bypass: bool,
    decode_gate_configured: bool,
    decode_busy: Option<bool>,
) -> bool {
    policy_says_bypass && (!decode_gate_configured || matches!(decode_busy, Some(false)))
}

impl PrefillRouter {
    /// Preview one decode route, then admit it only when the topology policy
    /// chooses local decode.
    pub(super) async fn plan_conditional_disagg_decode(
        &self,
        request: &SingleIn<PreprocessedRequest>,
        request_id: &str,
    ) -> Result<Option<ConditionalDisaggDecodeDecision>> {
        let has_raw_media = request.encoder_result.is_none()
            && request
                .multi_modal_data
                .as_ref()
                .is_some_and(|media| media.values().any(|items| !items.is_empty()));
        if has_raw_media
            && (self.handoff_needs_prefill.load(Ordering::Acquire)
                || request
                    .get_optional::<InlineEncoderFallback>(INLINE_ENCODER_FALLBACK)
                    .map_err(anyhow::Error::msg)?
                    .is_some())
        {
            // Keep raw media on Prefill after Encode failure or when Prefill is required.
            return Ok(None);
        }
        let encoder_binding = if request.encoder_result.is_some() || has_raw_media {
            let Some(binding) = self
                .binding()
                .filter(|binding| !binding.encoder_result_requires_prefill)
            else {
                return Ok(None);
            };
            Some(binding)
        } else {
            None
        };

        // Conditional disagg chooses a cache-hot decode worker, so it only
        // applies to a KV-routed decode set.
        if !self.decode_router_mode.is_kv_routing() {
            return Ok(None);
        }

        if request
            .routing
            .as_ref()
            .is_some_and(|routing| routing.prefill_worker_id.is_some())
        {
            tracing::debug!(
                request_id,
                "Skipping conditional disagg because request has a preselected prefill worker"
            );
            return Ok(None);
        }

        let Some(decode_host) = self.decode_routing_host.get() else {
            tracing::debug!(
                request_id,
                "Skipping conditional disagg because decode RoutingHost is unavailable"
            );
            return Ok(None);
        };

        let (routing_token_ids, _) = request.block_mm_routing_info();
        if routing_token_ids.is_empty() {
            return Ok(None);
        }

        let preview = decode_host
            .preview_kv_route(request, RequestPhase::Decode)
            .await?;
        let signals = preview.signals;
        // KV the decode worker lacks but could copy from another worker counts as cached too,
        // when a plugin that will attach that fetch says so.
        let block_size = decode_host.kv_router().block_size();
        let peer_credit = peer_cached_tokens(
            request_id,
            signals.worker.worker_id,
            || {
                compute_block_hash_for_seq(routing_token_ids, block_size, Default::default())
                    .into_iter()
                    .map(|hash| hash.0)
                    .collect()
            },
            routing_token_ids.len(),
            signals.cached_tokens,
        );
        let peer_tokens = peer_credit.decode_tokens;
        if peer_tokens > 0 {
            tracing::debug!(
                request_id,
                peer_tokens,
                "Conditional disagg credits KV another worker holds"
            );
        }
        let mut input = ConditionalDisaggDecisionInput::new(
            routing_token_ids.len(),
            signals.cached_tokens + peer_tokens,
        );
        if self.conditional_disagg_policy.needs_prefill_worker_busy() {
            let busy = match self.peek_prefill_chosen_worker_busy(request).await {
                Ok(busy) => busy,
                Err(error) if is_cancelled(&error) => return Err(error),
                Err(error) => {
                    tracing::debug!(
                        request_id,
                        %error,
                        "Conditional disagg prefill-load probe failed; treating load as unavailable"
                    );
                    None
                }
            };
            tracing::debug!(
                request_id,
                prefill_chosen_worker_busy = ?busy,
                "Conditional disagg prefill-load condition inspected selected prefill worker"
            );
            input = input.with_prefill_chosen_worker_busy(busy);
        }
        if self.conditional_disagg_policy.needs_prefill_wait() {
            // The probe is costed as the prefill queue would cost the request, so it counts
            // what that queue releases before it.
            if peer_credit.prefill_cached_tokens > 0 {
                credit_queue(request_id, peer_credit.prefill_cached_tokens);
            }
            let wait = match self.peek_prefill_wait_tokens(request).await {
                Ok(wait) => wait,
                Err(error) if is_cancelled(&error) => return Err(error),
                Err(error) => {
                    tracing::debug!(
                        request_id,
                        %error,
                        "Conditional disagg prefill-wait probe failed; treating the wait as unavailable"
                    );
                    None
                }
            };
            input = input
                .with_prefill_wait_tokens(wait)
                .with_decode_backlog_tokens(signals.active_prefill_tokens);
        }
        let net_new_tokens = input.net_new_tokens();
        let overlap_tokens =
            (signals.overlap_blocks as usize) * (decode_host.kv_router().block_size() as usize);

        let policy_says_bypass = self
            .conditional_disagg_policy
            .should_bypass_remote_prefill(input)
            .await;
        let decode_gate_configured = self.conditional_disagg_decode_busy_threshold.is_some();
        let decode_busy = if policy_says_bypass {
            self.conditional_disagg_decode_busy_threshold
                .and_then(|threshold| signals.decode_load_exceeds(threshold))
        } else {
            None
        };
        input = input.with_decode_chosen_worker_busy(decode_busy);

        let mut bypass =
            decode_gate_allows_bypass(policy_says_bypass, decode_gate_configured, decode_busy);
        // A large local compute takes one of its decode worker's places, and the prefill
        // hop when they are all taken.
        let mut large_local = None;
        let mut large_local_refused = false;
        if bypass && let Some(limit) = self.conditional_disagg_policy.large_local_limit(input) {
            large_local = self.large_local_computes.try_start(
                signals.worker.worker_id,
                signals.worker.dp_rank,
                limit,
            );
            large_local_refused = large_local.is_none();
            bypass = !large_local_refused;
        }
        let decode_gate_decision = if !policy_says_bypass {
            "bypass_declined_by_policy"
        } else if large_local_refused {
            "bypass_denied_large_local_limit"
        } else if !decode_gate_configured {
            "bypass_allowed_decode_gate_disabled"
        } else if decode_busy.is_none() {
            "bypass_denied_decode_busy_unknown"
        } else if decode_busy == Some(true) {
            "bypass_denied_decode_busy"
        } else {
            "bypass_allowed_decode_not_busy"
        };

        log_conditional_disagg_decision(
            request_id,
            signals,
            net_new_tokens,
            overlap_tokens,
            input,
            decode_busy,
            self.conditional_disagg_decode_busy_threshold,
            decode_gate_decision,
            bypass,
        );

        if bypass {
            // The booking counts the tokens this worker will compute, so it has to know what
            // the decision counted as cached.
            if peer_tokens > 0 {
                credit_booking(request_id, signals.cached_tokens + peer_tokens);
            }
            let plan = decode_host
                .plan_kv_route_from_preview(request, preview)
                .await;
            // Left behind only when the route failed before its booking.
            take_booking_credit(request_id);
            let plan = plan?;
            return Ok(Some(ConditionalDisaggDecodeDecision {
                plan,
                overlap_tokens,
                net_new_tokens,
                encoder_binding,
                large_local,
            }));
        }

        // The request takes the prefill hop. The prefill queue orders it by what that worker
        // will compute, which is less than its own cache suggests when it can fetch the prefix.
        if peer_credit.prefill_cached_tokens > 0 {
            credit_queue(request_id, peer_credit.prefill_cached_tokens);
        }
        Ok(None)
    }

    async fn peek_prefill_wait_tokens(
        &self,
        request: &SingleIn<PreprocessedRequest>,
    ) -> Result<Option<usize>> {
        let Some(binding) = self.binding() else {
            return Ok(None);
        };
        binding.router.prefill_wait_tokens(request).await
    }

    async fn peek_prefill_chosen_worker_busy(
        &self,
        request: &SingleIn<PreprocessedRequest>,
    ) -> Result<Option<bool>> {
        let Some(threshold) = self.conditional_disagg_prefill_busy_threshold else {
            return Ok(None);
        };
        let Some(binding) = self.binding() else {
            return Ok(None);
        };
        Ok(Some(
            binding
                .router
                .prefill_worker_busy(request, threshold)
                .await?,
        ))
    }
}

#[expect(clippy::too_many_arguments)]
fn log_conditional_disagg_decision(
    request_id: &str,
    signals: RoutePlanSignals,
    net_new_tokens: usize,
    overlap_tokens: usize,
    input: ConditionalDisaggDecisionInput,
    decode_busy: Option<bool>,
    decode_busy_threshold: Option<f64>,
    decode_gate_decision: &str,
    bypass: bool,
) {
    tracing::debug!(
        request_id,
        worker_id = signals.worker.worker_id,
        dp_rank = signals.worker.dp_rank,
        prompt_tokens = input.prompt_tokens,
        net_new_tokens,
        overlap_tokens,
        prefill_chosen_worker_busy = ?input.prefill_chosen_worker_busy,
        prefill_wait_tokens = ?input.prefill_wait_tokens,
        decode_backlog_tokens = ?input.decode_backlog_tokens,
        decode_chosen_worker_busy = ?decode_busy,
        cached_tokens = signals.cached_tokens,
        potential_decode_blocks = signals.potential_decode_blocks,
        decode_busy_threshold = ?decode_busy_threshold,
        decode_gate_decision,
        bypass,
        "Conditional disagg decision"
    );
}

#[cfg(test)]
mod tests {
    use super::decode_gate_allows_bypass;

    #[test]
    fn decode_gate_calm_and_policy_bypass_allows_bypass() {
        assert!(decode_gate_allows_bypass(true, true, Some(false)));
    }

    #[test]
    fn decode_gate_busy_vetoes_policy_bypass() {
        assert!(!decode_gate_allows_bypass(true, true, Some(true)));
    }

    #[test]
    fn decode_gate_does_not_bypass_when_policy_declines() {
        assert!(!decode_gate_allows_bypass(false, true, Some(false)));
        assert!(!decode_gate_allows_bypass(false, true, Some(true)));
        assert!(!decode_gate_allows_bypass(false, true, None));
    }

    #[test]
    fn disabled_decode_gate_does_not_block_bypass() {
        assert!(decode_gate_allows_bypass(true, false, None));
        assert!(decode_gate_allows_bypass(true, false, Some(true)));
    }

    #[test]
    fn configured_decode_gate_signal_unavailable_vetoes_bypass() {
        assert!(!decode_gate_allows_bypass(true, true, None));
    }
}
