// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Conditional-disagg bypass policy.
//!
//! Decides whether a request should skip remote prefill and run prefill
//! locally on the chosen decode worker. The trait operates over summary
//! signals so future policies can plug in without changing the router call site.

use async_trait::async_trait;

use std::collections::HashMap;
use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use serde::{Deserialize, Serialize};

/// Default effective-ISL absolute threshold (tokens). A request bypasses to
/// AGG only if its net-new prefill stays under this cap.
pub const DEFAULT_CONDITIONAL_DISAGG_EFF_ISL_THRESHOLD: usize = 2048;

/// Default effective-ISL ratio threshold. A request bypasses to AGG only if
/// `eff_isl / prompt_tokens` stays under this fraction.
pub const DEFAULT_CONDITIONAL_DISAGG_EFF_ISL_RATIO_THRESHOLD: f64 = 0.7;

/// Default for [`ConditionalDisaggConfig::decode_cost_factor`]: the decode worker computes a
/// prompt token as fast as the prefill worker does.
pub const DEFAULT_CONDITIONAL_DISAGG_DECODE_COST_FACTOR: f64 = 1.0;

/// Default for [`ConditionalDisaggConfig::max_large_local`]: one large local compute per
/// decode worker at a time.
pub const DEFAULT_CONDITIONAL_DISAGG_MAX_LARGE_LOCAL: usize = 1;

/// Environment variable that sets [`ConditionalDisaggConfig::decode_cost_factor`].
pub const CONDITIONAL_DISAGG_DECODE_COST_FACTOR_ENV: &str =
    "DYN_ROUTER_CONDITIONAL_DISAGG_DECODE_COST_FACTOR";

/// Environment variable that sets [`ConditionalDisaggConfig::max_large_local`].
pub const CONDITIONAL_DISAGG_MAX_LARGE_LOCAL_ENV: &str =
    "DYN_ROUTER_CONDITIONAL_DISAGG_MAX_LARGE_LOCAL";

/// Which conditional-disagg bypass policy to run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConditionalDisaggPolicyKind {
    /// Bypass when effective ISL is below both the absolute and ratio thresholds.
    #[default]
    IslBounding,
    /// Bypass when the chosen prefill worker is over the prefill-busy line.
    PrefillLoad,
    /// Bypass when either `isl_bounding` or `prefill_load` would bypass.
    IslOrLoad,
    /// Bypass when `isl_bounding` would, or when the request would wait longer for the
    /// prefill worker than the decode worker needs to compute it.
    IslOrWait,
}

impl fmt::Display for ConditionalDisaggPolicyKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IslBounding => f.write_str("isl_bounding"),
            Self::PrefillLoad => f.write_str("prefill_load"),
            Self::IslOrLoad => f.write_str("isl_or_load"),
            Self::IslOrWait => f.write_str("isl_or_wait"),
        }
    }
}

impl FromStr for ConditionalDisaggPolicyKind {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "isl_bounding" => Ok(Self::IslBounding),
            "prefill_load" => Ok(Self::PrefillLoad),
            "isl_or_load" => Ok(Self::IslOrLoad),
            "isl_or_wait" => Ok(Self::IslOrWait),
            _ => Err(format!(
                "unknown conditional_disagg_policy: {s:?}, expected 'isl_bounding', 'prefill_load', 'isl_or_load', or 'isl_or_wait'"
            )),
        }
    }
}

pub fn default_conditional_disagg_eff_isl_threshold() -> usize {
    DEFAULT_CONDITIONAL_DISAGG_EFF_ISL_THRESHOLD
}

pub fn default_conditional_disagg_eff_isl_ratio_threshold() -> f64 {
    DEFAULT_CONDITIONAL_DISAGG_EFF_ISL_RATIO_THRESHOLD
}

/// The router configuration conditional disaggregation reads. Field names drop the
/// `conditional_disagg_` prefix of the flat configuration they come from.
#[derive(Debug, Clone, PartialEq)]
pub struct ConditionalDisaggConfig {
    /// Whether the prefill leg may bypass remote prefill.
    pub enabled: bool,
    /// Which bypass policy decides.
    pub policy: ConditionalDisaggPolicyKind,
    /// Effective ISL at or above which `isl_bounding` never bypasses.
    pub eff_isl_threshold: usize,
    /// Effective-to-total ISL ratio at or above which `isl_bounding` never bypasses.
    pub eff_isl_ratio_threshold: f64,
    /// Prefill-busy fraction the `prefill_load` policy reads; `None` disables the signal.
    pub prefill_busy_threshold: Option<f64>,
    /// Decode-busy fraction the gate reads; `None` disables it.
    pub decode_busy_threshold: Option<f64>,
    /// `isl_or_wait`: how many times longer the decode worker takes to compute a prompt token
    /// than the prefill worker. Above 1.0 when the decode worker's GPU is slower at prefill,
    /// or shared with the output it is generating.
    pub decode_cost_factor: f64,
    /// `isl_or_wait`: how many computes at or above `eff_isl_threshold` one decode worker runs
    /// at once. Zero leaves `isl_or_wait` deciding as `isl_bounding`.
    pub max_large_local: usize,
}

impl ConditionalDisaggConfig {
    /// Applies the two `isl_or_wait` settings the flat router configuration does not carry:
    /// `get_env` looks up [`CONDITIONAL_DISAGG_DECODE_COST_FACTOR_ENV`] and
    /// [`CONDITIONAL_DISAGG_MAX_LARGE_LOCAL_ENV`]. A value that does not parse, or a factor
    /// that is not a positive finite number, is refused.
    pub fn with_env_overrides(
        mut self,
        get_env: impl Fn(&str) -> Option<String>,
    ) -> Result<Self, String> {
        if let Some(value) = get_env(CONDITIONAL_DISAGG_DECODE_COST_FACTOR_ENV) {
            self.decode_cost_factor = value
                .trim()
                .parse::<f64>()
                .ok()
                .filter(|factor| factor.is_finite() && *factor > 0.0)
                .ok_or_else(|| {
                    format!(
                        "{CONDITIONAL_DISAGG_DECODE_COST_FACTOR_ENV} must be a positive number, got {value:?}"
                    )
                })?;
        }
        if let Some(value) = get_env(CONDITIONAL_DISAGG_MAX_LARGE_LOCAL_ENV) {
            self.max_large_local = value.trim().parse::<usize>().map_err(|_| {
                format!(
                    "{CONDITIONAL_DISAGG_MAX_LARGE_LOCAL_ENV} must be a whole number, got {value:?}"
                )
            })?;
        }
        Ok(self)
    }
}

impl Default for ConditionalDisaggConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            policy: ConditionalDisaggPolicyKind::default(),
            eff_isl_threshold: default_conditional_disagg_eff_isl_threshold(),
            eff_isl_ratio_threshold: default_conditional_disagg_eff_isl_ratio_threshold(),
            prefill_busy_threshold: None,
            decode_busy_threshold: None,
            decode_cost_factor: DEFAULT_CONDITIONAL_DISAGG_DECODE_COST_FACTOR,
            max_large_local: DEFAULT_CONDITIONAL_DISAGG_MAX_LARGE_LOCAL,
        }
    }
}

/// Inputs passed to a `ConditionalDisaggPolicy` when deciding whether to
/// bypass remote prefill.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ConditionalDisaggDecisionInput {
    /// Total prompt token count.
    pub prompt_tokens: usize,

    /// Effective cache credit on the chosen decode worker, in weighted tokens.
    pub decode_chosen_cached_tokens: usize,

    /// Whether the prefill worker the router would pick for this request is
    /// over the prefill-busy line. `None` means the signal is unavailable.
    pub prefill_chosen_worker_busy: Option<bool>,

    /// Whether the decode worker the router would pick for this request is
    /// over the decode-busy line. `None` means the gate is disabled or the
    /// signal is unavailable.
    pub decode_chosen_worker_busy: Option<bool>,

    /// Tokens the prefill worker the router would pick computes before it reaches this
    /// request: what is booked on it, and its share of what the router's prefill queue
    /// releases first. `None` means the signal is unavailable.
    pub prefill_wait_tokens: Option<usize>,

    /// Tokens booked for local prefill on the chosen decode worker whose first token has
    /// not come. `None` means the signal is unavailable.
    pub decode_backlog_tokens: Option<usize>,
}

impl ConditionalDisaggDecisionInput {
    pub fn new(prompt_tokens: usize, decode_chosen_cached_tokens: usize) -> Self {
        Self {
            prompt_tokens,
            decode_chosen_cached_tokens,
            prefill_chosen_worker_busy: None,
            decode_chosen_worker_busy: None,
            prefill_wait_tokens: None,
            decode_backlog_tokens: None,
        }
    }

    pub fn with_prefill_wait_tokens(mut self, tokens: Option<usize>) -> Self {
        self.prefill_wait_tokens = tokens;
        self
    }

    pub fn with_decode_backlog_tokens(mut self, tokens: Option<usize>) -> Self {
        self.decode_backlog_tokens = tokens;
        self
    }

    pub fn with_prefill_chosen_worker_busy(mut self, busy: Option<bool>) -> Self {
        self.prefill_chosen_worker_busy = busy;
        self
    }

    pub fn with_decode_chosen_worker_busy(mut self, busy: Option<bool>) -> Self {
        self.decode_chosen_worker_busy = busy;
        self
    }

    /// Effective net-new prefill in tokens after the decode-side weighted
    /// cache hit is subtracted.
    pub fn net_new_tokens(self) -> usize {
        self.prompt_tokens
            .saturating_sub(self.decode_chosen_cached_tokens.min(self.prompt_tokens))
    }
}

/// What the router asks a peer-cache provider about one arriving request.
#[derive(Debug, Clone, Copy)]
pub struct PeerCacheQuery<'a> {
    pub request_id: &'a str,
    /// The decode worker the request would be prefilled on if it skips the prefill hop.
    pub worker_id: u64,
    /// The prompt's token-block hashes.
    pub block_hashes: &'a [u64],
    pub prompt_tokens: usize,
    /// That decode worker's own cache credit, in tokens.
    pub cached_tokens: usize,
}

/// What a peer-cache provider answers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PeerCacheCredit {
    /// Tokens past the decode worker's own cache credit that it would not have to compute,
    /// because it can copy them from another worker or holds them where the router's index does
    /// not look.
    pub decode_tokens: usize,
    /// Tokens of the prompt a prefill worker would not have to compute if the request takes
    /// the prefill hop, counted the same way.
    pub prefill_cached_tokens: usize,
}

pub type PeerCachedTokens = dyn Fn(&PeerCacheQuery<'_>) -> PeerCacheCredit + Send + Sync;

static PEER_CACHED_TOKENS: RwLock<Option<Arc<PeerCachedTokens>>> = RwLock::new(None);

/// Install the provider of peer cache credit, or remove it with `None`. A plugin that keeps its
/// own inventory of where KV lives installs one, and then attaches the fetch that makes the
/// credit true to the request's booking.
pub fn set_peer_cached_tokens(provider: Option<Arc<PeerCachedTokens>>) {
    if let Ok(mut slot) = PEER_CACHED_TOKENS.write() {
        *slot = provider;
    }
}

/// Peer cache credit for one request: none without a provider. `block_hashes` is called only
/// when one is installed.
pub fn peer_cached_tokens(
    request_id: &str,
    worker_id: u64,
    block_hashes: impl FnOnce() -> Vec<u64>,
    prompt_tokens: usize,
    cached_tokens: usize,
) -> PeerCacheCredit {
    let provider = PEER_CACHED_TOKENS.read().ok().and_then(|slot| slot.clone());
    provider.map_or_else(PeerCacheCredit::default, |provider| {
        provider(&PeerCacheQuery {
            request_id,
            worker_id,
            block_hashes: &block_hashes(),
            prompt_tokens,
            cached_tokens,
        })
    })
}

/// What the router should count as cached for a request beyond the booked worker's own cache,
/// as its peer-cache provider said when the request arrived.
#[derive(Clone, Copy)]
struct Credit {
    cached_tokens: usize,
    /// Whether the booking counts it too, or only the queue's order.
    booking: bool,
}

static CREDITS: Mutex<Option<HashMap<String, Credit>>> = Mutex::new(None);
static CREDIT_COUNT: AtomicUsize = AtomicUsize::new(0);
/// A request that never reaches a booking leaves its entry behind; start over past this many.
const MAX_CREDITS: usize = 1 << 16;

fn record_credit(request_id: &str, credit: Credit) {
    if let Ok(mut credits) = CREDITS.lock() {
        let credits = credits.get_or_insert_with(HashMap::new);
        if credits.len() >= MAX_CREDITS {
            credits.clear();
        }
        credits.insert(request_id.to_owned(), credit);
        CREDIT_COUNT.store(credits.len(), Ordering::Release);
    }
}

/// Record the cache credit, in tokens, behind a request's decision to skip the prefill hop.
/// Its booking counts the tokens the worker will compute, not the ones it fetches.
pub fn credit_booking(request_id: &str, cached_tokens: usize) {
    record_credit(
        request_id,
        Credit {
            cached_tokens,
            booking: true,
        },
    );
}

/// Record the cache credit, in tokens, of a request that takes the prefill hop. Only the queue
/// reads it, to order requests by what they will compute. The booking does not: by the time a
/// queued request is booked the peer may have dropped the blocks, and a booking that counts
/// them lets more requests into the engine than it can run at once.
pub fn credit_queue(request_id: &str, cached_tokens: usize) {
    record_credit(
        request_id,
        Credit {
            cached_tokens,
            booking: false,
        },
    );
}

/// The cache credit recorded for a request, if any. Free when nothing is recorded.
pub fn peek_credit(request_id: &str) -> Option<usize> {
    if CREDIT_COUNT.load(Ordering::Acquire) == 0 {
        return None;
    }
    let credits = CREDITS.lock().ok()?;
    Some(credits.as_ref()?.get(request_id)?.cached_tokens)
}

/// Forget the credit recorded for a request, and return it if its booking is to count it.
pub fn take_booking_credit(request_id: &str) -> Option<usize> {
    if CREDIT_COUNT.load(Ordering::Acquire) == 0 {
        return None;
    }
    let mut credits = CREDITS.lock().ok()?;
    let credits = credits.as_mut()?;
    let credit = credits.remove(request_id);
    CREDIT_COUNT.store(credits.len(), Ordering::Release);
    credit
        .filter(|credit| credit.booking)
        .map(|credit| credit.cached_tokens)
}

#[async_trait]
pub trait ConditionalDisaggPolicy: Send + Sync {
    fn is_enabled(&self) -> bool;

    /// Decide whether the request should skip remote prefill.
    async fn should_bypass_remote_prefill(&self, input: ConditionalDisaggDecisionInput) -> bool;

    /// True iff this policy consumes
    /// [`ConditionalDisaggDecisionInput::prefill_chosen_worker_busy`].
    fn needs_prefill_worker_busy(&self) -> bool {
        false
    }

    /// True iff this policy consumes
    /// [`ConditionalDisaggDecisionInput::prefill_wait_tokens`] and
    /// [`ConditionalDisaggDecisionInput::decode_backlog_tokens`].
    fn needs_prefill_wait(&self) -> bool {
        false
    }

    /// For a request this policy lets skip remote prefill: how many large local computes
    /// its decode worker may run at once, this one included, when it is one. `None` when
    /// the bypass does not count against that limit. The host takes the place with
    /// [`LargeLocalComputes::try_start`] and sends the request on the prefill hop when
    /// there is none.
    fn large_local_limit(&self, _input: ConditionalDisaggDecisionInput) -> Option<usize> {
        None
    }
}

/// How many large local computes each decode worker runs, for the limit `isl_or_wait` sets.
/// A compute counts from the decision that started it until its guard is dropped, which the
/// host does at the request's first output.
#[derive(Debug, Default)]
pub struct LargeLocalComputes {
    running: Mutex<HashMap<(u64, u32), usize>>,
}

impl LargeLocalComputes {
    /// The large local computes running on one rank of a worker.
    pub fn running(&self, worker_id: u64, dp_rank: u32) -> usize {
        let running = self
            .running
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        running.get(&(worker_id, dp_rank)).copied().unwrap_or(0)
    }

    /// Counts one more large local compute on the rank, unless `limit` already run there.
    /// The compute is over when the returned guard is dropped.
    pub fn try_start(
        self: &Arc<Self>,
        worker_id: u64,
        dp_rank: u32,
        limit: usize,
    ) -> Option<LargeLocalCompute> {
        let mut running = self
            .running
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let count = running.entry((worker_id, dp_rank)).or_insert(0);
        if *count >= limit {
            if *count == 0 {
                running.remove(&(worker_id, dp_rank));
            }
            return None;
        }
        *count += 1;
        Some(LargeLocalCompute {
            computes: Arc::clone(self),
            worker: (worker_id, dp_rank),
        })
    }
}

/// One running large local compute. Dropping it frees its place on the decode worker.
#[derive(Debug)]
pub struct LargeLocalCompute {
    computes: Arc<LargeLocalComputes>,
    worker: (u64, u32),
}

impl Drop for LargeLocalCompute {
    fn drop(&mut self) {
        let mut running = self
            .computes
            .running
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(count) = running.get_mut(&self.worker) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                running.remove(&self.worker);
            }
        }
    }
}

/// Build the configured conditional-disagg policy. Returns a disabled policy
/// when conditional disagg is not enabled.
pub fn make_conditional_disagg_policy(
    config: Option<&ConditionalDisaggConfig>,
) -> Box<dyn ConditionalDisaggPolicy> {
    let Some(config) = config else {
        return Box::new(IslBoundingPolicy::disabled());
    };
    match config.policy {
        ConditionalDisaggPolicyKind::IslBounding => {
            Box::new(IslBoundingPolicy::from_config(config))
        }
        ConditionalDisaggPolicyKind::PrefillLoad => {
            Box::new(PrefillLoadPolicy::from_config(config))
        }
        ConditionalDisaggPolicyKind::IslOrLoad => Box::new(IslOrLoadPolicy::from_config(config)),
        ConditionalDisaggPolicyKind::IslOrWait => Box::new(IslOrWaitPolicy::from_config(config)),
    }
}

pub fn policy_needs_prefill_worker_busy(config: Option<&ConditionalDisaggConfig>) -> bool {
    make_conditional_disagg_policy(config).needs_prefill_worker_busy()
}

/// Conditional-disagg policy that compares the two ways to serve a request by the time each
/// takes, counted in tokens the prefill worker computes.
///
/// `isl_bounding` sends a request to its decode worker when computing its new input there
/// costs less than the prefill hop's fixed cost, which `eff_isl_threshold` states in tokens.
/// That holds for an idle prefill worker. This policy adds what the hop costs under load:
/// a request of `eff_isl_threshold` net-new tokens or more also goes to its decode worker
/// when
///
/// ```text
/// (net-new tokens + decode backlog) x decode_cost_factor
///     < eff_isl_threshold + tokens booked on the prefill worker + tokens queued ahead
/// ```
///
/// The left side is when the decode worker would be done with it, behind the local prefills
/// it has already been given; the right side is when the prefill worker would start on it.
/// Below `eff_isl_threshold` `isl_bounding` decides alone, its ratio test included: a request
/// it lets through is always let through, and one it holds back there takes the hop whatever
/// the load. One at or above `eff_isl_threshold` is a large local compute, of which a decode
/// worker runs at most `max_large_local` at once.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IslOrWaitPolicy {
    isl: IslBoundingPolicy,
    decode_cost_factor: f64,
    max_large_local: usize,
}

impl IslOrWaitPolicy {
    pub fn new(isl: IslBoundingPolicy, decode_cost_factor: f64, max_large_local: usize) -> Self {
        Self {
            isl,
            decode_cost_factor,
            max_large_local,
        }
    }

    pub fn from_config(config: &ConditionalDisaggConfig) -> Self {
        Self {
            isl: IslBoundingPolicy::from_config(config),
            decode_cost_factor: config.decode_cost_factor,
            max_large_local: config.max_large_local,
        }
    }

    pub fn disabled() -> Self {
        Self {
            isl: IslBoundingPolicy::disabled(),
            decode_cost_factor: DEFAULT_CONDITIONAL_DISAGG_DECODE_COST_FACTOR,
            max_large_local: DEFAULT_CONDITIONAL_DISAGG_MAX_LARGE_LOCAL,
        }
    }

    /// Whether the request would wait longer for the prefill worker than its decode worker
    /// needs to compute it. Without both load signals the answer is no.
    fn wait_exceeds_local_cost(&self, input: ConditionalDisaggDecisionInput) -> bool {
        let (Some(wait), Some(backlog)) = (input.prefill_wait_tokens, input.decode_backlog_tokens)
        else {
            return false;
        };
        let local = input.net_new_tokens().saturating_add(backlog) as f64 * self.decode_cost_factor;
        let hop = self.isl.eff_isl_threshold.saturating_add(wait) as f64;
        local < hop
    }
}

impl Default for IslOrWaitPolicy {
    fn default() -> Self {
        Self::disabled()
    }
}

#[async_trait]
impl ConditionalDisaggPolicy for IslOrWaitPolicy {
    fn is_enabled(&self) -> bool {
        self.isl.is_enabled()
    }

    async fn should_bypass_remote_prefill(&self, input: ConditionalDisaggDecisionInput) -> bool {
        if !self.isl.is_enabled() {
            return false;
        }
        // The wait is compared only for a request that `isl_bounding` holds back for its
        // size. Below the threshold its ratio test stands, as with an idle prefill worker.
        self.isl.should_bypass_remote_prefill(input).await
            || (self.max_large_local > 0
                && input.net_new_tokens() >= self.isl.eff_isl_threshold
                && self.wait_exceeds_local_cost(input))
    }

    fn needs_prefill_wait(&self) -> bool {
        self.isl.is_enabled() && self.max_large_local > 0
    }

    fn large_local_limit(&self, input: ConditionalDisaggDecisionInput) -> Option<usize> {
        // `isl_bounding` lets nothing of this size through, so the wait rule did.
        (input.net_new_tokens() >= self.isl.eff_isl_threshold).then_some(self.max_large_local)
    }
}

/// v1 conditional-disagg policy. Bypasses to AGG when the request is both
/// small in absolute net-new prefill and mostly cached on the decode worker.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IslBoundingPolicy {
    enabled: bool,
    eff_isl_threshold: usize,
    eff_isl_ratio_threshold: f64,
}

impl IslBoundingPolicy {
    pub fn new(enabled: bool, eff_isl_threshold: usize, eff_isl_ratio_threshold: f64) -> Self {
        Self {
            enabled,
            eff_isl_threshold,
            eff_isl_ratio_threshold,
        }
    }

    pub fn from_config(config: &ConditionalDisaggConfig) -> Self {
        Self {
            enabled: config.enabled,
            eff_isl_threshold: config.eff_isl_threshold,
            eff_isl_ratio_threshold: config.eff_isl_ratio_threshold,
        }
    }

    pub fn disabled() -> Self {
        Self {
            enabled: false,
            eff_isl_threshold: DEFAULT_CONDITIONAL_DISAGG_EFF_ISL_THRESHOLD,
            eff_isl_ratio_threshold: DEFAULT_CONDITIONAL_DISAGG_EFF_ISL_RATIO_THRESHOLD,
        }
    }
}

impl Default for IslBoundingPolicy {
    fn default() -> Self {
        Self::disabled()
    }
}

#[async_trait]
impl ConditionalDisaggPolicy for IslBoundingPolicy {
    fn is_enabled(&self) -> bool {
        self.enabled
    }

    async fn should_bypass_remote_prefill(&self, input: ConditionalDisaggDecisionInput) -> bool {
        if !self.enabled {
            return false;
        }
        let eff_isl = input.net_new_tokens();
        if eff_isl >= self.eff_isl_threshold {
            return false;
        }
        // A ratio threshold of 1.0 or more switches the ratio test off, so a request with no
        // cached prefix at all can still be prefilled locally when it is small enough.
        if self.eff_isl_ratio_threshold >= 1.0 {
            return true;
        }
        let denom = input.prompt_tokens.max(1) as f64;
        let ratio = eff_isl as f64 / denom;
        ratio < self.eff_isl_ratio_threshold
    }
}

/// v1.5 conditional-disagg policy. Bypasses to AGG when the prefill worker
/// the router would pick for this request is already over the prefill-busy line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillLoadPolicy {
    enabled: bool,
}

impl PrefillLoadPolicy {
    pub fn new(enabled: bool) -> Self {
        Self { enabled }
    }

    pub fn from_config(config: &ConditionalDisaggConfig) -> Self {
        Self {
            enabled: config.enabled,
        }
    }

    pub fn disabled() -> Self {
        Self { enabled: false }
    }
}

impl Default for PrefillLoadPolicy {
    fn default() -> Self {
        Self::disabled()
    }
}

#[async_trait]
impl ConditionalDisaggPolicy for PrefillLoadPolicy {
    fn is_enabled(&self) -> bool {
        self.enabled
    }

    async fn should_bypass_remote_prefill(&self, input: ConditionalDisaggDecisionInput) -> bool {
        if !self.enabled {
            return false;
        }
        input.prefill_chosen_worker_busy.unwrap_or(false)
    }

    fn needs_prefill_worker_busy(&self) -> bool {
        self.enabled
    }
}

/// v1.5 composition policy: bypass when either the ISL policy or the load
/// policy wants bypass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IslOrLoadPolicy {
    isl: IslBoundingPolicy,
    load: PrefillLoadPolicy,
}

impl IslOrLoadPolicy {
    pub fn new(isl: IslBoundingPolicy, load: PrefillLoadPolicy) -> Self {
        Self { isl, load }
    }

    pub fn from_config(config: &ConditionalDisaggConfig) -> Self {
        Self {
            isl: IslBoundingPolicy::from_config(config),
            load: PrefillLoadPolicy::from_config(config),
        }
    }

    pub fn disabled() -> Self {
        Self {
            isl: IslBoundingPolicy::disabled(),
            load: PrefillLoadPolicy::disabled(),
        }
    }
}

impl Default for IslOrLoadPolicy {
    fn default() -> Self {
        Self::disabled()
    }
}

#[async_trait]
impl ConditionalDisaggPolicy for IslOrLoadPolicy {
    fn is_enabled(&self) -> bool {
        self.isl.is_enabled() || self.load.is_enabled()
    }

    async fn should_bypass_remote_prefill(&self, input: ConditionalDisaggDecisionInput) -> bool {
        self.isl.should_bypass_remote_prefill(input).await
            || self.load.should_bypass_remote_prefill(input).await
    }

    fn needs_prefill_worker_busy(&self) -> bool {
        self.isl.needs_prefill_worker_busy() || self.load.needs_prefill_worker_busy()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(prompt_tokens: usize, cached_tokens: usize) -> ConditionalDisaggDecisionInput {
        ConditionalDisaggDecisionInput::new(prompt_tokens, cached_tokens)
    }

    fn input_from_blocks(
        prompt_tokens: usize,
        overlap_blocks: u32,
        block_size: usize,
    ) -> ConditionalDisaggDecisionInput {
        input(
            prompt_tokens,
            (overlap_blocks as usize).saturating_mul(block_size),
        )
    }

    #[tokio::test]
    async fn disabled_never_bypasses() {
        let policy = IslBoundingPolicy::new(false, 2048, 0.7);
        assert!(
            !policy
                .should_bypass_remote_prefill(input_from_blocks(100, 0, 64))
                .await
        );
    }

    #[tokio::test]
    async fn small_and_mostly_cached_bypasses() {
        let policy = IslBoundingPolicy::new(true, 2048, 0.7);
        assert!(
            policy
                .should_bypass_remote_prefill(input_from_blocks(1000, 14, 64))
                .await
        );
    }

    #[tokio::test]
    async fn large_eff_isl_does_not_bypass_even_if_ratio_low() {
        let policy = IslBoundingPolicy::new(true, 2048, 0.99);
        assert!(
            !policy
                .should_bypass_remote_prefill(input_from_blocks(100_000, 1000, 64))
                .await
        );
    }

    #[tokio::test]
    async fn small_eff_isl_but_ratio_at_or_above_threshold_does_not_bypass() {
        let policy = IslBoundingPolicy::new(true, 2048, 0.7);
        assert!(
            !policy
                .should_bypass_remote_prefill(input_from_blocks(200, 0, 64))
                .await
        );
    }

    #[tokio::test]
    async fn a_ratio_threshold_of_one_leaves_only_the_token_threshold() {
        let policy = IslBoundingPolicy::new(true, 2048, 1.0);
        // Nothing cached: the ratio is exactly 1.0, which no threshold below 1.0 admits.
        assert!(
            policy
                .should_bypass_remote_prefill(input_from_blocks(1024, 0, 64))
                .await
        );
        assert!(
            !policy
                .should_bypass_remote_prefill(input_from_blocks(4096, 0, 64))
                .await
        );
    }

    #[tokio::test]
    async fn boundary_eff_isl_equals_threshold_does_not_bypass() {
        let policy = IslBoundingPolicy::new(true, 2048, 0.99);
        // 1000 cached blocks of 64 leave exactly 2048 new tokens, at a ratio far below 0.99, so
        // only the threshold comparison can refuse the bypass.
        assert!(
            !policy
                .should_bypass_remote_prefill(input_from_blocks(66_048, 1000, 64))
                .await
        );
    }

    #[tokio::test]
    async fn zero_prompt_tokens_does_not_panic() {
        let policy = IslBoundingPolicy::new(true, 2048, 0.7);
        assert!(
            policy
                .should_bypass_remote_prefill(input_from_blocks(0, 0, 64))
                .await
        );
    }

    #[tokio::test]
    async fn overlap_exceeding_prompt_clamps_to_zero_eff_isl() {
        let policy = IslBoundingPolicy::new(true, 2048, 0.7);
        assert!(
            policy
                .should_bypass_remote_prefill(input_from_blocks(500, 10, 64))
                .await
        );
    }

    #[tokio::test]
    async fn weighted_cached_tokens_do_not_round_up_to_full_block() {
        let policy = IslBoundingPolicy::new(true, 2048, 0.99);
        assert!(!policy.should_bypass_remote_prefill(input(2100, 48)).await);
    }

    fn input_with_busy(
        prompt_tokens: usize,
        overlap_blocks: u32,
        block_size: usize,
        busy: Option<bool>,
    ) -> ConditionalDisaggDecisionInput {
        input_from_blocks(prompt_tokens, overlap_blocks, block_size)
            .with_prefill_chosen_worker_busy(busy)
    }

    #[tokio::test]
    async fn prefill_load_disabled_never_bypasses() {
        let policy = PrefillLoadPolicy::new(false);
        assert!(
            !policy
                .should_bypass_remote_prefill(input_with_busy(1000, 0, 64, Some(true)))
                .await
        );
    }

    #[tokio::test]
    async fn prefill_load_signal_none_does_not_bypass() {
        let policy = PrefillLoadPolicy::new(true);
        assert!(
            !policy
                .should_bypass_remote_prefill(input_with_busy(1000, 0, 64, None))
                .await
        );
    }

    #[tokio::test]
    async fn prefill_load_worker_calm_does_not_bypass() {
        let policy = PrefillLoadPolicy::new(true);
        assert!(
            !policy
                .should_bypass_remote_prefill(input_with_busy(1000, 0, 64, Some(false)))
                .await
        );
    }

    #[tokio::test]
    async fn prefill_load_worker_busy_bypasses() {
        let policy = PrefillLoadPolicy::new(true);
        assert!(
            policy
                .should_bypass_remote_prefill(input_with_busy(1000, 0, 64, Some(true)))
                .await
        );
    }

    #[tokio::test]
    async fn prefill_load_independent_of_isl_fields() {
        let policy = PrefillLoadPolicy::new(true);
        assert!(
            policy
                .should_bypass_remote_prefill(input_with_busy(100_000, 0, 64, Some(true)))
                .await
        );
        assert!(
            !policy
                .should_bypass_remote_prefill(input_with_busy(100_000, 0, 64, Some(false)))
                .await
        );
    }

    fn small_input(busy: Option<bool>) -> ConditionalDisaggDecisionInput {
        input_with_busy(1000, 14, 64, busy)
    }

    fn large_input(busy: Option<bool>) -> ConditionalDisaggDecisionInput {
        input_with_busy(100_000, 0, 64, busy)
    }

    fn enabled_or_policy() -> IslOrLoadPolicy {
        IslOrLoadPolicy::new(
            IslBoundingPolicy::new(true, 2048, 0.7),
            PrefillLoadPolicy::new(true),
        )
    }

    #[tokio::test]
    async fn isl_or_load_small_and_calm_bypasses_via_isl() {
        assert!(
            enabled_or_policy()
                .should_bypass_remote_prefill(small_input(Some(false)))
                .await
        );
    }

    #[tokio::test]
    async fn isl_or_load_small_and_busy_bypasses() {
        assert!(
            enabled_or_policy()
                .should_bypass_remote_prefill(small_input(Some(true)))
                .await
        );
    }

    #[tokio::test]
    async fn isl_or_load_large_and_calm_does_not_bypass() {
        assert!(
            !enabled_or_policy()
                .should_bypass_remote_prefill(large_input(Some(false)))
                .await
        );
    }

    #[tokio::test]
    async fn isl_or_load_large_and_busy_bypasses_via_load() {
        assert!(
            enabled_or_policy()
                .should_bypass_remote_prefill(large_input(Some(true)))
                .await
        );
    }

    #[tokio::test]
    async fn isl_or_load_disabled_never_bypasses() {
        let policy = IslOrLoadPolicy::disabled();
        assert!(
            !policy
                .should_bypass_remote_prefill(small_input(Some(true)))
                .await
        );
        assert!(
            !policy
                .should_bypass_remote_prefill(large_input(Some(true)))
                .await
        );
    }

    #[tokio::test]
    async fn isl_or_load_signal_none_falls_back_to_isl_only() {
        let policy = enabled_or_policy();
        assert!(policy.should_bypass_remote_prefill(small_input(None)).await);
        assert!(!policy.should_bypass_remote_prefill(large_input(None)).await);
    }

    /// `isl_or_wait` as the spill-to-decode launcher sets conditional disaggregation: a hop
    /// worth 4,332 tokens of prefill and no ratio test.
    fn wait_policy(decode_cost_factor: f64, max_large_local: usize) -> IslOrWaitPolicy {
        IslOrWaitPolicy::new(
            IslBoundingPolicy::new(true, 4332, 1.0),
            decode_cost_factor,
            max_large_local,
        )
    }

    /// A request with `net_new` tokens to compute on its decode worker, of a 100,000-token
    /// prompt, with `wait` tokens ahead of it on the prefill worker and `backlog` tokens of
    /// local prefill already booked on the decode worker.
    fn waiting_input(
        net_new: usize,
        wait: Option<usize>,
        backlog: Option<usize>,
    ) -> ConditionalDisaggDecisionInput {
        input(100_000, 100_000 - net_new)
            .with_prefill_wait_tokens(wait)
            .with_decode_backlog_tokens(backlog)
    }

    #[tokio::test]
    async fn isl_or_wait_with_an_idle_prefill_worker_decides_as_isl_bounding() {
        let policy = wait_policy(1.0, 1);
        let isl = IslBoundingPolicy::new(true, 4332, 1.0);
        for net_new in [0, 1, 4331, 4332, 4333, 20_000, 100_000] {
            let input = waiting_input(net_new, Some(0), Some(0));
            assert_eq!(
                policy.should_bypass_remote_prefill(input).await,
                isl.should_bypass_remote_prefill(input).await,
                "{net_new}"
            );
        }
    }

    #[tokio::test]
    async fn isl_or_wait_serves_locally_what_would_wait_longer_than_it_costs() {
        let policy = wait_policy(1.0, 1);
        // 20,000 tokens to compute locally against a hop worth 4,332 and 15,667 tokens ahead:
        // the prefill worker would start on it before the decode worker is done.
        assert!(
            !policy
                .should_bypass_remote_prefill(waiting_input(20_000, Some(15_667), Some(0)))
                .await
        );
        // One more token ahead and the decode worker is done first.
        assert!(
            policy
                .should_bypass_remote_prefill(waiting_input(20_000, Some(15_669), Some(0)))
                .await
        );
        // Equal times take the hop, as `isl_bounding` does at its threshold.
        assert!(
            !policy
                .should_bypass_remote_prefill(waiting_input(20_000, Some(15_668), Some(0)))
                .await
        );
    }

    #[tokio::test]
    async fn isl_or_wait_counts_the_decode_workers_backlog_and_its_slower_prefill() {
        // 30,000 tokens ahead on the prefill worker: a 20,000-token compute goes local.
        let ahead = Some(30_000);
        assert!(
            wait_policy(1.0, 1)
                .should_bypass_remote_prefill(waiting_input(20_000, ahead, Some(0)))
                .await
        );
        // Behind 14,332 tokens of local prefill the decode worker is done exactly when the
        // prefill worker would start: the hop. One token less: local.
        assert!(
            !wait_policy(1.0, 1)
                .should_bypass_remote_prefill(waiting_input(20_000, ahead, Some(14_332)))
                .await
        );
        assert!(
            wait_policy(1.0, 1)
                .should_bypass_remote_prefill(waiting_input(20_000, ahead, Some(14_331)))
                .await
        );
        // A decode worker that needs twice as long per token: 40,000 against 34,332.
        assert!(
            !wait_policy(2.0, 1)
                .should_bypass_remote_prefill(waiting_input(20_000, ahead, Some(0)))
                .await
        );
        assert!(
            wait_policy(1.5, 1)
                .should_bypass_remote_prefill(waiting_input(20_000, ahead, Some(0)))
                .await
        );
    }

    #[tokio::test]
    async fn isl_or_wait_keeps_small_turns_local_whatever_the_load() {
        let policy = wait_policy(3.0, 1);
        // Under the threshold `isl_bounding` decides, with no load signal, with none ahead
        // and behind any backlog.
        for (wait, backlog) in [(None, None), (Some(0), Some(0)), (Some(0), Some(1_000_000))] {
            assert!(
                policy
                    .should_bypass_remote_prefill(waiting_input(4331, wait, backlog))
                    .await
            );
        }
    }

    /// Below the threshold `isl_bounding` decides alone, its ratio test included: the wait
    /// rule is for the turns that `isl_bounding` sends to the prefill worker for their size.
    #[tokio::test]
    async fn isl_or_wait_below_the_threshold_keeps_the_ratio_test_of_isl_bounding() {
        // The router's default thresholds: a hop worth 2,048 tokens and a ratio of 0.7.
        let isl = IslBoundingPolicy::new(true, 2048, 0.7);
        let policy = IslOrWaitPolicy::new(isl, 1.0, 1);
        let loaded = |input: ConditionalDisaggDecisionInput, wait, backlog| {
            input
                .with_prefill_wait_tokens(wait)
                .with_decode_backlog_tokens(backlog)
        };
        // A 2,000-token prompt of which nothing is cached is under the threshold, and
        // `isl_bounding` sends it to the prefill worker because all of it is new. So does
        // this policy, with an idle prefill worker, with a loaded one and with no signal.
        for (wait, backlog) in [(Some(0), Some(0)), (Some(1_000_000), Some(0)), (None, None)] {
            let cold = loaded(input(2000, 0), wait, backlog);
            assert!(!isl.should_bypass_remote_prefill(cold).await);
            assert!(!policy.should_bypass_remote_prefill(cold).await, "{wait:?}");
            // It is no large compute, so no limit would have counted it.
            assert_eq!(policy.large_local_limit(cold), None);
        }
        // The same prompt with most of it cached passes the ratio test under both.
        let warm = loaded(input(2000, 1500), Some(0), Some(0));
        assert!(isl.should_bypass_remote_prefill(warm).await);
        assert!(policy.should_bypass_remote_prefill(warm).await);
        // At the threshold and above the wait decides, whatever the ratio.
        let large = loaded(input(20_000, 0), Some(30_000), Some(0));
        assert!(!isl.should_bypass_remote_prefill(large).await);
        assert!(policy.should_bypass_remote_prefill(large).await);
        assert_eq!(policy.large_local_limit(large), Some(1));
    }

    #[tokio::test]
    async fn isl_or_wait_without_a_load_signal_falls_back_to_isl_bounding() {
        let policy = wait_policy(1.0, 1);
        for (wait, backlog) in [(None, None), (Some(1_000_000), None), (None, Some(0))] {
            assert!(
                !policy
                    .should_bypass_remote_prefill(waiting_input(20_000, wait, backlog))
                    .await
            );
        }
    }

    #[tokio::test]
    async fn isl_or_wait_is_off_when_disabled_and_isl_bounding_at_a_limit_of_zero() {
        let busy = waiting_input(20_000, Some(1_000_000), Some(0));
        let disabled = IslOrWaitPolicy::disabled();
        assert!(!disabled.is_enabled());
        assert!(!disabled.needs_prefill_wait());
        assert!(!disabled.should_bypass_remote_prefill(busy).await);
        assert!(
            !disabled
                .should_bypass_remote_prefill(waiting_input(1, Some(0), Some(0)))
                .await
        );

        let none_large = wait_policy(1.0, 0);
        assert!(none_large.is_enabled());
        // Nothing to probe the prefill worker for.
        assert!(!none_large.needs_prefill_wait());
        assert!(!none_large.should_bypass_remote_prefill(busy).await);
        assert!(
            none_large
                .should_bypass_remote_prefill(waiting_input(4331, Some(0), Some(0)))
                .await
        );
    }

    #[test]
    fn isl_or_wait_asks_for_the_wait_and_limits_only_large_computes() {
        let policy = wait_policy(1.0, 2);
        assert!(policy.needs_prefill_wait());
        assert!(!policy.needs_prefill_worker_busy());
        assert_eq!(
            policy.large_local_limit(waiting_input(4331, Some(0), Some(0))),
            None
        );
        assert_eq!(
            policy.large_local_limit(waiting_input(4332, Some(0), Some(0))),
            Some(2)
        );
        // The other policies count nothing against the limit and ask for no wait.
        let isl = IslBoundingPolicy::new(true, 4332, 1.0);
        assert!(!isl.needs_prefill_wait());
        assert_eq!(
            isl.large_local_limit(waiting_input(100, Some(0), Some(0))),
            None
        );
        assert!(!enabled_or_policy().needs_prefill_wait());
    }

    #[test]
    fn isl_or_wait_is_built_from_its_name_and_the_two_settings() {
        assert_eq!(
            "isl_or_wait".parse::<ConditionalDisaggPolicyKind>(),
            Ok(ConditionalDisaggPolicyKind::IslOrWait)
        );
        assert_eq!(
            ConditionalDisaggPolicyKind::IslOrWait.to_string(),
            "isl_or_wait"
        );
        let defaults = ConditionalDisaggConfig::default();
        assert_eq!(defaults.policy, ConditionalDisaggPolicyKind::IslBounding);
        assert_eq!(defaults.decode_cost_factor, 1.0);
        assert_eq!(defaults.max_large_local, 1);

        let config = ConditionalDisaggConfig {
            enabled: true,
            policy: ConditionalDisaggPolicyKind::IslOrWait,
            eff_isl_threshold: 4332,
            eff_isl_ratio_threshold: 1.0,
            ..ConditionalDisaggConfig::default()
        }
        .with_env_overrides(|name| match name {
            CONDITIONAL_DISAGG_DECODE_COST_FACTOR_ENV => Some("1.5".to_string()),
            CONDITIONAL_DISAGG_MAX_LARGE_LOCAL_ENV => Some(" 2 ".to_string()),
            _ => None,
        })
        .unwrap();
        assert_eq!(config.decode_cost_factor, 1.5);
        assert_eq!(config.max_large_local, 2);
        let policy = make_conditional_disagg_policy(Some(&config));
        assert!(policy.is_enabled());
        assert!(policy.needs_prefill_wait());
        assert_eq!(
            policy.large_local_limit(waiting_input(20_000, Some(0), Some(0))),
            Some(2)
        );

        // Unset variables leave the defaults; a value that cannot be meant is refused.
        let unset = ConditionalDisaggConfig::default()
            .with_env_overrides(|_| None)
            .unwrap();
        assert_eq!(unset, ConditionalDisaggConfig::default());
        for (name, value) in [
            (CONDITIONAL_DISAGG_DECODE_COST_FACTOR_ENV, "0"),
            (CONDITIONAL_DISAGG_DECODE_COST_FACTOR_ENV, "-1"),
            (CONDITIONAL_DISAGG_DECODE_COST_FACTOR_ENV, "nan"),
            (CONDITIONAL_DISAGG_DECODE_COST_FACTOR_ENV, "fast"),
            (CONDITIONAL_DISAGG_MAX_LARGE_LOCAL_ENV, "-1"),
            (CONDITIONAL_DISAGG_MAX_LARGE_LOCAL_ENV, "1.5"),
        ] {
            let error = ConditionalDisaggConfig::default()
                .with_env_overrides(|asked| (asked == name).then(|| value.to_string()))
                .unwrap_err();
            assert!(error.contains(name), "{error}");
        }
    }

    #[test]
    fn large_local_computes_are_limited_per_decode_worker_until_their_guard_drops() {
        let computes = Arc::new(LargeLocalComputes::default());
        let first = computes.try_start(7, 0, 2).unwrap();
        let second = computes.try_start(7, 0, 2).unwrap();
        assert_eq!(computes.running(7, 0), 2);
        // The worker is at its limit; another worker, and another rank of it, are not.
        assert!(computes.try_start(7, 0, 2).is_none());
        let elsewhere = computes.try_start(8, 0, 1).unwrap();
        let other_rank = computes.try_start(7, 1, 1).unwrap();
        assert_eq!(computes.running(8, 0), 1);
        assert_eq!(computes.running(7, 1), 1);
        assert!(computes.try_start(8, 0, 1).is_none());

        // A finished compute frees its place.
        drop(first);
        assert_eq!(computes.running(7, 0), 1);
        let third = computes.try_start(7, 0, 2).unwrap();
        assert!(computes.try_start(7, 0, 2).is_none());
        drop((second, third, elsewhere, other_rank));
        assert_eq!(computes.running(7, 0), 0);
        assert_eq!(computes.running(8, 0), 0);
        // A limit of zero admits nothing and leaves nothing behind.
        assert!(computes.try_start(9, 0, 0).is_none());
        assert!(computes.running.lock().unwrap().is_empty());
    }
}
