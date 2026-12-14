// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Count demand at the worker that books a reusable block. Serving a peer's fetch does
//! not count as another use at the source. Decisions use prior bookings only.

use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;

use dynamo_kv_hashing::ExternalSequenceBlockHash as Block;
use dynamo_kv_indexer::{KvTransferCandidateSource as Source, KvTransferCandidates};
use dynamo_scheduler::KvCopyLocations;
use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};

use super::KvHintAction;
use crate::plugins::WorkerWithDpRank as Rank;

#[derive(Default)]
struct Advice {
    suppress: Vec<Block>,
    clear: Vec<Block>,
}

impl Advice {
    // kv.fetch must stay root-aligned. A flag on it would also mark local blocks.
    // KVCR accepts only one fetch, so group native IDs by decision instead.
    fn append_to(mut self, actions: &mut Vec<KvHintAction>) {
        if !self.clear.is_empty() {
            // A deferred clear can coincide with a fresh decision for the same native ID.
            let mut seen: FxHashSet<_> = self.suppress.iter().copied().collect();
            self.clear.retain(|&id| seen.insert(id));
        }
        for (no_retain, blocks) in [(false, self.clear), (true, self.suppress)] {
            if !blocks.is_empty() {
                actions.push(KvHintAction::unnumbered(
                    "kv.no_retain",
                    "1.0",
                    BTreeMap::from([
                        ("block_hashes".to_string(), serde_json::json!(blocks)),
                        ("no_retain".to_string(), no_retain.into()),
                    ]),
                ));
            }
        }
    }
}

/// A rank can hold a root prefix and several disjoint host intervals. Avoid rescanning
/// every candidate for each block, especially on requests with many cold blocks.
#[derive(Default)]
struct Coverage(FxHashMap<Rank, Vec<Range<usize>>>);

impl Coverage {
    fn new(candidates: &KvTransferCandidates) -> Self {
        let mut coverage = Self::default();
        let mut add = |source, range| {
            let rank = match source {
                Source::Worker(rank) => Some(rank),
                Source::CacheOwner(key) => candidates
                    .routing_snapshot
                    .as_ref()
                    .and_then(|s| s.projection().project_key(key)),
            };
            if let Some(rank) = rank {
                coverage.0.entry(rank).or_default().push(range);
            }
        };
        for &(source, end) in &candidates.owner_prefix_blocks {
            add(source, 0..end);
        }
        for interval in &candidates.source_intervals {
            add(interval.source, interval.start..interval.end);
        }
        coverage
    }

    fn local_prefix(&mut self, target: Rank) -> usize {
        let Some(ranges) = self.0.get_mut(&target) else {
            return 0;
        };
        ranges.sort_unstable_by_key(|r| r.start);
        let mut prefix = 0;
        for range in ranges {
            if range.start > prefix {
                break;
            }
            prefix = prefix.max(range.end);
        }
        prefix
    }

    fn holds(&self, peer: Rank, index: usize) -> bool {
        self.0
            .get(&peer)
            .is_some_and(|ranges| ranges.iter().any(|r| r.contains(&index)))
    }
}

/// One instance per routing partition. History uses routing hashes. Only the fetch's
/// translated native IDs can cross the wire, including on a later clear.
pub(super) struct Reuse(Mutex<History>);

impl Reuse {
    pub(super) fn new(window: usize) -> Self {
        Self(Mutex::new(History {
            window,
            ..History::default()
        }))
    }

    pub(super) fn append_hints(
        &self,
        target: Rank,
        candidates: Option<&KvTransferCandidates>,
        fetch: Option<(Source, &KvCopyLocations<'_>)>,
        actions: &mut Vec<KvHintAction>,
    ) {
        let mut coverage = candidates.map(Coverage::new).unwrap_or_default();
        let (local, remote) = if let Some((source, locations)) = fetch {
            let local = locations.local_prefix_blocks();
            let end = locations.source_prefix_blocks();
            // Reservation replay retains the committed source even without the other rows.
            let source_rank = match source {
                Source::Worker(worker) => Some(worker),
                Source::CacheOwner(key) => candidates
                    .and_then(|c| c.routing_snapshot.as_ref())
                    .and_then(|s| {
                        s.router_hint_source(key)
                            .and_then(|source| source.attached_worker)
                            .or_else(|| s.projection().project_key(key))
                    }),
            };
            if let Some(rank) = source_rank {
                coverage.0.entry(rank).or_default().push(local..end);
            }
            (local, &locations.chain()[local..end])
        } else {
            (coverage.local_prefix(target), &[][..])
        };
        let routing = candidates.map_or(&[][..], |c| c.block_hashes.as_slice());
        let advice = self
            .0
            .lock()
            .book(target, routing, local, remote, &coverage);
        advice.append_to(actions);
    }
}

#[derive(Default)]
struct Demand {
    count: usize,
    marked: Option<Block>,
}

impl Demand {
    fn advise(&mut self, native: Option<Block>, hottest: bool, advice: &mut Advice) {
        // Also undo a previous translation when the engine now advertises another ID.
        if let Some(old) = self.marked
            && native != Some(old)
            && (native.is_some() || hottest)
        {
            advice.clear.push(old);
            self.marked = None;
        }
        if let Some(id) = native {
            if hottest {
                advice.clear.push(id);
                self.marked = None;
            } else {
                advice.suppress.push(id);
                self.marked = Some(id);
            }
        }
    }
}

#[derive(Default)]
struct History {
    window: usize,
    recent: VecDeque<(Block, Rank)>,
    counts: FxHashMap<Block, FxHashMap<Rank, Demand>>,
    // Marks outlive a request. Only a booking on the original rank can clear them.
    // Rotate after a window of expirations so departed ranks cannot grow this forever.
    pending: FxHashMap<Rank, Vec<Block>>,
    previous: FxHashMap<Rank, Vec<Block>>,
    expirations: usize,
}

impl History {
    fn book(
        &mut self,
        target: Rank,
        routing: &[Block],
        local: usize,
        remote: &[Block],
        coverage: &Coverage,
    ) -> Advice {
        let mut advice = Advice::default();
        for batch in [&mut self.previous, &mut self.pending] {
            if let Some(ids) = batch.remove(&target) {
                advice.clear.extend(ids);
            }
        }
        // Compare against the same window throughout the request. A long prompt should
        // not age out the evidence for its own tail. A skipped fetch counts only local hits.
        for (i, &block) in routing.iter().take(local + remote.len()).enumerate() {
            let ranks = self.counts.entry(block).or_default();
            let here = ranks.get(&target);
            let native = i.checked_sub(local).map(|j| remote[j]);
            if native.is_some() || here.is_some_and(|d| d.marked.is_some()) {
                let uses = here.map_or(0, |d| d.count);
                // Leave cold blocks and ties with the incumbent. Never allow an evicted
                // peer's old popularity to veto replication.
                let hottest = uses > 0
                    && !ranks.iter().any(|(&peer, d)| {
                        peer != target && d.count >= uses && coverage.holds(peer, i)
                    });
                ranks
                    .entry(target)
                    .or_default()
                    .advise(native, hottest, &mut advice);
            }
            ranks.entry(target).or_default().count += 1;
            self.recent.push_back((block, target));
        }
        self.expire();
        advice
    }

    fn expire(&mut self) {
        while self.recent.len() > self.window {
            let (block, worker) = self.recent.pop_front().unwrap();
            let ranks = self.counts.get_mut(&block).unwrap();
            let demand = ranks.get_mut(&worker).unwrap();
            demand.count -= 1;
            if demand.count == 0 {
                if let Some(id) = demand.marked {
                    if self.expirations == self.window {
                        self.previous = std::mem::take(&mut self.pending);
                        self.expirations = 0;
                    }
                    self.pending.entry(worker).or_default().push(id);
                    self.expirations += 1;
                }
                ranks.remove(&worker);
                if ranks.is_empty() {
                    self.counts.remove(&block);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_kv_indexer::KvTransferSourceInterval;

    #[test]
    fn changing_a_native_id_releases_the_previous_mark() {
        let mut demand = Demand::default();
        demand.advise(Some(Block(11)), false, &mut Advice::default());
        let mut advice = Advice::default();
        demand.advise(Some(Block(12)), false, &mut advice);
        assert_eq!(advice.clear, [Block(11)]);
        assert_eq!(advice.suppress, [Block(12)]);
        assert_eq!(demand.marked, Some(Block(12)));
    }

    #[test]
    fn considers_other_holders_only_where_they_still_have_blocks() {
        let source = Rank::new(1, 0);
        let other = Rank::new(1, 1);
        let target = Rank::new(2, 0);
        let routing = [Block(1), Block(2), Block(3)];
        let native = [Block(11), Block(22), Block(33)];
        let mut history = History {
            window: 32,
            ..History::default()
        };
        let coverage = Coverage::new(&KvTransferCandidates {
            owner_prefix_blocks: vec![(source.into(), 3), (other.into(), 1)],
            source_intervals: vec![KvTransferSourceInterval {
                source: other.into(),
                start: 2,
                end: 3,
            }],
            ..Default::default()
        });
        // Rank 1 used to hold all three blocks. It lost the middle one. Rank 0 is
        // the actual source. Neither its ID nor the missing interval should mask demand.
        history.book(other, &routing, 3, &[], &coverage);
        history.book(target, &routing, 0, &native, &coverage);
        let tie = history.book(target, &routing, 0, &native, &coverage);
        assert_eq!(tie.suppress, [Block(11), Block(33)]);
        let mut actions = vec![];
        tie.append_to(&mut actions);
        assert_eq!(actions[0].payload["block_hashes"], serde_json::json!([22]));
        assert_eq!(
            actions[1].payload["block_hashes"],
            serde_json::json!([11, 33])
        );
        // When this rank takes the lead on a local hit, clear only its remaining marks.
        let local = history.book(target, &routing, 3, &[], &coverage);
        assert_eq!(local.clear, [Block(11), Block(33)]);
        assert!(local.suppress.is_empty());
        assert!(
            history
                .book(target, &routing, 3, &[], &coverage)
                .clear
                .is_empty()
        );
    }

    #[test]
    fn ages_out_marks_on_the_right_rank_and_reissues_only_one_decision_per_id() {
        let a = Rank::new(7, 0);
        let b = Rank::new(7, 1);
        let mut history = History {
            window: 2,
            ..History::default()
        };
        let coverage = Coverage::default();
        let routing = [Block(1), Block(2)];
        history.book(a, &routing, 0, &[Block(11), Block(22)], &coverage);
        history.book(b, &routing, 2, &[], &coverage);
        assert!(history.book(b, &[], 0, &[], &coverage).clear.is_empty());
        let mut actions = vec![];
        history
            .book(a, &routing, 0, &[Block(11)], &coverage)
            .append_to(&mut actions);
        assert_eq!(actions.len(), 2);
        assert_eq!(actions[0].payload["no_retain"], false);
        assert_eq!(actions[0].payload["block_hashes"], serde_json::json!([22]));
        assert_eq!(actions[1].payload["no_retain"], true);
        assert_eq!(actions[1].payload["block_hashes"], serde_json::json!([11]));

        for id in 0..100 {
            let worker = Rank::new(id + 10, 0);
            history.book(worker, &[Block(id)], 0, &[Block(id)], &coverage);
        }
        assert_eq!(history.recent.len(), 2);
        assert_eq!(history.counts.len(), 2);
        assert!(history.previous.len() + history.pending.len() <= 4);
    }

    #[test]
    fn local_reuse_ends_at_the_first_gap_even_when_a_later_interval_matches() {
        let target = Rank::new(1, 1);
        let mut coverage = Coverage::new(&KvTransferCandidates {
            owner_prefix_blocks: vec![(target.into(), 2), (Rank::new(1, 0).into(), 8)],
            source_intervals: [(5, 8), (2, 4)]
                .map(|(start, end)| KvTransferSourceInterval {
                    source: target.into(),
                    start,
                    end,
                })
                .to_vec(),
            ..Default::default()
        });
        assert_eq!(coverage.local_prefix(target), 4);
    }
}
