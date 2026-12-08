// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::thread;
use std::time::{Duration, Instant};

use dynamo_kv_router::plugins::experimental::booking_hint::{
    BookingHintCallback, KvHintAction, compute_block_hash_for_seq,
};
use dynamo_kv_router::plugins::request_classifier::{
    RequestClassifierContext, RouterPluginRegistry,
};
use dynamo_kv_router::plugins::testing::registered_classifier;
use serde_json::{Value, json};

fn publish(socket: &zmq::Socket, seq: u64, events: Vec<Value>) {
    let batch = rmp_serde::to_vec(&json!([0.0, events, 0])).unwrap();
    socket
        .send_multipart([b"events".as_slice(), &seq.to_be_bytes(), &batch], 0)
        .unwrap();
}

fn managed(kind: &str, hashes: &[u64]) -> Value {
    json!({"type": kind, "medium": "CPU", "ownership": "kvcr", "group_idx": 0,
           "kv_cache_spec_kind": "full_attention", "block_size": 16, "token_ids": hashes.iter().flat_map(|h| [*h as u32; 16]).collect::<Vec<_>>(),
           "block_hashes": hashes})
}

fn setup(
    capacities: [usize; 2],
    stage_on_first_use: bool,
    min_readback_tokens: usize,
) -> ([zmq::Socket; 2], BookingHintCallback) {
    let ctx = zmq::Context::new();
    let sources = [0, 1].map(|_| {
        let s = ctx.socket(zmq::XPUB).unwrap();
        s.set_rcvtimeo(5_000).unwrap();
        s.bind("tcp://127.0.0.1:*").unwrap();
        s
    });
    let pool = |i: usize| {
        json!({
            "events": sources[i].get_last_endpoint().unwrap().unwrap(), "topic": "events",
            "control": format!("tcp://pool-{i}:1234"), "capacity_blocks": capacities[i]
        })
    };
    let config = json!({"block_size": 16, "min_readback_tokens": min_readback_tokens, "stage_on_first_use": stage_on_first_use, "prefill": pool(0), "decode": pool(1)});
    let mut registry = RouterPluginRegistry::default();
    dynamo_router_policies::register(&mut registry).unwrap();
    let classifier = registered_classifier(
        &registry,
        "kvcr-decode-spill",
        &config.to_string(),
        RequestClassifierContext::new(16, Vec::new),
    )
    .unwrap();
    let book = classifier.booking_hint_callback().unwrap();
    for publisher in &sources {
        assert_eq!(publisher.recv_bytes(0).unwrap(), b"\x01events");
    }
    (sources, book)
}

#[test]
fn pressure_only_control_moves_unique_then_duplicate_g2_blocks_within_decode_headroom() {
    let (sources, book) = setup([5, 12], true, 32);
    let prefill = "tcp://pool-0:1234";
    let decode = "tcp://pool-1:1234";
    let await_action = || {
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            assert!(book(decode, &[]).is_none());
            if let Some(action) = book(prefill, &[]) {
                assert_eq!(action.action_type, "kv.move");
                assert_eq!(action.action_version, "1.0");
                assert_eq!(action.payload["destination_control_endpoint"], decode);
                break action.payload["block_hashes"].clone();
            }
            assert!(
                Instant::now() < deadline,
                "no move on the booked prefill worker"
            );
            thread::sleep(Duration::from_millis(5));
        }
    };
    // Four managed blocks reaches 80%. Ignore framework-owned and GPU blocks.
    let mut framework = managed("BlockStored", &[99]);
    framework.as_object_mut().unwrap().remove("ownership");
    let mut gpu = managed("BlockStored", &[98]);
    gpu["medium"] = json!("GPU");
    publish(
        &sources[0],
        0,
        vec![managed("BlockStored", &[1, 2, 3, 4]), framework, gpu],
    );
    assert!(book(prefill, &[]).is_none()); // no decode observations yet
    publish(
        &sources[1],
        0,
        vec![managed("BlockStored", &[1, 2, 3, 10, 11, 12, 13])],
    );
    // Two slots below the 75% ceiling. Transfer #4, then reclaim duplicate #1.
    assert_eq!(await_action(), json!([4, 1]));
    assert!(book(prefill, &[]).is_none());
    // Both halves complete. Confirm that a duplicate-only move also frees prefill.
    publish(
        &sources[0],
        1,
        vec![managed("BlockRemoved", &[4, 1]), {
            let mut suffix = managed("BlockStored", &[10, 11]);
            suffix["parent_block_hash"] = json!(3);
            suffix
        }],
    );
    let mut copied = managed("BlockStored", &[4]);
    // The receiving tier may only report the external hash, without token metadata.
    copied["token_ids"] = json!([]);
    copied["block_size"] = json!(0);
    let mut orphan = managed("BlockStored", &[0]);
    orphan["parent_block_hash"] = json!(99);
    publish(
        &sources[1],
        1,
        vec![copied, managed("BlockRemoved", &[13]), orphan.clone()],
    );
    let tokens = [1, 2, 3, 4, 5]
        .into_iter()
        .flat_map(|token| [token; 16])
        .collect::<Vec<_>>();
    let local: Vec<_> = compute_block_hash_for_seq(&tokens, 16, Default::default())
        .into_iter()
        .map(|h| h.0)
        .collect();
    let deadline = Instant::now() + Duration::from_secs(2);
    let action = loop {
        if let Some(action) = book(prefill, &local) {
            break action;
        }
        assert!(
            Instant::now() < deadline,
            "no readback after move completion"
        );
        thread::sleep(Duration::from_millis(5));
    };
    assert_eq!(action.action_type, "kv.fetch");
    assert_eq!(action.payload["source_control_endpoint"], decode);
    assert_eq!(action.payload["block_hashes"], json!([1, 4]));
    // Only one of these three matched blocks is remote. Below the 32-token cutoff,
    // the carrier must neither fetch #1 nor move its own #2. An unrelated one can move it.
    assert!(book(prefill, &local[..3]).is_none());
    assert_eq!(await_action(), json!([2]));
    // Repeated tokens without their original parents do not identify the same block.
    assert!(book(prefill, &local[1..]).is_none());

    // Both pools hold #0, but neither holds its parent. Reclaim a duplicate
    // with a usable prefix even though the orphan sorts first by external hash.
    publish(&sources[0], 2, vec![managed("BlockRemoved", &[2]), orphan]);
    assert_eq!(await_action(), json!([3]));
}

fn prompt(blocks: &[u32]) -> Vec<u64> {
    let tokens = blocks
        .iter()
        .flat_map(|&token| [token; 16])
        .collect::<Vec<_>>();
    compute_block_hash_for_seq(&tokens, 16, Default::default())
        .into_iter()
        .map(|h| h.0)
        .collect()
}

fn await_hint(book: &BookingHintCallback, carrier: &[u64]) -> KvHintAction {
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        if let Some(action) = book("tcp://pool-0:1234", carrier) {
            return action;
        }
        assert!(Instant::now() < deadline, "no hint for the booked prefill");
        thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn default_cleans_duplicates_at_capacity_then_only_stages_an_observed_reused_prefix() {
    let (s, book) = setup([5, 8], false, 32);
    let prefill = "tcp://pool-0:1234";
    publish(
        &s[0],
        0,
        vec![
            managed("BlockStored", &[1, 2, 3]),
            managed("BlockStored", &[20, 21]),
        ],
    );
    // Six blocks is the no-payload ceiling. #20 and #21 are a complete D chain.
    publish(
        &s[1],
        0,
        vec![
            managed("BlockStored", &[20, 21]),
            managed("BlockStored", &[70, 71, 72, 73]),
        ],
    );
    let action = await_hint(&book, &[]);
    assert_eq!(action.action_type, "kv.move");
    assert_eq!(action.payload["block_hashes"], json!([20, 21]));
    // Keep P pressured once its duplicate cleanup finishes. The zero-size
    // placeholder has no known path and cannot be staged on its own.
    let mut placeholder = managed("BlockStored", &[99]);
    placeholder["block_size"] = json!(0);
    placeholder["token_ids"] = json!([]);
    publish(
        &s[0],
        1,
        vec![managed("BlockRemoved", &[20, 21]), placeholder],
    );
    assert_eq!(
        await_hint(&book, &prompt(&[20, 21])).action_type,
        "kv.fetch"
    );
    publish(
        &s[1],
        1,
        vec![
            managed("BlockRemoved", &[70, 71, 72, 73]),
            managed("BlockStored", &[80, 81]),
        ],
    );
    assert_eq!(
        await_hint(&book, &prompt(&[80, 81])).action_type,
        "kv.fetch"
    );
    // Two payload slots are now free. A one-off, an identical retry, and one
    // shared block (below the two-block minimum) do not justify a transfer.
    let first = prompt(&[1, 2, 3, 4]);
    assert!(book(prefill, &first).is_none());
    assert!(book(prefill, &first).is_none());
    assert!(book(prefill, &prompt(&[1, 8])).is_none());
    assert!(book(prefill, &[]).is_none());
    // A different booked suffix establishes reuse. Never evict the current
    // carrier's prefix. An unrelated carrier can stage the first two blocks.
    assert!(book(prefill, &prompt(&[1, 2, 3, 5])).is_none());
    let action = await_hint(&book, &[]);
    assert_eq!(action.action_type, "kv.move");
    assert_eq!(action.payload["block_hashes"], json!([1, 2]));
    publish(&s[1], 2, vec![managed("BlockStored", &[1, 2])]);
    publish(&s[0], 2, vec![managed("BlockRemoved", &[1, 2])]);
    let action = await_hint(&book, &first);
    assert_eq!(action.action_type, "kv.fetch");
    assert_eq!(action.payload["block_hashes"], json!([1, 2]));
}

#[test]
fn extending_turn_cleans_a_live_duplicate_before_staging_another_reused_chain() {
    let (s, book) = setup([8, 16], false, 32);
    let prefill = "tcp://pool-0:1234";
    publish(
        &s[0],
        0,
        vec![
            managed("BlockStored", &[1, 2]),
            managed("BlockStored", &[40, 41]),
        ],
    );
    let mut suffix = managed("BlockStored", &[99]);
    suffix["parent_block_hash"] = json!(40);
    publish(
        &s[1],
        0,
        vec![
            managed("BlockStored", &[20, 21]),
            managed("BlockStored", &[80, 81]),
            suffix.clone(),
        ],
    );
    assert_eq!(
        await_hint(&book, &prompt(&[80, 81])).action_type,
        "kv.fetch"
    );
    // Learn A and see B before pressure starts. #99 is not reclaimable as a
    // duplicate since D lacks its ancestor #40.
    for blocks in [[1, 2, 3], [1, 2, 4], [40, 41, 42]] {
        assert!(book(prefill, &prompt(&blocks)).is_none());
    }
    publish(&s[0], 1, vec![managed("BlockStored", &[20, 21]), suffix]);
    let action = await_hint(&book, &prompt(&[40, 41, 43]));
    assert_eq!(action.action_type, "kv.move");
    assert_eq!(action.payload["block_hashes"], json!([20, 21]));
    publish(
        &s[0],
        2,
        vec![
            managed("BlockRemoved", &[20, 21]),
            managed("BlockStored", &[90, 91]),
        ],
    );
    assert_eq!(
        await_hint(&book, &prompt(&[20, 21])).action_type,
        "kv.fetch"
    );
    // B's latest turn qualifies B again, but it can only carry A's move.
    let action = await_hint(&book, &prompt(&[40, 41, 44]));
    assert_eq!(action.action_type, "kv.move");
    assert_eq!(action.payload["block_hashes"], json!([1, 2]));
}

#[test]
fn a_multiwave_readback_needs_enough_headroom_for_the_whole_cutoff() {
    let (s, book) = setup([12, 32], false, 160);
    let chain: Vec<u64> = (1..=10).collect();
    let sentinel: Vec<u64> = (50..60).collect();
    publish(&s[0], 0, vec![managed("BlockStored", &chain)]);
    publish(
        &s[1],
        0,
        vec![
            managed("BlockStored", &sentinel),
            managed("BlockStored", &[60, 61, 62, 63, 64, 65]),
        ],
    );
    assert_eq!(
        await_hint(&book, &prompt(&(50..60).collect::<Vec<_>>())).action_type,
        "kv.fetch"
    );
    let mut first: Vec<u32> = (1..=11).collect();
    let prefill = "tcp://pool-0:1234";
    assert!(book(prefill, &prompt(&first)).is_none());
    first[10] = 12;
    assert!(book(prefill, &prompt(&first)).is_none());
    // Eight slots would hold the first wave, but the priced read needs ten.
    assert!(book(prefill, &[]).is_none());
    publish(&s[1], 1, vec![managed("BlockRemoved", &[64, 65])]);
    assert_eq!(
        await_hint(&book, &[]).payload["block_hashes"],
        json!(&chain[..8])
    );
    publish(&s[1], 2, vec![managed("BlockStored", &chain[..8])]);
    publish(
        &s[0],
        1,
        vec![
            managed("BlockRemoved", &chain[..8]),
            managed("BlockStored", &[71, 72, 73, 74, 75, 76, 77, 78]),
        ],
    );
    assert_eq!(
        await_hint(&book, &[]).payload["block_hashes"],
        json!([9, 10])
    );
}
