// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::thread;
use std::time::{Duration, Instant};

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
           "kv_cache_spec_kind": "full_attention", "block_size": 16, "token_ids": [],
           "block_hashes": hashes})
}

#[test]
fn booked_source_moves_unique_then_duplicate_g2_blocks_within_decode_headroom() {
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
            "control": format!("tcp://pool-{i}:1234"), "capacity_blocks": if i == 0 {5} else {12}
        })
    };
    let config = json!({"block_size": 16, "prefill": pool(0), "decode": pool(1)});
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
    let prefill = "tcp://pool-0:1234";
    let decode = "tcp://pool-1:1234";
    let await_action = || {
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            assert!(book(decode).is_none());
            if let Some(action) = book(prefill) {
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
    assert!(book(prefill).is_none()); // no decode observations yet
    publish(
        &sources[1],
        0,
        vec![managed("BlockStored", &[1, 2, 3, 10, 11, 12, 13])],
    );
    // Two slots below the 75% ceiling. Transfer #4, then reclaim duplicate #1.
    assert_eq!(await_action(), json!([4, 1]));
    assert!(book(prefill).is_none());
    // Both halves complete. Confirm that a duplicate-only move also frees prefill.
    publish(
        &sources[0],
        1,
        vec![
            managed("BlockRemoved", &[4, 1]),
            managed("BlockStored", &[10, 11]),
        ],
    );
    publish(&sources[1], 1, vec![managed("BlockStored", &[4])]);
    assert_eq!(await_action(), json!([2]));
}
