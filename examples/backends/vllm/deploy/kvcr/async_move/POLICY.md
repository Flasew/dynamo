# Independent duplicate cleanup

Run one observer beside the router for a fixed set of aggregated TP1 workers.
Start it before seeding or measuring. Supply the same worker manifest to both
arms. Adding `--apply` enables the policy.

```sh
python3 -m dynamo.kv_state_agent.duplicate_move \
  --workers workers.json --metrics-file observer.json \
  --pressure 0.85 --interval 1 --max-outstanding 4 --max-blocks 16
```

Each JSON array entry contains the deployment's advertised addresses. For example:

```json
{"owner":"worker-0", "events":"tcp://worker-0:23080", "topic":"<worker raw topic>",
 "control":"tcp://worker-0:23280", "capacity_blocks":1024, "block_size":16,
 "layout":"<same digest for compatible workers>"}
```

`events` and `topic` identify the vLLM event publisher used by
`dynamo.vllm.state_agent.start_attachment_owner`. With a Dynamo state agent,
`worker_raw_topic(cache_owner_ids.values())` gives the exact topic. `control`
is the KVCR address that `resolve_kv_transfer_hint_sources` advertises.
The launcher must populate the manifest from the same configuration used to
start the workers. All workers in a layout need identical model weights, KV
dtype and shape, cache group, TP, block geometry, tokenizer and hash settings.
Use a single main full-attention group, one engine block per offload chunk,
one managed slot per chunk and integer block hashes. Set `capacity_blocks`
to the tier's `secondary_g2_slots`. This policy supports process-local pools.

## Policy inputs and placement

The state agent's Rust attachment pipeline separates KVCR-owned host-pinned
events from framework and storage events. The worker-selection scorer can read
the cache-owner block count and advertised capacity through `RESIDENT_BLOCKS`;
selection callbacks execute synchronously. The booked-worker hint callback has
the request chain and copy source. It builds actions for the selected worker.
A cleanup decision needs the source's own endpoint and may arise between
requests.

The PoC therefore runs a separate Python control loop. It subscribes to the
same self-describing ZMQ event streams as the state agent and uses the same
managed-slot capacity. No changes to routing, scoring or the reactive fetch
plugin are required. A missing controller or unreachable control peer cannot
stall request handling. Static membership limits this example to a single
deployment with stable endpoints. Restart the observer after changing them.

Pressure is the number of distinct observed complete, KVCR-owned local CPU
blocks divided by the configured managed block capacity. This is an occupancy
estimate. Allocator reservations, protected blocks, unobserved stores and
framework offload memory can differ from it. The observer ignores incomplete
event metadata, remote events and non-DRAM tiers. It withdraws a worker on
an event gap, disconnect, ambiguous ancestry, or incompatible group.
`observer.json` records the last cursor, current inventory, peak distinct source hashes also
reachable from a compatible peer's root, pressure samples and faults for
checking both arms. A null cursor means the observer never saw that stream.

At each interval the observer considers a pressured source A's branch tips.
It selects up to the configured number of adjacent trailing blocks that a
compatible B holds on an unbroken managed chain back to the root. It preserves
the root and shared branch points on A. Cumulative block hashes identify the
prefix even when a backend omits the session ID. One single-frame MessagePack
`0.1` envelope contains one `kv.move@1.0` action. A receives the PUSH and the
payload names B. B resolves its actual residency when handling the action. An
inventory race can turn an anticipated hit into a transfer.

Each source has at most one unresolved batch and the process enforces the
global outstanding limit. A would-block send returns immediately. Once queued,
the block hashes are excluded from further decisions involving those copies
until matching source removals are observed. If a peer is unreachable or a
protected block stays resident, the unresolved hint continues to consume its
slot. The PUSH channel provides no completion receipt to the sender. The
observer's removal counts are temporal correlations. Use KVCR's source drop,
destination transfer and later delivery counters to measure the workload.

## Other hint types

A request-scoped `kv.evict_on_fetch@1.0` belongs in the existing booked-worker
hint builder beside `kv_fetch`. It carries the fetch source and request chain
to the selected destination, with the request ID. Independent `kv.invalidate`
would use this controller's same out-of-band PUSH mechanism with block hashes
addressed to the owner to invalidate. Its caller would need its own criterion
for dropping those blocks.
