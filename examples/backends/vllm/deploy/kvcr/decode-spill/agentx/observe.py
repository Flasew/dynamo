# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collect managed inventory changes from the serving workers during one trace arm."""

import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path

import msgspec
import zmq


def collect(root, stop_file, paired=False):
    sources = json.loads((root / "policy.json").read_text())["request_classifier"][
        "parameters"
    ]
    roles = ["prefill", "decode"]
    if not paired:
        extra = json.loads((root / "serving-decode-events.json").read_text())
        sources["serving_decode"] = {
            "topic": extra["topic"],
            "events": extra["endpoint"].replace("*", "127.0.0.1"),
        }
        roles.append("serving_decode")
    seqs = {}
    first = {}
    gaps = []
    residents = {role: set() for role in roles}
    peaks = dict.fromkeys(roles, 0)
    with ExitStack() as stack:
        events = stack.enter_context((root / "managed.jsonl").open("x"))
        poller = zmq.Poller()
        role_by_socket = {}
        for role in roles:
            spec = sources[role]
            sub = stack.enter_context(zmq.Context.instance().socket(zmq.SUB))
            sub.linger = 0
            sub.subscribe(spec["topic"].encode())
            sub.connect(spec["events"])
            poller.register(sub, zmq.POLLIN)
            role_by_socket[sub] = role
        time.sleep(0.5)
        (root / "observer-ready").touch()
        while True:
            messages = poller.poll(100)
            for sock, _ in messages:
                role = role_by_socket[sock]
                while sock.poll(0):
                    topic, seq, payload = sock.recv_multipart()
                    if topic != sources[role]["topic"].encode():
                        continue
                    seq = int.from_bytes(seq, "big")
                    if role in seqs and seq != seqs[role] + 1:
                        gaps.append([role, seqs[role], seq])
                    first.setdefault(role, seq)
                    seqs[role] = seq
                    changes = []
                    for item in msgspec.msgpack.decode(payload)[1]:
                        kind = item["type"]
                        if kind == "AllBlocksCleared" and item.get("ownership") in (
                            "kvcr",
                            None,
                        ):
                            residents[role].clear()
                            changes.append([kind, None, []])
                            continue
                        if (
                            item.get("ownership") != "kvcr"
                            or item.get("group_idx") != 0
                            or item.get("medium") not in ("CPU", "CPU_PINNED")
                            or item.get("locality") not in (None, "local")
                        ):
                            continue
                        hashes = [h % (1 << 64) for h in item["block_hashes"]]
                        if kind == "BlockStored":
                            residents[role].update(hashes)
                        elif kind == "BlockRemoved":
                            residents[role].difference_update(hashes)
                        else:
                            continue
                        parent = item.get("parent_block_hash")
                        changes.append(
                            [
                                kind,
                                None if parent is None else parent % (1 << 64),
                                hashes,
                            ]
                        )
                    if changes:
                        occupancy = len(residents[role])
                        peaks[role] = max(peaks[role], occupancy)
                        events.write(
                            json.dumps(
                                [time.time(), role, seq, occupancy, changes],
                                separators=(",", ":"),
                            )
                            + "\n"
                        )
            if stop_file.exists() and not messages:
                break
    summary = {
        "complete_from_start": {
            r: first.get(r) == 0 and not any(g[0] == r for g in gaps) for r in roles
        },
        "first_seq": first,
        "last_seq": seqs,
        "gaps": gaps,
        "peak_observed_blocks": peaks,
        "final_observed_blocks": {r: len(v) for r, v in residents.items()},
    }
    (root / "managed-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if gaps:
        raise RuntimeError(f"event sequence gaps: {gaps}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument(
        "--paired", action="store_true", help="observe the paired P and D only"
    )
    cfg = parser.parse_args()
    collect(cfg.run_dir, cfg.run_dir / "observer-stop", cfg.paired)
