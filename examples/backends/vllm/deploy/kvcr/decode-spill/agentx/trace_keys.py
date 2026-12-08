# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Capture small token fingerprints for self-describing, locally owned G2 keys."""

import argparse
import hashlib
import json
import struct
from contextlib import ExitStack
from pathlib import Path

import msgspec
import zmq


def token_fingerprint(tokens):
    return hashlib.blake2b(
        struct.pack(f"<{len(tokens)}I", *tokens), digest_size=16
    ).hexdigest()


def collect(root):
    cfg = json.loads((root / "policy.json").read_text())["request_classifier"][
        "parameters"
    ]
    size = cfg["block_size"]
    roles = ("prefill", "decode")
    seen, seqs, starts, gaps = {}, {}, {}, []
    with ExitStack() as stack:
        out = stack.enter_context((root / "key-map.jsonl").open("x", buffering=1))
        poll = zmq.Poller()
        sockets = {}
        for role in roles:
            sock = stack.enter_context(zmq.Context.instance().socket(zmq.SUB))
            sock.linger = 0
            sock.subscribe(cfg[role]["topic"].encode())
            sock.connect(cfg[role]["events"])
            poll.register(sock, zmq.POLLIN)
            sockets[sock] = role
        (root / "key-map-ready").touch()
        while True:
            events = poll.poll(100)
            for sock, _ in events:
                role = sockets[sock]
                while sock.poll(0):
                    topic, seq, data = sock.recv_multipart()
                    if topic != cfg[role]["topic"].encode():
                        continue
                    seq = int.from_bytes(seq, "big")
                    starts.setdefault(role, seq)
                    if role in seqs and seqs[role] + 1 != seq:
                        gaps.append((role, seqs[role], seq))
                    seqs[role] = seq
                    for item in msgspec.msgpack.decode(data)[1]:
                        if (
                            item["type"] != "BlockStored"
                            or item.get("ownership") != "kvcr"
                            or item.get("group_idx") != 0
                            or item.get("medium") not in ("CPU", "CPU_PINNED")
                            or item.get("locality") not in (None, "local")
                            or item.get("block_size") != size
                        ):
                            continue
                        tokens = item.get("token_ids") or []
                        keys = item["block_hashes"]
                        if len(tokens) != len(keys) * size:
                            continue
                        parent = item.get("parent_block_hash")
                        if parent is not None:
                            parent = parent % (1 << 64)
                        for i, raw in enumerate(keys):
                            key = raw % (1 << 64)
                            if key not in seen:
                                digest = token_fingerprint(
                                    tokens[i * size : (i + 1) * size]
                                )
                                seen[key] = (parent, digest)
                                print(
                                    json.dumps(
                                        [role, seq, key, parent, digest],
                                        separators=(",", ":"),
                                    ),
                                    file=out,
                                )
                            parent = key
            if (root / "observer-stop").exists() and not events:
                break
    (root / "key-map-summary.json").write_text(
        json.dumps(
            dict(first_seq=starts, last_seq=seqs, gaps=gaps, identified_keys=len(seen)),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    collect(p.parse_args().root)
