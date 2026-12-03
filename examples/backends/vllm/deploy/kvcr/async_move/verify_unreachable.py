# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run on the serving host/network namespace with a cold, otherwise idle TP1 deployment."""

import argparse
import json
import random
import socket
import time
import uuid
from contextlib import ExitStack
from pathlib import Path
from urllib.request import Request, urlopen

import msgspec
import zmq
from dynamo.kv_state_agent.duplicate_move import Inventory, Worker, encode_move


def infer(endpoint, model, tokens, worker_id=None):
    nvext = {"extra_fields": ["worker_id"]}
    if worker_id is not None:
        nvext["backend_instance_id"] = worker_id
    payload = {
        "model": model,
        "prompt": tokens,
        "stream": True,
        "temperature": 0,
        "max_tokens": 4,
        "nvext": nvext,
    }
    req = Request(
        endpoint.rstrip("/") + "/v1/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    text = []
    finish = False
    routed = None
    with urlopen(req, timeout=120) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            chunk = json.loads(data)
            for choice in chunk.get("choices", []):
                text.append(choice.get("text") or "")
                finish |= choice.get("finish_reason") is not None
            attribution = (chunk.get("nvext") or {}).get("worker_id") or {}
            if "decode_worker_id" in attribution:
                routed = attribution["decode_worker_id"]
    if not finish or routed is None or (worker_id is not None and worker_id != routed):
        raise RuntimeError(f"incomplete or misrouted generation, worker={routed}")
    return routed, "".join(text)


def run(args):
    workers = [Worker(**w) for w in json.loads(args.workers.read_text())]
    sizes = {worker.block_size for worker in workers}
    if len(sizes) != 1:
        raise ValueError("expected homogeneous TP1 workers")
    # Fresh full blocks, with values in the vocabulary of the example models.
    rng = random.Random(uuid.uuid4().int)
    tokens = [rng.randrange(1000, 3000) for _ in range(sizes.pop() * 16 + 1)]
    with ExitStack() as stack:
        ctx = zmq.Context.instance()
        poller = zmq.Poller()
        inputs = {}
        for worker in workers:
            sub = stack.enter_context(ctx.socket(zmq.SUB))
            sub.subscribe(worker.topic.encode())
            sub.connect(worker.events)
            poller.register(sub, zmq.POLLIN)
            inputs[sub] = Inventory(worker)
        time.sleep(0.5)
        routed, expected_text = infer(args.endpoint, args.model, tokens)
        deadline = time.monotonic() + args.timeout
        selected = None
        # Match this prompt's tokens before consulting the observed source inventory.
        while not selected and time.monotonic() < deadline:
            for subscriber, _ in poller.poll(250):
                frames = subscriber.recv_multipart()
                inv = inputs[subscriber]
                inv.receive(frames)
                if inv.fault:
                    raise RuntimeError(inv.fault)
                for event in msgspec.msgpack.decode(frames[2])[1]:
                    if (
                        event.get("type") != "BlockStored"
                        or event.get("ownership") != "kvcr"
                    ):
                        continue
                    size = inv.worker.block_size
                    block_tokens = event["token_ids"][:size]
                    if block_tokens not in [
                        tokens[i : i + size] for i in range(0, len(tokens), size)
                    ]:
                        continue
                    hashes = [h % (1 << 64) for h in event["block_hashes"]]
                    usable = [h for h in hashes if h in inv.parents]
                    if usable:
                        selected = inv.worker, usable[-1]
                        break
        if selected is None:
            raise RuntimeError(
                "no complete KVCR-owned DRAM store for the seeded prompt"
            )
        owner, block_hash = selected
        # The reserved port has no KVCR peer. Start with ECONNREFUSED, then accept
        # a TCP retry as evidence that the source tried to forward the hint.
        dead = stack.enter_context(socket.socket())
        dead.bind(("127.0.0.1", 0))
        dest = f"tcp://127.0.0.1:{dead.getsockname()[1]}"
        push = stack.enter_context(ctx.socket(zmq.PUSH))
        push.setsockopt(zmq.LINGER, 0)
        push.setsockopt(zmq.IMMEDIATE, 1)
        push.setsockopt(zmq.SNDTIMEO, 2000)
        push.connect(owner.control)
        push.send(encode_move(dest, [block_hash], uuid.uuid4().hex))
        time.sleep(0.5)
        dead.listen(1)
        dead.settimeout(args.timeout)
        failed_peer, _ = dead.accept()
        # Never accept a ZMQ handshake or send a destination acknowledgement.
        failed_peer.close()
        dead.close()
        observed, actual_text = infer(args.endpoint, args.model, tokens, routed)
        if actual_text != expected_text:
            raise RuntimeError("deterministic generated text changed")
        return {
            "worker_id": observed,
            "source": owner.owner,
            "managed_block_hash": block_hash,
            "forward_attempt_observed": True,
            "generation_after_unreachable_move": "ok",
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=Path, required=True)
    parser.add_argument("--endpoint", required=True, help="Dynamo HTTP origin")
    parser.add_argument("--model", required=True)
    parser.add_argument("--timeout", type=float, default=20)
    print(json.dumps(run(parser.parse_args()), indent=2))
