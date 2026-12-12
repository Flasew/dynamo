# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Replay a fixed Weka request manifest through streaming Dynamo completions.

With --harness-hints the client also says what an agent harness knows and the router cannot
see, in the request header x-dynamo-session-final (see harness_hints). Without the flag no
such header is sent.

With --next-turn-header NAME (and --harness-hints) a request that says "false" also says, in
the header NAME, how many new input tokens the next request that continues its prompt will
bring (see next_turn_tokens). Without it the requests carry no such header.

With --reuse-limit-header NAME (and --harness-hints) every request also says, in the header
NAME, how many leading tokens of its prompt a later request will start with (see
reuse_limit_tokens). The options --hint-silent-sessions, --hint-silent-requests,
--next-turn-class, --next-turn-noise, --hint-false-announce, --hint-missing-end, --hint-seed
and --reuse-limit-scale make the harness silent, coarse or wrong in a controlled way (see
imperfect). Without all of these the requests are those of the first two flags alone.
"""

import argparse
import asyncio
import hashlib
import json
import math
import struct
import sys
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from graphlib import TopologicalSorter
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


@lru_cache(maxsize=65536)
def token_block(seed, trace, namespace, key, size):
    material = json.dumps([seed, trace, namespace, key], separators=(",", ":")).encode()
    raw = hashlib.shake_256(material).digest(2 * size)
    # Ordinary vocab IDs shared by the Qwen3 and Llama checkpoints on this host.
    return tuple(1000 + x % 30000 for (x,) in struct.iter_unpack("<H", raw))


def prepare(req, args):
    size, n, out = req["block_size"], req["in"], req["out"]
    if size <= 0 or n <= 0 or out <= 0 or not 0 <= req["arrival_s"] < math.inf:
        raise ValueError(f"unsupported lengths or arrival for {req['request_id']}")
    if len(req["hash_ids"]) > n // size:
        raise ValueError(
            f"more complete hashes than input blocks for {req['request_id']}"
        )
    tokens = []
    for key in req["hash_ids"]:
        tokens.extend(token_block(args.seed, req["trace_id"], "block", key, size))
    known = len(tokens)
    # The trace provides no identity for an unreported suffix or partial block.
    # A request-private suffix avoids inventing shareable history.
    if known < n:
        tokens.extend(
            token_block(
                args.seed, req["trace_id"], "tail", req["request_id"], n - known
            )
        )
    digest = hashlib.sha256(struct.pack(f"<{n}H", *tokens)).hexdigest()
    payload = {
        "model": args.model,
        "prompt": tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0,
        "ignore_eos": True,
        "min_tokens": out,
        "max_tokens": out,
        "nvext": {
            "extra_fields": ["completion_token_ids", "worker_id"],
        },
    }
    if args.decode_worker_id is not None:
        payload["nvext"]["decode_worker_id"] = args.decode_worker_id
    return json.dumps(payload, separators=(",", ":")).encode(), digest, known


def harness_hints(requests, block_tokens):
    """What a harness knows about each request when it sends it, from the manifest alone.

    Returns {request_id: (hint, reused_blocks)}. The hint is the value of the header
    x-dynamo-session-final, or None for no header:

    "false"  next turn coming: a request that is sure to be sent later starts with at least
             one full engine block of this prompt
    "true"   session ended: this is the last request of its stream, and no request of its
             trace that can still be sent after it starts with a full engine block of any
             prompt of this stream. The router's plugin drops the stream's KV on this word,
             so it is said only when nothing can ask for that KV again
    None     neither: the stream goes on, or its KV may still be asked for, but nothing
             that is sure to come later reuses this prompt (a one-off call)

    "Sure to be sent later" and "can still be sent" follow the order this replay enforces,
    which is `dependencies` and nothing else (run_one waits for them only): a request is
    sure to be sent after this one when it is a descendant of it in that graph, and it can
    still be sent after this one unless it is an ancestor of it. A stream's previous request
    (prev_request_id) is not waited for unless it is also a dependency, so an earlier request
    of the same stream can be sent after its last one. Such a stream's last request does not
    say "true".

    reused_blocks is the longest such prefix of this prompt in engine blocks of block_tokens
    tokens. Prompts are built from hash_ids (prepare), so two prompts of a trace share a prefix
    exactly as far as their hash_ids agree.
    """
    by_id = {r["request_id"]: r for r in requests}
    parents = {r["request_id"]: set(r["dependencies"]) for r in requests}
    order = list(TopologicalSorter(parents).static_order())
    ancestors = {}
    for key in order:
        found = set(parents[key])
        for parent in parents[key]:
            found |= ancestors[parent]
        ancestors[key] = found
    descendants = {key: set() for key in by_id}
    for key, found in ancestors.items():
        for ancestor in found:
            descendants[ancestor].add(key)

    def shared_blocks(a, b):
        if a["trace_id"] != b["trace_id"]:
            return 0
        same = 0
        for x, y in zip(a["hash_ids"], b["hash_ids"]):
            if x != y:
                break
            same += 1
        return same * a["block_size"] // block_tokens

    by_trace, by_stream = {}, {}
    for r in requests:
        by_trace.setdefault(r["trace_id"], []).append(r)
        by_stream.setdefault(r["stream_id"], []).append(r)
    has_next = {r["prev_request_id"] for r in requests if r.get("prev_request_id")}
    hints = {}
    for r in requests:
        key = r["request_id"]
        reused = max(
            (shared_blocks(r, by_id[later]) for later in descendants[key]), default=0
        )
        hint = None
        if reused >= 1:
            hint = "false"
        elif key not in has_next:
            # What can still be sent once this request is out: everything of the trace
            # that is not this request and not held back before it, its own stream's
            # requests included.
            later = [
                q
                for q in by_trace[r["trace_id"]]
                if q["request_id"] != key and q["request_id"] not in ancestors[key]
            ]
            if not any(
                shared_blocks(own, q) >= 1
                for own in by_stream[r["stream_id"]]
                for q in later
            ):
                hint = "true"
        hints[key] = (hint, reused)
    return hints


def next_turn_tokens(requests, block_tokens):
    """How large the next turn is, for the requests that say "false": {request_id: tokens}.

    The value is the largest new input, in tokens, of the requests that continue this
    request's prompt directly:

    - a request continues this one when it is sure to be sent later (a descendant through
      `dependencies`, as in harness_hints) and starts with at least one full engine block of
      this prompt;
    - directly, when no request between the two (a descendant of this one that the later one
      waits for) gives the later one at least as long a prefix: that request's own header
      speaks for the later one then;
    - a request's new input is its prompt less the longest prefix, in full engine blocks,
      that a request it waits for starts it with. That is what the router counts as not
      cached on the decode worker when the request arrives, if the worker has kept what the
      earlier turns left there.

    A router that prefills a turn on its decode worker when little of its prompt is new there
    can compare the value with its threshold: at or above it the next turn takes the prefill
    hop. The largest is taken because one continuation that takes the hop is enough for the
    prompt to be wanted on a prefill worker. A request with no such continuation has no value.
    """
    by_id = {r["request_id"]: r for r in requests}
    parents = {r["request_id"]: set(r["dependencies"]) for r in requests}
    ancestors = {}
    for key in TopologicalSorter(parents).static_order():
        found = set(parents[key])
        for parent in parents[key]:
            found |= ancestors[parent]
        ancestors[key] = found
    descendants = {key: set() for key in by_id}
    for key, found in ancestors.items():
        for ancestor in found:
            descendants[ancestor].add(key)

    def shared_blocks(a, b):
        if a["trace_id"] != b["trace_id"]:
            return 0
        same = 0
        for x, y in zip(a["hash_ids"], b["hash_ids"]):
            if x != y:
                break
            same += 1
        return same * a["block_size"] // block_tokens

    new_input = {}
    for r in requests:
        key = r["request_id"]
        prefix = max((shared_blocks(by_id[a], r) for a in ancestors[key]), default=0)
        new_input[key] = r["in"] - prefix * block_tokens
    values = {}
    for r in requests:
        key = r["request_id"]
        direct = []
        for later in descendants[key]:
            reused = shared_blocks(r, by_id[later])
            if reused < 1:
                continue
            between = descendants[key] & ancestors[later]
            if any(shared_blocks(by_id[i], by_id[later]) >= reused for i in between):
                continue
            direct.append(later)
        if direct:
            values[key] = max(new_input[d] for d in direct)
    return values


def reuse_limit_tokens(requests, block_tokens):
    """How much of each prompt a later request starts with: {request_id: tokens}.

    The value is the longest prefix of this prompt, in whole engine blocks of block_tokens
    tokens, that a request which can still be sent after this one starts with:

    - a request can still be sent after this one unless it is this request or an ancestor of
      it through `dependencies` (the only order this replay enforces, as in harness_hints);
    - prompts are built from hash_ids (prepare), so two prompts of a trace share a prefix
      exactly as far as their hash_ids agree; requests of different traces share nothing.

    Every request has a value. 0 says that nothing later starts with a full engine block of
    this prompt. The blocks of the prompt beyond the value are asked for by nobody once this
    request's own turn is over, whatever the order the run takes.
    """
    parents = {r["request_id"]: set(r["dependencies"]) for r in requests}
    ancestors = {}
    for key in TopologicalSorter(parents).static_order():
        found = set(parents[key])
        for parent in parents[key]:
            found |= ancestors[parent]
        ancestors[key] = found

    def shared_blocks(a, b):
        if a["trace_id"] != b["trace_id"]:
            return 0
        same = 0
        for x, y in zip(a["hash_ids"], b["hash_ids"]):
            if x != y:
                break
            same += 1
        return same * a["block_size"] // block_tokens

    by_trace = {}
    for r in requests:
        by_trace.setdefault(r["trace_id"], []).append(r)
    values = {}
    for r in requests:
        key = r["request_id"]
        later = (
            q
            for q in by_trace[r["trace_id"]]
            if q["request_id"] != key and q["request_id"] not in ancestors[key]
        )
        values[key] = block_tokens * max((shared_blocks(r, q) for q in later), default=0)
    return values


# What "large" is sent as with --next-turn-class: above any router threshold.
LARGE_TURN = 16777216
# The options that make the harness silent, coarse or wrong, with the value that is "off".
IMPERFECT_OFF = {
    "silent_sessions": 0.0,
    "silent_requests": 0.0,
    "size_class": 0,
    "size_noise": 0.0,
    "false_announce": 0.0,
    "missing_end": 0.0,
    "limit_scale": 1.0,
    "seed": 0,
}


def hint_uniform(seed, name, unit):
    """A number in [0, 1) that depends only on (seed, name, unit)."""
    material = json.dumps([seed, name, unit], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big") / 2.0**64


def hint_normal(seed, name, unit):
    """A standard normal draw from two such numbers (Box and Muller)."""
    a = max(hint_uniform(seed, name + "-a", unit), 2.0**-64)
    b = hint_uniform(seed, name + "-b", unit)
    return math.sqrt(-2.0 * math.log(a)) * math.cos(2.0 * math.pi * b)


def own_new_input(requests, block_tokens):
    """The new input of every request, as next_turn_tokens counts it: its prompt less the
    longest prefix, in full engine blocks, that a request it waits for starts it with."""
    by_id = {r["request_id"]: r for r in requests}
    parents = {r["request_id"]: set(r["dependencies"]) for r in requests}
    ancestors = {}
    for key in TopologicalSorter(parents).static_order():
        found = set(parents[key])
        for parent in parents[key]:
            found |= ancestors[parent]
        ancestors[key] = found

    def shared_blocks(a, b):
        if a["trace_id"] != b["trace_id"]:
            return 0
        same = 0
        for x, y in zip(a["hash_ids"], b["hash_ids"]):
            if x != y:
                break
            same += 1
        return same * a["block_size"] // block_tokens

    out = {}
    for r in requests:
        key = r["request_id"]
        prefix = max((shared_blocks(by_id[a], r) for a in ancestors[key]), default=0)
        out[key] = r["in"] - prefix * block_tokens
    return out


def imperfect(
    requests, exact_words, exact_sizes, exact_limits, options, block_tokens, with_size, with_limit
):
    """What a harness that is silent, coarse or wrong sends on each request:
    {request_id: {"word": "false" | "true" | None, "size": int | None, "limit": int | None,
    "notes": [the options that changed this request]}}.

    exact_words   {request_id: "false" | "true" | None}, from harness_hints
    exact_sizes   {request_id: tokens} on the requests that say "false", from next_turn_tokens
    exact_limits  {request_id: tokens} on every request, from reuse_limit_tokens
    with_size     False when the run sends no next-turn header: no size is sent at all
    with_limit    False when the run sends no reuse-limit header: no limit is sent at all

    Options (IMPERFECT_OFF has the value of each that changes nothing):

    silent_sessions F  each session says nothing at all with the chance F, drawn for each
                       session by itself: no x-dynamo-session-final, no size and no limit on
                       any of its requests. A session here is one trace, a main stream with
                       its sub-agent streams: one harness process. x-dynamo-session-id is
                       still sent, as without any hint flag.
    silent_requests F  each request says nothing with the chance F, drawn by itself.
    size_class B       the size is said as a class: 0 when it is below B tokens, LARGE_TURN
                       when it is B or more. A router compares the value with its threshold,
                       so B at the threshold changes no decision.
    size_noise S       the size is wrong by a factor: max(1, round(exact x 2^(S x z))), z a
                       standard normal draw per request. S is the spread in doublings.
    false_announce F   each stream end announces, with the chance F, a next turn that never
                       comes: the last request of a stream that the exact rule gives "true" or
                       nothing says "false", with its own new input as the size ("the next turn will
                       be like this one") and its whole prompt, in full blocks, as the limit
                       (a harness that expects a next turn expects it to start with this
                       prompt).
    missing_end F      each request that the exact rule gives "true" says nothing with the
                       chance F. Its limit is left as it is: it speaks of the prompt, not the
                       stream.
    limit_scale X      every limit that is sent is the exact one times X, rounded down to
                       whole blocks. Below 1 every prompt that is continued says too little.
    seed N             seeds every draw. A draw is the first 8 bytes of sha256 of the JSON
                       [seed, option, ID] (the request's ID, or the trace's for silent
                       sessions): it depends on nothing else, and a unit that is hit at the
                       chance F is hit at every larger one.

    F is a chance for each unit, not a share of them: how many units a seed hits is a draw
    too (at 0.5, 8 to 23 of 32 sessions over the seeds 0 to 99). imperfect_hits counts them,
    and the summary has the counts: name an arm by what its seed hit, not by F.

    Order: false announcements, missing ends (a request hit by both says "false"), the two
    silent options (which remove everything), then the noise and the class on every size that
    is still sent, and the scale on every limit that is still sent. With every option off the
    exact values come back and no request has a note.
    """
    opt = dict(IMPERFECT_OFF)
    opt.update(options or {})
    seed = opt["seed"]
    has_next = {r["prev_request_id"] for r in requests if r.get("prev_request_id")}
    new_input = own_new_input(requests, block_tokens) if opt["false_announce"] > 0 else {}
    out = {}
    for r in requests:
        key = r["request_id"]
        word = exact_words[key]
        size = exact_sizes.get(key) if (with_size and word == "false") else None
        limit = exact_limits.get(key) if with_limit else None
        notes = []
        stream_end = key not in has_next
        if (
            opt["false_announce"] > 0
            and stream_end
            and word != "false"
            and hint_uniform(seed, "false_announce", key) < opt["false_announce"]
        ):
            word, notes = "false", notes + ["false_announce"]
            size = new_input[key] if with_size else None
            limit = r["in"] // block_tokens * block_tokens if with_limit else None
        if (
            opt["missing_end"] > 0
            and word == "true"
            and hint_uniform(seed, "missing_end", key) < opt["missing_end"]
        ):
            word, notes = None, notes + ["missing_end"]
        if (
            opt["silent_sessions"] > 0
            and hint_uniform(seed, "silent_sessions", r["trace_id"]) < opt["silent_sessions"]
        ):
            if word is not None or size is not None or limit is not None:
                notes = notes + ["silent_session"]
            word, size, limit = None, None, None
        if (
            opt["silent_requests"] > 0
            and hint_uniform(seed, "silent_requests", key) < opt["silent_requests"]
        ):
            if word is not None or size is not None or limit is not None:
                notes = notes + ["silent_request"]
            word, size, limit = None, None, None
        if size is not None and opt["size_noise"] > 0:
            factor = 2.0 ** (opt["size_noise"] * hint_normal(seed, "size_noise", key))
            noisy = max(1, round(size * factor))
            if noisy != size:
                notes = notes + ["size_noise"]
            size = noisy
        if size is not None and opt["size_class"] > 0:
            size = LARGE_TURN if size >= opt["size_class"] else 0
            notes = notes + ["size_class"]
        if limit is not None and opt["limit_scale"] != 1.0:
            scaled = int(limit * opt["limit_scale"]) // block_tokens * block_tokens
            if scaled != limit:
                notes = notes + ["limit_scale"]
            limit = scaled
        out[key] = {"word": word, "size": size, "limit": limit, "notes": notes}
    return out


def imperfect_hits(requests, options):
    """How many units the two silent options of imperfect() hit, by the same draws: the
    sessions (traces) that are silent and the requests they have, and the requests that are
    silent by themselves. A chance of one half for each of 32 sessions is 14 silent sessions
    at one seed and 19 at another: these are the numbers an arm is named by. (What the other
    options changed is counted from the requests themselves: the summary's `changes`.)"""
    opt = dict(IMPERFECT_OFF)
    opt.update(options or {})
    seed = opt["seed"]

    def hit(name, unit):
        return opt[name] > 0 and hint_uniform(seed, name, unit) < opt[name]

    traces = sorted({r["trace_id"] for r in requests})
    silent = {trace for trace in traces if hit("silent_sessions", trace)}
    return {
        "sessions": len(traces),
        "silent_sessions": len(silent),
        "requests": len(requests),
        "requests_of_silent_sessions": sum(r["trace_id"] in silent for r in requests),
        "silent_requests": sum(hit("silent_requests", r["request_id"]) for r in requests),
    }


def stream(url, timeout, body, req, row, origin):
    client_id = str(uuid.uuid4())
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "x-dynamo-session-id": req["stream_id"],
        "x-request-id": client_id,
    }
    if row.get("session_final_hint") is not None:
        headers["x-dynamo-session-final"] = row["session_final_hint"]
    if row.get("next_turn_tokens") is not None:
        headers[row["next_turn_header"]] = str(row["next_turn_tokens"])
    if row.get("reuse_limit_tokens") is not None:
        headers[row["reuse_limit_header"]] = str(row["reuse_limit_tokens"])
    request = Request(url.rstrip("/") + "/v1/completions", body, headers)
    row["client_request_id"] = client_id
    row["sent_s"] = time.monotonic() - origin
    usage, done = {}, False
    try:
        with urlopen(request, timeout=timeout) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if "error" in event:
                    raise ValueError(str(event["error"]))
                if event.get("id"):
                    if row["request_id"] not in (None, event["id"]):
                        raise ValueError("SSE request ID changed")
                    row["request_id"] = event["id"]
                ext = event.get("nvext") or {}
                for role, worker in (ext.get("worker_id") or {}).items():
                    if worker is not None:
                        if row["worker_ids"].get(role, worker) != worker:
                            raise ValueError("serving worker ID changed")
                        row["worker_ids"][role] = worker
                ids = ext.get("completion_token_ids") or []
                choices = event.get("choices") or []
                if row["first_token_s"] is None and (
                    ids or any(c.get("text") for c in choices)
                ):
                    row["first_token_s"] = time.monotonic() - origin
                row["output_token_ids"].extend(ids)
                for choice in choices:
                    if choice.get("finish_reason"):
                        row["finish_reason"] = choice["finish_reason"]
                usage = event.get("usage") or usage
        row["prompt_tokens"] = usage.get("prompt_tokens")
        row["completion_tokens"] = usage.get("completion_tokens")
        row["cached_tokens"] = (usage.get("prompt_tokens_details") or {}).get(
            "cached_tokens"
        )
        if not (
            done
            and row["finish_reason"]
            and row["first_token_s"] is not None
            and row["request_id"]
        ):
            raise ValueError("incomplete SSE response")
        if (
            row["prompt_tokens"],
            row["completion_tokens"],
            len(row["output_token_ids"]),
        ) != (req["in"], req["out"], req["out"]):
            raise ValueError(
                f"unexpected engine token counts {usage}; "
                f"received {len(row['output_token_ids'])} IDs"
            )
        workers = row["worker_ids"]
        prefill, decode = (
            workers.get("prefill_worker_id"),
            workers.get("decode_worker_id"),
        )
        pin = row["pinned_decode_worker_id"]
        # A request the router prefills on its decode worker has no prefill worker.
        if (
            decode is None
            or prefill == decode
            or (pin is not None and pin != decode)
        ):
            raise ValueError(
                f"could not verify disaggregated worker placement: {workers}, pin={pin}"
            )
        row["local_prefill"] = prefill is None
        row["status"] = "ok"
    except HTTPError as exc:
        row["error"] = f"HTTP {exc.code}: {exc.read(2048).decode(errors='replace')}"
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        row["end_s"] = time.monotonic() - origin
        if row["first_token_s"] is not None:
            row["ttft_ms"] = (row["first_token_s"] - row["sent_s"]) * 1000
            row["scheduled_ttft_ms"] = (
                row["first_token_s"] - row["scheduled_s"]
            ) * 1000
            row["ready_ttft_ms"] = (row["first_token_s"] - row["causal_ready_s"]) * 1000


def occupancy(intervals, duration, target):
    edges = Counter()
    for start, end in intervals:
        edges[start] += 1
        edges[end] -= 1
    prior, active, peak, integral, at_target = 0, 0, 0, 0.0, 0.0
    for timestamp, change in sorted(edges.items()):
        dt = timestamp - prior
        integral += active * dt
        if active >= target:
            at_target += dt
        active += change
        peak = max(peak, active)
        prior = timestamp
    return {
        "peak": peak,
        "average": integral / duration,
        "fraction_at_target": at_target / duration,
    }


def latency_quantiles(values):
    if not values:
        return {}
    values = sorted(values)
    return {
        f"p{percent}": values[math.ceil(percent / 100 * len(values)) - 1]
        for percent in (50, 90, 99)
    }


async def replay(args):
    data = args.manifest.read_bytes()
    manifest = json.loads(data)
    requests = manifest["requests"]
    digest = hashlib.sha256(data).hexdigest()
    if manifest.get("schema_version") != 1 or not requests:
        raise ValueError("expected a nonempty version 1 request manifest")
    keys = [r["request_id"] for r in requests]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate manifest request IDs")
    graph = {r["request_id"]: r["dependencies"] for r in requests}
    if set(TopologicalSorter(graph).static_order()) != set(keys):
        raise ValueError("manifest dependency points outside this workload")
    prep_start = time.monotonic()
    bodies = {r["request_id"]: prepare(r, args) for r in requests}
    prep_s = time.monotonic() - prep_start
    prep_bytes = sum(len(body) for body, _, _ in bodies.values())
    print(
        f"Prepared {len(requests)} request bodies ({prep_bytes} bytes) "
        f"in {prep_s:.2f}s before replay",
        flush=True,
    )
    hints = {}
    if args.harness_hints:
        hints = harness_hints(requests, args.hint_block_tokens)
        said = Counter(hint for hint, _ in hints.values())
        print(
            f"Harness hints in x-dynamo-session-final: {said['false']} requests say false "
            f"(next turn coming), {said['true']} say true (session ended), "
            f"{said[None]} say nothing",
            flush=True,
        )
    # How large the next turn is, on the requests that say "false".
    sizes = {}
    if args.next_turn_header:
        sizes = next_turn_tokens(requests, args.hint_block_tokens)
        sizes = {key: value for key, value in sizes.items() if hints[key][0] == "false"}
        print(
            f"Next turn's new input tokens in {args.next_turn_header}: on {len(sizes)} requests",
            flush=True,
        )
    # How much of each prompt a later request starts with, on every request.
    limits = {}
    if args.reuse_limit_header:
        limits = reuse_limit_tokens(requests, args.hint_block_tokens)
        below = sum(
            limits[r["request_id"]] < r["in"] // args.hint_block_tokens * args.hint_block_tokens
            for r in requests
        )
        print(
            f"Reuse limit in {args.reuse_limit_header}: on {len(limits)} requests, "
            f"below the prompt on {below}",
            flush=True,
        )
    # A harness that is silent, coarse or wrong: what each request sends in the place of the
    # exact values. None when every such option is off.
    sent = None
    imperfections = {
        "silent_sessions": args.hint_silent_sessions,
        "silent_requests": args.hint_silent_requests,
        "size_class": args.next_turn_class,
        "size_noise": args.next_turn_noise,
        "false_announce": args.hint_false_announce,
        "missing_end": args.hint_missing_end,
        "limit_scale": args.reuse_limit_scale,
    }
    if any(imperfections[name] != IMPERFECT_OFF[name] for name in imperfections):
        imperfections["seed"] = args.hint_seed
        sent = imperfect(
            requests,
            {key: hint for key, (hint, _) in hints.items()},
            sizes,
            limits,
            imperfections,
            args.hint_block_tokens,
            bool(args.next_turn_header),
            bool(args.reuse_limit_header),
        )
        said = Counter(row["word"] for row in sent.values())
        print(
            f"Imperfect harness {json.dumps(imperfections, sort_keys=True)}: "
            f"{said['false']} requests say false, {said['true']} say true, {said[None]} say "
            f"nothing; {sum(bool(row['notes']) for row in sent.values())} requests changed",
            flush=True,
        )
        hits = imperfect_hits(requests, imperfections)
        print(
            f"Imperfect harness, what the seed hit: {hits['silent_sessions']} of "
            f"{hits['sessions']} sessions silent ({hits['requests_of_silent_sessions']} of "
            f"{hits['requests']} requests); {hits['silent_requests']} of "
            f"{hits['requests']} requests silent by themselves",
            flush=True,
        )
    semaphore = asyncio.Semaphore(args.concurrency)
    finished = {key: asyncio.Event() for key in keys}
    errors = 0
    samples = []
    loop = asyncio.get_running_loop()
    with (
        ThreadPoolExecutor(args.concurrency) as pool,
        args.output.open("x", buffering=1) as ledger,
    ):
        start_unix, origin = time.time(), time.monotonic()

        async def run_one(req):
            nonlocal errors
            key = req["request_id"]
            scheduled = req["arrival_s"] * args.time_scale
            await asyncio.sleep(max(0, origin + scheduled - time.monotonic()))
            for dep in graph[key]:
                await finished[dep].wait()
            ready = time.monotonic() - origin
            body, prompt_hash, known = bodies[key]
            row = {
                "request_key": key,
                "trace_id": req["trace_id"],
                "session_id": req["stream_id"],
                "turn_id": req["turn_id"],
                "dependencies": graph[key],
                "manifest_sha256": digest,
                "seed": args.seed,
                "model": args.model,
                "time_scale": args.time_scale,
                "concurrency": args.concurrency,
                "pinned_decode_worker_id": args.decode_worker_id,
                "start_unix_s": start_unix,
                "scheduled_s": scheduled,
                "recorded_arrival_s": req["arrival_s"],
                "causal_ready_s": ready,
                "entered_backlog": semaphore.locked(),
                "request_id": None,
                "status": "error",
                "error": None,
                "first_token_s": None,
                "ttft_ms": None,
                "scheduled_ttft_ms": None,
                "ready_ttft_ms": None,
                "finish_reason": None,
                "prompt_sha256": prompt_hash,
                "known_prefix_tokens": known,
                "expected_prompt_tokens": req["in"],
                "expected_completion_tokens": req["out"],
                "prompt_tokens": None,
                "completion_tokens": None,
                "cached_tokens": None,
                "output_token_ids": [],
                "worker_ids": {},
            }
            if args.harness_hints:
                row["session_final_hint"], row["hint_reused_blocks"] = hints[key]
            if args.next_turn_header:
                row["next_turn_header"] = args.next_turn_header
                row["next_turn_tokens"] = sizes.get(key)
            if args.reuse_limit_header:
                row["reuse_limit_header"] = args.reuse_limit_header
                row["reuse_limit_tokens"] = limits[key]
            if sent is not None:
                # What is sent, and beside it what the exact rule gives.
                row["session_final_exact"] = row["session_final_hint"]
                row["session_final_hint"] = sent[key]["word"]
                if args.next_turn_header:
                    row["next_turn_exact"] = row["next_turn_tokens"]
                    row["next_turn_tokens"] = sent[key]["size"]
                if args.reuse_limit_header:
                    row["reuse_limit_exact"] = row["reuse_limit_tokens"]
                    row["reuse_limit_tokens"] = sent[key]["limit"]
                row["hint_changes"] = sent[key]["notes"]
            async with semaphore:
                row["client_admit_s"] = time.monotonic() - origin
                await loop.run_in_executor(
                    pool, stream, args.url, args.timeout, body, req, row, origin
                )
            finished[key].set()
            errors += row["status"] != "ok"
            samples.append(row)
            ledger.write(json.dumps(row, separators=(",", ":")) + "\n")

        await asyncio.gather(
            *(run_one(r) for r in sorted(requests, key=lambda r: r["arrival_s"]))
        )
    elapsed = max(row["end_s"] for row in samples)
    successful = [r for r in samples if r["status"] == "ok"]
    output_tokens = sum(r["completion_tokens"] for r in successful)
    prompt_tokens = sum(r["prompt_tokens"] for r in successful)
    summary = {
        "requests": len(requests),
        "errors": errors,
        "duration_s": elapsed,
        "trajectories": len({r["trace_id"] for r in samples}),
        "streams": len({r["session_id"] for r in samples}),
        "manifest_sha256": digest,
        "seed": args.seed,
        "time_scale": args.time_scale,
        "concurrency": args.concurrency,
        "pinned_decode_worker_id": args.decode_worker_id,
        "prepared_bytes": prep_bytes,
        "preparation_s": prep_s,
        **(
            {
                "harness_hints": {
                    "header": "x-dynamo-session-final",
                    "block_tokens": args.hint_block_tokens,
                    "false": sum(h == "false" for h, _ in hints.values()),
                    "true": sum(h == "true" for h, _ in hints.values()),
                    "none": sum(h is None for h, _ in hints.values()),
                }
            }
            if args.harness_hints
            else {}
        ),
        **(
            {
                "next_turn": {
                    "header": args.next_turn_header,
                    "requests": len(sizes),
                    "tokens": sorted(sizes.values()),
                }
            }
            if args.next_turn_header
            else {}
        ),
        **(
            {
                "reuse_limit": {
                    "header": args.reuse_limit_header,
                    "block_tokens": args.hint_block_tokens,
                    "requests": len(limits),
                    "below_prompt": sum(
                        limits[r["request_id"]]
                        < r["in"] // args.hint_block_tokens * args.hint_block_tokens
                        for r in requests
                    ),
                    "tokens": sum(limits.values()),
                }
            }
            if args.reuse_limit_header
            else {}
        ),
        **(
            {
                "hint_imperfections": {
                    "options": imperfections,
                    "false": sum(row["word"] == "false" for row in sent.values()),
                    "true": sum(row["word"] == "true" for row in sent.values()),
                    "none": sum(row["word"] is None for row in sent.values()),
                    "sizes_sent": sum(row["size"] is not None for row in sent.values()),
                    "limits_sent": sum(row["limit"] is not None for row in sent.values()),
                    "changed_requests": sum(bool(row["notes"]) for row in sent.values()),
                    "changes": dict(
                        sorted(Counter(n for row in sent.values() for n in row["notes"]).items())
                    ),
                    "hit": imperfect_hits(requests, imperfections),
                }
            }
            if sent is not None
            else {}
        ),
        "successful_requests_per_s": len(successful) / elapsed,
        "output_tokens_per_s": output_tokens / elapsed,
        "logical_input_tokens_per_s": prompt_tokens / elapsed,
        "logical_input_and_output_tokens_per_s": (prompt_tokens + output_tokens)
        / elapsed,
        "send_to_first_token_ms": latency_quantiles([r["ttft_ms"] for r in successful]),
        "eligible_to_first_token_ms": latency_quantiles(
            [r["ready_ttft_ms"] for r in successful]
        ),
        "scheduled_to_first_token_ms": latency_quantiles(
            [r["scheduled_ttft_ms"] for r in successful]
        ),
        "actual_decode_counts": dict(
            Counter(r["worker_ids"]["decode_worker_id"] for r in successful)
        ),
        "http_in_flight": occupancy(
            [(r["sent_s"], r["end_s"]) for r in samples], elapsed, args.concurrency
        ),
        "ready_backlog": occupancy(
            [
                (r["causal_ready_s"], r["client_admit_s"])
                for r in samples
                if r["entered_backlog"]
            ],
            elapsed,
            1,
        ),
    }
    with args.output.with_suffix(".summary.json").open("x") as out:
        print(json.dumps(summary, indent=2), file=out)
    print(json.dumps(summary))
    return bool(errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:29900")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--concurrency", required=True, type=int)
    parser.add_argument(
        "--decode-worker-id",
        type=int,
        help="Pin decode placement and verify each response",
    )
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument(
        "--saturate",
        dest="time_scale",
        action="store_const",
        const=0.0,
        help="Dispatch immediately, honoring dependencies and the concurrency limit",
    )
    timing.add_argument(
        "--time-scale",
        type=float,
        default=1.0,
        help="Multiply trace arrival offsets by this factor (1 is original pace)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument(
        "--harness-hints",
        action="store_true",
        help="Send x-dynamo-session-final: false on a request whose prompt a later request "
        "continues and true on a stream's last request whose KV nothing reuses",
    )
    parser.add_argument(
        "--hint-block-tokens",
        type=int,
        default=256,
        help="Tokens per engine KV block, for --harness-hints (the launcher's BLOCK_SIZE)",
    )
    parser.add_argument(
        "--next-turn-header",
        default="",
        help="With --harness-hints: on a request that says false, also send this header with "
        "the new input tokens of the next request that continues its prompt",
    )
    parser.add_argument(
        "--reuse-limit-header",
        default="",
        help="With --harness-hints: on every request, also send this header with the number "
        "of leading tokens of its prompt that a later request will start with",
    )
    parser.add_argument(
        "--reuse-limit-scale",
        type=float,
        default=1.0,
        help="With --reuse-limit-header: send the limit times this factor, rounded down to "
        "whole blocks (below 1 the harness says too little)",
    )
    parser.add_argument(
        "--hint-silent-sessions",
        type=float,
        default=0.0,
        help="With --harness-hints: each session (trace) says nothing at all with this "
        "chance, drawn by itself; the summary has how many the seed hit",
    )
    parser.add_argument(
        "--hint-silent-requests",
        type=float,
        default=0.0,
        help="With --harness-hints: each request says nothing at all with this chance, "
        "drawn by itself; the summary has how many the seed hit",
    )
    parser.add_argument(
        "--next-turn-class",
        type=int,
        default=0,
        help="With --next-turn-header: say the size as a class, 0 below this many tokens and "
        f"{LARGE_TURN} at or above",
    )
    parser.add_argument(
        "--next-turn-noise",
        type=float,
        default=0.0,
        help="With --next-turn-header: the size is wrong by a factor 2^(S x z), z standard "
        "normal; S is this spread in doublings",
    )
    parser.add_argument(
        "--hint-false-announce",
        type=float,
        default=0.0,
        help="With --harness-hints: each stream end says false with this chance, a next "
        "turn that never comes",
    )
    parser.add_argument(
        "--hint-missing-end",
        type=float,
        default=0.0,
        help="With --harness-hints: each request that would say true says nothing with "
        "this chance",
    )
    parser.add_argument(
        "--hint-seed",
        type=int,
        default=0,
        help="Seeds the draws of the options that make the harness silent or wrong",
    )
    parser.set_defaults(time_scale=1.0)
    args = parser.parse_args()
    if args.next_turn_header and not args.harness_hints:
        parser.error("--next-turn-header needs --harness-hints")
    if args.next_turn_header != args.next_turn_header.strip().lower() or " " in args.next_turn_header:
        parser.error("--next-turn-header is a header name in lower case")
    if args.reuse_limit_header and not args.harness_hints:
        parser.error("--reuse-limit-header needs --harness-hints")
    if (
        args.reuse_limit_header != args.reuse_limit_header.strip().lower()
        or " " in args.reuse_limit_header
    ):
        parser.error("--reuse-limit-header is a header name in lower case")
    if args.reuse_limit_header and args.reuse_limit_header in (
        args.next_turn_header,
        "x-dynamo-session-final",
        "x-dynamo-session-id",
    ):
        parser.error("--reuse-limit-header must be a header of its own")
    shares = (
        args.hint_silent_sessions,
        args.hint_silent_requests,
        args.hint_false_announce,
        args.hint_missing_end,
    )
    if not all(math.isfinite(share) and 0 <= share <= 1 for share in shares):
        parser.error("a share (--hint-silent-..., --hint-false-announce, --hint-missing-end) is 0 to 1")
    if any(shares) and not args.harness_hints:
        parser.error("the --hint-... options need --harness-hints")
    if args.next_turn_class < 0 or not math.isfinite(args.next_turn_noise) or args.next_turn_noise < 0:
        parser.error("--next-turn-class and --next-turn-noise are not negative")
    if (args.next_turn_class or args.next_turn_noise) and not args.next_turn_header:
        parser.error("--next-turn-class and --next-turn-noise need --next-turn-header")
    if not math.isfinite(args.reuse_limit_scale) or args.reuse_limit_scale < 0:
        parser.error("--reuse-limit-scale is not negative")
    if args.reuse_limit_scale != 1.0 and not args.reuse_limit_header:
        parser.error("--reuse-limit-scale needs --reuse-limit-header")
    if args.hint_seed < 0:
        parser.error("--hint-seed is not negative")
    if args.output.with_suffix(
        ".summary.json"
    ).exists() or args.output == args.output.with_suffix(".summary.json"):
        parser.error("specify a new output ledger and corresponding .summary.json")
    if (
        args.concurrency < 1
        or not math.isfinite(args.time_scale)
        or args.time_scale < 0
        or args.timeout <= 0
        or args.hint_block_tokens < 1
    ):
        parser.error("invalid concurrency, interval scale, timeout or hint block size")
    sys.exit(asyncio.run(replay(args)))
