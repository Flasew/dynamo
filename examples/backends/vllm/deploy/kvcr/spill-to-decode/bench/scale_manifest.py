#!/usr/bin/env python3
"""Shrink an AgentX manifest so its prompts fit a smaller context window.

Keeps every k-th 64-token trace block of each request. Two requests that shared a leading run of
blocks still share a leading run a k-th as long, so the prefix structure of the sessions is kept.
"""
import json
import statistics
import sys

src, dst, k, max_ctx = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
m = json.load(open(src))
size = m["requests"][0]["block_size"]
for r in m["requests"]:
    tail = r["in"] - len(r["hash_ids"]) * size
    r["hash_ids"] = r["hash_ids"][::k]
    r["in"] = len(r["hash_ids"]) * size + max(tail // k, 0)
    if r["in"] <= 0:
        r["in"] = size
    r["out"] = max(r["out"] // k, 4)
    assert r["in"] + r["out"] <= max_ctx, (r["request_id"], r["in"], r["out"])
ins = [r["in"] for r in m["requests"]]
m["selection"] = dict(m["selection"], name=m["selection"].get("name", "") + f"-div{k}", context_tokens=max_ctx)
m["summary"] = dict(requests=len(ins), prompt_tokens=dict(total=sum(ins), p50=statistics.median(ins), max=max(ins)),
                    output_tokens=dict(total=sum(r["out"] for r in m["requests"])))
json.dump(m, open(dst, "w"))
print(dst, m["summary"])
