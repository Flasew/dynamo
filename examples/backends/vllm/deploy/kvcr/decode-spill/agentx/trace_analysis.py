# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bound incremental P cache hits from a fixed-work, 1P1D AgentX comparison."""

import argparse
import ast
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from replay import token_block
from telemetry import ANSI, jsonl, quantiles, timestamp, worker_spans
from trace_keys import token_fingerprint

B = 256
KV_BYTES = 131072  # Llama 3.1 8B BF16 with 8 KV heads, 32 layers, 128 head dim.
# Per-layer matrix parameters for this GQA/SwiGLU architecture.
MATRIX = 32 * (2 * 4096**2 + 2 * 4096 * 1024 + 3 * 4096 * 14336)


def prompt_flops(n):
    return 2 * MATRIX * n + 2 * 32 * 4096 * n * (n + 1)


@lru_cache(65536)
def digest_block(seed, trace, ids):
    tokens = tuple(t for i in ids for t in token_block(seed, trace, "block", i, 64))
    return token_fingerprint(tokens)


def prompt_blocks(source):
    h = source["hash_ids"]
    return tuple(tuple(h[i : i + 4]) for i in range(0, len(h) - 3, 4))


def overlap(x, y):
    return next(
        (i for i, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y))
    )


def read_arm(root, source, manifest_sha, allow_errors=False):
    rows = list(jsonl(root / "requests.jsonl"))
    if len(rows) != len(source) or {r["request_key"] for r in rows} != set(source):
        raise ValueError(f"incomplete fixed-work ledger at {root}")
    if any(
        r["manifest_sha256"] != manifest_sha
        or (r["status"] != "ok" and not allow_errors)
        for r in rows
    ):
        raise ValueError(f"failed requests or mismatched manifest at {root}")
    last_response = max(r["start_unix_s"] + r["end_s"] for r in rows)
    failure = "disabling decode spill after inventory failure"
    with (root / "frontend.log").open(errors="replace") as frontend:
        for line in frontend:
            if (
                failure in line
                and timestamp(ANSI.sub("", line.partition(failure)[0])) <= last_response
            ):
                raise ValueError(
                    f"admission classifier disabled during experiment at {root}: {ANSI.sub('', line).strip()}"
                )
    rows = [r for r in rows if r["status"] == "ok"]
    for r in rows:
        s = source[r["request_key"]]
        if (
            r["prompt_tokens"] != s["in"]
            or r["completion_tokens"] != s["out"]
            or len(r["output_token_ids"]) != s["out"]
            or r["cached_tokens"] is None
        ):
            raise ValueError(
                f"invalid prompt/output/cache counts in {r['request_key']}"
            )
    rpc = worker_spans(
        root / "prefill.log", {r["request_id"].split("-", 1)[1] for r in rows}
    )
    for r in rows:
        rid = r["request_id"].split("-", 1)[1]
        span = rpc[rid]
        if span["worker"] != r["worker_ids"]["prefill_worker_id"]:
            raise ValueError("P worker mismatch")
        if span["completed"] < span["received"]:
            raise ValueError("reversed P worker span")
        r["prefill_received"] = span["received"]
        r["prefill_ms"] = 1000 * (span["completed"] - span["received"])
    return sorted(rows, key=lambda r: r["prefill_received"])


class Inventory:
    def __init__(self, root):
        self.events = list(jsonl(root / "managed.jsonl"))
        self.seen = {"prefill": set(), "decode": set()}
        self.index = 0
        self.edges = {}
        self.keys = {}
        self.metadata = json.loads((root / "managed-summary.json").read_text())
        self.key_meta = json.loads((root / "key-map-summary.json").read_text())
        if (
            not all(self.metadata["complete_from_start"].values())
            or self.key_meta["first_seq"] != {"prefill": 0, "decode": 0}
            or self.key_meta["gaps"]
        ):
            raise ValueError(
                "cannot attribute missing keys with incomplete inventories"
            )
        for role, seq, key, parent, digest in jsonl(root / "key-map.jsonl"):
            edge = (parent, digest)
            if (
                self.edges.setdefault(edge, key) != key
                or self.keys.setdefault(key, edge) != edge
            ):
                raise ValueError("ambiguous token-fingerprint/parent relation")

    def advance(self, t):
        while self.index < len(self.events) and self.events[self.index][0] <= t:
            _, role, _, expected, changes = self.events[self.index]
            resident = self.seen[role]
            for kind, _, hashes in changes:
                if kind == "AllBlocksCleared":
                    resident.clear()
                elif kind == "BlockStored":
                    resident.update(hashes)
                elif kind == "BlockRemoved":
                    resident.difference_update(hashes)
                else:
                    raise ValueError(kind)
            if len(resident) != expected:
                raise ValueError("inventory reconstruction failed")
            self.index += 1

    def resolve(self, req, blocks):
        parent = None
        keys = []
        for block in blocks:
            parent = self.edges.get(
                (parent, digest_block(req["seed"], req["trace_id"], block))
            )
            if parent is None:
                break
            keys.append(parent)
        return keys


def role_snapshot(inv, keys, prefix, hit, limit, cutoff):
    p, d = inv.seen["prefill"], inv.seen["decode"]
    # Published event subscriber wall clock approximates its managed inventory at P RPC entry.
    inventory = Counter()
    for i in range(hit, prefix):
        if i >= len(keys):
            tag = "unmapped"
        elif keys[i] in p:
            tag = "P_resident"
        elif keys[i] in d:
            tag = "D_only"
        else:
            tag = "neither"
        inventory[tag] += B
    remote = extra = 0
    for i, key in enumerate(keys[:512]):
        if key not in p and key not in d:
            break
        if key not in p:
            remote += 1
            if hit <= i < prefix:
                extra += 1
    return inventory, min(extra, limit) * B if remote * B >= cutoff else 0


def stageable(inv, cfg):
    p, d = inv.seen["prefill"], inv.seen["decode"]
    cap_p = cfg["prefill"]["capacity_blocks"]
    cap_d = cfg["decode"]["capacity_blocks"]
    pressured = len(p) >= cap_p - cap_p // 5
    spare = len(d) < cap_d - (cap_d + 3) // 4
    if not pressured or not spare:
        return pressured, spare, set()
    owned = p | d

    @lru_cache(None)
    def reachable(key):
        if key not in owned or key not in inv.keys:
            return False
        parent = inv.keys[key][0]
        return parent is None or reachable(parent)

    return pressured, spare, {k for k in p - d if reachable(k)}


def characterize(root, rows, source):
    cfg = json.loads((root / "policy.json").read_text())["request_classifier"][
        "parameters"
    ]
    off = json.loads((root / "prefill-transfer.json").read_text())[
        "kv_connector_extra_config"
    ]["connectors"][1]["kv_connector_extra_config"]
    primary_limit = off["cpu_bytes_to_use"] // (B * KV_BYTES)
    if cfg["block_size"] != B:
        raise ValueError("expected Llama 256-token logical blocks")
    inv = Inventory(root)
    prior = defaultdict(list)
    totals = Counter()
    classes = Counter()
    details = []
    earlier_candidates = set()
    for row in rows:
        src = source[row["request_key"]]
        blocks = prompt_blocks(src)
        hist = prior[row["trace_id"]]
        # Include earlier RPC starts even when their P work was still outstanding,
        # to give the ideal causal cache at least as much credit as a completed-only model.
        repeated = min(
            max((overlap(old, blocks) for old in hist), default=0),
            (src["in"] - 1) // B,
            512,
        )
        hist.append(blocks)
        actual = row["cached_tokens"]
        if not 0 <= actual <= src["in"]:
            raise ValueError("invalid P cached prefix")
        # Round UP actual cache hits before counting extra complete logical blocks.
        hit = (actual + B - 1) // B
        extra = max(repeated - hit, 0)
        fits = min(extra, primary_limit, cfg["decode"]["capacity_blocks"])
        totals.update(
            {
                "observed_cached_tokens": actual,
                "total_prompt_tokens": src["in"],
                "previously_issued_full_prefix_tokens": B * repeated,
                "incremental_repeat_tokens": B * extra,
                "single_primary_wave_tokens": B * fits,
                "single_primary_wave_overflow_tokens": B * (extra - fits),
                "cached_above_estimated_history_tokens": max(0, actual - B * repeated),
                "incremental_repeat_requests": int(extra > 0),
                "single_wave_overflow_requests": int(fits < extra),
                "unlimited_incremental_repeat_saved_FLOPs": prompt_flops(
                    (hit + extra) * B
                )
                - prompt_flops(hit * B),
                "unlimited_incremental_repeat_read_KV_bytes": extra * B * KV_BYTES,
                "single_wave_KV_bytes": B * fits * KV_BYTES,
                "single_wave_FLOPs": prompt_flops((hit + fits) * B)
                - prompt_flops(hit * B),
            }
        )
        inv.advance(row["prefill_received"])
        pressure, spare, candidates = stageable(inv, cfg)
        totals["P_pressure_arrivals"] += pressure
        totals["D_spare_arrivals"] += spare
        totals["both_capacity_conditions_arrivals"] += pressure and spare
        totals["P_only_root_reachable_candidate_arrivals"] += bool(candidates)
        totals["most_P_only_root_reachable_candidates"] = max(
            totals["most_P_only_root_reachable_candidates"], len(candidates)
        )
        keys = inv.resolve(row, blocks)
        c, actionable = role_snapshot(
            inv, keys, repeated, hit, primary_limit, cfg.get("min_readback_tokens", 0)
        )
        classes.update(c)
        missing = tuple(
            k
            for k in keys[hit:repeated]
            if k not in inv.seen["prefill"] and k not in inv.seen["decode"]
        )
        possible = sum(k in earlier_candidates for k in missing)
        # Frozen no-move inventory, augmented by every previously stageable
        # source-only key. Root gaps prevent a later cached block from counting.
        pset, dset = inv.seen["prefill"], inv.seen["decode"]
        augmented_remote = 0
        augmented_only = []
        for i, k in enumerate(keys[:repeated]):
            if k not in pset and k not in dset and k not in earlier_candidates:
                break
            if k not in pset:
                augmented_remote += 1
                if i >= hit and i < hit + fits and k not in dset:
                    augmented_only.append(i)
        if augmented_remote * B >= cfg.get("min_readback_tokens", 0):
            totals["earlier_stageable_missing_root_contiguous_within_wave_tokens"] += (
                B * len(augmented_only)
            )
            totals["earlier_stageable_missing_root_contiguous_within_wave_FLOPs"] += (
                sum(
                    prompt_flops((i + 1) * B) - prompt_flops(i * B)
                    for i in augmented_only
                )
            )
        totals["new_remote_payload_upper_with_unmapped_one_wave"] += min(
            fits * B, c["neither"] + c["unmapped"]
        )
        totals["previously_stageable_now_absent_payload_tokens_one_wave"] += (
            min(fits, possible) * B
        )
        totals["requests_with_previously_stageable_now_absent_payload"] += bool(
            possible
        )
        # An ordinary request can carry only one eight-key move. Crediting all
        # reachable candidates, retaining them forever, is deliberately generous.
        earlier_candidates.update(candidates)
        totals["D_only_root_reachable_incremental_tokens_at_P_entry"] += actionable
        details.append(
            dict(
                key=row["request_key"],
                prior_prefix=B * repeated,
                already_cached=actual,
                incremental=B * extra,
                one_wave=B * fits,
                observed_D_readable=actionable,
                P_entry_managed_partition=dict(c),
            )
        )
    return {
        "totals": dict(totals),
        "P_entry_managed_partition": dict(classes),
        "primary_blocks": primary_limit,
        "inventory": inv.metadata,
        "key_map": inv.key_meta,
        "ever_eligible_P_only_distinct_keys": len(earlier_candidates),
        "optimistic_distinct_outbound_tokens_at_observed_carriers": B
        * min(
            len(earlier_candidates),
            8 * totals["P_only_root_reachable_candidate_arrivals"],
        ),
        "details": details,
    }


def move_origins(root):
    inv = Inventory(root)
    counts = Counter()
    ids = set()
    source_only = {}
    duplicate_hints = []
    for raw in (root / "frontend.log").open(errors="replace"):
        if "piggybacking kv.move" not in raw:
            continue
        line = ANSI.sub("", raw)
        inv.advance(timestamp(line))
        m = re.search(r"hashes=(\[[\d, ]+\])", line)
        hashes = json.loads(m[1])
        counts["hints"] += 1
        for k in hashes:
            p = k in inv.seen["prefill"]
            d = k in inv.seen["decode"]
            tag = ("both" if d else "P_only") if p else ("D_only" if d else "neither")
            counts[tag] += 1
            if tag == "P_only":
                source_only.setdefault(k, timestamp(line))
            elif tag == "both":
                ancestor = k
                while ancestor is not None:
                    if ancestor not in inv.seen["decode"] or ancestor not in inv.keys:
                        break
                    ancestor = inv.keys[ancestor][0]
                if ancestor is None:
                    duplicate_hints.append((timestamp(line), k))
            ids.add(k)
    counts["root_reachable_duplicate_key_occurrences"] = len(duplicate_hints)
    counts["root_reachable_duplicate_unique_keys"] = len(
        {k for _, k in duplicate_hints}
    )
    counts["distinct_hashes"] = len(ids)
    return dict(counts), source_only, duplicate_hints


def zero_payload_windows(root):
    """Require consecutive adjacent vLLM intervals with no outbound bytes."""
    year = datetime.fromtimestamp(
        json.loads((root / "before.json").read_text())["end_unix_s"], timezone.utc
    ).year
    ends, amounts = [], []
    for line in (root / "prefill.log").open(errors="replace"):
        if "KV Transfer metrics:" not in line or "OffloadingConnector={" not in line:
            continue
        when = re.search(r" INFO (\d\d-\d\d) (\d\d:\d\d:\d\d) \[metrics\.py:", line)
        if not when:
            continue
        stamp = datetime.fromisoformat(f"{year}-{when[1]}T{when[2]}+00:00").timestamp()
        literal = "{" + line.split("OffloadingConnector={", 1)[1].split("}", 1)[0] + "}"
        try:
            v = ast.literal_eval(literal)
        except (SyntaxError, ValueError):
            return []
        ends.append(stamp)
        amounts.append(v.get("vllm:kvcr_transfer_bytes:('source_write',)", 0))
    physical = json.loads((root / "telemetry.json").read_text())[
        "transfers_and_prompt_tokens"
    ]["spill_P_to_D0_source_bytes"]
    if sum(amounts) != physical:
        return []
    if physical == 0:
        return [(float("-inf"), float("inf"))]
    # Require the entire preceding and following export intervals also to
    # have zero bytes to tolerate second-resolution clocks and export lag.
    return [
        (ends[i - 1] + 1, ends[i] - 1)
        for i in range(2, len(ends) - 1)
        if max(ends[k] - ends[k - 1] for k in (i - 1, i, i + 1)) <= 15
        and not any(amounts[k] for k in (i - 1, i, i + 1))
    ]


def later_use_bounds(root, rows, source, baseline_by_key):
    _, moved, duplicate = move_origins(root)
    inv = Inventory(root)
    totals = Counter()
    matched_later = set()
    at_D = set()
    # Five seconds is the deployed move retry interval. Match the first P
    # removal per outstanding duplicate key while decode still holds the key.
    # Under mixed traffic this is a temporal association, not a per-key byte receipt.
    latest = {}
    observed_duplicates = set()
    duplicate_receipts = []
    clear_windows = zero_payload_windows(root) if duplicate else []
    pending = sorted(duplicate)
    next_hint = 0
    decode_state = set()
    for stamp, role, _, _, changes in inv.events:
        while next_hint < len(pending) and pending[next_hint][0] <= stamp:
            when, key = pending[next_hint]
            latest[key] = when
            next_hint += 1
        for kind, parent, keys in changes:
            if role == "decode":
                if kind == "BlockStored":
                    decode_state.update(keys)
                elif kind == "BlockRemoved":
                    decode_state.difference_update(keys)
                    for key in keys:
                        latest.pop(key, None)
                elif kind == "AllBlocksCleared":
                    decode_state.clear()
                    latest.clear()
            elif role == "prefill" and kind == "BlockRemoved":
                for key in keys:
                    when = latest.pop(key, None)
                    if when is not None and stamp - when <= 5 and key in decode_state:
                        observed_duplicates.add(key)
                        quiet = any(
                            lo <= when and stamp <= hi for lo, hi in clear_windows
                        )
                        if quiet:
                            totals[
                                "duplicate_removals_in_confirmed_zero_outbound_intervals"
                            ] += 1
                        duplicate_receipts.append(
                            dict(
                                key=str(key),
                                hint_unix_s=when,
                                source_removed_unix_s=stamp,
                                confirmed_zero_outbound_interval=quiet,
                            )
                        )
                        totals["duplicate_P_removals_with_D_retained_within_retry"] += 1
    totals["distinct_duplicate_keys_with_P_removed_D_retained_within_retry"] = len(
        observed_duplicates
    )
    destination_seen, source_removed = set(), set()
    for t, role, seq, occupancy, changes in inv.events:
        for kind, _, keys in changes:
            if (role, kind) not in (
                ("decode", "BlockStored"),
                ("prefill", "BlockRemoved"),
            ):
                continue
            target = destination_seen if role == "decode" else source_removed
            target.update(k for k in keys if k in moved and t >= moved[k])
    totals["hinted_keys_later_stored_at_D"] = len(destination_seen)
    totals["hinted_keys_later_removed_at_P"] = len(source_removed)
    totals["hinted_keys_later_with_both_observations"] = len(
        destination_seen & source_removed
    )
    for row in rows:
        t = row["prefill_received"]
        inv.advance(t)
        keys = inv.resolve(row, prompt_blocks(source[row["request_key"]]))
        p, d = inv.seen["prefill"], inv.seen["decode"]
        original = baseline_by_key[row["request_key"]]["cached_tokens"]
        reachable = True
        for i, k in enumerate(keys):
            reachable &= k in p or k in d
            if k not in moved or moved[k] >= t:
                continue
            totals["later_matching_key_occurrences"] += 1
            matched_later.add(k)
            if k not in d or k in p:
                continue
            at_D.add(k)
            totals["later_D_only_occurrences"] += 1
            if not reachable:
                continue
            totals["later_root_reachable_D_only_occurrences"] += 1
            if (i + 1) * B <= row["cached_tokens"] and i * B >= original:
                totals[
                    "later_reachable_D_only_blocks_inside_incremental_client_cache_hit"
                ] += 1
    totals["prior_P_only_move_distinct_keys"] = len(moved)
    totals["later_matching_distinct_keys"] = len(matched_later)
    totals["later_D_only_distinct_keys"] = len(at_D)
    return {**totals, "duplicate_retirement_receipts": duplicate_receipts}


def primary_allocation_warnings(root, rows):
    wanted = {r["request_id"].split("-", 1)[1] for r in rows}
    result = {}
    for role in ("prefill", "decode"):
        keys = set()
        for raw in (root / f"{role}.log").open(errors="replace"):
            if "cannot store chunks" not in raw:
                continue
            match = re.search(r"Request ([0-9a-f-]{36})", raw)
            if match and match[1] in wanted:
                keys.add(match[1])
        result[role] = len(keys)
    return result


def transfer_service(root, t):
    # Startup serves one short readiness request. Any incomplete or extra native
    # sampling window must fail the independent aggregate byte/block cross-check.
    reports = {}
    for role in ("prefill", "decode"):
        totals = Counter()
        overlap_counts = Counter()
        invalid = 0
        for line in (root / f"{role}.log").open(errors="replace"):
            if (
                "KV Transfer metrics:" not in line
                or "OffloadingConnector={" not in line
            ):
                continue
            literal = (
                "{" + line.split("OffloadingConnector={", 1)[1].split("}", 1)[0] + "}"
            )
            try:
                values = ast.literal_eval(literal)
            except (ValueError, SyntaxError):
                invalid += 1
                continue
            totals.update({k: v for k, v in values.items() if "kvcr_" in k})
            remote = values.get("vllm:kvcr_transfer_blocks:('remote_deliver',)", 0)
            if remote:
                overlap_counts["remote_delivery_windows"] += 1
                if not values.get("vllm:kv_offload_load_size_sum", 0):
                    overlap_counts["remote_windows_without_any_GPU_load"] += 1
                    overlap_counts["remote_blocks_in_windows_without_GPU_load"] += (
                        remote
                    )
                if values.get(
                    "vllm:kv_offload_tiering_promotion_allocation_failures", 0
                ):
                    overlap_counts[
                        "remote_windows_with_promotion_allocation_failures"
                    ] += 1
                    overlap_counts[
                        "remote_blocks_in_windows_with_promotion_allocation_failures"
                    ] += remote
        hints = t["transfers_and_prompt_tokens"]
        source = int(
            hints[
                "spill_P_to_D0_source_bytes"
                if role == "prefill"
                else "restore_D0_to_P_source_bytes"
            ]
        )
        sink = int(
            hints["restore_P_remote_deliver_blocks"]
            if role == "prefill"
            else hints["spill_D0_remote_fetch_blocks"]
        )
        target = "remote_deliver" if role == "prefill" else "remote_fetch"
        saw_source = totals["vllm:kvcr_transfer_bytes:('source_write',)"]
        saw_sink = totals[f"vllm:kvcr_transfer_blocks:('{target}',)"]
        secs = totals["vllm:kvcr_duration_seconds:('transfer', 'success')_sum"]
        sink_s = totals[f"vllm:kvcr_duration_seconds:('{target}', 'success')_sum"]
        p_s = totals[f"vllm:kvcr_duration_seconds:('{target}', 'partial')_sum"]
        exact = not invalid and saw_source == source and saw_sink == sink
        reports[role] = {
            "raw_intervals_match_independent_counters": exact,
            "remote_delivery_window_overlap": dict(overlap_counts) if exact else None,
            "source_transfer_sum_s": secs if exact else None,
            "receiver_successful_sum_s": sink_s if exact else None,
            "receiver_partial_sum_s": p_s if exact else None,
            "source_transfer_GBps": source / secs / 1e9
            if exact and source and secs
            else None,
            "receiver_GBps": sink * B * KV_BYTES / (sink_s + p_s) / 1e9
            if exact and sink and sink_s + p_s
            else None,
        }
    return reports


def arm_labels(control, policy):
    names = {
        "off": "original no hints",
        "readback": "readback-only",
        "on": "reuse-aware spill + readback",
        "pressure": "pressure spill + readback",
    }
    labels = {}
    for role, directory in (("baseline", control), ("spill", policy)):
        receipt = directory.parent / (directory.name + "-launch.json")
        if receipt.exists():
            mode = json.loads(receipt.read_text())["mode"]
            if mode not in names:
                raise ValueError(f"unsupported launch mode {mode}")
            labels[role] = names[mode]
        else:
            # Original pilot and first holdout predate launch receipts and
            # used the initial pressure-only classifier implementation.
            config = json.loads((directory / "policy.json").read_text())[
                "request_classifier"
            ]["parameters"]
            labels[role] = (
                "readback-only"
                if config.get("enable_moves") is False
                else (
                    "original no hints"
                    if role == "baseline"
                    else "pressure spill + readback"
                )
            )
    return labels


def run(manifest, baseline, spill):
    raw = manifest.read_bytes()
    src = {r["request_id"]: r for r in json.loads(raw)["requests"]}
    sha = hashlib.sha256(raw).hexdigest()
    arms = [read_arm(x, src, sha) for x in (baseline, spill)]
    by = [{r["request_key"]: r for r in rr} for rr in arms]
    differs = []
    different_positions = 0
    for k in src:
        a, b = (z[k] for z in by)
        if (
            a["prompt_sha256"],
            a["seed"],
            a["model"],
            a["concurrency"],
            a["time_scale"],
        ) != (
            b["prompt_sha256"],
            b["seed"],
            b["model"],
            b["concurrency"],
            b["time_scale"],
        ):
            raise ValueError("replay arms differ")
        if a["output_token_ids"] != b["output_token_ids"]:
            differs.append(k)
            different_positions += sum(
                x != y for x, y in zip(a["output_token_ids"], b["output_token_ids"])
            )
    measured = {}
    for name, rr, root in zip(("baseline", "spill"), arms, (baseline, spill)):
        t = json.loads((root / "telemetry.json").read_text())
        if (
            t["requests_outside_counter_window"]
            or t["worker_join_issues"]
            or t["matched_worker_calls"] != len(src)
        ):
            raise ValueError("incomplete telemetry join")
        wall = max(r["end_s"] for r in rr) - min(r["sent_s"] for r in rr)
        work = sum(
            prompt_flops(r["prompt_tokens"]) - prompt_flops(r["cached_tokens"])
            for r in rr
        )
        ach = work / wall / 1e12
        counts = t["interval_counters"]
        received = (
            counts["prefill"].get("kvcr_transfer_blocks_total.remote_deliver", 0)
            * B
            * KV_BYTES
        )
        native_service = transfer_service(root, t)
        secs = counts["prefill"].get("kvcr_duration_seconds_sum.remote_deliver.success")
        if secs is None:
            secs = native_service["prefill"]["receiver_successful_sum_s"]
        d_source = counts["decode"].get("kvcr_transfer_bytes_total.source_write", 0)
        measured[name] = {
            "prompt_dense_FLOPs": work,
            "first_send_to_last_receipt_s": wall,
            "effective_prefill_TFLOP_per_s_over_wall": ach,
            "pct_dense_BF16_TP2_nominal": 100 * ach / 624,
            "estimated_logical_prompt_compute_tokens": sum(
                r["prompt_tokens"] - r["cached_tokens"] for r in rr
            ),
            "P_remote_deliver_bytes": int(received),
            "D_source_write_bytes": int(d_source),
            "P_remote_deliver_success_sum_s": secs,
            "P_remote_deliver_GBps_at_summed_operation_time": received / secs / 1e9
            if secs and received
            else None,
            "prompt_and_transfers": t["transfers_and_prompt_tokens"],
            "native_transfer_service": native_service,
            "hints": t["matched_frontend_hint_logs"],
            "move_origins_at_hint_wallclock": move_origins(root)[0],
            "P_rpc_ms": quantiles([r["prefill_ms"] for r in rr]),
            "client": t["client"],
            "requests_with_primary_store_allocation_warning": primary_allocation_warnings(
                root, rr
            ),
        }
    return {
        "arm_labels": arm_labels(baseline, spill),
        "manifest_sha256": sha,
        "matched_requests": len(src),
        "different_output_ID_sequences": differs,
        "different_output_ID_positions": different_positions,
        "different_sequence_requests_with_nonzero_policy_P_cache": sum(
            by[1][k]["cached_tokens"] > 0 for k in differs
        ),
        "any_policy_P_cache_requests": sum(r["cached_tokens"] > 0 for r in arms[1]),
        "measured": measured,
        "policy_temporal_association": later_use_bounds(spill, arms[1], src, by[0]),
        "baseline_frozen_at_P_RPC_entry": characterize(baseline, arms[0], src),
        "spill_frozen_at_P_RPC_entry": characterize(spill, arms[1], src),
    }


def censored(manifest, baseline, policy):
    raw = manifest.read_bytes()
    source = {r["request_id"]: r for r in json.loads(raw)["requests"]}
    sha = hashlib.sha256(raw).hexdigest()
    controls = read_arm(baseline, source, sha, allow_errors=True)
    tests = read_arm(policy, source, sha, allow_errors=True)
    base_by = {r["request_key"]: r for r in controls}
    pairs = [
        (base_by[r["request_key"]], r) for r in tests if r["request_key"] in base_by
    ]
    assert all(a["prompt_sha256"] == b["prompt_sha256"] for a, b in pairs)

    def matched(rr):
        return {
            "requests": len(rr),
            "input_tokens": sum(r["prompt_tokens"] for r in rr),
            "output_tokens": sum(r["completion_tokens"] for r in rr),
            "cached_tokens": sum(r["cached_tokens"] for r in rr),
            "dense_prompt_FLOPs": sum(
                prompt_flops(r["prompt_tokens"]) - prompt_flops(r["cached_tokens"])
                for r in rr
            ),
            "TTFT_ms": quantiles([r["ttft_ms"] for r in rr]),
        }

    raw_policy = list(jsonl(policy / "requests.jsonl"))

    def whole(root):
        t = json.loads((root / "telemetry.json").read_text())
        if t["worker_join_issues"] or t["requests_outside_counter_window"]:
            raise ValueError("invalid telemetry join")
        return {
            "all_received_requests": t["requests"],
            "successful_requests": t["successes"],
            "transfers_and_prompt": t["transfers_and_prompt_tokens"],
            "native_transfer_service": transfer_service(root, t),
            "hints": move_origins(root)[0],
        }

    tail = [
        s
        for s in jsonl(policy / "load.jsonl")
        if s["unix_s"] > raw_policy[0]["start_unix_s"] + max(r["end_s"] for r in tests)
    ]
    deferred = [
        s
        for s in tail
        if (d := s["worker_gauges"]["decode"]).get("num_requests_waiting", 0) > 0
        and d.get("num_requests_running") == 0
    ]
    return {
        "status": "incomplete pair; no matched-workload wall-time or throughput comparison",
        "arm_labels": arm_labels(baseline, policy),
        "manifest_sha256": sha,
        "planned": len(source),
        "matched_successful": len(pairs),
        "successful_only": {
            role: matched([p[i] for p in pairs])
            for i, role in enumerate(("control", "policy"))
        },
        "unsuccessful_control_requests": [
            {k: r[k] for k in ("request_key", "status", "error", "sent_s", "end_s")}
            for r in jsonl(baseline / "requests.jsonl")
            if r["status"] != "ok"
        ],
        "unsuccessful_policy_requests": [
            {k: r[k] for k in ("request_key", "status", "error", "sent_s", "end_s")}
            for r in raw_policy
            if r["status"] != "ok"
        ],
        "policy_last_success_s": max(r["end_s"] for r in tests),
        "policy_observation_ended_s": max(r["end_s"] for r in raw_policy),
        "post_last_success_D_zero_running_nonzero_waiting_sample_span_s": deferred[-1][
            "unix_s"
        ]
        - deferred[0]["unix_s"]
        if deferred
        else 0,
        "different_output_ID_sequences": sum(
            a["output_token_ids"] != b["output_token_ids"] for a, b in pairs
        ),
        "whole_interval_counters": {
            "control": whole(baseline),
            "policy": whole(policy),
        },
        "control_complete_ceilings": characterize(baseline, controls, source)
        if len(controls) == len(source)
        else None,
        "matched_successful_policy_move_associations": later_use_bounds(
            policy, [b for _, b in pairs], source, base_by
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("baseline", type=Path)
    p.add_argument("spill", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--censored",
        action="store_true",
        help="Report a failed policy arm separately from successful fixed-work comparisons.",
    )
    a = p.parse_args()
    a.output.write_text(
        json.dumps(
            (censored if a.censored else run)(a.manifest, a.baseline, a.spill), indent=2
        )
        + "\n"
    )
