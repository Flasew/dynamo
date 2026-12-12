<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Where these files come from

The AgentX replay client and collectors, taken from branch `kvcr-decode-poc` (commit `e5c5bef`),
`examples/backends/vllm/deploy/kvcr/decode-spill/agentx/`:

| File | Role |
| --- | --- |
| `replay.py` | Replays a manifest against the frontend and writes one row per request. |
| `telemetry.py` | Snapshots worker metrics before and after, and joins them with the requests. |
| `load.py` | Samples GPU utilisation and engine queues once a second. |
| `observe.py`, `trace_keys.py` | Follow both workers' KV events for the run's records. |
| `select_trace.py` | How the `holdout32` cohort was cut from the AgentX trace. |

Two changes, both in `replay.py`:

- It accepts a request that has no prefill worker, which is what a request prefilled on its
  decode worker looks like, and records it as `local_prefill`.
- With `--harness-hints` it also sends what an agent harness knows about a session, in
  request headers, and with the `--hint-...`, `--next-turn-...` and `--reuse-limit-...`
  options it does so as a harness that is silent, coarse or wrong
  ([POLICIES.md](../../POLICIES.md), section 3). Without the flag its requests are unchanged.
