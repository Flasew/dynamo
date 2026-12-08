<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Real AgentX trace cohort

The source is the June 21, 2026 SemiAnalysis Claude Code Weka release at Hugging Face revision `23f152f6f0f9399a85901b89a6458def0ef16729`. The complete `traces.jsonl` has SHA-256 `29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276`. Its 393 sessions contain 56,798 main requests and 42,029 requests inside 1,697 subagent groups. The source excludes images and specified classifier calls. It filters very long requests with known anomalous hash-derived counts. Source prompt and completion text are unavailable. The recorded input lengths are multiples of 64 derived from the proxy's cache blocks and may differ from billed tokenizer lengths. [Pinned dataset card](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/blob/23f152f6f0f9399a85901b89a6458def0ef16729/README.md)

## Selection and clocks

`select_trace.py` takes the full source JSONL. It verifies SHA-256 before writing a manifest. It checks the maximum input plus output length across every call in each whole session, including subagents. The 131,072-token limit admits 82 of 393 sessions. The selector orders those 82 by the SHA-256 of the UTF-8 string consisting of decimal seed 42, a colon, and the session ID. Ranks 1–8, 1–16 and 1–32 form nested cohorts. Ranks 33–64 form a disjoint reserve. The first eight calls of each session within its first 180 source seconds are eligible. No requests are truncated. Ranking and selection use no serving, cache-hit or length statistics beyond the full-session feasibility cut.

Source times are relative to each root session. The native-clock mode aligns their time origins and uses each captured request start. The source omits cross-session start offsets. Saturated mode removes interarrival delays and joins each root session's recorded completion frontier inferred from request start and API duration. For each call, the selector requires all strict earlier calls whose API time had elapsed, including child streams. It keeps only the transitively necessary edges. Overlapping intervals and equal starts have no edge. Unreported duration is treated as zero. The proxy provides timing evidence, while the exact causal graph of a model or tool is unavailable.

| Sessions | Requests | Child requests (groups) | Prompt tokens | Generated tokens | Potentially repeated input tokens |
|---:|---:|---:|---:|---:|---:|
| 8 | 52 | 6 (1) | 2,377,664 | 17,991 | 77.9% |
| 16 | 106 | 6 (1) | 4,692,096 | 47,698 | 79.2% |
| 32 | 207 | 26 (5) | 8,901,440 | 98,985 | 75.8% |
| Reserve 32 | 217 | 12 | 8,874,944 | 124,457 | 77.8% |

The last column sums each call's longest matching prefix among chronologically preceding captured calls in the same root session and divides by total input tokens. It is an upper bound under unbounded retention in the source ordering. Every selected session contributes three to eight calls in the primary 32-session cohort. Its median input is 46,080 tokens, p90 is 74,368, and maximum is 97,920. Median output is 313 tokens, p90 is 1,112, and maximum is 4,012. There are 180 inferred edges, 11 crossing between main and child or sibling streams. The benchmark uses deterministic token-ID surrogates for the captured 64-token block IDs, namespaced by root trace. It fixes the exact recorded output *length* and permits model-generated output content to differ from the source.

## Reproduction

```bash
hf download semianalysisai/cc-traces-weka-062126 traces.jsonl \
  --repo-type dataset --revision 23f152f6f0f9399a85901b89a6458def0ef16729 \
  --local-dir ./source
python3 select_trace.py ./source/traces.jsonl --output-dir ./manifests
```

`cohort-summary.json` contains every manifest digest. On the test host the source is already present at `/raid/wafrank/e2epoc/.agentx-work/hf/hub/datasets--semianalysisai--cc-traces-weka-062126/snapshots/23f152f6f0f9399a85901b89a6458def0ef16729/traces.jsonl`. The dataset card declares Apache-2.0.
