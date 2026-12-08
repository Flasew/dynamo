#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Optional traffic-serving decode. The original decode stays paired with prefill for spill.
set -euo pipefail
here=$(dirname "$(readlink -f "$0")")
source "$here/../../../../../common/gpu_utils.sh"

: "${RUN_DIR:?Use the same RUN_DIR as serve.sh}" "${EXTRA_DECODE_GPU_IDS:?Set a disjoint GPU group}"
TP_SIZE=${TP_SIZE:-1}
IFS=, read -ra devices <<< "$EXTRA_DECODE_GPU_IDS"
if [[ ! $TP_SIZE =~ ^[1-9][0-9]*$ || $EXTRA_DECODE_GPU_IDS == *, ]] || (( ${#devices[@]} != TP_SIZE )); then
    echo "EXTRA_DECODE_GPU_IDS must list TP_SIZE devices" >&2
    exit 2
fi
main_devices=${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((2*TP_SIZE-1)))}}
IFS=, read -ra main_group <<< "$main_devices"
declare -A used=()
for gpu in "${main_group[@]}"; do
    if [[ -n $gpu ]]; then used[$gpu]=1; fi
done
for gpu in "${devices[@]}"; do
    if [[ -z $gpu || -n ${used[$gpu]+x} ]]; then
        echo "EXTRA_DECODE_GPU_IDS must contain distinct nonempty devices outside the main GPU group" >&2
        exit 2
    fi
    used[$gpu]=1
done
# Let the original launcher initialize the paired D before adding a second D.
deadline=$((SECONDS + ${STARTUP_TIMEOUT:-300}))
until [[ -f $RUN_DIR/decode-ready ]]; do
    if (( SECONDS >= deadline )); then echo "timed out waiting for $RUN_DIR/decode-ready" >&2; exit 1; fi
    sleep 1
done
read -r base block_size < <(python3 - "$RUN_DIR" <<'PY'
import json
import os
import sys
from pathlib import Path

root = Path(sys.argv[1])
config = json.loads((root / "policy.json").read_text())["request_classifier"]["parameters"]
base = int(config["prefill"]["control"].rsplit(":", 1)[1])
transfer = json.loads((root / "decode-transfer.json").read_text())
offload = next(c for c in transfer["kv_connector_extra_config"]["connectors"] if c["kv_connector"] == "OffloadingConnector")
tier = offload["kv_connector_extra_config"]["secondary_tiers"][0]
slots = int(os.environ.get("EXTRA_DECODE_SLOTS", config["prefill"]["capacity_blocks"]))
if slots <= 0:
    raise ValueError("EXTRA_DECODE_SLOTS must be positive")
tier.update(control_ports=[base + 7], secondary_g2_slots=slots)
(root / "serving-decode-transfer.json").write_text(json.dumps(transfer))
events = json.loads((root / "decode-events.json").read_text())
events.update(endpoint=f"tcp://*:{base+8}", topic="kvcr-serving-decode")
(root / "serving-decode-events.json").write_text(json.dumps(events))
print(base, config["block_size"])
PY
)
mkdir "$RUN_DIR/prom-serving-decode"
export PYTHONHASHSEED=0 VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=1
export DYN_REQUEST_PLANE=tcp DYN_EVENT_PLANE=zmq DYN_DISCOVERY_BACKEND=file DYN_FILE_KV="$RUN_DIR/discovery"
export DYN_SYSTEM_PORT=$((${DYN_SYSTEM_PORT:-9010}+3)) VLLM_NIXL_SIDE_CHANNEL_PORT=$((base+9))
export DYN_VLLM_KVCR_DECODE_HANDOFF_ONLY=${DYN_VLLM_KVCR_DECODE_HANDOFF_ONLY:-1}
export PROMETHEUS_MULTIPROC_DIR="$RUN_DIR/prom-serving-decode" CUDA_VISIBLE_DEVICES="$EXTRA_DECODE_GPU_IDS"
read -ra mem_args <<< "$(build_vllm_gpu_mem_args)"
exec python3 -m dynamo.vllm --disaggregation-mode decode --model "${MODEL:-Qwen/Qwen3-0.6B}" \
    --tensor-parallel-size "$TP_SIZE" --dtype bfloat16 --block-size "$block_size" \
    --enable-prefix-caching --disable-hybrid-kv-cache-manager --max-model-len "${MAX_MODEL_LEN:-8192}" \
    --enforce-eager "${mem_args[@]}" --kv-transfer-config "$(cat "$RUN_DIR/serving-decode-transfer.json")" \
    --kv-events-config "$(cat "$RUN_DIR/serving-decode-events.json")" > "$RUN_DIR/serving-decode.log" 2>&1
