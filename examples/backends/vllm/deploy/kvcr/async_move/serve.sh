#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(dirname "$(readlink -f "$0")")
source "$here/../../../../../common/launch_utils.sh"
source "$here/../../../../../common/gpu_utils.sh"
export MODEL=${MODEL:-Qwen/Qwen3-4B-Instruct-2507}
if [[ "$MODEL" == Qwen/Qwen3-4B-Instruct-2507 ]]; then
    export MODEL_REVISION=${MODEL_REVISION-cdbee75f17c01a7cc42f958dc650907174af0554}
else
    export MODEL_REVISION=${MODEL_REVISION:-}
fi
export MAX_MODEL_LEN=${MAX_MODEL_LEN:-131072} DTYPE=${DTYPE:-bfloat16} BLOCK_SIZE=${BLOCK_SIZE:-16}
export MANAGED_SLOTS=${MANAGED_SLOTS:-256} CPU_OFFLOAD_BYTES=${CPU_OFFLOAD_BYTES:-1073741824}
export ADVERTISE_HOST=${ADVERTISE_HOST:-$(hostname -I | awk '{print $1}')}
export EVENT_PORT_BASE=${EVENT_PORT_BASE:-23080} CONTROL_PORT_BASE=${CONTROL_PORT_BASE:-23280}
export DYN_HTTP_PORT=${DYN_HTTP_PORT:-8000} DYN_HTTP_HOST=${DYN_HTTP_HOST:-0.0.0.0}
system_base=${SYSTEM_PORT_BASE:-9010}
export DYN_DISCOVERY_BACKEND=file DYN_REQUEST_PLANE=tcp DYN_EVENT_PLANE=zmq
export DYN_ROUTER_MODE=kv DYN_ROUTER_WORKER_SELECTION_POLICY=kvcr
export PYTHONHASHSEED=0 VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=1
export RUN_DIR=${RUN_DIR:-/tmp/async-move}
mkdir "$RUN_DIR" # Require a fresh discovery namespace, metrics and empty process-local pools.
export DYN_RUNTIME_NUM_WORKER_THREADS=${DYN_RUNTIME_NUM_WORKER_THREADS:-4}
export DYN_COMPUTE_THREADS=${DYN_COMPUTE_THREADS:-4}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export DYN_FILE_KV="$RUN_DIR/discovery"
IFS=, read -ra gpus <<< "${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0,1}}"
python3 "$here/configure.py" "$RUN_DIR" "${#gpus[@]}"
opts=()
case "${MOVE_POLICY:-off}" in
  on) opts+=(--apply) ;;
  off) ;;
  *) echo 'MOVE_POLICY must be off or on' >&2; exit 2 ;;
esac
print_launch_banner "Aggregated TP1 with managed KVCR DRAM" "$MODEL" "$DYN_HTTP_PORT"
python3 -m dynamo.kv_state_agent.duplicate_move --workers "$RUN_DIR/workers.json" \
    --metrics-file "$RUN_DIR/observer.json" --pressure "${PRESSURE:-0.85}" "${opts[@]}" >"$RUN_DIR/controller.log" 2>&1 &
# Observer failure leaves inference running. Group shutdown still signals it.
disown "$!"
DYN_SYSTEM_PORT=$((system_base+1)) python3 -m dynamo.kv_state_agent \
    --max-slots "${#gpus[@]}" >"$RUN_DIR/state.log" 2>&1 &
python3 -m dynamo.frontend >"$RUN_DIR/frontend.log" 2>&1 &
engine_args=()
if [[ -n "$MODEL_REVISION" ]]; then engine_args+=(--revision "$MODEL_REVISION"); fi
if [[ "${EAGER:-0}" == 1 ]]; then engine_args+=(--enforce-eager); fi
read -ra mem_args <<< "$(build_vllm_gpu_mem_args)"
for i in "${!gpus[@]}"; do
    mkdir "$RUN_DIR/prom-$i"
    PROMETHEUS_MULTIPROC_DIR="$RUN_DIR/prom-$i" DYN_SYSTEM_PORT=$((system_base+2+i)) \
    CUDA_VISIBLE_DEVICES="${gpus[i]}" python3 -m dynamo.vllm \
        --model "$MODEL" --served-model-name "${SERVED_MODEL:-$MODEL}" \
        --tensor-parallel-size 1 --enable-prefix-caching --block-size "$BLOCK_SIZE" \
        --dtype "$DTYPE" --max-model-len "$MAX_MODEL_LEN" "${mem_args[@]}" "${engine_args[@]}" \
        --kv-transfer-config "$(cat "$RUN_DIR/tier-$i.json")" \
        --kv-events-config "$(cat "$RUN_DIR/events-$i.json")" >"$RUN_DIR/worker-$i.log" 2>&1 &
done
wait_any_exit
