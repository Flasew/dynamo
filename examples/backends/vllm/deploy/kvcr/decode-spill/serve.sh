#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# One TP1 prefill and one TP1 decode worker, each with its own managed G2 pool.
set -eu
here=$(dirname "$(readlink -f "$0")")
source "$here/../../../../../common/gpu_utils.sh"
source "$here/../../../../../common/launch_utils.sh"

MODEL=${MODEL:-Qwen/Qwen3-0.6B}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-8192}
export BLOCK_SIZE=${BLOCK_SIZE:-16} PORT_BASE=${PORT_BASE:-23280}
export PREFILL_SLOTS=${PREFILL_SLOTS:-64} DECODE_SLOTS=${DECODE_SLOTS:-512}
export CPU_OFFLOAD_BYTES=${CPU_OFFLOAD_BYTES:-268435456}
export PYTHONHASHSEED=0 VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=1
export DYN_REQUEST_PLANE=tcp DYN_EVENT_PLANE=zmq DYN_DISCOVERY_BACKEND=file
if [[ -n "${RUN_DIR:-}" ]]; then
    mkdir "$RUN_DIR"
else
    RUN_DIR=$(mktemp -d)
fi
export DYN_FILE_KV="$RUN_DIR/discovery"
export DYN_HTTP_PORT=${DYN_HTTP_PORT:-8000}
system_port=${DYN_SYSTEM_PORT:-9010}

IFS=, read -ra gpus <<< "${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0,1}}"
if [[ ${#gpus[@]} != 2 || ${gpus[0]} == "${gpus[1]}" ]]; then
    echo 'GPU_IDS must specify two distinct GPUs (prefill,decode)' >&2
    exit 2
fi
python3 "$here/configure.py" "$RUN_DIR"
policy_args=()
case "${MOVE_POLICY:-on}" in
    on) policy_args+=(--router-policy-config "$RUN_DIR/policy.json") ;;
    off) ;;
    *) echo 'MOVE_POLICY must be on or off' >&2; exit 2 ;;
esac
GPU_MEM_ARGS=$(build_vllm_gpu_mem_args)
read -ra mem_args <<< "$GPU_MEM_ARGS"
print_launch_banner "KVCR prefill and decode (TP1)" "$MODEL" "$DYN_HTTP_PORT" "Logs and configuration: $RUN_DIR"
trap dynamo_exit_trap EXIT
DYN_SYSTEM_PORT=$system_port python3 -m dynamo.frontend --router-mode kv "${policy_args[@]}" >"$RUN_DIR/frontend.log" 2>&1 &
roles=(prefill decode)
for i in 0 1; do
    role=${roles[i]}
    mkdir "$RUN_DIR/prom-$role"
    PROMETHEUS_MULTIPROC_DIR="$RUN_DIR/prom-$role" DYN_SYSTEM_PORT=$((system_port+1+i)) \
        VLLM_NIXL_SIDE_CHANNEL_PORT=$((PORT_BASE+4+i)) CUDA_VISIBLE_DEVICES="${gpus[i]}" \
        python3 -m dynamo.vllm --disaggregation-mode "$role" \
        --model "$MODEL" --tensor-parallel-size 1 --dtype bfloat16 \
        --block-size "$BLOCK_SIZE" --enable-prefix-caching --disable-hybrid-kv-cache-manager \
        --max-model-len "$MAX_MODEL_LEN" --enforce-eager "${mem_args[@]}" \
        --kv-transfer-config "$(cat "$RUN_DIR/$role-transfer.json")" \
        --kv-events-config "$(cat "$RUN_DIR/$role-events.json")" >"$RUN_DIR/$role.log" 2>&1 &
done
wait_any_exit
