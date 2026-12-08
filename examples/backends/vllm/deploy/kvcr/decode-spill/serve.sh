#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# One prefill and one decode worker with matching TP groups and independent G2 pools.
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

TP_SIZE=${TP_SIZE:-1}
if [[ ! $TP_SIZE =~ ^[1-9][0-9]*$ ]]; then
    echo 'TP_SIZE must be a positive integer' >&2
    exit 2
fi
devices=${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((2*TP_SIZE-1)))}}
IFS=, read -ra gpus <<< "$devices"
if (( ${#gpus[@]} != 2*TP_SIZE )) || [[ $devices == *, ]]; then
    echo "GPU_IDS must list $((2*TP_SIZE)) GPUs (prefill group, then decode group)" >&2
    exit 2
fi
declare -A used=()
for gpu in "${gpus[@]}"; do
    if [[ -z $gpu || -n ${used[$gpu]+x} ]]; then
        echo 'GPU_IDS must contain distinct nonempty device IDs' >&2
        exit 2
    fi
    used[$gpu]=1
done
python3 "$here/configure.py" "$RUN_DIR"
policy_args=()
case "${MOVE_POLICY:-on}" in
    on|pressure|readback) policy_args+=(--router-policy-config "$RUN_DIR/policy.json") ;;
    off) ;;
    *) echo 'MOVE_POLICY must be on, pressure, readback or off' >&2; exit 2 ;;
esac
GPU_MEM_ARGS=$(build_vllm_gpu_mem_args)
read -ra mem_args <<< "$GPU_MEM_ARGS"
print_launch_banner "KVCR prefill and decode (TP$TP_SIZE)" "$MODEL" "$DYN_HTTP_PORT" "Logs and configuration: $RUN_DIR"
trap dynamo_exit_trap EXIT
DYN_SYSTEM_PORT=$system_port python3 -m dynamo.frontend --router-mode kv "${policy_args[@]}" >"$RUN_DIR/frontend.log" 2>&1 &
execution_args=()
if [[ ${ENFORCE_EAGER:-1} == 1 ]]; then
    execution_args+=(--enforce-eager)
fi
roles=(prefill decode)
handoff_only=(0 "${DYN_VLLM_KVCR_DECODE_HANDOFF_ONLY:-1}")
for i in 0 1; do
    role=${roles[i]}
    role_devices=$(IFS=,; echo "${gpus[*]:i*TP_SIZE:TP_SIZE}")
    mkdir "$RUN_DIR/prom-$role"
    # Let a guaranteed NIXL handoff bypass speculative decode-secondary lookups.
    DYN_VLLM_KVCR_DECODE_HANDOFF_ONLY="${handoff_only[i]}" \
    PROMETHEUS_MULTIPROC_DIR="$RUN_DIR/prom-$role" DYN_SYSTEM_PORT=$((system_port+1+i)) \
        VLLM_NIXL_SIDE_CHANNEL_PORT=$((PORT_BASE+4+i)) CUDA_VISIBLE_DEVICES="$role_devices" \
        python3 -m dynamo.vllm --disaggregation-mode "$role" \
        --model "$MODEL" --tensor-parallel-size "$TP_SIZE" --dtype bfloat16 \
        --block-size "$BLOCK_SIZE" --enable-prefix-caching --disable-hybrid-kv-cache-manager \
        --max-model-len "$MAX_MODEL_LEN" "${execution_args[@]}" "${mem_args[@]}" \
        --kv-transfer-config "$(cat "$RUN_DIR/$role-transfer.json")" \
        --kv-events-config "$(cat "$RUN_DIR/$role-events.json")" >"$RUN_DIR/$role.log" 2>&1 &
done
# A completely idle decode worker publishes no event until it processes a block.
# A one-shot local probe lets the observer establish sequence zero before spilling.
DYN_SYSTEM_PORT=0 timeout "${STARTUP_TIMEOUT:-600}" python3 "$here/worker_probe.py" >"$RUN_DIR/decode-primer.log" 2>&1
touch "$RUN_DIR/decode-ready"
wait_any_exit
