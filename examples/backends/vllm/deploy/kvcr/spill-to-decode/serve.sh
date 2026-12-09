#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# One prefill and one decode worker of the same tensor-parallel width, each with a KVCR-owned
# host pool, and a frontend whose admission plugin spills prefill's pool into decode's.
#
#   SPILL_POLICY=spill     move under pressure and read back (default)
#   SPILL_POLICY=readback  read back what decode holds; never move
#   SPILL_POLICY=off       no plugin: plain disaggregated serving
set -eu
here=$(dirname "$(readlink -f "$0")")
source "$here/../../../../../common/gpu_utils.sh"
source "$here/../../../../../common/launch_utils.sh"

MODEL=${MODEL:-Qwen/Qwen3-0.6B}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-8192}
TP_SIZE=${TP_SIZE:-1}
export SPILL_POLICY=${SPILL_POLICY:-spill}
export BLOCK_SIZE=${BLOCK_SIZE:-64} PORT_BASE=${PORT_BASE:-23280} KVCR_HOST=${KVCR_HOST:-127.0.0.1}
# KVCR-owned pool slots. One slot holds one block for every TP rank.
export PREFILL_SLOTS=${PREFILL_SLOTS:-256} DECODE_SLOTS=${DECODE_SLOTS:-2048}
# vLLM's own host tier. A prefix read back from decode is staged here before it reaches the
# GPU, so it must hold the longest prompt of every request prefilling at once.
export PREFILL_HOST_BYTES=${PREFILL_HOST_BYTES:-1073741824}
export DECODE_HOST_BYTES=${DECODE_HOST_BYTES:-1073741824}
# One KVCR deadline covers a whole prefix or move action, so size it for multi-GiB transfers.
# KVCR requires the abandon timeout to be at least twice the operation timeout.
export KVCR_OPERATION_TIMEOUT_MS=${KVCR_OPERATION_TIMEOUT_MS:-30000}
export KVCR_ABANDON_TIMEOUT_MS=${KVCR_ABANDON_TIMEOUT_MS:-$((3*KVCR_OPERATION_TIMEOUT_MS))}
# KVCR telemetry needs a vLLM adapter that registers every KVCR metric; stock 0.34.0 does not.
export KVCR_TELEMETRY=${KVCR_TELEMETRY:-0}
# The same block hashes on both workers.
export PYTHONHASHSEED=0 VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=1
export DYN_REQUEST_PLANE=tcp DYN_EVENT_PLANE=zmq DYN_DISCOVERY_BACKEND=file

case "$SPILL_POLICY" in
    spill|readback|off) ;;
    *) echo 'SPILL_POLICY must be spill, readback or off' >&2; exit 2 ;;
esac
if [[ $SPILL_POLICY != off ]] && (( PREFILL_SLOTS == 0 || DECODE_SLOTS == 0 )); then
    echo 'SPILL_POLICY spill and readback need PREFILL_SLOTS and DECODE_SLOTS above 0' >&2
    exit 2
fi
if [[ ! $TP_SIZE =~ ^[1-9][0-9]*$ ]]; then
    echo 'TP_SIZE must be a positive integer' >&2
    exit 2
fi
devices=${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((2*TP_SIZE-1)))}}
IFS=, read -ra gpus <<< "$devices"
if (( ${#gpus[@]} != 2*TP_SIZE )); then
    echo "GPU_IDS must list $((2*TP_SIZE)) GPUs: the prefill group, then the decode group" >&2
    exit 2
fi

if [[ -n "${RUN_DIR:-}" ]]; then
    mkdir "$RUN_DIR"
else
    RUN_DIR=$(mktemp -d)
fi
export DYN_FILE_KV="$RUN_DIR/discovery"
export DYN_HTTP_PORT=${DYN_HTTP_PORT:-8000}
system_port=${DYN_SYSTEM_PORT:-9010}
python3 "$here/configure.py" "$RUN_DIR"

# Written for every arm that sets PREFILL_QUEUE_FRAC, so the arms differ only in the plugin.
policy_args=()
if [[ -f $RUN_DIR/policy.yaml ]]; then
    policy_args+=(--router-policy-config "$RUN_DIR/policy.yaml")
fi
execution_args=()
if [[ ${ENFORCE_EAGER:-0} == 1 ]]; then
    execution_args+=(--enforce-eager)
fi
# Extra dynamo.vllm arguments for both workers, such as --trust-remote-code.
read -ra extra_args <<< "${EXTRA_VLLM_ARGS:-}"
# Each rank's GPU KV cache, per role. Capping prefill's is how a run makes prefill's own cache
# the scarce resource while decode keeps room for the requests it is generating.
common_kv=${_PROFILE_OVERRIDE_VLLM_KV_CACHE_BYTES:-}
role_kv=("${PREFILL_GPU_KV_BYTES:-$common_kv}" "${DECODE_GPU_KV_BYTES:-$common_kv}")

# What a decode worker adds to each prefill handoff it decodes. Its own offload tier must not
# hold up a request whose KV the prefill worker already has. DECODE_SELF_OFFLOAD=0 also stops
# decode from writing handed-off prompts into its own host tiers, which leaves its KVCR pool
# to the blocks prefill moves there.
decode_handoff='{"kv_load_tiers": []}'
if [[ ${DECODE_SELF_OFFLOAD:-1} == 0 ]]; then
    decode_handoff='{"kv_load_tiers": [], "max_offload_tokens": 0}'
fi
handoff_params=('' "$decode_handoff")

# Prefill a request on its decode worker, with no prefill hop, when the tokens that worker
# would have to compute number fewer than LOCAL_PREFILL_TOKENS. The router counts what the
# decode worker holds on its GPU and, at full weight, in its vLLM host tier.
frontend_env=()
if [[ -n ${LOCAL_PREFILL_TOKENS:-} ]]; then
    frontend_env=(
        DYN_ROUTER_CONDITIONAL_DISAGG=1
        "DYN_ROUTER_CONDITIONAL_DISAGG_CONFIG={\"eff_isl_threshold\":$LOCAL_PREFILL_TOKENS,\"eff_isl_ratio_threshold\":1.0}"
        DYN_ROUTER_HOST_CACHE_HIT_WEIGHT=1.0
    )
fi

print_launch_banner "KVCR prefill and decode (TP$TP_SIZE, $SPILL_POLICY)" "$MODEL" \
    "$DYN_HTTP_PORT" "Logs and configuration: $RUN_DIR"
trap dynamo_exit_trap EXIT
env ${frontend_env[@]+"${frontend_env[@]}"} DYN_SYSTEM_PORT=$system_port \
    python3 -m dynamo.frontend --router-mode kv \
    ${policy_args[@]+"${policy_args[@]}"} >"$RUN_DIR/frontend.log" 2>&1 &

roles=(prefill decode)
for i in 0 1; do
    role=${roles[i]}
    role_devices=$(IFS=,; echo "${gpus[*]:i*TP_SIZE:TP_SIZE}")
    mkdir "$RUN_DIR/prom-$role"
    read -ra mem_args <<< "$(_PROFILE_OVERRIDE_VLLM_KV_CACHE_BYTES=${role_kv[i]} build_vllm_gpu_mem_args)"
    DYN_VLLM_DECODE_HANDOFF_KV_PARAMS="${handoff_params[i]}" \
    PROMETHEUS_MULTIPROC_DIR="$RUN_DIR/prom-$role" DYN_SYSTEM_PORT=$((system_port+1+i)) \
        VLLM_NIXL_SIDE_CHANNEL_PORT=$((PORT_BASE+4+i)) CUDA_VISIBLE_DEVICES="$role_devices" \
        python3 -m dynamo.vllm --disaggregation-mode "$role" \
        --model "$MODEL" --tensor-parallel-size "$TP_SIZE" --dtype bfloat16 \
        --block-size "$BLOCK_SIZE" --enable-prefix-caching --disable-hybrid-kv-cache-manager \
        --max-model-len "$MAX_MODEL_LEN" ${execution_args[@]+"${execution_args[@]}"} \
        ${mem_args[@]+"${mem_args[@]}"} ${extra_args[@]+"${extra_args[@]}"} \
        --kv-transfer-config "$(cat "$RUN_DIR/$role-transfer.json")" \
        --kv-events-config "$(cat "$RUN_DIR/$role-events.json")" >"$RUN_DIR/$role.log" 2>&1 &
done
wait_any_exit
