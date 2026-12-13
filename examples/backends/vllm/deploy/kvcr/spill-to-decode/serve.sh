#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# PREFILL_WORKERS prefill workers and DECODE_WORKERS decode workers (default 1 each) of the same
# tensor-parallel width, each with a KVCR-owned host pool, and a frontend whose admission plugin
# spills prefill's pool into decode's.
#
#   SPILL_POLICY=spill     move under pressure and read back (default; one worker of each role)
#   SPILL_POLICY=readback  read back what decode holds; never move (one worker of each role)
#   SPILL_POLICY=peer      no pools needed: whichever worker prefills a request fetches the KV
#                          it lacks from another worker's host memory
#   SPILL_POLICY=off       no plugin: plain disaggregated serving
#
# The workers are named prefill, decode and, with PREFILL_WORKERS or DECODE_WORKERS above 1,
# prefill1, prefill2, ... and decode1, decode2, ...
# A worker's name is in its files (<name>.log, <name>-transfer.json, <name>-events.json,
# prom-<name>) and in its KV event topic (kvcr-<name>). Every worker of a role gets the same
# settings. GPU_IDS lists each prefill worker's TP_SIZE GPUs, then each decode worker's.
#
# Ports, for W = PREFILL_WORKERS + DECODE_WORKERS workers numbered from w = 0: the prefill
# workers (prefill, prefill1, ...), then the decode workers (decode, decode1, ...)
#   PORT_BASE + w              KVCR control
#   PORT_BASE + W + w          KV events
#   PORT_BASE + 2*W + w        NIXL side channel
#   DYN_SYSTEM_PORT            the frontend's system port; worker w has DYN_SYSTEM_PORT + 1 + w
set -eu
here=$(dirname "$(readlink -f "$0")")
source "$here/../../../../../common/gpu_utils.sh"
source "$here/../../../../../common/launch_utils.sh"

# POLICY=<name> loads one of the presets in policies/ (see POLICIES.md): it gives a value to
# each setting below that the caller has not set. Without POLICY nothing here changes. A POLICY
# that is set and empty is refused like an unknown name: it is a mistake, not a choice.
if [[ -n ${POLICY+set} ]]; then
    source "$here/policies/load.sh"
fi

MODEL=${MODEL:-Qwen/Qwen3-0.6B}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-8192}
TP_SIZE=${TP_SIZE:-1}
export SPILL_POLICY=${SPILL_POLICY:-spill} DECODE_WORKERS=${DECODE_WORKERS:-1}
# Left out of the environment when unset; configure.py has the same default.
PREFILL_WORKERS=${PREFILL_WORKERS:-1}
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
    spill|readback|peer|off) ;;
    *) echo 'SPILL_POLICY must be spill, readback, peer or off' >&2; exit 2 ;;
esac
if [[ $SPILL_POLICY == spill || $SPILL_POLICY == readback ]] && (( PREFILL_SLOTS == 0 || DECODE_SLOTS == 0 )); then
    echo 'SPILL_POLICY spill and readback need PREFILL_SLOTS and DECODE_SLOTS above 0' >&2
    exit 2
fi
if [[ ! $TP_SIZE =~ ^[1-9][0-9]*$ ]]; then
    echo 'TP_SIZE must be a positive integer' >&2
    exit 2
fi
if [[ ! $PREFILL_WORKERS =~ ^[1-9][0-9]*$ ]]; then
    echo 'PREFILL_WORKERS must be a positive integer' >&2
    exit 2
fi
if [[ ! $DECODE_WORKERS =~ ^[1-9][0-9]*$ ]]; then
    echo 'DECODE_WORKERS must be a positive integer' >&2
    exit 2
fi
if [[ $SPILL_POLICY == spill || $SPILL_POLICY == readback ]] && (( PREFILL_WORKERS != 1 || DECODE_WORKERS != 1 )); then
    echo 'SPILL_POLICY spill and readback run one prefill and one decode worker: unset PREFILL_WORKERS and DECODE_WORKERS' >&2
    exit 2
fi
workers=$((PREFILL_WORKERS+DECODE_WORKERS))
devices=${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((workers*TP_SIZE-1)))}}
IFS=, read -ra gpus <<< "$devices"
if (( ${#gpus[@]} != workers*TP_SIZE )); then
    echo "GPU_IDS must list $((workers*TP_SIZE)) GPUs: one group per prefill worker, then one group per decode worker" >&2
    exit 2
fi

# Which KVCR and which vLLM this start runs, and the transports KV travels over between
# workers: three lines on stderr. It only reports; nothing it finds stops the launcher.
CUDA_VISIBLE_DEVICES='' python3 "$here/stack_info.py" >&2 || true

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
# Extra dynamo.vllm arguments for every worker, such as --trust-remote-code.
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
# PREFILL_SELF_OFFLOAD=0 stops the prefill worker from writing what it computes into its own
# host tiers. The decode worker it hands off to keeps that copy, and prefill's KVCR pool is
# left to the blocks decode workers move or prefetch into it.
prefill_params=('' '')
if [[ ${PREFILL_SELF_OFFLOAD:-1} == 0 ]]; then
    prefill_params=('{"max_offload_tokens": 0}' '')
fi
# DECODE_HOP_HINTS=1 lets a decode worker act on a hint that rides on a handed-off request. The
# peer plugin then sends moves and prefetches on those requests too (its hop_carriers option).
hop_hints=('' "${DECODE_HOP_HINTS:-0}")

# Prefill a request on its decode worker, with no prefill hop, when the tokens that worker
# would have to compute number fewer than LOCAL_PREFILL_TOKENS. The router counts what the
# decode worker holds on its GPU and, at full weight, in its vLLM host tier.
# LOCAL_PREFILL_EXTRA adds fields to the router's conditional-disaggregation settings, such as
# '"policy":"isl_or_load","prefill_busy_threshold":0.5' (no spaces). With '"policy":"isl_or_wait"'
# a larger turn is also prefilled on its decode worker when it would wait longer for the
# prefill worker than that takes; LOCAL_DECODE_COST_FACTOR (default 1.0) says how many times
# longer the decode worker takes per token, and LOCAL_MAX_LARGE (default 1) how many such
# computes one decode worker runs at once.
frontend_env=()
if [[ -n ${LOCAL_PREFILL_TOKENS:-} ]]; then
    frontend_env=(
        DYN_ROUTER_CONDITIONAL_DISAGG=1
        "DYN_ROUTER_CONDITIONAL_DISAGG_CONFIG={\"eff_isl_threshold\":$LOCAL_PREFILL_TOKENS,\"eff_isl_ratio_threshold\":1.0${LOCAL_PREFILL_EXTRA:+,$LOCAL_PREFILL_EXTRA}}"
        DYN_ROUTER_HOST_CACHE_HIT_WEIGHT=1.0
    )
    # The two settings of "policy":"isl_or_wait" (LOCAL_PREFILL_EXTRA), which the frontend
    # reads from its environment. configure.py has stopped by now if either is not a number
    # the frontend takes, or is set without that policy: the frontend would only log it.
    if [[ -n ${LOCAL_DECODE_COST_FACTOR:-} ]]; then
        frontend_env+=("DYN_ROUTER_CONDITIONAL_DISAGG_DECODE_COST_FACTOR=$LOCAL_DECODE_COST_FACTOR")
    fi
    if [[ -n ${LOCAL_MAX_LARGE:-} ]]; then
        frontend_env+=("DYN_ROUTER_CONDITIONAL_DISAGG_MAX_LARGE_LOCAL=$LOCAL_MAX_LARGE")
    fi
fi

title="KVCR prefill and decode (TP$TP_SIZE, $SPILL_POLICY)"
if (( DECODE_WORKERS > 1 )); then
    title="KVCR prefill and $DECODE_WORKERS decode workers (TP$TP_SIZE, $SPILL_POLICY)"
fi
if (( PREFILL_WORKERS > 1 )); then
    title="KVCR $PREFILL_WORKERS prefill and $DECODE_WORKERS decode workers (TP$TP_SIZE, $SPILL_POLICY)"
fi
print_launch_banner "$title" "$MODEL" \
    "$DYN_HTTP_PORT" "Logs and configuration: $RUN_DIR"
trap dynamo_exit_trap EXIT
env ${frontend_env[@]+"${frontend_env[@]}"} DYN_SYSTEM_PORT=$system_port \
    python3 -m dynamo.frontend --router-mode kv \
    ${policy_args[@]+"${policy_args[@]}"} >"$RUN_DIR/frontend.log" 2>&1 &

roles=(prefill decode)
names=(prefill)
for ((n = 1; n < PREFILL_WORKERS; n++)); do names+=("prefill$n"); done
names+=(decode)
for ((n = 1; n < DECODE_WORKERS; n++)); do names+=("decode$n"); done
for i in "${!names[@]}"; do
    name=${names[i]}
    # The first PREFILL_WORKERS workers are prefill workers. Every other worker is a decode worker.
    r=$(( i >= PREFILL_WORKERS ))
    role=${roles[r]}
    role_devices=$(IFS=,; echo "${gpus[*]:i*TP_SIZE:TP_SIZE}")
    mkdir "$RUN_DIR/prom-$name"
    read -ra mem_args <<< "$(_PROFILE_OVERRIDE_VLLM_KV_CACHE_BYTES=${role_kv[r]} build_vllm_gpu_mem_args)"
    DYN_VLLM_DECODE_HANDOFF_KV_PARAMS="${handoff_params[r]}" \
    DYN_VLLM_PREFILL_KV_PARAMS="${prefill_params[r]}" \
    DYN_VLLM_DECODE_HANDOFF_KV_HINTS="${hop_hints[r]}" \
    PROMETHEUS_MULTIPROC_DIR="$RUN_DIR/prom-$name" DYN_SYSTEM_PORT=$((system_port+1+i)) \
        VLLM_NIXL_SIDE_CHANNEL_PORT=$((PORT_BASE+2*workers+i)) CUDA_VISIBLE_DEVICES="$role_devices" \
        python3 -m dynamo.vllm --disaggregation-mode "$role" \
        --model "$MODEL" --tensor-parallel-size "$TP_SIZE" --dtype bfloat16 \
        --block-size "$BLOCK_SIZE" --enable-prefix-caching --disable-hybrid-kv-cache-manager \
        --max-model-len "$MAX_MODEL_LEN" ${execution_args[@]+"${execution_args[@]}"} \
        ${mem_args[@]+"${mem_args[@]}"} ${extra_args[@]+"${extra_args[@]}"} \
        --kv-transfer-config "$(cat "$RUN_DIR/$name-transfer.json")" \
        --kv-events-config "$(cat "$RUN_DIR/$name-events.json")" >"$RUN_DIR/$name.log" 2>&1 &
done
wait_any_exit
