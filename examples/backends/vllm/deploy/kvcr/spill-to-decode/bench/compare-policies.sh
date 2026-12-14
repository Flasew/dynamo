#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The four KV hint policies for one model, on the same workload and with the same host memory
# on every worker, then one table. ../POLICIES.md describes the policies and the table. With
# POLICIES it runs any presets of ../policies/, the harness presets among them.
#
#   bash compare-policies.sh configs/policies-deepseek-v2-lite.env /models/deepseek-v2-lite-chat results/dsv2
#
# MODEL_CONFIG is a settings file (configs/policies-*.env; copy one to change it), MODEL_DIR
# the model as a directory of real files, OUT_DIR a results directory, which is created.
#
# Every policy is one arm of run_arms.sh: one prefill and one decode worker in a container of
# its own on 2 x TP_SIZE GPUs. The policies run side by side while there are GPUs for them
# and one after another otherwise. Each policy's settings come from its preset in
# ../policies/, the same file the launcher loads for POLICY=<name>.
#
# From the settings file:
#   TP_SIZE, MAX_MODEL_LEN and the other model settings that run_arms.sh passes on
#   POLICY2_LOCAL_PREFILL_TOKENS  LOCAL_PREFILL_TOKENS of every policy
#   KV_BYTES_PER_TOKEN            bytes of KV one prompt token takes on a worker
#   MEM_PER_WORKER_GIB            host memory each worker may use for KV outside its GPU
#   PREFILL_HOST_TIER_GIB, DECODE_HOST_TIER_GIB
#                                 optional; see ../policies/move-invalidate-early.env
# The file's own queue, host tier, pool and manifest settings are not used: here the presets
# decide them, from the memory per worker and the queue settings below.
#
# From the environment, or from local.env next to this script. local.env is read after the
# environment (run_arms.sh reads it too), so a plain assignment there replaces a value given in
# front of the command; this script names every variable to which that happens. A line written
# as  : "${NAME:=value}"  gives way to the command line (configs/local.env.example).
#   POLICIES         the presets to run (default: no-hints no-hints-shortest-first-held fetch
#                    move-invalidate-early). The harness presets are harness-announce,
#                    harness-announce-next-turn-copy and harness-announce-next-turn-move,
#                    and hold-on-announcement listens to a harness as well.
#                    When one of them is named, the replay client of EVERY policy of the run
#                    sends what an agent harness knows, in the headers that preset's plugin
#                    listens to, so that all policies get the same requests; a policy whose
#                    plugin does not listen ignores the headers.
#   ANNOUNCE_TTL_MS, NEXT_TURN_HEADER, REUSE_LIMIT_HEADER
#                    for the harness presets; see ../policies/harness.sh. REUSE_LIMIT_HEADER
#                    turns the reuse limit on in every harness preset of the run.
#                    hold-on-announcement reads ANNOUNCE_TTL_MS only, and its own
#                    ANNOUNCE_TTL_AUTO, ANNOUNCE_ROOM and ANNOUNCE_HOST_BLOCKS
#                    (../policies/hold-on-announcement.env).
#   ARM_CLIENT_<preset>
#                    as in run_arms.sh, with the preset's name written with _ for -: options
#                    that make that policy's client a harness that is silent, coarse or wrong.
#                    Export it. The options are checked here as run_arms.sh checks them, in
#                    a dry run too.
#   WORKLOAD         a manifest file, or the name of one in manifests/ (default
#                    bigturn32-out16.json)
#   QUEUE_ORDER, QUEUE_HOLD_FRAC
#                    the router's prefill queue for the three policies that do not fix it:
#                    arrival (default) or shortest-first, and the hold fraction (default 60)
#   FETCH_LAYOUT     prefill-keeps-copy (default) or one-copy; see ../policies/fetch.env
#   WAITING_TTL_MS, LANDING_TIMEOUT_MS, ROOM_COUNTS_DROPS
#                    see ../policies/move-invalidate-early.env
#   GPUS             the GPUs to use, such as 0,1,2,3. Default: every GPU on which no process
#                    holds memory, as nvidia-smi reports it (0 to 7 if it cannot be asked).
#                    A policy takes 2 x TP_SIZE of them: its prefill worker's, then its
#                    decode worker's. SEQUENTIAL=1 runs one policy at a time whatever is free.
#   REPS             the runs (default "1 2"). In every second run the policies take the GPU
#                    groups in reverse order.
#   ARM_CPUS, CLIENT_CPUS
#                    as in run_arms.sh, one cpuset per GPU group in the order of GPUS: the
#                    cores for the workers of the policy on that group, and for its client.
#   IMAGE            default dynamo-kvcr-hint-policies:v1. DOCKER: the docker command.
#                    DOCKER_GPU_ARGS: how containers get GPUs, and the place for other docker
#                    arguments such as the KV transport (../POLICIES.md, "KV transport").
#   DRY_RUN=1        print every run's arms with each container's full environment. Nothing
#                    is started and nothing is written.
#   POLICY_DIR       the presets (default ../policies, or policies/ next to this script)
#   CONCURRENCY      client slots: requests the replay client keeps open (default 32)
#   STARTUP_TIMEOUT, CLIENT_TIMEOUT
#                    seconds to wait for an arm to be ready, and for a response
#                    A settings file may set these three; a value given here wins.
#   TIME_SCALE, PAIR_PORT_BASE, CACHE_DIR
#                    as in run_arms.sh
set -euo pipefail
here=$(dirname "$(readlink -f "$0")")
if [[ -f $here/local.env ]]; then
    declare -A from_caller=()
    for name in $(compgen -e); do from_caller[$name]=${!name}; done
    # shellcheck disable=SC1091
    source "$here/local.env"
    for name in $(compgen -e); do
        [[ $name == _ || -z ${from_caller[$name]+set} || ${!name} == "${from_caller[$name]}" ]] ||
            echo "NOTE: local.env sets $name='${!name}', which replaces '${from_caller[$name]}' from the environment." \
                "Write the line as : \"\${$name:=...}\" to let the command line win." >&2
    done
fi
config=${1:?pass a settings file, such as configs/policies-deepseek-v2-lite.env}
model=${2:?pass the model directory}
out=${3:?pass a results directory to create}
[[ -f $config ]] || { echo "No such settings file: $config" >&2; exit 2; }
# A value given for one of these, in the environment or in local.env, wins over the settings
# file's, as it does for MEM_PER_WORKER_GIB. The settings files set them without looking.
for name in CONCURRENCY STARTUP_TIMEOUT CLIENT_TIMEOUT; do
    declare "given_$name=${!name-}"
done
# shellcheck disable=SC1090
source "$config"
for name in CONCURRENCY STARTUP_TIMEOUT CLIENT_TIMEOUT; do
    given=given_$name
    if [[ -n ${!given} ]]; then export "$name=${!given}"; fi
done
: "${TP_SIZE:?the settings file must set TP_SIZE}"
: "${POLICY2_LOCAL_PREFILL_TOKENS:?the settings file must set POLICY2_LOCAL_PREFILL_TOKENS}"
: "${KV_BYTES_PER_TOKEN:?the settings file must set KV_BYTES_PER_TOKEN (see configs/policies-deepseek-v2-lite.env)}"
: "${MEM_PER_WORKER_GIB:?set MEM_PER_WORKER_GIB, here or in the settings file}"
dry=${DRY_RUN:-0}
gib=$((1024 * 1024 * 1024))
export IMAGE=${IMAGE:-dynamo-kvcr-hint-policies:v1}
export MODEL_DIR=$model BLOCK_SIZE=${BLOCK_SIZE:-256} MAX_MODEL_LEN=${MAX_MODEL_LEN:-131072}
read -ra docker_cli <<<"${DOCKER:-docker}"
read -ra gpu_args <<<"${DOCKER_GPU_ARGS:---gpus all}"
read -ra policies <<<"${POLICIES:-no-hints no-hints-shortest-first-held fetch move-invalidate-early}"
policy_dir=${POLICY_DIR:-$here/../policies}
[[ -f $policy_dir/load.sh ]] || policy_dir=$here/policies
[[ -f $policy_dir/load.sh ]] || { echo "Set POLICY_DIR to the directory holding load.sh and the presets" >&2; exit 2; }
manifest=${WORKLOAD:-bigturn32-out16.json}
[[ -f $manifest ]] || manifest=$here/manifests/$manifest
[[ -f $manifest ]] || { echo "No such workload: ${WORKLOAD:-bigturn32-out16.json} (looked in $here/manifests)" >&2; exit 2; }
[[ -f $model/config.json || $dry == 1 ]] || { echo "MODEL_DIR has no config.json: $model" >&2; exit 2; }

# Each policy's launcher settings, from its preset. The preset sees only what is passed here,
# not the settings file's own queue and memory. An arm's label is its preset's name. A
# harness preset also says which request headers its plugin listens to.
declare -A title mode arm_env listens
for policy in "${policies[@]}"; do
    resolved=$(env -i PATH="$PATH" POLICY="$policy" POLICY_RESOLVE_ONLY=1 \
        MEM_PER_WORKER_GIB="$MEM_PER_WORKER_GIB" LOCAL_PREFILL_TOKENS="$POLICY2_LOCAL_PREFILL_TOKENS" \
        KV_BYTES_PER_TOKEN="$KV_BYTES_PER_TOKEN" BLOCK_SIZE="$BLOCK_SIZE" MAX_MODEL_LEN="$MAX_MODEL_LEN" \
        PREFILL_HOST_TIER_GIB="${PREFILL_HOST_TIER_GIB:-}" DECODE_HOST_TIER_GIB="${DECODE_HOST_TIER_GIB:-}" \
        QUEUE_ORDER="${QUEUE_ORDER:-}" QUEUE_HOLD_FRAC="${QUEUE_HOLD_FRAC:-}" \
        FETCH_LAYOUT="${FETCH_LAYOUT:-}" WAITING_TTL_MS="${WAITING_TTL_MS:-}" \
        LANDING_TIMEOUT_MS="${LANDING_TIMEOUT_MS:-}" ROOM_COUNTS_DROPS="${ROOM_COUNTS_DROPS:-}" \
        ANNOUNCE_TTL_MS="${ANNOUNCE_TTL_MS:-}" ANNOUNCE_TTL_AUTO="${ANNOUNCE_TTL_AUTO:-}" \
        ANNOUNCE_ROOM="${ANNOUNCE_ROOM:-}" ANNOUNCE_HOST_BLOCKS="${ANNOUNCE_HOST_BLOCKS:-}" \
        NEXT_TURN_HEADER="${NEXT_TURN_HEADER:-}" \
        REUSE_LIMIT_HEADER="${REUSE_LIMIT_HEADER:-}" \
        bash -c 'set -eu; source "$0"; echo "$policy_title"
            echo "$policy_harness ${policy_next_turn_header:--} ${policy_reuse_limit_header:--}"
            for name in "${policy_settings[@]}"; do echo "$name=${!name}"; done' \
        "$policy_dir/load.sh" </dev/null) || exit 2
    words=()
    while IFS= read -r line; do
        if [[ -z ${title[$policy]:-} ]]; then title[$policy]=$line; continue; fi
        if [[ -z ${listens[$policy]:-} ]]; then listens[$policy]=$line; continue; fi
        # run_arms.sh splits an arm's settings at spaces.
        [[ $line != *[[:space:]]* ]] || { echo "Policy $policy: a setting with a space in it cannot be passed on: $line" >&2; exit 2; }
        case $line in
            SPILL_POLICY=*) mode[$policy]=${line#*=} ;;
            BLOCK_SIZE=*) ;;    # the same for every arm, exported above
            *) words+=("$line") ;;
        esac
    done <<<"$resolved"
    arm_env[$policy]=${words[*]}
    export "ARM_MODE_${policy//-/_}=${mode[$policy]}" "ARM_ENV_${policy//-/_}=${arm_env[$policy]}"
done

# What the replay clients send as an agent harness: a setting of the run, the same for every
# arm (run_arms.sh). It is on when a preset listens, and the two optional headers are sent
# under the names the presets read them by (every preset reads the same two settings, so
# there is one name for each). Nothing a caller left in these variables reaches run_arms.sh
# otherwise.
harness=0 next_turn_header= reuse_limit_header=
for policy in "${policies[@]}"; do
    read -r on next limit <<<"${listens[$policy]}"
    [[ $on != 1 ]] || harness=1
    [[ $next == - ]] || next_turn_header=$next
    [[ $limit == - ]] || reuse_limit_header=$limit
done
unset HARNESS_HINTS NEXT_TURN_HEADER REUSE_LIMIT_HEADER
harness_words="off: no policy of this run listens to a harness"
if [[ $harness == 1 ]]; then
    export HARNESS_HINTS=1
    harness_words="every policy's client sends x-dynamo-session-final"
    if [[ -n $next_turn_header ]]; then
        export NEXT_TURN_HEADER=$next_turn_header
        harness_words+=", the next turn's size in $next_turn_header"
    fi
    if [[ -n $reuse_limit_header ]]; then
        export REUSE_LIMIT_HEADER=$reuse_limit_header
        harness_words+=", the reuse limit in $reuse_limit_header"
    fi
fi
client_of() { # preset name: the options of that policy's own client, if any
    local var="ARM_CLIENT_${1//-/_}"
    echo "${!var:-}"
}
# The checks run_arms.sh makes of an arm's client options, made here first: a dry run then
# shows a wrong option, and a real run stops before it creates the results directory.
client_options=$(sed -n 's/^client_options="\(.*\)"$/\1/p' "$here/run_arms.sh")
[[ -n $client_options ]] || { echo "run_arms.sh next to this script has no client_options line" >&2; exit 2; }
for policy in "${policies[@]}"; do
    var="ARM_CLIENT_${policy//-/_}"
    read -ra words <<<"$(client_of "$policy")"
    ((${#words[@]})) || continue
    [[ $harness == 1 ]] || { echo "$var is set and no policy of this run listens to a harness" >&2; exit 2; }
    ((${#words[@]} % 2 == 0)) || { echo "$var must be pairs of an option and a number: ${words[*]}" >&2; exit 2; }
    for ((k = 0; k < ${#words[@]}; k += 2)); do
        [[ $client_options == *" ${words[k]} "* ]] ||
            { echo "$var: ${words[k]} is not an option a policy's client may have (${client_options# })" >&2; exit 2; }
        [[ ${words[k+1]} =~ ^[0-9]+(\.[0-9]+)?$ ]] ||
            { echo "$var: ${words[k]} needs a number, not ${words[k+1]}" >&2; exit 2; }
        if [[ ${words[k]} == --next-turn-* && -z $next_turn_header ]]; then
            echo "$var: ${words[k]} needs a policy of this run that reads the next turn's size (a next-turn preset)" >&2
            exit 2
        fi
        if [[ ${words[k]} == --reuse-limit-* && -z $reuse_limit_header ]]; then
            echo "$var: ${words[k]} needs REUSE_LIMIT_HEADER" >&2
            exit 2
        fi
    done
done

# For every arm: the largest host tier of any policy, which is the whole memory per worker
# (run_arms.sh sizes a container's /dev/shm from these two), and no pool. Each policy's own
# layout is in its settings. The queue is each policy's own too.
export PREFILL_HOST_BYTES=$((MEM_PER_WORKER_GIB * gib)) DECODE_HOST_BYTES=$((MEM_PER_WORKER_GIB * gib))
export PREFILL_SLOTS=0 DECODE_SLOTS=0
# Nothing a preset decides may reach an arm from the settings file or from a leftover in the
# caller's shell: run_arms.sh passes these on to every arm when they are set. The queue and
# the local-or-hop rule are each policy's own, so a queue deadline and the settings of
# "policy":"isl_or_wait" are not compared here either: an arm in arrival order, or without
# that policy, would stop on them at start.
unset PREFILL_QUEUE_FRAC QUEUE_POLICY QUEUE_DEADLINE_MS LOCAL_PREFILL_TOKENS LOCAL_PREFILL_EXTRA \
    LOCAL_DECODE_COST_FACTOR LOCAL_MAX_LARGE PEER_PARAMETERS \
    PREFILL_SELF_OFFLOAD DECODE_SELF_OFFLOAD DECODE_HOP_HINTS PREFILL_TIERING_EXTRA DECODE_TIERING_EXTRA \
    PREFILL_WORKERS DECODE_WORKERS

# The GPUs, in groups of one arm's.
per_arm=$((2 * TP_SIZE))
if [[ -n ${GPUS:-} ]]; then
    gpu_note="as given in GPUS"
elif [[ $dry != 1 ]] && command -v nvidia-smi >/dev/null; then
    in_use=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
    GPUS=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | tr -d ' ' |
        while IFS=, read -r index uuid; do grep -qxF "$uuid" <<<"$in_use" || echo "$index"; done | paste -sd, -)
    gpu_note="every GPU on which no process holds memory"
else
    GPUS=0,1,2,3,4,5,6,7
    gpu_note="the default; not checked for other processes"
fi
IFS=, read -ra gpus <<<"$GPUS"
groups=()
for ((i = 0; i + per_arm <= ${#gpus[@]}; i += per_arm)); do
    groups+=("$(IFS=,; echo "${gpus[*]:i:per_arm}")")
done
((${#groups[@]})) || { echo "One policy needs $per_arm free GPUs at TP_SIZE=$TP_SIZE; GPUS is '$GPUS' ($gpu_note)" >&2; exit 2; }
side=${#groups[@]}
((side <= ${#policies[@]})) || side=${#policies[@]}
[[ ${SEQUENTIAL:-0} != 1 ]] || side=1

# The KV transport the workers get: UCX_TLS and UCX_NET_DEVICES from DOCKER_GPU_ARGS, or else
# from the image.
ucx() { # variable name
    local i word value="" from="not set"
    for i in "${!gpu_args[@]}"; do
        word=${gpu_args[i]}
        if [[ $word == -e || $word == --env ]]; then word=${gpu_args[i+1]:-}; fi
        word=${word#--env=}; word=${word#-e}
        if [[ $word == "$1="* ]]; then value=${word#*=}; from="from DOCKER_GPU_ARGS"; fi
    done
    if [[ $from == "not set" ]]; then
        value=$("${docker_cli[@]}" image inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$IMAGE" 2>/dev/null |
            sed -n "s/^$1=//p" | tail -n 1) || true
        if [[ -n $value ]]; then from="the image's default"; fi
    fi
    if [[ -n $value ]]; then echo "$1=$value ($from)"; else echo "$1 not set"; fi
}
tls=$(ucx UCX_TLS) devices=$(ucx UCX_NET_DEVICES)
transport="$tls, $devices"
transport_warning=
case ",${tls%% (*}," in
    *=^*) transport+=" [a list of exclusions: UCX chooses among the other transports]" ;;
    *=rc*|*,rc*|*=dc*|*,dc*|*=ud*|*,ud*|*=ib,*|*,ib,*|*=all,*|*,all,*)
        transport+=" [RDMA transports are in the list]"
        if [[ $devices == "UCX_NET_DEVICES not set" ]]; then
            transport_warning="WARNING: RDMA transports are in UCX_TLS and UCX_NET_DEVICES names no adapter. On some machines such a setting never completes a copy: nothing fails, the run is only slow. Run transport-probe/rdma_probe.py first and name the adapters it reports as working."
        fi ;;
    *UCX_TLS=*) transport+=" [no RDMA transport in the list: KV is copied between processes by the kernel]" ;;
esac
if ! "${docker_cli[@]}" image inspect "$IMAGE" >/dev/null 2>&1; then
    [[ $dry == 1 ]] || { echo "Image $IMAGE is not there for '${docker_cli[*]}'" >&2; exit 2; }
    transport+=" (image $IMAGE was not found, so its defaults are not known)"
fi

echo "Policies: ${policies[*]}"
echo "Settings file $config | model $model | workload $(basename "$manifest") | image $IMAGE"
echo "Host memory per worker: $MEM_PER_WORKER_GIB GiB | 1 prefill + 1 decode worker per policy, TP_SIZE $TP_SIZE | block $BLOCK_SIZE tokens, $KV_BYTES_PER_TOKEN bytes of KV per token"
echo "GPUs $GPUS ($gpu_note): ${#groups[@]} group(s) of $per_arm, $side policy(ies) at a time | runs ${REPS:-1 2}"
echo "Replay: ${CONCURRENCY:-32} client slots, time scale ${TIME_SCALE:-0}, client timeout ${CLIENT_TIMEOUT:-900} s, start-up timeout ${STARTUP_TIMEOUT:-1800} s"
echo "KV transport: $transport"
echo "Harness hints: $harness_words"
[[ -z $transport_warning ]] || echo "$transport_warning" >&2

# What run_arms.sh gives each arm's container, in its order: its fixed settings, the names of
# its settings=(...) list that are set here, the arm's own settings, then the cache places.
# With docker's -e a later line replaces an earlier one.
passed_on=$(sed -n '/^settings=(/,/)/p' "$here/run_arms.sh" | tr -d '()' | sed 's/^settings=//')
print_arm() { # label, position in the run, results directory
    local label=$1 i=$2 root=$3 base name
    base=$((${PAIR_PORT_BASE:-29900} + 40 * i))
    local cpus=() pin
    read -ra pin <<<"${ARM_CPUS:-}"
    if [[ -n ${pin[i]:-} ]]; then cpus=(--cpuset-cpus "${pin[i]}"); fi
    read -ra pin <<<"${CLIENT_CPUS:-}"
    echo "  arm $label: ${title[$label]}"
    echo "    GPUs ${run_groups[i]} | worker cores ${cpus[1]:-not pinned} | client cores ${pin[i]:-not pinned}"
    local own client="replay.py --concurrency ${CONCURRENCY:-32} --time-scale ${TIME_SCALE:-0} --timeout ${CLIENT_TIMEOUT:-900}"
    if [[ $harness == 1 ]]; then
        own=$(client_of "$label")
        client+=" --harness-hints --hint-block-tokens $BLOCK_SIZE"
        client+="${next_turn_header:+ --next-turn-header $next_turn_header}${reuse_limit_header:+ --reuse-limit-header $reuse_limit_header}"
        client+="${own:+ $own}"
    fi
    echo "    client: $client"
    echo "    ${docker_cli[*]} run --rm -d --network host ${gpu_args[*]} --shm-size=$((2 * MEM_PER_WORKER_GIB + 16))g" \
        "--ulimit memlock=-1 --ulimit stack=67108864 ${cpus[*]:+${cpus[*]} }-v $(realpath -m "${CACHE_DIR:-$out/cache}")/$i:/cache" \
        "-v $(realpath -m "$root"):/results -v $(realpath -m "$model"):/model:ro $IMAGE"
    echo "    container environment, in docker's order (a later line replaces an earlier one):"
    {
        echo "GPU_IDS=${run_groups[i]}"
        echo "TP_SIZE=$TP_SIZE"
        echo "DECODE_WORKERS=${DECODE_WORKERS:-1}"
        echo "MODEL=/model"
        echo "HF_HUB_OFFLINE=1"
        echo "DYN_HTTP_HOST=127.0.0.1"
        echo "DYN_HTTP_PORT=$base"
        echo "DYN_SYSTEM_PORT=$((base + 1))"
        echo "PORT_BASE=$((base + 3 + ${PREFILL_WORKERS:-1} + ${DECODE_WORKERS:-1}))"
        echo "RUN_DIR=/results/$label"
        echo "SPILL_POLICY=${mode[$label]}"
        echo "KVCR_TELEMETRY=1"
        echo "BLOCK_SIZE=$BLOCK_SIZE"
        echo "PREFILL_SLOTS=$PREFILL_SLOTS"
        echo "DECODE_SLOTS=$DECODE_SLOTS"
        echo "PREFILL_HOST_BYTES=$PREFILL_HOST_BYTES"
        echo "DECODE_HOST_BYTES=$DECODE_HOST_BYTES"
        echo "MAX_MODEL_LEN=$MAX_MODEL_LEN"
        for name in $passed_on; do
            if [[ -n ${!name:-} ]]; then echo "$name=${!name}"; fi
        done
        if [[ -n ${GPU_KV_BYTES:-} ]]; then echo "_PROFILE_OVERRIDE_VLLM_KV_CACHE_BYTES=$GPU_KV_BYTES"; fi
        tr ' ' '\n' <<<"${arm_env[$label]}"
        echo "TORCHINDUCTOR_COMPILE_THREADS=4"
        echo "TORCHINDUCTOR_CACHE_DIR=/cache/inductor"
        echo "TRITON_CACHE_DIR=/cache/triton"
        echo "VLLM_CACHE_ROOT=/cache/vllm"
        echo "CUDA_CACHE_PATH=/cache/cuda"
        echo "TMPDIR=/cache/tmp"
    } | sed 's/^/      /'
}

if [[ $dry != 1 ]]; then
    if command -v nvidia-smi >/dev/null && [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]; then
        echo "WARNING: other processes hold GPU memory on this machine. A comparison should have the machine to itself." >&2
    fi
    mkdir -p "$(dirname "$out")"
    mkdir "$out"
    out=$(realpath "$out")
    # One compilation cache for the whole comparison.
    export CACHE_DIR=${CACHE_DIR:-$out/cache}
fi

rows=()
rc=0
for rep in ${REPS:-1 2}; do
    order=("${policies[@]}")
    if ((rep % 2 == 0)); then    # every second run: the policies on the GPU groups in reverse order
        order=()
        for ((i = ${#policies[@]} - 1; i >= 0; i--)); do order+=("${policies[i]}"); done
    fi
    for ((first = 0; first < ${#order[@]}; first += side)); do
        batch=("${order[@]:first:side}")
        run_groups=("${groups[@]:0:${#batch[@]}}")
        name=run$rep
        ((side >= ${#order[@]})) || name+=-$((first / side + 1))
        echo
        echo "=== $name: ${batch[*]} | GPU groups ${run_groups[*]} | KV transport: $transport"
        if [[ $dry == 1 ]]; then
            for i in "${!batch[@]}"; do print_arm "${batch[i]}" "$i" "$out/$name"; done
            continue
        fi
        mkdir "$out/$name"
        ARMS="${batch[*]}" ARM_GPUS="${run_groups[*]}" bash "$here/run_arms.sh" "$manifest" "$out/$name" || rc=$?
        for policy in "${batch[@]}"; do
            rows+=("${title[$policy]}=/results/$name/$policy")
        done
        ((rc == 0)) || { echo "$name failed (exit $rc): the remaining runs are not started" >&2; break 2; }
    done
done
[[ $dry != 1 ]] || exit 0

# One table, from a helper container: the host needs no Python. Rows of one policy are kept
# together, in the order of POLICIES.
sorted=()
for policy in "${policies[@]}"; do
    for row in "${rows[@]}"; do
        if [[ $row == "${title[$policy]}=/results/"*"/$policy" ]]; then sorted+=("$row"); fi
    done
done
heading="KV hint policies: settings $(basename "$config"), model $(basename "$model"), workload $(basename "$manifest"), "
heading+="${CONCURRENCY:-32} client slots, $MEM_PER_WORKER_GIB GiB of host memory per worker, "
heading+="1 prefill + 1 decode worker (TP_SIZE $TP_SIZE), image $IMAGE, KV transport $transport"
[[ $harness != 1 ]] || heading+=", harness hints: $harness_words"
"${docker_cli[@]}" run --rm -v "$out:/results:ro" -v "$here:/bench:ro" "$IMAGE" \
    python3 /bench/policy_table.py --title "$heading" --kv-bytes-per-token "$KV_BYTES_PER_TOKEN" "${sorted[@]}" |
    tee "$out/table.md"
exit "$rc"
