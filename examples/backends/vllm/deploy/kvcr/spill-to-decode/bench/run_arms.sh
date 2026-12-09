#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Run one or more configurations ("arms") of the spill-to-decode example side by side and replay
# the same AgentX manifest against each. Every arm is one prefill worker and one decode worker
# in its own container on its own GPUs. The host needs only bash, docker and the GPUs: the
# replay client and the collectors run in a helper container from the same image. Nothing of
# the benchmark is taken from the image: the harness (agentx/) and the manifests are mounted
# from the directory this script is in, so they can be replaced.
#
#   MODEL_DIR=/models/glm-4-32b-0414 ARMS="off spill" ARM_GPUS="0,1,2,3 4,5,6,7" TP_SIZE=2 \
#     bash run_arms.sh holdout32-div3.json /data/results/glm-first
#
# Arguments: MANIFEST (a file, or the name of one in manifests/) and RESULTS_DIR (must exist;
# one subdirectory per arm is created in it).
#
# ARMS             labels, one per arm. An arm's SPILL_POLICY is ARM_MODE_<label> or, if that is
#                  unset, the label itself (off, spill or readback).
# ARM_GPUS         one comma-separated GPU group per arm: prefill's TP_SIZE GPUs, then decode's.
# ARM_ENV_<label>  extra "K=V K=V" environment for that arm only (no spaces inside a value).
# ARM_CPUS         optional: one cpuset per arm for its workers. CLIENT_CPUS: one per arm for its
#                  replay client. Unset means no pinning.
# IMAGE            the image to run. DOCKER: the docker command (default "docker").
#                  DOCKER_GPU_ARGS: how containers get GPUs (default "--gpus all").
# BENCH_DIR        the directory holding agentx/ and manifests/ (default: next to this script).
# local.env        if this file exists next to the script it is sourced first: the place for
#                  machine settings such as DOCKER, DOCKER_GPU_ARGS and IMAGE.
# LAUNCHER_DIR     optional: a directory with your own serve.sh and configure.py, mounted over
#                  the image's launcher.
# Launcher settings are taken from the environment and apply to every arm unless ARM_ENV
# overrides them; see the README's table. TIME_SCALE (default 0) and CONCURRENCY (default 32)
# go to the replay.
set -euo pipefail
here=$(dirname "$(readlink -f "$0")")
# shellcheck disable=SC1091
if [[ -f $here/local.env ]]; then source "$here/local.env"; fi
image=${IMAGE:-dynamo-kvcr-spill-to-decode:v6}
read -ra docker_cli <<<"${DOCKER:-docker}"
read -ra gpu_args <<<"${DOCKER_GPU_ARGS:---gpus all}"
manifest_arg=${1:?pass a manifest}
[[ -d ${2:?pass an existing results directory} ]] || { echo "Create the results directory first: $2" >&2; exit 2; }
root=$(realpath "$2")
model=$(realpath "${MODEL_DIR:?set MODEL_DIR to the model directory}")
[[ -f $model/config.json ]] || { echo "MODEL_DIR has no config.json: $model" >&2; exit 2; }
# A Hugging Face hub-cache snapshot is symlinks into a blobs directory that would not be mounted.
if [[ $(realpath "$model/config.json") != "$model"/* ]]; then
    echo "MODEL_DIR must hold real files, not links out of it (use: hf download --local-dir): $model" >&2
    exit 2
fi
read -ra labels <<<"${ARMS:?set ARMS}"
read -ra gpu_groups <<<"${ARM_GPUS:?set ARM_GPUS}"
read -ra arm_cpus <<<"${ARM_CPUS:-}"
read -ra client_cpus <<<"${CLIENT_CPUS:-}"
((${#labels[@]} == ${#gpu_groups[@]})) || { echo "ARMS and ARM_GPUS differ in length" >&2; exit 2; }
tp=${TP_SIZE:-2}
for group in "${gpu_groups[@]}"; do
    IFS=, read -ra ids <<<"$group"
    ((${#ids[@]} == 2*tp)) || { echo "GPU group $group must list $((2*tp)) GPUs (prefill's $tp, then decode's $tp)" >&2; exit 2; }
done
prefill_host=${PREFILL_HOST_BYTES:-34359738368}
decode_host=${DECODE_HOST_BYTES:-34359738368}
block_size=${BLOCK_SIZE:-256}
prefill_slots=${PREFILL_SLOTS:-1024}
decode_slots=${DECODE_SLOTS:-8192}
max_len=${MAX_MODEL_LEN:-131072}
gib=$((1024*1024*1024))
# /dev/shm holds vLLM's host tiers.
shm_gib=$(((prefill_host + decode_host + gib - 1)/gib + 16))
port_base=${PAIR_PORT_BASE:-29900}
bench_host=${BENCH_DIR:-$here}
[[ -d $bench_host/agentx ]] || bench_host=$here/bench
[[ -f $bench_host/agentx/replay.py ]] || { echo "Set BENCH_DIR to the directory holding agentx/ and manifests/" >&2; exit 2; }
bench_host=$(realpath "$bench_host")
bench=/bench
engine=/opt/decode-spill/examples/backends/vllm/deploy/kvcr/spill-to-decode
launcher_mount=()
if [[ -n ${LAUNCHER_DIR:-} ]]; then launcher_mount=(-v "$(realpath "$LAUNCHER_DIR"):$engine:ro"); fi
startup=${STARTUP_TIMEOUT:-1800}
modes=(); ports=()
for i in "${!labels[@]}"; do
    var="ARM_MODE_${labels[i]//-/_}"
    modes+=("${!var:-${labels[i]}}")
    ports+=("$((port_base + 40*i))")
    [[ ! -e "$root/${labels[i]}" ]] || { echo "Run directory exists: $root/${labels[i]}" >&2; exit 1; }
done

rm -f "$root/abort"
containers=()
cleanup() {
    if ((${#containers[@]})); then
        "${docker_cli[@]}" stop -t 30 "${containers[@]}" >/dev/null 2>&1 || true
    fi
}
trap cleanup EXIT

# The helper container: replay clients and collectors run here, on the host network.
[[ -f $manifest_arg ]] || manifest_arg=$bench_host/manifests/$manifest_arg
[[ -f $manifest_arg ]] || { echo "No such manifest: $1 (looked in $bench_host/manifests)" >&2; exit 2; }
manifest=/manifest.json
side=$("${docker_cli[@]}" run --rm -d --init --network host "${gpu_args[@]}" -v "$root:/results" \
    -v "$bench_host:$bench:ro" -v "$(realpath "$manifest_arg"):$manifest:ro" "$image" sleep infinity)
containers+=("$side")
# py reads a script or data from stdin; pyn does not, so it is safe to run in the background.
py() { "${docker_cli[@]}" exec -i "$side" python3 "$@"; }
pyn() { "${docker_cli[@]}" exec "$side" python3 "$@" </dev/null; }

# A previous run's workers can still hold their sockets.
py - "${ports[@]}" <<'PYPORTS'
import socket, sys, time
from contextlib import ExitStack
ports = [int(base) + offset for base in sys.argv[1:] for offset in range(11)]
for attempt in range(90):
    try:
        with ExitStack() as stack:
            for port in ports:
                sock = stack.enter_context(socket.socket())
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", port))
        break
    except OSError:
        if attempt == 89:
            raise
        time.sleep(1)
PYPORTS

observer_failure='kvcr-decode-spill (KV event stream skipped|joined a KV event stream late|cannot follow KV events|cannot decode a KV event batch|sees more blocks)'
check_observers() {
    local i log
    for i in "${!labels[@]}"; do
        log="$root/${labels[i]}/frontend.log"
        if [[ ${modes[i]} != off && -f "$log" ]] && grep -Eaq "$observer_failure" "$log"; then
            echo "Inventory observer problem in ${labels[i]}: $(grep -Ea "$observer_failure" "$log" | head -1)" >&2
            return 1
        fi
    done
}

settings=(SPILL_PARAMETERS PREFILL_QUEUE_FRAC DECODE_SELF_OFFLOAD KVCR_OPERATION_TIMEOUT_MS KVCR_ABANDON_TIMEOUT_MS
          PREFILL_GPU_KV_BYTES DECODE_GPU_KV_BYTES EXTRA_VLLM_ARGS KVCR_POOL_PREFAULT LOCAL_PREFILL_TOKENS)
common_env=()
for name in "${settings[@]}"; do
    if [[ -n ${!name:-} ]]; then common_env+=(-e "$name=${!name}"); fi
done
if [[ -n ${GPU_KV_BYTES:-} ]]; then common_env+=(-e "_PROFILE_OVERRIDE_VLLM_KV_CACHE_BYTES=$GPU_KV_BYTES"); fi

for i in "${!labels[@]}"; do
    label=${labels[i]}
    base=${ports[i]}
    cache="${CACHE_DIR:-$root/cache}/$i"
    mkdir -p "$cache/tmp"
    arm_env=()
    var="ARM_ENV_${label//-/_}"
    read -ra kvs <<<"${!var:-}"
    for kv in ${kvs[@]+"${kvs[@]}"}; do arm_env+=(-e "$kv"); done
    cpus=()
    if [[ -n ${arm_cpus[i]:-} ]]; then cpus=(--cpuset-cpus "${arm_cpus[i]}"); fi
    id=$("${docker_cli[@]}" run --rm -d --network host "${gpu_args[@]}" --shm-size="${shm_gib}g" \
        --ulimit memlock=-1 --ulimit stack=67108864 ${cpus[@]+"${cpus[@]}"} \
        -e GPU_IDS="${gpu_groups[i]}" -e TP_SIZE="$tp" \
        -e MODEL=/model -e HF_HUB_OFFLINE=1 -e DYN_HTTP_HOST=127.0.0.1 -e DYN_HTTP_PORT="$base" \
        -e DYN_SYSTEM_PORT=$((base+1)) -e PORT_BASE=$((base+5)) -e RUN_DIR="/results/$label" \
        -e SPILL_POLICY="${modes[i]}" -e KVCR_TELEMETRY=1 \
        -e BLOCK_SIZE="$block_size" -e PREFILL_SLOTS="$prefill_slots" -e DECODE_SLOTS="$decode_slots" \
        -e PREFILL_HOST_BYTES="$prefill_host" -e DECODE_HOST_BYTES="$decode_host" -e MAX_MODEL_LEN="$max_len" \
        ${common_env[@]+"${common_env[@]}"} ${arm_env[@]+"${arm_env[@]}"} \
        -e TORCHINDUCTOR_COMPILE_THREADS=4 -e TORCHINDUCTOR_CACHE_DIR=/cache/inductor \
        -e TRITON_CACHE_DIR=/cache/triton -e VLLM_CACHE_ROOT=/cache/vllm -e CUDA_CACHE_PATH=/cache/cuda -e TMPDIR=/cache/tmp \
        -v "$cache:/cache" -v "$root:/results" -v "$model:/model:ro" \
        ${launcher_mount[@]+"${launcher_mount[@]}"} "$image" \
        bash -c 'exec bash "$0" >"/results/$1-serve.log" 2>&1' "$engine/serve.sh" "$label")
    containers+=("$id")
    # What this arm ran with, for the summary scripts.
    {
        printf 'ARM_MODE=%s\nARM_IMAGE=%s\nARM_GPUS=%s\nTP_SIZE=%s\nBLOCK_SIZE=%s\nPREFILL_SLOTS=%s\nDECODE_SLOTS=%s\n' \
            "${modes[i]}" "$image" "${gpu_groups[i]}" "$tp" "$block_size" "$prefill_slots" "$decode_slots"
        printf 'PREFILL_HOST_BYTES=%s\nDECODE_HOST_BYTES=%s\nMAX_MODEL_LEN=%s\nCONCURRENCY=%s\nTIME_SCALE=%s\n' \
            "$prefill_host" "$decode_host" "$max_len" "${CONCURRENCY:-32}" "${TIME_SCALE:-0}"
        for name in "${settings[@]}" GPU_KV_BYTES; do
            if [[ -n ${!name:-} ]]; then printf '%s=%s\n' "$name" "${!name}"; fi
        done
        for kv in ${kvs[@]+"${kvs[@]}"}; do printf '%s\n' "$kv"; done
    } | py -c '
import json, sys
env = dict(line.rstrip("\n").split("=", 1) for line in sys.stdin if "=" in line)
arm_env = sys.argv[2]
json.dump({"mode": env["ARM_MODE"], "image": env["ARM_IMAGE"], "gpus": env["ARM_GPUS"],
           "queue_frac": env.get("PREFILL_QUEUE_FRAC"), "arm_env": arm_env, "settings": env},
          open(sys.argv[1], "w"), indent=1)
' "/results/$label-launch.json" "${!var:-}"
    # The launcher writes its configuration first. If it stops before that, show why.
    for ((n=0; n<90; n++)); do
        [[ -f "$root/$label/decode-events.json" ]] && break
        [[ $("${docker_cli[@]}" inspect -f '{{.State.Running}}' "$id" 2>/dev/null) == true ]] || break
        sleep 1
    done
    if [[ ! -f "$root/$label/decode-events.json" ]] || \
        [[ $("${docker_cli[@]}" inspect -f '{{.State.Running}}' "$id" 2>/dev/null) != true ]]; then
        echo "Arm $label did not start. Last lines of $root/$label-serve.log:" >&2
        tail -n 20 "$root/$label-serve.log" >&2 || true
        exit 1
    fi
    "${docker_cli[@]}" exec "$id" chown -R "$(id -u):$(id -g)" "/results/$label" || true
    # The collectors read endpoints, topics and capacities from policy.json.
    py - "/results/$label/policy.json" "$((base+5))" "$block_size" "$prefill_slots" "$decode_slots" <<'PYPOLICY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
port_base, block_size, prefill_slots, decode_slots = map(int, sys.argv[2:])
pools = {
    role: {"events": f"tcp://127.0.0.1:{port_base + 2 + index}", "topic": f"kvcr-{role}",
           "control": f"tcp://127.0.0.1:{port_base + index}", "capacity_blocks": slots}
    for index, (role, slots) in enumerate((("prefill", prefill_slots), ("decode", decode_slots)))
}
path.write_text(json.dumps({"request_classifier": {"type": "kvcr-decode-spill",
    "parameters": {"block_size": block_size, **pools}}}, indent=2) + "\n")
PYPOLICY
done

all_ready() { local l; for l in "${labels[@]}"; do [[ -f "$root/$l/client-ready" ]] || return 1; done; }
measure() (
    set -euo pipefail
    i=$1
    label=${labels[i]}
    base=${ports[i]}
    r="$root/$label"       # on the host
    c="/results/$label"    # the same directory in the containers
    IFS=, read -ra g <<<"${gpu_groups[i]}"
    prefill_gpus=$(IFS=,; echo "${g[*]:0:tp}")
    decode_gpus=$(IFS=,; echo "${g[*]:tp:tp}")
    collectors=()
    stop_capture() {
        touch "$r/observer-stop" "$r/load-stop"
        for pid in "${collectors[@]}"; do wait "$pid" || true; done
    }
    trap stop_capture EXIT
    pyn "$bench/agentx/observe.py" "$c" --paired >"$r/observe.out" 2>&1 & collectors+=("$!")
    pyn "$bench/agentx/trace_keys.py" "$c" >"$r/keys.out" 2>&1 & collectors+=("$!")
    pyn "$bench/agentx/load.py" capture "$c/load.jsonl" --until "$c/load-stop" \
        --worker "prefill=$((base+2)):$prefill_gpus" --worker "decode=$((base+3)):$decode_gpus" >"$r/load.out" 2>&1 & collectors+=("$!")
    for ((n=0; n<startup; n++)); do
        check_observers
        if [[ -f "$r/key-map-ready" && -f "$r/observer-ready" ]] && \
            grep -Eaq 'Registered endpoint .*prefill\.generate' "$r/prefill.log" && \
            grep -Eaq 'Registered endpoint .*backend\.generate' "$r/decode.log" && \
            { [[ ${modes[i]} == off ]] || grep -aq 'installed linked request classifier' "$r/frontend.log"; } && \
            pyn -c 'import sys, urllib.request; sys.exit(0 if b"/model" in urllib.request.urlopen(sys.argv[1], timeout=5).read() else 1)' \
                "http://127.0.0.1:$base/v1/models" 2>/dev/null && \
            pyn "$bench/agentx/telemetry.py" capture "$c/before.json" --paired --base-port "$base" 2>"$r/preflight.err"; then
            touch "$r/decode-ready" "$r/client-ready"
            break
        fi
        if [[ $("${docker_cli[@]}" inspect -f '{{.State.Running}}' "${containers[i+1]}" 2>/dev/null) != true ]]; then
            echo "Arm $label stopped while starting; see $r/prefill.log, $r/decode.log and $r/frontend.log." >&2
            echo "Last lines of $r-serve.log:" >&2
            tail -n 20 "$r-serve.log" >&2 || true
            touch "$root/abort"
            exit 1
        fi
        [[ ! -e $root/abort ]] || exit 1
        sleep 1
    done
    if [[ ! -f $r/client-ready ]]; then
        echo "Arm $label was not ready within STARTUP_TIMEOUT ($startup s); see $r/prefill.log, $r/decode.log and $r/frontend.log" >&2
        touch "$root/abort"
        exit 1
    fi
    # Every arm starts its replay together.
    for ((n=0; n<startup; n++)); do
        check_observers
        all_ready && break
        [[ ! -e $root/abort ]] || exit 1
        sleep 1
    done
    all_ready || exit 1
    status=0
    pin=()
    if [[ -n ${client_cpus[i]:-} ]]; then pin=(taskset -c "${client_cpus[i]}"); fi
    "${docker_cli[@]}" exec "$side" ${pin[@]+"${pin[@]}"} python3 "$bench/agentx/replay.py" "$manifest" --model /model \
        --url "http://127.0.0.1:$base" --concurrency "${CONCURRENCY:-32}" --time-scale "${TIME_SCALE:-0}" \
        --output "$c/requests.jsonl" </dev/null >"$r/client.log" 2>&1 || status=$?
    touch "$r/load-stop"
    sleep 3
    touch "$r/observer-stop"
    for pid in "${collectors[@]}"; do wait "$pid" || true; done
    trap - EXIT
    pyn "$bench/agentx/telemetry.py" capture "$c/after.json" --paired --base-port "$base" || true
    pyn "$bench/agentx/telemetry.py" summarize "$c" "$c/requests.jsonl" --output "$c/telemetry.json" >"$r/telemetry.out" 2>&1 || true
    pyn "$bench/agentx/load.py" summarize "$c/load.jsonl" "$c/requests.jsonl" --run-dir "$c" \
        --output "$c/hardware.json" --timeline "$c/hardware-timeline.jsonl" >"$r/hardware.out" 2>&1 || true
    { grep -a 'kvcr-decode-spill' "$r/frontend.log" || true; } | sed 's/\x1b\[[0-9;]*m//g' >"$r/spill-hints.log"
    check_observers || true
    return "$status"
)
pids=()
for i in "${!labels[@]}"; do measure "$i" & pids+=("$!"); done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
# Files written from the helper container are root's; hand them to the caller.
"${docker_cli[@]}" exec "$side" chown -R "$(id -u):$(id -g)" /results >/dev/null 2>&1 || true
pyn "$bench/summarize_v2.py" /results || true
exit "$rc"
