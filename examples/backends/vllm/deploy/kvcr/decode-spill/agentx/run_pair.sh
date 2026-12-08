#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Run the fixed-work comparison on the eight-GPU test host. Each arm gets 1P1D at TP2.
set -euo pipefail
scripts=$(cd "$(dirname "$0")" && pwd)
manifest=$(realpath "${1:?pass a generated manifest}")
root=$(realpath "${2:?pass an existing empty results directory}")
model=$(realpath "${MODEL_DIR:?set MODEL_DIR to the Llama 3.1 8B checkpoint}")
docker_cli=(docker)
if [[ ${DOCKER_USE_SUDO:-0} == 1 ]]; then
    docker_cli=(sudo -n docker -H "${DOCKER_HOST:?set DOCKER_HOST for the dedicated daemon}")
fi
image=${IMAGE:-dynamo-kvcr:decode-spill-reuse}
python=${PYTHON:-python3}
# Two independent primary host regions live in this container's /dev/shm.
primary_bytes=${CPU_OFFLOAD_BYTES:-4294967296}
gib=$((1024*1024*1024))
shm_gib=$(((2*primary_bytes + gib - 1)/gib + 16))
if ((shm_gib < 32)); then shm_gib=32; fi
labels=(control policy)
modes=("${CONTROL_POLICY:-off}" "${TREATMENT_POLICY:-on}")
if [[ ${CROSSOVER:-0} == 1 ]]; then labels=(policy control); modes=("${TREATMENT_POLICY:-on}" "${CONTROL_POLICY:-off}"); fi
gpus=(0,1,2,3 4,5,6,7)
server_cpus=("${SERVER_CPUS_0:-16-31,48-63,144-159,176-191}" "${SERVER_CPUS_1:-80-95,112-127,208-223,240-255}")
client_cpus=("${CLIENT_CPUS_0:-0-7}" "${CLIENT_CPUS_1:-96-103}")
port_base=${PAIR_PORT_BASE:-29900}
ports=("$port_base" "$((port_base+40))")
# The prior frontend can exit before its two workers have closed their PUB sockets.
# Check the worker and KVCR ports as well as the HTTP frontends before a new run.
"$python" - "${ports[@]}" <<'PYPORTS'
import socket
import sys
import time
from contextlib import ExitStack

ports = [int(base) + offset for base in sys.argv[1:] for offset in range(11)]
for attempt in range(60):
    try:
        with ExitStack() as stack:
            for port in ports:
                sock = stack.enter_context(socket.socket())
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", port))
        break
    except OSError:
        if attempt == 59:
            raise
        time.sleep(1)
PYPORTS
check_observers() {
    local group_index log
    for group_index in 0 1; do
        log="$root/${labels[group_index]}/frontend.log"
        if [[ ${modes[group_index]} != off && -f "$log" ]] && rg -q 'disabling decode spill after inventory failure' "$log"; then
            echo "Inventory observer failed in ${labels[group_index]}. See $log" >&2
            return 1
        fi
    done
}
engine=/opt/decode-spill/examples/backends/vllm/deploy/kvcr/decode-spill
adapter=/usr/local/lib/python3.12/dist-packages/vllm/v1/kv_offload/tiering/kvcr/manager.py
for label in "${labels[@]}"; do [[ ! -e "$root/$label" ]] || { echo "Run directory already exists: $label" >&2; exit 1; }; done
# Only containers created by this run are stopped.
containers=()
cleanup() {
    if ((${#containers[@]})); then
        "${docker_cli[@]}" stop -t 30 "${containers[@]}" >/dev/null || true
    fi
}
trap cleanup EXIT
"${docker_cli[@]}" run --rm --entrypoint cat "$image" "$adapter" >"$root/stock-manager.py"
if rg -q '_vllm_metric_name\(UNSERVED_BLOCKS_METRIC\)' "$root/stock-manager.py"; then
    cp "$root/stock-manager.py" "$root/patched-manager.py"
else
    patch --quiet -o "$root/patched-manager.py" "$root/stock-manager.py" <"$scripts/vllm-telemetry.patch"
fi
cp "$scripts/../serve.sh" "$scripts/../configure.py" "$root/"
for group in 0 1; do
    label=${labels[group]}
    base=${ports[group]}
    cache="${CACHE_DIR:-$root/cache}/$group"
    mkdir -p "$cache/tmp"
    id=$("${docker_cli[@]}" run --rm -d --network host --runtime=nvidia --shm-size="${shm_gib}g" \
        --ulimit memlock=-1 --ulimit stack=67108864 --cpuset-cpus "${server_cpus[group]}" \
        -e NVIDIA_VISIBLE_DEVICES=all -e GPU_IDS="${gpus[group]}" -e TP_SIZE=2 \
        -e MODEL=/model -e HF_HUB_OFFLINE=1 -e DYN_HTTP_HOST=127.0.0.1 -e DYN_HTTP_PORT="$base" \
        -e DYN_SYSTEM_PORT=$((base+1)) -e PORT_BASE=$((base+5)) -e RUN_DIR="/results/$label" \
        -e MOVE_POLICY="${modes[group]}" -e MIN_READBACK_TOKENS="${MIN_READBACK_TOKENS:-2816}" \
        -e BLOCK_SIZE=256 -e PREFILL_SLOTS="${PREFILL_SLOTS:-512}" -e DECODE_SLOTS="${DECODE_SLOTS:-1024}" \
        -e CPU_OFFLOAD_BYTES="$primary_bytes" -e MAX_MODEL_LEN=131072 \
        -e _PROFILE_OVERRIDE_VLLM_KV_CACHE_BYTES=51539607552 -e ENFORCE_EAGER=0 -e STARTUP_TIMEOUT=1200 \
        -e DYN_VLLM_KVCR_DECODE_HANDOFF_ONLY="${DYN_VLLM_KVCR_DECODE_HANDOFF_ONLY:-1}" \
        -e UCX_TLS=tcp,sm,self,cuda_copy,cuda_ipc -e UCX_LOG_LEVEL=info -e UCX_PROTO_INFO=y \
        -e TORCHINDUCTOR_COMPILE_THREADS=4 -e TORCHINDUCTOR_CACHE_DIR=/cache/inductor \
        -e TRITON_CACHE_DIR=/cache/triton -e VLLM_CACHE_ROOT=/cache/vllm -e CUDA_CACHE_PATH=/cache/cuda -e TMPDIR=/cache/tmp \
        -v "$cache:/cache" -v "$root:/results" -v "$root/serve.sh:$engine/serve.sh:ro" -v "$root/configure.py:$engine/configure.py:ro" \
        -v "$root/patched-manager.py:$adapter:ro" -v "$model:/model:ro" "$image" bash "$engine/serve.sh")
    containers+=("$id")
    image_id=$("${docker_cli[@]}" inspect -f '{{.Image}}' "$id")
    "$python" - "$root/$label-launch.json" "$id" "$image" "$image_id" "${gpus[group]}" "${modes[group]}" "$primary_bytes" "${DECODE_SLOTS:-1024}" "$shm_gib" <<'PYCONFIG'
import json
import sys
from pathlib import Path
path, container, image, image_id, gpus, mode, primary, slots, shm = sys.argv[1:]
Path(path).write_text(json.dumps(dict(container=container, image=image, image_id=image_id, gpus=gpus, mode=mode,
    primary_bytes=int(primary), decode_blocks=int(slots), shm_GiB=int(shm)), indent=2) + "\n")
PYCONFIG
    for ((i=0; i<60; i++)); do [[ -f "$root/$label/policy.json" ]] && break; sleep 1; done
    "${docker_cli[@]}" exec "$id" chown "$(id -u):$(id -g)" "/results/$label"
done
measure() (
    set -euo pipefail
    group=$1
    label=${labels[group]}
    base=${ports[group]}
    r="$root/$label"
    first_gpu=$((4*group))
    collectors=()
    stop_capture() {
        touch "$r/observer-stop" "$r/load-stop"
        for pid in "${collectors[@]}"; do wait "$pid" || true; done
    }
    trap stop_capture EXIT
    "$python" "$scripts/observe.py" "$r" --paired >"$r/observe.out" 2>&1 & collectors+=("$!")
    "$python" "$scripts/trace_keys.py" "$r" >"$r/keys.out" 2>&1 & collectors+=("$!")
    "$python" "$scripts/load.py" capture "$r/load.jsonl" --until "$r/load-stop" \
        --worker "prefill=$((base+2)):$first_gpu,$((first_gpu+1))" \
        --worker "decode=$((base+3)):$((first_gpu+2)),$((first_gpu+3))" >"$r/load.out" 2>&1 & collectors+=("$!")
    for ((i=0; i<1200; i++)); do
        check_observers
        if [[ -f "$r/decode-ready" && -f "$r/key-map-ready" && -f "$r/observer-ready" ]] && \
            rg -q 'Registered endpoint .*prefill\.generate' "$r/prefill.log" && \
            "$python" "$scripts/telemetry.py" capture "$r/before.json" --paired --base-port "$base" 2>"$r/preflight.err"; then
            touch "$r/client-ready"
            break
        fi
        [[ $("${docker_cli[@]}" inspect -f '{{.State.Running}}' "${containers[group]}") == true ]]
        sleep 1
    done
    for ((i=0; i<1200; i++)); do
        check_observers
        [[ -f "$root/control/client-ready" && -f "$root/policy/client-ready" ]] && break
        sleep 1
    done
    [[ -f "$root/control/client-ready" && -f "$root/policy/client-ready" ]]
    status=0
    taskset -c "${client_cpus[group]}" "$python" "$scripts/replay.py" "$manifest" --model /model \
        --url "http://127.0.0.1:$base" --concurrency 32 --time-scale "${TIME_SCALE:-0}" \
        --output "$r/requests.jsonl" >"$r/client.log" 2>&1 || status=$?
    touch "$r/load-stop"
    sleep 3
    touch "$r/observer-stop"
    for pid in "${collectors[@]}"; do wait "$pid"; done
    trap - EXIT
    "$python" "$scripts/telemetry.py" capture "$r/after.json" --paired --base-port "$base"
    "$python" "$scripts/telemetry.py" summarize "$r" "$r/requests.jsonl" --output "$r/telemetry.json" >"$r/telemetry.out"
    "$python" "$scripts/load.py" summarize "$r/load.jsonl" "$r/requests.jsonl" --run-dir "$r" \
        --output "$r/hardware.json" --timeline "$r/hardware-timeline.jsonl" >"$r/hardware.out"
    check_observers
    return "$status"
)
measure 0 & first=$!
measure 1 & second=$!
rc=0
wait "$first" || rc=$?
wait "$second" || rc=$?
exit "$rc"
