#!/usr/bin/env bash
# Run one or more arms of the spill-to-decode example side by side, each one prefill + one decode
# worker in its own container on its own GPU group, replaying the same AgentX manifest.
# Derived from codex's agentx/run_pair.sh; uses its replay/telemetry/load collectors unchanged.
#
#   MODEL_DIR=/raid/models/llama-3.1-8b ARMS="off spill" ARM_GPUS="0,1,2,3 4,5,6,7" \
#     run_arms.sh MANIFEST RESULTS_DIR
#
# ARMS         labels, one per arm. A label's mode is ARM_MODE_<label> or, if unset, the label.
# ARM_GPUS     one comma-separated GPU group per arm: prefill's TP_SIZE GPUs, then decode's.
# ARM_ENV_<label>  extra "K=V K=V" container environment for that arm only (no spaces in values).
# Common launcher settings come from the environment (see the list below).
set -euo pipefail
scripts=${HARNESS_DIR:-/raid/wafrank/dynamo-decode-poc/examples/backends/vllm/deploy/kvcr/decode-spill/agentx}
launcher=${LAUNCHER_DIR:-/raid/wafrank/dynamo-decode-claude/examples/backends/vllm/deploy/kvcr/spill-to-decode}
manifest=$(realpath "${1:?pass a manifest}")
root=$(realpath "${2:?pass an existing results directory}")
model=$(realpath "${MODEL_DIR:?set MODEL_DIR}")
docker_cli=(sudo -n docker -H "${DOCKER_HOST:-unix:///tmp/kvcr-dgx/docker.sock}")
image=${IMAGE:-dynamo-kvcr:spill-to-decode-claude}
python=${PYTHON:-/tmp/kvcr-dgx/venv/bin/python}
read -ra labels <<<"${ARMS:?set ARMS}"
read -ra gpu_groups <<<"${ARM_GPUS:?set ARM_GPUS}"
((${#labels[@]} == ${#gpu_groups[@]})) || { echo "ARMS and ARM_GPUS differ in length" >&2; exit 2; }
tp=${TP_SIZE:-2}
prefill_host=${PREFILL_HOST_BYTES:-34359738368}
decode_host=${DECODE_HOST_BYTES:-34359738368}
block_size=${BLOCK_SIZE:-256}
prefill_slots=${PREFILL_SLOTS:-1024}
decode_slots=${DECODE_SLOTS:-8192}
max_len=${MAX_MODEL_LEN:-131072}
gib=$((1024*1024*1024))
shm_gib=$(((prefill_host + decode_host + gib - 1)/gib + 16))
port_base=${PAIR_PORT_BASE:-29900}
server_cpu_sets=("16-31,48-63,144-159,176-191" "80-95,112-127,208-223,240-255")
client_cpu_sets=("0-7" "96-103")
if ((${#labels[@]} == 1)); then server_cpu_sets=("16-63,80-127,144-191,208-255"); fi
modes=(); ports=()
for i in "${!labels[@]}"; do
    var="ARM_MODE_${labels[i]//-/_}"
    modes+=("${!var:-${labels[i]}}")
    ports+=("$((port_base + 40*i))")
done
# A previous run's workers can still hold their sockets.
"$python" - "${ports[@]}" <<'PYPORTS'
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
        if [[ ${modes[i]} != off && -f "$log" ]] && rg -q "$observer_failure" "$log"; then
            echo "Inventory observer problem in ${labels[i]}: $(rg "$observer_failure" "$log" | head -1)" >&2
            return 1
        fi
    done
}
engine=/opt/decode-spill/examples/backends/vllm/deploy/kvcr/spill-to-decode
for label in "${labels[@]}"; do [[ ! -e "$root/$label" ]] || { echo "Run directory exists: $label" >&2; exit 1; }; done
containers=()
cleanup() {
    if ((${#containers[@]})); then
        "${docker_cli[@]}" stop -t 30 "${containers[@]}" >/dev/null 2>&1 || true
    fi
}
trap cleanup EXIT
cp "$launcher/serve.sh" "$launcher/configure.py" "$root/"
common_env=()
for name in SPILL_PARAMETERS PREFILL_QUEUE_FRAC DECODE_SELF_OFFLOAD KVCR_OPERATION_TIMEOUT_MS KVCR_ABANDON_TIMEOUT_MS PREFILL_GPU_KV_BYTES DECODE_GPU_KV_BYTES EXTRA_VLLM_ARGS; do
    if [[ -n ${!name:-} ]]; then common_env+=(-e "$name=${!name}"); fi
done
kv_bytes_env=()
if [[ -n ${GPU_KV_BYTES:-} ]]; then kv_bytes_env=(-e "_PROFILE_OVERRIDE_VLLM_KV_CACHE_BYTES=$GPU_KV_BYTES"); fi
for i in "${!labels[@]}"; do
    label=${labels[i]}
    base=${ports[i]}
    cache="${CACHE_DIR:-$root/cache}/$i"
    mkdir -p "$cache/tmp"
    arm_env=()
    var="ARM_ENV_${label//-/_}"
    for kv in ${!var:-}; do arm_env+=(-e "$kv"); done
    id=$("${docker_cli[@]}" run --rm -d --network host --runtime=nvidia --shm-size="${shm_gib}g" \
        --ulimit memlock=-1 --ulimit stack=67108864 --cpuset-cpus "${server_cpu_sets[i]}" \
        -e NVIDIA_VISIBLE_DEVICES=all -e GPU_IDS="${gpu_groups[i]}" -e TP_SIZE="$tp" \
        -e MODEL=/model -e HF_HUB_OFFLINE=1 -e DYN_HTTP_HOST=127.0.0.1 -e DYN_HTTP_PORT="$base" \
        -e DYN_SYSTEM_PORT=$((base+1)) -e PORT_BASE=$((base+5)) -e RUN_DIR="/results/$label" \
        -e SPILL_POLICY="${modes[i]}" -e KVCR_TELEMETRY=1 \
        -e BLOCK_SIZE="$block_size" -e PREFILL_SLOTS="$prefill_slots" -e DECODE_SLOTS="$decode_slots" \
        -e PREFILL_HOST_BYTES="$prefill_host" -e DECODE_HOST_BYTES="$decode_host" -e MAX_MODEL_LEN="$max_len" \
        -e ENFORCE_EAGER=0 ${kv_bytes_env[@]+"${kv_bytes_env[@]}"} \
        ${common_env[@]+"${common_env[@]}"} ${arm_env[@]+"${arm_env[@]}"} \
        -e UCX_TLS=tcp,sm,self,cuda_copy,cuda_ipc -e UCX_LOG_LEVEL=info -e UCX_PROTO_INFO=y \
        -e TORCHINDUCTOR_COMPILE_THREADS=4 -e TORCHINDUCTOR_CACHE_DIR=/cache/inductor \
        -e TRITON_CACHE_DIR=/cache/triton -e VLLM_CACHE_ROOT=/cache/vllm -e CUDA_CACHE_PATH=/cache/cuda -e TMPDIR=/cache/tmp \
        -v "$cache:/cache" -v "$root:/results" -v "$root/serve.sh:$engine/serve.sh:ro" -v "$root/configure.py:$engine/configure.py:ro" \
        -v "$model:/model:ro" "$image" bash "$engine/serve.sh")
    containers+=("$id")
    ARM_LABEL="$label" ARM_CONTAINER="$id" ARM_IMAGE="$image" ARM_GPU_GROUP="${gpu_groups[i]}" ARM_MODE="${modes[i]}" \
    ARM_EXTRA="${!var:-}" ARM_TP="$tp" ARM_BLOCK="$block_size" ARM_PSLOTS="$prefill_slots" ARM_DSLOTS="$decode_slots" \
    ARM_PHOST="$prefill_host" ARM_DHOST="$decode_host" ARM_MAXLEN="$max_len" "$python" - "$root/$label-launch.json" <<'PYLAUNCH'
import json, os, sys
e = os.environ
extra = dict(kv.split("=", 1) for kv in e.get("ARM_EXTRA", "").split() if "=" in kv)
common = {k: e[k] for k in ("SPILL_PARAMETERS", "PREFILL_QUEUE_FRAC", "DECODE_SELF_OFFLOAD", "KVCR_OPERATION_TIMEOUT_MS",
                            "KVCR_ABANDON_TIMEOUT_MS", "PREFILL_GPU_KV_BYTES", "DECODE_GPU_KV_BYTES", "GPU_KV_BYTES",
                            "CONCURRENCY", "TIME_SCALE") if e.get(k)}
merged = {**common, **extra}
json.dump(dict(container=e["ARM_CONTAINER"], image=e["ARM_IMAGE"], gpus=e["ARM_GPU_GROUP"], mode=e["ARM_MODE"],
               tp=int(e["ARM_TP"]), block_size=int(e["ARM_BLOCK"]), prefill_slots=int(e["ARM_PSLOTS"]),
               decode_slots=int(e["ARM_DSLOTS"]), prefill_host_bytes=int(e["ARM_PHOST"]), decode_host_bytes=int(e["ARM_DHOST"]),
               max_model_len=int(e["ARM_MAXLEN"]), queue_frac=merged.get("PREFILL_QUEUE_FRAC"),
               self_offload=merged.get("DECODE_SELF_OFFLOAD", "1"), arm_env=e.get("ARM_EXTRA", ""), settings=merged),
          open(sys.argv[1], "w"), indent=1)
PYLAUNCH
    for ((n=0; n<90; n++)); do [[ -f "$root/$label/decode-events.json" ]] && break; sleep 1; done
    [[ -f "$root/$label/decode-events.json" ]]
    "${docker_cli[@]}" exec "$id" chown "$(id -u):$(id -g)" "/results/$label"
    # codex's collectors read endpoints, topics and capacities from policy.json in its schema.
    "$python" - "$root/$label/policy.json" "$((base+5))" "$block_size" "$prefill_slots" "$decode_slots" <<'PYPOLICY'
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
    r="$root/$label"
    IFS=, read -ra g <<<"${gpu_groups[i]}"
    prefill_gpus=$(IFS=,; echo "${g[*]:0:tp}")
    decode_gpus=$(IFS=,; echo "${g[*]:tp:tp}")
    collectors=()
    stop_capture() {
        touch "$r/observer-stop" "$r/load-stop"
        for pid in "${collectors[@]}"; do wait "$pid" || true; done
    }
    trap stop_capture EXIT
    "$python" "$scripts/observe.py" "$r" --paired >"$r/observe.out" 2>&1 & collectors+=("$!")
    "$python" "$scripts/trace_keys.py" "$r" >"$r/keys.out" 2>&1 & collectors+=("$!")
    "$python" "$scripts/load.py" capture "$r/load.jsonl" --until "$r/load-stop" \
        --worker "prefill=$((base+2)):$prefill_gpus" --worker "decode=$((base+3)):$decode_gpus" >"$r/load.out" 2>&1 & collectors+=("$!")
    for ((n=0; n<${STARTUP_TIMEOUT:-1800}; n++)); do
        check_observers
        if [[ -f "$r/key-map-ready" && -f "$r/observer-ready" ]] && \
            rg -q 'Registered endpoint .*prefill\.generate' "$r/prefill.log" && \
            rg -q 'Registered endpoint .*backend\.generate' "$r/decode.log" && \
            { [[ ${modes[i]} == off ]] || rg -q 'installed linked request classifier' "$r/frontend.log"; } && \
            curl -fsS "http://127.0.0.1:$base/v1/models" 2>/dev/null | rg -q '"/model"' && \
            "$python" "$scripts/telemetry.py" capture "$r/before.json" --paired --base-port "$base" 2>"$r/preflight.err"; then
            touch "$r/decode-ready" "$r/client-ready"
            break
        fi
        [[ $("${docker_cli[@]}" inspect -f '{{.State.Running}}' "${containers[i]}" 2>/dev/null) == true ]]
        sleep 1
    done
    for ((n=0; n<${STARTUP_TIMEOUT:-1800}; n++)); do
        check_observers
        all_ready && break
        sleep 1
    done
    all_ready
    status=0
    taskset -c "${client_cpu_sets[i]}" "$python" "$scripts/replay.py" "$manifest" --model /model \
        --url "http://127.0.0.1:$base" --concurrency "${CONCURRENCY:-32}" --time-scale "${TIME_SCALE:-0}" \
        --output "$r/requests.jsonl" >"$r/client.log" 2>&1 || status=$?
    touch "$r/load-stop"
    sleep 3
    touch "$r/observer-stop"
    for pid in "${collectors[@]}"; do wait "$pid" || true; done
    trap - EXIT
    "$python" "$scripts/telemetry.py" capture "$r/after.json" --paired --base-port "$base" || true
    "$python" "$scripts/telemetry.py" summarize "$r" "$r/requests.jsonl" --output "$r/telemetry.json" >"$r/telemetry.out" 2>&1 || true
    "$python" "$scripts/load.py" summarize "$r/load.jsonl" "$r/requests.jsonl" --run-dir "$r" \
        --output "$r/hardware.json" --timeline "$r/hardware-timeline.jsonl" >"$r/hardware.out" 2>&1 || true
    { rg -a 'kvcr-decode-spill' "$r/frontend.log" || true; } | sed 's/\x1b\[[0-9;]*m//g' >"$r/spill-hints.log"
    check_observers || true
    return "$status"
)
pids=()
for i in "${!labels[@]}"; do measure "$i" & pids+=("$!"); done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
exit "$rc"
