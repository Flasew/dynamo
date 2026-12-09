#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Baseline, policy 1 and policy 2 for one model, then a table of the three.
#
#   bash compare.sh configs/glm-4-32b.env /models/glm-4-32b-0414 /data/results/glm
#
# CONFIG is a settings file (see configs/; copy one to change it). RESULTS_DIR is created.
# GPUS lists the GPUs to use (default 0,1,2,3,4,5,6,7). An arm needs 2 x TP_SIZE of them.
# Baseline and policy 1 run side by side when there are GPUs for two arms, unless SEQUENTIAL=1;
# policy 2 always runs on its own, because its decode worker gets a larger host tier.
set -euo pipefail
here=$(dirname "$(readlink -f "$0")")
# shellcheck disable=SC1091
if [[ -f $here/local.env ]]; then source "$here/local.env"; fi
config=${1:?pass a settings file from configs/}
model=${2:?pass the model directory}
out=${3:?pass a results directory to create}
# shellcheck disable=SC1090
source "$config"
: "${TP_SIZE:?the settings file must set TP_SIZE}" "${MANIFEST:?the settings file must set MANIFEST}"
: "${POLICY2_DECODE_HOST_BYTES:?the settings file must set POLICY2_DECODE_HOST_BYTES}"
: "${POLICY2_LOCAL_PREFILL_TOKENS:?the settings file must set POLICY2_LOCAL_PREFILL_TOKENS}"
export MODEL_DIR=$model
IFS=, read -ra gpus <<<"${GPUS:-0,1,2,3,4,5,6,7}"
per_arm=$((2*TP_SIZE))
((${#gpus[@]} >= per_arm)) || { echo "One arm needs $per_arm GPUs at TP_SIZE=$TP_SIZE" >&2; exit 2; }
mkdir -p "$(dirname "$out")"
mkdir "$out"
out=$(realpath "$out")
# One compilation cache for the whole comparison.
export CACHE_DIR=${CACHE_DIR:-$out/cache}

run() { # a results subdirectory, then the arms, which run side by side on one GPU group each
    local name=$1 groups=() i
    shift
    for ((i = 0; i < $#; i++)); do
        groups+=("$(IFS=,; echo "${gpus[*]:i*per_arm:per_arm}")")
    done
    mkdir "$out/$name"
    ARMS="$*" ARM_GPUS="${groups[*]}" bash "$here/run_arms.sh" "$MANIFEST" "$out/$name"
}

# Baseline and policy 1 share every setting.
export ARM_MODE_baseline=off ARM_MODE_policy1=spill
if ((${#gpus[@]} >= 2*per_arm)) && [[ ${SEQUENTIAL:-0} != 1 ]]; then
    run baseline-policy1 baseline policy1
else
    run baseline baseline
    run policy1 policy1
fi
# Policy 2 gives the decode worker a host tier that holds every session.
export DECODE_HOST_BYTES=$POLICY2_DECODE_HOST_BYTES ARM_MODE_policy2=readback
export ARM_ENV_policy2="LOCAL_PREFILL_TOKENS=$POLICY2_LOCAL_PREFILL_TOKENS"
run policy2 policy2

read -ra docker_cli <<<"${DOCKER:-docker}"
"${docker_cli[@]}" run --rm -v "$out:/results:ro" -v "$here:/bench:ro" \
    "${IMAGE:-dynamo-kvcr-spill-to-decode:v6}" bash -c 'python3 /bench/table.py /results/*/'
