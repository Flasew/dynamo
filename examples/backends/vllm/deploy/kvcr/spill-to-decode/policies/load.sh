# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Load one policy preset: POLICY=<name> names the file <name>.env in this directory.
# serve.sh sources this file when POLICY is set, and bench/compare-policies.sh sources it to
# work out each policy's settings before it starts a container. POLICIES.md is the guide.
#
#   docker run ... -e POLICY=fetch -e MEM_PER_WORKER_GIB=40 -e LOCAL_PREFILL_TOKENS=4332 ...
#
# A preset is a list of launcher settings: the variables serve.sh and configure.py read.
#   preset NAME VALUE    sets NAME unless the caller gave it a value. What the caller sets
#                        always wins, and a line on stderr says when that replaces a value.
#   required NAME WHY    stops when the caller did not give NAME: a preset cannot choose it.
#   caller_queue         sets the router's prefill queue as the caller asked for it (below).
#
# Every preset reads these plain settings:
#   MEM_PER_WORKER_GIB    host memory each worker may use for KV outside its GPU, in GiB.
#                         Each preset says how it divides it.
#   LOCAL_PREFILL_TOKENS  a turn that leaves its decode worker fewer tokens than this to
#                         compute is prefilled there, with no prefill hop. About what the
#                         worker computes in half a second: its prefill rate in tokens per
#                         second x 0.5.
# and all but no-hints-shortest-first-held read the queue settings:
#   QUEUE_ORDER           arrival (default): first come, first served. shortest-first: the
#                         request with the fewest tokens to compute goes first.
#   QUEUE_HOLD_FRAC       (default 60) the router gives a prefill worker new requests while
#                         the prompts in their prefill hop there are below this many times the
#                         engine's batched-token budget, and holds the others in its own
#                         queue. The order applies to the held requests only, so a low value
#                         (5) gives it more to act on.
# The harness presets (harness-*.env) also read what policies/harness.sh describes:
# ANNOUNCE_TTL_MS, NEXT_TURN_HEADER and REUSE_LIMIT_HEADER. hold-on-announcement.env reads
# ANNOUNCE_TTL_MS, ANNOUNCE_TTL_AUTO, ANNOUNCE_ROOM and ANNOUNCE_HOST_BLOCKS, and says what
# they mean there.
#
# What the preset resolves to is printed on stderr, one launcher setting per line, and for a
# preset that listens to a harness the request headers its plugin listens to.

policy_dir=$(dirname "${BASH_SOURCE[0]}")
GIB=$((1024 * 1024 * 1024))
# The launcher settings the preset decided or required, in the order it named them.
policy_settings=()

policy_fail() {
    echo "POLICY=${POLICY:-}: $*" >&2
    exit 2
}

preset() {
    local name=$1 value=$2
    if [[ -z ${!name:-} ]]; then
        export "$name=$value"
    elif [[ ${!name} != "$value" ]]; then
        echo "POLICY=$POLICY: $name=${!name} from the caller replaces the preset's $value" >&2
    fi
    policy_settings+=("$name")
}

required() {
    [[ -n ${!1:-} ]] || policy_fail "set $1: $2"
}

caller_queue() {
    case ${QUEUE_ORDER:-arrival} in
        arrival) preset QUEUE_POLICY fcfs ;;
        shortest-first) preset QUEUE_POLICY wspt ;;
        *) policy_fail "QUEUE_ORDER must be arrival or shortest-first, not $QUEUE_ORDER" ;;
    esac
    [[ ${QUEUE_HOLD_FRAC:-60} =~ ^[0-9]+(\.[0-9]+)?$ ]] ||
        policy_fail "QUEUE_HOLD_FRAC must be a number, not $QUEUE_HOLD_FRAC"
    preset PREFILL_QUEUE_FRAC "${QUEUE_HOLD_FRAC:-60}"
}

if [[ ! ${POLICY:-} =~ ^[a-z0-9-]+$ || ! -f $policy_dir/$POLICY.env ]]; then
    policy_known=
    for policy_file in "$policy_dir"/*.env; do
        policy_known+=" $(basename "$policy_file" .env)"
    done
    policy_fail "no such policy. The presets are:$policy_known"
fi

required MEM_PER_WORKER_GIB "host memory each worker may use for KV outside its GPU, in GiB"
[[ $MEM_PER_WORKER_GIB =~ ^[1-9][0-9]*$ ]] ||
    policy_fail "MEM_PER_WORKER_GIB must be a whole number of GiB, not $MEM_PER_WORKER_GIB"
required LOCAL_PREFILL_TOKENS "the tokens a decode worker may compute for a turn it prefills itself (its prefill rate in tokens per second x 0.5)"
export LOCAL_PREFILL_TOKENS
policy_settings+=(LOCAL_PREFILL_TOKENS)
# Tokens per KV block. The block counts in the presets (pool headroom, blocks in flight, store
# admission) are meant for this size.
preset BLOCK_SIZE 256

policy_title=
policy_needs_direct_kvcr=0
# Plugin parameters a preset adds to those of move-invalidate-early.env, as JSON members with
# a leading comma. Set here so that nothing of that name comes in from the environment.
policy_extra_parameters=
# What a harness preset's plugin listens to. A harness, or a benchmark client that stands in
# for one, has to send these headers: 1 for x-dynamo-session-final, and the names of the
# headers for the next turn's size and for the reuse limit, empty when the preset reads none.
policy_harness=0
policy_next_turn_header=
policy_reuse_limit_header=
# shellcheck disable=SC1090
source "$policy_dir/$POLICY.env"

# A script that only works out the settings (POLICY_RESOLVE_ONLY=1) prints them itself, and the
# KVCR below is not its own but the container's.
if [[ ${POLICY_RESOLVE_ONLY:-0} == 1 ]]; then
    return 0
fi
{
    echo "POLICY=$POLICY: $policy_title, $MEM_PER_WORKER_GIB GiB of host memory per worker"
    for policy_name in "${policy_settings[@]}"; do
        echo "  $policy_name=${!policy_name}"
    done
    if [[ $policy_harness == 1 ]]; then
        echo "  The plugin listens to these request headers, which the harness sends beside x-dynamo-session-id:"
        echo "    x-dynamo-session-final: false (a later request will start with this prompt) or true (this stream is over)"
        [[ -z $policy_next_turn_header ]] ||
            echo "    $policy_next_turn_header: the new input tokens of the session's next request"
        [[ -z $policy_reuse_limit_header ]] ||
            echo "    $policy_reuse_limit_header: a later request will start with only the first N tokens of this prompt"
    fi
} >&2

# A preset whose moves and invalidations go straight to KVCR needs a KVCR that takes them
# there. One that does not drops them unseen, so say it before anything starts. The check only
# imports KVCR, with no GPU visible to it.
if [[ $policy_needs_direct_kvcr == 1 ]]; then
    CUDA_VISIBLE_DEVICES='' python3 -c 'import sys, kvcr.hints.dispatcher as d; sys.exit(not hasattr(d.HintDispatcher, "submit_raw"))' 2>/dev/null ||
        echo "POLICY=$POLICY: WARNING: the KVCR that Python imports here (PYTHONPATH=${PYTHONPATH:-}) does not take kv.move and kv.invalidate on its control endpoint. This policy needs KVCR at pull request 196; another KVCR drops the moves unseen." >&2
fi
