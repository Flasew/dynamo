# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Shared by the three harness presets (harness-*.env). Not a preset: load.sh sources a preset,
# and the preset sources this file.
#
# A harness preset is move-invalidate-early.env with plugin parameters that listen to what an
# agent harness says in request headers (POLICIES.md, section 3). The preset says which of
# the harness's words it uses before it sources this file:
#   policy_harness_title  the policy's name
#   policy_harness_size   1: the next turn's size, read from the header NEXT_TURN_HEADER
#   policy_harness_move   1: an announced prompt whose next turn takes the prefill hop is
#                         moved, not copied, and a decode worker is told not to store the
#                         prompts of a session that is over
#
# Plain settings, beside those of move-invalidate-early.env:
#   ANNOUNCE_TTL_MS       how long an announced prompt is kept for the session's next turn,
#                         in milliseconds (default 300000). It has to follow the real gap
#                         between a session's turns: the time from the end of one turn to the
#                         arrival of the session's next request at the router, with whatever
#                         the client waits in between. An announcement that expires before
#                         that is gone when the turn comes, and the turn is served as with no
#                         announcement. One that lives much longer holds its place for a turn
#                         that never comes. No single number fits every load.
#   NEXT_TURN_HEADER      the header with the next turn's size (default
#                         x-claude-code-next-input-tokens). Read by the presets that use the
#                         size.
#   REUSE_LIMIT_HEADER    optional, for every harness preset: the name of a header in which
#                         the harness says how many leading tokens of a prompt a later request
#                         will start with, such as x-claude-code-reuse-prefix-tokens. The
#                         blocks beyond that limit are dropped from every pool once the
#                         request's own turn is over, and only the blocks below it are
#                         announced. Unset or empty: no limit is read.
#   WAITING_TTL_MS        as in move-invalidate-early.env, but 600000 in both queue orders.
# A header's name must be lower case and start with x-claude-code- or x-codex-: the plugin
# takes a name of these two families only, which are among the headers the frontend hands
# to a hint policy.

policy_header_name() { # the setting's name, the header's name
    [[ $2 =~ ^x-(claude-code|codex)-[a-z0-9-]+$ ]] ||
        policy_fail "$1 must be a header the frontend hands to a hint policy (lower case, x-claude-code-... or x-codex-...), not $2"
    case $2 in
        x-claude-code-session-id | x-claude-code-agent-id | x-claude-code-parent-agent-id | x-codex-parent-thread-id)
            policy_fail "$1 must not be a header the frontend reads the session from: $2"
            ;;
    esac
}

[[ ${ANNOUNCE_TTL_MS:-300000} =~ ^[1-9][0-9]*$ ]] ||
    policy_fail "ANNOUNCE_TTL_MS must be a positive number of milliseconds, not $ANNOUNCE_TTL_MS"
policy_harness=1
# announce_ttl_ms  keep the prompt of a request that says false for the session's next turn
# session_end      drop a session's blocks from every pool when a request says true
policy_extra_parameters=",\"announce_ttl_ms\":${ANNOUNCE_TTL_MS:-300000},\"session_end\":true"
if [[ $policy_harness_size == 1 ]]; then
    policy_next_turn_header=${NEXT_TURN_HEADER:-x-claude-code-next-input-tokens}
    policy_header_name NEXT_TURN_HEADER "$policy_next_turn_header"
    # next_turn_header  an announced prompt is sent to the prefill pool only when the next
    #                   turn's size is LOCAL_PREFILL_TOKENS or more
    policy_extra_parameters+=",\"next_turn_header\":\"$policy_next_turn_header\""
fi
if [[ $policy_harness_move == 1 ]]; then
    # announce_moves  send such a prompt with kv.move, not as a copy
    # no_retain       tell the decode worker not to store the prompts of an ended session
    policy_extra_parameters+=',"announce_moves":true,"no_retain":true'
fi
if [[ -n ${REUSE_LIMIT_HEADER:-} ]]; then
    policy_reuse_limit_header=$REUSE_LIMIT_HEADER
    policy_header_name REUSE_LIMIT_HEADER "$policy_reuse_limit_header"
    [[ $policy_reuse_limit_header != "$policy_next_turn_header" ]] ||
        policy_fail "REUSE_LIMIT_HEADER and NEXT_TURN_HEADER must be two headers, not both $REUSE_LIMIT_HEADER"
    # reuse_limit_header  drop the blocks of a prompt beyond the limit, announce only the rest
    policy_extra_parameters+=",\"reuse_limit_header\":\"$policy_reuse_limit_header\""
fi
WAITING_TTL_MS=${WAITING_TTL_MS:-600000}
# shellcheck disable=SC1091
source "$policy_dir/move-invalidate-early.env"
policy_title=$policy_harness_title
if [[ -n $policy_reuse_limit_header ]]; then
    policy_title+=", and the reuse limit"
fi
