# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run inference directly on one worker, including before a spare decode gets traffic."""

import asyncio
import os

from dynamo.common.backend.health_check import HEALTH_CHECK_KEY
from dynamo.runtime import DistributedRuntime


async def probe_worker(component, tokens):
    # A local canary runs inference on one worker without a NIXL handoff.
    runtime = DistributedRuntime(
        asyncio.get_running_loop(), "file", "tcp", event_plane="zmq"
    )
    try:
        client = await runtime.endpoint(f"dynamo.{component}.generate").client()
        await client.wait_for_instances()
        (worker,) = client.instance_ids()
        request = {
            HEALTH_CHECK_KEY: True,
            "token_ids": tokens,
            "sampling_options": {"temperature": 0},
            "stop_conditions": {"max_tokens": 1},
        }
        stream = await client.direct(request, worker, annotated=False)
        output = []
        cached_tokens = None
        async for reply in stream:
            output.extend(reply.get("token_ids", []))
            usage = reply.get("completion_usage") or {}
            details = usage.get("prompt_tokens_details") or {}
            if "cached_tokens" in details:
                cached_tokens = details["cached_tokens"]
        if len(output) != 1:
            raise RuntimeError(f"{component} probe returned {output}")
        return worker, output, cached_tokens
    finally:
        runtime.shutdown()


if __name__ == "__main__":
    tokens = [1] * (int(os.environ["BLOCK_SIZE"]) + 1)
    worker_id, _, _ = asyncio.run(probe_worker("backend", tokens))
    print(f"Primed decode worker {worker_id}", flush=True)
