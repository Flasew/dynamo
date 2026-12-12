<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Which KV transport works on this machine

Workers copy KV to each other with NIXL over UCX. The serving image's default transport list
(`UCX_TLS=tcp,sm,self,cuda_copy,cuda_ipc`) has no RDMA in it: between two workers on one host
the kernel copies the bytes. RDMA can copy faster, but not every adapter carries a transfer
between two processes of the same host, and on some machines UCX's own choice never
completes. This probe tells which settings work, before any worker is started with them.

Two files, kept in one directory: `rdma_probe.py` and `nixl_bench.py`.

Run it where the workers run, that is inside the serving container, started the way the
workers will be started. It needs the Python that has the `nixl` package, which the image has
(`../../POLICIES.md`, section 5, says what the image named below is). It needs no GPU:

```bash
docker run --rm --network host --device /dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1 \
    -v "$PWD/bench:/bench:ro" dynamo-kvcr-hint-policies:v1 python3 /bench/transport-probe/rdma_probe.py
```

It copies 1 GiB between two processes a few times, changes nothing on the machine, and prints

1. the copy rate with the settings as they are now,
2. the copy rate with UCX left to its own choice (`UCX_TLS=all`),
3. for every active RDMA adapter the container can see, whether a transfer through it
   completes. A setting that never completes is stopped after 60 seconds and shown as `hangs`,
4. the two settings to use for every worker (`UCX_TLS`, `UCX_NET_DEVICES`), or the advice to
   leave things as they are.

Without `--device /dev/infiniband`, `--cap-add IPC_LOCK` and an unlimited memlock limit the
container cannot use RDMA at all, and the probe reports that no RDMA device is visible. It
takes one to ten minutes, depending on how many adapters hang. `PROBE_TIMEOUT_S` changes the
60 seconds, `PROBE_UCX_TLS` the transport list tried with each adapter.

`../../POLICIES.md`, section "KV transport", says how to give the result to the workers.
