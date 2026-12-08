# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
ARG BASE_IMAGE=dynamo-kvcr:decode-spill-tp
FROM ${BASE_IMAGE}
COPY *.whl /opt/decode-spill/agentx-wheels/
RUN python3 -m pip install --no-index --no-deps --force-reinstall /opt/decode-spill/agentx-wheels/*.whl
COPY agentx/vllm-telemetry.patch agentx/verify_vllm_telemetry.py /opt/decode-spill/compat/
RUN cd "$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" && \
    { grep -q '_vllm_metric_name(UNSERVED_BLOCKS_METRIC)' vllm/v1/kv_offload/tiering/kvcr/manager.py || patch -p1 < /opt/decode-spill/compat/vllm-telemetry.patch; } && \
    python3 /opt/decode-spill/compat/verify_vllm_telemetry.py
COPY handlers.py /usr/local/lib/python3.12/dist-packages/dynamo/vllm/handlers.py
COPY serve.sh configure.py serve-extra-decode.sh /opt/decode-spill/examples/backends/vllm/deploy/kvcr/decode-spill/
ENV UCX_TLS=tcp,sm,self,cuda_copy,cuda_ipc ENFORCE_EAGER=0
