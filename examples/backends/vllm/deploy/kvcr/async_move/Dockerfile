# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
ARG VLLM_IMAGE=vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1
FROM rust:1.96.1-bookworm@sha256:d99f7b31f49909348dc59b51f3c95d1efded1701ffb222f095aaab7de3c4abd8 AS builder
RUN apt-get update && apt-get install -y --no-install-recommends \
    cmake libclang-dev libhwloc-dev libprotobuf-dev libssl-dev libudev-dev \
    pkg-config protobuf-compiler python3-dev python3-venv && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /venv && /venv/bin/pip install 'maturin[patchelf]==1.9.6'
WORKDIR /src
COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY .cargo .cargo
COPY lib lib
COPY examples/router/custom-policy-example examples/router/custom-policy-example
COPY deploy/inference-gateway deploy/inference-gateway
ARG CARGO_BUILD_JOBS=8
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/lib/bindings/python/target \
    cd lib/bindings/python && PATH="/venv/bin:$PATH" /venv/bin/maturin build --locked --release --features kv-indexer,select-service --out /wheels
COPY pyproject.toml hatch_build.py README.md LICENSE ./
COPY components/src components/src
RUN /venv/bin/pip wheel --no-deps . -w /wheels
COPY examples/backends/vllm/deploy/kvcr/async_move/metrics.patch /tmp/metrics.patch
ARG KVCR_REF=dcce44cb1eddd9d9f9cd841d57cdfe3145a4e98c
RUN git init /kvcr && git -C /kvcr fetch --depth=1 https://github.com/Flasew/kvcr.git "${KVCR_REF}" \
 && git -C /kvcr checkout --detach FETCH_HEAD && test "$(git -C /kvcr rev-parse HEAD)" = "${KVCR_REF}" \
 && git -C /kvcr apply /tmp/metrics.patch \
 && /venv/bin/pip wheel --no-deps /kvcr -w /wheels

FROM ${VLLM_IMAGE}
USER root
RUN apt-get update && apt-get install -y --no-install-recommends libatomic1 libhwloc15 libudev1 && rm -rf /var/lib/apt/lists/*
COPY --from=builder /wheels /wheels
# Preserve NCCL from the base image. Torch wheel metadata may select a different
# version when pip resolves new dependencies (see KVCR's vLLM quick start).
RUN NCCL_VERSION="$(python3 -c 'from importlib.metadata import version; print(version("nvidia-nccl-cu13"))')" \
 && python3 -c 'from importlib.metadata import version; print("\n".join(n+"=="+version(n) for n in ("torch","numpy","protobuf","nixl","grpcio")))' > /tmp/base-constraints.txt \
 && python3 -m pip install --no-cache-dir --find-links https://pypi.nvidia.com/aisimulate/ --constraint /tmp/base-constraints.txt /wheels/*.whl \
 && python3 -m pip install --no-cache-dir --no-deps "nvidia-nccl-cu13==${NCCL_VERSION}" && rm -rf /wheels
COPY examples/common/*.sh /opt/poc/examples/common/
COPY examples/backends/vllm/deploy/kvcr/async_move /opt/poc/examples/backends/vllm/deploy/kvcr/async_move/
WORKDIR /opt/poc/examples/backends/vllm/deploy/kvcr/async_move
# The release adapter predates PR #196's lazily emitted unserved-block counter.
RUN cd "$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" \
 && echo "893ab4334f738a25e011c4c1a6fc041e02a9bd24c730aa78fed7bb0451b4f74a  vllm/v1/kv_offload/tiering/kvcr/manager.py" | sha256sum -c - \
 && patch --fuzz=0 -p1 < /opt/poc/examples/backends/vllm/deploy/kvcr/async_move/vllm-telemetry.patch
RUN python3 check_image.py
ENTRYPOINT []
CMD ["bash","serve.sh"]
