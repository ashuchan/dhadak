FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CCACHE_DIR=/tmp/ccache

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        ccache \
        clang \
        clang-format \
        clang-tidy \
        cmake \
        g++ \
        gcovr \
        git \
        lld \
        ninja-build \
        python3 \
        python3-pip \
        python3-venv \
    && rm -rf /var/lib/apt/lists/*

# Isolate Python dev tooling in /opt/venv to avoid PEP 668 conflicts on Ubuntu 24.04.
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir \
        ruff==0.15.15 \
        pytest==9.0.2 \
        pytest-cov==7.1.0

ENV PATH="/opt/venv/bin:${PATH}"

WORKDIR /workspace
