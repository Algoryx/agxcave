# CI image: AGX image plus the tools CI needs.
ARG AGX_IMAGE=registry.algoryx.se/algoryx/external/agx-docker/agx-ubuntu24.04:2.50.0.0
FROM ${AGX_IMAGE}

# git:     actions/checkout and git dependencies in uv.lock
# git-lfs: the .agx model files are stored in Git LFS
# nodejs:  used by pyright instead of downloading its own
RUN apt-get update \
    && apt-get install -y --no-install-recommends git git-lfs nodejs libtbb12 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /uvx /usr/local/bin/
