# syntax=docker/dockerfile:1
# check=error=true

# =============================================================================
# Stage 1: Download & verify Cactus Whistle model weights + CA certificates
# Architecture-independent: runs on $BUILDPLATFORM to avoid QEMU emulation.
# =============================================================================
# nosemgrep -- $BUILDPLATFORM avoids QEMU emulation in this arch-independent stage
FROM --platform=$BUILDPLATFORM alpine:3.25@sha256:69447917796609cfd4bc55d0e4989e311549510ca3c5ee4eb768e25dce5f78bc AS model

ARG WHISTLE_MODEL_URL="https://huggingface.co/Cactus-Compute/whistle/resolve/88cb00eeb8928ddbcd410b491584f938ba030b07/whistle.cact"
ARG WHISTLE_MODEL_SHA256="b6e02f048568ac5d01a2042556c658061e699acbc0aa2a1439f52f3d461dffeb"

RUN apk add --no-cache ca-certificates curl && \
    mkdir -p /models && \
    curl -fsSL --retry 3 --retry-delay 2 -o /models/whistle.cact "${WHISTLE_MODEL_URL}" && \
    if [ -n "${WHISTLE_MODEL_SHA256}" ]; then \
        printf '%s  /models/whistle.cact\n' "${WHISTLE_MODEL_SHA256}" | sha256sum -c -; \
    fi && \
    chmod 0755 /models && \
    chmod 0644 /models/whistle.cact

# =============================================================================
# Stage 2: Build fully static musl binary from source (default `docker build`)
# On x86_64, compiles for baseline x86-64 (NO -C target-cpu=native or global
# AVX flags) so the binary runs on Celeron J4125 (no AVX) with runtime SIMD
# dispatch.
# =============================================================================
FROM rust:1-alpine@sha256:18f976945a72e7862f00f6aa3b3c96e4abb0db4316dbb098498b0eb1b936c915 AS builder

ARG TARGETARCH

RUN apk add --no-cache musl-dev

WORKDIR /src

COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    set -eu; \
    case "${TARGETARCH}" in \
        amd64) RUST_TARGET="x86_64-unknown-linux-musl" ;; \
        arm64) RUST_TARGET="aarch64-unknown-linux-musl" ;; \
        *) echo "Unsupported TARGETARCH: ${TARGETARCH}" >&2; exit 1 ;; \
    esac; \
    RUSTFLAGS="-C target-feature=+crt-static -D warnings" \
    cargo build --release --locked --bin quickwah --target "${RUST_TARGET}"; \
    mkdir -p /out; \
    cp "target/${RUST_TARGET}/release/quickwah" /out/quickwah

# =============================================================================
# Stage 3: Minimal scratch runtime base
# Weights are placed in a separate layer BEFORE the binary so binary-only
# releases reuse the cached ~17 MB model weight layer.
# =============================================================================
FROM scratch AS runtime-base

LABEL org.opencontainers.image.source="https://github.com/emerconn/quickwah" \
      org.opencontainers.image.description="The fastest & lightest Wyoming STT, powered by Cactus Whistle" \
      org.opencontainers.image.licenses="AGPL-3.0-only"

ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt

COPY --from=model /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt
COPY --from=model /models/whistle.cact /models/whistle.cact

USER 10001:10001
EXPOSE 10300

ENTRYPOINT ["/quickwah"]

# =============================================================================
# Stage 4a: Fast CI target (zero QEMU)
# Packages a natively compiled static musl binary from the build context:
#   docker buildx build --target ci --build-arg PREBUILT_BIN=dist/quickwah .
# =============================================================================
# nosemgrep -- runtime-base is a local multi-stage build target, not a remote image
FROM runtime-base AS ci

ARG PREBUILT_BIN=quickwah
COPY --chmod=0755 ${PREBUILT_BIN} /quickwah

# =============================================================================
# Stage 4b: Default target (source build inside Docker)
# =============================================================================
# nosemgrep -- runtime-base is a local multi-stage build target, not a remote image
FROM runtime-base AS runtime

COPY --from=builder --chmod=0755 /out/quickwah /quickwah
