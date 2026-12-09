# syntax=docker/dockerfile:1
# check=error=true

# =============================================================================
# Stage 1: Shared base for architecture-independent model downloads + CA certs
# Runs on $BUILDPLATFORM to avoid QEMU emulation.
# =============================================================================
# $BUILDPLATFORM avoids QEMU emulation in this arch-independent stage
# nosemgrep
FROM --platform=$BUILDPLATFORM alpine:3.25@sha256:69447917796609cfd4bc55d0e4989e311549510ca3c5ee4eb768e25dce5f78bc AS model-base

RUN apk add --no-cache ca-certificates curl

# =============================================================================
# Stage 1a: Download & verify Cactus Whistle STT weights (~17 MB)
# =============================================================================
# model-base is a local multi-stage build target, not a remote image
# nosemgrep
FROM model-base AS model-stt

ARG WHISTLE_MODEL_URL="https://huggingface.co/Cactus-Compute/whistle/resolve/88cb00eeb8928ddbcd410b491584f938ba030b07/whistle.cact"
ARG WHISTLE_MODEL_SHA256="b6e02f048568ac5d01a2042556c658061e699acbc0aa2a1439f52f3d461dffeb"

RUN mkdir -p /models && \
    curl -fsSL --retry 3 --retry-delay 2 -o /models/whistle.cact "${WHISTLE_MODEL_URL}" && \
    if [ -n "${WHISTLE_MODEL_SHA256}" ]; then \
        printf '%s  /models/whistle.cact\n' "${WHISTLE_MODEL_SHA256}" | sha256sum -c -; \
    fi && \
    chmod 0755 /models && \
    chmod 0644 /models/whistle.cact

# =============================================================================
# Stage 1b: Download & verify Cactus Needle 3 Conversation Agent weights (~35 MB)
# =============================================================================
# model-base is a local multi-stage build target, not a remote image
# nosemgrep
FROM model-base AS model-agent

ARG NEEDLE_MODEL_URL="https://huggingface.co/Cactus-Compute/needle3/resolve/c95d25b4efa1e9601e785d92438e4ade0dbddbf8/needle3.cact"
ARG NEEDLE_MODEL_SHA256="c9d915eca282ed42d1a09b143b592adb4cc6744ffe2d294adf5cfc5548170c38"

RUN mkdir -p /models && \
    curl -fsSL --retry 3 --retry-delay 2 -o /models/needle3.cact "${NEEDLE_MODEL_URL}" && \
    if [ -n "${NEEDLE_MODEL_SHA256}" ]; then \
        printf '%s  /models/needle3.cact\n' "${NEEDLE_MODEL_SHA256}" | sha256sum -c -; \
    fi && \
    chmod 0755 /models && \
    chmod 0644 /models/needle3.cact

# =============================================================================
# Stage 1c: Download & verify KittenTTS 2 Pico TTS weights (~31 MB)
# Override TTS_MODEL_BASE_URL / TTS_WEIGHTS_FILE / TTS_*_SHA256 to bake Nano.
# =============================================================================
# model-base is a local multi-stage build target, not a remote image
# nosemgrep
FROM model-base AS model-tts

ARG TTS_MODEL_BASE_URL="https://huggingface.co/KittenML/kitten-tts-2-pico/resolve/a5632deac7d92f6178db814d933eba746a97f2dc"
ARG TTS_WEIGHTS_FILE="kitten_tts_2_pico_en.safetensors"
ARG TTS_CONFIG_SHA256="1600abd72549d49eca909e12778e3562a7999f2aa90686072952f48a427a63b2"
ARG TTS_VOCAB_SHA256="f96ba7baac25095152c28d9d23bca33685cd7411aad802f9fb1c9a3d2b06d046"
ARG TTS_VOICES_SHA256="48496124eef320b70ccf741d871e401889597d5e14e15e6b2116bdc6100f1a0c"
ARG TTS_WEIGHTS_SHA256="b3bf0e1381ad0642fc294ccdd8de13009452695571b648b3d30d265a6bcfd5d5"

RUN set -eu; \
    mkdir -p /models/kitten-tts; \
    curl -fsSL --retry 3 --retry-delay 2 -o /models/kitten-tts/config.json "${TTS_MODEL_BASE_URL}/config.json"; \
    curl -fsSL --retry 3 --retry-delay 2 -o /models/kitten-tts/vocab.json "${TTS_MODEL_BASE_URL}/vocab.json"; \
    curl -fsSL --retry 3 --retry-delay 2 -o /models/kitten-tts/voices_en.npz "${TTS_MODEL_BASE_URL}/voices_en.npz"; \
    curl -fsSL --retry 3 --retry-delay 2 -o "/models/kitten-tts/${TTS_WEIGHTS_FILE}" "${TTS_MODEL_BASE_URL}/${TTS_WEIGHTS_FILE}"; \
    if [ -n "${TTS_CONFIG_SHA256}" ]; then \
        printf '%s  /models/kitten-tts/config.json\n' "${TTS_CONFIG_SHA256}" | sha256sum -c -; \
    fi; \
    if [ -n "${TTS_VOCAB_SHA256}" ]; then \
        printf '%s  /models/kitten-tts/vocab.json\n' "${TTS_VOCAB_SHA256}" | sha256sum -c -; \
    fi; \
    if [ -n "${TTS_VOICES_SHA256}" ]; then \
        printf '%s  /models/kitten-tts/voices_en.npz\n' "${TTS_VOICES_SHA256}" | sha256sum -c -; \
    fi; \
    if [ -n "${TTS_WEIGHTS_SHA256}" ]; then \
        printf '%s  /models/kitten-tts/%s\n' "${TTS_WEIGHTS_SHA256}" "${TTS_WEIGHTS_FILE}" | sha256sum -c -; \
    fi; \
    chmod 0755 /models /models/kitten-tts; \
    chmod 0644 /models/kitten-tts/*

# =============================================================================
# Stage 2: Build fully static musl binaries from source
# On x86_64, compiles for baseline x86-64 (NO -C target-cpu=native or global
# AVX flags) so binaries run on Celeron J4125 (no AVX) with runtime SIMD
# dispatch.
# =============================================================================
FROM rust:1-alpine@sha256:18f976945a72e7862f00f6aa3b3c96e4abb0db4316dbb098498b0eb1b936c915 AS builder-base

RUN apk add --no-cache musl-dev

WORKDIR /src

COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

# builder-base is a local multi-stage build target, not a remote image
# nosemgrep
FROM builder-base AS builder-stt

ARG TARGETARCH

RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    set -eu; \
    case "${TARGETARCH}" in \
        amd64) RUST_TARGET="x86_64-unknown-linux-musl" ;; \
        arm64) RUST_TARGET="aarch64-unknown-linux-musl" ;; \
        *) echo "Unsupported TARGETARCH: ${TARGETARCH}" >&2; exit 1 ;; \
    esac; \
    RUSTFLAGS="-C target-feature=+crt-static -D warnings" \
    cargo build --release --locked -p quickwah --no-default-features --features stt --bin quickwah-stt --target "${RUST_TARGET}"; \
    mkdir -p /out; \
    cp "target/${RUST_TARGET}/release/quickwah-stt" /out/quickwah-stt

# builder-base is a local multi-stage build target, not a remote image
# nosemgrep
FROM builder-base AS builder-agent

ARG TARGETARCH

RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    set -eu; \
    case "${TARGETARCH}" in \
        amd64) RUST_TARGET="x86_64-unknown-linux-musl" ;; \
        arm64) RUST_TARGET="aarch64-unknown-linux-musl" ;; \
        *) echo "Unsupported TARGETARCH: ${TARGETARCH}" >&2; exit 1 ;; \
    esac; \
    RUSTFLAGS="-C target-feature=+crt-static -D warnings" \
    cargo build --release --locked -p quickwah --no-default-features --features agent --bin quickwah-agent --target "${RUST_TARGET}"; \
    mkdir -p /out; \
    cp "target/${RUST_TARGET}/release/quickwah-agent" /out/quickwah-agent

# builder-base is a local multi-stage build target, not a remote image
# nosemgrep
FROM builder-base AS builder-tts

ARG TARGETARCH

RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    set -eu; \
    case "${TARGETARCH}" in \
        amd64) RUST_TARGET="x86_64-unknown-linux-musl" ;; \
        arm64) RUST_TARGET="aarch64-unknown-linux-musl" ;; \
        *) echo "Unsupported TARGETARCH: ${TARGETARCH}" >&2; exit 1 ;; \
    esac; \
    RUSTFLAGS="-C target-feature=+crt-static -D warnings" \
    cargo build --release --locked -p quickwah --no-default-features --features tts --bin quickwah-tts --target "${RUST_TARGET}"; \
    mkdir -p /out; \
    cp "target/${RUST_TARGET}/release/quickwah-tts" /out/quickwah-tts

# builder-base is a local multi-stage build target, not a remote image
# nosemgrep
FROM builder-base AS builder-all

ARG TARGETARCH

RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    set -eu; \
    case "${TARGETARCH}" in \
        amd64) RUST_TARGET="x86_64-unknown-linux-musl" ;; \
        arm64) RUST_TARGET="aarch64-unknown-linux-musl" ;; \
        *) echo "Unsupported TARGETARCH: ${TARGETARCH}" >&2; exit 1 ;; \
    esac; \
    RUSTFLAGS="-C target-feature=+crt-static -D warnings" \
    cargo build --release --locked -p quickwah --no-default-features --features all --bin quickwah --target "${RUST_TARGET}"; \
    mkdir -p /out; \
    cp "target/${RUST_TARGET}/release/quickwah" /out/quickwah

# =============================================================================
# Stage 3a: Standalone STT (quickwah-stt / Cactus Whistle)
# Weights are placed in a separate layer BEFORE the binary so binary-only
# releases reuse the cached ~17 MB model weight layer.
# =============================================================================
FROM scratch AS stt-base

LABEL org.opencontainers.image.title="quickwah-stt" \
      org.opencontainers.image.source="https://github.com/emerconn/quickwah" \
      org.opencontainers.image.description="The fastest & lightest local CPU-only smart home voice assistant (STT only)." \
      org.opencontainers.image.licenses="AGPL-3.0-only"

ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt

COPY --from=model-base /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt
COPY --from=model-stt /models/whistle.cact /models/whistle.cact

USER 10001:10001
EXPOSE 10300

ENTRYPOINT ["/quickwah-stt"]

# stt-base is a local multi-stage build target, not a remote image
# nosemgrep
FROM stt-base AS ci-stt

ARG PREBUILT_BIN=quickwah-stt
COPY --chmod=0755 ${PREBUILT_BIN} /quickwah-stt

# stt-base is a local multi-stage build target, not a remote image
# nosemgrep
FROM stt-base AS stt

COPY --from=builder-stt --chmod=0755 /out/quickwah-stt /quickwah-stt

# =============================================================================
# Stage 3b: Standalone Conversation Agent (quickwah-agent / Cactus Needle 3)
# =============================================================================
FROM scratch AS agent-base

LABEL org.opencontainers.image.title="quickwah-agent" \
      org.opencontainers.image.source="https://github.com/emerconn/quickwah" \
      org.opencontainers.image.description="The fastest & lightest local CPU-only smart home voice assistant (Agent only)." \
      org.opencontainers.image.licenses="AGPL-3.0-only"

ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt

COPY --from=model-base /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt
COPY --from=model-agent /models/needle3.cact /models/needle3.cact

USER 10001:10001
EXPOSE 8080

# Separate multi-target FROM scratch stage; each target has its own ENTRYPOINT
# nosemgrep
ENTRYPOINT ["/quickwah-agent"]

# agent-base is a local multi-stage build target, not a remote image
# nosemgrep
FROM agent-base AS ci-agent

ARG PREBUILT_BIN=quickwah-agent
COPY --chmod=0755 ${PREBUILT_BIN} /quickwah-agent

# agent-base is a local multi-stage build target, not a remote image
# nosemgrep
FROM agent-base AS agent

COPY --from=builder-agent --chmod=0755 /out/quickwah-agent /quickwah-agent

# =============================================================================
# Stage 3c: Standalone Wyoming TTS (quickwah-tts / KittenTTS 2)
# =============================================================================
FROM scratch AS tts-base

LABEL org.opencontainers.image.title="quickwah-tts" \
      org.opencontainers.image.source="https://github.com/emerconn/quickwah" \
      org.opencontainers.image.description="The fastest & lightest local CPU-only smart home voice assistant (TTS only)." \
      org.opencontainers.image.licenses="AGPL-3.0-only"

COPY --from=model-tts /models/kitten-tts /models/kitten-tts

USER 10001:10001
EXPOSE 10200

# Separate multi-target FROM scratch stage; each target has its own ENTRYPOINT
# nosemgrep
ENTRYPOINT ["/quickwah-tts"]

# tts-base is a local multi-stage build target, not a remote image
# nosemgrep
FROM tts-base AS ci-tts

ARG PREBUILT_BIN=quickwah-tts
COPY --chmod=0755 ${PREBUILT_BIN} /quickwah-tts

# tts-base is a local multi-stage build target, not a remote image
# nosemgrep
FROM tts-base AS tts

COPY --from=builder-tts --chmod=0755 /out/quickwah-tts /quickwah-tts

# =============================================================================
# Stage 3d: All-in-one voice suite (quickwah: STT + Agent + TTS, default target)
# =============================================================================
FROM scratch AS all-base

LABEL org.opencontainers.image.title="quickwah" \
      org.opencontainers.image.source="https://github.com/emerconn/quickwah" \
      org.opencontainers.image.description="The fastest & lightest local CPU-only smart home voice assistant." \
      org.opencontainers.image.licenses="AGPL-3.0-only"

ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt

COPY --from=model-base /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt
COPY --from=model-stt /models/whistle.cact /models/whistle.cact
COPY --from=model-agent /models/needle3.cact /models/needle3.cact
COPY --from=model-tts /models/kitten-tts /models/kitten-tts

USER 10001:10001
EXPOSE 10300 8080 10200

# Separate multi-target FROM scratch stage; each target has its own ENTRYPOINT
# nosemgrep
ENTRYPOINT ["/quickwah"]

# all-base is a local multi-stage build target, not a remote image
# nosemgrep
FROM all-base AS ci-all

ARG PREBUILT_BIN=quickwah
COPY --chmod=0755 ${PREBUILT_BIN} /quickwah

# all-base is a local multi-stage build target, not a remote image
# nosemgrep
FROM all-base AS all

COPY --from=builder-all --chmod=0755 /out/quickwah /quickwah
