#!/usr/bin/env bash
# Benchmark Needle 3 (`bench_needle`) on the NAS (e.g. non-AVX Celeron J4125).
#
# NOTE: This currently builds and runs the static linux/amd64 musl `bench_needle`
# binary directly on the NAS (no Docker container). It will transition to
# container-to-container benchmarks once the `quickwah-agent` / `quickwah-all`
# containers are created (#116 / #118).
#
# Does NOT stop the production `quickwah` STT container (it is idle and does not
# bind/conflict with `bench_needle`).
#
# NAS access details live in the owner's `homelab` repo (`devices/nas`) or
# `~/.config/quickwah/nas.env`; nothing host-specific is stored here.
#
# Optional env overrides:
#   NAS_SSH           ssh destination, e.g. user@host (auto-resolved if unset)
#   HOMELAB_DIR       path to local homelab repo      (default: ../homelab)
#   BENCH_TIER        smoke (NAS default) or full     (default: smoke)
#   BENCH_RUNS        measured runs per cell          (smoke: 3, full: 5)
#   BENCH_WARMUP      warmup runs per cell            (default: 1)
#   BENCH_DEPTHS      comma-separated ladder depths   (smoke: 20, full: 12,16,20)
#   BENCH_MAX_TOKENS  max generated tokens            (default: 128)
#   SKIP_BUILD        set to 1 to reuse existing musl binary
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# 1. Optional user-local config (outside git)
if [[ -z "${NAS_SSH:-}" && -f "${HOME}/.config/quickwah/nas.env" ]]; then
    # shellcheck disable=SC1091
    source "${HOME}/.config/quickwah/nas.env"
fi

# 2. Auto-resolve from sibling homelab repo (devices/nas/export.sh)
if [[ -z "${NAS_SSH:-}" ]]; then
    HOMELAB="${HOMELAB_DIR:-$REPO/../homelab}"
    EXPORT_SH="$HOMELAB/devices/nas/export.sh"
    if [[ -f "$EXPORT_SH" ]]; then
        nas_host="$(sed -nE 's/^N=\$\{1:-([^}]+)\}.*/\1/p' "$EXPORT_SH" | head -n1)"
        nas_user="$(sed -nE 's/.*ssh .* ([A-Za-z0-9._-]+)@\$N.*/\1/p' "$EXPORT_SH" | head -n1)"
        if [[ -n "$nas_host" && -n "$nas_user" ]]; then
            NAS_SSH="${nas_user}@${nas_host}"
        fi
    fi
fi

if [[ -z "${NAS_SSH:-}" ]]; then
    echo "error: could not resolve NAS_SSH (set NAS_SSH, create ~/.config/quickwah/nas.env, or check ../homelab/devices/nas)" >&2
    exit 1
fi

TIER="${BENCH_TIER:-smoke}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --tier)
            TIER="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [--tier smoke|full]"
            exit 0
            ;;
        *)
            echo "error: unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

case "$TIER" in
    smoke)
        DEFAULT_RUNS=3
        DEFAULT_DEPTHS="20"
        ;;
    full)
        DEFAULT_RUNS=5
        DEFAULT_DEPTHS="12,16,20"
        ;;
    *)
        echo "error: --tier must be 'smoke' or 'full' (got: $TIER)" >&2
        exit 1
        ;;
esac

RUNS="${BENCH_RUNS:-$DEFAULT_RUNS}"
WARMUP="${BENCH_WARMUP:-1}"
DEPTHS="${BENCH_DEPTHS:-$DEFAULT_DEPTHS}"
MAX_TOKENS="${BENCH_MAX_TOKENS:-128}"
SSH_OPTS=(-o BatchMode=yes -o LogLevel=ERROR)

BIN="$REPO/target/x86_64-unknown-linux-musl/release/examples/bench_needle"
MODEL="$REPO/models/needle3.cact"

if [[ ! -f "$MODEL" ]]; then
    echo "error: model file not found at $MODEL" >&2
    exit 1
fi

cd "$REPO"
if [[ "${SKIP_BUILD:-0}" != "1" ]]; then
    echo ">> building static x86_64 musl bench_needle binary" >&2
    RUSTFLAGS="-C target-feature=+crt-static" cargo build --release --locked \
        --example bench_needle --target x86_64-unknown-linux-musl >&2
fi

if [[ ! -x "$BIN" ]]; then
    echo "error: binary not found at $BIN" >&2
    exit 1
fi

# Use $HOME rather than /tmp because NAS /tmp is often mounted noexec.
REMOTE_DIR="$(ssh "${SSH_OPTS[@]}" "$NAS_SSH" 'mktemp -d "$HOME/needle-bench.XXXXXX"')"
cleanup() {
    if [[ -n "${REMOTE_DIR:-}" ]]; then
        ssh "${SSH_OPTS[@]}" "$NAS_SSH" "rm -rf -- '$REMOTE_DIR'" >/dev/null 2>&1 || true
    fi
}
trap cleanup EXIT INT TERM

echo ">> uploading bench_needle + needle3.cact to NAS ($REMOTE_DIR)" >&2
tar -cf - \
    -C "$(dirname "$BIN")" "$(basename "$BIN")" \
    -C "$(dirname "$MODEL")" "$(basename "$MODEL")" \
    | ssh "${SSH_OPTS[@]}" "$NAS_SSH" "tar -xf - -C '$REMOTE_DIR'"

echo ">> running bench_needle on NAS (depths=$DEPTHS, runs=$RUNS, warmup=$WARMUP)" >&2
ssh "${SSH_OPTS[@]}" "$NAS_SSH" bash -s -- "$REMOTE_DIR" "$RUNS" "$WARMUP" "$DEPTHS" "$MAX_TOKENS" <<'EOF'
set -euo pipefail
REMOTE_DIR="$1"
RUNS="$2"
WARMUP="$3"
DEPTHS="$4"
MAX_TOKENS="$5"

cd "$REMOTE_DIR"
chmod +x ./bench_needle

cpu_model="$(grep -m1 '^model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | xargs || uname -m)"
cpu_cores="$(nproc 2>/dev/null || echo '?')"
echo ">> NAS CPU: ${cpu_model} (${cpu_cores} cores)" >&2

./bench_needle \
    --model ./needle3.cact \
    --runs "$RUNS" \
    --warmup "$WARMUP" \
    --depths "$DEPTHS" \
    --max-tokens "$MAX_TOKENS"
EOF
