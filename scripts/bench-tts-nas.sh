#!/usr/bin/env bash
# Benchmark KittenTTS 2 (`bench_tts`) on the NAS (e.g. non-AVX Celeron J4125).
#
# Builds and runs the static linux/amd64 musl `bench_tts` binary directly on the
# NAS (no Docker container). Does NOT stop the production `quickwah` STT
# container (it is idle and does not bind/conflict with `bench_tts`).
#
# NAS access details live in the owner's `homelab` repo (`devices/nas`) or
# `~/.config/quickwah/nas.env`; nothing host-specific is stored here.
#
# Usage:
#   ./scripts/bench-tts-nas.sh [MODEL_DIR ...]
#
# If no MODEL_DIR arguments are provided, defaults to any existing directories
# among `/tmp/kitten_ref/pico` and `/tmp/kitten_ref/nano`.
#
# Optional env overrides:
#   NAS_SSH        ssh destination, e.g. user@host (auto-resolved if unset)
#   HOMELAB_DIR    path to local homelab repo      (default: ../homelab)
#   BENCH_TIER     smoke (NAS default) or full     (default: smoke)
#   BENCH_RUNS     measured runs per phrase        (smoke: 3, full: 5)
#   BENCH_WARMUP   warmup runs per phrase          (default: 1)
#   BENCH_VOICE    voice name override             (default: engine default)
#   BENCH_SPEED    speech speed multiplier         (default: 1.0)
#   SKIP_BUILD     set to 1 to reuse existing musl binary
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
    if [[ ! -d "$HOMELAB" ]]; then
        git_common_dir="$(git -C "$REPO" rev-parse --git-common-dir 2>/dev/null || true)"
        if [[ -n "$git_common_dir" && -d "$git_common_dir" ]]; then
            main_parent="$(cd "$git_common_dir/../.." 2>/dev/null && pwd || true)"
            if [[ -n "$main_parent" && -d "$main_parent/homelab" ]]; then
                HOMELAB="$main_parent/homelab"
            fi
        fi
    fi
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
RUNS="${BENCH_RUNS:-}"
WARMUP="${BENCH_WARMUP:-1}"
VOICE="${BENCH_VOICE:-}"
SPEED="${BENCH_SPEED:-1.0}"
SSH_OPTS=(-o BatchMode=yes -o LogLevel=ERROR)

MODEL_DIRS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --tier)
            TIER="$2"
            shift 2
            ;;
        --runs)
            RUNS="$2"
            shift 2
            ;;
        --warmup)
            WARMUP="$2"
            shift 2
            ;;
        --voice)
            VOICE="$2"
            shift 2
            ;;
        --speed)
            SPEED="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [--tier smoke|full] [--runs N] [--warmup N] [--voice NAME] [--speed F] [MODEL_DIR ...]"
            exit 0
            ;;
        *)
            MODEL_DIRS+=("$1")
            shift
            ;;
    esac
done

case "$TIER" in
    smoke)
        RUNS="${RUNS:-3}"
        ;;
    full)
        RUNS="${RUNS:-5}"
        ;;
    *)
        echo "error: --tier must be 'smoke' or 'full' (got: $TIER)" >&2
        exit 1
        ;;
esac

if [[ ${#MODEL_DIRS[@]} -eq 0 ]]; then
    for candidate in /tmp/kitten_ref/pico /tmp/kitten_ref/nano; do
        if [[ -d "$candidate" ]]; then
            MODEL_DIRS+=("$candidate")
        fi
    done
fi

if [[ ${#MODEL_DIRS[@]} -eq 0 ]]; then
    echo "error: no model directories specified and neither /tmp/kitten_ref/pico nor /tmp/kitten_ref/nano exists" >&2
    exit 1
fi

for dir in "${MODEL_DIRS[@]}"; do
    if [[ ! -d "$dir" ]]; then
        echo "error: model directory not found: $dir" >&2
        exit 1
    fi
done

BIN="$REPO/target/x86_64-unknown-linux-musl/release/examples/bench_tts"

cd "$REPO"
if [[ "${SKIP_BUILD:-0}" != "1" ]]; then
    echo ">> building static x86_64 musl bench_tts binary" >&2
    RUSTFLAGS="-C target-feature=+crt-static" cargo build --release --locked \
        --package tts-engine --example bench_tts --target x86_64-unknown-linux-musl >&2
fi

if [[ ! -x "$BIN" ]]; then
    echo "error: binary not found at $BIN" >&2
    exit 1
fi

# Use $HOME rather than /tmp because NAS /tmp is often mounted noexec.
REMOTE_DIR="$(ssh "${SSH_OPTS[@]}" "$NAS_SSH" 'mktemp -d "$HOME/tts-bench.XXXXXX"')"
cleanup() {
    if [[ -n "${REMOTE_DIR:-}" ]]; then
        ssh "${SSH_OPTS[@]}" "$NAS_SSH" "rm -rf -- '$REMOTE_DIR'" >/dev/null 2>&1 || true
    fi
}
trap cleanup EXIT INT TERM

echo ">> uploading bench_tts to NAS ($REMOTE_DIR)" >&2
tar -cf - -C "$(dirname "$BIN")" "$(basename "$BIN")" \
    | ssh "${SSH_OPTS[@]}" "$NAS_SSH" "tar -xf - -C '$REMOTE_DIR' && chmod +x '$REMOTE_DIR/bench_tts'"

ssh "${SSH_OPTS[@]}" "$NAS_SSH" bash -s <<'EOF'
set -euo pipefail
cpu_model="$(grep -m1 '^model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | xargs || uname -m)"
cpu_cores="$(nproc 2>/dev/null || echo '?')"
echo ">> NAS CPU: ${cpu_model} (${cpu_cores} cores)" >&2
EOF

idx=0
for dir in "${MODEL_DIRS[@]}"; do
    idx=$((idx + 1))
    label="$(basename "$dir")"
    remote_model_dir="$REMOTE_DIR/model_${idx}_${label}"
    echo ">> uploading model '$label' from $dir to NAS" >&2
    tar --exclude='.cache' -cf - -C "$dir" . \
        | ssh "${SSH_OPTS[@]}" "$NAS_SSH" "mkdir -p '$remote_model_dir' && tar -xf - -C '$remote_model_dir'"

    echo ">> running bench_tts on NAS for '$label' (tier=$TIER, runs=$RUNS, warmup=$WARMUP, speed=$SPEED)" >&2
    ssh "${SSH_OPTS[@]}" "$NAS_SSH" bash -s -- "$REMOTE_DIR" "$remote_model_dir" "$RUNS" "$WARMUP" "$SPEED" "$TIER" "$VOICE" <<'EOF'
set -euo pipefail
REMOTE_DIR="$1"
MODEL_DIR="$2"
RUNS="$3"
WARMUP="$4"
SPEED="$5"
TIER="$6"
VOICE="${7:-}"

cd "$REMOTE_DIR"
args=(--model-dir "$MODEL_DIR" --tier "$TIER" --runs "$RUNS" --warmup "$WARMUP" --speed "$SPEED")
if [[ -n "$VOICE" ]]; then
    args+=(--voice "$VOICE")
fi
./bench_tts "${args[@]}"
EOF
done
