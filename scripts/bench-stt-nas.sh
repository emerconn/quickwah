#!/usr/bin/env bash
# Benchmark the working tree's quickwah inside Docker on the NAS.
#
# Builds a static linux/amd64 musl binary, packages it with the model into a
# throwaway `FROM scratch` image, loads it onto the NAS Docker daemon, stops the
# production `quickwah` container, benchmarks L=8/6/4 (burst + live-stream on
# silence/jfk_short/jfk, 1 container per L) and ALWAYS cleans up + restarts and
# health-checks production afterward.
#
# NAS access details live in the owner's `homelab` repo (`devices/nas`) or
# `~/.config/quickwah/nas.env`; nothing host-specific is stored here.
#
# Optional env overrides:
#   NAS_SSH           ssh destination, e.g. user@host (auto-resolved if unset)
#   NAS_DOCKER        docker command on the NAS       (default: auto-detected)
#   NAS_PROD_NAME     production container name       (default: quickwah)
#   HOMELAB_DIR       path to local homelab repo      (default: ../homelab)
#   BENCH_TIER        smoke (NAS default) or full     (default: smoke)
#   BENCH_BURST_RUNS  measured burst runs per cell    (smoke: 3, full: 5)
#   BENCH_LIVE_RUNS   measured live runs per cell     (smoke: 2, full: 3)
#   BENCH_CHUNK_MS    audio chunk duration in ms      (default: 64)
#   BENCH_LAYERS      space-separated decoder depths  (smoke: "8", full: "8 6 4")
#   BENCH_CLIPS       space-separated clips           (smoke: "jfk_short jfk", full: "silence jfk_short jfk")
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
        DEFAULT_BURST_RUNS=3
        DEFAULT_LIVE_RUNS=2
        DEFAULT_LAYERS="8"
        DEFAULT_CLIPS="jfk_short jfk"
        ;;
    full)
        DEFAULT_BURST_RUNS=5
        DEFAULT_LIVE_RUNS=3
        DEFAULT_LAYERS="8 6 4"
        DEFAULT_CLIPS="silence jfk_short jfk"
        ;;
    *)
        echo "error: --tier must be 'smoke' or 'full' (got: $TIER)" >&2
        exit 1
        ;;
esac

NAS_DOCKER="${NAS_DOCKER:-sudo /usr/local/bin/docker}"
PROD="${NAS_PROD_NAME:-quickwah}"
BURST_RUNS="${BENCH_BURST_RUNS:-$DEFAULT_BURST_RUNS}"
LIVE_RUNS="${BENCH_LIVE_RUNS:-$DEFAULT_LIVE_RUNS}"
CHUNK_MS="${BENCH_CHUNK_MS:-64}"
LAYERS="${BENCH_LAYERS:-$DEFAULT_LAYERS}"
CLIPS="${BENCH_CLIPS:-$DEFAULT_CLIPS}"
IMAGE="quickwah-bench:local"
SSH_OPTS=(-o BatchMode=yes -o LogLevel=ERROR)

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

cd "$REPO"
echo ">> building static x86_64 musl binary" >&2
RUSTFLAGS="-C target-feature=+crt-static" cargo build --release --locked \
    -p quickwah --no-default-features --features stt --bin quickwah-stt \
    --target x86_64-unknown-linux-musl >&2

cp target/x86_64-unknown-linux-musl/release/quickwah-stt "$STAGE/quickwah-stt"
cp models/whistle.cact "$STAGE/whistle.cact"
cat >"$STAGE/Dockerfile" <<'EOF'
FROM scratch
COPY whistle.cact /models/whistle.cact
COPY --chmod=0755 quickwah-stt /quickwah-stt
USER 10001:10001
ENTRYPOINT ["/quickwah-stt"]
EOF

echo ">> building throwaway scratch image ($IMAGE)" >&2
docker build -q -t "$IMAGE" "$STAGE" >&2

echo ">> loading image + fixtures onto NAS" >&2
docker save "$IMAGE" | ssh "${SSH_OPTS[@]}" "$NAS_SSH" "$NAS_DOCKER load" >&2
tar -cf - tests/fixtures/silence.wav tests/fixtures/jfk_short.wav tests/fixtures/jfk.wav \
    scripts/bench_client.py | ssh "${SSH_OPTS[@]}" "$NAS_SSH" \
    'rm -rf ~/quickwah-bench && mkdir -p ~/quickwah-bench && tar -xf - -C ~/quickwah-bench'

# Runs on the NAS. Production is ALWAYS restored by the EXIT/INT/TERM trap.
remote() {
    cat <<EOF
set -euo pipefail
D="$NAS_DOCKER"
PROD="$PROD"
IMAGE="$IMAGE"
PORT=10900
cd ~/quickwah-bench

restore() {
    set +e
    \$D rm -f quickwah-bench >/dev/null 2>&1
    \$D rmi -f "\$IMAGE" >/dev/null 2>&1
    \$D start "\$PROD" >/dev/null 2>&1
    status=""
    for _ in \$(seq 1 30); do
        status="\$(\$D inspect -f '{{.State.Status}}' "\$PROD" 2>/dev/null || true)"
        if [ "\$status" = "running" ]; then
            break
        fi
        sleep 0.5
    done
    echo ">> production \$PROD status: \${status:-unknown}" >&2
}
trap restore EXIT INT TERM

echo ">> stopping production \$PROD" >&2
\$D stop "\$PROD" >/dev/null

echo "| L | clip | burst (ms) | live-stream tail (ms) |"
echo "| --- | --- | ---: | ---: |"

for L in $LAYERS; do
    echo ">> starting quickwah-bench (L=\$L)" >&2
    \$D rm -f quickwah-bench >/dev/null 2>&1 || true
    \$D run -d --name quickwah-bench --network host \
        -e QUICKWAH_STT_LANGUAGE=en \
        -e QUICKWAH_STT_LAYERS="\$L" \
        "\$IMAGE" --stt-uri "tcp://127.0.0.1:\$PORT" >/dev/null
    python3 scripts/bench_client.py --wait-ready "\$PORT" --timeout 30

    for clip in $CLIPS; do
        wav="tests/fixtures/\$clip.wav"
        burst_out=\$(python3 scripts/bench_client.py "\$PORT" "\$wav" $BURST_RUNS burst --warmup 1 --chunk-ms $CHUNK_MS)
        live_out=\$(python3 scripts/bench_client.py "\$PORT" "\$wav" $LIVE_RUNS live --warmup 0 --chunk-ms $CHUNK_MS)
        burst_med=\$(printf '%s' "\$burst_out" | python3 -c 'import json,sys; print(json.load(sys.stdin)["median_ms"])')
        live_med=\$(printf '%s' "\$live_out" | python3 -c 'import json,sys; print(json.load(sys.stdin)["median_ms"])')
        echo "   L=\$L \$clip burst: \$burst_out" >&2
        echo "   L=\$L \$clip live:  \$live_out" >&2
        echo "| \$L | \$clip.wav | \$burst_med | \$live_med |"
    done

    \$D rm -f quickwah-bench >/dev/null
done
EOF
}

remote | ssh "${SSH_OPTS[@]}" "$NAS_SSH" bash -s
