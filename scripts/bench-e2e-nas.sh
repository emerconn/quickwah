#!/usr/bin/env bash
# Container-to-container end-to-end voice pipeline benchmark (Desktop / NAS / Pi 4).
#
# Builds the multi-target `FROM scratch` images (`stt`, `agent`, `tts`, `all`)
# from the workspace `Dockerfile` (each baking its own models), records exact
# image sizes, and benchmarks:
#   1. Standalone `quickwah-stt` (verifying ~20 MB image & burst/live latency)
#   2. Standalone `quickwah-agent` (cold vs cached-prefix turn, RSS, CPU-s)
#   3. Standalone `quickwah-tts` (KittenTTS 2 Pico, latency, RTF, RSS, CPU-s)
#   4. All-in-one `quickwah` across Needle 3 ladder depths (L=4,8,12,16,20):
#      cold E2E, cached-prefix E2E, STT+Agent+TTS breakdown, CPU-s, and RSS.
#
# On the NAS, stops the production `quickwah` container before STT/all-in-one
# benchmarks and ALWAYS cleans up + restarts and health-checks production in an
# EXIT/INT/TERM trap.
#
# Usage:
#   ./scripts/bench-e2e-nas.sh [--target desktop|nas|pi4] [--tier full|smoke]
#                              [--depths "12 16 20"] [--runs 5] [--voice eleanor]
#                              [--skip-build] [--skip-standalone]
#
# Tiers (default: full on desktop, smoke on nas/pi4):
#   full  - Agent (L=12/16/20 x cold/warm x compact ~300-tok & full ~650-tok),
#           STT (silence/jfk_short/jfk + streaming configs), TTS (voices/lengths).
#   smoke - Production defaults only (1 cold + 3 warm L=20 agent turns,
#           1 short + 1 medium STT clip, 1 confirmation TTS line).
#
# Optional env overrides:
#   NAS_SSH          ssh destination for NAS (auto-resolved from ~/.config/quickwah/nas.env or ../homelab)
#   PI4_SSH          ssh destination for Pi 4 (auto-resolved from ~/.config/quickwah/pi4.env or ../homelab)
#   NAS_DOCKER       docker command on NAS   (default: sudo /usr/local/bin/docker)
#   PI4_DOCKER       docker command on Pi 4  (default: docker)
#   NAS_PROD_NAME    production container on NAS (default: quickwah)
#   HOMELAB_DIR      path to local homelab repo  (default: ../homelab)
#   BENCH_TIER       benchmark tier (full|smoke; default: full on desktop, smoke on nas/pi4)
#   TTS_VOICE        voice name                  (default: eleanor)
#   BENCH_RUNS       measured cached runs        (smoke: 3, full: 5)
#   BENCH_DEPTHS     space-separated L depths    (smoke: "20", full: "12 16 20")
#   BENCH_PROMPT     agent prompt preset         (default: quickwah_compact)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Resolve main repo root when running inside a git worktree.
MAIN_REPO="$REPO"
git_common_dir="$(git -C "$REPO" rev-parse --git-common-dir 2>/dev/null || true)"
if [[ -n "$git_common_dir" && -d "$git_common_dir" ]]; then
    resolved_common="$(cd "$git_common_dir" && pwd)"
    if [[ "$(basename "$resolved_common")" == ".git" ]]; then
        MAIN_REPO="$(dirname "$resolved_common")"
    fi
fi

TARGET="nas"
TIER="${BENCH_TIER:-}"
DEPTHS="${BENCH_DEPTHS:-}"
RUNS="${BENCH_RUNS:-}"
PROMPT="${BENCH_PROMPT:-quickwah_compact}"
TTS_VOICE="${TTS_VOICE:-eleanor}"
SKIP_BUILD=0
SKIP_STANDALONE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --target)
            TARGET="$2"
            shift 2
            ;;
        --tier)
            TIER="$2"
            shift 2
            ;;
        --depths)
            DEPTHS="$2"
            shift 2
            ;;
        --runs)
            RUNS="$2"
            shift 2
            ;;
        --prompt)
            PROMPT="$2"
            shift 2
            ;;
        --voice)
            TTS_VOICE="$2"
            shift 2
            ;;
        --skip-build)
            SKIP_BUILD=1
            shift
            ;;
        --skip-standalone)
            SKIP_STANDALONE=1
            shift
            ;;
        -h|--help)
            sed -n '2,40p' "${BASH_SOURCE[0]}"
            exit 0
            ;;
        *)
            echo "error: unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

case "$TARGET" in
    desktop|nas)
        PLATFORM="linux/amd64"
        TAG_SUFFIX="amd64"
        ;;
    pi4)
        PLATFORM="linux/arm64"
        TAG_SUFFIX="arm64"
        ;;
    *)
        echo "error: --target must be one of desktop, nas, pi4 (got: $TARGET)" >&2
        exit 1
        ;;
esac

if [[ -z "$TIER" ]]; then
    if [[ "$TARGET" == "desktop" ]]; then
        TIER="full"
    else
        TIER="smoke"
    fi
fi

case "$TIER" in
    smoke)
        DEPTHS="${DEPTHS:-20}"
        RUNS="${RUNS:-3}"
        ;;
    full)
        DEPTHS="${DEPTHS:-12 16 20}"
        RUNS="${RUNS:-5}"
        ;;
    *)
        echo "error: --tier must be 'full' or 'smoke' (got: $TIER)" >&2
        exit 1
        ;;
esac
echo ">> benchmark target=$TARGET tier=$TIER depths='$DEPTHS' runs=$RUNS" >&2

# Locate sibling homelab directory for SSH target auto-resolution.
HOMELAB="${HOMELAB_DIR:-$REPO/../homelab}"
if [[ ! -d "$HOMELAB" && -d "$MAIN_REPO/../homelab" ]]; then
    HOMELAB="$MAIN_REPO/../homelab"
fi

resolve_nas_ssh() {
    if [[ -z "${NAS_SSH:-}" && -f "${HOME}/.config/quickwah/nas.env" ]]; then
        # shellcheck disable=SC1091
        source "${HOME}/.config/quickwah/nas.env"
    fi
    if [[ -z "${NAS_SSH:-}" && -f "$HOMELAB/devices/nas/export.sh" ]]; then
        local nas_host nas_user
        nas_host="$(sed -nE 's/^N=\$\{1:-([^}]+)\}.*/\1/p' "$HOMELAB/devices/nas/export.sh" | head -n1)"
        nas_user="$(sed -nE 's/.*ssh .* ([A-Za-z0-9._-]+)@\$N.*/\1/p' "$HOMELAB/devices/nas/export.sh" | head -n1)"
        if [[ -n "$nas_host" && -n "$nas_user" ]]; then
            NAS_SSH="${nas_user}@${nas_host}"
        fi
    fi
    if [[ -z "${NAS_SSH:-}" ]]; then
        echo "error: could not resolve NAS_SSH (set NAS_SSH, create ~/.config/quickwah/nas.env, or check ../homelab/devices/nas)" >&2
        exit 1
    fi
}

resolve_pi4_ssh() {
    if [[ -z "${PI4_SSH:-}" && -f "${HOME}/.config/quickwah/pi4.env" ]]; then
        # shellcheck disable=SC1091
        source "${HOME}/.config/quickwah/pi4.env"
    fi
    if [[ -z "${PI4_SSH:-}" && -f "$HOMELAB/devices/pi4/export.sh" ]]; then
        local pi_host
        pi_host="$(sed -nE 's/^H=\$\{1:-([^}]+)\}.*/\1/p' "$HOMELAB/devices/pi4/export.sh" | head -n1)"
        if [[ -n "$pi_host" ]]; then
            PI4_SSH="$pi_host"
        fi
    fi
    if [[ -z "${PI4_SSH:-}" ]]; then
        echo "error: could not resolve PI4_SSH (set PI4_SSH, create ~/.config/quickwah/pi4.env, or check ../homelab/devices/pi4)" >&2
        exit 1
    fi
}

IMG_STT="quickwah-bench-stt:${TAG_SUFFIX}"
IMG_AGENT="quickwah-bench-agent:${TAG_SUFFIX}"
IMG_TTS="quickwah-bench-tts:${TAG_SUFFIX}"
IMG_ALL="quickwah-bench-all:${TAG_SUFFIX}"

cd "$REPO"

if [[ "$SKIP_BUILD" != "1" ]]; then
    echo ">> building multi-target Docker images for $PLATFORM" >&2
    for pair in "stt:$IMG_STT" "agent:$IMG_AGENT" "tts:$IMG_TTS" "all:$IMG_ALL"; do
        t="${pair%%:*}"
        img="${pair#*:}"
        echo "   building target=$t -> $img ($PLATFORM)" >&2
        docker buildx build \
            --platform "$PLATFORM" \
            --target "$t" \
            --tag "$img" \
            --load \
            "$REPO" >&2
    done
fi

echo ""
echo "### Container Image Sizes ($PLATFORM)"
echo "| Target | Image | Unpacked (MB) | Compressed (MB) |"
echo "| --- | --- | ---: | ---: |"
for pair in "stt:$IMG_STT" "agent:$IMG_AGENT" "tts:$IMG_TTS" "all:$IMG_ALL"; do
    t="${pair%%:*}"
    img="${pair#*:}"
    unpacked_mb="$(docker history --format '{{.Size}}' "$img" | awk '
        function to_mb(s,    v) {
            if (s ~ /GB$/) { sub(/GB$/, "", s); return s * 1000.0 }
            if (s ~ /MB$/) { sub(/MB$/, "", s); return s + 0.0 }
            if (s ~ /kB$/) { sub(/kB$/, "", s); return s / 1000.0 }
            if (s ~ /B$/)  { sub(/B$/,  "", s); return s / 1000000.0 }
            return 0.0
        }
        { sum += to_mb($1) }
        END { printf "%.2f", sum }
    ')"
    compressed="$(docker images "$img" | awk 'NR==2 { print $4 }')"
    echo "| \`$t\` | \`$img\` | ${unpacked_mb} MB | ${compressed} |"
done
echo ""

# Emit the benchmark runner script (executed locally for desktop or over SSH for nas/pi4).
emit_runner() {
    local docker_cmd="$1"
    local stop_prod="$2"
    local prod_name="$3"
    local work_dir="$4"
    local wav_path="$5"
    local cleanup_images="$6"

    cat <<EOF
set -euo pipefail
D="$docker_cmd"
STOP_PROD="$stop_prod"
PROD="$prod_name"
WORK_DIR="$work_dir"
WAV="$wav_path"
TIER="$TIER"
TTS_VOICE="$TTS_VOICE"
PROMPT="$PROMPT"
RUNS="$RUNS"
DEPTHS="$DEPTHS"
SKIP_STANDALONE="$SKIP_STANDALONE"
CLEANUP_IMAGES="$cleanup_images"

IMG_STT="$IMG_STT"
IMG_AGENT="$IMG_AGENT"
IMG_TTS="$IMG_TTS"
IMG_ALL="$IMG_ALL"

STT_PORT=10900
AGENT_PORT=18080
TTS_PORT=10902

cd "\$WORK_DIR"

# Read container PID's VmRSS and VmHWM (peak RSS) in MiB from /proc.
container_mem_mib() {
    local cname="\$1"
    local pid
    pid="\$(\$D inspect -f '{{.State.Pid}}' "\$cname" 2>/dev/null || echo 0)"
    if [[ -n "\$pid" && "\$pid" != "0" && -r "/proc/\$pid/status" ]]; then
        awk '/^VmRSS:/ { rss=\$2/1024.0 } /^VmHWM:/ { hwm=\$2/1024.0 } END { printf "%.1f/%.1f", rss, hwm }' "/proc/\$pid/status"
    else
        local mem
        mem="\$(\$D stats --no-stream --format '{{.MemUsage}}' "\$cname" 2>/dev/null | awk '{print \$1}' || echo '?')"
        echo "\${mem}/?"
    fi
}

# Read cumulative container CPU usage in seconds via cgroup / /proc.
container_cpu_s() {
    local cname="\$1"
    local pid cg_path
    pid="\$(\$D inspect -f '{{.State.Pid}}' "\$cname" 2>/dev/null || echo 0)"
    if [[ -n "\$pid" && "\$pid" != "0" && -r "/proc/\$pid/cgroup" ]]; then
        cg_path="\$(awk -F: '\$1=="0" {print \$3}' "/proc/\$pid/cgroup" | head -n1)"
        if [[ -n "\$cg_path" && -r "/sys/fs/cgroup\${cg_path}/cpu.stat" ]]; then
            awk '/^usage_usec / { printf "%.4f", \$2 / 1000000.0 }' "/sys/fs/cgroup\${cg_path}/cpu.stat"
            return
        fi
        cg_path="\$(awk -F: '\$2 ~ /cpuacct/ {print \$3}' "/proc/\$pid/cgroup" | head -n1)"
        if [[ -n "\$cg_path" && -r "/sys/fs/cgroup/cpuacct\${cg_path}/cpuacct.usage" ]]; then
            awk '{ printf "%.4f", \$1 / 1000000000.0 }' "/sys/fs/cgroup/cpuacct\${cg_path}/cpuacct.usage"
            return
        fi
    fi
    if [[ -n "\$pid" && "\$pid" != "0" && -r "/proc/\$pid/stat" ]]; then
        local hz
        hz="\$(getconf CLK_TCK 2>/dev/null || echo 100)"
        awk -v hz="\$hz" '{ printf "%.4f", (\$14 + \$15) / hz }' "/proc/\$pid/stat"
        return
    fi
    echo "0.0000"
}

restore() {
    set +e
    for c in qw-bench-stt qw-bench-agent qw-bench-tts qw-bench-all; do
        \$D rm -f "\$c" >/dev/null 2>&1
    done
    if [[ "\$CLEANUP_IMAGES" == "1" ]]; then
        \$D rmi -f "\$IMG_STT" "\$IMG_AGENT" "\$IMG_TTS" "\$IMG_ALL" >/dev/null 2>&1
    fi
    if [[ "\$STOP_PROD" == "1" ]]; then
        \$D start "\$PROD" >/dev/null 2>&1
        status=""
        for _ in \$(seq 1 30); do
            status="\$(\$D inspect -f '{{.State.Status}}' "\$PROD" 2>/dev/null || true)"
            if [[ "\$status" == "running" ]]; then
                break
            fi
            sleep 0.5
        done
        echo ">> production \$PROD status: \${status:-unknown}" >&2
    fi
}
trap restore EXIT INT TERM

cpu_model="\$(grep -m1 '^model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | xargs || cat /proc/device-tree/model 2>/dev/null | tr -d '\0' || uname -m)"
cpu_cores="\$(nproc 2>/dev/null || echo '?')"
echo ">> Host CPU: \${cpu_model} (\${cpu_cores} cores, \$(uname -m))" >&2

if [[ "\$STOP_PROD" == "1" ]]; then
    echo ">> stopping production \$PROD" >&2
    \$D stop "\$PROD" >/dev/null
fi

# ---------------------------------------------------------------------------
# 1. Standalone containers
# ---------------------------------------------------------------------------
if [[ "\$SKIP_STANDALONE" != "1" ]]; then
    echo "### Standalone Containers"
    echo "| Container | Startup (ms) | Metric | Median Latency (ms) | Idle/Peak RSS (MiB) | CPU-s / req |"
    echo "| --- | ---: | --- | ---: | ---: | ---: |"

    # 1a. quickwah-stt (L=8) — smoke: jfk_short + jfk; full: silence + jfk_short + jfk
    \$D rm -f qw-bench-stt >/dev/null 2>&1 || true
    \$D run -d --name qw-bench-stt --network host \
        -e QUICKWAH_STT_LANGUAGE=en \
        -e QUICKWAH_STT_LAYERS=8 \
        -e QUICKWAH_STT_URI="tcp://127.0.0.1:\$STT_PORT" \
        "\$IMG_STT" >/dev/null
    ready_ms="\$(python3 scripts/bench_e2e_client.py wait-wyoming "\$STT_PORT" --timeout 30 | python3 -c 'import json,sys; print(json.load(sys.stdin)["ready_ms"])')"
    idle_mem="\$(container_mem_mib qw-bench-stt | cut -d/ -f1)"
    stt_clips="jfk_short jfk"
    stt_chunks="64"
    if [[ "\$TIER" == "full" ]]; then
        stt_clips="silence jfk_short jfk"
        stt_chunks="64 128"
    fi
    for clip in \$stt_clips; do
        clip_wav="\$WORK_DIR/tests/fixtures/\${clip}.wav"
        for chunk_ms in \$stt_chunks; do
            cpu0="\$(container_cpu_s qw-bench-stt)"
            stt_burst="\$(python3 scripts/bench_e2e_client.py stt "\$STT_PORT" "\$clip_wav" "\$RUNS" burst --warmup 1 --chunk-ms "\$chunk_ms")"
            cpu1="\$(container_cpu_s qw-bench-stt)"
            stt_live="\$(python3 scripts/bench_e2e_client.py stt "\$STT_PORT" "\$clip_wav" 2 live --warmup 0 --chunk-ms "\$chunk_ms")"
            peak_mem="\$(container_mem_mib qw-bench-stt | cut -d/ -f2)"
            burst_ms="\$(printf '%s' "\$stt_burst" | python3 -c 'import json,sys; print(json.load(sys.stdin)["median_ms"])')"
            live_ms="\$(printf '%s' "\$stt_live" | python3 -c 'import json,sys; print(json.load(sys.stdin)["median_ms"])')"
            cpu_per="\$(awk -v a="\$cpu0" -v b="\$cpu1" -v n="\$((RUNS + 1))" 'BEGIN { printf "%.2f", (b - a) / n }')"
            echo "   standalone stt \${clip}.wav (\${chunk_ms}ms) burst: \$stt_burst" >&2
            echo "   standalone stt \${clip}.wav (\${chunk_ms}ms) live:  \$stt_live" >&2
            echo "| \\\`quickwah-stt\\\` (L=8) | \$ready_ms | \${clip}.wav (\${chunk_ms}ms) burst / live | \${burst_ms} / \${live_ms} | \${idle_mem} / \${peak_mem} | \$cpu_per |"
        done
    done
    \$D rm -f qw-bench-stt >/dev/null

    # 1b. quickwah-agent — smoke: L=20 quickwah_compact; full: L=12/16/20 x compact & full prompts
    agent_depths="20"
    agent_prompts="quickwah_compact"
    if [[ "\$TIER" == "full" ]]; then
        agent_depths="\$DEPTHS"
        agent_prompts="quickwah_compact ha_assist_multi"
    fi
    for aL in \$agent_depths; do
        \$D rm -f qw-bench-agent >/dev/null 2>&1 || true
        \$D run -d --name qw-bench-agent --network host \
            -e QUICKWAH_AGENT_BIND="127.0.0.1:\$AGENT_PORT" \
            -e QUICKWAH_AGENT_DEPTH="\$aL" \
            "\$IMG_AGENT" >/dev/null
        ready_ms="\$(python3 scripts/bench_e2e_client.py wait-http "\$AGENT_PORT" --path /healthz --timeout 30 | python3 -c 'import json,sys; print(json.load(sys.stdin)["ready_ms"])')"
        idle_mem="\$(container_mem_mib qw-bench-agent | cut -d/ -f1)"
        for ap in \$agent_prompts; do
            cpu0="\$(container_cpu_s qw-bench-agent)"
            agent_out="\$(python3 scripts/bench_e2e_client.py agent "\$AGENT_PORT" "\$RUNS" --prompt "\$ap" --cold-runs 1)"
            cpu1="\$(container_cpu_s qw-bench-agent)"
            peak_mem="\$(container_mem_mib qw-bench-agent | cut -d/ -f2)"
            cold_ms="\$(printf '%s' "\$agent_out" | python3 -c 'import json,sys; print(json.load(sys.stdin)["cold_median_ms"])')"
            cached_ms="\$(printf '%s' "\$agent_out" | python3 -c 'import json,sys; print(json.load(sys.stdin)["cached_median_ms"])')"
            cpu_per="\$(awk -v a="\$cpu0" -v b="\$cpu1" -v n="\$((RUNS + 2))" 'BEGIN { printf "%.2f", (b - a) / n }')"
            echo "   standalone agent L=\$aL \$ap: \$agent_out" >&2
            echo "| \\\`quickwah-agent\\\` (L=\$aL) | \$ready_ms | \$ap cold / cached | \${cold_ms} / \${cached_ms} | \${idle_mem} / \${peak_mem} | \$cpu_per |"
        done
        \$D rm -f qw-bench-agent >/dev/null
    done

    # 1c. quickwah-tts (KittenTTS 2 Pico) — smoke: 1 confirmation line; full: voices x lengths
    \$D rm -f qw-bench-tts >/dev/null 2>&1 || true
    \$D run -d --name qw-bench-tts --network host \
        -e QUICKWAH_TTS_URI="tcp://127.0.0.1:\$TTS_PORT" \
        -e QUICKWAH_TTS_VOICE="\$TTS_VOICE" \
        "\$IMG_TTS" >/dev/null
    ready_ms="\$(python3 scripts/bench_e2e_client.py wait-wyoming "\$TTS_PORT" --timeout 60 | python3 -c 'import json,sys; print(json.load(sys.stdin)["ready_ms"])')"
    idle_mem="\$(container_mem_mib qw-bench-tts | cut -d/ -f1)"
    tts_voices="\$TTS_VOICE"
    tts_phrases=("Set all lights to 1%.")
    if [[ "\$TIER" == "full" ]]; then
        tts_voices="\$TTS_VOICE jasper"
        tts_phrases=(
            "Set all lights to 1%."
            "Outside is 34 °F and clear night."
            "Timer set for fifteen minutes. I will let you know when it finishes."
        )
    fi
    for tv in \$tts_voices; do
        for tp in "\${tts_phrases[@]}"; do
            cpu0="\$(container_cpu_s qw-bench-tts)"
            tts_out="\$(python3 scripts/bench_e2e_client.py tts "\$TTS_PORT" "\$RUNS" --warmup 1 --voice "\$tv" --text "\$tp")"
            cpu1="\$(container_cpu_s qw-bench-tts)"
            peak_mem="\$(container_mem_mib qw-bench-tts | cut -d/ -f2)"
            tts_ms="\$(printf '%s' "\$tts_out" | python3 -c 'import json,sys; print(json.load(sys.stdin)["median_ms"])')"
            tts_ttfa_ms="\$(printf '%s' "\$tts_out" | python3 -c 'import json,sys; print(json.load(sys.stdin)["first_chunk_median_ms"])')"
            tts_rtf="\$(printf '%s' "\$tts_out" | python3 -c 'import json,sys; print(json.load(sys.stdin)["median_rtf"])')"
            cpu_per="\$(awk -v a="\$cpu0" -v b="\$cpu1" -v n="\$((RUNS + 1))" 'BEGIN { printf "%.2f", (b - a) / n }')"
            echo "   standalone tts (\$tv): \$tts_out" >&2
            echo "| \\\`quickwah-tts\\\` (\$tv) | \$ready_ms | TTFA / total (RTF \$tts_rtf) | \${tts_ttfa_ms} / \${tts_ms} | \${idle_mem} / \${peak_mem} | \$cpu_per |"
        done
    done
    \$D rm -f qw-bench-tts >/dev/null
    echo ""
fi

# ---------------------------------------------------------------------------
# 2. All-in-one container (quickwah, target all) across Needle 3 ladder depths
# ---------------------------------------------------------------------------
echo "### All-in-One Container (quickwah) — End-to-End Voice Pipeline"
echo "| Depth | Cold Agent (ms) | Cached Agent (ms) | Cached tok/s | STT (ms) | TTS (ms) | Cold E2E Total (ms) | Cached E2E Total (ms) | Idle/Peak RSS (MiB) | CPU-s / E2E turn |"
echo "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"

for L in \$DEPTHS; do
    echo ">> starting qw-bench-all (Needle L=\$L)" >&2
    \$D rm -f qw-bench-all >/dev/null 2>&1 || true
    \$D run -d --name qw-bench-all --network host \
        -e QUICKWAH_STT_URI="tcp://127.0.0.1:\$STT_PORT" \
        -e QUICKWAH_STT_LANGUAGE=en \
        -e QUICKWAH_STT_LAYERS=8 \
        -e QUICKWAH_AGENT_BIND="127.0.0.1:\$AGENT_PORT" \
        -e QUICKWAH_AGENT_DEPTH="\$L" \
        -e QUICKWAH_TTS_URI="tcp://127.0.0.1:\$TTS_PORT" \
        -e QUICKWAH_TTS_VOICE="\$TTS_VOICE" \
        "\$IMG_ALL" >/dev/null

    python3 scripts/bench_e2e_client.py wait-wyoming "\$STT_PORT" --timeout 60 >/dev/null
    python3 scripts/bench_e2e_client.py wait-http "\$AGENT_PORT" --path /healthz --timeout 60 >/dev/null
    python3 scripts/bench_e2e_client.py wait-wyoming "\$TTS_PORT" --timeout 60 >/dev/null

    idle_mem="\$(container_mem_mib qw-bench-all | cut -d/ -f1)"
    cpu0="\$(container_cpu_s qw-bench-all)"
    e2e_out="\$(python3 scripts/bench_e2e_client.py e2e \
        --stt-port "\$STT_PORT" \
        --agent-port "\$AGENT_PORT" \
        --tts-port "\$TTS_PORT" \
        --wav "\$WAV" \
        --runs "\$RUNS" \
        --stt-mode burst \
        --prompt "\$PROMPT" \
        --voice "\$TTS_VOICE")"
    cpu1="\$(container_cpu_s qw-bench-all)"
    peak_mem="\$(container_mem_mib qw-bench-all | cut -d/ -f2)"

    cpu_per="\$(awk -v a="\$cpu0" -v b="\$cpu1" -v n="\$RUNS" 'BEGIN { printf "%.2f", (b - a) / (n + 1.5) }')"

    echo "   all L=\$L: \$e2e_out" >&2
    python3 - "\$L" "\$e2e_out" "\$idle_mem" "\$peak_mem" "\$cpu_per" <<'PY'
import json, sys
L, raw, idle_m, peak_m, cpu_s = sys.argv[1:]
d = json.loads(raw)
toks = d.get("agent_completion_tokens", 0)
cached_agent = d.get("cached_agent_median_ms", 0.0)
tok_s = (toks / (cached_agent / 1000.0)) if cached_agent > 0 and toks > 0 else 0.0
print(
    f"| \`L={L}\` | {d['cold_agent_ms']} | {cached_agent} | {tok_s:.1f} | "
    f"{d['cached_stt_median_ms']} | {d['cached_tts_median_ms']} | "
    f"{d['cold_total_ms']} | **{d['cached_total_median_ms']}** | "
    f"{idle_m} / {peak_m} | {cpu_s} |"
)
PY
    \$D rm -f qw-bench-all >/dev/null
done
EOF
}

if [[ "$TARGET" == "desktop" ]]; then
    emit_runner "docker" "0" "" "$REPO" "$REPO/tests/fixtures/jfk_short.wav" "0" | bash -s
else
    SSH_OPTS=(-o BatchMode=yes -o LogLevel=ERROR)
    if [[ "$TARGET" == "nas" ]]; then
        resolve_nas_ssh
        REMOTE_SSH="$NAS_SSH"
        REMOTE_DOCKER="${NAS_DOCKER:-sudo /usr/local/bin/docker}"
        STOP_PROD="1"
        PROD_NAME="${NAS_PROD_NAME:-quickwah}"
    else
        resolve_pi4_ssh
        REMOTE_SSH="$PI4_SSH"
        REMOTE_DOCKER="${PI4_DOCKER:-docker}"
        STOP_PROD="0"
        PROD_NAME=""
    fi

    echo ">> loading images onto $TARGET" >&2
    docker save "$IMG_STT" "$IMG_AGENT" "$IMG_TTS" "$IMG_ALL" \
        | ssh "${SSH_OPTS[@]}" "$REMOTE_SSH" "$REMOTE_DOCKER load" >&2

    echo ">> uploading benchmark client & fixtures onto $TARGET" >&2
    tar -cf - tests/fixtures/silence.wav tests/fixtures/jfk_short.wav tests/fixtures/jfk.wav scripts/bench_e2e_client.py \
        | ssh "${SSH_OPTS[@]}" "$REMOTE_SSH" \
        'rm -rf ~/quickwah-e2e-bench && mkdir -p ~/quickwah-e2e-bench && tar -xf - -C ~/quickwah-e2e-bench'

    REMOTE_HOME="$(ssh "${SSH_OPTS[@]}" "$REMOTE_SSH" 'pwd')"
    REMOTE_WORK="$REMOTE_HOME/quickwah-e2e-bench"

    emit_runner \
        "$REMOTE_DOCKER" \
        "$STOP_PROD" \
        "$PROD_NAME" \
        "$REMOTE_WORK" \
        "$REMOTE_WORK/tests/fixtures/jfk_short.wav" \
        "1" \
        | ssh "${SSH_OPTS[@]}" "$REMOTE_SSH" bash -s

    ssh "${SSH_OPTS[@]}" "$REMOTE_SSH" 'rm -rf ~/quickwah-e2e-bench' >/dev/null 2>&1 || true
fi
