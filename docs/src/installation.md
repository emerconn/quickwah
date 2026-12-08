# Installation

`quickwah` ships four multi-architecture (`linux/amd64` baseline x86-64 + `linux/arm64`), non-root (`10001:10001`) `FROM scratch` container images on GitHub Container Registry with pinned model weights baked in:

| Variant | Container Image | Entrypoint | Default Port(s) | Baked-in Model(s) | Size (Unpacked / Pull) |
| --- | --- | --- | --- | --- | ---: |
| **All-in-One** *(default build target)* | `ghcr.io/emerconn/quickwah` | `/quickwah` | `10300` (STT), `10301` (TTS), `8080` (Agent) | `whistle.cact`, `needle3.cact`, `kitten-tts-2-pico` | **99.4 / 85.4 MB** |
| **STT** | `ghcr.io/emerconn/quickwah-stt` | `/quickwah-stt` | `10300` (Wyoming TCP) | `/models/whistle.cact` | **20.1 / 17.5 MB** |
| **Conversation Agent** | `ghcr.io/emerconn/quickwah-agent` | `/quickwah-agent` | `8080` (HTTP `/v1/chat/completions`) | `/models/needle3.cact` | **38.4 / 35.1 MB** |
| **TTS** | `ghcr.io/emerconn/quickwah-tts` | `/quickwah-tts` | `10301` (Wyoming TCP) | `/models/kitten-tts` (`kitten-tts-2-pico`) | **45.1 / 34.9 MB** |

Each package publishes standard version tags (`:latest`, `:vX.Y.Z`, `:vX.Y`, `:sha-<short>`), alongside static Linux musl tarballs (`quickwah-vX.Y.Z-linux-{amd64,arm64}.tar.gz` and `quickwah-{stt,agent,tts}-vX.Y.Z-linux-{amd64,arm64}.tar.gz`) on GitHub Releases.

## Docker Compose (Recommended)

### All-in-One (`quickwah`)

Runs STT, Conversation Agent, and TTS in a single container with one shared `rayon` thread pool and one Home Assistant WebSocket entity cache:

```yaml
services:
  quickwah:
    image: ghcr.io/emerconn/quickwah:latest
    restart: unless-stopped
    read_only: true
    ports:
      - "127.0.0.1:10300:10300" # Wyoming STT
      - "127.0.0.1:10301:10301" # Wyoming TTS
      - "127.0.0.1:10302:8080"  # OpenAI-compatible Conversation Agent
    environment:
      QUICKWAH_STT_LANGUAGE: en
      QUICKWAH_HA_URL: http://homeassistant.local:8123
      QUICKWAH_HA_TOKEN: ${QUICKWAH_HA_TOKEN}
      # Optional tuning:
      # QUICKWAH_THREADS: "4"
      # QUICKWAH_STT_LAYERS: "8"
      # QUICKWAH_AGENT_DEPTH: "12"
      # QUICKWAH_TTS_VOICE: "eleanor"
```

### Standalone Components

Deploy only the stages you need alongside existing Home Assistant voice components:

```yaml
services:
  quickwah-stt:
    image: ghcr.io/emerconn/quickwah-stt:latest
    restart: unless-stopped
    read_only: true
    ports:
      - "127.0.0.1:10300:10300"
    environment:
      QUICKWAH_STT_LANGUAGE: en
      QUICKWAH_HA_URL: http://homeassistant.local:8123
      QUICKWAH_HA_TOKEN: ${QUICKWAH_HA_TOKEN}
      # QUICKWAH_STT_LAYERS: "8"
      # QUICKWAH_STT_EXTRA_KEYWORDS: "kitchen,living room,thermostat"

  quickwah-agent:
    image: ghcr.io/emerconn/quickwah-agent:latest
    restart: unless-stopped
    read_only: true
    ports:
      - "127.0.0.1:10302:8080"
    environment:
      QUICKWAH_HA_URL: http://homeassistant.local:8123
      QUICKWAH_HA_TOKEN: ${QUICKWAH_HA_TOKEN}
      # QUICKWAH_AGENT_DEPTH: "12"
      # QUICKWAH_AGENT_API_KEY: ${QUICKWAH_AGENT_API_KEY}

  quickwah-tts:
    image: ghcr.io/emerconn/quickwah-tts:latest
    restart: unless-stopped
    read_only: true
    ports:
      - "127.0.0.1:10301:10301"
    environment:
      QUICKWAH_TTS_VOICE: eleanor
      # Optional: mount KittenTTS 2 Nano instead of the baked-in Pico weights
      # QUICKWAH_TTS_MODEL_DIR: /models/kitten-tts-nano
    # volumes:
    #   - ./models/kitten-tts-2-nano:/models/kitten-tts-nano:ro
```

Start the service(s):

```bash
docker compose up -d
```

> If Home Assistant runs on another host on your LAN, bind to `10300:10300` / `10301:10301` / `10302:8080` (or your LAN IP) instead of `127.0.0.1`.

## Docker CLI

All-in-one:

```bash
docker run -d \
  --name quickwah \
  --restart unless-stopped \
  --read-only \
  -p 10300:10300 \
  -p 10301:10301 \
  -p 10302:8080 \
  -e QUICKWAH_STT_LANGUAGE=en \
  -e QUICKWAH_HA_URL=http://homeassistant.local:8123 \
  -e QUICKWAH_HA_TOKEN="${QUICKWAH_HA_TOKEN}" \
  ghcr.io/emerconn/quickwah:latest
```

Standalone STT:

```bash
docker run -d \
  --name quickwah-stt \
  --restart unless-stopped \
  --read-only \
  -p 10300:10300 \
  -e QUICKWAH_STT_LANGUAGE=en \
  ghcr.io/emerconn/quickwah-stt:latest
```

## Kubernetes

All containers run as non-root UID/GID `10001` with a read-only root filesystem:

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: quickwah
spec:
  replicas: 1
  selector:
    matchLabels:
      app: quickwah
  template:
    metadata:
      labels:
        app: quickwah
    spec:
      securityContext:
        runAsNonRoot: true
        runAsUser: 10001
        runAsGroup: 10001
      containers:
        - name: quickwah
          image: ghcr.io/emerconn/quickwah:latest
          ports:
            - containerPort: 10300
              name: wyoming-stt
            - containerPort: 10301
              name: wyoming-tts
            - containerPort: 8080
              name: agent-http
          env:
            - name: QUICKWAH_STT_LANGUAGE
              value: "en"
          securityContext:
            allowPrivilegeEscalation: false
            readOnlyRootFilesystem: true
            capabilities:
              drop: ["ALL"]
          resources:
            requests:
              cpu: 200m
              memory: 256Mi
            limits:
              memory: 512Mi
```

*(For standalone `quickwah-stt`, `requests.memory: 64Mi` and `limits.memory: 128Mi` are sufficient.)*

## Building from Source

### 1. Multi-Target Docker Build

All four container targets build from the single root `Dockerfile`:

```bash
# All-in-one (default target)
docker build --target all -t quickwah:all .

# Standalone targets
docker build --target stt -t quickwah:stt .
docker build --target agent -t quickwah:agent .
docker build --target tts -t quickwah:tts .
```

To bake `kitten-tts-2-nano` instead of the default `kitten-tts-2-pico`, pass `TTS_MODEL_BASE_URL`, `TTS_WEIGHTS_FILE`, and `TTS_*_SHA256` build args (or mount a custom model directory at runtime via `QUICKWAH_TTS_MODEL_DIR`).

### 2. Feature-Gated Cargo Builds

`crates/quickwah` exposes four feature-gated binaries so standalone builds never compile or link unrelated engines:

```bash
# All-in-One (default feature: all = stt + agent + tts)
cargo build --release --locked -p quickwah --bin quickwah

# Standalone STT
cargo build --release --locked -p quickwah --no-default-features --features stt --bin quickwah-stt

# Standalone Conversation Agent
cargo build --release --locked -p quickwah --no-default-features --features agent --bin quickwah-agent

# Standalone TTS
cargo build --release --locked -p quickwah --no-default-features --features tts --bin quickwah-tts
```

For fully static musl binaries (as shipped in the `FROM scratch` images and GitHub Release tarballs):

```bash
# Replace x86_64 with aarch64 for ARM64
RUSTFLAGS="-C target-feature=+crt-static" \
  cargo build --release --locked -p quickwah --no-default-features --features all \
  --bin quickwah --target x86_64-unknown-linux-musl
```

### 3. Downloading Model Weights Manually

If running a binary outside Docker, download the pinned model weights:

```bash
mkdir -p models
curl -fsSL -o models/whistle.cact \
  "https://huggingface.co/Cactus-Compute/whistle/resolve/88cb00eeb8928ddbcd410b491584f938ba030b07/whistle.cact"
printf '%s  models/whistle.cact\n' \
  "b6e02f048568ac5d01a2042556c658061e699acbc0aa2a1439f52f3d461dffeb" | sha256sum -c -
```

See [Needle 3 Specification](needle-spec.md) and [TTS Specification](tts-spec.md) for the pinned `needle3.cact` and `kitten-tts-2-pico` / `kitten-tts-2-nano` download URLs and checksums.
