# Installation

Quickwah ships four multi-architecture (`linux/amd64` + `linux/arm64`), non-root (`10001:10001`), read-only `FROM scratch` container images on GHCR with pinned model weights baked in:

| Variant | Container Image | Default Port(s) | Baked-in Model(s) | Size (Unpacked / Pull) |
| --- | --- | --- | --- | ---: |
| **All-in-One** | `ghcr.io/emerconn/quickwah` | `10300` (STT), `8080` (Agent), `10200` (TTS) | `whistle.cact`, `needle3.cact`, `kitten-tts-2-pico` | **100.4 / 85.8 MB** |
| **STT** | `ghcr.io/emerconn/quickwah-stt` | `10300` (Wyoming TCP) | `whistle.cact` | **20.4 / 17.6 MB** |
| **Conversation Agent** | `ghcr.io/emerconn/quickwah-agent` | `8080` (HTTP `/v1/chat/completions`) | `needle3.cact` | **38.8 / 35.2 MB** |
| **TTS** | `ghcr.io/emerconn/quickwah-tts` | `10200` (Wyoming TCP) | `kitten-tts-2-pico` | **45.5 / 35.1 MB** |

Tags published per image: `:latest`, `:vX.Y.Z`, `:vX.Y`, and `:sha-<short>`. Static Linux musl binary tarballs and the Home Assistant integration bundle (`quickwah-ha-integration.zip`, ~80 KiB) are published on [GitHub Releases](https://github.com/emerconn/quickwah/releases).

## Docker Compose

### All-in-One

Runs STT, Conversation Agent, and TTS in a single container with one shared thread pool and one Home Assistant WebSocket entity cache:

```yaml
services:
  quickwah:
    image: ghcr.io/emerconn/quickwah:latest
    restart: unless-stopped
    read_only: true
    ports:
      - "127.0.0.1:10300:10300" # Wyoming STT
      - "127.0.0.1:8080:8080"   # Conversation Agent
      - "127.0.0.1:10200:10200" # Wyoming TTS
    environment:
      QUICKWAH_STT_LANGUAGE: en
      QUICKWAH_HA_URL: http://homeassistant.local:8123
      QUICKWAH_HA_TOKEN: ${QUICKWAH_HA_TOKEN}
```

### Standalone Components

Deploy only the stages you want:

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

  quickwah-agent:
    image: ghcr.io/emerconn/quickwah-agent:latest
    restart: unless-stopped
    read_only: true
    ports:
      - "127.0.0.1:8080:8080"
    environment:
      QUICKWAH_HA_URL: http://homeassistant.local:8123
      QUICKWAH_HA_TOKEN: ${QUICKWAH_HA_TOKEN}

  quickwah-tts:
    image: ghcr.io/emerconn/quickwah-tts:latest
    restart: unless-stopped
    read_only: true
    ports:
      - "127.0.0.1:10200:10200"
    environment:
      QUICKWAH_TTS_VOICE: eleanor
```

Start and verify:

```bash
docker compose up -d
curl http://127.0.0.1:8080/healthz
# {"status":"ok","version":"0.15.1"}
```

> **Remote Home Assistant host:** Bind to `10300:10300` / `8080:8080` / `10200:10200` (or your LAN IP) instead of `127.0.0.1`. If port `8080` is already taken on your host, remap the host side (e.g. `127.0.0.1:10400:8080`) or set `QUICKWAH_AGENT_BIND` when using `network_mode: host`.

## Home Assistant Integration

Install the `Quickwah` custom integration for guided setup, the compact local tool-calling API, and built-in version/update tracking:

### Option 1: HACS
1. Open **HACS → Integrations → ⋮ → Custom repositories**.
2. Add `https://github.com/emerconn/quickwah` as category **Integration** and install **Quickwah**.
3. Restart Home Assistant.

### Option 2: Release Zip (Manual)
1. Download `quickwah-ha-integration.zip` from the [latest GitHub Release](https://github.com/emerconn/quickwah/releases/latest).
2. Extract its contents into `/config/custom_components/quickwah/` on your Home Assistant host:
   ```bash
   mkdir -p /config/custom_components/quickwah
   unzip -o quickwah-ha-integration.zip -d /config/custom_components/quickwah
   ```
3. Restart Home Assistant.

Next, go to **Settings → Devices & services → + Add integration → Quickwah** — see [Usage & Configuration](usage.md) for the 3-step setup wizard.

## Docker CLI

All-in-one:

```bash
docker run -d \
  --name quickwah \
  --restart unless-stopped \
  --read-only \
  -p 10300:10300 \
  -p 8080:8080 \
  -p 10200:10200 \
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
            - containerPort: 8080
              name: agent-http
            - containerPort: 10200
              name: wyoming-tts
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

*(For standalone `quickwah-stt`, `requests.memory: 64Mi` and `limits.memory: 128Mi` are enough.)*

## Building from Source

### Multi-Target Docker Build

All four container targets build from the root `Dockerfile`:

```bash
docker build --target all -t quickwah:all .
docker build --target stt -t quickwah:stt .
docker build --target agent -t quickwah:agent .
docker build --target tts -t quickwah:tts .
```

To bake `kitten-tts-2-nano` instead of the default `kitten-tts-2-pico`, pass `TTS_MODEL_BASE_URL`, `TTS_WEIGHTS_FILE`, and `TTS_*_SHA256` build args—or mount a model directory at runtime via `QUICKWAH_TTS_MODEL_DIR`.

### Feature-Gated Cargo Builds

Standalone builds only compile the engines you select:

```bash
# All-in-One (default feature: all = stt + agent + tts)
cargo build --release --locked -p quickwah --bin quickwah

# Standalone targets
cargo build --release --locked -p quickwah --no-default-features --features stt --bin quickwah-stt
cargo build --release --locked -p quickwah --no-default-features --features agent --bin quickwah-agent
cargo build --release --locked -p quickwah --no-default-features --features tts --bin quickwah-tts
```

Static musl binaries (replace `x86_64` with `aarch64` for ARM64):

```bash
RUSTFLAGS="-C target-feature=+crt-static" \
  cargo build --release --locked -p quickwah --no-default-features --features all \
  --bin quickwah --target x86_64-unknown-linux-musl
```

### Manual Model Weights

If running binaries outside Docker, download the pinned `whistle.cact` weights:

```bash
mkdir -p models
curl -fsSL -o models/whistle.cact \
  "https://huggingface.co/Cactus-Compute/whistle/resolve/88cb00eeb8928ddbcd410b491584f938ba030b07/whistle.cact"
printf '%s  models/whistle.cact\n' \
  "b6e02f048568ac5d01a2042556c658061e699acbc0aa2a1439f52f3d461dffeb" | sha256sum -c -
```

See [Needle 3 Specification](needle-spec.md) and [TTS Specification](tts-spec.md) for `needle3.cact` and `kitten-tts-2-pico` / `kitten-tts-2-nano` URLs and checksums.
