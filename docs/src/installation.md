# Installation

`quickwah` ships as a multi-architecture (`linux/amd64` and `linux/arm64`) `FROM scratch` container image on GitHub Container Registry (`ghcr.io/emerconn/quickwah`) with the `whistle.cact` model weights baked in.

## Docker Compose (Recommended)

```yaml
services:
  quickwah:
    image: ghcr.io/emerconn/quickwah:latest
    restart: unless-stopped
    read_only: true
    ports:
      - "127.0.0.1:10300:10300"
    environment:
      QUICKWAH_LANGUAGE: en
      # Optional: sync Home Assistant entity names for keyword biasing
      HA_URL: http://homeassistant.local:8123
      HA_TOKEN: ${HA_TOKEN}
      # Optional tuning:
      # QUICKWAH_LAYERS: "8"
      # QUICKWAH_EXTRA_KEYWORDS: "kitchen,living room,thermostat"
```

Start the service:

```bash
docker compose up -d
```

> If Home Assistant runs on another host on your LAN, bind to `10300:10300` (or your LAN IP) instead of `127.0.0.1:10300`.

## Docker CLI

```bash
docker run -d \
  --name quickwah \
  --restart unless-stopped \
  --read-only \
  -p 10300:10300 \
  -e QUICKWAH_LANGUAGE=en \
  ghcr.io/emerconn/quickwah:latest
```

## Kubernetes

The container runs as non-root UID/GID `10001`, requires no writable filesystem, and uses ~32–60 MiB of RAM:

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
              name: wyoming
          env:
            - name: QUICKWAH_LANGUAGE
              value: "en"
          securityContext:
            allowPrivilegeEscalation: false
            readOnlyRootFilesystem: true
            capabilities:
              drop: ["ALL"]
          resources:
            requests:
              cpu: 100m
              memory: 64Mi
            limits:
              memory: 128Mi
```

## Building from Source

### 1. Download `whistle.cact`

Download and verify the pinned Cactus Whistle model weights:

```bash
mkdir -p models
curl -fsSL -o models/whistle.cact \
  "https://huggingface.co/Cactus-Compute/whistle/resolve/88cb00eeb8928ddbcd410b491584f938ba030b07/whistle.cact"
printf '%s  models/whistle.cact\n' \
  "b6e02f048568ac5d01a2042556c658061e699acbc0aa2a1439f52f3d461dffeb" | sha256sum -c -
```

### 2. Compile and Run

```bash
cargo build --release --locked --bin quickwah
./target/release/quickwah --model models/whistle.cact --language en
```

For a fully static musl binary (as shipped in the `FROM scratch` container):

```bash
# Replace x86_64 with aarch64 for ARM64
RUSTFLAGS="-C target-feature=+crt-static" \
  cargo build --release --locked --bin quickwah --target x86_64-unknown-linux-musl
```
