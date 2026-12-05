# wyoming-whistle

Pure-Rust [Wyoming Protocol](https://github.com/rhasspy/wyoming) speech-to-text server powered by [Cactus Whistle](https://huggingface.co/Cactus-Compute/whistle) (`whistle.cact`, 16.9 MB), with zero Python, zero C/C++ FFI, and zero OpenSSL dependencies.

Ships as a multi-arch (`linux/amd64`, `linux/arm64`) `FROM scratch` container with `whistle.cact` baked into its own cached layer, runtime-dispatched SIMD (**AVX2+FMA**, **SSSE3/SSE4.1** for non-AVX CPUs like Celeron J4125, and **ARM64 NEON/dotprod**), live Wyoming transcript streaming, and Home Assistant WebSocket keyword biasing.

## Live Streaming & Long-Form Audio (`v0.2.1`)

- **Wyoming transcript streaming**: Advertises `supports_transcript_streaming: true` in `info` and emits `transcript-start`, cumulative `transcript-chunk` updates during live speech, the final `transcript` on `audio-stop`, and `transcript-stop`.
- **2-pass word commitment**: Uses a LocalAgreement-2 sliding commitment strategy so only words confirmed across consecutive decode passes are emitted as `transcript-chunk` updates (zero flicker), while the final `transcript` on `audio-stop` returns the full finalized text.
- **Zero-penalty streaming (`v0.2.1`)**: Interim streaming passes use lightweight greedy decoding capped at 4 decoder layers, cooperatively cancel in-flight work immediately upon `audio-stop`, and apply a wall-clock burst gate so rapid non-real-time bursts skip redundant interim passes while preserving full-quality final decoding.
- **>30 s sliding window carry-over**: Long utterances exceeding the model's 30-second encoder window automatically roll at 28 seconds with a 1.5-second tail overlap and 1–3 word boundary deduplication, avoiding truncation or repeated boundary words.
- **Batch fallback**: Pass `--no-streaming` or `WHISTLE_STREAMING=false` to advertise `supports_transcript_streaming: false` and emit only the final `transcript` on `audio-stop`.

## Benchmarks

### Low-Power NAS — Synology DS920+ (Intel Celeron J4125, 4-core x86-64, SSE4.1 / no AVX)

Measured end-to-end over Wyoming TCP (`1` warm-up + `2` timed runs, `WHISTLE_LANGUAGE=en`) comparing the Python reference container against `ghcr.io/emerconn/wyoming-whistle`:

| Metric | Python `arpena/whistle-wyoming:0.3.0` | Rust `v0.2.1` (`L=8`, streaming on) | Rust `v0.1.0` (`WHISTLE_LAYERS=6`) |
| --- | ---: | ---: | ---: |
| Container image size | 184 MB | **20.2 MB** (9.1× smaller, weights baked in) | 20.1 MB |
| Container startup (`docker run` → `describe`) | 1,444 ms (warm cache, HF HEAD check) | **355 ms** (**4.1× faster**, ~32 ms in-container) | ~355 ms |
| RSS (idle / post-request) | 56.9 MiB / 65.5 MiB | **29.4 MiB / 45.9 MiB** | — / 45.7 MiB |
| `jfk_short.wav` (3.75 s, burst) | 2,331 ms (1.6× RT) | **723 ms** (5.2× RT, **3.22× faster**) | **646 ms** (5.8× RT, **3.61× faster**) |
| `jfk.wav` (11.0 s, burst) | 7,348 ms (1.5× RT) | **2,433 ms** (4.5× RT, **3.02× faster**) | **2,126 ms** (5.2× RT, **3.46× faster**) |

#### Live 1× Real-Time Streaming on Celeron J4125 (`v0.2.1`, 100 ms chunks paced every 100 ms)

| Clip | Time to First `transcript-chunk` | End-of-Speech Tail (`audio-stop` → `transcript`) | vs `v0.2.0` Tail |
| --- | ---: | ---: | ---: |
| `jfk_short.wav` (3.75 s) | **2,249 ms** (2 live chunks) | **715 ms** (matches burst) | — |
| `jfk.wav` (11.0 s) | **2,248 ms** (5 live chunks) | **2,453 ms** (matches burst) | **-1.56 s (-38.9%)** |

Transcripts matched verbatim between Python, Rust burst (`L=8`), and Rust live streaming (`v0.2.1`, `L=8`) on both clips.

### Desktop CPU — AMD Ryzen 9 5950X (x86-64, AVX2+FMA)

| Clip | Wall-Clock Latency | Real-Time Factor |
| --- | ---: | ---: |
| `silence.wav` (1.0 s, silence gate) | **0.61 ms** | — |
| `jfk_short.wav` (3.75 s, Docker E2E TCP) | **168.8 ms** | **22.2× RT** |
| `jfk_short.wav` (3.75 s, `L=8` / `L=6` / `L=4`) | **183.5 / 158.6 / 142.0 ms** | **20.4–26.4× RT** |
| `jfk.wav` (11.0 s, `L=8`) | **522.0 ms** | **21.1× RT** |

## Workspace Layout

- [`crates/whistle-engine`](crates/whistle-engine): Pure-Rust Cactus Whistle inference engine (no async, no network, no FFI).
- [`crates/wyoming-whistle`](crates/wyoming-whistle): Wyoming TCP STT server with optional Home Assistant WebSocket entity syncing for Aho-Corasick keyword biasing.

## CLI & Environment Reference

Drop-in compatible with `arpena/whistle-wyoming` flags and environment variables, plus engine tuning options:

| Flag | Environment Variable | Default | Description |
| --- | --- | --- | --- |
| `--uri` | `WYOMING_URI` | `tcp://0.0.0.0:10300` | Wyoming server bind URI |
| `--model` | `WHISTLE_MODEL_PATH` | `/models/whistle.cact` | Path to `whistle.cact` weights file (baked into the image) |
| `--language` | `WHISTLE_LANGUAGE` | *(auto-detect)* | Forced ISO 639-1 language (`en`, `de`, `fr`, `es`, `it`, `nl`, `pl`) to skip language-ID latency |
| `--layers` | `WHISTLE_LAYERS` | `8` | Decoder layers to execute (`2..=8`, Whistle intelligence ladder) |
| `--threads` | `WHISTLE_THREADS` | *(auto)* | Rayon worker thread count for inference |
| `--ha-url` | `HA_URL` | *(none)* | Home Assistant URL (`http://`, `https://`, `ws://`, or `wss://`) |
| `--ha-token` | `HA_TOKEN` | *(none)* | Home Assistant long-lived access token (never logged) |
| `--ha-refresh-secs` | `WHISTLE_REFRESH_SECS` | `3600` | Seconds between Home Assistant entity keyword refreshes |
| `--extra-keywords` | `WHISTLE_EXTRA_KEYWORDS` | *(none)* | Comma-separated extra keywords to bias during beam search |
| `--max-concurrent` | `WHISTLE_MAX_CONCURRENT` | `1` | Max concurrent inference requests |
| `--stream-interval-ms` | `WHISTLE_STREAM_INTERVAL_MS` | `1000` | Interim streaming decode cadence in milliseconds (must be `>= 250`) |
| `--no-streaming` | `WHISTLE_STREAMING` | `true` | Disable Wyoming transcript streaming (`WHISTLE_STREAMING=false` or `--no-streaming`) |
| *(env only)* | `RUST_LOG` | `info` | Tracing filter level (`error`, `warn`, `info`, `debug`, `trace`) |

## Docker Compose Example

```yaml
services:
  whistle:
    image: ghcr.io/emerconn/wyoming-whistle:v0.2.1
    restart: unless-stopped
    read_only: true
    ports:
      - "127.0.0.1:10300:10300"
    environment:
      WHISTLE_LANGUAGE: en
      HA_URL: http://homeassistant.local:8123
      HA_TOKEN: ${HA_TOKEN}
      # Optional tuning:
      # WHISTLE_LAYERS: "8"
      # WHISTLE_EXTRA_KEYWORDS: "kitchen,living room,thermostat"
```

## License

Dual-licensed under MIT OR Apache-2.0. See [LICENSE](LICENSE) for details and third-party model weight notices.
