# Built-in Web UI (All-in-One)

The all-in-one **`quickwah`** binary includes an embedded real-time profiler, model explorer, and dry-run sandbox served directly from the agent HTTP port at **`http://<host>:8080/`**.

The interface is compiled from a lightweight **Svelte 5** single-page app (`web/`) with zero external fonts, CDNs, or runtime network fetches—so it works 100% offline on an air-gapped smart-home LAN—and is baked straight into the Rust binary via `include_bytes!`.

> **All-in-One exclusive:** The Web UI is compiled and served **only** in the all-in-one `quickwah` binary (`--features all`). Standalone `quickwah-stt`, `quickwah-agent`, and `quickwah-tts` binaries remain completely UI-free (standalone `quickwah-agent` returns `404` on `/` and `/api/ui/*`).

> [!WARNING]
> **Security & LAN Privacy (Unauthenticated `:8080` Exposure):** In v1, the embedded Web UI is served without authentication on the same `:8080` port used by `/v1/chat/completions`. Any unauthenticated client on your network that can reach `:8080` can:
>
> - Read recent in-memory voice turn transcripts and traces from the turn ring buffer (`GET /api/ui/turns`).
> - Inspect shortlisted Home Assistant entity/area/floor names and compiled STT bias keywords (`GET /api/ui/state`, `GET /api/ui/turns`).
> - Subscribe to live Server-Sent Events telemetry and toggle tensor capture (`GET /api/ui/events`, `POST /api/ui/capture`).
> - Invoke CPU-bound dry-run sandbox endpoints (`POST /api/ui/sandbox/*`).
>
> **What v1 already guarantees:** Standalone `quickwah-stt`, `quickwah-agent`, and `quickwah-tts` binaries never expose the UI; `QUICKWAH_HA_TOKEN`, `QUICKWAH_AGENT_API_KEY`, and HTTP `Authorization` headers are never exposed in UI responses, SSE streams, or logs; and sandbox agent/pipeline runs are strictly dry-run with **zero Home Assistant device mutations**. Keep `:8080` bound to `127.0.0.1` (the Docker Compose default) or restrict LAN access via firewall/reverse proxy. Planned authentication (`--ui-auth-token`), listener separation (`--no-ui` / `--ui-bind`), and transcript redaction controls are tracked in [issue #293](https://github.com/emerconn/quickwah/issues/293).

## Zero-Overhead-When-Idle Trace Gating

Detailed tensor and diagnostic capture (mel spectrograms, per-token grammar logit candidates, prosody curves, and waveform peaks) is strictly gated so normal voice turns stay fast when nobody is inspecting the UI:

- **Idle (default):** When no browser is connected to the SSE stream (`GET /api/ui/events`) and **Capture Detailed Tensors** is off, live Wyoming STT/TTS and `/v1/chat/completions` turns skip trace allocation completely.
- **Active inspection:** Connecting a browser tab, toggling **Capture Detailed Tensors** (`POST /api/ui/capture`), or running an explicit dry-run sandbox request (`/api/ui/sandbox/*`) enables full per-stage X-Ray capture.
- **In-memory only:** Recent turns live in a bounded **24-turn in-memory ring buffer** (never written to disk, preserving `read_only: true` container operation) alongside live hardware telemetry (runtime CPU SIMD tier such as `AVX2+FMA`, `SSSE3/SSE4.1`, or `ARM64 NEON`, `rayon` thread count, and process RSS).

## Interactive Views

### 1. Live Turn Waterfall & Shared HA Cache
- **End-to-End Pipeline Waterfall:** Breaks down every turn in milliseconds across `Wyoming Audio In` → `Whistle Mel` → `Whistle Encoder` → `Beam Decode` → `HA Hybrid Shortlist` → `Needle 3 Prefill (Prefix KV Hit/Miss)` → `Constrained Decode` → `KittenTTS G2P` → `BERT + Prosody` → `ISTFT Vocoder`, showing total latency and real-time factor (RTF) with click-through to each stage's X-Ray tab.
- **Shared Home Assistant Cache:** Displays synced `HaRegistry` entity, area, and floor counts, domain distribution, compiled STT `KeywordAutomaton` count and sample keywords, and `PrefixKvCache` hit rate, paired with a 24-turn history selector.

### 2. Whistle STT Spectrogram & Keyword Automaton X-Ray
- **Waveform & Log-Mel Spectrogram:** Synchronized 16 kHz audio waveform peaks and 80-bin Log-Mel heatmap overlaid with **80 ms Conv-Stem** frame ticks showing how 3× stride-2 convolutions compress 10 ms mel frames 8× before the 8-layer encoder.
- **Decoding & Keyword Biasing:** Displays active decoder depth (`2..=8`), detected/forced language badge, streaming partial transcript timeline, top beam-search hypotheses (`score`, `acoustic_logprob`, `keyword_bonus`), and exact Home Assistant `KeywordAutomaton` boosts that fired during beam search.

### 3. Needle 3 Shortlisting, 20-Layer Ladder, Grammar Mask & Dual-Confidence X-Ray
- **HA Hybrid Shortlisting Funnel:** Visualizes narrowing from the full Home Assistant catalog to top shortlisted entities and tools with stacked lexical and `cactus_embed` cosine similarity scores.
- **Wire Prompt & Prefix KV Cache Map:** Distinguishes reused int8 `PrefixKvCache` prompt tokens from newly prefilled turn tokens.
- **20-Layer `NEEDLE3_LADDER_ORDER` & Engram Diagram:** Maps all 20 blocks (`0..19`), highlighting active vs. skipped/unpaged `mmap` blocks at `--agent-depth`, the 5 bigram/trigram hash Engram sites (`3, 7, 11, 15, 19`), sliding-window (`1024`) vs. global-attention layers (`4, 9, 14, 19`), and exact cold `mmap` RAM saved.
- **Interactive Grammar-Constrained Decoding Strip:** Click any generated token in the decoded tool call to inspect its `ToolCallGrammar` FSM state, allowed vocabulary slice (`X / 8,192` tokens), `"triggers"` regex match status (`min_calls = 1`), and top-5 raw pre-mask model logits with grammar-forbidden tokens crossed out.
- **Dual-Signal Confidence & Validation Gate:** Plots `confidence_head`, `min_call_token_prob`, and `min(head, token_prob)` against the `0.10` engine floor, `confirm`, and `act` thresholds alongside negation, grounding, and registry validation badges.

### 4. KittenTTS 2 4-Stage G2P, Style Vector & F0/Energy/Duration X-Ray
- **4-Stage Espeak-Free G2P Attribution:** Word-level chips color-coded by the stage that resolved each word (Text Normalization, Misaki Lexicon, POS Heteronym disambiguation, CMUdict, or the 0.75M-parameter neural BART OOV model), revealing normalized text, IPA output, and Misaki token IDs.
- **Voice `[510, 256]` Style Vector:** Shows the active voice, phoneme-length row index, and split **Timbre (`sa[..128]`)** vs. **Prosody (`sp[128..]`)** visualizations.
- **Aligned Prosody & Audio Stack:** Time-aligned 40 Hz phoneme duration ribbon stacked above synchronized 80 Hz F0 pitch contour (Hz), energy (`N`) curve, and 24 kHz ISTFT output waveform with an in-browser HTML5 WAV audio player.

> [!NOTE]
> **Home Assistant TTS cache:** Quickwah itself does not cache TTS audio to disk (`read_only: true`), but Home Assistant Core's built-in `tts` integration caches synthesized replies under `<ha-config>/tts/` by default. When a voice turn produces a previously spoken confirmation, Home Assistant serves the cached audio directly without calling `quickwah-tts`, so the TTS X-Ray panel will be empty for that turn. To inspect live HA synthesis for a repeated phrase, clear HA's cache via **Developer Tools → Actions → `tts.clear_cache`** (or test with a new phrase / the Dry-Run Sandbox).

### 5. Inside `.cact` Quantization & Safe Dry-Run Sandbox
- **Interactive `.cact` Binary Explorer:** Inspects both `whistle.cact` and `needle3.cact`—showing the live 196-byte binary header, a number-line plot of the **28 Lloyd-Max unit-sphere centroids** (`CQ2` 4-level, `CQ3` 8-level, `CQ4` 16-level), tensor byte share by category, Walsh-Hadamard rotated int8 matmul, and 4-lane `mHC` residual routing.
- **Safe Dry-Run Sandbox (Zero HA Side Effects):**
  - **STT:** Record from the browser microphone (resampled to 16 kHz mono PCM), upload a WAV file, or generate a synthetic test signal to run Whistle with full tracing.
  - **Agent:** Test custom or preset smart-home utterances across any Needle 3 ladder depth (`2..=20`) against your synced HA catalog (or a built-in demo catalog when HA is not configured) with zero device mutations.
  - **TTS:** Synthesize text across all built-in voices and speed multipliers (`0.7×–1.4×`) and play back the 24 kHz WAV directly in the browser.
  - **Full Voice Turn (Dry-Run):** Run `STT → Agent (Dry-Run) → TTS` end to end to populate every X-Ray view at once.

## UI API Endpoints

All endpoints below are served exclusively by the all-in-one `quickwah` binary on the agent HTTP listener (`QUICKWAH_AGENT_BIND`, default `0.0.0.0:8080`):

| Method & Path | Description |
| --- | --- |
| `GET /`, `GET /assets/*` | Embedded Svelte 5 SPA (`index.html`, `app.js`, `app.css`) |
| `GET /api/ui/state` | Version, uptime, CPU SIMD tier, thread count, RSS, model metadata, and `HaRegistry` / `PrefixKvCache` health |
| `GET /api/ui/cact` | Live `.cact` binary headers, 28 Lloyd-Max centroids, tensor breakdowns, and unpaged `mmap` stats |
| `GET /api/ui/turns` | In-memory 24-turn ring buffer of live and sandbox turn traces |
| `DELETE /api/ui/turns` | Clear all turns from the in-memory ring buffer |
| `POST /api/ui/capture` | Toggle persistent detailed tensor capture (`trace_capture_enabled`) |
| `GET /api/ui/events` | Server-Sent Events (`text/event-stream`) stream for live `turn`, `stt_partial`, and `state` updates |
| `POST /api/ui/sandbox/stt` | Run traced Whistle STT on base64 16 kHz PCM16LE audio |
| `POST /api/ui/sandbox/agent` | Run traced Needle 3 dry-run shortlisting and tool calling (zero HA device mutations) |
| `POST /api/ui/sandbox/tts` | Run traced KittenTTS 2 synthesis and return 24 kHz WAV audio |
| `POST /api/ui/sandbox/pipeline` | Run an end-to-end dry-run voice turn (`STT → Agent → TTS`) |
