# AGENTS.md

Pure-Rust local voice assistant suite for Home Assistant (`quickwah` all-in-one, plus standalone `quickwah-stt` / Cactus Whistle, `quickwah-agent` / Cactus Needle 3, and `quickwah-tts` / KittenTTS 2), shipping as multi-arch (`amd64`/`arm64`) `FROM scratch` containers.

## Layout
- `crates/cact-core`: Shared `.cact` loader, probe head weights, and SIMD kernels (sync, network-free, no FFI).
- `crates/whistle-engine`: Pure-Rust Whistle STT inference engine (sync, network-free, no FFI).
- `crates/needle-engine`: Pure-Rust Needle 3 tool-calling inference engine (sync, network-free, no FFI).
- `crates/tts-engine`: Pure-Rust KittenTTS 2 (Pico / Nano) 24 kHz TTS inference engine (sync, network-free, no FFI).
- `crates/wyoming`: Shared pure-Rust Wyoming TCP protocol & server helpers.
- `crates/ha-client`: Shared Home Assistant WebSocket registry client (`rustls` only) and hybrid lexical/embedding shortlisting.
- `crates/quickwah-stt`: Wyoming TCP STT server library powered by `whistle-engine`, `ha-client`, and `wyoming`.
- `crates/quickwah-agent`: OpenAI-compatible `/v1/chat/completions` HA Conversation Agent library powered by `needle-engine` and `ha-client`.
- `crates/quickwah-tts`: Wyoming TCP TTS server library powered by `tts-engine` and `wyoming`.
- `crates/quickwah`: Feature-gated binary targets (`quickwah` [`all`, default], `quickwah-stt` [`stt`], `quickwah-agent` [`agent`], `quickwah-tts` [`tts`]).
- `custom_components/quickwah`: Optional Home Assistant `llm.API` custom component (Python, source of truth for HA deployments) providing compact, enum-constrained tools optimized for small local models.
- `web`: Svelte 5 + TypeScript source for the embedded all-in-one X-Ray Web UI (compiles into `crates/quickwah/ui-dist/`).
- `docs/WHISTLE_SPEC.md`: Source of truth for `.cact` format, quantization, streaming, golden fixtures, and upstream model/blog references.
- `docs/NEEDLE_SPEC.md`: Source of truth for Needle 3 container layout, sliding-window KV cache, 20-layer ladder, probe heads, and wire prompt contract.
- `docs/TTS_SPEC.md`: Source of truth for KittenTTS 2 architecture, G2P, voice embeddings, and Wyoming TTS wire contract.
- `docs/src/ha-llm-api.md`: Installation, configuration, and tool design guide for `custom_components/quickwah`.
- **Home Assistant Voice & AI Internals**: Reference docs for HA Core integration work: [LLM API](https://contributors.home-assistant.io/core/internals/llm-api/), [Conversation API](https://contributors.home-assistant.io/core/internals/conversation-api/), [Assist Pipelines](https://contributors.home-assistant.io/core/internals/assist-pipelines/), [Built-in Intents](https://contributors.home-assistant.io/core/internals/built-in-intents/), and [Intents](https://contributors.home-assistant.io/core/internals/intents/).

## Constraints
- **Pure Rust**: No Python, C/C++ FFI, or OpenSSL (`rustls` only). Keep `cact-core`, `whistle-engine`, `needle-engine`, and `tts-engine` sync and network-free.
- **Baseline x86-64 + runtime SIMD**: Never add `-C target-cpu=native` or global AVX flags (must run on non-AVX CPUs like Celeron J4125); use runtime dispatch (`AVX2+FMA`, `SSSE3/SSE4.1`, `ARM64 NEON/dotprod`).
- **No mini-hassil in `quickwah-agent`**: Quickwah is designed to run **hassil-free** as a genuine local CPU AI tool-calling voice assistant (`prefer_local_intents` off by default), matching official `libcactus` / Cactus Needle 3 runtime behavior rather than deferring to HA's `hassil` pipeline.
  - **Allowed in `needle-engine`** (official `libcactus` schema-driven runtime primitives): schema-declared `"triggers"` regex grammar narrowing + `min_calls = 1`, schema-compiled numeric/length/enum grammar bounds, dual-signal confidence `min(confidence_head, min_call_token_prob)` with the `0.10` engine floor, and generic schema-driven post-decode grounding, negation withholding, and `default` restoration gates.
  - **Allowed in `quickwah-agent`** (generic protocol/retrieval hygiene): HA tool-name prefix normalization, schema-driven argument filtering (dropping keys absent from the tool's JSON schema), registry-driven sanity checks (dropping nonexistent/hallucinated `area`/`floor` or redundant `area`/`domain` placeholder `name`s), tool shortlisting/retrieval, and output confirmation templates.
  - **Not allowed**: hardcoded HA intent/slot parsers in `quickwah-agent`—per-intent utterance scraping that bypasses the LLM or hardcodes HA color, temperature, or HVAC mode word lists in Rust to override decoded calls. When a failure is a missing HA tool or a ~150M model capacity limit, report the blocker honestly (and refine tool schemas per Cactus Needle 3 guidelines or run full `depth=20`) rather than patching around it with custom intent rules.
- **CI gates**: Workspace warns on `unsafe_code`, `clippy::all`, `clippy::pedantic`; CI enforces `-D warnings`, `cargo deny check`, and `gitleaks`. Never commit secrets or log `QUICKWAH_HA_TOKEN`.
- **Git & Worktrees**: Never commit directly to `main`, and never build or edit directly in the main checkout (Cargo `target/` artifacts balloon the repo to tens of GiB). Always `git fetch origin` and create a temporary worktree under `/tmp/quickwah-<slug>` branched from `origin/main` (`git worktree add -b <branch> /tmp/quickwah-<slug> origin/main`), use Conventional Commits, push, and open a PR with `gh pr create`. Do **not** watch PR checks (`gh pr checks --watch`) — report the PR immediately after opening/pushing. Do **not** delete worktrees or branches immediately after opening a PR; keep them around and only remove them (`git worktree remove --force /tmp/quickwah-<slug> && git worktree prune && git branch -D <branch>`) once conversation context confirms the PR is merged or no longer needed (without asking). When squash-merging PRs, omit Conventional Commit headers from the commit body (Release Please parses them as duplicate changelog entries).

## Commands
- Checks: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo nextest run --workspace`, `cargo test --doc --workspace`, `cargo deny check`, `ruff format --check custom_components scripts tests`, `ruff check custom_components scripts tests`, `mypy custom_components scripts tests`, `pytest -v tests/ha`, `gitleaks git --redact -c .github/gitleaks.toml .`, `npm --prefix web run fmt:check`, `npm --prefix web run lint`, `npm --prefix web run check`, `npm --prefix web audit --omit=dev`, `npm --prefix web audit --audit-level=high`, `npm --prefix web run build && git diff --exit-code crates/quickwah/ui-dist`
- Static musl builds (`<x86_64|aarch64>-unknown-linux-musl`):
  - All-in-one (default): `RUSTFLAGS="-C target-feature=+crt-static" cargo build --release --locked -p quickwah --no-default-features --features all --bin quickwah --target <target>`
  - STT: `RUSTFLAGS="-C target-feature=+crt-static" cargo build --release --locked -p quickwah --no-default-features --features stt --bin quickwah-stt --target <target>`
  - Agent: `RUSTFLAGS="-C target-feature=+crt-static" cargo build --release --locked -p quickwah --no-default-features --features agent --bin quickwah-agent --target <target>`
  - TTS: `RUSTFLAGS="-C target-feature=+crt-static" cargo build --release --locked -p quickwah --no-default-features --features tts --bin quickwah-tts --target <target>`
- Release: push a `vX.Y.Z` tag (triggers `.github/workflows/release.yaml`).

## Tooling & Benchmarking
- **Rust LSP**: Prefer `agent-lsp` MCP tools over raw grep/scans for Rust navigation, `blast_radius`, `get_diagnostics`, and `safe_apply_edit` (call `start_lsp` with workspace `root_dir` if uninitialized).
- **Live HA Assist & Agent testing**: Test conversation turns directly from the local machine via `./scripts/test_ha_assist.py` (reads `HA_URL`, `HA_TOKEN`, and `QUICKWAH_AGENT_URL` from env or `~/.config/quickwah/ha.env`, never printing tokens) rather than running test scripts over SSH on the NAS. Use `./scripts/test_ha_assist.py --dry-run` (hits `quickwah-agent` `POST /v1/chat/completions` directly) for full light/thermostat/write tool-calling tests with zero device side effects; use default `./scripts/test_ha_assist.py` (hits HA `POST /api/conversation/process` with read-only prompts by default) for live HA end-to-end smoke checks, and pass `--include-writes` only when intentionally testing real HA device mutations. Inspect full tool calls and replies via `docker logs quickwah` on the NAS instead of asking the user to copy/paste chat logs. When editing `custom_components/quickwah/`, follow HA 2026.12 `llm.Tool` conventions (`probatio` schemas, `title`, `integration = "quickwah"`, and `llm.ToolAnnotations(read_only=..., destructive=..., idempotent=..., open_world=...)`) and keep every enum `<= 12` items.
- **NAS benchmarks**:
  - STT (`whistle-engine` / `quickwah-stt`): Run via `./scripts/bench-stt-nas.sh` (reads `../homelab/devices/nas` or `~/.config/quickwah/nas.env`). Stop the production `quickwah` container on the NAS beforehand so only one STT container runs at a time, then bring it back up after. Once `./scripts/bench-stt-nas.sh` finishes its local build/upload phase (`cargo build`/`docker build`/`docker save`), desktop benchmarks can run in parallel with the remote NAS run without skewing timings. Don't re-run baseline benchmarks already recorded in `README.md` unless requested.
  - Agent (`needle-engine` / Needle 3): Run via `./scripts/bench-agent-nas.sh` (same NAS config lookup). Production `quickwah` does **not** need to be stopped (it is idle and does not conflict).
  - TTS (`tts-engine` / KittenTTS 2): Run via `./scripts/bench-tts-nas.sh` (same NAS config lookup). Production `quickwah` does **not** need to be stopped.
  - End-to-end containers (`quickwah` all-in-one & standalone `quickwah-{stt,agent,tts}`): Run via `./scripts/bench-e2e-nas.sh` (stop production `quickwah` before STT/all-in-one runs and restore it afterwards).
