# AGENTS.md

Pure-Rust Wyoming STT server powered by Cactus Whistle (`whistle.cact`), shipping as a multi-arch (`amd64`/`arm64`) `FROM scratch` container.

## Layout
- `crates/cact-core`: Shared `.cact` loader, probe head weights, and SIMD kernels (sync, network-free, no FFI).
- `crates/whistle-engine`: Pure-Rust Whistle STT inference engine (sync, network-free, no FFI).
- `crates/needle-engine`: Pure-Rust Needle 3 tool-calling inference engine (sync, network-free, no FFI).
- `crates/ha-client`: Shared Home Assistant WebSocket registry client (`rustls` only) and hybrid lexical/embedding shortlisting.
- `crates/quickwah`: Wyoming TCP STT server, live streaming, optional Home Assistant WebSocket keyword biasing.
- `crates/quickwah-agent`: OpenAI-compatible `/v1/chat/completions` HA Conversation Agent powered by `needle-engine` and `ha-client`.
- `docs/WHISTLE_SPEC.md`: Source of truth for `.cact` format, quantization, streaming, golden fixtures, and upstream model/blog references.
- `docs/NEEDLE_SPEC.md`: Source of truth for Needle 3 container layout, sliding-window KV cache, 20-layer ladder, probe heads, and wire prompt contract.

## Constraints
- **Pure Rust**: No Python, C/C++ FFI, or OpenSSL (`rustls` only). Keep `cact-core`, `whistle-engine`, and `needle-engine` sync and network-free.
- **Baseline x86-64 + runtime SIMD**: Never add `-C target-cpu=native` or global AVX flags (must run on non-AVX CPUs like Celeron J4125); use runtime dispatch (`AVX2+FMA`, `SSSE3/SSE4.1`, `ARM64 NEON/dotprod`).
- **CI gates**: Workspace warns on `unsafe_code`, `clippy::all`, `clippy::pedantic`; CI enforces `-D warnings`, `cargo deny check`, and `gitleaks`. Never commit secrets or log `HA_TOKEN`.
- **Git**: Never commit directly to `main`. Branch from `main`, use Conventional Commits, push, and open a PR with `gh pr create`.

## Commands
- Checks: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, `cargo deny check`, `gitleaks git --redact -c .github/gitleaks.toml .`
- Static musl build: `RUSTFLAGS="-C target-feature=+crt-static" cargo build --release --locked --bin quickwah --target <x86_64|aarch64>-unknown-linux-musl`
- Release: push a `vX.Y.Z` tag (triggers `.github/workflows/release.yaml`).

## Tooling & Benchmarking
- **Rust LSP**: Prefer `agent-lsp` MCP tools over raw grep/scans for Rust navigation, `blast_radius`, `get_diagnostics`, and `safe_apply_edit` (call `start_lsp` with workspace `root_dir` if uninitialized).
- **NAS benchmarks**:
  - STT (`whistle-engine` / `quickwah`): Run via `./scripts/bench-nas.sh` (reads `../homelab/devices/nas` or `~/.config/quickwah/nas.env`). Stop the production `quickwah` container on the NAS beforehand so only one STT container runs at a time, then bring it back up after. Once `./scripts/bench-nas.sh` finishes its local build/upload phase (`cargo build`/`docker build`/`docker save`), desktop benchmarks can run in parallel with the remote NAS run without skewing timings. Don't re-run baseline benchmarks already recorded in `README.md` unless requested.
  - Needle 3 (`needle-engine`): Run via `./scripts/bench-needle-nas.sh` (same NAS config lookup). Production `quickwah` does **not** need to be stopped (it is idle and does not conflict). Currently runs the static musl `bench_needle` binary directly on the NAS; this will transition to container-to-container benchmarks once the `quickwah-agent` / `quickwah-all` containers exist (#118).
