# AGENTS.md

Pure-Rust [Wyoming Protocol](https://github.com/rhasspy/wyoming) speech-to-text server powered by Cactus Whistle (`whistle.cact`, 16.9 MB), shipping as a multi-arch (`linux/amd64`, `linux/arm64`) `FROM scratch` container.

## Workspace Layout

| Path | Responsibility |
|---|---|
| `crates/whistle-engine` | Pure-Rust Cactus Whistle inference engine (no async, no network, no FFI) |
| `crates/quickwah` | Wyoming TCP STT server, live transcript streaming, optional Home Assistant WebSocket keyword biasing |
| `docs/WHISTLE_SPEC.md` | Byte-level `.cact` container, CQ2/CQ4 math, encoder/decoder/mHC/engram spec, 2-pass streaming, and golden fixture contract |
| `scripts/generate_golden.py` | Dev-only Python oracle script (`cactus-compute`) for regenerating `tests/fixtures/` (never used at runtime) |

## Architecture & Model References

- **Cactus Whistle overview**: https://cactuscompute.com/blog/whistle
- **Porting guide**: https://cactuscompute.com/blog/porting-whistle
- **Hugging Face model repo**: https://huggingface.co/Cactus-Compute/whistle (`whistle.cact`, pinned SHA in `Dockerfile` and `docs/WHISTLE_SPEC.md`)
- **Local specification**: [docs/WHISTLE_SPEC.md](docs/WHISTLE_SPEC.md) — source of truth for tensor order, quantization, audio frontend, silence gate, 5-beam search, loop brake, and streaming protocol.

## Rules & Hard Constraints

- **100% pure Rust**: zero Python, zero C/C++ FFI, zero OpenSSL (`rustls` / pure-Rust deps only). Keep `crates/whistle-engine` sync and network-free.
- **Baseline x86-64 + runtime SIMD**: never add `-C target-cpu=native` or global AVX flags; binaries must run on non-AVX CPUs (e.g. Intel Celeron J4125) and use runtime SIMD dispatch (`AVX2+FMA`, `SSSE3/SSE4.1`, `ARM64 NEON/dotprod`).
- **Lints**: workspace sets `unsafe_code = "warn"`, `clippy::all = "warn"`, and `clippy::pedantic = "warn"`; CI enforces `-D warnings`.
- **Supply chain & secrets**: `cargo deny check` (`.cargo/deny.toml`) and `gitleaks` CI must stay green. Never commit secrets or log `HA_TOKEN`.
- **Git & PR workflow**: never commit directly to `main`. For any requested change, create a branch from `main`, commit using Conventional Commits (`feat:`, `fix:`, `docs:`, etc.), push the branch, and open a GitHub PR with `gh pr create`.

## Commands

| Task | Command |
|---|---|
| Format check | `cargo fmt --all -- --check` |
| Clippy | `cargo clippy --workspace --all-targets -- -D warnings` |
| Test | `cargo test --workspace` |
| Dependency / license audit | `cargo deny check` |
| Secret scan | `gitleaks git --redact -c .github/gitleaks.toml .` |
| Static musl build (`amd64`) | `RUSTFLAGS="-C target-feature=+crt-static" cargo build --release --locked --bin quickwah --target x86_64-unknown-linux-musl` |
| Static musl build (`arm64`) | `RUSTFLAGS="-C target-feature=+crt-static" cargo build --release --locked --bin quickwah --target aarch64-unknown-linux-musl` |
| Release | Push an annotated/lightweight `vX.Y.Z` tag (`.github/workflows/release.yaml` builds musl tarballs + `SHA256SUMS`, pushes multi-arch GHCR images after smoke-testing, and publishes the GitHub Release) |

## Rust LSP (`agent-lsp`)

`.mcp.json` (and `.agents/plugins/rust-lsp/mcp_config.json` for Antigravity) configures [`agent-lsp`](https://www.agent-lsp.com/) over stdio with `rust:rust-analyzer`.

- **Local prerequisites**: `agent-lsp` on `PATH` and `rustup component add rust-analyzer`.
- **When available, prefer `agent-lsp` MCP tools over grep/raw file scans** for Rust code intelligence (call `start_lsp` with the workspace `root_dir` first if the server is not yet initialized):
  - Symbol navigation: `go_to_definition`, `find_references`, `list_symbols`, `find_symbol`, `inspect_symbol`, `find_callers`, `type_hierarchy`.
  - Impact & diagnostics: `blast_radius` before refactors; `get_diagnostics` for compiler/borrow-checker feedback.
  - Safe edits: `preview_edit` / `simulate_edit` to check diagnostic deltas before applying changes with `safe_apply_edit`.

## NAS Benchmarking

- Stop the long-running production `quickwah` container on the NAS before running benchmark containers so only one STT container runs at a time, then bring it back up afterward.
- NAS access details (host, SSH user, Docker usage) live in the owner's `homelab` repo (`devices/nas`); run NAS benchmarks inside Docker on the NAS using the single-command wrapper `./scripts/bench-nas.sh` (auto-resolves NAS settings from `../homelab/devices/nas` or `~/.config/quickwah/nas.env`).
- Do not re-run baseline version benchmarks if those numbers are already recorded in `README.md`, unless explicitly requested.
