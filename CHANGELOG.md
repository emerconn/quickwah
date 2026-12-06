# Changelog

## [0.3.1](https://github.com/emerconn/wyoming-whistle/compare/v0.3.0...v0.3.1) (2026-12-06)


### Bug Fixes

* **deps:** update cargo dependencies (non-major) ([#17](https://github.com/emerconn/wyoming-whistle/issues/17)) ([8f2385a](https://github.com/emerconn/wyoming-whistle/commit/8f2385adb6248df3608db2d150563f2641035a0d))
* **engine:** remove unnecessary unsafe blocks in aarch64 NEON helpers ([#28](https://github.com/emerconn/wyoming-whistle/issues/28)) ([ede3fca](https://github.com/emerconn/wyoming-whistle/commit/ede3fca33a2c8bd740552761363f26c492d52ed1))


### Documentation

* polish README and align v0.3.0 NAS and Desktop benchmarks ([#42](https://github.com/emerconn/wyoming-whistle/issues/42)) ([2bc99cb](https://github.com/emerconn/wyoming-whistle/commit/2bc99cb8f57f4c26997f3262797846c2073a8674))
* simplify README benchmark tables and use Memory label ([#43](https://github.com/emerconn/wyoming-whistle/issues/43)) ([2084a0d](https://github.com/emerconn/wyoming-whistle/commit/2084a0d147c295b1f830f76cc63df651185a5887))
* trim README and remove license section ([#41](https://github.com/emerconn/wyoming-whistle/issues/41)) ([b794d72](https://github.com/emerconn/wyoming-whistle/commit/b794d72c715b0aa36739c046c7a671353f08f542))


### CI

* build and smoke-test Docker image on Dockerfile changes ([#22](https://github.com/emerconn/wyoming-whistle/issues/22)) ([78973b8](https://github.com/emerconn/wyoming-whistle/commit/78973b80195ed618afa692962e54ec22c9ea1e41))
* **codeql:** add GitHub Actions workflow analysis ([#21](https://github.com/emerconn/wyoming-whistle/issues/21)) ([43e4c3a](https://github.com/emerconn/wyoming-whistle/commit/43e4c3a35eaee6b01a60d1e263004112a0d262eb))
* enforce Conventional Commit PR titles ([#37](https://github.com/emerconn/wyoming-whistle/issues/37)) ([6386db9](https://github.com/emerconn/wyoming-whistle/commit/6386db9a34e4c79b96b091032a025ea27d7fb8af))
* fail CI, Release, and Docker builds on compiler and BuildKit warnings ([#27](https://github.com/emerconn/wyoming-whistle/issues/27)) ([adeb5fc](https://github.com/emerconn/wyoming-whistle/commit/adeb5fc6304723bd20e7b32ac6605df838b17fbc))
* give change-detection jobs unique names for branch protection ([#19](https://github.com/emerconn/wyoming-whistle/issues/19)) ([4a5a288](https://github.com/emerconn/wyoming-whistle/commit/4a5a288f9ba591941fbd6010f488280cd5351258))
* move .gitleaks.toml under .github/gitleaks.toml ([#32](https://github.com/emerconn/wyoming-whistle/issues/32)) ([6506dff](https://github.com/emerconn/wyoming-whistle/commit/6506dffe32e9b0e6e2b1bcfa1fbd35b997148885))
* **release:** authenticate Release Please with emerconn-release GitHub App ([#38](https://github.com/emerconn/wyoming-whistle/issues/38)) ([8b7e182](https://github.com/emerconn/wyoming-whistle/commit/8b7e182064834f572ff14f50208764aceadfde93))
* **release:** automate releases with Release Please ([#29](https://github.com/emerconn/wyoming-whistle/issues/29)) ([59a8ec0](https://github.com/emerconn/wyoming-whistle/commit/59a8ec0810062d8f2d7af6793fa6acd7bd59c500))
* **release:** automate version bumps, changelogs, and tagging with Release Please ([59a8ec0](https://github.com/emerconn/wyoming-whistle/commit/59a8ec0810062d8f2d7af6793fa6acd7bd59c500))
* **release:** include all Conventional Commit types in changelog ([#40](https://github.com/emerconn/wyoming-whistle/issues/40)) ([312ac79](https://github.com/emerconn/wyoming-whistle/commit/312ac799b19f0f7675722e9b9865a6f2233a4d69))
* **release:** include all Conventional Commit types in Release Please changelog ([312ac79](https://github.com/emerconn/wyoming-whistle/commit/312ac799b19f0f7675722e9b9865a6f2233a4d69))
* **release:** use bracketed arch job names ([#23](https://github.com/emerconn/wyoming-whistle/issues/23)) ([295dd03](https://github.com/emerconn/wyoming-whistle/commit/295dd03544139ac51ffedacaf9f463ab4019988b))
* **release:** use simple release-type for virtual Cargo workspace ([#30](https://github.com/emerconn/wyoming-whistle/issues/30)) ([cc724a0](https://github.com/emerconn/wyoming-whistle/commit/cc724a05cf2b72c8e8a04e6b408ac663d367ad24))
* **renovate:** authenticate with GitHub App token and add debug log input ([160bbe8](https://github.com/emerconn/wyoming-whistle/commit/160bbe82f17ec1b492d799d80cdb0a17a07f7006))
* **renovate:** trigger on Dependency Dashboard edits and auto-rebase behind main ([#24](https://github.com/emerconn/wyoming-whistle/issues/24)) ([68782b4](https://github.com/emerconn/wyoming-whistle/commit/68782b404597881437b7ede4e03480f0e6dac043))
* share .github/actions/image across CI and release and split matrix jobs ([#25](https://github.com/emerconn/wyoming-whistle/issues/25)) ([f9039d9](https://github.com/emerconn/wyoming-whistle/commit/f9039d9805c9d49dec2948ea748dd28ab6c3f636))
* skip Rust CI and CodeQL jobs on non-Rust PRs ([#16](https://github.com/emerconn/wyoming-whistle/issues/16)) ([e0feef3](https://github.com/emerconn/wyoming-whistle/commit/e0feef38bd2412368079655175b891ae7ec13be2))
* standardize bracketed job names for CI and CodeQL ([#20](https://github.com/emerconn/wyoming-whistle/issues/20)) ([9cc119f](https://github.com/emerconn/wyoming-whistle/commit/9cc119fea8857fedd411f97812056f4d1971eae3))
* uppercase [AMD64] and [ARM64] job name labels ([#26](https://github.com/emerconn/wyoming-whistle/issues/26)) ([f669ed8](https://github.com/emerconn/wyoming-whistle/commit/f669ed86dcca6572236f648126356de605d193d0))


### Chores

* add workspace Antigravity rust-lsp plugin config ([ee2eaf3](https://github.com/emerconn/wyoming-whistle/commit/ee2eaf39719e47d9bab30b1d09b4ccc0c10ba5b8))
* **deps:** lock file maintenance ([#18](https://github.com/emerconn/wyoming-whistle/issues/18)) ([63d6ffc](https://github.com/emerconn/wyoming-whistle/commit/63d6ffcc0078ae132e0b2b4ef6e58b3ada07a7cd))
* **deps:** update alpine docker tag to v3.25 ([#13](https://github.com/emerconn/wyoming-whistle/issues/13)) ([710a8d8](https://github.com/emerconn/wyoming-whistle/commit/710a8d824c199b70b3ae1ff85c7a0f7c60c317d6))
* **deps:** update github actions ([#11](https://github.com/emerconn/wyoming-whistle/issues/11)) ([690cc73](https://github.com/emerconn/wyoming-whistle/commit/690cc733ca134864d8daa32d31b626adfe9d53b2))
* **docker:** sync OCI image description with repository ([#15](https://github.com/emerconn/wyoming-whistle/issues/15)) ([f3c3310](https://github.com/emerconn/wyoming-whistle/commit/f3c33106d5fb81510dc6d107f07eaa358fdde44f))
* move deny.toml to .cargo/deny.toml ([#36](https://github.com/emerconn/wyoming-whistle/issues/36)) ([723af79](https://github.com/emerconn/wyoming-whistle/commit/723af795b80ba26f60a1047fa6471335ce82e6b7))
* **renovate:** set prHourlyLimit to 0 and run on merges to main ([#14](https://github.com/emerconn/wyoming-whistle/issues/14)) ([f703861](https://github.com/emerconn/wyoming-whistle/commit/f703861ba235fe5eef8a22c499c6c911c15d5128))
* symlink CLAUDE.md and .mcp.json to shared agent configs ([74f3211](https://github.com/emerconn/wyoming-whistle/commit/74f3211558210187edfcfb608ca81fb09558efe6))
