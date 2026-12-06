# Changelog

## [0.5.0](https://github.com/emerconn/quickwah/compare/v0.4.2...v0.5.0) (2026-12-06)


### Features

* **stream:** add optional trailing-silence encoder reuse ([#70](https://github.com/emerconn/quickwah/issues/70)) ([#81](https://github.com/emerconn/quickwah/issues/81)) ([0e6f3da](https://github.com/emerconn/quickwah/commit/0e6f3dad7192a615a04a2e65fdc7478198ff955f))


### Performance

* add SSE4.1 & ARM64 NEON fast CQ2/CQ4 kernel parity and single-pshufb abs_q ([#67](https://github.com/emerconn/quickwah/issues/67)) ([#74](https://github.com/emerconn/quickwah/issues/74)) ([268fe63](https://github.com/emerconn/quickwah/commit/268fe639cc8cdb7972bd8d08061a4a309c855be3))
* add SSE4.1 & ARM64 NEON fast CQ2/CQ4 parity and single-pshufb abs_q optimization ([268fe63](https://github.com/emerconn/quickwah/commit/268fe639cc8cdb7972bd8d08061a4a309c855be3))
* promote interim encoder state and fix live-stream tail latency ([#66](https://github.com/emerconn/quickwah/issues/66)) ([#73](https://github.com/emerconn/quickwah/issues/73)) ([d52f202](https://github.com/emerconn/quickwah/commit/d52f202dea017517197cc4bf3e657031cf7003ab))
* structural overhead reductions across encoder, audio, beam, and SIMD kernels ([#69](https://github.com/emerconn/quickwah/issues/69)) ([#79](https://github.com/emerconn/quickwah/issues/79)) ([628bc16](https://github.com/emerconn/quickwah/commit/628bc162a5ff21a8f4207220be0befe25bfea031))
* vectorize expf activations with SIMD polynomial and use multiplicative Sinkhorn ([#71](https://github.com/emerconn/quickwah/issues/71)) ([#78](https://github.com/emerconn/quickwah/issues/78)) ([d1b6bcf](https://github.com/emerconn/quickwah/commit/d1b6bcf5a35a8ace22dbc3ad30627c29b1284cf8))
* **whistle-engine:** batch qmat_mat for 5-beam lm_head and 4-frame encoder ([c47d4d2](https://github.com/emerconn/quickwah/commit/c47d4d253dcc82918c062816e96886e653422748))
* **whistle-engine:** batch qmat_mat for 5-beam lm_head and 4-frame encoder ([#68](https://github.com/emerconn/quickwah/issues/68)) ([#80](https://github.com/emerconn/quickwah/issues/80)) ([c47d4d2](https://github.com/emerconn/quickwah/commit/c47d4d253dcc82918c062816e96886e653422748))


### Documentation

* highlight speedup over native C++ libcactus in README benchmarks ([#64](https://github.com/emerconn/quickwah/issues/64)) ([b4d3759](https://github.com/emerconn/quickwah/commit/b4d37598916c69930f6013231e0287c4218c2a9d))
* trim AGENTS.md to reduce token overhead ([#76](https://github.com/emerconn/quickwah/issues/76)) ([441ec0b](https://github.com/emerconn/quickwah/commit/441ec0b30c5745f6870ee83e201df612bca80635))
* update project tagline in README and Dockerfile ([#77](https://github.com/emerconn/quickwah/issues/77)) ([26854d2](https://github.com/emerconn/quickwah/commit/26854d2486138ae23a46bc60da23b4802859c782))
* update README benchmarks for v0.5.0 ([#82](https://github.com/emerconn/quickwah/issues/82)) ([68a30f4](https://github.com/emerconn/quickwah/commit/68a30f4fb91f294adf22a1bc200b9176128a6eb5))


### CI

* enable CodeQL dependency caching for Rust ([#75](https://github.com/emerconn/quickwah/issues/75)) ([9428638](https://github.com/emerconn/quickwah/commit/9428638d296825a73c0fdfc384aa12f8963e6bca))

## [0.4.2](https://github.com/emerconn/quickwah/compare/v0.4.1...v0.4.2) (2026-12-06)


### Performance

* **whistle-engine:** optimize AVX2+FMA kernels and parallelize encoder ([#44](https://github.com/emerconn/quickwah/issues/44)) ([#60](https://github.com/emerconn/quickwah/issues/60)) ([4bf4699](https://github.com/emerconn/quickwah/commit/4bf46997399da999a3cf7ddfae5235c56b0deba2))


### Documentation

* add NAS benchmarking rules to AGENTS.md ([#62](https://github.com/emerconn/quickwah/issues/62)) ([1e1fd94](https://github.com/emerconn/quickwah/commit/1e1fd94e0e8dc021a1d1835a9a9c1ae7ee4964b6))
* format name origin line as blockquote in README ([#61](https://github.com/emerconn/quickwah/issues/61)) ([2d882c1](https://github.com/emerconn/quickwah/commit/2d882c18b38506a5edfe62b3e42cb4e8f597c67f))
* update README benchmarks for v0.4.1 ([#58](https://github.com/emerconn/quickwah/issues/58)) ([e3d7a38](https://github.com/emerconn/quickwah/commit/e3d7a38e191ba7193ec8345aa2fffdfc9e90c536))
* update README benchmarks for v0.4.2 ([#63](https://github.com/emerconn/quickwah/issues/63)) ([97e91e0](https://github.com/emerconn/quickwah/commit/97e91e0e250cb7f1058242ccdb9a5722f1534628))

## [0.4.1](https://github.com/emerconn/quickwah/compare/v0.4.0...v0.4.1) (2026-12-06)


### Performance

* **decoder:** parallelize 5-beam decoder across CPU cores ([#56](https://github.com/emerconn/quickwah/issues/56)) ([a230049](https://github.com/emerconn/quickwah/commit/a230049c500146fa40cf91b3a4dc3789b4921d2c))

## [0.4.0](https://github.com/emerconn/quickwah/compare/v0.3.1...v0.4.0) (2026-12-06)


### ⚠ BREAKING CHANGES

* Binary renamed from wyoming-whistle to quickwah and runtime environment variables renamed from WHISTLE_* to QUICKWAH_*.

### Features

* rename project and environment variables to quickwah ([#51](https://github.com/emerconn/quickwah/issues/51)) ([99baed0](https://github.com/emerconn/quickwah/commit/99baed0d72691540d8f5064a80082c6281ee236d)), closes [#34](https://github.com/emerconn/quickwah/issues/34)


### Documentation

* add CPU-seconds benchmarks for NAS and Desktop ([#46](https://github.com/emerconn/quickwah/issues/46)) ([19dffd0](https://github.com/emerconn/quickwah/commit/19dffd0526e8b42f188801f3eed938458ff2a66d))
* add Git and PR workflow rule to AGENTS.md ([#55](https://github.com/emerconn/quickwah/issues/55)) ([0b694f4](https://github.com/emerconn/quickwah/commit/0b694f48dbc2d18a6efad716b6419b888dd415dd))
* add memory reduction ratios and clean up NAS/Desktop tables ([#50](https://github.com/emerconn/quickwah/issues/50)) ([39b5747](https://github.com/emerconn/quickwah/commit/39b57470fd97794dcd5db3e691e067278746e82b))
* add quickwah name origin to README ([#52](https://github.com/emerconn/quickwah/issues/52)) ([da555d5](https://github.com/emerconn/quickwah/commit/da555d597401ca5ce453dc7aa8b2b880adaa1dae))
* add relative comparison ratios to Wyoming STT servers table ([#54](https://github.com/emerconn/quickwah/issues/54)) ([bdcd64b](https://github.com/emerconn/quickwah/commit/bdcd64b25b29fbb09415080dfa826764c3766173))
* add subtle status icons and callout to README benchmarks ([#49](https://github.com/emerconn/quickwah/issues/49)) ([a1eaf77](https://github.com/emerconn/quickwah/commit/a1eaf77a76e26c591fe2ff3830b5b30d7f30d0e9))
* add Wyoming STT server comparison table to README ([#48](https://github.com/emerconn/quickwah/issues/48)) ([ce6fc58](https://github.com/emerconn/quickwah/commit/ce6fc5874fd90f736538b7e45ea00ee874adef61))
* move quickwah name origin above Quick Start ([#53](https://github.com/emerconn/quickwah/issues/53)) ([f91779e](https://github.com/emerconn/quickwah/commit/f91779e12a60be0578696b634a580a8e93cf6656))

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
