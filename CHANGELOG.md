# Changelog

## [0.19.1](https://github.com/emerconn/quickwah/compare/v0.19.0...v0.19.1) (2026-12-14)


### Bug Fixes

* **ui:** improve X-Ray wire prompt layout, mic guard, and ring buffer controls ([#302](https://github.com/emerconn/quickwah/issues/302)) ([8eb3b57](https://github.com/emerconn/quickwah/commit/8eb3b5751960657e45c9a85a43d711e4cf9ab5c6))


### CI

* add TypeScript/Svelte formatting, linting, SAST, and bundle checks ([#299](https://github.com/emerconn/quickwah/issues/299)) ([a2405cb](https://github.com/emerconn/quickwah/commit/a2405cb8e7a93074ab4f6ac273a3970c4b0e77db))


### Chores

* **deps:** update cargo dependencies (non-major) ([#301](https://github.com/emerconn/quickwah/issues/301)) ([b431216](https://github.com/emerconn/quickwah/commit/b4312167ba19858283110488c74cdc58dded1029))

## [0.19.0](https://github.com/emerconn/quickwah/compare/v0.18.0...v0.19.0) (2026-12-14)


### Features

* **ha:** add single-clause triggers to SelectOptionTool ([#294](https://github.com/emerconn/quickwah/issues/294)) ([095e8c9](https://github.com/emerconn/quickwah/commit/095e8c9f58687fab375c99136b486e2058e22332))
* **ui:** add embedded real-time X-Ray Web UI and dry-run sandbox for all-in-one quickwah ([#295](https://github.com/emerconn/quickwah/issues/295)) ([4b6f070](https://github.com/emerconn/quickwah/commit/4b6f070df11709ad4f2a91be4ad6aea4b2a278b0))
* **ui:** add HA TTS cache hint to TTS X-Ray and document in web-ui.md ([#298](https://github.com/emerconn/quickwah/issues/298)) ([635576f](https://github.com/emerconn/quickwah/commit/635576f25e0fabdb0c38eaacd2665b3b486676d3))


### Bug Fixes

* **needle-engine:** drop ungrounded optional enums without defaults ([#296](https://github.com/emerconn/quickwah/issues/296)) ([dd98115](https://github.com/emerconn/quickwah/commit/dd981150680cbf499a37e6ae2e1885d7f80d873f))


### Documentation

* **ui:** explain HA TTS disk cache in docs and TTS X-Ray empty state ([635576f](https://github.com/emerconn/quickwah/commit/635576f25e0fabdb0c38eaacd2665b3b486676d3))


### CI

* run security checks on pushes to main ([#297](https://github.com/emerconn/quickwah/issues/297)) ([5c65892](https://github.com/emerconn/quickwah/commit/5c65892c23f243e0215a747e13ca85b613fa219b))


### Chores

* **deps:** lock file maintenance ([#292](https://github.com/emerconn/quickwah/issues/292)) ([37f47f9](https://github.com/emerconn/quickwah/commit/37f47f9aac13ab5bf00c04abff6bc0a765735a0c))
* ignore uv.lock ([#290](https://github.com/emerconn/quickwah/issues/290)) ([7dbf21b](https://github.com/emerconn/quickwah/commit/7dbf21b6c7683bade92dc7971ad02d0a45095bb7))

## [0.18.0](https://github.com/emerconn/quickwah/compare/v0.17.0...v0.18.0) (2026-12-13)


### Features

* achieve Cactus Needle 3 parity across engine, agent, HA tools, and docs ([#284](https://github.com/emerconn/quickwah/issues/284)) ([0934dda](https://github.com/emerconn/quickwah/commit/0934ddaff6da71bb5e0ab4874cd53d8b21d9aa45))


### Bug Fixes

* **deps:** update cargo dependencies (non-major) ([#287](https://github.com/emerconn/quickwah/issues/287)) ([b534cd2](https://github.com/emerconn/quickwah/commit/b534cd2296515f78964ce5fa9a69a04582f9226e))
* **ha:** prevent select tool prefix collisions and contradictory light turn-off ([#277](https://github.com/emerconn/quickwah/issues/277)) ([a86fd09](https://github.com/emerconn/quickwah/commit/a86fd095b3b988df038ff7ccea0f6b214df1c714))
* **scripts:** resolve all open Opengrep code scanning alerts ([#282](https://github.com/emerconn/quickwah/issues/282)) ([c0948ca](https://github.com/emerconn/quickwah/commit/c0948cabbc4ad614c8ea249cebc69e836beeae58))
* **scripts:** resolve Opengrep code scanning alerts ([c0948ca](https://github.com/emerconn/quickwah/commit/c0948cabbc4ad614c8ea249cebc69e836beeae58))


### CI

* consolidate workflows, speed up PR builds, and optimize caching ([#278](https://github.com/emerconn/quickwah/issues/278)) ([11936da](https://github.com/emerconn/quickwah/commit/11936da4c2c2cdef9151092e5af20b37bb8d689a))
* remove concurrency cancellation from PR title workflow ([#289](https://github.com/emerconn/quickwah/issues/289)) ([76bedc0](https://github.com/emerconn/quickwah/commit/76bedc0d479b0ee109dbc5283e6dee214395a0bf))


### Chores

* **deps:** lock file maintenance ([#280](https://github.com/emerconn/quickwah/issues/280)) ([4bd2c36](https://github.com/emerconn/quickwah/commit/4bd2c362c75cd44a930f0cd068e87291abbf8a19))
* **deps:** lock file maintenance ([#288](https://github.com/emerconn/quickwah/issues/288)) ([2feece4](https://github.com/emerconn/quickwah/commit/2feece4f007687ae25029dbf8f9c1e89b8a2ee73))
* **deps:** update github actions ([#279](https://github.com/emerconn/quickwah/issues/279)) ([71e1a40](https://github.com/emerconn/quickwah/commit/71e1a409bbcdce53501620f712d6d5ae793da51f))
* **deps:** update github actions ([#285](https://github.com/emerconn/quickwah/issues/285)) ([68c2f32](https://github.com/emerconn/quickwah/commit/68c2f32341ebf7232aab407f49b84c058f22362b))
* **deps:** update rust:1-alpine docker digest to 2f8c15e ([#286](https://github.com/emerconn/quickwah/issues/286)) ([ed7edc6](https://github.com/emerconn/quickwah/commit/ed7edc65b476585d4a73aa1d02976a30b43a049a))


### Tests

* add config-matrix regression suites and tiered benchmarks ([#283](https://github.com/emerconn/quickwah/issues/283)) ([0a5fe21](https://github.com/emerconn/quickwah/commit/0a5fe219f7524c89e20d2f5bb3e977dbc8ab2515))

## [0.17.0](https://github.com/emerconn/quickwah/compare/v0.16.0...v0.17.0) (2026-12-09)


### ⚠ BREAKING CHANGES

* **ha:** standardize Quickwah HA integration versions on canonical vX.Y.Z ([#275](https://github.com/emerconn/quickwah/issues/275))

### Bug Fixes

* **ha:** format Quickwah Integration update row to match HA updates card ([#276](https://github.com/emerconn/quickwah/issues/276)) ([f1f0eea](https://github.com/emerconn/quickwah/commit/f1f0eea0fe78f4e3347478be8039cbef4721e33b))
* **ha:** standardize Quickwah HA integration versions on canonical vX.Y.Z ([#275](https://github.com/emerconn/quickwah/issues/275)) ([3159ec1](https://github.com/emerconn/quickwah/commit/3159ec1bf49dedebe5f5e7981abc764fbdb69ab8))


### Documentation

* **readme:** add My Home Assistant integration setup button ([#274](https://github.com/emerconn/quickwah/issues/274)) ([a0ae897](https://github.com/emerconn/quickwah/commit/a0ae8972e2ffe0088d9159fde9ab4808050de39f))
* rename spec tabs and consolidate internal docs into Development page ([#272](https://github.com/emerconn/quickwah/issues/272)) ([68169ad](https://github.com/emerconn/quickwah/commit/68169ad321fd697cc55792341bb40d834344e1bc))

## [0.16.0](https://github.com/emerconn/quickwah/compare/v0.15.1...v0.16.0) (2026-12-09)


### ⚠ BREAKING CHANGES

* **cli:** unify CLI flags across standalone and all-in-one binaries ([#271](https://github.com/emerconn/quickwah/issues/271))

### Features

* **cli:** unify CLI flags across standalone and all-in-one binaries ([#271](https://github.com/emerconn/quickwah/issues/271)) ([4ea53ce](https://github.com/emerconn/quickwah/commit/4ea53ce59cbdd71e9e09e7086462fc06b3fc524c))


### Bug Fixes

* **ha:** order set_lights parameters action/area/brightness/color to prevent color hallucinations ([#266](https://github.com/emerconn/quickwah/issues/266)) ([8b62b1e](https://github.com/emerconn/quickwah/commit/8b62b1e6831b7863eb8302ab382eabe39afb4e49))


### Documentation

* **readme:** simplify HA integration setup and clarify benchmark table ([#270](https://github.com/emerconn/quickwah/issues/270)) ([6b7270c](https://github.com/emerconn/quickwah/commit/6b7270c02113d893679d7e3592c18a976c89e495))
* **readme:** streamline root README for end users with bold highlights and HA quickstart ([#268](https://github.com/emerconn/quickwah/issues/268)) ([60db318](https://github.com/emerconn/quickwah/commit/60db3183d48ff49f0e86eddc82018218269a06ce))
* refresh overview, installation, usage, HA integration, and benchmark pages ([#269](https://github.com/emerconn/quickwah/issues/269)) ([ed9f597](https://github.com/emerconn/quickwah/commit/ed9f59788d46bff777a7d12c0dea2dedd2ea2f00))

## [0.15.1](https://github.com/emerconn/quickwah/compare/v0.15.0...v0.15.1) (2026-12-09)


### Bug Fixes

* **ha:** display conversation agent as quickwah-agent in Assist pipelines ([#265](https://github.com/emerconn/quickwah/issues/265)) ([572a068](https://github.com/emerconn/quickwah/commit/572a06845791364b0cba431e877c72b1abf930e5))


### CI

* **release:** publish quickwah-ha-integration.zip in an independent parallel job ([#263](https://github.com/emerconn/quickwah/issues/263)) ([4ecf4ed](https://github.com/emerconn/quickwah/commit/4ecf4ed59e88aaf231ddb482a20fc58ea4fdf791))


### Chores

* **deps:** lock file maintenance ([#262](https://github.com/emerconn/quickwah/issues/262)) ([7096b6f](https://github.com/emerconn/quickwah/commit/7096b6fbfa7e30bb703c849f5ac705dff6506ee3))

## [0.15.0](https://github.com/emerconn/quickwah/compare/v0.14.0...v0.15.0) (2026-12-09)


### Features

* **ha:** ship quickwah-ha-integration.zip release asset and install from it ([#257](https://github.com/emerconn/quickwah/issues/257)) ([26f325f](https://github.com/emerconn/quickwah/commit/26f325f2b3dd53fdcc455c433926f0805f89fab3))


### Bug Fixes

* **ha:** use has_entity_name=True with name=None to avoid doubled entity names ([#261](https://github.com/emerconn/quickwah/issues/261)) ([f96abfb](https://github.com/emerconn/quickwah/commit/f96abfb14a2352b5697982b3fa318618a0511262))


### Documentation

* **agents:** stop watching PR checks and retain worktrees until no longer needed ([#258](https://github.com/emerconn/quickwah/issues/258)) ([97e53f7](https://github.com/emerconn/quickwah/commit/97e53f74fb6c418287462a6abe9406c86c2e7a7b))


### Chores

* **deps:** lock file maintenance ([#256](https://github.com/emerconn/quickwah/issues/256)) ([6316173](https://github.com/emerconn/quickwah/commit/6316173498272c6a417990f26867636e1c1f2240))
* **deps:** update github actions ([#260](https://github.com/emerconn/quickwah/issues/260)) ([c97be80](https://github.com/emerconn/quickwah/commit/c97be8081bfaf33e87ec84822012e714c3908af0))

## [0.14.0](https://github.com/emerconn/quickwah/compare/v0.13.0...v0.14.0) (2026-12-09)


### Features

* **ha:** give Integration, Agent, STT, and TTS their own service rows with live versions ([#254](https://github.com/emerconn/quickwah/issues/254)) ([c08264e](https://github.com/emerconn/quickwah/commit/c08264e7e5788aa41352f83c049c1f64b1153350))


### Bug Fixes

* **ha:** use async_get_device_by_identifier to avoid HA 2026.12 deprecation warning ([#253](https://github.com/emerconn/quickwah/issues/253)) ([6235f95](https://github.com/emerconn/quickwah/commit/6235f951d6813a542a3abce4e675a3061c63c316))

## [0.13.0](https://github.com/emerconn/quickwah/compare/v0.12.1...v0.13.0) (2026-12-09)


### Features

* **ha:** show agent sw_version on service device and drop model ([#252](https://github.com/emerconn/quickwah/issues/252)) ([55ebec4](https://github.com/emerconn/quickwah/commit/55ebec4b46a7df77b0baa3bdc8fb456a754672ba))
* **ha:** split installable integration update entity from per-service container update entities ([#250](https://github.com/emerconn/quickwah/issues/250)) ([e0e0af9](https://github.com/emerconn/quickwah/commit/e0e0af948b581ee42ca029429712225366e6af95))

## [0.12.1](https://github.com/emerconn/quickwah/compare/v0.12.0...v0.12.1) (2026-12-09)


### CI

* consolidate HA integration checks into a single Validate [ha] job ([#247](https://github.com/emerconn/quickwah/issues/247)) ([4070ed4](https://github.com/emerconn/quickwah/commit/4070ed4430196f8298561a7190db28d1e5c4cd5f))
* merge Opengrep Rust and Python jobs into a single Opengrep job ([#249](https://github.com/emerconn/quickwah/issues/249)) ([5259547](https://github.com/emerconn/quickwah/commit/5259547f2cb95781b34671767427c284cb2791b2))

## [0.12.0](https://github.com/emerconn/quickwah/compare/v0.11.0...v0.12.0) (2026-12-09)


### Features

* **ha:** add Quickwah UpdateEntity and expose version on /healthz ([#239](https://github.com/emerconn/quickwah/issues/239)) ([2ca4086](https://github.com/emerconn/quickwah/commit/2ca40864c45ff50f727ba5253fa4a402f521b63c))


### Bug Fixes

* **ha:** define CONFIG_SCHEMA to resolve hassfest warning ([#240](https://github.com/emerconn/quickwah/issues/240)) ([6ad9159](https://github.com/emerconn/quickwah/commit/6ad9159809fdf727cb65c16589d9603bd861a9ff))
* **ha:** polish setup UI, voice names, transparent brand marks, and ToolResult ([#237](https://github.com/emerconn/quickwah/issues/237)) ([187de9d](https://github.com/emerconn/quickwah/commit/187de9d39a30527bc89e41e5495c3bfcbb411044))
* **py:** resolve Ruff formatting, lint, and Mypy findings ([#243](https://github.com/emerconn/quickwah/issues/243)) ([fb027cc](https://github.com/emerconn/quickwah/commit/fb027cce79ff208688102dbd13d3e91599b8b2b1))


### CI

* add Python lint/typecheck/SAST gates and standardize CI workflows ([#241](https://github.com/emerconn/quickwah/issues/241)) ([22910f6](https://github.com/emerconn/quickwah/commit/22910f6a6ba0a33fe63ff109072be9c157dad9cf))
* consolidate Rust and Python lint jobs to reduce runner contention ([#246](https://github.com/emerconn/quickwah/issues/246)) ([d02ae04](https://github.com/emerconn/quickwah/commit/d02ae04d406762a1f099e6c4a05b2564c4ef4614))
* move container image builds to dedicated container.yaml workflow ([#245](https://github.com/emerconn/quickwah/issues/245)) ([1082789](https://github.com/emerconn/quickwah/commit/1082789ff7a2ae59b2cc74898e9c834e9c9c0093))
* skip redundant non-caching checks on push to main ([#244](https://github.com/emerconn/quickwah/issues/244)) ([8e5f922](https://github.com/emerconn/quickwah/commit/8e5f9227914306fb2752f87310f049d6330fe9c9))


### Chores

* **deps:** update github actions ([#242](https://github.com/emerconn/quickwah/issues/242)) ([0cd20fe](https://github.com/emerconn/quickwah/commit/0cd20fe36682b83e9ed2b82c32240699e72a5f62))

## [0.11.0](https://github.com/emerconn/quickwah/compare/v0.10.0...v0.11.0) (2026-12-09)


### Features

* **ha:** add native conversation agent, Wyoming setup, and Assist pipeline config flow ([#236](https://github.com/emerconn/quickwah/issues/236)) ([6b0ed07](https://github.com/emerconn/quickwah/commit/6b0ed07ba1b3c5793a562e32a0adbd72eccbc71d))
* **scripts:** add --dry-run mode and read-only default to test_ha_assist.py ([#234](https://github.com/emerconn/quickwah/issues/234)) ([45947bc](https://github.com/emerconn/quickwah/commit/45947bcba2b1eb99048740a628c262f3cbcc7045))

## [0.10.0](https://github.com/emerconn/quickwah/compare/v0.9.0...v0.10.0) (2026-12-09)


### Features

* **ha:** prepare custom integration for HA Marketplace and HACS ([#231](https://github.com/emerconn/quickwah/issues/231)) ([838d13d](https://github.com/emerconn/quickwah/commit/838d13d5aaa4c15beedafaf8ab3ddb7984c41dd1))


### Documentation

* update v0.9.0 benchmark numbers across markdown docs ([#228](https://github.com/emerconn/quickwah/issues/228)) ([1423b0e](https://github.com/emerconn/quickwah/commit/1423b0eefdefd7902c31dec6e4f9be0bad67fd21))


### Chores

* **deps:** update github actions ([#232](https://github.com/emerconn/quickwah/issues/232)) ([42d145d](https://github.com/emerconn/quickwah/commit/42d145dd70bc7ed530d08e751efd8b2ab0271a2b))
* **docker:** standardize OCI image descriptions to match repo description ([#233](https://github.com/emerconn/quickwah/issues/233)) ([dc7becc](https://github.com/emerconn/quickwah/commit/dc7becc99b61761800c0a7d3957394ba29624dc3))
* sync HA manifest.json version via release-please ([#230](https://github.com/emerconn/quickwah/issues/230)) ([42aa850](https://github.com/emerconn/quickwah/commit/42aa8504f0efdce85f2ce46ceb28517c71e52a90))

## [0.9.0](https://github.com/emerconn/quickwah/compare/v0.8.1...v0.9.0) (2026-12-09)


### Features

* **ha:** add Quickwah Home Assistant LLM API custom component ([#225](https://github.com/emerconn/quickwah/issues/225)) ([7998c6e](https://github.com/emerconn/quickwah/commit/7998c6eee8cac2dcbdf3c2e510f29983ec8b61ce))


### Bug Fixes

* **agent:** improve light tool shortlisting, schema filtering, and confirmations ([#216](https://github.com/emerconn/quickwah/issues/216)) ([63aa58c](https://github.com/emerconn/quickwah/commit/63aa58c11a29f813e16e1b26790d0c603a6c0afe))
* **agent:** normalize HA 2026.12 prefixed intent tools and sanitize arguments ([#213](https://github.com/emerconn/quickwah/issues/213)) ([86e0299](https://github.com/emerconn/quickwah/commit/86e0299a82a3c0d1bdebd5caf585f66b2c01a1af))
* **agent:** support HA LiteLLM tool replies, compact enum tools, and tool-call logging ([#224](https://github.com/emerconn/quickwah/issues/224)) ([ccf26df](https://github.com/emerconn/quickwah/commit/ccf26df732c6c4e5334386d556d02c880a4b78d4))


### Documentation

* **agents:** document no mini-hassil architectural boundary ([#217](https://github.com/emerconn/quickwah/issues/217)) ([07b9cce](https://github.com/emerconn/quickwah/commit/07b9cce1d8c9e8ff6822919de31e7af6506fdced))
* **agents:** document no mini-hassil architectural boundary for quickwah-agent ([07b9cce](https://github.com/emerconn/quickwah/commit/07b9cce1d8c9e8ff6822919de31e7af6506fdced))
* **agents:** require temporary worktrees and cleanup for PR work ([#214](https://github.com/emerconn/quickwah/issues/214)) ([f2fe32d](https://github.com/emerconn/quickwah/commit/f2fe32db8aa5a7cd05b1c0df7736a71ec10edcf3))


### Chores

* add HA Assist API smoke-test script and update AGENTS.md ([#226](https://github.com/emerconn/quickwah/issues/226)) ([1229d62](https://github.com/emerconn/quickwah/commit/1229d62a7f1a4c51e98e215debfcda8a22890e3e))
* **deps:** lock file maintenance ([#218](https://github.com/emerconn/quickwah/issues/218)) ([3bea6d7](https://github.com/emerconn/quickwah/commit/3bea6d72870f832fba4d9b12dd3ea24a8af53b2f))
* **deps:** update github actions ([#223](https://github.com/emerconn/quickwah/issues/223)) ([e68b49b](https://github.com/emerconn/quickwah/commit/e68b49b61871e8e11feb82d499365483ca0ea653))

## [0.8.1](https://github.com/emerconn/quickwah/compare/v0.8.0...v0.8.1) (2026-12-09)


### Bug Fixes

* **agent:** resolve v0.8.0 Home Assistant agent reliability issues ([#208](https://github.com/emerconn/quickwah/issues/208)) ([c6594ae](https://github.com/emerconn/quickwah/commit/c6594ae3317fb4b0d79cacd8d86d87a6258ccb49))
* **security:** use tempfile::NamedTempFile in tts-engine tests ([#206](https://github.com/emerconn/quickwah/issues/206)) ([7c1528c](https://github.com/emerconn/quickwah/commit/7c1528cf1e93c486dccf66c5ec69444169777326))


### Refactoring

* **quickwah-stt:** extract Wyoming STT server library from quickwah ([#204](https://github.com/emerconn/quickwah/issues/204)) ([faa708f](https://github.com/emerconn/quickwah/commit/faa708f9d1b24caad49d73cab593b3daf0b119bb))


### CI

* consolidate image variants into one job per arch ([#210](https://github.com/emerconn/quickwah/issues/210)) ([262aa10](https://github.com/emerconn/quickwah/commit/262aa1039fd8d2a1fd8a35ebcbe27a3629d8dcde))
* move Miri to dedicated sharded nightly workflow ([#207](https://github.com/emerconn/quickwah/issues/207)) ([bbe3551](https://github.com/emerconn/quickwah/commit/bbe355187993a4b339364becf1cbc9a2ab9d8217))
* warm caches on main and use cached musl builds for PR images ([#211](https://github.com/emerconn/quickwah/issues/211)) ([3436844](https://github.com/emerconn/quickwah/commit/34368446a41a553f38aa5b1e88a47c7df95e894c))


### Chores

* **deps:** update github actions ([#209](https://github.com/emerconn/quickwah/issues/209)) ([72fa66b](https://github.com/emerconn/quickwah/commit/72fa66b451437e129c6943c9b618250b029929c7))

## [0.8.0](https://github.com/emerconn/quickwah/compare/v0.7.2...v0.8.0) (2026-12-09)


### Features

* advertise uniform quickwah-stt and quickwah-agent names to Home Assistant ([#150](https://github.com/emerconn/quickwah/issues/150)) ([86e6b5e](https://github.com/emerconn/quickwah/commit/86e6b5e11fabb88bbe7f5b4e3957f502bca98bc2))
* **stt:** normalize spoken English numbers to digits for Home Assistant Assist ([#151](https://github.com/emerconn/quickwah/issues/151)) ([b06bd10](https://github.com/emerconn/quickwah/commit/b06bd10f1208f00b1c83b41a9b0fd37755525292))
* **tts:** add model-dir INT8 quantizer, parity tests, and e2e TTFA reporting ([657fd2e](https://github.com/emerconn/quickwah/commit/657fd2e29553ffab0ee41aef54a3f1a4c5d53b9d))
* **tts:** add model-dir INT8 quantizer, parity tests, and e2e TTFA reporting ([#166](https://github.com/emerconn/quickwah/issues/166)) ([#190](https://github.com/emerconn/quickwah/issues/190)) ([657fd2e](https://github.com/emerconn/quickwah/commit/657fd2e29553ffab0ee41aef54a3f1a4c5d53b9d))


### Bug Fixes

* **agent:** cap tool_call array length, salvage truncated arrays, and include entity domains in context ([#148](https://github.com/emerconn/quickwah/issues/148)) ([3aa3e9b](https://github.com/emerconn/quickwah/commit/3aa3e9bfc0610d1c3e449daf3e8a693b22082715))
* **agent:** force &lt;tool_call&gt; after &lt;/think&gt; on grammar turns and classify get_live_context as query ([#153](https://github.com/emerconn/quickwah/issues/153)) ([5428c9c](https://github.com/emerconn/quickwah/commit/5428c9c25b9edb1e3b87c1d6b1b01de07e96bef9))
* **agent:** guard &lt;think&gt; repetition loops and make confidence gating opt-in by default ([#147](https://github.com/emerconn/quickwah/issues/147)) ([62206f5](https://github.com/emerconn/quickwah/commit/62206f52c9bb2f13be65921da963af0224ca0087))
* **agent:** recover unclosed &lt;tool_call&gt; outputs instead of returning HTTP 500 ([#145](https://github.com/emerconn/quickwah/issues/145)) ([705f3ab](https://github.com/emerconn/quickwah/commit/705f3ab5cca25e45a5812d77616128e606e65fc5))
* **agent:** sanitize HA tool args against live registry, handle HA error JSON, and deduplicate follow-ups ([#149](https://github.com/emerconn/quickwah/issues/149)) ([70be6e9](https://github.com/emerconn/quickwah/commit/70be6e9c3b6730df3c4176cc48768dd605c91c7a))
* **needle:** force newline before &lt;tool_call&gt; after &lt;/think&gt; ([#196](https://github.com/emerconn/quickwah/issues/196)) ([b57ee64](https://github.com/emerconn/quickwah/commit/b57ee644f53df6a91bd97985e2e989957669938d))
* **tts-engine:** resolve Miri UB in SIMD kernels and scale slow Miri tests ([#203](https://github.com/emerconn/quickwah/issues/203)) ([3df36a1](https://github.com/emerconn/quickwah/commit/3df36a1f593ac0c0ae434822c304212fa876a61f))


### Performance

* **agent:** gate think_repetition_penalty to reduced ladder depths (L &lt; 20) ([#198](https://github.com/emerconn/quickwah/issues/198)) ([0ba060f](https://github.com/emerconn/quickwah/commit/0ba060fa29700acdf2e87123baaa2658e0b36d3b))
* **agent:** zero-alloc KvCache reuse, conditional ProbeAccumulator, cached EntitySummary & think-token budget ([#175](https://github.com/emerconn/quickwah/issues/175)) ([b9e9d06](https://github.com/emerconn/quickwah/commit/b9e9d06d0ecded9b3e5c6a9c8fffef2169ba7ab0))
* **cact-core:** M=8 4x8-tiled qmat_mat microkernels & SIMD scale accumulation ([#182](https://github.com/emerconn/quickwah/issues/182)) ([f6d9930](https://github.com/emerconn/quickwah/commit/f6d99306d945a60e093fc7bab56a3cf552d462ae))
* **cact-core:** SIMD qmat_row_float with folded FWHT scale & opt-level=3 hot-dep overrides ([#177](https://github.com/emerconn/quickwah/issues/177)) ([584f94f](https://github.com/emerconn/quickwah/commit/584f94f44338a5ea638f412ae0806f668f71a002))
* **cact-core:** unpadded 24x32 Kronecker hada_mlp_768_1024, pre-transposed A^T & SIMD permute/SiLU ([#181](https://github.com/emerconn/quickwah/issues/181)) ([da6c6cd](https://github.com/emerconn/quickwah/commit/da6c6cd3fa9d65af300a2e16f74b2a624ef00196))
* **needle:** deterministic grammar token fast-forwarding & single-pass mask ([#171](https://github.com/emerconn/quickwah/issues/171)) ([d2e2fef](https://github.com/emerconn/quickwah/commit/d2e2fef8c64ceb20bf8ac29362febeb1baaf4248))
* **needle:** fuse QKVG/engram/mHC projections and shard decode rows ([#174](https://github.com/emerconn/quickwah/issues/174)) ([06c9051](https://github.com/emerconn/quickwah/commit/06c9051affd3a5562e8702f0b82df11f37bd2e35))
* **needle:** parallel prefill norm/FWHT/mHC stages & 2D small-suffix qmat_mat sharding ([#183](https://github.com/emerconn/quickwah/issues/183)) ([d1ef6a6](https://github.com/emerconn/quickwah/commit/d1ef6a63bc935867b2ccc7e56b83cda84b94483a))
* **needle:** SIMD int8 KV-cache attention, 6:1 GQA grouping, and cached f32 RoPE ([#159](https://github.com/emerconn/quickwah/issues/159)) ([#179](https://github.com/emerconn/quickwah/issues/179)) ([a4a66cb](https://github.com/emerconn/quickwah/commit/a4a66cbbbad72d9c6f088c1058347dec323d7cf4))
* **stt:** int8 4:1-GQA attention, SIMD f32 FFT-512 mel & zero-alloc Wyoming chunks ([#168](https://github.com/emerconn/quickwah/issues/168)) ([#194](https://github.com/emerconn/quickwah/issues/194)) ([85a9a4f](https://github.com/emerconn/quickwah/commit/85a9a4fa06f59bb09929c57e702bca1bdd7703f4))
* **stt:** lockstep M=5 batched beam decoder & fused encoder/decoder QKVG projections ([#191](https://github.com/emerconn/quickwah/issues/191)) ([42db940](https://github.com/emerconn/quickwah/commit/42db940c6bc4ae98b9c593949dec67132f2c535b))
* **tts:** add zero-alloc TtsWorkspace ping-pong arena and fast non-trace forward ([#165](https://github.com/emerconn/quickwah/issues/165)) ([#178](https://github.com/emerconn/quickwah/issues/178)) ([604ced7](https://github.com/emerconn/quickwah/commit/604ced7c715f95c88a9a15a152926929b4a03da7))
* **tts:** L1-time-tiled Conv1d/ConvTranspose1d, 4x8 GEMM & parallel AdaIN1d ([#188](https://github.com/emerconn/quickwah/issues/188)) ([66f83de](https://github.com/emerconn/quickwah/commit/66f83deb09afbfb053001f0fa65ceeafeee06d4f))
* **tts:** sentence-streaming Wyoming TTFA, zero-copy mmap safetensors & INT8 weight-only SIMD ([#189](https://github.com/emerconn/quickwah/issues/189)) ([16f96ee](https://github.com/emerconn/quickwah/commit/16f96ee3fbbdcd99077ac06bd2c0bffab7ba60db))
* **tts:** SIMD polynomial Snake1D/SourceModuleHnNsf/TorchStft & fast RNG ([#186](https://github.com/emerconn/quickwah/issues/186)) ([888b509](https://github.com/emerconn/quickwah/commit/888b509e1f094b23d1a3b06d8849c359109dfd81))


### Documentation

* **benchmarks:** clarify apples-to-apples L=20 comparison notes ([#154](https://github.com/emerconn/quickwah/issues/154)) ([c347faf](https://github.com/emerconn/quickwah/commit/c347faf5b7e74372cd3d2a603c6e9e593db77f9e))
* **benchmarks:** clarify apples-to-apples L=20 comparison notes ([#195](https://github.com/emerconn/quickwah/issues/195)) ([c347faf](https://github.com/emerconn/quickwah/commit/c347faf5b7e74372cd3d2a603c6e9e593db77f9e))
* note squash-merge commit body rule for Release Please ([#192](https://github.com/emerconn/quickwah/issues/192)) ([f2a4176](https://github.com/emerconn/quickwah/commit/f2a41767e0ba2d80b9f23e631c6cf0258d60177b))


### CI

* matrix Miri job across unsafe crates ([#202](https://github.com/emerconn/quickwah/issues/202)) ([d2a31e1](https://github.com/emerconn/quickwah/commit/d2a31e1a507e79a80753bc6447565333238daa62))
* run full Miri unsafe-code checks on Release Please PRs ([#193](https://github.com/emerconn/quickwah/issues/193)) ([efcf902](https://github.com/emerconn/quickwah/commit/efcf90243bd81d922469016ad7fadcb6c4bd09cc))
* run workspace tests with cargo-nextest ([#200](https://github.com/emerconn/quickwah/issues/200)) ([a9d66a5](https://github.com/emerconn/quickwah/commit/a9d66a55eec11dd7255d58aa0f769a4fdc1f664e))
* skip redundant CI runs on push to main ([#199](https://github.com/emerconn/quickwah/issues/199)) ([c417bd9](https://github.com/emerconn/quickwah/commit/c417bd965a33b9e9eeb00a8798fd9f6613748235))
* stop cancelling in-progress PR Title checks ([#201](https://github.com/emerconn/quickwah/issues/201)) ([ad8392f](https://github.com/emerconn/quickwah/commit/ad8392f0c652dc4a4af3eab4860b1b83c30f19be))


### Chores

* **deps:** update github actions ([#180](https://github.com/emerconn/quickwah/issues/180)) ([98be0ee](https://github.com/emerconn/quickwah/commit/98be0eea3100ad87cada23fe668a364777f51a25))
* **deps:** update rust crate serde to v1.0.230 ([#184](https://github.com/emerconn/quickwah/issues/184)) ([db4f318](https://github.com/emerconn/quickwah/commit/db4f318a3a54cfd235b23af563e08c8236b9d714))

## [0.7.2](https://github.com/emerconn/quickwah/compare/v0.7.1...v0.7.2) (2026-12-08)


### Bug Fixes

* **agent:** compact HA prompts/schemas, recalibrate confidence defaults, and log voice text at INFO ([#144](https://github.com/emerconn/quickwah/issues/144)) ([32393fe](https://github.com/emerconn/quickwah/commit/32393fec025913c435219c953f271e0aa0d82098))


### Documentation

* restore default Agent port 8080 in quickstart and docs ([#143](https://github.com/emerconn/quickwah/issues/143)) ([4f3287e](https://github.com/emerconn/quickwah/commit/4f3287e0ba218d432db8a7da806d4c81b77479c4))
* restore standard Wyoming TTS port 10200 in quickstart and docs ([#142](https://github.com/emerconn/quickwah/issues/142)) ([059a959](https://github.com/emerconn/quickwah/commit/059a95903f9694cd72ab49efffb360eec41aa69d))
* use host ports 10300/10301/10302 in quickstart and docs ([#140](https://github.com/emerconn/quickwah/issues/140)) ([bafcf47](https://github.com/emerconn/quickwah/commit/bafcf472a8f06c43d92cebdee4a85445ffe38444))


### Chores

* **deps:** lock file maintenance ([#134](https://github.com/emerconn/quickwah/issues/134)) ([bd82a2a](https://github.com/emerconn/quickwah/commit/bd82a2a6fc5086441cfeb4e0f76af1fe2e45741e))

## [0.7.1](https://github.com/emerconn/quickwah/compare/v0.7.0...v0.7.1) (2026-12-08)


### Bug Fixes

* **agent:** normalize HA dynamic system prompt for prefix caching and log turn timings at INFO ([#137](https://github.com/emerconn/quickwah/issues/137)) ([0df0176](https://github.com/emerconn/quickwah/commit/0df01762bdf03745e5e54f9359c8fcda34f4d3eb))

## [0.7.0](https://github.com/emerconn/quickwah/compare/v0.6.0...v0.7.0) (2026-12-07)


### ⚠ BREAKING CHANGES

* **cli:** standardize all CLI flags and environment variable names ([#135](https://github.com/emerconn/quickwah/issues/135))

### Features

* **cli:** standardize all CLI flags and environment variable names ([#135](https://github.com/emerconn/quickwah/issues/135)) ([4e65ca2](https://github.com/emerconn/quickwah/commit/4e65ca21298c9dc95d97da5c3c501e5a11c31ecd)), closes [#132](https://github.com/emerconn/quickwah/issues/132)


### Bug Fixes

* **agent:** eliminate 100% single-core hang and RAM spike on live HA Assist prompts ([#133](https://github.com/emerconn/quickwah/issues/133)) ([efe6d05](https://github.com/emerconn/quickwah/commit/efe6d053116c85c718dc90f899267af808180239))


### CI

* **release:** parallelize image builds and match CI build path ([#130](https://github.com/emerconn/quickwah/issues/130)) ([62fd06f](https://github.com/emerconn/quickwah/commit/62fd06ff47822a8ffd76078b658a9a9d2f3a6fd8))


### Chores

* **bench:** rename NAS benchmark scripts for component uniformity ([#136](https://github.com/emerconn/quickwah/issues/136)) ([7253bee](https://github.com/emerconn/quickwah/commit/7253bee19df87ae92b94f350eef2f939bf6dc9ba))

## [0.6.0](https://github.com/emerconn/quickwah/compare/v0.5.0...v0.6.0) (2026-12-07)


### Features

* **agent:** implement HA Conversation Agent (quickwah-agent) ([#116](https://github.com/emerconn/quickwah/issues/116)) ([#124](https://github.com/emerconn/quickwah/issues/124)) ([903b0d5](https://github.com/emerconn/quickwah/commit/903b0d5e3ac92da2b3f6cb54efb2e18c4402467d))
* extract cact-core crate and add hada_mlp 768-&gt;1024 kernels ([#114](https://github.com/emerconn/quickwah/issues/114)) ([2e273ee](https://github.com/emerconn/quickwah/commit/2e273ee63b0d3b6567e0006a98bbfbf4622947a4))
* multi-target packaging, all-in-one suite, and low-end benchmarks ([#127](https://github.com/emerconn/quickwah/issues/127)) ([05dce5c](https://github.com/emerconn/quickwah/commit/05dce5cfcb5c5cec3dd64134f9a465082955f8b6))
* **needle-engine:** implement pure-Rust Needle 3 inference engine ([#115](https://github.com/emerconn/quickwah/issues/115)) ([#122](https://github.com/emerconn/quickwah/issues/122)) ([7303c32](https://github.com/emerconn/quickwah/commit/7303c32e431d7f28823ee6877510ecf8cf4959e0))
* **tts:** implement pure-Rust KittenTTS 2 (Nano & Pico) engine and quickwah-tts ([#117](https://github.com/emerconn/quickwah/issues/117)) ([#125](https://github.com/emerconn/quickwah/issues/125)) ([ca2eac7](https://github.com/emerconn/quickwah/commit/ca2eac74667ee41ef4f902fb9d640d2f2f7de7de))


### Bug Fixes

* **deps:** update cargo dependencies (non-major) ([#108](https://github.com/emerconn/quickwah/issues/108)) ([d6653bd](https://github.com/emerconn/quickwah/commit/d6653bddd7719bffe9f1d732062a343df9affb81))


### Documentation

* add end-to-end voice pipeline architecture and roadmap ([#106](https://github.com/emerconn/quickwah/issues/106)) ([9f5dd73](https://github.com/emerconn/quickwah/commit/9f5dd738e628224ae0f056dac9ddd9a6773eadd6))
* add mdBook documentation site and GitHub Pages workflow ([#83](https://github.com/emerconn/quickwah/issues/83)) ([0a38823](https://github.com/emerconn/quickwah/commit/0a38823d7e10a77d11ade889be0ca86d6cff6fe5))
* add Needle 3 technical spec and update workspace roadmap ([#110](https://github.com/emerconn/quickwah/issues/110)) ([052386f](https://github.com/emerconn/quickwah/commit/052386fd060f543ad8e6791c12caf1a80ec1ffe2))
* add rapid-development warning banner to README and docs ([#113](https://github.com/emerconn/quickwah/issues/113)) ([14c4348](https://github.com/emerconn/quickwah/commit/14c43481e438b15b6ac0b6d3cb23c45c51334bbd))
* finalize quickwah naming and feature-gated bin targets ([#112](https://github.com/emerconn/quickwah/issues/112)) ([ecad9e4](https://github.com/emerconn/quickwah/commit/ecad9e4631b3c39c9c666e39c6a63b013a018232))
* link architecture roadmap to GitHub tracking issues ([#121](https://github.com/emerconn/quickwah/issues/121)) ([1c4555c](https://github.com/emerconn/quickwah/commit/1c4555c24ae164be0f84393eb18b1982e310b0ba))
* move Benchmarks above Quick Start in README ([#88](https://github.com/emerconn/quickwah/issues/88)) ([dce668d](https://github.com/emerconn/quickwah/commit/dce668d868df666643ca026922fadcdf8f5f078a))
* move Benchmarks section above Quick Start in README ([dce668d](https://github.com/emerconn/quickwah/commit/dce668d868df666643ca026922fadcdf8f5f078a))
* move CPU-only bullet to Key Features ([#103](https://github.com/emerconn/quickwah/issues/103)) ([62d8e22](https://github.com/emerconn/quickwah/commit/62d8e22b7838eafbceaddb3885e8f6da96e5c273))
* note CPU-only execution under Why quickwah ([#102](https://github.com/emerconn/quickwah/issues/102)) ([bd9c9c3](https://github.com/emerconn/quickwah/commit/bd9c9c36ceb3402cbf2806c34ecd04270e8d8e6a))
* note Whistle and Needle fine-tuning as future optimizations ([#111](https://github.com/emerconn/quickwah/issues/111)) ([fd7bce6](https://github.com/emerconn/quickwah/commit/fd7bce622112ba8b442fd4be11a0dd2095297854))
* remove unused docs/src/changelog.md stub ([#101](https://github.com/emerconn/quickwah/issues/101)) ([f625495](https://github.com/emerconn/quickwah/commit/f625495f38a525b7f0940db35811ec82aa8feb4e))
* show versions with dates only in changelog sidebar ([#100](https://github.com/emerconn/quickwah/issues/100)) ([0526ec2](https://github.com/emerconn/quickwah/commit/0526ec23deaf2214232ba6884fec746434cea749))
* simplify README and align with mdBook overview ([#86](https://github.com/emerconn/quickwah/issues/86)) ([daa4054](https://github.com/emerconn/quickwah/commit/daa40549afe182fdeb7ff9007af9b5cc7050f4d9))
* simplify README intro and Key Features ([#87](https://github.com/emerconn/quickwah/issues/87)) ([5ce6f78](https://github.com/emerconn/quickwah/commit/5ce6f7834e96da2edeff8943a61f67774cb73c68))
* specify wake word and TTS choices in architecture roadmap ([#107](https://github.com/emerconn/quickwah/issues/107)) ([3791c0e](https://github.com/emerconn/quickwah/commit/3791c0eccddb2f6e0cc25653b9799f8191b4d676))
* tighten Why quickwah intro line in README ([#89](https://github.com/emerconn/quickwah/issues/89)) ([0d2d995](https://github.com/emerconn/quickwah/commit/0d2d995b7261307a1d8b41c00effc87e0a705ba0))


### CI

* enable color logs for Renovate, Opengrep, and CI tools ([#93](https://github.com/emerconn/quickwah/issues/93)) ([0343ea7](https://github.com/emerconn/quickwah/commit/0343ea71a2df32fa4c70175708ec13e3b4824ac7))
* exclude Opengrep Rust unsafe-usage rule ([#97](https://github.com/emerconn/quickwah/issues/97)) ([c1e8986](https://github.com/emerconn/quickwah/commit/c1e89862232183fe9b7e4c40d2dcafa7a0953a08))
* pass workflow expressions via env and use self-repository action syntax ([#96](https://github.com/emerconn/quickwah/issues/96)) ([1cce9ad](https://github.com/emerconn/quickwah/commit/1cce9adf600be1a07fb8aa80632aba939e71c5f3))
* pin all GitHub Actions to commit SHAs ([#92](https://github.com/emerconn/quickwah/issues/92)) ([4465781](https://github.com/emerconn/quickwah/commit/446578156622cdfb471d52544d545f1b0d1dd851))
* replace CodeQL with Opengrep and Zizmor (~3m 35s saved) ([#91](https://github.com/emerconn/quickwah/issues/91)) ([47221f3](https://github.com/emerconn/quickwah/commit/47221f377f00b986a3cc11769aefca388a130d80))
* revert release-please to default changelog generator ([#105](https://github.com/emerconn/quickwah/issues/105)) ([897262f](https://github.com/emerconn/quickwah/commit/897262fdc4a54280abe212f2a355e450afada9ae))
* run Renovate at 6am CT and align lock file maintenance schedule ([#99](https://github.com/emerconn/quickwah/issues/99)) ([3d0b9a8](https://github.com/emerconn/quickwah/commit/3d0b9a8e52fd389712620d048220cb219271de1f))
* scope GitHub Pages workflow permissions to jobs ([#94](https://github.com/emerconn/quickwah/issues/94)) ([77c4c6e](https://github.com/emerconn/quickwah/commit/77c4c6e437eabe31d12ceea6c60e7168e0cd6e66))
* standardize step names and use native cargo-deny/mdbook (~34s saved) ([#98](https://github.com/emerconn/quickwah/issues/98)) ([9283c3e](https://github.com/emerconn/quickwah/commit/9283c3e48a34b5ac591b80b8db363c77e650376f))
* use GitHub changelog generator in release-please ([#104](https://github.com/emerconn/quickwah/issues/104)) ([c2aab84](https://github.com/emerconn/quickwah/commit/c2aab8475e61ba30db8426a2ebab1ce0fbf0e20c))


### Chores

* **deps:** lock file maintenance ([#109](https://github.com/emerconn/quickwah/issues/109)) ([da54ad8](https://github.com/emerconn/quickwah/commit/da54ad84c916fcf3c843107dd0c9f9c205aaad70))
* **deps:** lock file maintenance ([#90](https://github.com/emerconn/quickwah/issues/90)) ([70092d2](https://github.com/emerconn/quickwah/commit/70092d24c8754b85c329289ec47cd9832fd49f46))
* **deps:** update rust crate serde_json to v1.0.156 ([#85](https://github.com/emerconn/quickwah/issues/85)) ([f45a35c](https://github.com/emerconn/quickwah/commit/f45a35c6f2296ee9fdc8d343e302d89d6a9e9fdf))
* **docker:** pin base image digests and suppress Opengrep false positives ([#95](https://github.com/emerconn/quickwah/issues/95)) ([84cbb1f](https://github.com/emerconn/quickwah/commit/84cbb1ff5829f049743ad5a6deb9676f0805e540))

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
