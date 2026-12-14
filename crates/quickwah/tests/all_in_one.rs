//! Integration tests for `quickwah` (all-in-one): verifies that a single Home Assistant
//! WebSocket connection feeds BOTH the Conversation Agent's `HaRegistry` cache
//! and STT's `KeywordAutomaton` cache without duplicating connections.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use arc_swap::ArcSwap;
use futures_util::{SinkExt, StreamExt};
use ha_client::{HaClientConfig, HaRegistry};
use quickwah::all_cli::{run_shared_ha_sync_loop, sync_shared_ha_once};
use quickwah_stt::ha_keywords::KeywordCompiler;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::watch;
use tokio_tungstenite::tungstenite::Message;
use whistle_engine::KeywordAutomaton;

struct RecordingCompiler {
    captured: Mutex<Vec<String>>,
    compile_count: AtomicUsize,
}

impl RecordingCompiler {
    fn new() -> Self {
        Self {
            captured: Mutex::new(Vec::new()),
            compile_count: AtomicUsize::new(0),
        }
    }
}

impl KeywordCompiler for RecordingCompiler {
    fn compile_keywords(&self, keywords: &[String]) -> KeywordAutomaton {
        *self.captured.lock().unwrap() = keywords.to_vec();
        self.compile_count.fetch_add(1, Ordering::SeqCst);
        KeywordAutomaton::default()
    }
}

fn mock_ha_response(id: u64, msg_type: &str) -> Value {
    match msg_type {
        "homeassistant/expose_entity/list" => json!({
            "id": id,
            "type": "result",
            "success": true,
            "result": {
                "exposed_entities": {
                    "light.kitchen": { "conversation": true },
                    "climate.living_room": { "conversation": true },
                    "switch.hidden": { "conversation": false }
                }
            }
        }),
        "config/entity_registry/list" => json!({
            "id": id,
            "type": "result",
            "success": true,
            "result": [
                {
                    "entity_id": "light.kitchen",
                    "name": "Kitchen Ceiling",
                    "original_name": "Kitchen Light",
                    "area_id": "kitchen",
                    "aliases": ["Counter Lights"]
                },
                {
                    "entity_id": "switch.hidden",
                    "name": "Hidden Switch",
                    "aliases": ["Do Not Expose"]
                }
            ]
        }),
        "config/area_registry/list" => json!({
            "id": id,
            "type": "result",
            "success": true,
            "result": [
                { "area_id": "kitchen", "name": "Kitchen", "aliases": ["Galley"] }
            ]
        }),
        "config/floor_registry/list" => json!({
            "id": id,
            "type": "result",
            "success": true,
            "result": [
                { "floor_id": "downstairs", "name": "Downstairs", "aliases": ["First Floor"] }
            ]
        }),
        "get_states" => json!({
            "id": id,
            "type": "result",
            "success": true,
            "result": [
                {
                    "entity_id": "climate.living_room",
                    "state": "heat",
                    "attributes": { "friendly_name": "Main Thermostat" }
                }
            ]
        }),
        other => panic!("unexpected HA command: {other}"),
    }
}

async fn spawn_mock_ha_server() -> (std::net::SocketAddr, Arc<AtomicUsize>, watch::Sender<bool>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let connections = Arc::new(AtomicUsize::new(0));
    let conn_counter = Arc::clone(&connections);
    let (stop_tx, mut stop_rx) = watch::channel(false);

    tokio::spawn(async move {
        loop {
            tokio::select! {
                accepted = listener.accept() => {
                    let Ok((stream, _)) = accepted else { break };
                    conn_counter.fetch_add(1, Ordering::SeqCst);
                    tokio::spawn(async move {
                        let mut ws = tokio_tungstenite::accept_async(stream).await.unwrap();
                        ws.send(Message::Text(
                            json!({"type": "auth_required", "ha_version": "2025.4.0"})
                                .to_string()
                                .into(),
                        ))
                        .await
                        .unwrap();

                        let auth = ws.next().await.unwrap().unwrap();
                        let auth_json: Value = serde_json::from_str(auth.to_text().unwrap()).unwrap();
                        assert_eq!(auth_json["type"], "auth");
                        assert_eq!(auth_json["access_token"], "shared-ha-token");

                        ws.send(Message::Text(
                            json!({"type": "auth_ok", "ha_version": "2025.4.0"})
                                .to_string()
                                .into(),
                        ))
                        .await
                        .unwrap();

                        while let Some(Ok(Message::Text(txt))) = ws.next().await {
                            let req: Value = serde_json::from_str(&txt).unwrap();
                            let id = req["id"].as_u64().unwrap();
                            let resp = mock_ha_response(id, req["type"].as_str().unwrap());
                            ws.send(Message::Text(resp.to_string().into())).await.unwrap();
                        }
                    });
                }
                _ = stop_rx.changed() => {
                    if *stop_rx.borrow() {
                        break;
                    }
                }
            }
        }
    });

    (addr, connections, stop_tx)
}

#[tokio::test]
async fn shared_ha_sync_once_updates_both_agent_registry_and_stt_keywords_in_single_ws_connection()
{
    let (addr, connections, stop_tx) = spawn_mock_ha_server().await;

    let config = HaClientConfig::new(
        &format!("http://{addr}"),
        "shared-ha-token".to_owned(),
        3600,
        vec!["Custom Wake".to_owned()],
    )
    .unwrap();

    let compiler = RecordingCompiler::new();
    let registry = ArcSwap::from_pointee(HaRegistry::default());
    let keywords = ArcSwap::from_pointee(KeywordAutomaton::default());
    let before_reg_ptr = Arc::as_ptr(&registry.load_full());
    let before_kw_ptr = Arc::as_ptr(&keywords.load_full());

    let (synced_registry, kw_count) = sync_shared_ha_once(&config, &compiler, &registry, &keywords)
        .await
        .unwrap();

    // Exactly ONE WebSocket connection must be opened for both STT and Agent.
    assert_eq!(connections.load(Ordering::SeqCst), 1);

    // Both ArcSwaps must be hot-swapped.
    assert_ne!(before_reg_ptr, Arc::as_ptr(&registry.load_full()));
    assert_ne!(before_kw_ptr, Arc::as_ptr(&keywords.load_full()));

    // Agent registry cache has exposed entities, areas, and floors (and excludes hidden switch).
    assert_eq!(synced_registry.entities.len(), 2);
    assert!(
        synced_registry
            .entities
            .iter()
            .any(|e| e.entity_id == "light.kitchen")
    );
    assert!(
        synced_registry
            .entities
            .iter()
            .any(|e| e.entity_id == "climate.living_room")
    );
    assert!(
        !synced_registry
            .entities
            .iter()
            .any(|e| e.entity_id == "switch.hidden")
    );
    assert_eq!(synced_registry.areas.len(), 1);
    assert_eq!(synced_registry.floors.len(), 1);

    // STT keyword compiler received all extracted names/aliases + extra_keywords.
    let captured = compiler.captured.lock().unwrap().clone();
    assert_eq!(kw_count, captured.len());
    assert_eq!(compiler.compile_count.load(Ordering::SeqCst), 1);
    assert!(captured.contains(&"Kitchen Ceiling".to_owned()));
    assert!(captured.contains(&"Counter Lights".to_owned()));
    assert!(captured.contains(&"Main Thermostat".to_owned()));
    assert!(captured.contains(&"Custom Wake".to_owned()));
    assert!(!captured.contains(&"Hidden Switch".to_owned()));

    let _ = stop_tx.send(true);
}

#[tokio::test]
async fn shared_ha_sync_loop_populates_both_caches_and_stops_cleanly() {
    let (addr, connections, stop_tx) = spawn_mock_ha_server().await;

    let config = HaClientConfig::new(
        &format!("http://{addr}"),
        "shared-ha-token".to_owned(),
        3600,
        vec!["Patio".to_owned()],
    )
    .unwrap();

    let compiler = Arc::new(RecordingCompiler::new());
    let registry = Arc::new(ArcSwap::from_pointee(HaRegistry::default()));
    let keywords = Arc::new(ArcSwap::from_pointee(KeywordAutomaton::default()));
    let (shutdown_tx, shutdown_rx) = watch::channel(false);

    let loop_handle = tokio::spawn(run_shared_ha_sync_loop(
        config,
        Arc::clone(&compiler),
        Arc::clone(&registry),
        Arc::clone(&keywords),
        shutdown_rx,
    ));

    // Wait briefly for the initial sync to complete.
    tokio::time::timeout(Duration::from_secs(5), async {
        while registry.load().entities.is_empty() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("shared HA sync loop should populate registry");

    assert_eq!(connections.load(Ordering::SeqCst), 1);
    assert_eq!(registry.load().entities.len(), 2);
    assert!(
        compiler
            .captured
            .lock()
            .unwrap()
            .contains(&"Patio".to_owned())
    );

    let _ = shutdown_tx.send(true);
    tokio::time::timeout(Duration::from_secs(2), loop_handle)
        .await
        .expect("shared HA sync loop should exit promptly on shutdown")
        .unwrap();
    let _ = stop_tx.send(true);
}

mod web_ui_integration {
    use std::sync::Arc;
    use std::time::Duration;

    use arc_swap::ArcSwap;
    use ha_client::HaRegistry;
    use needle_engine::{ParsedResponse, ToolCall};
    use quickwah::ui::{
        AllInOneUiConfig, AllInOneUiHandler, SttModelSummary, SttUiSource, UiCactArchitecture,
        UiCactCodebooks, UiCactHeaderField, UiCactModelInspection, UiCactTensorCategory,
        UiEventBus, base64_decode, base64_encode,
    };
    use quickwah_agent::{
        AgentBackend, AgentConfig, AgentError, ConversationAgent, HttpServerState,
        InferenceRequest, InferenceResult, InferenceTraceDetails, PrefixCacheStats,
        run_http_server,
    };
    use quickwah_tts::Synthesizer;
    use serde_json::{Value, json};
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    use tokio::net::{TcpListener, TcpStream};
    use tokio::sync::watch;
    use tts_engine::{SynthesisOutput, TtsError, VoiceMeta};
    use whistle_engine::{
        BeamHypothesisTrace, KeywordAutomaton, KeywordHit, Language, MelSpectrogramTrace,
        SttTurnTrace, WhistleError,
    };

    struct MockSttSource;

    impl SttUiSource for MockSttSource {
        fn model_summary(&self) -> SttModelSummary {
            SttModelSummary {
                loaded: true,
                name: "Cactus Whistle (Mock)".to_owned(),
                file_bytes: 16_900_000,
                active_layers: 8,
                max_layers: 8,
                vocab_size: 8199,
                languages: vec!["en".to_owned(), "de".to_owned()],
            }
        }

        fn cact_inspection(&self) -> Option<UiCactModelInspection> {
            Some(UiCactModelInspection {
                model_kind: "whistle".to_owned(),
                file_bytes: 16_900_000,
                magic_tag_hex: "0x05E12A84".to_owned(),
                num_tensors: 681,
                codebook_len: 28,
                codebooks: UiCactCodebooks {
                    cq2: vec![-0.15, -0.05, 0.05, 0.15],
                    cq3: vec![-0.2, -0.14, -0.08, -0.02, 0.02, 0.08, 0.14, 0.2],
                    cq4: (0..16).map(|i| -0.22 + (i as f32) * 0.03).collect(),
                },
                header_fields: vec![UiCactHeaderField {
                    word: 0,
                    offset: 0,
                    name: "tag".to_owned(),
                    field_type: "u32".to_owned(),
                    value: "0x05E12A84".to_owned(),
                    notes: "Magic tag".to_owned(),
                }],
                categories: vec![UiCactTensorCategory {
                    name: "Encoder Blocks".to_owned(),
                    count: 200,
                    bytes: 8_000_000,
                    share_pct: 47.3,
                    quant_note: Some("CQ2/CQ3/CQ4".to_owned()),
                }],
                architecture: UiCactArchitecture {
                    d_model: 512,
                    num_heads: 8,
                    num_kv_heads: 2,
                    num_layers: 8,
                    active_depth: 8,
                    active_layers: (0..8).collect(),
                    mhc_lanes: 4,
                    hada_n: 512,
                    kv_bits: 8,
                    sliding_window: 0,
                    global_attention_layers: (0..8).collect(),
                    engram_sites: vec![3, 7],
                    active_engram_sites: vec![3, 7],
                    engram_orders: vec![2, 3],
                    engram_slots: 1024,
                    engram_sub_dim: 64,
                    num_engram_tables: 4,
                    rope_theta: 10000.0,
                    unpaged_bytes_saved: 0,
                    active_bytes: 16_900_000,
                },
            })
        }

        fn transcribe_traced(
            &self,
            pcm_16k_f32: &[f32],
            language_override: Option<Language>,
            _keywords: Option<Arc<KeywordAutomaton>>,
        ) -> Result<SttTurnTrace, WhistleError> {
            let dur_ms = (pcm_16k_f32.len() as f64 / 16_000.0) * 1000.0;
            Ok(SttTurnTrace {
                transcript: "Turn off the kitchen pendant lights".to_owned(),
                language: language_override.unwrap_or(Language::En).code().to_owned(),
                active_layers: (0..8).collect(),
                max_layers: 8,
                audio_duration_ms: dur_ms,
                is_silence: false,
                band_db_range: 28.0,
                mel_ms: 1.2,
                encoder_ms: 12.5,
                decoder_ms: 18.3,
                total_ms: 32.0,
                rtf: 0.03,
                waveform_peaks: vec![0.1, -0.4, 0.6, -0.2],
                mel_spectrogram: MelSpectrogramTrace {
                    frames: 4,
                    raw_frames: 100,
                    encoder_frames_80ms: 13,
                    bins: 80,
                    min_db: -4.0,
                    max_db: 2.0,
                    data: vec![vec![0.0; 80]; 4],
                },
                beams: vec![BeamHypothesisTrace {
                    text: "Turn off the kitchen pendant lights".to_owned(),
                    score: -0.12,
                    acoustic_logprob: -0.62,
                    keyword_bonus: 0.5,
                    token_count: 6,
                }],
                keyword_hits: vec![KeywordHit {
                    keyword: "Kitchen Pendant Lights".to_owned(),
                    token_span: [2, 5],
                    bonus: 0.5,
                }],
                partials: Vec::new(),
            })
        }
    }

    struct MockAgentBackend;

    impl AgentBackend for MockAgentBackend {
        fn infer(&self, req: &InferenceRequest) -> Result<InferenceResult, AgentError> {
            let trace = req.capture_trace.then(|| InferenceTraceDetails {
                prefill_ms: 8.5,
                decode_ms: 14.2,
                cached_prefix_tokens: 120,
                prefilled_tokens: 14,
                matched_triggers: vec!["set_lights".to_owned()],
                min_calls_forced: true,
                head_confidence: Some(0.94),
                min_call_token_prob: Some(0.89),
                token_steps: Vec::new(),
                ..InferenceTraceDetails::default()
            });
            Ok(InferenceResult {
                raw_output: r#"<tool_call>{"name":"set_lights","arguments":{"area":"Kitchen","state":"off"}}</tool_call>"#.to_owned(),
                parsed: ParsedResponse {
                    thinking: None,
                    tool_calls: vec![ToolCall {
                        name: "set_lights".to_owned(),
                        arguments: json!({"area": "Kitchen", "state": "off"}),
                    }],
                    has_tool_call_block: true,
                    text: None,
                },
                confidence: Some(0.89),
                triggered: true,
                prefix_cache_hit: true,
                prompt_tokens: 134,
                completion_tokens: 12,
                trace,
            })
        }

        fn prefix_cache_stats(&self) -> PrefixCacheStats {
            PrefixCacheStats {
                hits: 3,
                misses: 1,
                cached_tokens: 120,
            }
        }
    }

    struct MockTtsSynth {
        voices: Vec<VoiceMeta>,
    }

    impl MockTtsSynth {
        fn new() -> Self {
            Self {
                voices: vec![VoiceMeta {
                    key: "expr-voice-2-f".to_owned(),
                    name: "Bella".to_owned(),
                    description: "Bella (mock)".to_owned(),
                }],
            }
        }
    }

    impl Synthesizer for MockTtsSynth {
        fn model_name(&self) -> &'static str {
            "Kitten TTS 2 Pico (Mock)"
        }

        fn sample_rate(&self) -> u32 {
            24_000
        }

        fn available_voices(&self) -> &[VoiceMeta] {
            &self.voices
        }

        fn default_voice(&self) -> &'static str {
            "expr-voice-2-f"
        }

        fn resolve_voice_key(&self, _voice: Option<&str>) -> Result<&str, TtsError> {
            Ok("expr-voice-2-f")
        }

        fn synthesize(
            &self,
            _text: &str,
            _voice: Option<&str>,
            _speed: f32,
        ) -> Result<SynthesisOutput, TtsError> {
            Ok(SynthesisOutput {
                samples: vec![0.0, 0.25, -0.25, 0.1, -0.1, 0.0],
                sample_rate: 24_000,
                durations: vec![1],
            })
        }
    }

    async fn http_request(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        body: Option<&str>,
    ) -> (u16, String, Vec<u8>) {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        let body_bytes = body.map_or_else(Vec::new, |s| s.as_bytes().to_vec());
        let req = format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body_bytes.len()
        );
        stream.write_all(req.as_bytes()).await.unwrap();
        if !body_bytes.is_empty() {
            stream.write_all(&body_bytes).await.unwrap();
        }
        stream.flush().await.unwrap();

        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).await.unwrap();
        let split = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("valid HTTP response");
        let headers = String::from_utf8_lossy(&raw[..split]).into_owned();
        let status: u16 = headers
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        (status, headers, raw[split + 4..].to_vec())
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn all_in_one_web_ui_serves_assets_state_cact_sandbox_and_sse() {
        let ui_bus = Arc::new(UiEventBus::new());
        let cfg =
            AgentConfig::default().with_ha_token(Some("secret-ha-token-never-expose".to_owned()));
        let agent = Arc::new(
            ConversationAgent::new(Arc::new(MockAgentBackend), cfg)
                .with_trace_observer(ui_bus.agent_observer(8192)),
        );
        let keywords = Arc::new(ArcSwap::from_pointee(
            KeywordAutomaton::default().with_source_keywords(vec![
                "Kitchen Pendant Lights".to_owned(),
                "Living Room Thermostat".to_owned(),
            ]),
        ));
        let ha_registry = Some(Arc::new(ArcSwap::from_pointee(HaRegistry::default())));

        let ui_handler = Arc::new(AllInOneUiHandler::new(AllInOneUiConfig {
            bus: Arc::clone(&ui_bus),
            stt: Arc::new(MockSttSource),
            agent: Arc::clone(&agent),
            tts: Arc::new(MockTtsSynth::new()),
            tts_default_voice: Some("Bella".to_owned()),
            tts_default_speed: 1.0,
            ha_registry,
            keywords,
        }));

        let http_state = Arc::new(HttpServerState::new(agent, 4).with_custom_handler(ui_handler));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (stop_tx, stop_rx) = watch::channel(false);
        let server_task = tokio::spawn(run_http_server(listener, http_state, stop_rx));

        // 1. Embedded Svelte SPA assets
        let (status, headers, html_body) = http_request(addr, "GET", "/", None).await;
        assert_eq!(status, 200);
        assert!(headers.contains("text/html"));
        let html = String::from_utf8(html_body).unwrap();
        assert!(html.contains("<title>Quickwah"));
        assert!(html.contains("/assets/app.js"));
        assert!(html.contains("/assets/app.css"));

        let (status, headers, js_body) = http_request(addr, "GET", "/assets/app.js", None).await;
        assert_eq!(status, 200);
        assert!(headers.contains("application/javascript"));
        assert!(js_body.len() > 100);

        let (status, headers, css_body) = http_request(addr, "GET", "/assets/app.css", None).await;
        assert_eq!(status, 200);
        assert!(headers.contains("text/css"));
        assert!(css_body.len() > 100);

        // 2. /api/ui/state & zero secret leakage & idle zero-overhead gate
        assert!(!ui_bus.should_capture());
        let (status, _, state_body) = http_request(addr, "GET", "/api/ui/state", None).await;
        assert_eq!(status, 200);
        let state_text = String::from_utf8(state_body).unwrap();
        assert!(!state_text.contains("secret-ha-token"));
        let state_json: Value = serde_json::from_str(&state_text).unwrap();
        assert_eq!(state_json["trace_capture_enabled"], false);
        assert_eq!(state_json["sse_clients"], 0);
        assert_eq!(state_json["ha_cache"]["keyword_count"], 2);
        assert_eq!(state_json["models"]["stt"]["loaded"], true);
        assert_eq!(state_json["models"]["agent"]["loaded"], true);
        assert_eq!(state_json["models"]["tts"]["loaded"], true);

        // 3. /api/ui/cact
        let (status, _, cact_body) = http_request(addr, "GET", "/api/ui/cact", None).await;
        assert_eq!(status, 200);
        let cact_json: Value =
            serde_json::from_str(&String::from_utf8(cact_body).unwrap()).unwrap();
        assert_eq!(cact_json["whistle"]["magic_tag_hex"], "0x05E12A84");
        assert_eq!(
            cact_json["whistle"]["codebooks"]["cq2"]
                .as_array()
                .unwrap()
                .len(),
            4
        );
        assert_eq!(
            cact_json["whistle"]["codebooks"]["cq3"]
                .as_array()
                .unwrap()
                .len(),
            8
        );
        assert_eq!(
            cact_json["whistle"]["codebooks"]["cq4"]
                .as_array()
                .unwrap()
                .len(),
            16
        );

        // 4. POST /api/ui/capture toggles trace_capture_enabled
        let (status, _, cap_body) =
            http_request(addr, "POST", "/api/ui/capture", Some(r#"{"enabled":true}"#)).await;
        assert_eq!(status, 200);
        let cap_json: Value = serde_json::from_slice(&cap_body).unwrap();
        assert_eq!(cap_json["trace_capture_enabled"], true);
        assert!(ui_bus.should_capture());

        let (status, _, _) = http_request(
            addr,
            "POST",
            "/api/ui/capture",
            Some(r#"{"enabled":false}"#),
        )
        .await;
        assert_eq!(status, 200);
        assert!(!ui_bus.should_capture());

        // 5. Open SSE /api/ui/events stream and assert initial `event: state`
        let mut sse_stream = TcpStream::connect(addr).await.unwrap();
        sse_stream
            .write_all(b"GET /api/ui/events HTTP/1.1\r\nHost: localhost\r\nAccept: text/event-stream\r\n\r\n")
            .await
            .unwrap();
        let mut sse_reader = BufReader::new(sse_stream);
        let mut header_buf = String::new();
        loop {
            let mut line = String::new();
            sse_reader.read_line(&mut line).await.unwrap();
            if line == "\r\n" {
                break;
            }
            header_buf.push_str(&line);
        }
        assert!(header_buf.contains("200 OK"));
        assert!(header_buf.contains("text/event-stream"));

        let mut first_event_line = String::new();
        let mut first_data_line = String::new();
        let mut blank = String::new();
        tokio::time::timeout(Duration::from_secs(2), async {
            sse_reader.read_line(&mut first_event_line).await.unwrap();
            sse_reader.read_line(&mut first_data_line).await.unwrap();
            sse_reader.read_line(&mut blank).await.unwrap();
        })
        .await
        .expect("initial SSE state event");
        assert_eq!(first_event_line.trim(), "event: state");
        assert!(first_data_line.starts_with("data: "));
        assert!(ui_bus.should_capture());

        // 6. Sandbox STT, Agent, TTS, and Full Pipeline
        let pcm_bytes = vec![0u8; 3200]; // 100ms @ 16kHz s16le
        let pcm_b64 = base64_encode(&pcm_bytes);
        let (status, _, stt_body) = http_request(
            addr,
            "POST",
            "/api/ui/sandbox/stt",
            Some(
                &json!({"pcm16_base64": pcm_b64, "sample_rate": 16000, "language": "en"})
                    .to_string(),
            ),
        )
        .await;
        assert_eq!(status, 200);
        let stt_json: Value = serde_json::from_slice(&stt_body).unwrap();
        assert_eq!(stt_json["turn"]["source"], "sandbox_stt");
        assert_eq!(
            stt_json["turn"]["stt"]["mel_spectrogram"]["data"]
                .as_array()
                .unwrap()
                .len(),
            80
        );

        let (status, _, agent_body) = http_request(
            addr,
            "POST",
            "/api/ui/sandbox/agent",
            Some(r#"{"prompt":"Turn off the kitchen pendant lights","depth":12,"use_demo_tools":true}"#),
        )
        .await;
        assert_eq!(status, 200);
        let agent_json: Value = serde_json::from_slice(&agent_body).unwrap();
        assert_eq!(agent_json["turn"]["source"], "sandbox_agent");
        assert_eq!(
            agent_json["turn"]["agent"]["tool_calls"][0]["name"],
            "set_lights"
        );

        let (status, _, tts_body) = http_request(
            addr,
            "POST",
            "/api/ui/sandbox/tts",
            Some(r#"{"text":"Done turning off kitchen lights.","voice":"Bella","speed":1.0}"#),
        )
        .await;
        assert_eq!(status, 200);
        let tts_json: Value = serde_json::from_slice(&tts_body).unwrap();
        assert_eq!(tts_json["turn"]["source"], "sandbox_tts");
        let wav_raw = base64_decode(tts_json["wav_base64"].as_str().unwrap()).unwrap();
        assert_eq!(&wav_raw[..4], b"RIFF");
        assert_eq!(&wav_raw[8..12], b"WAVE");

        let (status, _, pipe_body) = http_request(
            addr,
            "POST",
            "/api/ui/sandbox/pipeline",
            Some(
                &json!({
                    "pcm16_base64": pcm_b64,
                    "sample_rate": 16000,
                    "text": "Turn off the kitchen pendant lights",
                    "depth": 12,
                    "voice": "Bella",
                    "speed": 1.0,
                    "use_demo_tools": true
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(status, 200);
        let pipe_json: Value = serde_json::from_slice(&pipe_body).unwrap();
        assert_eq!(pipe_json["turn"]["source"], "sandbox_pipeline");
        assert!(pipe_json["turn"]["stt"].is_object());
        assert!(pipe_json["turn"]["agent"].is_object());
        assert!(pipe_json["turn"]["tts"].is_object());
        assert!(pipe_json["wav_base64"].is_string());

        // Verify SSE received an `event: turn`
        let mut saw_turn_event = false;
        tokio::time::timeout(Duration::from_secs(2), async {
            for _ in 0..20 {
                let mut line = String::new();
                sse_reader.read_line(&mut line).await.unwrap();
                if line.trim() == "event: turn" {
                    saw_turn_event = true;
                    break;
                }
            }
        })
        .await
        .expect("SSE turn event");
        assert!(saw_turn_event);

        // Verify GET /api/ui/turns returns all 4 turns newest-first
        let (status, _, turns_body) = http_request(addr, "GET", "/api/ui/turns", None).await;
        assert_eq!(status, 200);
        let turns_json: Value = serde_json::from_slice(&turns_body).unwrap();
        let turns = turns_json["turns"].as_array().unwrap();
        assert_eq!(turns.len(), 4);
        assert_eq!(turns[0]["source"], "sandbox_pipeline");

        // Verify DELETE /api/ui/turns empties the ring buffer and emits `event: turns_cleared`
        let (del_status, _, del_body) = http_request(addr, "DELETE", "/api/ui/turns", None).await;
        assert_eq!(del_status, 200);
        let del_json: Value = serde_json::from_slice(&del_body).unwrap();
        assert_eq!(del_json["turns"].as_array().unwrap().len(), 0);

        let mut saw_cleared_event = false;
        tokio::time::timeout(Duration::from_secs(2), async {
            for _ in 0..20 {
                let mut line = String::new();
                sse_reader.read_line(&mut line).await.unwrap();
                if line.trim() == "event: turns_cleared" {
                    saw_cleared_event = true;
                    break;
                }
            }
        })
        .await
        .expect("SSE turns_cleared event");
        assert!(saw_cleared_event);

        let (after_status, _, after_body) = http_request(addr, "GET", "/api/ui/turns", None).await;
        assert_eq!(after_status, 200);
        let after_json: Value = serde_json::from_slice(&after_body).unwrap();
        assert_eq!(after_json["turns"].as_array().unwrap().len(), 0);

        drop(sse_reader);
        let _ = stop_tx.send(true);
        server_task.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn standalone_agent_http_server_returns_404_for_web_ui_routes() {
        let agent = Arc::new(ConversationAgent::new(
            Arc::new(MockAgentBackend),
            AgentConfig::default(),
        ));
        let http_state = Arc::new(HttpServerState::new(agent, 2));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (stop_tx, stop_rx) = watch::channel(false);
        let server_task = tokio::spawn(run_http_server(listener, http_state, stop_rx));

        let (health_status, _, _) = http_request(addr, "GET", "/healthz", None).await;
        assert_eq!(health_status, 200);

        for ui_path in ["/", "/assets/app.js", "/api/ui/state", "/api/ui/cact"] {
            let (status, _, _) = http_request(addr, "GET", ui_path, None).await;
            assert_eq!(
                status, 404,
                "standalone quickwah-agent must return 404 on {ui_path}"
            );
        }

        let _ = stop_tx.send(true);
        server_task.await.unwrap().unwrap();
    }
}
