//! Integration tests for the Wyoming TCP STT server and Home Assistant
//! WebSocket keyword syncer.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use futures_util::{SinkExt, StreamExt};
use quickwah_stt::ha_keywords::{HaSyncConfig, KeywordCompiler, sync_once};
use quickwah_stt::wyoming::{
    ServerState, ServerStreamConfig, StreamingSession, SttTraceObserver, Transcriber,
    WhistleTranscriber, WyomingEvent, read_event, run_server, write_event,
};
use quickwah_stt::{SttPartialUpdate, SttTurnTrace};
use serde_json::{Map, Value, json};
use tokio::io::{BufReader, BufWriter};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Notify, watch};
use tokio_tungstenite::tungstenite::Message;
use whistle_engine::{
    KeywordAutomaton, Language, StreamConfig, StreamDelta, TranscribeOptions, Transcript,
    WhistleError, WhistleModel,
};

#[derive(Debug, Default)]
struct RecordedCall {
    sample_count: usize,
    language: Option<Language>,
    layers: usize,
    has_keywords: bool,
}

#[derive(Default)]
struct MockTranscriber {
    calls: Mutex<Vec<RecordedCall>>,
    response_text: String,
    stream_steps: Vec<String>,
    stream_samples_seen: Arc<Mutex<Vec<usize>>>,
    sessions_dropped: Arc<AtomicUsize>,
    push_calls: Arc<AtomicUsize>,
    cancel_observed: Arc<AtomicBool>,
    upgrade_observed: Arc<AtomicBool>,
    interim_started: Arc<Notify>,
    interim_delay: Duration,
    interim_pass_ms: u64,
    traced_calls: Arc<AtomicUsize>,
}

impl MockTranscriber {
    fn new(response_text: impl Into<String>) -> Self {
        Self {
            calls: Mutex::new(Vec::new()),
            response_text: response_text.into(),
            stream_steps: Vec::new(),
            stream_samples_seen: Arc::new(Mutex::new(Vec::new())),
            sessions_dropped: Arc::new(AtomicUsize::new(0)),
            push_calls: Arc::new(AtomicUsize::new(0)),
            cancel_observed: Arc::new(AtomicBool::new(false)),
            upgrade_observed: Arc::new(AtomicBool::new(false)),
            interim_started: Arc::new(Notify::new()),
            interim_delay: Duration::ZERO,
            interim_pass_ms: 5,
            traced_calls: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn with_stream_steps(mut self, steps: Vec<&str>) -> Self {
        self.stream_steps = steps.into_iter().map(str::to_owned).collect();
        self
    }

    const fn with_interim_delay(mut self, delay: Duration) -> Self {
        self.interim_delay = delay;
        self
    }

    const fn with_interim_pass_ms(mut self, pass_ms: u64) -> Self {
        self.interim_pass_ms = pass_ms;
        self
    }
}

struct MockStreamSession {
    steps: Vec<String>,
    step_idx: usize,
    confirmed: String,
    final_text: String,
    language: Option<Language>,
    total_samples: usize,
    final_ready: bool,
    samples_log: Arc<Mutex<Vec<usize>>>,
    sessions_dropped: Arc<AtomicUsize>,
    push_calls: Arc<AtomicUsize>,
    cancel_observed: Arc<AtomicBool>,
    upgrade_observed: Arc<AtomicBool>,
    interim_started: Arc<Notify>,
    interim_delay: Duration,
    interim_pass_ms: u64,
    traced_calls: Arc<AtomicUsize>,
}

impl Drop for MockStreamSession {
    fn drop(&mut self) {
        self.sessions_dropped.fetch_add(1, Ordering::SeqCst);
    }
}

impl StreamingSession for MockStreamSession {
    fn push_pcm_f32(
        &mut self,
        samples: &[f32],
        cancel: &AtomicBool,
        upgrade_to_final: &AtomicBool,
    ) -> Result<Vec<StreamDelta>, WhistleError> {
        self.push_calls.fetch_add(1, Ordering::SeqCst);
        self.total_samples += samples.len();
        self.final_ready = false;
        self.interim_started.notify_waiters();

        if !self.interim_delay.is_zero() {
            let started = Instant::now();
            while started.elapsed() < self.interim_delay {
                if cancel.load(Ordering::Relaxed) {
                    self.cancel_observed.store(true, Ordering::SeqCst);
                    return Err(WhistleError::Cancelled);
                }
                if upgrade_to_final.load(Ordering::Relaxed) {
                    self.upgrade_observed.store(true, Ordering::SeqCst);
                    self.final_ready = true;
                    return Ok(Vec::new());
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        if cancel.load(Ordering::Relaxed) {
            self.cancel_observed.store(true, Ordering::SeqCst);
            return Err(WhistleError::Cancelled);
        }
        if upgrade_to_final.load(Ordering::Relaxed) {
            self.upgrade_observed.store(true, Ordering::SeqCst);
            self.final_ready = true;
            return Ok(Vec::new());
        }

        if self.step_idx < self.steps.len() {
            let next_confirmed = self.steps[self.step_idx].clone();
            self.step_idx += 1;
            let committed = if next_confirmed == self.confirmed {
                String::new()
            } else {
                next_confirmed.clone()
            };
            self.confirmed = next_confirmed;
            Ok(vec![StreamDelta {
                committed,
                confirmed_text: self.confirmed.clone(),
                pending: String::new(),
                language: Some(self.language.unwrap_or(Language::En)),
                pass_ms: self.interim_pass_ms,
            }])
        } else {
            Ok(Vec::new())
        }
    }

    fn buffer_pcm_f32(&mut self, samples: &[f32]) {
        self.total_samples += samples.len();
        if !samples.is_empty() {
            self.final_ready = false;
        }
    }

    fn is_final_ready(&self) -> bool {
        self.final_ready
    }

    fn confirmed_text(&self) -> &str {
        &self.confirmed
    }

    fn language(&self) -> Option<Language> {
        self.language
    }

    fn finish(self: Box<Self>) -> Result<Transcript, WhistleError> {
        self.samples_log.lock().unwrap().push(self.total_samples);
        Ok(Transcript {
            text: self.final_text.clone(),
            language: self.language.unwrap_or(Language::En),
            tokens: vec![1, 2, 3],
        })
    }

    fn finish_traced(self: Box<Self>) -> Result<(Transcript, SttTurnTrace), WhistleError> {
        self.traced_calls.fetch_add(1, Ordering::SeqCst);
        let total_samples = self.total_samples;
        let transcript = self.finish()?;
        let mut trace = SttTurnTrace::minimal_from_transcript(&[], &transcript, 8, 12.5);
        trace.audio_duration_ms = whistle_engine::trace::audio_duration_ms(total_samples);
        trace.waveform_peaks = vec![0.25, -0.5, 0.75];
        Ok((transcript, trace))
    }
}

impl Transcriber for MockTranscriber {
    fn transcribe(
        &self,
        pcm_16k_f32: &[f32],
        opts: &TranscribeOptions,
    ) -> Result<Transcript, WhistleError> {
        self.calls.lock().unwrap().push(RecordedCall {
            sample_count: pcm_16k_f32.len(),
            language: opts.language,
            layers: opts.layers,
            has_keywords: opts.keywords.is_some(),
        });

        Ok(Transcript {
            text: self.response_text.clone(),
            language: opts.language.unwrap_or(Language::En),
            tokens: vec![1, 2, 3],
        })
    }

    fn transcribe_traced(
        &self,
        pcm_16k_f32: &[f32],
        opts: &TranscribeOptions,
    ) -> Result<(Transcript, SttTurnTrace), WhistleError> {
        self.traced_calls.fetch_add(1, Ordering::SeqCst);
        let transcript = self.transcribe(pcm_16k_f32, opts)?;
        let mut trace =
            SttTurnTrace::minimal_from_transcript(pcm_16k_f32, &transcript, opts.layers, 9.0);
        trace.waveform_peaks = whistle_engine::trace::compute_waveform_peaks(pcm_16k_f32, 240);
        Ok((transcript, trace))
    }

    fn start_stream(
        &self,
        opts: TranscribeOptions,
        _config: StreamConfig,
    ) -> Result<Box<dyn StreamingSession>, WhistleError> {
        Ok(Box::new(MockStreamSession {
            steps: self.stream_steps.clone(),
            step_idx: 0,
            confirmed: String::new(),
            final_text: self.response_text.clone(),
            language: opts.language,
            total_samples: 0,
            final_ready: false,
            samples_log: Arc::clone(&self.stream_samples_seen),
            sessions_dropped: Arc::clone(&self.sessions_dropped),
            push_calls: Arc::clone(&self.push_calls),
            cancel_observed: Arc::clone(&self.cancel_observed),
            upgrade_observed: Arc::clone(&self.upgrade_observed),
            interim_started: Arc::clone(&self.interim_started),
            interim_delay: self.interim_delay,
            interim_pass_ms: self.interim_pass_ms,
            traced_calls: Arc::clone(&self.traced_calls),
        }))
    }
}

struct RecordingCompiler {
    captured: Mutex<Vec<String>>,
}

impl RecordingCompiler {
    fn new() -> Self {
        Self {
            captured: Mutex::new(Vec::new()),
        }
    }
}

impl KeywordCompiler for RecordingCompiler {
    fn compile_keywords(&self, keywords: &[String]) -> KeywordAutomaton {
        *self.captured.lock().unwrap() = keywords.to_vec();
        KeywordAutomaton::default()
    }
}

fn pcm_i16_silence(num_samples: usize) -> Vec<u8> {
    vec![0u8; num_samples * 2]
}

fn audio_start_map() -> Map<String, Value> {
    let mut start_data = Map::new();
    start_data.insert("rate".to_owned(), json!(16000));
    start_data.insert("width".to_owned(), json!(2));
    start_data.insert("channels".to_owned(), json!(1));
    start_data
}

#[tokio::test]
async fn wyoming_tcp_describe_and_sequential_transcriptions() {
    let transcriber = Arc::new(MockTranscriber::new("turn on the kitchen lights"));
    let keywords = Arc::new(ArcSwap::from_pointee(KeywordAutomaton::default()));
    let state = Arc::new(
        ServerState::new(Arc::clone(&transcriber), Some(Language::En), 6, keywords, 1)
            .with_streaming(ServerStreamConfig {
                enabled: false,
                ..ServerStreamConfig::default()
            }),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server_handle = tokio::spawn(run_server(listener, state, shutdown_rx));

    let stream = TcpStream::connect(addr).await.unwrap();
    let (read_half, write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut writer = BufWriter::new(write_half);

    // 1. Send `describe` -> expect `info` with all 7 Whistle languages and streaming disabled.
    write_event(&mut writer, &WyomingEvent::new("describe"))
        .await
        .unwrap();
    let info = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(info.event_type, "info");
    let asr = info.data["asr"].as_array().unwrap();
    assert_eq!(asr[0]["name"], "quickwah-stt");
    assert_eq!(asr[0]["installed"], true);
    assert_eq!(asr[0]["supports_transcript_streaming"], false);
    let langs: Vec<&str> = asr[0]["models"][0]["languages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(langs, vec!["en", "de", "fr", "es", "it", "nl", "pl"]);

    // 2. Full batch transcription with per-request language override ("fr") and context echoing.
    let ctx = json!({"conversation_id": "conv-7"});
    let mut transcribe_data = Map::new();
    transcribe_data.insert("language".to_owned(), Value::String("fr".to_owned()));
    transcribe_data.insert("context".to_owned(), ctx.clone());
    write_event(
        &mut writer,
        &WyomingEvent::with_data("transcribe", transcribe_data),
    )
    .await
    .unwrap();

    let start_data = audio_start_map();
    write_event(
        &mut writer,
        &WyomingEvent::with_data("audio-start", start_data.clone()),
    )
    .await
    .unwrap();
    for _ in 0..2 {
        write_event(
            &mut writer,
            &WyomingEvent::with_data_and_payload(
                "audio-chunk",
                start_data.clone(),
                pcm_i16_silence(2000),
            ),
        )
        .await
        .unwrap();
    }
    write_event(&mut writer, &WyomingEvent::new("audio-stop"))
        .await
        .unwrap();

    let transcript = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(transcript.event_type, "transcript");
    assert_eq!(transcript.data["text"], "turn on the kitchen lights");
    assert_eq!(transcript.data["language"], "fr");
    assert_eq!(transcript.data["context"], ctx);

    // 3. Same TCP connection: too-short clip (< 100ms) returns empty transcript without model call.
    write_event(
        &mut writer,
        &WyomingEvent::with_data("audio-start", start_data.clone()),
    )
    .await
    .unwrap();
    write_event(
        &mut writer,
        &WyomingEvent::with_data_and_payload("audio-chunk", start_data, pcm_i16_silence(800)),
    )
    .await
    .unwrap();
    write_event(&mut writer, &WyomingEvent::new("audio-stop"))
        .await
        .unwrap();

    let short_resp = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(short_resp.event_type, "transcript");
    assert_eq!(short_resp.data["text"], "");

    {
        let calls = transcriber.calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].sample_count, 4000);
        assert_eq!(calls[0].language, Some(Language::Fr));
        assert_eq!(calls[0].layers, 6);
        assert!(!calls[0].has_keywords);
    }

    drop(reader);
    drop(writer);
    let _ = shutdown_tx.send(true);
    server_handle.await.unwrap().unwrap();
}

fn mock_ha_command_response(id: u64, msg_type: &str) -> Value {
    match msg_type {
        "homeassistant/expose_entity/list" => json!({
            "id": id,
            "type": "result",
            "success": true,
            "result": {
                "exposed_entities": {
                    "light.kitchen": { "conversation": true },
                    "switch.hidden": { "conversation": false },
                    "climate.living_room": { "conversation": true }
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
                    "aliases": ["Counter Lights", "kitchen ceiling"]
                },
                {
                    "entity_id": "switch.hidden",
                    "name": "Secret Switch",
                    "original_name": "Do Not Include",
                    "aliases": ["Hidden Alias"]
                }
            ]
        }),
        "config/area_registry/list" => json!({
            "id": id,
            "type": "result",
            "success": true,
            "result": [{ "area_id": "kitchen", "name": "Kitchen", "aliases": ["Galley"] }]
        }),
        "config/floor_registry/list" => json!({
            "id": id,
            "type": "result",
            "success": true,
            "result": [{ "floor_id": "downstairs", "name": "Downstairs", "aliases": ["First Floor"] }]
        }),
        "get_states" => json!({
            "id": id,
            "type": "result",
            "success": true,
            "result": [
                { "entity_id": "climate.living_room", "attributes": { "friendly_name": "Main Thermostat" } },
                { "entity_id": "switch.hidden", "attributes": { "friendly_name": "Hidden Friendly Name" } }
            ]
        }),
        other => panic!("unexpected HA command: {other}"),
    }
}

#[tokio::test]
async fn ha_websocket_mock_extracts_keywords_and_updates_arcswap() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let mock_ha = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let mut ws = tokio_tungstenite::accept_async(stream).await.unwrap();

        ws.send(Message::Text(
            json!({"type": "auth_required", "ha_version": "2025.4.0"})
                .to_string()
                .into(),
        ))
        .await
        .unwrap();

        let auth_msg = ws.next().await.unwrap().unwrap();
        let auth_json: Value = serde_json::from_str(auth_msg.to_text().unwrap()).unwrap();
        assert_eq!(auth_json["type"], "auth");
        assert_eq!(auth_json["access_token"], "test-secret-token");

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
            let resp = mock_ha_command_response(id, req["type"].as_str().unwrap());
            ws.send(Message::Text(resp.to_string().into()))
                .await
                .unwrap();
        }
    });

    let config = HaSyncConfig::new(
        &format!("http://{addr}"),
        "test-secret-token".to_owned(),
        3600,
        vec!["Custom Wake".to_owned(), "kitchen".to_owned()],
    )
    .unwrap();

    let compiler = RecordingCompiler::new();
    let automaton = ArcSwap::from_pointee(KeywordAutomaton::default());
    let before_ptr = Arc::as_ptr(&automaton.load_full());

    let count = sync_once(&config, &compiler, &automaton).await.unwrap();
    let after_ptr = Arc::as_ptr(&automaton.load_full());
    assert_ne!(before_ptr, after_ptr, "ArcSwap must be hot-swapped");

    let captured = compiler.captured.lock().unwrap().clone();
    assert_eq!(count, captured.len());
    assert_eq!(
        captured,
        vec![
            "Counter Lights",
            "Custom Wake",
            "Downstairs",
            "First Floor",
            "Galley",
            "Kitchen",
            "Kitchen Ceiling",
            "Kitchen Light",
            "Main Thermostat",
        ]
    );

    mock_ha.await.unwrap();
}

#[tokio::test]
async fn wyoming_tcp_handles_multiple_concurrent_connections() {
    let transcriber = Arc::new(MockTranscriber::new("hello world"));
    let keywords = Arc::new(ArcSwap::from_pointee(KeywordAutomaton::default()));
    let state = Arc::new(
        ServerState::new(Arc::clone(&transcriber), None, 8, keywords, 1).with_streaming(
            ServerStreamConfig {
                enabled: false,
                ..ServerStreamConfig::default()
            },
        ),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server_handle = tokio::spawn(run_server(listener, state, shutdown_rx));

    let mut clients = Vec::new();
    for _ in 0..4 {
        clients.push(tokio::spawn(async move {
            let stream = TcpStream::connect(addr).await.unwrap();
            let (read_half, write_half) = stream.into_split();
            let mut reader = BufReader::new(read_half);
            let mut writer = BufWriter::new(write_half);

            let mut start_data = Map::new();
            start_data.insert("rate".to_owned(), json!(16000));
            start_data.insert("width".to_owned(), json!(2));
            start_data.insert("channels".to_owned(), json!(1));

            write_event(
                &mut writer,
                &WyomingEvent::with_data("audio-start", start_data.clone()),
            )
            .await
            .unwrap();
            write_event(
                &mut writer,
                &WyomingEvent::with_data_and_payload(
                    "audio-chunk",
                    start_data,
                    pcm_i16_silence(2000),
                ),
            )
            .await
            .unwrap();
            write_event(&mut writer, &WyomingEvent::new("audio-stop"))
                .await
                .unwrap();

            let resp = read_event(&mut reader).await.unwrap().unwrap();
            assert_eq!(resp.event_type, "transcript");
            assert_eq!(resp.data["text"], "hello world");
        }));
    }

    for client in clients {
        client.await.unwrap();
    }

    assert_eq!(transcriber.calls.lock().unwrap().len(), 4);

    let _ = shutdown_tx.send(true);
    server_handle.await.unwrap().unwrap();
}

#[tokio::test]
async fn ha_websocket_ignores_unsupported_floor_registry() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let mock_ha = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let mut ws = tokio_tungstenite::accept_async(stream).await.unwrap();

        ws.send(Message::Text(
            json!({"type": "auth_required"}).to_string().into(),
        ))
        .await
        .unwrap();
        let _ = ws.next().await;
        ws.send(Message::Text(json!({"type": "auth_ok"}).to_string().into()))
            .await
            .unwrap();

        while let Some(Ok(Message::Text(txt))) = ws.next().await {
            let req: Value = serde_json::from_str(&txt).unwrap();
            let id = req["id"].as_u64().unwrap();
            let resp = match req["type"].as_str().unwrap() {
                "homeassistant/expose_entity/list" => json!({
                    "id": id,
                    "type": "result",
                    "success": true,
                    "result": { "exposed_entities": {} }
                }),
                "config/floor_registry/list" => json!({
                    "id": id,
                    "type": "result",
                    "success": false,
                    "error": { "code": "unknown_command", "message": "Unknown command." }
                }),
                _ => json!({
                    "id": id,
                    "type": "result",
                    "success": true,
                    "result": []
                }),
            };
            ws.send(Message::Text(resp.to_string().into()))
                .await
                .unwrap();
        }
    });

    let config = HaSyncConfig::new(
        &format!("ws://{addr}/api/websocket"),
        "tok".to_owned(),
        3600,
        vec!["Garage Door".to_owned()],
    )
    .unwrap();
    let compiler = RecordingCompiler::new();
    let automaton = ArcSwap::from_pointee(KeywordAutomaton::default());

    let count = sync_once(&config, &compiler, &automaton).await.unwrap();
    assert_eq!(count, 1);
    assert_eq!(*compiler.captured.lock().unwrap(), vec!["Garage Door"]);

    mock_ha.await.unwrap();
}

async fn send_audio_chunk<W: tokio::io::AsyncWrite + Unpin>(
    writer: &mut W,
    start_data: &Map<String, Value>,
    samples: usize,
) {
    write_event(
        writer,
        &WyomingEvent::with_data_and_payload(
            "audio-chunk",
            start_data.clone(),
            pcm_i16_silence(samples),
        ),
    )
    .await
    .unwrap();
}

async fn assert_short_streaming_utterance<
    R: tokio::io::AsyncBufRead + Unpin,
    W: tokio::io::AsyncWrite + Unpin,
>(
    reader: &mut R,
    writer: &mut W,
    start_data: &Map<String, Value>,
) {
    write_event(
        writer,
        &WyomingEvent::with_data("audio-start", start_data.clone()),
    )
    .await
    .unwrap();
    send_audio_chunk(writer, start_data, 800).await;
    write_event(writer, &WyomingEvent::new("audio-stop"))
        .await
        .unwrap();

    assert_eq!(
        read_event(reader).await.unwrap().unwrap().event_type,
        "transcript-start"
    );
    let short_tx = read_event(reader).await.unwrap().unwrap();
    assert_eq!(short_tx.event_type, "transcript");
    assert_eq!(short_tx.data["text"], "");
    assert!(short_tx.data.get("context").is_none());
    let short_stop = read_event(reader).await.unwrap().unwrap();
    assert_eq!(short_stop.event_type, "transcript-stop");
    assert!(short_stop.data.is_empty());
}

#[tokio::test]
async fn wyoming_tcp_streaming_end_to_end_with_mock() {
    let transcriber = Arc::new(
        MockTranscriber::new("turn on the kitchen lights").with_stream_steps(vec![
            "turn on",
            "turn on", // duplicate: must be deduplicated
            "turn on the kitchen",
        ]),
    );
    let keywords = Arc::new(ArcSwap::from_pointee(KeywordAutomaton::default()));
    let state = Arc::new(
        ServerState::new(Arc::clone(&transcriber), None, 8, keywords, 1).with_streaming(
            ServerStreamConfig {
                enabled: true,
                engine: StreamConfig {
                    min_audio_ms: 50,
                    step_interval_ms: 50,
                    ..StreamConfig::default()
                },
            },
        ),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server_handle = tokio::spawn(run_server(listener, state, shutdown_rx));

    let stream = TcpStream::connect(addr).await.unwrap();
    stream.set_nodelay(true).unwrap();
    let (read_half, write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut writer = BufWriter::new(write_half);

    // 1. `describe` -> `info` must advertise `supports_transcript_streaming: true`.
    write_event(&mut writer, &WyomingEvent::new("describe"))
        .await
        .unwrap();
    let info = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(info.event_type, "info");
    assert_eq!(info.data["asr"][0]["supports_transcript_streaming"], true);

    // 2. Streaming utterance with context echoing and deduplicated chunks.
    let ctx = json!({"request_id": "stream-1"});
    let mut transcribe_data = Map::new();
    transcribe_data.insert("language".to_owned(), Value::String("en".to_owned()));
    transcribe_data.insert("context".to_owned(), ctx.clone());
    write_event(
        &mut writer,
        &WyomingEvent::with_data("transcribe", transcribe_data),
    )
    .await
    .unwrap();

    let start_data = audio_start_map();
    write_event(
        &mut writer,
        &WyomingEvent::with_data("audio-start", start_data.clone()),
    )
    .await
    .unwrap();

    // Chunk 1 (4,000 samples after wall-clock min_audio_ms) -> pass 1 -> transcript-start + transcript-chunk("turn on").
    tokio::time::sleep(Duration::from_millis(100)).await;
    send_audio_chunk(&mut writer, &start_data, 4000).await;
    let start_ev = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(start_ev.event_type, "transcript-start");
    assert_eq!(start_ev.data["language"], "en");
    assert_eq!(start_ev.data["context"], ctx);

    let chunk1 = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(chunk1.event_type, "transcript-chunk");
    assert_eq!(chunk1.data["text"], "turn on");
    assert_eq!(chunk1.data["language"], "en");
    assert_eq!(chunk1.data["context"], ctx);

    // Chunk 2 (4,000 samples after step_interval_ms) -> pass 2 returns duplicate "turn on" (must NOT emit duplicate chunk).
    tokio::time::sleep(Duration::from_millis(100)).await;
    let pass2 = transcriber.interim_started.notified();
    tokio::pin!(pass2);
    pass2.as_mut().enable();
    send_audio_chunk(&mut writer, &start_data, 4000).await;
    pass2.await;

    // Wait strictly past step_interval_ms AFTER pass 2 started before sending Chunk 3.
    tokio::time::sleep(Duration::from_millis(100)).await;

    // Chunk 3 (4,000 samples after step_interval_ms) -> pass 3 advances to "turn on the kitchen".
    send_audio_chunk(&mut writer, &start_data, 4000).await;
    let chunk2 = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(chunk2.event_type, "transcript-chunk");
    assert_eq!(chunk2.data["text"], "turn on the kitchen");
    assert_eq!(chunk2.data["context"], ctx);

    // Tail audio + audio-stop -> final `transcript` followed by `transcript-stop`.
    send_audio_chunk(&mut writer, &start_data, 1600).await;
    write_event(&mut writer, &WyomingEvent::new("audio-stop"))
        .await
        .unwrap();

    let final_ev = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(final_ev.event_type, "transcript");
    assert_eq!(final_ev.data["text"], "turn on the kitchen lights");
    assert_eq!(final_ev.data["language"], "en");
    assert_eq!(final_ev.data["context"], ctx);

    let stop_ev = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(stop_ev.event_type, "transcript-stop");
    assert!(stop_ev.data.is_empty());

    // 3. Second utterance on same connection: < 100 ms emits lazy transcript-start -> transcript("") -> transcript-stop.
    assert_short_streaming_utterance(&mut reader, &mut writer, &start_data).await;

    assert_eq!(
        *transcriber.stream_samples_seen.lock().unwrap(),
        vec![13_600]
    );

    drop(reader);
    drop(writer);
    let _ = shutdown_tx.send(true);
    server_handle.await.unwrap().unwrap();
}

#[tokio::test]
async fn wyoming_tcp_streaming_skips_interim_when_semaphore_busy() {
    let transcriber = Arc::new(
        MockTranscriber::new("coalesced final transcript").with_stream_steps(vec!["interim"]),
    );
    let keywords = Arc::new(ArcSwap::from_pointee(KeywordAutomaton::default()));
    let state = Arc::new(
        ServerState::new(Arc::clone(&transcriber), Some(Language::En), 8, keywords, 1)
            .with_streaming(ServerStreamConfig {
                enabled: true,
                engine: StreamConfig {
                    min_audio_ms: 250,
                    step_interval_ms: 250,
                    ..StreamConfig::default()
                },
            }),
    );

    // Hold the only semaphore permit so interim passes must be skipped without blocking ingestion.
    let held_permit = state.semaphore.clone().acquire_owned().await.unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server_handle = tokio::spawn(run_server(listener, Arc::clone(&state), shutdown_rx));

    let stream = TcpStream::connect(addr).await.unwrap();
    let (read_half, write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut writer = BufWriter::new(write_half);

    let start_data = audio_start_map();
    write_event(
        &mut writer,
        &WyomingEvent::with_data("audio-start", start_data.clone()),
    )
    .await
    .unwrap();
    for _ in 0..4 {
        write_event(
            &mut writer,
            &WyomingEvent::with_data_and_payload(
                "audio-chunk",
                start_data.clone(),
                pcm_i16_silence(4000),
            ),
        )
        .await
        .unwrap();
    }
    write_event(&mut writer, &WyomingEvent::new("audio-stop"))
        .await
        .unwrap();

    // Release permit so final finish() can run with all 16,000 coalesced samples.
    tokio::time::sleep(Duration::from_millis(30)).await;
    drop(held_permit);

    let ev1 = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(ev1.event_type, "transcript-start");
    let ev2 = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(ev2.event_type, "transcript");
    assert_eq!(ev2.data["text"], "coalesced final transcript");
    let ev3 = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(ev3.event_type, "transcript-stop");

    assert_eq!(
        *transcriber.stream_samples_seen.lock().unwrap(),
        vec![16_000]
    );

    drop(reader);
    drop(writer);
    let _ = shutdown_tx.send(true);
    server_handle.await.unwrap().unwrap();
}

#[tokio::test]
async fn wyoming_tcp_streaming_real_model_if_present() {
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let model_path = repo_root.join("models/whistle.cact");
    let wav_path = repo_root.join("tests/fixtures/jfk.wav");
    if !model_path.exists() || !wav_path.exists() {
        return;
    }

    let wav_bytes = std::fs::read(&wav_path).unwrap();
    // Standard 44-byte RIFF PCM header -> 16 kHz mono s16le payload.
    assert!(wav_bytes.len() > 44 && &wav_bytes[0..4] == b"RIFF");
    let pcm_bytes = wav_bytes[44..].to_vec();

    let model = Arc::new(WhistleModel::from_file(&model_path).unwrap());
    let transcriber = Arc::new(WhistleTranscriber::new(Arc::clone(&model), 1));
    let keywords = Arc::new(ArcSwap::from_pointee(KeywordAutomaton::default()));
    let state = Arc::new(
        ServerState::new(transcriber, Some(Language::En), 8, keywords, 1).with_streaming(
            ServerStreamConfig {
                enabled: true,
                engine: StreamConfig {
                    min_audio_ms: 1000,
                    step_interval_ms: 1000,
                    ..StreamConfig::default()
                },
            },
        ),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server_handle = tokio::spawn(run_server(listener, state, shutdown_rx));

    let stream = TcpStream::connect(addr).await.unwrap();
    let (read_half, write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut writer = BufWriter::new(write_half);

    let start_data = audio_start_map();
    write_event(
        &mut writer,
        &WyomingEvent::with_data("audio-start", start_data.clone()),
    )
    .await
    .unwrap();

    // Stream 1-second chunks (32,000 bytes each) with brief spacing so interim passes can fire.
    let writer_task = tokio::spawn(async move {
        for chunk in pcm_bytes.chunks(32_000) {
            write_event(
                &mut writer,
                &WyomingEvent::with_data_and_payload(
                    "audio-chunk",
                    start_data.clone(),
                    chunk.to_vec(),
                ),
            )
            .await
            .unwrap();
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        write_event(&mut writer, &WyomingEvent::new("audio-stop"))
            .await
            .unwrap();
        writer
    });

    let mut events = Vec::new();
    loop {
        let ev = read_event(&mut reader).await.unwrap().unwrap();
        let is_stop = ev.event_type == "transcript-stop";
        events.push(ev);
        if is_stop {
            break;
        }
    }

    let writer = writer_task.await.unwrap();

    assert_eq!(events.first().unwrap().event_type, "transcript-start");
    assert_eq!(events.last().unwrap().event_type, "transcript-stop");
    let final_ev = &events[events.len() - 2];
    assert_eq!(final_ev.event_type, "transcript");
    assert_eq!(final_ev.data["language"], "en");

    // Verify all interim `transcript-chunk` events are strictly advancing and non-empty.
    let mut prev_chunk = String::new();
    for ev in &events[1..events.len() - 2] {
        assert_eq!(ev.event_type, "transcript-chunk");
        let text = ev.data["text"].as_str().unwrap();
        assert_ne!(text, "");
        assert_ne!(text, prev_chunk);
        prev_chunk = text.to_owned();
    }

    // Compare normalized words (2-pass streaming may commit words before trailing clause punctuation).
    let norm_words = |s: &str| -> Vec<String> {
        s.split_whitespace()
            .map(|w| {
                w.trim_end_matches(['.', ',', '!', '?', ';', ':'])
                    .to_lowercase()
            })
            .collect()
    };
    assert_eq!(
        norm_words(final_ev.data["text"].as_str().unwrap()),
        norm_words(
            "And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country."
        )
    );

    drop(reader);
    drop(writer);
    let _ = shutdown_tx.send(true);
    server_handle.await.unwrap().unwrap();
}

#[tokio::test]
async fn wyoming_tcp_streaming_early_disconnect_recycles_resources() {
    let transcriber = Arc::new(
        MockTranscriber::new("recovered after disconnect")
            .with_stream_steps(vec!["recovered"])
            .with_interim_delay(Duration::from_millis(200)),
    );
    let keywords = Arc::new(ArcSwap::from_pointee(KeywordAutomaton::default()));
    let state = Arc::new(
        ServerState::new(Arc::clone(&transcriber), Some(Language::En), 8, keywords, 1)
            .with_streaming(ServerStreamConfig {
                enabled: true,
                engine: StreamConfig {
                    min_audio_ms: 30,
                    step_interval_ms: 30,
                    ..StreamConfig::default()
                },
            }),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server_handle = tokio::spawn(run_server(listener, Arc::clone(&state), shutdown_rx));

    // Client 1: start streaming, trigger an in-flight interim pass, then drop TCP mid-stream.
    {
        let stream = TcpStream::connect(addr).await.unwrap();
        stream.set_nodelay(true).unwrap();
        let mut writer = BufWriter::new(stream);
        let start_data = audio_start_map();
        write_event(
            &mut writer,
            &WyomingEvent::with_data("audio-start", start_data.clone()),
        )
        .await
        .unwrap();
        tokio::time::sleep(Duration::from_millis(80)).await;
        let started = transcriber.interim_started.notified();
        tokio::pin!(started);
        started.as_mut().enable();
        send_audio_chunk(&mut writer, &start_data, 4000).await;
        started.await;
    }

    // Wait for the cancelled in-flight blocking task to drop the session & release the semaphore.
    let mut recycled = false;
    for _ in 0..40 {
        if transcriber.sessions_dropped.load(Ordering::SeqCst) == 1
            && state.semaphore.available_permits() == 1
        {
            recycled = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    assert!(
        recycled,
        "early disconnect must drop StreamingSession (dropped={}) and release semaphore (permits={})",
        transcriber.sessions_dropped.load(Ordering::SeqCst),
        state.semaphore.available_permits()
    );
    assert!(
        transcriber.cancel_observed.load(Ordering::SeqCst),
        "early disconnect must flip interim_cancel on Drop"
    );

    // Client 2: follow-up streaming request must succeed cleanly.
    let stream = TcpStream::connect(addr).await.unwrap();
    stream.set_nodelay(true).unwrap();
    let (read_half, write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut writer = BufWriter::new(write_half);

    let start_data = audio_start_map();
    write_event(
        &mut writer,
        &WyomingEvent::with_data("audio-start", start_data.clone()),
    )
    .await
    .unwrap();
    tokio::time::sleep(Duration::from_millis(80)).await;
    send_audio_chunk(&mut writer, &start_data, 4000).await;
    let ev1 = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(ev1.event_type, "transcript-start");
    let ev2 = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(ev2.event_type, "transcript-chunk");
    assert_eq!(ev2.data["text"], "recovered");

    write_event(&mut writer, &WyomingEvent::new("audio-stop"))
        .await
        .unwrap();
    let ev3 = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(ev3.event_type, "transcript");
    assert_eq!(ev3.data["text"], "recovered after disconnect");
    let ev4 = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(ev4.event_type, "transcript-stop");

    drop(reader);
    drop(writer);
    let _ = shutdown_tx.send(true);
    server_handle.await.unwrap().unwrap();

    assert_eq!(transcriber.sessions_dropped.load(Ordering::SeqCst), 2);
    assert_eq!(state.semaphore.available_permits(), 1);
}

#[tokio::test]
async fn wyoming_tcp_streaming_fast_burst_skips_interim_passes() {
    let transcriber = Arc::new(
        MockTranscriber::new("fast burst final transcript")
            .with_stream_steps(vec!["should never be emitted"]),
    );
    let keywords = Arc::new(ArcSwap::from_pointee(KeywordAutomaton::default()));
    let state = Arc::new(
        ServerState::new(Arc::clone(&transcriber), Some(Language::En), 8, keywords, 1)
            .with_streaming(ServerStreamConfig {
                enabled: true,
                engine: StreamConfig {
                    min_audio_ms: 1000,
                    step_interval_ms: 1000,
                    ..StreamConfig::default()
                },
            }),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server_handle = tokio::spawn(run_server(listener, Arc::clone(&state), shutdown_rx));

    let stream = TcpStream::connect(addr).await.unwrap();
    let (read_half, write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut writer = BufWriter::new(write_half);

    let start_data = audio_start_map();
    write_event(
        &mut writer,
        &WyomingEvent::with_data("audio-start", start_data.clone()),
    )
    .await
    .unwrap();

    // Burst 3.75 seconds of 16 kHz audio (15 * 4,000 = 60,000 samples) with zero delay.
    for _ in 0..15 {
        send_audio_chunk(&mut writer, &start_data, 4000).await;
    }
    write_event(&mut writer, &WyomingEvent::new("audio-stop"))
        .await
        .unwrap();

    let ev1 = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(ev1.event_type, "transcript-start");
    let ev2 = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(ev2.event_type, "transcript");
    assert_eq!(ev2.data["text"], "fast burst final transcript");
    let ev3 = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(ev3.event_type, "transcript-stop");

    assert_eq!(
        transcriber.push_calls.load(Ordering::SeqCst),
        0,
        "fast burst must trigger zero interim passes"
    );
    assert_eq!(
        *transcriber.stream_samples_seen.lock().unwrap(),
        vec![60_000]
    );

    drop(reader);
    drop(writer);
    let _ = shutdown_tx.send(true);
    server_handle.await.unwrap().unwrap();
}

#[tokio::test]
async fn wyoming_tcp_streaming_audio_stop_cancels_inflight_interim() {
    let transcriber = Arc::new(
        MockTranscriber::new("cancelled interim final transcript")
            .with_stream_steps(vec!["should be cancelled"])
            .with_interim_delay(Duration::from_secs(2)),
    );
    let keywords = Arc::new(ArcSwap::from_pointee(KeywordAutomaton::default()));
    let state = Arc::new(
        ServerState::new(Arc::clone(&transcriber), Some(Language::En), 8, keywords, 1)
            .with_streaming(ServerStreamConfig {
                enabled: true,
                engine: StreamConfig {
                    min_audio_ms: 30,
                    step_interval_ms: 30,
                    ..StreamConfig::default()
                },
            }),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server_handle = tokio::spawn(run_server(listener, Arc::clone(&state), shutdown_rx));

    let stream = TcpStream::connect(addr).await.unwrap();
    stream.set_nodelay(true).unwrap();
    let (read_half, write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut writer = BufWriter::new(write_half);

    let start_data = audio_start_map();
    write_event(
        &mut writer,
        &WyomingEvent::with_data("audio-start", start_data.clone()),
    )
    .await
    .unwrap();

    // Wait past min_audio_ms, then trigger an in-flight interim pass.
    tokio::time::sleep(Duration::from_millis(80)).await;
    let started = transcriber.interim_started.notified();
    tokio::pin!(started);
    started.as_mut().enable();
    send_audio_chunk(&mut writer, &start_data, 4000).await;
    started.await;

    // Coalesce additional tail audio while interim pass is in flight, then send audio-stop.
    send_audio_chunk(&mut writer, &start_data, 1600).await;
    let stop_sent = Instant::now();
    write_event(&mut writer, &WyomingEvent::new("audio-stop"))
        .await
        .unwrap();

    let ev1 = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(ev1.event_type, "transcript-start");
    let ev2 = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(ev2.event_type, "transcript");
    assert_eq!(ev2.data["text"], "cancelled interim final transcript");
    let ev3 = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(ev3.event_type, "transcript-stop");

    assert!(
        stop_sent.elapsed() < Duration::from_millis(500),
        "audio-stop must cancel in-flight interim immediately instead of waiting for 2s delay (took {:?})",
        stop_sent.elapsed()
    );
    assert!(
        transcriber.cancel_observed.load(Ordering::SeqCst),
        "in-flight interim pass must observe cancel=true on audio-stop"
    );
    assert_eq!(transcriber.push_calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        *transcriber.stream_samples_seen.lock().unwrap(),
        vec![5_600],
        "session must preserve cancelled chunk (4000) + tail (1600) with zero duplication"
    );

    drop(reader);
    drop(writer);
    let _ = shutdown_tx.send(true);
    server_handle.await.unwrap().unwrap();

    assert_eq!(transcriber.sessions_dropped.load(Ordering::SeqCst), 1);
    assert_eq!(state.semaphore.available_permits(), 1);
}

#[tokio::test]
async fn wyoming_tcp_streaming_audio_stop_upgrades_inflight_interim_when_no_tail() {
    let transcriber = Arc::new(
        MockTranscriber::new("upgraded final transcript")
            .with_stream_steps(vec!["should upgrade instead of emit"])
            .with_interim_delay(Duration::from_secs(2)),
    );
    let keywords = Arc::new(ArcSwap::from_pointee(KeywordAutomaton::default()));
    let state = Arc::new(
        ServerState::new(Arc::clone(&transcriber), Some(Language::En), 8, keywords, 1)
            .with_streaming(ServerStreamConfig {
                enabled: true,
                engine: StreamConfig {
                    min_audio_ms: 30,
                    step_interval_ms: 30,
                    ..StreamConfig::default()
                },
            }),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server_handle = tokio::spawn(run_server(listener, Arc::clone(&state), shutdown_rx));

    let stream = TcpStream::connect(addr).await.unwrap();
    stream.set_nodelay(true).unwrap();
    let (read_half, write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut writer = BufWriter::new(write_half);

    let start_data = audio_start_map();
    write_event(
        &mut writer,
        &WyomingEvent::with_data("audio-start", start_data.clone()),
    )
    .await
    .unwrap();

    // Wait past min_audio_ms, then trigger an in-flight interim pass.
    tokio::time::sleep(Duration::from_millis(80)).await;
    let started = transcriber.interim_started.notified();
    tokio::pin!(started);
    started.as_mut().enable();
    send_audio_chunk(&mut writer, &start_data, 4000).await;
    started.await;

    // Send audio-stop with NO additional tail audio -> must signal upgrade_to_final, not cancel.
    let stop_sent = Instant::now();
    write_event(&mut writer, &WyomingEvent::new("audio-stop"))
        .await
        .unwrap();

    let ev1 = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(ev1.event_type, "transcript-start");
    let ev2 = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(ev2.event_type, "transcript");
    assert_eq!(ev2.data["text"], "upgraded final transcript");
    let ev3 = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(ev3.event_type, "transcript-stop");

    assert!(
        stop_sent.elapsed() < Duration::from_millis(500),
        "audio-stop must upgrade in-flight interim promptly (took {:?})",
        stop_sent.elapsed()
    );
    assert!(
        transcriber.upgrade_observed.load(Ordering::SeqCst),
        "in-flight interim with empty tail must observe upgrade_to_final=true"
    );
    assert!(
        !transcriber.cancel_observed.load(Ordering::SeqCst),
        "in-flight interim with empty tail must NOT be cancelled"
    );
    assert_eq!(transcriber.push_calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        *transcriber.stream_samples_seen.lock().unwrap(),
        vec![4_000]
    );

    drop(reader);
    drop(writer);
    let _ = shutdown_tx.send(true);
    server_handle.await.unwrap().unwrap();

    assert_eq!(transcriber.sessions_dropped.load(Ordering::SeqCst), 1);
    assert_eq!(state.semaphore.available_permits(), 1);
}

#[tokio::test]
async fn wyoming_tcp_streaming_adaptive_cadence_stretches_and_resets() {
    let transcriber = Arc::new(
        MockTranscriber::new("adaptive final")
            .with_stream_steps(vec!["pass one", "pass two", "utterance two pass one"])
            .with_interim_pass_ms(40), // 40 * 4 = 160 ms (> base 50 ms, <= cap 200 ms)
    );
    let keywords = Arc::new(ArcSwap::from_pointee(KeywordAutomaton::default()));
    let state = Arc::new(
        ServerState::new(Arc::clone(&transcriber), Some(Language::En), 8, keywords, 1)
            .with_streaming(ServerStreamConfig {
                enabled: true,
                engine: StreamConfig {
                    min_audio_ms: 50,
                    step_interval_ms: 50,
                    ..StreamConfig::default()
                },
            }),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server_handle = tokio::spawn(run_server(listener, Arc::clone(&state), shutdown_rx));

    let stream = TcpStream::connect(addr).await.unwrap();
    stream.set_nodelay(true).unwrap();
    let (read_half, write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut writer = BufWriter::new(write_half);

    let start_data = audio_start_map();
    write_event(
        &mut writer,
        &WyomingEvent::with_data("audio-start", start_data.clone()),
    )
    .await
    .unwrap();

    // Pass 1 fires at normal min_audio_ms (50 ms, 800 samples).
    tokio::time::sleep(Duration::from_millis(65)).await;
    send_audio_chunk(&mut writer, &start_data, 1000).await;
    assert_eq!(
        read_event(&mut reader).await.unwrap().unwrap().event_type,
        "transcript-start"
    );
    let chunk1 = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(chunk1.event_type, "transcript-chunk");
    assert_eq!(chunk1.data["text"], "pass one");
    assert_eq!(transcriber.push_calls.load(Ordering::SeqCst), 1);

    // Pass 1 reported pass_ms=40 -> effective step stretched to 160 ms (2,560 samples).
    // After 70 ms and 1,000 samples (which would have fired under base 50 ms / 800 samples),
    // pass 2 must NOT fire yet.
    tokio::time::sleep(Duration::from_millis(70)).await;
    send_audio_chunk(&mut writer, &start_data, 1000).await;
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert_eq!(
        transcriber.push_calls.load(Ordering::SeqCst),
        1,
        "adaptive cadence must suppress interim before stretched 160 ms interval"
    );

    // After exceeding 160 ms total and accumulating >= 2,560 samples, pass 2 fires.
    tokio::time::sleep(Duration::from_millis(90)).await;
    send_audio_chunk(&mut writer, &start_data, 2000).await;
    let chunk2 = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(chunk2.event_type, "transcript-chunk");
    assert_eq!(chunk2.data["text"], "pass two");
    assert_eq!(transcriber.push_calls.load(Ordering::SeqCst), 2);

    write_event(&mut writer, &WyomingEvent::new("audio-stop"))
        .await
        .unwrap();
    assert_eq!(
        read_event(&mut reader).await.unwrap().unwrap().event_type,
        "transcript"
    );
    assert_eq!(
        read_event(&mut reader).await.unwrap().unwrap().event_type,
        "transcript-stop"
    );

    // Utterance 2 on the same connection must reset adaptive cadence back to base min_audio_ms.
    write_event(
        &mut writer,
        &WyomingEvent::with_data("audio-start", start_data.clone()),
    )
    .await
    .unwrap();
    tokio::time::sleep(Duration::from_millis(65)).await;
    send_audio_chunk(&mut writer, &start_data, 1000).await;
    assert_eq!(
        read_event(&mut reader).await.unwrap().unwrap().event_type,
        "transcript-start"
    );
    let u2_chunk = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(u2_chunk.event_type, "transcript-chunk");
    assert_eq!(u2_chunk.data["text"], "pass one");
    assert_eq!(transcriber.push_calls.load(Ordering::SeqCst), 3);

    write_event(&mut writer, &WyomingEvent::new("audio-stop"))
        .await
        .unwrap();
    assert_eq!(
        read_event(&mut reader).await.unwrap().unwrap().event_type,
        "transcript"
    );
    assert_eq!(
        read_event(&mut reader).await.unwrap().unwrap().event_type,
        "transcript-stop"
    );

    drop(reader);
    drop(writer);
    let _ = shutdown_tx.send(true);
    server_handle.await.unwrap().unwrap();
}

#[tokio::test]
async fn wyoming_tcp_streaming_reuse_encoder_on_silence_real_model_if_present() {
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let model_path = repo_root.join("models/whistle.cact");
    let wav_path = repo_root.join("tests/fixtures/jfk_short.wav");
    if !model_path.exists() || !wav_path.exists() {
        return;
    }

    let wav_bytes = std::fs::read(&wav_path).unwrap();
    assert!(wav_bytes.len() > 44 && &wav_bytes[0..4] == b"RIFF");
    let speech_pcm = wav_bytes[44..].to_vec();
    let silence_0_5s_pcm = vec![0u8; 8_000 * 2]; // 0.5 s at 16 kHz s16le

    let model = Arc::new(WhistleModel::from_file(&model_path).unwrap());
    let mut ws = model.new_workspace();
    let speech_f32: Vec<f32> = speech_pcm
        .chunks_exact(2)
        .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32_768.0)
        .collect();
    let expected = model
        .transcribe(
            &speech_f32,
            &TranscribeOptions {
                language: Some(Language::En),
                layers: 8,
                keywords: None,
            },
            &mut ws,
        )
        .unwrap();

    let transcriber = Arc::new(WhistleTranscriber::new(Arc::clone(&model), 1));
    let keywords = Arc::new(ArcSwap::from_pointee(KeywordAutomaton::default()));
    let state = Arc::new(
        ServerState::new(transcriber, Some(Language::En), 8, keywords, 1).with_streaming(
            ServerStreamConfig {
                enabled: true,
                engine: StreamConfig {
                    min_audio_ms: 250,
                    step_interval_ms: 250,
                    reuse_encoder_on_silence: true,
                    ..StreamConfig::default()
                },
            },
        ),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server_handle = tokio::spawn(run_server(listener, state, shutdown_rx));

    let stream = TcpStream::connect(addr).await.unwrap();
    let (read_half, write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut writer = BufWriter::new(write_half);

    let start_data = audio_start_map();
    write_event(
        &mut writer,
        &WyomingEvent::with_data("audio-start", start_data.clone()),
    )
    .await
    .unwrap();

    // Stream speech in two halves so 2-pass local agreement emits a `transcript-chunk` once
    // pass 2 (covering all of `speech_pcm`) has completed and cached encoder state.
    let split_bytes = (speech_pcm.len() / 2) & !1;
    for (delay_ms, payload) in [
        (260, speech_pcm[..split_bytes].to_vec()),
        (1_100, speech_pcm[split_bytes..].to_vec()),
    ] {
        tokio::time::sleep(Duration::from_millis(delay_ms)).await;
        write_event(
            &mut writer,
            &WyomingEvent::with_data_and_payload("audio-chunk", start_data.clone(), payload),
        )
        .await
        .unwrap();
    }

    while read_event(&mut reader).await.unwrap().unwrap().event_type != "transcript-chunk" {}

    // Append 0.5 s of trailing silence and send audio-stop -> must reuse cached encoder state.
    write_event(
        &mut writer,
        &WyomingEvent::with_data_and_payload("audio-chunk", start_data, silence_0_5s_pcm),
    )
    .await
    .unwrap();
    write_event(&mut writer, &WyomingEvent::new("audio-stop"))
        .await
        .unwrap();

    let mut final_text = None;
    loop {
        let ev = read_event(&mut reader).await.unwrap().unwrap();
        if ev.event_type == "transcript" {
            final_text = ev
                .data
                .get("text")
                .and_then(Value::as_str)
                .map(str::to_owned);
        }
        if ev.event_type == "transcript-stop" {
            break;
        }
    }

    assert_eq!(final_text.as_deref(), Some(expected.text.as_str()));

    drop(reader);
    drop(writer);
    let _ = shutdown_tx.send(true);
    server_handle.await.unwrap().unwrap();
}

struct RecordingTraceObserver {
    detailed: Arc<AtomicBool>,
    partials: Mutex<Vec<SttPartialUpdate>>,
    turns: Mutex<Vec<SttTurnTrace>>,
}

impl RecordingTraceObserver {
    fn new(detailed: bool) -> Self {
        Self {
            detailed: Arc::new(AtomicBool::new(detailed)),
            partials: Mutex::new(Vec::new()),
            turns: Mutex::new(Vec::new()),
        }
    }
}

impl SttTraceObserver for RecordingTraceObserver {
    fn should_capture_detailed(&self) -> bool {
        self.detailed.load(Ordering::Relaxed)
    }

    fn on_partial(&self, partial: SttPartialUpdate) {
        self.partials.lock().unwrap().push(partial);
    }

    fn on_turn_complete(&self, trace: SttTurnTrace) {
        self.turns.lock().unwrap().push(trace);
    }
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn wyoming_streaming_observer_emits_partials_and_gates_detailed_trace() {
    let transcriber = Arc::new(
        MockTranscriber::new("set thermostat to seventy two")
            .with_stream_steps(vec!["set thermostat"]),
    );
    let observer = Arc::new(RecordingTraceObserver::new(true));
    let keywords = Arc::new(ArcSwap::from_pointee(KeywordAutomaton::default()));
    let state = Arc::new(
        ServerState::new(Arc::clone(&transcriber), Some(Language::En), 8, keywords, 1)
            .with_streaming(ServerStreamConfig {
                enabled: true,
                engine: StreamConfig {
                    min_audio_ms: 50,
                    step_interval_ms: 250,
                    ..StreamConfig::default()
                },
            })
            .with_trace_observer(Arc::clone(&observer) as Arc<dyn SttTraceObserver>),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server_handle = tokio::spawn(run_server(listener, state, shutdown_rx));

    let stream = TcpStream::connect(addr).await.unwrap();
    let (read_half, write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut writer = BufWriter::new(write_half);

    // Turn 1: detailed capture enabled -> calls `finish_traced`, emits partial + full trace.
    let start_data = audio_start_map();
    write_event(
        &mut writer,
        &WyomingEvent::with_data("audio-start", start_data.clone()),
    )
    .await
    .unwrap();
    tokio::time::sleep(Duration::from_millis(65)).await;
    send_audio_chunk(&mut writer, &start_data, 1_600).await;

    assert_eq!(
        read_event(&mut reader).await.unwrap().unwrap().event_type,
        "transcript-start"
    );
    let chunk = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(chunk.event_type, "transcript-chunk");
    assert_eq!(chunk.data["text"], "set thermostat");

    write_event(&mut writer, &WyomingEvent::new("audio-stop"))
        .await
        .unwrap();
    let final_ev = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(final_ev.event_type, "transcript");
    assert_eq!(final_ev.data["text"], "set thermostat to 72");
    assert_eq!(
        read_event(&mut reader).await.unwrap().unwrap().event_type,
        "transcript-stop"
    );

    tokio::time::sleep(Duration::from_millis(15)).await;
    assert_eq!(transcriber.traced_calls.load(Ordering::SeqCst), 1);
    {
        let partials = observer.partials.lock().unwrap();
        assert_eq!(partials.len(), 1);
        assert_eq!(partials[0].text, "set thermostat");
        let turns = observer.turns.lock().unwrap();
        assert_eq!(turns.len(), 1);
        assert_eq!(turns[0].transcript, "set thermostat to 72");
        assert_eq!(turns[0].language, "en");
        assert_eq!(turns[0].waveform_peaks, vec![0.25, -0.5, 0.75]);
        assert_eq!(turns[0].partials.len(), 1);
    }

    // Turn 2: disable detailed capture -> skips `finish_traced`, emits lightweight summary only.
    observer.detailed.store(false, Ordering::Relaxed);
    write_event(
        &mut writer,
        &WyomingEvent::with_data("audio-start", start_data.clone()),
    )
    .await
    .unwrap();
    send_audio_chunk(&mut writer, &start_data, 2_000).await;
    write_event(&mut writer, &WyomingEvent::new("audio-stop"))
        .await
        .unwrap();
    assert_eq!(
        read_event(&mut reader).await.unwrap().unwrap().event_type,
        "transcript-start"
    );
    assert_eq!(
        read_event(&mut reader).await.unwrap().unwrap().event_type,
        "transcript"
    );
    assert_eq!(
        read_event(&mut reader).await.unwrap().unwrap().event_type,
        "transcript-stop"
    );

    tokio::time::sleep(Duration::from_millis(15)).await;
    assert_eq!(transcriber.traced_calls.load(Ordering::SeqCst), 1);
    {
        let turns = observer.turns.lock().unwrap();
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[1].transcript, "set thermostat to 72");
        assert_eq!(turns[1].waveform_peaks, Vec::<f32>::new());
        assert!(turns[1].audio_duration_ms > 0.0);
    }

    drop(reader);
    drop(writer);
    let _ = shutdown_tx.send(true);
    server_handle.await.unwrap().unwrap();
}

#[tokio::test]
async fn wyoming_batch_observer_gates_detailed_trace() {
    let transcriber = Arc::new(MockTranscriber::new("turn on kitchen light"));
    let observer = Arc::new(RecordingTraceObserver::new(true));
    let keywords = Arc::new(ArcSwap::from_pointee(KeywordAutomaton::default()));
    let state = Arc::new(
        ServerState::new(Arc::clone(&transcriber), Some(Language::En), 6, keywords, 1)
            .with_streaming(ServerStreamConfig {
                enabled: false,
                engine: StreamConfig::default(),
            })
            .with_trace_observer(Arc::clone(&observer) as Arc<dyn SttTraceObserver>),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server_handle = tokio::spawn(run_server(listener, state, shutdown_rx));

    let stream = TcpStream::connect(addr).await.unwrap();
    let (read_half, write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut writer = BufWriter::new(write_half);

    let start_data = audio_start_map();

    // Detailed = true -> invokes `transcribe_traced`.
    write_event(
        &mut writer,
        &WyomingEvent::with_data("audio-start", start_data.clone()),
    )
    .await
    .unwrap();
    send_audio_chunk(&mut writer, &start_data, 3_200).await;
    write_event(&mut writer, &WyomingEvent::new("audio-stop"))
        .await
        .unwrap();
    let ev = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(ev.event_type, "transcript");
    assert_eq!(ev.data["text"], "turn on kitchen light");

    tokio::time::sleep(Duration::from_millis(15)).await;
    assert_eq!(transcriber.traced_calls.load(Ordering::SeqCst), 1);
    {
        let turns = observer.turns.lock().unwrap();
        assert_eq!(turns.len(), 1);
        assert_eq!(turns[0].transcript, "turn on kitchen light");
        assert_eq!(turns[0].active_layers.len(), 6);
        assert_ne!(turns[0].waveform_peaks.len(), 0);
    }

    // Detailed = false -> skips `transcribe_traced`.
    observer.detailed.store(false, Ordering::Relaxed);
    write_event(
        &mut writer,
        &WyomingEvent::with_data("audio-start", start_data.clone()),
    )
    .await
    .unwrap();
    send_audio_chunk(&mut writer, &start_data, 3_200).await;
    write_event(&mut writer, &WyomingEvent::new("audio-stop"))
        .await
        .unwrap();
    let ev2 = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(ev2.event_type, "transcript");
    assert_eq!(ev2.data["text"], "turn on kitchen light");

    tokio::time::sleep(Duration::from_millis(15)).await;
    assert_eq!(transcriber.traced_calls.load(Ordering::SeqCst), 1);
    {
        let turns = observer.turns.lock().unwrap();
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[1].waveform_peaks, Vec::<f32>::new());
    }

    drop(reader);
    drop(writer);
    let _ = shutdown_tx.send(true);
    server_handle.await.unwrap().unwrap();
}
