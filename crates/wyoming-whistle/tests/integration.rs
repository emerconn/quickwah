//! Integration tests for the Wyoming TCP STT server and Home Assistant
//! WebSocket keyword syncer.

use std::sync::{Arc, Mutex};

use arc_swap::ArcSwap;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Map, Value, json};
use tokio::io::{BufReader, BufWriter};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;
use tokio_tungstenite::tungstenite::Message;
use whistle_engine::{KeywordAutomaton, Language, TranscribeOptions, Transcript, WhistleError};
use wyoming_whistle::ha_keywords::{HaSyncConfig, KeywordCompiler, sync_once};
use wyoming_whistle::wyoming::{
    ServerState, Transcriber, WyomingEvent, read_event, run_server, write_event,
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
}

impl MockTranscriber {
    fn new(response_text: impl Into<String>) -> Self {
        Self {
            calls: Mutex::new(Vec::new()),
            response_text: response_text.into(),
        }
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
    let state = Arc::new(ServerState::new(
        Arc::clone(&transcriber),
        Some(Language::En),
        6,
        keywords,
        1,
    ));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server_handle = tokio::spawn(run_server(listener, state, shutdown_rx));

    let stream = TcpStream::connect(addr).await.unwrap();
    let (read_half, write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut writer = BufWriter::new(write_half);

    // 1. Send `describe` -> expect `info` with all 7 Whistle languages.
    write_event(&mut writer, &WyomingEvent::new("describe"))
        .await
        .unwrap();
    let info = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(info.event_type, "info");
    let asr = info.data["asr"].as_array().unwrap();
    assert_eq!(asr[0]["name"], "whistle");
    assert_eq!(asr[0]["installed"], true);
    assert_eq!(asr[0]["supports_transcript_streaming"], false);
    let langs: Vec<&str> = asr[0]["models"][0]["languages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(langs, vec!["en", "de", "fr", "es", "it", "nl", "pl"]);

    // 2. Full transcription with per-request language override ("fr").
    let mut transcribe_data = Map::new();
    transcribe_data.insert("language".to_owned(), Value::String("fr".to_owned()));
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
    let state = Arc::new(ServerState::new(
        Arc::clone(&transcriber),
        None,
        8,
        keywords,
        1,
    ));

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
