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
