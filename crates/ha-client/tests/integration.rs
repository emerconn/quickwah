//! Integration tests for `ha-client` WebSocket registry syncing, secret redaction,
//! and hybrid lexical + embedding shortlisting.

use std::collections::HashMap;
use std::io;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use arc_swap::ArcSwap;
use futures_util::{SinkExt, StreamExt};
use ha_client::{
    DEFAULT_MAX_ENTITIES, HaClientConfig, HaRegistry, MAX_SHORTLIST_CAP, PROBE_EMBED_DIM,
    ShortlistCandidate, ShortlistConfig, TextEmbedder, embed_registry_entities, fetch_keywords,
    fetch_registry, run_registry_sync_loop, shortlist_entities, shortlist_entity_summaries,
    shortlist_tools,
};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::watch;
use tokio_tungstenite::tungstenite::Message;
use tracing_subscriber::fmt::MakeWriter;

const TEST_SECRET_TOKEN: &str = "ha-super-secret-bearer-token-987654321";

#[derive(Clone, Default)]
struct LogBuffer(Arc<Mutex<Vec<u8>>>);

impl LogBuffer {
    fn contents(&self) -> String {
        String::from_utf8_lossy(&self.0.lock().unwrap()).into_owned()
    }
}

struct BufWriter(Arc<Mutex<Vec<u8>>>);

impl io::Write for BufWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl<'a> MakeWriter<'a> for LogBuffer {
    type Writer = BufWriter;

    fn make_writer(&'a self) -> Self::Writer {
        BufWriter(Arc::clone(&self.0))
    }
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
                    "area_id": "kitchen",
                    "aliases": ["Counter Lights", "kitchen ceiling"]
                },
                {
                    "entity_id": "switch.hidden",
                    "name": "Secret Switch",
                    "original_name": "Do Not Include",
                    "area_id": "kitchen",
                    "aliases": ["Hidden Alias"]
                }
            ]
        }),
        "config/area_registry/list" => json!({
            "id": id,
            "type": "result",
            "success": true,
            "result": [
                {
                    "area_id": "kitchen",
                    "name": "Kitchen",
                    "floor_id": "downstairs",
                    "aliases": ["Galley"]
                }
            ]
        }),
        "config/floor_registry/list" => json!({
            "id": id,
            "type": "result",
            "success": true,
            "result": [
                {
                    "floor_id": "downstairs",
                    "name": "Downstairs",
                    "aliases": ["First Floor"]
                }
            ]
        }),
        "get_states" => json!({
            "id": id,
            "type": "result",
            "success": true,
            "result": [
                {
                    "entity_id": "light.kitchen",
                    "state": "on",
                    "attributes": { "friendly_name": "Kitchen Ceiling" }
                },
                {
                    "entity_id": "climate.living_room",
                    "state": "21.5",
                    "attributes": { "friendly_name": "Main Thermostat" }
                },
                {
                    "entity_id": "switch.hidden",
                    "state": "off",
                    "attributes": { "friendly_name": "Hidden Friendly Name" }
                }
            ]
        }),
        other => panic!("unexpected HA command: {other}"),
    }
}

async fn spawn_mock_ha_server(
    expected_token: &'static str,
    reject_auth: bool,
    unsupported_floors: bool,
) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let handle = tokio::spawn(async move {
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
        assert_eq!(auth_json["access_token"], expected_token);

        if reject_auth {
            ws.send(Message::Text(
                json!({"type": "auth_invalid", "message": "Invalid access token"})
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();
            return;
        }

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
            let cmd = req["type"].as_str().unwrap();
            let resp = if unsupported_floors && cmd == "config/floor_registry/list" {
                json!({
                    "id": id,
                    "type": "result",
                    "success": false,
                    "error": { "code": "unknown_command", "message": "Unknown command." }
                })
            } else {
                mock_ha_command_response(id, cmd)
            };
            ws.send(Message::Text(resp.to_string().into()))
                .await
                .unwrap();
        }
    });

    (addr, handle)
}

#[tokio::test]
async fn fetch_registry_populates_entities_areas_floors_and_filters_unexposed() {
    let (addr, mock_ha) = spawn_mock_ha_server(TEST_SECRET_TOKEN, false, false).await;

    let config = HaClientConfig::new(
        &format!("http://{addr}"),
        TEST_SECRET_TOKEN.to_owned(),
        3600,
        vec!["Custom Wake".to_owned(), "kitchen".to_owned()],
    )
    .unwrap();

    let registry = fetch_registry(&config).await.unwrap();
    mock_ha.await.unwrap();

    // Only the two exposed entities should be present.
    assert_eq!(registry.entities.len(), 2);

    let climate = registry
        .entities
        .iter()
        .find(|e| e.entity_id == "climate.living_room")
        .expect("climate.living_room must be present");
    assert_eq!(climate.domain, "climate");
    assert_eq!(climate.friendly_name.as_deref(), Some("Main Thermostat"));
    assert_eq!(climate.state.as_deref(), Some("21.5"));

    let light = registry
        .entities
        .iter()
        .find(|e| e.entity_id == "light.kitchen")
        .expect("light.kitchen must be present");
    assert_eq!(light.domain, "light");
    assert_eq!(light.name.as_deref(), Some("Kitchen Ceiling"));
    assert_eq!(light.original_name.as_deref(), Some("Kitchen Light"));
    assert_eq!(light.area_id.as_deref(), Some("kitchen"));
    assert_eq!(light.state.as_deref(), Some("on"));
    assert_eq!(light.aliases, vec!["Counter Lights", "kitchen ceiling"]);

    assert_eq!(registry.areas.len(), 1);
    assert_eq!(registry.areas[0].area_id, "kitchen");
    assert_eq!(registry.areas[0].floor_id.as_deref(), Some("downstairs"));
    assert_eq!(registry.areas[0].aliases, vec!["Galley"]);

    assert_eq!(registry.floors.len(), 1);
    assert_eq!(registry.floors[0].floor_id, "downstairs");
    assert_eq!(registry.floors[0].aliases, vec!["First Floor"]);

    let keywords = registry.keywords(&config.extra_keywords);
    assert_eq!(
        keywords,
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
}

#[tokio::test]
async fn ha_token_is_never_logged_on_success_or_auth_failure() {
    let log_buf = LogBuffer::default();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::TRACE)
        .with_writer(log_buf.clone())
        .with_ansi(false)
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);

    // 1. Successful fetch
    let (addr_ok, mock_ok) = spawn_mock_ha_server(TEST_SECRET_TOKEN, false, true).await;
    let cfg_ok = HaClientConfig::new(
        &format!("http://{addr_ok}"),
        TEST_SECRET_TOKEN.to_owned(),
        3600,
        vec![],
    )
    .unwrap();
    tracing::info!(?cfg_ok, "starting test sync");
    let keywords = fetch_keywords(&cfg_ok).await.unwrap();
    assert_eq!(keywords.len(), 6);
    mock_ok.await.unwrap();

    // 2. Auth failure
    let (addr_bad, mock_bad) = spawn_mock_ha_server(TEST_SECRET_TOKEN, true, false).await;
    let cfg_bad = HaClientConfig::new(
        &format!("http://{addr_bad}"),
        TEST_SECRET_TOKEN.to_owned(),
        3600,
        vec![],
    )
    .unwrap();
    let err = fetch_registry(&cfg_bad).await.unwrap_err();
    mock_bad.await.unwrap();

    let err_str = format!("{err:#}");
    assert!(err_str.contains("auth_invalid"));
    assert!(
        !err_str.contains(TEST_SECRET_TOKEN),
        "HA_TOKEN leaked into error message: {err_str}"
    );

    let logs = log_buf.contents();
    assert!(
        !logs.contains(TEST_SECRET_TOKEN),
        "HA_TOKEN leaked into tracing logs: {logs}"
    );
}

#[tokio::test]
async fn run_registry_sync_loop_hot_swaps_and_shuts_down_cleanly() {
    let (addr, mock_ha) = spawn_mock_ha_server(TEST_SECRET_TOKEN, false, false).await;
    let config = HaClientConfig::new(
        &format!("http://{addr}"),
        TEST_SECRET_TOKEN.to_owned(),
        3600,
        vec![],
    )
    .unwrap();

    let registry = Arc::new(ArcSwap::from_pointee(HaRegistry::default()));
    let (shutdown_tx, shutdown_rx) = watch::channel(false);

    let reg_clone = Arc::clone(&registry);
    let task = tokio::spawn(async move {
        run_registry_sync_loop(config, reg_clone, shutdown_rx).await;
    });

    // Wait briefly for the first sync tick to complete.
    for _ in 0..50 {
        if !registry.load().entities.is_empty() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }

    assert_eq!(registry.load().entities.len(), 2);

    let _ = shutdown_tx.send(true);
    task.await.unwrap();
    mock_ha.await.unwrap();
}

struct KeywordMockEmbedder;

impl TextEmbedder for KeywordMockEmbedder {
    fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let lower = text.to_lowercase();
        let mut v = vec![0.0_f32; PROBE_EMBED_DIM];
        if lower.contains("thermostat") || lower.contains("climate") || lower.contains("cold") {
            v[100] = 1.0;
        } else if lower.contains("light") || lower.contains("galley") || lower.contains("dark") {
            v[200] = 1.0;
        } else {
            v[300] = 1.0;
        }
        Ok(v)
    }
}

#[tokio::test]
async fn end_to_end_registry_and_hybrid_shortlisting() {
    let (addr, mock_ha) = spawn_mock_ha_server(TEST_SECRET_TOKEN, false, false).await;
    let config = HaClientConfig::new(
        &format!("http://{addr}"),
        TEST_SECRET_TOKEN.to_owned(),
        3600,
        vec![],
    )
    .unwrap();

    let registry = fetch_registry(&config).await.unwrap();
    mock_ha.await.unwrap();

    let embedder = KeywordMockEmbedder;
    let entity_embs: HashMap<String, Vec<f32>> =
        embed_registry_entities(&registry, &embedder).unwrap();
    assert_eq!(entity_embs.len(), 2);

    // Pure semantic query ("it is too cold in here") picks climate.living_room via embedding.
    let q_emb = embedder.embed("it is too cold in here").unwrap();
    let shortlisted = shortlist_entities(
        &registry,
        "it is too cold in here",
        Some(&q_emb),
        Some(&entity_embs),
        &ShortlistConfig::for_entities(),
    );
    assert_eq!(shortlisted[0].entity_id, "climate.living_room");

    // Area alias query ("turn on the galley") picks light.kitchen via area alias.
    let galley = shortlist_entities(
        &registry,
        "turn on the galley",
        None,
        None,
        &ShortlistConfig::for_entities(),
    );
    assert_eq!(galley[0].entity_id, "light.kitchen");

    // Precomputed entity summaries + lexical terms are populated on WS sync and share Arc.
    assert!(Arc::ptr_eq(
        &registry.entity_summaries(),
        &registry.entity_summaries()
    ));
    assert!(Arc::ptr_eq(
        &registry.entity_lexical_terms(),
        &registry.entity_lexical_terms()
    ));
    let galley_summaries = shortlist_entity_summaries(
        &registry,
        "turn on the galley",
        None,
        None,
        &ShortlistConfig::for_entities(),
    );
    assert_eq!(galley_summaries.len(), galley.len());
    assert_eq!(galley_summaries[0].entity_id, "light.kitchen");
    assert_eq!(galley_summaries[0].name, "Kitchen Ceiling");
    assert_eq!(galley_summaries[0].area.as_deref(), Some("Kitchen"));

    // Tool shortlisting caps > 24 candidates cleanly.
    let tool_names: Vec<String> = (0..40).map(|i| format!("hass_tool_{i}")).collect();
    let aliases: Vec<Vec<String>> = tool_names
        .iter()
        .enumerate()
        .map(|(i, _)| {
            if i == 37 {
                vec!["turn on lights".to_owned()]
            } else {
                vec![]
            }
        })
        .collect();
    let candidates: Vec<ShortlistCandidate<'_, String>> = tool_names
        .iter()
        .enumerate()
        .map(|(i, name)| ShortlistCandidate {
            item: name,
            text: name.as_str(),
            aliases: &aliases[i],
            embedding: None,
        })
        .collect();

    let top_tools = shortlist_tools(
        &candidates,
        "please turn on lights",
        None,
        &ShortlistConfig {
            max_items: 30,
            ..ShortlistConfig::for_tools()
        },
    );
    assert_eq!(top_tools.len(), MAX_SHORTLIST_CAP);
    assert_eq!(top_tools[0], 37);
    const { assert!(DEFAULT_MAX_ENTITIES <= MAX_SHORTLIST_CAP) };
}
