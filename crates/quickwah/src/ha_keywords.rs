//! Home Assistant WebSocket keyword syncing for Aho-Corasick beam-search biasing.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use arc_swap::ArcSwap;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::sync::watch;
use tokio_tungstenite::tungstenite::Message;
use tracing::{debug, info, warn};
use whistle_engine::{KeywordAutomaton, WhistleModel};

/// Timeout for a single Home Assistant WebSocket sync round-trip.
const WS_OPERATION_TIMEOUT: Duration = Duration::from_secs(30);

/// Initial exponential backoff delay on transient HA sync failures.
const INITIAL_BACKOFF_SECS: u64 = 5;

/// Maximum exponential backoff delay on transient HA sync failures.
const MAX_BACKOFF_SECS: u64 = 300;

/// Abstraction over [`WhistleModel::compile_keywords`] for testability.
pub trait KeywordCompiler: Send + Sync + 'static {
    /// Compiles a deduplicated list of keyword phrases into a [`KeywordAutomaton`].
    fn compile_keywords(&self, keywords: &[String]) -> KeywordAutomaton;
}

impl KeywordCompiler for WhistleModel {
    fn compile_keywords(&self, keywords: &[String]) -> KeywordAutomaton {
        WhistleModel::compile_keywords(self, keywords)
    }
}

/// Normalizes a Home Assistant URL (`http://`, `https://`, `ws://`, `wss://`)
/// into the WebSocket API endpoint (`ws(s)://.../api/websocket`).
pub fn normalize_ha_ws_url(url: &str) -> Result<String> {
    let trimmed = url.trim().trim_end_matches('/');
    let (scheme, rest) = if let Some(rest) = trimmed.strip_prefix("https://") {
        ("wss", rest)
    } else if let Some(rest) = trimmed.strip_prefix("http://") {
        ("ws", rest)
    } else if let Some(rest) = trimmed.strip_prefix("wss://") {
        ("wss", rest)
    } else if let Some(rest) = trimmed.strip_prefix("ws://") {
        ("ws", rest)
    } else {
        bail!(
            "unsupported Home Assistant URL scheme in `{trimmed}`: expected http://, https://, ws://, or wss://"
        );
    };

    if rest.is_empty() || rest.starts_with('/') {
        bail!("missing host in Home Assistant URL `{trimmed}`");
    }

    if rest.ends_with("/api/websocket") {
        Ok(format!("{scheme}://{rest}"))
    } else {
        Ok(format!("{scheme}://{rest}/api/websocket"))
    }
}

/// Cleans, deduplicates (case-insensitively), and sorts a list of keyword candidates.
///
/// Filters out empty strings, single-character noise, and strings without any
/// alphanumeric characters.
#[must_use]
pub fn clean_and_dedupe_keywords(candidates: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut seen_lower = HashSet::new();
    let mut out = Vec::new();

    for raw in candidates {
        let trimmed = raw.trim();
        if trimmed.chars().count() < 2 {
            continue;
        }
        if !trimmed.chars().any(char::is_alphanumeric) {
            continue;
        }
        let lower = trimmed.to_lowercase();
        if seen_lower.insert(lower) {
            out.push(trimmed.to_owned());
        }
    }

    out.sort();
    out
}

/// Configuration for the Home Assistant WebSocket keyword syncer.
#[derive(Clone)]
pub struct HaSyncConfig {
    /// Normalized WebSocket URL (`ws://...` or `wss://...`).
    pub ws_url: String,
    /// Home Assistant long-lived access token (never logged).
    token: String,
    /// Interval between successful refreshes.
    pub refresh_interval: Duration,
    /// Static extra keywords merged into every refresh.
    pub extra_keywords: Vec<String>,
}

impl std::fmt::Debug for HaSyncConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HaSyncConfig")
            .field("ws_url", &self.ws_url)
            .field("token", &"[REDACTED]")
            .field("refresh_interval", &self.refresh_interval)
            .field("extra_keywords_count", &self.extra_keywords.len())
            .finish()
    }
}

impl HaSyncConfig {
    /// Constructs a validated [`HaSyncConfig`], normalizing the provided URL.
    pub fn new(
        ha_url: &str,
        ha_token: String,
        refresh_secs: u64,
        extra_keywords: Vec<String>,
    ) -> Result<Self> {
        let ws_url = normalize_ha_ws_url(ha_url)?;
        if ha_token.trim().is_empty() {
            bail!("Home Assistant token must not be empty");
        }
        Ok(Self {
            ws_url,
            token: ha_token,
            refresh_interval: Duration::from_secs(refresh_secs.max(1)),
            extra_keywords,
        })
    }
}

/// Connects to Home Assistant over WebSocket, authenticates, queries exposed
/// entities/areas/floors/states, merges `extra_keywords`, and returns the
/// deduplicated keyword list.
pub async fn fetch_ha_keywords(config: &HaSyncConfig) -> Result<Vec<String>> {
    tokio::time::timeout(WS_OPERATION_TIMEOUT, fetch_ha_keywords_inner(config))
        .await
        .context("Home Assistant WebSocket keyword sync timed out")?
}

async fn fetch_ha_keywords_inner(config: &HaSyncConfig) -> Result<Vec<String>> {
    let (mut ws, _) = tokio_tungstenite::connect_async(&config.ws_url)
        .await
        .with_context(|| format!("failed to connect to Home Assistant at {}", config.ws_url))?;

    // 1. Handshake: expect auth_required -> send auth -> expect auth_ok.
    let first_msg = read_json_message(&mut ws)
        .await
        .context("failed to read initial Home Assistant WebSocket message")?;
    let first_type = first_msg.get("type").and_then(Value::as_str);
    if first_type != Some("auth_required") {
        bail!("expected `auth_required` from Home Assistant, got `{first_type:?}`");
    }

    let auth_payload = json!({
        "type": "auth",
        "access_token": &config.token,
    });
    ws.send(Message::Text(auth_payload.to_string().into()))
        .await
        .context("failed to send Home Assistant auth message")?;

    let auth_resp = read_json_message(&mut ws)
        .await
        .context("failed to read Home Assistant auth response")?;
    match auth_resp.get("type").and_then(Value::as_str) {
        Some("auth_ok") => {}
        Some("auth_invalid") => {
            bail!("Home Assistant rejected access token (`auth_invalid`)");
        }
        other => {
            bail!("unexpected Home Assistant auth response type `{other:?}`");
        }
    }

    // 2. Query exposed entities, registries, and states.
    let expose_resp = send_command(&mut ws, 1, "homeassistant/expose_entity/list").await?;
    let exposed_ids = extract_exposed_conversation_entities(&expose_resp);

    let entity_reg_resp = send_command(&mut ws, 2, "config/entity_registry/list").await?;
    let area_reg_resp = send_command(&mut ws, 3, "config/area_registry/list").await?;
    let floor_reg_resp = send_command(&mut ws, 4, "config/floor_registry/list").await?;
    let states_resp = send_command(&mut ws, 5, "get_states").await?;

    // Close cleanly (ignore close errors).
    let _ = ws.close(None).await;

    let mut raw_keywords: Vec<String> = Vec::new();

    // Entity registry: name, original_name, aliases for exposed entities.
    if let Some(entities) = result_array(&entity_reg_resp) {
        for entity in entities {
            let Some(entity_id) = entity.get("entity_id").and_then(Value::as_str) else {
                continue;
            };
            if !exposed_ids.contains(entity_id) {
                continue;
            }
            push_optional_str(&mut raw_keywords, entity.get("name"));
            push_optional_str(&mut raw_keywords, entity.get("original_name"));
            push_str_array(&mut raw_keywords, entity.get("aliases"));
        }
    }

    // Area registry: name and aliases.
    if let Some(areas) = result_array(&area_reg_resp) {
        for area in areas {
            push_optional_str(&mut raw_keywords, area.get("name"));
            push_str_array(&mut raw_keywords, area.get("aliases"));
        }
    }

    // Floor registry: name and aliases (ignore cleanly if unsupported on older HA).
    if floor_reg_resp
        .get("success")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        if let Some(floors) = result_array(&floor_reg_resp) {
            for floor in floors {
                push_optional_str(&mut raw_keywords, floor.get("name"));
                push_str_array(&mut raw_keywords, floor.get("aliases"));
            }
        }
    } else {
        debug!("Home Assistant floor registry unsupported or failed; skipping floors");
    }

    // States: attributes.friendly_name for exposed entities.
    if let Some(states) = result_array(&states_resp) {
        for state in states {
            let Some(entity_id) = state.get("entity_id").and_then(Value::as_str) else {
                continue;
            };
            if !exposed_ids.contains(entity_id) {
                continue;
            }
            let friendly = state
                .get("attributes")
                .and_then(|attrs| attrs.get("friendly_name"));
            push_optional_str(&mut raw_keywords, friendly);
        }
    }

    // Merge static extra keywords.
    raw_keywords.extend(config.extra_keywords.iter().cloned());

    Ok(clean_and_dedupe_keywords(raw_keywords))
}

/// Performs a single sync: fetches HA keywords, compiles them, and hot-swaps
/// the resulting [`KeywordAutomaton`] into `automaton`.
pub async fn sync_once<C: KeywordCompiler>(
    config: &HaSyncConfig,
    compiler: &C,
    automaton: &ArcSwap<KeywordAutomaton>,
) -> Result<usize> {
    let keywords = fetch_ha_keywords(config).await?;
    let count = keywords.len();
    let next_automaton = compiler.compile_keywords(&keywords);
    automaton.store(Arc::new(next_automaton));
    info!(keywords = count, "updated Home Assistant keyword automaton");
    Ok(count)
}

/// Runs the periodic Home Assistant keyword refresh task with exponential
/// backoff on transient failures, preserving the last known good automaton.
pub async fn run_sync_loop<C: KeywordCompiler>(
    config: HaSyncConfig,
    compiler: Arc<C>,
    automaton: Arc<ArcSwap<KeywordAutomaton>>,
    mut shutdown: watch::Receiver<bool>,
) {
    let mut backoff_secs = INITIAL_BACKOFF_SECS;
    let max_backoff =
        MAX_BACKOFF_SECS.min(config.refresh_interval.as_secs().max(INITIAL_BACKOFF_SECS));

    loop {
        let sleep_duration = match sync_once(&config, compiler.as_ref(), automaton.as_ref()).await {
            Ok(_) => {
                backoff_secs = INITIAL_BACKOFF_SECS;
                config.refresh_interval
            }
            Err(err) => {
                warn!(
                    error = %err,
                    retry_in_secs = backoff_secs,
                    "Home Assistant keyword sync failed; keeping previous keyword automaton"
                );
                let delay = Duration::from_secs(backoff_secs);
                backoff_secs = (backoff_secs.saturating_mul(2)).min(max_backoff);
                delay
            }
        };

        tokio::select! {
            () = tokio::time::sleep(sleep_duration) => {}
            changed = shutdown.changed() => {
                if changed.is_err() || *shutdown.borrow() {
                    debug!("stopping Home Assistant keyword sync loop");
                    break;
                }
            }
        }
    }
}

async fn send_command<S>(ws: &mut S, id: u64, msg_type: &str) -> Result<Value>
where
    S: futures_util::Stream<
            Item = std::result::Result<Message, tokio_tungstenite::tungstenite::Error>,
        > + futures_util::Sink<Message, Error = tokio_tungstenite::tungstenite::Error>
        + Unpin,
{
    let req = json!({
        "id": id,
        "type": msg_type,
    });
    ws.send(Message::Text(req.to_string().into()))
        .await
        .with_context(|| format!("failed to send HA command `{msg_type}`"))?;

    loop {
        let msg = read_json_message(ws)
            .await
            .with_context(|| format!("failed to read HA response for `{msg_type}`"))?;
        if msg.get("id").and_then(Value::as_u64) == Some(id) {
            return Ok(msg);
        }
    }
}

async fn read_json_message<S>(ws: &mut S) -> Result<Value>
where
    S: futures_util::Stream<
            Item = std::result::Result<Message, tokio_tungstenite::tungstenite::Error>,
        > + Unpin,
{
    while let Some(frame) = ws.next().await {
        match frame.context("WebSocket read error")? {
            Message::Text(text) => {
                let value: Value = serde_json::from_str(&text)
                    .context("failed to parse Home Assistant JSON message")?;
                return Ok(value);
            }
            Message::Binary(bytes) => {
                let value: Value = serde_json::from_slice(&bytes)
                    .context("failed to parse Home Assistant binary JSON message")?;
                return Ok(value);
            }
            Message::Ping(_) | Message::Pong(_) | Message::Frame(_) => {}
            Message::Close(_) => {
                return Err(anyhow!("Home Assistant WebSocket closed unexpectedly"));
            }
        }
    }
    Err(anyhow!("Home Assistant WebSocket stream ended"))
}

fn extract_exposed_conversation_entities(resp: &Value) -> HashSet<String> {
    let mut exposed = HashSet::new();
    let Some(result) = resp.get("result") else {
        return exposed;
    };

    let map = result
        .get("exposed_entities")
        .and_then(Value::as_object)
        .or_else(|| result.as_object());

    if let Some(entries) = map {
        for (entity_id, assistants) in entries {
            if assistants
                .get("conversation")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                exposed.insert(entity_id.clone());
            }
        }
    }

    exposed
}

fn result_array(resp: &Value) -> Option<&Vec<Value>> {
    resp.get("result").and_then(Value::as_array)
}

fn push_optional_str(out: &mut Vec<String>, val: Option<&Value>) {
    if let Some(s) = val.and_then(Value::as_str) {
        out.push(s.to_owned());
    }
}

fn push_str_array(out: &mut Vec<String>, val: Option<&Value>) {
    if let Some(arr) = val.and_then(Value::as_array) {
        for item in arr {
            if let Some(s) = item.as_str() {
                out.push(s.to_owned());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_ha_ws_url_variants() {
        assert_eq!(
            normalize_ha_ws_url("http://homeassistant.local:8123").unwrap(),
            "ws://homeassistant.local:8123/api/websocket"
        );
        assert_eq!(
            normalize_ha_ws_url("https://ha.example.com/").unwrap(),
            "wss://ha.example.com/api/websocket"
        );
        assert_eq!(
            normalize_ha_ws_url("ws://127.0.0.1:8123/api/websocket").unwrap(),
            "ws://127.0.0.1:8123/api/websocket"
        );
        assert_eq!(
            normalize_ha_ws_url("wss://ha.example.com/api/websocket/").unwrap(),
            "wss://ha.example.com/api/websocket"
        );
        assert!(normalize_ha_ws_url("ftp://ha.example.com").is_err());
        assert!(normalize_ha_ws_url("http://").is_err());
    }

    #[test]
    fn clean_and_dedupe_filters_and_sorts() {
        let cleaned = clean_and_dedupe_keywords([
            "  Kitchen  ".to_owned(),
            "kitchen".to_owned(),
            "KITCHEN".to_owned(),
            String::new(),
            "a".to_owned(),
            "---".to_owned(),
            "Living Room".to_owned(),
            "Thermostat".to_owned(),
        ]);
        assert_eq!(cleaned, vec!["Kitchen", "Living Room", "Thermostat"]);
    }

    #[test]
    fn ha_sync_config_debug_redacts_token() {
        let cfg = HaSyncConfig::new(
            "https://ha.example.com",
            "super-secret-token-123".to_owned(),
            3600,
            vec!["garage".to_owned()],
        )
        .unwrap();
        let dbg = format!("{cfg:?}");
        assert!(!dbg.contains("super-secret-token-123"));
        assert!(dbg.contains("[REDACTED]"));
    }
}
