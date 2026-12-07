//! Pure-Rust Home Assistant WebSocket registry client (`rustls` only).
//!
//! Connects to Home Assistant's `/api/websocket` API, authenticates with a
//! long-lived access token (never logged), and fetches exposed entities,
//! areas, floors, and states.

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use arc_swap::ArcSwap;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::sync::watch;
use tokio_tungstenite::tungstenite::Message;
use tracing::{debug, info, warn};

use crate::registry::HaRegistry;

/// Timeout for a single Home Assistant WebSocket sync round-trip.
pub const WS_OPERATION_TIMEOUT: Duration = Duration::from_secs(30);

/// Initial exponential backoff delay on transient HA sync failures.
pub const INITIAL_BACKOFF_SECS: u64 = 5;

/// Maximum exponential backoff delay on transient HA sync failures.
pub const MAX_BACKOFF_SECS: u64 = 300;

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

/// Configuration for the Home Assistant WebSocket client.
#[derive(Clone)]
pub struct HaClientConfig {
    /// Normalized WebSocket URL (`ws://...` or `wss://...`).
    pub ws_url: String,
    /// Home Assistant long-lived access token (never logged).
    token: String,
    /// Interval between successful refreshes.
    pub refresh_interval: Duration,
    /// Static extra keywords merged into keyword refreshes.
    pub extra_keywords: Vec<String>,
}

/// Backwards-compatible alias for [`HaClientConfig`].
pub type HaSyncConfig = HaClientConfig;

impl std::fmt::Debug for HaClientConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HaClientConfig")
            .field("ws_url", &self.ws_url)
            .field("token", &"[REDACTED]")
            .field("refresh_interval", &self.refresh_interval)
            .field("extra_keywords_count", &self.extra_keywords.len())
            .finish()
    }
}

impl HaClientConfig {
    /// Constructs a validated [`HaClientConfig`], normalizing the provided URL.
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

/// Connects to Home Assistant over WebSocket, authenticates, and fetches the
/// exposed conversation entities, areas, floors, and states as a [`HaRegistry`].
pub async fn fetch_registry(config: &HaClientConfig) -> Result<HaRegistry> {
    tokio::time::timeout(WS_OPERATION_TIMEOUT, fetch_registry_inner(config))
        .await
        .context("Home Assistant WebSocket registry sync timed out")?
}

/// Connects to Home Assistant over WebSocket, fetches the registry, merges
/// `config.extra_keywords`, and returns the cleaned, deduplicated keyword list.
pub async fn fetch_keywords(config: &HaClientConfig) -> Result<Vec<String>> {
    let registry = fetch_registry(config).await?;
    Ok(registry.keywords(&config.extra_keywords))
}

async fn fetch_registry_inner(config: &HaClientConfig) -> Result<HaRegistry> {
    let (mut ws, _) = tokio_tungstenite::connect_async(&config.ws_url)
        .await
        .with_context(|| format!("failed to connect to Home Assistant at {}", config.ws_url))?;

    // 1. Handshake: expect auth_required -> send auth -> expect auth_ok.
    //    NEVER log `config.token` or `auth_payload`.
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
    let entity_reg_resp = send_command(&mut ws, 2, "config/entity_registry/list").await?;
    let area_reg_resp = send_command(&mut ws, 3, "config/area_registry/list").await?;
    let floor_reg_resp = send_command(&mut ws, 4, "config/floor_registry/list").await?;
    let states_resp = send_command(&mut ws, 5, "get_states").await?;

    // Close cleanly (ignore close errors).
    let _ = ws.close(None).await;

    if !floor_reg_resp
        .get("success")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        debug!("Home Assistant floor registry unsupported or failed; skipping floors");
    }

    Ok(HaRegistry::from_ws_responses(
        &expose_resp,
        &entity_reg_resp,
        &area_reg_resp,
        &floor_reg_resp,
        &states_resp,
    ))
}

/// Runs a periodic sync task with exponential backoff on transient failures,
/// stopping cleanly when `shutdown` signals `true` or closes.
pub async fn run_sync_with_backoff<F, Fut>(
    refresh_interval: Duration,
    mut shutdown: watch::Receiver<bool>,
    mut sync_fn: F,
) where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<()>>,
{
    let mut backoff_secs = INITIAL_BACKOFF_SECS;
    let max_backoff = MAX_BACKOFF_SECS.min(refresh_interval.as_secs().max(INITIAL_BACKOFF_SECS));

    loop {
        let sleep_duration = match sync_fn().await {
            Ok(()) => {
                backoff_secs = INITIAL_BACKOFF_SECS;
                refresh_interval
            }
            Err(err) => {
                warn!(
                    error = %err,
                    retry_in_secs = backoff_secs,
                    "Home Assistant sync failed; keeping previous snapshot"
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
                    debug!("stopping Home Assistant sync loop");
                    break;
                }
            }
        }
    }
}

/// Performs a single Home Assistant registry sync, hot-swapping `registry` and
/// invoking `on_update` with the newly fetched [`HaRegistry`] before storing it.
pub async fn sync_registry_once<F>(
    config: &HaClientConfig,
    registry: &ArcSwap<HaRegistry>,
    mut on_update: F,
) -> Result<Arc<HaRegistry>>
where
    F: FnMut(&HaRegistry),
{
    let next = Arc::new(fetch_registry(config).await?);
    let entities = next.entities.len();
    let areas = next.areas.len();
    let floors = next.floors.len();
    on_update(next.as_ref());
    registry.store(Arc::clone(&next));
    info!(
        entities,
        areas, floors, "updated Home Assistant registry snapshot"
    );
    Ok(next)
}

/// Runs a periodic Home Assistant registry refresh loop that hot-swaps the
/// latest [`HaRegistry`] into `registry`, preserving the last known good
/// snapshot across transient failures.
pub async fn run_registry_sync_loop(
    config: HaClientConfig,
    registry: Arc<ArcSwap<HaRegistry>>,
    shutdown: watch::Receiver<bool>,
) {
    run_registry_sync_loop_with_hook(config, registry, shutdown, |_| {}).await;
}

/// Runs a periodic Home Assistant registry refresh loop that hot-swaps the
/// latest [`HaRegistry`] into `registry` and invokes `on_update` on each
/// successful refresh, preserving the last known good snapshot across
/// transient failures.
pub async fn run_registry_sync_loop_with_hook<F>(
    config: HaClientConfig,
    registry: Arc<ArcSwap<HaRegistry>>,
    shutdown: watch::Receiver<bool>,
    on_update: F,
) where
    F: Fn(&HaRegistry),
{
    let refresh_interval = config.refresh_interval;
    run_sync_with_backoff(refresh_interval, shutdown, || {
        let cfg = &config;
        let reg = Arc::clone(&registry);
        let hook = &on_update;
        async move {
            let _ = sync_registry_once(cfg, reg.as_ref(), hook).await?;
            Ok(())
        }
    })
    .await;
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
    fn ha_client_config_debug_redacts_token() {
        let cfg = HaClientConfig::new(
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

    #[test]
    fn ha_client_config_rejects_empty_token() {
        assert!(
            HaClientConfig::new("http://127.0.0.1:8123", "   ".to_owned(), 60, vec![]).is_err()
        );
    }
}
