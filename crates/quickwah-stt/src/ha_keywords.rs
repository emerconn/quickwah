//! Home Assistant WebSocket keyword syncing for Aho-Corasick beam-search biasing.
//!
//! Delegates WebSocket connection, authentication, registry fetching, and
//! exponential backoff to [`ha_client`].

use std::sync::Arc;

use anyhow::Result;
use arc_swap::ArcSwap;
use tokio::sync::watch;
use tracing::info;
use whistle_engine::{KeywordAutomaton, WhistleModel};

pub use ha_client::{
    HaSyncConfig, clean_and_dedupe_keywords, normalize_ha_ws_url, run_sync_with_backoff,
};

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

/// Connects to Home Assistant over WebSocket, authenticates, queries exposed
/// entities/areas/floors/states, merges `extra_keywords`, and returns the
/// deduplicated keyword list.
pub async fn fetch_ha_keywords(config: &HaSyncConfig) -> Result<Vec<String>> {
    ha_client::fetch_keywords(config).await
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
    shutdown: watch::Receiver<bool>,
) {
    let refresh_interval = config.refresh_interval;
    run_sync_with_backoff(refresh_interval, shutdown, || {
        let cfg = &config;
        let comp = Arc::clone(&compiler);
        let auto = Arc::clone(&automaton);
        async move {
            let _ = sync_once(cfg, comp.as_ref(), auto.as_ref()).await?;
            Ok(())
        }
    })
    .await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reexports_preserve_behavior() {
        assert_eq!(
            normalize_ha_ws_url("http://homeassistant.local:8123").unwrap(),
            "ws://homeassistant.local:8123/api/websocket"
        );
        let cleaned = clean_and_dedupe_keywords(["  Kitchen  ".to_owned(), "kitchen".to_owned()]);
        assert_eq!(cleaned, vec!["Kitchen"]);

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
