//! Standalone OpenAI-compatible Home Assistant Conversation Agent CLI (`quickwah-agent`).

use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use arc_swap::ArcSwap;
use clap::Parser;
use ha_client::{HaClientConfig, HaRegistry, run_registry_sync_loop};
use needle_engine::{MAX_LAYERS, MIN_LAYERS, NeedleModel};
use quickwah_agent::{
    AgentConfig, ConfidenceThresholds, ConversationAgent, DEFAULT_ACT_THRESHOLD,
    DEFAULT_CONFIRM_THRESHOLD, DEFAULT_MAX_TOOLS, DEFAULT_PREFIX_CACHE_CAPACITY, HARD_MAX_TOOLS,
    HttpServerState, NeedleBackend, run_http_server,
};
use tokio::net::TcpListener;
use tokio::sync::watch;
use tracing::{info, warn};

use crate::runtime::{init_rayon, init_tracing, wait_for_shutdown_signal};

/// Pure-Rust Home Assistant Conversation Agent powered by Cactus Needle 3.
#[derive(Parser, Debug)]
#[command(name = "quickwah-agent", version, about)]
pub struct AgentArgs {
    /// HTTP bind address (e.g. `0.0.0.0:8080`).
    #[arg(long, env = "QUICKWAH_AGENT_BIND", default_value = "0.0.0.0:8080")]
    pub bind: String,

    /// Path to the `needle3.cact` model weights file.
    #[arg(
        long,
        env = "QUICKWAH_AGENT_MODEL_PATH",
        default_value = "/models/needle3.cact"
    )]
    pub model_path: PathBuf,

    /// Active Needle 3 ladder depth (`2..=20`).
    #[arg(
        long,
        env = "QUICKWAH_AGENT_DEPTH",
        default_value_t = MAX_LAYERS as u8,
        value_parser = clap::value_parser!(u8).range(MIN_LAYERS as i64..=MAX_LAYERS as i64)
    )]
    pub depth: u8,

    /// Optional Rayon worker thread count (defaults to available CPUs, capped at 8).
    #[arg(long, env = "QUICKWAH_THREADS")]
    pub threads: Option<NonZeroUsize>,

    /// Maximum concurrent inference requests (defaults to 1 for low-power CPUs).
    #[arg(long, env = "QUICKWAH_AGENT_MAX_CONCURRENT", default_value = "1")]
    pub max_concurrent: NonZeroUsize,

    /// Confidence threshold to execute tool calls automatically (`0.0..=1.0`).
    #[arg(
        long,
        env = "QUICKWAH_AGENT_ACT_THRESHOLD",
        default_value_t = DEFAULT_ACT_THRESHOLD
    )]
    pub act_threshold: f32,

    /// Confidence threshold to ask for confirmation (`0.0..=act_threshold`); lower refuses.
    #[arg(
        long,
        env = "QUICKWAH_AGENT_CONFIRM_THRESHOLD",
        default_value_t = DEFAULT_CONFIRM_THRESHOLD
    )]
    pub confirm_threshold: f32,

    /// Maximum active tools retained after shortlisting (`1..=24`).
    #[arg(
        long,
        env = "QUICKWAH_AGENT_MAX_TOOLS",
        default_value_t = DEFAULT_MAX_TOOLS as u8,
        value_parser = clap::value_parser!(u8).range(1..=HARD_MAX_TOOLS as i64)
    )]
    pub max_tools: u8,

    /// Maximum number of prefilled tool prefixes retained in the KV cache.
    #[arg(
        long,
        env = "QUICKWAH_AGENT_PREFIX_CACHE_CAPACITY",
        default_value_t = DEFAULT_PREFIX_CACHE_CAPACITY
    )]
    pub prefix_cache_capacity: usize,

    /// Optional cap on `<think>` reasoning tokens (`None` = unlimited, `0` = immediate `</think>`).
    #[arg(long, env = "QUICKWAH_AGENT_MAX_THINK_TOKENS")]
    pub max_think_tokens: Option<usize>,

    /// Optional Home Assistant URL (`http://`, `https://`, `ws://`, or `wss://`).
    #[arg(long, env = "QUICKWAH_HA_URL")]
    pub ha_url: Option<String>,

    /// Optional Home Assistant long-lived access token (never logged).
    #[arg(long, env = "QUICKWAH_HA_TOKEN", hide_env_values = true)]
    pub ha_token: Option<String>,

    /// Interval in seconds between Home Assistant registry refreshes.
    #[arg(long, env = "QUICKWAH_HA_REFRESH_SECS", default_value_t = 3600)]
    pub ha_refresh_secs: u64,

    /// Optional bearer API key required on incoming `/v1/*` requests (never logged).
    #[arg(long, env = "QUICKWAH_AGENT_API_KEY", hide_env_values = true)]
    pub api_key: Option<String>,
}

/// Runs the standalone Home Assistant Conversation Agent server (`quickwah-agent`).
pub async fn run() -> Result<()> {
    let args = AgentArgs::parse();

    init_tracing();
    let num_threads = init_rayon(args.threads)?;

    let mut config = AgentConfig::default()
        .with_ha_token(args.ha_token)
        .with_api_key(args.api_key);
    config.depth = usize::from(args.depth);
    config.confidence = ConfidenceThresholds::new(args.act_threshold, args.confirm_threshold);
    config.max_tools = usize::from(args.max_tools);
    config.prefix_cache_capacity = args.prefix_cache_capacity;
    config.max_think_tokens = args.max_think_tokens;
    config.ha_url = args.ha_url;

    info!(
        bind = %args.bind,
        model_path = %args.model_path.display(),
        depth = config.depth,
        threads = num_threads,
        max_concurrent = args.max_concurrent,
        act_threshold = config.confidence.act,
        confirm_threshold = config.confidence.confirm,
        max_tools = config.effective_max_tools(),
        prefix_cache_capacity = config.prefix_cache_capacity,
        max_think_tokens = ?config.max_think_tokens,
        ha_configured = config.ha_url.is_some() && config.has_ha_token(),
        ha_refresh_secs = args.ha_refresh_secs,
        "starting quickwah-agent"
    );

    let (shutdown_tx, shutdown_rx) = watch::channel(false);

    let model = Arc::new(
        NeedleModel::from_file(&args.model_path)
            .with_context(|| format!("failed to load model from {}", args.model_path.display()))?,
    );
    let backend = Arc::new(NeedleBackend::new(model, config.prefix_cache_capacity));

    let (ha_registry, ha_task) = if let (Some(ha_url), Some(ha_token)) =
        (config.ha_url.as_deref(), config.ha_token())
    {
        match HaClientConfig::new(
            ha_url,
            ha_token.to_owned(),
            args.ha_refresh_secs,
            Vec::new(),
        ) {
            Ok(ha_cfg) => {
                let registry = Arc::new(ArcSwap::from_pointee(HaRegistry::default()));
                let task = tokio::spawn(run_registry_sync_loop(
                    ha_cfg,
                    Arc::clone(&registry),
                    shutdown_rx.clone(),
                ));
                (Some(registry), Some(task))
            }
            Err(err) => {
                warn!(error = %err, "invalid Home Assistant URL/token config; continuing without HA registry sync");
                (None, None)
            }
        }
    } else {
        (None, None)
    };

    let mut agent = ConversationAgent::new(backend, config);
    if let Some(registry) = ha_registry {
        agent = agent.with_ha_registry(registry);
    }
    let agent = Arc::new(agent);
    let state = Arc::new(HttpServerState::new(agent, args.max_concurrent.get()));

    let listener = TcpListener::bind(&args.bind)
        .await
        .with_context(|| format!("failed to bind HTTP listener on {}", args.bind))?;
    let local_addr = listener.local_addr()?;
    info!(address = %local_addr, "OpenAI-compatible conversation agent listening");

    let signal_tx = shutdown_tx.clone();
    tokio::spawn(async move {
        wait_for_shutdown_signal().await;
        let _ = signal_tx.send(true);
    });

    let server_res = run_http_server(listener, state, shutdown_rx)
        .await
        .context("HTTP server exited with error");

    let _ = shutdown_tx.send(true);
    if let Some(handle) = ha_task {
        let _ = handle.await;
    }

    server_res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_defaults_and_bounds() {
        let defaults = AgentArgs::try_parse_from(["quickwah-agent"]).unwrap();
        assert_eq!(defaults.bind, "0.0.0.0:8080");
        assert_eq!(defaults.model_path, PathBuf::from("/models/needle3.cact"));
        assert_eq!(defaults.depth, 20);
        assert_eq!(defaults.max_tools, DEFAULT_MAX_TOOLS as u8);
        assert_eq!(defaults.max_think_tokens, None);
        assert_eq!(defaults.ha_refresh_secs, 3600);
        assert!(AgentArgs::try_parse_from(["quickwah-agent", "--depth", "1"]).is_err());
        assert!(AgentArgs::try_parse_from(["quickwah-agent", "--max-tools", "25"]).is_err());
        assert_eq!(
            AgentArgs::try_parse_from(["quickwah-agent", "--max-think-tokens", "0"])
                .unwrap()
                .max_think_tokens,
            Some(0)
        );
        assert_eq!(
            AgentArgs::try_parse_from(["quickwah-agent", "--max-think-tokens", "8"])
                .unwrap()
                .max_think_tokens,
            Some(8)
        );
        assert!(
            AgentArgs::try_parse_from(["quickwah-agent", "--max-think-tokens", "invalid"]).is_err()
        );

        let cmd = <AgentArgs as clap::CommandFactory>::command();
        let expected_envs = [
            ("bind", "QUICKWAH_AGENT_BIND"),
            ("model_path", "QUICKWAH_AGENT_MODEL_PATH"),
            ("depth", "QUICKWAH_AGENT_DEPTH"),
            ("threads", "QUICKWAH_THREADS"),
            ("max_concurrent", "QUICKWAH_AGENT_MAX_CONCURRENT"),
            ("act_threshold", "QUICKWAH_AGENT_ACT_THRESHOLD"),
            ("confirm_threshold", "QUICKWAH_AGENT_CONFIRM_THRESHOLD"),
            ("max_tools", "QUICKWAH_AGENT_MAX_TOOLS"),
            (
                "prefix_cache_capacity",
                "QUICKWAH_AGENT_PREFIX_CACHE_CAPACITY",
            ),
            ("max_think_tokens", "QUICKWAH_AGENT_MAX_THINK_TOKENS"),
            ("ha_url", "QUICKWAH_HA_URL"),
            ("ha_token", "QUICKWAH_HA_TOKEN"),
            ("ha_refresh_secs", "QUICKWAH_HA_REFRESH_SECS"),
            ("api_key", "QUICKWAH_AGENT_API_KEY"),
        ];
        for (id, env_name) in expected_envs {
            let arg = cmd
                .get_arguments()
                .find(|a| a.get_id() == id)
                .unwrap_or_else(|| panic!("missing CLI arg '{id}'"));
            assert_eq!(
                arg.get_env().and_then(|s| s.to_str()),
                Some(env_name),
                "unexpected env var for '{id}'"
            );
        }
    }
}
