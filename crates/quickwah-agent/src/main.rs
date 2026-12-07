//! Pure-Rust Home Assistant OpenAI-compatible Conversation Agent binary (`quickwah-agent`).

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
use tracing_subscriber::EnvFilter;

/// Maximum default Rayon worker threads when `--threads` / `QUICKWAH_THREADS` is unset.
const MAX_DEFAULT_THREADS: usize = 8;

const fn resolve_thread_count(explicit: Option<NonZeroUsize>, available: usize) -> usize {
    match explicit {
        Some(n) => n.get(),
        None => {
            if available == 0 {
                1
            } else if available > MAX_DEFAULT_THREADS {
                MAX_DEFAULT_THREADS
            } else {
                available
            }
        }
    }
}

/// Pure-Rust Home Assistant Conversation Agent powered by Cactus Needle 3.
#[derive(Parser)]
#[command(name = "quickwah-agent", version, about)]
struct Args {
    /// HTTP bind address (e.g. `0.0.0.0:8080`).
    #[arg(long, env = "QUICKWAH_AGENT_BIND", default_value = "0.0.0.0:8080")]
    bind: String,

    /// Path to the `needle3.cact` model weights file.
    #[arg(
        long,
        env = "QUICKWAH_AGENT_MODEL_PATH",
        default_value = "/models/needle3.cact"
    )]
    model: PathBuf,

    /// Active Needle 3 ladder depth (`2..=20`).
    #[arg(
        long,
        env = "QUICKWAH_AGENT_DEPTH",
        default_value_t = MAX_LAYERS as u8,
        value_parser = clap::value_parser!(u8).range(MIN_LAYERS as i64..=MAX_LAYERS as i64)
    )]
    depth: u8,

    /// Optional Rayon worker thread count (defaults to available CPUs, capped at 8).
    #[arg(long, env = "QUICKWAH_THREADS")]
    threads: Option<NonZeroUsize>,

    /// Maximum concurrent inference requests (defaults to 1 for low-power CPUs).
    #[arg(long, env = "QUICKWAH_AGENT_MAX_CONCURRENT", default_value = "1")]
    max_concurrent: NonZeroUsize,

    /// Confidence threshold to execute tool calls automatically (`0.0..=1.0`).
    #[arg(
        long,
        env = "QUICKWAH_AGENT_ACT_THRESHOLD",
        default_value_t = DEFAULT_ACT_THRESHOLD
    )]
    act_threshold: f32,

    /// Confidence threshold to ask for confirmation (`0.0..=act_threshold`); lower refuses.
    #[arg(
        long,
        env = "QUICKWAH_AGENT_CONFIRM_THRESHOLD",
        default_value_t = DEFAULT_CONFIRM_THRESHOLD
    )]
    confirm_threshold: f32,

    /// Maximum active tools retained after shortlisting (`1..=24`).
    #[arg(
        long,
        env = "QUICKWAH_AGENT_MAX_TOOLS",
        default_value_t = DEFAULT_MAX_TOOLS as u8,
        value_parser = clap::value_parser!(u8).range(1..=HARD_MAX_TOOLS as i64)
    )]
    max_tools: u8,

    /// Maximum number of prefilled tool prefixes retained in the KV cache.
    #[arg(
        long,
        env = "QUICKWAH_AGENT_PREFIX_CACHE_CAPACITY",
        default_value_t = DEFAULT_PREFIX_CACHE_CAPACITY
    )]
    prefix_cache_capacity: usize,

    /// Optional Home Assistant URL (`http://`, `https://`, `ws://`, or `wss://`).
    #[arg(long, env = "HA_URL")]
    ha_url: Option<String>,

    /// Optional Home Assistant long-lived access token (never logged).
    #[arg(long, env = "HA_TOKEN", hide_env_values = true)]
    ha_token: Option<String>,

    /// Optional bearer API key required on incoming `/v1/*` requests (never logged).
    #[arg(long, env = "QUICKWAH_AGENT_API_KEY", hide_env_values = true)]
    api_key: Option<String>,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();

    let env_filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt().with_env_filter(env_filter).init();

    let available_threads = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
    let num_threads = resolve_thread_count(args.threads, available_threads);
    rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build_global()
        .context("failed to configure Rayon global thread pool")?;

    let mut config = AgentConfig::default()
        .with_ha_token(args.ha_token)
        .with_api_key(args.api_key);
    config.depth = usize::from(args.depth);
    config.confidence = ConfidenceThresholds::new(args.act_threshold, args.confirm_threshold);
    config.max_tools = usize::from(args.max_tools);
    config.prefix_cache_capacity = args.prefix_cache_capacity;
    config.ha_url = args.ha_url;

    info!(
        bind = %args.bind,
        model = %args.model.display(),
        depth = config.depth,
        threads = num_threads,
        max_concurrent = args.max_concurrent,
        act_threshold = config.confidence.act,
        confirm_threshold = config.confidence.confirm,
        max_tools = config.effective_max_tools(),
        prefix_cache_capacity = config.prefix_cache_capacity,
        ha_configured = config.ha_url.is_some() && config.has_ha_token(),
        "starting quickwah-agent"
    );

    let (shutdown_tx, shutdown_rx) = watch::channel(false);

    let model = Arc::new(
        NeedleModel::from_file(&args.model)
            .with_context(|| format!("failed to load model from {}", args.model.display()))?,
    );
    let backend = Arc::new(NeedleBackend::new(model, config.prefix_cache_capacity));

    let ha_registry = if let (Some(ha_url), Some(ha_token)) =
        (config.ha_url.as_deref(), config.ha_token())
    {
        match HaClientConfig::new(ha_url, ha_token.to_owned(), 3600, Vec::new()) {
            Ok(ha_cfg) => {
                let registry = Arc::new(ArcSwap::from_pointee(HaRegistry::default()));
                tokio::spawn(run_registry_sync_loop(
                    ha_cfg,
                    Arc::clone(&registry),
                    shutdown_rx.clone(),
                ));
                Some(registry)
            }
            Err(err) => {
                warn!(error = %err, "invalid Home Assistant URL/token config; continuing without HA registry sync");
                None
            }
        }
    } else {
        None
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

    run_http_server(listener, state, shutdown_rx)
        .await
        .context("HTTP server exited with error")
}

async fn wait_for_shutdown_signal() {
    let ctrl_c = async {
        if let Err(err) = tokio::signal::ctrl_c().await {
            warn!(error = %err, "failed to install Ctrl+C handler");
        }
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sigterm) => {
                sigterm.recv().await;
            }
            Err(err) => {
                warn!(error = %err, "failed to install SIGTERM handler");
                std::future::pending::<()>().await;
            }
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => info!("received SIGINT"),
        () = terminate => info!("received SIGTERM"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_defaults_and_bounds() {
        let defaults = Args::try_parse_from(["quickwah-agent"]).unwrap();
        assert_eq!(defaults.bind, "0.0.0.0:8080");
        assert_eq!(defaults.depth, 20);
        assert_eq!(defaults.max_tools, DEFAULT_MAX_TOOLS as u8);
        assert!(Args::try_parse_from(["quickwah-agent", "--depth", "1"]).is_err());
        assert!(Args::try_parse_from(["quickwah-agent", "--max-tools", "25"]).is_err());
    }
}
