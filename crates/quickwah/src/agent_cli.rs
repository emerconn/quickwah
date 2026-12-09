//! Standalone OpenAI-compatible Home Assistant Conversation Agent CLI
//! (`quickwah-agent`) and shared Agent CLI options.

use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use arc_swap::ArcSwap;
use clap::{Args, Parser};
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

use crate::runtime::{HaArgs, ThreadArgs, init_rayon, init_tracing, wait_for_shutdown_signal};

/// Default Conversation Agent HTTP bind address.
pub const DEFAULT_AGENT_BIND: &str = "0.0.0.0:8080";

/// Shared Conversation Agent CLI options used by both `quickwah-agent` and `quickwah`.
#[derive(Args, Debug, Clone)]
pub struct AgentOptions {
    /// Conversation Agent HTTP bind address (e.g. `0.0.0.0:8080`).
    #[arg(long, env = "QUICKWAH_AGENT_BIND", default_value = DEFAULT_AGENT_BIND)]
    pub agent_bind: String,

    /// Path to the `needle3.cact` model weights file.
    #[arg(
        long,
        env = "QUICKWAH_AGENT_MODEL_PATH",
        default_value = "/models/needle3.cact"
    )]
    pub agent_model_path: PathBuf,

    /// Active Needle 3 ladder depth (`2..=20`).
    #[arg(
        long,
        env = "QUICKWAH_AGENT_DEPTH",
        default_value_t = MAX_LAYERS as u8,
        value_parser = clap::value_parser!(u8).range(MIN_LAYERS as i64..=MAX_LAYERS as i64)
    )]
    pub agent_depth: u8,

    /// Maximum concurrent Agent inference requests (defaults to 1 for low-power CPUs).
    #[arg(long, env = "QUICKWAH_AGENT_MAX_CONCURRENT", default_value = "1")]
    pub agent_max_concurrent: NonZeroUsize,

    /// Confidence threshold to execute tool calls automatically (`0.0..=1.0`).
    #[arg(
        long,
        env = "QUICKWAH_AGENT_ACT_THRESHOLD",
        default_value_t = DEFAULT_ACT_THRESHOLD
    )]
    pub agent_act_threshold: f32,

    /// Confidence threshold to ask for confirmation (`0.0..=act_threshold`); lower refuses.
    #[arg(
        long,
        env = "QUICKWAH_AGENT_CONFIRM_THRESHOLD",
        default_value_t = DEFAULT_CONFIRM_THRESHOLD
    )]
    pub agent_confirm_threshold: f32,

    /// Maximum active tools retained after shortlisting (`1..=24`).
    #[arg(
        long,
        env = "QUICKWAH_AGENT_MAX_TOOLS",
        default_value_t = DEFAULT_MAX_TOOLS as u8,
        value_parser = clap::value_parser!(u8).range(1..=HARD_MAX_TOOLS as i64)
    )]
    pub agent_max_tools: u8,

    /// Maximum number of prefilled tool prefixes retained in the Agent KV cache.
    #[arg(
        long,
        env = "QUICKWAH_AGENT_PREFIX_CACHE_CAPACITY",
        default_value_t = DEFAULT_PREFIX_CACHE_CAPACITY
    )]
    pub agent_prefix_cache_capacity: usize,

    /// Optional cap on Agent `<think>` reasoning tokens (`None` = unlimited, `0` = immediate `</think>`).
    #[arg(long, env = "QUICKWAH_AGENT_MAX_THINK_TOKENS")]
    pub agent_max_think_tokens: Option<usize>,

    /// Optional bearer API key required on incoming Agent `/v1/*` requests (never logged).
    #[arg(long, env = "QUICKWAH_AGENT_API_KEY", hide_env_values = true)]
    pub agent_api_key: Option<String>,
}

impl AgentOptions {
    /// Builds an [`AgentConfig`] from these CLI options and shared Home Assistant settings.
    #[must_use]
    pub fn to_agent_config(&self, ha_url: Option<String>, ha_token: Option<String>) -> AgentConfig {
        let mut config = AgentConfig::default()
            .with_ha_token(ha_token)
            .with_api_key(self.agent_api_key.clone());
        config.depth = usize::from(self.agent_depth);
        config.confidence =
            ConfidenceThresholds::new(self.agent_act_threshold, self.agent_confirm_threshold);
        config.max_tools = usize::from(self.agent_max_tools);
        config.prefix_cache_capacity = self.agent_prefix_cache_capacity;
        config.max_think_tokens = self.agent_max_think_tokens;
        config.ha_url = ha_url;
        config
    }
}

/// Pure-Rust Home Assistant Conversation Agent powered by Cactus Needle 3.
#[derive(Parser, Debug)]
#[command(name = "quickwah-agent", version, about)]
pub struct AgentArgs {
    #[command(flatten)]
    pub threads: ThreadArgs,

    #[command(flatten)]
    pub ha: HaArgs,

    #[command(flatten)]
    pub agent: AgentOptions,
}

/// Runs the standalone Home Assistant Conversation Agent server (`quickwah-agent`).
pub async fn run() -> Result<()> {
    let args = AgentArgs::parse();

    init_tracing();
    let num_threads = init_rayon(args.threads.threads)?;

    let config = args.agent.to_agent_config(args.ha.ha_url, args.ha.ha_token);

    info!(
        agent_bind = %args.agent.agent_bind,
        agent_model_path = %args.agent.agent_model_path.display(),
        agent_depth = config.depth,
        threads = num_threads,
        agent_max_concurrent = args.agent.agent_max_concurrent,
        agent_act_threshold = config.confidence.act,
        agent_confirm_threshold = config.confidence.confirm,
        agent_max_tools = config.effective_max_tools(),
        agent_prefix_cache_capacity = config.prefix_cache_capacity,
        agent_max_think_tokens = ?config.max_think_tokens,
        ha_configured = config.ha_url.is_some() && config.has_ha_token(),
        ha_refresh_secs = args.ha.ha_refresh_secs,
        "starting quickwah-agent"
    );

    let (shutdown_tx, shutdown_rx) = watch::channel(false);

    let model = Arc::new(
        NeedleModel::from_file(&args.agent.agent_model_path).with_context(|| {
            format!(
                "failed to load model from {}",
                args.agent.agent_model_path.display()
            )
        })?,
    );
    let backend = Arc::new(NeedleBackend::new(model, config.prefix_cache_capacity));

    let (ha_registry, ha_task) = if let (Some(ha_url), Some(ha_token)) =
        (config.ha_url.as_deref(), config.ha_token())
    {
        match HaClientConfig::new(
            ha_url,
            ha_token.to_owned(),
            args.ha.ha_refresh_secs,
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
    let state = Arc::new(HttpServerState::new(
        agent,
        args.agent.agent_max_concurrent.get(),
    ));

    let listener = TcpListener::bind(&args.agent.agent_bind)
        .await
        .with_context(|| format!("failed to bind HTTP listener on {}", args.agent.agent_bind))?;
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
        assert_eq!(defaults.agent.agent_bind, DEFAULT_AGENT_BIND);
        assert_eq!(
            defaults.agent.agent_model_path,
            PathBuf::from("/models/needle3.cact")
        );
        assert_eq!(defaults.agent.agent_depth, 20);
        assert_eq!(defaults.agent.agent_max_tools, DEFAULT_MAX_TOOLS as u8);
        assert_eq!(defaults.agent.agent_max_think_tokens, None);
        assert_eq!(defaults.ha.ha_refresh_secs, 3600);
        assert!(AgentArgs::try_parse_from(["quickwah-agent", "--agent-depth", "1"]).is_err());
        assert!(AgentArgs::try_parse_from(["quickwah-agent", "--agent-max-tools", "25"]).is_err());
        assert_eq!(
            AgentArgs::try_parse_from(["quickwah-agent", "--agent-max-think-tokens", "0"])
                .unwrap()
                .agent
                .agent_max_think_tokens,
            Some(0)
        );
        assert_eq!(
            AgentArgs::try_parse_from(["quickwah-agent", "--agent-max-think-tokens", "8"])
                .unwrap()
                .agent
                .agent_max_think_tokens,
            Some(8)
        );
        assert!(
            AgentArgs::try_parse_from(["quickwah-agent", "--agent-max-think-tokens", "invalid"])
                .is_err()
        );

        // Legacy unprefixed flags are rejected in favor of unified --agent-* flags.
        assert!(AgentArgs::try_parse_from(["quickwah-agent", "--bind", "127.0.0.1:8080"]).is_err());
        assert!(AgentArgs::try_parse_from(["quickwah-agent", "--depth", "12"]).is_err());

        let cmd = <AgentArgs as clap::CommandFactory>::command();
        let expected_args = [
            ("agent_bind", "agent-bind", "QUICKWAH_AGENT_BIND"),
            (
                "agent_model_path",
                "agent-model-path",
                "QUICKWAH_AGENT_MODEL_PATH",
            ),
            ("agent_depth", "agent-depth", "QUICKWAH_AGENT_DEPTH"),
            ("threads", "threads", "QUICKWAH_THREADS"),
            (
                "agent_max_concurrent",
                "agent-max-concurrent",
                "QUICKWAH_AGENT_MAX_CONCURRENT",
            ),
            (
                "agent_act_threshold",
                "agent-act-threshold",
                "QUICKWAH_AGENT_ACT_THRESHOLD",
            ),
            (
                "agent_confirm_threshold",
                "agent-confirm-threshold",
                "QUICKWAH_AGENT_CONFIRM_THRESHOLD",
            ),
            (
                "agent_max_tools",
                "agent-max-tools",
                "QUICKWAH_AGENT_MAX_TOOLS",
            ),
            (
                "agent_prefix_cache_capacity",
                "agent-prefix-cache-capacity",
                "QUICKWAH_AGENT_PREFIX_CACHE_CAPACITY",
            ),
            (
                "agent_max_think_tokens",
                "agent-max-think-tokens",
                "QUICKWAH_AGENT_MAX_THINK_TOKENS",
            ),
            ("ha_url", "ha-url", "QUICKWAH_HA_URL"),
            ("ha_token", "ha-token", "QUICKWAH_HA_TOKEN"),
            (
                "ha_refresh_secs",
                "ha-refresh-secs",
                "QUICKWAH_HA_REFRESH_SECS",
            ),
            ("agent_api_key", "agent-api-key", "QUICKWAH_AGENT_API_KEY"),
        ];
        for (id, long_flag, env_name) in expected_args {
            let arg = cmd
                .get_arguments()
                .find(|a| a.get_id() == id)
                .unwrap_or_else(|| panic!("missing CLI arg '{id}'"));
            assert_eq!(
                arg.get_long(),
                Some(long_flag),
                "unexpected long flag for '{id}'"
            );
            assert_eq!(
                arg.get_env().and_then(|s| s.to_str()),
                Some(env_name),
                "unexpected env var for '{id}'"
            );
        }
    }
}
