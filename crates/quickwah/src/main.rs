//! Pure-Rust Wyoming Protocol speech-to-text server powered by `whistle-engine`.

use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use arc_swap::ArcSwap;
use clap::Parser;
use quickwah::ha_keywords::{HaSyncConfig, clean_and_dedupe_keywords, run_sync_loop};
use quickwah::wyoming::{
    ServerState, ServerStreamConfig, WhistleTranscriber, parse_wyoming_uri, run_server,
};
use tokio::net::TcpListener;
use tokio::sync::watch;
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;
use whistle_engine::{
    Language, MAX_DECODER_LAYERS, MIN_DECODER_LAYERS, StreamConfig, WhistleModel,
};

/// Minimum allowed interim streaming decode interval in milliseconds.
const MIN_STREAM_INTERVAL_MS: u64 = 250;

/// Default interim streaming decode interval in milliseconds.
const DEFAULT_STREAM_INTERVAL_MS: u64 = 1000;

/// Maximum default Rayon worker threads when `--threads` / `QUICKWAH_THREADS` is unset.
///
/// Caps auto-detected parallelism at 8 to match Whistle's 5-beam decoder and 8-chunk
/// LM head without incurring cross-CCX/NUMA overhead on high-core CPUs.
const MAX_DEFAULT_THREADS: usize = 8;

/// Resolves the effective Rayon worker thread count from an optional user override
/// and the detected host parallelism.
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

/// Pure-Rust Wyoming STT server powered by Cactus Whistle.
#[derive(Parser)]
#[command(name = "quickwah", version, about)]
struct Args {
    /// Wyoming server bind URI (e.g. `tcp://0.0.0.0:10300`).
    #[arg(long, env = "WYOMING_URI", default_value = "tcp://0.0.0.0:10300")]
    uri: String,

    /// Path to the `whistle.cact` model weights file.
    #[arg(
        long,
        env = "QUICKWAH_MODEL_PATH",
        default_value = "/models/whistle.cact"
    )]
    model: PathBuf,

    /// Optional forced ISO 639-1 language (`en|de|fr|es|it|nl|pl`) to skip language-ID latency.
    #[arg(long, env = "QUICKWAH_LANGUAGE")]
    language: Option<Language>,

    /// Number of decoder layers to execute (`2..=8`).
    #[arg(
        long,
        env = "QUICKWAH_LAYERS",
        default_value_t = MAX_DECODER_LAYERS as u8,
        value_parser = clap::value_parser!(u8).range(MIN_DECODER_LAYERS as i64..=MAX_DECODER_LAYERS as i64)
    )]
    layers: u8,

    /// Optional Rayon worker thread count for inference (defaults to available CPUs, capped at 8).
    #[arg(long, env = "QUICKWAH_THREADS")]
    threads: Option<NonZeroUsize>,

    /// Optional Home Assistant URL (`http://`, `https://`, `ws://`, or `wss://`).
    #[arg(long, env = "HA_URL")]
    ha_url: Option<String>,

    /// Optional Home Assistant long-lived access token (never logged).
    #[arg(long, env = "HA_TOKEN", hide_env_values = true)]
    ha_token: Option<String>,

    /// Interval in seconds between Home Assistant keyword refreshes.
    #[arg(long, env = "QUICKWAH_REFRESH_SECS", default_value_t = 3600)]
    ha_refresh_secs: u64,

    /// Optional comma-separated extra keywords to bias during beam search.
    #[arg(long, env = "QUICKWAH_EXTRA_KEYWORDS", value_delimiter = ',')]
    extra_keywords: Vec<String>,

    /// Maximum concurrent inference requests (defaults to 1 for low-power CPUs).
    #[arg(long, env = "QUICKWAH_MAX_CONCURRENT", default_value = "1")]
    max_concurrent: NonZeroUsize,

    /// Interim streaming decode cadence in milliseconds (must be >= 250).
    #[arg(
        long,
        env = "QUICKWAH_STREAM_INTERVAL_MS",
        default_value_t = DEFAULT_STREAM_INTERVAL_MS,
        value_parser = clap::value_parser!(u64).range(MIN_STREAM_INTERVAL_MS..)
    )]
    stream_interval_ms: u64,

    /// Disable Wyoming transcript streaming (reverts to batch-only `transcript` on `audio-stop`).
    #[arg(long = "no-streaming")]
    no_streaming: bool,

    /// Enable or disable Wyoming transcript streaming via environment variable (`true`/`false`).
    #[arg(
        long = "streaming",
        env = "QUICKWAH_STREAMING",
        default_value_t = true,
        action = clap::ArgAction::Set,
        value_parser = clap::builder::BoolishValueParser::new(),
        hide = true
    )]
    streaming: bool,

    /// Reuse cached encoder state on `audio-stop` when trailing audio is pure silence.
    #[arg(long, env = "QUICKWAH_REUSE_ENCODER_ON_SILENCE")]
    reuse_encoder_on_silence: bool,
}

impl Args {
    const fn streaming_enabled(&self) -> bool {
        self.streaming && !self.no_streaming
    }

    fn server_stream_config(&self) -> ServerStreamConfig {
        ServerStreamConfig {
            enabled: self.streaming_enabled(),
            engine: StreamConfig {
                step_interval_ms: self.stream_interval_ms,
                reuse_encoder_on_silence: self.reuse_encoder_on_silence,
                ..StreamConfig::default()
            },
        }
    }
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

    let bind_addr = parse_wyoming_uri(&args.uri)?;
    let stream_config = args.server_stream_config();
    let extra_keywords = clean_and_dedupe_keywords(args.extra_keywords);

    let ha_config = match (args.ha_url.as_deref(), args.ha_token) {
        (Some(url), Some(token)) if !token.trim().is_empty() => Some(HaSyncConfig::new(
            url,
            token,
            args.ha_refresh_secs,
            extra_keywords.clone(),
        )?),
        (Some(_), _) => {
            warn!("--ha-url set without --ha-token; Home Assistant keyword sync disabled");
            None
        }
        (None, Some(_)) => {
            warn!("--ha-token set without --ha-url; Home Assistant keyword sync disabled");
            None
        }
        (None, None) => None,
    };

    info!(
        uri = %args.uri,
        model = %args.model.display(),
        language = ?args.language,
        layers = args.layers,
        threads = num_threads,
        max_concurrent = args.max_concurrent,
        streaming = stream_config.enabled,
        stream_interval_ms = stream_config.engine.step_interval_ms,
        reuse_encoder_on_silence = stream_config.engine.reuse_encoder_on_silence,
        extra_keywords = extra_keywords.len(),
        ha_sync_enabled = ha_config.is_some(),
        ha_refresh_secs = args.ha_refresh_secs,
        "starting quickwah"
    );

    let model = Arc::new(
        WhistleModel::from_file(&args.model)
            .with_context(|| format!("failed to load model from {}", args.model.display()))?,
    );

    let initial_automaton = model.compile_keywords(&extra_keywords);
    let keywords = Arc::new(ArcSwap::from_pointee(initial_automaton));

    let max_concurrent = args.max_concurrent.get();
    let transcriber = Arc::new(WhistleTranscriber::new(Arc::clone(&model), max_concurrent));
    let state = Arc::new(
        ServerState::new(
            transcriber,
            args.language,
            usize::from(args.layers),
            Arc::clone(&keywords),
            max_concurrent,
        )
        .with_streaming(stream_config),
    );

    let listener = TcpListener::bind(&bind_addr)
        .await
        .with_context(|| format!("failed to bind Wyoming TCP listener on {bind_addr}"))?;
    let local_addr = listener.local_addr()?;
    info!(address = %local_addr, "Wyoming STT server listening");

    let (shutdown_tx, shutdown_rx) = watch::channel(false);

    let ha_task = ha_config.map(|cfg| {
        let compiler = Arc::clone(&model);
        let kw_swap = Arc::clone(&keywords);
        let rx = shutdown_rx.clone();
        tokio::spawn(async move {
            run_sync_loop(cfg, compiler, kw_swap, rx).await;
        })
    });

    let signal_tx = shutdown_tx.clone();
    tokio::spawn(async move {
        wait_for_shutdown_signal().await;
        let _ = signal_tx.send(true);
    });

    let server_res = run_server(listener, state, shutdown_rx).await;

    let _ = shutdown_tx.send(true);
    if let Some(handle) = ha_task {
        let _ = handle.await;
    }

    server_res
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
    fn cli_streaming_defaults_and_flags() {
        let defaults = Args::try_parse_from(["quickwah"]).unwrap();
        assert!(defaults.streaming_enabled());
        assert_eq!(defaults.stream_interval_ms, 1000);
        let cfg = defaults.server_stream_config();
        assert!(cfg.enabled);
        assert_eq!(cfg.engine.step_interval_ms, 1000);
        assert!(!cfg.engine.reuse_encoder_on_silence);

        let reuse = Args::try_parse_from(["quickwah", "--reuse-encoder-on-silence"]).unwrap();
        assert!(reuse.reuse_encoder_on_silence);
        assert!(reuse.server_stream_config().engine.reuse_encoder_on_silence);

        let cmd = <Args as clap::CommandFactory>::command();
        let reuse_arg = cmd
            .get_arguments()
            .find(|a| a.get_id() == "reuse_encoder_on_silence")
            .expect("reuse_encoder_on_silence arg must exist");
        assert_eq!(
            reuse_arg.get_env().and_then(|s| s.to_str()),
            Some("QUICKWAH_REUSE_ENCODER_ON_SILENCE")
        );

        let disabled = Args::try_parse_from(["quickwah", "--no-streaming"]).unwrap();
        assert!(!disabled.streaming_enabled());
        assert!(!disabled.server_stream_config().enabled);

        let custom_interval =
            Args::try_parse_from(["quickwah", "--stream-interval-ms", "250"]).unwrap();
        assert_eq!(custom_interval.stream_interval_ms, 250);

        let too_low = Args::try_parse_from(["quickwah", "--stream-interval-ms", "249"]);
        assert!(too_low.is_err());

        let streaming_false = Args::try_parse_from(["quickwah", "--streaming", "false"]).unwrap();
        assert!(!streaming_false.streaming_enabled());
    }

    #[test]
    fn resolve_thread_count_caps_default_and_honors_override() {
        assert_eq!(resolve_thread_count(None, 0), 1);
        assert_eq!(resolve_thread_count(None, 1), 1);
        assert_eq!(resolve_thread_count(None, 4), 4);
        assert_eq!(resolve_thread_count(None, 8), 8);
        assert_eq!(resolve_thread_count(None, 16), 8);
        assert_eq!(resolve_thread_count(None, 32), 8);

        assert_eq!(resolve_thread_count(NonZeroUsize::new(1), 16), 1);
        assert_eq!(resolve_thread_count(NonZeroUsize::new(5), 32), 5);
        assert_eq!(resolve_thread_count(NonZeroUsize::new(16), 32), 16);
    }
}
