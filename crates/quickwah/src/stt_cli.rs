//! Standalone Wyoming STT CLI (`quickwah-stt`).

use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use arc_swap::ArcSwap;
use clap::Parser;
use tokio::net::TcpListener;
use tokio::sync::watch;
use tracing::{info, warn};
use whistle_engine::{
    Language, MAX_DECODER_LAYERS, MIN_DECODER_LAYERS, StreamConfig, WhistleModel,
};

use crate::ha_keywords::{HaSyncConfig, clean_and_dedupe_keywords, run_sync_loop};
use crate::runtime::{init_rayon, init_tracing, wait_for_shutdown_signal};
use crate::wyoming::{
    ServerState, ServerStreamConfig, WhistleTranscriber, parse_wyoming_uri, run_server,
};

/// Minimum allowed interim streaming decode interval in milliseconds.
pub const MIN_STREAM_INTERVAL_MS: u64 = 250;

/// Default interim streaming decode interval in milliseconds.
pub const DEFAULT_STREAM_INTERVAL_MS: u64 = 1000;

/// Pure-Rust Wyoming STT server powered by Cactus Whistle.
#[derive(Parser, Debug)]
#[command(name = "quickwah-stt", version, about)]
pub struct SttArgs {
    /// Wyoming server bind URI (e.g. `tcp://0.0.0.0:10300`).
    #[arg(long, env = "QUICKWAH_STT_URI", default_value = "tcp://0.0.0.0:10300")]
    pub uri: String,

    /// Path to the `whistle.cact` model weights file.
    #[arg(
        long,
        env = "QUICKWAH_STT_MODEL_PATH",
        default_value = "/models/whistle.cact"
    )]
    pub model_path: PathBuf,

    /// Optional forced ISO 639-1 language (`en|de|fr|es|it|nl|pl`) to skip language-ID latency.
    #[arg(long, env = "QUICKWAH_STT_LANGUAGE")]
    pub language: Option<Language>,

    /// Number of decoder layers to execute (`2..=8`).
    #[arg(
        long,
        env = "QUICKWAH_STT_LAYERS",
        default_value_t = MAX_DECODER_LAYERS as u8,
        value_parser = clap::value_parser!(u8).range(MIN_DECODER_LAYERS as i64..=MAX_DECODER_LAYERS as i64)
    )]
    pub layers: u8,

    /// Optional Rayon worker thread count for inference (defaults to available CPUs, capped at 8).
    #[arg(long, env = "QUICKWAH_THREADS")]
    pub threads: Option<NonZeroUsize>,

    /// Optional Home Assistant URL (`http://`, `https://`, `ws://`, or `wss://`).
    #[arg(long, env = "QUICKWAH_HA_URL")]
    pub ha_url: Option<String>,

    /// Optional Home Assistant long-lived access token (never logged).
    #[arg(long, env = "QUICKWAH_HA_TOKEN", hide_env_values = true)]
    pub ha_token: Option<String>,

    /// Interval in seconds between Home Assistant keyword refreshes.
    #[arg(long, env = "QUICKWAH_HA_REFRESH_SECS", default_value_t = 3600)]
    pub ha_refresh_secs: u64,

    /// Optional comma-separated extra keywords to bias during beam search.
    #[arg(long, env = "QUICKWAH_STT_EXTRA_KEYWORDS", value_delimiter = ',')]
    pub extra_keywords: Vec<String>,

    /// Maximum concurrent inference requests (defaults to 1 for low-power CPUs).
    #[arg(long, env = "QUICKWAH_STT_MAX_CONCURRENT", default_value = "1")]
    pub max_concurrent: NonZeroUsize,

    /// Interim streaming decode cadence in milliseconds (must be >= 250).
    #[arg(
        long,
        env = "QUICKWAH_STT_STREAM_INTERVAL_MS",
        default_value_t = DEFAULT_STREAM_INTERVAL_MS,
        value_parser = clap::value_parser!(u64).range(MIN_STREAM_INTERVAL_MS..)
    )]
    pub stream_interval_ms: u64,

    /// Disable Wyoming transcript streaming (reverts to batch-only `transcript` on `audio-stop`).
    #[arg(long = "no-streaming")]
    pub no_streaming: bool,

    /// Enable or disable Wyoming transcript streaming via environment variable (`true`/`false`).
    #[arg(
        long = "streaming",
        env = "QUICKWAH_STT_STREAMING",
        default_value_t = true,
        action = clap::ArgAction::Set,
        value_parser = clap::builder::BoolishValueParser::new(),
        hide = true
    )]
    pub streaming: bool,

    /// Reuse cached encoder state on `audio-stop` when trailing audio is pure silence.
    #[arg(long, env = "QUICKWAH_STT_REUSE_ENCODER_ON_SILENCE")]
    pub reuse_encoder_on_silence: bool,
}

impl SttArgs {
    /// Returns whether Wyoming transcript streaming is enabled.
    #[must_use]
    pub const fn streaming_enabled(&self) -> bool {
        self.streaming && !self.no_streaming
    }

    /// Builds the Wyoming server streaming configuration from CLI flags.
    #[must_use]
    pub fn server_stream_config(&self) -> ServerStreamConfig {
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

/// Runs the standalone Wyoming STT server (`quickwah-stt`).
pub async fn run() -> Result<()> {
    let args = SttArgs::parse();

    init_tracing();
    let num_threads = init_rayon(args.threads)?;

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
        model_path = %args.model_path.display(),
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
        "starting quickwah-stt"
    );

    let model = Arc::new(
        WhistleModel::from_file(&args.model_path)
            .with_context(|| format!("failed to load model from {}", args.model_path.display()))?,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_streaming_defaults_and_flags() {
        let defaults = SttArgs::try_parse_from(["quickwah"]).unwrap();
        assert!(defaults.streaming_enabled());
        assert_eq!(defaults.stream_interval_ms, 1000);
        let cfg = defaults.server_stream_config();
        assert!(cfg.enabled);
        assert_eq!(cfg.engine.step_interval_ms, 1000);
        assert!(!cfg.engine.reuse_encoder_on_silence);

        let reuse = SttArgs::try_parse_from(["quickwah", "--reuse-encoder-on-silence"]).unwrap();
        assert!(reuse.reuse_encoder_on_silence);
        assert!(reuse.server_stream_config().engine.reuse_encoder_on_silence);

        let cmd = <SttArgs as clap::CommandFactory>::command();
        let expected_envs = [
            ("uri", "QUICKWAH_STT_URI"),
            ("model_path", "QUICKWAH_STT_MODEL_PATH"),
            ("language", "QUICKWAH_STT_LANGUAGE"),
            ("layers", "QUICKWAH_STT_LAYERS"),
            ("threads", "QUICKWAH_THREADS"),
            ("ha_url", "QUICKWAH_HA_URL"),
            ("ha_token", "QUICKWAH_HA_TOKEN"),
            ("ha_refresh_secs", "QUICKWAH_HA_REFRESH_SECS"),
            ("extra_keywords", "QUICKWAH_STT_EXTRA_KEYWORDS"),
            ("max_concurrent", "QUICKWAH_STT_MAX_CONCURRENT"),
            ("stream_interval_ms", "QUICKWAH_STT_STREAM_INTERVAL_MS"),
            ("streaming", "QUICKWAH_STT_STREAMING"),
            (
                "reuse_encoder_on_silence",
                "QUICKWAH_STT_REUSE_ENCODER_ON_SILENCE",
            ),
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

        let disabled = SttArgs::try_parse_from(["quickwah", "--no-streaming"]).unwrap();
        assert!(!disabled.streaming_enabled());
        assert!(!disabled.server_stream_config().enabled);

        let custom_interval =
            SttArgs::try_parse_from(["quickwah", "--stream-interval-ms", "250"]).unwrap();
        assert_eq!(custom_interval.stream_interval_ms, 250);

        let too_low = SttArgs::try_parse_from(["quickwah", "--stream-interval-ms", "249"]);
        assert!(too_low.is_err());

        let streaming_false =
            SttArgs::try_parse_from(["quickwah", "--streaming", "false"]).unwrap();
        assert!(!streaming_false.streaming_enabled());
    }
}
