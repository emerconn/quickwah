//! Standalone Wyoming STT CLI (`quickwah-stt`) and shared STT CLI options.

use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use arc_swap::ArcSwap;
use clap::{Args, Parser};
use quickwah_stt::{
    HaSyncConfig, ServerState, ServerStreamConfig, WhistleTranscriber, clean_and_dedupe_keywords,
    run_server, run_sync_loop,
};
use tokio::net::TcpListener;
use tokio::sync::watch;
use tracing::{info, warn};
use whistle_engine::{
    Language, MAX_DECODER_LAYERS, MIN_DECODER_LAYERS, StreamConfig, WhistleModel,
};
use wyoming::parse_wyoming_uri;

use crate::runtime::{HaArgs, ThreadArgs, init_rayon, init_tracing, wait_for_shutdown_signal};

/// Default Wyoming STT bind URI.
pub const DEFAULT_STT_URI: &str = "tcp://0.0.0.0:10300";

/// Minimum allowed interim streaming decode interval in milliseconds.
pub const MIN_STREAM_INTERVAL_MS: u64 = 250;

/// Default interim streaming decode interval in milliseconds.
pub const DEFAULT_STREAM_INTERVAL_MS: u64 = 1000;

/// Shared STT CLI options used by both `quickwah-stt` and `quickwah`.
#[derive(Args, Debug, Clone)]
pub struct SttOptions {
    /// Wyoming STT server bind URI (e.g. `tcp://0.0.0.0:10300`).
    #[arg(long, env = "QUICKWAH_STT_URI", default_value = DEFAULT_STT_URI)]
    pub stt_uri: String,

    /// Path to the `whistle.cact` model weights file.
    #[arg(
        long,
        env = "QUICKWAH_STT_MODEL_PATH",
        default_value = "/models/whistle.cact"
    )]
    pub stt_model_path: PathBuf,

    /// Optional forced ISO 639-1 language (`en|de|fr|es|it|nl|pl`) to skip language-ID latency.
    #[arg(long, env = "QUICKWAH_STT_LANGUAGE")]
    pub stt_language: Option<Language>,

    /// Number of Whistle decoder layers to execute (`2..=8`).
    #[arg(
        long,
        env = "QUICKWAH_STT_LAYERS",
        default_value_t = MAX_DECODER_LAYERS as u8,
        value_parser = clap::value_parser!(u8).range(MIN_DECODER_LAYERS as i64..=MAX_DECODER_LAYERS as i64)
    )]
    pub stt_layers: u8,

    /// Optional comma-separated extra keywords to bias during STT beam search.
    #[arg(long, env = "QUICKWAH_STT_EXTRA_KEYWORDS", value_delimiter = ',')]
    pub stt_extra_keywords: Vec<String>,

    /// Maximum concurrent STT inference requests (defaults to 1 for low-power CPUs).
    #[arg(long, env = "QUICKWAH_STT_MAX_CONCURRENT", default_value = "1")]
    pub stt_max_concurrent: NonZeroUsize,

    /// Interim STT streaming decode cadence in milliseconds (must be >= 250).
    #[arg(
        long,
        env = "QUICKWAH_STT_STREAM_INTERVAL_MS",
        default_value_t = DEFAULT_STREAM_INTERVAL_MS,
        value_parser = clap::value_parser!(u64).range(MIN_STREAM_INTERVAL_MS..)
    )]
    pub stt_stream_interval_ms: u64,

    /// Disable Wyoming transcript streaming (reverts to batch-only `transcript` on `audio-stop`).
    #[arg(long = "stt-no-streaming")]
    pub stt_no_streaming: bool,

    /// Enable or disable Wyoming transcript streaming via environment variable (`true`/`false`).
    #[arg(
        long = "stt-streaming",
        env = "QUICKWAH_STT_STREAMING",
        default_value_t = true,
        action = clap::ArgAction::Set,
        value_parser = clap::builder::BoolishValueParser::new(),
        hide = true
    )]
    pub stt_streaming: bool,

    /// Reuse cached STT encoder state on `audio-stop` when trailing audio is pure silence.
    #[arg(long, env = "QUICKWAH_STT_REUSE_ENCODER_ON_SILENCE")]
    pub stt_reuse_encoder_on_silence: bool,
}

impl SttOptions {
    /// Returns whether Wyoming transcript streaming is enabled.
    #[must_use]
    pub const fn streaming_enabled(&self) -> bool {
        self.stt_streaming && !self.stt_no_streaming
    }

    /// Builds the Wyoming STT server streaming configuration from CLI flags.
    #[must_use]
    pub fn server_stream_config(&self) -> ServerStreamConfig {
        ServerStreamConfig {
            enabled: self.streaming_enabled(),
            engine: StreamConfig {
                step_interval_ms: self.stt_stream_interval_ms,
                reuse_encoder_on_silence: self.stt_reuse_encoder_on_silence,
                ..StreamConfig::default()
            },
        }
    }
}

/// Pure-Rust Wyoming STT server powered by Cactus Whistle.
#[derive(Parser, Debug)]
#[command(name = "quickwah-stt", version, about)]
pub struct SttArgs {
    #[command(flatten)]
    pub threads: ThreadArgs,

    #[command(flatten)]
    pub ha: HaArgs,

    #[command(flatten)]
    pub stt: SttOptions,
}

/// Runs the standalone Wyoming STT server (`quickwah-stt`).
pub async fn run() -> Result<()> {
    let args = SttArgs::parse();

    init_tracing();
    let num_threads = init_rayon(args.threads.threads)?;

    let bind_addr = parse_wyoming_uri(&args.stt.stt_uri)?;
    let stream_config = args.stt.server_stream_config();
    let extra_keywords = clean_and_dedupe_keywords(args.stt.stt_extra_keywords);

    let ha_config = match (args.ha.ha_url.as_deref(), args.ha.ha_token) {
        (Some(url), Some(token)) if !token.trim().is_empty() => Some(HaSyncConfig::new(
            url,
            token,
            args.ha.ha_refresh_secs,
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
        stt_uri = %args.stt.stt_uri,
        stt_model_path = %args.stt.stt_model_path.display(),
        stt_language = ?args.stt.stt_language,
        stt_layers = args.stt.stt_layers,
        threads = num_threads,
        stt_max_concurrent = args.stt.stt_max_concurrent,
        stt_streaming = stream_config.enabled,
        stt_stream_interval_ms = stream_config.engine.step_interval_ms,
        stt_reuse_encoder_on_silence = stream_config.engine.reuse_encoder_on_silence,
        stt_extra_keywords = extra_keywords.len(),
        ha_sync_enabled = ha_config.is_some(),
        ha_refresh_secs = args.ha.ha_refresh_secs,
        "starting quickwah-stt"
    );

    let model = Arc::new(
        WhistleModel::from_file(&args.stt.stt_model_path).with_context(|| {
            format!(
                "failed to load model from {}",
                args.stt.stt_model_path.display()
            )
        })?,
    );

    let initial_automaton = model.compile_keywords(&extra_keywords);
    let keywords = Arc::new(ArcSwap::from_pointee(initial_automaton));

    let max_concurrent = args.stt.stt_max_concurrent.get();
    let transcriber = Arc::new(WhistleTranscriber::new(Arc::clone(&model), max_concurrent));
    let state = Arc::new(
        ServerState::new(
            transcriber,
            args.stt.stt_language,
            usize::from(args.stt.stt_layers),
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
        let defaults = SttArgs::try_parse_from(["quickwah-stt"]).unwrap();
        assert_eq!(defaults.stt.stt_uri, DEFAULT_STT_URI);
        assert_eq!(
            defaults.stt.stt_model_path,
            PathBuf::from("/models/whistle.cact")
        );
        assert!(defaults.stt.streaming_enabled());
        assert_eq!(defaults.stt.stt_stream_interval_ms, 1000);
        let cfg = defaults.stt.server_stream_config();
        assert!(cfg.enabled);
        assert_eq!(cfg.engine.step_interval_ms, 1000);
        assert!(!cfg.engine.reuse_encoder_on_silence);

        let reuse =
            SttArgs::try_parse_from(["quickwah-stt", "--stt-reuse-encoder-on-silence"]).unwrap();
        assert!(reuse.stt.stt_reuse_encoder_on_silence);
        assert!(
            reuse
                .stt
                .server_stream_config()
                .engine
                .reuse_encoder_on_silence
        );

        let cmd = <SttArgs as clap::CommandFactory>::command();
        let expected_args = [
            ("stt_uri", "stt-uri", "QUICKWAH_STT_URI"),
            (
                "stt_model_path",
                "stt-model-path",
                "QUICKWAH_STT_MODEL_PATH",
            ),
            ("stt_language", "stt-language", "QUICKWAH_STT_LANGUAGE"),
            ("stt_layers", "stt-layers", "QUICKWAH_STT_LAYERS"),
            ("threads", "threads", "QUICKWAH_THREADS"),
            ("ha_url", "ha-url", "QUICKWAH_HA_URL"),
            ("ha_token", "ha-token", "QUICKWAH_HA_TOKEN"),
            (
                "ha_refresh_secs",
                "ha-refresh-secs",
                "QUICKWAH_HA_REFRESH_SECS",
            ),
            (
                "stt_extra_keywords",
                "stt-extra-keywords",
                "QUICKWAH_STT_EXTRA_KEYWORDS",
            ),
            (
                "stt_max_concurrent",
                "stt-max-concurrent",
                "QUICKWAH_STT_MAX_CONCURRENT",
            ),
            (
                "stt_stream_interval_ms",
                "stt-stream-interval-ms",
                "QUICKWAH_STT_STREAM_INTERVAL_MS",
            ),
            ("stt_streaming", "stt-streaming", "QUICKWAH_STT_STREAMING"),
            (
                "stt_reuse_encoder_on_silence",
                "stt-reuse-encoder-on-silence",
                "QUICKWAH_STT_REUSE_ENCODER_ON_SILENCE",
            ),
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

        // Legacy unprefixed flags are rejected in favor of unified --stt-* flags.
        assert!(
            SttArgs::try_parse_from(["quickwah-stt", "--uri", "tcp://127.0.0.1:10300"]).is_err()
        );
        assert!(SttArgs::try_parse_from(["quickwah-stt", "--no-streaming"]).is_err());

        let disabled = SttArgs::try_parse_from(["quickwah-stt", "--stt-no-streaming"]).unwrap();
        assert!(!disabled.stt.streaming_enabled());
        assert!(!disabled.stt.server_stream_config().enabled);

        let custom_interval =
            SttArgs::try_parse_from(["quickwah-stt", "--stt-stream-interval-ms", "250"]).unwrap();
        assert_eq!(custom_interval.stt.stt_stream_interval_ms, 250);

        let too_low = SttArgs::try_parse_from(["quickwah-stt", "--stt-stream-interval-ms", "249"]);
        assert!(too_low.is_err());

        let streaming_false =
            SttArgs::try_parse_from(["quickwah-stt", "--stt-streaming", "false"]).unwrap();
        assert!(!streaming_false.stt.streaming_enabled());
    }
}
