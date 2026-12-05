//! Wyoming Protocol speech-to-text server backed by `whistle-engine`.

use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;
use tracing::info;
use tracing_subscriber::EnvFilter;
use whistle_engine::{Language, MAX_DECODER_LAYERS, MIN_DECODER_LAYERS, WhistleModel};

/// Pure-Rust Wyoming STT server powered by Cactus Whistle.
#[derive(Debug, Parser)]
#[command(name = "wyoming-whistle", version, about)]
struct Args {
    /// Wyoming server bind URI (e.g. `tcp://0.0.0.0:10300`).
    #[arg(long, env = "WHISTLE_URI", default_value = "tcp://0.0.0.0:10300")]
    uri: String,

    /// Path to the `whistle.cact` model weights file.
    #[arg(long, env = "WHISTLE_MODEL", default_value = "/models/whistle.cact")]
    model: PathBuf,

    /// Default ISO 639-1 language code (`en`, `de`, `fr`, `es`, `it`, `nl`, `pl`).
    #[arg(long, env = "WHISTLE_LANGUAGE")]
    language: Option<Language>,

    /// Number of decoder layers to execute (`2..=8`).
    #[arg(
        long,
        env = "WHISTLE_LAYERS",
        default_value_t = MAX_DECODER_LAYERS as u8,
        value_parser = clap::value_parser!(u8).range(MIN_DECODER_LAYERS as i64..=MAX_DECODER_LAYERS as i64)
    )]
    layers: u8,

    /// Number of worker threads for inference (defaults to available parallelism).
    #[arg(long, env = "WHISTLE_THREADS")]
    threads: Option<usize>,

    /// Comma-separated extra keywords to bias during beam search.
    #[arg(long, env = "WHISTLE_EXTRA_KEYWORDS", value_delimiter = ',')]
    extra_keywords: Vec<String>,

    /// Optional Home Assistant base URL for entity keyword syncing.
    #[arg(long, env = "HA_URL")]
    ha_url: Option<String>,

    /// Optional Home Assistant long-lived access token.
    #[arg(long, env = "HA_TOKEN")]
    ha_token: Option<String>,

    /// Interval in seconds between Home Assistant entity keyword syncs.
    #[arg(long, env = "HA_SYNC_INTERVAL", default_value_t = 300)]
    ha_sync_interval: u64,

    /// Log level filter (`error`, `warn`, `info`, `debug`, `trace`).
    #[arg(long, env = "WHISTLE_LOG_LEVEL", default_value = "info")]
    log_level: String,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();

    let env_filter =
        EnvFilter::try_new(&args.log_level).unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt().with_env_filter(env_filter).init();

    info!(
        uri = %args.uri,
        model = %args.model.display(),
        language = ?args.language,
        layers = args.layers,
        threads = ?args.threads,
        extra_keywords = args.extra_keywords.len(),
        ha_sync_enabled = args.ha_url.is_some() && args.ha_token.is_some(),
        ha_sync_interval = args.ha_sync_interval,
        "starting wyoming-whistle"
    );

    let _model = WhistleModel::from_file(&args.model)?;

    Ok(())
}
