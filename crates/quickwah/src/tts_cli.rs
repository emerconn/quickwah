//! Standalone Wyoming TTS CLI (`quickwah-tts`) and shared TTS CLI options.

use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use clap::{Args, Parser};
use quickwah_tts::{
    DEFAULT_CHUNK_SAMPLES, DEFAULT_MAX_CONCURRENT, DEFAULT_MODEL_DIR, DEFAULT_SPEED,
    DEFAULT_WYOMING_URI, ServerConfig, ServerState, run_server,
};
use tokio::net::TcpListener;
use tokio::sync::watch;
use tracing::info;
use tts_engine::TtsEngine;
use wyoming::parse_wyoming_uri;

use crate::runtime::{ThreadArgs, init_rayon, init_tracing, wait_for_shutdown_signal};

/// Validates that a speed multiplier is finite and strictly positive.
pub fn parse_speed(raw: &str) -> std::result::Result<f32, String> {
    let value: f32 = raw
        .parse()
        .map_err(|err| format!("invalid speed '{raw}': {err}"))?;
    if !value.is_finite() || value <= 0.0 {
        return Err(format!("speed must be positive and finite, got {value}"));
    }
    Ok(value)
}

/// Shared TTS CLI options used by both `quickwah-tts` and `quickwah`.
#[derive(Args, Debug, Clone)]
pub struct TtsOptions {
    /// Wyoming TTS server bind URI (e.g. `tcp://0.0.0.0:10200`).
    #[arg(long, env = "QUICKWAH_TTS_URI", default_value = DEFAULT_WYOMING_URI)]
    pub tts_uri: String,

    /// Directory containing `KittenTTS` 2 model artifacts (`config.json`, `vocab.json`, `voices_en.npz`, `.safetensors`).
    #[arg(long, env = "QUICKWAH_TTS_MODEL_DIR", default_value = DEFAULT_MODEL_DIR)]
    pub tts_model_dir: PathBuf,

    /// Optional default TTS voice name or key when a request omits a voice.
    #[arg(long, env = "QUICKWAH_TTS_VOICE")]
    pub tts_voice: Option<String>,

    /// Default TTS speech speed multiplier (`> 0.0`, default `1.0`).
    #[arg(
        long,
        env = "QUICKWAH_TTS_SPEED",
        default_value_t = DEFAULT_SPEED,
        value_parser = parse_speed
    )]
    pub tts_speed: f32,

    /// Number of mono PCM samples per streamed TTS `audio-chunk` event (default `2400` = 100 ms @ 24 kHz).
    #[arg(long, env = "QUICKWAH_TTS_CHUNK_SAMPLES", default_value_t = NonZeroUsize::new(DEFAULT_CHUNK_SAMPLES).expect("non-zero default chunk samples"))]
    pub tts_chunk_samples: NonZeroUsize,

    /// Maximum concurrent TTS synthesis requests (default `2`).
    #[arg(long, env = "QUICKWAH_TTS_MAX_CONCURRENT", default_value_t = NonZeroUsize::new(DEFAULT_MAX_CONCURRENT).expect("non-zero default max concurrent"))]
    pub tts_max_concurrent: NonZeroUsize,
}

/// Pure-Rust Wyoming TTS server powered by `KittenTTS` 2.
#[derive(Parser, Debug)]
#[command(name = "quickwah-tts", version, about)]
pub struct TtsArgs {
    #[command(flatten)]
    pub threads: ThreadArgs,

    #[command(flatten)]
    pub tts: TtsOptions,
}

/// Runs the standalone Wyoming TTS server (`quickwah-tts`).
pub async fn run() -> Result<()> {
    let args = TtsArgs::parse();

    init_tracing();
    let num_threads = init_rayon(args.threads.threads)?;

    let bind_addr = parse_wyoming_uri(&args.tts.tts_uri)?;

    info!(
        tts_uri = %args.tts.tts_uri,
        tts_model_dir = %args.tts.tts_model_dir.display(),
        tts_voice = ?args.tts.tts_voice,
        tts_speed = args.tts.tts_speed,
        tts_chunk_samples = args.tts.tts_chunk_samples,
        tts_max_concurrent = args.tts.tts_max_concurrent,
        threads = num_threads,
        "starting quickwah-tts"
    );

    let engine = Arc::new(
        TtsEngine::load_from_dir(&args.tts.tts_model_dir).with_context(|| {
            format!(
                "failed to load KittenTTS 2 model from {}",
                args.tts.tts_model_dir.display()
            )
        })?,
    );

    let resolved_default_voice = match args.tts.tts_voice.as_deref() {
        Some(v) if !v.trim().is_empty() => {
            let key = engine
                .resolve_voice_key(Some(v))
                .with_context(|| format!("configured default voice '{v}' is not available"))?;
            Some(key.to_owned())
        }
        _ => None,
    };

    if !args.tts.tts_speed.is_finite() || args.tts.tts_speed <= 0.0 {
        bail!(
            "speed must be positive and finite, got {}",
            args.tts.tts_speed
        );
    }

    info!(
        model = %engine.model_name(),
        sample_rate = engine.sample_rate(),
        voices = engine.available_voices().len(),
        default_voice = %resolved_default_voice.as_deref().unwrap_or_else(|| engine.default_voice()),
        "loaded KittenTTS 2 engine"
    );

    let state = Arc::new(ServerState::new(
        engine,
        ServerConfig {
            default_voice: resolved_default_voice,
            speed: args.tts.tts_speed,
            chunk_samples: args.tts.tts_chunk_samples.get(),
            max_concurrent: args.tts.tts_max_concurrent.get(),
        },
    ));

    let listener = TcpListener::bind(&bind_addr)
        .await
        .with_context(|| format!("failed to bind Wyoming TCP listener on {bind_addr}"))?;
    let local_addr = listener.local_addr()?;
    info!(address = %local_addr, "Wyoming TTS server listening");

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let signal_tx = shutdown_tx.clone();
    tokio::spawn(async move {
        wait_for_shutdown_signal().await;
        let _ = signal_tx.send(true);
    });

    let server_res = run_server(listener, state, shutdown_rx).await;
    let _ = shutdown_tx.send(true);
    server_res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_defaults_and_env_bindings() {
        let defaults = TtsArgs::try_parse_from(["quickwah-tts"]).unwrap();
        assert_eq!(defaults.tts.tts_uri, "tcp://0.0.0.0:10200");
        assert_eq!(
            defaults.tts.tts_model_dir,
            PathBuf::from("/models/kitten-tts")
        );
        assert!(defaults.tts.tts_voice.is_none());
        assert!((defaults.tts.tts_speed - 1.0).abs() < f32::EPSILON);
        assert_eq!(defaults.tts.tts_chunk_samples.get(), 2_400);
        assert_eq!(defaults.tts.tts_max_concurrent.get(), 2);
        assert!(defaults.threads.threads.is_none());

        let custom = TtsArgs::try_parse_from([
            "quickwah-tts",
            "--tts-uri",
            "tcp://127.0.0.1:10250",
            "--tts-model-dir",
            "/tmp/kitten_ref/pico",
            "--tts-voice",
            "eleanor",
            "--tts-speed",
            "1.15",
            "--tts-chunk-samples",
            "1200",
            "--tts-max-concurrent",
            "4",
            "--threads",
            "2",
        ])
        .unwrap();
        assert_eq!(custom.tts.tts_uri, "tcp://127.0.0.1:10250");
        assert_eq!(
            custom.tts.tts_model_dir,
            PathBuf::from("/tmp/kitten_ref/pico")
        );
        assert_eq!(custom.tts.tts_voice.as_deref(), Some("eleanor"));
        assert!((custom.tts.tts_speed - 1.15).abs() < 1e-6);
        assert_eq!(custom.tts.tts_chunk_samples.get(), 1_200);
        assert_eq!(custom.tts.tts_max_concurrent.get(), 4);
        assert_eq!(custom.threads.threads.map(NonZeroUsize::get), Some(2));

        // Legacy unprefixed flags are rejected in favor of unified --tts-* flags.
        assert!(
            TtsArgs::try_parse_from(["quickwah-tts", "--uri", "tcp://127.0.0.1:10250"]).is_err()
        );
        assert!(TtsArgs::try_parse_from(["quickwah-tts", "--voice", "eleanor"]).is_err());

        // Reject invalid speed and zero counts.
        assert!(TtsArgs::try_parse_from(["quickwah-tts", "--tts-speed", "0"]).is_err());
        assert!(TtsArgs::try_parse_from(["quickwah-tts", "--tts-speed", "-1.0"]).is_err());
        assert!(TtsArgs::try_parse_from(["quickwah-tts", "--tts-speed", "NaN"]).is_err());
        assert!(TtsArgs::try_parse_from(["quickwah-tts", "--tts-chunk-samples", "0"]).is_err());
        assert!(TtsArgs::try_parse_from(["quickwah-tts", "--tts-max-concurrent", "0"]).is_err());
        assert!(TtsArgs::try_parse_from(["quickwah-tts", "--threads", "0"]).is_err());

        // Verify flag and env var names.
        let cmd = <TtsArgs as clap::CommandFactory>::command();
        let expected_args = [
            ("tts_uri", "tts-uri", "QUICKWAH_TTS_URI"),
            ("tts_model_dir", "tts-model-dir", "QUICKWAH_TTS_MODEL_DIR"),
            ("tts_voice", "tts-voice", "QUICKWAH_TTS_VOICE"),
            ("tts_speed", "tts-speed", "QUICKWAH_TTS_SPEED"),
            (
                "tts_chunk_samples",
                "tts-chunk-samples",
                "QUICKWAH_TTS_CHUNK_SAMPLES",
            ),
            (
                "tts_max_concurrent",
                "tts-max-concurrent",
                "QUICKWAH_TTS_MAX_CONCURRENT",
            ),
            ("threads", "threads", "QUICKWAH_THREADS"),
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
