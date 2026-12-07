//! Pure-Rust Wyoming Protocol text-to-speech server binary (`quickwah-tts`).

use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use clap::Parser;
use quickwah_tts::{
    DEFAULT_CHUNK_SAMPLES, DEFAULT_MAX_CONCURRENT, DEFAULT_MODEL_DIR, DEFAULT_SPEED,
    DEFAULT_WYOMING_URI, ServerConfig, ServerState, run_server,
};
use tokio::net::TcpListener;
use tokio::sync::watch;
use tracing::info;
use tracing_subscriber::EnvFilter;
use tts_engine::TtsEngine;
use wyoming::{parse_wyoming_uri, wait_for_shutdown_signal};

/// Maximum default Rayon worker threads when `--threads` / `TTS_THREADS` is unset.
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

/// Validates that a speed multiplier is finite and strictly positive.
fn parse_speed(raw: &str) -> std::result::Result<f32, String> {
    let value: f32 = raw
        .parse()
        .map_err(|err| format!("invalid speed '{raw}': {err}"))?;
    if !value.is_finite() || value <= 0.0 {
        return Err(format!("speed must be positive and finite, got {value}"));
    }
    Ok(value)
}

/// Pure-Rust Wyoming TTS server powered by `KittenTTS` 2.
#[derive(Parser)]
#[command(name = "quickwah-tts", version, about)]
struct Args {
    /// Wyoming server bind URI (e.g. `tcp://0.0.0.0:10200`).
    #[arg(long, env = "WYOMING_URI", default_value = DEFAULT_WYOMING_URI)]
    uri: String,

    /// Directory containing `KittenTTS` 2 model artifacts (`config.json`, `vocab.json`, `voices_en.npz`, `.safetensors`).
    #[arg(long, env = "TTS_MODEL_DIR", default_value = DEFAULT_MODEL_DIR)]
    model_dir: PathBuf,

    /// Optional default voice name or key when a request omits a voice.
    #[arg(long, env = "TTS_VOICE")]
    voice: Option<String>,

    /// Default speech speed multiplier (`> 0.0`, default `1.0`).
    #[arg(
        long,
        env = "TTS_SPEED",
        default_value_t = DEFAULT_SPEED,
        value_parser = parse_speed
    )]
    speed: f32,

    /// Number of mono PCM samples per streamed `audio-chunk` event (default `2400` = 100 ms @ 24 kHz).
    #[arg(long, env = "TTS_CHUNK_SAMPLES", default_value_t = NonZeroUsize::new(DEFAULT_CHUNK_SAMPLES).expect("non-zero default chunk samples"))]
    chunk_samples: NonZeroUsize,

    /// Maximum concurrent synthesis requests (default `2`).
    #[arg(long, env = "TTS_MAX_CONCURRENT", default_value_t = NonZeroUsize::new(DEFAULT_MAX_CONCURRENT).expect("non-zero default max concurrent"))]
    max_concurrent: NonZeroUsize,

    /// Optional Rayon worker thread count for inference (defaults to available CPUs, capped at 8).
    #[arg(long, env = "TTS_THREADS")]
    threads: Option<NonZeroUsize>,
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

    info!(
        uri = %args.uri,
        model_dir = %args.model_dir.display(),
        voice = ?args.voice,
        speed = args.speed,
        chunk_samples = args.chunk_samples,
        max_concurrent = args.max_concurrent,
        threads = num_threads,
        "starting quickwah-tts"
    );

    let engine = Arc::new(TtsEngine::load_from_dir(&args.model_dir).with_context(|| {
        format!(
            "failed to load KittenTTS 2 model from {}",
            args.model_dir.display()
        )
    })?);

    let resolved_default_voice = match args.voice.as_deref() {
        Some(v) if !v.trim().is_empty() => {
            let key = engine
                .resolve_voice_key(Some(v))
                .with_context(|| format!("configured default voice '{v}' is not available"))?;
            Some(key.to_owned())
        }
        _ => None,
    };

    if !args.speed.is_finite() || args.speed <= 0.0 {
        bail!("speed must be positive and finite, got {}", args.speed);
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
            speed: args.speed,
            chunk_samples: args.chunk_samples.get(),
            max_concurrent: args.max_concurrent.get(),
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
        let defaults = Args::try_parse_from(["quickwah-tts"]).unwrap();
        assert_eq!(defaults.uri, "tcp://0.0.0.0:10200");
        assert_eq!(defaults.model_dir, PathBuf::from("/models/kitten-tts"));
        assert!(defaults.voice.is_none());
        assert!((defaults.speed - 1.0).abs() < f32::EPSILON);
        assert_eq!(defaults.chunk_samples.get(), 2_400);
        assert_eq!(defaults.max_concurrent.get(), 2);
        assert!(defaults.threads.is_none());

        let custom = Args::try_parse_from([
            "quickwah-tts",
            "--uri",
            "tcp://127.0.0.1:10250",
            "--model-dir",
            "/tmp/kitten_ref/pico",
            "--voice",
            "eleanor",
            "--speed",
            "1.15",
            "--chunk-samples",
            "1200",
            "--max-concurrent",
            "4",
            "--threads",
            "2",
        ])
        .unwrap();
        assert_eq!(custom.uri, "tcp://127.0.0.1:10250");
        assert_eq!(custom.model_dir, PathBuf::from("/tmp/kitten_ref/pico"));
        assert_eq!(custom.voice.as_deref(), Some("eleanor"));
        assert!((custom.speed - 1.15).abs() < 1e-6);
        assert_eq!(custom.chunk_samples.get(), 1_200);
        assert_eq!(custom.max_concurrent.get(), 4);
        assert_eq!(custom.threads.map(NonZeroUsize::get), Some(2));

        // Reject invalid speed and zero counts.
        assert!(Args::try_parse_from(["quickwah-tts", "--speed", "0"]).is_err());
        assert!(Args::try_parse_from(["quickwah-tts", "--speed", "-1.0"]).is_err());
        assert!(Args::try_parse_from(["quickwah-tts", "--speed", "NaN"]).is_err());
        assert!(Args::try_parse_from(["quickwah-tts", "--chunk-samples", "0"]).is_err());
        assert!(Args::try_parse_from(["quickwah-tts", "--max-concurrent", "0"]).is_err());
        assert!(Args::try_parse_from(["quickwah-tts", "--threads", "0"]).is_err());

        // Verify env var names.
        let cmd = <Args as clap::CommandFactory>::command();
        let expected_envs = [
            ("uri", "WYOMING_URI"),
            ("model_dir", "TTS_MODEL_DIR"),
            ("voice", "TTS_VOICE"),
            ("speed", "TTS_SPEED"),
            ("chunk_samples", "TTS_CHUNK_SAMPLES"),
            ("max_concurrent", "TTS_MAX_CONCURRENT"),
            ("threads", "TTS_THREADS"),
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

    #[test]
    fn resolve_thread_count_caps_default_and_honors_override() {
        assert_eq!(resolve_thread_count(None, 0), 1);
        assert_eq!(resolve_thread_count(None, 1), 1);
        assert_eq!(resolve_thread_count(None, 4), 4);
        assert_eq!(resolve_thread_count(None, 8), 8);
        assert_eq!(resolve_thread_count(None, 16), 8);

        assert_eq!(resolve_thread_count(NonZeroUsize::new(1), 16), 1);
        assert_eq!(resolve_thread_count(NonZeroUsize::new(12), 32), 12);
    }
}
