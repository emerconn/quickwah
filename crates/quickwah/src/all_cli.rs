//! All-in-one voice suite CLI (`quickwah`).
//!
//! Runs Wyoming STT (`whistle-engine`), the OpenAI-compatible Home Assistant
//! Conversation Agent (`needle-engine`), and Wyoming TTS (`tts-engine`) in a
//! single process sharing:
//! - ONE global `rayon` thread pool (`--threads` / `QUICKWAH_THREADS`), and
//! - ONE Home Assistant WebSocket entity cache (`QUICKWAH_HA_URL` / `QUICKWAH_HA_TOKEN`) feeding
//!   both STT keyword biasing and Conversation Agent entity shortlisting.

use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use arc_swap::ArcSwap;
use clap::Parser;
use ha_client::{HaClientConfig, HaRegistry, run_registry_sync_loop_with_hook, sync_registry_once};
use needle_engine::{MAX_LAYERS, MIN_LAYERS, NeedleModel};
use quickwah_agent::{
    AgentConfig, ConfidenceThresholds, ConversationAgent, DEFAULT_ACT_THRESHOLD,
    DEFAULT_CONFIRM_THRESHOLD, DEFAULT_MAX_TOOLS, DEFAULT_PREFIX_CACHE_CAPACITY, HARD_MAX_TOOLS,
    HttpServerState, NeedleBackend, run_http_server,
};
use quickwah_tts::{
    DEFAULT_CHUNK_SAMPLES, DEFAULT_MAX_CONCURRENT as DEFAULT_TTS_MAX_CONCURRENT,
    DEFAULT_MODEL_DIR as DEFAULT_TTS_MODEL_DIR, DEFAULT_SPEED as DEFAULT_TTS_SPEED,
    DEFAULT_WYOMING_URI as DEFAULT_TTS_URI, ServerConfig as TtsServerConfig,
    ServerState as TtsServerState, run_server as run_tts_server,
};
use tokio::net::TcpListener;
use tokio::sync::watch;
use tracing::{error, info, warn};
use tts_engine::TtsEngine;
use whistle_engine::{
    KeywordAutomaton, Language, MAX_DECODER_LAYERS, MIN_DECODER_LAYERS, StreamConfig, WhistleModel,
};
use wyoming::parse_wyoming_uri;

use crate::ha_keywords::{KeywordCompiler, clean_and_dedupe_keywords};
use crate::runtime::{init_rayon, init_tracing, wait_for_shutdown_signal};
use crate::stt_cli::{DEFAULT_STREAM_INTERVAL_MS, MIN_STREAM_INTERVAL_MS};
use crate::tts_cli::parse_speed;
use crate::wyoming::{
    ServerState as SttServerState, ServerStreamConfig, WhistleTranscriber,
    run_server as run_stt_server,
};

/// Default Wyoming STT bind URI in `quickwah`.
pub const DEFAULT_STT_URI: &str = "tcp://0.0.0.0:10300";

/// Default Conversation Agent HTTP bind address in `quickwah`.
pub const DEFAULT_AGENT_BIND: &str = "0.0.0.0:8080";

/// Pure-Rust all-in-one local voice assistant suite (STT + Conversation Agent + TTS).
#[derive(Parser, Debug)]
#[command(name = "quickwah", version, about)]
#[allow(clippy::struct_excessive_bools)]
pub struct AllArgs {
    // -------------------------------------------------------------------------
    // Shared settings
    // -------------------------------------------------------------------------
    /// Optional shared Rayon worker thread count across STT, Agent, and TTS
    /// (defaults to available CPUs, capped at 8).
    #[arg(long, env = "QUICKWAH_THREADS")]
    pub threads: Option<NonZeroUsize>,

    /// Optional Home Assistant URL (`http://`, `https://`, `ws://`, or `wss://`).
    #[arg(long, env = "QUICKWAH_HA_URL")]
    pub ha_url: Option<String>,

    /// Optional Home Assistant long-lived access token (never logged).
    #[arg(long, env = "QUICKWAH_HA_TOKEN", hide_env_values = true)]
    pub ha_token: Option<String>,

    /// Interval in seconds between shared Home Assistant registry/keyword refreshes.
    #[arg(long, env = "QUICKWAH_HA_REFRESH_SECS", default_value_t = 3600)]
    pub ha_refresh_secs: u64,

    // -------------------------------------------------------------------------
    // STT (Wyoming TCP)
    // -------------------------------------------------------------------------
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

    // -------------------------------------------------------------------------
    // Conversation Agent (OpenAI HTTP)
    // -------------------------------------------------------------------------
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

    // -------------------------------------------------------------------------
    // TTS (Wyoming TCP)
    // -------------------------------------------------------------------------
    /// Wyoming TTS server bind URI (e.g. `tcp://0.0.0.0:10200`).
    #[arg(long, env = "QUICKWAH_TTS_URI", default_value = DEFAULT_TTS_URI)]
    pub tts_uri: String,

    /// Directory containing `KittenTTS` 2 model artifacts (`config.json`, `vocab.json`, `voices_en.npz`, `.safetensors`).
    #[arg(long, env = "QUICKWAH_TTS_MODEL_DIR", default_value = DEFAULT_TTS_MODEL_DIR)]
    pub tts_model_dir: PathBuf,

    /// Optional default TTS voice name or key when a request omits a voice.
    #[arg(long, env = "QUICKWAH_TTS_VOICE")]
    pub tts_voice: Option<String>,

    /// Default TTS speech speed multiplier (`> 0.0`, default `1.0`).
    #[arg(
        long,
        env = "QUICKWAH_TTS_SPEED",
        default_value_t = DEFAULT_TTS_SPEED,
        value_parser = parse_speed
    )]
    pub tts_speed: f32,

    /// Number of mono PCM samples per streamed TTS `audio-chunk` event (default `2400` = 100 ms @ 24 kHz).
    #[arg(long, env = "QUICKWAH_TTS_CHUNK_SAMPLES", default_value_t = NonZeroUsize::new(DEFAULT_CHUNK_SAMPLES).expect("non-zero default chunk samples"))]
    pub tts_chunk_samples: NonZeroUsize,

    /// Maximum concurrent TTS synthesis requests (default `2`).
    #[arg(long, env = "QUICKWAH_TTS_MAX_CONCURRENT", default_value_t = NonZeroUsize::new(DEFAULT_TTS_MAX_CONCURRENT).expect("non-zero default max concurrent"))]
    pub tts_max_concurrent: NonZeroUsize,
}

impl AllArgs {
    /// Returns whether Wyoming STT transcript streaming is enabled.
    #[must_use]
    pub const fn streaming_enabled(&self) -> bool {
        self.stt_streaming && !self.stt_no_streaming
    }

    /// Builds the Wyoming STT server streaming configuration from CLI flags.
    #[must_use]
    pub fn stt_stream_config(&self) -> ServerStreamConfig {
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

/// Performs a single shared Home Assistant WebSocket sync, updating BOTH the
/// Conversation Agent's [`HaRegistry`] cache and STT's [`KeywordAutomaton`]
/// from the same WebSocket round-trip.
pub async fn sync_shared_ha_once<C: KeywordCompiler>(
    config: &HaClientConfig,
    compiler: &C,
    registry: &ArcSwap<HaRegistry>,
    keywords: &ArcSwap<KeywordAutomaton>,
) -> Result<(Arc<HaRegistry>, usize)> {
    let mut keyword_count = 0;
    let next_registry = sync_registry_once(config, registry, |reg| {
        let extracted = reg.keywords(&config.extra_keywords);
        keyword_count = extracted.len();
        let next_automaton = compiler.compile_keywords(&extracted);
        keywords.store(Arc::new(next_automaton));
        info!(
            keywords = keyword_count,
            "updated STT keyword automaton from shared Home Assistant cache"
        );
    })
    .await?;
    Ok((next_registry, keyword_count))
}

/// Runs a single periodic Home Assistant WebSocket sync loop that feeds BOTH
/// the Conversation Agent's [`HaRegistry`] and STT's [`KeywordAutomaton`].
pub async fn run_shared_ha_sync_loop<C: KeywordCompiler>(
    config: HaClientConfig,
    compiler: Arc<C>,
    registry: Arc<ArcSwap<HaRegistry>>,
    keywords: Arc<ArcSwap<KeywordAutomaton>>,
    shutdown: watch::Receiver<bool>,
) {
    let extra_keywords = config.extra_keywords.clone();
    run_registry_sync_loop_with_hook(config, registry, shutdown, move |reg| {
        let extracted = reg.keywords(&extra_keywords);
        let count = extracted.len();
        let next_automaton = compiler.compile_keywords(&extracted);
        keywords.store(Arc::new(next_automaton));
        info!(
            keywords = count,
            "updated STT keyword automaton from shared Home Assistant cache"
        );
    })
    .await;
}

/// Runs the all-in-one `quickwah` voice suite (STT + Agent + TTS).
#[allow(clippy::too_many_lines)]
pub async fn run() -> Result<()> {
    let args = AllArgs::parse();

    init_tracing();
    let num_threads = init_rayon(args.threads)?;

    if !args.tts_speed.is_finite() || args.tts_speed <= 0.0 {
        bail!("speed must be positive and finite, got {}", args.tts_speed);
    }

    let stt_bind_addr = parse_wyoming_uri(&args.stt_uri)?;
    let tts_bind_addr = parse_wyoming_uri(&args.tts_uri)?;
    let stt_stream_config = args.stt_stream_config();
    let extra_keywords = clean_and_dedupe_keywords(args.stt_extra_keywords);

    let ha_config = match (args.ha_url.as_deref(), args.ha_token.as_deref()) {
        (Some(url), Some(token)) if !token.trim().is_empty() => Some(HaClientConfig::new(
            url,
            token.to_owned(),
            args.ha_refresh_secs,
            extra_keywords.clone(),
        )?),
        (Some(_), _) => {
            warn!("--ha-url set without --ha-token; shared Home Assistant sync disabled");
            None
        }
        (None, Some(_)) => {
            warn!("--ha-token set without --ha-url; shared Home Assistant sync disabled");
            None
        }
        (None, None) => None,
    };

    let mut agent_config = AgentConfig::default()
        .with_ha_token(args.ha_token)
        .with_api_key(args.agent_api_key);
    agent_config.depth = usize::from(args.agent_depth);
    agent_config.confidence =
        ConfidenceThresholds::new(args.agent_act_threshold, args.agent_confirm_threshold);
    agent_config.max_tools = usize::from(args.agent_max_tools);
    agent_config.prefix_cache_capacity = args.agent_prefix_cache_capacity;
    agent_config.max_think_tokens = args.agent_max_think_tokens;
    agent_config.ha_url = args.ha_url;

    info!(
        threads = num_threads,
        stt_uri = %args.stt_uri,
        stt_model_path = %args.stt_model_path.display(),
        stt_layers = args.stt_layers,
        stt_streaming = stt_stream_config.enabled,
        agent_bind = %args.agent_bind,
        agent_model_path = %args.agent_model_path.display(),
        agent_depth = agent_config.depth,
        agent_max_think_tokens = ?agent_config.max_think_tokens,
        tts_uri = %args.tts_uri,
        tts_model_dir = %args.tts_model_dir.display(),
        ha_sync_enabled = ha_config.is_some(),
        ha_refresh_secs = args.ha_refresh_secs,
        "starting quickwah"
    );

    // 1. Load all three engines into the shared process memory space.
    let whistle_model = Arc::new(WhistleModel::from_file(&args.stt_model_path).with_context(
        || {
            format!(
                "failed to load Whistle STT model from {}",
                args.stt_model_path.display()
            )
        },
    )?);
    let needle_model = Arc::new(NeedleModel::from_file(&args.agent_model_path).with_context(
        || {
            format!(
                "failed to load Needle 3 agent model from {}",
                args.agent_model_path.display()
            )
        },
    )?);
    let tts_engine = Arc::new(TtsEngine::load_from_dir(&args.tts_model_dir).with_context(
        || {
            format!(
                "failed to load KittenTTS 2 model from {}",
                args.tts_model_dir.display()
            )
        },
    )?);

    let resolved_default_voice = match args.tts_voice.as_deref() {
        Some(v) if !v.trim().is_empty() => {
            let key = tts_engine
                .resolve_voice_key(Some(v))
                .with_context(|| format!("configured default voice '{v}' is not available"))?;
            Some(key.to_owned())
        }
        _ => None,
    };

    // 2. Initialize shared HA caches (single WebSocket sync feeds both STT & Agent).
    let initial_automaton = whistle_model.compile_keywords(&extra_keywords);
    let keywords = Arc::new(ArcSwap::from_pointee(initial_automaton));
    let ha_registry = ha_config
        .as_ref()
        .map(|_| Arc::new(ArcSwap::from_pointee(HaRegistry::default())));

    // 3. Build per-stage server states.
    let stt_max_concurrent = args.stt_max_concurrent.get();
    let transcriber = Arc::new(WhistleTranscriber::new(
        Arc::clone(&whistle_model),
        stt_max_concurrent,
    ));
    let stt_state = Arc::new(
        SttServerState::new(
            transcriber,
            args.stt_language,
            usize::from(args.stt_layers),
            Arc::clone(&keywords),
            stt_max_concurrent,
        )
        .with_streaming(stt_stream_config),
    );

    let agent_backend = Arc::new(NeedleBackend::new(
        needle_model,
        agent_config.prefix_cache_capacity,
    ));
    let mut agent = ConversationAgent::new(agent_backend, agent_config);
    if let Some(ref registry) = ha_registry {
        agent = agent.with_ha_registry(Arc::clone(registry));
    }
    let agent_state = Arc::new(HttpServerState::new(
        Arc::new(agent),
        args.agent_max_concurrent.get(),
    ));

    let tts_state = Arc::new(TtsServerState::new(
        tts_engine,
        TtsServerConfig {
            default_voice: resolved_default_voice,
            speed: args.tts_speed,
            chunk_samples: args.tts_chunk_samples.get(),
            max_concurrent: args.tts_max_concurrent.get(),
        },
    ));

    // 4. Bind all listeners before spawning tasks so port conflicts fail fast.
    let stt_listener = TcpListener::bind(&stt_bind_addr)
        .await
        .with_context(|| format!("failed to bind Wyoming STT listener on {stt_bind_addr}"))?;
    let agent_listener = TcpListener::bind(&args.agent_bind).await.with_context(|| {
        format!(
            "failed to bind Conversation Agent HTTP listener on {}",
            args.agent_bind
        )
    })?;
    let tts_listener = TcpListener::bind(&tts_bind_addr)
        .await
        .with_context(|| format!("failed to bind Wyoming TTS listener on {tts_bind_addr}"))?;

    info!(
        stt = %stt_listener.local_addr()?,
        agent = %agent_listener.local_addr()?,
        tts = %tts_listener.local_addr()?,
        "quickwah servers listening"
    );

    let (shutdown_tx, shutdown_rx) = watch::channel(false);

    // 5. Spawn ONE shared HA WebSocket sync loop if configured.
    let ha_task = match (ha_config, ha_registry) {
        (Some(cfg), Some(registry)) => {
            let compiler = Arc::clone(&whistle_model);
            let kw_swap = Arc::clone(&keywords);
            let rx = shutdown_rx.clone();
            Some(tokio::spawn(async move {
                run_shared_ha_sync_loop(cfg, compiler, registry, kw_swap, rx).await;
            }))
        }
        _ => None,
    };

    let signal_tx = shutdown_tx.clone();
    tokio::spawn(async move {
        wait_for_shutdown_signal().await;
        let _ = signal_tx.send(true);
    });

    // 6. Run all three servers concurrently; any unexpected error triggers shutdown.
    let stt_tx = shutdown_tx.clone();
    let stt_rx = shutdown_rx.clone();
    let stt_task = tokio::spawn(async move {
        let res = run_stt_server(stt_listener, stt_state, stt_rx).await;
        if let Err(ref err) = res {
            error!(error = %err, "Wyoming STT server exited with error");
            let _ = stt_tx.send(true);
        }
        res
    });

    let agent_tx = shutdown_tx.clone();
    let agent_rx = shutdown_rx.clone();
    let agent_task = tokio::spawn(async move {
        let res = run_http_server(agent_listener, agent_state, agent_rx)
            .await
            .context("Conversation Agent HTTP server exited with error");
        if let Err(ref err) = res {
            error!(error = %err, "Conversation Agent HTTP server exited with error");
            let _ = agent_tx.send(true);
        }
        res
    });

    let tts_tx = shutdown_tx.clone();
    let tts_task = tokio::spawn(async move {
        let res = run_tts_server(tts_listener, tts_state, shutdown_rx).await;
        if let Err(ref err) = res {
            error!(error = %err, "Wyoming TTS server exited with error");
            let _ = tts_tx.send(true);
        }
        res
    });

    let (stt_res, agent_res, tts_res) = tokio::join!(stt_task, agent_task, tts_task);

    let _ = shutdown_tx.send(true);
    if let Some(handle) = ha_task {
        let _ = handle.await;
    }

    stt_res.context("STT server task panicked")??;
    agent_res.context("Agent server task panicked")??;
    tts_res.context("TTS server task panicked")??;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_defaults_and_env_bindings() {
        let defaults = AllArgs::try_parse_from(["quickwah"]).unwrap();
        assert_eq!(defaults.stt_uri, "tcp://0.0.0.0:10300");
        assert_eq!(
            defaults.stt_model_path,
            PathBuf::from("/models/whistle.cact")
        );
        assert_eq!(defaults.agent_bind, "0.0.0.0:8080");
        assert_eq!(
            defaults.agent_model_path,
            PathBuf::from("/models/needle3.cact")
        );
        assert_eq!(defaults.agent_depth, 20);
        assert_eq!(defaults.agent_max_think_tokens, None);
        assert_eq!(
            AllArgs::try_parse_from(["quickwah", "--agent-max-think-tokens", "0"])
                .unwrap()
                .agent_max_think_tokens,
            Some(0)
        );
        assert_eq!(
            AllArgs::try_parse_from(["quickwah", "--agent-max-think-tokens", "8"])
                .unwrap()
                .agent_max_think_tokens,
            Some(8)
        );
        assert!(
            AllArgs::try_parse_from(["quickwah", "--agent-max-think-tokens", "invalid"]).is_err()
        );
        assert_eq!(defaults.tts_uri, "tcp://0.0.0.0:10200");
        assert_eq!(defaults.tts_model_dir, PathBuf::from("/models/kitten-tts"));
        assert!((defaults.tts_speed - 1.0).abs() < f32::EPSILON);
        assert!(defaults.streaming_enabled());
        assert_eq!(defaults.ha_refresh_secs, 3600);

        let cmd = <AllArgs as clap::CommandFactory>::command();
        let expected_envs = [
            ("threads", "QUICKWAH_THREADS"),
            ("ha_url", "QUICKWAH_HA_URL"),
            ("ha_token", "QUICKWAH_HA_TOKEN"),
            ("ha_refresh_secs", "QUICKWAH_HA_REFRESH_SECS"),
            ("stt_uri", "QUICKWAH_STT_URI"),
            ("stt_model_path", "QUICKWAH_STT_MODEL_PATH"),
            ("stt_language", "QUICKWAH_STT_LANGUAGE"),
            ("stt_layers", "QUICKWAH_STT_LAYERS"),
            ("stt_extra_keywords", "QUICKWAH_STT_EXTRA_KEYWORDS"),
            ("stt_max_concurrent", "QUICKWAH_STT_MAX_CONCURRENT"),
            ("stt_stream_interval_ms", "QUICKWAH_STT_STREAM_INTERVAL_MS"),
            ("stt_streaming", "QUICKWAH_STT_STREAMING"),
            (
                "stt_reuse_encoder_on_silence",
                "QUICKWAH_STT_REUSE_ENCODER_ON_SILENCE",
            ),
            ("agent_bind", "QUICKWAH_AGENT_BIND"),
            ("agent_model_path", "QUICKWAH_AGENT_MODEL_PATH"),
            ("agent_depth", "QUICKWAH_AGENT_DEPTH"),
            ("agent_max_concurrent", "QUICKWAH_AGENT_MAX_CONCURRENT"),
            ("agent_act_threshold", "QUICKWAH_AGENT_ACT_THRESHOLD"),
            (
                "agent_confirm_threshold",
                "QUICKWAH_AGENT_CONFIRM_THRESHOLD",
            ),
            ("agent_max_tools", "QUICKWAH_AGENT_MAX_TOOLS"),
            (
                "agent_prefix_cache_capacity",
                "QUICKWAH_AGENT_PREFIX_CACHE_CAPACITY",
            ),
            ("agent_max_think_tokens", "QUICKWAH_AGENT_MAX_THINK_TOKENS"),
            ("agent_api_key", "QUICKWAH_AGENT_API_KEY"),
            ("tts_uri", "QUICKWAH_TTS_URI"),
            ("tts_model_dir", "QUICKWAH_TTS_MODEL_DIR"),
            ("tts_voice", "QUICKWAH_TTS_VOICE"),
            ("tts_speed", "QUICKWAH_TTS_SPEED"),
            ("tts_chunk_samples", "QUICKWAH_TTS_CHUNK_SAMPLES"),
            ("tts_max_concurrent", "QUICKWAH_TTS_MAX_CONCURRENT"),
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
