//! All-in-one voice suite CLI (`quickwah`).
//!
//! Runs Wyoming STT (`whistle-engine`), the OpenAI-compatible Home Assistant
//! Conversation Agent (`needle-engine`), and Wyoming TTS (`tts-engine`) in a
//! single process sharing:
//! - ONE global `rayon` thread pool (`--threads` / `QUICKWAH_THREADS`), and
//! - ONE Home Assistant WebSocket entity cache (`QUICKWAH_HA_URL` / `QUICKWAH_HA_TOKEN`) feeding
//!   both STT keyword biasing and Conversation Agent entity shortlisting.

use std::sync::Arc;

use anyhow::{Context, Result, bail};
use arc_swap::ArcSwap;
use clap::Parser;
use ha_client::{HaClientConfig, HaRegistry, run_registry_sync_loop_with_hook, sync_registry_once};
use needle_engine::NeedleModel;
use quickwah_agent::{ConversationAgent, HttpServerState, NeedleBackend, run_http_server};
use quickwah_stt::{
    KeywordCompiler, ServerState as SttServerState, WhistleTranscriber, clean_and_dedupe_keywords,
    run_server as run_stt_server,
};
use quickwah_tts::{
    ServerConfig as TtsServerConfig, ServerState as TtsServerState, run_server as run_tts_server,
};
use tokio::net::TcpListener;
use tokio::sync::watch;
use tracing::{error, info, warn};
use tts_engine::TtsEngine;
use whistle_engine::{KeywordAutomaton, WhistleModel};
use wyoming::parse_wyoming_uri;

use crate::agent_cli::AgentOptions;
pub use crate::agent_cli::DEFAULT_AGENT_BIND;
use crate::runtime::{HaArgs, ThreadArgs, init_rayon, init_tracing, wait_for_shutdown_signal};
pub use crate::stt_cli::DEFAULT_STT_URI;
use crate::stt_cli::SttOptions;
use crate::tts_cli::TtsOptions;
use crate::ui::{AllInOneUiConfig, AllInOneUiHandler, UiEventBus, WhistleUiSource};

/// Pure-Rust all-in-one local voice assistant suite (STT + Conversation Agent + TTS).
#[derive(Parser, Debug)]
#[command(name = "quickwah", version, about)]
pub struct AllArgs {
    #[command(flatten)]
    pub threads: ThreadArgs,

    #[command(flatten)]
    pub ha: HaArgs,

    #[command(flatten)]
    pub stt: SttOptions,

    #[command(flatten)]
    pub agent: AgentOptions,

    #[command(flatten)]
    pub tts: TtsOptions,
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
    let num_threads = init_rayon(args.threads.threads)?;

    if !args.tts.tts_speed.is_finite() || args.tts.tts_speed <= 0.0 {
        bail!(
            "speed must be positive and finite, got {}",
            args.tts.tts_speed
        );
    }

    let stt_bind_addr = parse_wyoming_uri(&args.stt.stt_uri)?;
    let tts_bind_addr = parse_wyoming_uri(&args.tts.tts_uri)?;
    let stt_stream_config = args.stt.server_stream_config();
    let extra_keywords = clean_and_dedupe_keywords(args.stt.stt_extra_keywords);

    let ha_config = match (args.ha.ha_url.as_deref(), args.ha.ha_token.as_deref()) {
        (Some(url), Some(token)) if !token.trim().is_empty() => Some(HaClientConfig::new(
            url,
            token.to_owned(),
            args.ha.ha_refresh_secs,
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

    let agent_config = args.agent.to_agent_config(args.ha.ha_url, args.ha.ha_token);

    info!(
        threads = num_threads,
        stt_uri = %args.stt.stt_uri,
        stt_model_path = %args.stt.stt_model_path.display(),
        stt_layers = args.stt.stt_layers,
        stt_streaming = stt_stream_config.enabled,
        agent_bind = %args.agent.agent_bind,
        agent_model_path = %args.agent.agent_model_path.display(),
        agent_depth = agent_config.depth,
        agent_max_think_tokens = ?agent_config.max_think_tokens,
        tts_uri = %args.tts.tts_uri,
        tts_model_dir = %args.tts.tts_model_dir.display(),
        ha_sync_enabled = ha_config.is_some(),
        ha_refresh_secs = args.ha.ha_refresh_secs,
        "starting quickwah"
    );

    // 1. Load all three engines into the shared process memory space.
    let whistle_model = Arc::new(
        WhistleModel::from_file(&args.stt.stt_model_path).with_context(|| {
            format!(
                "failed to load Whistle STT model from {}",
                args.stt.stt_model_path.display()
            )
        })?,
    );
    let needle_model = Arc::new(
        NeedleModel::from_file(&args.agent.agent_model_path).with_context(|| {
            format!(
                "failed to load Needle 3 agent model from {}",
                args.agent.agent_model_path.display()
            )
        })?,
    );
    let tts_engine = Arc::new(
        TtsEngine::load_from_dir(&args.tts.tts_model_dir).with_context(|| {
            format!(
                "failed to load KittenTTS 2 model from {}",
                args.tts.tts_model_dir.display()
            )
        })?,
    );

    let resolved_default_voice = match args.tts.tts_voice.as_deref() {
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

    // 3. Build per-stage server states and shared all-in-one Web UI bus/observers.
    let ui_bus = Arc::new(UiEventBus::new());
    let stt_max_concurrent = args.stt.stt_max_concurrent.get();
    let stt_layers = usize::from(args.stt.stt_layers);
    let transcriber = Arc::new(WhistleTranscriber::new(
        Arc::clone(&whistle_model),
        stt_max_concurrent,
    ));
    let stt_ui_source = Arc::new(WhistleUiSource::new(
        Arc::clone(&transcriber),
        args.stt.stt_language,
        stt_layers,
    ));
    let stt_state = Arc::new(
        SttServerState::new(
            transcriber,
            args.stt.stt_language,
            stt_layers,
            Arc::clone(&keywords),
            stt_max_concurrent,
        )
        .with_streaming(stt_stream_config)
        .with_trace_observer(ui_bus.stt_observer()),
    );

    let agent_vocab_size = needle_model
        .introspect(agent_config.depth)
        .map_or(8192, |info| info.architecture.vocab_size);
    let agent_backend = Arc::new(NeedleBackend::new(
        needle_model,
        agent_config.prefix_cache_capacity,
    ));
    let mut agent = ConversationAgent::new(agent_backend, agent_config)
        .with_trace_observer(ui_bus.agent_observer(agent_vocab_size));
    if let Some(ref registry) = ha_registry {
        agent = agent.with_ha_registry(Arc::clone(registry));
    }
    let agent = Arc::new(agent);

    let tts_synth: Arc<dyn quickwah_tts::Synthesizer> = Arc::<TtsEngine>::clone(&tts_engine);
    let ui_handler = Arc::new(AllInOneUiHandler::new(AllInOneUiConfig {
        bus: Arc::clone(&ui_bus),
        stt: stt_ui_source,
        agent: Arc::clone(&agent),
        tts: tts_synth,
        tts_default_voice: resolved_default_voice.clone(),
        tts_default_speed: args.tts.tts_speed,
        ha_registry: ha_registry.clone(),
        keywords: Arc::clone(&keywords),
    }));
    let agent_state = Arc::new(
        HttpServerState::new(agent, args.agent.agent_max_concurrent.get())
            .with_custom_handler(ui_handler),
    );

    let tts_state = Arc::new(
        TtsServerState::new(
            tts_engine,
            TtsServerConfig {
                default_voice: resolved_default_voice,
                speed: args.tts.tts_speed,
                chunk_samples: args.tts.tts_chunk_samples.get(),
                max_concurrent: args.tts.tts_max_concurrent.get(),
            },
        )
        .with_trace_observer(ui_bus.tts_observer()),
    );

    // 4. Bind all listeners before spawning tasks so port conflicts fail fast.
    let stt_listener = TcpListener::bind(&stt_bind_addr)
        .await
        .with_context(|| format!("failed to bind Wyoming STT listener on {stt_bind_addr}"))?;
    let agent_listener = TcpListener::bind(&args.agent.agent_bind)
        .await
        .with_context(|| {
            format!(
                "failed to bind Conversation Agent HTTP listener on {}",
                args.agent.agent_bind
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
    use std::path::PathBuf;

    use super::*;

    #[test]
    fn cli_defaults_and_bounds() {
        let defaults = AllArgs::try_parse_from(["quickwah"]).unwrap();
        assert_eq!(defaults.stt.stt_uri, "tcp://0.0.0.0:10300");
        assert_eq!(
            defaults.stt.stt_model_path,
            PathBuf::from("/models/whistle.cact")
        );
        assert_eq!(defaults.agent.agent_bind, "0.0.0.0:8080");
        assert_eq!(
            defaults.agent.agent_model_path,
            PathBuf::from("/models/needle3.cact")
        );
        assert_eq!(defaults.agent.agent_depth, 20);
        assert_eq!(defaults.agent.agent_max_think_tokens, None);
        assert_eq!(
            AllArgs::try_parse_from(["quickwah", "--agent-max-think-tokens", "0"])
                .unwrap()
                .agent
                .agent_max_think_tokens,
            Some(0)
        );
        assert_eq!(
            AllArgs::try_parse_from(["quickwah", "--agent-max-think-tokens", "8"])
                .unwrap()
                .agent
                .agent_max_think_tokens,
            Some(8)
        );
        assert!(
            AllArgs::try_parse_from(["quickwah", "--agent-max-think-tokens", "invalid"]).is_err()
        );
        assert_eq!(defaults.tts.tts_uri, "tcp://0.0.0.0:10200");
        assert_eq!(
            defaults.tts.tts_model_dir,
            PathBuf::from("/models/kitten-tts")
        );
        assert!((defaults.tts.tts_speed - 1.0).abs() < f32::EPSILON);
        assert!(defaults.stt.streaming_enabled());
        assert_eq!(defaults.ha.ha_refresh_secs, 3600);
    }

    const EXPECTED_ARGS: &[(&str, &str, &str)] = &[
        ("threads", "threads", "QUICKWAH_THREADS"),
        ("ha_url", "ha-url", "QUICKWAH_HA_URL"),
        ("ha_token", "ha-token", "QUICKWAH_HA_TOKEN"),
        (
            "ha_refresh_secs",
            "ha-refresh-secs",
            "QUICKWAH_HA_REFRESH_SECS",
        ),
        ("stt_uri", "stt-uri", "QUICKWAH_STT_URI"),
        (
            "stt_model_path",
            "stt-model-path",
            "QUICKWAH_STT_MODEL_PATH",
        ),
        ("stt_language", "stt-language", "QUICKWAH_STT_LANGUAGE"),
        ("stt_layers", "stt-layers", "QUICKWAH_STT_LAYERS"),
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
        ("agent_bind", "agent-bind", "QUICKWAH_AGENT_BIND"),
        (
            "agent_model_path",
            "agent-model-path",
            "QUICKWAH_AGENT_MODEL_PATH",
        ),
        ("agent_depth", "agent-depth", "QUICKWAH_AGENT_DEPTH"),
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
        ("agent_api_key", "agent-api-key", "QUICKWAH_AGENT_API_KEY"),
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
    ];

    #[test]
    fn cli_flags_and_env_bindings() {
        let cmd = <AllArgs as clap::CommandFactory>::command();
        for &(id, long_flag, env_name) in EXPECTED_ARGS {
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
