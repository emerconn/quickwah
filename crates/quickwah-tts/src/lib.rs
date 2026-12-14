//! Pure-Rust Wyoming Protocol text-to-speech server powered by `tts-engine` (`KittenTTS` 2).

pub mod server;

pub use server::{
    DEFAULT_CHUNK_SAMPLES, DEFAULT_MAX_CONCURRENT, DEFAULT_MODEL_DIR, DEFAULT_SPEED,
    DEFAULT_WYOMING_URI, KITTEN_ATTRIBUTION_NAME, KITTEN_ATTRIBUTION_URL, ServerConfig,
    ServerState, Synthesizer, TtsTraceObserver, build_tts_info, run_server,
};
pub use tts_engine::{TtsModelMetadata, TtsTurnTrace};
