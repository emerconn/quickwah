//! Pure-Rust Wyoming Protocol speech-to-text server powered by `whistle-engine` (Cactus Whistle).

pub mod ha_keywords;
pub mod text_norm;
pub mod wyoming;

pub use ha_keywords::{
    HaSyncConfig, KeywordCompiler, clean_and_dedupe_keywords, fetch_ha_keywords,
    normalize_ha_ws_url, run_sync_loop, run_sync_with_backoff, sync_once,
};
pub use text_norm::normalize_english_numbers;
pub use whistle_engine::{
    AudioManifestInfo, BeamHypothesisTrace, CactTensorCategory, CodebookCentroids, KeywordHit,
    MelSpectrogramTrace, SttPartialUpdate, SttTurnTrace, WhistleCactHeaderInfo, WhistleCactInfo,
};
pub use wyoming::{
    AudioFormat, MAX_AUDIO_BUFFER_BYTES, MAX_AUDIO_SECONDS, MIN_AUDIO_SAMPLES, ServerState,
    ServerStreamConfig, StreamingSession, SttTraceObserver, TARGET_SAMPLE_RATE, Transcriber,
    WhistleTranscriber, WyomingEvent, WyomingEventHeader, build_info_event,
    build_transcript_chunk_event, build_transcript_event, build_transcript_start_event,
    build_transcript_stop_event, handle_connection, normalize_pcm, normalize_pcm_into,
    parse_wyoming_uri, read_event, read_event_into, run_server, write_event,
};
