//! Shared pure-Rust Wyoming TCP protocol framing, URI parsing, audio/ASR/TTS
//! message helpers, and reusable TCP server utilities.

pub mod protocol;
pub mod server;
pub mod wire;

pub use protocol::{
    AsrModel, AsrProgram, Attribution, AudioFormat, Info, SynthesizeRequest, SynthesizeVoice,
    TtsProgram, TtsVoice, TtsVoiceSpeaker, build_audio_chunk_event, build_audio_start_event,
    build_audio_stop_event, build_describe_event, build_error_event, build_info_event,
    f32_to_pcm16_le, f32_to_pcm16_le_into, parse_synthesize_event,
};
pub use server::{run_tcp_server, wait_for_shutdown_signal};
pub use wire::{
    MAX_DATA_LENGTH, MAX_HEADER_LINE_BYTES, MAX_PAYLOAD_LENGTH, WyomingEvent, WyomingEventHeader,
    parse_wyoming_uri, read_event, read_event_into, write_event,
};
