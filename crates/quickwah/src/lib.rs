//! Pure-Rust local voice assistant suite for Home Assistant.
//!
//! Feature-gated modules and binaries allow building standalone servers
//! (`quickwah-stt`, `quickwah-agent`, `quickwah-tts`) or the combined
//! all-in-one binary (`quickwah`) sharing a single `rayon` thread pool
//! and Home Assistant WebSocket entity cache.

pub mod runtime;

#[cfg(feature = "stt")]
pub mod ha_keywords;
#[cfg(feature = "stt")]
pub mod stt_cli;
#[cfg(feature = "stt")]
pub mod text_norm;
#[cfg(feature = "stt")]
pub mod wyoming;

#[cfg(feature = "agent")]
pub mod agent_cli;

#[cfg(feature = "tts")]
pub mod tts_cli;

#[cfg(all(feature = "stt", feature = "agent", feature = "tts"))]
pub mod all_cli;
