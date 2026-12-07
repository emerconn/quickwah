//! Shared Wyoming protocol types and event builders for audio, `describe`/`info`
//! (ASR + TTS), `error`, and TTS `synthesize`.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::wire::WyomingEvent;

/// PCM audio format parameters carried by `audio-start` and `audio-chunk` events.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioFormat {
    /// Sample rate in Hz (e.g. `16000` for STT, `24000` for `KittenTTS` 2).
    pub rate: u32,
    /// Sample width in bytes (e.g. `2` for 16-bit signed LE PCM).
    pub width: u16,
    /// Number of interleaved audio channels (e.g. `1` for mono).
    pub channels: u16,
}

impl Default for AudioFormat {
    fn default() -> Self {
        Self {
            rate: 16_000,
            width: 2,
            channels: 1,
        }
    }
}

impl AudioFormat {
    /// Creates an [`AudioFormat`] with explicit `rate`, `width`, and `channels`.
    #[must_use]
    pub const fn new(rate: u32, width: u16, channels: u16) -> Self {
        Self {
            rate,
            width,
            channels,
        }
    }

    /// Extracts `rate`, `width`, and `channels` from a Wyoming event's `data` map,
    /// falling back to `fallback` for missing or zero fields.
    #[must_use]
    pub fn from_data(data: &Map<String, Value>, fallback: Self) -> Self {
        let rate = data
            .get("rate")
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .filter(|&v| v > 0)
            .unwrap_or(fallback.rate);
        let width = data
            .get("width")
            .and_then(Value::as_u64)
            .and_then(|v| u16::try_from(v).ok())
            .filter(|&v| v > 0)
            .unwrap_or(fallback.width);
        let channels = data
            .get("channels")
            .and_then(Value::as_u64)
            .and_then(|v| u16::try_from(v).ok())
            .filter(|&v| v > 0)
            .unwrap_or(fallback.channels);

        Self {
            rate,
            width,
            channels,
        }
    }

    /// Serializes this audio format into a Wyoming JSON `data` object.
    #[must_use]
    pub fn to_data(self) -> Map<String, Value> {
        let mut data = Map::with_capacity(3);
        data.insert("rate".to_owned(), json!(self.rate));
        data.insert("width".to_owned(), json!(self.width));
        data.insert("channels".to_owned(), json!(self.channels));
        data
    }

    /// Returns the number of bytes per interleaved audio frame (`width * channels`).
    #[must_use]
    pub fn frame_bytes(self) -> usize {
        usize::from(self.width) * usize::from(self.channels)
    }

    /// Returns the byte rate (`rate * width * channels`).
    #[must_use]
    pub fn bytes_per_sec(self) -> u64 {
        u64::from(self.rate) * u64::from(self.width) * u64::from(self.channels)
    }

    /// Computes a bounded audio buffer byte limit for `max_seconds`, clamped to `hard_cap_bytes`.
    #[must_use]
    pub fn max_buffer_bytes(self, max_seconds: u64, hard_cap_bytes: usize) -> usize {
        let capped = self.bytes_per_sec().saturating_mul(max_seconds);
        usize::try_from(capped)
            .unwrap_or(hard_cap_bytes)
            .min(hard_cap_bytes)
    }
}

/// Converts normalized `f32` audio samples in `[-1.0, 1.0]` into 16-bit signed
/// little-endian PCM bytes, appending directly into `dst`.
///
/// Non-finite samples (`NaN`) are mapped to `0`.
pub fn f32_to_pcm16_le_into(samples: &[f32], dst: &mut Vec<u8>) {
    dst.reserve(samples.len() * 2);
    for &sample in samples {
        let pcm = if sample.is_nan() {
            0_i16
        } else {
            let clamped = sample.clamp(-1.0, 1.0);
            let scaled = (clamped * 32_767.0).round();
            (scaled as i32).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
        };
        dst.extend_from_slice(&pcm.to_le_bytes());
    }
}

/// Converts normalized `f32` audio samples in `[-1.0, 1.0]` into a newly allocated
/// 16-bit signed little-endian PCM byte buffer.
#[must_use]
pub fn f32_to_pcm16_le(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    f32_to_pcm16_le_into(samples, &mut out);
    out
}

/// Attribution metadata for a Wyoming service, model, or voice.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Attribution {
    /// Author or organization name.
    pub name: String,
    /// Project, model, or organization URL.
    pub url: String,
}

/// ASR model entry inside a Wyoming `info` response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsrModel {
    /// Model identifier.
    pub name: String,
    /// Human-readable description.
    pub description: String,
    /// Attribution metadata.
    pub attribution: Attribution,
    /// Whether the model is installed and ready.
    pub installed: bool,
    /// Supported BCP-47 / ISO-639 language codes.
    pub languages: Vec<String>,
    /// Optional model version string.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
}

/// ASR program entry inside a Wyoming `info` response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsrProgram {
    /// Program identifier.
    pub name: String,
    /// Human-readable description.
    pub description: String,
    /// Attribution metadata.
    pub attribution: Attribution,
    /// Whether the program is installed and ready.
    pub installed: bool,
    /// Optional program version string.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// Available ASR models.
    pub models: Vec<AsrModel>,
    /// Whether `transcript-start` / `transcript-chunk` / `transcript-stop` streaming is supported.
    pub supports_transcript_streaming: bool,
}

/// Optional speaker descriptor within a multi-speaker [`TtsVoice`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtsVoiceSpeaker {
    /// Speaker name.
    pub name: String,
}

/// TTS voice entry inside a Wyoming `info` response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtsVoice {
    /// Voice identifier (e.g. `"Eleanor"`).
    pub name: String,
    /// Human-readable description.
    pub description: String,
    /// Attribution metadata.
    pub attribution: Attribution,
    /// Whether the voice is installed and ready.
    pub installed: bool,
    /// Optional voice version string.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// Supported BCP-47 / ISO-639 language codes (e.g. `["en"]`).
    pub languages: Vec<String>,
    /// Optional list of speakers for multi-speaker voices.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speakers: Option<Vec<TtsVoiceSpeaker>>,
}

/// TTS program entry inside a Wyoming `info` response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtsProgram {
    /// Program identifier (e.g. `"quickwah-tts"`).
    pub name: String,
    /// Human-readable description.
    pub description: String,
    /// Attribution metadata.
    pub attribution: Attribution,
    /// Whether the program is installed and ready.
    pub installed: bool,
    /// Optional program version string.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// Available TTS voices.
    pub voices: Vec<TtsVoice>,
    /// Optional flag indicating support for streaming `synthesize-start`/`synthesize-chunk`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supports_synthesize_streaming: Option<bool>,
}

/// Wyoming `info` event payload advertising ASR and/or TTS capabilities.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Info {
    /// Advertised ASR services (omitted on wire when empty).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub asr: Vec<AsrProgram>,
    /// Advertised TTS services (omitted on wire when empty).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tts: Vec<TtsProgram>,
}

impl Info {
    /// Converts this [`Info`] descriptor into a Wyoming `"info"` event.
    #[must_use]
    pub fn to_event(&self) -> WyomingEvent {
        build_info_event(self)
    }
}

/// Optional voice selection attached to a Wyoming `synthesize` request.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SynthesizeVoice {
    /// Requested voice name (e.g. `"Eleanor"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Requested language code (e.g. `"en"` or `"en-US"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Optional speaker name for multi-speaker voices.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
}

/// Parsed Wyoming `synthesize` event payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SynthesizeRequest {
    /// Text to synthesize into speech.
    pub text: String,
    /// Optional voice preference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice: Option<SynthesizeVoice>,
}

impl SynthesizeRequest {
    /// Parses a [`SynthesizeRequest`] from a Wyoming `"synthesize"` event.
    pub fn from_event(event: &WyomingEvent) -> Result<Self> {
        parse_synthesize_event(event)
    }

    /// Converts this request into a Wyoming `"synthesize"` event.
    #[must_use]
    pub fn to_event(&self) -> WyomingEvent {
        let Value::Object(data) =
            serde_json::to_value(self).expect("SynthesizeRequest serialization is infallible")
        else {
            unreachable!("SynthesizeRequest always serializes to a JSON object");
        };
        WyomingEvent::with_data("synthesize", data)
    }
}

/// Parses a Wyoming `"synthesize"` event into a [`SynthesizeRequest`].
pub fn parse_synthesize_event(event: &WyomingEvent) -> Result<SynthesizeRequest> {
    if event.event_type != "synthesize" {
        bail!(
            "expected Wyoming `synthesize` event, got `{}`",
            event.event_type
        );
    }

    serde_json::from_value(Value::Object(event.data.clone()))
        .context("failed to parse Wyoming `synthesize` event data")
}

/// Builds a Wyoming `"describe"` discovery request event.
#[must_use]
pub fn build_describe_event() -> WyomingEvent {
    WyomingEvent::new("describe")
}

/// Builds a Wyoming `"info"` response event from an [`Info`] descriptor.
#[must_use]
pub fn build_info_event(info: &Info) -> WyomingEvent {
    let Value::Object(data) = serde_json::to_value(info).expect("Info serialization is infallible")
    else {
        unreachable!("Info always serializes to a JSON object");
    };
    WyomingEvent::with_data("info", data)
}

/// Builds a Wyoming `"audio-start"` event with the given [`AudioFormat`] and optional timestamp.
#[must_use]
pub fn build_audio_start_event(format: AudioFormat, timestamp: Option<u64>) -> WyomingEvent {
    let mut data = format.to_data();
    if let Some(ts) = timestamp {
        data.insert("timestamp".to_owned(), json!(ts));
    }
    WyomingEvent::with_data("audio-start", data)
}

/// Builds a Wyoming `"audio-chunk"` event carrying raw PCM bytes and format metadata.
#[must_use]
pub fn build_audio_chunk_event(
    format: AudioFormat,
    payload: Vec<u8>,
    timestamp: Option<u64>,
) -> WyomingEvent {
    let mut data = format.to_data();
    if let Some(ts) = timestamp {
        data.insert("timestamp".to_owned(), json!(ts));
    }
    WyomingEvent::with_data_and_payload("audio-chunk", data, payload)
}

/// Builds a Wyoming `"audio-stop"` event with an optional timestamp.
#[must_use]
pub fn build_audio_stop_event(timestamp: Option<u64>) -> WyomingEvent {
    let mut data = Map::new();
    if let Some(ts) = timestamp {
        data.insert("timestamp".to_owned(), json!(ts));
    }
    WyomingEvent::with_data("audio-stop", data)
}

/// Builds a Wyoming `"error"` event with an error message and optional error code.
#[must_use]
pub fn build_error_event(text: &str, code: Option<&str>) -> WyomingEvent {
    let mut data = Map::with_capacity(2);
    data.insert("text".to_owned(), Value::String(text.to_owned()));
    if let Some(c) = code.filter(|s| !s.is_empty()) {
        data.insert("code".to_owned(), Value::String(c.to_owned()));
    }
    WyomingEvent::with_data("error", data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_format_roundtrip_and_fallback() {
        let fmt = AudioFormat::new(24_000, 2, 1);
        assert_eq!(fmt.frame_bytes(), 2);
        assert_eq!(fmt.bytes_per_sec(), 48_000);
        assert_eq!(fmt.max_buffer_bytes(60, 64 * 1024 * 1024), 2_880_000);

        let data = fmt.to_data();
        assert_eq!(AudioFormat::from_data(&data, AudioFormat::default()), fmt);

        let partial: Map<String, Value> = serde_json::from_value(json!({
            "rate": 48_000,
            "width": 0
        }))
        .unwrap();
        let parsed = AudioFormat::from_data(&partial, AudioFormat::default());
        assert_eq!(parsed, AudioFormat::new(48_000, 2, 1));
    }

    #[test]
    fn f32_to_pcm16_clamps_and_handles_nan() {
        let bytes = f32_to_pcm16_le(&[0.0, 1.0, -1.0, 2.5, -2.5, f32::NAN]);
        let samples: Vec<i16> = bytes
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(samples, vec![0, 32_767, -32_767, 32_767, -32_767, 0]);
    }

    #[test]
    fn info_event_serializes_tts_and_asr_cleanly() {
        let tts_info = Info {
            asr: Vec::new(),
            tts: vec![TtsProgram {
                name: "quickwah-tts".to_owned(),
                description: "Pure-Rust KittenTTS 2".to_owned(),
                attribution: Attribution {
                    name: "KittenML".to_owned(),
                    url: "https://github.com/KittenML/KittenTTS".to_owned(),
                },
                installed: true,
                version: Some("0.5.0".to_owned()),
                voices: vec![TtsVoice {
                    name: "Eleanor".to_owned(),
                    description: "English female voice".to_owned(),
                    attribution: Attribution {
                        name: "KittenML".to_owned(),
                        url: "https://huggingface.co/KittenML/kitten-tts-2-nano".to_owned(),
                    },
                    installed: true,
                    version: Some("0.5.0".to_owned()),
                    languages: vec!["en".to_owned()],
                    speakers: None,
                }],
                supports_synthesize_streaming: None,
            }],
        };

        let event = tts_info.to_event();
        assert_eq!(event.event_type, "info");
        assert!(event.data.get("asr").is_none());
        assert_eq!(event.data["tts"][0]["name"], "quickwah-tts");
        assert_eq!(event.data["tts"][0]["installed"], true);
        assert_eq!(event.data["tts"][0]["voices"][0]["name"], "Eleanor");
        assert_eq!(event.data["tts"][0]["voices"][0]["languages"][0], "en");
        assert!(event.data["tts"][0]["voices"][0].get("speakers").is_none());
    }

    #[test]
    fn parse_synthesize_event_with_and_without_voice() {
        let req = SynthesizeRequest {
            text: "Turned on the kitchen lights.".to_owned(),
            voice: Some(SynthesizeVoice {
                name: Some("Eleanor".to_owned()),
                language: Some("en".to_owned()),
                speaker: None,
            }),
        };
        let ev = req.to_event();
        assert_eq!(ev.event_type, "synthesize");
        let parsed = parse_synthesize_event(&ev).unwrap();
        assert_eq!(parsed, req);

        // Minimal synthesize event without voice.
        let mut minimal_data = Map::new();
        minimal_data.insert("text".to_owned(), json!("Hello world"));
        let minimal_ev = WyomingEvent::with_data("synthesize", minimal_data);
        let parsed_min = SynthesizeRequest::from_event(&minimal_ev).unwrap();
        assert_eq!(parsed_min.text, "Hello world");
        assert!(parsed_min.voice.is_none());

        // Reject wrong event type.
        assert!(parse_synthesize_event(&build_describe_event()).is_err());

        // Reject missing text.
        assert!(parse_synthesize_event(&WyomingEvent::new("synthesize")).is_err());
    }

    #[test]
    fn audio_and_error_event_builders() {
        let fmt = AudioFormat::new(24_000, 2, 1);

        let start = build_audio_start_event(fmt, None);
        assert_eq!(start.event_type, "audio-start");
        assert_eq!(start.data["rate"], 24_000);
        assert_eq!(start.data["width"], 2);
        assert_eq!(start.data["channels"], 1);
        assert!(start.data.get("timestamp").is_none());

        let chunk = build_audio_chunk_event(fmt, vec![1, 2, 3, 4], Some(100));
        assert_eq!(chunk.event_type, "audio-chunk");
        assert_eq!(chunk.data["timestamp"], 100);
        assert_eq!(chunk.payload, vec![1, 2, 3, 4]);

        let stop = build_audio_stop_event(None);
        assert_eq!(stop.event_type, "audio-stop");
        assert!(stop.data.is_empty());

        let err = build_error_event("unknown voice", Some("voice_not_found"));
        assert_eq!(err.event_type, "error");
        assert_eq!(err.data["text"], "unknown voice");
        assert_eq!(err.data["code"], "voice_not_found");

        let err_no_code = build_error_event("internal failure", None);
        assert_eq!(err_no_code.data["text"], "internal failure");
        assert!(err_no_code.data.get("code").is_none());
    }
}
