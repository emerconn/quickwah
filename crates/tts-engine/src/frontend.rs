//! English G2P (`loqui-g2p`), `vocab.json` tokenization, sentence chunking, and audio post-processing.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use loqui_g2p::{Dialect, G2p, OovFallback};

use crate::TtsError;

/// Special end-of-chunk token ID (`…` in `vocab.json`) used by `KittenTTS` 2.
pub const END_TOKEN_ID: usize = 10;

/// Maximum phoneme characters per synthesis chunk (matches upstream `350`).
pub const MAX_CHUNK_PHONEMES: usize = 350;

/// Silence inserted between multi-sentence chunks (0.15 s at 24 kHz = 3600 samples).
pub const INTER_CHUNK_GAP_SECS: f32 = 0.15;

/// English G2P + `KittenTTS` 2 IPA vocabulary tokenizer.
pub struct EnglishFrontend {
    g2p: G2p,
    vocab: HashMap<char, usize>,
}

impl EnglishFrontend {
    /// Load `vocab.json` and initialize the embedded pure-Rust `loqui-g2p` English frontend.
    pub fn load(vocab_path: &Path) -> Result<Self, TtsError> {
        let raw = fs::read_to_string(vocab_path).map_err(|source| TtsError::Io {
            path: vocab_path.to_path_buf(),
            source,
        })?;
        let map: HashMap<String, usize> =
            serde_json::from_str(&raw).map_err(|e| TtsError::InvalidConfig(e.to_string()))?;
        let mut vocab = HashMap::with_capacity(map.len());
        for (k, v) in map {
            let mut chars = k.chars();
            if let (Some(ch), None) = (chars.next(), chars.next()) {
                vocab.insert(ch, v);
            }
        }
        let g2p = G2p::new(Dialect::American, OovFallback::Neural)
            .map_err(|e| TtsError::G2p(e.to_string()))?;
        Ok(Self { g2p, vocab })
    }

    /// Construct a frontend from an already-parsed vocab map (useful for tests).
    pub fn from_vocab(vocab: HashMap<char, usize>) -> Result<Self, TtsError> {
        let g2p = G2p::new(Dialect::American, OovFallback::Neural)
            .map_err(|e| TtsError::G2p(e.to_string()))?;
        Ok(Self { g2p, vocab })
    }

    /// Convert English text to Misaki IPA phonemes after lightweight spoken-symbol normalization.
    #[must_use]
    pub fn phonemize(&self, text: &str) -> String {
        let normalized = normalize_tts_text(text);
        self.g2p.phonemize(&normalized)
    }

    /// Convert text into one or more phoneme chunks (split on sentence boundaries,
    /// capped at `MAX_CHUNK_PHONEMES` characters each).
    #[must_use]
    pub fn phonemize_chunks(&self, text: &str) -> Vec<String> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Vec::new();
        }
        let sentences = split_sentences(trimmed);
        let mut chunks = Vec::new();
        let mut current = String::new();

        for sent in sentences {
            let ps = self.phonemize(sent).trim().to_owned();
            if ps.is_empty() {
                continue;
            }
            if !current.is_empty()
                && current.chars().count() + 1 + ps.chars().count() > MAX_CHUNK_PHONEMES
            {
                chunks.push(std::mem::take(&mut current));
            }
            if ps.chars().count() > MAX_CHUNK_PHONEMES {
                if !current.is_empty() {
                    chunks.push(std::mem::take(&mut current));
                }
                for sub in split_long_phonemes(&ps, MAX_CHUNK_PHONEMES) {
                    chunks.push(sub);
                }
            } else {
                if !current.is_empty() {
                    current.push(' ');
                }
                current.push_str(&ps);
            }
        }
        if !current.is_empty() {
            chunks.push(current);
        }
        chunks
    }

    /// Map a phoneme string into `KittenTTS` 2 token IDs: `[0] + ids + [10, 0]`.
    #[must_use]
    pub fn tokenize_phonemes(&self, phonemes: &str) -> Vec<usize> {
        tokenize_with_vocab(phonemes, &self.vocab)
    }
}

/// Lightweight spoken-symbol normalization for TTS inputs (e.g., `"34 °F"` -> `"34 degrees Fahrenheit"`).
///
/// Leaves ordinary prose untouched so `loqui-g2p` handles numbers, percentages, and contractions.
#[must_use]
pub fn normalize_tts_text(text: &str) -> String {
    if !text.contains('°') {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len() + 24);
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '°' {
            if !out.is_empty() && !out.ends_with(char::is_whitespace) {
                out.push(' ');
            }
            match chars.peek().copied() {
                Some('F' | 'f') => {
                    chars.next();
                    out.push_str("degrees Fahrenheit");
                }
                Some('C' | 'c') => {
                    chars.next();
                    out.push_str("degrees Celsius");
                }
                _ => {
                    out.push_str("degrees");
                }
            }
        } else {
            out.push(ch);
        }
    }
    out
}

/// Pure function mapping IPA phoneme string -> `[0] + ids + [10, 0]`.
#[must_use]
pub fn tokenize_with_vocab<S: std::hash::BuildHasher>(
    phonemes: &str,
    vocab: &HashMap<char, usize, S>,
) -> Vec<usize> {
    let comma_id = vocab.get(&',').copied();
    let mut ids = Vec::with_capacity(phonemes.chars().count() + 3);
    ids.push(0);
    for ch in phonemes.chars() {
        if let Some(&id) = vocab.get(&ch) {
            ids.push(id);
        } else if (ch == '(' || ch == ')')
            && let Some(cid) = comma_id
        {
            ids.push(cid);
        }
    }
    ids.push(END_TOKEN_ID);
    ids.push(0);
    ids
}

/// Split input text into sentences on `.`, `!`, `?`, or newlines.
#[must_use]
pub fn split_sentences(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        let is_end = matches!(b, b'.' | b'!' | b'?' | b'\n');
        if is_end {
            // Consume consecutive punctuation/closing quotes
            let mut end = i + 1;
            while end < bytes.len()
                && matches!(bytes[end], b'.' | b'!' | b'?' | b'"' | b'\'' | b')')
            {
                end += 1;
            }
            // Only split on '.' if followed by whitespace or end-of-string (avoids breaking "3.5" or "Dr.")
            let at_boundary = end == bytes.len() || bytes[end].is_ascii_whitespace();
            if b != b'.' || at_boundary {
                let seg = text[start..end].trim();
                if !seg.is_empty() {
                    out.push(seg);
                }
                start = end;
                i = end;
                continue;
            }
        }
        i += 1;
    }
    if start < text.len() {
        let seg = text[start..].trim();
        if !seg.is_empty() {
            out.push(seg);
        }
    }
    out
}

fn split_long_phonemes(ps: &str, max_chars: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut cur = String::new();
    for word in ps.split_whitespace() {
        if !cur.is_empty() && cur.chars().count() + 1 + word.chars().count() > max_chars {
            chunks.push(std::mem::take(&mut cur));
        }
        if !cur.is_empty() {
            cur.push(' ');
        }
        cur.push_str(word);
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }
    chunks
}

/// Apply `KittenTTS` 2 chunk post-processing (`model.py:_chunk`):
/// 1. Clamp to `[-1.0, 1.0]`
/// 2. Duration-based lead/trail trim (`keep_start` keeps leading pause on first chunk)
/// 3. Linear ~5 ms (`min(120, len / 8)`) fade-in and fade-out.
#[must_use]
pub fn postprocess_chunk(raw_wav: &[f32], durations: &[usize], keep_start: bool) -> Vec<f32> {
    if raw_wav.is_empty() {
        return Vec::new();
    }
    let total_dur: usize = durations.iter().sum();
    let spf = if total_dur > 0 {
        ((raw_wav.len() as f64) / (total_dur as f64)).round() as usize
    } else {
        1
    }
    .max(1);

    let lead = if keep_start {
        0
    } else {
        durations.first().copied().unwrap_or(0).saturating_sub(1) * spf
    };
    let trail = durations.last().copied().unwrap_or(0).saturating_sub(1) * spf;

    let slice = if lead + trail + spf < raw_wav.len() {
        let end = raw_wav.len() - trail;
        &raw_wav[lead..end]
    } else {
        raw_wav
    };

    let mut out: Vec<f32> = slice.iter().map(|&v| v.clamp(-1.0, 1.0)).collect();
    let fade = 120usize.min(out.len() / 8);
    if fade > 1 {
        let denom = (fade - 1) as f32;
        let len = out.len();
        for i in 0..fade {
            let g = (i as f32) / denom;
            out[i] *= g;
            out[len - 1 - i] *= g;
        }
    }
    out
}

/// Convert `[-1.0, 1.0]` float32 samples into signed 16-bit little-endian PCM.
#[must_use]
pub fn samples_to_pcm16(samples: &[f32]) -> Vec<i16> {
    samples
        .iter()
        .map(|&s| {
            let clamped = s.clamp(-1.0, 1.0);
            (clamped * 32_767.0).round() as i16
        })
        .collect()
}
