//! English G2P (`loqui-g2p`), `vocab.json` tokenization, sentence chunking, and audio post-processing.

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::OnceLock;

use loqui_g2p::{Dialect, G2p, OovFallback};
use serde::Serialize;

use crate::TtsError;

/// Special end-of-chunk token ID (`…` in `vocab.json`) used by `KittenTTS` 2.
pub const END_TOKEN_ID: usize = 10;

/// Maximum phoneme characters per synthesis chunk (matches upstream `350`).
pub const MAX_CHUNK_PHONEMES: usize = 350;

/// Silence inserted between multi-sentence chunks (0.15 s at 24 kHz = 3600 samples).
pub const INTER_CHUNK_GAP_SECS: f32 = 0.15;

/// Word-level G2P stage attribution trace produced by [`EnglishFrontend::trace_g2p_words`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct G2pWordTrace {
    /// Original surface word or symbol (e.g. `"°F"`, `"72"`, `"record"`, `"zorbulate"`).
    pub word: String,
    /// Normalized spoken form fed to G2P (e.g. `"degrees Fahrenheit"`, `"seventy-two"`).
    pub normalized: String,
    /// G2P resolution stage (`"normalized"`, `"lexicon"`, `"heteronym_pos"`, `"bart_oov"`,
    /// or `"punctuation"`).
    pub stage: String,
    /// Predicted Misaki IPA phoneme string for this word.
    pub ipa: String,
    /// Misaki vocabulary token IDs for `ipa` (without chunk BOS/EOS wrappers).
    pub token_ids: Vec<usize>,
    /// Misaki IPA character symbols corresponding 1:1 with `token_ids`.
    pub token_symbols: Vec<String>,
}

/// English G2P + `KittenTTS` 2 IPA vocabulary tokenizer.
pub struct EnglishFrontend {
    g2p: G2p,
    vocab: HashMap<char, usize>,
    inv_vocab: HashMap<usize, char>,
    /// Lazily initialized spell-out G2P used ONLY during opt-in X-Ray tracing to
    /// distinguish 0.75M BART neural OOV words from Misaki lexicon hits with zero
    /// startup or steady-state overhead when tracing is unused.
    spellout_probe: OnceLock<Option<G2p>>,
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
        let mut inv_vocab = HashMap::with_capacity(map.len());
        for (k, v) in map {
            let mut chars = k.chars();
            if let (Some(ch), None) = (chars.next(), chars.next()) {
                vocab.insert(ch, v);
                inv_vocab.insert(v, ch);
            }
        }
        let g2p = G2p::new(Dialect::American, OovFallback::Neural)
            .map_err(|e| TtsError::G2p(e.to_string()))?;
        Ok(Self {
            g2p,
            vocab,
            inv_vocab,
            spellout_probe: OnceLock::new(),
        })
    }

    /// Construct a frontend from an already-parsed vocab map (useful for tests).
    pub fn from_vocab(vocab: HashMap<char, usize>) -> Result<Self, TtsError> {
        let inv_vocab = vocab.iter().map(|(&ch, &id)| (id, ch)).collect();
        let g2p = G2p::new(Dialect::American, OovFallback::Neural)
            .map_err(|e| TtsError::G2p(e.to_string()))?;
        Ok(Self {
            g2p,
            vocab,
            inv_vocab,
            spellout_probe: OnceLock::new(),
        })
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

    /// Map a phoneme string into `(token_ids, token_symbols)` including the
    /// `[<bos>] + symbols + […, <eos>]` chunk wrappers.
    #[must_use]
    pub fn tokenize_phonemes_with_symbols(&self, phonemes: &str) -> (Vec<usize>, Vec<String>) {
        let comma_id = self.vocab.get(&',').copied();
        let cap = phonemes.chars().count() + 3;
        let mut ids = Vec::with_capacity(cap);
        let mut syms = Vec::with_capacity(cap);
        ids.push(0);
        syms.push("<bos>".to_owned());
        for ch in phonemes.chars() {
            if let Some(&id) = self.vocab.get(&ch) {
                ids.push(id);
                syms.push(ch.to_string());
            } else if (ch == '(' || ch == ')')
                && let Some(cid) = comma_id
            {
                ids.push(cid);
                syms.push(",".to_owned());
            }
        }
        ids.push(END_TOKEN_ID);
        syms.push(
            self.inv_vocab
                .get(&END_TOKEN_ID)
                .map_or_else(|| "…".to_owned(), ToString::to_string),
        );
        ids.push(0);
        syms.push("<eos>".to_owned());
        (ids, syms)
    }

    /// Map a single word's IPA string into `(token_ids, token_symbols)` without
    /// chunk BOS/EOS wrapper tokens.
    #[must_use]
    pub fn tokenize_word_ipa(&self, ipa: &str) -> (Vec<usize>, Vec<String>) {
        let comma_id = self.vocab.get(&',').copied();
        let mut ids = Vec::with_capacity(ipa.chars().count());
        let mut syms = Vec::with_capacity(ipa.chars().count());
        for ch in ipa.chars() {
            if let Some(&id) = self.vocab.get(&ch) {
                ids.push(id);
                syms.push(ch.to_string());
            } else if (ch == '(' || ch == ')')
                && let Some(cid) = comma_id
            {
                ids.push(cid);
                syms.push(",".to_owned());
            }
        }
        (ids, syms)
    }

    /// Trace English G2P word by word, returning `(normalized_text, word_traces)` with
    /// per-word stage attribution (`"normalized"`, `"lexicon"`, `"heteronym_pos"`,
    /// `"bart_oov"`, or `"punctuation"`).
    ///
    /// Intended for opt-in X-Ray tracing only; normal synthesis calls [`Self::phonemize_chunks`]
    /// directly without running attribution probes.
    #[must_use]
    pub fn trace_g2p_words(&self, text: &str) -> (String, Vec<G2pWordTrace>) {
        let (normalized_text, expansions) = normalize_tts_text_with_spans(text);
        if normalized_text.trim().is_empty() {
            return (normalized_text, Vec::new());
        }

        let neural_tokens = self.g2p.tokens(&normalized_text);
        let spellout_tokens = self.spellout_g2p().map(|g| g.tokens(&normalized_text));

        // Map each token to its byte span in `normalized_text` so we can detect tokens
        // originating from `normalize_tts_text` expansions (e.g. `°F` -> `degrees Fahrenheit`).
        let mut cursor = 0usize;
        let mut tok_spans: Vec<Option<usize>> = Vec::with_capacity(neural_tokens.len());
        for tk in &neural_tokens {
            let mut matched_exp = None;
            if !tk.text.is_empty()
                && let Some(rel) = normalized_text[cursor..].find(&tk.text)
            {
                let start = cursor + rel;
                let end = start + tk.text.len();
                cursor = end;
                matched_exp = expansions
                    .iter()
                    .position(|exp| start >= exp.expanded_start && end <= exp.expanded_end);
            }
            tok_spans.push(matched_exp);
        }

        let mut words = Vec::with_capacity(neural_tokens.len());
        let mut idx = 0usize;
        while idx < neural_tokens.len() {
            // Group all tokens produced by a single `normalize_tts_text` expansion span.
            if let Some(exp_idx) = tok_spans[idx] {
                let exp = &expansions[exp_idx];
                let mut ipa = String::new();
                while idx < neural_tokens.len() && tok_spans[idx] == Some(exp_idx) {
                    let tk = &neural_tokens[idx];
                    if !tk.phonemes.is_empty() {
                        if !ipa.is_empty() {
                            ipa.push(' ');
                        }
                        ipa.push_str(&tk.phonemes);
                    }
                    idx += 1;
                }
                let (token_ids, token_symbols) = self.tokenize_word_ipa(&ipa);
                words.push(G2pWordTrace {
                    word: exp.original.clone(),
                    normalized: exp.expanded.clone(),
                    stage: "normalized".to_owned(),
                    ipa,
                    token_ids,
                    token_symbols,
                });
                continue;
            }

            let tk = &neural_tokens[idx];
            if tk.text.trim().is_empty() {
                idx += 1;
                continue;
            }

            let is_bart_oov = spellout_tokens.as_ref().is_some_and(|sp| {
                sp.len() == neural_tokens.len() && sp[idx].phonemes != tk.phonemes
            });
            let (stage, normalized_word) = self.classify_token_stage(&tk.text, is_bart_oov);
            let (token_ids, token_symbols) = self.tokenize_word_ipa(&tk.phonemes);
            words.push(G2pWordTrace {
                word: tk.text.clone(),
                normalized: normalized_word,
                stage: stage.to_owned(),
                ipa: tk.phonemes.clone(),
                token_ids,
                token_symbols,
            });
            idx += 1;
        }

        (normalized_text, words)
    }

    fn spellout_g2p(&self) -> Option<&G2p> {
        self.spellout_probe
            .get_or_init(|| G2p::new(Dialect::American, OovFallback::SpellOut).ok())
            .as_ref()
    }

    fn classify_token_stage(&self, word: &str, is_bart_oov: bool) -> (&'static str, String) {
        if let Some(expanded) = normalize_spoken_symbol_or_number(word) {
            return ("normalized", expanded);
        }
        if is_punctuation_token(word) {
            return ("punctuation", word.to_owned());
        }
        if is_bart_oov {
            return ("bart_oov", word.to_owned());
        }
        if self.is_pos_heteronym(word) {
            return ("heteronym_pos", word.to_owned());
        }
        ("lexicon", word.to_owned())
    }

    /// Detect whether `word` has POS-dependent pronunciations in `loqui-g2p`'s Penn Treebank
    /// tagger + Misaki tagged lexicon (e.g. `"read"`, `"live"`, `"wind"`, `"record"`, `"close"`).
    ///
    /// Every probe frame places the word immediately before `.` so right-hand phonetic context
    /// (`future_vowel = None`) is identical across frames and only POS changes.
    fn is_pos_heteronym(&self, word: &str) -> bool {
        if word.len() < 2 || !word.bytes().all(|b| b.is_ascii_alphabetic()) {
            return false;
        }
        let lower = word.to_ascii_lowercase();
        let frames = [
            format!("the {lower}."),
            format!("to {lower}."),
            format!("he has {lower}."),
            format!("it is {lower}."),
        ];
        let mut first: Option<String> = None;
        for frame in &frames {
            let toks = self.g2p.tokens(frame);
            // Word sits right before the trailing "." token.
            let Some(word_tok) = toks
                .iter()
                .rev()
                .find(|t| t.text.eq_ignore_ascii_case(&lower))
            else {
                continue;
            };
            if word_tok.phonemes.is_empty() {
                continue;
            }
            match &first {
                None => first = Some(word_tok.phonemes.clone()),
                Some(prev) if prev != &word_tok.phonemes => return true,
                Some(_) => {}
            }
        }
        false
    }
}

struct NormalizationSpan {
    original: String,
    expanded: String,
    expanded_start: usize,
    expanded_end: usize,
}

fn normalize_tts_text_with_spans(text: &str) -> (String, Vec<NormalizationSpan>) {
    if !text.contains('°') {
        return (text.to_owned(), Vec::new());
    }
    let mut out = String::with_capacity(text.len() + 24);
    let mut spans = Vec::new();
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '°' {
            if !out.is_empty() && !out.ends_with(char::is_whitespace) {
                out.push(' ');
            }
            let start = out.len();
            let (orig, expanded) = match chars.peek().copied() {
                Some(unit @ ('F' | 'f')) => {
                    chars.next();
                    (format!("°{unit}"), "degrees Fahrenheit")
                }
                Some(unit @ ('C' | 'c')) => {
                    chars.next();
                    (format!("°{unit}"), "degrees Celsius")
                }
                _ => ("°".to_owned(), "degrees"),
            };
            out.push_str(expanded);
            let end = out.len();
            spans.push(NormalizationSpan {
                original: orig,
                expanded: expanded.to_owned(),
                expanded_start: start,
                expanded_end: end,
            });
        } else {
            out.push(ch);
        }
    }
    (out, spans)
}

fn is_punctuation_token(word: &str) -> bool {
    !word.is_empty()
        && word.chars().all(|c| {
            !c.is_alphanumeric() && !matches!(c, '$' | '£' | '€' | '%' | '&' | '+' | '@' | '°')
        })
}

fn normalize_spoken_symbol_or_number(word: &str) -> Option<String> {
    match word {
        "$" => return Some("dollar".to_owned()),
        "£" => return Some("pound".to_owned()),
        "€" => return Some("euro".to_owned()),
        "%" => return Some("percent".to_owned()),
        "&" => return Some("and".to_owned()),
        "+" => return Some("plus".to_owned()),
        "@" => return Some("at".to_owned()),
        _ => {}
    }
    if !word.bytes().any(|b| b.is_ascii_digit()) {
        return None;
    }
    let clean = word.replace(',', "");
    if let Ok(n) = clean.parse::<u64>()
        && n <= 999_999_999_999
    {
        return Some(loqui_g2p::numbers::cardinal(n));
    }
    Some(word.to_owned())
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

/// Encode mono `[-1.0, 1.0]` float32 audio samples into a 44-byte RIFF/WAVE PCM16 LE
/// byte buffer ready for browser `<audio>` playback.
#[must_use]
pub fn samples_to_wav_bytes(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    const NUM_CHANNELS: u16 = 1;
    const BITS_PER_SAMPLE: u16 = 16;
    const HEADER_BYTES: usize = 44;

    let pcm16 = samples_to_pcm16(samples);
    let data_bytes_usize = pcm16.len().saturating_mul(2);
    let data_bytes = u32::try_from(data_bytes_usize).unwrap_or(u32::MAX);
    let riff_chunk_size = 36u32.saturating_add(data_bytes);
    let block_align = NUM_CHANNELS * (BITS_PER_SAMPLE / 8);
    let byte_rate = sample_rate.saturating_mul(u32::from(block_align));

    let mut wav = Vec::with_capacity(HEADER_BYTES + data_bytes_usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_chunk_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    wav.extend_from_slice(&NUM_CHANNELS.to_le_bytes());
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&block_align.to_le_bytes());
    wav.extend_from_slice(&BITS_PER_SAMPLE.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for sample in pcm16 {
        wav.extend_from_slice(&sample.to_le_bytes());
    }
    wav
}
