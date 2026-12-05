//! Incremental 2-pass local-agreement streaming transcription for Cactus Whistle.
//!
//! Implements the streaming algorithm specified in `docs/WHISTLE_SPEC.md` §9:
//! - Sample-driven decode cadence (`min_audio_ms`, `step_interval_ms`)
//! - 2-pass local agreement on normalized word stems (committing the newer pass's surface form)
//! - Language auto-detection lock after the first non-empty pass
//! - Sliding-window carry-over for utterances exceeding `max_window_ms` (<= 30 s) with
//!   `window_overlap_ms` tail retention and 1..=3 word boundary deduplication

use std::sync::Arc;
use std::time::Instant;

use crate::audio;
use crate::{
    InferenceWorkspace, Language, MAX_DECODER_LAYERS, MIN_DECODER_LAYERS, Result,
    TranscribeOptions, Transcript, WhistleError, WhistleModel,
};

/// Minimum allowed `step_interval_ms` (250 ms).
pub const MIN_STEP_INTERVAL_MS: u64 = 250;

/// Maximum allowed `max_window_ms` (30 s Whistle single-pass limit).
pub const MAX_WINDOW_MS: u64 = 30_000;

/// Samples per millisecond at 16 kHz.
const SAMPLES_PER_MS: usize = audio::SAMPLE_RATE / 1000;

/// Minimum total audio required on [`StreamSession::finish`] to run a final decode (100 ms).
const MIN_FINISH_AUDIO_SAMPLES: usize = 100 * SAMPLES_PER_MS;

/// Maximum number of overlapping boundary words deduplicated across a window roll.
const MAX_OVERLAP_DEDUP_WORDS: usize = 3;

/// Configuration for [`StreamSession`] incremental transcription.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamConfig {
    /// Minimum audio (ms) buffered before the first interim pass (default: `1000`).
    pub min_audio_ms: u64,
    /// New audio (ms) required between interim passes (default: `1000`, min: `250`).
    pub step_interval_ms: u64,
    /// Active window roll threshold (ms) before sliding-window carry-over (default: `28_000`, max: `30_000`).
    pub max_window_ms: u64,
    /// Tail audio overlap (ms) retained across a window roll (default: `1500`).
    pub window_overlap_ms: u64,
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self {
            min_audio_ms: 1000,
            step_interval_ms: 1000,
            max_window_ms: 28_000,
            window_overlap_ms: 1500,
        }
    }
}

impl StreamConfig {
    /// Validates streaming configuration bounds.
    pub fn validate(&self) -> Result<()> {
        if self.step_interval_ms < MIN_STEP_INTERVAL_MS {
            return Err(WhistleError::InvalidStreamConfig(format!(
                "step_interval_ms {} must be >= {MIN_STEP_INTERVAL_MS}",
                self.step_interval_ms
            )));
        }
        if self.max_window_ms > MAX_WINDOW_MS {
            return Err(WhistleError::InvalidStreamConfig(format!(
                "max_window_ms {} must be <= {MAX_WINDOW_MS}",
                self.max_window_ms
            )));
        }
        if self.window_overlap_ms >= self.max_window_ms {
            return Err(WhistleError::InvalidStreamConfig(format!(
                "window_overlap_ms {} must be < max_window_ms {}",
                self.window_overlap_ms, self.max_window_ms
            )));
        }
        Ok(())
    }
}

/// Incremental transcription update produced by a single streaming decode pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamDelta {
    /// Newly committed words from this pass (empty if only `pending` updated).
    pub committed: String,
    /// Cumulative confirmed (immutable) transcript across the whole stream so far.
    pub confirmed_text: String,
    /// Unconfirmed trailing hypothesis from the latest pass.
    pub pending: String,
    /// Detected or forced language (if known).
    pub language: Option<Language>,
    /// Wall-clock duration of this decode pass in milliseconds.
    pub pass_ms: u64,
}

impl StreamDelta {
    /// Returns the full hypothesis combining `confirmed_text` and `pending`.
    #[must_use]
    pub fn full_text(&self) -> String {
        match (self.confirmed_text.is_empty(), self.pending.is_empty()) {
            (true, true) => String::new(),
            (false, true) => self.confirmed_text.clone(),
            (true, false) => self.pending.clone(),
            (false, false) => {
                let mut out =
                    String::with_capacity(self.confirmed_text.len() + 1 + self.pending.len());
                out.push_str(&self.confirmed_text);
                out.push(' ');
                out.push_str(&self.pending);
                out
            }
        }
    }
}

/// Stateful incremental transcription session for 16 kHz mono PCM audio.
#[derive(Debug)]
pub struct StreamSession {
    model: Arc<WhistleModel>,
    opts: TranscribeOptions,
    ws: InferenceWorkspace,

    min_audio_samples: usize,
    step_interval_samples: usize,
    max_window_samples: usize,
    window_overlap_samples: usize,

    window_buf: Vec<f32>,
    samples_since_last_pass: usize,
    total_samples_pushed: u64,
    has_decoded_in_window: bool,
    has_rolled: bool,

    detected_language: Option<Language>,
    agreement: AgreementState,
    last_pass_text: String,
    last_pass_tokens: Vec<u32>,
}

impl StreamSession {
    /// Creates a new streaming session after validating `opts.layers` and `config`.
    pub fn new(
        model: Arc<WhistleModel>,
        opts: TranscribeOptions,
        config: StreamConfig,
        ws: InferenceWorkspace,
    ) -> Result<Self> {
        if !(MIN_DECODER_LAYERS..=MAX_DECODER_LAYERS).contains(&opts.layers) {
            return Err(WhistleError::InvalidLayerCount {
                requested: opts.layers,
                min: MIN_DECODER_LAYERS,
                max: MAX_DECODER_LAYERS,
            });
        }
        config.validate()?;

        let min_audio_samples = ms_to_samples(config.min_audio_ms);
        let step_interval_samples = ms_to_samples(config.step_interval_ms);
        let max_window_samples = ms_to_samples(config.max_window_ms).min(audio::MAX_AUDIO_SAMPLES);
        let window_overlap_samples = ms_to_samples(config.window_overlap_ms);
        let initial_cap = max_window_samples.min(64_000);
        let detected_language = opts.language;

        Ok(Self {
            model,
            opts,
            ws,
            min_audio_samples,
            step_interval_samples,
            max_window_samples,
            window_overlap_samples,
            window_buf: Vec::with_capacity(initial_cap),
            samples_since_last_pass: 0,
            total_samples_pushed: 0,
            has_decoded_in_window: false,
            has_rolled: false,
            detected_language,
            agreement: AgreementState::default(),
            last_pass_text: String::new(),
            last_pass_tokens: Vec::new(),
        })
    }

    /// Appends 16 kHz mono `i16` PCM samples and runs any due decode passes or window rolls.
    pub fn push_pcm_i16(&mut self, samples: &[i16]) -> Vec<StreamDelta> {
        let mut deltas = Vec::new();
        let mut offset = 0usize;

        while offset < samples.len() {
            let space = self
                .max_window_samples
                .saturating_sub(self.window_buf.len());
            let take = (samples.len() - offset).min(space);
            self.window_buf.extend(
                samples[offset..offset + take]
                    .iter()
                    .map(|&s| f32::from(s) / 32768.0),
            );
            self.samples_since_last_pass += take;
            self.total_samples_pushed += take as u64;
            offset += take;

            self.maybe_step_or_roll(&mut deltas);
        }

        deltas
    }

    /// Appends 16 kHz mono `f32` PCM samples (in `[-1.0, 1.0]`) and runs any due decode passes
    /// or window rolls.
    pub fn push_pcm_f32(&mut self, samples: &[f32]) -> Vec<StreamDelta> {
        let mut deltas = Vec::new();
        let mut offset = 0usize;

        while offset < samples.len() {
            let space = self
                .max_window_samples
                .saturating_sub(self.window_buf.len());
            let take = (samples.len() - offset).min(space);
            self.window_buf
                .extend_from_slice(&samples[offset..offset + take]);
            self.samples_since_last_pass += take;
            self.total_samples_pushed += take as u64;
            offset += take;

            self.maybe_step_or_roll(&mut deltas);
        }

        deltas
    }

    /// Returns the cumulative confirmed (immutable) transcript text so far.
    #[must_use]
    pub fn confirmed_text(&self) -> &str {
        self.agreement.confirmed_text()
    }

    /// Returns the detected or forced language, if known.
    #[must_use]
    pub const fn language(&self) -> Option<Language> {
        self.detected_language
    }

    /// Finalizes the stream, decoding any remaining audio and returning the complete transcript.
    pub fn finish(self) -> Result<String> {
        let (transcript, _ws) = self.finish_with_workspace()?;
        Ok(transcript.text)
    }

    /// Finalizes the stream, returning both the full [`Transcript`] and the reusable
    /// [`InferenceWorkspace`].
    pub fn finish_with_workspace(mut self) -> Result<(Transcript, InferenceWorkspace)> {
        if self.total_samples_pushed >= MIN_FINISH_AUDIO_SAMPLES as u64 {
            if self.samples_since_last_pass > 0 {
                let transcript =
                    self.model
                        .transcribe(&self.window_buf, &self.opts, &mut self.ws)?;
                if !transcript.text.trim().is_empty() && self.detected_language.is_none() {
                    self.detected_language = Some(transcript.language);
                    self.opts.language = Some(transcript.language);
                }
                let _ = self.agreement.apply_pass(&transcript.text, true);
                self.last_pass_text = transcript.text;
                self.last_pass_tokens = transcript.tokens;
            } else {
                let _ = self.agreement.commit_pending();
            }
        }

        let text = self.agreement.confirmed_text;
        let language = self
            .detected_language
            .or(self.opts.language)
            .unwrap_or(Language::En);
        let tokens = if text.is_empty() {
            Vec::new()
        } else if !self.has_rolled && text == self.last_pass_text {
            self.last_pass_tokens
        } else {
            self.model.cact().tokenizer.encode(&text)
        };

        Ok((
            Transcript {
                text,
                language,
                tokens,
            },
            self.ws,
        ))
    }

    /// Consumes the session without finalizing and returns its reusable [`InferenceWorkspace`].
    #[must_use]
    pub fn into_workspace(self) -> InferenceWorkspace {
        self.ws
    }

    fn maybe_step_or_roll(&mut self, deltas: &mut Vec<StreamDelta>) {
        if self.window_buf.len() >= self.max_window_samples {
            if self.samples_since_last_pass > 0 {
                if let Some(delta) = self.run_pass(true) {
                    deltas.push(delta);
                }
            } else {
                let committed = self.agreement.commit_pending();
                if !committed.is_empty() {
                    deltas.push(StreamDelta {
                        committed,
                        confirmed_text: self.agreement.confirmed_text().to_owned(),
                        pending: String::new(),
                        language: self.detected_language,
                        pass_ms: 0,
                    });
                }
            }
            self.roll_window();
            return;
        }

        let should_decode = if self.has_decoded_in_window {
            self.samples_since_last_pass >= self.step_interval_samples
        } else if self.has_rolled {
            self.samples_since_last_pass >= self.step_interval_samples
                && self.window_buf.len() >= self.min_audio_samples
        } else {
            self.window_buf.len() >= self.min_audio_samples
        };

        if should_decode && let Some(delta) = self.run_pass(false) {
            deltas.push(delta);
        }
    }

    fn run_pass(&mut self, commit_all: bool) -> Option<StreamDelta> {
        let start = Instant::now();
        let Ok(transcript) = self
            .model
            .transcribe(&self.window_buf, &self.opts, &mut self.ws)
        else {
            return None;
        };
        let pass_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);

        self.samples_since_last_pass = 0;
        self.has_decoded_in_window = true;

        if !transcript.text.trim().is_empty() && self.detected_language.is_none() {
            self.detected_language = Some(transcript.language);
            self.opts.language = Some(transcript.language);
        }

        let (committed, pending) = self.agreement.apply_pass(&transcript.text, commit_all);
        self.last_pass_text = transcript.text;
        self.last_pass_tokens = transcript.tokens;

        Some(StreamDelta {
            committed,
            confirmed_text: self.agreement.confirmed_text().to_owned(),
            pending,
            language: self.detected_language,
            pass_ms,
        })
    }

    fn roll_window(&mut self) {
        self.agreement.on_window_roll();

        if self.window_overlap_samples == 0 {
            self.window_buf.clear();
        } else if self.window_buf.len() > self.window_overlap_samples {
            let drain_end = self.window_buf.len() - self.window_overlap_samples;
            self.window_buf.drain(..drain_end);
        }

        self.samples_since_last_pass = 0;
        self.has_decoded_in_window = false;
        self.has_rolled = true;
    }
}

/// Pure 2-pass local agreement and window-roll boundary deduplication state machine.
#[derive(Debug, Default)]
struct AgreementState {
    confirmed_words: Vec<String>,
    confirmed_text: String,
    prev_words: Vec<String>,
    committed_in_window: usize,
    roll_boundary_tail: Vec<String>,
}

impl AgreementState {
    fn confirmed_text(&self) -> &str {
        &self.confirmed_text
    }

    fn apply_pass(&mut self, raw_text: &str, commit_all: bool) -> (String, String) {
        let raw_words: Vec<&str> = raw_text.split_whitespace().collect();
        let skip = if self.roll_boundary_tail.is_empty() {
            0
        } else {
            overlap_prefix_len(&self.roll_boundary_tail, &raw_words)
        };
        let cur_words: Vec<String> = raw_words[skip..].iter().map(|&w| w.to_owned()).collect();

        let committed = if commit_all {
            if self.committed_in_window < cur_words.len() {
                let newly = self.append_confirmed(&cur_words[self.committed_in_window..]);
                self.committed_in_window = cur_words.len();
                newly
            } else {
                String::new()
            }
        } else {
            let max_common = self.prev_words.len().min(cur_words.len());
            let mut agree_len = self.committed_in_window;
            while agree_len < max_common
                && stems_equal(&self.prev_words[agree_len], &cur_words[agree_len])
            {
                agree_len += 1;
            }
            if agree_len > self.committed_in_window {
                let newly = self.append_confirmed(&cur_words[self.committed_in_window..agree_len]);
                self.committed_in_window = agree_len;
                newly
            } else {
                String::new()
            }
        };

        let pending = if commit_all || self.committed_in_window >= cur_words.len() {
            String::new()
        } else {
            cur_words[self.committed_in_window..].join(" ")
        };

        self.prev_words = cur_words;
        (committed, pending)
    }

    fn commit_pending(&mut self) -> String {
        if self.committed_in_window >= self.prev_words.len() {
            return String::new();
        }
        let start = self.committed_in_window;
        let newly = self.prev_words[start..].join(" ");
        if !self.confirmed_text.is_empty() {
            self.confirmed_text.push(' ');
        }
        self.confirmed_text.push_str(&newly);
        self.confirmed_words
            .extend(self.prev_words[start..].iter().cloned());
        self.committed_in_window = self.prev_words.len();
        newly
    }

    fn on_window_roll(&mut self) {
        let keep = self.confirmed_words.len().min(MAX_OVERLAP_DEDUP_WORDS);
        self.roll_boundary_tail.clear();
        self.roll_boundary_tail
            .extend_from_slice(&self.confirmed_words[self.confirmed_words.len() - keep..]);
        self.prev_words.clear();
        self.committed_in_window = 0;
    }

    fn append_confirmed(&mut self, words: &[String]) -> String {
        if words.is_empty() {
            return String::new();
        }
        let joined = words.join(" ");
        if !self.confirmed_text.is_empty() {
            self.confirmed_text.push(' ');
        }
        self.confirmed_text.push_str(&joined);
        self.confirmed_words.extend(words.iter().cloned());
        joined
    }
}

fn ms_to_samples(ms: u64) -> usize {
    usize::try_from(ms.saturating_mul(SAMPLES_PER_MS as u64)).unwrap_or(usize::MAX)
}

fn normalize_stem(word: &str) -> String {
    word.trim_end_matches(['.', ',', '!', '?', ';', ':'])
        .to_lowercase()
}

fn stems_equal(a: &str, b: &str) -> bool {
    let sa = normalize_stem(a);
    let sb = normalize_stem(b);
    if sa.is_empty() && sb.is_empty() {
        a == b
    } else {
        sa == sb
    }
}

fn overlap_prefix_len(boundary_tail: &[String], words: &[&str]) -> usize {
    let max_k = MAX_OVERLAP_DEDUP_WORDS
        .min(boundary_tail.len())
        .min(words.len());
    for k in (1..=max_k).rev() {
        let tail_slice = &boundary_tail[boundary_tail.len() - k..];
        let matched = tail_slice
            .iter()
            .zip(&words[..k])
            .all(|(t, w)| stems_equal(t, w));
        if matched {
            return k;
        }
    }
    0
}

const _: () = {
    const fn assert_send<T: Send>() {}
    assert_send::<StreamConfig>();
    assert_send::<StreamDelta>();
    assert_send::<StreamSession>();
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_defaults_and_validation() {
        let cfg = StreamConfig::default();
        assert_eq!(cfg.min_audio_ms, 1000);
        assert_eq!(cfg.step_interval_ms, 1000);
        assert_eq!(cfg.max_window_ms, 28_000);
        assert_eq!(cfg.window_overlap_ms, 1500);
        assert!(cfg.validate().is_ok());

        // Boundary valid values
        assert!(
            StreamConfig {
                min_audio_ms: 0,
                step_interval_ms: 250,
                max_window_ms: 30_000,
                window_overlap_ms: 29_999,
            }
            .validate()
            .is_ok()
        );

        // step_interval_ms < 250
        let err = StreamConfig {
            step_interval_ms: 249,
            ..StreamConfig::default()
        }
        .validate()
        .expect_err("step_interval_ms < 250 must fail");
        assert!(matches!(err, WhistleError::InvalidStreamConfig(_)));

        // max_window_ms > 30_000
        let err = StreamConfig {
            max_window_ms: 30_001,
            ..StreamConfig::default()
        }
        .validate()
        .expect_err("max_window_ms > 30_000 must fail");
        assert!(matches!(err, WhistleError::InvalidStreamConfig(_)));

        // window_overlap_ms >= max_window_ms
        let err = StreamConfig {
            max_window_ms: 5000,
            window_overlap_ms: 5000,
            ..StreamConfig::default()
        }
        .validate()
        .expect_err("window_overlap_ms == max_window_ms must fail");
        assert!(matches!(err, WhistleError::InvalidStreamConfig(_)));

        let err = StreamConfig {
            max_window_ms: 5000,
            window_overlap_ms: 6000,
            ..StreamConfig::default()
        }
        .validate()
        .expect_err("window_overlap_ms > max_window_ms must fail");
        assert!(matches!(err, WhistleError::InvalidStreamConfig(_)));

        // max_window_ms == 0 rejected by window_overlap_ms >= max_window_ms
        let err = StreamConfig {
            max_window_ms: 0,
            window_overlap_ms: 0,
            ..StreamConfig::default()
        }
        .validate()
        .expect_err("max_window_ms == 0 must fail");
        assert!(matches!(err, WhistleError::InvalidStreamConfig(_)));
    }

    #[test]
    fn stream_delta_full_text_joining() {
        let mk = |confirmed: &str, pending: &str| StreamDelta {
            committed: String::new(),
            confirmed_text: confirmed.to_owned(),
            pending: pending.to_owned(),
            language: Some(Language::En),
            pass_ms: 10,
        };
        assert_eq!(mk("", "").full_text(), "");
        assert_eq!(mk("Hello", "").full_text(), "Hello");
        assert_eq!(mk("", "world").full_text(), "world");
        assert_eq!(mk("Hello", "world").full_text(), "Hello world");
    }

    #[test]
    fn two_pass_local_agreement_surface_form_and_punctuation() {
        let mut st = AgreementState::default();

        // Pass 1: nothing committed yet, everything is pending.
        let (committed, pending) = st.apply_pass("And so my fellow", false);
        assert_eq!(committed, "");
        assert_eq!(pending, "And so my fellow");
        assert_eq!(st.confirmed_text(), "");

        // Pass 2: stems match for first 4 words despite comma & case change on newer pass.
        // Newer pass's surface form ("so,") must be committed.
        let (committed, pending) = st.apply_pass("And so, MY fellow Americans", false);
        assert_eq!(committed, "And so, MY fellow");
        assert_eq!(pending, "Americans");
        assert_eq!(st.confirmed_text(), "And so, MY fellow");

        // Pass 3: punctuation updated on "Americans!" and new words appended.
        let (committed, pending) = st.apply_pass("And so, my fellow Americans! Ask not", false);
        assert_eq!(committed, "Americans!");
        assert_eq!(pending, "Ask not");
        assert_eq!(st.confirmed_text(), "And so, MY fellow Americans!");

        // Pass 4: trailing word changes ("not" -> "now"), only "Ask" agrees.
        let (committed, pending) =
            st.apply_pass("And so, my fellow Americans! Ask now what", false);
        assert_eq!(committed, "Ask");
        assert_eq!(pending, "now what");
        assert_eq!(st.confirmed_text(), "And so, MY fellow Americans! Ask");

        // Final commit_all flushes remaining tail.
        let (committed, pending) =
            st.apply_pass("And so, my fellow Americans! Ask not what your", true);
        assert_eq!(committed, "not what your");
        assert_eq!(pending, "");
        assert_eq!(
            st.confirmed_text(),
            "And so, MY fellow Americans! Ask not what your"
        );
    }

    #[test]
    fn window_roll_overlap_dedup_one_to_three_words() {
        // 1-word overlap (with punctuation & casing differences)
        let mut st = AgreementState::default();
        let _ = st.apply_pass("alpha beta gamma.", true);
        st.on_window_roll();
        let (committed, pending) = st.apply_pass("GAMMA delta epsilon", false);
        assert_eq!(committed, "");
        assert_eq!(pending, "delta epsilon");
        let (committed, pending) = st.apply_pass("Gamma, delta epsilon zeta", false);
        assert_eq!(committed, "delta epsilon");
        assert_eq!(pending, "zeta");
        assert_eq!(st.confirmed_text(), "alpha beta gamma. delta epsilon");

        // 2-word overlap
        let mut st = AgreementState::default();
        let _ = st.apply_pass("do for your country.", true);
        st.on_window_roll();
        let (committed, pending) = st.apply_pass("your country today is", false);
        assert_eq!(committed, "");
        assert_eq!(pending, "today is");
        let (committed, pending) = st.apply_pass("your country, today is great", true);
        assert_eq!(committed, "today is great");
        assert_eq!(pending, "");
        assert_eq!(st.confirmed_text(), "do for your country. today is great");

        // 3-word overlap
        let mut st = AgreementState::default();
        let _ = st.apply_pass("one two three four", true);
        st.on_window_roll();
        let (committed, pending) = st.apply_pass("two three four five six", true);
        assert_eq!(committed, "five six");
        assert_eq!(pending, "");
        assert_eq!(st.confirmed_text(), "one two three four five six");

        // 0-word overlap (no false stripping)
        let mut st = AgreementState::default();
        let _ = st.apply_pass("one two three", true);
        st.on_window_roll();
        let (committed, pending) = st.apply_pass("four five", true);
        assert_eq!(committed, "four five");
        assert_eq!(pending, "");
        assert_eq!(st.confirmed_text(), "one two three four five");
    }

    #[test]
    fn shorter_hypothesis_does_not_panic_or_regress_confirmed() {
        let mut st = AgreementState::default();
        let _ = st.apply_pass("one two three four", false);
        let _ = st.apply_pass("one two three four five", false);
        assert_eq!(st.confirmed_text(), "one two three four");

        // Model suddenly produces a shorter hypothesis than committed_in_window
        let (committed, pending) = st.apply_pass("one two", false);
        assert_eq!(committed, "");
        assert_eq!(pending, "");
        assert_eq!(st.confirmed_text(), "one two three four");
    }

    #[test]
    fn commit_pending_flushes_without_new_pass() {
        let mut st = AgreementState::default();
        let _ = st.apply_pass("hello world", false);
        assert_eq!(st.confirmed_text(), "");
        let committed = st.commit_pending();
        assert_eq!(committed, "hello world");
        assert_eq!(st.confirmed_text(), "hello world");
        assert_eq!(st.commit_pending(), "");
    }
}
