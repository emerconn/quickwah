//! Incremental 2-pass local-agreement streaming transcription for Cactus Whistle.
//!
//! Implements the streaming algorithm specified in `docs/WHISTLE_SPEC.md` §9:
//! - Sample-driven decode cadence (`min_audio_ms`, `step_interval_ms`)
//! - 2-pass local agreement on normalized word stems (committing the newer pass's surface form)
//! - Language auto-detection lock after the first non-empty pass
//! - Sliding-window carry-over for utterances exceeding `max_window_ms` (<= 30 s) with
//!   `window_overlap_ms` tail retention and 1..=3 word boundary deduplication

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::audio;
use crate::beam;
use crate::decoder;
use crate::encoder;
use crate::trace::{self, SttTurnTrace};
use crate::{
    InferenceWorkspace, Language, MAX_DECODER_LAYERS, MIN_DECODER_LAYERS, Result,
    TranscribeOptions, Transcript, WhistleError, WhistleModel,
};

/// Minimum allowed `step_interval_ms` (250 ms).
pub const MIN_STEP_INTERVAL_MS: u64 = 250;

/// Maximum allowed `max_window_ms` (30 s Whistle single-pass limit).
pub const MAX_WINDOW_MS: u64 = 30_000;

/// Default decoder layer count for lightweight interim passes (`4`).
pub const DEFAULT_INTERIM_LAYERS: Option<usize> = Some(4);

/// Default beam width for lightweight interim passes (`1`, greedy decode).
pub const DEFAULT_INTERIM_BEAM_SIZE: usize = 1;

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
    /// Optional reduced decoder layer count for interim passes (default: `Some(4)`).
    ///
    /// Clamped to `min(opts.layers, interim_layers)` at runtime. Must be in `2..=8` when `Some`;
    /// `None` runs interim passes at full `opts.layers`.
    pub interim_layers: Option<usize>,
    /// Beam width for interim passes (default: `1`, greedy decode; must be `>= 1`).
    ///
    /// Final passes (`finish` / `finish_with_workspace`) always run at full `opts.layers` and
    /// full beam width (`5`).
    pub interim_beam_size: usize,
    /// Reuse cached encoder state from the previous interim pass on `finish` when all
    /// trailing audio appended since that pass is pure silence (default: `false`).
    pub reuse_encoder_on_silence: bool,
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self {
            min_audio_ms: 1000,
            step_interval_ms: 1000,
            max_window_ms: 28_000,
            window_overlap_ms: 1500,
            interim_layers: DEFAULT_INTERIM_LAYERS,
            interim_beam_size: DEFAULT_INTERIM_BEAM_SIZE,
            reuse_encoder_on_silence: false,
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
        if let Some(layers) = self.interim_layers
            && !(MIN_DECODER_LAYERS..=MAX_DECODER_LAYERS).contains(&layers)
        {
            return Err(WhistleError::InvalidStreamConfig(format!(
                "interim_layers {layers} must be in {MIN_DECODER_LAYERS}..={MAX_DECODER_LAYERS}"
            )));
        }
        if self.interim_beam_size == 0 {
            return Err(WhistleError::InvalidStreamConfig(
                "interim_beam_size must be >= 1".to_owned(),
            ));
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

/// Cached encoder output and partially projected cross-attention K/V cache
/// from the most recent interim pass on `window_buf`, enabling zero-re-encode
/// promotion to full quality in [`StreamSession::finish_with_workspace`] when
/// no new audio arrives after the interim pass.
#[derive(Debug)]
struct CachedEncoderState {
    window_samples: usize,
    is_silence: bool,
    enc_out: Vec<f32>,
    t_enc: usize,
    cross: encoder::CrossAttentionCache,
    projected_layers_mask: u8,
}

fn layers_to_mask(layers: &[usize]) -> u8 {
    let mut mask = 0u8;
    for &l in layers {
        if l < 8 {
            mask |= 1u8 << l;
        }
    }
    mask
}

fn missing_layers(required: &[usize], projected_mask: u8) -> Vec<usize> {
    required
        .iter()
        .copied()
        .filter(|&l| l >= 8 || (projected_mask & (1u8 << l)) == 0)
        .collect()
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
    interim_layers: usize,
    interim_beam_size: usize,
    reuse_encoder_on_silence: bool,

    window_buf: Vec<f32>,
    overflow_buf: Vec<f32>,
    samples_since_last_pass: usize,
    total_samples_pushed: u64,
    has_decoded_in_window: bool,
    has_rolled: bool,
    last_full_pass_samples: Option<usize>,

    detected_language: Option<Language>,
    agreement: AgreementState,
    last_pass_text: String,
    last_pass_tokens: Vec<u32>,
    cached_encoder: Option<CachedEncoderState>,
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
        let interim_layers = config
            .interim_layers
            .map_or(opts.layers, |l| opts.layers.min(l));
        let interim_beam_size = config.interim_beam_size;
        let reuse_encoder_on_silence = config.reuse_encoder_on_silence;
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
            interim_layers,
            interim_beam_size,
            reuse_encoder_on_silence,
            window_buf: Vec::with_capacity(initial_cap),
            overflow_buf: Vec::new(),
            samples_since_last_pass: 0,
            total_samples_pushed: 0,
            has_decoded_in_window: false,
            has_rolled: false,
            last_full_pass_samples: None,
            detected_language,
            agreement: AgreementState::default(),
            last_pass_text: String::new(),
            last_pass_tokens: Vec::new(),
            cached_encoder: None,
        })
    }

    /// Appends 16 kHz mono `i16` PCM samples and runs any due decode passes or window rolls.
    pub fn push_pcm_i16(&mut self, samples: &[i16]) -> Vec<StreamDelta> {
        self.push_pcm_i16_inner(samples, None, None)
            .expect("uncancellable push_pcm_i16 cannot be cancelled")
    }

    /// Appends 16 kHz mono `i16` PCM samples and runs any due decode passes or window rolls,
    /// cooperatively aborting with [`WhistleError::Cancelled`] if `cancel` becomes `true`.
    ///
    /// When cancelled mid-pass, all pushed samples remain buffered in this session and
    /// `confirmed_text` / workspace state stay valid so [`Self::finish_with_workspace`]
    /// can be called immediately afterwards.
    pub fn push_pcm_i16_cancellable(
        &mut self,
        samples: &[i16],
        cancel: &AtomicBool,
    ) -> Result<Vec<StreamDelta>> {
        self.push_pcm_i16_inner(samples, Some(cancel), None)
    }

    /// Appends 16 kHz mono `i16` PCM samples and runs any due decode passes or window rolls,
    /// supporting both cooperative cancellation (`cancel`) and in-flight promotion to a
    /// full-quality final decode (`upgrade_to_final`).
    ///
    /// When `upgrade_to_final` becomes `true` while an interim pass is encoding or running
    /// greedy decode (and `cancel` is `false`), the pass finishes encoding, skips or aborts
    /// greedy decode, projects only the remaining cross-attention layers, and runs full
    /// 5-beam decode directly so [`Self::finish_with_workspace`] returns immediately.
    pub fn push_pcm_i16_with_signals(
        &mut self,
        samples: &[i16],
        cancel: &AtomicBool,
        upgrade_to_final: &AtomicBool,
    ) -> Result<Vec<StreamDelta>> {
        self.push_pcm_i16_inner(samples, Some(cancel), Some(upgrade_to_final))
    }

    /// Appends 16 kHz mono `f32` PCM samples (in `[-1.0, 1.0]`) and runs any due decode passes
    /// or window rolls.
    pub fn push_pcm_f32(&mut self, samples: &[f32]) -> Vec<StreamDelta> {
        self.push_pcm_f32_inner(samples, None, None)
            .expect("uncancellable push_pcm_f32 cannot be cancelled")
    }

    /// Appends 16 kHz mono `f32` PCM samples (in `[-1.0, 1.0]`) and runs any due decode passes
    /// or window rolls, cooperatively aborting with [`WhistleError::Cancelled`] if `cancel`
    /// becomes `true`.
    ///
    /// When cancelled mid-pass, all pushed samples remain buffered in this session and
    /// `confirmed_text` / workspace state stay valid so [`Self::finish_with_workspace`]
    /// can be called immediately afterwards.
    pub fn push_pcm_f32_cancellable(
        &mut self,
        samples: &[f32],
        cancel: &AtomicBool,
    ) -> Result<Vec<StreamDelta>> {
        self.push_pcm_f32_inner(samples, Some(cancel), None)
    }

    /// Appends 16 kHz mono `f32` PCM samples (in `[-1.0, 1.0]`) and runs any due decode passes
    /// or window rolls, supporting both cooperative cancellation (`cancel`) and in-flight
    /// promotion to a full-quality final decode (`upgrade_to_final`).
    ///
    /// When `upgrade_to_final` becomes `true` while an interim pass is encoding or running
    /// greedy decode (and `cancel` is `false`), the pass finishes encoding, skips or aborts
    /// greedy decode, projects only the remaining cross-attention layers, and runs full
    /// 5-beam decode directly so [`Self::finish_with_workspace`] returns immediately.
    pub fn push_pcm_f32_with_signals(
        &mut self,
        samples: &[f32],
        cancel: &AtomicBool,
        upgrade_to_final: &AtomicBool,
    ) -> Result<Vec<StreamDelta>> {
        self.push_pcm_f32_inner(samples, Some(cancel), Some(upgrade_to_final))
    }

    /// Returns `true` when the current window already holds a full-quality decode with
    /// no un-decoded audio since that pass (for example, after an upgraded interim pass),
    /// meaning [`Self::finish_with_workspace`] will return immediately without running inference.
    #[must_use]
    pub fn is_final_ready(&self) -> bool {
        self.overflow_buf.is_empty() && self.last_pass_is_exact_full_quality()
    }

    #[inline]
    fn last_pass_is_exact_full_quality(&self) -> bool {
        self.samples_since_last_pass == 0
            && self.last_full_pass_samples == Some(self.window_buf.len())
    }

    /// Returns `true` when [`Self::finish_with_workspace`] can reuse cached encoder
    /// or full-quality pass state without re-running the encoder on the full window.
    #[must_use]
    pub fn can_reuse_cached_encoder(&self) -> bool {
        if !self.overflow_buf.is_empty() {
            return false;
        }
        if self.samples_since_last_pass == 0 {
            return self.last_pass_is_exact_full_quality()
                || self
                    .cached_encoder
                    .as_ref()
                    .is_some_and(|c| c.window_samples == self.window_buf.len());
        }
        if !self.reuse_encoder_on_silence {
            return false;
        }
        if let Some(prefix) = self.last_full_pass_samples
            && prefix < self.window_buf.len()
        {
            return self
                .model
                .frontend()
                .is_trailing_silence(&self.window_buf[prefix..]);
        }
        self.cached_encoder
            .as_ref()
            .filter(|c| c.window_samples < self.window_buf.len())
            .is_some_and(|c| {
                self.model
                    .frontend()
                    .is_trailing_silence(&self.window_buf[c.window_samples..])
            })
    }

    #[inline]
    fn record_appended_samples(&mut self, take: usize) {
        if take > 0 {
            self.samples_since_last_pass += take;
            self.total_samples_pushed += take as u64;
            if !self.reuse_encoder_on_silence {
                self.cached_encoder = None;
                self.last_full_pass_samples = None;
            }
        }
    }

    /// Buffers 16 kHz mono `i16` PCM samples without running interim passes.
    ///
    /// If the buffered audio reaches `max_window_ms`, a full-quality window roll is still
    /// performed so utterances longer than 30 s remain valid for [`Self::finish_with_workspace`].
    pub fn buffer_pcm_i16(&mut self, samples: &[i16]) {
        let _ = self.flush_overflow_into_window(None, None);
        let mut offset = 0usize;
        while offset < samples.len() {
            if self.window_buf.len() >= self.max_window_samples {
                let _ = self.roll_full_window(None);
            }
            let space = self
                .max_window_samples
                .saturating_sub(self.window_buf.len());
            let take = (samples.len() - offset).min(space);
            audio::extend_pcm_i16_as_f32(&samples[offset..offset + take], &mut self.window_buf);
            self.record_appended_samples(take);
            offset += take;
        }
    }

    /// Buffers 16 kHz mono `f32` PCM samples without running interim passes.
    ///
    /// If the buffered audio reaches `max_window_ms`, a full-quality window roll is still
    /// performed so utterances longer than 30 s remain valid for [`Self::finish_with_workspace`].
    pub fn buffer_pcm_f32(&mut self, samples: &[f32]) {
        let _ = self.flush_overflow_into_window(None, None);
        let mut offset = 0usize;
        while offset < samples.len() {
            if self.window_buf.len() >= self.max_window_samples {
                let _ = self.roll_full_window(None);
            }
            let space = self
                .max_window_samples
                .saturating_sub(self.window_buf.len());
            let take = (samples.len() - offset).min(space);
            self.window_buf
                .extend_from_slice(&samples[offset..offset + take]);
            self.record_appended_samples(take);
            offset += take;
        }
    }

    fn flush_overflow_into_window(
        &mut self,
        mut deltas: Option<&mut Vec<StreamDelta>>,
        cancel: Option<&AtomicBool>,
    ) -> Result<()> {
        if self.overflow_buf.is_empty() {
            return Ok(());
        }
        let pending = std::mem::take(&mut self.overflow_buf);
        let mut offset = 0usize;

        while offset < pending.len() {
            if self.window_buf.len() >= self.max_window_samples {
                match self.roll_full_window(cancel) {
                    Ok(Some(delta)) => {
                        if let Some(d) = deltas.as_deref_mut() {
                            d.push(delta);
                        }
                    }
                    Ok(None) => {}
                    Err(WhistleError::Cancelled) => {
                        self.overflow_buf.extend_from_slice(&pending[offset..]);
                        return Err(WhistleError::Cancelled);
                    }
                    Err(e) => return Err(e),
                }
            }

            let space = self
                .max_window_samples
                .saturating_sub(self.window_buf.len());
            let take = (pending.len() - offset).min(space);
            self.window_buf
                .extend_from_slice(&pending[offset..offset + take]);
            self.record_appended_samples(take);
            offset += take;
        }

        Ok(())
    }

    fn push_pcm_i16_inner(
        &mut self,
        samples: &[i16],
        cancel: Option<&AtomicBool>,
        upgrade_to_final: Option<&AtomicBool>,
    ) -> Result<Vec<StreamDelta>> {
        let mut deltas = Vec::new();
        if let Err(err) = self.flush_overflow_into_window(Some(&mut deltas), cancel) {
            if matches!(err, WhistleError::Cancelled) {
                audio::extend_pcm_i16_as_f32(samples, &mut self.overflow_buf);
            }
            return Err(err);
        }

        let mut offset = 0usize;
        while offset < samples.len() {
            let space = self
                .max_window_samples
                .saturating_sub(self.window_buf.len());
            let take = (samples.len() - offset).min(space);
            audio::extend_pcm_i16_as_f32(&samples[offset..offset + take], &mut self.window_buf);
            self.record_appended_samples(take);
            offset += take;

            let pass_upgrade = if offset == samples.len() {
                upgrade_to_final
            } else {
                None
            };
            if let Err(err) = self.maybe_step_or_roll(&mut deltas, cancel, pass_upgrade) {
                if matches!(err, WhistleError::Cancelled) && offset < samples.len() {
                    audio::extend_pcm_i16_as_f32(&samples[offset..], &mut self.overflow_buf);
                }
                return Err(err);
            }
        }

        Ok(deltas)
    }

    fn push_pcm_f32_inner(
        &mut self,
        samples: &[f32],
        cancel: Option<&AtomicBool>,
        upgrade_to_final: Option<&AtomicBool>,
    ) -> Result<Vec<StreamDelta>> {
        let mut deltas = Vec::new();
        if let Err(err) = self.flush_overflow_into_window(Some(&mut deltas), cancel) {
            if matches!(err, WhistleError::Cancelled) {
                self.overflow_buf.extend_from_slice(samples);
            }
            return Err(err);
        }

        let mut offset = 0usize;
        while offset < samples.len() {
            let space = self
                .max_window_samples
                .saturating_sub(self.window_buf.len());
            let take = (samples.len() - offset).min(space);
            self.window_buf
                .extend_from_slice(&samples[offset..offset + take]);
            self.record_appended_samples(take);
            offset += take;

            let pass_upgrade = if offset == samples.len() {
                upgrade_to_final
            } else {
                None
            };
            if let Err(err) = self.maybe_step_or_roll(&mut deltas, cancel, pass_upgrade) {
                if matches!(err, WhistleError::Cancelled) && offset < samples.len() {
                    self.overflow_buf.extend_from_slice(&samples[offset..]);
                }
                return Err(err);
            }
        }

        Ok(deltas)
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
    ///
    /// On single-window utterances (no window rolls occurred), returns the clean full-quality
    /// (`opts.layers`, full beam) transcript directly without interim punctuation pollution.
    /// When window rolls occurred (`> max_window_ms`), stitches the clean rolled-off prefix
    /// with the full-quality final window transcript.
    pub fn finish_with_workspace(mut self) -> Result<(Transcript, InferenceWorkspace)> {
        self.flush_overflow_into_window(None, None)?;

        if self.total_samples_pushed < MIN_FINISH_AUDIO_SAMPLES as u64 {
            let language = self
                .detected_language
                .or(self.opts.language)
                .unwrap_or(Language::En);
            return Ok((
                Transcript {
                    text: String::new(),
                    language,
                    tokens: Vec::new(),
                },
                self.ws,
            ));
        }

        if self.has_rolled && self.window_buf.len() < MIN_FINISH_AUDIO_SAMPLES {
            let text = self.agreement.rolled_text;
            let language = self
                .detected_language
                .or(self.opts.language)
                .unwrap_or(Language::En);
            let tokens = if text.is_empty() {
                Vec::new()
            } else {
                self.model.cact().tokenizer.encode(&text)
            };
            return Ok((
                Transcript {
                    text,
                    language,
                    tokens,
                },
                self.ws,
            ));
        }

        let (final_text, final_tokens) = self.resolve_final_window()?;

        let language = self
            .detected_language
            .or(self.opts.language)
            .unwrap_or(Language::En);

        if !self.has_rolled {
            return Ok((
                Transcript {
                    text: final_text,
                    language,
                    tokens: final_tokens,
                },
                self.ws,
            ));
        }

        let text = self.agreement.stitch_final_window(&final_text);
        let tokens = if text.is_empty() {
            Vec::new()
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

    /// Finalizes the stream like [`Self::finish_with_workspace`] while also capturing an
    /// opt-in [`SttTurnTrace`] for X-ray visualization.
    ///
    /// Intended for callers that explicitly requested detailed tracing; standard
    /// [`Self::finish_with_workspace`] performs zero trace work.
    pub fn finish_with_workspace_traced(
        mut self,
    ) -> Result<(Transcript, SttTurnTrace, InferenceWorkspace)> {
        self.flush_overflow_into_window(None, None)?;

        if self.total_samples_pushed < MIN_FINISH_AUDIO_SAMPLES as u64 {
            let language = self
                .detected_language
                .or(self.opts.language)
                .unwrap_or(Language::En);
            let transcript = Transcript {
                text: String::new(),
                language,
                tokens: Vec::new(),
            };
            let mut turn_trace = SttTurnTrace::minimal_from_transcript(
                &self.window_buf,
                &transcript,
                self.opts.layers,
                0.0,
            );
            turn_trace.waveform_peaks =
                trace::compute_waveform_peaks(&self.window_buf, trace::MAX_WAVEFORM_PEAK_BINS);
            return Ok((transcript, turn_trace, self.ws));
        }

        if self.has_rolled && self.window_buf.len() < MIN_FINISH_AUDIO_SAMPLES {
            let text = self.agreement.rolled_text;
            let language = self
                .detected_language
                .or(self.opts.language)
                .unwrap_or(Language::En);
            let tokens = if text.is_empty() {
                Vec::new()
            } else {
                self.model.cact().tokenizer.encode(&text)
            };
            let transcript = Transcript {
                text,
                language,
                tokens,
            };
            let mut turn_trace = SttTurnTrace::minimal_from_transcript(
                &self.window_buf,
                &transcript,
                self.opts.layers,
                0.0,
            );
            turn_trace.audio_duration_ms =
                trace::audio_duration_ms(self.total_samples_pushed as usize);
            turn_trace.waveform_peaks =
                trace::compute_waveform_peaks(&self.window_buf, trace::MAX_WAVEFORM_PEAK_BINS);
            return Ok((transcript, turn_trace, self.ws));
        }

        let (mut transcript, mut turn_trace) =
            self.model
                .transcribe_pcm_with_trace(&self.window_buf, &self.opts, &mut self.ws)?;

        if !transcript.text.trim().is_empty() && self.detected_language.is_none() {
            self.detected_language = Some(transcript.language);
            self.opts.language = Some(transcript.language);
        }

        let language = self
            .detected_language
            .or(self.opts.language)
            .unwrap_or(Language::En);
        transcript.language = language;
        language.code().clone_into(&mut turn_trace.language);

        if self.has_rolled {
            let text = self.agreement.stitch_final_window(&transcript.text);
            let tokens = if text.is_empty() {
                Vec::new()
            } else {
                self.model.cact().tokenizer.encode(&text)
            };
            transcript.text.clone_from(&text);
            transcript.tokens = tokens;
            turn_trace.transcript = text;
            turn_trace.audio_duration_ms =
                trace::audio_duration_ms(self.total_samples_pushed as usize);
            turn_trace.rtf = if turn_trace.audio_duration_ms > 0.0 {
                turn_trace.total_ms / turn_trace.audio_duration_ms
            } else {
                0.0
            };
        }

        Ok((transcript, turn_trace, self.ws))
    }

    fn resolve_final_window(&mut self) -> Result<(String, Vec<u32>)> {
        let reuse_full_pass = self.last_pass_is_exact_full_quality()
            || (self.reuse_encoder_on_silence
                && self.samples_since_last_pass > 0
                && self
                    .last_full_pass_samples
                    .filter(|&prefix| prefix < self.window_buf.len())
                    .is_some_and(|prefix| {
                        self.model
                            .frontend()
                            .is_trailing_silence(&self.window_buf[prefix..])
                    }));
        if reuse_full_pass {
            return Ok((
                std::mem::take(&mut self.last_pass_text),
                std::mem::take(&mut self.last_pass_tokens),
            ));
        }

        let reusable_cache = self.cached_encoder.take().filter(|cache| {
            if self.samples_since_last_pass == 0 {
                cache.window_samples == self.window_buf.len()
            } else {
                self.reuse_encoder_on_silence
                    && cache.window_samples < self.window_buf.len()
                    && self
                        .model
                        .frontend()
                        .is_trailing_silence(&self.window_buf[cache.window_samples..])
            }
        });
        let transcript = if let Some(cache) = reusable_cache {
            self.decode_final_from_cache(cache)?
        } else {
            self.model
                .transcribe(&self.window_buf, &self.opts, &mut self.ws)?
        };
        if !transcript.text.trim().is_empty() && self.detected_language.is_none() {
            self.detected_language = Some(transcript.language);
            self.opts.language = Some(transcript.language);
        }
        Ok((transcript.text, transcript.tokens))
    }

    fn decode_final_from_cache(&mut self, mut cache: CachedEncoderState) -> Result<Transcript> {
        if cache.is_silence {
            return Ok(Transcript {
                text: String::new(),
                language: self.opts.language.unwrap_or(Language::En),
                tokens: Vec::new(),
            });
        }
        self.promote_cross_and_decode(
            &cache.enc_out,
            cache.t_enc,
            &mut cache.cross,
            cache.projected_layers_mask,
            None,
        )
    }

    fn promote_cross_and_decode(
        &mut self,
        enc_out: &[f32],
        t_enc: usize,
        cross: &mut encoder::CrossAttentionCache,
        projected_mask: u8,
        cancel: Option<&AtomicBool>,
    ) -> Result<Transcript> {
        let cact = self.model.cact();
        let final_layers = decoder::active_layers_for_depth(self.opts.layers);
        let extra = missing_layers(&final_layers, projected_mask);
        encoder::extend_cross_attention_for_layers(
            cact,
            enc_out,
            t_enc,
            &extra,
            cross,
            &mut self.ws.encoder,
            cancel,
        )?;
        beam::beam_search_with_config(
            cact,
            cross,
            self.opts.language,
            self.opts.layers,
            beam::BEAM_WIDTH,
            self.opts.keywords.as_deref(),
            &mut self.ws.decoder,
            cancel,
        )
    }

    /// Consumes the session without finalizing and returns its reusable [`InferenceWorkspace`].
    #[must_use]
    pub fn into_workspace(self) -> InferenceWorkspace {
        self.ws
    }

    fn maybe_step_or_roll(
        &mut self,
        deltas: &mut Vec<StreamDelta>,
        cancel: Option<&AtomicBool>,
        upgrade_to_final: Option<&AtomicBool>,
    ) -> Result<()> {
        if self.window_buf.len() >= self.max_window_samples {
            if let Some(delta) = self.roll_full_window(cancel)? {
                deltas.push(delta);
            }
            return Ok(());
        }

        let should_decode = if self.has_decoded_in_window {
            self.samples_since_last_pass >= self.step_interval_samples
        } else if self.has_rolled {
            self.samples_since_last_pass >= self.step_interval_samples
                && self.window_buf.len() >= self.min_audio_samples
        } else {
            self.window_buf.len() >= self.min_audio_samples
        };

        if should_decode
            && let Some(delta) = self.run_pass(false, false, cancel, upgrade_to_final)?
        {
            deltas.push(delta);
        }
        Ok(())
    }

    fn roll_full_window(&mut self, cancel: Option<&AtomicBool>) -> Result<Option<StreamDelta>> {
        let delta = if self.last_pass_is_exact_full_quality() {
            let committed = self.agreement.commit_pending();
            if committed.is_empty() {
                None
            } else {
                Some(StreamDelta {
                    committed,
                    confirmed_text: self.agreement.confirmed_text().to_owned(),
                    pending: String::new(),
                    language: self.detected_language,
                    pass_ms: 0,
                })
            }
        } else {
            self.run_pass(true, true, cancel, None)?
        };
        self.roll_window();
        Ok(delta)
    }

    #[allow(clippy::too_many_lines)]
    fn run_pass(
        &mut self,
        commit_all: bool,
        full_quality: bool,
        cancel: Option<&AtomicBool>,
        upgrade_to_final: Option<&AtomicBool>,
    ) -> Result<Option<StreamDelta>> {
        let is_cancelled = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));
        if is_cancelled() {
            return Err(WhistleError::Cancelled);
        }
        if self.window_buf.len() > audio::MAX_AUDIO_SAMPLES {
            return Ok(None);
        }

        let mut is_full = full_quality
            || (self.interim_layers == self.opts.layers
                && self.interim_beam_size == beam::BEAM_WIDTH);
        let start = Instant::now();
        let cact = self.model.cact();

        let features = self.model.frontend().extract_cancellable(
            &self.window_buf,
            &cact.mel_filterbank,
            cancel,
        )?;

        let transcript = if features.is_silence {
            // Silence produces the exact same empty transcript for both interim and final.
            is_full = true;
            self.cached_encoder = None;
            Transcript {
                text: String::new(),
                language: self.opts.language.unwrap_or(Language::En),
                tokens: Vec::new(),
            }
        } else {
            let (enc_out, t_enc) = encoder::encode_mel_cancellable(
                cact,
                &features.mel,
                features.frames,
                &mut self.ws.encoder,
                cancel,
            )?;

            if !is_full && upgrade_to_final.is_some_and(|u| u.load(Ordering::Relaxed)) {
                is_full = true;
            }

            if is_full {
                let final_layers = decoder::active_layers_for_depth(self.opts.layers);
                let mut cross = std::mem::take(&mut self.ws.encoder.cross_cache);
                let prep_res = encoder::prepare_cross_attention_for_layers_into(
                    cact,
                    &enc_out,
                    t_enc,
                    &final_layers,
                    &mut cross,
                    &mut self.ws.encoder,
                    cancel,
                );
                if let Err(err) = prep_res {
                    self.ws.encoder.cross_cache = cross;
                    return Err(err);
                }
                let res = beam::beam_search_with_config(
                    cact,
                    &cross,
                    self.opts.language,
                    self.opts.layers,
                    beam::BEAM_WIDTH,
                    self.opts.keywords.as_deref(),
                    &mut self.ws.decoder,
                    cancel,
                );
                self.ws.encoder.cross_cache = cross;
                let t = res?;
                self.cached_encoder = None;
                t
            } else {
                let interim_layers = decoder::active_layers_for_depth(self.interim_layers);
                let mut cross = encoder::prepare_cross_attention_for_layers(
                    cact,
                    &enc_out,
                    t_enc,
                    &interim_layers,
                    &mut self.ws.encoder,
                    cancel,
                )?;
                let projected_mask = layers_to_mask(&interim_layers);

                if upgrade_to_final.is_some_and(|u| u.load(Ordering::Relaxed)) {
                    is_full = true;
                    let t = self.promote_cross_and_decode(
                        &enc_out,
                        t_enc,
                        &mut cross,
                        projected_mask,
                        cancel,
                    )?;
                    self.cached_encoder = None;
                    t
                } else {
                    match beam::beam_search_with_signals(
                        cact,
                        &cross,
                        self.opts.language,
                        self.interim_layers,
                        self.interim_beam_size,
                        self.opts.keywords.as_deref(),
                        &mut self.ws.decoder,
                        cancel,
                        upgrade_to_final,
                    ) {
                        Ok(t) => {
                            if upgrade_to_final.is_some_and(|u| u.load(Ordering::Relaxed)) {
                                is_full = true;
                                let final_t = self.promote_cross_and_decode(
                                    &enc_out,
                                    t_enc,
                                    &mut cross,
                                    projected_mask,
                                    cancel,
                                )?;
                                self.cached_encoder = None;
                                final_t
                            } else {
                                self.cached_encoder = Some(CachedEncoderState {
                                    window_samples: self.window_buf.len(),
                                    is_silence: false,
                                    enc_out,
                                    t_enc,
                                    cross,
                                    projected_layers_mask: projected_mask,
                                });
                                t
                            }
                        }
                        Err(WhistleError::Cancelled) => {
                            if is_cancelled() {
                                return Err(WhistleError::Cancelled);
                            }
                            // Interrupted mid-greedy-decode by `upgrade_to_final`:
                            // promote directly to full-quality final decode.
                            is_full = true;
                            let final_t = self.promote_cross_and_decode(
                                &enc_out,
                                t_enc,
                                &mut cross,
                                projected_mask,
                                cancel,
                            )?;
                            self.cached_encoder = None;
                            final_t
                        }
                        Err(_) => return Ok(None),
                    }
                }
            }
        };

        let pass_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);

        self.samples_since_last_pass = 0;
        self.has_decoded_in_window = true;
        self.last_full_pass_samples = is_full.then_some(self.window_buf.len());

        if !transcript.text.trim().is_empty() && self.detected_language.is_none() {
            self.detected_language = Some(transcript.language);
            self.opts.language = Some(transcript.language);
        }

        let (committed, pending) = self.agreement.apply_pass(&transcript.text, commit_all);
        self.last_pass_text = transcript.text;
        self.last_pass_tokens = transcript.tokens;

        Ok(Some(StreamDelta {
            committed,
            confirmed_text: self.agreement.confirmed_text().to_owned(),
            pending,
            language: self.detected_language,
            pass_ms,
        }))
    }

    fn roll_window(&mut self) {
        self.agreement
            .on_window_roll_with_text(&self.last_pass_text);

        if self.window_overlap_samples == 0 {
            self.window_buf.clear();
        } else if self.window_buf.len() > self.window_overlap_samples {
            let drain_end = self.window_buf.len() - self.window_overlap_samples;
            self.window_buf.drain(..drain_end);
        }

        self.samples_since_last_pass = 0;
        self.has_decoded_in_window = false;
        self.last_full_pass_samples = None;
        self.last_pass_text.clear();
        self.last_pass_tokens.clear();
        self.cached_encoder = None;
        self.has_rolled = true;
    }
}

/// Pure 2-pass local agreement and window-roll boundary deduplication state machine.
#[derive(Debug, Default)]
struct AgreementState {
    confirmed_words: Vec<String>,
    confirmed_text: String,
    rolled_words: Vec<String>,
    rolled_text: String,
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

    #[cfg(test)]
    fn on_window_roll(&mut self) {
        let keep = self.confirmed_words.len().min(MAX_OVERLAP_DEDUP_WORDS);
        self.roll_boundary_tail.clear();
        self.roll_boundary_tail
            .extend_from_slice(&self.confirmed_words[self.confirmed_words.len() - keep..]);
        self.prev_words.clear();
        self.committed_in_window = 0;
    }

    fn on_window_roll_with_text(&mut self, full_window_text: &str) {
        let raw_words: Vec<&str> = full_window_text.split_whitespace().collect();
        let skip = if self.roll_boundary_tail.is_empty() {
            0
        } else {
            overlap_prefix_len(&self.roll_boundary_tail, &raw_words)
        };
        let new_words: Vec<String> = raw_words[skip..].iter().map(|&w| w.to_owned()).collect();
        if !new_words.is_empty() {
            let joined = new_words.join(" ");
            if !self.rolled_text.is_empty() {
                self.rolled_text.push(' ');
            }
            self.rolled_text.push_str(&joined);
            self.rolled_words.extend(new_words);
        }

        let keep = self.rolled_words.len().min(MAX_OVERLAP_DEDUP_WORDS);
        self.roll_boundary_tail.clear();
        self.roll_boundary_tail
            .extend_from_slice(&self.rolled_words[self.rolled_words.len() - keep..]);
        self.prev_words.clear();
        self.committed_in_window = 0;
    }

    fn stitch_final_window(&self, final_window_text: &str) -> String {
        let raw_words: Vec<&str> = final_window_text.split_whitespace().collect();
        let skip = if self.roll_boundary_tail.is_empty() {
            0
        } else {
            overlap_prefix_len(&self.roll_boundary_tail, &raw_words)
        };
        let tail = if skip == 0 {
            final_window_text.trim().to_owned()
        } else {
            raw_words[skip..].join(" ")
        };
        match (self.rolled_text.is_empty(), tail.is_empty()) {
            (true, true) => String::new(),
            (false, true) => self.rolled_text.clone(),
            (true, false) => tail,
            (false, false) => {
                let mut out = String::with_capacity(self.rolled_text.len() + 1 + tail.len());
                out.push_str(&self.rolled_text);
                out.push(' ');
                out.push_str(&tail);
                out
            }
        }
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
        assert_eq!(cfg.interim_layers, Some(4));
        assert_eq!(cfg.interim_beam_size, 1);
        assert!(!cfg.reuse_encoder_on_silence);
        assert!(cfg.validate().is_ok());

        // Boundary valid values
        assert!(
            StreamConfig {
                min_audio_ms: 0,
                step_interval_ms: 250,
                max_window_ms: 30_000,
                window_overlap_ms: 29_999,
                interim_layers: Some(2),
                interim_beam_size: 1,
                reuse_encoder_on_silence: true,
            }
            .validate()
            .is_ok()
        );
        assert!(
            StreamConfig {
                interim_layers: Some(8),
                interim_beam_size: 5,
                ..StreamConfig::default()
            }
            .validate()
            .is_ok()
        );
        assert!(
            StreamConfig {
                interim_layers: None,
                interim_beam_size: 1,
                ..StreamConfig::default()
            }
            .validate()
            .is_ok()
        );

        // interim_layers outside 2..=8
        for bad in [0usize, 1, 9] {
            let err = StreamConfig {
                interim_layers: Some(bad),
                ..StreamConfig::default()
            }
            .validate()
            .expect_err("interim_layers outside 2..=8 must fail");
            assert!(matches!(err, WhistleError::InvalidStreamConfig(_)));
        }

        // interim_beam_size == 0
        let err = StreamConfig {
            interim_beam_size: 0,
            ..StreamConfig::default()
        }
        .validate()
        .expect_err("interim_beam_size == 0 must fail");
        assert!(matches!(err, WhistleError::InvalidStreamConfig(_)));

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

    #[test]
    fn rolled_window_stitch_final_window_preserves_clean_punctuation() {
        let mut st = AgreementState::default();
        // Noisy interim passes in window 1
        let _ = st.apply_pass("And so, my fellow Americans.", false);
        let _ = st.apply_pass("And so, my fellow Americans. Ask not", false);
        // Clean full-quality window 1 text recorded at roll
        st.on_window_roll_with_text("And so my fellow Americans, ask not what your country");
        // Clean full-quality final window 2 text with 2-word overlap
        let stitched = st.stitch_final_window("your country can do for you.");
        assert_eq!(
            stitched,
            "And so my fellow Americans, ask not what your country can do for you."
        );
    }
}
