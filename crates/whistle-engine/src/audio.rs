//! Audio frontend: 80-bin log-mel spectrogram, CMVN, and 250–3500 Hz silence gate.
//!
//! Matches `docs/WHISTLE_SPEC.md` §3 for 16 kHz mono `f32` PCM in `[-1.0, 1.0]`.

use std::f64::consts::PI;
use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;

use crate::{Result, WhistleError};

/// Expected input sample rate (Hz).
pub const SAMPLE_RATE: usize = 16_000;
/// FFT size in samples.
pub const N_FFT: usize = 512;
/// Number of real-FFT power spectrum bins (`N_FFT / 2 + 1`).
pub const N_BINS: usize = 257;
/// Hann window length in samples (25 ms at 16 kHz).
pub const WINDOW_SAMPLES: usize = 400;
/// Frame hop length in samples (10 ms at 16 kHz).
pub const HOP_SAMPLES: usize = 160;
/// Number of mel filterbank channels.
pub const MEL_BINS: usize = 80;
/// Maximum single-pass audio length in samples (30 s at 16 kHz).
pub const MAX_AUDIO_SAMPLES: usize = 30 * SAMPLE_RATE;
/// Maximum 20 ms block RMS (`-60 dBFS`) below which trailing audio is unconditionally
/// treated as digital silence without running STFT/mel analysis.
pub const TRAILING_SILENCE_FLOOR_RMS: f32 = 1e-3;
/// Maximum 20 ms block RMS (`~-36.5 dBFS`) above which trailing audio is never treated
/// as silence, even if its internal 250–3500 Hz dynamic range is flat.
pub const TRAILING_SILENCE_CEILING_RMS: f32 = 0.015;
/// Minimum number of 10 ms frames required to evaluate the 250–3500 Hz `p99 - p10`
/// silence gate on non-zero trailing audio.
const MIN_TRAILING_SILENCE_GATE_FRAMES: usize = 4;

/// Extracted log-mel features and silence-gate result for a single clip.
#[derive(Debug, Clone)]
pub struct AudioFeatures {
    /// Per-channel CMVN-normalized log-mel spectrogram, shape `[frames, 80]` row-major.
    pub mel: Vec<f32>,
    /// Number of 10 ms mel frames (`pcm.len().max(400) / 160`).
    pub frames: usize,
    /// `true` if the 250–3500 Hz band dynamic range is below 5.0 dB (or `frames < 2`).
    pub is_silence: bool,
    /// Measured 250–3500 Hz band dB range (`p99 - p10`).
    pub band_db_range: f32,
}

/// Minimum frame count at which STFT + mel extraction parallelizes across Rayon workers.
const PARALLEL_FRAME_THRESHOLD: usize = 64;
/// Frames processed per Rayon task (must be even so 2-frame packed FFT pairs stay aligned).
const PARALLEL_CHUNK_FRAMES: usize = 16;

/// Non-zero FFT bin span and packed weight offset for one mel filterbank channel.
#[derive(Debug, Clone, Copy)]
struct MelChannelRange {
    start: usize,
    end: usize,
    weight_offset: usize,
}

/// Precomputed constants for the 512-point FFT, symmetric Hann window, sparse mel filterbank,
/// and silence-gate band.
#[derive(Debug, Clone)]
pub struct AudioFrontend {
    hann: [f32; WINDOW_SAMPLES],
    /// Indices of mel channels whose entire non-zero filter support lies within 250–3500 Hz.
    band_channels: Vec<usize>,
    /// Precomputed twiddle factors `(cos, -sin)` for the 512-point FFT.
    twiddle_re: Vec<f64>,
    twiddle_im: Vec<f64>,
    /// Precomputed 9-bit reversal permutation table for the 512-point FFT.
    bit_rev: [u16; N_FFT],
    /// Non-zero bin ranges `[start, end)` and weight offsets for each of the 80 mel channels.
    mel_ranges: [MelChannelRange; MEL_BINS],
    /// Contiguous packed mel filterbank weights indexed by `mel_ranges`.
    mel_weights: Vec<f32>,
}

impl AudioFrontend {
    /// Builds the audio frontend using the shipped `[257, 80]` mel filterbank.
    #[must_use]
    pub fn new(mel_filterbank: &[f32]) -> Self {
        let mut hann = [0.0f32; WINDOW_SAMPLES];
        for (i, dst) in hann.iter_mut().enumerate() {
            let v = 0.5 - 0.5 * (2.0 * PI * (i as f64) / ((WINDOW_SAMPLES - 1) as f64)).cos();
            *dst = v as f32;
        }

        // Identify mel channels whose entire non-zero support [lo, hi) lies in [250, 3500] Hz,
        // and precompute sparse non-zero bin ranges + packed weights for each channel.
        let hz_per_bin = (SAMPLE_RATE as f64) / (N_FFT as f64);
        let mut band_channels = Vec::new();
        let mut mel_ranges = [MelChannelRange {
            start: 0,
            end: 0,
            weight_offset: 0,
        }; MEL_BINS];
        let mut mel_weights = Vec::new();

        for (c, range_slot) in mel_ranges.iter_mut().enumerate() {
            let mut pos_lo = N_BINS;
            let mut pos_hi = 0usize;
            let mut nz_lo = N_BINS;
            let mut nz_hi = 0usize;
            for b in 0..N_BINS {
                let w = mel_filterbank[b * MEL_BINS + c];
                if w > 0.0 {
                    if b < pos_lo {
                        pos_lo = b;
                    }
                    if b + 1 > pos_hi {
                        pos_hi = b + 1;
                    }
                }
                if w != 0.0 {
                    if b < nz_lo {
                        nz_lo = b;
                    }
                    if b + 1 > nz_hi {
                        nz_hi = b + 1;
                    }
                }
            }
            if pos_lo < pos_hi
                && (pos_lo as f64) * hz_per_bin >= 250.0
                && (pos_hi as f64) * hz_per_bin <= 3500.0
            {
                band_channels.push(c);
            }
            if nz_lo < nz_hi {
                let weight_offset = mel_weights.len();
                for b in nz_lo..nz_hi {
                    mel_weights.push(mel_filterbank[b * MEL_BINS + c]);
                }
                *range_slot = MelChannelRange {
                    start: nz_lo,
                    end: nz_hi,
                    weight_offset,
                };
            }
        }

        // Precompute twiddle table for 512-point radix-2 FFT.
        let half = N_FFT / 2;
        let mut twiddle_re = Vec::with_capacity(half);
        let mut twiddle_im = Vec::with_capacity(half);
        for k in 0..half {
            let angle = -2.0 * PI * (k as f64) / (N_FFT as f64);
            let (s, c) = angle.sin_cos();
            twiddle_re.push(c);
            twiddle_im.push(s);
        }

        // Precompute 512-entry 9-bit reversal permutation table.
        let mut bit_rev = [0u16; N_FFT];
        let shift = 16 - N_FFT.trailing_zeros();
        for (i, slot) in bit_rev.iter_mut().enumerate() {
            *slot = (i as u16).reverse_bits() >> shift;
        }

        Self {
            hann,
            band_channels,
            twiddle_re,
            twiddle_im,
            bit_rev,
            mel_ranges,
            mel_weights,
        }
    }

    /// Extracts CMVN-normalized 80-bin log-mel features and evaluates the silence gate.
    #[must_use]
    pub fn extract(&self, pcm: &[f32], mel_filterbank: &[f32]) -> AudioFeatures {
        self.extract_cancellable(pcm, mel_filterbank, None)
            .expect("uncancellable extract cannot be cancelled")
    }

    /// Extracts CMVN-normalized 80-bin log-mel features and evaluates the silence gate,
    /// checking `cancel` periodically and returning [`WhistleError::Cancelled`] if set.
    pub fn extract_cancellable(
        &self,
        pcm: &[f32],
        _mel_filterbank: &[f32],
        cancel: Option<&AtomicBool>,
    ) -> Result<AudioFeatures> {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(WhistleError::Cancelled);
        }

        let n = pcm.len().max(WINDOW_SAMPLES);
        let gain = compute_level_gain(pcm, n);
        let frames = n / HOP_SAMPLES;

        let mut mel = vec![0.0f32; frames * MEL_BINS];
        let mut db = vec![0.0f32; frames];

        if frames >= PARALLEL_FRAME_THRESHOLD {
            mel.par_chunks_mut(PARALLEL_CHUNK_FRAMES * MEL_BINS)
                .zip(db.par_chunks_mut(PARALLEL_CHUNK_FRAMES))
                .enumerate()
                .try_for_each(|(chunk_idx, (mel_chunk, db_chunk))| {
                    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                        return Err(WhistleError::Cancelled);
                    }
                    self.process_frame_chunk(
                        pcm,
                        gain,
                        chunk_idx * PARALLEL_CHUNK_FRAMES,
                        mel_chunk,
                        db_chunk,
                    );
                    Ok(())
                })?;
        } else if frames > 0 {
            self.process_frame_chunk(pcm, gain, 0, &mut mel, &mut db);
        }

        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(WhistleError::Cancelled);
        }

        // Per-channel CMVN (sample std with N - 1 denominator) using row-major accumulators.
        if frames > 0 {
            cmvn_row_major(&mut mel, frames);
        }

        let (is_silence, band_db_range) = if frames < 2 {
            (true, 0.0)
        } else {
            let (hi, lo) = quantile_p99_p10(&mut db);
            let range = hi - lo;
            (range < 5.0, range)
        };

        Ok(AudioFeatures {
            mel,
            frames,
            is_silence,
            band_db_range,
        })
    }

    /// Returns `true` when `pcm` is pure trailing silence suitable for skipping
    /// re-encoding on `audio-stop`.
    ///
    /// Uses a conservative three-tier check:
    /// 1. Empty audio or peak 20 ms block RMS below [`TRAILING_SILENCE_FLOOR_RMS`]
    ///    (`-60 dBFS`) is immediately treated as silence without running FFTs.
    /// 2. Peak 20 ms block RMS at or above [`TRAILING_SILENCE_CEILING_RMS`] (`~-36.5 dBFS`)
    ///    is never treated as silence, preventing false positives on sustained vowels or
    ///    short speech tails.
    /// 3. In between (low-level room noise vs. soft speech), evaluates the 250–3500 Hz
    ///    band `p99 - p10` dynamic range gate (`< 5.0 dB`), requiring at least
    ///    [`MIN_TRAILING_SILENCE_GATE_FRAMES`] frames.
    #[must_use]
    pub fn is_trailing_silence(&self, pcm: &[f32]) -> bool {
        if pcm.is_empty() {
            return true;
        }
        let peak_rms = max_block_rms(pcm);
        if peak_rms < TRAILING_SILENCE_FLOOR_RMS {
            return true;
        }
        if peak_rms >= TRAILING_SILENCE_CEILING_RMS {
            return false;
        }

        let frames = pcm.len() / HOP_SAMPLES;
        if frames < MIN_TRAILING_SILENCE_GATE_FRAMES {
            return false;
        }

        let gain = compute_level_gain(pcm, pcm.len());
        let mut mel = vec![0.0f32; frames * MEL_BINS];
        let mut db = vec![0.0f32; frames];
        self.process_frame_chunk(pcm, gain, 0, &mut mel, &mut db);

        let (hi, lo) = quantile_p99_p10(&mut db);
        (hi - lo) < 5.0
    }

    /// Processes a contiguous slice of frames using 2-frame packed real FFTs and sparse mel
    /// filterbank accumulation.
    fn process_frame_chunk(
        &self,
        pcm: &[f32],
        gain: f32,
        start_frame: usize,
        mel_chunk: &mut [f32],
        db_chunk: &mut [f32],
    ) {
        let chunk_frames = db_chunk.len();
        debug_assert_eq!(mel_chunk.len(), chunk_frames * MEL_BINS);

        let mut fft_re = [0.0f64; N_FFT];
        let mut fft_im = [0.0f64; N_FFT];
        let mut pow_x = [0.0f32; N_BINS];
        let mut pow_y = [0.0f32; N_BINS];

        let pairs = chunk_frames / 2;
        let half = N_FFT / 2;

        for p in 0..pairs {
            let local_t0 = 2 * p;
            let local_t1 = local_t0 + 1;
            self.fill_windowed_frame(pcm, gain, start_frame + local_t0, &mut fft_re);
            self.fill_windowed_frame(pcm, gain, start_frame + local_t1, &mut fft_im);

            self.fft_512(&mut fft_re, &mut fft_im);

            // Unpack power spectra for two real signals packed as z = x + i*y:
            //   X[k] = 0.5 * (Z[k] + Z*[N - k])
            //   Y[k] = -0.5i * (Z[k] - Z*[N - k])
            pow_x[0] = (fft_re[0] * fft_re[0]) as f32;
            pow_y[0] = (fft_im[0] * fft_im[0]) as f32;
            for k in 1..half {
                let a = fft_re[k];
                let b = fft_im[k];
                let c = fft_re[N_FFT - k];
                let d = fft_im[N_FFT - k];
                let xr2 = a + c;
                let xi2 = b - d;
                let yr2 = b + d;
                let yi2 = c - a;
                pow_x[k] = (0.25 * (xr2 * xr2 + xi2 * xi2)) as f32;
                pow_y[k] = (0.25 * (yr2 * yr2 + yi2 * yi2)) as f32;
            }
            pow_x[half] = (fft_re[half] * fft_re[half]) as f32;
            pow_y[half] = (fft_im[half] * fft_im[half]) as f32;

            db_chunk[local_t0] = self.mel_from_power(
                &pow_x,
                &mut mel_chunk[local_t0 * MEL_BINS..(local_t0 + 1) * MEL_BINS],
            );
            db_chunk[local_t1] = self.mel_from_power(
                &pow_y,
                &mut mel_chunk[local_t1 * MEL_BINS..(local_t1 + 1) * MEL_BINS],
            );
        }

        if chunk_frames % 2 == 1 {
            let local_t = chunk_frames - 1;
            self.fill_windowed_frame(pcm, gain, start_frame + local_t, &mut fft_re);
            fft_im.fill(0.0);

            self.fft_512(&mut fft_re, &mut fft_im);

            for b in 0..N_BINS {
                let re = fft_re[b];
                let im = fft_im[b];
                pow_x[b] = (re * re + im * im) as f32;
            }

            db_chunk[local_t] = self.mel_from_power(
                &pow_x,
                &mut mel_chunk[local_t * MEL_BINS..(local_t + 1) * MEL_BINS],
            );
        }
    }

    #[inline]
    fn fill_windowed_frame(
        &self,
        pcm: &[f32],
        gain: f32,
        frame_idx: usize,
        dst: &mut [f64; N_FFT],
    ) {
        let center = frame_idx * HOP_SAMPLES;
        let half_win = WINDOW_SAMPLES / 2;
        let pcm_len = pcm.len();

        let i_start = half_win.saturating_sub(center).min(WINDOW_SAMPLES);
        let i_end = pcm_len
            .saturating_add(half_win)
            .saturating_sub(center)
            .min(WINDOW_SAMPLES);

        dst[..i_start].fill(0.0);
        if i_start < i_end {
            let pcm_base = center + i_start - half_win;
            let pcm_slice = &pcm[pcm_base..pcm_base + (i_end - i_start)];
            let hann_slice = &self.hann[i_start..i_end];
            let dst_slice = &mut dst[i_start..i_end];
            for ((out, &raw), &w) in dst_slice
                .iter_mut()
                .zip(pcm_slice.iter())
                .zip(hann_slice.iter())
            {
                let sample = sanitize_sample(raw);
                *out = f64::from(gain * sample * w);
            }
        }
        dst[i_end..N_FFT].fill(0.0);
    }

    #[inline]
    fn mel_from_power(&self, pow: &[f32; N_BINS], mel_row: &mut [f32]) -> f32 {
        let log_floor = 2.0_f32.powi(-24);
        let mut e = [0.0f32; MEL_BINS];
        for (dst, range) in e.iter_mut().zip(self.mel_ranges.iter()) {
            let len = range.end - range.start;
            let weights = &self.mel_weights[range.weight_offset..range.weight_offset + len];
            let mut acc = 0.0f32;
            for (&w, &p) in weights.iter().zip(&pow[range.start..range.end]) {
                acc += w * p;
            }
            *dst = acc;
        }

        let mut band = 0.0f64;
        for &c in &self.band_channels {
            band += f64::from(e[c]);
        }
        let db = (10.0 * (band + 1e-30).log10()) as f32;

        for (dst, &ec) in mel_row.iter_mut().zip(e.iter()) {
            *dst = (ec + log_floor).ln();
        }
        db
    }

    /// In-place 512-point radix-2 Cooley-Tukey FFT.
    fn fft_512(&self, re: &mut [f64; N_FFT], im: &mut [f64; N_FFT]) {
        // Bit-reversal permutation using the precomputed 512-entry table.
        for (i, &rev) in self.bit_rev.iter().enumerate() {
            let j = usize::from(rev);
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }

        // Butterfly stages.
        let mut len = 2usize;
        while len <= N_FFT {
            let half = len / 2;
            let stride = N_FFT / len;
            let mut i = 0usize;
            while i < N_FFT {
                for k in 0..half {
                    let tw_idx = k * stride;
                    let wr = self.twiddle_re[tw_idx];
                    let wi = self.twiddle_im[tw_idx];
                    let u_r = re[i + k];
                    let u_i = im[i + k];
                    let v_r = re[i + k + half] * wr - im[i + k + half] * wi;
                    let v_i = re[i + k + half] * wi + im[i + k + half] * wr;
                    re[i + k] = u_r + v_r;
                    im[i + k] = u_i + v_i;
                    re[i + k + half] = u_r - v_r;
                    im[i + k + half] = u_i - v_i;
                }
                i += len;
            }
            len <<= 1;
        }
    }
}

/// Row-major per-channel CMVN (sample std with `N - 1` denominator) using `[f64; 80]` accumulators.
fn cmvn_row_major(mel: &mut [f32], frames: usize) {
    debug_assert_eq!(mel.len(), frames * MEL_BINS);
    let denom_var = (frames.max(2) - 1) as f64;
    let inv_t = 1.0 / (frames as f64);

    let mut sums = [0.0f64; MEL_BINS];
    for row in mel.chunks_exact(MEL_BINS) {
        for (s, &v) in sums.iter_mut().zip(row.iter()) {
            *s += f64::from(v);
        }
    }

    let mut means = [0.0f64; MEL_BINS];
    for (m, &s) in means.iter_mut().zip(sums.iter()) {
        *m = s * inv_t;
    }

    let mut sqs = [0.0f64; MEL_BINS];
    for row in mel.chunks_exact(MEL_BINS) {
        for ((sq, &v), &m) in sqs.iter_mut().zip(row.iter()).zip(means.iter()) {
            let d = f64::from(v) - m;
            *sq += d * d;
        }
    }

    let mut inv_stds = [0.0f64; MEL_BINS];
    for (inv_s, &sq) in inv_stds.iter_mut().zip(sqs.iter()) {
        let std = (sq / denom_var).sqrt();
        *inv_s = 1.0 / (std + 1e-5);
    }

    for row in mel.chunks_exact_mut(MEL_BINS) {
        for ((v, &m), &inv_s) in row.iter_mut().zip(means.iter()).zip(inv_stds.iter()) {
            *v = ((f64::from(*v) - m) * inv_s) as f32;
        }
    }
}

/// Selects the `(p99, p10)` order statistics in O(N) using `select_nth_unstable_by`.
#[inline]
fn quantile_p99_p10(values: &mut [f32]) -> (f32, f32) {
    let n = values.len();
    debug_assert!(n >= 2);
    let idx_hi = ((((n - 1) as f32) * 0.99).floor() as usize).min(n - 1);
    let idx_lo = ((((n - 1) as f32) * 0.10).floor() as usize).min(n - 1);
    let (before_hi, &mut hi, _) = values.select_nth_unstable_by(idx_hi, f32::total_cmp);
    let lo = if idx_lo == idx_hi {
        hi
    } else {
        *before_hi.select_nth_unstable_by(idx_lo, f32::total_cmp).1
    };
    (hi, lo)
}

#[inline]
fn sanitize_sample(x: f32) -> f32 {
    if x > -65536.0 && x < 65536.0 { x } else { 0.0 }
}

fn compute_level_gain(pcm: &[f32], padded_len: usize) -> f32 {
    const BLOCK: usize = 2 * HOP_SAMPLES; // 320 samples (20 ms)
    let k = padded_len / BLOCK;
    if k == 0 {
        return 1.0;
    }
    let mut rms = Vec::with_capacity(k);
    for b in 0..k {
        let start = b * BLOCK;
        let mut sum_sq = 0.0f64;
        for i in 0..BLOCK {
            let idx = start + i;
            let s = if idx < pcm.len() {
                f64::from(sanitize_sample(pcm[idx]))
            } else {
                0.0
            };
            sum_sq += s * s;
        }
        rms.push((sum_sq / (BLOCK as f64)).sqrt() as f32);
    }
    let idx = ((((k - 1) as f32) * 0.99).floor() as usize).min(k - 1);
    let q = *rms.select_nth_unstable_by(idx, f32::total_cmp).1;
    if q > 1e-6 { 0.1 / q } else { 1.0 }
}

/// Computes the maximum RMS across non-overlapping 20 ms (`2 * HOP_SAMPLES` = 320 sample)
/// blocks of `pcm`, including any trailing partial block (or the whole slice if shorter
/// than one block).
fn max_block_rms(pcm: &[f32]) -> f32 {
    const BLOCK: usize = 2 * HOP_SAMPLES;
    if pcm.is_empty() {
        return 0.0;
    }
    let mut max_rms = 0.0f32;
    for chunk in pcm.chunks(BLOCK) {
        let mut sum_sq = 0.0f64;
        for &raw in chunk {
            let s = f64::from(sanitize_sample(raw));
            sum_sq += s * s;
        }
        let rms = (sum_sq / (chunk.len() as f64)).sqrt() as f32;
        if rms > max_rms {
            max_rms = rms;
        }
    }
    max_rms
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_handles_special_floats() {
        assert_eq!(sanitize_sample(0.5), 0.5);
        assert_eq!(sanitize_sample(f32::NAN), 0.0);
        assert_eq!(sanitize_sample(f32::INFINITY), 0.0);
        assert_eq!(sanitize_sample(f32::NEG_INFINITY), 0.0);
        assert_eq!(sanitize_sample(65536.0), 0.0);
        assert_eq!(sanitize_sample(-65536.0), 0.0);
    }

    #[test]
    fn fft_512_impulse_and_dc() {
        let fb = vec![0.0f32; N_BINS * MEL_BINS];
        let fe = AudioFrontend::new(&fb);

        // Impulse at 0 -> flat spectrum of 1.0
        let mut re = [0.0f64; N_FFT];
        let mut im = [0.0f64; N_FFT];
        re[0] = 1.0;
        fe.fft_512(&mut re, &mut im);
        for b in 0..N_BINS {
            assert!((re[b] - 1.0).abs() < 1e-12);
            assert!(im[b].abs() < 1e-12);
        }

        // Constant 1.0 -> DC bin = 512, all others 0
        re.fill(1.0);
        im.fill(0.0);
        fe.fft_512(&mut re, &mut im);
        assert!((re[0] - 512.0).abs() < 1e-9);
        for b in 1..N_BINS {
            assert!(re[b].abs() < 1e-9);
            assert!(im[b].abs() < 1e-9);
        }
    }

    #[test]
    fn extract_cancellable_honors_cancel_flag() {
        let fb = vec![0.01f32; N_BINS * MEL_BINS];
        let fe = AudioFrontend::new(&fb);
        // 1.5s of non-zero audio (> 64 frames)
        let pcm: Vec<f32> = (0..24_000).map(|i| ((i as f32) * 0.01).sin()).collect();

        let cancel_true = AtomicBool::new(true);
        let err = fe
            .extract_cancellable(&pcm, &fb, Some(&cancel_true))
            .expect_err("extract_cancellable with cancel=true must return Cancelled");
        assert!(matches!(err, WhistleError::Cancelled));

        let cancel_false = AtomicBool::new(false);
        let uncancelled = fe
            .extract_cancellable(&pcm, &fb, Some(&cancel_false))
            .expect("extract_cancellable with cancel=false must succeed");
        let direct = fe.extract(&pcm, &fb);
        assert_eq!(uncancelled.frames, direct.frames);
        assert_eq!(uncancelled.is_silence, direct.is_silence);
        assert_eq!(uncancelled.mel, direct.mel);
    }

    /// Builds a realistic sparse triangular `[257, 80]` mel filterbank for parity tests.
    fn synthetic_sparse_mel_filterbank() -> Vec<f32> {
        let mut fb = vec![0.0f32; N_BINS * MEL_BINS];
        for c in 0..MEL_BINS {
            // Leave channel 0 all-zero and channel 79 single-bin to cover edge cases.
            if c == 0 {
                continue;
            }
            if c == MEL_BINS - 1 {
                fb[(N_BINS - 1) * MEL_BINS + c] = 0.75;
                continue;
            }
            let center = 2 + (c * (N_BINS - 6)) / MEL_BINS;
            let width = 2 + (c / 16);
            let lo = center.saturating_sub(width);
            let hi = (center + width).min(N_BINS - 1);
            for b in lo..=hi {
                let dist = b.abs_diff(center) as f32;
                let w = (1.0 - dist / ((width + 1) as f32)).max(0.0);
                fb[b * MEL_BINS + c] = w * 0.25;
            }
        }
        fb
    }

    /// Reference naive frontend: single-frame FFT, dense 257x80 matmul, column-major CMVN, full sort.
    fn naive_extract_reference(
        fe: &AudioFrontend,
        pcm: &[f32],
        mel_filterbank: &[f32],
    ) -> AudioFeatures {
        let n = pcm.len().max(WINDOW_SAMPLES);
        let gain = compute_level_gain(pcm, n);
        let frames = n / HOP_SAMPLES;

        let mut mel = vec![0.0f32; frames * MEL_BINS];
        let mut db = Vec::with_capacity(frames);

        let mut fft_re = [0.0f64; N_FFT];
        let mut fft_im = [0.0f64; N_FFT];
        let mut pow = [0.0f32; N_BINS];
        let mut e = [0.0f32; MEL_BINS];
        let log_floor = 2.0_f32.powi(-24);

        for t in 0..frames {
            let center = t * HOP_SAMPLES;
            let half_win = WINDOW_SAMPLES / 2;
            for i in 0..WINDOW_SAMPLES {
                let pos = center + i;
                let sample = if pos >= half_win && pos - half_win < pcm.len() {
                    sanitize_sample(pcm[pos - half_win])
                } else {
                    0.0
                };
                fft_re[i] = f64::from(gain * sample * fe.hann[i]);
                fft_im[i] = 0.0;
            }
            for i in WINDOW_SAMPLES..N_FFT {
                fft_re[i] = 0.0;
                fft_im[i] = 0.0;
            }

            fe.fft_512(&mut fft_re, &mut fft_im);

            for b in 0..N_BINS {
                pow[b] = (fft_re[b] * fft_re[b] + fft_im[b] * fft_im[b]) as f32;
            }

            e.fill(0.0);
            for b in 0..N_BINS {
                let p = pow[b];
                if p == 0.0 {
                    continue;
                }
                let row = &mel_filterbank[b * MEL_BINS..(b + 1) * MEL_BINS];
                for (dst, &w) in e.iter_mut().zip(row.iter()) {
                    *dst += w * p;
                }
            }

            let mut band = 0.0f64;
            for &c in &fe.band_channels {
                band += f64::from(e[c]);
            }
            db.push((10.0 * (band + 1e-30).log10()) as f32);

            let mel_row = &mut mel[t * MEL_BINS..(t + 1) * MEL_BINS];
            for (dst, &ec) in mel_row.iter_mut().zip(e.iter()) {
                *dst = (ec + log_floor).ln();
            }
        }

        if frames > 0 {
            let denom_var = (frames.max(2) - 1) as f64;
            let inv_t = 1.0 / (frames as f64);
            for c in 0..MEL_BINS {
                let mut sum = 0.0f64;
                for t in 0..frames {
                    sum += f64::from(mel[t * MEL_BINS + c]);
                }
                let mean = sum * inv_t;
                let mut sq = 0.0f64;
                for t in 0..frames {
                    let d = f64::from(mel[t * MEL_BINS + c]) - mean;
                    sq += d * d;
                }
                let std = (sq / denom_var).sqrt();
                let inv_std = 1.0 / (std + 1e-5);
                for t in 0..frames {
                    let idx = t * MEL_BINS + c;
                    mel[idx] = ((f64::from(mel[idx]) - mean) * inv_std) as f32;
                }
            }
        }

        let (is_silence, band_db_range) = if frames < 2 {
            (true, 0.0)
        } else {
            db.sort_by(f32::total_cmp);
            let idx_hi = (((frames - 1) as f32) * 0.99).floor() as usize;
            let idx_lo = (((frames - 1) as f32) * 0.10).floor() as usize;
            let range = db[idx_hi.min(frames - 1)] - db[idx_lo.min(frames - 1)];
            (range < 5.0, range)
        };

        AudioFeatures {
            mel,
            frames,
            is_silence,
            band_db_range,
        }
    }

    #[test]
    fn bit_rev_table_matches_iterative_permutation() {
        let fb = vec![0.0f32; N_BINS * MEL_BINS];
        let fe = AudioFrontend::new(&fb);

        let mut j = 0usize;
        assert_eq!(usize::from(fe.bit_rev[0]), 0);
        for i in 1..N_FFT {
            let mut bit = N_FFT >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            assert_eq!(usize::from(fe.bit_rev[i]), j);
            assert_eq!(usize::from(fe.bit_rev[j]), i);
        }
    }

    #[test]
    fn sparse_mel_matches_dense_matmul_bit_exact() {
        let fb = synthetic_sparse_mel_filterbank();
        let fe = AudioFrontend::new(&fb);

        let mut pow = [0.0f32; N_BINS];
        for (b, slot) in pow.iter_mut().enumerate() {
            // Mix zeros and positive spectrum powers.
            *slot = if b % 11 == 0 {
                0.0
            } else {
                ((b as f32) * 0.17).sin().powi(2) * 12.5 + 1e-4
            };
        }

        let mut sparse_mel = [0.0f32; MEL_BINS];
        let sparse_db = fe.mel_from_power(&pow, &mut sparse_mel);

        let mut e_dense = [0.0f32; MEL_BINS];
        for b in 0..N_BINS {
            let p = pow[b];
            if p == 0.0 {
                continue;
            }
            let row = &fb[b * MEL_BINS..(b + 1) * MEL_BINS];
            for (dst, &w) in e_dense.iter_mut().zip(row.iter()) {
                *dst += w * p;
            }
        }
        let mut band = 0.0f64;
        for &c in &fe.band_channels {
            band += f64::from(e_dense[c]);
        }
        let dense_db = (10.0 * (band + 1e-30).log10()) as f32;
        let log_floor = 2.0_f32.powi(-24);
        let dense_mel: Vec<f32> = e_dense.iter().map(|&ec| (ec + log_floor).ln()).collect();

        assert_eq!(sparse_db.to_bits(), dense_db.to_bits());
        for c in 0..MEL_BINS {
            assert_eq!(
                sparse_mel[c].to_bits(),
                dense_mel[c].to_bits(),
                "channel {c} mismatch"
            );
        }
    }

    #[test]
    fn cmvn_row_major_matches_column_major_bit_exact() {
        for &frames in &[1usize, 2, 7, 64, 150] {
            let mut input = vec![0.0f32; frames * MEL_BINS];
            for (idx, slot) in input.iter_mut().enumerate() {
                *slot = ((idx as f32) * 0.137).sin() * 4.5 - 2.25;
            }

            let mut row_major = input.clone();
            cmvn_row_major(&mut row_major, frames);

            let mut col_major = input;
            let denom_var = (frames.max(2) - 1) as f64;
            let inv_t = 1.0 / (frames as f64);
            for c in 0..MEL_BINS {
                let mut sum = 0.0f64;
                for t in 0..frames {
                    sum += f64::from(col_major[t * MEL_BINS + c]);
                }
                let mean = sum * inv_t;
                let mut sq = 0.0f64;
                for t in 0..frames {
                    let d = f64::from(col_major[t * MEL_BINS + c]) - mean;
                    sq += d * d;
                }
                let std = (sq / denom_var).sqrt();
                let inv_std = 1.0 / (std + 1e-5);
                for t in 0..frames {
                    let idx = t * MEL_BINS + c;
                    col_major[idx] = ((f64::from(col_major[idx]) - mean) * inv_std) as f32;
                }
            }

            for (idx, (&a, &b)) in row_major.iter().zip(col_major.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "frames={frames} idx={idx}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn quantile_p99_p10_matches_full_sort_bit_exact() {
        for &n in &[2usize, 3, 10, 11, 63, 64, 100, 101, 500] {
            let mut vals: Vec<f32> = (0..n)
                .map(|i| match i % 7 {
                    0 => -0.0,
                    1 => 0.0,
                    2 => -12.5,
                    _ => ((i as f32) * 1.73).sin() * 50.0,
                })
                .collect();

            let mut sorted = vals.clone();
            sorted.sort_by(f32::total_cmp);
            let idx_hi = ((((n - 1) as f32) * 0.99).floor() as usize).min(n - 1);
            let idx_lo = ((((n - 1) as f32) * 0.10).floor() as usize).min(n - 1);
            let expected = (sorted[idx_hi], sorted[idx_lo]);

            let got = quantile_p99_p10(&mut vals);
            assert_eq!(got.0.to_bits(), expected.0.to_bits(), "n={n} p99 mismatch");
            assert_eq!(got.1.to_bits(), expected.1.to_bits(), "n={n} p10 mismatch");
        }
    }

    #[test]
    fn packed_two_frame_fft_and_full_extract_parity_odd_and_even() {
        let fb = synthetic_sparse_mel_filterbank();
        let fe = AudioFrontend::new(&fb);

        // Cover odd and even frame counts below, at, and above the Rayon threshold (64).
        for &target_frames in &[2usize, 3, 15, 16, 17, 63, 64, 65, 127, 128] {
            let pcm_len = target_frames * HOP_SAMPLES;
            let pcm: Vec<f32> = (0..pcm_len)
                .map(|i| {
                    let t = i as f32 / (SAMPLE_RATE as f32);
                    0.4 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                        + 0.25 * (2.0 * std::f32::consts::PI * 1320.0 * t).cos()
                })
                .collect();

            let opt = fe.extract(&pcm, &fb);
            let naive = naive_extract_reference(&fe, &pcm, &fb);

            assert_eq!(opt.frames, naive.frames);
            assert_eq!(opt.is_silence, naive.is_silence);
            assert!(
                (opt.band_db_range - naive.band_db_range).abs() <= 1e-5,
                "frames={target_frames}: band_db_range {} vs {}",
                opt.band_db_range,
                naive.band_db_range
            );
            assert_eq!(opt.mel.len(), naive.mel.len());
            for (idx, (&a, &b)) in opt.mel.iter().zip(naive.mel.iter()).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-5,
                    "frames={target_frames} idx={idx}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn rayon_parallel_path_matches_sequential_bit_exact() {
        let fb = synthetic_sparse_mel_filterbank();
        let fe = AudioFrontend::new(&fb);

        for &target_frames in &[63usize, 64, 65, 130] {
            let pcm_len = target_frames * HOP_SAMPLES;
            let pcm: Vec<f32> = (0..pcm_len)
                .map(|i| ((i as f32) * 0.031).sin() * 0.6 + ((i as f32) * 0.113).cos() * 0.2)
                .collect();

            let got = fe.extract(&pcm, &fb);

            // Run the exact same packed FFT + sparse mel path sequentially without Rayon.
            let n = pcm.len().max(WINDOW_SAMPLES);
            let gain = compute_level_gain(&pcm, n);
            let frames = n / HOP_SAMPLES;
            let mut seq_mel = vec![0.0f32; frames * MEL_BINS];
            let mut seq_db = vec![0.0f32; frames];
            fe.process_frame_chunk(&pcm, gain, 0, &mut seq_mel, &mut seq_db);
            cmvn_row_major(&mut seq_mel, frames);
            let (hi, lo) = quantile_p99_p10(&mut seq_db);
            let seq_range = hi - lo;

            assert_eq!(got.frames, frames);
            assert_eq!(got.band_db_range.to_bits(), seq_range.to_bits());
            assert_eq!(got.is_silence, seq_range < 5.0);
            for (idx, (&a, &b)) in got.mel.iter().zip(seq_mel.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "frames={target_frames} idx={idx}: parallel {a} vs sequential {b}"
                );
            }
        }
    }

    #[test]
    fn is_trailing_silence_classifies_silence_noise_and_speech_tails() {
        let fb = synthetic_sparse_mel_filterbank();
        let fe = AudioFrontend::new(&fb);

        // 1. Empty slice and pure digital zeros (short & 1.0s) are silence.
        assert!(fe.is_trailing_silence(&[]));
        assert!(fe.is_trailing_silence(&[0.0; 160]));
        assert!(fe.is_trailing_silence(&vec![0.0; SAMPLE_RATE]));

        // 2. Non-finite / out-of-range samples sanitize to 0.0 -> silence.
        assert!(fe.is_trailing_silence(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 70_000.0]));

        // 3. Sub-floor quiet noise (< 1e-3 RMS, -60 dBFS) is silence.
        let sub_floor: Vec<f32> = (0..8_000)
            .map(|i| ((i as f32) * 0.27).sin() * 5e-4)
            .collect();
        assert!(fe.is_trailing_silence(&sub_floor));

        // 4. Stationary low-level room noise (~0.004 RMS, between floor & ceiling, >= 40ms)
        // has flat 250-3500 Hz dynamic range (< 5 dB) -> silence.
        let steady_room_noise: Vec<f32> = (0..8_000)
            .map(|i| {
                let t = i as f32 / (SAMPLE_RATE as f32);
                0.005 * (2.0 * std::f32::consts::PI * 1000.0 * t).sin()
            })
            .collect();
        assert!(fe.is_trailing_silence(&steady_room_noise));

        // 5. Sustained loud tone / steady vowel (>= 0.015 RMS) must NOT be treated as silence
        // even though its internal dynamic range is flat.
        let steady_vowel: Vec<f32> = (0..8_000)
            .map(|i| {
                let t = i as f32 / (SAMPLE_RATE as f32);
                0.05 * (2.0 * std::f32::consts::PI * 1000.0 * t).sin()
            })
            .collect();
        assert!(!fe.is_trailing_silence(&steady_vowel));

        // 6. Soft modulated speech-band signal (RMS between floor & ceiling, >= 5 dB range
        // in 250-3500 Hz) must NOT be treated as silence.
        let mut soft_modulated = vec![0.0f32; 8_000];
        for (i, slot) in soft_modulated
            .iter_mut()
            .enumerate()
            .skip(2_000)
            .take(4_000)
        {
            let t = i as f32 / (SAMPLE_RATE as f32);
            *slot = 0.008 * (2.0 * std::f32::consts::PI * 1000.0 * t).sin();
        }
        assert!(!fe.is_trailing_silence(&soft_modulated));

        // 7. Brief 30 ms speech burst buried in 1.0 s of silence must NOT be treated as silence.
        let mut buried_word = vec![0.0f32; SAMPLE_RATE];
        for (i, slot) in buried_word.iter_mut().enumerate().skip(12_000).take(480) {
            let t = i as f32 / (SAMPLE_RATE as f32);
            *slot = 0.08 * (2.0 * std::f32::consts::PI * 880.0 * t).sin();
        }
        assert!(!fe.is_trailing_silence(&buried_word));

        // 8. Very short (< 40 ms) non-zero slice above floor RMS must conservatively return false.
        let short_tail: Vec<f32> = (0..320)
            .map(|i| {
                let t = i as f32 / (SAMPLE_RATE as f32);
                0.005 * (2.0 * std::f32::consts::PI * 1000.0 * t).sin()
            })
            .collect();
        assert!(!fe.is_trailing_silence(&short_tail));
    }
}
