//! Audio frontend: 80-bin log-mel spectrogram, CMVN, and 250–3500 Hz silence gate.
//!
//! Matches `docs/WHISTLE_SPEC.md` §3 for 16 kHz mono `f32` PCM in `[-1.0, 1.0]`.

use std::f64::consts::PI;
use std::sync::atomic::{AtomicBool, Ordering};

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

/// Precomputed constants for the 512-point FFT, symmetric Hann window, and silence-gate band.
#[derive(Debug, Clone)]
pub struct AudioFrontend {
    hann: [f32; WINDOW_SAMPLES],
    /// Indices of mel channels whose entire non-zero filter support lies within 250–3500 Hz.
    band_channels: Vec<usize>,
    /// Precomputed twiddle factors `(cos, -sin)` for the 512-point FFT.
    twiddle_re: Vec<f64>,
    twiddle_im: Vec<f64>,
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

        // Identify mel channels whose entire non-zero support [lo, hi) lies in [250, 3500] Hz.
        let hz_per_bin = (SAMPLE_RATE as f64) / (N_FFT as f64);
        let mut band_channels = Vec::new();
        for c in 0..MEL_BINS {
            let mut lo = N_BINS;
            let mut hi = 0usize;
            for b in 0..N_BINS {
                if mel_filterbank[b * MEL_BINS + c] > 0.0 {
                    if b < lo {
                        lo = b;
                    }
                    if b + 1 > hi {
                        hi = b + 1;
                    }
                }
            }
            if lo < hi && (lo as f64) * hz_per_bin >= 250.0 && (hi as f64) * hz_per_bin <= 3500.0 {
                band_channels.push(c);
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

        Self {
            hann,
            band_channels,
            twiddle_re,
            twiddle_im,
        }
    }

    /// Extracts CMVN-normalized 80-bin log-mel features and evaluates the silence gate.
    #[must_use]
    pub fn extract(&self, pcm: &[f32], mel_filterbank: &[f32]) -> AudioFeatures {
        self.extract_cancellable(pcm, mel_filterbank, None)
            .expect("uncancellable extract cannot be cancelled")
    }

    /// Extracts CMVN-normalized 80-bin log-mel features and evaluates the silence gate,
    /// checking `cancel` every 64 frames and returning [`WhistleError::Cancelled`] if set.
    pub fn extract_cancellable(
        &self,
        pcm: &[f32],
        mel_filterbank: &[f32],
        cancel: Option<&AtomicBool>,
    ) -> Result<AudioFeatures> {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(WhistleError::Cancelled);
        }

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
            if t % 64 == 0 && cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(WhistleError::Cancelled);
            }
            let center = t * HOP_SAMPLES;
            let half_win = WINDOW_SAMPLES / 2;

            for i in 0..WINDOW_SAMPLES {
                let pos = center + i;
                let sample = if pos >= half_win && pos - half_win < pcm.len() {
                    sanitize_sample(pcm[pos - half_win])
                } else {
                    0.0
                };
                fft_re[i] = f64::from(gain * sample * self.hann[i]);
                fft_im[i] = 0.0;
            }
            for i in WINDOW_SAMPLES..N_FFT {
                fft_re[i] = 0.0;
                fft_im[i] = 0.0;
            }

            self.fft_512(&mut fft_re, &mut fft_im);

            for b in 0..N_BINS {
                let re = fft_re[b];
                let im = fft_im[b];
                pow[b] = (re * re + im * im) as f32;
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
            for &c in &self.band_channels {
                band += f64::from(e[c]);
            }
            db.push((10.0 * (band + 1e-30).log10()) as f32);

            let mel_row = &mut mel[t * MEL_BINS..(t + 1) * MEL_BINS];
            for (dst, &ec) in mel_row.iter_mut().zip(e.iter()) {
                *dst = (ec + log_floor).ln();
            }
        }

        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(WhistleError::Cancelled);
        }

        // Per-channel CMVN (sample std with N - 1 denominator).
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

        Ok(AudioFeatures {
            mel,
            frames,
            is_silence,
            band_db_range,
        })
    }

    /// In-place 512-point radix-2 Cooley-Tukey FFT.
    fn fft_512(&self, re: &mut [f64; N_FFT], im: &mut [f64; N_FFT]) {
        // Bit-reversal permutation (9 bits for N=512).
        let mut j = 0usize;
        for i in 1..N_FFT {
            let mut bit = N_FFT >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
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
    rms.sort_by(f32::total_cmp);
    let idx = (((k - 1) as f32) * 0.99).floor() as usize;
    let q = rms[idx.min(k - 1)];
    if q > 1e-6 { 0.1 / q } else { 1.0 }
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
}
