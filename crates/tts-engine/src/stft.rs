//! Pure-Rust `TorchSTFT` (`n_fft=20, hop=5`, periodic Hann) and `SourceModuleHnNSF` (`SineGen`).

use std::f32::consts::PI;

use crate::kernels::{interpolate_linear_1d_into, upsample_nearest_1d_into};

/// Pure-Rust implementation of `PyTorch`'s `TorchSTFT` (`torch.stft` / `torch.istft`)
/// for small `n_fft` (e.g. `n_fft = 20, hop_length = 5`) using precomputed DFT + periodic Hann
/// matrices. Matches `torch.stft(..., center=True, pad_mode='reflect')` and `torch.istft(..., center=True)`.
pub struct TorchStft {
    n_fft: usize,
    hop_length: usize,
    freq_bins: usize,
    window: Vec<f32>,
    /// `[freq_bins * n_fft]`: `w[n] * cos(2*pi*k*n / n_fft)`
    fwd_cos: Vec<f32>,
    /// `[freq_bins * n_fft]`: `-w[n] * sin(2*pi*k*n / n_fft)`
    fwd_sin: Vec<f32>,
    /// `[n_fft * freq_bins]`: `scale_k * cos(2*pi*k*n / n_fft)`
    inv_cos: Vec<f32>,
    /// `[n_fft * freq_bins]`: `-scale_k * sin(2*pi*k*n / n_fft)`
    inv_sin: Vec<f32>,
}

impl TorchStft {
    /// Construct a `TorchStft` with periodic Hann window (`torch.hann_window(n_fft, periodic=True)`).
    #[must_use]
    pub fn new(n_fft: usize, hop_length: usize) -> Self {
        let freq_bins = n_fft / 2 + 1;
        let mut window = vec![0.0f32; n_fft];
        for (n, w) in window.iter_mut().enumerate() {
            let angle = 2.0 * std::f64::consts::PI * (n as f64) / (n_fft as f64);
            *w = (0.5 * (1.0 - angle.cos())) as f32;
        }

        let mut fwd_cos = vec![0.0f32; freq_bins * n_fft];
        let mut fwd_sin = vec![0.0f32; freq_bins * n_fft];
        for k in 0..freq_bins {
            for n in 0..n_fft {
                let angle = 2.0 * std::f64::consts::PI * (k as f64) * (n as f64) / (n_fft as f64);
                let w = f64::from(window[n]);
                fwd_cos[k * n_fft + n] = (w * angle.cos()) as f32;
                fwd_sin[k * n_fft + n] = (-w * angle.sin()) as f32;
            }
        }

        let mut inv_cos = vec![0.0f32; n_fft * freq_bins];
        let mut inv_sin = vec![0.0f32; n_fft * freq_bins];
        let inv_n = 1.0 / (n_fft as f64);
        for n in 0..n_fft {
            for k in 0..freq_bins {
                let mult = if k == 0 || (n_fft % 2 == 0 && k == freq_bins - 1) {
                    1.0
                } else {
                    2.0
                };
                let angle = 2.0 * std::f64::consts::PI * (k as f64) * (n as f64) / (n_fft as f64);
                inv_cos[n * freq_bins + k] = (inv_n * mult * angle.cos()) as f32;
                inv_sin[n * freq_bins + k] = (-inv_n * mult * angle.sin()) as f32;
            }
        }

        Self {
            n_fft,
            hop_length,
            freq_bins,
            window,
            fwd_cos,
            fwd_sin,
            inv_cos,
            inv_sin,
        }
    }

    /// FFT window size.
    #[must_use]
    pub const fn n_fft(&self) -> usize {
        self.n_fft
    }

    /// Hop length between adjacent STFT frames.
    #[must_use]
    pub const fn hop_length(&self) -> usize {
        self.hop_length
    }

    /// Number of one-sided frequency bins (`n_fft / 2 + 1`).
    #[must_use]
    pub const fn freq_bins(&self) -> usize {
        self.freq_bins
    }

    /// Number of output STFT frames for a waveform of length `input_len`.
    #[must_use]
    pub const fn transform_n_frames(&self, input_len: usize) -> usize {
        let pad = self.n_fft / 2;
        let padded_len = input_len + 2 * pad;
        (padded_len - self.n_fft) / self.hop_length + 1
    }

    /// Padded overlap-add buffer length required by [`Self::inverse_into`].
    #[must_use]
    pub const fn inverse_pad_len(&self, n_frames: usize) -> usize {
        (n_frames - 1) * self.hop_length + self.n_fft
    }

    /// Unpadded output waveform length produced by [`Self::inverse_into`].
    #[must_use]
    pub const fn inverse_out_len(&self, n_frames: usize) -> usize {
        self.inverse_pad_len(n_frames) - 2 * (self.n_fft / 2)
    }

    /// Forward STFT (`center=True, pad_mode='reflect'`), writing into caller-provided buffers.
    ///
    /// `padded_scratch` must have length `>= input.len() + 2 * (n_fft / 2)`.
    /// `mag_out` and `phase_out` must each have length `>= freq_bins * n_frames`.
    /// Returns `n_frames`.
    pub fn transform_into(
        &self,
        input: &[f32],
        padded_scratch: &mut [f32],
        mag_out: &mut [f32],
        phase_out: &mut [f32],
    ) -> usize {
        let pad = self.n_fft / 2;
        let len = input.len();
        let padded_len = len + 2 * pad;
        let padded = &mut padded_scratch[..padded_len];

        // Reflect padding matching torch.nn.functional.pad(..., mode='reflect')
        for (i, dst) in padded.iter_mut().enumerate().take(pad) {
            let src = (pad - i).min(len.saturating_sub(1));
            *dst = input[src];
        }
        padded[pad..pad + len].copy_from_slice(input);
        for i in 0..pad {
            let src = len.saturating_sub(2 + i);
            padded[pad + len + i] = input[src];
        }

        let n_frames = self.transform_n_frames(len);
        let mag = &mut mag_out[..self.freq_bins * n_frames];
        let phase = &mut phase_out[..self.freq_bins * n_frames];

        for t in 0..n_frames {
            let frame = &padded[t * self.hop_length..t * self.hop_length + self.n_fft];
            for k in 0..self.freq_bins {
                let c_row = &self.fwd_cos[k * self.n_fft..(k + 1) * self.n_fft];
                let s_row = &self.fwd_sin[k * self.n_fft..(k + 1) * self.n_fft];
                let mut re = 0.0f32;
                let mut im = 0.0f32;
                for n in 0..self.n_fft {
                    let x = frame[n];
                    re += x * c_row[n];
                    im += x * s_row[n];
                }
                mag[k * n_frames + t] = re.hypot(im);
                phase[k * n_frames + t] = im.atan2(re);
            }
        }

        n_frames
    }

    /// Forward STFT (`center=True, pad_mode='reflect'`).
    ///
    /// Returns `(magnitude, phase, n_frames)` where `magnitude` and `phase` are channel-first
    /// `[freq_bins, n_frames]`.
    #[must_use]
    pub fn transform(&self, input: &[f32]) -> (Vec<f32>, Vec<f32>, usize) {
        let pad = self.n_fft / 2;
        let padded_len = input.len() + 2 * pad;
        let n_frames = self.transform_n_frames(input.len());
        let mut padded = vec![0.0f32; padded_len];
        let mut mag = vec![0.0f32; self.freq_bins * n_frames];
        let mut phase = vec![0.0f32; self.freq_bins * n_frames];
        let nf = self.transform_into(input, &mut padded, &mut mag, &mut phase);
        (mag, phase, nf)
    }

    /// Inverse STFT (`center=True`, overlap-add normalized by squared Hann window),
    /// writing into `wav_out[..inverse_out_len(n_frames)]`.
    ///
    /// `out_pad_scratch` and `win_sq_scratch` must each have length `>= inverse_pad_len(n_frames)`.
    /// `re_im_scratch` must have length `>= 2 * freq_bins`.
    #[allow(clippy::too_many_arguments)]
    pub fn inverse_into(
        &self,
        mag: &[f32],
        phase: &[f32],
        n_frames: usize,
        out_pad_scratch: &mut [f32],
        win_sq_scratch: &mut [f32],
        re_im_scratch: &mut [f32],
        wav_out: &mut [f32],
    ) {
        let pad = self.n_fft / 2;
        let out_pad_len = self.inverse_pad_len(n_frames);
        let out = &mut out_pad_scratch[..out_pad_len];
        let win_sq = &mut win_sq_scratch[..out_pad_len];
        out.fill(0.0);
        win_sq.fill(0.0);

        let (re_buf, rest) = re_im_scratch.split_at_mut(self.freq_bins);
        let im_buf = &mut rest[..self.freq_bins];

        for t in 0..n_frames {
            for k in 0..self.freq_bins {
                let idx = k * n_frames + t;
                let m = mag[idx];
                let p = phase[idx];
                re_buf[k] = m * p.cos();
                im_buf[k] = m * p.sin();
            }
            let base = t * self.hop_length;
            for n in 0..self.n_fft {
                let c_row = &self.inv_cos[n * self.freq_bins..(n + 1) * self.freq_bins];
                let s_row = &self.inv_sin[n * self.freq_bins..(n + 1) * self.freq_bins];
                let mut val = 0.0f32;
                for k in 0..self.freq_bins {
                    val += re_buf[k] * c_row[k] + im_buf[k] * s_row[k];
                }
                let w = self.window[n];
                out[base + n] += val * w;
                win_sq[base + n] += w * w;
            }
        }

        for i in 0..out_pad_len {
            if win_sq[i] > 1e-11 {
                out[i] /= win_sq[i];
            }
        }

        let out_len = out_pad_len - 2 * pad;
        wav_out[..out_len].copy_from_slice(&out[pad..out_pad_len - pad]);
    }

    /// Inverse STFT (`center=True`, overlap-add normalized by squared Hann window).
    ///
    /// Takes `mag` and `phase` of shape `[freq_bins, n_frames]` and returns waveform `[L]`.
    #[must_use]
    pub fn inverse(&self, mag: &[f32], phase: &[f32], n_frames: usize) -> Vec<f32> {
        let out_pad_len = self.inverse_pad_len(n_frames);
        let mut out_pad = vec![0.0f32; out_pad_len];
        let mut win_sq = vec![0.0f32; out_pad_len];
        let mut re_im = vec![0.0f32; 2 * self.freq_bins];
        let mut wav = vec![0.0f32; self.inverse_out_len(n_frames)];
        self.inverse_into(
            mag,
            phase,
            n_frames,
            &mut out_pad,
            &mut win_sq,
            &mut re_im,
            &mut wav,
        );
        wav
    }
}

/// Simple deterministic xorshift64* PRNG with Box-Muller Gaussian sampling (zero external deps).
pub struct SimpleRng {
    state: u64,
    spare: Option<f32>,
}

impl SimpleRng {
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
            spare: None,
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform float in `[0, 1)`.
    pub fn uniform01(&mut self) -> f32 {
        let bits = self.next_u64() >> 40;
        (bits as f32) * (1.0 / 16_777_216.0)
    }

    /// Standard normal `N(0, 1)`.
    pub fn randn(&mut self) -> f32 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let u1 = self.uniform01().max(1e-7);
        let u2 = self.uniform01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        self.spare = Some(r * theta.sin());
        r * theta.cos()
    }
}

/// `SourceModuleHnNSF` (`SineGen` with 8 harmonics + linear/tanh merge).
pub struct SourceModuleHnNsf {
    pub sampling_rate: f32,
    pub upsample_scale: usize,
    pub harmonic_num: usize,
    pub sine_amp: f32,
    pub noise_std: f32,
    pub voiced_threshold: f32,
    /// `[harmonic_num + 1]`
    pub linear_weight: Vec<f32>,
    pub linear_bias: f32,
}

impl SourceModuleHnNsf {
    /// Generate `har_source` of length `f0.len() * upsample_scale` into `out[..len]`
    /// using caller-provided scratch buffers:
    /// - `f0_up`: `>= len`
    /// - `sines`: `>= (harmonic_num + 1) * len`
    /// - `rad_buf`: `>= len` (reused as `phase_up`)
    /// - `rad_ds`: `>= f0.len()`
    /// - `phase_ds`: `>= f0.len()`
    ///
    /// When `zero_noise` is `true`, `rand_ini` and additive Gaussian noise are set to `0.0`
    /// for 100% deterministic golden parity against `PyTorch`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_into(
        &self,
        f0: &[f32],
        zero_noise: bool,
        rng: &mut SimpleRng,
        out: &mut [f32],
        f0_up: &mut [f32],
        sines: &mut [f32],
        rad_buf: &mut [f32],
        rad_ds: &mut [f32],
        phase_ds: &mut [f32],
    ) {
        let f0_len = f0.len();
        let len = f0_len * self.upsample_scale;
        let dim = self.harmonic_num + 1;

        let f0_up = &mut f0_up[..len];
        upsample_nearest_1d_into(f0, 1, f0_len, self.upsample_scale, f0_up);

        let sines = &mut sines[..dim * len];
        let rad_buf = &mut rad_buf[..len];
        let rad_ds = &mut rad_ds[..f0_len];
        let phase_ds = &mut phase_ds[..f0_len];
        let out = &mut out[..len];

        // Generate harmonics: dim channels of length `len`.
        for h in 0..dim {
            let mult = (h + 1) as f32;
            for t in 0..len {
                let r = (f0_up[t] * mult / self.sampling_rate).rem_euclid(1.0);
                rad_buf[t] = r;
            }
            if !zero_noise && h > 0 && len > 0 {
                rad_buf[0] += rng.uniform01();
            }

            // Downsample rad_values by 1/upsample_scale (linear, align_corners=False)
            interpolate_linear_1d_into(rad_buf, 1, len, f0_len, rad_ds);
            // Cumulative sum * 2 * pi, then * upsample_scale (matching PyTorch op order)
            let mut acc = 0.0f32;
            for t in 0..f0_len {
                acc += rad_ds[t];
                phase_ds[t] = (acc * 2.0 * PI) * (self.upsample_scale as f32);
            }
            // Upsample back to `len` (linear, align_corners=False), reusing `rad_buf` as `phase_up`
            interpolate_linear_1d_into(phase_ds, 1, f0_len, len, rad_buf);

            let dst = &mut sines[h * len..(h + 1) * len];
            for t in 0..len {
                dst[t] = rad_buf[t].sin() * self.sine_amp;
            }
        }

        // Apply voiced/unvoiced mask + additive noise, then linear + tanh merge.
        let unvoiced_amp = self.sine_amp / 3.0;
        for t in 0..len {
            let uv = if f0_up[t] > self.voiced_threshold {
                1.0f32
            } else {
                0.0f32
            };
            let noise_amp = uv * self.noise_std + (1.0 - uv) * unvoiced_amp;
            let mut sum = self.linear_bias;
            for h in 0..dim {
                let noise = if zero_noise {
                    0.0
                } else {
                    noise_amp * rng.randn()
                };
                let val = sines[h * len + t] * uv + noise;
                sum += val * self.linear_weight[h];
            }
            out[t] = sum.tanh();
        }
    }

    /// Generate `har_source` of length `f0_len * upsample_scale` from `f0` (`[f0_len]`).
    ///
    /// When `zero_noise` is `true`, `rand_ini` and additive Gaussian noise are set to `0.0`
    /// for 100% deterministic golden parity against `PyTorch`.
    #[must_use]
    pub fn forward(&self, f0: &[f32], zero_noise: bool, rng: &mut SimpleRng) -> Vec<f32> {
        let f0_len = f0.len();
        let len = f0_len * self.upsample_scale;
        let dim = self.harmonic_num + 1;
        let mut out = vec![0.0f32; len];
        let mut f0_up = vec![0.0f32; len];
        let mut sines = vec![0.0f32; dim * len];
        let mut rad_buf = vec![0.0f32; len];
        let mut rad_ds = vec![0.0f32; f0_len];
        let mut phase_ds = vec![0.0f32; f0_len];
        self.forward_into(
            f0,
            zero_noise,
            rng,
            &mut out,
            &mut f0_up,
            &mut sines,
            &mut rad_buf,
            &mut rad_ds,
            &mut phase_ds,
        );
        out
    }
}
