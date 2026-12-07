//! Pure-Rust `TorchSTFT` (`n_fft=20, hop=5`, periodic Hann) and `SourceModuleHnNSF` (`SineGen`).

use std::f32::consts::PI;

use crate::kernels::{interpolate_linear_1d, upsample_nearest_1d};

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

    /// Forward STFT (`center=True, pad_mode='reflect'`).
    ///
    /// Returns `(magnitude, phase, n_frames)` where `magnitude` and `phase` are channel-first
    /// `[freq_bins, n_frames]`.
    #[must_use]
    pub fn transform(&self, input: &[f32]) -> (Vec<f32>, Vec<f32>, usize) {
        let pad = self.n_fft / 2;
        let len = input.len();
        let padded_len = len + 2 * pad;
        let mut padded = vec![0.0f32; padded_len];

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

        let n_frames = (padded_len - self.n_fft) / self.hop_length + 1;
        let mut mag = vec![0.0f32; self.freq_bins * n_frames];
        let mut phase = vec![0.0f32; self.freq_bins * n_frames];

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

        (mag, phase, n_frames)
    }

    /// Inverse STFT (`center=True`, overlap-add normalized by squared Hann window).
    ///
    /// Takes `mag` and `phase` of shape `[freq_bins, n_frames]` and returns waveform `[L]`.
    #[must_use]
    pub fn inverse(&self, mag: &[f32], phase: &[f32], n_frames: usize) -> Vec<f32> {
        let pad = self.n_fft / 2;
        let out_pad_len = (n_frames - 1) * self.hop_length + self.n_fft;
        let mut out = vec![0.0f32; out_pad_len];
        let mut win_sq = vec![0.0f32; out_pad_len];
        let mut re_buf = vec![0.0f32; self.freq_bins];
        let mut im_buf = vec![0.0f32; self.freq_bins];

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

        out[pad..out_pad_len - pad].to_vec()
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
    /// Generate `har_source` of length `f0_len * upsample_scale` from `f0` (`[f0_len]`).
    ///
    /// When `zero_noise` is `true`, `rand_ini` and additive Gaussian noise are set to `0.0`
    /// for 100% deterministic golden parity against `PyTorch`.
    #[must_use]
    pub fn forward(&self, f0: &[f32], zero_noise: bool, rng: &mut SimpleRng) -> Vec<f32> {
        let f0_up = upsample_nearest_1d(f0, 1, f0.len(), self.upsample_scale);
        let len = f0_up.len();
        let dim = self.harmonic_num + 1;
        let f0_len = f0.len();

        // Generate harmonics: dim channels of length `len`.
        let mut sines = vec![0.0f32; dim * len];
        let mut rad_buf = vec![0.0f32; len];
        let mut phase_ds = vec![0.0f32; f0_len];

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
            let rad_ds = interpolate_linear_1d(&rad_buf, 1, len, f0_len);
            // Cumulative sum * 2 * pi, then * upsample_scale (matching PyTorch op order)
            let mut acc = 0.0f32;
            for t in 0..f0_len {
                acc += rad_ds[t];
                phase_ds[t] = (acc * 2.0 * PI) * (self.upsample_scale as f32);
            }
            // Upsample back to `len` (linear, align_corners=False)
            let phase_up = interpolate_linear_1d(&phase_ds, 1, f0_len, len);

            let dst = &mut sines[h * len..(h + 1) * len];
            for t in 0..len {
                dst[t] = phase_up[t].sin() * self.sine_amp;
            }
        }

        // Apply voiced/unvoiced mask + additive noise, then linear + tanh merge.
        let mut out = vec![0.0f32; len];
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
        out
    }
}
