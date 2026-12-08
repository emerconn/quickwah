//! Pure-Rust `TorchSTFT` (`n_fft=20, hop=5`, periodic Hann) and `SourceModuleHnNSF` (`SineGen`).
//!
//! Runtime-dispatched SIMD (`AVX2+FMA`, `SSE4.1`, `ARM64 NEON`, scalar fallback) for
//! STFT basis dot products, branchless Gaussian PRNG, and `simd_math` transcendentals.

#![allow(clippy::many_single_char_names, clippy::similar_names)]

use std::f32::consts::PI;

use rayon::prelude::*;

use crate::kernels::{axpy_f32, axpy4_f32, interpolate_linear_1d_into, upsample_nearest_1d_into};
use crate::simd_math::{hypot_atan2_slice, sin_scale_slice, sincos_slice, tanh_inplace};

/// Frame tile size for `TorchStft::transform_into` stack buffers (`256 * 4 B = 1 KiB` each).
const STFT_TILE: usize = 256;

/// Minimum number of frames to enable Rayon parallelism across frequency bins in `TorchStft`.
const STFT_RAYON_MIN_FRAMES: usize = 256;

/// Frame tile size for `TorchStft::inverse_into` vectorized polar-to-rect conversion.
const ISTFT_TILE: usize = 64;

/// Maximum `freq_bins` using stack-tiled polar-to-rect in `TorchStft::inverse_into`.
const ISTFT_MAX_STACK_BINS: usize = 16;

/// Sample tile size for L1-resident harmonic merge + noise + `tanh` in `SourceModuleHnNsf`.
const SOURCE_CHUNK: usize = 512;

/// Inverse standard deviation of the symmetric 4-uniform 16-bit Irwin-Hall sum
/// `(u0 + u1) - (u2 + u3)` where `u_i ~ Uniform{0, ..., 65535}`:
/// `Var = 4 * (65536^2 - 1) / 12 = 1_431_655_765.0`, `std = 37_837.227_237_206_48`.
const IRWIN_HALL_4_INV_STD: f32 = 2.642_899_8e-5;

/// Odd multiplier for xorshift32 output mixing (improves bit independence across 16-bit halves).
const XORSHIFT32_MIX_MUL: u32 = 0x27D4_EB2D;

// ============================================================================
// SIMD dual-dot kernels for TorchStft::transform_into
// ============================================================================

/// Scalar reference dual dot product for a tile of `re_out.len()` STFT frames.
fn dual_dot_frames_scalar(
    padded: &[f32],
    hop_length: usize,
    c_row: &[f32],
    s_row: &[f32],
    re_out: &mut [f32],
    im_out: &mut [f32],
) {
    let n_fft = c_row.len();
    let n4 = (n_fft / 4) * 4;
    for (j, (re_dst, im_dst)) in re_out.iter_mut().zip(im_out.iter_mut()).enumerate() {
        let frame = &padded[j * hop_length..j * hop_length + n_fft];
        let mut r0 = 0.0f32;
        let mut r1 = 0.0f32;
        let mut r2 = 0.0f32;
        let mut r3 = 0.0f32;
        let mut i0 = 0.0f32;
        let mut i1 = 0.0f32;
        let mut i2 = 0.0f32;
        let mut i3 = 0.0f32;
        let mut n = 0usize;
        while n < n4 {
            let x0 = frame[n];
            let x1 = frame[n + 1];
            let x2 = frame[n + 2];
            let x3 = frame[n + 3];
            r0 += x0 * c_row[n];
            r1 += x1 * c_row[n + 1];
            r2 += x2 * c_row[n + 2];
            r3 += x3 * c_row[n + 3];
            i0 += x0 * s_row[n];
            i1 += x1 * s_row[n + 1];
            i2 += x2 * s_row[n + 2];
            i3 += x3 * s_row[n + 3];
            n += 4;
        }
        let mut re = (r0 + r1) + (r2 + r3);
        let mut im = (i0 + i1) + (i2 + i3);
        while n < n_fft {
            let x = frame[n];
            re += x * c_row[n];
            im += x * s_row[n];
            n += 1;
        }
        *re_dst = re;
        *im_dst = im;
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn hsum_ps_sse(v: std::arch::x86_64::__m128) -> f32 {
    use std::arch::x86_64::{_mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehl_ps, _mm_shuffle_ps};
    let hi2 = _mm_movehl_ps(v, v);
    let sum2 = _mm_add_ps(v, hi2);
    let hi1 = _mm_shuffle_ps::<0x55>(sum2, sum2);
    _mm_cvtss_f32(_mm_add_ss(sum2, hi1))
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dual_dot_frames_avx2(
    padded: &[f32],
    hop_length: usize,
    c_row: &[f32],
    s_row: &[f32],
    re_out: &mut [f32],
    im_out: &mut [f32],
) {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_fmadd_ps, _mm_loadu_ps, _mm256_castps256_ps128, _mm256_extractf128_ps,
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_setzero_ps,
    };

    let n_fft = c_row.len();
    let chunk = re_out.len();
    if chunk == 0 {
        return;
    }
    let p_ptr = padded.as_ptr();
    let c_ptr = c_row.as_ptr();
    let s_ptr = s_row.as_ptr();

    if n_fft == 20 {
        // SAFETY: n_fft == 20 guarantees c_row and s_row have 20 elements;
        // caller guarantees (chunk - 1) * hop_length + 20 <= padded.len().
        unsafe {
            let c0 = _mm256_loadu_ps(c_ptr);
            let c1 = _mm256_loadu_ps(c_ptr.add(8));
            let c2 = _mm_loadu_ps(c_ptr.add(16));
            let s0 = _mm256_loadu_ps(s_ptr);
            let s1 = _mm256_loadu_ps(s_ptr.add(8));
            let s2 = _mm_loadu_ps(s_ptr.add(16));

            for j in 0..chunk {
                let fp = p_ptr.add(j * hop_length);
                let x0 = _mm256_loadu_ps(fp);
                let x1 = _mm256_loadu_ps(fp.add(8));
                let x2 = _mm_loadu_ps(fp.add(16));

                let re8 = _mm256_fmadd_ps(x1, c1, _mm256_mul_ps(x0, c0));
                let im8 = _mm256_fmadd_ps(x1, s1, _mm256_mul_ps(x0, s0));

                let re4 = _mm_fmadd_ps(
                    x2,
                    c2,
                    _mm_add_ps(_mm256_castps256_ps128(re8), _mm256_extractf128_ps::<1>(re8)),
                );
                let im4 = _mm_fmadd_ps(
                    x2,
                    s2,
                    _mm_add_ps(_mm256_castps256_ps128(im8), _mm256_extractf128_ps::<1>(im8)),
                );

                re_out[j] = hsum_ps_sse(re4);
                im_out[j] = hsum_ps_sse(im4);
            }
        }
        return;
    }

    for j in 0..chunk {
        // SAFETY: caller guarantees (chunk - 1) * hop_length + n_fft <= padded.len().
        let fp = unsafe { p_ptr.add(j * hop_length) };
        let mut re8 = _mm256_setzero_ps();
        let mut im8 = _mm256_setzero_ps();
        let mut n = 0usize;
        while n + 8 <= n_fft {
            // SAFETY: n + 8 <= n_fft.
            unsafe {
                let x = _mm256_loadu_ps(fp.add(n));
                let c = _mm256_loadu_ps(c_ptr.add(n));
                let s = _mm256_loadu_ps(s_ptr.add(n));
                re8 = _mm256_fmadd_ps(x, c, re8);
                im8 = _mm256_fmadd_ps(x, s, im8);
            }
            n += 8;
        }
        let mut re4 = _mm_add_ps(_mm256_castps256_ps128(re8), _mm256_extractf128_ps::<1>(re8));
        let mut im4 = _mm_add_ps(_mm256_castps256_ps128(im8), _mm256_extractf128_ps::<1>(im8));
        while n + 4 <= n_fft {
            // SAFETY: n + 4 <= n_fft.
            unsafe {
                let x = _mm_loadu_ps(fp.add(n));
                let c = _mm_loadu_ps(c_ptr.add(n));
                let s = _mm_loadu_ps(s_ptr.add(n));
                re4 = _mm_fmadd_ps(x, c, re4);
                im4 = _mm_fmadd_ps(x, s, im4);
            }
            n += 4;
        }
        // SAFETY: AVX2+FMA enabled on this function.
        let mut re = unsafe { hsum_ps_sse(re4) };
        let mut im = unsafe { hsum_ps_sse(im4) };
        while n < n_fft {
            // SAFETY: n < n_fft.
            let x = unsafe { *fp.add(n) };
            re += x * c_row[n];
            im += x * s_row[n];
            n += 1;
        }
        re_out[j] = re;
        im_out[j] = im;
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "sse4.1")]
unsafe fn dual_dot_frames_sse41(
    padded: &[f32],
    hop_length: usize,
    c_row: &[f32],
    s_row: &[f32],
    re_out: &mut [f32],
    im_out: &mut [f32],
) {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_loadu_ps, _mm_movehl_ps, _mm_mul_ps,
        _mm_setzero_ps, _mm_shuffle_ps,
    };

    let n_fft = c_row.len();
    let chunk = re_out.len();
    if chunk == 0 {
        return;
    }
    let p_ptr = padded.as_ptr();
    let c_ptr = c_row.as_ptr();
    let s_ptr = s_row.as_ptr();

    if n_fft == 20 {
        // SAFETY: n_fft == 20 guarantees c_row and s_row have 20 elements;
        // caller guarantees (chunk - 1) * hop_length + 20 <= padded.len().
        unsafe {
            let c0 = _mm_loadu_ps(c_ptr);
            let c1 = _mm_loadu_ps(c_ptr.add(4));
            let c2 = _mm_loadu_ps(c_ptr.add(8));
            let c3 = _mm_loadu_ps(c_ptr.add(12));
            let c4 = _mm_loadu_ps(c_ptr.add(16));
            let s0 = _mm_loadu_ps(s_ptr);
            let s1 = _mm_loadu_ps(s_ptr.add(4));
            let s2 = _mm_loadu_ps(s_ptr.add(8));
            let s3 = _mm_loadu_ps(s_ptr.add(12));
            let s4 = _mm_loadu_ps(s_ptr.add(16));

            for j in 0..chunk {
                let fp = p_ptr.add(j * hop_length);
                let x0 = _mm_loadu_ps(fp);
                let x1 = _mm_loadu_ps(fp.add(4));
                let x2 = _mm_loadu_ps(fp.add(8));
                let x3 = _mm_loadu_ps(fp.add(12));
                let x4 = _mm_loadu_ps(fp.add(16));

                let mut re4 = _mm_add_ps(_mm_mul_ps(x0, c0), _mm_mul_ps(x1, c1));
                re4 = _mm_add_ps(re4, _mm_mul_ps(x2, c2));
                re4 = _mm_add_ps(re4, _mm_mul_ps(x3, c3));
                re4 = _mm_add_ps(re4, _mm_mul_ps(x4, c4));

                let mut im4 = _mm_add_ps(_mm_mul_ps(x0, s0), _mm_mul_ps(x1, s1));
                im4 = _mm_add_ps(im4, _mm_mul_ps(x2, s2));
                im4 = _mm_add_ps(im4, _mm_mul_ps(x3, s3));
                im4 = _mm_add_ps(im4, _mm_mul_ps(x4, s4));

                let r_hi2 = _mm_movehl_ps(re4, re4);
                let r_s2 = _mm_add_ps(re4, r_hi2);
                let r_hi1 = _mm_shuffle_ps::<0x55>(r_s2, r_s2);
                re_out[j] = _mm_cvtss_f32(_mm_add_ss(r_s2, r_hi1));

                let i_hi2 = _mm_movehl_ps(im4, im4);
                let i_s2 = _mm_add_ps(im4, i_hi2);
                let i_hi1 = _mm_shuffle_ps::<0x55>(i_s2, i_s2);
                im_out[j] = _mm_cvtss_f32(_mm_add_ss(i_s2, i_hi1));
            }
        }
        return;
    }

    for j in 0..chunk {
        // SAFETY: caller guarantees (chunk - 1) * hop_length + n_fft <= padded.len().
        let fp = unsafe { p_ptr.add(j * hop_length) };
        let mut re4 = _mm_setzero_ps();
        let mut im4 = _mm_setzero_ps();
        let mut n = 0usize;
        while n + 4 <= n_fft {
            // SAFETY: n + 4 <= n_fft.
            unsafe {
                let x = _mm_loadu_ps(fp.add(n));
                let c = _mm_loadu_ps(c_ptr.add(n));
                let s = _mm_loadu_ps(s_ptr.add(n));
                re4 = _mm_add_ps(re4, _mm_mul_ps(x, c));
                im4 = _mm_add_ps(im4, _mm_mul_ps(x, s));
            }
            n += 4;
        }
        let r_hi2 = _mm_movehl_ps(re4, re4);
        let r_s2 = _mm_add_ps(re4, r_hi2);
        let r_hi1 = _mm_shuffle_ps::<0x55>(r_s2, r_s2);
        let mut re = _mm_cvtss_f32(_mm_add_ss(r_s2, r_hi1));

        let i_hi2 = _mm_movehl_ps(im4, im4);
        let i_s2 = _mm_add_ps(im4, i_hi2);
        let i_hi1 = _mm_shuffle_ps::<0x55>(i_s2, i_s2);
        let mut im = _mm_cvtss_f32(_mm_add_ss(i_s2, i_hi1));

        while n < n_fft {
            // SAFETY: n < n_fft.
            let x = unsafe { *fp.add(n) };
            re += x * c_row[n];
            im += x * s_row[n];
            n += 1;
        }
        re_out[j] = re;
        im_out[j] = im;
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
#[target_feature(enable = "neon")]
unsafe fn dual_dot_frames_neon(
    padded: &[f32],
    hop_length: usize,
    c_row: &[f32],
    s_row: &[f32],
    re_out: &mut [f32],
    im_out: &mut [f32],
) {
    use std::arch::aarch64::{vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32, vmulq_f32};

    let n_fft = c_row.len();
    let chunk = re_out.len();
    if chunk == 0 {
        return;
    }
    let p_ptr = padded.as_ptr();
    let c_ptr = c_row.as_ptr();
    let s_ptr = s_row.as_ptr();

    if n_fft == 20 {
        // SAFETY: n_fft == 20 guarantees c_row and s_row have 20 elements;
        // caller guarantees (chunk - 1) * hop_length + 20 <= padded.len().
        unsafe {
            let c0 = vld1q_f32(c_ptr);
            let c1 = vld1q_f32(c_ptr.add(4));
            let c2 = vld1q_f32(c_ptr.add(8));
            let c3 = vld1q_f32(c_ptr.add(12));
            let c4 = vld1q_f32(c_ptr.add(16));
            let s0 = vld1q_f32(s_ptr);
            let s1 = vld1q_f32(s_ptr.add(4));
            let s2 = vld1q_f32(s_ptr.add(8));
            let s3 = vld1q_f32(s_ptr.add(12));
            let s4 = vld1q_f32(s_ptr.add(16));

            for j in 0..chunk {
                let fp = p_ptr.add(j * hop_length);
                let x0 = vld1q_f32(fp);
                let x1 = vld1q_f32(fp.add(4));
                let x2 = vld1q_f32(fp.add(8));
                let x3 = vld1q_f32(fp.add(12));
                let x4 = vld1q_f32(fp.add(16));

                let mut re4 = vmulq_f32(x0, c0);
                re4 = vfmaq_f32(re4, x1, c1);
                re4 = vfmaq_f32(re4, x2, c2);
                re4 = vfmaq_f32(re4, x3, c3);
                re4 = vfmaq_f32(re4, x4, c4);

                let mut im4 = vmulq_f32(x0, s0);
                im4 = vfmaq_f32(im4, x1, s1);
                im4 = vfmaq_f32(im4, x2, s2);
                im4 = vfmaq_f32(im4, x3, s3);
                im4 = vfmaq_f32(im4, x4, s4);

                re_out[j] = vaddvq_f32(re4);
                im_out[j] = vaddvq_f32(im4);
            }
        }
        return;
    }

    for j in 0..chunk {
        // SAFETY: caller guarantees (chunk - 1) * hop_length + n_fft <= padded.len().
        let fp = unsafe { p_ptr.add(j * hop_length) };
        let mut re4 = vdupq_n_f32(0.0);
        let mut im4 = vdupq_n_f32(0.0);
        let mut n = 0usize;
        while n + 4 <= n_fft {
            // SAFETY: n + 4 <= n_fft.
            unsafe {
                let x = vld1q_f32(fp.add(n));
                let c = vld1q_f32(c_ptr.add(n));
                let s = vld1q_f32(s_ptr.add(n));
                re4 = vfmaq_f32(re4, x, c);
                im4 = vfmaq_f32(im4, x, s);
            }
            n += 4;
        }
        let mut re = vaddvq_f32(re4);
        let mut im = vaddvq_f32(im4);
        while n < n_fft {
            // SAFETY: n < n_fft.
            let x = unsafe { *fp.add(n) };
            re += x * c_row[n];
            im += x * s_row[n];
            n += 1;
        }
        re_out[j] = re;
        im_out[j] = im;
    }
}

/// Runtime-dispatched dual dot product for a tile of STFT frames.
#[allow(unsafe_code)]
fn dual_dot_frames(
    padded: &[f32],
    hop_length: usize,
    c_row: &[f32],
    s_row: &[f32],
    re_out: &mut [f32],
    im_out: &mut [f32],
) {
    let chunk = re_out.len();
    assert_eq!(im_out.len(), chunk);
    assert_eq!(c_row.len(), s_row.len());
    if chunk == 0 {
        return;
    }
    let n_fft = c_row.len();
    assert!((chunk - 1) * hop_length + n_fft <= padded.len());

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2+FMA detected and slice bounds verified above.
            unsafe { dual_dot_frames_avx2(padded, hop_length, c_row, s_row, re_out, im_out) };
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: SSE4.1 detected and slice bounds verified above.
            unsafe { dual_dot_frames_sse41(padded, hop_length, c_row, s_row, re_out, im_out) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64 and slice bounds verified above.
        unsafe { dual_dot_frames_neon(padded, hop_length, c_row, s_row, re_out, im_out) };
        return;
    }
    #[allow(unreachable_code)]
    dual_dot_frames_scalar(padded, hop_length, c_row, s_row, re_out, im_out);
}

// ============================================================================
// TorchStft
// ============================================================================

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

    /// Compute one frequency bin `k` across all `n_frames` using tiled SIMD dual-dot +
    /// `hypot_atan2_slice`.
    fn transform_bin(
        &self,
        k: usize,
        padded: &[f32],
        n_frames: usize,
        mag_row: &mut [f32],
        phase_row: &mut [f32],
    ) {
        let c_row = &self.fwd_cos[k * self.n_fft..(k + 1) * self.n_fft];
        let s_row = &self.fwd_sin[k * self.n_fft..(k + 1) * self.n_fft];
        let mut re_buf = [0.0f32; STFT_TILE];
        let mut im_buf = [0.0f32; STFT_TILE];

        let mut t0 = 0usize;
        while t0 < n_frames {
            let chunk = (n_frames - t0).min(STFT_TILE);
            let pad_start = t0 * self.hop_length;
            let pad_end = (t0 + chunk - 1) * self.hop_length + self.n_fft;
            dual_dot_frames(
                &padded[pad_start..pad_end],
                self.hop_length,
                c_row,
                s_row,
                &mut re_buf[..chunk],
                &mut im_buf[..chunk],
            );
            hypot_atan2_slice(
                &re_buf[..chunk],
                &im_buf[..chunk],
                &mut mag_row[t0..t0 + chunk],
                &mut phase_row[t0..t0 + chunk],
            );
            t0 += chunk;
        }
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
        let padded_ro: &[f32] = padded;

        if n_frames >= STFT_RAYON_MIN_FRAMES && self.freq_bins >= 4 {
            mag.par_chunks_mut(n_frames)
                .zip(phase.par_chunks_mut(n_frames))
                .enumerate()
                .for_each(|(k, (mag_row, phase_row))| {
                    self.transform_bin(k, padded_ro, n_frames, mag_row, phase_row);
                });
        } else {
            for (k, (mag_row, phase_row)) in mag
                .chunks_mut(n_frames)
                .zip(phase.chunks_mut(n_frames))
                .enumerate()
            {
                self.transform_bin(k, padded_ro, n_frames, mag_row, phase_row);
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

        if self.freq_bins <= ISTFT_MAX_STACK_BINS {
            let mut re_tile = [0.0f32; ISTFT_MAX_STACK_BINS * ISTFT_TILE];
            let mut im_tile = [0.0f32; ISTFT_MAX_STACK_BINS * ISTFT_TILE];
            let mut t0 = 0usize;
            while t0 < n_frames {
                let tile_len = (n_frames - t0).min(ISTFT_TILE);
                for k in 0..self.freq_bins {
                    let row_off = k * n_frames + t0;
                    let re_dst = &mut re_tile[k * tile_len..(k + 1) * tile_len];
                    let im_dst = &mut im_tile[k * tile_len..(k + 1) * tile_len];
                    sincos_slice(&phase[row_off..row_off + tile_len], im_dst, re_dst);
                    let mag_row = &mag[row_off..row_off + tile_len];
                    for ((r, im), &m) in
                        re_dst.iter_mut().zip(im_dst.iter_mut()).zip(mag_row.iter())
                    {
                        *r *= m;
                        *im *= m;
                    }
                }
                for j in 0..tile_len {
                    for k in 0..self.freq_bins {
                        re_buf[k] = re_tile[k * tile_len + j];
                        im_buf[k] = im_tile[k * tile_len + j];
                    }
                    let base = (t0 + j) * self.hop_length;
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
                t0 += tile_len;
            }
        } else {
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

// ============================================================================
// Fast branchless SIMD PRNG + Irwin-Hall Gaussian sampling
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code, clippy::cast_possible_wrap, clippy::cast_ptr_alignment)]
#[target_feature(enable = "avx2")]
unsafe fn fill_randn_avx2(lanes: &mut [u32; 8], dst: &mut [f32]) {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi32, _mm256_and_si256, _mm256_cvtepi32_ps, _mm256_loadu_si256,
        _mm256_mul_ps, _mm256_mullo_epi32, _mm256_set1_epi32, _mm256_set1_ps, _mm256_slli_epi32,
        _mm256_srli_epi32, _mm256_storeu_ps, _mm256_storeu_si256, _mm256_sub_epi32,
        _mm256_xor_si256,
    };

    let n8 = (dst.len() / 8) * 8;
    let mul = _mm256_set1_epi32(XORSHIFT32_MIX_MUL as i32);
    let mask = _mm256_set1_epi32(0xFFFF);
    let inv_std = _mm256_set1_ps(IRWIN_HALL_4_INV_STD);

    // SAFETY: lanes is [u32; 8] = 32 bytes.
    let mut state = unsafe { _mm256_loadu_si256(lanes.as_ptr().cast::<__m256i>()) };
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;
    while i < n8 {
        state = _mm256_xor_si256(state, _mm256_slli_epi32::<13>(state));
        state = _mm256_xor_si256(state, _mm256_srli_epi32::<17>(state));
        state = _mm256_xor_si256(state, _mm256_slli_epi32::<5>(state));
        let r0 = _mm256_mullo_epi32(state, mul);

        state = _mm256_xor_si256(state, _mm256_slli_epi32::<13>(state));
        state = _mm256_xor_si256(state, _mm256_srli_epi32::<17>(state));
        state = _mm256_xor_si256(state, _mm256_slli_epi32::<5>(state));
        let r1 = _mm256_mullo_epi32(state, mul);

        let a = _mm256_and_si256(r0, mask);
        let b = _mm256_srli_epi32::<16>(r0);
        let c = _mm256_and_si256(r1, mask);
        let d = _mm256_srli_epi32::<16>(r1);

        let sum = _mm256_sub_epi32(_mm256_add_epi32(a, b), _mm256_add_epi32(c, d));
        let z = _mm256_mul_ps(_mm256_cvtepi32_ps(sum), inv_std);
        // SAFETY: i + 8 <= n8 <= dst.len().
        unsafe { _mm256_storeu_ps(dst_ptr.add(i), z) };
        i += 8;
    }
    // SAFETY: lanes is [u32; 8] = 32 bytes.
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), state) };
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code, clippy::cast_possible_wrap, clippy::cast_ptr_alignment)]
#[target_feature(enable = "sse4.1")]
unsafe fn fill_randn_sse41(lanes: &mut [u32; 4], dst: &mut [f32]) {
    use std::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_and_si128, _mm_cvtepi32_ps, _mm_loadu_si128, _mm_mul_ps,
        _mm_mullo_epi32, _mm_set1_epi32, _mm_set1_ps, _mm_slli_epi32, _mm_srli_epi32,
        _mm_storeu_ps, _mm_storeu_si128, _mm_sub_epi32, _mm_xor_si128,
    };

    let n4 = (dst.len() / 4) * 4;
    let mul = _mm_set1_epi32(XORSHIFT32_MIX_MUL as i32);
    let mask = _mm_set1_epi32(0xFFFF);
    let inv_std = _mm_set1_ps(IRWIN_HALL_4_INV_STD);

    // SAFETY: lanes is [u32; 4] = 16 bytes.
    let mut state = unsafe { _mm_loadu_si128(lanes.as_ptr().cast::<__m128i>()) };
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;
    while i < n4 {
        state = _mm_xor_si128(state, _mm_slli_epi32::<13>(state));
        state = _mm_xor_si128(state, _mm_srli_epi32::<17>(state));
        state = _mm_xor_si128(state, _mm_slli_epi32::<5>(state));
        let r0 = _mm_mullo_epi32(state, mul);

        state = _mm_xor_si128(state, _mm_slli_epi32::<13>(state));
        state = _mm_xor_si128(state, _mm_srli_epi32::<17>(state));
        state = _mm_xor_si128(state, _mm_slli_epi32::<5>(state));
        let r1 = _mm_mullo_epi32(state, mul);

        let a = _mm_and_si128(r0, mask);
        let b = _mm_srli_epi32::<16>(r0);
        let c = _mm_and_si128(r1, mask);
        let d = _mm_srli_epi32::<16>(r1);

        let sum = _mm_sub_epi32(_mm_add_epi32(a, b), _mm_add_epi32(c, d));
        let z = _mm_mul_ps(_mm_cvtepi32_ps(sum), inv_std);
        // SAFETY: i + 4 <= n4 <= dst.len().
        unsafe { _mm_storeu_ps(dst_ptr.add(i), z) };
        i += 4;
    }
    // SAFETY: lanes is [u32; 4] = 16 bytes.
    unsafe { _mm_storeu_si128(lanes.as_mut_ptr().cast::<__m128i>(), state) };
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
#[target_feature(enable = "neon")]
unsafe fn fill_randn_neon(lanes: &mut [u32; 4], dst: &mut [f32]) {
    use std::arch::aarch64::{
        vaddq_u32, vandq_u32, vcvtq_f32_s32, vdupq_n_f32, vdupq_n_u32, veorq_u32, vld1q_u32,
        vmulq_f32, vmulq_u32, vreinterpretq_s32_u32, vshlq_n_u32, vshrq_n_u32, vst1q_f32,
        vst1q_u32, vsubq_s32,
    };

    let n4 = (dst.len() / 4) * 4;
    let mul = vdupq_n_u32(XORSHIFT32_MIX_MUL);
    let mask = vdupq_n_u32(0xFFFF);
    let inv_std = vdupq_n_f32(IRWIN_HALL_4_INV_STD);

    // SAFETY: lanes is [u32; 4] = 16 bytes.
    let mut state = unsafe { vld1q_u32(lanes.as_ptr()) };
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;
    while i < n4 {
        state = veorq_u32(state, vshlq_n_u32::<13>(state));
        state = veorq_u32(state, vshrq_n_u32::<17>(state));
        state = veorq_u32(state, vshlq_n_u32::<5>(state));
        let r0 = vmulq_u32(state, mul);

        state = veorq_u32(state, vshlq_n_u32::<13>(state));
        state = veorq_u32(state, vshrq_n_u32::<17>(state));
        state = veorq_u32(state, vshlq_n_u32::<5>(state));
        let r1 = vmulq_u32(state, mul);

        let ab = vreinterpretq_s32_u32(vaddq_u32(vandq_u32(r0, mask), vshrq_n_u32::<16>(r0)));
        let cd = vreinterpretq_s32_u32(vaddq_u32(vandq_u32(r1, mask), vshrq_n_u32::<16>(r1)));
        let sum = vsubq_s32(ab, cd);
        let z = vmulq_f32(vcvtq_f32_s32(sum), inv_std);
        // SAFETY: i + 4 <= n4 <= dst.len().
        unsafe { vst1q_f32(dst_ptr.add(i), z) };
        i += 4;
    }
    // SAFETY: lanes is [u32; 4] = 16 bytes.
    unsafe { vst1q_u32(lanes.as_mut_ptr(), state) };
}

/// Simple deterministic xorshift64* PRNG with branchless Irwin-Hall Gaussian sampling
/// (zero external deps, runtime-dispatched SIMD batch filling).
pub struct SimpleRng {
    state: u64,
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
        }
    }

    #[inline]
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

    /// Fast branchless standard normal `N(0, 1)` approximation via symmetric 4-uniform
    /// 16-bit Irwin-Hall sum (exact zero mean and unit variance, zero transcendentals).
    pub fn randn(&mut self) -> f32 {
        let r = self.next_u64();
        let a = (r & 0xFFFF) as i32;
        let b = ((r >> 16) & 0xFFFF) as i32;
        let c = ((r >> 32) & 0xFFFF) as i32;
        let d = ((r >> 48) & 0xFFFF) as i32;
        ((a + b) - (c + d)) as f32 * IRWIN_HALL_4_INV_STD
    }

    #[inline]
    fn nonzero_u32(v: u32) -> u32 {
        if v == 0 { 0x9E37_79B9 } else { v }
    }

    #[inline]
    fn fold_lanes_into_state(&mut self, lanes: &[u32]) {
        let mut mix = self.state;
        for (idx, &lane) in lanes.iter().enumerate() {
            mix ^= u64::from(lane).rotate_left(((idx * 17) & 63) as u32);
        }
        self.state = if mix == 0 { 0x9E37_79B9_7F4A_7C15 } else { mix };
    }

    /// Fill `dst` with fast branchless `N(0, 1)` samples using runtime-dispatched SIMD.
    #[allow(unsafe_code)]
    pub fn fill_randn(&mut self, dst: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        {
            if dst.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                let mut lanes = [0u32; 8];
                for pair in lanes.chunks_exact_mut(2) {
                    let r = self.next_u64();
                    pair[0] = Self::nonzero_u32(r as u32);
                    pair[1] = Self::nonzero_u32((r >> 32) as u32);
                }
                // SAFETY: AVX2 feature detected above.
                unsafe { fill_randn_avx2(&mut lanes, dst) };
                self.fold_lanes_into_state(&lanes);
                let tail_start = (dst.len() / 8) * 8;
                for x in &mut dst[tail_start..] {
                    *x = self.randn();
                }
                return;
            }
            if dst.len() >= 4 && std::arch::is_x86_feature_detected!("sse4.1") {
                let r0 = self.next_u64();
                let r1 = self.next_u64();
                let mut lanes = [
                    Self::nonzero_u32(r0 as u32),
                    Self::nonzero_u32((r0 >> 32) as u32),
                    Self::nonzero_u32(r1 as u32),
                    Self::nonzero_u32((r1 >> 32) as u32),
                ];
                // SAFETY: SSE4.1 feature detected above.
                unsafe { fill_randn_sse41(&mut lanes, dst) };
                self.fold_lanes_into_state(&lanes);
                let tail_start = (dst.len() / 4) * 4;
                for x in &mut dst[tail_start..] {
                    *x = self.randn();
                }
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if dst.len() >= 4 {
                let r0 = self.next_u64();
                let r1 = self.next_u64();
                let mut lanes = [
                    Self::nonzero_u32(r0 as u32),
                    Self::nonzero_u32((r0 >> 32) as u32),
                    Self::nonzero_u32(r1 as u32),
                    Self::nonzero_u32((r1 >> 32) as u32),
                ];
                // SAFETY: NEON is mandatory on aarch64.
                unsafe { fill_randn_neon(&mut lanes, dst) };
                self.fold_lanes_into_state(&lanes);
                let tail_start = (dst.len() / 4) * 4;
                for x in &mut dst[tail_start..] {
                    *x = self.randn();
                }
                return;
            }
        }
        for x in dst.iter_mut() {
            *x = self.randn();
        }
    }
}

// ============================================================================
// SourceModuleHnNsf
// ============================================================================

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
            let scale = ((h + 1) as f32) / self.sampling_rate;
            for (dst, &f) in rad_buf.iter_mut().zip(f0_up.iter()) {
                let x = f * scale;
                *dst = x - x.floor();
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
            sin_scale_slice(rad_buf, dst, self.sine_amp);
        }

        // Apply voiced/unvoiced mask + additive Gaussian noise, then linear + tanh merge.
        // Because the linear merge sums `w_h * Z_h` for independent standard normals `Z_h`,
        // the combined noise term is identically distributed to `||w||_2 * Z` (1 draw/sample).
        let unvoiced_amp = self.sine_amp / 3.0;
        let weight_l2 = self
            .linear_weight
            .iter()
            .take(dim)
            .map(|&w| w * w)
            .sum::<f32>()
            .sqrt();
        let voiced_noise_scale = self.noise_std * weight_l2;
        let unvoiced_noise_scale = unvoiced_amp * weight_l2;
        let mut noise_buf = [0.0f32; SOURCE_CHUNK];

        let mut offset = 0usize;
        while offset < len {
            let chunk_len = (len - offset).min(SOURCE_CHUNK);
            let out_chunk = &mut out[offset..offset + chunk_len];
            out_chunk.fill(0.0);

            let mut h = 0usize;
            while h + 4 <= dim {
                axpy4_f32(
                    out_chunk,
                    &sines[h * len + offset..h * len + offset + chunk_len],
                    self.linear_weight[h],
                    &sines[(h + 1) * len + offset..(h + 1) * len + offset + chunk_len],
                    self.linear_weight[h + 1],
                    &sines[(h + 2) * len + offset..(h + 2) * len + offset + chunk_len],
                    self.linear_weight[h + 2],
                    &sines[(h + 3) * len + offset..(h + 3) * len + offset + chunk_len],
                    self.linear_weight[h + 3],
                );
                h += 4;
            }
            while h < dim {
                axpy_f32(
                    out_chunk,
                    &sines[h * len + offset..h * len + offset + chunk_len],
                    self.linear_weight[h],
                );
                h += 1;
            }

            let f0_chunk = &f0_up[offset..offset + chunk_len];
            if zero_noise {
                for (o, &f0_val) in out_chunk.iter_mut().zip(f0_chunk.iter()) {
                    let uv = if f0_val > self.voiced_threshold {
                        1.0f32
                    } else {
                        0.0f32
                    };
                    *o = *o * uv + self.linear_bias;
                }
            } else {
                let noise_chunk = &mut noise_buf[..chunk_len];
                rng.fill_randn(noise_chunk);
                for ((o, &f0_val), &z) in out_chunk
                    .iter_mut()
                    .zip(f0_chunk.iter())
                    .zip(noise_chunk.iter())
                {
                    let voiced = f0_val > self.voiced_threshold;
                    let uv = if voiced { 1.0f32 } else { 0.0f32 };
                    let n_scale = if voiced {
                        voiced_noise_scale
                    } else {
                        unvoiced_noise_scale
                    };
                    *o = *o * uv + self.linear_bias + n_scale * z;
                }
            }

            tanh_inplace(out_chunk);
            offset += chunk_len;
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

#[cfg(test)]
mod tests {
    use super::*;

    fn mean_and_std(samples: &[f32]) -> (f64, f64) {
        let n = samples.len() as f64;
        let mean = samples.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
        let var = samples
            .iter()
            .map(|&x| {
                let d = f64::from(x) - mean;
                d * d
            })
            .sum::<f64>()
            / n;
        (mean, var.sqrt())
    }

    #[test]
    fn fast_gaussian_scalar_and_simd_stats() {
        const N: usize = 100_003;
        let mut rng_scalar = SimpleRng::new(0xDEAD_BEEF_CAFE_BABE);
        let scalar_samples: Vec<f32> = (0..N).map(|_| rng_scalar.randn()).collect();
        let (mean_s, std_s) = mean_and_std(&scalar_samples);
        assert!(mean_s.abs() < 0.02, "scalar mean={mean_s}");
        assert!((std_s - 1.0).abs() < 0.02, "scalar std={std_s}");
        assert!(
            scalar_samples
                .iter()
                .all(|x| x.is_finite() && x.abs() < 4.0)
        );

        // Runtime-dispatched fill_randn
        let mut rng_batch1 = SimpleRng::new(0x1234_5678_9ABC_DEF0);
        let mut rng_batch2 = SimpleRng::new(0x1234_5678_9ABC_DEF0);
        let mut batch1 = vec![0.0f32; N];
        let mut batch2 = vec![0.0f32; N];
        rng_batch1.fill_randn(&mut batch1);
        rng_batch2.fill_randn(&mut batch2);
        assert_eq!(batch1, batch2, "fill_randn must be deterministic");

        let (mean_b, std_b) = mean_and_std(&batch1);
        assert!(mean_b.abs() < 0.02, "batch mean={mean_b}");
        assert!((std_b - 1.0).abs() < 0.02, "batch std={std_b}");
        assert!(batch1.iter().all(|x| x.is_finite() && x.abs() < 4.0));

        // Subsequent call advances RNG state
        let mut next_chunk = vec![0.0f32; 64];
        rng_batch1.fill_randn(&mut next_chunk);
        assert_ne!(&next_chunk[..], &batch1[..64]);

        // Exercise each architecture-specific SIMD PRNG kernel directly
        #[cfg(target_arch = "x86_64")]
        #[allow(unsafe_code)]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                let mut lanes = [1u32, 2, 3, 4, 5, 6, 7, 8];
                let mut buf = vec![0.0f32; 65_536];
                // SAFETY: AVX2 detected.
                unsafe { fill_randn_avx2(&mut lanes, &mut buf) };
                let (m, s) = mean_and_std(&buf);
                assert!(m.abs() < 0.02, "avx2 mean={m}");
                assert!((s - 1.0).abs() < 0.02, "avx2 std={s}");
            }
            if std::arch::is_x86_feature_detected!("sse4.1") {
                let mut lanes = [11u32, 22, 33, 44];
                let mut buf = vec![0.0f32; 65_536];
                // SAFETY: SSE4.1 detected.
                unsafe { fill_randn_sse41(&mut lanes, &mut buf) };
                let (m, s) = mean_and_std(&buf);
                assert!(m.abs() < 0.02, "sse41 mean={m}");
                assert!((s - 1.0).abs() < 0.02, "sse41 std={s}");
            }
        }
        #[cfg(target_arch = "aarch64")]
        #[allow(unsafe_code)]
        {
            let mut lanes = [11u32, 22, 33, 44];
            let mut buf = vec![0.0f32; 65_536];
            // SAFETY: NEON mandatory on aarch64.
            unsafe { fill_randn_neon(&mut lanes, &mut buf) };
            let (m, s) = mean_and_std(&buf);
            assert!(m.abs() < 0.02, "neon mean={m}");
            assert!((s - 1.0).abs() < 0.02, "neon std={s}");
        }
    }

    fn transform_scalar_ref(stft: &TorchStft, input: &[f32]) -> (Vec<f32>, Vec<f32>, usize) {
        let pad = stft.n_fft / 2;
        let len = input.len();
        let padded_len = len + 2 * pad;
        let mut padded = vec![0.0f32; padded_len];
        for (i, dst) in padded.iter_mut().enumerate().take(pad) {
            let src = (pad - i).min(len.saturating_sub(1));
            *dst = input[src];
        }
        padded[pad..pad + len].copy_from_slice(input);
        for i in 0..pad {
            let src = len.saturating_sub(2 + i);
            padded[pad + len + i] = input[src];
        }
        let n_frames = stft.transform_n_frames(len);
        let mut mag = vec![0.0f32; stft.freq_bins * n_frames];
        let mut phase = vec![0.0f32; stft.freq_bins * n_frames];
        for t in 0..n_frames {
            let frame = &padded[t * stft.hop_length..t * stft.hop_length + stft.n_fft];
            for k in 0..stft.freq_bins {
                let c_row = &stft.fwd_cos[k * stft.n_fft..(k + 1) * stft.n_fft];
                let s_row = &stft.fwd_sin[k * stft.n_fft..(k + 1) * stft.n_fft];
                let mut re = 0.0f32;
                let mut im = 0.0f32;
                for n in 0..stft.n_fft {
                    re += frame[n] * c_row[n];
                    im += frame[n] * s_row[n];
                }
                mag[k * n_frames + t] = re.hypot(im);
                phase[k * n_frames + t] = im.atan2(re);
            }
        }
        (mag, phase, n_frames)
    }

    #[test]
    fn torch_stft_transform_parity_vs_scalar() {
        for (n_fft, hop, sig_len) in [
            (20usize, 5usize, 120usize), // small (< Rayon threshold), n_fft=20 fast path
            (20, 5, 4100),               // large (>= Rayon threshold), n_fft=20 fast path
            (8, 2, 100),                 // small, general n_fft path
            (8, 2, 1024),                // large, general n_fft path
        ] {
            let stft = TorchStft::new(n_fft, hop);
            let sig: Vec<f32> = (0..sig_len)
                .map(|i| {
                    let t = (i as f32) / 24_000.0;
                    0.5 * (2.0 * PI * 440.0 * t).sin() + 0.25 * (2.0 * PI * 1320.0 * t).cos()
                })
                .collect();

            let (mag_ref, phase_ref, nf_ref) = transform_scalar_ref(&stft, &sig);
            let (mag, phase, nf) = stft.transform(&sig);
            assert_eq!(nf, nf_ref);

            let mut max_mag_err = 0.0f32;
            let mut max_phase_err = 0.0f32;
            let mut max_complex_err = 0.0f32;
            for i in 0..mag.len() {
                max_mag_err = max_mag_err.max((mag[i] - mag_ref[i]).abs());
                let re_err = (mag[i] * phase[i].cos() - mag_ref[i] * phase_ref[i].cos()).abs();
                let im_err = (mag[i] * phase[i].sin() - mag_ref[i] * phase_ref[i].sin()).abs();
                max_complex_err = max_complex_err.max(re_err).max(im_err);
                if mag_ref[i] > 1e-2 {
                    let mut dp = (phase[i] - phase_ref[i]).abs();
                    if dp > PI {
                        dp = (2.0 * PI - dp).abs();
                    }
                    max_phase_err = max_phase_err.max(dp);
                }
            }
            assert!(
                max_mag_err < 1e-5,
                "n_fft={n_fft} len={sig_len}: max_mag_err={max_mag_err}"
            );
            assert!(
                max_complex_err < 1e-5,
                "n_fft={n_fft} len={sig_len}: max_complex_err={max_complex_err}"
            );
            assert!(
                max_phase_err < 1e-4,
                "n_fft={n_fft} len={sig_len}: max_phase_err={max_phase_err}"
            );

            // Roundtrip inverse parity
            let rec = stft.inverse(&mag, &phase, nf);
            assert_eq!(rec.len(), sig.len());
            let max_rt = sig
                .iter()
                .zip(rec.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_rt < 1e-4,
                "n_fft={n_fft} len={sig_len}: roundtrip err={max_rt}"
            );
        }
    }

    #[test]
    fn dual_dot_frames_simd_paths_match_scalar() {
        for (n_fft, hop) in [(20usize, 5usize), (8, 2), (13, 3)] {
            let chunk = 64usize;
            let padded_len = (chunk - 1) * hop + n_fft;
            let padded: Vec<f32> = (0..padded_len).map(|i| ((i as f32) * 0.13).sin()).collect();
            let c_row: Vec<f32> = (0..n_fft).map(|i| ((i as f32) * 0.37).cos()).collect();
            let s_row: Vec<f32> = (0..n_fft).map(|i| -((i as f32) * 0.37).sin()).collect();

            let mut re_ref = vec![0.0f32; chunk];
            let mut im_ref = vec![0.0f32; chunk];
            dual_dot_frames_scalar(&padded, hop, &c_row, &s_row, &mut re_ref, &mut im_ref);

            #[cfg(target_arch = "x86_64")]
            #[allow(unsafe_code)]
            {
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                {
                    let mut re = vec![0.0f32; chunk];
                    let mut im = vec![0.0f32; chunk];
                    // SAFETY: AVX2+FMA detected.
                    unsafe {
                        dual_dot_frames_avx2(&padded, hop, &c_row, &s_row, &mut re, &mut im);
                    }
                    for j in 0..chunk {
                        assert!((re[j] - re_ref[j]).abs() < 1e-5, "avx2 re mismatch");
                        assert!((im[j] - im_ref[j]).abs() < 1e-5, "avx2 im mismatch");
                    }
                }
                if std::arch::is_x86_feature_detected!("sse4.1") {
                    let mut re = vec![0.0f32; chunk];
                    let mut im = vec![0.0f32; chunk];
                    // SAFETY: SSE4.1 detected.
                    unsafe {
                        dual_dot_frames_sse41(&padded, hop, &c_row, &s_row, &mut re, &mut im);
                    }
                    for j in 0..chunk {
                        assert!((re[j] - re_ref[j]).abs() < 1e-5, "sse41 re mismatch");
                        assert!((im[j] - im_ref[j]).abs() < 1e-5, "sse41 im mismatch");
                    }
                }
            }
            #[cfg(target_arch = "aarch64")]
            #[allow(unsafe_code)]
            {
                let mut re = vec![0.0f32; chunk];
                let mut im = vec![0.0f32; chunk];
                // SAFETY: NEON mandatory on aarch64.
                unsafe {
                    dual_dot_frames_neon(&padded, hop, &c_row, &s_row, &mut re, &mut im);
                }
                for j in 0..chunk {
                    assert!((re[j] - re_ref[j]).abs() < 1e-5, "neon re mismatch");
                    assert!((im[j] - im_ref[j]).abs() < 1e-5, "neon im mismatch");
                }
            }
        }
    }

    #[test]
    fn source_module_zero_noise_exactness_and_noise_stats() {
        let src = SourceModuleHnNsf {
            sampling_rate: 24_000.0,
            upsample_scale: 300,
            harmonic_num: 8,
            sine_amp: 0.1,
            noise_std: 0.003,
            voiced_threshold: 10.0,
            linear_weight: vec![0.12, -0.08, 0.15, -0.05, 0.1, 0.07, -0.11, 0.06, 0.09],
            linear_bias: 0.02,
        };
        let f0 = vec![0.0, 180.0, 220.0, 250.0, 0.0, 195.0];

        // zero_noise = true must not consume RNG state and must be seed-independent
        let mut rng_a = SimpleRng::new(1);
        let state_before = rng_a.state;
        let out_a = src.forward(&f0, true, &mut rng_a);
        assert_eq!(rng_a.state, state_before, "zero_noise=true must bypass RNG");

        let mut rng_b = SimpleRng::new(999_999);
        let out_b = src.forward(&f0, true, &mut rng_b);
        assert_eq!(out_a, out_b);

        // Compare zero_noise = true against scalar reference
        let f0_len = f0.len();
        let len = f0_len * src.upsample_scale;
        let dim = src.harmonic_num + 1;
        let mut f0_up = vec![0.0f32; len];
        upsample_nearest_1d_into(&f0, 1, f0_len, src.upsample_scale, &mut f0_up);
        let mut sines = vec![0.0f32; dim * len];
        let mut rad_buf = vec![0.0f32; len];
        let mut rad_ds = vec![0.0f32; f0_len];
        let mut phase_ds = vec![0.0f32; f0_len];
        for h in 0..dim {
            let mult = (h + 1) as f32;
            for t in 0..len {
                rad_buf[t] = (f0_up[t] * mult / src.sampling_rate).rem_euclid(1.0);
            }
            interpolate_linear_1d_into(&rad_buf, 1, len, f0_len, &mut rad_ds);
            let mut acc = 0.0f32;
            for t in 0..f0_len {
                acc += rad_ds[t];
                phase_ds[t] = (acc * 2.0 * PI) * (src.upsample_scale as f32);
            }
            interpolate_linear_1d_into(&phase_ds, 1, f0_len, len, &mut rad_buf);
            for t in 0..len {
                sines[h * len + t] = rad_buf[t].sin() * src.sine_amp;
            }
        }
        let mut ref_out = vec![0.0f32; len];
        for t in 0..len {
            let uv = if f0_up[t] > src.voiced_threshold {
                1.0f32
            } else {
                0.0f32
            };
            let mut sum = src.linear_bias;
            for h in 0..dim {
                sum += sines[h * len + t] * uv * src.linear_weight[h];
            }
            ref_out[t] = sum.tanh();
        }
        let max_err = out_a
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "zero_noise parity max_err={max_err}");

        // zero_noise = false on all-unvoiced frames: check deterministic + expected noise std
        let unvoiced_f0 = vec![0.0f32; 40]; // 12,000 samples
        let mut rng_n1 = SimpleRng::new(42);
        let mut rng_n2 = SimpleRng::new(42);
        let n1 = src.forward(&unvoiced_f0, false, &mut rng_n1);
        let n2 = src.forward(&unvoiced_f0, false, &mut rng_n2);
        assert_eq!(n1, n2, "noisy SourceModuleHnNsf must be deterministic");
        let (mean_n, std_n) = mean_and_std(&n1);
        let weight_l2 = src
            .linear_weight
            .iter()
            .map(|&w| f64::from(w) * f64::from(w))
            .sum::<f64>()
            .sqrt();
        let expected_std = (f64::from(src.sine_amp) / 3.0) * weight_l2;
        assert!(
            (mean_n - f64::from(src.linear_bias)).abs() < 0.005,
            "unvoiced mean={mean_n}"
        );
        assert!(
            (std_n - expected_std).abs() / expected_std < 0.1,
            "unvoiced std={std_n}, expected~={expected_std}"
        );
    }
}
