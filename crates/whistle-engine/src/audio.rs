//! Audio frontend: SIMD `i16 -> f32` PCM normalization, real-input radix-4 `f32` FFT-512,
//! vectorized `ln_ps` 80-bin log-mel spectrogram, CMVN, and 250–3500 Hz silence gate.
//!
//! Matches `docs/WHISTLE_SPEC.md` §3 for 16 kHz mono `f32` PCM in `[-1.0, 1.0]`.
//! All SIMD paths use runtime feature detection (`x86_64` `AVX2+FMA` / `SSE4.1`,
//! `aarch64` `NEON`) with an exact pure-Rust scalar fallback.

use std::f64::consts::PI;
use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;

use crate::{Result, WhistleError};

/// Expected input sample rate (Hz).
pub const SAMPLE_RATE: usize = 16_000;
/// FFT size in samples.
pub const N_FFT: usize = 512;
/// Half FFT size (complex radix-4 FFT length for real-input 512-point FFT).
const RFFT_HALF: usize = N_FFT / 2;
/// Quarter FFT size (real-FFT unpack twiddle length).
const RFFT_QUARTER: usize = N_FFT / 4;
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

/// Exact power-of-two reciprocal scale for `i16 -> f32` normalization (`1.0 / 32768.0`).
const INV_I16_SCALE: f32 = 1.0 / 32_768.0;
/// Log-mel energy floor (`2^-24`).
const MEL_LOG_FLOOR: f32 = 1.0 / 16_777_216.0;

// Cephes single-precision natural logarithm minimax polynomial constants for
// `m in [sqrt(0.5), sqrt(2.0)]`, `f = m - 1.0`, `ln(1 + f) = f - 0.5*f^2 + f^3 * P(f)`.
const LN_MAGIC_MIN: i32 = 0x3f35_04f3; // sqrt(0.5)
const LN2_HI: f32 = f32::from_bits(0x3f31_8000); // 710/1024 = 0.693359375, exact in 11 mantissa bits
const LN2_LO: f32 = -2.121_944_4e-4; // LN2_HI + LN2_LO == ln(2) to ~33 bits
const LN_C9: f32 = 7.037_683_6e-2;
const LN_C8: f32 = -1.151_461e-1;
const LN_C7: f32 = 1.167_699_9e-1;
const LN_C6: f32 = -1.242_014_1e-1;
const LN_C5: f32 = 1.424_932_3e-1;
const LN_C4: f32 = -1.666_805_8e-1;
const LN_C3: f32 = 2.000_071_5e-1;
const LN_C2: f32 = -2.499_999_4e-1;
const LN_C1: f32 = 3.333_333e-1;

/// Runtime-dispatched SIMD backend for audio frontend kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AudioSimdBackend {
    #[cfg(target_arch = "x86_64")]
    Avx2Fma,
    #[cfg(target_arch = "x86_64")]
    Sse41,
    #[cfg(target_arch = "aarch64")]
    Neon,
    Scalar,
}

#[inline]
fn detect_backend() -> AudioSimdBackend {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return AudioSimdBackend::Avx2Fma;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            return AudioSimdBackend::Sse41;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return AudioSimdBackend::Neon;
        }
    }
    AudioSimdBackend::Scalar
}

/// Converts signed 16-bit PCM samples to normalized `f32` in `[-1.0, 1.0)` (`s / 32768.0`)
/// using runtime-dispatched SIMD (`AVX2+FMA`, `SSE4.1`, `NEON`) with a bit-exact scalar fallback.
///
/// # Panics
///
/// Panics if `src.len() != dst.len()`.
pub fn pcm_i16_to_f32(src: &[i16], dst: &mut [f32]) {
    assert_eq!(
        src.len(),
        dst.len(),
        "pcm_i16_to_f32: src len {} != dst len {}",
        src.len(),
        dst.len()
    );
    pcm_i16_to_f32_with_backend(src, dst, detect_backend());
}

/// Appends normalized `f32` PCM samples converted from `src` (`s / 32768.0`) onto `dst`.
pub fn extend_pcm_i16_as_f32(src: &[i16], dst: &mut Vec<f32>) {
    let old_len = dst.len();
    dst.resize(old_len + src.len(), 0.0);
    pcm_i16_to_f32(src, &mut dst[old_len..]);
}

/// Converts raw little-endian 16-bit PCM bytes (`src.len() == dst.len() * 2`) to normalized
/// `f32` in `[-1.0, 1.0)` (`s / 32768.0`) using runtime-dispatched SIMD.
///
/// # Panics
///
/// Panics if `src.len() != dst.len() * 2`.
pub fn pcm_i16_le_bytes_to_f32(src: &[u8], dst: &mut [f32]) {
    assert_eq!(
        src.len(),
        dst.len() * 2,
        "pcm_i16_le_bytes_to_f32: byte len {} != 2 * dst len {}",
        src.len(),
        dst.len()
    );
    pcm_i16_le_bytes_to_f32_with_backend(src, dst, detect_backend());
}

/// Appends normalized `f32` PCM samples converted from raw little-endian `i16` bytes onto `dst`.
///
/// Any trailing odd byte (if `src.len()` is not even) is ignored.
pub fn extend_pcm_i16_le_bytes_as_f32(src: &[u8], dst: &mut Vec<f32>) {
    let samples = src.len() / 2;
    let old_len = dst.len();
    dst.resize(old_len + samples, 0.0);
    pcm_i16_le_bytes_to_f32(&src[..samples * 2], &mut dst[old_len..]);
}

#[inline]
fn pcm_i16_to_f32_with_backend(src: &[i16], dst: &mut [f32], backend: AudioSimdBackend) {
    match backend {
        #[cfg(target_arch = "x86_64")]
        AudioSimdBackend::Avx2Fma => {
            #[allow(unsafe_code)]
            // SAFETY: AVX2+FMA verified via runtime feature detection.
            unsafe {
                pcm_i16_to_f32_avx2(src, dst);
            }
        }
        #[cfg(target_arch = "x86_64")]
        AudioSimdBackend::Sse41 => {
            #[allow(unsafe_code)]
            // SAFETY: SSE4.1 verified via runtime feature detection.
            unsafe {
                pcm_i16_to_f32_sse41(src, dst);
            }
        }
        #[cfg(target_arch = "aarch64")]
        AudioSimdBackend::Neon => {
            #[allow(unsafe_code)]
            // SAFETY: NEON verified via runtime feature detection.
            unsafe {
                pcm_i16_to_f32_neon(src, dst);
            }
        }
        AudioSimdBackend::Scalar => pcm_i16_to_f32_scalar(src, dst),
    }
}

#[inline]
fn pcm_i16_le_bytes_to_f32_with_backend(src: &[u8], dst: &mut [f32], backend: AudioSimdBackend) {
    #[cfg(target_endian = "little")]
    match backend {
        #[cfg(target_arch = "x86_64")]
        AudioSimdBackend::Avx2Fma => {
            #[allow(unsafe_code)]
            // SAFETY: AVX2+FMA verified via runtime feature detection; target is little-endian.
            unsafe {
                pcm_i16_le_bytes_to_f32_avx2(src, dst);
            }
        }
        #[cfg(target_arch = "x86_64")]
        AudioSimdBackend::Sse41 => {
            #[allow(unsafe_code)]
            // SAFETY: SSE4.1 verified via runtime feature detection; target is little-endian.
            unsafe {
                pcm_i16_le_bytes_to_f32_sse41(src, dst);
            }
        }
        #[cfg(target_arch = "aarch64")]
        AudioSimdBackend::Neon => {
            #[allow(unsafe_code)]
            // SAFETY: NEON verified via runtime feature detection; target is little-endian.
            unsafe {
                pcm_i16_le_bytes_to_f32_neon(src, dst);
            }
        }
        AudioSimdBackend::Scalar => pcm_i16_le_bytes_to_f32_scalar(src, dst),
    }
    #[cfg(not(target_endian = "little"))]
    {
        let _ = backend;
        pcm_i16_le_bytes_to_f32_scalar(src, dst);
    }
}

#[inline]
fn pcm_i16_to_f32_scalar(src: &[i16], dst: &mut [f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = f32::from(s) * INV_I16_SCALE;
    }
}

#[inline]
fn pcm_i16_le_bytes_to_f32_scalar(src: &[u8], dst: &mut [f32]) {
    for (d, chunk) in dst.iter_mut().zip(src.chunks_exact(2)) {
        let s = i16::from_le_bytes([chunk[0], chunk[1]]);
        *d = f32::from(s) * INV_I16_SCALE;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(unsafe_code, clippy::cast_ptr_alignment)]
unsafe fn pcm_i16_to_f32_avx2(src: &[i16], dst: &mut [f32]) {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm256_cvtepi16_epi32, _mm256_cvtepi32_ps, _mm256_mul_ps,
        _mm256_set1_ps, _mm256_storeu_ps,
    };

    let n = src.len();
    let scale = _mm256_set1_ps(INV_I16_SCALE);
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n`, unaligned loads/stores on valid slice bounds.
        unsafe {
            let v0 = _mm_loadu_si128(src_ptr.add(i).cast::<__m128i>());
            let v1 = _mm_loadu_si128(src_ptr.add(i + 8).cast::<__m128i>());
            let f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(v0)), scale);
            let f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(v1)), scale);
            _mm256_storeu_ps(dst_ptr.add(i), f0);
            _mm256_storeu_ps(dst_ptr.add(i + 8), f1);
        }
        i += 16;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`, unaligned load/store on valid slice bounds.
        unsafe {
            let v0 = _mm_loadu_si128(src_ptr.add(i).cast::<__m128i>());
            let f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(v0)), scale);
            _mm256_storeu_ps(dst_ptr.add(i), f0);
        }
        i += 8;
    }
    pcm_i16_to_f32_scalar(&src[i..], &mut dst[i..]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(unsafe_code, clippy::cast_ptr_alignment)]
unsafe fn pcm_i16_le_bytes_to_f32_avx2(src: &[u8], dst: &mut [f32]) {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm256_cvtepi16_epi32, _mm256_cvtepi32_ps, _mm256_mul_ps,
        _mm256_set1_ps, _mm256_storeu_ps,
    };

    let n = dst.len();
    let scale = _mm256_set1_ps(INV_I16_SCALE);
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;

    while i + 16 <= n {
        // SAFETY: `2 * (i + 16) <= src.len()` and `i + 16 <= dst.len()`.
        unsafe {
            let v0 = _mm_loadu_si128(src_ptr.add(i * 2).cast::<__m128i>());
            let v1 = _mm_loadu_si128(src_ptr.add((i + 8) * 2).cast::<__m128i>());
            let f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(v0)), scale);
            let f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(v1)), scale);
            _mm256_storeu_ps(dst_ptr.add(i), f0);
            _mm256_storeu_ps(dst_ptr.add(i + 8), f1);
        }
        i += 16;
    }
    while i + 8 <= n {
        // SAFETY: `2 * (i + 8) <= src.len()` and `i + 8 <= dst.len()`.
        unsafe {
            let v0 = _mm_loadu_si128(src_ptr.add(i * 2).cast::<__m128i>());
            let f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(v0)), scale);
            _mm256_storeu_ps(dst_ptr.add(i), f0);
        }
        i += 8;
    }
    pcm_i16_le_bytes_to_f32_scalar(&src[i * 2..], &mut dst[i..]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
#[allow(unsafe_code, clippy::cast_ptr_alignment)]
unsafe fn pcm_i16_to_f32_sse41(src: &[i16], dst: &mut [f32]) {
    use std::arch::x86_64::{
        __m128i, _mm_cvtepi16_epi32, _mm_cvtepi32_ps, _mm_loadu_si128, _mm_mul_ps, _mm_set1_ps,
        _mm_srli_si128, _mm_storeu_ps,
    };

    let n = src.len();
    let scale = _mm_set1_ps(INV_I16_SCALE);
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`, unaligned load/stores on valid slice bounds.
        unsafe {
            let v = _mm_loadu_si128(src_ptr.add(i).cast::<__m128i>());
            let lo = _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi16_epi32(v)), scale);
            let hi = _mm_mul_ps(
                _mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_srli_si128::<8>(v))),
                scale,
            );
            _mm_storeu_ps(dst_ptr.add(i), lo);
            _mm_storeu_ps(dst_ptr.add(i + 4), hi);
        }
        i += 8;
    }
    pcm_i16_to_f32_scalar(&src[i..], &mut dst[i..]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
#[allow(unsafe_code, clippy::cast_ptr_alignment)]
unsafe fn pcm_i16_le_bytes_to_f32_sse41(src: &[u8], dst: &mut [f32]) {
    use std::arch::x86_64::{
        __m128i, _mm_cvtepi16_epi32, _mm_cvtepi32_ps, _mm_loadu_si128, _mm_mul_ps, _mm_set1_ps,
        _mm_srli_si128, _mm_storeu_ps,
    };

    let n = dst.len();
    let scale = _mm_set1_ps(INV_I16_SCALE);
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;

    while i + 8 <= n {
        // SAFETY: `2 * (i + 8) <= src.len()` and `i + 8 <= dst.len()`.
        unsafe {
            let v = _mm_loadu_si128(src_ptr.add(i * 2).cast::<__m128i>());
            let lo = _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi16_epi32(v)), scale);
            let hi = _mm_mul_ps(
                _mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_srli_si128::<8>(v))),
                scale,
            );
            _mm_storeu_ps(dst_ptr.add(i), lo);
            _mm_storeu_ps(dst_ptr.add(i + 4), hi);
        }
        i += 8;
    }
    pcm_i16_le_bytes_to_f32_scalar(&src[i * 2..], &mut dst[i..]);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(unsafe_code)]
unsafe fn pcm_i16_to_f32_neon(src: &[i16], dst: &mut [f32]) {
    use std::arch::aarch64::{
        vcvtq_f32_s32, vdupq_n_f32, vget_low_s16, vld1q_s16, vmovl_high_s16, vmovl_s16, vmulq_f32,
        vst1q_f32,
    };

    let n = src.len();
    let scale = vdupq_n_f32(INV_I16_SCALE);
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`, valid NEON vector loads/stores within bounds.
        unsafe {
            let v = vld1q_s16(src_ptr.add(i));
            let lo = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))), scale);
            let hi = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(v)), scale);
            vst1q_f32(dst_ptr.add(i), lo);
            vst1q_f32(dst_ptr.add(i + 4), hi);
        }
        i += 8;
    }
    pcm_i16_to_f32_scalar(&src[i..], &mut dst[i..]);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(unsafe_code)]
unsafe fn pcm_i16_le_bytes_to_f32_neon(src: &[u8], dst: &mut [f32]) {
    use std::arch::aarch64::{
        vcvtq_f32_s32, vdupq_n_f32, vget_low_s16, vld1q_u8, vmovl_high_s16, vmovl_s16, vmulq_f32,
        vreinterpretq_s16_u8, vst1q_f32,
    };

    let n = dst.len();
    let scale = vdupq_n_f32(INV_I16_SCALE);
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;

    while i + 8 <= n {
        // SAFETY: `2 * (i + 8) <= src.len()` and `i + 8 <= dst.len()`.
        unsafe {
            let v = vreinterpretq_s16_u8(vld1q_u8(src_ptr.add(i * 2)));
            let lo = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))), scale);
            let hi = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(v)), scale);
            vst1q_f32(dst_ptr.add(i), lo);
            vst1q_f32(dst_ptr.add(i + 4), hi);
        }
        i += 8;
    }
    pcm_i16_le_bytes_to_f32_scalar(&src[i * 2..], &mut dst[i..]);
}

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
const PARALLEL_FRAME_THRESHOLD: usize = 256;
/// Frames processed per Rayon task (~100 µs/chunk with SIMD radix-4 FFT + `ln_ps`).
const PARALLEL_CHUNK_FRAMES: usize = 128;

/// Non-zero FFT bin span and packed weight offset for one mel filterbank channel.
#[derive(Debug, Clone, Copy)]
struct MelChannelRange {
    start: usize,
    end: usize,
    weight_offset: usize,
}

/// Precomputed flat `f32` twiddle factors `(W_len^k, W_len^{2k}, W_len^{3k})` for a radix-4 stage
/// with quarter-span `Q` (`len = 4 * Q`).
#[derive(Debug, Clone)]
struct Radix4StageTwiddles<const Q: usize> {
    w1_re: [f32; Q],
    w1_im: [f32; Q],
    w2_re: [f32; Q],
    w2_im: [f32; Q],
    w3_re: [f32; Q],
    w3_im: [f32; Q],
}

impl<const Q: usize> Radix4StageTwiddles<Q> {
    fn new() -> Self {
        let len = (4 * Q) as f64;
        let mut w1_re = [0.0f32; Q];
        let mut w1_im = [0.0f32; Q];
        let mut w2_re = [0.0f32; Q];
        let mut w2_im = [0.0f32; Q];
        let mut w3_re = [0.0f32; Q];
        let mut w3_im = [0.0f32; Q];
        for k in 0..Q {
            let kf = k as f64;
            let (s1, c1) = (-2.0 * PI * kf / len).sin_cos();
            let (s2, c2) = (-2.0 * PI * (2.0 * kf) / len).sin_cos();
            let (s3, c3) = (-2.0 * PI * (3.0 * kf) / len).sin_cos();
            w1_re[k] = c1 as f32;
            w1_im[k] = s1 as f32;
            w2_re[k] = c2 as f32;
            w2_im[k] = s2 as f32;
            w3_re[k] = c3 as f32;
            w3_im[k] = s3 as f32;
        }
        Self {
            w1_re,
            w1_im,
            w2_re,
            w2_im,
            w3_re,
            w3_im,
        }
    }
}

/// Precomputed constants for the 512-point real-input radix-4 `f32` FFT, symmetric Hann window,
/// sparse mel filterbank, and silence-gate band.
#[derive(Debug, Clone)]
pub struct AudioFrontend {
    backend: AudioSimdBackend,
    hann: [f32; WINDOW_SAMPLES],
    /// Indices of mel channels whose entire non-zero filter support lies within 250–3500 Hz.
    band_channels: Vec<usize>,
    /// 3-digit base-4 reversal table for the 256-point radix-4 complex FFT (`64` groups of 4).
    rev4_64: [u8; 64],
    /// Precomputed radix-4 twiddle tables for stages `len = 16`, `64`, and `256`.
    tw_stage1: Radix4StageTwiddles<4>,
    tw_stage2: Radix4StageTwiddles<16>,
    tw_stage3: Radix4StageTwiddles<64>,
    /// Precomputed real-FFT 512-point unpack twiddles `W_512^k` for `k in 0..128`.
    rfft_tw_re: [f32; RFFT_QUARTER],
    rfft_tw_im: [f32; RFFT_QUARTER],
    /// Non-zero bin ranges `[start, end)` and weight offsets for each of the 80 mel channels.
    mel_ranges: [MelChannelRange; MEL_BINS],
    /// Contiguous packed mel filterbank weights indexed by `mel_ranges`.
    mel_weights: Vec<f32>,
}

impl AudioFrontend {
    /// Builds the audio frontend using the shipped `[257, 80]` mel filterbank.
    #[must_use]
    pub fn new(mel_filterbank: &[f32]) -> Self {
        let backend = detect_backend();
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

        // Precompute 3-digit base-4 reversal table for 256-point radix-4 DIT FFT:
        // `rev4_256(4 * g + r) = rev4_64[g] + 64 * r`.
        let mut rev4_64 = [0u8; 64];
        for (g, slot) in rev4_64.iter_mut().enumerate() {
            let d0 = g & 3;
            let d1 = (g >> 2) & 3;
            let d2 = (g >> 4) & 3;
            *slot = ((d0 << 4) | (d1 << 2) | d2) as u8;
        }

        // Precompute real-FFT 512-point unpack twiddles `W_512^k = exp(-i * 2*pi * k / 512)`.
        let mut rfft_tw_re = [0.0f32; RFFT_QUARTER];
        let mut rfft_tw_im = [0.0f32; RFFT_QUARTER];
        for k in 0..RFFT_QUARTER {
            let (s, c) = (-2.0 * PI * (k as f64) / (N_FFT as f64)).sin_cos();
            rfft_tw_re[k] = c as f32;
            rfft_tw_im[k] = s as f32;
        }

        Self {
            backend,
            hann,
            band_channels,
            rev4_64,
            tw_stage1: Radix4StageTwiddles::new(),
            tw_stage2: Radix4StageTwiddles::new(),
            tw_stage3: Radix4StageTwiddles::new(),
            rfft_tw_re,
            rfft_tw_im,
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
        self.extract_with_backend(pcm, cancel, self.backend)
    }

    fn extract_with_backend(
        &self,
        pcm: &[f32],
        cancel: Option<&AtomicBool>,
        backend: AudioSimdBackend,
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
                    self.process_frame_chunk_with_backend(
                        pcm,
                        gain,
                        chunk_idx * PARALLEL_CHUNK_FRAMES,
                        mel_chunk,
                        db_chunk,
                        backend,
                    );
                    Ok(())
                })?;
        } else if frames > 0 {
            self.process_frame_chunk_with_backend(pcm, gain, 0, &mut mel, &mut db, backend);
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
        self.process_frame_chunk_with_backend(pcm, gain, 0, &mut mel, &mut db, self.backend);

        let (hi, lo) = quantile_p99_p10(&mut db);
        (hi - lo) < 5.0
    }

    /// Processes a contiguous slice of frames using real-input radix-4 `f32` FFT-512,
    /// sparse mel filterbank accumulation, and vectorized `ln_ps`.
    fn process_frame_chunk_with_backend(
        &self,
        pcm: &[f32],
        gain: f32,
        start_frame: usize,
        mel_chunk: &mut [f32],
        db_chunk: &mut [f32],
        backend: AudioSimdBackend,
    ) {
        let chunk_frames = db_chunk.len();
        debug_assert_eq!(mel_chunk.len(), chunk_frames * MEL_BINS);

        let mut frame_buf = [0.0f32; N_FFT];
        let mut fft_re = [0.0f32; RFFT_HALF];
        let mut fft_im = [0.0f32; RFFT_HALF];
        let mut pow = [0.0f32; N_BINS];

        for local_t in 0..chunk_frames {
            self.fill_windowed_frame(pcm, gain, start_frame + local_t, &mut frame_buf);
            self.rfft_512_power(&frame_buf, &mut fft_re, &mut fft_im, &mut pow, backend);
            db_chunk[local_t] = self.mel_from_power_with_backend(
                &pow,
                &mut mel_chunk[local_t * MEL_BINS..(local_t + 1) * MEL_BINS],
                backend,
            );
        }
    }

    #[inline]
    fn fill_windowed_frame(
        &self,
        pcm: &[f32],
        gain: f32,
        frame_idx: usize,
        dst: &mut [f32; N_FFT],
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
                *out = gain * sample * w;
            }
        }
        dst[i_end..WINDOW_SAMPLES].fill(0.0);
    }

    #[inline]
    fn mel_from_power_with_backend(
        &self,
        pow: &[f32; N_BINS],
        mel_row: &mut [f32],
        backend: AudioSimdBackend,
    ) -> f32 {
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

        ln_add_floor_80(&e, MEL_LOG_FLOOR, mel_row, backend);
        db
    }

    /// Computes the 257-bin real-FFT power spectrum `|X[k]|^2` (`k = 0..=256`) of a 512-sample
    /// real `f32` frame via a 256-point radix-4 complex FFT and real-to-complex unpack.
    #[inline]
    fn rfft_512_power(
        &self,
        input: &[f32; N_FFT],
        re: &mut [f32; RFFT_HALF],
        im: &mut [f32; RFFT_HALF],
        pow: &mut [f32; N_BINS],
        backend: AudioSimdBackend,
    ) {
        // Stage 0: fused base-4 digit-reversal load + 64 radix-4 butterflies (no twiddles).
        self.rfft_stage0_radix4(input, re, im);

        match backend {
            #[cfg(target_arch = "x86_64")]
            AudioSimdBackend::Avx2Fma => {
                #[allow(unsafe_code)]
                // SAFETY: AVX2+FMA verified via runtime feature detection.
                unsafe {
                    rfft_stages_and_unpack_avx2(
                        re,
                        im,
                        &self.tw_stage1,
                        &self.tw_stage2,
                        &self.tw_stage3,
                        &self.rfft_tw_re,
                        &self.rfft_tw_im,
                        pow,
                    );
                }
            }
            #[cfg(target_arch = "x86_64")]
            AudioSimdBackend::Sse41 => {
                #[allow(unsafe_code)]
                // SAFETY: SSE4.1 verified via runtime feature detection.
                unsafe {
                    rfft_stages_and_unpack_sse41(
                        re,
                        im,
                        &self.tw_stage1,
                        &self.tw_stage2,
                        &self.tw_stage3,
                        &self.rfft_tw_re,
                        &self.rfft_tw_im,
                        pow,
                    );
                }
            }
            #[cfg(target_arch = "aarch64")]
            AudioSimdBackend::Neon => {
                #[allow(unsafe_code)]
                // SAFETY: NEON verified via runtime feature detection.
                unsafe {
                    rfft_stages_and_unpack_neon(
                        re,
                        im,
                        &self.tw_stage1,
                        &self.tw_stage2,
                        &self.tw_stage3,
                        &self.rfft_tw_re,
                        &self.rfft_tw_im,
                        pow,
                    );
                }
            }
            AudioSimdBackend::Scalar => {
                radix4_stage_scalar(re, im, &self.tw_stage1);
                radix4_stage_scalar(re, im, &self.tw_stage2);
                radix4_stage_scalar(re, im, &self.tw_stage3);
                rfft_unpack_power_scalar(re, im, &self.rfft_tw_re, &self.rfft_tw_im, pow);
            }
        }
    }

    /// Stage 0 of the 256-point radix-4 DIT FFT: packs even/odd real samples `z[n] = x[2n] + i*x[2n+1]`
    /// in base-4 digit-reversed order and executes all 64 4-point butterflies with zero twiddles.
    #[inline]
    fn rfft_stage0_radix4(
        &self,
        input: &[f32; N_FFT],
        re: &mut [f32; RFFT_HALF],
        im: &mut [f32; RFFT_HALF],
    ) {
        for (g, &rev) in self.rev4_64.iter().enumerate() {
            let idx0 = usize::from(rev) * 2;
            let idx1 = idx0 + 128;
            let idx2 = idx0 + 256;
            let idx3 = idx0 + 384;

            let a_r = input[idx0];
            let a_i = input[idx0 + 1];
            let b_r = input[idx1];
            let b_i = input[idx1 + 1];
            let c_r = input[idx2];
            let c_i = input[idx2 + 1];
            let d_r = input[idx3];
            let d_i = input[idx3 + 1];

            let t0_r = a_r + c_r;
            let t0_i = a_i + c_i;
            let t1_r = a_r - c_r;
            let t1_i = a_i - c_i;
            let t2_r = b_r + d_r;
            let t2_i = b_i + d_i;
            let t3_r = b_r - d_r;
            let t3_i = b_i - d_i;

            let out = g * 4;
            re[out] = t0_r + t2_r;
            im[out] = t0_i + t2_i;
            re[out + 1] = t1_r + t3_i;
            im[out + 1] = t1_i - t3_r;
            re[out + 2] = t0_r - t2_r;
            im[out + 2] = t0_i - t2_i;
            re[out + 3] = t1_r - t3_i;
            im[out + 3] = t1_i + t3_r;
        }
    }
}

/// Scalar radix-4 DIT butterfly stage for quarter-span `Q` (`len = 4 * Q`).
#[inline]
fn radix4_stage_scalar<const Q: usize>(
    re: &mut [f32; RFFT_HALF],
    im: &mut [f32; RFFT_HALF],
    tw: &Radix4StageTwiddles<Q>,
) {
    let len = 4 * Q;
    let mut base = 0usize;
    while base < RFFT_HALF {
        for k in 0..Q {
            let i0 = base + k;
            let i1 = i0 + Q;
            let i2 = i1 + Q;
            let i3 = i2 + Q;

            let a_r = re[i0];
            let a_i = im[i0];

            let r1 = re[i1];
            let m1 = im[i1];
            let b_r = r1 * tw.w1_re[k] - m1 * tw.w1_im[k];
            let b_i = r1 * tw.w1_im[k] + m1 * tw.w1_re[k];

            let r2 = re[i2];
            let m2 = im[i2];
            let c_r = r2 * tw.w2_re[k] - m2 * tw.w2_im[k];
            let c_i = r2 * tw.w2_im[k] + m2 * tw.w2_re[k];

            let r3 = re[i3];
            let m3 = im[i3];
            let d_r = r3 * tw.w3_re[k] - m3 * tw.w3_im[k];
            let d_i = r3 * tw.w3_im[k] + m3 * tw.w3_re[k];

            let t0_r = a_r + c_r;
            let t0_i = a_i + c_i;
            let t1_r = a_r - c_r;
            let t1_i = a_i - c_i;
            let t2_r = b_r + d_r;
            let t2_i = b_i + d_i;
            let t3_r = b_r - d_r;
            let t3_i = b_i - d_i;

            re[i0] = t0_r + t2_r;
            im[i0] = t0_i + t2_i;
            re[i1] = t1_r + t3_i;
            im[i1] = t1_i - t3_r;
            re[i2] = t0_r - t2_r;
            im[i2] = t0_i - t2_i;
            re[i3] = t1_r - t3_i;
            im[i3] = t1_i + t3_r;
        }
        base += len;
    }
}

/// Scalar real-FFT 512-point power spectrum unpack from the 256-point complex FFT output.
#[inline]
fn rfft_unpack_power_scalar(
    re: &[f32; RFFT_HALF],
    im: &[f32; RFFT_HALF],
    tw_re: &[f32; RFFT_QUARTER],
    tw_im: &[f32; RFFT_QUARTER],
    pow: &mut [f32; N_BINS],
) {
    let x0 = re[0] + im[0];
    let x256 = re[0] - im[0];
    pow[0] = x0 * x0;
    pow[RFFT_HALF] = x256 * x256;
    pow[RFFT_QUARTER] = re[RFFT_QUARTER] * re[RFFT_QUARTER] + im[RFFT_QUARTER] * im[RFFT_QUARTER];

    for k in 1..RFFT_QUARTER {
        let j = RFFT_HALF - k;
        let a_r = re[k];
        let a_i = im[k];
        let b_r = re[j];
        let b_i = im[j];

        let er2 = a_r + b_r;
        let ei2 = a_i - b_i;
        let or2 = a_i + b_i;
        let oi2 = b_r - a_r;

        let wr = tw_re[k];
        let wi = tw_im[k];
        let tr2 = wr * or2 - wi * oi2;
        let ti2 = wr * oi2 + wi * or2;

        let lo_re = er2 + tr2;
        let lo_im = ei2 + ti2;
        let hi_re = er2 - tr2;
        let hi_im = ti2 - ei2;

        pow[k] = 0.25 * (lo_re * lo_re + lo_im * lo_im);
        pow[j] = 0.25 * (hi_re * hi_re + hi_im * hi_im);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(unsafe_code, clippy::too_many_arguments, clippy::too_many_lines)]
unsafe fn rfft_stages_and_unpack_avx2(
    re: &mut [f32; RFFT_HALF],
    im: &mut [f32; RFFT_HALF],
    tw1: &Radix4StageTwiddles<4>,
    tw2: &Radix4StageTwiddles<16>,
    tw3: &Radix4StageTwiddles<64>,
    rfft_tw_re: &[f32; RFFT_QUARTER],
    rfft_tw_im: &[f32; RFFT_QUARTER],
    pow: &mut [f32; N_BINS],
) {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_fmadd_ps, _mm_fmsub_ps, _mm_loadu_ps, _mm_mul_ps, _mm_storeu_ps,
        _mm_sub_ps, _mm256_add_ps, _mm256_fmadd_ps, _mm256_fmsub_ps, _mm256_loadu_ps,
        _mm256_mul_ps, _mm256_permutevar8x32_ps, _mm256_set1_ps, _mm256_setr_epi32,
        _mm256_storeu_ps, _mm256_sub_ps,
    };

    let re_ptr = re.as_mut_ptr();
    let im_ptr = im.as_mut_ptr();

    // Stage 1: quarter = 4, 16 groups (128-bit FMA; twiddles live in registers across all 16 groups).
    // SAFETY: All pointer offsets stay within `[0..256)` and `[0..4)`.
    unsafe {
        let w1r = _mm_loadu_ps(tw1.w1_re.as_ptr());
        let w1i = _mm_loadu_ps(tw1.w1_im.as_ptr());
        let w2r = _mm_loadu_ps(tw1.w2_re.as_ptr());
        let w2i = _mm_loadu_ps(tw1.w2_im.as_ptr());
        let w3r = _mm_loadu_ps(tw1.w3_re.as_ptr());
        let w3i = _mm_loadu_ps(tw1.w3_im.as_ptr());

        let mut base = 0usize;
        while base < RFFT_HALF {
            let ar = _mm_loadu_ps(re_ptr.add(base));
            let ai = _mm_loadu_ps(im_ptr.add(base));
            let r1 = _mm_loadu_ps(re_ptr.add(base + 4));
            let m1 = _mm_loadu_ps(im_ptr.add(base + 4));
            let r2 = _mm_loadu_ps(re_ptr.add(base + 8));
            let m2 = _mm_loadu_ps(im_ptr.add(base + 8));
            let r3 = _mm_loadu_ps(re_ptr.add(base + 12));
            let m3 = _mm_loadu_ps(im_ptr.add(base + 12));

            let br = _mm_fmsub_ps(r1, w1r, _mm_mul_ps(m1, w1i));
            let bi = _mm_fmadd_ps(r1, w1i, _mm_mul_ps(m1, w1r));
            let cr = _mm_fmsub_ps(r2, w2r, _mm_mul_ps(m2, w2i));
            let ci = _mm_fmadd_ps(r2, w2i, _mm_mul_ps(m2, w2r));
            let dr = _mm_fmsub_ps(r3, w3r, _mm_mul_ps(m3, w3i));
            let di = _mm_fmadd_ps(r3, w3i, _mm_mul_ps(m3, w3r));

            let t0r = _mm_add_ps(ar, cr);
            let t0i = _mm_add_ps(ai, ci);
            let t1r = _mm_sub_ps(ar, cr);
            let t1i = _mm_sub_ps(ai, ci);
            let t2r = _mm_add_ps(br, dr);
            let t2i = _mm_add_ps(bi, di);
            let t3r = _mm_sub_ps(br, dr);
            let t3i = _mm_sub_ps(bi, di);

            _mm_storeu_ps(re_ptr.add(base), _mm_add_ps(t0r, t2r));
            _mm_storeu_ps(im_ptr.add(base), _mm_add_ps(t0i, t2i));
            _mm_storeu_ps(re_ptr.add(base + 4), _mm_add_ps(t1r, t3i));
            _mm_storeu_ps(im_ptr.add(base + 4), _mm_sub_ps(t1i, t3r));
            _mm_storeu_ps(re_ptr.add(base + 8), _mm_sub_ps(t0r, t2r));
            _mm_storeu_ps(im_ptr.add(base + 8), _mm_sub_ps(t0i, t2i));
            _mm_storeu_ps(re_ptr.add(base + 12), _mm_sub_ps(t1r, t3i));
            _mm_storeu_ps(im_ptr.add(base + 12), _mm_add_ps(t1i, t3r));

            base += 16;
        }
    }

    // Stages 2 (quarter = 16) and 3 (quarter = 64): 256-bit AVX2+FMA.
    macro_rules! radix4_stage_avx2 {
        ($q:expr, $tw:expr) => {{
            let len = 4 * $q;
            let mut base = 0usize;
            while base < RFFT_HALF {
                let mut k = 0usize;
                while k < $q {
                    // SAFETY: `base + 3*$q + k + 8 <= 256` and `k + 8 <= $q`.
                    unsafe {
                        let i0 = base + k;
                        let i1 = i0 + $q;
                        let i2 = i1 + $q;
                        let i3 = i2 + $q;

                        let ar = _mm256_loadu_ps(re_ptr.add(i0));
                        let ai = _mm256_loadu_ps(im_ptr.add(i0));
                        let r1 = _mm256_loadu_ps(re_ptr.add(i1));
                        let m1 = _mm256_loadu_ps(im_ptr.add(i1));
                        let r2 = _mm256_loadu_ps(re_ptr.add(i2));
                        let m2 = _mm256_loadu_ps(im_ptr.add(i2));
                        let r3 = _mm256_loadu_ps(re_ptr.add(i3));
                        let m3 = _mm256_loadu_ps(im_ptr.add(i3));

                        let w1r = _mm256_loadu_ps($tw.w1_re.as_ptr().add(k));
                        let w1i = _mm256_loadu_ps($tw.w1_im.as_ptr().add(k));
                        let w2r = _mm256_loadu_ps($tw.w2_re.as_ptr().add(k));
                        let w2i = _mm256_loadu_ps($tw.w2_im.as_ptr().add(k));
                        let w3r = _mm256_loadu_ps($tw.w3_re.as_ptr().add(k));
                        let w3i = _mm256_loadu_ps($tw.w3_im.as_ptr().add(k));

                        let br = _mm256_fmsub_ps(r1, w1r, _mm256_mul_ps(m1, w1i));
                        let bi = _mm256_fmadd_ps(r1, w1i, _mm256_mul_ps(m1, w1r));
                        let cr = _mm256_fmsub_ps(r2, w2r, _mm256_mul_ps(m2, w2i));
                        let ci = _mm256_fmadd_ps(r2, w2i, _mm256_mul_ps(m2, w2r));
                        let dr = _mm256_fmsub_ps(r3, w3r, _mm256_mul_ps(m3, w3i));
                        let di = _mm256_fmadd_ps(r3, w3i, _mm256_mul_ps(m3, w3r));

                        let t0r = _mm256_add_ps(ar, cr);
                        let t0i = _mm256_add_ps(ai, ci);
                        let t1r = _mm256_sub_ps(ar, cr);
                        let t1i = _mm256_sub_ps(ai, ci);
                        let t2r = _mm256_add_ps(br, dr);
                        let t2i = _mm256_add_ps(bi, di);
                        let t3r = _mm256_sub_ps(br, dr);
                        let t3i = _mm256_sub_ps(bi, di);

                        _mm256_storeu_ps(re_ptr.add(i0), _mm256_add_ps(t0r, t2r));
                        _mm256_storeu_ps(im_ptr.add(i0), _mm256_add_ps(t0i, t2i));
                        _mm256_storeu_ps(re_ptr.add(i1), _mm256_add_ps(t1r, t3i));
                        _mm256_storeu_ps(im_ptr.add(i1), _mm256_sub_ps(t1i, t3r));
                        _mm256_storeu_ps(re_ptr.add(i2), _mm256_sub_ps(t0r, t2r));
                        _mm256_storeu_ps(im_ptr.add(i2), _mm256_sub_ps(t0i, t2i));
                        _mm256_storeu_ps(re_ptr.add(i3), _mm256_sub_ps(t1r, t3i));
                        _mm256_storeu_ps(im_ptr.add(i3), _mm256_add_ps(t1i, t3r));
                    }
                    k += 8;
                }
                base += len;
            }
        }};
    }

    radix4_stage_avx2!(16, tw2);
    radix4_stage_avx2!(64, tw3);

    // Real-FFT 512 power spectrum unpack.
    let x0 = re[0] + im[0];
    let x256 = re[0] - im[0];
    pow[0] = x0 * x0;
    pow[RFFT_HALF] = x256 * x256;
    pow[RFFT_QUARTER] = re[RFFT_QUARTER] * re[RFFT_QUARTER] + im[RFFT_QUARTER] * im[RFFT_QUARTER];

    let rev_idx = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    let quarter = _mm256_set1_ps(0.25);
    let pow_ptr = pow.as_mut_ptr();
    let tw_re_ptr = rfft_tw_re.as_ptr();
    let tw_im_ptr = rfft_tw_im.as_ptr();

    let mut k = 1usize;
    while k + 8 <= RFFT_QUARTER {
        let j_base = RFFT_HALF - k - 7;
        // SAFETY: `k + 8 <= 128` and `j_base >= 129`, `j_base + 8 <= 256`.
        unsafe {
            let ar = _mm256_loadu_ps(re_ptr.add(k));
            let ai = _mm256_loadu_ps(im_ptr.add(k));
            let br = _mm256_permutevar8x32_ps(_mm256_loadu_ps(re_ptr.add(j_base)), rev_idx);
            let bi = _mm256_permutevar8x32_ps(_mm256_loadu_ps(im_ptr.add(j_base)), rev_idx);

            let er2 = _mm256_add_ps(ar, br);
            let ei2 = _mm256_sub_ps(ai, bi);
            let or2 = _mm256_add_ps(ai, bi);
            let oi2 = _mm256_sub_ps(br, ar);

            let wr = _mm256_loadu_ps(tw_re_ptr.add(k));
            let wi = _mm256_loadu_ps(tw_im_ptr.add(k));
            let tr2 = _mm256_fmsub_ps(wr, or2, _mm256_mul_ps(wi, oi2));
            let ti2 = _mm256_fmadd_ps(wr, oi2, _mm256_mul_ps(wi, or2));

            let lo_re = _mm256_add_ps(er2, tr2);
            let lo_im = _mm256_add_ps(ei2, ti2);
            let hi_re = _mm256_sub_ps(er2, tr2);
            let hi_im = _mm256_sub_ps(ti2, ei2);

            let p_lo = _mm256_mul_ps(
                quarter,
                _mm256_fmadd_ps(lo_re, lo_re, _mm256_mul_ps(lo_im, lo_im)),
            );
            let p_hi = _mm256_mul_ps(
                quarter,
                _mm256_fmadd_ps(hi_re, hi_re, _mm256_mul_ps(hi_im, hi_im)),
            );
            _mm256_storeu_ps(pow_ptr.add(k), p_lo);
            _mm256_storeu_ps(pow_ptr.add(j_base), _mm256_permutevar8x32_ps(p_hi, rev_idx));
        }
        k += 8;
    }

    while k < RFFT_QUARTER {
        let j = RFFT_HALF - k;
        let a_r = re[k];
        let a_i = im[k];
        let b_r = re[j];
        let b_i = im[j];
        let er2 = a_r + b_r;
        let ei2 = a_i - b_i;
        let or2 = a_i + b_i;
        let oi2 = b_r - a_r;
        let wr = rfft_tw_re[k];
        let wi = rfft_tw_im[k];
        let tr2 = wr * or2 - wi * oi2;
        let ti2 = wr * oi2 + wi * or2;
        let lo_re = er2 + tr2;
        let lo_im = ei2 + ti2;
        let hi_re = er2 - tr2;
        let hi_im = ti2 - ei2;
        pow[k] = 0.25 * (lo_re * lo_re + lo_im * lo_im);
        pow[j] = 0.25 * (hi_re * hi_re + hi_im * hi_im);
        k += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
#[allow(unsafe_code, clippy::too_many_arguments, clippy::too_many_lines)]
unsafe fn rfft_stages_and_unpack_sse41(
    re: &mut [f32; RFFT_HALF],
    im: &mut [f32; RFFT_HALF],
    tw1: &Radix4StageTwiddles<4>,
    tw2: &Radix4StageTwiddles<16>,
    tw3: &Radix4StageTwiddles<64>,
    rfft_tw_re: &[f32; RFFT_QUARTER],
    rfft_tw_im: &[f32; RFFT_QUARTER],
    pow: &mut [f32; N_BINS],
) {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_loadu_ps, _mm_mul_ps, _mm_set1_ps, _mm_shuffle_ps, _mm_storeu_ps,
        _mm_sub_ps,
    };

    let re_ptr = re.as_mut_ptr();
    let im_ptr = im.as_mut_ptr();

    macro_rules! radix4_stage_sse {
        ($q:expr, $tw:expr) => {{
            let len = 4 * $q;
            let mut base = 0usize;
            while base < RFFT_HALF {
                let mut k = 0usize;
                while k < $q {
                    // SAFETY: `base + 3*$q + k + 4 <= 256` and `k + 4 <= $q`.
                    unsafe {
                        let i0 = base + k;
                        let i1 = i0 + $q;
                        let i2 = i1 + $q;
                        let i3 = i2 + $q;

                        let ar = _mm_loadu_ps(re_ptr.add(i0));
                        let ai = _mm_loadu_ps(im_ptr.add(i0));
                        let r1 = _mm_loadu_ps(re_ptr.add(i1));
                        let m1 = _mm_loadu_ps(im_ptr.add(i1));
                        let r2 = _mm_loadu_ps(re_ptr.add(i2));
                        let m2 = _mm_loadu_ps(im_ptr.add(i2));
                        let r3 = _mm_loadu_ps(re_ptr.add(i3));
                        let m3 = _mm_loadu_ps(im_ptr.add(i3));

                        let w1r = _mm_loadu_ps($tw.w1_re.as_ptr().add(k));
                        let w1i = _mm_loadu_ps($tw.w1_im.as_ptr().add(k));
                        let w2r = _mm_loadu_ps($tw.w2_re.as_ptr().add(k));
                        let w2i = _mm_loadu_ps($tw.w2_im.as_ptr().add(k));
                        let w3r = _mm_loadu_ps($tw.w3_re.as_ptr().add(k));
                        let w3i = _mm_loadu_ps($tw.w3_im.as_ptr().add(k));

                        let br = _mm_sub_ps(_mm_mul_ps(r1, w1r), _mm_mul_ps(m1, w1i));
                        let bi = _mm_add_ps(_mm_mul_ps(r1, w1i), _mm_mul_ps(m1, w1r));
                        let cr = _mm_sub_ps(_mm_mul_ps(r2, w2r), _mm_mul_ps(m2, w2i));
                        let ci = _mm_add_ps(_mm_mul_ps(r2, w2i), _mm_mul_ps(m2, w2r));
                        let dr = _mm_sub_ps(_mm_mul_ps(r3, w3r), _mm_mul_ps(m3, w3i));
                        let di = _mm_add_ps(_mm_mul_ps(r3, w3i), _mm_mul_ps(m3, w3r));

                        let t0r = _mm_add_ps(ar, cr);
                        let t0i = _mm_add_ps(ai, ci);
                        let t1r = _mm_sub_ps(ar, cr);
                        let t1i = _mm_sub_ps(ai, ci);
                        let t2r = _mm_add_ps(br, dr);
                        let t2i = _mm_add_ps(bi, di);
                        let t3r = _mm_sub_ps(br, dr);
                        let t3i = _mm_sub_ps(bi, di);

                        _mm_storeu_ps(re_ptr.add(i0), _mm_add_ps(t0r, t2r));
                        _mm_storeu_ps(im_ptr.add(i0), _mm_add_ps(t0i, t2i));
                        _mm_storeu_ps(re_ptr.add(i1), _mm_add_ps(t1r, t3i));
                        _mm_storeu_ps(im_ptr.add(i1), _mm_sub_ps(t1i, t3r));
                        _mm_storeu_ps(re_ptr.add(i2), _mm_sub_ps(t0r, t2r));
                        _mm_storeu_ps(im_ptr.add(i2), _mm_sub_ps(t0i, t2i));
                        _mm_storeu_ps(re_ptr.add(i3), _mm_sub_ps(t1r, t3i));
                        _mm_storeu_ps(im_ptr.add(i3), _mm_add_ps(t1i, t3r));
                    }
                    k += 4;
                }
                base += len;
            }
        }};
    }

    radix4_stage_sse!(4, tw1);
    radix4_stage_sse!(16, tw2);
    radix4_stage_sse!(64, tw3);

    // Real-FFT 512 power spectrum unpack.
    let x0 = re[0] + im[0];
    let x256 = re[0] - im[0];
    pow[0] = x0 * x0;
    pow[RFFT_HALF] = x256 * x256;
    pow[RFFT_QUARTER] = re[RFFT_QUARTER] * re[RFFT_QUARTER] + im[RFFT_QUARTER] * im[RFFT_QUARTER];

    let quarter = _mm_set1_ps(0.25);
    let pow_ptr = pow.as_mut_ptr();
    let tw_re_ptr = rfft_tw_re.as_ptr();
    let tw_im_ptr = rfft_tw_im.as_ptr();

    let mut k = 1usize;
    while k + 4 <= RFFT_QUARTER {
        let j_base = RFFT_HALF - k - 3;
        // SAFETY: `k + 4 <= 128` and `j_base >= 129`, `j_base + 4 <= 256`.
        unsafe {
            let ar = _mm_loadu_ps(re_ptr.add(k));
            let ai = _mm_loadu_ps(im_ptr.add(k));
            let conj_re_raw = _mm_loadu_ps(re_ptr.add(j_base));
            let conj_im_raw = _mm_loadu_ps(im_ptr.add(j_base));
            let br = _mm_shuffle_ps::<0x1B>(conj_re_raw, conj_re_raw);
            let bi = _mm_shuffle_ps::<0x1B>(conj_im_raw, conj_im_raw);

            let er2 = _mm_add_ps(ar, br);
            let ei2 = _mm_sub_ps(ai, bi);
            let or2 = _mm_add_ps(ai, bi);
            let oi2 = _mm_sub_ps(br, ar);

            let wr = _mm_loadu_ps(tw_re_ptr.add(k));
            let wi = _mm_loadu_ps(tw_im_ptr.add(k));
            let tr2 = _mm_sub_ps(_mm_mul_ps(wr, or2), _mm_mul_ps(wi, oi2));
            let ti2 = _mm_add_ps(_mm_mul_ps(wr, oi2), _mm_mul_ps(wi, or2));

            let lo_re = _mm_add_ps(er2, tr2);
            let lo_im = _mm_add_ps(ei2, ti2);
            let hi_re = _mm_sub_ps(er2, tr2);
            let hi_im = _mm_sub_ps(ti2, ei2);

            let p_lo = _mm_mul_ps(
                quarter,
                _mm_add_ps(_mm_mul_ps(lo_re, lo_re), _mm_mul_ps(lo_im, lo_im)),
            );
            let p_hi = _mm_mul_ps(
                quarter,
                _mm_add_ps(_mm_mul_ps(hi_re, hi_re), _mm_mul_ps(hi_im, hi_im)),
            );
            _mm_storeu_ps(pow_ptr.add(k), p_lo);
            _mm_storeu_ps(pow_ptr.add(j_base), _mm_shuffle_ps::<0x1B>(p_hi, p_hi));
        }
        k += 4;
    }

    while k < RFFT_QUARTER {
        let j = RFFT_HALF - k;
        let a_r = re[k];
        let a_i = im[k];
        let b_r = re[j];
        let b_i = im[j];
        let er2 = a_r + b_r;
        let ei2 = a_i - b_i;
        let or2 = a_i + b_i;
        let oi2 = b_r - a_r;
        let wr = rfft_tw_re[k];
        let wi = rfft_tw_im[k];
        let tr2 = wr * or2 - wi * oi2;
        let ti2 = wr * oi2 + wi * or2;
        let lo_re = er2 + tr2;
        let lo_im = ei2 + ti2;
        let hi_re = er2 - tr2;
        let hi_im = ti2 - ei2;
        pow[k] = 0.25 * (lo_re * lo_re + lo_im * lo_im);
        pow[j] = 0.25 * (hi_re * hi_re + hi_im * hi_im);
        k += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(unsafe_code, clippy::too_many_arguments, clippy::too_many_lines)]
unsafe fn rfft_stages_and_unpack_neon(
    re: &mut [f32; RFFT_HALF],
    im: &mut [f32; RFFT_HALF],
    tw1: &Radix4StageTwiddles<4>,
    tw2: &Radix4StageTwiddles<16>,
    tw3: &Radix4StageTwiddles<64>,
    rfft_tw_re: &[f32; RFFT_QUARTER],
    rfft_tw_im: &[f32; RFFT_QUARTER],
    pow: &mut [f32; N_BINS],
) {
    use std::arch::aarch64::{
        vaddq_f32, vcombine_f32, vdupq_n_f32, vfmaq_f32, vfmsq_f32, vget_high_f32, vget_low_f32,
        vld1q_f32, vmulq_f32, vrev64q_f32, vst1q_f32, vsubq_f32,
    };

    let re_ptr = re.as_mut_ptr();
    let im_ptr = im.as_mut_ptr();

    macro_rules! radix4_stage_neon {
        ($q:expr, $tw:expr) => {{
            let len = 4 * $q;
            let mut base = 0usize;
            while base < RFFT_HALF {
                let mut k = 0usize;
                while k < $q {
                    // SAFETY: `base + 3*$q + k + 4 <= 256` and `k + 4 <= $q`.
                    unsafe {
                        let i0 = base + k;
                        let i1 = i0 + $q;
                        let i2 = i1 + $q;
                        let i3 = i2 + $q;

                        let ar = vld1q_f32(re_ptr.add(i0));
                        let ai = vld1q_f32(im_ptr.add(i0));
                        let r1 = vld1q_f32(re_ptr.add(i1));
                        let m1 = vld1q_f32(im_ptr.add(i1));
                        let r2 = vld1q_f32(re_ptr.add(i2));
                        let m2 = vld1q_f32(im_ptr.add(i2));
                        let r3 = vld1q_f32(re_ptr.add(i3));
                        let m3 = vld1q_f32(im_ptr.add(i3));

                        let w1r = vld1q_f32($tw.w1_re.as_ptr().add(k));
                        let w1i = vld1q_f32($tw.w1_im.as_ptr().add(k));
                        let w2r = vld1q_f32($tw.w2_re.as_ptr().add(k));
                        let w2i = vld1q_f32($tw.w2_im.as_ptr().add(k));
                        let w3r = vld1q_f32($tw.w3_re.as_ptr().add(k));
                        let w3i = vld1q_f32($tw.w3_im.as_ptr().add(k));

                        let br = vfmsq_f32(vmulq_f32(r1, w1r), m1, w1i);
                        let bi = vfmaq_f32(vmulq_f32(m1, w1r), r1, w1i);
                        let cr = vfmsq_f32(vmulq_f32(r2, w2r), m2, w2i);
                        let ci = vfmaq_f32(vmulq_f32(m2, w2r), r2, w2i);
                        let dr = vfmsq_f32(vmulq_f32(r3, w3r), m3, w3i);
                        let di = vfmaq_f32(vmulq_f32(m3, w3r), r3, w3i);

                        let t0r = vaddq_f32(ar, cr);
                        let t0i = vaddq_f32(ai, ci);
                        let t1r = vsubq_f32(ar, cr);
                        let t1i = vsubq_f32(ai, ci);
                        let t2r = vaddq_f32(br, dr);
                        let t2i = vaddq_f32(bi, di);
                        let t3r = vsubq_f32(br, dr);
                        let t3i = vsubq_f32(bi, di);

                        vst1q_f32(re_ptr.add(i0), vaddq_f32(t0r, t2r));
                        vst1q_f32(im_ptr.add(i0), vaddq_f32(t0i, t2i));
                        vst1q_f32(re_ptr.add(i1), vaddq_f32(t1r, t3i));
                        vst1q_f32(im_ptr.add(i1), vsubq_f32(t1i, t3r));
                        vst1q_f32(re_ptr.add(i2), vsubq_f32(t0r, t2r));
                        vst1q_f32(im_ptr.add(i2), vsubq_f32(t0i, t2i));
                        vst1q_f32(re_ptr.add(i3), vsubq_f32(t1r, t3i));
                        vst1q_f32(im_ptr.add(i3), vaddq_f32(t1i, t3r));
                    }
                    k += 4;
                }
                base += len;
            }
        }};
    }

    radix4_stage_neon!(4, tw1);
    radix4_stage_neon!(16, tw2);
    radix4_stage_neon!(64, tw3);

    // Real-FFT 512 power spectrum unpack.
    let x0 = re[0] + im[0];
    let x256 = re[0] - im[0];
    pow[0] = x0 * x0;
    pow[RFFT_HALF] = x256 * x256;
    pow[RFFT_QUARTER] = re[RFFT_QUARTER] * re[RFFT_QUARTER] + im[RFFT_QUARTER] * im[RFFT_QUARTER];

    let quarter = vdupq_n_f32(0.25);
    let pow_ptr = pow.as_mut_ptr();
    let tw_re_ptr = rfft_tw_re.as_ptr();
    let tw_im_ptr = rfft_tw_im.as_ptr();

    let mut k = 1usize;
    while k + 4 <= RFFT_QUARTER {
        let j_base = RFFT_HALF - k - 3;
        // SAFETY: `k + 4 <= 128` and `j_base >= 129`, `j_base + 4 <= 256`.
        unsafe {
            let ar = vld1q_f32(re_ptr.add(k));
            let ai = vld1q_f32(im_ptr.add(k));
            let conj_re_rev = vrev64q_f32(vld1q_f32(re_ptr.add(j_base)));
            let conj_im_rev = vrev64q_f32(vld1q_f32(im_ptr.add(j_base)));
            let br = vcombine_f32(vget_high_f32(conj_re_rev), vget_low_f32(conj_re_rev));
            let bi = vcombine_f32(vget_high_f32(conj_im_rev), vget_low_f32(conj_im_rev));

            let er2 = vaddq_f32(ar, br);
            let ei2 = vsubq_f32(ai, bi);
            let or2 = vaddq_f32(ai, bi);
            let oi2 = vsubq_f32(br, ar);

            let wr = vld1q_f32(tw_re_ptr.add(k));
            let wi = vld1q_f32(tw_im_ptr.add(k));
            let tr2 = vfmsq_f32(vmulq_f32(wr, or2), wi, oi2);
            let ti2 = vfmaq_f32(vmulq_f32(wi, or2), wr, oi2);

            let lo_re = vaddq_f32(er2, tr2);
            let lo_im = vaddq_f32(ei2, ti2);
            let hi_re = vsubq_f32(er2, tr2);
            let hi_im = vsubq_f32(ti2, ei2);

            let p_lo = vmulq_f32(quarter, vfmaq_f32(vmulq_f32(lo_im, lo_im), lo_re, lo_re));
            let p_hi = vmulq_f32(quarter, vfmaq_f32(vmulq_f32(hi_im, hi_im), hi_re, hi_re));
            let p_hi_rev = vrev64q_f32(p_hi);
            let p_hi_out = vcombine_f32(vget_high_f32(p_hi_rev), vget_low_f32(p_hi_rev));
            vst1q_f32(pow_ptr.add(k), p_lo);
            vst1q_f32(pow_ptr.add(j_base), p_hi_out);
        }
        k += 4;
    }

    while k < RFFT_QUARTER {
        let j = RFFT_HALF - k;
        let a_r = re[k];
        let a_i = im[k];
        let b_r = re[j];
        let b_i = im[j];
        let er2 = a_r + b_r;
        let ei2 = a_i - b_i;
        let or2 = a_i + b_i;
        let oi2 = b_r - a_r;
        let wr = rfft_tw_re[k];
        let wi = rfft_tw_im[k];
        let tr2 = wr * or2 - wi * oi2;
        let ti2 = wr * oi2 + wi * or2;
        let lo_re = er2 + tr2;
        let lo_im = ei2 + ti2;
        let hi_re = er2 - tr2;
        let hi_im = ti2 - ei2;
        pow[k] = 0.25 * (lo_re * lo_re + lo_im * lo_im);
        pow[j] = 0.25 * (hi_re * hi_re + hi_im * hi_im);
        k += 1;
    }
}

/// Computes `dst[i] = ln(src[i] + floor)` for all `MEL_BINS` (80) mel channels using
/// runtime-dispatched vectorized `ln_ps` (`AVX2+FMA`, `SSE4.1`, `NEON`) or scalar fallback.
#[inline]
fn ln_add_floor_80(src: &[f32; MEL_BINS], floor: f32, dst: &mut [f32], backend: AudioSimdBackend) {
    debug_assert_eq!(dst.len(), MEL_BINS);
    match backend {
        #[cfg(target_arch = "x86_64")]
        AudioSimdBackend::Avx2Fma => {
            #[allow(unsafe_code)]
            // SAFETY: AVX2+FMA verified via runtime feature detection.
            unsafe {
                ln_add_floor_80_avx2(src, floor, dst);
            }
        }
        #[cfg(target_arch = "x86_64")]
        AudioSimdBackend::Sse41 => {
            #[allow(unsafe_code)]
            // SAFETY: SSE4.1 verified via runtime feature detection.
            unsafe {
                ln_add_floor_80_sse41(src, floor, dst);
            }
        }
        #[cfg(target_arch = "aarch64")]
        AudioSimdBackend::Neon => {
            #[allow(unsafe_code)]
            // SAFETY: NEON verified via runtime feature detection.
            unsafe {
                ln_add_floor_80_neon(src, floor, dst);
            }
        }
        AudioSimdBackend::Scalar => ln_add_floor_80_scalar(src, floor, dst),
    }
}

#[inline]
fn ln_add_floor_80_scalar(src: &[f32; MEL_BINS], floor: f32, dst: &mut [f32]) {
    for (d, &ec) in dst.iter_mut().zip(src.iter()) {
        *d = (ec + floor).ln();
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(unsafe_code)]
unsafe fn ln_add_floor_80_avx2(src: &[f32; MEL_BINS], floor: f32, dst: &mut [f32]) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_castps_si256, _mm256_castsi256_ps, _mm256_cvtepi32_ps,
        _mm256_fmadd_ps, _mm256_fnmadd_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_epi32,
        _mm256_set1_ps, _mm256_slli_epi32, _mm256_srai_epi32, _mm256_storeu_ps, _mm256_sub_epi32,
        _mm256_sub_ps,
    };

    let vfloor = _mm256_set1_ps(floor);
    let magic_min = _mm256_set1_epi32(LN_MAGIC_MIN);
    let one = _mm256_set1_ps(1.0);
    let half = _mm256_set1_ps(0.5);
    let ln2_hi = _mm256_set1_ps(LN2_HI);
    let ln2_lo = _mm256_set1_ps(LN2_LO);
    let c9 = _mm256_set1_ps(LN_C9);
    let c8 = _mm256_set1_ps(LN_C8);
    let c7 = _mm256_set1_ps(LN_C7);
    let c6 = _mm256_set1_ps(LN_C6);
    let c5 = _mm256_set1_ps(LN_C5);
    let c4 = _mm256_set1_ps(LN_C4);
    let c3 = _mm256_set1_ps(LN_C3);
    let c2 = _mm256_set1_ps(LN_C2);
    let c1 = _mm256_set1_ps(LN_C1);

    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut idx = 0usize;
    while idx < MEL_BINS {
        // SAFETY: `MEL_BINS = 80` is a multiple of 8; `dst.len() == MEL_BINS`.
        unsafe {
            let val = _mm256_add_ps(_mm256_loadu_ps(src_ptr.add(idx)), vfloor);
            let val_bits = _mm256_castps_si256(val);
            let exp_i = _mm256_srai_epi32::<23>(_mm256_sub_epi32(val_bits, magic_min));
            let mant_bits = _mm256_sub_epi32(val_bits, _mm256_slli_epi32::<23>(exp_i));
            let mant = _mm256_castsi256_ps(mant_bits);
            let exp_f = _mm256_cvtepi32_ps(exp_i);

            let frac = _mm256_sub_ps(mant, one);
            let frac2 = _mm256_mul_ps(frac, frac);

            let mut poly = _mm256_fmadd_ps(c9, frac, c8);
            poly = _mm256_fmadd_ps(poly, frac, c7);
            poly = _mm256_fmadd_ps(poly, frac, c6);
            poly = _mm256_fmadd_ps(poly, frac, c5);
            poly = _mm256_fmadd_ps(poly, frac, c4);
            poly = _mm256_fmadd_ps(poly, frac, c3);
            poly = _mm256_fmadd_ps(poly, frac, c2);
            poly = _mm256_fmadd_ps(poly, frac, c1);

            let mut res = _mm256_mul_ps(_mm256_mul_ps(poly, frac2), frac);
            res = _mm256_fmadd_ps(exp_f, ln2_lo, res);
            res = _mm256_fnmadd_ps(half, frac2, res);
            res = _mm256_add_ps(res, frac);
            res = _mm256_fmadd_ps(exp_f, ln2_hi, res);

            _mm256_storeu_ps(dst_ptr.add(idx), res);
        }
        idx += 8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
#[allow(unsafe_code)]
unsafe fn ln_add_floor_80_sse41(src: &[f32; MEL_BINS], floor: f32, dst: &mut [f32]) {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_castps_si128, _mm_castsi128_ps, _mm_cvtepi32_ps, _mm_loadu_ps, _mm_mul_ps,
        _mm_set1_epi32, _mm_set1_ps, _mm_slli_epi32, _mm_srai_epi32, _mm_storeu_ps, _mm_sub_epi32,
        _mm_sub_ps,
    };

    let vfloor = _mm_set1_ps(floor);
    let magic_min = _mm_set1_epi32(LN_MAGIC_MIN);
    let one = _mm_set1_ps(1.0);
    let half = _mm_set1_ps(0.5);
    let ln2_hi = _mm_set1_ps(LN2_HI);
    let ln2_lo = _mm_set1_ps(LN2_LO);
    let c9 = _mm_set1_ps(LN_C9);
    let c8 = _mm_set1_ps(LN_C8);
    let c7 = _mm_set1_ps(LN_C7);
    let c6 = _mm_set1_ps(LN_C6);
    let c5 = _mm_set1_ps(LN_C5);
    let c4 = _mm_set1_ps(LN_C4);
    let c3 = _mm_set1_ps(LN_C3);
    let c2 = _mm_set1_ps(LN_C2);
    let c1 = _mm_set1_ps(LN_C1);

    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut idx = 0usize;
    while idx < MEL_BINS {
        // SAFETY: `MEL_BINS = 80` is a multiple of 4; `dst.len() == MEL_BINS`.
        unsafe {
            let val = _mm_add_ps(_mm_loadu_ps(src_ptr.add(idx)), vfloor);
            let val_bits = _mm_castps_si128(val);
            let exp_i = _mm_srai_epi32::<23>(_mm_sub_epi32(val_bits, magic_min));
            let mant_bits = _mm_sub_epi32(val_bits, _mm_slli_epi32::<23>(exp_i));
            let mant = _mm_castsi128_ps(mant_bits);
            let exp_f = _mm_cvtepi32_ps(exp_i);

            let frac = _mm_sub_ps(mant, one);
            let frac2 = _mm_mul_ps(frac, frac);

            let mut poly = _mm_add_ps(_mm_mul_ps(c9, frac), c8);
            poly = _mm_add_ps(_mm_mul_ps(poly, frac), c7);
            poly = _mm_add_ps(_mm_mul_ps(poly, frac), c6);
            poly = _mm_add_ps(_mm_mul_ps(poly, frac), c5);
            poly = _mm_add_ps(_mm_mul_ps(poly, frac), c4);
            poly = _mm_add_ps(_mm_mul_ps(poly, frac), c3);
            poly = _mm_add_ps(_mm_mul_ps(poly, frac), c2);
            poly = _mm_add_ps(_mm_mul_ps(poly, frac), c1);

            let mut res = _mm_mul_ps(_mm_mul_ps(poly, frac2), frac);
            res = _mm_add_ps(res, _mm_mul_ps(exp_f, ln2_lo));
            res = _mm_sub_ps(res, _mm_mul_ps(half, frac2));
            res = _mm_add_ps(res, frac);
            res = _mm_add_ps(res, _mm_mul_ps(exp_f, ln2_hi));

            _mm_storeu_ps(dst_ptr.add(idx), res);
        }
        idx += 4;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(unsafe_code)]
unsafe fn ln_add_floor_80_neon(src: &[f32; MEL_BINS], floor: f32, dst: &mut [f32]) {
    use std::arch::aarch64::{
        vaddq_f32, vcvtq_f32_s32, vdupq_n_f32, vdupq_n_s32, vfmaq_f32, vfmsq_f32, vld1q_f32,
        vmulq_f32, vreinterpretq_f32_s32, vreinterpretq_s32_f32, vshlq_n_s32, vshrq_n_s32,
        vst1q_f32, vsubq_f32, vsubq_s32,
    };

    let vfloor = vdupq_n_f32(floor);
    let magic_min = vdupq_n_s32(LN_MAGIC_MIN);
    let one = vdupq_n_f32(1.0);
    let half = vdupq_n_f32(0.5);
    let ln2_hi = vdupq_n_f32(LN2_HI);
    let ln2_lo = vdupq_n_f32(LN2_LO);
    let c9 = vdupq_n_f32(LN_C9);
    let c8 = vdupq_n_f32(LN_C8);
    let c7 = vdupq_n_f32(LN_C7);
    let c6 = vdupq_n_f32(LN_C6);
    let c5 = vdupq_n_f32(LN_C5);
    let c4 = vdupq_n_f32(LN_C4);
    let c3 = vdupq_n_f32(LN_C3);
    let c2 = vdupq_n_f32(LN_C2);
    let c1 = vdupq_n_f32(LN_C1);

    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut idx = 0usize;
    while idx < MEL_BINS {
        // SAFETY: `MEL_BINS = 80` is a multiple of 4; `dst.len() == MEL_BINS`.
        unsafe {
            let val = vaddq_f32(vld1q_f32(src_ptr.add(idx)), vfloor);
            let val_bits = vreinterpretq_s32_f32(val);
            let exp_i = vshrq_n_s32::<23>(vsubq_s32(val_bits, magic_min));
            let mant_bits = vsubq_s32(val_bits, vshlq_n_s32::<23>(exp_i));
            let mant = vreinterpretq_f32_s32(mant_bits);
            let exp_f = vcvtq_f32_s32(exp_i);

            let frac = vsubq_f32(mant, one);
            let frac2 = vmulq_f32(frac, frac);

            let mut poly = vfmaq_f32(c8, c9, frac);
            poly = vfmaq_f32(c7, poly, frac);
            poly = vfmaq_f32(c6, poly, frac);
            poly = vfmaq_f32(c5, poly, frac);
            poly = vfmaq_f32(c4, poly, frac);
            poly = vfmaq_f32(c3, poly, frac);
            poly = vfmaq_f32(c2, poly, frac);
            poly = vfmaq_f32(c1, poly, frac);

            let mut res = vmulq_f32(vmulq_f32(poly, frac2), frac);
            res = vfmaq_f32(res, exp_f, ln2_lo);
            res = vfmsq_f32(res, half, frac2);
            res = vaddq_f32(res, frac);
            res = vfmaq_f32(res, exp_f, ln2_hi);

            vst1q_f32(dst_ptr.add(idx), res);
        }
        idx += 4;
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

    /// Returns all SIMD backends supported by the current host CPU (always includes `Scalar`).
    fn available_backends() -> Vec<AudioSimdBackend> {
        let mut out = vec![AudioSimdBackend::Scalar];
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("sse4.1") {
                out.push(AudioSimdBackend::Sse41);
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                out.push(AudioSimdBackend::Avx2Fma);
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                out.push(AudioSimdBackend::Neon);
            }
        }
        out
    }

    /// Computes unsigned ULP distance between two finite `f32` values.
    fn f32_ulp_diff(a: f32, b: f32) -> u32 {
        assert!(a.is_finite() && b.is_finite());
        let to_ordered = |x: f32| -> i64 {
            let bits = x.to_bits();
            let mag = i64::from(bits & 0x7fff_ffff);
            if bits & 0x8000_0000 != 0 { -mag } else { mag }
        };
        to_ordered(a).abs_diff(to_ordered(b)) as u32
    }

    /// Reference `f64` radix-2 Cooley-Tukey 512-point FFT used only in tests.
    fn fft_512_reference_f64(re: &mut [f64; N_FFT], im: &mut [f64; N_FFT]) {
        let shift = 16 - N_FFT.trailing_zeros();
        for i in 0..N_FFT {
            let j = usize::from((i as u16).reverse_bits() >> shift);
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2usize;
        while len <= N_FFT {
            let half = len / 2;
            let step = -2.0 * PI / (len as f64);
            let mut i = 0usize;
            while i < N_FFT {
                for k in 0..half {
                    let (wi, wr) = (step * (k as f64)).sin_cos();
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
    fn pcm_i16_simd_matches_scalar_bit_exact() {
        // Cover every edge value and multiple lengths (0, 1, 7, 8, 15, 16, 17, 31, 33, 257).
        for &len in &[0usize, 1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 257] {
            let samples: Vec<i16> = (0..len)
                .map(|i| match i {
                    0 => i16::MIN,
                    1 => i16::MAX,
                    2 => 0,
                    3 => -1,
                    4 => 1,
                    5 => 16_384,
                    6 => -16_384,
                    _ => ((i32::try_from(i).unwrap_or(0) * 397 - 15_000) % 32_768) as i16,
                })
                .collect();
            let mut le_bytes = Vec::with_capacity(len * 2);
            for &s in &samples {
                le_bytes.extend_from_slice(&s.to_le_bytes());
            }

            let expected: Vec<f32> = samples.iter().map(|&s| f32::from(s) / 32_768.0).collect();

            for backend in available_backends() {
                let mut got = vec![0.0f32; len];
                pcm_i16_to_f32_with_backend(&samples, &mut got, backend);
                for (idx, (&a, &b)) in got.iter().zip(expected.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "pcm_i16_to_f32 backend={backend:?} len={len} idx={idx}: {a} vs {b}"
                    );
                }

                let mut got_bytes = vec![0.0f32; len];
                pcm_i16_le_bytes_to_f32_with_backend(&le_bytes, &mut got_bytes, backend);
                for (idx, (&a, &b)) in got_bytes.iter().zip(expected.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "pcm_i16_le_bytes_to_f32 backend={backend:?} len={len} idx={idx}: {a} vs {b}"
                    );
                }
            }

            // Verify public extend helpers (including odd trailing byte truncation).
            let mut ext_i16 = vec![42.0f32];
            extend_pcm_i16_as_f32(&samples, &mut ext_i16);
            assert_eq!(ext_i16[0].to_bits(), 42.0f32.to_bits());
            assert_eq!(&ext_i16[1..], expected.as_slice());

            let mut padded_bytes = le_bytes.clone();
            padded_bytes.push(0xAA);
            let mut ext_bytes = vec![-1.0f32];
            extend_pcm_i16_le_bytes_as_f32(&padded_bytes, &mut ext_bytes);
            assert_eq!(ext_bytes[0].to_bits(), (-1.0f32).to_bits());
            assert_eq!(&ext_bytes[1..], expected.as_slice());
        }
    }

    #[test]
    fn ln_ps_simd_within_two_ulps_across_dynamic_range() {
        // Test 80 values spanning from 0.0 (floor = 2^-24) up to 1e12, including exact powers of 2
        // and values right around sqrt(0.5) and sqrt(2.0).
        let mut inputs = [0.0f32; MEL_BINS];
        for (i, slot) in inputs.iter_mut().enumerate() {
            *slot = match i {
                0 => 0.0,
                1 => MEL_LOG_FLOOR,
                2 => 0.5_f32.sqrt() - MEL_LOG_FLOOR,
                3 => 1.0 - MEL_LOG_FLOOR,
                4 => 2.0_f32.sqrt() - MEL_LOG_FLOOR,
                5 => 2.0 - MEL_LOG_FLOOR,
                _ => {
                    // Geometric sweep from 1e-9 to 1e12
                    let exp = -9.0 + 21.0 * ((i as f64) / ((MEL_BINS - 1) as f64));
                    10.0_f64.powf(exp) as f32
                }
            };
        }

        let reference: Vec<f32> = inputs
            .iter()
            .map(|&v| f64::from(v + MEL_LOG_FLOOR).ln() as f32)
            .collect();

        for backend in available_backends() {
            let mut got = [0.0f32; MEL_BINS];
            ln_add_floor_80(&inputs, MEL_LOG_FLOOR, &mut got, backend);
            let mut max_ulp = 0u32;
            for (i, (&a, &b)) in got.iter().zip(reference.iter()).enumerate() {
                let ulp = f32_ulp_diff(a, b);
                if ulp > max_ulp {
                    max_ulp = ulp;
                }
                assert!(
                    ulp <= 2,
                    "ln_ps backend={backend:?} idx={i} x={}: got {a} vs ref {b} ({ulp} ULP)",
                    inputs[i] + MEL_LOG_FLOOR
                );
            }
            assert!(max_ulp <= 2);
        }
    }

    #[test]
    fn rfft_512_power_impulse_dc_and_multitone_all_backends() {
        let fb = vec![0.0f32; N_BINS * MEL_BINS];
        let fe = AudioFrontend::new(&fb);

        // 1. Impulse at 0 -> flat power spectrum of 1.0.
        let mut impulse = [0.0f32; N_FFT];
        impulse[0] = 1.0;

        // 2. Constant 1.0 -> DC bin = 512^2, all others 0.
        let dc = [1.0f32; N_FFT];

        // 3. Broadband multi-tone + windowed signal.
        let mut multitone = [0.0f32; N_FFT];
        for (i, slot) in multitone.iter_mut().enumerate().take(WINDOW_SAMPLES) {
            let t = i as f32 / (SAMPLE_RATE as f32);
            *slot = fe.hann[i]
                * (0.6 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                    + 0.35 * (2.0 * std::f32::consts::PI * 1760.0 * t).cos()
                    + 0.2 * (2.0 * std::f32::consts::PI * 3333.0 * t).sin());
        }

        // Compute f64 reference power spectrum for multitone.
        let mut ref_re = [0.0f64; N_FFT];
        let mut ref_im = [0.0f64; N_FFT];
        for i in 0..N_FFT {
            ref_re[i] = f64::from(multitone[i]);
        }
        fft_512_reference_f64(&mut ref_re, &mut ref_im);
        let mut ref_pow = [0.0f32; N_BINS];
        for b in 0..N_BINS {
            ref_pow[b] = (ref_re[b] * ref_re[b] + ref_im[b] * ref_im[b]) as f32;
        }
        let max_ref_pow = ref_pow.iter().copied().fold(0.0f32, f32::max);

        let mut re = [0.0f32; RFFT_HALF];
        let mut im = [0.0f32; RFFT_HALF];
        let mut pow = [0.0f32; N_BINS];

        for backend in available_backends() {
            fe.rfft_512_power(&impulse, &mut re, &mut im, &mut pow, backend);
            for (b, &p) in pow.iter().enumerate() {
                assert!(
                    (p - 1.0).abs() < 1e-5,
                    "impulse backend={backend:?} bin={b}: {p}"
                );
            }

            fe.rfft_512_power(&dc, &mut re, &mut im, &mut pow, backend);
            assert!(
                (pow[0] - (N_FFT * N_FFT) as f32).abs() < 1e-1,
                "dc backend={backend:?} bin=0: {}",
                pow[0]
            );
            for (b, &p) in pow.iter().enumerate().skip(1) {
                assert!(p < 1e-5, "dc backend={backend:?} bin={b}: {p}");
            }

            fe.rfft_512_power(&multitone, &mut re, &mut im, &mut pow, backend);
            for b in 0..N_BINS {
                let abs_err = (pow[b] - ref_pow[b]).abs();
                let tol = 2e-5 * max_ref_pow.max(1.0);
                assert!(
                    abs_err <= tol,
                    "multitone backend={backend:?} bin={b}: got {} vs ref {} (err={abs_err}, tol={tol})",
                    pow[b],
                    ref_pow[b]
                );
            }
        }
    }

    #[test]
    fn extract_cancellable_honors_cancel_flag() {
        #[cfg(not(miri))]
        let fb = vec![0.01f32; N_BINS * MEL_BINS];
        #[cfg(miri)]
        let fb = synthetic_sparse_mel_filterbank();
        let fe = AudioFrontend::new(&fb);
        // 1.5s of non-zero audio (> 64 frames); under Miri use 65 frames to still exercise
        // the >64-frame Rayon path without spending ~30 minutes interpreting dense mel bins.
        #[cfg(not(miri))]
        let sample_count = 24_000;
        #[cfg(miri)]
        let sample_count = 65 * HOP_SAMPLES;
        let pcm: Vec<f32> = (0..sample_count)
            .map(|i| ((i as f32) * 0.01).sin())
            .collect();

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

    /// Reference naive frontend: `f64` radix-2 FFT, dense 257x80 matmul, `f32::ln`,
    /// column-major CMVN, and full sort.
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

            fft_512_reference_f64(&mut fft_re, &mut fft_im);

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
                *dst = (ec + MEL_LOG_FLOOR).ln();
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
    fn rev4_table_is_bijection_and_involution() {
        let fb = vec![0.0f32; N_BINS * MEL_BINS];
        let fe = AudioFrontend::new(&fb);

        let mut seen = [false; 64];
        for (g, &rev) in fe.rev4_64.iter().enumerate() {
            let j = usize::from(rev);
            assert!(j < 64);
            assert!(!seen[j]);
            seen[j] = true;
            assert_eq!(usize::from(fe.rev4_64[j]), g);
        }
    }

    #[test]
    fn sparse_mel_and_vectorized_ln_match_dense_reference() {
        let fb = synthetic_sparse_mel_filterbank();
        let fe = AudioFrontend::new(&fb);

        let mut pow = [0.0f32; N_BINS];
        for (b, slot) in pow.iter_mut().enumerate() {
            *slot = if b % 11 == 0 {
                0.0
            } else {
                ((b as f32) * 0.17).sin().powi(2) * 12.5 + 1e-4
            };
        }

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
        let dense_mel: Vec<f32> = e_dense
            .iter()
            .map(|&ec| (ec + MEL_LOG_FLOOR).ln())
            .collect();

        for backend in available_backends() {
            let mut sparse_mel = [0.0f32; MEL_BINS];
            let sparse_db = fe.mel_from_power_with_backend(&pow, &mut sparse_mel, backend);
            assert_eq!(
                sparse_db.to_bits(),
                dense_db.to_bits(),
                "backend={backend:?} db mismatch"
            );
            for c in 0..MEL_BINS {
                let ulp = f32_ulp_diff(sparse_mel[c], dense_mel[c]);
                assert!(
                    ulp <= 2,
                    "backend={backend:?} channel {c} mismatch: {} vs {} ({ulp} ULP)",
                    sparse_mel[c],
                    dense_mel[c]
                );
            }
        }
    }

    #[test]
    fn cmvn_row_major_matches_column_major_bit_exact() {
        #[cfg(not(miri))]
        const FRAME_COUNTS: &[usize] = &[1, 2, 7, 64, 150];
        #[cfg(miri)]
        const FRAME_COUNTS: &[usize] = &[1, 2, 7, 16];
        for &frames in FRAME_COUNTS {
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
    fn full_extract_simd_backends_match_f64_reference_and_scalar() {
        let fb = synthetic_sparse_mel_filterbank();
        let fe = AudioFrontend::new(&fb);

        // Cover odd and even frame counts below, at, and above the Rayon threshold (64).
        // Under Miri, keep representative odd/even sizes so the O(N*B*M) f64 reference
        // finishes quickly while still exercising all SIMD backends and tail cases;
        // the >=64-frame Rayon path is also covered by `rayon_parallel_path_matches_sequential_bit_exact`.
        #[cfg(not(miri))]
        let frame_counts: &[usize] = &[2, 3, 15, 16, 17, 63, 64, 65, 127, 128];
        #[cfg(miri)]
        let frame_counts: &[usize] = &[2, 3, 16];
        for &target_frames in frame_counts {
            let pcm_len = target_frames * HOP_SAMPLES;
            let pcm: Vec<f32> = (0..pcm_len)
                .map(|i| {
                    let t = i as f32 / (SAMPLE_RATE as f32);
                    0.4 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                        + 0.25 * (2.0 * std::f32::consts::PI * 1320.0 * t).cos()
                        + 0.15 * (2.0 * std::f32::consts::PI * 2750.0 * t).sin()
                })
                .collect();

            let naive = naive_extract_reference(&fe, &pcm, &fb);
            let scalar = fe
                .extract_with_backend(&pcm, None, AudioSimdBackend::Scalar)
                .expect("scalar extract");

            for backend in available_backends() {
                let opt = fe
                    .extract_with_backend(&pcm, None, backend)
                    .expect("simd extract");

                assert_eq!(opt.frames, naive.frames);
                assert_eq!(opt.is_silence, naive.is_silence);
                assert!(
                    (opt.band_db_range - naive.band_db_range).abs() <= 1e-3,
                    "backend={backend:?} frames={target_frames}: band_db_range {} vs {}",
                    opt.band_db_range,
                    naive.band_db_range
                );
                assert_eq!(opt.mel.len(), naive.mel.len());

                // Compare against f64 reference (f32 FFT quantization floor).
                for (idx, (&a, &b)) in opt.mel.iter().zip(naive.mel.iter()).enumerate() {
                    assert!(
                        (a - b).abs() <= 5e-3,
                        "backend={backend:?} frames={target_frames} idx={idx}: {a} vs f64 ref {b}"
                    );
                }

                // Compare SIMD backends against scalar f32 fallback (FMA rounding amplified by
                // CMVN 1/(std + 1e-5) on near-empty synthetic bins).
                for (idx, (&a, &b)) in opt.mel.iter().zip(scalar.mel.iter()).enumerate() {
                    assert!(
                        (a - b).abs() <= 1e-3,
                        "backend={backend:?} frames={target_frames} idx={idx}: {a} vs scalar {b}"
                    );
                }
            }
        }
    }

    #[test]
    fn rayon_parallel_path_matches_sequential_bit_exact() {
        let fb = synthetic_sparse_mel_filterbank();
        let fe = AudioFrontend::new(&fb);

        #[cfg(not(miri))]
        let frame_counts: &[usize] = &[63, 64, 65, 130];
        #[cfg(miri)]
        let frame_counts: &[usize] = &[63, 65];
        for &target_frames in frame_counts {
            let pcm_len = target_frames * HOP_SAMPLES;
            let pcm: Vec<f32> = (0..pcm_len)
                .map(|i| ((i as f32) * 0.031).sin() * 0.6 + ((i as f32) * 0.113).cos() * 0.2)
                .collect();

            let got = fe.extract(&pcm, &fb);

            // Run the exact same path sequentially without Rayon.
            let n = pcm.len().max(WINDOW_SAMPLES);
            let gain = compute_level_gain(&pcm, n);
            let frames = n / HOP_SAMPLES;
            let mut seq_mel = vec![0.0f32; frames * MEL_BINS];
            let mut seq_db = vec![0.0f32; frames];
            fe.process_frame_chunk_with_backend(
                &pcm,
                gain,
                0,
                &mut seq_mel,
                &mut seq_db,
                fe.backend,
            );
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
