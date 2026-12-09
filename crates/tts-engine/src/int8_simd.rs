//! Symmetric per-output-channel INT8 weight-only SIMD microkernels for `Linear` (GEMM / matvec)
//! and `Conv1d` (`AVX2+FMA`, `SSE4.1`, `ARM64 NEON`, scalar fallback) in `tts-engine`.
//!
//! Weights remain stored in `i8` and are widened (`i8 -> i32 -> f32`) in SIMD registers inside
//! the tiled microkernels without materializing a full FP32 weight matrix in RAM. Because
//! quantization is symmetric per output channel (`w_f32[co, ..] = (w_q[co, ..] as f32) * scales[co]`),
//! `scales[co]` is factored out of the inner reduction and applied once per output element in the
//! epilogue alongside the optional bias.

#![allow(
    clippy::cast_possible_wrap,
    clippy::cast_ptr_alignment,
    clippy::many_single_char_names,
    clippy::similar_names
)]

use rayon::prelude::*;

/// K-dimension blocking factor for L1-resident `KC x 8` `i8` weight panels (2 KB on stack).
const KC: usize = 256;

/// Minimum multiply-add count to enable Rayon parallelism in `linear_batch_int8_into`.
const PAR_GEMM_OPS_THRESHOLD: usize = 65_536;

/// Minimum batch rows `M` to split across Rayon threads (at least two 4-row micro-tiles).
const PAR_GEMM_MIN_ROWS: usize = 8;

/// L1-resident output time tile size in frames for `conv1d_int8_into`.
pub(crate) const T_TILE: usize = 256;

/// Minimum MAC work (`c_out * c_in_g * kernel_size * t_out`) to engage Rayon parallelism in `conv1d`.
const PAR_CONV_WORK_THRESHOLD: usize = 32_768;

// ============================================================================
// Runtime SIMD dispatch tag
// ============================================================================

/// Runtime-selected SIMD backend for INT8 weight-only kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SimdBackend {
    #[cfg(target_arch = "x86_64")]
    Avx2Fma,
    #[cfg(target_arch = "x86_64")]
    Sse41,
    #[cfg(target_arch = "aarch64")]
    Neon,
    Scalar,
}

impl SimdBackend {
    /// Detect the fastest supported SIMD backend at runtime.
    #[inline]
    #[must_use]
    pub(crate) fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                return Self::Avx2Fma;
            }
            if std::arch::is_x86_feature_detected!("sse4.1") {
                return Self::Sse41;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return Self::Neon;
            }
        }
        Self::Scalar
    }
}

/// Output time length for 1D convolution (kept local so `int8_simd.rs` is self-contained).
#[inline]
#[must_use]
const fn conv1d_out_len(
    t_in: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
) -> usize {
    let eff_k = dilation * (kernel_size - 1) + 1;
    (t_in + 2 * padding - eff_k) / stride + 1
}

/// Wrapper allowing disjoint parallel writes into a channel-first `[C_out, T_out]` output buffer
/// partitioned by non-overlapping time tiles `[t0, t1)`.
#[allow(unsafe_code)]
#[derive(Clone, Copy)]
struct SyncMutPtr(*mut f32);

#[allow(unsafe_code)]
// SAFETY: Used strictly to grant each Rayon task exclusive access to a disjoint column range
// `[t0, t1)` across `co in 0..c_out` within the same output buffer.
unsafe impl Send for SyncMutPtr {}

#[allow(unsafe_code)]
// SAFETY: Each Rayon task writes only to its own disjoint `[t0, t1)` column range.
unsafe impl Sync for SyncMutPtr {}

// ============================================================================
// INT8 Weight-Only Matvec (`out[n] = scales[n] * dot(w_q[n, :], x) + bias[n]`)
// ============================================================================

/// Scalar 4-row-unrolled INT8 matvec.
fn matvec_int8_scalar(
    w_q: &[i8],
    scales: &[f32],
    bias: Option<&[f32]>,
    x: &[f32],
    out: &mut [f32],
) {
    let n = out.len();
    let k = x.len();
    let mut row = 0usize;

    while row + 4 <= n {
        let w0 = &w_q[row * k..(row + 1) * k];
        let w1 = &w_q[(row + 1) * k..(row + 2) * k];
        let w2 = &w_q[(row + 2) * k..(row + 3) * k];
        let w3 = &w_q[(row + 3) * k..(row + 4) * k];
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        for p in 0..k {
            let xv = x[p];
            a0 += f32::from(w0[p]) * xv;
            a1 += f32::from(w1[p]) * xv;
            a2 += f32::from(w2[p]) * xv;
            a3 += f32::from(w3[p]) * xv;
        }
        out[row] = a0 * scales[row] + bias.map_or(0.0, |b| b[row]);
        out[row + 1] = a1 * scales[row + 1] + bias.map_or(0.0, |b| b[row + 1]);
        out[row + 2] = a2 * scales[row + 2] + bias.map_or(0.0, |b| b[row + 2]);
        out[row + 3] = a3 * scales[row + 3] + bias.map_or(0.0, |b| b[row + 3]);
        row += 4;
    }

    while row < n {
        let w0 = &w_q[row * k..(row + 1) * k];
        let mut a0 = 0.0f32;
        for p in 0..k {
            a0 += f32::from(w0[p]) * x[p];
        }
        out[row] = a0 * scales[row] + bias.map_or(0.0, |b| b[row]);
        row += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehl_ps, _mm_shuffle_ps,
        _mm256_castps256_ps128, _mm256_extractf128_ps,
    };
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let sum4 = _mm_add_ps(lo, hi);
    let hi2 = _mm_movehl_ps(sum4, sum4);
    let sum2 = _mm_add_ps(sum4, hi2);
    let hi1 = _mm_shuffle_ps::<0x55>(sum2, sum2);
    _mm_cvtss_f32(_mm_add_ss(sum2, hi1))
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn hsum128_ps(v: std::arch::x86_64::__m128) -> f32 {
    use std::arch::x86_64::{_mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehl_ps, _mm_shuffle_ps};
    let hi2 = _mm_movehl_ps(v, v);
    let sum2 = _mm_add_ps(v, hi2);
    let hi1 = _mm_shuffle_ps::<0x55>(sum2, sum2);
    _mm_cvtss_f32(_mm_add_ss(sum2, hi1))
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code, clippy::too_many_lines)]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn matvec_int8_avx2(
    w_q: &[i8],
    scales: &[f32],
    bias: Option<&[f32]>,
    x: &[f32],
    out: &mut [f32],
) {
    use std::arch::x86_64::{
        __m128i, _mm_loadl_epi64, _mm_loadu_si128, _mm_srli_si128, _mm256_add_ps,
        _mm256_cvtepi8_epi32, _mm256_cvtepi32_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_setzero_ps,
    };

    let n = out.len();
    let k = x.len();
    let x_ptr = x.as_ptr();
    let w_ptr = w_q.as_ptr();
    let mut row = 0usize;

    while row + 4 <= n {
        let mut acc00 = _mm256_setzero_ps();
        let mut acc01 = _mm256_setzero_ps();
        let mut acc10 = _mm256_setzero_ps();
        let mut acc11 = _mm256_setzero_ps();
        let mut acc20 = _mm256_setzero_ps();
        let mut acc21 = _mm256_setzero_ps();
        let mut acc30 = _mm256_setzero_ps();
        let mut acc31 = _mm256_setzero_ps();

        let mut p = 0usize;
        // SAFETY: row + 4 <= n and p + 16 <= k guarantee valid reads for all 4 rows and x.
        unsafe {
            let r0 = w_ptr.add(row * k);
            let r1 = w_ptr.add((row + 1) * k);
            let r2 = w_ptr.add((row + 2) * k);
            let r3 = w_ptr.add((row + 3) * k);

            while p + 16 <= k {
                let vx0 = _mm256_loadu_ps(x_ptr.add(p));
                let vx1 = _mm256_loadu_ps(x_ptr.add(p + 8));

                let q0 = _mm_loadu_si128(r0.add(p).cast::<__m128i>());
                acc00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), vx0, acc00);
                acc01 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(q0))),
                    vx1,
                    acc01,
                );

                let q1 = _mm_loadu_si128(r1.add(p).cast::<__m128i>());
                acc10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), vx0, acc10);
                acc11 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(q1))),
                    vx1,
                    acc11,
                );

                let q2 = _mm_loadu_si128(r2.add(p).cast::<__m128i>());
                acc20 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q2)), vx0, acc20);
                acc21 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(q2))),
                    vx1,
                    acc21,
                );

                let q3 = _mm_loadu_si128(r3.add(p).cast::<__m128i>());
                acc30 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q3)), vx0, acc30);
                acc31 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(q3))),
                    vx1,
                    acc31,
                );

                p += 16;
            }
            if p + 8 <= k {
                let vx0 = _mm256_loadu_ps(x_ptr.add(p));
                acc00 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                        r0.add(p).cast::<__m128i>(),
                    ))),
                    vx0,
                    acc00,
                );
                acc10 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                        r1.add(p).cast::<__m128i>(),
                    ))),
                    vx0,
                    acc10,
                );
                acc20 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                        r2.add(p).cast::<__m128i>(),
                    ))),
                    vx0,
                    acc20,
                );
                acc30 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                        r3.add(p).cast::<__m128i>(),
                    ))),
                    vx0,
                    acc30,
                );
                p += 8;
            }

            let mut s0 = hsum256_ps(_mm256_add_ps(acc00, acc01));
            let mut s1 = hsum256_ps(_mm256_add_ps(acc10, acc11));
            let mut s2 = hsum256_ps(_mm256_add_ps(acc20, acc21));
            let mut s3 = hsum256_ps(_mm256_add_ps(acc30, acc31));
            while p < k {
                let xv = *x_ptr.add(p);
                s0 += f32::from(*r0.add(p)) * xv;
                s1 += f32::from(*r1.add(p)) * xv;
                s2 += f32::from(*r2.add(p)) * xv;
                s3 += f32::from(*r3.add(p)) * xv;
                p += 1;
            }
            out[row] = s0 * scales[row] + bias.map_or(0.0, |b| b[row]);
            out[row + 1] = s1 * scales[row + 1] + bias.map_or(0.0, |b| b[row + 1]);
            out[row + 2] = s2 * scales[row + 2] + bias.map_or(0.0, |b| b[row + 2]);
            out[row + 3] = s3 * scales[row + 3] + bias.map_or(0.0, |b| b[row + 3]);
        }
        row += 4;
    }

    while row < n {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut p = 0usize;
        // SAFETY: row < n and p bounds checked against k.
        unsafe {
            let r0 = w_ptr.add(row * k);
            while p + 16 <= k {
                let vx0 = _mm256_loadu_ps(x_ptr.add(p));
                let vx1 = _mm256_loadu_ps(x_ptr.add(p + 8));
                let q0 = _mm_loadu_si128(r0.add(p).cast::<__m128i>());
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), vx0, acc0);
                acc1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(q0))),
                    vx1,
                    acc1,
                );
                p += 16;
            }
            if p + 8 <= k {
                let vx0 = _mm256_loadu_ps(x_ptr.add(p));
                acc0 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                        r0.add(p).cast::<__m128i>(),
                    ))),
                    vx0,
                    acc0,
                );
                p += 8;
            }
            let mut s0 = hsum256_ps(_mm256_add_ps(acc0, acc1));
            while p < k {
                s0 += f32::from(*r0.add(p)) * *x_ptr.add(p);
                p += 1;
            }
            out[row] = s0 * scales[row] + bias.map_or(0.0, |b| b[row]);
        }
        row += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code, clippy::too_many_lines)]
#[target_feature(enable = "sse4.1")]
unsafe fn matvec_int8_sse41(
    w_q: &[i8],
    scales: &[f32],
    bias: Option<&[f32]>,
    x: &[f32],
    out: &mut [f32],
) {
    use std::arch::x86_64::{
        __m128i, _mm_add_ps, _mm_cvtepi8_epi32, _mm_cvtepi32_ps, _mm_cvtsi32_si128,
        _mm_loadl_epi64, _mm_loadu_ps, _mm_mul_ps, _mm_setzero_ps, _mm_srli_si128,
    };

    let n = out.len();
    let k = x.len();
    let x_ptr = x.as_ptr();
    let w_ptr = w_q.as_ptr();
    let mut row = 0usize;

    while row + 4 <= n {
        let mut acc00 = _mm_setzero_ps();
        let mut acc01 = _mm_setzero_ps();
        let mut acc10 = _mm_setzero_ps();
        let mut acc11 = _mm_setzero_ps();
        let mut acc20 = _mm_setzero_ps();
        let mut acc21 = _mm_setzero_ps();
        let mut acc30 = _mm_setzero_ps();
        let mut acc31 = _mm_setzero_ps();

        let mut p = 0usize;
        // SAFETY: row + 4 <= n and p bounds checked against k.
        unsafe {
            let r0 = w_ptr.add(row * k);
            let r1 = w_ptr.add((row + 1) * k);
            let r2 = w_ptr.add((row + 2) * k);
            let r3 = w_ptr.add((row + 3) * k);

            while p + 8 <= k {
                let vx0 = _mm_loadu_ps(x_ptr.add(p));
                let vx1 = _mm_loadu_ps(x_ptr.add(p + 4));

                let q0 = _mm_loadl_epi64(r0.add(p).cast::<__m128i>());
                acc00 = _mm_add_ps(
                    acc00,
                    _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(q0)), vx0),
                );
                acc01 = _mm_add_ps(
                    acc01,
                    _mm_mul_ps(
                        _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128::<4>(q0))),
                        vx1,
                    ),
                );

                let q1 = _mm_loadl_epi64(r1.add(p).cast::<__m128i>());
                acc10 = _mm_add_ps(
                    acc10,
                    _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(q1)), vx0),
                );
                acc11 = _mm_add_ps(
                    acc11,
                    _mm_mul_ps(
                        _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128::<4>(q1))),
                        vx1,
                    ),
                );

                let q2 = _mm_loadl_epi64(r2.add(p).cast::<__m128i>());
                acc20 = _mm_add_ps(
                    acc20,
                    _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(q2)), vx0),
                );
                acc21 = _mm_add_ps(
                    acc21,
                    _mm_mul_ps(
                        _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128::<4>(q2))),
                        vx1,
                    ),
                );

                let q3 = _mm_loadl_epi64(r3.add(p).cast::<__m128i>());
                acc30 = _mm_add_ps(
                    acc30,
                    _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(q3)), vx0),
                );
                acc31 = _mm_add_ps(
                    acc31,
                    _mm_mul_ps(
                        _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128::<4>(q3))),
                        vx1,
                    ),
                );

                p += 8;
            }
            if p + 4 <= k {
                let vx0 = _mm_loadu_ps(x_ptr.add(p));
                let q0 = _mm_cvtsi32_si128(std::ptr::read_unaligned(r0.add(p).cast::<i32>()));
                let q1 = _mm_cvtsi32_si128(std::ptr::read_unaligned(r1.add(p).cast::<i32>()));
                let q2 = _mm_cvtsi32_si128(std::ptr::read_unaligned(r2.add(p).cast::<i32>()));
                let q3 = _mm_cvtsi32_si128(std::ptr::read_unaligned(r3.add(p).cast::<i32>()));
                acc00 = _mm_add_ps(
                    acc00,
                    _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(q0)), vx0),
                );
                acc10 = _mm_add_ps(
                    acc10,
                    _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(q1)), vx0),
                );
                acc20 = _mm_add_ps(
                    acc20,
                    _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(q2)), vx0),
                );
                acc30 = _mm_add_ps(
                    acc30,
                    _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(q3)), vx0),
                );
                p += 4;
            }

            let mut s0 = hsum128_ps(_mm_add_ps(acc00, acc01));
            let mut s1 = hsum128_ps(_mm_add_ps(acc10, acc11));
            let mut s2 = hsum128_ps(_mm_add_ps(acc20, acc21));
            let mut s3 = hsum128_ps(_mm_add_ps(acc30, acc31));
            while p < k {
                let xv = *x_ptr.add(p);
                s0 += f32::from(*r0.add(p)) * xv;
                s1 += f32::from(*r1.add(p)) * xv;
                s2 += f32::from(*r2.add(p)) * xv;
                s3 += f32::from(*r3.add(p)) * xv;
                p += 1;
            }
            out[row] = s0 * scales[row] + bias.map_or(0.0, |b| b[row]);
            out[row + 1] = s1 * scales[row + 1] + bias.map_or(0.0, |b| b[row + 1]);
            out[row + 2] = s2 * scales[row + 2] + bias.map_or(0.0, |b| b[row + 2]);
            out[row + 3] = s3 * scales[row + 3] + bias.map_or(0.0, |b| b[row + 3]);
        }
        row += 4;
    }

    while row < n {
        let mut acc0 = _mm_setzero_ps();
        let mut acc1 = _mm_setzero_ps();
        let mut p = 0usize;
        // SAFETY: row < n and p bounds checked against k.
        unsafe {
            let r0 = w_ptr.add(row * k);
            while p + 8 <= k {
                let vx0 = _mm_loadu_ps(x_ptr.add(p));
                let vx1 = _mm_loadu_ps(x_ptr.add(p + 4));
                let q0 = _mm_loadl_epi64(r0.add(p).cast::<__m128i>());
                acc0 = _mm_add_ps(
                    acc0,
                    _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(q0)), vx0),
                );
                acc1 = _mm_add_ps(
                    acc1,
                    _mm_mul_ps(
                        _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128::<4>(q0))),
                        vx1,
                    ),
                );
                p += 8;
            }
            if p + 4 <= k {
                let vx0 = _mm_loadu_ps(x_ptr.add(p));
                let q0 = _mm_cvtsi32_si128(std::ptr::read_unaligned(r0.add(p).cast::<i32>()));
                acc0 = _mm_add_ps(
                    acc0,
                    _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(q0)), vx0),
                );
                p += 4;
            }
            let mut s0 = hsum128_ps(_mm_add_ps(acc0, acc1));
            while p < k {
                s0 += f32::from(*r0.add(p)) * *x_ptr.add(p);
                p += 1;
            }
            out[row] = s0 * scales[row] + bias.map_or(0.0, |b| b[row]);
        }
        row += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code, clippy::too_many_lines)]
#[target_feature(enable = "neon")]
unsafe fn matvec_int8_neon(
    w_q: &[i8],
    scales: &[f32],
    bias: Option<&[f32]>,
    x: &[f32],
    out: &mut [f32],
) {
    use std::arch::aarch64::{
        vaddq_f32, vaddvq_f32, vcvtq_f32_s32, vdupq_n_f32, vfmaq_f32, vget_low_s16, vld1_s8,
        vld1q_f32, vmovl_high_s16, vmovl_s8, vmovl_s16,
    };

    let n = out.len();
    let k = x.len();
    let x_ptr = x.as_ptr();
    let w_ptr = w_q.as_ptr();
    let mut row = 0usize;

    while row + 4 <= n {
        let mut acc00 = vdupq_n_f32(0.0);
        let mut acc01 = vdupq_n_f32(0.0);
        let mut acc10 = vdupq_n_f32(0.0);
        let mut acc11 = vdupq_n_f32(0.0);
        let mut acc20 = vdupq_n_f32(0.0);
        let mut acc21 = vdupq_n_f32(0.0);
        let mut acc30 = vdupq_n_f32(0.0);
        let mut acc31 = vdupq_n_f32(0.0);

        let mut p = 0usize;
        // SAFETY: row + 4 <= n and p + 8 <= k guarantee valid reads.
        unsafe {
            let r0 = w_ptr.add(row * k);
            let r1 = w_ptr.add((row + 1) * k);
            let r2 = w_ptr.add((row + 2) * k);
            let r3 = w_ptr.add((row + 3) * k);

            while p + 8 <= k {
                let vx0 = vld1q_f32(x_ptr.add(p));
                let vx1 = vld1q_f32(x_ptr.add(p + 4));

                let q0 = vmovl_s8(vld1_s8(r0.add(p)));
                acc00 = vfmaq_f32(acc00, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0))), vx0);
                acc01 = vfmaq_f32(acc01, vcvtq_f32_s32(vmovl_high_s16(q0)), vx1);

                let q1 = vmovl_s8(vld1_s8(r1.add(p)));
                acc10 = vfmaq_f32(acc10, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1))), vx0);
                acc11 = vfmaq_f32(acc11, vcvtq_f32_s32(vmovl_high_s16(q1)), vx1);

                let q2 = vmovl_s8(vld1_s8(r2.add(p)));
                acc20 = vfmaq_f32(acc20, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q2))), vx0);
                acc21 = vfmaq_f32(acc21, vcvtq_f32_s32(vmovl_high_s16(q2)), vx1);

                let q3 = vmovl_s8(vld1_s8(r3.add(p)));
                acc30 = vfmaq_f32(acc30, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q3))), vx0);
                acc31 = vfmaq_f32(acc31, vcvtq_f32_s32(vmovl_high_s16(q3)), vx1);

                p += 8;
            }

            let mut s0 = vaddvq_f32(vaddq_f32(acc00, acc01));
            let mut s1 = vaddvq_f32(vaddq_f32(acc10, acc11));
            let mut s2 = vaddvq_f32(vaddq_f32(acc20, acc21));
            let mut s3 = vaddvq_f32(vaddq_f32(acc30, acc31));
            while p < k {
                let xv = *x_ptr.add(p);
                s0 += f32::from(*r0.add(p)) * xv;
                s1 += f32::from(*r1.add(p)) * xv;
                s2 += f32::from(*r2.add(p)) * xv;
                s3 += f32::from(*r3.add(p)) * xv;
                p += 1;
            }
            out[row] = s0 * scales[row] + bias.map_or(0.0, |b| b[row]);
            out[row + 1] = s1 * scales[row + 1] + bias.map_or(0.0, |b| b[row + 1]);
            out[row + 2] = s2 * scales[row + 2] + bias.map_or(0.0, |b| b[row + 2]);
            out[row + 3] = s3 * scales[row + 3] + bias.map_or(0.0, |b| b[row + 3]);
        }
        row += 4;
    }

    while row < n {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut p = 0usize;
        // SAFETY: row < n and p + 8 <= k.
        unsafe {
            let r0 = w_ptr.add(row * k);
            while p + 8 <= k {
                let vx0 = vld1q_f32(x_ptr.add(p));
                let vx1 = vld1q_f32(x_ptr.add(p + 4));
                let q0 = vmovl_s8(vld1_s8(r0.add(p)));
                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0))), vx0);
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_high_s16(q0)), vx1);
                p += 8;
            }
            let mut s0 = vaddvq_f32(vaddq_f32(acc0, acc1));
            while p < k {
                s0 += f32::from(*r0.add(p)) * *x_ptr.add(p);
                p += 1;
            }
            out[row] = s0 * scales[row] + bias.map_or(0.0, |b| b[row]);
        }
        row += 1;
    }
}

/// INT8 weight-only matvec using an explicit SIMD backend.
pub(crate) fn matvec_int8_with_backend(
    backend: SimdBackend,
    w_q: &[i8],
    scales: &[f32],
    bias: Option<&[f32]>,
    x: &[f32],
    out: &mut [f32],
) {
    let n = out.len();
    let k = x.len();
    if n == 0 {
        return;
    }
    if k == 0 {
        if let Some(b) = bias {
            out.copy_from_slice(&b[..n]);
        } else {
            out.fill(0.0);
        }
        return;
    }
    debug_assert!(w_q.len() >= n * k);
    debug_assert!(scales.len() >= n);

    match backend {
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx2Fma => {
            #[allow(unsafe_code)]
            // SAFETY: `SimdBackend::Avx2Fma` is only constructed when AVX2+FMA are supported.
            unsafe {
                matvec_int8_avx2(w_q, scales, bias, x, out);
            }
        }
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Sse41 => {
            #[allow(unsafe_code)]
            // SAFETY: `SimdBackend::Sse41` is only constructed when SSE4.1 is supported.
            unsafe {
                matvec_int8_sse41(w_q, scales, bias, x, out);
            }
        }
        #[cfg(target_arch = "aarch64")]
        SimdBackend::Neon => {
            #[allow(unsafe_code)]
            // SAFETY: `SimdBackend::Neon` is only constructed when NEON is supported.
            unsafe {
                matvec_int8_neon(w_q, scales, bias, x, out);
            }
        }
        SimdBackend::Scalar => {
            matvec_int8_scalar(w_q, scales, bias, x, out);
        }
    }
}

/// Runtime-dispatched symmetric per-output-channel INT8 weight-only matvec:
/// `out[j] = scales[j] * dot(w_q[j, :], x) + bias[j]`.
pub(crate) fn matvec_int8(
    w_q: &[i8],
    scales: &[f32],
    bias: Option<&[f32]>,
    x: &[f32],
    out: &mut [f32],
) {
    matvec_int8_with_backend(SimdBackend::detect(), w_q, scales, bias, x, out);
}

// ============================================================================
// INT8 B-panel packing: W_q[col..col+ncols, k0..k0+kc] -> b_pack[kc, 8] (i8)
// ============================================================================

#[inline]
fn pack_b_panel_i8_scalar(
    w_q: &[i8],
    k: usize,
    col: usize,
    ncols: usize,
    k0: usize,
    kc: usize,
    b_pack: &mut [i8],
) {
    if ncols == 8 {
        let r0 = &w_q[col * k + k0..];
        let r1 = &w_q[(col + 1) * k + k0..];
        let r2 = &w_q[(col + 2) * k + k0..];
        let r3 = &w_q[(col + 3) * k + k0..];
        let r4 = &w_q[(col + 4) * k + k0..];
        let r5 = &w_q[(col + 5) * k + k0..];
        let r6 = &w_q[(col + 6) * k + k0..];
        let r7 = &w_q[(col + 7) * k + k0..];
        for p in 0..kc {
            let base = p * 8;
            b_pack[base] = r0[p];
            b_pack[base + 1] = r1[p];
            b_pack[base + 2] = r2[p];
            b_pack[base + 3] = r3[p];
            b_pack[base + 4] = r4[p];
            b_pack[base + 5] = r5[p];
            b_pack[base + 6] = r6[p];
            b_pack[base + 7] = r7[p];
        }
    } else {
        for p in 0..kc {
            let base = p * 8;
            for j in 0..ncols {
                b_pack[base + j] = w_q[(col + j) * k + k0 + p];
            }
            for j in ncols..8 {
                b_pack[base + j] = 0;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "sse4.1")]
unsafe fn pack_b_panel_i8_sse41(
    w_q: &[i8],
    k: usize,
    col: usize,
    ncols: usize,
    k0: usize,
    kc: usize,
    b_pack: &mut [i8],
) {
    use std::arch::x86_64::{
        __m128i, _mm_loadl_epi64, _mm_storeu_si128, _mm_unpackhi_epi16, _mm_unpackhi_epi32,
        _mm_unpacklo_epi8, _mm_unpacklo_epi16, _mm_unpacklo_epi32,
    };

    if ncols != 8 {
        pack_b_panel_i8_scalar(w_q, k, col, ncols, k0, kc, b_pack);
        return;
    }

    let w_ptr = w_q.as_ptr();
    let dst_ptr = b_pack.as_mut_ptr();
    let mut p = 0usize;

    // 8x8 i8 in-register transpose: 8 rows x 8 bytes -> 4x 16-byte stores (8 rows of b_pack)
    while p + 8 <= kc {
        // SAFETY: ncols == 8 and p + 8 <= kc guarantee valid reads/writes.
        unsafe {
            let r0 = _mm_loadl_epi64(w_ptr.add(col * k + k0 + p).cast::<__m128i>());
            let r1 = _mm_loadl_epi64(w_ptr.add((col + 1) * k + k0 + p).cast::<__m128i>());
            let r2 = _mm_loadl_epi64(w_ptr.add((col + 2) * k + k0 + p).cast::<__m128i>());
            let r3 = _mm_loadl_epi64(w_ptr.add((col + 3) * k + k0 + p).cast::<__m128i>());
            let r4 = _mm_loadl_epi64(w_ptr.add((col + 4) * k + k0 + p).cast::<__m128i>());
            let r5 = _mm_loadl_epi64(w_ptr.add((col + 5) * k + k0 + p).cast::<__m128i>());
            let r6 = _mm_loadl_epi64(w_ptr.add((col + 6) * k + k0 + p).cast::<__m128i>());
            let r7 = _mm_loadl_epi64(w_ptr.add((col + 7) * k + k0 + p).cast::<__m128i>());

            let t0 = _mm_unpacklo_epi8(r0, r1);
            let t1 = _mm_unpacklo_epi8(r2, r3);
            let t2 = _mm_unpacklo_epi8(r4, r5);
            let t3 = _mm_unpacklo_epi8(r6, r7);

            let u0 = _mm_unpacklo_epi16(t0, t1);
            let u1 = _mm_unpackhi_epi16(t0, t1);
            let u2 = _mm_unpacklo_epi16(t2, t3);
            let u3 = _mm_unpackhi_epi16(t2, t3);

            let o01 = _mm_unpacklo_epi32(u0, u2);
            let o23 = _mm_unpackhi_epi32(u0, u2);
            let o45 = _mm_unpacklo_epi32(u1, u3);
            let o67 = _mm_unpackhi_epi32(u1, u3);

            _mm_storeu_si128(dst_ptr.add(p * 8).cast::<__m128i>(), o01);
            _mm_storeu_si128(dst_ptr.add((p + 2) * 8).cast::<__m128i>(), o23);
            _mm_storeu_si128(dst_ptr.add((p + 4) * 8).cast::<__m128i>(), o45);
            _mm_storeu_si128(dst_ptr.add((p + 6) * 8).cast::<__m128i>(), o67);
        }
        p += 8;
    }

    while p < kc {
        let base = p * 8;
        for j in 0..8 {
            b_pack[base + j] = w_q[(col + j) * k + k0 + p];
        }
        p += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
#[target_feature(enable = "neon")]
unsafe fn pack_b_panel_i8_neon(
    w_q: &[i8],
    k: usize,
    col: usize,
    ncols: usize,
    k0: usize,
    kc: usize,
    b_pack: &mut [i8],
) {
    use std::arch::aarch64::{
        vld1_s8, vreinterpret_s8_s32, vreinterpret_s16_s8, vreinterpret_s32_s16, vst1_s8, vzip1_s8,
        vzip1_s16, vzip1_s32, vzip2_s8, vzip2_s16, vzip2_s32,
    };

    if ncols != 8 {
        pack_b_panel_i8_scalar(w_q, k, col, ncols, k0, kc, b_pack);
        return;
    }

    let w_ptr = w_q.as_ptr();
    let dst_ptr = b_pack.as_mut_ptr();
    let mut p = 0usize;

    while p + 8 <= kc {
        // SAFETY: ncols == 8 and p + 8 <= kc guarantee valid reads/writes.
        unsafe {
            let r0 = vld1_s8(w_ptr.add(col * k + k0 + p));
            let r1 = vld1_s8(w_ptr.add((col + 1) * k + k0 + p));
            let r2 = vld1_s8(w_ptr.add((col + 2) * k + k0 + p));
            let r3 = vld1_s8(w_ptr.add((col + 3) * k + k0 + p));
            let r4 = vld1_s8(w_ptr.add((col + 4) * k + k0 + p));
            let r5 = vld1_s8(w_ptr.add((col + 5) * k + k0 + p));
            let r6 = vld1_s8(w_ptr.add((col + 6) * k + k0 + p));
            let r7 = vld1_s8(w_ptr.add((col + 7) * k + k0 + p));

            let t0 = vreinterpret_s16_s8(vzip1_s8(r0, r1));
            let t1 = vreinterpret_s16_s8(vzip2_s8(r0, r1));
            let t2 = vreinterpret_s16_s8(vzip1_s8(r2, r3));
            let t3 = vreinterpret_s16_s8(vzip2_s8(r2, r3));
            let t4 = vreinterpret_s16_s8(vzip1_s8(r4, r5));
            let t5 = vreinterpret_s16_s8(vzip2_s8(r4, r5));
            let t6 = vreinterpret_s16_s8(vzip1_s8(r6, r7));
            let t7 = vreinterpret_s16_s8(vzip2_s8(r6, r7));

            let u0 = vreinterpret_s32_s16(vzip1_s16(t0, t2));
            let u1 = vreinterpret_s32_s16(vzip2_s16(t0, t2));
            let u2 = vreinterpret_s32_s16(vzip1_s16(t1, t3));
            let u3 = vreinterpret_s32_s16(vzip2_s16(t1, t3));
            let u4 = vreinterpret_s32_s16(vzip1_s16(t4, t6));
            let u5 = vreinterpret_s32_s16(vzip2_s16(t4, t6));
            let u6 = vreinterpret_s32_s16(vzip1_s16(t5, t7));
            let u7 = vreinterpret_s32_s16(vzip2_s16(t5, t7));

            vst1_s8(dst_ptr.add(p * 8), vreinterpret_s8_s32(vzip1_s32(u0, u4)));
            vst1_s8(
                dst_ptr.add((p + 1) * 8),
                vreinterpret_s8_s32(vzip2_s32(u0, u4)),
            );
            vst1_s8(
                dst_ptr.add((p + 2) * 8),
                vreinterpret_s8_s32(vzip1_s32(u1, u5)),
            );
            vst1_s8(
                dst_ptr.add((p + 3) * 8),
                vreinterpret_s8_s32(vzip2_s32(u1, u5)),
            );
            vst1_s8(
                dst_ptr.add((p + 4) * 8),
                vreinterpret_s8_s32(vzip1_s32(u2, u6)),
            );
            vst1_s8(
                dst_ptr.add((p + 5) * 8),
                vreinterpret_s8_s32(vzip2_s32(u2, u6)),
            );
            vst1_s8(
                dst_ptr.add((p + 6) * 8),
                vreinterpret_s8_s32(vzip1_s32(u3, u7)),
            );
            vst1_s8(
                dst_ptr.add((p + 7) * 8),
                vreinterpret_s8_s32(vzip2_s32(u3, u7)),
            );
        }
        p += 8;
    }

    while p < kc {
        let base = p * 8;
        for j in 0..8 {
            b_pack[base + j] = w_q[(col + j) * k + k0 + p];
        }
        p += 1;
    }
}

// ============================================================================
// 4x8 Register-Tiled INT8 Weight-Only GEMM Block Kernels
// ============================================================================

/// Scalar 4x8 register-tiled INT8 weight-only GEMM on a row block:
/// `out[rows, n] = (a[rows, k] * w_q[n, k]^T) * scales[n] + bias[n]`.
#[allow(clippy::too_many_arguments)]
fn gemm_block_int8_scalar(
    a: &[f32],
    rows: usize,
    k: usize,
    w_q: &[i8],
    scales: &[f32],
    n: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let mut b_pack = [0i8; KC * 8];

    for k0 in (0..k).step_by(KC) {
        let kc = (k - k0).min(KC);
        let first_k = k0 == 0;
        let last_k = k0 + kc == k;

        for col in (0..n).step_by(8) {
            let ncols = (n - col).min(8);
            pack_b_panel_i8_scalar(w_q, k, col, ncols, k0, kc, &mut b_pack);

            let mut r = 0usize;
            while r + 4 <= rows {
                let mut acc = [[0.0f32; 8]; 4];

                let a0 = &a[r * k + k0..];
                let a1 = &a[(r + 1) * k + k0..];
                let a2 = &a[(r + 2) * k + k0..];
                let a3 = &a[(r + 3) * k + k0..];

                for p in 0..kc {
                    let bp = &b_pack[p * 8..p * 8 + 8];
                    let v0 = a0[p];
                    let v1 = a1[p];
                    let v2 = a2[p];
                    let v3 = a3[p];
                    for j in 0..8 {
                        let bv = f32::from(bp[j]);
                        acc[0][j] += v0 * bv;
                        acc[1][j] += v1 * bv;
                        acc[2][j] += v2 * bv;
                        acc[3][j] += v3 * bv;
                    }
                }

                for (rr, acc_row) in acc.iter_mut().enumerate() {
                    let out_row = &mut out[(r + rr) * n + col..(r + rr) * n + col + ncols];
                    if !first_k {
                        for j in 0..ncols {
                            acc_row[j] += out_row[j];
                        }
                    }
                    if last_k {
                        if let Some(b) = bias {
                            for j in 0..ncols {
                                acc_row[j] = acc_row[j] * scales[col + j] + b[col + j];
                            }
                        } else {
                            for j in 0..ncols {
                                acc_row[j] *= scales[col + j];
                            }
                        }
                    }
                    out_row.copy_from_slice(&acc_row[..ncols]);
                }
                r += 4;
            }

            while r < rows {
                let mut acc = [0.0f32; 8];
                let ar = &a[r * k + k0..];
                for p in 0..kc {
                    let bp = &b_pack[p * 8..p * 8 + 8];
                    let av = ar[p];
                    for j in 0..8 {
                        acc[j] += av * f32::from(bp[j]);
                    }
                }

                let out_row = &mut out[r * n + col..r * n + col + ncols];
                if !first_k {
                    for j in 0..ncols {
                        acc[j] += out_row[j];
                    }
                }
                if last_k {
                    if let Some(b) = bias {
                        for j in 0..ncols {
                            acc[j] = acc[j] * scales[col + j] + b[col + j];
                        }
                    } else {
                        for j in 0..ncols {
                            acc[j] *= scales[col + j];
                        }
                    }
                }
                out_row.copy_from_slice(&acc[..ncols]);
                r += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code, clippy::too_many_arguments, clippy::too_many_lines)]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn gemm_block_int8_avx2(
    a: &[f32],
    rows: usize,
    k: usize,
    w_q: &[i8],
    scales: &[f32],
    n: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    use std::arch::x86_64::{
        __m128i, _mm_loadl_epi64, _mm256_add_ps, _mm256_cvtepi8_epi32, _mm256_cvtepi32_ps,
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_storeu_ps,
    };

    let mut b_pack = [0i8; KC * 8];
    let a_ptr = a.as_ptr();
    let out_ptr = out.as_mut_ptr();

    for k0 in (0..k).step_by(KC) {
        let kc = (k - k0).min(KC);
        let first_k = k0 == 0;
        let last_k = k0 + kc == k;

        for col in (0..n).step_by(8) {
            let ncols = (n - col).min(8);
            // SAFETY: AVX2 implies SSE4.1.
            unsafe {
                pack_b_panel_i8_sse41(w_q, k, col, ncols, k0, kc, &mut b_pack);
            }
            let bp_ptr = b_pack.as_ptr();

            let mut r = 0usize;
            while r + 4 <= rows {
                let mut c0 = _mm256_setzero_ps();
                let mut c1 = _mm256_setzero_ps();
                let mut c2 = _mm256_setzero_ps();
                let mut c3 = _mm256_setzero_ps();

                // SAFETY: r + 4 <= rows and k0 + kc <= k.
                unsafe {
                    let a0 = a_ptr.add(r * k + k0);
                    let a1 = a_ptr.add((r + 1) * k + k0);
                    let a2 = a_ptr.add((r + 2) * k + k0);
                    let a3 = a_ptr.add((r + 3) * k + k0);

                    let mut p = 0usize;
                    while p < kc {
                        let p_end = (p + 16).min(kc);
                        let mut s0 = _mm256_setzero_ps();
                        let mut s1 = _mm256_setzero_ps();
                        let mut s2 = _mm256_setzero_ps();
                        let mut s3 = _mm256_setzero_ps();
                        let mut d0 = _mm256_setzero_ps();
                        let mut d1 = _mm256_setzero_ps();
                        let mut d2 = _mm256_setzero_ps();
                        let mut d3 = _mm256_setzero_ps();

                        while p + 4 <= p_end {
                            let b0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                bp_ptr.add(p * 8).cast::<__m128i>(),
                            )));
                            s0 = _mm256_fmadd_ps(_mm256_set1_ps(*a0.add(p)), b0, s0);
                            s1 = _mm256_fmadd_ps(_mm256_set1_ps(*a1.add(p)), b0, s1);
                            s2 = _mm256_fmadd_ps(_mm256_set1_ps(*a2.add(p)), b0, s2);
                            s3 = _mm256_fmadd_ps(_mm256_set1_ps(*a3.add(p)), b0, s3);

                            let b1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                bp_ptr.add((p + 1) * 8).cast::<__m128i>(),
                            )));
                            d0 = _mm256_fmadd_ps(_mm256_set1_ps(*a0.add(p + 1)), b1, d0);
                            d1 = _mm256_fmadd_ps(_mm256_set1_ps(*a1.add(p + 1)), b1, d1);
                            d2 = _mm256_fmadd_ps(_mm256_set1_ps(*a2.add(p + 1)), b1, d2);
                            d3 = _mm256_fmadd_ps(_mm256_set1_ps(*a3.add(p + 1)), b1, d3);

                            let b2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                bp_ptr.add((p + 2) * 8).cast::<__m128i>(),
                            )));
                            s0 = _mm256_fmadd_ps(_mm256_set1_ps(*a0.add(p + 2)), b2, s0);
                            s1 = _mm256_fmadd_ps(_mm256_set1_ps(*a1.add(p + 2)), b2, s1);
                            s2 = _mm256_fmadd_ps(_mm256_set1_ps(*a2.add(p + 2)), b2, s2);
                            s3 = _mm256_fmadd_ps(_mm256_set1_ps(*a3.add(p + 2)), b2, s3);

                            let b3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                bp_ptr.add((p + 3) * 8).cast::<__m128i>(),
                            )));
                            d0 = _mm256_fmadd_ps(_mm256_set1_ps(*a0.add(p + 3)), b3, d0);
                            d1 = _mm256_fmadd_ps(_mm256_set1_ps(*a1.add(p + 3)), b3, d1);
                            d2 = _mm256_fmadd_ps(_mm256_set1_ps(*a2.add(p + 3)), b3, d2);
                            d3 = _mm256_fmadd_ps(_mm256_set1_ps(*a3.add(p + 3)), b3, d3);

                            p += 4;
                        }
                        while p < p_end {
                            let bv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                bp_ptr.add(p * 8).cast::<__m128i>(),
                            )));
                            s0 = _mm256_fmadd_ps(_mm256_set1_ps(*a0.add(p)), bv, s0);
                            s1 = _mm256_fmadd_ps(_mm256_set1_ps(*a1.add(p)), bv, s1);
                            s2 = _mm256_fmadd_ps(_mm256_set1_ps(*a2.add(p)), bv, s2);
                            s3 = _mm256_fmadd_ps(_mm256_set1_ps(*a3.add(p)), bv, s3);
                            p += 1;
                        }
                        c0 = _mm256_add_ps(c0, _mm256_add_ps(s0, d0));
                        c1 = _mm256_add_ps(c1, _mm256_add_ps(s1, d1));
                        c2 = _mm256_add_ps(c2, _mm256_add_ps(s2, d2));
                        c3 = _mm256_add_ps(c3, _mm256_add_ps(s3, d3));
                    }

                    if ncols == 8 {
                        if !first_k {
                            c0 = _mm256_add_ps(c0, _mm256_loadu_ps(out_ptr.add(r * n + col)));
                            c1 = _mm256_add_ps(c1, _mm256_loadu_ps(out_ptr.add((r + 1) * n + col)));
                            c2 = _mm256_add_ps(c2, _mm256_loadu_ps(out_ptr.add((r + 2) * n + col)));
                            c3 = _mm256_add_ps(c3, _mm256_loadu_ps(out_ptr.add((r + 3) * n + col)));
                        }
                        if last_k {
                            let vs = _mm256_loadu_ps(scales.as_ptr().add(col));
                            if let Some(b) = bias {
                                let vb = _mm256_loadu_ps(b.as_ptr().add(col));
                                c0 = _mm256_fmadd_ps(c0, vs, vb);
                                c1 = _mm256_fmadd_ps(c1, vs, vb);
                                c2 = _mm256_fmadd_ps(c2, vs, vb);
                                c3 = _mm256_fmadd_ps(c3, vs, vb);
                            } else {
                                c0 = _mm256_mul_ps(c0, vs);
                                c1 = _mm256_mul_ps(c1, vs);
                                c2 = _mm256_mul_ps(c2, vs);
                                c3 = _mm256_mul_ps(c3, vs);
                            }
                        }
                        _mm256_storeu_ps(out_ptr.add(r * n + col), c0);
                        _mm256_storeu_ps(out_ptr.add((r + 1) * n + col), c1);
                        _mm256_storeu_ps(out_ptr.add((r + 2) * n + col), c2);
                        _mm256_storeu_ps(out_ptr.add((r + 3) * n + col), c3);
                    } else {
                        let mut tmp = [[0.0f32; 8]; 4];
                        _mm256_storeu_ps(tmp[0].as_mut_ptr(), c0);
                        _mm256_storeu_ps(tmp[1].as_mut_ptr(), c1);
                        _mm256_storeu_ps(tmp[2].as_mut_ptr(), c2);
                        _mm256_storeu_ps(tmp[3].as_mut_ptr(), c3);
                        for (rr, row_tmp) in tmp.iter_mut().enumerate() {
                            let out_row = std::slice::from_raw_parts_mut(
                                out_ptr.add((r + rr) * n + col),
                                ncols,
                            );
                            if !first_k {
                                for j in 0..ncols {
                                    row_tmp[j] += out_row[j];
                                }
                            }
                            if last_k {
                                if let Some(b) = bias {
                                    for j in 0..ncols {
                                        row_tmp[j] = row_tmp[j] * scales[col + j] + b[col + j];
                                    }
                                } else {
                                    for j in 0..ncols {
                                        row_tmp[j] *= scales[col + j];
                                    }
                                }
                            }
                            out_row.copy_from_slice(&row_tmp[..ncols]);
                        }
                    }
                }
                r += 4;
            }

            while r < rows {
                let mut c = _mm256_setzero_ps();
                // SAFETY: r < rows and k0 + kc <= k.
                unsafe {
                    let ar = a_ptr.add(r * k + k0);
                    let mut p = 0usize;
                    while p < kc {
                        let p_end = (p + 16).min(kc);
                        let mut s = _mm256_setzero_ps();
                        let mut d = _mm256_setzero_ps();
                        while p + 4 <= p_end {
                            s = _mm256_fmadd_ps(
                                _mm256_set1_ps(*ar.add(p)),
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                    bp_ptr.add(p * 8).cast::<__m128i>(),
                                ))),
                                s,
                            );
                            d = _mm256_fmadd_ps(
                                _mm256_set1_ps(*ar.add(p + 1)),
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                    bp_ptr.add((p + 1) * 8).cast::<__m128i>(),
                                ))),
                                d,
                            );
                            s = _mm256_fmadd_ps(
                                _mm256_set1_ps(*ar.add(p + 2)),
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                    bp_ptr.add((p + 2) * 8).cast::<__m128i>(),
                                ))),
                                s,
                            );
                            d = _mm256_fmadd_ps(
                                _mm256_set1_ps(*ar.add(p + 3)),
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                    bp_ptr.add((p + 3) * 8).cast::<__m128i>(),
                                ))),
                                d,
                            );
                            p += 4;
                        }
                        while p < p_end {
                            s = _mm256_fmadd_ps(
                                _mm256_set1_ps(*ar.add(p)),
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                    bp_ptr.add(p * 8).cast::<__m128i>(),
                                ))),
                                s,
                            );
                            p += 1;
                        }
                        c = _mm256_add_ps(c, _mm256_add_ps(s, d));
                    }

                    if ncols == 8 {
                        if !first_k {
                            c = _mm256_add_ps(c, _mm256_loadu_ps(out_ptr.add(r * n + col)));
                        }
                        if last_k {
                            let vs = _mm256_loadu_ps(scales.as_ptr().add(col));
                            if let Some(b) = bias {
                                c = _mm256_fmadd_ps(c, vs, _mm256_loadu_ps(b.as_ptr().add(col)));
                            } else {
                                c = _mm256_mul_ps(c, vs);
                            }
                        }
                        _mm256_storeu_ps(out_ptr.add(r * n + col), c);
                    } else {
                        let mut tmp = [0.0f32; 8];
                        _mm256_storeu_ps(tmp.as_mut_ptr(), c);
                        let out_row =
                            std::slice::from_raw_parts_mut(out_ptr.add(r * n + col), ncols);
                        if !first_k {
                            for j in 0..ncols {
                                tmp[j] += out_row[j];
                            }
                        }
                        if last_k {
                            if let Some(b) = bias {
                                for j in 0..ncols {
                                    tmp[j] = tmp[j] * scales[col + j] + b[col + j];
                                }
                            } else {
                                for j in 0..ncols {
                                    tmp[j] *= scales[col + j];
                                }
                            }
                        }
                        out_row.copy_from_slice(&tmp[..ncols]);
                    }
                }
                r += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code, clippy::too_many_arguments, clippy::too_many_lines)]
#[target_feature(enable = "sse4.1")]
unsafe fn gemm_block_int8_sse41(
    a: &[f32],
    rows: usize,
    k: usize,
    w_q: &[i8],
    scales: &[f32],
    n: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    use std::arch::x86_64::{
        __m128i, _mm_add_ps, _mm_cvtepi8_epi32, _mm_cvtepi32_ps, _mm_loadl_epi64, _mm_loadu_ps,
        _mm_mul_ps, _mm_set1_ps, _mm_setzero_ps, _mm_srli_si128, _mm_storeu_ps,
    };

    let mut b_pack = [0i8; KC * 8];
    let a_ptr = a.as_ptr();
    let out_ptr = out.as_mut_ptr();

    for k0 in (0..k).step_by(KC) {
        let kc = (k - k0).min(KC);
        let first_k = k0 == 0;
        let last_k = k0 + kc == k;

        for col in (0..n).step_by(8) {
            let ncols = (n - col).min(8);
            // SAFETY: SSE4.1 verified by caller's target_feature.
            unsafe {
                pack_b_panel_i8_sse41(w_q, k, col, ncols, k0, kc, &mut b_pack);
            }
            let bp_ptr = b_pack.as_ptr();

            let mut r = 0usize;
            while r + 4 <= rows {
                let (
                    mut c0_lo,
                    mut c0_hi,
                    mut c1_lo,
                    mut c1_hi,
                    mut c2_lo,
                    mut c2_hi,
                    mut c3_lo,
                    mut c3_hi,
                ) = if first_k {
                    let z = _mm_setzero_ps();
                    (z, z, z, z, z, z, z, z)
                } else if ncols == 8 {
                    // SAFETY: r + 4 <= rows and col + 8 <= n.
                    unsafe {
                        (
                            _mm_loadu_ps(out_ptr.add(r * n + col)),
                            _mm_loadu_ps(out_ptr.add(r * n + col + 4)),
                            _mm_loadu_ps(out_ptr.add((r + 1) * n + col)),
                            _mm_loadu_ps(out_ptr.add((r + 1) * n + col + 4)),
                            _mm_loadu_ps(out_ptr.add((r + 2) * n + col)),
                            _mm_loadu_ps(out_ptr.add((r + 2) * n + col + 4)),
                            _mm_loadu_ps(out_ptr.add((r + 3) * n + col)),
                            _mm_loadu_ps(out_ptr.add((r + 3) * n + col + 4)),
                        )
                    }
                } else {
                    let mut init = [[0.0f32; 8]; 4];
                    // SAFETY: r + 4 <= rows, col + ncols <= n, and each init[rr] has 8 elements.
                    unsafe {
                        for (rr, row_init) in init.iter_mut().enumerate() {
                            let out_row =
                                std::slice::from_raw_parts(out_ptr.add((r + rr) * n + col), ncols);
                            row_init[..ncols].copy_from_slice(out_row);
                        }
                        (
                            _mm_loadu_ps(init[0].as_ptr()),
                            _mm_loadu_ps(init[0].as_ptr().add(4)),
                            _mm_loadu_ps(init[1].as_ptr()),
                            _mm_loadu_ps(init[1].as_ptr().add(4)),
                            _mm_loadu_ps(init[2].as_ptr()),
                            _mm_loadu_ps(init[2].as_ptr().add(4)),
                            _mm_loadu_ps(init[3].as_ptr()),
                            _mm_loadu_ps(init[3].as_ptr().add(4)),
                        )
                    }
                };

                // SAFETY: r + 4 <= rows and k0 + kc <= k.
                unsafe {
                    let a0 = a_ptr.add(r * k + k0);
                    let a1 = a_ptr.add((r + 1) * k + k0);
                    let a2 = a_ptr.add((r + 2) * k + k0);
                    let a3 = a_ptr.add((r + 3) * k + k0);

                    for p in 0..kc {
                        let q = _mm_loadl_epi64(bp_ptr.add(p * 8).cast::<__m128i>());
                        let b_lo = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(q));
                        let b_hi = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128::<4>(q)));

                        let va0 = _mm_set1_ps(*a0.add(p));
                        c0_lo = _mm_add_ps(c0_lo, _mm_mul_ps(va0, b_lo));
                        c0_hi = _mm_add_ps(c0_hi, _mm_mul_ps(va0, b_hi));

                        let va1 = _mm_set1_ps(*a1.add(p));
                        c1_lo = _mm_add_ps(c1_lo, _mm_mul_ps(va1, b_lo));
                        c1_hi = _mm_add_ps(c1_hi, _mm_mul_ps(va1, b_hi));

                        let va2 = _mm_set1_ps(*a2.add(p));
                        c2_lo = _mm_add_ps(c2_lo, _mm_mul_ps(va2, b_lo));
                        c2_hi = _mm_add_ps(c2_hi, _mm_mul_ps(va2, b_hi));

                        let va3 = _mm_set1_ps(*a3.add(p));
                        c3_lo = _mm_add_ps(c3_lo, _mm_mul_ps(va3, b_lo));
                        c3_hi = _mm_add_ps(c3_hi, _mm_mul_ps(va3, b_hi));
                    }

                    if ncols == 8 {
                        if last_k {
                            let slo = _mm_loadu_ps(scales.as_ptr().add(col));
                            let shi = _mm_loadu_ps(scales.as_ptr().add(col + 4));
                            c0_lo = _mm_mul_ps(c0_lo, slo);
                            c0_hi = _mm_mul_ps(c0_hi, shi);
                            c1_lo = _mm_mul_ps(c1_lo, slo);
                            c1_hi = _mm_mul_ps(c1_hi, shi);
                            c2_lo = _mm_mul_ps(c2_lo, slo);
                            c2_hi = _mm_mul_ps(c2_hi, shi);
                            c3_lo = _mm_mul_ps(c3_lo, slo);
                            c3_hi = _mm_mul_ps(c3_hi, shi);
                            if let Some(b) = bias {
                                let blo = _mm_loadu_ps(b.as_ptr().add(col));
                                let bhi = _mm_loadu_ps(b.as_ptr().add(col + 4));
                                c0_lo = _mm_add_ps(c0_lo, blo);
                                c0_hi = _mm_add_ps(c0_hi, bhi);
                                c1_lo = _mm_add_ps(c1_lo, blo);
                                c1_hi = _mm_add_ps(c1_hi, bhi);
                                c2_lo = _mm_add_ps(c2_lo, blo);
                                c2_hi = _mm_add_ps(c2_hi, bhi);
                                c3_lo = _mm_add_ps(c3_lo, blo);
                                c3_hi = _mm_add_ps(c3_hi, bhi);
                            }
                        }
                        _mm_storeu_ps(out_ptr.add(r * n + col), c0_lo);
                        _mm_storeu_ps(out_ptr.add(r * n + col + 4), c0_hi);
                        _mm_storeu_ps(out_ptr.add((r + 1) * n + col), c1_lo);
                        _mm_storeu_ps(out_ptr.add((r + 1) * n + col + 4), c1_hi);
                        _mm_storeu_ps(out_ptr.add((r + 2) * n + col), c2_lo);
                        _mm_storeu_ps(out_ptr.add((r + 2) * n + col + 4), c2_hi);
                        _mm_storeu_ps(out_ptr.add((r + 3) * n + col), c3_lo);
                        _mm_storeu_ps(out_ptr.add((r + 3) * n + col + 4), c3_hi);
                    } else {
                        let mut tmp = [[0.0f32; 8]; 4];
                        _mm_storeu_ps(tmp[0].as_mut_ptr(), c0_lo);
                        _mm_storeu_ps(tmp[0].as_mut_ptr().add(4), c0_hi);
                        _mm_storeu_ps(tmp[1].as_mut_ptr(), c1_lo);
                        _mm_storeu_ps(tmp[1].as_mut_ptr().add(4), c1_hi);
                        _mm_storeu_ps(tmp[2].as_mut_ptr(), c2_lo);
                        _mm_storeu_ps(tmp[2].as_mut_ptr().add(4), c2_hi);
                        _mm_storeu_ps(tmp[3].as_mut_ptr(), c3_lo);
                        _mm_storeu_ps(tmp[3].as_mut_ptr().add(4), c3_hi);
                        if last_k {
                            for row_tmp in &mut tmp {
                                if let Some(b) = bias {
                                    for j in 0..ncols {
                                        row_tmp[j] = row_tmp[j] * scales[col + j] + b[col + j];
                                    }
                                } else {
                                    for j in 0..ncols {
                                        row_tmp[j] *= scales[col + j];
                                    }
                                }
                            }
                        }
                        for (rr, row_tmp) in tmp.iter().enumerate() {
                            std::slice::from_raw_parts_mut(out_ptr.add((r + rr) * n + col), ncols)
                                .copy_from_slice(&row_tmp[..ncols]);
                        }
                    }
                }
                r += 4;
            }

            while r < rows {
                let (mut c_lo, mut c_hi) = if first_k {
                    let z = _mm_setzero_ps();
                    (z, z)
                } else if ncols == 8 {
                    // SAFETY: r < rows and col + 8 <= n.
                    unsafe {
                        (
                            _mm_loadu_ps(out_ptr.add(r * n + col)),
                            _mm_loadu_ps(out_ptr.add(r * n + col + 4)),
                        )
                    }
                } else {
                    let mut init = [0.0f32; 8];
                    // SAFETY: r < rows, col + ncols <= n, and init has 8 elements.
                    unsafe {
                        let out_row = std::slice::from_raw_parts(out_ptr.add(r * n + col), ncols);
                        init[..ncols].copy_from_slice(out_row);
                        (
                            _mm_loadu_ps(init.as_ptr()),
                            _mm_loadu_ps(init.as_ptr().add(4)),
                        )
                    }
                };

                // SAFETY: r < rows and k0 + kc <= k.
                unsafe {
                    let ar = a_ptr.add(r * k + k0);
                    for p in 0..kc {
                        let q = _mm_loadl_epi64(bp_ptr.add(p * 8).cast::<__m128i>());
                        let b_lo = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(q));
                        let b_hi = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128::<4>(q)));
                        let va = _mm_set1_ps(*ar.add(p));
                        c_lo = _mm_add_ps(c_lo, _mm_mul_ps(va, b_lo));
                        c_hi = _mm_add_ps(c_hi, _mm_mul_ps(va, b_hi));
                    }

                    if ncols == 8 {
                        if last_k {
                            c_lo = _mm_mul_ps(c_lo, _mm_loadu_ps(scales.as_ptr().add(col)));
                            c_hi = _mm_mul_ps(c_hi, _mm_loadu_ps(scales.as_ptr().add(col + 4)));
                            if let Some(b) = bias {
                                c_lo = _mm_add_ps(c_lo, _mm_loadu_ps(b.as_ptr().add(col)));
                                c_hi = _mm_add_ps(c_hi, _mm_loadu_ps(b.as_ptr().add(col + 4)));
                            }
                        }
                        _mm_storeu_ps(out_ptr.add(r * n + col), c_lo);
                        _mm_storeu_ps(out_ptr.add(r * n + col + 4), c_hi);
                    } else {
                        let mut tmp = [0.0f32; 8];
                        _mm_storeu_ps(tmp.as_mut_ptr(), c_lo);
                        _mm_storeu_ps(tmp.as_mut_ptr().add(4), c_hi);
                        if last_k {
                            if let Some(b) = bias {
                                for j in 0..ncols {
                                    tmp[j] = tmp[j] * scales[col + j] + b[col + j];
                                }
                            } else {
                                for j in 0..ncols {
                                    tmp[j] *= scales[col + j];
                                }
                            }
                        }
                        std::slice::from_raw_parts_mut(out_ptr.add(r * n + col), ncols)
                            .copy_from_slice(&tmp[..ncols]);
                    }
                }
                r += 1;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code, clippy::too_many_arguments, clippy::too_many_lines)]
#[target_feature(enable = "neon")]
unsafe fn gemm_block_int8_neon(
    a: &[f32],
    rows: usize,
    k: usize,
    w_q: &[i8],
    scales: &[f32],
    n: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    use std::arch::aarch64::{
        vcvtq_f32_s32, vdupq_n_f32, vfmaq_f32, vfmaq_laneq_f32, vget_low_s16, vld1_s8, vld1q_f32,
        vmovl_high_s16, vmovl_s8, vmovl_s16, vmulq_f32, vst1q_f32,
    };

    let mut b_pack = [0i8; KC * 8];
    let a_ptr = a.as_ptr();
    let out_ptr = out.as_mut_ptr();

    for k0 in (0..k).step_by(KC) {
        let kc = (k - k0).min(KC);
        let first_k = k0 == 0;
        let last_k = k0 + kc == k;

        for col in (0..n).step_by(8) {
            let ncols = (n - col).min(8);
            // SAFETY: NEON verified by caller's target_feature.
            unsafe {
                pack_b_panel_i8_neon(w_q, k, col, ncols, k0, kc, &mut b_pack);
            }
            let bp_ptr = b_pack.as_ptr();

            let mut r = 0usize;
            while r + 4 <= rows {
                let (
                    mut c0_lo,
                    mut c0_hi,
                    mut c1_lo,
                    mut c1_hi,
                    mut c2_lo,
                    mut c2_hi,
                    mut c3_lo,
                    mut c3_hi,
                ) = if first_k {
                    let z = vdupq_n_f32(0.0);
                    (z, z, z, z, z, z, z, z)
                } else if ncols == 8 {
                    // SAFETY: r + 4 <= rows and col + 8 <= n.
                    unsafe {
                        (
                            vld1q_f32(out_ptr.add(r * n + col)),
                            vld1q_f32(out_ptr.add(r * n + col + 4)),
                            vld1q_f32(out_ptr.add((r + 1) * n + col)),
                            vld1q_f32(out_ptr.add((r + 1) * n + col + 4)),
                            vld1q_f32(out_ptr.add((r + 2) * n + col)),
                            vld1q_f32(out_ptr.add((r + 2) * n + col + 4)),
                            vld1q_f32(out_ptr.add((r + 3) * n + col)),
                            vld1q_f32(out_ptr.add((r + 3) * n + col + 4)),
                        )
                    }
                } else {
                    let mut init = [[0.0f32; 8]; 4];
                    // SAFETY: r + 4 <= rows, col + ncols <= n, and each init[rr] has 8 elements.
                    unsafe {
                        for (rr, row_init) in init.iter_mut().enumerate() {
                            let out_row =
                                std::slice::from_raw_parts(out_ptr.add((r + rr) * n + col), ncols);
                            row_init[..ncols].copy_from_slice(out_row);
                        }
                        (
                            vld1q_f32(init[0].as_ptr()),
                            vld1q_f32(init[0].as_ptr().add(4)),
                            vld1q_f32(init[1].as_ptr()),
                            vld1q_f32(init[1].as_ptr().add(4)),
                            vld1q_f32(init[2].as_ptr()),
                            vld1q_f32(init[2].as_ptr().add(4)),
                            vld1q_f32(init[3].as_ptr()),
                            vld1q_f32(init[3].as_ptr().add(4)),
                        )
                    }
                };

                // SAFETY: r + 4 <= rows and k0 + kc <= k.
                unsafe {
                    let a0 = a_ptr.add(r * k + k0);
                    let a1 = a_ptr.add((r + 1) * k + k0);
                    let a2 = a_ptr.add((r + 2) * k + k0);
                    let a3 = a_ptr.add((r + 3) * k + k0);

                    let mut p = 0usize;
                    while p + 4 <= kc {
                        let va0 = vld1q_f32(a0.add(p));
                        let va1 = vld1q_f32(a1.add(p));
                        let va2 = vld1q_f32(a2.add(p));
                        let va3 = vld1q_f32(a3.add(p));

                        macro_rules! step_lane {
                            ($off:expr, $lane:literal) => {
                                let q16 = vmovl_s8(vld1_s8(bp_ptr.add((p + $off) * 8)));
                                let b_lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
                                let b_hi = vcvtq_f32_s32(vmovl_high_s16(q16));
                                c0_lo = vfmaq_laneq_f32::<$lane>(c0_lo, b_lo, va0);
                                c0_hi = vfmaq_laneq_f32::<$lane>(c0_hi, b_hi, va0);
                                c1_lo = vfmaq_laneq_f32::<$lane>(c1_lo, b_lo, va1);
                                c1_hi = vfmaq_laneq_f32::<$lane>(c1_hi, b_hi, va1);
                                c2_lo = vfmaq_laneq_f32::<$lane>(c2_lo, b_lo, va2);
                                c2_hi = vfmaq_laneq_f32::<$lane>(c2_hi, b_hi, va2);
                                c3_lo = vfmaq_laneq_f32::<$lane>(c3_lo, b_lo, va3);
                                c3_hi = vfmaq_laneq_f32::<$lane>(c3_hi, b_hi, va3);
                            };
                        }
                        step_lane!(0, 0);
                        step_lane!(1, 1);
                        step_lane!(2, 2);
                        step_lane!(3, 3);

                        p += 4;
                    }
                    while p < kc {
                        let q16 = vmovl_s8(vld1_s8(bp_ptr.add(p * 8)));
                        let b_lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
                        let b_hi = vcvtq_f32_s32(vmovl_high_s16(q16));

                        let va0 = vdupq_n_f32(*a0.add(p));
                        c0_lo = vfmaq_f32(c0_lo, b_lo, va0);
                        c0_hi = vfmaq_f32(c0_hi, b_hi, va0);

                        let va1 = vdupq_n_f32(*a1.add(p));
                        c1_lo = vfmaq_f32(c1_lo, b_lo, va1);
                        c1_hi = vfmaq_f32(c1_hi, b_hi, va1);

                        let va2 = vdupq_n_f32(*a2.add(p));
                        c2_lo = vfmaq_f32(c2_lo, b_lo, va2);
                        c2_hi = vfmaq_f32(c2_hi, b_hi, va2);

                        let va3 = vdupq_n_f32(*a3.add(p));
                        c3_lo = vfmaq_f32(c3_lo, b_lo, va3);
                        c3_hi = vfmaq_f32(c3_hi, b_hi, va3);

                        p += 1;
                    }

                    if ncols == 8 {
                        if last_k {
                            let slo = vld1q_f32(scales.as_ptr().add(col));
                            let shi = vld1q_f32(scales.as_ptr().add(col + 4));
                            if let Some(b) = bias {
                                let blo = vld1q_f32(b.as_ptr().add(col));
                                let bhi = vld1q_f32(b.as_ptr().add(col + 4));
                                c0_lo = vfmaq_f32(blo, c0_lo, slo);
                                c0_hi = vfmaq_f32(bhi, c0_hi, shi);
                                c1_lo = vfmaq_f32(blo, c1_lo, slo);
                                c1_hi = vfmaq_f32(bhi, c1_hi, shi);
                                c2_lo = vfmaq_f32(blo, c2_lo, slo);
                                c2_hi = vfmaq_f32(bhi, c2_hi, shi);
                                c3_lo = vfmaq_f32(blo, c3_lo, slo);
                                c3_hi = vfmaq_f32(bhi, c3_hi, shi);
                            } else {
                                c0_lo = vmulq_f32(c0_lo, slo);
                                c0_hi = vmulq_f32(c0_hi, shi);
                                c1_lo = vmulq_f32(c1_lo, slo);
                                c1_hi = vmulq_f32(c1_hi, shi);
                                c2_lo = vmulq_f32(c2_lo, slo);
                                c2_hi = vmulq_f32(c2_hi, shi);
                                c3_lo = vmulq_f32(c3_lo, slo);
                                c3_hi = vmulq_f32(c3_hi, shi);
                            }
                        }
                        vst1q_f32(out_ptr.add(r * n + col), c0_lo);
                        vst1q_f32(out_ptr.add(r * n + col + 4), c0_hi);
                        vst1q_f32(out_ptr.add((r + 1) * n + col), c1_lo);
                        vst1q_f32(out_ptr.add((r + 1) * n + col + 4), c1_hi);
                        vst1q_f32(out_ptr.add((r + 2) * n + col), c2_lo);
                        vst1q_f32(out_ptr.add((r + 2) * n + col + 4), c2_hi);
                        vst1q_f32(out_ptr.add((r + 3) * n + col), c3_lo);
                        vst1q_f32(out_ptr.add((r + 3) * n + col + 4), c3_hi);
                    } else {
                        let mut tmp = [[0.0f32; 8]; 4];
                        vst1q_f32(tmp[0].as_mut_ptr(), c0_lo);
                        vst1q_f32(tmp[0].as_mut_ptr().add(4), c0_hi);
                        vst1q_f32(tmp[1].as_mut_ptr(), c1_lo);
                        vst1q_f32(tmp[1].as_mut_ptr().add(4), c1_hi);
                        vst1q_f32(tmp[2].as_mut_ptr(), c2_lo);
                        vst1q_f32(tmp[2].as_mut_ptr().add(4), c2_hi);
                        vst1q_f32(tmp[3].as_mut_ptr(), c3_lo);
                        vst1q_f32(tmp[3].as_mut_ptr().add(4), c3_hi);
                        if last_k {
                            for row_tmp in &mut tmp {
                                if let Some(b) = bias {
                                    for j in 0..ncols {
                                        row_tmp[j] = row_tmp[j] * scales[col + j] + b[col + j];
                                    }
                                } else {
                                    for j in 0..ncols {
                                        row_tmp[j] *= scales[col + j];
                                    }
                                }
                            }
                        }
                        for (rr, row_tmp) in tmp.iter().enumerate() {
                            std::slice::from_raw_parts_mut(out_ptr.add((r + rr) * n + col), ncols)
                                .copy_from_slice(&row_tmp[..ncols]);
                        }
                    }
                }
                r += 4;
            }

            while r < rows {
                let (mut c_lo, mut c_hi) = if first_k {
                    let z = vdupq_n_f32(0.0);
                    (z, z)
                } else if ncols == 8 {
                    // SAFETY: r < rows and col + 8 <= n.
                    unsafe {
                        (
                            vld1q_f32(out_ptr.add(r * n + col)),
                            vld1q_f32(out_ptr.add(r * n + col + 4)),
                        )
                    }
                } else {
                    let mut init = [0.0f32; 8];
                    // SAFETY: r < rows, col + ncols <= n, and init has 8 elements.
                    unsafe {
                        let out_row = std::slice::from_raw_parts(out_ptr.add(r * n + col), ncols);
                        init[..ncols].copy_from_slice(out_row);
                        (vld1q_f32(init.as_ptr()), vld1q_f32(init.as_ptr().add(4)))
                    }
                };

                // SAFETY: r < rows and k0 + kc <= k.
                unsafe {
                    let ar = a_ptr.add(r * k + k0);
                    let mut p = 0usize;
                    while p + 4 <= kc {
                        let va = vld1q_f32(ar.add(p));
                        macro_rules! step_lane_1r {
                            ($off:expr, $lane:literal) => {
                                let q16 = vmovl_s8(vld1_s8(bp_ptr.add((p + $off) * 8)));
                                let b_lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
                                let b_hi = vcvtq_f32_s32(vmovl_high_s16(q16));
                                c_lo = vfmaq_laneq_f32::<$lane>(c_lo, b_lo, va);
                                c_hi = vfmaq_laneq_f32::<$lane>(c_hi, b_hi, va);
                            };
                        }
                        step_lane_1r!(0, 0);
                        step_lane_1r!(1, 1);
                        step_lane_1r!(2, 2);
                        step_lane_1r!(3, 3);
                        p += 4;
                    }
                    while p < kc {
                        let q16 = vmovl_s8(vld1_s8(bp_ptr.add(p * 8)));
                        let b_lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
                        let b_hi = vcvtq_f32_s32(vmovl_high_s16(q16));
                        let va = vdupq_n_f32(*ar.add(p));
                        c_lo = vfmaq_f32(c_lo, b_lo, va);
                        c_hi = vfmaq_f32(c_hi, b_hi, va);
                        p += 1;
                    }

                    if ncols == 8 {
                        if last_k {
                            let slo = vld1q_f32(scales.as_ptr().add(col));
                            let shi = vld1q_f32(scales.as_ptr().add(col + 4));
                            if let Some(b) = bias {
                                c_lo = vfmaq_f32(vld1q_f32(b.as_ptr().add(col)), c_lo, slo);
                                c_hi = vfmaq_f32(vld1q_f32(b.as_ptr().add(col + 4)), c_hi, shi);
                            } else {
                                c_lo = vmulq_f32(c_lo, slo);
                                c_hi = vmulq_f32(c_hi, shi);
                            }
                        }
                        vst1q_f32(out_ptr.add(r * n + col), c_lo);
                        vst1q_f32(out_ptr.add(r * n + col + 4), c_hi);
                    } else {
                        let mut tmp = [0.0f32; 8];
                        vst1q_f32(tmp.as_mut_ptr(), c_lo);
                        vst1q_f32(tmp.as_mut_ptr().add(4), c_hi);
                        if last_k {
                            if let Some(b) = bias {
                                for j in 0..ncols {
                                    tmp[j] = tmp[j] * scales[col + j] + b[col + j];
                                }
                            } else {
                                for j in 0..ncols {
                                    tmp[j] *= scales[col + j];
                                }
                            }
                        }
                        std::slice::from_raw_parts_mut(out_ptr.add(r * n + col), ncols)
                            .copy_from_slice(&tmp[..ncols]);
                    }
                }
                r += 1;
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn dispatch_gemm_block_int8(
    backend: SimdBackend,
    a: &[f32],
    rows: usize,
    k: usize,
    w_q: &[i8],
    scales: &[f32],
    n: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    match backend {
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx2Fma => {
            #[allow(unsafe_code)]
            // SAFETY: AVX2+FMA verified by SimdBackend::detect().
            unsafe {
                gemm_block_int8_avx2(a, rows, k, w_q, scales, n, bias, out);
            }
        }
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Sse41 => {
            #[allow(unsafe_code)]
            // SAFETY: SSE4.1 verified by SimdBackend::detect().
            unsafe {
                gemm_block_int8_sse41(a, rows, k, w_q, scales, n, bias, out);
            }
        }
        #[cfg(target_arch = "aarch64")]
        SimdBackend::Neon => {
            #[allow(unsafe_code)]
            // SAFETY: NEON verified by SimdBackend::detect().
            unsafe {
                gemm_block_int8_neon(a, rows, k, w_q, scales, n, bias, out);
            }
        }
        SimdBackend::Scalar => {
            gemm_block_int8_scalar(a, rows, k, w_q, scales, n, bias, out);
        }
    }
}

/// 4x8 register-tiled INT8 weight-only GEMM using an explicit SIMD backend.
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_batch_int8_into_with_backend(
    backend: SimdBackend,
    a: &[f32],
    m: usize,
    k: usize,
    w_q: &[i8],
    scales: &[f32],
    n: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    if m == 0 || n == 0 {
        return;
    }
    let out = &mut out[..m * n];
    if k == 0 {
        if let Some(b) = bias {
            for row in out.chunks_mut(n) {
                row.copy_from_slice(&b[..n]);
            }
        } else {
            out.fill(0.0);
        }
        return;
    }
    debug_assert!(a.len() >= m * k);
    debug_assert!(w_q.len() >= n * k);
    debug_assert!(scales.len() >= n);

    if m == 1 {
        matvec_int8_with_backend(backend, w_q, scales, bias, &a[..k], out);
        return;
    }

    let ops = m.saturating_mul(n).saturating_mul(k);
    if ops >= PAR_GEMM_OPS_THRESHOLD && m >= PAR_GEMM_MIN_ROWS {
        let n_threads = rayon::current_num_threads().max(1);
        let target_chunks = n_threads.min(m / 4).max(1);
        let chunk_rows = (m.div_ceil(target_chunks) + 3) & !3;

        out.par_chunks_mut(chunk_rows * n)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let row_start = chunk_idx * chunk_rows;
                let rows = out_chunk.len() / n;
                let a_chunk = &a[row_start * k..(row_start + rows) * k];
                dispatch_gemm_block_int8(
                    backend, a_chunk, rows, k, w_q, scales, n, bias, out_chunk,
                );
            });
    } else {
        dispatch_gemm_block_int8(backend, a, m, k, w_q, scales, n, bias, out);
    }
}

/// Runtime-dispatched symmetric per-output-channel INT8 weight-only batched GEMM:
/// `out[M, N] = (a[M, K] * w_q[N, K]^T) * scales[N] + bias[N]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_batch_int8_into(
    a: &[f32],
    m: usize,
    k: usize,
    w_q: &[i8],
    scales: &[f32],
    n: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    linear_batch_int8_into_with_backend(SimdBackend::detect(), a, m, k, w_q, scales, n, bias, out);
}

// ============================================================================
// INT8 Weight-Only Conv1d: Interior Microkernels (stride == 1)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn kernel_4ch_interior_i8_scalar(
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[i8],
    w1: &[i8],
    w2: &[i8],
    w3: &[i8],
    s0: f32,
    s1: f32,
    s2: f32,
    s3: f32,
    b0: f32,
    b1: f32,
    b2: f32,
    b3: f32,
    kernel_size: usize,
    padding: usize,
    dilation: usize,
    t_start: usize,
    len: usize,
    out0: &mut [f32],
    out1: &mut [f32],
    out2: &mut [f32],
    out3: &mut [f32],
) {
    let in_base = t_start - padding;
    let mut j = 0usize;
    while j + 4 <= len {
        let mut a0 = [0.0f32; 4];
        let mut a1 = [0.0f32; 4];
        let mut a2 = [0.0f32; 4];
        let mut a3 = [0.0f32; 4];
        for k in 0..kernel_size {
            let k_off = k * dilation;
            let mut w_off = k;
            for ci in 0..c_in {
                let x_idx = ci * t_in + in_base + j + k_off;
                let x0 = input[x_idx];
                let x1 = input[x_idx + 1];
                let x2 = input[x_idx + 2];
                let x3 = input[x_idx + 3];
                let kw0 = f32::from(w0[w_off]);
                let kw1 = f32::from(w1[w_off]);
                let kw2 = f32::from(w2[w_off]);
                let kw3 = f32::from(w3[w_off]);
                a0[0] += kw0 * x0;
                a0[1] += kw0 * x1;
                a0[2] += kw0 * x2;
                a0[3] += kw0 * x3;
                a1[0] += kw1 * x0;
                a1[1] += kw1 * x1;
                a1[2] += kw1 * x2;
                a1[3] += kw1 * x3;
                a2[0] += kw2 * x0;
                a2[1] += kw2 * x1;
                a2[2] += kw2 * x2;
                a2[3] += kw2 * x3;
                a3[0] += kw3 * x0;
                a3[1] += kw3 * x1;
                a3[2] += kw3 * x2;
                a3[3] += kw3 * x3;
                w_off += kernel_size;
            }
        }
        for t in 0..4 {
            out0[j + t] = a0[t] * s0 + b0;
            out1[j + t] = a1[t] * s1 + b1;
            out2[j + t] = a2[t] * s2 + b2;
            out3[j + t] = a3[t] * s3 + b3;
        }
        j += 4;
    }
    while j < len {
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        for k in 0..kernel_size {
            let k_off = k * dilation;
            let mut w_off = k;
            for ci in 0..c_in {
                let x = input[ci * t_in + in_base + j + k_off];
                a0 += f32::from(w0[w_off]) * x;
                a1 += f32::from(w1[w_off]) * x;
                a2 += f32::from(w2[w_off]) * x;
                a3 += f32::from(w3[w_off]) * x;
                w_off += kernel_size;
            }
        }
        out0[j] = a0 * s0 + b0;
        out1[j] = a1 * s1 + b1;
        out2[j] = a2 * s2 + b2;
        out3[j] = a3 * s3 + b3;
        j += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn kernel_1ch_interior_i8_scalar(
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[i8],
    s0: f32,
    b0: f32,
    kernel_size: usize,
    padding: usize,
    dilation: usize,
    t_start: usize,
    len: usize,
    out0: &mut [f32],
) {
    let in_base = t_start - padding;
    let mut j = 0usize;
    while j + 4 <= len {
        let mut a0 = [0.0f32; 4];
        for k in 0..kernel_size {
            let k_off = k * dilation;
            let mut w_off = k;
            for ci in 0..c_in {
                let x_idx = ci * t_in + in_base + j + k_off;
                let kw0 = f32::from(w0[w_off]);
                a0[0] += kw0 * input[x_idx];
                a0[1] += kw0 * input[x_idx + 1];
                a0[2] += kw0 * input[x_idx + 2];
                a0[3] += kw0 * input[x_idx + 3];
                w_off += kernel_size;
            }
        }
        for t in 0..4 {
            out0[j + t] = a0[t] * s0 + b0;
        }
        j += 4;
    }
    while j < len {
        let mut a0 = 0.0f32;
        for k in 0..kernel_size {
            let k_off = k * dilation;
            let mut w_off = k;
            for ci in 0..c_in {
                a0 += f32::from(w0[w_off]) * input[ci * t_in + in_base + j + k_off];
                w_off += kernel_size;
            }
        }
        out0[j] = a0 * s0 + b0;
        j += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code, clippy::too_many_arguments, clippy::too_many_lines)]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn kernel_4ch_interior_i8_avx2(
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[i8],
    w1: &[i8],
    w2: &[i8],
    w3: &[i8],
    s0: f32,
    s1: f32,
    s2: f32,
    s3: f32,
    b0: f32,
    b1: f32,
    b2: f32,
    b3: f32,
    kernel_size: usize,
    padding: usize,
    dilation: usize,
    t_start: usize,
    len: usize,
    out0: &mut [f32],
    out1: &mut [f32],
    out2: &mut [f32],
    out3: &mut [f32],
) {
    use std::arch::x86_64::{
        _mm_fmadd_ps, _mm_loadu_ps, _mm_set1_ps, _mm_setzero_ps, _mm_storeu_ps, _mm256_fmadd_ps,
        _mm256_loadu_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };

    let in_base = t_start - padding;
    let in_ptr = input.as_ptr();
    let w0_ptr = w0.as_ptr();
    let w1_ptr = w1.as_ptr();
    let w2_ptr = w2.as_ptr();
    let w3_ptr = w3.as_ptr();
    let o0_ptr = out0.as_mut_ptr();
    let o1_ptr = out1.as_mut_ptr();
    let o2_ptr = out2.as_mut_ptr();
    let o3_ptr = out3.as_mut_ptr();

    let vs0 = _mm256_set1_ps(s0);
    let vs1 = _mm256_set1_ps(s1);
    let vs2 = _mm256_set1_ps(s2);
    let vs3 = _mm256_set1_ps(s3);
    let vb0 = _mm256_set1_ps(b0);
    let vb1 = _mm256_set1_ps(b1);
    let vb2 = _mm256_set1_ps(b2);
    let vb3 = _mm256_set1_ps(b3);

    let mut j = 0usize;
    while j + 16 <= len {
        let mut acc00 = _mm256_setzero_ps();
        let mut acc01 = _mm256_setzero_ps();
        let mut acc10 = _mm256_setzero_ps();
        let mut acc11 = _mm256_setzero_ps();
        let mut acc20 = _mm256_setzero_ps();
        let mut acc21 = _mm256_setzero_ps();
        let mut acc30 = _mm256_setzero_ps();
        let mut acc31 = _mm256_setzero_ps();

        // SAFETY: Caller guarantees interior bounds for `j + 16 <= len`.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let x0 = _mm256_loadu_ps(x_ptr);
                    let x1 = _mm256_loadu_ps(x_ptr.add(8));

                    let vw0 = _mm256_set1_ps(f32::from(*w0_ptr.add(w_off)));
                    acc00 = _mm256_fmadd_ps(vw0, x0, acc00);
                    acc01 = _mm256_fmadd_ps(vw0, x1, acc01);

                    let vw1 = _mm256_set1_ps(f32::from(*w1_ptr.add(w_off)));
                    acc10 = _mm256_fmadd_ps(vw1, x0, acc10);
                    acc11 = _mm256_fmadd_ps(vw1, x1, acc11);

                    let vw2 = _mm256_set1_ps(f32::from(*w2_ptr.add(w_off)));
                    acc20 = _mm256_fmadd_ps(vw2, x0, acc20);
                    acc21 = _mm256_fmadd_ps(vw2, x1, acc21);

                    let vw3 = _mm256_set1_ps(f32::from(*w3_ptr.add(w_off)));
                    acc30 = _mm256_fmadd_ps(vw3, x0, acc30);
                    acc31 = _mm256_fmadd_ps(vw3, x1, acc31);

                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            _mm256_storeu_ps(o0_ptr.add(j), _mm256_fmadd_ps(acc00, vs0, vb0));
            _mm256_storeu_ps(o0_ptr.add(j + 8), _mm256_fmadd_ps(acc01, vs0, vb0));
            _mm256_storeu_ps(o1_ptr.add(j), _mm256_fmadd_ps(acc10, vs1, vb1));
            _mm256_storeu_ps(o1_ptr.add(j + 8), _mm256_fmadd_ps(acc11, vs1, vb1));
            _mm256_storeu_ps(o2_ptr.add(j), _mm256_fmadd_ps(acc20, vs2, vb2));
            _mm256_storeu_ps(o2_ptr.add(j + 8), _mm256_fmadd_ps(acc21, vs2, vb2));
            _mm256_storeu_ps(o3_ptr.add(j), _mm256_fmadd_ps(acc30, vs3, vb3));
            _mm256_storeu_ps(o3_ptr.add(j + 8), _mm256_fmadd_ps(acc31, vs3, vb3));
        }
        j += 16;
    }

    if j + 8 <= len {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        // SAFETY: `j + 8 <= len` and interior bounds hold.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let x0 = _mm256_loadu_ps(x_ptr);
                    acc0 = _mm256_fmadd_ps(_mm256_set1_ps(f32::from(*w0_ptr.add(w_off))), x0, acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_set1_ps(f32::from(*w1_ptr.add(w_off))), x0, acc1);
                    acc2 = _mm256_fmadd_ps(_mm256_set1_ps(f32::from(*w2_ptr.add(w_off))), x0, acc2);
                    acc3 = _mm256_fmadd_ps(_mm256_set1_ps(f32::from(*w3_ptr.add(w_off))), x0, acc3);
                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            _mm256_storeu_ps(o0_ptr.add(j), _mm256_fmadd_ps(acc0, vs0, vb0));
            _mm256_storeu_ps(o1_ptr.add(j), _mm256_fmadd_ps(acc1, vs1, vb1));
            _mm256_storeu_ps(o2_ptr.add(j), _mm256_fmadd_ps(acc2, vs2, vb2));
            _mm256_storeu_ps(o3_ptr.add(j), _mm256_fmadd_ps(acc3, vs3, vb3));
        }
        j += 8;
    }

    if j + 4 <= len {
        let mut acc0 = _mm_setzero_ps();
        let mut acc1 = _mm_setzero_ps();
        let mut acc2 = _mm_setzero_ps();
        let mut acc3 = _mm_setzero_ps();
        // SAFETY: `j + 4 <= len` and interior bounds hold.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let x0 = _mm_loadu_ps(x_ptr);
                    acc0 = _mm_fmadd_ps(_mm_set1_ps(f32::from(*w0_ptr.add(w_off))), x0, acc0);
                    acc1 = _mm_fmadd_ps(_mm_set1_ps(f32::from(*w1_ptr.add(w_off))), x0, acc1);
                    acc2 = _mm_fmadd_ps(_mm_set1_ps(f32::from(*w2_ptr.add(w_off))), x0, acc2);
                    acc3 = _mm_fmadd_ps(_mm_set1_ps(f32::from(*w3_ptr.add(w_off))), x0, acc3);
                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            _mm_storeu_ps(
                o0_ptr.add(j),
                _mm_fmadd_ps(acc0, _mm_set1_ps(s0), _mm_set1_ps(b0)),
            );
            _mm_storeu_ps(
                o1_ptr.add(j),
                _mm_fmadd_ps(acc1, _mm_set1_ps(s1), _mm_set1_ps(b1)),
            );
            _mm_storeu_ps(
                o2_ptr.add(j),
                _mm_fmadd_ps(acc2, _mm_set1_ps(s2), _mm_set1_ps(b2)),
            );
            _mm_storeu_ps(
                o3_ptr.add(j),
                _mm_fmadd_ps(acc3, _mm_set1_ps(s3), _mm_set1_ps(b3)),
            );
        }
        j += 4;
    }

    if j < len {
        kernel_4ch_interior_i8_scalar(
            input,
            c_in,
            t_in,
            w0,
            w1,
            w2,
            w3,
            s0,
            s1,
            s2,
            s3,
            b0,
            b1,
            b2,
            b3,
            kernel_size,
            padding,
            dilation,
            t_start + j,
            len - j,
            &mut out0[j..],
            &mut out1[j..],
            &mut out2[j..],
            &mut out3[j..],
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code, clippy::too_many_arguments)]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn kernel_1ch_interior_i8_avx2(
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[i8],
    s0: f32,
    b0: f32,
    kernel_size: usize,
    padding: usize,
    dilation: usize,
    t_start: usize,
    len: usize,
    out0: &mut [f32],
) {
    use std::arch::x86_64::{
        _mm_fmadd_ps, _mm_loadu_ps, _mm_set1_ps, _mm_setzero_ps, _mm_storeu_ps, _mm256_fmadd_ps,
        _mm256_loadu_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };

    let in_base = t_start - padding;
    let in_ptr = input.as_ptr();
    let w0_ptr = w0.as_ptr();
    let o0_ptr = out0.as_mut_ptr();
    let vs0 = _mm256_set1_ps(s0);
    let vb0 = _mm256_set1_ps(b0);

    let mut j = 0usize;
    while j + 16 <= len {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        // SAFETY: `j + 16 <= len` and interior bounds hold.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let vw = _mm256_set1_ps(f32::from(*w0_ptr.add(w_off)));
                    acc0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x_ptr), acc0);
                    acc1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x_ptr.add(8)), acc1);
                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            _mm256_storeu_ps(o0_ptr.add(j), _mm256_fmadd_ps(acc0, vs0, vb0));
            _mm256_storeu_ps(o0_ptr.add(j + 8), _mm256_fmadd_ps(acc1, vs0, vb0));
        }
        j += 16;
    }
    if j + 8 <= len {
        let mut acc0 = _mm256_setzero_ps();
        // SAFETY: `j + 8 <= len` and interior bounds hold.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let vw = _mm256_set1_ps(f32::from(*w0_ptr.add(w_off)));
                    acc0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x_ptr), acc0);
                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            _mm256_storeu_ps(o0_ptr.add(j), _mm256_fmadd_ps(acc0, vs0, vb0));
        }
        j += 8;
    }
    if j + 4 <= len {
        let mut acc0 = _mm_setzero_ps();
        // SAFETY: `j + 4 <= len` and interior bounds hold.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let vw = _mm_set1_ps(f32::from(*w0_ptr.add(w_off)));
                    acc0 = _mm_fmadd_ps(vw, _mm_loadu_ps(x_ptr), acc0);
                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            _mm_storeu_ps(
                o0_ptr.add(j),
                _mm_fmadd_ps(acc0, _mm_set1_ps(s0), _mm_set1_ps(b0)),
            );
        }
        j += 4;
    }
    if j < len {
        kernel_1ch_interior_i8_scalar(
            input,
            c_in,
            t_in,
            w0,
            s0,
            b0,
            kernel_size,
            padding,
            dilation,
            t_start + j,
            len - j,
            &mut out0[j..],
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code, clippy::too_many_arguments, clippy::too_many_lines)]
#[target_feature(enable = "sse4.1")]
unsafe fn kernel_4ch_interior_i8_sse41(
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[i8],
    w1: &[i8],
    w2: &[i8],
    w3: &[i8],
    s0: f32,
    s1: f32,
    s2: f32,
    s3: f32,
    b0: f32,
    b1: f32,
    b2: f32,
    b3: f32,
    kernel_size: usize,
    padding: usize,
    dilation: usize,
    t_start: usize,
    len: usize,
    out0: &mut [f32],
    out1: &mut [f32],
    out2: &mut [f32],
    out3: &mut [f32],
) {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_loadu_ps, _mm_mul_ps, _mm_set1_ps, _mm_setzero_ps, _mm_storeu_ps,
    };

    let in_base = t_start - padding;
    let in_ptr = input.as_ptr();
    let w0_ptr = w0.as_ptr();
    let w1_ptr = w1.as_ptr();
    let w2_ptr = w2.as_ptr();
    let w3_ptr = w3.as_ptr();
    let o0_ptr = out0.as_mut_ptr();
    let o1_ptr = out1.as_mut_ptr();
    let o2_ptr = out2.as_mut_ptr();
    let o3_ptr = out3.as_mut_ptr();

    let vs0 = _mm_set1_ps(s0);
    let vs1 = _mm_set1_ps(s1);
    let vs2 = _mm_set1_ps(s2);
    let vs3 = _mm_set1_ps(s3);
    let vb0 = _mm_set1_ps(b0);
    let vb1 = _mm_set1_ps(b1);
    let vb2 = _mm_set1_ps(b2);
    let vb3 = _mm_set1_ps(b3);

    let mut j = 0usize;
    while j + 8 <= len {
        let mut acc00 = _mm_setzero_ps();
        let mut acc01 = _mm_setzero_ps();
        let mut acc10 = _mm_setzero_ps();
        let mut acc11 = _mm_setzero_ps();
        let mut acc20 = _mm_setzero_ps();
        let mut acc21 = _mm_setzero_ps();
        let mut acc30 = _mm_setzero_ps();
        let mut acc31 = _mm_setzero_ps();

        // SAFETY: `j + 8 <= len` and interior bounds hold.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let x0 = _mm_loadu_ps(x_ptr);
                    let x1 = _mm_loadu_ps(x_ptr.add(4));

                    let vw0 = _mm_set1_ps(f32::from(*w0_ptr.add(w_off)));
                    acc00 = _mm_add_ps(acc00, _mm_mul_ps(vw0, x0));
                    acc01 = _mm_add_ps(acc01, _mm_mul_ps(vw0, x1));

                    let vw1 = _mm_set1_ps(f32::from(*w1_ptr.add(w_off)));
                    acc10 = _mm_add_ps(acc10, _mm_mul_ps(vw1, x0));
                    acc11 = _mm_add_ps(acc11, _mm_mul_ps(vw1, x1));

                    let vw2 = _mm_set1_ps(f32::from(*w2_ptr.add(w_off)));
                    acc20 = _mm_add_ps(acc20, _mm_mul_ps(vw2, x0));
                    acc21 = _mm_add_ps(acc21, _mm_mul_ps(vw2, x1));

                    let vw3 = _mm_set1_ps(f32::from(*w3_ptr.add(w_off)));
                    acc30 = _mm_add_ps(acc30, _mm_mul_ps(vw3, x0));
                    acc31 = _mm_add_ps(acc31, _mm_mul_ps(vw3, x1));

                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            _mm_storeu_ps(o0_ptr.add(j), _mm_add_ps(_mm_mul_ps(acc00, vs0), vb0));
            _mm_storeu_ps(o0_ptr.add(j + 4), _mm_add_ps(_mm_mul_ps(acc01, vs0), vb0));
            _mm_storeu_ps(o1_ptr.add(j), _mm_add_ps(_mm_mul_ps(acc10, vs1), vb1));
            _mm_storeu_ps(o1_ptr.add(j + 4), _mm_add_ps(_mm_mul_ps(acc11, vs1), vb1));
            _mm_storeu_ps(o2_ptr.add(j), _mm_add_ps(_mm_mul_ps(acc20, vs2), vb2));
            _mm_storeu_ps(o2_ptr.add(j + 4), _mm_add_ps(_mm_mul_ps(acc21, vs2), vb2));
            _mm_storeu_ps(o3_ptr.add(j), _mm_add_ps(_mm_mul_ps(acc30, vs3), vb3));
            _mm_storeu_ps(o3_ptr.add(j + 4), _mm_add_ps(_mm_mul_ps(acc31, vs3), vb3));
        }
        j += 8;
    }

    if j + 4 <= len {
        let mut acc0 = _mm_setzero_ps();
        let mut acc1 = _mm_setzero_ps();
        let mut acc2 = _mm_setzero_ps();
        let mut acc3 = _mm_setzero_ps();
        // SAFETY: `j + 4 <= len` and interior bounds hold.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let x0 = _mm_loadu_ps(x_ptr);
                    acc0 = _mm_add_ps(
                        acc0,
                        _mm_mul_ps(_mm_set1_ps(f32::from(*w0_ptr.add(w_off))), x0),
                    );
                    acc1 = _mm_add_ps(
                        acc1,
                        _mm_mul_ps(_mm_set1_ps(f32::from(*w1_ptr.add(w_off))), x0),
                    );
                    acc2 = _mm_add_ps(
                        acc2,
                        _mm_mul_ps(_mm_set1_ps(f32::from(*w2_ptr.add(w_off))), x0),
                    );
                    acc3 = _mm_add_ps(
                        acc3,
                        _mm_mul_ps(_mm_set1_ps(f32::from(*w3_ptr.add(w_off))), x0),
                    );
                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            _mm_storeu_ps(o0_ptr.add(j), _mm_add_ps(_mm_mul_ps(acc0, vs0), vb0));
            _mm_storeu_ps(o1_ptr.add(j), _mm_add_ps(_mm_mul_ps(acc1, vs1), vb1));
            _mm_storeu_ps(o2_ptr.add(j), _mm_add_ps(_mm_mul_ps(acc2, vs2), vb2));
            _mm_storeu_ps(o3_ptr.add(j), _mm_add_ps(_mm_mul_ps(acc3, vs3), vb3));
        }
        j += 4;
    }

    if j < len {
        kernel_4ch_interior_i8_scalar(
            input,
            c_in,
            t_in,
            w0,
            w1,
            w2,
            w3,
            s0,
            s1,
            s2,
            s3,
            b0,
            b1,
            b2,
            b3,
            kernel_size,
            padding,
            dilation,
            t_start + j,
            len - j,
            &mut out0[j..],
            &mut out1[j..],
            &mut out2[j..],
            &mut out3[j..],
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code, clippy::too_many_arguments)]
#[target_feature(enable = "sse4.1")]
unsafe fn kernel_1ch_interior_i8_sse41(
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[i8],
    s0: f32,
    b0: f32,
    kernel_size: usize,
    padding: usize,
    dilation: usize,
    t_start: usize,
    len: usize,
    out0: &mut [f32],
) {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_loadu_ps, _mm_mul_ps, _mm_set1_ps, _mm_setzero_ps, _mm_storeu_ps,
    };

    let in_base = t_start - padding;
    let in_ptr = input.as_ptr();
    let w0_ptr = w0.as_ptr();
    let o0_ptr = out0.as_mut_ptr();
    let vs0 = _mm_set1_ps(s0);
    let vb0 = _mm_set1_ps(b0);

    let mut j = 0usize;
    while j + 8 <= len {
        let mut acc0 = _mm_setzero_ps();
        let mut acc1 = _mm_setzero_ps();
        // SAFETY: `j + 8 <= len` and interior bounds hold.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let vw = _mm_set1_ps(f32::from(*w0_ptr.add(w_off)));
                    acc0 = _mm_add_ps(acc0, _mm_mul_ps(vw, _mm_loadu_ps(x_ptr)));
                    acc1 = _mm_add_ps(acc1, _mm_mul_ps(vw, _mm_loadu_ps(x_ptr.add(4))));
                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            _mm_storeu_ps(o0_ptr.add(j), _mm_add_ps(_mm_mul_ps(acc0, vs0), vb0));
            _mm_storeu_ps(o0_ptr.add(j + 4), _mm_add_ps(_mm_mul_ps(acc1, vs0), vb0));
        }
        j += 8;
    }
    if j + 4 <= len {
        let mut acc0 = _mm_setzero_ps();
        // SAFETY: `j + 4 <= len` and interior bounds hold.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let vw = _mm_set1_ps(f32::from(*w0_ptr.add(w_off)));
                    acc0 = _mm_add_ps(acc0, _mm_mul_ps(vw, _mm_loadu_ps(x_ptr)));
                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            _mm_storeu_ps(o0_ptr.add(j), _mm_add_ps(_mm_mul_ps(acc0, vs0), vb0));
        }
        j += 4;
    }
    if j < len {
        kernel_1ch_interior_i8_scalar(
            input,
            c_in,
            t_in,
            w0,
            s0,
            b0,
            kernel_size,
            padding,
            dilation,
            t_start + j,
            len - j,
            &mut out0[j..],
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code, clippy::too_many_arguments, clippy::too_many_lines)]
#[target_feature(enable = "neon")]
unsafe fn kernel_4ch_interior_i8_neon(
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[i8],
    w1: &[i8],
    w2: &[i8],
    w3: &[i8],
    s0: f32,
    s1: f32,
    s2: f32,
    s3: f32,
    b0: f32,
    b1: f32,
    b2: f32,
    b3: f32,
    kernel_size: usize,
    padding: usize,
    dilation: usize,
    t_start: usize,
    len: usize,
    out0: &mut [f32],
    out1: &mut [f32],
    out2: &mut [f32],
    out3: &mut [f32],
) {
    use std::arch::aarch64::{vdupq_n_f32, vfmaq_n_f32, vld1q_f32, vst1q_f32};

    let in_base = t_start - padding;
    let in_ptr = input.as_ptr();
    let w0_ptr = w0.as_ptr();
    let w1_ptr = w1.as_ptr();
    let w2_ptr = w2.as_ptr();
    let w3_ptr = w3.as_ptr();
    let o0_ptr = out0.as_mut_ptr();
    let o1_ptr = out1.as_mut_ptr();
    let o2_ptr = out2.as_mut_ptr();
    let o3_ptr = out3.as_mut_ptr();

    let vb0 = vdupq_n_f32(b0);
    let vb1 = vdupq_n_f32(b1);
    let vb2 = vdupq_n_f32(b2);
    let vb3 = vdupq_n_f32(b3);

    let mut j = 0usize;
    while j + 16 <= len {
        let z = vdupq_n_f32(0.0);
        let (mut acc00, mut acc01, mut acc02, mut acc03) = (z, z, z, z);
        let (mut acc10, mut acc11, mut acc12, mut acc13) = (z, z, z, z);
        let (mut acc20, mut acc21, mut acc22, mut acc23) = (z, z, z, z);
        let (mut acc30, mut acc31, mut acc32, mut acc33) = (z, z, z, z);

        // SAFETY: `j + 16 <= len` and interior bounds hold.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let x0 = vld1q_f32(x_ptr);
                    let x1 = vld1q_f32(x_ptr.add(4));
                    let x2 = vld1q_f32(x_ptr.add(8));
                    let x3 = vld1q_f32(x_ptr.add(12));

                    let kw0 = f32::from(*w0_ptr.add(w_off));
                    acc00 = vfmaq_n_f32(acc00, x0, kw0);
                    acc01 = vfmaq_n_f32(acc01, x1, kw0);
                    acc02 = vfmaq_n_f32(acc02, x2, kw0);
                    acc03 = vfmaq_n_f32(acc03, x3, kw0);

                    let kw1 = f32::from(*w1_ptr.add(w_off));
                    acc10 = vfmaq_n_f32(acc10, x0, kw1);
                    acc11 = vfmaq_n_f32(acc11, x1, kw1);
                    acc12 = vfmaq_n_f32(acc12, x2, kw1);
                    acc13 = vfmaq_n_f32(acc13, x3, kw1);

                    let kw2 = f32::from(*w2_ptr.add(w_off));
                    acc20 = vfmaq_n_f32(acc20, x0, kw2);
                    acc21 = vfmaq_n_f32(acc21, x1, kw2);
                    acc22 = vfmaq_n_f32(acc22, x2, kw2);
                    acc23 = vfmaq_n_f32(acc23, x3, kw2);

                    let kw3 = f32::from(*w3_ptr.add(w_off));
                    acc30 = vfmaq_n_f32(acc30, x0, kw3);
                    acc31 = vfmaq_n_f32(acc31, x1, kw3);
                    acc32 = vfmaq_n_f32(acc32, x2, kw3);
                    acc33 = vfmaq_n_f32(acc33, x3, kw3);

                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            vst1q_f32(o0_ptr.add(j), vfmaq_n_f32(vb0, acc00, s0));
            vst1q_f32(o0_ptr.add(j + 4), vfmaq_n_f32(vb0, acc01, s0));
            vst1q_f32(o0_ptr.add(j + 8), vfmaq_n_f32(vb0, acc02, s0));
            vst1q_f32(o0_ptr.add(j + 12), vfmaq_n_f32(vb0, acc03, s0));

            vst1q_f32(o1_ptr.add(j), vfmaq_n_f32(vb1, acc10, s1));
            vst1q_f32(o1_ptr.add(j + 4), vfmaq_n_f32(vb1, acc11, s1));
            vst1q_f32(o1_ptr.add(j + 8), vfmaq_n_f32(vb1, acc12, s1));
            vst1q_f32(o1_ptr.add(j + 12), vfmaq_n_f32(vb1, acc13, s1));

            vst1q_f32(o2_ptr.add(j), vfmaq_n_f32(vb2, acc20, s2));
            vst1q_f32(o2_ptr.add(j + 4), vfmaq_n_f32(vb2, acc21, s2));
            vst1q_f32(o2_ptr.add(j + 8), vfmaq_n_f32(vb2, acc22, s2));
            vst1q_f32(o2_ptr.add(j + 12), vfmaq_n_f32(vb2, acc23, s2));

            vst1q_f32(o3_ptr.add(j), vfmaq_n_f32(vb3, acc30, s3));
            vst1q_f32(o3_ptr.add(j + 4), vfmaq_n_f32(vb3, acc31, s3));
            vst1q_f32(o3_ptr.add(j + 8), vfmaq_n_f32(vb3, acc32, s3));
            vst1q_f32(o3_ptr.add(j + 12), vfmaq_n_f32(vb3, acc33, s3));
        }
        j += 16;
    }

    if j + 8 <= len {
        let z = vdupq_n_f32(0.0);
        let (mut acc00, mut acc01) = (z, z);
        let (mut acc10, mut acc11) = (z, z);
        let (mut acc20, mut acc21) = (z, z);
        let (mut acc30, mut acc31) = (z, z);
        // SAFETY: `j + 8 <= len` and interior bounds hold.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let x0 = vld1q_f32(x_ptr);
                    let x1 = vld1q_f32(x_ptr.add(4));
                    let kw0 = f32::from(*w0_ptr.add(w_off));
                    acc00 = vfmaq_n_f32(acc00, x0, kw0);
                    acc01 = vfmaq_n_f32(acc01, x1, kw0);
                    let kw1 = f32::from(*w1_ptr.add(w_off));
                    acc10 = vfmaq_n_f32(acc10, x0, kw1);
                    acc11 = vfmaq_n_f32(acc11, x1, kw1);
                    let kw2 = f32::from(*w2_ptr.add(w_off));
                    acc20 = vfmaq_n_f32(acc20, x0, kw2);
                    acc21 = vfmaq_n_f32(acc21, x1, kw2);
                    let kw3 = f32::from(*w3_ptr.add(w_off));
                    acc30 = vfmaq_n_f32(acc30, x0, kw3);
                    acc31 = vfmaq_n_f32(acc31, x1, kw3);
                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            vst1q_f32(o0_ptr.add(j), vfmaq_n_f32(vb0, acc00, s0));
            vst1q_f32(o0_ptr.add(j + 4), vfmaq_n_f32(vb0, acc01, s0));
            vst1q_f32(o1_ptr.add(j), vfmaq_n_f32(vb1, acc10, s1));
            vst1q_f32(o1_ptr.add(j + 4), vfmaq_n_f32(vb1, acc11, s1));
            vst1q_f32(o2_ptr.add(j), vfmaq_n_f32(vb2, acc20, s2));
            vst1q_f32(o2_ptr.add(j + 4), vfmaq_n_f32(vb2, acc21, s2));
            vst1q_f32(o3_ptr.add(j), vfmaq_n_f32(vb3, acc30, s3));
            vst1q_f32(o3_ptr.add(j + 4), vfmaq_n_f32(vb3, acc31, s3));
        }
        j += 8;
    }

    if j + 4 <= len {
        let z = vdupq_n_f32(0.0);
        let (mut acc0, mut acc1, mut acc2, mut acc3) = (z, z, z, z);
        // SAFETY: `j + 4 <= len` and interior bounds hold.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let x0 = vld1q_f32(x_ptr);
                    acc0 = vfmaq_n_f32(acc0, x0, f32::from(*w0_ptr.add(w_off)));
                    acc1 = vfmaq_n_f32(acc1, x0, f32::from(*w1_ptr.add(w_off)));
                    acc2 = vfmaq_n_f32(acc2, x0, f32::from(*w2_ptr.add(w_off)));
                    acc3 = vfmaq_n_f32(acc3, x0, f32::from(*w3_ptr.add(w_off)));
                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            vst1q_f32(o0_ptr.add(j), vfmaq_n_f32(vb0, acc0, s0));
            vst1q_f32(o1_ptr.add(j), vfmaq_n_f32(vb1, acc1, s1));
            vst1q_f32(o2_ptr.add(j), vfmaq_n_f32(vb2, acc2, s2));
            vst1q_f32(o3_ptr.add(j), vfmaq_n_f32(vb3, acc3, s3));
        }
        j += 4;
    }

    if j < len {
        kernel_4ch_interior_i8_scalar(
            input,
            c_in,
            t_in,
            w0,
            w1,
            w2,
            w3,
            s0,
            s1,
            s2,
            s3,
            b0,
            b1,
            b2,
            b3,
            kernel_size,
            padding,
            dilation,
            t_start + j,
            len - j,
            &mut out0[j..],
            &mut out1[j..],
            &mut out2[j..],
            &mut out3[j..],
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code, clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
unsafe fn kernel_1ch_interior_i8_neon(
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[i8],
    s0: f32,
    b0: f32,
    kernel_size: usize,
    padding: usize,
    dilation: usize,
    t_start: usize,
    len: usize,
    out0: &mut [f32],
) {
    use std::arch::aarch64::{vdupq_n_f32, vfmaq_n_f32, vld1q_f32, vst1q_f32};

    let in_base = t_start - padding;
    let in_ptr = input.as_ptr();
    let w0_ptr = w0.as_ptr();
    let o0_ptr = out0.as_mut_ptr();
    let vb0 = vdupq_n_f32(b0);

    let mut j = 0usize;
    while j + 16 <= len {
        let z = vdupq_n_f32(0.0);
        let (mut acc0, mut acc1, mut acc2, mut acc3) = (z, z, z, z);
        // SAFETY: `j + 16 <= len` and interior bounds hold.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let kw = f32::from(*w0_ptr.add(w_off));
                    acc0 = vfmaq_n_f32(acc0, vld1q_f32(x_ptr), kw);
                    acc1 = vfmaq_n_f32(acc1, vld1q_f32(x_ptr.add(4)), kw);
                    acc2 = vfmaq_n_f32(acc2, vld1q_f32(x_ptr.add(8)), kw);
                    acc3 = vfmaq_n_f32(acc3, vld1q_f32(x_ptr.add(12)), kw);
                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            vst1q_f32(o0_ptr.add(j), vfmaq_n_f32(vb0, acc0, s0));
            vst1q_f32(o0_ptr.add(j + 4), vfmaq_n_f32(vb0, acc1, s0));
            vst1q_f32(o0_ptr.add(j + 8), vfmaq_n_f32(vb0, acc2, s0));
            vst1q_f32(o0_ptr.add(j + 12), vfmaq_n_f32(vb0, acc3, s0));
        }
        j += 16;
    }
    if j + 8 <= len {
        let z = vdupq_n_f32(0.0);
        let (mut acc0, mut acc1) = (z, z);
        // SAFETY: `j + 8 <= len` and interior bounds hold.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let kw = f32::from(*w0_ptr.add(w_off));
                    acc0 = vfmaq_n_f32(acc0, vld1q_f32(x_ptr), kw);
                    acc1 = vfmaq_n_f32(acc1, vld1q_f32(x_ptr.add(4)), kw);
                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            vst1q_f32(o0_ptr.add(j), vfmaq_n_f32(vb0, acc0, s0));
            vst1q_f32(o0_ptr.add(j + 4), vfmaq_n_f32(vb0, acc1, s0));
        }
        j += 8;
    }
    if j + 4 <= len {
        let mut acc0 = vdupq_n_f32(0.0);
        // SAFETY: `j + 4 <= len` and interior bounds hold.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let kw = f32::from(*w0_ptr.add(w_off));
                    acc0 = vfmaq_n_f32(acc0, vld1q_f32(x_ptr), kw);
                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            vst1q_f32(o0_ptr.add(j), vfmaq_n_f32(vb0, acc0, s0));
        }
        j += 4;
    }
    if j < len {
        kernel_1ch_interior_i8_scalar(
            input,
            c_in,
            t_in,
            w0,
            s0,
            b0,
            kernel_size,
            padding,
            dilation,
            t_start + j,
            len - j,
            &mut out0[j..],
        );
    }
}

// ============================================================================
// INT8 Weight-Only Conv1d: Boundary & Strided Microkernels
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn kernel_4ch_boundary_i8(
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[i8],
    w1: &[i8],
    w2: &[i8],
    w3: &[i8],
    s0: f32,
    s1: f32,
    s2: f32,
    s3: f32,
    b0: f32,
    b1: f32,
    b2: f32,
    b3: f32,
    kernel_size: usize,
    padding: usize,
    dilation: usize,
    t_start: usize,
    len: usize,
    out0: &mut [f32],
    out1: &mut [f32],
    out2: &mut [f32],
    out3: &mut [f32],
) {
    for j in 0..len {
        let t = t_start + j;
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        for k in 0..kernel_size {
            let ti = (t + k * dilation) as isize - padding as isize;
            if ti >= 0 && (ti as usize) < t_in {
                let ti = ti as usize;
                let mut w_off = k;
                let mut in_off = ti;
                for _ci in 0..c_in {
                    let x = input[in_off];
                    a0 += f32::from(w0[w_off]) * x;
                    a1 += f32::from(w1[w_off]) * x;
                    a2 += f32::from(w2[w_off]) * x;
                    a3 += f32::from(w3[w_off]) * x;
                    w_off += kernel_size;
                    in_off += t_in;
                }
            }
        }
        out0[j] = a0 * s0 + b0;
        out1[j] = a1 * s1 + b1;
        out2[j] = a2 * s2 + b2;
        out3[j] = a3 * s3 + b3;
    }
}

#[allow(clippy::too_many_arguments)]
fn kernel_1ch_boundary_i8(
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[i8],
    s0: f32,
    b0: f32,
    kernel_size: usize,
    padding: usize,
    dilation: usize,
    t_start: usize,
    len: usize,
    out0: &mut [f32],
) {
    for (j, out_val) in out0.iter_mut().enumerate().take(len) {
        let t = t_start + j;
        let mut a0 = 0.0f32;
        for k in 0..kernel_size {
            let ti = (t + k * dilation) as isize - padding as isize;
            if ti >= 0 && (ti as usize) < t_in {
                let ti = ti as usize;
                let mut w_off = k;
                let mut in_off = ti;
                for _ci in 0..c_in {
                    a0 += f32::from(w0[w_off]) * input[in_off];
                    w_off += kernel_size;
                    in_off += t_in;
                }
            }
        }
        *out_val = a0 * s0 + b0;
    }
}

#[inline]
fn dot4_i8_scalar(x: &[f32], w0: &[i8], w1: &[i8], w2: &[i8], w3: &[i8]) -> [f32; 4] {
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    for i in 0..x.len() {
        let xv = x[i];
        a0 += f32::from(w0[i]) * xv;
        a1 += f32::from(w1[i]) * xv;
        a2 += f32::from(w2[i]) * xv;
        a3 += f32::from(w3[i]) * xv;
    }
    [a0, a1, a2, a3]
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot4_i8_avx2(x: &[f32], w0: &[i8], w1: &[i8], w2: &[i8], w3: &[i8]) -> [f32; 4] {
    use std::arch::x86_64::{
        __m128i, _mm_loadl_epi64, _mm256_cvtepi8_epi32, _mm256_cvtepi32_ps, _mm256_fmadd_ps,
        _mm256_loadu_ps, _mm256_setzero_ps,
    };
    let n = x.len();
    let mut v0 = _mm256_setzero_ps();
    let mut v1 = _mm256_setzero_ps();
    let mut v2 = _mm256_setzero_ps();
    let mut v3 = _mm256_setzero_ps();
    let mut i = 0usize;
    // SAFETY: i + 8 <= n guarantees all 5 slices have >= 8 elements remaining.
    unsafe {
        while i + 8 <= n {
            let vx = _mm256_loadu_ps(x.as_ptr().add(i));
            v0 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                    w0.as_ptr().add(i).cast::<__m128i>(),
                ))),
                vx,
                v0,
            );
            v1 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                    w1.as_ptr().add(i).cast::<__m128i>(),
                ))),
                vx,
                v1,
            );
            v2 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                    w2.as_ptr().add(i).cast::<__m128i>(),
                ))),
                vx,
                v2,
            );
            v3 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                    w3.as_ptr().add(i).cast::<__m128i>(),
                ))),
                vx,
                v3,
            );
            i += 8;
        }
        let mut s0 = hsum256_ps(v0);
        let mut s1 = hsum256_ps(v1);
        let mut s2 = hsum256_ps(v2);
        let mut s3 = hsum256_ps(v3);
        while i < n {
            let xv = x[i];
            s0 += f32::from(w0[i]) * xv;
            s1 += f32::from(w1[i]) * xv;
            s2 += f32::from(w2[i]) * xv;
            s3 += f32::from(w3[i]) * xv;
            i += 1;
        }
        [s0, s1, s2, s3]
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "sse4.1")]
unsafe fn dot4_i8_sse41(x: &[f32], w0: &[i8], w1: &[i8], w2: &[i8], w3: &[i8]) -> [f32; 4] {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_cvtepi8_epi32, _mm_cvtepi32_ps, _mm_cvtsi32_si128, _mm_loadu_ps,
        _mm_mul_ps, _mm_setzero_ps,
    };
    let n = x.len();
    let mut v0 = _mm_setzero_ps();
    let mut v1 = _mm_setzero_ps();
    let mut v2 = _mm_setzero_ps();
    let mut v3 = _mm_setzero_ps();
    let mut i = 0usize;
    // SAFETY: i + 4 <= n guarantees all 5 slices have >= 4 elements remaining.
    unsafe {
        while i + 4 <= n {
            let vx = _mm_loadu_ps(x.as_ptr().add(i));
            let q0 = _mm_cvtsi32_si128(std::ptr::read_unaligned(w0.as_ptr().add(i).cast::<i32>()));
            let q1 = _mm_cvtsi32_si128(std::ptr::read_unaligned(w1.as_ptr().add(i).cast::<i32>()));
            let q2 = _mm_cvtsi32_si128(std::ptr::read_unaligned(w2.as_ptr().add(i).cast::<i32>()));
            let q3 = _mm_cvtsi32_si128(std::ptr::read_unaligned(w3.as_ptr().add(i).cast::<i32>()));
            v0 = _mm_add_ps(v0, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(q0)), vx));
            v1 = _mm_add_ps(v1, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(q1)), vx));
            v2 = _mm_add_ps(v2, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(q2)), vx));
            v3 = _mm_add_ps(v3, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(q3)), vx));
            i += 4;
        }
        let mut s0 = hsum128_ps(v0);
        let mut s1 = hsum128_ps(v1);
        let mut s2 = hsum128_ps(v2);
        let mut s3 = hsum128_ps(v3);
        while i < n {
            let xv = x[i];
            s0 += f32::from(w0[i]) * xv;
            s1 += f32::from(w1[i]) * xv;
            s2 += f32::from(w2[i]) * xv;
            s3 += f32::from(w3[i]) * xv;
            i += 1;
        }
        [s0, s1, s2, s3]
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
#[target_feature(enable = "neon")]
unsafe fn dot4_i8_neon(x: &[f32], w0: &[i8], w1: &[i8], w2: &[i8], w3: &[i8]) -> [f32; 4] {
    use std::arch::aarch64::{
        vaddvq_f32, vcvtq_f32_s32, vdupq_n_f32, vfmaq_f32, vget_low_s16, vld1_s8, vld1q_f32,
        vmovl_high_s16, vmovl_s8, vmovl_s16,
    };
    let n = x.len();
    let mut v0 = vdupq_n_f32(0.0);
    let mut v1 = vdupq_n_f32(0.0);
    let mut v2 = vdupq_n_f32(0.0);
    let mut v3 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    // SAFETY: i + 8 <= n guarantees all 5 slices have >= 8 elements remaining.
    unsafe {
        while i + 8 <= n {
            let vx0 = vld1q_f32(x.as_ptr().add(i));
            let vx1 = vld1q_f32(x.as_ptr().add(i + 4));

            let q0 = vmovl_s8(vld1_s8(w0.as_ptr().add(i)));
            v0 = vfmaq_f32(v0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0))), vx0);
            v0 = vfmaq_f32(v0, vcvtq_f32_s32(vmovl_high_s16(q0)), vx1);

            let q1 = vmovl_s8(vld1_s8(w1.as_ptr().add(i)));
            v1 = vfmaq_f32(v1, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1))), vx0);
            v1 = vfmaq_f32(v1, vcvtq_f32_s32(vmovl_high_s16(q1)), vx1);

            let q2 = vmovl_s8(vld1_s8(w2.as_ptr().add(i)));
            v2 = vfmaq_f32(v2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q2))), vx0);
            v2 = vfmaq_f32(v2, vcvtq_f32_s32(vmovl_high_s16(q2)), vx1);

            let q3 = vmovl_s8(vld1_s8(w3.as_ptr().add(i)));
            v3 = vfmaq_f32(v3, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q3))), vx0);
            v3 = vfmaq_f32(v3, vcvtq_f32_s32(vmovl_high_s16(q3)), vx1);

            i += 8;
        }
    }
    let mut s0 = vaddvq_f32(v0);
    let mut s1 = vaddvq_f32(v1);
    let mut s2 = vaddvq_f32(v2);
    let mut s3 = vaddvq_f32(v3);
    while i < n {
        let xv = x[i];
        s0 += f32::from(w0[i]) * xv;
        s1 += f32::from(w1[i]) * xv;
        s2 += f32::from(w2[i]) * xv;
        s3 += f32::from(w3[i]) * xv;
        i += 1;
    }
    [s0, s1, s2, s3]
}

#[inline]
fn dispatch_dot4_i8(
    backend: SimdBackend,
    x: &[f32],
    w0: &[i8],
    w1: &[i8],
    w2: &[i8],
    w3: &[i8],
) -> [f32; 4] {
    match backend {
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx2Fma => {
            #[allow(unsafe_code)]
            // SAFETY: AVX2+FMA verified.
            unsafe {
                dot4_i8_avx2(x, w0, w1, w2, w3)
            }
        }
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Sse41 => {
            #[allow(unsafe_code)]
            // SAFETY: SSE4.1 verified.
            unsafe {
                dot4_i8_sse41(x, w0, w1, w2, w3)
            }
        }
        #[cfg(target_arch = "aarch64")]
        SimdBackend::Neon => {
            #[allow(unsafe_code)]
            // SAFETY: NEON verified.
            unsafe {
                dot4_i8_neon(x, w0, w1, w2, w3)
            }
        }
        SimdBackend::Scalar => dot4_i8_scalar(x, w0, w1, w2, w3),
    }
}

#[allow(clippy::too_many_arguments)]
fn tile_4ch_strided_i8(
    backend: SimdBackend,
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[i8],
    w1: &[i8],
    w2: &[i8],
    w3: &[i8],
    s0: f32,
    s1: f32,
    s2: f32,
    s3: f32,
    b0: f32,
    b1: f32,
    b2: f32,
    b3: f32,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
    t0: usize,
    tile_len: usize,
    out0: &mut [f32],
    out1: &mut [f32],
    out2: &mut [f32],
    out3: &mut [f32],
) {
    for j in 0..tile_len {
        let t = t0 + j;
        let base = (t * stride) as isize - padding as isize;
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        if dilation == 1 && base >= 0 && (base as usize) + kernel_size <= t_in {
            let b = base as usize;
            for ci in 0..c_in {
                let x = &input[ci * t_in + b..ci * t_in + b + kernel_size];
                let ws = ci * kernel_size;
                let we = ws + kernel_size;
                let [d0, d1, d2, d3] = dispatch_dot4_i8(
                    backend,
                    x,
                    &w0[ws..we],
                    &w1[ws..we],
                    &w2[ws..we],
                    &w3[ws..we],
                );
                a0 += d0;
                a1 += d1;
                a2 += d2;
                a3 += d3;
            }
        } else {
            for k in 0..kernel_size {
                let ti = base + (k * dilation) as isize;
                if ti >= 0 && (ti as usize) < t_in {
                    let ti = ti as usize;
                    let mut w_off = k;
                    let mut in_off = ti;
                    for _ci in 0..c_in {
                        let x = input[in_off];
                        a0 += f32::from(w0[w_off]) * x;
                        a1 += f32::from(w1[w_off]) * x;
                        a2 += f32::from(w2[w_off]) * x;
                        a3 += f32::from(w3[w_off]) * x;
                        w_off += kernel_size;
                        in_off += t_in;
                    }
                }
            }
        }
        out0[j] = a0 * s0 + b0;
        out1[j] = a1 * s1 + b1;
        out2[j] = a2 * s2 + b2;
        out3[j] = a3 * s3 + b3;
    }
}

#[allow(clippy::too_many_arguments)]
fn tile_1ch_strided_i8(
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[i8],
    s0: f32,
    b0: f32,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
    t0: usize,
    tile_len: usize,
    out0: &mut [f32],
) {
    for (j, out_val) in out0.iter_mut().enumerate().take(tile_len) {
        let t = t0 + j;
        let base = (t * stride) as isize - padding as isize;
        let mut a0 = 0.0f32;
        for k in 0..kernel_size {
            let ti = base + (k * dilation) as isize;
            if ti >= 0 && (ti as usize) < t_in {
                let ti = ti as usize;
                let mut w_off = k;
                let mut in_off = ti;
                for _ci in 0..c_in {
                    a0 += f32::from(w0[w_off]) * input[in_off];
                    w_off += kernel_size;
                    in_off += t_in;
                }
            }
        }
        *out_val = a0 * s0 + b0;
    }
}

// ============================================================================
// INT8 Weight-Only Conv1d: Tile Dispatchers & Parallel Orchestration
// ============================================================================

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
#[inline]
fn dispatch_4ch_interior_i8(
    backend: SimdBackend,
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[i8],
    w1: &[i8],
    w2: &[i8],
    w3: &[i8],
    s0: f32,
    s1: f32,
    s2: f32,
    s3: f32,
    b0: f32,
    b1: f32,
    b2: f32,
    b3: f32,
    kernel_size: usize,
    padding: usize,
    dilation: usize,
    t_start: usize,
    len: usize,
    out0: &mut [f32],
    out1: &mut [f32],
    out2: &mut [f32],
    out3: &mut [f32],
) {
    match backend {
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx2Fma => {
            #[allow(unsafe_code)]
            // SAFETY: AVX2+FMA verified.
            unsafe {
                kernel_4ch_interior_i8_avx2(
                    input,
                    c_in,
                    t_in,
                    w0,
                    w1,
                    w2,
                    w3,
                    s0,
                    s1,
                    s2,
                    s3,
                    b0,
                    b1,
                    b2,
                    b3,
                    kernel_size,
                    padding,
                    dilation,
                    t_start,
                    len,
                    out0,
                    out1,
                    out2,
                    out3,
                );
            }
        }
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Sse41 => {
            #[allow(unsafe_code)]
            // SAFETY: SSE4.1 verified.
            unsafe {
                kernel_4ch_interior_i8_sse41(
                    input,
                    c_in,
                    t_in,
                    w0,
                    w1,
                    w2,
                    w3,
                    s0,
                    s1,
                    s2,
                    s3,
                    b0,
                    b1,
                    b2,
                    b3,
                    kernel_size,
                    padding,
                    dilation,
                    t_start,
                    len,
                    out0,
                    out1,
                    out2,
                    out3,
                );
            }
        }
        #[cfg(target_arch = "aarch64")]
        SimdBackend::Neon => {
            #[allow(unsafe_code)]
            // SAFETY: NEON verified.
            unsafe {
                kernel_4ch_interior_i8_neon(
                    input,
                    c_in,
                    t_in,
                    w0,
                    w1,
                    w2,
                    w3,
                    s0,
                    s1,
                    s2,
                    s3,
                    b0,
                    b1,
                    b2,
                    b3,
                    kernel_size,
                    padding,
                    dilation,
                    t_start,
                    len,
                    out0,
                    out1,
                    out2,
                    out3,
                );
            }
        }
        SimdBackend::Scalar => {
            kernel_4ch_interior_i8_scalar(
                input,
                c_in,
                t_in,
                w0,
                w1,
                w2,
                w3,
                s0,
                s1,
                s2,
                s3,
                b0,
                b1,
                b2,
                b3,
                kernel_size,
                padding,
                dilation,
                t_start,
                len,
                out0,
                out1,
                out2,
                out3,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn dispatch_1ch_interior_i8(
    backend: SimdBackend,
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[i8],
    s0: f32,
    b0: f32,
    kernel_size: usize,
    padding: usize,
    dilation: usize,
    t_start: usize,
    len: usize,
    out0: &mut [f32],
) {
    match backend {
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx2Fma => {
            #[allow(unsafe_code)]
            // SAFETY: AVX2+FMA verified.
            unsafe {
                kernel_1ch_interior_i8_avx2(
                    input,
                    c_in,
                    t_in,
                    w0,
                    s0,
                    b0,
                    kernel_size,
                    padding,
                    dilation,
                    t_start,
                    len,
                    out0,
                );
            }
        }
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Sse41 => {
            #[allow(unsafe_code)]
            // SAFETY: SSE4.1 verified.
            unsafe {
                kernel_1ch_interior_i8_sse41(
                    input,
                    c_in,
                    t_in,
                    w0,
                    s0,
                    b0,
                    kernel_size,
                    padding,
                    dilation,
                    t_start,
                    len,
                    out0,
                );
            }
        }
        #[cfg(target_arch = "aarch64")]
        SimdBackend::Neon => {
            #[allow(unsafe_code)]
            // SAFETY: NEON verified.
            unsafe {
                kernel_1ch_interior_i8_neon(
                    input,
                    c_in,
                    t_in,
                    w0,
                    s0,
                    b0,
                    kernel_size,
                    padding,
                    dilation,
                    t_start,
                    len,
                    out0,
                );
            }
        }
        SimdBackend::Scalar => {
            kernel_1ch_interior_i8_scalar(
                input,
                c_in,
                t_in,
                w0,
                s0,
                b0,
                kernel_size,
                padding,
                dilation,
                t_start,
                len,
                out0,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_tile_4ch_stride1_i8(
    backend: SimdBackend,
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[i8],
    w1: &[i8],
    w2: &[i8],
    w3: &[i8],
    s0: f32,
    s1: f32,
    s2: f32,
    s3: f32,
    b0: f32,
    b1: f32,
    b2: f32,
    b3: f32,
    kernel_size: usize,
    padding: usize,
    dilation: usize,
    t0: usize,
    tile_len: usize,
    t_int_start: usize,
    t_int_end: usize,
    out0: &mut [f32],
    out1: &mut [f32],
    out2: &mut [f32],
    out3: &mut [f32],
) {
    let t1 = t0 + tile_len;
    let mid_start = t0.max(t_int_start).min(t1);
    let mid_end = t1.min(t_int_end).max(mid_start);

    if mid_start > t0 {
        let len = mid_start - t0;
        kernel_4ch_boundary_i8(
            input,
            c_in,
            t_in,
            w0,
            w1,
            w2,
            w3,
            s0,
            s1,
            s2,
            s3,
            b0,
            b1,
            b2,
            b3,
            kernel_size,
            padding,
            dilation,
            t0,
            len,
            &mut out0[..len],
            &mut out1[..len],
            &mut out2[..len],
            &mut out3[..len],
        );
    }

    if mid_end > mid_start {
        let off = mid_start - t0;
        let len = mid_end - mid_start;
        dispatch_4ch_interior_i8(
            backend,
            input,
            c_in,
            t_in,
            w0,
            w1,
            w2,
            w3,
            s0,
            s1,
            s2,
            s3,
            b0,
            b1,
            b2,
            b3,
            kernel_size,
            padding,
            dilation,
            mid_start,
            len,
            &mut out0[off..off + len],
            &mut out1[off..off + len],
            &mut out2[off..off + len],
            &mut out3[off..off + len],
        );
    }

    if t1 > mid_end {
        let off = mid_end - t0;
        let len = t1 - mid_end;
        kernel_4ch_boundary_i8(
            input,
            c_in,
            t_in,
            w0,
            w1,
            w2,
            w3,
            s0,
            s1,
            s2,
            s3,
            b0,
            b1,
            b2,
            b3,
            kernel_size,
            padding,
            dilation,
            mid_end,
            len,
            &mut out0[off..off + len],
            &mut out1[off..off + len],
            &mut out2[off..off + len],
            &mut out3[off..off + len],
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_tile_1ch_stride1_i8(
    backend: SimdBackend,
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[i8],
    s0: f32,
    b0: f32,
    kernel_size: usize,
    padding: usize,
    dilation: usize,
    t0: usize,
    tile_len: usize,
    t_int_start: usize,
    t_int_end: usize,
    out0: &mut [f32],
) {
    let t1 = t0 + tile_len;
    let mid_start = t0.max(t_int_start).min(t1);
    let mid_end = t1.min(t_int_end).max(mid_start);

    if mid_start > t0 {
        let len = mid_start - t0;
        kernel_1ch_boundary_i8(
            input,
            c_in,
            t_in,
            w0,
            s0,
            b0,
            kernel_size,
            padding,
            dilation,
            t0,
            len,
            &mut out0[..len],
        );
    }

    if mid_end > mid_start {
        let off = mid_start - t0;
        let len = mid_end - mid_start;
        dispatch_1ch_interior_i8(
            backend,
            input,
            c_in,
            t_in,
            w0,
            s0,
            b0,
            kernel_size,
            padding,
            dilation,
            mid_start,
            len,
            &mut out0[off..off + len],
        );
    }

    if t1 > mid_end {
        let off = mid_end - t0;
        let len = t1 - mid_end;
        kernel_1ch_boundary_i8(
            input,
            c_in,
            t_in,
            w0,
            s0,
            b0,
            kernel_size,
            padding,
            dilation,
            mid_end,
            len,
            &mut out0[off..off + len],
        );
    }
}

/// Compute all output channels for a single time tile `[t0, t0 + tile_len)`.
///
/// # Safety
/// `out_ptr` must point to a valid `[c_out, t_out]` buffer where column range `[t0, t0 + tile_len)`
/// is exclusively owned by this call across all `co in 0..c_out`.
#[allow(unsafe_code, clippy::too_many_arguments, clippy::too_many_lines)]
unsafe fn compute_all_channels_for_tile_i8(
    backend: SimdBackend,
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w_q: &[i8],
    scales: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
    t_out: usize,
    t0: usize,
    tile_len: usize,
    t_int_start: usize,
    t_int_end: usize,
    out_ptr: SyncMutPtr,
) {
    let w_stride = c_in * kernel_size;
    let base_ptr = out_ptr.0;
    let mut co = 0usize;

    while co + 4 <= c_out {
        let w0 = &w_q[co * w_stride..(co + 1) * w_stride];
        let w1 = &w_q[(co + 1) * w_stride..(co + 2) * w_stride];
        let w2 = &w_q[(co + 2) * w_stride..(co + 3) * w_stride];
        let w3 = &w_q[(co + 3) * w_stride..(co + 4) * w_stride];
        let (s0, s1, s2, s3) = (scales[co], scales[co + 1], scales[co + 2], scales[co + 3]);
        let (b0, b1, b2, b3) = match bias {
            Some(b) => (b[co], b[co + 1], b[co + 2], b[co + 3]),
            None => (0.0, 0.0, 0.0, 0.0),
        };
        // SAFETY: The 4 rows `co..co+4` are distinct, each slice has length `tile_len <= t_out - t0`,
        // and caller guarantees exclusive access to column range `[t0, t0 + tile_len)`.
        let (out0, out1, out2, out3) = unsafe {
            (
                std::slice::from_raw_parts_mut(base_ptr.add(co * t_out + t0), tile_len),
                std::slice::from_raw_parts_mut(base_ptr.add((co + 1) * t_out + t0), tile_len),
                std::slice::from_raw_parts_mut(base_ptr.add((co + 2) * t_out + t0), tile_len),
                std::slice::from_raw_parts_mut(base_ptr.add((co + 3) * t_out + t0), tile_len),
            )
        };
        if stride == 1 {
            compute_tile_4ch_stride1_i8(
                backend,
                input,
                c_in,
                t_in,
                w0,
                w1,
                w2,
                w3,
                s0,
                s1,
                s2,
                s3,
                b0,
                b1,
                b2,
                b3,
                kernel_size,
                padding,
                dilation,
                t0,
                tile_len,
                t_int_start,
                t_int_end,
                out0,
                out1,
                out2,
                out3,
            );
        } else {
            tile_4ch_strided_i8(
                backend,
                input,
                c_in,
                t_in,
                w0,
                w1,
                w2,
                w3,
                s0,
                s1,
                s2,
                s3,
                b0,
                b1,
                b2,
                b3,
                kernel_size,
                stride,
                padding,
                dilation,
                t0,
                tile_len,
                out0,
                out1,
                out2,
                out3,
            );
        }
        co += 4;
    }

    while co < c_out {
        let w0 = &w_q[co * w_stride..(co + 1) * w_stride];
        let s0 = scales[co];
        let b0 = bias.map_or(0.0, |b| b[co]);
        // SAFETY: Row `co` is distinct and column range `[t0, t0 + tile_len)` is exclusively owned.
        let out0 =
            unsafe { std::slice::from_raw_parts_mut(base_ptr.add(co * t_out + t0), tile_len) };
        if stride == 1 {
            compute_tile_1ch_stride1_i8(
                backend,
                input,
                c_in,
                t_in,
                w0,
                s0,
                b0,
                kernel_size,
                padding,
                dilation,
                t0,
                tile_len,
                t_int_start,
                t_int_end,
                out0,
            );
        } else {
            tile_1ch_strided_i8(
                input,
                c_in,
                t_in,
                w0,
                s0,
                b0,
                kernel_size,
                stride,
                padding,
                dilation,
                t0,
                tile_len,
                out0,
            );
        }
        co += 1;
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn conv1d_int8_single_group(
    backend: SimdBackend,
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w_q: &[i8],
    scales: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
    t_out: usize,
    output: &mut [f32],
    allow_par: bool,
) {
    if c_out == 0 || t_out == 0 {
        return;
    }
    if c_in == 0 || t_in == 0 {
        for (co, ch) in output.chunks_mut(t_out).enumerate() {
            ch.fill(bias.map_or(0.0, |b| b[co]));
        }
        return;
    }

    let t_int_start = padding.min(t_out);
    let t_int_end = (t_in + padding)
        .saturating_sub((kernel_size - 1) * dilation)
        .min(t_out)
        .max(t_int_start);

    let num_tiles = t_out.div_ceil(T_TILE);
    let work = c_out * c_in * kernel_size * t_out;
    let use_par = allow_par && work >= PAR_CONV_WORK_THRESHOLD;

    if use_par && num_tiles >= 4 {
        let out_ptr = SyncMutPtr(output.as_mut_ptr());
        (0..num_tiles).into_par_iter().for_each(|tile_idx| {
            let t0 = tile_idx * T_TILE;
            let tile_len = (t_out - t0).min(T_TILE);
            #[allow(unsafe_code)]
            // SAFETY: Each `tile_idx` owns a strictly disjoint column range `[t0, t0 + tile_len)`.
            unsafe {
                compute_all_channels_for_tile_i8(
                    backend,
                    input,
                    c_in,
                    t_in,
                    w_q,
                    scales,
                    bias,
                    c_out,
                    kernel_size,
                    stride,
                    padding,
                    dilation,
                    t_out,
                    t0,
                    tile_len,
                    t_int_start,
                    t_int_end,
                    out_ptr,
                );
            }
        });
    } else if use_par && c_out >= 8 {
        let w_stride = c_in * kernel_size;
        output
            .par_chunks_mut(4 * t_out)
            .enumerate()
            .for_each(|(blk_idx, out_blk)| {
                let co_base = blk_idx * 4;
                let n_ch = out_blk.len() / t_out;
                if n_ch == 4 {
                    let (r0, rest) = out_blk.split_at_mut(t_out);
                    let (r1, rest) = rest.split_at_mut(t_out);
                    let (r2, r3) = rest.split_at_mut(t_out);
                    let w0 = &w_q[co_base * w_stride..(co_base + 1) * w_stride];
                    let w1 = &w_q[(co_base + 1) * w_stride..(co_base + 2) * w_stride];
                    let w2 = &w_q[(co_base + 2) * w_stride..(co_base + 3) * w_stride];
                    let w3 = &w_q[(co_base + 3) * w_stride..(co_base + 4) * w_stride];
                    let (s0, s1, s2, s3) = (
                        scales[co_base],
                        scales[co_base + 1],
                        scales[co_base + 2],
                        scales[co_base + 3],
                    );
                    let (b0, b1, b2, b3) = match bias {
                        Some(b) => (b[co_base], b[co_base + 1], b[co_base + 2], b[co_base + 3]),
                        None => (0.0, 0.0, 0.0, 0.0),
                    };
                    for tile_idx in 0..num_tiles {
                        let t0 = tile_idx * T_TILE;
                        let tile_len = (t_out - t0).min(T_TILE);
                        let t1 = t0 + tile_len;
                        if stride == 1 {
                            compute_tile_4ch_stride1_i8(
                                backend,
                                input,
                                c_in,
                                t_in,
                                w0,
                                w1,
                                w2,
                                w3,
                                s0,
                                s1,
                                s2,
                                s3,
                                b0,
                                b1,
                                b2,
                                b3,
                                kernel_size,
                                padding,
                                dilation,
                                t0,
                                tile_len,
                                t_int_start,
                                t_int_end,
                                &mut r0[t0..t1],
                                &mut r1[t0..t1],
                                &mut r2[t0..t1],
                                &mut r3[t0..t1],
                            );
                        } else {
                            tile_4ch_strided_i8(
                                backend,
                                input,
                                c_in,
                                t_in,
                                w0,
                                w1,
                                w2,
                                w3,
                                s0,
                                s1,
                                s2,
                                s3,
                                b0,
                                b1,
                                b2,
                                b3,
                                kernel_size,
                                stride,
                                padding,
                                dilation,
                                t0,
                                tile_len,
                                &mut r0[t0..t1],
                                &mut r1[t0..t1],
                                &mut r2[t0..t1],
                                &mut r3[t0..t1],
                            );
                        }
                    }
                } else {
                    for (local_co, ch) in out_blk.chunks_mut(t_out).enumerate() {
                        let co = co_base + local_co;
                        let w0 = &w_q[co * w_stride..(co + 1) * w_stride];
                        let s0 = scales[co];
                        let b0 = bias.map_or(0.0, |b| b[co]);
                        for tile_idx in 0..num_tiles {
                            let t0 = tile_idx * T_TILE;
                            let tile_len = (t_out - t0).min(T_TILE);
                            let t1 = t0 + tile_len;
                            if stride == 1 {
                                compute_tile_1ch_stride1_i8(
                                    backend,
                                    input,
                                    c_in,
                                    t_in,
                                    w0,
                                    s0,
                                    b0,
                                    kernel_size,
                                    padding,
                                    dilation,
                                    t0,
                                    tile_len,
                                    t_int_start,
                                    t_int_end,
                                    &mut ch[t0..t1],
                                );
                            } else {
                                tile_1ch_strided_i8(
                                    input,
                                    c_in,
                                    t_in,
                                    w0,
                                    s0,
                                    b0,
                                    kernel_size,
                                    stride,
                                    padding,
                                    dilation,
                                    t0,
                                    tile_len,
                                    &mut ch[t0..t1],
                                );
                            }
                        }
                    }
                }
            });
    } else {
        let out_ptr = SyncMutPtr(output.as_mut_ptr());
        for tile_idx in 0..num_tiles {
            let t0 = tile_idx * T_TILE;
            let tile_len = (t_out - t0).min(T_TILE);
            #[allow(unsafe_code)]
            // SAFETY: Single-threaded loop; `[t0, t0 + tile_len)` is in-bounds and uniquely accessed.
            unsafe {
                compute_all_channels_for_tile_i8(
                    backend,
                    input,
                    c_in,
                    t_in,
                    w_q,
                    scales,
                    bias,
                    c_out,
                    kernel_size,
                    stride,
                    padding,
                    dilation,
                    t_out,
                    t0,
                    tile_len,
                    t_int_start,
                    t_int_end,
                    out_ptr,
                );
            }
        }
    }
}

/// L1-time-tiled symmetric per-output-channel INT8 weight-only `conv1d` using an explicit SIMD backend.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv1d_int8_into_with_backend(
    backend: SimdBackend,
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w_q: &[i8],
    scales: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
    groups: usize,
    output: &mut [f32],
) -> usize {
    debug_assert!(groups >= 1);
    debug_assert_eq!(c_in % groups, 0);
    debug_assert_eq!(c_out % groups, 0);

    let t_out = conv1d_out_len(t_in, kernel_size, stride, padding, dilation);
    let output = &mut output[..c_out * t_out];

    if groups == 1 {
        conv1d_int8_single_group(
            backend,
            input,
            c_in,
            t_in,
            w_q,
            scales,
            bias,
            c_out,
            kernel_size,
            stride,
            padding,
            dilation,
            t_out,
            output,
            true,
        );
        return t_out;
    }

    let c_in_g = c_in / groups;
    let c_out_g = c_out / groups;
    let in_g_stride = c_in_g * t_in;
    let w_g_stride = c_out_g * c_in_g * kernel_size;
    let out_g_stride = c_out_g * t_out;
    let total_work = c_out * c_in_g * kernel_size * t_out;

    if total_work >= PAR_CONV_WORK_THRESHOLD && groups >= 4 {
        output
            .par_chunks_mut(out_g_stride)
            .enumerate()
            .for_each(|(g, out_g)| {
                let in_g = &input[g * in_g_stride..(g + 1) * in_g_stride];
                let w_g = &w_q[g * w_g_stride..(g + 1) * w_g_stride];
                let s_g = &scales[g * c_out_g..(g + 1) * c_out_g];
                let b_g = bias.map(|b| &b[g * c_out_g..(g + 1) * c_out_g]);
                conv1d_int8_single_group(
                    backend,
                    in_g,
                    c_in_g,
                    t_in,
                    w_g,
                    s_g,
                    b_g,
                    c_out_g,
                    kernel_size,
                    stride,
                    padding,
                    dilation,
                    t_out,
                    out_g,
                    false,
                );
            });
    } else {
        for (g, out_g) in output.chunks_mut(out_g_stride).enumerate() {
            let in_g = &input[g * in_g_stride..(g + 1) * in_g_stride];
            let w_g = &w_q[g * w_g_stride..(g + 1) * w_g_stride];
            let s_g = &scales[g * c_out_g..(g + 1) * c_out_g];
            let b_g = bias.map(|b| &b[g * c_out_g..(g + 1) * c_out_g]);
            conv1d_int8_single_group(
                backend,
                in_g,
                c_in_g,
                t_in,
                w_g,
                s_g,
                b_g,
                c_out_g,
                kernel_size,
                stride,
                padding,
                dilation,
                t_out,
                out_g,
                true,
            );
        }
    }

    t_out
}

/// Runtime-dispatched L1-time-tiled symmetric per-output-channel INT8 weight-only `conv1d`:
/// `input: [c_in, t_in]`, `w_q: [c_out, c_in / groups, kernel_size]`, `scales: [c_out]`,
/// `bias: Option<&[f32]>` len `c_out`, `output: [c_out, t_out]`. Returns `t_out`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv1d_int8_into(
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w_q: &[i8],
    scales: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
    groups: usize,
    output: &mut [f32],
) -> usize {
    conv1d_int8_into_with_backend(
        SimdBackend::detect(),
        input,
        c_in,
        t_in,
        w_q,
        scales,
        bias,
        c_out,
        kernel_size,
        stride,
        padding,
        dilation,
        groups,
        output,
    )
}
