//! Runtime-dispatched SIMD kernels (`AVX2+FMA`, `SSE4.1`, `ARM64 NEON`, scalar fallback)
//! for `KittenTTS` 2 (`istftnet_mini_2`, PL-BERT, `BiLSTM`, `AdaIN`, `Snake1D`).

#![allow(
    clippy::cast_possible_wrap,
    clippy::many_single_char_names,
    clippy::similar_names
)]

use rayon::prelude::*;

// ============================================================================
// Runtime SIMD primitives: dot_f32, axpy_f32, axpy4_f32
// ============================================================================

/// Scalar dot product (also used as reference in unit tests).
#[must_use]
pub(crate) fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let chunks = a.len() / 4;
    let n4 = chunks * 4;
    for i in (0..n4).step_by(4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for i in n4..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

/// Scalar `dst[i] += w * src[i]`.
pub(crate) fn axpy_f32_scalar(dst: &mut [f32], src: &[f32], w: f32) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += w * s;
    }
}

/// Scalar 4-source fused AXPY: `dst[i] += w0*s0[i] + w1*s1[i] + w2*s2[i] + w3*s3[i]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn axpy4_f32_scalar(
    dst: &mut [f32],
    s0: &[f32],
    w0: f32,
    s1: &[f32],
    w1: f32,
    s2: &[f32],
    w2: f32,
    s3: &[f32],
    w3: f32,
) {
    for i in 0..dst.len() {
        dst[i] += w0 * s0[i] + w1 * s1[i] + w2 * s2[i] + w3 * s3[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehl_ps, _mm_shuffle_ps, _mm256_add_ps,
        _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_setzero_ps,
    };
    let n = a.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    while i + 16 <= n {
        // SAFETY: i + 16 <= n guarantees both slices have >= 16 elements remaining.
        unsafe {
            let va0 = _mm256_loadu_ps(a_ptr.add(i));
            let vb0 = _mm256_loadu_ps(b_ptr.add(i));
            acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
            let va1 = _mm256_loadu_ps(a_ptr.add(i + 8));
            let vb1 = _mm256_loadu_ps(b_ptr.add(i + 8));
            acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        }
        i += 16;
    }
    while i + 8 <= n {
        // SAFETY: i + 8 <= n.
        unsafe {
            let va = _mm256_loadu_ps(a_ptr.add(i));
            let vb = _mm256_loadu_ps(b_ptr.add(i));
            acc0 = _mm256_fmadd_ps(va, vb, acc0);
        }
        i += 8;
    }
    let acc = _mm256_add_ps(acc0, acc1);
    let lo = _mm256_castps256_ps128(acc);
    let hi = _mm256_extractf128_ps::<1>(acc);
    let sum4 = _mm_add_ps(lo, hi);
    let hi2 = _mm_movehl_ps(sum4, sum4);
    let sum2 = _mm_add_ps(sum4, hi2);
    let hi1 = _mm_shuffle_ps::<0x55>(sum2, sum2);
    let mut sum = _mm_cvtss_f32(_mm_add_ss(sum2, hi1));
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "sse4.1")]
unsafe fn dot_f32_sse41(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_loadu_ps, _mm_movehl_ps, _mm_mul_ps,
        _mm_setzero_ps, _mm_shuffle_ps,
    };
    let n = a.len();
    let mut acc0 = _mm_setzero_ps();
    let mut acc1 = _mm_setzero_ps();
    let mut i = 0usize;
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    while i + 8 <= n {
        // SAFETY: i + 8 <= n.
        unsafe {
            let va0 = _mm_loadu_ps(a_ptr.add(i));
            let vb0 = _mm_loadu_ps(b_ptr.add(i));
            acc0 = _mm_add_ps(acc0, _mm_mul_ps(va0, vb0));
            let va1 = _mm_loadu_ps(a_ptr.add(i + 4));
            let vb1 = _mm_loadu_ps(b_ptr.add(i + 4));
            acc1 = _mm_add_ps(acc1, _mm_mul_ps(va1, vb1));
        }
        i += 8;
    }
    while i + 4 <= n {
        // SAFETY: i + 4 <= n.
        unsafe {
            let va = _mm_loadu_ps(a_ptr.add(i));
            let vb = _mm_loadu_ps(b_ptr.add(i));
            acc0 = _mm_add_ps(acc0, _mm_mul_ps(va, vb));
        }
        i += 4;
    }
    let sum4 = _mm_add_ps(acc0, acc1);
    let hi2 = _mm_movehl_ps(sum4, sum4);
    let sum2 = _mm_add_ps(sum4, hi2);
    let hi1 = _mm_shuffle_ps::<0x55>(sum2, sum2);
    let mut sum = _mm_cvtss_f32(_mm_add_ss(sum2, hi1));
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
#[target_feature(enable = "neon")]
unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::{vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32};
    let n = a.len();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    while i + 8 <= n {
        // SAFETY: i + 8 <= n.
        unsafe {
            acc0 = vfmaq_f32(acc0, vld1q_f32(a_ptr.add(i)), vld1q_f32(b_ptr.add(i)));
            acc1 = vfmaq_f32(
                acc1,
                vld1q_f32(a_ptr.add(i + 4)),
                vld1q_f32(b_ptr.add(i + 4)),
            );
        }
        i += 8;
    }
    while i + 4 <= n {
        // SAFETY: i + 4 <= n.
        unsafe {
            acc0 = vfmaq_f32(acc0, vld1q_f32(a_ptr.add(i)), vld1q_f32(b_ptr.add(i)));
        }
        i += 4;
    }
    let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// Runtime-dispatched SIMD dot product.
#[must_use]
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            #[allow(unsafe_code)]
            // SAFETY: AVX2 and FMA feature presence verified at runtime.
            return unsafe { dot_f32_avx2(a, b) };
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            #[allow(unsafe_code)]
            // SAFETY: SSE4.1 feature presence verified at runtime.
            return unsafe { dot_f32_sse41(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            #[allow(unsafe_code)]
            // SAFETY: NEON feature presence verified at runtime.
            return unsafe { dot_f32_neon(a, b) };
        }
    }
    dot_f32_scalar(a, b)
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn axpy_f32_avx2(dst: &mut [f32], src: &[f32], w: f32) {
    use std::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_storeu_ps};
    let n = dst.len();
    let vw = _mm256_set1_ps(w);
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = src.as_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: i + 8 <= n.
        unsafe {
            let vd = _mm256_loadu_ps(d_ptr.add(i));
            let vs = _mm256_loadu_ps(s_ptr.add(i));
            _mm256_storeu_ps(d_ptr.add(i), _mm256_fmadd_ps(vw, vs, vd));
        }
        i += 8;
    }
    while i < n {
        dst[i] += w * src[i];
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "sse4.1")]
unsafe fn axpy_f32_sse41(dst: &mut [f32], src: &[f32], w: f32) {
    use std::arch::x86_64::{_mm_add_ps, _mm_loadu_ps, _mm_mul_ps, _mm_set1_ps, _mm_storeu_ps};
    let n = dst.len();
    let vw = _mm_set1_ps(w);
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = src.as_ptr();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: i + 4 <= n.
        unsafe {
            let vd = _mm_loadu_ps(d_ptr.add(i));
            let vs = _mm_loadu_ps(s_ptr.add(i));
            _mm_storeu_ps(d_ptr.add(i), _mm_add_ps(vd, _mm_mul_ps(vw, vs)));
        }
        i += 4;
    }
    while i < n {
        dst[i] += w * src[i];
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
#[target_feature(enable = "neon")]
unsafe fn axpy_f32_neon(dst: &mut [f32], src: &[f32], w: f32) {
    use std::arch::aarch64::{vdupq_n_f32, vfmaq_f32, vld1q_f32, vst1q_f32};
    let n = dst.len();
    let vw = vdupq_n_f32(w);
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = src.as_ptr();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: i + 4 <= n.
        unsafe {
            let vd = vld1q_f32(d_ptr.add(i));
            let vs = vld1q_f32(s_ptr.add(i));
            vst1q_f32(d_ptr.add(i), vfmaq_f32(vd, vw, vs));
        }
        i += 4;
    }
    while i < n {
        dst[i] += w * src[i];
        i += 1;
    }
}

/// Runtime-dispatched SIMD `dst[i] += w * src[i]`.
#[inline]
pub fn axpy_f32(dst: &mut [f32], src: &[f32], w: f32) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            #[allow(unsafe_code)]
            // SAFETY: AVX2 and FMA verified at runtime.
            unsafe {
                axpy_f32_avx2(dst, src, w);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            #[allow(unsafe_code)]
            // SAFETY: SSE4.1 verified at runtime.
            unsafe {
                axpy_f32_sse41(dst, src, w);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            #[allow(unsafe_code)]
            // SAFETY: NEON verified at runtime.
            unsafe {
                axpy_f32_neon(dst, src, w);
            }
            return;
        }
    }
    axpy_f32_scalar(dst, src, w);
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code, clippy::too_many_arguments)]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn axpy4_f32_avx2(
    dst: &mut [f32],
    s0: &[f32],
    w0: f32,
    s1: &[f32],
    w1: f32,
    s2: &[f32],
    w2: f32,
    s3: &[f32],
    w3: f32,
) {
    use std::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_storeu_ps};
    let n = dst.len();
    let vw0 = _mm256_set1_ps(w0);
    let vw1 = _mm256_set1_ps(w1);
    let vw2 = _mm256_set1_ps(w2);
    let vw3 = _mm256_set1_ps(w3);
    let d_ptr = dst.as_mut_ptr();
    let p0 = s0.as_ptr();
    let p1 = s1.as_ptr();
    let p2 = s2.as_ptr();
    let p3 = s3.as_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: i + 8 <= n for all slices.
        unsafe {
            let mut acc = _mm256_loadu_ps(d_ptr.add(i));
            acc = _mm256_fmadd_ps(vw0, _mm256_loadu_ps(p0.add(i)), acc);
            acc = _mm256_fmadd_ps(vw1, _mm256_loadu_ps(p1.add(i)), acc);
            acc = _mm256_fmadd_ps(vw2, _mm256_loadu_ps(p2.add(i)), acc);
            acc = _mm256_fmadd_ps(vw3, _mm256_loadu_ps(p3.add(i)), acc);
            _mm256_storeu_ps(d_ptr.add(i), acc);
        }
        i += 8;
    }
    while i < n {
        dst[i] += w0 * s0[i] + w1 * s1[i] + w2 * s2[i] + w3 * s3[i];
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code, clippy::too_many_arguments)]
#[target_feature(enable = "sse4.1")]
unsafe fn axpy4_f32_sse41(
    dst: &mut [f32],
    s0: &[f32],
    w0: f32,
    s1: &[f32],
    w1: f32,
    s2: &[f32],
    w2: f32,
    s3: &[f32],
    w3: f32,
) {
    use std::arch::x86_64::{_mm_add_ps, _mm_loadu_ps, _mm_mul_ps, _mm_set1_ps, _mm_storeu_ps};
    let n = dst.len();
    let vw0 = _mm_set1_ps(w0);
    let vw1 = _mm_set1_ps(w1);
    let vw2 = _mm_set1_ps(w2);
    let vw3 = _mm_set1_ps(w3);
    let d_ptr = dst.as_mut_ptr();
    let p0 = s0.as_ptr();
    let p1 = s1.as_ptr();
    let p2 = s2.as_ptr();
    let p3 = s3.as_ptr();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: i + 4 <= n for all slices.
        unsafe {
            let mut acc = _mm_loadu_ps(d_ptr.add(i));
            acc = _mm_add_ps(acc, _mm_mul_ps(vw0, _mm_loadu_ps(p0.add(i))));
            acc = _mm_add_ps(acc, _mm_mul_ps(vw1, _mm_loadu_ps(p1.add(i))));
            acc = _mm_add_ps(acc, _mm_mul_ps(vw2, _mm_loadu_ps(p2.add(i))));
            acc = _mm_add_ps(acc, _mm_mul_ps(vw3, _mm_loadu_ps(p3.add(i))));
            _mm_storeu_ps(d_ptr.add(i), acc);
        }
        i += 4;
    }
    while i < n {
        dst[i] += w0 * s0[i] + w1 * s1[i] + w2 * s2[i] + w3 * s3[i];
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code, clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
unsafe fn axpy4_f32_neon(
    dst: &mut [f32],
    s0: &[f32],
    w0: f32,
    s1: &[f32],
    w1: f32,
    s2: &[f32],
    w2: f32,
    s3: &[f32],
    w3: f32,
) {
    use std::arch::aarch64::{vdupq_n_f32, vfmaq_f32, vld1q_f32, vst1q_f32};
    let n = dst.len();
    let vw0 = vdupq_n_f32(w0);
    let vw1 = vdupq_n_f32(w1);
    let vw2 = vdupq_n_f32(w2);
    let vw3 = vdupq_n_f32(w3);
    let d_ptr = dst.as_mut_ptr();
    let p0 = s0.as_ptr();
    let p1 = s1.as_ptr();
    let p2 = s2.as_ptr();
    let p3 = s3.as_ptr();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: i + 4 <= n for all slices.
        unsafe {
            let mut acc = vld1q_f32(d_ptr.add(i));
            acc = vfmaq_f32(acc, vw0, vld1q_f32(p0.add(i)));
            acc = vfmaq_f32(acc, vw1, vld1q_f32(p1.add(i)));
            acc = vfmaq_f32(acc, vw2, vld1q_f32(p2.add(i)));
            acc = vfmaq_f32(acc, vw3, vld1q_f32(p3.add(i)));
            vst1q_f32(d_ptr.add(i), acc);
        }
        i += 4;
    }
    while i < n {
        dst[i] += w0 * s0[i] + w1 * s1[i] + w2 * s2[i] + w3 * s3[i];
        i += 1;
    }
}

/// Runtime-dispatched 4-source fused AXPY (cuts `dst` memory traffic by 4x in `Conv1d`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn axpy4_f32(
    dst: &mut [f32],
    s0: &[f32],
    w0: f32,
    s1: &[f32],
    w1: f32,
    s2: &[f32],
    w2: f32,
    s3: &[f32],
    w3: f32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            #[allow(unsafe_code)]
            // SAFETY: AVX2 and FMA verified at runtime.
            unsafe {
                axpy4_f32_avx2(dst, s0, w0, s1, w1, s2, w2, s3, w3);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            #[allow(unsafe_code)]
            // SAFETY: SSE4.1 verified at runtime.
            unsafe {
                axpy4_f32_sse41(dst, s0, w0, s1, w1, s2, w2, s3, w3);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            #[allow(unsafe_code)]
            // SAFETY: NEON verified at runtime.
            unsafe {
                axpy4_f32_neon(dst, s0, w0, s1, w1, s2, w2, s3, w3);
            }
            return;
        }
    }
    axpy4_f32_scalar(dst, s0, w0, s1, w1, s2, w2, s3, w3);
}

// ============================================================================
// Linear / GEMM
// ============================================================================

/// Matrix-vector product `out[m] = dot(w[m, :], x) + bias[m]`.
pub fn matvec(w: &[f32], bias: Option<&[f32]>, x: &[f32], out: &mut [f32]) {
    let k = x.len();
    for (m, o) in out.iter_mut().enumerate() {
        let row = &w[m * k..(m + 1) * k];
        *o = dot_f32(row, x) + bias.map_or(0.0, |b| b[m]);
    }
}

/// Batched linear layer `C[M, N] = A[M, K] * B[N, K]^T + bias[N]`.
#[must_use]
pub fn linear_batch(
    a: &[f32],
    m: usize,
    k: usize,
    w: &[f32],
    n: usize,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    let ops = m * n * k;
    if ops >= 65_536 && m >= 4 {
        out.par_chunks_mut(n)
            .enumerate()
            .for_each(|(row_idx, out_row)| {
                let a_row = &a[row_idx * k..(row_idx + 1) * k];
                for col in 0..n {
                    let w_row = &w[col * k..(col + 1) * k];
                    out_row[col] = dot_f32(a_row, w_row) + bias.map_or(0.0, |b| b[col]);
                }
            });
    } else {
        for row_idx in 0..m {
            let a_row = &a[row_idx * k..(row_idx + 1) * k];
            let out_row = &mut out[row_idx * n..(row_idx + 1) * n];
            for col in 0..n {
                let w_row = &w[col * k..(col + 1) * k];
                out_row[col] = dot_f32(a_row, w_row) + bias.map_or(0.0, |b| b[col]);
            }
        }
    }
    out
}

// ============================================================================
// Conv1d (standard & dilated) and ConvTranspose1d (standard & depthwise)
// ============================================================================

/// 1D convolution on channel-first `[C_in, T_in]` -> `[C_out, T_out]`.
///
/// Uses zero-copy, 4-channel-unrolled SIMD AXPY for `stride == 1` (covering >95% of
/// generator & decoder FLOPs) and direct SIMD loops for `stride > 1`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn conv1d(
    input: &[f32],
    c_in: usize,
    t_in: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
) -> (Vec<f32>, usize) {
    let eff_k = dilation * (kernel_size - 1) + 1;
    let t_out = (t_in + 2 * padding - eff_k) / stride + 1;
    let mut output = vec![0.0f32; c_out * t_out];

    let work = c_out * c_in * kernel_size * t_out;
    let use_par = work >= 32_768 && c_out >= 8;

    let compute_channel = |co: usize, out_ch: &mut [f32]| {
        if let Some(b) = bias {
            out_ch.fill(b[co]);
        }
        let w_co = &weight[co * c_in * kernel_size..(co + 1) * c_in * kernel_size];

        if stride == 1 {
            for k in 0..kernel_size {
                let k_off = k * dilation;
                // Valid t_out satisfies: 0 <= t_out + k_off - padding < t_in
                let t_start = padding.saturating_sub(k_off);
                let t_end = (t_in + padding).saturating_sub(k_off).min(t_out);
                if t_start >= t_end {
                    continue;
                }
                let in_start = t_start + k_off - padding;
                let span = t_end - t_start;
                let dst = &mut out_ch[t_start..t_end];

                let mut ci = 0usize;
                while ci + 4 <= c_in {
                    let w0 = w_co[ci * kernel_size + k];
                    let w1 = w_co[(ci + 1) * kernel_size + k];
                    let w2 = w_co[(ci + 2) * kernel_size + k];
                    let w3 = w_co[(ci + 3) * kernel_size + k];
                    let s0 = &input[ci * t_in + in_start..ci * t_in + in_start + span];
                    let s1 = &input[(ci + 1) * t_in + in_start..(ci + 1) * t_in + in_start + span];
                    let s2 = &input[(ci + 2) * t_in + in_start..(ci + 2) * t_in + in_start + span];
                    let s3 = &input[(ci + 3) * t_in + in_start..(ci + 3) * t_in + in_start + span];
                    axpy4_f32(dst, s0, w0, s1, w1, s2, w2, s3, w3);
                    ci += 4;
                }
                while ci < c_in {
                    let w = w_co[ci * kernel_size + k];
                    let src = &input[ci * t_in + in_start..ci * t_in + in_start + span];
                    axpy_f32(dst, src, w);
                    ci += 1;
                }
            }
        } else {
            for ci in 0..c_in {
                let in_ch = &input[ci * t_in..(ci + 1) * t_in];
                let w_ci = &w_co[ci * kernel_size..(ci + 1) * kernel_size];
                for (t, out_val) in out_ch.iter_mut().enumerate() {
                    let base = (t * stride) as isize - padding as isize;
                    let mut sum = 0.0f32;
                    for (k, &wk) in w_ci.iter().enumerate() {
                        let idx = base + (k * dilation) as isize;
                        if idx >= 0 && (idx as usize) < t_in {
                            sum += wk * in_ch[idx as usize];
                        }
                    }
                    *out_val += sum;
                }
            }
        }
    };

    if use_par {
        output
            .par_chunks_mut(t_out)
            .enumerate()
            .for_each(|(co, out_ch)| compute_channel(co, out_ch));
    } else {
        for (co, out_ch) in output.chunks_mut(t_out).enumerate() {
            compute_channel(co, out_ch);
        }
    }

    (output, t_out)
}

/// 1D transposed convolution on channel-first `[C_in, T_in]` -> `[C_out, T_out]`.
///
/// Supports `groups == 1` (standard) and `groups == c_in` (depthwise, e.g. `AdainResBlk1d.pool`).
/// Weight layout matches `PyTorch`: `[C_in, C_out / groups, K]`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn conv_transpose1d(
    input: &[f32],
    c_in: usize,
    t_in: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    output_padding: usize,
    groups: usize,
) -> (Vec<f32>, usize) {
    let t_out = (t_in - 1) * stride - 2 * padding + kernel_size + output_padding;
    let mut output = vec![0.0f32; c_out * t_out];

    if groups == c_in && c_in == c_out {
        // Depthwise ConvTranspose1d (e.g. AdainResBlk1d.pool)
        output
            .par_chunks_mut(t_out)
            .enumerate()
            .for_each(|(c, out_ch)| {
                if let Some(b) = bias {
                    out_ch.fill(b[c]);
                }
                let in_ch = &input[c * t_in..(c + 1) * t_in];
                let w_c = &weight[c * kernel_size..(c + 1) * kernel_size];
                for (ti, &x) in in_ch.iter().enumerate() {
                    let base = (ti * stride) as isize - padding as isize;
                    for (k, &wk) in w_c.iter().enumerate() {
                        let to = base + k as isize;
                        if to >= 0 && (to as usize) < t_out {
                            out_ch[to as usize] += x * wk;
                        }
                    }
                }
            });
        return (output, t_out);
    }

    debug_assert_eq!(groups, 1);
    let work = c_out * c_in * kernel_size * t_in;
    let use_par = work >= 32_768 && c_out >= 8;

    let compute_co = |co: usize, out_ch: &mut [f32]| {
        if let Some(b) = bias {
            out_ch.fill(b[co]);
        }
        // Group by k so inner loop over ti writes strided with good cache locality on input[ci]
        for ci in 0..c_in {
            let in_ch = &input[ci * t_in..(ci + 1) * t_in];
            let w_base = (ci * c_out + co) * kernel_size;
            let w_slice = &weight[w_base..w_base + kernel_size];
            for (ti, &x) in in_ch.iter().enumerate() {
                let base = (ti * stride) as isize - padding as isize;
                if base >= 0 && (base as usize) + kernel_size <= t_out {
                    let b = base as usize;
                    let dst = &mut out_ch[b..b + kernel_size];
                    axpy_f32(dst, w_slice, x);
                } else {
                    for (k, &wk) in w_slice.iter().enumerate() {
                        let to = base + k as isize;
                        if to >= 0 && (to as usize) < t_out {
                            out_ch[to as usize] += x * wk;
                        }
                    }
                }
            }
        }
    };

    if use_par {
        output
            .par_chunks_mut(t_out)
            .enumerate()
            .for_each(|(co, out_ch)| compute_co(co, out_ch));
    } else {
        for (co, out_ch) in output.chunks_mut(t_out).enumerate() {
            compute_co(co, out_ch);
        }
    }

    (output, t_out)
}

// ============================================================================
// BiLSTM (1-layer bidirectional, PyTorch gate order [i, f, g, o])
// ============================================================================

/// Weights for one direction of a 1-layer LSTM (`hidden_size = H`).
pub struct LstmDirWeights {
    pub w_ih: Vec<f32>,
    pub w_hh: Vec<f32>,
    pub bias: Vec<f32>, // b_ih + b_hh pre-summed: [4 * H]
}

/// Weights for a 1-layer bidirectional LSTM.
pub struct BiLstmWeights {
    pub input_size: usize,
    pub hidden_size: usize,
    pub fwd: LstmDirWeights,
    pub rev: LstmDirWeights,
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[allow(clippy::too_many_arguments)]
fn lstm_dir_pass(
    x: &[f32],
    seq_len: usize,
    in_size: usize,
    h_size: usize,
    w: &LstmDirWeights,
    reverse: bool,
    out: &mut [f32],
    out_offset: usize,
) {
    let g4 = 4 * h_size;
    // Batched input projection for all timesteps at once: [seq_len, 4 * h_size]
    let x_proj = linear_batch(x, seq_len, in_size, &w.w_ih, g4, Some(&w.bias));
    let mut h = vec![0.0f32; h_size];
    let mut c = vec![0.0f32; h_size];
    let mut h_proj = vec![0.0f32; g4];

    for step in 0..seq_len {
        let t = if reverse { seq_len - 1 - step } else { step };
        matvec(&w.w_hh, None, &h, &mut h_proj);
        let xp = &x_proj[t * g4..(t + 1) * g4];
        let out_slice =
            &mut out[t * (2 * h_size) + out_offset..t * (2 * h_size) + out_offset + h_size];
        for j in 0..h_size {
            let ig = sigmoid(xp[j] + h_proj[j]);
            let fg = sigmoid(xp[h_size + j] + h_proj[h_size + j]);
            let gg = (xp[2 * h_size + j] + h_proj[2 * h_size + j]).tanh();
            let og = sigmoid(xp[3 * h_size + j] + h_proj[3 * h_size + j]);
            let c_new = fg * c[j] + ig * gg;
            let h_new = og * c_new.tanh();
            c[j] = c_new;
            h[j] = h_new;
            out_slice[j] = h_new;
        }
    }
}

/// Run a 1-layer bidirectional LSTM on `[T, input_size]` -> `[T, 2 * hidden_size]`.
#[must_use]
pub fn bilstm(x: &[f32], seq_len: usize, weights: &BiLstmWeights) -> Vec<f32> {
    let mut out = vec![0.0f32; seq_len * 2 * weights.hidden_size];
    lstm_dir_pass(
        x,
        seq_len,
        weights.input_size,
        weights.hidden_size,
        &weights.fwd,
        false,
        &mut out,
        0,
    );
    lstm_dir_pass(
        x,
        seq_len,
        weights.input_size,
        weights.hidden_size,
        &weights.rev,
        true,
        &mut out,
        weights.hidden_size,
    );
    out
}

// ============================================================================
// Norms, Activations, Interpolation, Padding, Transpose
// ============================================================================

/// `LayerNorm` over last dimension `d` for `[rows, d]`.
pub fn layer_norm_inplace(
    x: &mut [f32],
    rows: usize,
    d: usize,
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
) {
    let inv_d = 1.0 / (d as f64);
    for r in 0..rows {
        let row = &mut x[r * d..(r + 1) * d];
        let mean: f64 = row.iter().map(|&v| f64::from(v)).sum::<f64>() * inv_d;
        let var: f64 = row
            .iter()
            .map(|&v| {
                let diff = f64::from(v) - mean;
                diff * diff
            })
            .sum::<f64>()
            * inv_d;
        let inv_std = (1.0 / (var + f64::from(eps)).sqrt()) as f32;
        let mean_f32 = mean as f32;
        for (j, v) in row.iter_mut().enumerate() {
            let mut y = (*v - mean_f32) * inv_std;
            if let Some(w) = weight {
                y *= w[j];
            }
            if let Some(b) = bias {
                y += b[j];
            }
            *v = y;
        }
    }
}

/// Channel-first `AdaIN1d`: `InstanceNorm1d(eps=1e-5)` (optional affine `norm_w`/`norm_b`)
/// followed by `(1 + gamma) * y + beta` where `(gamma, beta) = split(fc(style))`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn adain1d(
    x: &[f32],
    c: usize,
    t: usize,
    style: &[f32],
    fc_w: &[f32],
    fc_b: &[f32],
    norm_w: Option<&[f32]>,
    norm_b: Option<&[f32]>,
) -> Vec<f32> {
    let mut gb = vec![0.0f32; 2 * c];
    matvec(fc_w, Some(fc_b), style, &mut gb);
    let (gamma, beta) = gb.split_at(c);

    let mut out = vec![0.0f32; c * t];
    let inv_t = 1.0 / (t as f64);
    for ch in 0..c {
        let src = &x[ch * t..(ch + 1) * t];
        let dst = &mut out[ch * t..(ch + 1) * t];
        let mean: f64 = src.iter().map(|&v| f64::from(v)).sum::<f64>() * inv_t;
        let var: f64 = src
            .iter()
            .map(|&v| {
                let d = f64::from(v) - mean;
                d * d
            })
            .sum::<f64>()
            * inv_t;
        let inv_std = (1.0 / (var + 1e-5_f64).sqrt()) as f32;
        let mean_f32 = mean as f32;
        let g = 1.0 + gamma[ch];
        let b = beta[ch];
        let nw = norm_w.map_or(1.0, |w| w[ch]);
        let nb = norm_b.map_or(0.0, |bb| bb[ch]);
        // Combined affine: g * (nw * (v - mean) * inv_std + nb) + b
        let scale = g * nw * inv_std;
        let shift = g * nb + b;
        for (d, &v) in dst.iter_mut().zip(src.iter()) {
            *d = (v - mean_f32) * scale + shift;
        }
    }
    out
}

/// `AdaLayerNorm` on `[T, C]`: `LayerNorm(no affine, eps=1e-5)` then `(1 + gamma) * y + beta`.
pub fn ada_layer_norm_inplace(
    x: &mut [f32],
    t: usize,
    c: usize,
    style: &[f32],
    fc_w: &[f32],
    fc_b: &[f32],
) {
    let mut gb = vec![0.0f32; 2 * c];
    matvec(fc_w, Some(fc_b), style, &mut gb);
    let (gamma, beta) = gb.split_at(c);
    layer_norm_inplace(x, t, c, None, None, 1e-5);
    for r in 0..t {
        let row = &mut x[r * c..(r + 1) * c];
        for j in 0..c {
            row[j] = (1.0 + gamma[j]) * row[j] + beta[j];
        }
    }
}

/// `gelu_new` (Hendrycks & Gimpel tanh approximation used by ALBERT).
pub fn gelu_new_inplace(x: &mut [f32]) {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    for v in x.iter_mut() {
        let val = *v;
        let inner = SQRT_2_OVER_PI * (val + 0.044_715 * val * val * val);
        *v = 0.5 * val * (1.0 + inner.tanh());
    }
}

/// In-place `LeakyReLU(slope)`.
pub fn leaky_relu_inplace(x: &mut [f32], slope: f32) {
    for v in x.iter_mut() {
        if *v < 0.0 {
            *v *= slope;
        }
    }
}

/// In-place `Snake1D`: `x[c, t] += (1 / alpha[c]) * sin(alpha[c] * x[c, t])^2`.
pub fn snake1d_inplace(x: &mut [f32], c: usize, t: usize, alpha: &[f32]) {
    let apply = |ch: usize, row: &mut [f32]| {
        let a = alpha[ch];
        let inv_a = 1.0 / a;
        for v in row.iter_mut() {
            let s = (a * *v).sin();
            *v += inv_a * s * s;
        }
    };
    if c * t >= 32_768 && c >= 8 {
        x.par_chunks_mut(t)
            .enumerate()
            .for_each(|(ch, row)| apply(ch, row));
    } else {
        for (ch, row) in x.chunks_mut(t).enumerate() {
            apply(ch, row);
        }
    }
}

/// In-place softmax over a slice.
pub fn softmax_inplace(x: &mut [f32]) {
    let max_v = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max_v).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Nearest-neighbor 1D upsample `[C, T]` -> `[C, T * scale]`.
#[must_use]
pub fn upsample_nearest_1d(x: &[f32], c: usize, t: usize, scale: usize) -> Vec<f32> {
    let t_out = t * scale;
    let mut out = vec![0.0f32; c * t_out];
    for ch in 0..c {
        let src = &x[ch * t..(ch + 1) * t];
        let dst = &mut out[ch * t_out..(ch + 1) * t_out];
        for (i, &val) in src.iter().enumerate() {
            dst[i * scale..(i + 1) * scale].fill(val);
        }
    }
    out
}

/// Linear 1D interpolation matching `PyTorch` `F.interpolate(..., mode='linear', align_corners=False)`.
#[must_use]
pub fn interpolate_linear_1d(x: &[f32], c: usize, n_in: usize, n_out: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; c * n_out];
    if n_in == 0 || n_out == 0 {
        return out;
    }
    let ratio = (n_in as f64) / (n_out as f64);
    let max_idx = (n_in - 1) as f64;
    for ch in 0..c {
        let src = &x[ch * n_in..(ch + 1) * n_in];
        let dst = &mut out[ch * n_out..(ch + 1) * n_out];
        for (i, d) in dst.iter_mut().enumerate() {
            let pos = (((i as f64) + 0.5) * ratio - 0.5).clamp(0.0, max_idx);
            let i0 = pos.floor() as usize;
            let i1 = (i0 + 1).min(n_in - 1);
            let frac = (pos - (i0 as f64)) as f32;
            *d = src[i0] * (1.0 - frac) + src[i1] * frac;
        }
    }
    out
}

/// `ReflectionPad1d((1, 0))` on channel-first `[C, T]` -> `[C, T + 1]`.
#[must_use]
pub fn reflection_pad_left_1(x: &[f32], c: usize, t: usize) -> Vec<f32> {
    let t_out = t + 1;
    let mut out = vec![0.0f32; c * t_out];
    for ch in 0..c {
        let src = &x[ch * t..(ch + 1) * t];
        let dst = &mut out[ch * t_out..(ch + 1) * t_out];
        dst[0] = if t > 1 { src[1] } else { src[0] };
        dst[1..].copy_from_slice(src);
    }
    out
}

/// Transpose `[rows, cols]` -> `[cols, rows]`.
#[must_use]
pub fn transpose_2d(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = x[r * cols + c];
        }
    }
    out
}
