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

/// Symmetric per-output-channel INT8 weight-only matrix-vector product:
/// `out[m] = scales[m] * dot(w_q[m, :], x) + bias[m]`.
///
/// Temporary scalar implementation until `crate::int8_simd::matvec_int8` is wired at integration.
pub fn matvec_int8(w_q: &[i8], scales: &[f32], bias: Option<&[f32]>, x: &[f32], out: &mut [f32]) {
    let k = x.len();
    for (m, o) in out.iter_mut().enumerate() {
        let row = &w_q[m * k..(m + 1) * k];
        let mut acc = 0.0f32;
        for (&wq, &xv) in row.iter().zip(x.iter()) {
            acc += f32::from(wq) * xv;
        }
        *o = acc * scales[m] + bias.map_or(0.0, |b| b[m]);
    }
}

/// Batched linear layer `C[M, N] = A[M, K] * B[N, K]^T + bias[N]`, writing into `out[..m * n]`.
///
/// Uses a runtime-dispatched 4x8 register-tiled FP32 GEMM (`AVX2+FMA`, `SSE4.1`, `ARM64 NEON`,
/// scalar fallback) with Rayon row-block parallelism for large batches.
pub fn linear_batch_into(
    a: &[f32],
    m: usize,
    k: usize,
    w: &[f32],
    n: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    crate::gemm_simd::linear_batch_gemm_into(a, m, k, w, n, bias, out);
}

/// Batched symmetric per-output-channel INT8 weight-only linear layer:
/// `C[M, N] = A[M, K] * (W_q[N, K] * scales[N])^T + bias[N]`, writing into `out[..m * n]`.
///
/// Temporary scalar implementation until `crate::int8_simd::linear_batch_int8_into` is wired at
/// integration.
#[allow(clippy::too_many_arguments)]
pub fn linear_batch_int8_into(
    a: &[f32],
    m: usize,
    k: usize,
    w_q: &[i8],
    scales: &[f32],
    n: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let out = &mut out[..m * n];
    for r in 0..m {
        let a_row = &a[r * k..(r + 1) * k];
        let out_row = &mut out[r * n..(r + 1) * n];
        matvec_int8(w_q, scales, bias, a_row, out_row);
    }
}

/// Batched symmetric per-output-channel INT8 weight-only linear layer.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn linear_batch_int8(
    a: &[f32],
    m: usize,
    k: usize,
    w_q: &[i8],
    scales: &[f32],
    n: usize,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    linear_batch_int8_into(a, m, k, w_q, scales, n, bias, &mut out);
    out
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
    linear_batch_into(a, m, k, w, n, bias, &mut out);
    out
}

// ============================================================================
// Conv1d (standard & dilated) and ConvTranspose1d (standard & depthwise)
// ============================================================================

/// Output time length for 1D convolution.
#[must_use]
pub const fn conv1d_out_len(
    t_in: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
) -> usize {
    let eff_k = dilation * (kernel_size - 1) + 1;
    (t_in + 2 * padding - eff_k) / stride + 1
}

/// Output time length for 1D transposed convolution.
#[must_use]
pub const fn conv_transpose1d_out_len(
    t_in: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    output_padding: usize,
) -> usize {
    (t_in - 1) * stride - 2 * padding + kernel_size + output_padding
}

/// 1D convolution on channel-first `[C_in, T_in]` -> `[C_out, T_out]`, writing into `output[..c_out * t_out]`.
///
/// Uses L1-time-tiled (`T_tile = 256`) 4-output-channel × 8/16-frame runtime-dispatched SIMD
/// microkernels (`AVX2+FMA`, `SSE4.1`, `ARM64 NEON`, scalar fallback) so `[C_in, T_tile]` stays
/// hot in L1d cache across output channels. Returns `t_out`.
#[allow(clippy::too_many_arguments)]
pub fn conv1d_into(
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
    output: &mut [f32],
) -> usize {
    crate::conv1d_simd::conv1d_into(
        input,
        c_in,
        t_in,
        weight,
        bias,
        c_out,
        kernel_size,
        stride,
        padding,
        dilation,
        output,
    )
}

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
    let t_out = conv1d_out_len(t_in, kernel_size, stride, padding, dilation);
    let mut output = vec![0.0f32; c_out * t_out];
    let out_t = conv1d_into(
        input,
        c_in,
        t_in,
        weight,
        bias,
        c_out,
        kernel_size,
        stride,
        padding,
        dilation,
        &mut output,
    );
    (output, out_t)
}

/// 1D convolution with symmetric per-output-channel INT8 weights on channel-first
/// `[C_in, T_in]` -> `[C_out, T_out]`, writing into `output[..c_out * t_out]`.
///
/// Temporary scalar implementation until `crate::int8_simd::conv1d_int8_into` is wired at
/// integration.
#[allow(clippy::too_many_arguments)]
pub fn conv1d_int8_into(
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
    let c_in_g = c_in / groups;
    let c_out_g = c_out / groups;

    for g in 0..groups {
        let in_ch_base = g * c_in_g;
        let out_ch_base = g * c_out_g;
        for co_local in 0..c_out_g {
            let co = out_ch_base + co_local;
            let scale = scales[co];
            let b = bias.map_or(0.0, |bs| bs[co]);
            let w_co = &w_q[co * c_in_g * kernel_size..(co + 1) * c_in_g * kernel_size];
            let out_row = &mut output[co * t_out..(co + 1) * t_out];
            for (to, out_val) in out_row.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                let base_t = (to * stride) as isize - padding as isize;
                for ci_local in 0..c_in_g {
                    let in_row =
                        &input[(in_ch_base + ci_local) * t_in..(in_ch_base + ci_local + 1) * t_in];
                    let w_ci = &w_co[ci_local * kernel_size..(ci_local + 1) * kernel_size];
                    for (ki, &wq) in w_ci.iter().enumerate() {
                        let ti = base_t + (ki * dilation) as isize;
                        if ti >= 0 && (ti as usize) < t_in {
                            acc += f32::from(wq) * in_row[ti as usize];
                        }
                    }
                }
                *out_val = acc * scale + b;
            }
        }
    }
    t_out
}

/// 1D convolution with symmetric per-output-channel INT8 weights on channel-first
/// `[C_in, T_in]` -> `[C_out, T_out]`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn conv1d_int8(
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
) -> (Vec<f32>, usize) {
    let t_out = conv1d_out_len(t_in, kernel_size, stride, padding, dilation);
    let mut output = vec![0.0f32; c_out * t_out];
    let out_t = conv1d_int8_into(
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
        &mut output,
    );
    (output, out_t)
}

/// 1D transposed convolution on channel-first `[C_in, T_in]` -> `[C_out, T_out]`,
/// writing into `output[..c_out * t_out]`.
///
/// Supports `groups == 1` (standard), `groups == c_in` (depthwise, e.g. `AdainResBlk1d.pool`),
/// and general grouped transposed convolutions.
/// Weight layout matches `PyTorch`: `[C_in, C_out / groups, K]`.
/// Returns `t_out`.
#[allow(clippy::too_many_arguments)]
pub fn conv_transpose1d_into(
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
    output: &mut [f32],
) -> usize {
    let t_out = conv_transpose1d_out_len(t_in, kernel_size, stride, padding, output_padding);
    let backend = crate::convt_adain_simd::detect_backend();
    crate::convt_adain_simd::conv_transpose1d_with_backend(
        backend,
        input,
        c_in,
        t_in,
        weight,
        bias,
        c_out,
        kernel_size,
        stride,
        padding,
        groups,
        t_out,
        output,
    );
    t_out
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
    let t_out = conv_transpose1d_out_len(t_in, kernel_size, stride, padding, output_padding);
    let mut output = vec![0.0f32; c_out * t_out];
    let out_t = conv_transpose1d_into(
        input,
        c_in,
        t_in,
        weight,
        bias,
        c_out,
        kernel_size,
        stride,
        padding,
        output_padding,
        groups,
        &mut output,
    );
    (output, out_t)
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

/// Scratch length required by [`bilstm_into`]: `x_proj[seq_len*4*H]`, `h[H]`, `c[H]`, `h_proj[4*H]`.
#[must_use]
pub const fn bilstm_scratch_len(seq_len: usize, hidden_size: usize) -> usize {
    (seq_len * 4 + 6) * hidden_size
}

#[allow(clippy::too_many_arguments)]
fn lstm_dir_slices_into(
    x: &[f32],
    seq_len: usize,
    in_size: usize,
    h_size: usize,
    w_ih: &[f32],
    w_hh: &[f32],
    bias: &[f32],
    reverse: bool,
    out: &mut [f32],
    out_offset: usize,
    scratch: &mut [f32],
) {
    let g4 = 4 * h_size;
    let (x_proj, rest) = scratch.split_at_mut(seq_len * g4);
    let (h, rest) = rest.split_at_mut(h_size);
    let (c, rest) = rest.split_at_mut(h_size);
    let h_proj = &mut rest[..g4];

    // Batched input projection for all timesteps at once: [seq_len, 4 * h_size]
    linear_batch_into(x, seq_len, in_size, w_ih, g4, Some(bias), x_proj);
    h.fill(0.0);
    c.fill(0.0);

    for step in 0..seq_len {
        let t = if reverse { seq_len - 1 - step } else { step };
        matvec(w_hh, None, h, h_proj);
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

/// Run a 1-layer bidirectional LSTM from borrowed weight slices on `[T, input_size]` ->
/// `out[..T * 2 * hidden_size]`, using `scratch[..bilstm_scratch_len(seq_len, hidden_size)]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bilstm_slices_into(
    x: &[f32],
    seq_len: usize,
    input_size: usize,
    hidden_size: usize,
    fwd_w_ih: &[f32],
    fwd_w_hh: &[f32],
    fwd_bias: &[f32],
    rev_w_ih: &[f32],
    rev_w_hh: &[f32],
    rev_bias: &[f32],
    out: &mut [f32],
    scratch: &mut [f32],
) {
    let out = &mut out[..seq_len * 2 * hidden_size];
    lstm_dir_slices_into(
        x,
        seq_len,
        input_size,
        hidden_size,
        fwd_w_ih,
        fwd_w_hh,
        fwd_bias,
        false,
        out,
        0,
        scratch,
    );
    lstm_dir_slices_into(
        x,
        seq_len,
        input_size,
        hidden_size,
        rev_w_ih,
        rev_w_hh,
        rev_bias,
        true,
        out,
        hidden_size,
        scratch,
    );
}

/// Run a 1-layer bidirectional LSTM on `[T, input_size]` -> `out[..T * 2 * hidden_size]`,
/// using `scratch[..bilstm_scratch_len(seq_len, weights.hidden_size)]`.
pub fn bilstm_into(
    x: &[f32],
    seq_len: usize,
    weights: &BiLstmWeights,
    out: &mut [f32],
    scratch: &mut [f32],
) {
    bilstm_slices_into(
        x,
        seq_len,
        weights.input_size,
        weights.hidden_size,
        &weights.fwd.w_ih,
        &weights.fwd.w_hh,
        &weights.fwd.bias,
        &weights.rev.w_ih,
        &weights.rev.w_hh,
        &weights.rev.bias,
        out,
        scratch,
    );
}

/// Run a 1-layer bidirectional LSTM on `[T, input_size]` -> `[T, 2 * hidden_size]`.
#[must_use]
pub fn bilstm(x: &[f32], seq_len: usize, weights: &BiLstmWeights) -> Vec<f32> {
    let mut out = vec![0.0f32; seq_len * 2 * weights.hidden_size];
    let mut scratch = vec![0.0f32; bilstm_scratch_len(seq_len, weights.hidden_size)];
    bilstm_into(x, seq_len, weights, &mut out, &mut scratch);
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

/// Channel-first `LayerNorm` over `channels` (`H`) for `[H, T]` without transposing.
pub fn layer_norm_channel_first_inplace(
    x: &mut [f32],
    channels: usize,
    t: usize,
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
) {
    crate::gemm_simd::layer_norm_channel_first_inplace(x, channels, t, weight, bias, eps);
}

/// Channel-first `AdaIN1d`: `InstanceNorm1d(eps=1e-5)` (optional affine `norm_w`/`norm_b`)
/// followed by `(1 + gamma) * y + beta` where `(gamma, beta) = split(fc(style))`,
/// writing into `out[..c * t]` using `gb_scratch[..2 * c]`.
#[allow(clippy::too_many_arguments)]
pub fn adain1d_into(
    x: &[f32],
    c: usize,
    t: usize,
    style: &[f32],
    fc_w: &[f32],
    fc_b: &[f32],
    norm_w: Option<&[f32]>,
    norm_b: Option<&[f32]>,
    out: &mut [f32],
    gb_scratch: &mut [f32],
) {
    let gb = &mut gb_scratch[..2 * c];
    matvec(fc_w, Some(fc_b), style, gb);
    let (gamma, beta) = gb.split_at(c);

    let backend = crate::convt_adain_simd::detect_backend();
    crate::convt_adain_simd::adain1d_rows_into_with_backend(
        backend, x, c, t, gamma, beta, norm_w, norm_b, out,
    );
}

/// In-place channel-first `AdaIN1d`: `InstanceNorm1d(eps=1e-5)` (optional affine `norm_w`/`norm_b`)
/// followed by `(1 + gamma) * y + beta` where `(gamma, beta) = split(fc(style))`,
/// using `gb_scratch[..2 * c]`.
#[allow(clippy::too_many_arguments)]
pub fn adain1d_inplace(
    x: &mut [f32],
    c: usize,
    t: usize,
    style: &[f32],
    fc_w: &[f32],
    fc_b: &[f32],
    norm_w: Option<&[f32]>,
    norm_b: Option<&[f32]>,
    gb_scratch: &mut [f32],
) {
    let gb = &mut gb_scratch[..2 * c];
    matvec(fc_w, Some(fc_b), style, gb);
    let (gamma, beta) = gb.split_at(c);

    let backend = crate::convt_adain_simd::detect_backend();
    crate::convt_adain_simd::adain1d_rows_inplace_with_backend(
        backend, x, c, t, gamma, beta, norm_w, norm_b,
    );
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
    let mut out = vec![0.0f32; c * t];
    adain1d_into(
        x, c, t, style, fc_w, fc_b, norm_w, norm_b, &mut out, &mut gb,
    );
    out
}

/// Apply `AdaLayerNorm` on `[T, C]` given precomputed `(gamma, beta)` of length `2 * c`.
pub(crate) fn ada_layer_norm_with_gb_inplace(x: &mut [f32], t: usize, c: usize, gb: &[f32]) {
    let (gamma, beta) = gb.split_at(c);
    layer_norm_inplace(x, t, c, None, None, 1e-5);
    for r in 0..t {
        let row = &mut x[r * c..(r + 1) * c];
        for j in 0..c {
            row[j] = (1.0 + gamma[j]) * row[j] + beta[j];
        }
    }
}

/// `AdaLayerNorm` on `[T, C]`: `LayerNorm(no affine, eps=1e-5)` then `(1 + gamma) * y + beta`,
/// using `gb_scratch[..2 * c]`.
pub fn ada_layer_norm_inplace_with_scratch(
    x: &mut [f32],
    t: usize,
    c: usize,
    style: &[f32],
    fc_w: &[f32],
    fc_b: &[f32],
    gb_scratch: &mut [f32],
) {
    let gb = &mut gb_scratch[..2 * c];
    matvec(fc_w, Some(fc_b), style, gb);
    ada_layer_norm_with_gb_inplace(x, t, c, gb);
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
    ada_layer_norm_inplace_with_scratch(x, t, c, style, fc_w, fc_b, &mut gb);
}

/// `gelu_new` (Hendrycks & Gimpel tanh approximation used by ALBERT).
///
/// Kept scalar so 12-layer ALBERT + `ProsodyPredictor` preserves `< 1e-4` golden parity.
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
    if c == 0 || t == 0 {
        return;
    }
    let apply = |ch: usize, row: &mut [f32]| {
        crate::simd_math::snake1d_row_inplace(row, alpha[ch]);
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
    if x.is_empty() {
        return;
    }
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

/// Nearest-neighbor 1D upsample `[C, T]` -> `out[..C * T * scale]`.
pub fn upsample_nearest_1d_into(x: &[f32], c: usize, t: usize, scale: usize, out: &mut [f32]) {
    let t_out = t * scale;
    for ch in 0..c {
        let src = &x[ch * t..(ch + 1) * t];
        let dst = &mut out[ch * t_out..(ch + 1) * t_out];
        for (i, &val) in src.iter().enumerate() {
            dst[i * scale..(i + 1) * scale].fill(val);
        }
    }
}

/// Nearest-neighbor 1D upsample `[C, T]` -> `[C, T * scale]`.
#[must_use]
pub fn upsample_nearest_1d(x: &[f32], c: usize, t: usize, scale: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; c * t * scale];
    upsample_nearest_1d_into(x, c, t, scale, &mut out);
    out
}

/// Linear 1D interpolation matching `PyTorch` `F.interpolate(..., mode='linear', align_corners=False)`,
/// writing into `out[..c * n_out]`.
pub fn interpolate_linear_1d_into(x: &[f32], c: usize, n_in: usize, n_out: usize, out: &mut [f32]) {
    if n_in == 0 || n_out == 0 {
        return;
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
}

/// Linear 1D interpolation matching `PyTorch` `F.interpolate(..., mode='linear', align_corners=False)`.
#[must_use]
pub fn interpolate_linear_1d(x: &[f32], c: usize, n_in: usize, n_out: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; c * n_out];
    interpolate_linear_1d_into(x, c, n_in, n_out, &mut out);
    out
}

/// `ReflectionPad1d((1, 0))` on channel-first `[C, T]` -> `out[..C * (T + 1)]`.
pub fn reflection_pad_left_1_into(x: &[f32], c: usize, t: usize, out: &mut [f32]) {
    let t_out = t + 1;
    for ch in 0..c {
        let src = &x[ch * t..(ch + 1) * t];
        let dst = &mut out[ch * t_out..(ch + 1) * t_out];
        dst[0] = if t > 1 { src[1] } else { src[0] };
        dst[1..].copy_from_slice(src);
    }
}

/// `ReflectionPad1d((1, 0))` on channel-first `[C, T]` -> `[C, T + 1]`.
#[must_use]
pub fn reflection_pad_left_1(x: &[f32], c: usize, t: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; c * (t + 1)];
    reflection_pad_left_1_into(x, c, t, &mut out);
    out
}

/// Transpose `[rows, cols]` -> `out[..rows * cols]` (`[cols, rows]`).
pub fn transpose_2d_into(x: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = x[r * cols + c];
        }
    }
}

/// Transpose `[rows, cols]` -> `[cols, rows]`.
#[must_use]
pub fn transpose_2d(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    transpose_2d_into(x, rows, cols, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gelu_new_matches_scalar_reference() {
        const SQRT_2_OVER_PI: f32 = 0.797_884_6;
        let mut x: Vec<f32> = (-200..=200).map(|i| (i as f32) * 0.05).collect();
        let expected: Vec<f32> = x
            .iter()
            .map(|&v| {
                let inner = SQRT_2_OVER_PI * (v + 0.044_715 * v * v * v);
                0.5 * v * (1.0 + inner.tanh())
            })
            .collect();
        gelu_new_inplace(&mut x);
        for (i, (&got, &want)) in x.iter().zip(expected.iter()).enumerate() {
            let err = (got - want).abs();
            assert!(
                err <= 1e-5,
                "gelu_new mismatch at {i}: got={got}, want={want}, err={err}"
            );
        }
    }

    #[test]
    fn snake1d_matches_scalar_reference_small_and_parallel() {
        for (c, t) in [(4, 37), (16, 2051)] {
            let alpha: Vec<f32> = (0..c).map(|ch| 0.25 + (ch as f32) * 0.17).collect();
            let mut x: Vec<f32> = (0..c * t)
                .map(|i| ((i as f32) * 0.013).sin() * 6.0)
                .collect();
            let mut expected = x.clone();
            for ch in 0..c {
                let a = alpha[ch];
                let inv_a = 1.0 / a;
                for v in &mut expected[ch * t..(ch + 1) * t] {
                    let s = (a * *v).sin();
                    *v += inv_a * s * s;
                }
            }
            snake1d_inplace(&mut x, c, t, &alpha);
            for (i, (&got, &want)) in x.iter().zip(expected.iter()).enumerate() {
                let err = (got - want).abs();
                assert!(
                    err <= 1e-5,
                    "snake1d ({c}x{t}) mismatch at {i}: got={got}, want={want}, err={err}"
                );
            }
        }
    }

    #[test]
    fn softmax_matches_scalar_reference() {
        let mut x: Vec<f32> = (-30..=30).map(|i| (i as f32) * 0.2).collect();
        let max_v = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut expected: Vec<f32> = x.iter().map(|&v| (v - max_v).exp()).collect();
        let sum: f32 = expected.iter().sum();
        for v in &mut expected {
            *v /= sum;
        }
        softmax_inplace(&mut x);
        let got_sum: f32 = x.iter().sum();
        assert!((got_sum - 1.0).abs() <= 1e-5, "softmax sum={got_sum}");
        for (i, (&got, &want)) in x.iter().zip(expected.iter()).enumerate() {
            let err = (got - want).abs();
            assert!(
                err <= 1e-5,
                "softmax mismatch at {i}: got={got}, want={want}, err={err}"
            );
        }
    }
}
