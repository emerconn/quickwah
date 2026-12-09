//! Runtime-dispatched SIMD kernels for Whistle's symmetric int8 4:1-GQA attention.
//!
//! Provides `AVX2`, `SSSE3`/`SSE4.1`, `ARM64 NEON+dotprod`, `ARM64 NEON`, and exact scalar
//! implementations for:
//! - [`quantize_symmetric_i8`]: symmetric `f32 -> i8` (`[-127, 127]`) quantization matching
//!   `cact_core::kernels::fake_quant8` bit-for-bit.
//! - [`dot_i8_i8`] and [`dot_i8_i8_4q`]: exact signed `i8 * i8 -> i32` dot products (single head
//!   and 4-head GQA grouped `8q:2kv` with a single `K` load feeding 4 `Q` heads), using
//!   `pabsb` + `psignb` + `pmaddubsw` + `pmaddwd` on x86-64 (`AVX2` / `SSSE3`) and
//!   `vdotq_s32` / `vmull_s8` + `vpadalq_s16` on ARM64 (`dotprod` / `NEON`).
//!   Exact for all symmetric int8 inputs `q ∈ [-127, 127], k ∈ [-128, 127]` with zero `i16`
//!   saturation (`2 * 128 * 127 = 32,512 <= 32,767`).
//! - [`axpy_f32_i8`] and [`axpy_f32_i8_4q`]: `f32` accumulation of `i8` values (single head and
//!   4-head GQA grouped with a single `i8 -> f32` `V` load feeding 4 `f32` accumulators), using
//!   IEEE-754 `add(d, mul(w, v))` for bit-exact parity across all backends.

use cact_core::kernels::round_away_from_zero;

/// Scalar reference symmetric int8 quantization (`qmax = 127`).
#[inline]
pub(crate) fn quantize_symmetric_i8_scalar(src: &[f32], dst: &mut [i8]) -> f32 {
    assert_eq!(src.len(), dst.len());
    let mut mx = 0.0f32;
    for &v in src {
        let av = v.abs();
        if av > mx {
            mx = av;
        }
    }
    if mx == 0.0 {
        dst.fill(0);
        return 0.0;
    }
    let scale = mx / 127.0;
    let inv_scale = 1.0 / scale;
    for (out, &v) in dst.iter_mut().zip(src.iter()) {
        *out = round_away_from_zero(v * inv_scale).clamp(-127.0, 127.0) as i8;
    }
    scale
}

/// Runtime-dispatched symmetric int8 quantization (`qmax = 127`).
#[inline]
pub(crate) fn quantize_symmetric_i8(src: &[f32], dst: &mut [i8]) -> f32 {
    assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support.
            #[allow(unsafe_code)]
            return unsafe { simd_x86::quantize_symmetric_i8_avx2(src, dst) };
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            return unsafe { simd_x86::quantize_symmetric_i8_sse41(src, dst) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Runtime check confirmed NEON support.
            #[allow(unsafe_code)]
            return unsafe { simd_aarch64::quantize_symmetric_i8_neon(src, dst) };
        }
    }
    quantize_symmetric_i8_scalar(src, dst)
}

/// Scalar reference exact `i8 * i8 -> i32` dot product.
#[inline]
#[must_use]
pub(crate) fn dot_i8_i8_scalar(a: &[i8], b: &[i8]) -> i32 {
    assert_eq!(a.len(), b.len());
    let mut sum = 0i32;
    for (&av, &bv) in a.iter().zip(b.iter()) {
        sum += i32::from(av) * i32::from(bv);
    }
    sum
}

/// Runtime-dispatched exact `i8 * i8 -> i32` dot product for symmetric int8 inputs
/// (`a ∈ [-127, 127]`, `b ∈ [-128, 127]`).
#[cfg(test)]
#[inline]
#[must_use]
pub(crate) fn dot_i8_i8(a: &[i8], b: &[i8]) -> i32 {
    assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support.
            #[allow(unsafe_code)]
            return unsafe { simd_x86::dot_i8_i8_avx2(a, b) };
        }
        if std::arch::is_x86_feature_detected!("ssse3") {
            // SAFETY: Runtime check confirmed SSSE3 support.
            #[allow(unsafe_code)]
            return unsafe { simd_x86::dot_i8_i8_ssse3(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: Runtime check confirmed NEON + dotprod support.
            #[allow(unsafe_code)]
            return unsafe { simd_aarch64::dot_i8_i8_dotprod(a, b) };
        }
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Runtime check confirmed NEON support.
            #[allow(unsafe_code)]
            return unsafe { simd_aarch64::dot_i8_i8_neon(a, b) };
        }
    }
    dot_i8_i8_scalar(a, b)
}

/// Scalar reference 4-head grouped exact `i8 * i8 -> i32` dot product.
#[inline]
#[must_use]
pub(crate) fn dot_i8_i8_4q_scalar(q4: &[i8], k: &[i8]) -> [i32; 4] {
    let dim = k.len();
    assert_eq!(q4.len(), 4 * dim);
    let mut out = [0i32; 4];
    for (h, acc) in out.iter_mut().enumerate() {
        let qh = &q4[h * dim..(h + 1) * dim];
        let mut sum = 0i32;
        for (&qv, &kv) in qh.iter().zip(k.iter()) {
            sum += i32::from(qv) * i32::from(kv);
        }
        *acc = sum;
    }
    out
}

/// Runtime-dispatched 4-head grouped exact `i8 * i8 -> i32` dot product (1 `K` load -> 4 `Q` dots)
/// for symmetric int8 inputs (`q4 ∈ [-127, 127]`, `k ∈ [-128, 127]`).
#[cfg(test)]
#[inline]
#[must_use]
pub(crate) fn dot_i8_i8_4q(q4: &[i8], k: &[i8]) -> [i32; 4] {
    assert_eq!(q4.len(), 4 * k.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support.
            #[allow(unsafe_code)]
            return unsafe { simd_x86::dot_i8_i8_4q_avx2(q4, k) };
        }
        if std::arch::is_x86_feature_detected!("ssse3") {
            // SAFETY: Runtime check confirmed SSSE3 support.
            #[allow(unsafe_code)]
            return unsafe { simd_x86::dot_i8_i8_4q_ssse3(q4, k) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: Runtime check confirmed NEON + dotprod support.
            #[allow(unsafe_code)]
            return unsafe { simd_aarch64::dot_i8_i8_4q_dotprod(q4, k) };
        }
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Runtime check confirmed NEON support.
            #[allow(unsafe_code)]
            return unsafe { simd_aarch64::dot_i8_i8_4q_neon(q4, k) };
        }
    }
    dot_i8_i8_4q_scalar(q4, k)
}

/// Scalar reference `dst[i] += weight_times_scale * f32::from(v_q[i])`.
#[inline]
pub(crate) fn axpy_f32_i8_scalar(dst: &mut [f32], v_q: &[i8], weight_times_scale: f32) {
    assert_eq!(dst.len(), v_q.len());
    for (d, &v) in dst.iter_mut().zip(v_q.iter()) {
        *d += weight_times_scale * f32::from(v);
    }
}

/// Runtime-dispatched `dst[i] += weight_times_scale * f32::from(v_q[i])`.
#[cfg(test)]
#[inline]
pub(crate) fn axpy_f32_i8(dst: &mut [f32], v_q: &[i8], weight_times_scale: f32) {
    assert_eq!(dst.len(), v_q.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::axpy_f32_i8_avx2(dst, v_q, weight_times_scale);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::axpy_f32_i8_sse41(dst, v_q, weight_times_scale);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Runtime check confirmed NEON support.
            #[allow(unsafe_code)]
            unsafe {
                simd_aarch64::axpy_f32_i8_neon(dst, v_q, weight_times_scale);
            }
            return;
        }
    }
    axpy_f32_i8_scalar(dst, v_q, weight_times_scale);
}

/// Scalar reference 4-head grouped `axpy_f32_i8`.
#[inline]
pub(crate) fn axpy_f32_i8_4q_scalar(dst4: &mut [f32], v_q: &[i8], weights_times_scale: [f32; 4]) {
    let dim = v_q.len();
    assert_eq!(dst4.len(), 4 * dim);
    for (h, &w) in weights_times_scale.iter().enumerate() {
        let dst = &mut dst4[h * dim..(h + 1) * dim];
        for (d, &v) in dst.iter_mut().zip(v_q.iter()) {
            *d += w * f32::from(v);
        }
    }
}

/// Runtime-dispatched 4-head grouped `axpy_f32_i8` (1 SIMD `i8 -> f32` load -> 4 accumulators).
#[cfg(test)]
#[inline]
pub(crate) fn axpy_f32_i8_4q(dst4: &mut [f32], v_q: &[i8], weights_times_scale: [f32; 4]) {
    assert_eq!(dst4.len(), 4 * v_q.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::axpy_f32_i8_4q_avx2(dst4, v_q, weights_times_scale);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::axpy_f32_i8_4q_sse41(dst4, v_q, weights_times_scale);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Runtime check confirmed NEON support.
            #[allow(unsafe_code)]
            unsafe {
                simd_aarch64::axpy_f32_i8_4q_neon(dst4, v_q, weights_times_scale);
            }
            return;
        }
    }
    axpy_f32_i8_4q_scalar(dst4, v_q, weights_times_scale);
}

/// Scalar reference sequence-level 4-head grouped attention scores.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attn_scores_i8_4q_scalar(
    q4: &[i8],
    q_scale_attn: [f32; 4],
    k_base: &[i8],
    k_stride: usize,
    k_scales_base: &[f32],
    k_scale_stride: usize,
    len: usize,
    dim: usize,
    s0: &mut [f32],
    s1: &mut [f32],
    s2: &mut [f32],
    s3: &mut [f32],
) {
    assert_eq!(q4.len(), 4 * dim);
    if len == 0 {
        return;
    }
    assert!(k_stride >= dim);
    assert!(k_scale_stride >= 1);
    assert!(k_base.len() >= (len - 1) * k_stride + dim);
    assert!(k_scales_base.len() > (len - 1) * k_scale_stride);
    assert!(s0.len() >= len && s1.len() >= len && s2.len() >= len && s3.len() >= len);

    for t in 0..len {
        let k_vec = &k_base[t * k_stride..t * k_stride + dim];
        let k_scale = k_scales_base[t * k_scale_stride];
        let dots = dot_i8_i8_4q_scalar(q4, k_vec);
        s0[t] = (dots[0] as f32) * (q_scale_attn[0] * k_scale);
        s1[t] = (dots[1] as f32) * (q_scale_attn[1] * k_scale);
        s2[t] = (dots[2] as f32) * (q_scale_attn[2] * k_scale);
        s3[t] = (dots[3] as f32) * (q_scale_attn[3] * k_scale);
    }
}

/// Runtime-dispatched sequence-level 4-head grouped attention scores.
///
/// Hoists runtime feature detection and pins all 4 query heads in SIMD registers across the
/// entire `0..len` key sweep, reducing 4 head dot products in parallel.
#[inline]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn attn_scores_i8_4q(
    q4: &[i8],
    q_scale_attn: [f32; 4],
    k_base: &[i8],
    k_stride: usize,
    k_scales_base: &[f32],
    k_scale_stride: usize,
    len: usize,
    dim: usize,
    s0: &mut [f32],
    s1: &mut [f32],
    s2: &mut [f32],
    s3: &mut [f32],
) {
    assert_eq!(q4.len(), 4 * dim);
    if len == 0 {
        return;
    }
    assert!(k_stride >= dim);
    assert!(k_scale_stride >= 1);
    assert!(k_base.len() >= (len - 1) * k_stride + dim);
    assert!(k_scales_base.len() > (len - 1) * k_scale_stride);
    assert!(s0.len() >= len && s1.len() >= len && s2.len() >= len && s3.len() >= len);

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support; all slice bounds verified above.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::attn_scores_i8_4q_avx2(
                    q4,
                    q_scale_attn,
                    k_base,
                    k_stride,
                    k_scales_base,
                    k_scale_stride,
                    len,
                    dim,
                    s0,
                    s1,
                    s2,
                    s3,
                );
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("ssse3") {
            // SAFETY: Runtime check confirmed SSSE3 support; all slice bounds verified above.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::attn_scores_i8_4q_ssse3(
                    q4,
                    q_scale_attn,
                    k_base,
                    k_stride,
                    k_scales_base,
                    k_scale_stride,
                    len,
                    dim,
                    s0,
                    s1,
                    s2,
                    s3,
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: Runtime check confirmed NEON + dotprod; all slice bounds verified above.
            #[allow(unsafe_code)]
            unsafe {
                simd_aarch64::attn_scores_i8_4q_dotprod(
                    q4,
                    q_scale_attn,
                    k_base,
                    k_stride,
                    k_scales_base,
                    k_scale_stride,
                    len,
                    dim,
                    s0,
                    s1,
                    s2,
                    s3,
                );
            }
            return;
        }
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Runtime check confirmed NEON; all slice bounds verified above.
            #[allow(unsafe_code)]
            unsafe {
                simd_aarch64::attn_scores_i8_4q_neon(
                    q4,
                    q_scale_attn,
                    k_base,
                    k_stride,
                    k_scales_base,
                    k_scale_stride,
                    len,
                    dim,
                    s0,
                    s1,
                    s2,
                    s3,
                );
            }
            return;
        }
    }
    attn_scores_i8_4q_scalar(
        q4,
        q_scale_attn,
        k_base,
        k_stride,
        k_scales_base,
        k_scale_stride,
        len,
        dim,
        s0,
        s1,
        s2,
        s3,
    );
}

/// Scalar reference sequence-level single-head attention scores.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attn_scores_i8_1q_scalar(
    q: &[i8],
    q_scale_attn: f32,
    k_base: &[i8],
    k_stride: usize,
    k_scales_base: &[f32],
    k_scale_stride: usize,
    len: usize,
    dim: usize,
    scores: &mut [f32],
) {
    assert_eq!(q.len(), dim);
    if len == 0 {
        return;
    }
    assert!(k_stride >= dim);
    assert!(k_scale_stride >= 1);
    assert!(k_base.len() >= (len - 1) * k_stride + dim);
    assert!(k_scales_base.len() > (len - 1) * k_scale_stride);
    assert!(scores.len() >= len);

    for t in 0..len {
        let k_vec = &k_base[t * k_stride..t * k_stride + dim];
        let k_scale = k_scales_base[t * k_scale_stride];
        scores[t] = (dot_i8_i8_scalar(q, k_vec) as f32) * (q_scale_attn * k_scale);
    }
}

/// Runtime-dispatched sequence-level single-head attention scores.
///
/// Hoists runtime feature detection, pins `q` in SIMD registers across the entire `0..len` key
/// sweep, and unrolls 4 key frames per iteration with vectorized 4-way horizontal reduction.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn attn_scores_i8_1q(
    q: &[i8],
    q_scale_attn: f32,
    k_base: &[i8],
    k_stride: usize,
    k_scales_base: &[f32],
    k_scale_stride: usize,
    len: usize,
    dim: usize,
    scores: &mut [f32],
) {
    assert_eq!(q.len(), dim);
    if len == 0 {
        return;
    }
    assert!(k_stride >= dim);
    assert!(k_scale_stride >= 1);
    assert!(k_base.len() >= (len - 1) * k_stride + dim);
    assert!(k_scales_base.len() > (len - 1) * k_scale_stride);
    assert!(scores.len() >= len);

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support; all slice bounds verified above.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::attn_scores_i8_1q_avx2(
                    q,
                    q_scale_attn,
                    k_base,
                    k_stride,
                    k_scales_base,
                    k_scale_stride,
                    len,
                    dim,
                    scores,
                );
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("ssse3") {
            // SAFETY: Runtime check confirmed SSSE3 support; all slice bounds verified above.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::attn_scores_i8_1q_ssse3(
                    q,
                    q_scale_attn,
                    k_base,
                    k_stride,
                    k_scales_base,
                    k_scale_stride,
                    len,
                    dim,
                    scores,
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: Runtime check confirmed NEON + dotprod; all slice bounds verified above.
            #[allow(unsafe_code)]
            unsafe {
                simd_aarch64::attn_scores_i8_1q_dotprod(
                    q,
                    q_scale_attn,
                    k_base,
                    k_stride,
                    k_scales_base,
                    k_scale_stride,
                    len,
                    dim,
                    scores,
                );
            }
            return;
        }
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Runtime check confirmed NEON; all slice bounds verified above.
            #[allow(unsafe_code)]
            unsafe {
                simd_aarch64::attn_scores_i8_1q_neon(
                    q,
                    q_scale_attn,
                    k_base,
                    k_stride,
                    k_scales_base,
                    k_scale_stride,
                    len,
                    dim,
                    scores,
                );
            }
            return;
        }
    }
    attn_scores_i8_1q_scalar(
        q,
        q_scale_attn,
        k_base,
        k_stride,
        k_scales_base,
        k_scale_stride,
        len,
        dim,
        scores,
    );
}

/// Scalar reference sequence-level 4-head grouped attention weighted value sum (overwrites `out4`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn attn_weighted_sum_i8_4q_scalar(
    out4: &mut [f32],
    v_base: &[i8],
    v_stride: usize,
    v_scales_base: &[f32],
    v_scale_stride: usize,
    s0: &[f32],
    s1: &[f32],
    s2: &[f32],
    s3: &[f32],
    len: usize,
    dim: usize,
) {
    assert_eq!(out4.len(), 4 * dim);
    out4.fill(0.0);
    if len == 0 {
        return;
    }
    assert!(v_stride >= dim);
    assert!(v_scale_stride >= 1);
    assert!(v_base.len() >= (len - 1) * v_stride + dim);
    assert!(v_scales_base.len() > (len - 1) * v_scale_stride);
    assert!(s0.len() >= len && s1.len() >= len && s2.len() >= len && s3.len() >= len);

    for t in 0..len {
        let v_vec = &v_base[t * v_stride..t * v_stride + dim];
        let v_scale = v_scales_base[t * v_scale_stride];
        axpy_f32_i8_4q_scalar(
            out4,
            v_vec,
            [
                s0[t] * v_scale,
                s1[t] * v_scale,
                s2[t] * v_scale,
                s3[t] * v_scale,
            ],
        );
    }
}

/// Runtime-dispatched sequence-level 4-head grouped attention weighted value sum.
///
/// Overwrites `out4` (`[4, dim]`) with `sum_{t=0..len} (s_h[t] * v_scale[t]) * v[t]`.
/// Hoists runtime dispatch, unpacks `v[t]` once for all 4 heads, and keeps output accumulators
/// tiled in SIMD registers (using FMA on AVX2+FMA and NEON) with zero inner-loop output stores.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn attn_weighted_sum_i8_4q(
    out4: &mut [f32],
    v_base: &[i8],
    v_stride: usize,
    v_scales_base: &[f32],
    v_scale_stride: usize,
    s0: &[f32],
    s1: &[f32],
    s2: &[f32],
    s3: &[f32],
    len: usize,
    dim: usize,
) {
    assert_eq!(out4.len(), 4 * dim);
    if len == 0 {
        out4.fill(0.0);
        return;
    }
    assert!(v_stride >= dim);
    assert!(v_scale_stride >= 1);
    assert!(v_base.len() >= (len - 1) * v_stride + dim);
    assert!(v_scales_base.len() > (len - 1) * v_scale_stride);
    assert!(s0.len() >= len && s1.len() >= len && s2.len() >= len && s3.len() >= len);

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check confirmed AVX2 + FMA; all slice bounds verified above.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::attn_weighted_sum_i8_4q_avx2_fma(
                    out4,
                    v_base,
                    v_stride,
                    v_scales_base,
                    v_scale_stride,
                    s0,
                    s1,
                    s2,
                    s3,
                    len,
                    dim,
                );
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1; all slice bounds verified above.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::attn_weighted_sum_i8_4q_sse41(
                    out4,
                    v_base,
                    v_stride,
                    v_scales_base,
                    v_scale_stride,
                    s0,
                    s1,
                    s2,
                    s3,
                    len,
                    dim,
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Runtime check confirmed NEON; all slice bounds verified above.
            #[allow(unsafe_code)]
            unsafe {
                simd_aarch64::attn_weighted_sum_i8_4q_neon(
                    out4,
                    v_base,
                    v_stride,
                    v_scales_base,
                    v_scale_stride,
                    s0,
                    s1,
                    s2,
                    s3,
                    len,
                    dim,
                );
            }
            return;
        }
    }
    attn_weighted_sum_i8_4q_scalar(
        out4,
        v_base,
        v_stride,
        v_scales_base,
        v_scale_stride,
        s0,
        s1,
        s2,
        s3,
        len,
        dim,
    );
}

/// Scalar reference sequence-level single-head attention weighted value sum (overwrites `out`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn attn_weighted_sum_i8_1q_scalar(
    out: &mut [f32],
    v_base: &[i8],
    v_stride: usize,
    v_scales_base: &[f32],
    v_scale_stride: usize,
    scores: &[f32],
    len: usize,
    dim: usize,
) {
    assert_eq!(out.len(), dim);
    out.fill(0.0);
    if len == 0 {
        return;
    }
    assert!(v_stride >= dim);
    assert!(v_scale_stride >= 1);
    assert!(v_base.len() >= (len - 1) * v_stride + dim);
    assert!(v_scales_base.len() > (len - 1) * v_scale_stride);
    assert!(scores.len() >= len);

    for t in 0..len {
        let v_vec = &v_base[t * v_stride..t * v_stride + dim];
        let v_scale = v_scales_base[t * v_scale_stride];
        axpy_f32_i8_scalar(out, v_vec, scores[t] * v_scale);
    }
}

/// Runtime-dispatched sequence-level single-head attention weighted value sum.
///
/// Overwrites `out` (`[dim]`) with `sum_{t=0..len} (scores[t] * v_scale[t]) * v[t]`.
/// Keeps all `dim = 64` accumulators live in SIMD registers across the entire `0..len` sweep
/// (using FMA on AVX2+FMA and NEON) with zero inner-loop output loads/stores.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn attn_weighted_sum_i8_1q(
    out: &mut [f32],
    v_base: &[i8],
    v_stride: usize,
    v_scales_base: &[f32],
    v_scale_stride: usize,
    scores: &[f32],
    len: usize,
    dim: usize,
) {
    assert_eq!(out.len(), dim);
    if len == 0 {
        out.fill(0.0);
        return;
    }
    assert!(v_stride >= dim);
    assert!(v_scale_stride >= 1);
    assert!(v_base.len() >= (len - 1) * v_stride + dim);
    assert!(v_scales_base.len() > (len - 1) * v_scale_stride);
    assert!(scores.len() >= len);

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check confirmed AVX2 + FMA; all slice bounds verified above.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::attn_weighted_sum_i8_1q_avx2_fma(
                    out,
                    v_base,
                    v_stride,
                    v_scales_base,
                    v_scale_stride,
                    scores,
                    len,
                    dim,
                );
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1; all slice bounds verified above.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::attn_weighted_sum_i8_1q_sse41(
                    out,
                    v_base,
                    v_stride,
                    v_scales_base,
                    v_scale_stride,
                    scores,
                    len,
                    dim,
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Runtime check confirmed NEON; all slice bounds verified above.
            #[allow(unsafe_code)]
            unsafe {
                simd_aarch64::attn_weighted_sum_i8_1q_neon(
                    out,
                    v_base,
                    v_stride,
                    v_scales_base,
                    v_scale_stride,
                    scores,
                    len,
                    dim,
                );
            }
            return;
        }
    }
    attn_weighted_sum_i8_1q_scalar(
        out,
        v_base,
        v_stride,
        v_scales_base,
        v_scale_stride,
        scores,
        len,
        dim,
    );
}

#[cfg(target_arch = "x86_64")]
#[allow(
    unsafe_code,
    clippy::cast_ptr_alignment,
    clippy::similar_names,
    clippy::too_many_lines
)]
pub(crate) mod simd_x86 {
    use std::arch::x86_64::{
        __m128, __m128i, __m256, __m256i, _CMP_LT_OQ, _mm_abs_epi8, _mm_add_epi32, _mm_add_ps,
        _mm_and_ps, _mm_castsi128_ps, _mm_cmplt_ps, _mm_cvtepi8_epi32, _mm_cvtepi32_ps,
        _mm_cvtsi32_si128, _mm_cvtsi128_si32, _mm_cvtss_f32, _mm_cvttps_epi32, _mm_floor_ps,
        _mm_hadd_epi32, _mm_loadl_epi64, _mm_loadu_ps, _mm_loadu_si128, _mm_madd_epi16,
        _mm_maddubs_epi16, _mm_max_ps, _mm_max_ss, _mm_min_ps, _mm_movehl_ps, _mm_mul_ps,
        _mm_or_ps, _mm_packs_epi16, _mm_packs_epi32, _mm_set_ps, _mm_set1_epi16, _mm_set1_epi32,
        _mm_set1_ps, _mm_setzero_ps, _mm_setzero_si128, _mm_shuffle_epi32, _mm_shuffle_ps,
        _mm_sign_epi8, _mm_srli_si128, _mm_storel_epi64, _mm_storeu_ps, _mm_storeu_si128,
        _mm_unpackhi_epi64, _mm256_abs_epi8, _mm256_add_epi32, _mm256_add_ps, _mm256_and_ps,
        _mm256_castps256_ps128, _mm256_castsi256_ps, _mm256_castsi256_si128, _mm256_cmp_ps,
        _mm256_cvtepi8_epi32, _mm256_cvtepi32_ps, _mm256_cvttps_epi32, _mm256_extractf128_ps,
        _mm256_extracti128_si256, _mm256_floor_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_max_ps, _mm256_min_ps,
        _mm256_mul_ps, _mm256_or_ps, _mm256_packs_epi32, _mm256_permute4x64_epi64,
        _mm256_set1_epi16, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_setzero_si256, _mm256_sign_epi8, _mm256_storeu_ps,
    };

    use cact_core::kernels::round_away_from_zero;

    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn hmax_ps_sse(v: __m128) -> f32 {
        let shuf = _mm_movehl_ps(v, v);
        let m1 = _mm_max_ps(v, shuf);
        let shuf2 = _mm_shuffle_ps::<0x01>(m1, m1);
        _mm_cvtss_f32(_mm_max_ss(m1, shuf2))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hmax_ps_avx2(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps::<1>(v);
        // SAFETY: AVX2 implies SSE2.
        unsafe { hmax_ps_sse(_mm_max_ps(lo, hi)) }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn hsum_epi32_sse(v: __m128i) -> i32 {
        let hi64 = _mm_unpackhi_epi64(v, v);
        let sum64 = _mm_add_epi32(v, hi64);
        let hi32 = _mm_shuffle_epi32::<0x01>(sum64);
        let sum32 = _mm_add_epi32(sum64, hi32);
        _mm_cvtsi128_si32(sum32)
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn quantize_symmetric_i8_avx2(src: &[f32], dst: &mut [i8]) -> f32 {
        assert_eq!(src.len(), dst.len());
        let len = src.len();
        let src_ptr = src.as_ptr();
        let dst_ptr = dst.as_mut_ptr();

        // SAFETY: AVX2 enabled; all loads/stores stay within `0..len`.
        unsafe {
            let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MAX));
            let sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MIN));
            let zero = _mm256_setzero_ps();
            let mut mx_v0 = zero;
            let mut mx_v1 = zero;

            let mut i = 0usize;
            while i + 16 <= len {
                let v0 = _mm256_loadu_ps(src_ptr.add(i));
                let v1 = _mm256_loadu_ps(src_ptr.add(i + 8));
                mx_v0 = _mm256_max_ps(mx_v0, _mm256_and_ps(v0, abs_mask));
                mx_v1 = _mm256_max_ps(mx_v1, _mm256_and_ps(v1, abs_mask));
                i += 16;
            }
            mx_v0 = _mm256_max_ps(mx_v0, mx_v1);
            while i + 8 <= len {
                let v = _mm256_loadu_ps(src_ptr.add(i));
                mx_v0 = _mm256_max_ps(mx_v0, _mm256_and_ps(v, abs_mask));
                i += 8;
            }

            let mut mx = hmax_ps_avx2(mx_v0);
            while i < len {
                let av = (*src_ptr.add(i)).abs();
                if av > mx {
                    mx = av;
                }
                i += 1;
            }
            if mx == 0.0 {
                dst.fill(0);
                return 0.0;
            }

            let scale = mx / 127.0;
            let inv_scale = 1.0 / scale;
            let inv_sc_v = _mm256_set1_ps(inv_scale);
            let half = _mm256_set1_ps(0.5);
            let neg_127 = _mm256_set1_ps(-127.0);
            let pos_127 = _mm256_set1_ps(127.0);

            let mut idx = 0usize;
            while idx + 16 <= len {
                let y0 = _mm256_mul_ps(_mm256_loadu_ps(src_ptr.add(idx)), inv_sc_v);
                let y1 = _mm256_mul_ps(_mm256_loadu_ps(src_ptr.add(idx + 8)), inv_sc_v);

                let neg0 = _mm256_and_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(y0, zero), sign_mask);
                let neg1 = _mm256_and_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(y1, zero), sign_mask);

                let r0 = _mm256_or_ps(
                    _mm256_floor_ps(_mm256_add_ps(_mm256_and_ps(y0, abs_mask), half)),
                    neg0,
                );
                let r1 = _mm256_or_ps(
                    _mm256_floor_ps(_mm256_add_ps(_mm256_and_ps(y1, abs_mask), half)),
                    neg1,
                );

                let c0 = _mm256_min_ps(_mm256_max_ps(r0, neg_127), pos_127);
                let c1 = _mm256_min_ps(_mm256_max_ps(r1, neg_127), pos_127);

                let q0 = _mm256_cvttps_epi32(c0);
                let q1 = _mm256_cvttps_epi32(c1);

                let p16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(q0, q1));
                let p8 = _mm_packs_epi16(
                    _mm256_castsi256_si128(p16),
                    _mm256_extracti128_si256::<1>(p16),
                );
                _mm_storeu_si128(dst_ptr.add(idx).cast::<__m128i>(), p8);
                idx += 16;
            }
            while idx + 8 <= len {
                let y = _mm256_mul_ps(_mm256_loadu_ps(src_ptr.add(idx)), inv_sc_v);
                let neg = _mm256_and_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(y, zero), sign_mask);
                let r = _mm256_or_ps(
                    _mm256_floor_ps(_mm256_add_ps(_mm256_and_ps(y, abs_mask), half)),
                    neg,
                );
                let q = _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(r, neg_127), pos_127));
                let p16 =
                    _mm_packs_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256::<1>(q));
                let p8 = _mm_packs_epi16(p16, p16);
                _mm_storel_epi64(dst_ptr.add(idx).cast::<__m128i>(), p8);
                idx += 8;
            }
            while idx < len {
                let v = *src_ptr.add(idx);
                *dst_ptr.add(idx) = round_away_from_zero(v * inv_scale).clamp(-127.0, 127.0) as i8;
                idx += 1;
            }
            scale
        }
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn quant4_sse41(
        v: __m128,
        inv_sc_v: __m128,
        zero: __m128,
        sign_mask: __m128,
        abs_mask: __m128,
        half: __m128,
        neg_127: __m128,
        pos_127: __m128,
    ) -> __m128i {
        let y = _mm_mul_ps(v, inv_sc_v);
        let neg = _mm_and_ps(_mm_cmplt_ps(y, zero), sign_mask);
        let r = _mm_or_ps(_mm_floor_ps(_mm_add_ps(_mm_and_ps(y, abs_mask), half)), neg);
        _mm_cvttps_epi32(_mm_min_ps(_mm_max_ps(r, neg_127), pos_127))
    }

    #[target_feature(enable = "sse4.1")]
    #[allow(clippy::too_many_lines)]
    pub unsafe fn quantize_symmetric_i8_sse41(src: &[f32], dst: &mut [i8]) -> f32 {
        assert_eq!(src.len(), dst.len());
        let len = src.len();
        let src_ptr = src.as_ptr();
        let dst_ptr = dst.as_mut_ptr();

        // SAFETY: SSE4.1 enabled; all loads/stores stay within `0..len`.
        unsafe {
            let abs_mask = _mm_castsi128_ps(_mm_set1_epi32(i32::MAX));
            let sign_mask = _mm_castsi128_ps(_mm_set1_epi32(i32::MIN));
            let zero = _mm_setzero_ps();
            let mut mx_v0 = zero;
            let mut mx_v1 = zero;

            let mut i = 0usize;
            while i + 8 <= len {
                let v0 = _mm_loadu_ps(src_ptr.add(i));
                let v1 = _mm_loadu_ps(src_ptr.add(i + 4));
                mx_v0 = _mm_max_ps(mx_v0, _mm_and_ps(v0, abs_mask));
                mx_v1 = _mm_max_ps(mx_v1, _mm_and_ps(v1, abs_mask));
                i += 8;
            }
            mx_v0 = _mm_max_ps(mx_v0, mx_v1);
            while i + 4 <= len {
                let v = _mm_loadu_ps(src_ptr.add(i));
                mx_v0 = _mm_max_ps(mx_v0, _mm_and_ps(v, abs_mask));
                i += 4;
            }

            let mut mx = hmax_ps_sse(mx_v0);
            while i < len {
                let av = (*src_ptr.add(i)).abs();
                if av > mx {
                    mx = av;
                }
                i += 1;
            }
            if mx == 0.0 {
                dst.fill(0);
                return 0.0;
            }

            let scale = mx / 127.0;
            let inv_scale = 1.0 / scale;
            let inv_sc_v = _mm_set1_ps(inv_scale);
            let half = _mm_set1_ps(0.5);
            let neg_127 = _mm_set1_ps(-127.0);
            let pos_127 = _mm_set1_ps(127.0);

            let mut idx = 0usize;
            while idx + 16 <= len {
                let q0 = quant4_sse41(
                    _mm_loadu_ps(src_ptr.add(idx)),
                    inv_sc_v,
                    zero,
                    sign_mask,
                    abs_mask,
                    half,
                    neg_127,
                    pos_127,
                );
                let q1 = quant4_sse41(
                    _mm_loadu_ps(src_ptr.add(idx + 4)),
                    inv_sc_v,
                    zero,
                    sign_mask,
                    abs_mask,
                    half,
                    neg_127,
                    pos_127,
                );
                let q2 = quant4_sse41(
                    _mm_loadu_ps(src_ptr.add(idx + 8)),
                    inv_sc_v,
                    zero,
                    sign_mask,
                    abs_mask,
                    half,
                    neg_127,
                    pos_127,
                );
                let q3 = quant4_sse41(
                    _mm_loadu_ps(src_ptr.add(idx + 12)),
                    inv_sc_v,
                    zero,
                    sign_mask,
                    abs_mask,
                    half,
                    neg_127,
                    pos_127,
                );
                let p8 = _mm_packs_epi16(_mm_packs_epi32(q0, q1), _mm_packs_epi32(q2, q3));
                _mm_storeu_si128(dst_ptr.add(idx).cast::<__m128i>(), p8);
                idx += 16;
            }
            while idx + 8 <= len {
                let q0 = quant4_sse41(
                    _mm_loadu_ps(src_ptr.add(idx)),
                    inv_sc_v,
                    zero,
                    sign_mask,
                    abs_mask,
                    half,
                    neg_127,
                    pos_127,
                );
                let q1 = quant4_sse41(
                    _mm_loadu_ps(src_ptr.add(idx + 4)),
                    inv_sc_v,
                    zero,
                    sign_mask,
                    abs_mask,
                    half,
                    neg_127,
                    pos_127,
                );
                let p16 = _mm_packs_epi32(q0, q1);
                let p8 = _mm_packs_epi16(p16, p16);
                _mm_storel_epi64(dst_ptr.add(idx).cast::<__m128i>(), p8);
                idx += 8;
            }
            while idx < len {
                let v = *src_ptr.add(idx);
                *dst_ptr.add(idx) = round_away_from_zero(v * inv_scale).clamp(-127.0, 127.0) as i8;
                idx += 1;
            }
            scale
        }
    }

    /// Exact `i8 * i8 -> i32` dot product using AVX2 `vpabsb` + `vpsignb` + `vpmaddubsw` + `vpmaddwd`.
    ///
    /// Exact for all `a ∈ [-127, 127]` and `b ∈ [-128, 127]` (zero `i16` saturation since
    /// `2 * 128 * 127 = 32,512 <= 32,767`).
    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_i8_i8_avx2(a: &[i8], b: &[i8]) -> i32 {
        assert_eq!(a.len(), b.len());
        let len = a.len();
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        // SAFETY: AVX2 (which implies SSSE3/SSE2) enabled; all loads stay within `0..len`.
        unsafe {
            let ones256 = _mm256_set1_epi16(1);
            let ones128 = _mm_set1_epi16(1);

            if len == 48 {
                let a_lo = _mm256_loadu_si256(a_ptr.cast::<__m256i>());
                let b_lo = _mm256_loadu_si256(b_ptr.cast::<__m256i>());
                let p_lo = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_abs_epi8(b_lo), _mm256_sign_epi8(a_lo, b_lo)),
                    ones256,
                );
                let a_hi = _mm_loadu_si128(a_ptr.add(32).cast::<__m128i>());
                let b_hi = _mm_loadu_si128(b_ptr.add(32).cast::<__m128i>());
                let p_hi = _mm_madd_epi16(
                    _mm_maddubs_epi16(_mm_abs_epi8(b_hi), _mm_sign_epi8(a_hi, b_hi)),
                    ones128,
                );
                let sum128 = _mm_add_epi32(
                    _mm_add_epi32(
                        _mm256_castsi256_si128(p_lo),
                        _mm256_extracti128_si256::<1>(p_lo),
                    ),
                    p_hi,
                );
                return hsum_epi32_sse(sum128);
            }

            let mut acc256 = _mm256_setzero_si256();
            let mut i = 0usize;
            while i + 32 <= len {
                let av = _mm256_loadu_si256(a_ptr.add(i).cast::<__m256i>());
                let bv = _mm256_loadu_si256(b_ptr.add(i).cast::<__m256i>());
                let prod16 = _mm256_maddubs_epi16(_mm256_abs_epi8(bv), _mm256_sign_epi8(av, bv));
                acc256 = _mm256_add_epi32(acc256, _mm256_madd_epi16(prod16, ones256));
                i += 32;
            }

            let mut acc128 = _mm_add_epi32(
                _mm256_castsi256_si128(acc256),
                _mm256_extracti128_si256::<1>(acc256),
            );
            while i + 16 <= len {
                let av = _mm_loadu_si128(a_ptr.add(i).cast::<__m128i>());
                let bv = _mm_loadu_si128(b_ptr.add(i).cast::<__m128i>());
                let prod16 = _mm_maddubs_epi16(_mm_abs_epi8(bv), _mm_sign_epi8(av, bv));
                acc128 = _mm_add_epi32(acc128, _mm_madd_epi16(prod16, ones128));
                i += 16;
            }

            let mut sum = hsum_epi32_sse(acc128);
            while i < len {
                sum += i32::from(*a_ptr.add(i)) * i32::from(*b_ptr.add(i));
                i += 1;
            }
            sum
        }
    }

    /// Exact `i8 * i8 -> i32` dot product using SSSE3 `pabsb` + `psignb` + `pmaddubsw` + `pmaddwd`.
    ///
    /// Exact for all `a ∈ [-127, 127]` and `b ∈ [-128, 127]` (zero `i16` saturation).
    #[target_feature(enable = "ssse3")]
    pub unsafe fn dot_i8_i8_ssse3(a: &[i8], b: &[i8]) -> i32 {
        assert_eq!(a.len(), b.len());
        let len = a.len();
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        // SAFETY: SSSE3 (which implies SSE2) enabled; all loads stay within `0..len`.
        unsafe {
            let ones = _mm_set1_epi16(1);
            if len == 48 {
                let a0 = _mm_loadu_si128(a_ptr.cast::<__m128i>());
                let b0 = _mm_loadu_si128(b_ptr.cast::<__m128i>());
                let p0 = _mm_madd_epi16(
                    _mm_maddubs_epi16(_mm_abs_epi8(b0), _mm_sign_epi8(a0, b0)),
                    ones,
                );

                let a1 = _mm_loadu_si128(a_ptr.add(16).cast::<__m128i>());
                let b1 = _mm_loadu_si128(b_ptr.add(16).cast::<__m128i>());
                let p1 = _mm_madd_epi16(
                    _mm_maddubs_epi16(_mm_abs_epi8(b1), _mm_sign_epi8(a1, b1)),
                    ones,
                );

                let a2 = _mm_loadu_si128(a_ptr.add(32).cast::<__m128i>());
                let b2 = _mm_loadu_si128(b_ptr.add(32).cast::<__m128i>());
                let p2 = _mm_madd_epi16(
                    _mm_maddubs_epi16(_mm_abs_epi8(b2), _mm_sign_epi8(a2, b2)),
                    ones,
                );

                return hsum_epi32_sse(_mm_add_epi32(_mm_add_epi32(p0, p1), p2));
            }

            let mut acc0 = _mm_setzero_si128();
            let mut acc1 = _mm_setzero_si128();
            let mut i = 0usize;
            while i + 32 <= len {
                let a0 = _mm_loadu_si128(a_ptr.add(i).cast::<__m128i>());
                let b0 = _mm_loadu_si128(b_ptr.add(i).cast::<__m128i>());
                let a1 = _mm_loadu_si128(a_ptr.add(i + 16).cast::<__m128i>());
                let b1 = _mm_loadu_si128(b_ptr.add(i + 16).cast::<__m128i>());
                acc0 = _mm_add_epi32(
                    acc0,
                    _mm_madd_epi16(
                        _mm_maddubs_epi16(_mm_abs_epi8(b0), _mm_sign_epi8(a0, b0)),
                        ones,
                    ),
                );
                acc1 = _mm_add_epi32(
                    acc1,
                    _mm_madd_epi16(
                        _mm_maddubs_epi16(_mm_abs_epi8(b1), _mm_sign_epi8(a1, b1)),
                        ones,
                    ),
                );
                i += 32;
            }
            acc0 = _mm_add_epi32(acc0, acc1);
            while i + 16 <= len {
                let av = _mm_loadu_si128(a_ptr.add(i).cast::<__m128i>());
                let bv = _mm_loadu_si128(b_ptr.add(i).cast::<__m128i>());
                acc0 = _mm_add_epi32(
                    acc0,
                    _mm_madd_epi16(
                        _mm_maddubs_epi16(_mm_abs_epi8(bv), _mm_sign_epi8(av, bv)),
                        ones,
                    ),
                );
                i += 16;
            }

            let mut sum = hsum_epi32_sse(acc0);
            while i < len {
                sum += i32::from(*a_ptr.add(i)) * i32::from(*b_ptr.add(i));
                i += 1;
            }
            sum
        }
    }

    /// 4-head grouped exact `i8 * i8 -> i32` dot product using AVX2 `vpmaddubsw` + `vpmaddwd`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_i8_i8_4q_avx2(q4: &[i8], k: &[i8]) -> [i32; 4] {
        let dim = k.len();
        assert_eq!(q4.len(), 4 * dim);
        let q_ptr = q4.as_ptr();
        let k_ptr = k.as_ptr();

        // SAFETY: AVX2 enabled; `q4.len() == 4 * dim` and `k.len() == dim` verified above.
        unsafe {
            let ones256 = _mm256_set1_epi16(1);
            let ones128 = _mm_set1_epi16(1);

            if dim == 48 {
                let k_lo = _mm256_loadu_si256(k_ptr.cast::<__m256i>());
                let k_lo_abs = _mm256_abs_epi8(k_lo);
                let k_hi = _mm_loadu_si128(k_ptr.add(32).cast::<__m128i>());
                let k_hi_abs = _mm_abs_epi8(k_hi);

                let mut out = [0i32; 4];
                for (h, slot) in out.iter_mut().enumerate() {
                    let qp = q_ptr.add(h * 48);
                    let q_lo = _mm256_loadu_si256(qp.cast::<__m256i>());
                    let p_lo = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(k_lo_abs, _mm256_sign_epi8(q_lo, k_lo)),
                        ones256,
                    );
                    let q_hi = _mm_loadu_si128(qp.add(32).cast::<__m128i>());
                    let p_hi = _mm_madd_epi16(
                        _mm_maddubs_epi16(k_hi_abs, _mm_sign_epi8(q_hi, k_hi)),
                        ones128,
                    );
                    let sum128 = _mm_add_epi32(
                        _mm_add_epi32(
                            _mm256_castsi256_si128(p_lo),
                            _mm256_extracti128_si256::<1>(p_lo),
                        ),
                        p_hi,
                    );
                    *slot = hsum_epi32_sse(sum128);
                }
                return out;
            }

            let mut acc256 = [_mm256_setzero_si256(); 4];
            let mut i = 0usize;
            while i + 32 <= dim {
                let kv = _mm256_loadu_si256(k_ptr.add(i).cast::<__m256i>());
                let k_abs = _mm256_abs_epi8(kv);
                for (h, a) in acc256.iter_mut().enumerate() {
                    let qv = _mm256_loadu_si256(q_ptr.add(h * dim + i).cast::<__m256i>());
                    let p16 = _mm256_maddubs_epi16(k_abs, _mm256_sign_epi8(qv, kv));
                    *a = _mm256_add_epi32(*a, _mm256_madd_epi16(p16, ones256));
                }
                i += 32;
            }

            let mut acc128 = [
                _mm_add_epi32(
                    _mm256_castsi256_si128(acc256[0]),
                    _mm256_extracti128_si256::<1>(acc256[0]),
                ),
                _mm_add_epi32(
                    _mm256_castsi256_si128(acc256[1]),
                    _mm256_extracti128_si256::<1>(acc256[1]),
                ),
                _mm_add_epi32(
                    _mm256_castsi256_si128(acc256[2]),
                    _mm256_extracti128_si256::<1>(acc256[2]),
                ),
                _mm_add_epi32(
                    _mm256_castsi256_si128(acc256[3]),
                    _mm256_extracti128_si256::<1>(acc256[3]),
                ),
            ];
            while i + 16 <= dim {
                let kv = _mm_loadu_si128(k_ptr.add(i).cast::<__m128i>());
                let k_abs = _mm_abs_epi8(kv);
                for (h, a) in acc128.iter_mut().enumerate() {
                    let qv = _mm_loadu_si128(q_ptr.add(h * dim + i).cast::<__m128i>());
                    let p16 = _mm_maddubs_epi16(k_abs, _mm_sign_epi8(qv, kv));
                    *a = _mm_add_epi32(*a, _mm_madd_epi16(p16, ones128));
                }
                i += 16;
            }

            let mut out = [0i32; 4];
            for h in 0..4 {
                let mut sum = hsum_epi32_sse(acc128[h]);
                let mut j = i;
                while j < dim {
                    sum += i32::from(*q_ptr.add(h * dim + j)) * i32::from(*k_ptr.add(j));
                    j += 1;
                }
                out[h] = sum;
            }
            out
        }
    }

    /// 4-head grouped exact `i8 * i8 -> i32` dot product using SSSE3 `pmaddubsw` + `pmaddwd`.
    #[target_feature(enable = "ssse3")]
    pub unsafe fn dot_i8_i8_4q_ssse3(q4: &[i8], k: &[i8]) -> [i32; 4] {
        let dim = k.len();
        assert_eq!(q4.len(), 4 * dim);
        let q_ptr = q4.as_ptr();
        let k_ptr = k.as_ptr();

        // SAFETY: SSSE3 enabled; `q4.len() == 4 * dim` and `k.len() == dim` verified above.
        unsafe {
            let ones = _mm_set1_epi16(1);

            if dim == 48 {
                let k0 = _mm_loadu_si128(k_ptr.cast::<__m128i>());
                let ka0 = _mm_abs_epi8(k0);
                let k1 = _mm_loadu_si128(k_ptr.add(16).cast::<__m128i>());
                let ka1 = _mm_abs_epi8(k1);
                let k2 = _mm_loadu_si128(k_ptr.add(32).cast::<__m128i>());
                let ka2 = _mm_abs_epi8(k2);

                let mut out = [0i32; 4];
                for (h, slot) in out.iter_mut().enumerate() {
                    let qp = q_ptr.add(h * 48);
                    let q0 = _mm_loadu_si128(qp.cast::<__m128i>());
                    let q1 = _mm_loadu_si128(qp.add(16).cast::<__m128i>());
                    let q2 = _mm_loadu_si128(qp.add(32).cast::<__m128i>());
                    let p0 = _mm_madd_epi16(_mm_maddubs_epi16(ka0, _mm_sign_epi8(q0, k0)), ones);
                    let p1 = _mm_madd_epi16(_mm_maddubs_epi16(ka1, _mm_sign_epi8(q1, k1)), ones);
                    let p2 = _mm_madd_epi16(_mm_maddubs_epi16(ka2, _mm_sign_epi8(q2, k2)), ones);
                    *slot = hsum_epi32_sse(_mm_add_epi32(_mm_add_epi32(p0, p1), p2));
                }
                return out;
            }

            let mut acc = [_mm_setzero_si128(); 4];
            let mut i = 0usize;
            while i + 16 <= dim {
                let kv = _mm_loadu_si128(k_ptr.add(i).cast::<__m128i>());
                let ka = _mm_abs_epi8(kv);
                for (h, a) in acc.iter_mut().enumerate() {
                    let qv = _mm_loadu_si128(q_ptr.add(h * dim + i).cast::<__m128i>());
                    let p16 = _mm_maddubs_epi16(ka, _mm_sign_epi8(qv, kv));
                    *a = _mm_add_epi32(*a, _mm_madd_epi16(p16, ones));
                }
                i += 16;
            }

            let mut out = [0i32; 4];
            for h in 0..4 {
                let mut sum = hsum_epi32_sse(acc[h]);
                let mut j = i;
                while j < dim {
                    sum += i32::from(*q_ptr.add(h * dim + j)) * i32::from(*k_ptr.add(j));
                    j += 1;
                }
                out[h] = sum;
            }
            out
        }
    }

    #[cfg(test)]
    #[target_feature(enable = "avx2")]
    pub unsafe fn axpy_f32_i8_avx2(dst: &mut [f32], v_q: &[i8], weight_times_scale: f32) {
        assert_eq!(dst.len(), v_q.len());
        let len = dst.len();
        let d_ptr = dst.as_mut_ptr();
        let v_ptr = v_q.as_ptr();

        // SAFETY: AVX2 enabled; all loads/stores stay within `0..len`.
        // Uses IEEE-754 `add(d, mul(w, v))` to preserve bit-exact parity with scalar/SSE4.1/NEON.
        unsafe {
            let wv = _mm256_set1_ps(weight_times_scale);
            let mut i = 0usize;
            while i + 16 <= len {
                let v16 = _mm_loadu_si128(v_ptr.add(i).cast::<__m128i>());
                let vf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v16));
                let vf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(v16)));
                let d0 = _mm256_loadu_ps(d_ptr.add(i));
                let d1 = _mm256_loadu_ps(d_ptr.add(i + 8));
                _mm256_storeu_ps(d_ptr.add(i), _mm256_add_ps(d0, _mm256_mul_ps(wv, vf0)));
                _mm256_storeu_ps(d_ptr.add(i + 8), _mm256_add_ps(d1, _mm256_mul_ps(wv, vf1)));
                i += 16;
            }
            while i + 8 <= len {
                let v8 = _mm_loadl_epi64(v_ptr.add(i).cast::<__m128i>());
                let vf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v8));
                let d = _mm256_loadu_ps(d_ptr.add(i));
                _mm256_storeu_ps(d_ptr.add(i), _mm256_add_ps(d, _mm256_mul_ps(wv, vf)));
                i += 8;
            }
            while i < len {
                *d_ptr.add(i) += weight_times_scale * f32::from(*v_ptr.add(i));
                i += 1;
            }
        }
    }

    #[cfg(test)]
    #[target_feature(enable = "sse4.1")]
    pub unsafe fn axpy_f32_i8_sse41(dst: &mut [f32], v_q: &[i8], weight_times_scale: f32) {
        assert_eq!(dst.len(), v_q.len());
        let len = dst.len();
        let d_ptr = dst.as_mut_ptr();
        let v_ptr = v_q.as_ptr();

        // SAFETY: SSE4.1 enabled; all loads/stores stay within `0..len`.
        unsafe {
            let wv = _mm_set1_ps(weight_times_scale);
            let mut i = 0usize;
            while i + 16 <= len {
                let v16 = _mm_loadu_si128(v_ptr.add(i).cast::<__m128i>());
                let vf0 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(v16));
                let vf1 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128::<4>(v16)));
                let vf2 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128::<8>(v16)));
                let vf3 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128::<12>(v16)));

                let d0 = _mm_loadu_ps(d_ptr.add(i));
                let d1 = _mm_loadu_ps(d_ptr.add(i + 4));
                let d2 = _mm_loadu_ps(d_ptr.add(i + 8));
                let d3 = _mm_loadu_ps(d_ptr.add(i + 12));

                _mm_storeu_ps(d_ptr.add(i), _mm_add_ps(d0, _mm_mul_ps(wv, vf0)));
                _mm_storeu_ps(d_ptr.add(i + 4), _mm_add_ps(d1, _mm_mul_ps(wv, vf1)));
                _mm_storeu_ps(d_ptr.add(i + 8), _mm_add_ps(d2, _mm_mul_ps(wv, vf2)));
                _mm_storeu_ps(d_ptr.add(i + 12), _mm_add_ps(d3, _mm_mul_ps(wv, vf3)));
                i += 16;
            }
            while i + 4 <= len {
                let bits = std::ptr::read_unaligned(v_ptr.add(i).cast::<i32>());
                let vf = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_cvtsi32_si128(bits)));
                let d = _mm_loadu_ps(d_ptr.add(i));
                _mm_storeu_ps(d_ptr.add(i), _mm_add_ps(d, _mm_mul_ps(wv, vf)));
                i += 4;
            }
            while i < len {
                *d_ptr.add(i) += weight_times_scale * f32::from(*v_ptr.add(i));
                i += 1;
            }
        }
    }

    #[cfg(test)]
    #[target_feature(enable = "avx2")]
    pub unsafe fn axpy_f32_i8_4q_avx2(dst4: &mut [f32], v_q: &[i8], weights_times_scale: [f32; 4]) {
        let dim = v_q.len();
        assert_eq!(dst4.len(), 4 * dim);
        let d_ptr = dst4.as_mut_ptr();
        let v_ptr = v_q.as_ptr();

        // SAFETY: AVX2 enabled; `dst4.len() == 4 * dim` and `v_q.len() == dim` verified above.
        unsafe {
            let w = [
                _mm256_set1_ps(weights_times_scale[0]),
                _mm256_set1_ps(weights_times_scale[1]),
                _mm256_set1_ps(weights_times_scale[2]),
                _mm256_set1_ps(weights_times_scale[3]),
            ];

            let mut i = 0usize;
            while i + 16 <= dim {
                let v16 = _mm_loadu_si128(v_ptr.add(i).cast::<__m128i>());
                let vf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v16));
                let vf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(v16)));

                for (h, &wh) in w.iter().enumerate() {
                    let dp = d_ptr.add(h * dim + i);
                    let d0 = _mm256_loadu_ps(dp);
                    let d1 = _mm256_loadu_ps(dp.add(8));
                    _mm256_storeu_ps(dp, _mm256_add_ps(d0, _mm256_mul_ps(wh, vf0)));
                    _mm256_storeu_ps(dp.add(8), _mm256_add_ps(d1, _mm256_mul_ps(wh, vf1)));
                }
                i += 16;
            }
            while i + 8 <= dim {
                let v8 = _mm_loadl_epi64(v_ptr.add(i).cast::<__m128i>());
                let vf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v8));
                for (h, &wh) in w.iter().enumerate() {
                    let dp = d_ptr.add(h * dim + i);
                    let d = _mm256_loadu_ps(dp);
                    _mm256_storeu_ps(dp, _mm256_add_ps(d, _mm256_mul_ps(wh, vf)));
                }
                i += 8;
            }
            while i < dim {
                let vf = f32::from(*v_ptr.add(i));
                for (h, &ws) in weights_times_scale.iter().enumerate() {
                    *d_ptr.add(h * dim + i) += ws * vf;
                }
                i += 1;
            }
        }
    }

    #[cfg(test)]
    #[target_feature(enable = "sse4.1")]
    pub unsafe fn axpy_f32_i8_4q_sse41(
        dst4: &mut [f32],
        v_q: &[i8],
        weights_times_scale: [f32; 4],
    ) {
        let dim = v_q.len();
        assert_eq!(dst4.len(), 4 * dim);
        let d_ptr = dst4.as_mut_ptr();
        let v_ptr = v_q.as_ptr();

        // SAFETY: SSE4.1 enabled; `dst4.len() == 4 * dim` and `v_q.len() == dim` verified above.
        unsafe {
            let w = [
                _mm_set1_ps(weights_times_scale[0]),
                _mm_set1_ps(weights_times_scale[1]),
                _mm_set1_ps(weights_times_scale[2]),
                _mm_set1_ps(weights_times_scale[3]),
            ];

            let mut i = 0usize;
            while i + 16 <= dim {
                let v16 = _mm_loadu_si128(v_ptr.add(i).cast::<__m128i>());
                let vf0 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(v16));
                let vf1 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128::<4>(v16)));
                let vf2 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128::<8>(v16)));
                let vf3 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128::<12>(v16)));

                for (h, &wh) in w.iter().enumerate() {
                    let dp = d_ptr.add(h * dim + i);
                    let d0 = _mm_loadu_ps(dp);
                    let d1 = _mm_loadu_ps(dp.add(4));
                    let d2 = _mm_loadu_ps(dp.add(8));
                    let d3 = _mm_loadu_ps(dp.add(12));
                    _mm_storeu_ps(dp, _mm_add_ps(d0, _mm_mul_ps(wh, vf0)));
                    _mm_storeu_ps(dp.add(4), _mm_add_ps(d1, _mm_mul_ps(wh, vf1)));
                    _mm_storeu_ps(dp.add(8), _mm_add_ps(d2, _mm_mul_ps(wh, vf2)));
                    _mm_storeu_ps(dp.add(12), _mm_add_ps(d3, _mm_mul_ps(wh, vf3)));
                }
                i += 16;
            }
            while i + 4 <= dim {
                let bits = std::ptr::read_unaligned(v_ptr.add(i).cast::<i32>());
                let vf = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_cvtsi32_si128(bits)));
                for (h, &wh) in w.iter().enumerate() {
                    let dp = d_ptr.add(h * dim + i);
                    let d = _mm_loadu_ps(dp);
                    _mm_storeu_ps(dp, _mm_add_ps(d, _mm_mul_ps(wh, vf)));
                }
                i += 4;
            }
            while i < dim {
                let vf = f32::from(*v_ptr.add(i));
                for (h, &ws) in weights_times_scale.iter().enumerate() {
                    *d_ptr.add(h * dim + i) += ws * vf;
                }
                i += 1;
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn dot48_partial_avx2(
        q_lo: __m256i,
        q_hi: __m128i,
        k_lo: __m256i,
        ka_lo: __m256i,
        k_hi: __m128i,
        ka_hi: __m128i,
        ones256: __m256i,
        ones128: __m128i,
    ) -> __m128i {
        let p_lo = _mm256_madd_epi16(
            _mm256_maddubs_epi16(ka_lo, _mm256_sign_epi8(q_lo, k_lo)),
            ones256,
        );
        let p_hi = _mm_madd_epi16(_mm_maddubs_epi16(ka_hi, _mm_sign_epi8(q_hi, k_hi)), ones128);
        _mm_add_epi32(
            _mm_add_epi32(
                _mm256_castsi256_si128(p_lo),
                _mm256_extracti128_si256::<1>(p_lo),
            ),
            p_hi,
        )
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn hsum4_epi32_ssse3(s0: __m128i, s1: __m128i, s2: __m128i, s3: __m128i) -> __m128i {
        let h01 = _mm_hadd_epi32(s0, s1);
        let h23 = _mm_hadd_epi32(s2, s3);
        _mm_hadd_epi32(h01, h23)
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn_scores_i8_4q_avx2(
        q4: &[i8],
        q_scale_attn: [f32; 4],
        k_base: &[i8],
        k_stride: usize,
        k_scales_base: &[f32],
        k_scale_stride: usize,
        len: usize,
        dim: usize,
        s0: &mut [f32],
        s1: &mut [f32],
        s2: &mut [f32],
        s3: &mut [f32],
    ) {
        if dim != 48 {
            // SAFETY: AVX2 enabled; caller verified all slice bounds.
            unsafe {
                for t in 0..len {
                    let k_vec = &k_base[t * k_stride..t * k_stride + dim];
                    let k_scale = *k_scales_base.get_unchecked(t * k_scale_stride);
                    let dots = dot_i8_i8_4q_avx2(q4, k_vec);
                    *s0.get_unchecked_mut(t) = (dots[0] as f32) * (q_scale_attn[0] * k_scale);
                    *s1.get_unchecked_mut(t) = (dots[1] as f32) * (q_scale_attn[1] * k_scale);
                    *s2.get_unchecked_mut(t) = (dots[2] as f32) * (q_scale_attn[2] * k_scale);
                    *s3.get_unchecked_mut(t) = (dots[3] as f32) * (q_scale_attn[3] * k_scale);
                }
            }
            return;
        }

        let q_ptr = q4.as_ptr();
        let k_ptr = k_base.as_ptr();
        let ks_ptr = k_scales_base.as_ptr();
        let s0_ptr = s0.as_mut_ptr();
        let s1_ptr = s1.as_mut_ptr();
        let s2_ptr = s2.as_mut_ptr();
        let s3_ptr = s3.as_mut_ptr();

        // SAFETY: AVX2 (implies SSSE3/SSE2) enabled; caller verified all bounds for `dim == 48`.
        unsafe {
            let ones256 = _mm256_set1_epi16(1);
            let ones128 = _mm_set1_epi16(1);
            let q_scale_v = _mm_set_ps(
                q_scale_attn[3],
                q_scale_attn[2],
                q_scale_attn[1],
                q_scale_attn[0],
            );

            let q0_lo = _mm256_loadu_si256(q_ptr.cast::<__m256i>());
            let q0_hi = _mm_loadu_si128(q_ptr.add(32).cast::<__m128i>());
            let q1_lo = _mm256_loadu_si256(q_ptr.add(48).cast::<__m256i>());
            let q1_hi = _mm_loadu_si128(q_ptr.add(80).cast::<__m128i>());
            let q2_lo = _mm256_loadu_si256(q_ptr.add(96).cast::<__m256i>());
            let q2_hi = _mm_loadu_si128(q_ptr.add(128).cast::<__m128i>());
            let q3_lo = _mm256_loadu_si256(q_ptr.add(144).cast::<__m256i>());
            let q3_hi = _mm_loadu_si128(q_ptr.add(176).cast::<__m128i>());

            let mut tmp = [0.0f32; 4];
            for t in 0..len {
                let kp = k_ptr.add(t * k_stride);
                let k_lo = _mm256_loadu_si256(kp.cast::<__m256i>());
                let ka_lo = _mm256_abs_epi8(k_lo);
                let k_hi = _mm_loadu_si128(kp.add(32).cast::<__m128i>());
                let ka_hi = _mm_abs_epi8(k_hi);

                let p0 =
                    dot48_partial_avx2(q0_lo, q0_hi, k_lo, ka_lo, k_hi, ka_hi, ones256, ones128);
                let p1 =
                    dot48_partial_avx2(q1_lo, q1_hi, k_lo, ka_lo, k_hi, ka_hi, ones256, ones128);
                let p2 =
                    dot48_partial_avx2(q2_lo, q2_hi, k_lo, ka_lo, k_hi, ka_hi, ones256, ones128);
                let p3 =
                    dot48_partial_avx2(q3_lo, q3_hi, k_lo, ka_lo, k_hi, ka_hi, ones256, ones128);

                let dots4 = hsum4_epi32_ssse3(p0, p1, p2, p3);
                let ks = _mm_set1_ps(*ks_ptr.add(t * k_scale_stride));
                let sc = _mm_mul_ps(_mm_cvtepi32_ps(dots4), _mm_mul_ps(q_scale_v, ks));
                _mm_storeu_ps(tmp.as_mut_ptr(), sc);
                *s0_ptr.add(t) = tmp[0];
                *s1_ptr.add(t) = tmp[1];
                *s2_ptr.add(t) = tmp[2];
                *s3_ptr.add(t) = tmp[3];
            }
        }
    }

    #[target_feature(enable = "ssse3")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn_scores_i8_4q_ssse3(
        q4: &[i8],
        q_scale_attn: [f32; 4],
        k_base: &[i8],
        k_stride: usize,
        k_scales_base: &[f32],
        k_scale_stride: usize,
        len: usize,
        dim: usize,
        s0: &mut [f32],
        s1: &mut [f32],
        s2: &mut [f32],
        s3: &mut [f32],
    ) {
        if dim != 48 {
            // SAFETY: SSSE3 enabled; caller verified all slice bounds.
            unsafe {
                for t in 0..len {
                    let k_vec = &k_base[t * k_stride..t * k_stride + dim];
                    let k_scale = *k_scales_base.get_unchecked(t * k_scale_stride);
                    let dots = dot_i8_i8_4q_ssse3(q4, k_vec);
                    *s0.get_unchecked_mut(t) = (dots[0] as f32) * (q_scale_attn[0] * k_scale);
                    *s1.get_unchecked_mut(t) = (dots[1] as f32) * (q_scale_attn[1] * k_scale);
                    *s2.get_unchecked_mut(t) = (dots[2] as f32) * (q_scale_attn[2] * k_scale);
                    *s3.get_unchecked_mut(t) = (dots[3] as f32) * (q_scale_attn[3] * k_scale);
                }
            }
            return;
        }

        let q_ptr = q4.as_ptr();
        let k_ptr = k_base.as_ptr();
        let ks_ptr = k_scales_base.as_ptr();
        let s0_ptr = s0.as_mut_ptr();
        let s1_ptr = s1.as_mut_ptr();
        let s2_ptr = s2.as_mut_ptr();
        let s3_ptr = s3.as_mut_ptr();

        // SAFETY: SSSE3 enabled; caller verified all bounds for `dim == 48`.
        unsafe {
            let ones = _mm_set1_epi16(1);
            let q_scale_v = _mm_set_ps(
                q_scale_attn[3],
                q_scale_attn[2],
                q_scale_attn[1],
                q_scale_attn[0],
            );

            let mut tmp = [0.0f32; 4];
            for t in 0..len {
                let kp = k_ptr.add(t * k_stride);

                let k0 = _mm_loadu_si128(kp.cast::<__m128i>());
                let ka0 = _mm_abs_epi8(k0);
                let mut acc0 = _mm_madd_epi16(
                    _mm_maddubs_epi16(ka0, _mm_sign_epi8(_mm_loadu_si128(q_ptr.cast()), k0)),
                    ones,
                );
                let mut acc1 = _mm_madd_epi16(
                    _mm_maddubs_epi16(
                        ka0,
                        _mm_sign_epi8(_mm_loadu_si128(q_ptr.add(48).cast()), k0),
                    ),
                    ones,
                );
                let mut acc2 = _mm_madd_epi16(
                    _mm_maddubs_epi16(
                        ka0,
                        _mm_sign_epi8(_mm_loadu_si128(q_ptr.add(96).cast()), k0),
                    ),
                    ones,
                );
                let mut acc3 = _mm_madd_epi16(
                    _mm_maddubs_epi16(
                        ka0,
                        _mm_sign_epi8(_mm_loadu_si128(q_ptr.add(144).cast()), k0),
                    ),
                    ones,
                );

                let k1 = _mm_loadu_si128(kp.add(16).cast::<__m128i>());
                let ka1 = _mm_abs_epi8(k1);
                acc0 = _mm_add_epi32(
                    acc0,
                    _mm_madd_epi16(
                        _mm_maddubs_epi16(
                            ka1,
                            _mm_sign_epi8(_mm_loadu_si128(q_ptr.add(16).cast()), k1),
                        ),
                        ones,
                    ),
                );
                acc1 = _mm_add_epi32(
                    acc1,
                    _mm_madd_epi16(
                        _mm_maddubs_epi16(
                            ka1,
                            _mm_sign_epi8(_mm_loadu_si128(q_ptr.add(64).cast()), k1),
                        ),
                        ones,
                    ),
                );
                acc2 = _mm_add_epi32(
                    acc2,
                    _mm_madd_epi16(
                        _mm_maddubs_epi16(
                            ka1,
                            _mm_sign_epi8(_mm_loadu_si128(q_ptr.add(112).cast()), k1),
                        ),
                        ones,
                    ),
                );
                acc3 = _mm_add_epi32(
                    acc3,
                    _mm_madd_epi16(
                        _mm_maddubs_epi16(
                            ka1,
                            _mm_sign_epi8(_mm_loadu_si128(q_ptr.add(160).cast()), k1),
                        ),
                        ones,
                    ),
                );

                let k2 = _mm_loadu_si128(kp.add(32).cast::<__m128i>());
                let ka2 = _mm_abs_epi8(k2);
                acc0 = _mm_add_epi32(
                    acc0,
                    _mm_madd_epi16(
                        _mm_maddubs_epi16(
                            ka2,
                            _mm_sign_epi8(_mm_loadu_si128(q_ptr.add(32).cast()), k2),
                        ),
                        ones,
                    ),
                );
                acc1 = _mm_add_epi32(
                    acc1,
                    _mm_madd_epi16(
                        _mm_maddubs_epi16(
                            ka2,
                            _mm_sign_epi8(_mm_loadu_si128(q_ptr.add(80).cast()), k2),
                        ),
                        ones,
                    ),
                );
                acc2 = _mm_add_epi32(
                    acc2,
                    _mm_madd_epi16(
                        _mm_maddubs_epi16(
                            ka2,
                            _mm_sign_epi8(_mm_loadu_si128(q_ptr.add(128).cast()), k2),
                        ),
                        ones,
                    ),
                );
                acc3 = _mm_add_epi32(
                    acc3,
                    _mm_madd_epi16(
                        _mm_maddubs_epi16(
                            ka2,
                            _mm_sign_epi8(_mm_loadu_si128(q_ptr.add(176).cast()), k2),
                        ),
                        ones,
                    ),
                );

                let dots4 = hsum4_epi32_ssse3(acc0, acc1, acc2, acc3);
                let ks = _mm_set1_ps(*ks_ptr.add(t * k_scale_stride));
                let sc = _mm_mul_ps(_mm_cvtepi32_ps(dots4), _mm_mul_ps(q_scale_v, ks));
                _mm_storeu_ps(tmp.as_mut_ptr(), sc);
                *s0_ptr.add(t) = tmp[0];
                *s1_ptr.add(t) = tmp[1];
                *s2_ptr.add(t) = tmp[2];
                *s3_ptr.add(t) = tmp[3];
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn_scores_i8_1q_avx2(
        q: &[i8],
        q_scale_attn: f32,
        k_base: &[i8],
        k_stride: usize,
        k_scales_base: &[f32],
        k_scale_stride: usize,
        len: usize,
        dim: usize,
        scores: &mut [f32],
    ) {
        if dim != 48 {
            // SAFETY: AVX2 enabled; caller verified all slice bounds.
            unsafe {
                for t in 0..len {
                    let k_vec = &k_base[t * k_stride..t * k_stride + dim];
                    let k_scale = *k_scales_base.get_unchecked(t * k_scale_stride);
                    *scores.get_unchecked_mut(t) =
                        (dot_i8_i8_avx2(q, k_vec) as f32) * (q_scale_attn * k_scale);
                }
            }
            return;
        }

        let q_ptr = q.as_ptr();
        let k_ptr = k_base.as_ptr();
        let ks_ptr = k_scales_base.as_ptr();
        let s_ptr = scores.as_mut_ptr();

        // SAFETY: AVX2 enabled; caller verified all bounds for `dim == 48`.
        unsafe {
            let ones256 = _mm256_set1_epi16(1);
            let ones128 = _mm_set1_epi16(1);
            let q_scale_v = _mm_set1_ps(q_scale_attn);
            let q_lo = _mm256_loadu_si256(q_ptr.cast::<__m256i>());
            let q_hi = _mm_loadu_si128(q_ptr.add(32).cast::<__m128i>());

            let mut t = 0usize;
            while t + 4 <= len {
                let kp0 = k_ptr.add(t * k_stride);
                let kp1 = k_ptr.add((t + 1) * k_stride);
                let kp2 = k_ptr.add((t + 2) * k_stride);
                let kp3 = k_ptr.add((t + 3) * k_stride);

                let k0_lo = _mm256_loadu_si256(kp0.cast::<__m256i>());
                let k0_hi = _mm_loadu_si128(kp0.add(32).cast::<__m128i>());
                let p0 = dot48_partial_avx2(
                    q_lo,
                    q_hi,
                    k0_lo,
                    _mm256_abs_epi8(k0_lo),
                    k0_hi,
                    _mm_abs_epi8(k0_hi),
                    ones256,
                    ones128,
                );

                let k1_lo = _mm256_loadu_si256(kp1.cast::<__m256i>());
                let k1_hi = _mm_loadu_si128(kp1.add(32).cast::<__m128i>());
                let p1 = dot48_partial_avx2(
                    q_lo,
                    q_hi,
                    k1_lo,
                    _mm256_abs_epi8(k1_lo),
                    k1_hi,
                    _mm_abs_epi8(k1_hi),
                    ones256,
                    ones128,
                );

                let k2_lo = _mm256_loadu_si256(kp2.cast::<__m256i>());
                let k2_hi = _mm_loadu_si128(kp2.add(32).cast::<__m128i>());
                let p2 = dot48_partial_avx2(
                    q_lo,
                    q_hi,
                    k2_lo,
                    _mm256_abs_epi8(k2_lo),
                    k2_hi,
                    _mm_abs_epi8(k2_hi),
                    ones256,
                    ones128,
                );

                let k3_lo = _mm256_loadu_si256(kp3.cast::<__m256i>());
                let k3_hi = _mm_loadu_si128(kp3.add(32).cast::<__m128i>());
                let p3 = dot48_partial_avx2(
                    q_lo,
                    q_hi,
                    k3_lo,
                    _mm256_abs_epi8(k3_lo),
                    k3_hi,
                    _mm_abs_epi8(k3_hi),
                    ones256,
                    ones128,
                );

                let dots4 = hsum4_epi32_ssse3(p0, p1, p2, p3);
                let ks4 = if k_scale_stride == 1 {
                    _mm_loadu_ps(ks_ptr.add(t))
                } else {
                    _mm_set_ps(
                        *ks_ptr.add((t + 3) * k_scale_stride),
                        *ks_ptr.add((t + 2) * k_scale_stride),
                        *ks_ptr.add((t + 1) * k_scale_stride),
                        *ks_ptr.add(t * k_scale_stride),
                    )
                };
                let sc = _mm_mul_ps(_mm_cvtepi32_ps(dots4), _mm_mul_ps(q_scale_v, ks4));
                _mm_storeu_ps(s_ptr.add(t), sc);
                t += 4;
            }
            while t < len {
                let kp = k_ptr.add(t * k_stride);
                let k_lo = _mm256_loadu_si256(kp.cast::<__m256i>());
                let k_hi = _mm_loadu_si128(kp.add(32).cast::<__m128i>());
                let p = dot48_partial_avx2(
                    q_lo,
                    q_hi,
                    k_lo,
                    _mm256_abs_epi8(k_lo),
                    k_hi,
                    _mm_abs_epi8(k_hi),
                    ones256,
                    ones128,
                );
                let dot = hsum_epi32_sse(p);
                let k_scale = *ks_ptr.add(t * k_scale_stride);
                *s_ptr.add(t) = (dot as f32) * (q_scale_attn * k_scale);
                t += 1;
            }
        }
    }

    #[target_feature(enable = "ssse3")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn_scores_i8_1q_ssse3(
        q: &[i8],
        q_scale_attn: f32,
        k_base: &[i8],
        k_stride: usize,
        k_scales_base: &[f32],
        k_scale_stride: usize,
        len: usize,
        dim: usize,
        scores: &mut [f32],
    ) {
        if dim != 48 {
            // SAFETY: SSSE3 enabled; caller verified all slice bounds.
            unsafe {
                for t in 0..len {
                    let k_vec = &k_base[t * k_stride..t * k_stride + dim];
                    let k_scale = *k_scales_base.get_unchecked(t * k_scale_stride);
                    *scores.get_unchecked_mut(t) =
                        (dot_i8_i8_ssse3(q, k_vec) as f32) * (q_scale_attn * k_scale);
                }
            }
            return;
        }

        let q_ptr = q.as_ptr();
        let k_ptr = k_base.as_ptr();
        let ks_ptr = k_scales_base.as_ptr();
        let s_ptr = scores.as_mut_ptr();

        // SAFETY: SSSE3 enabled; caller verified all bounds for `dim == 48`.
        unsafe {
            let ones = _mm_set1_epi16(1);
            let q_scale_v = _mm_set1_ps(q_scale_attn);
            let q0 = _mm_loadu_si128(q_ptr.cast::<__m128i>());
            let q1 = _mm_loadu_si128(q_ptr.add(16).cast::<__m128i>());
            let q2 = _mm_loadu_si128(q_ptr.add(32).cast::<__m128i>());

            let dot48 = |kp: *const i8| -> __m128i {
                let k0 = _mm_loadu_si128(kp.cast::<__m128i>());
                let k1 = _mm_loadu_si128(kp.add(16).cast::<__m128i>());
                let k2 = _mm_loadu_si128(kp.add(32).cast::<__m128i>());
                let p0 = _mm_madd_epi16(
                    _mm_maddubs_epi16(_mm_abs_epi8(k0), _mm_sign_epi8(q0, k0)),
                    ones,
                );
                let p1 = _mm_madd_epi16(
                    _mm_maddubs_epi16(_mm_abs_epi8(k1), _mm_sign_epi8(q1, k1)),
                    ones,
                );
                let p2 = _mm_madd_epi16(
                    _mm_maddubs_epi16(_mm_abs_epi8(k2), _mm_sign_epi8(q2, k2)),
                    ones,
                );
                _mm_add_epi32(_mm_add_epi32(p0, p1), p2)
            };

            let mut t = 0usize;
            while t + 4 <= len {
                let p0 = dot48(k_ptr.add(t * k_stride));
                let p1 = dot48(k_ptr.add((t + 1) * k_stride));
                let p2 = dot48(k_ptr.add((t + 2) * k_stride));
                let p3 = dot48(k_ptr.add((t + 3) * k_stride));
                let dots4 = hsum4_epi32_ssse3(p0, p1, p2, p3);
                let ks4 = if k_scale_stride == 1 {
                    _mm_loadu_ps(ks_ptr.add(t))
                } else {
                    _mm_set_ps(
                        *ks_ptr.add((t + 3) * k_scale_stride),
                        *ks_ptr.add((t + 2) * k_scale_stride),
                        *ks_ptr.add((t + 1) * k_scale_stride),
                        *ks_ptr.add(t * k_scale_stride),
                    )
                };
                let sc = _mm_mul_ps(_mm_cvtepi32_ps(dots4), _mm_mul_ps(q_scale_v, ks4));
                _mm_storeu_ps(s_ptr.add(t), sc);
                t += 4;
            }
            while t < len {
                let dot = hsum_epi32_sse(dot48(k_ptr.add(t * k_stride)));
                let k_scale = *ks_ptr.add(t * k_scale_stride);
                *s_ptr.add(t) = (dot as f32) * (q_scale_attn * k_scale);
                t += 1;
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn_weighted_sum_i8_4q_avx2_fma(
        out4: &mut [f32],
        v_base: &[i8],
        v_stride: usize,
        v_scales_base: &[f32],
        v_scale_stride: usize,
        s0: &[f32],
        s1: &[f32],
        s2: &[f32],
        s3: &[f32],
        len: usize,
        dim: usize,
    ) {
        let out_ptr = out4.as_mut_ptr();
        let v_ptr = v_base.as_ptr();
        let vs_ptr = v_scales_base.as_ptr();
        let s0_ptr = s0.as_ptr();
        let s1_ptr = s1.as_ptr();
        let s2_ptr = s2.as_ptr();
        let s3_ptr = s3.as_ptr();

        // SAFETY: AVX2+FMA enabled; caller verified all slice bounds.
        unsafe {
            // Tile across `dim` in 16-element strips (8 YMM accumulators live in registers,
            // zero inner-loop loads/stores of `out4`, single `v` unpack feeding all 4 heads).
            let mut off = 0usize;
            while off + 16 <= dim {
                let mut a0_0 = _mm256_setzero_ps();
                let mut a0_1 = _mm256_setzero_ps();
                let mut a1_0 = _mm256_setzero_ps();
                let mut a1_1 = _mm256_setzero_ps();
                let mut a2_0 = _mm256_setzero_ps();
                let mut a2_1 = _mm256_setzero_ps();
                let mut a3_0 = _mm256_setzero_ps();
                let mut a3_1 = _mm256_setzero_ps();

                for t in 0..len {
                    let v16 = _mm_loadu_si128(v_ptr.add(t * v_stride + off).cast::<__m128i>());
                    let vf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v16));
                    let vf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(v16)));
                    let vs = *vs_ptr.add(t * v_scale_stride);

                    let w0 = _mm256_set1_ps(*s0_ptr.add(t) * vs);
                    a0_0 = _mm256_fmadd_ps(w0, vf0, a0_0);
                    a0_1 = _mm256_fmadd_ps(w0, vf1, a0_1);

                    let w1 = _mm256_set1_ps(*s1_ptr.add(t) * vs);
                    a1_0 = _mm256_fmadd_ps(w1, vf0, a1_0);
                    a1_1 = _mm256_fmadd_ps(w1, vf1, a1_1);

                    let w2 = _mm256_set1_ps(*s2_ptr.add(t) * vs);
                    a2_0 = _mm256_fmadd_ps(w2, vf0, a2_0);
                    a2_1 = _mm256_fmadd_ps(w2, vf1, a2_1);

                    let w3 = _mm256_set1_ps(*s3_ptr.add(t) * vs);
                    a3_0 = _mm256_fmadd_ps(w3, vf0, a3_0);
                    a3_1 = _mm256_fmadd_ps(w3, vf1, a3_1);
                }

                _mm256_storeu_ps(out_ptr.add(off), a0_0);
                _mm256_storeu_ps(out_ptr.add(off + 8), a0_1);
                _mm256_storeu_ps(out_ptr.add(dim + off), a1_0);
                _mm256_storeu_ps(out_ptr.add(dim + off + 8), a1_1);
                _mm256_storeu_ps(out_ptr.add(2 * dim + off), a2_0);
                _mm256_storeu_ps(out_ptr.add(2 * dim + off + 8), a2_1);
                _mm256_storeu_ps(out_ptr.add(3 * dim + off), a3_0);
                _mm256_storeu_ps(out_ptr.add(3 * dim + off + 8), a3_1);
                off += 16;
            }
            while off + 8 <= dim {
                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                let mut a2 = _mm256_setzero_ps();
                let mut a3 = _mm256_setzero_ps();
                for t in 0..len {
                    let v8 = _mm_loadl_epi64(v_ptr.add(t * v_stride + off).cast::<__m128i>());
                    let vf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v8));
                    let vs = *vs_ptr.add(t * v_scale_stride);
                    a0 = _mm256_fmadd_ps(_mm256_set1_ps(*s0_ptr.add(t) * vs), vf, a0);
                    a1 = _mm256_fmadd_ps(_mm256_set1_ps(*s1_ptr.add(t) * vs), vf, a1);
                    a2 = _mm256_fmadd_ps(_mm256_set1_ps(*s2_ptr.add(t) * vs), vf, a2);
                    a3 = _mm256_fmadd_ps(_mm256_set1_ps(*s3_ptr.add(t) * vs), vf, a3);
                }
                _mm256_storeu_ps(out_ptr.add(off), a0);
                _mm256_storeu_ps(out_ptr.add(dim + off), a1);
                _mm256_storeu_ps(out_ptr.add(2 * dim + off), a2);
                _mm256_storeu_ps(out_ptr.add(3 * dim + off), a3);
                off += 8;
            }
            while off < dim {
                let mut a0 = 0.0f32;
                let mut a1 = 0.0f32;
                let mut a2 = 0.0f32;
                let mut a3 = 0.0f32;
                for t in 0..len {
                    let vf = f32::from(*v_ptr.add(t * v_stride + off));
                    let vs = *vs_ptr.add(t * v_scale_stride);
                    a0 = (*s0_ptr.add(t) * vs).mul_add(vf, a0);
                    a1 = (*s1_ptr.add(t) * vs).mul_add(vf, a1);
                    a2 = (*s2_ptr.add(t) * vs).mul_add(vf, a2);
                    a3 = (*s3_ptr.add(t) * vs).mul_add(vf, a3);
                }
                *out_ptr.add(off) = a0;
                *out_ptr.add(dim + off) = a1;
                *out_ptr.add(2 * dim + off) = a2;
                *out_ptr.add(3 * dim + off) = a3;
                off += 1;
            }
        }
    }

    #[target_feature(enable = "sse4.1")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn_weighted_sum_i8_4q_sse41(
        out4: &mut [f32],
        v_base: &[i8],
        v_stride: usize,
        v_scales_base: &[f32],
        v_scale_stride: usize,
        s0: &[f32],
        s1: &[f32],
        s2: &[f32],
        s3: &[f32],
        len: usize,
        dim: usize,
    ) {
        let out_ptr = out4.as_mut_ptr();
        let v_ptr = v_base.as_ptr();
        let vs_ptr = v_scales_base.as_ptr();
        let s0_ptr = s0.as_ptr();
        let s1_ptr = s1.as_ptr();
        let s2_ptr = s2.as_ptr();
        let s3_ptr = s3.as_ptr();

        // SAFETY: SSE4.1 enabled; caller verified all slice bounds.
        unsafe {
            // Tile across `dim` in 8-element strips (8 XMM accumulators live in registers).
            let mut off = 0usize;
            while off + 8 <= dim {
                let mut a0_0 = _mm_setzero_ps();
                let mut a0_1 = _mm_setzero_ps();
                let mut a1_0 = _mm_setzero_ps();
                let mut a1_1 = _mm_setzero_ps();
                let mut a2_0 = _mm_setzero_ps();
                let mut a2_1 = _mm_setzero_ps();
                let mut a3_0 = _mm_setzero_ps();
                let mut a3_1 = _mm_setzero_ps();

                for t in 0..len {
                    let v8 = _mm_loadl_epi64(v_ptr.add(t * v_stride + off).cast::<__m128i>());
                    let vf0 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(v8));
                    let vf1 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128::<4>(v8)));
                    let vs = *vs_ptr.add(t * v_scale_stride);

                    let w0 = _mm_set1_ps(*s0_ptr.add(t) * vs);
                    a0_0 = _mm_add_ps(a0_0, _mm_mul_ps(w0, vf0));
                    a0_1 = _mm_add_ps(a0_1, _mm_mul_ps(w0, vf1));

                    let w1 = _mm_set1_ps(*s1_ptr.add(t) * vs);
                    a1_0 = _mm_add_ps(a1_0, _mm_mul_ps(w1, vf0));
                    a1_1 = _mm_add_ps(a1_1, _mm_mul_ps(w1, vf1));

                    let w2 = _mm_set1_ps(*s2_ptr.add(t) * vs);
                    a2_0 = _mm_add_ps(a2_0, _mm_mul_ps(w2, vf0));
                    a2_1 = _mm_add_ps(a2_1, _mm_mul_ps(w2, vf1));

                    let w3 = _mm_set1_ps(*s3_ptr.add(t) * vs);
                    a3_0 = _mm_add_ps(a3_0, _mm_mul_ps(w3, vf0));
                    a3_1 = _mm_add_ps(a3_1, _mm_mul_ps(w3, vf1));
                }

                _mm_storeu_ps(out_ptr.add(off), a0_0);
                _mm_storeu_ps(out_ptr.add(off + 4), a0_1);
                _mm_storeu_ps(out_ptr.add(dim + off), a1_0);
                _mm_storeu_ps(out_ptr.add(dim + off + 4), a1_1);
                _mm_storeu_ps(out_ptr.add(2 * dim + off), a2_0);
                _mm_storeu_ps(out_ptr.add(2 * dim + off + 4), a2_1);
                _mm_storeu_ps(out_ptr.add(3 * dim + off), a3_0);
                _mm_storeu_ps(out_ptr.add(3 * dim + off + 4), a3_1);
                off += 8;
            }
            while off + 4 <= dim {
                let mut a0 = _mm_setzero_ps();
                let mut a1 = _mm_setzero_ps();
                let mut a2 = _mm_setzero_ps();
                let mut a3 = _mm_setzero_ps();
                for t in 0..len {
                    let bits =
                        std::ptr::read_unaligned(v_ptr.add(t * v_stride + off).cast::<i32>());
                    let vf = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_cvtsi32_si128(bits)));
                    let vs = *vs_ptr.add(t * v_scale_stride);
                    a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_set1_ps(*s0_ptr.add(t) * vs), vf));
                    a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_set1_ps(*s1_ptr.add(t) * vs), vf));
                    a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_set1_ps(*s2_ptr.add(t) * vs), vf));
                    a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_set1_ps(*s3_ptr.add(t) * vs), vf));
                }
                _mm_storeu_ps(out_ptr.add(off), a0);
                _mm_storeu_ps(out_ptr.add(dim + off), a1);
                _mm_storeu_ps(out_ptr.add(2 * dim + off), a2);
                _mm_storeu_ps(out_ptr.add(3 * dim + off), a3);
                off += 4;
            }
            while off < dim {
                let mut a0 = 0.0f32;
                let mut a1 = 0.0f32;
                let mut a2 = 0.0f32;
                let mut a3 = 0.0f32;
                for t in 0..len {
                    let vf = f32::from(*v_ptr.add(t * v_stride + off));
                    let vs = *vs_ptr.add(t * v_scale_stride);
                    a0 += (*s0_ptr.add(t) * vs) * vf;
                    a1 += (*s1_ptr.add(t) * vs) * vf;
                    a2 += (*s2_ptr.add(t) * vs) * vf;
                    a3 += (*s3_ptr.add(t) * vs) * vf;
                }
                *out_ptr.add(off) = a0;
                *out_ptr.add(dim + off) = a1;
                *out_ptr.add(2 * dim + off) = a2;
                *out_ptr.add(3 * dim + off) = a3;
                off += 1;
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn_weighted_sum_i8_1q_avx2_fma(
        out: &mut [f32],
        v_base: &[i8],
        v_stride: usize,
        v_scales_base: &[f32],
        v_scale_stride: usize,
        scores: &[f32],
        len: usize,
        dim: usize,
    ) {
        let out_ptr = out.as_mut_ptr();
        let v_ptr = v_base.as_ptr();
        let vs_ptr = v_scales_base.as_ptr();
        let s_ptr = scores.as_ptr();

        // SAFETY: AVX2+FMA enabled; caller verified all slice bounds.
        unsafe {
            // Fast path for `dim == 64` (Whistle v_head_dim): all 64 f32 accumulators stay in
            // 8 YMM registers for a single pass over `0..len`.
            if dim == 64 {
                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                let mut a2 = _mm256_setzero_ps();
                let mut a3 = _mm256_setzero_ps();
                let mut a4 = _mm256_setzero_ps();
                let mut a5 = _mm256_setzero_ps();
                let mut a6 = _mm256_setzero_ps();
                let mut a7 = _mm256_setzero_ps();

                for t in 0..len {
                    let vp = v_ptr.add(t * v_stride);
                    let wv = _mm256_set1_ps(*s_ptr.add(t) * *vs_ptr.add(t * v_scale_stride));

                    let v0 = _mm_loadu_si128(vp.cast::<__m128i>());
                    a0 = _mm256_fmadd_ps(wv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v0)), a0);
                    a1 = _mm256_fmadd_ps(
                        wv,
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(v0))),
                        a1,
                    );

                    let v1 = _mm_loadu_si128(vp.add(16).cast::<__m128i>());
                    a2 = _mm256_fmadd_ps(wv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v1)), a2);
                    a3 = _mm256_fmadd_ps(
                        wv,
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(v1))),
                        a3,
                    );

                    let v2 = _mm_loadu_si128(vp.add(32).cast::<__m128i>());
                    a4 = _mm256_fmadd_ps(wv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v2)), a4);
                    a5 = _mm256_fmadd_ps(
                        wv,
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(v2))),
                        a5,
                    );

                    let v3 = _mm_loadu_si128(vp.add(48).cast::<__m128i>());
                    a6 = _mm256_fmadd_ps(wv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v3)), a6);
                    a7 = _mm256_fmadd_ps(
                        wv,
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(v3))),
                        a7,
                    );
                }

                _mm256_storeu_ps(out_ptr, a0);
                _mm256_storeu_ps(out_ptr.add(8), a1);
                _mm256_storeu_ps(out_ptr.add(16), a2);
                _mm256_storeu_ps(out_ptr.add(24), a3);
                _mm256_storeu_ps(out_ptr.add(32), a4);
                _mm256_storeu_ps(out_ptr.add(40), a5);
                _mm256_storeu_ps(out_ptr.add(48), a6);
                _mm256_storeu_ps(out_ptr.add(56), a7);
                return;
            }

            let mut off = 0usize;
            while off + 16 <= dim {
                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                for t in 0..len {
                    let v16 = _mm_loadu_si128(v_ptr.add(t * v_stride + off).cast::<__m128i>());
                    let wv = _mm256_set1_ps(*s_ptr.add(t) * *vs_ptr.add(t * v_scale_stride));
                    a0 = _mm256_fmadd_ps(wv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v16)), a0);
                    a1 = _mm256_fmadd_ps(
                        wv,
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(v16))),
                        a1,
                    );
                }
                _mm256_storeu_ps(out_ptr.add(off), a0);
                _mm256_storeu_ps(out_ptr.add(off + 8), a1);
                off += 16;
            }
            while off + 8 <= dim {
                let mut a0 = _mm256_setzero_ps();
                for t in 0..len {
                    let v8 = _mm_loadl_epi64(v_ptr.add(t * v_stride + off).cast::<__m128i>());
                    let wv = _mm256_set1_ps(*s_ptr.add(t) * *vs_ptr.add(t * v_scale_stride));
                    a0 = _mm256_fmadd_ps(wv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v8)), a0);
                }
                _mm256_storeu_ps(out_ptr.add(off), a0);
                off += 8;
            }
            while off < dim {
                let mut acc = 0.0f32;
                for t in 0..len {
                    let w = *s_ptr.add(t) * *vs_ptr.add(t * v_scale_stride);
                    acc = w.mul_add(f32::from(*v_ptr.add(t * v_stride + off)), acc);
                }
                *out_ptr.add(off) = acc;
                off += 1;
            }
        }
    }

    #[target_feature(enable = "sse4.1")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn_weighted_sum_i8_1q_sse41(
        out: &mut [f32],
        v_base: &[i8],
        v_stride: usize,
        v_scales_base: &[f32],
        v_scale_stride: usize,
        scores: &[f32],
        len: usize,
        dim: usize,
    ) {
        let out_ptr = out.as_mut_ptr();
        let v_ptr = v_base.as_ptr();
        let vs_ptr = v_scales_base.as_ptr();
        let s_ptr = scores.as_ptr();

        // SAFETY: SSE4.1 enabled; caller verified all slice bounds.
        unsafe {
            // Tile across `dim` in 32-element strips (8 XMM accumulators live in registers).
            let mut off = 0usize;
            while off + 32 <= dim {
                let mut a0 = _mm_setzero_ps();
                let mut a1 = _mm_setzero_ps();
                let mut a2 = _mm_setzero_ps();
                let mut a3 = _mm_setzero_ps();
                let mut a4 = _mm_setzero_ps();
                let mut a5 = _mm_setzero_ps();
                let mut a6 = _mm_setzero_ps();
                let mut a7 = _mm_setzero_ps();

                for t in 0..len {
                    let vp = v_ptr.add(t * v_stride + off);
                    let wv = _mm_set1_ps(*s_ptr.add(t) * *vs_ptr.add(t * v_scale_stride));

                    let v0 = _mm_loadu_si128(vp.cast::<__m128i>());
                    a0 = _mm_add_ps(a0, _mm_mul_ps(wv, _mm_cvtepi32_ps(_mm_cvtepi8_epi32(v0))));
                    a1 = _mm_add_ps(
                        a1,
                        _mm_mul_ps(
                            wv,
                            _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128::<4>(v0))),
                        ),
                    );
                    a2 = _mm_add_ps(
                        a2,
                        _mm_mul_ps(
                            wv,
                            _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128::<8>(v0))),
                        ),
                    );
                    a3 = _mm_add_ps(
                        a3,
                        _mm_mul_ps(
                            wv,
                            _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128::<12>(v0))),
                        ),
                    );

                    let v1 = _mm_loadu_si128(vp.add(16).cast::<__m128i>());
                    a4 = _mm_add_ps(a4, _mm_mul_ps(wv, _mm_cvtepi32_ps(_mm_cvtepi8_epi32(v1))));
                    a5 = _mm_add_ps(
                        a5,
                        _mm_mul_ps(
                            wv,
                            _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128::<4>(v1))),
                        ),
                    );
                    a6 = _mm_add_ps(
                        a6,
                        _mm_mul_ps(
                            wv,
                            _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128::<8>(v1))),
                        ),
                    );
                    a7 = _mm_add_ps(
                        a7,
                        _mm_mul_ps(
                            wv,
                            _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128::<12>(v1))),
                        ),
                    );
                }

                _mm_storeu_ps(out_ptr.add(off), a0);
                _mm_storeu_ps(out_ptr.add(off + 4), a1);
                _mm_storeu_ps(out_ptr.add(off + 8), a2);
                _mm_storeu_ps(out_ptr.add(off + 12), a3);
                _mm_storeu_ps(out_ptr.add(off + 16), a4);
                _mm_storeu_ps(out_ptr.add(off + 20), a5);
                _mm_storeu_ps(out_ptr.add(off + 24), a6);
                _mm_storeu_ps(out_ptr.add(off + 28), a7);
                off += 32;
            }
            while off + 4 <= dim {
                let mut acc = _mm_setzero_ps();
                for t in 0..len {
                    let bits =
                        std::ptr::read_unaligned(v_ptr.add(t * v_stride + off).cast::<i32>());
                    let vf = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_cvtsi32_si128(bits)));
                    let wv = _mm_set1_ps(*s_ptr.add(t) * *vs_ptr.add(t * v_scale_stride));
                    acc = _mm_add_ps(acc, _mm_mul_ps(wv, vf));
                }
                _mm_storeu_ps(out_ptr.add(off), acc);
                off += 4;
            }
            while off < dim {
                let mut acc = 0.0f32;
                for t in 0..len {
                    let w = *s_ptr.add(t) * *vs_ptr.add(t * v_scale_stride);
                    acc += w * f32::from(*v_ptr.add(t * v_stride + off));
                }
                *out_ptr.add(off) = acc;
                off += 1;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code, clippy::similar_names, clippy::too_many_lines)]
pub(crate) mod simd_aarch64 {
    use std::arch::aarch64::{
        float32x4_t, int8x16_t, int32x4_t, uint32x4_t, vabsq_f32, vaddq_f32, vaddvq_s32, vandq_u32,
        vcltzq_f32, vcvtq_f32_s32, vcvtq_s32_f32, vdotq_s32, vdupq_n_f32, vdupq_n_s32, vdupq_n_u32,
        vfmaq_f32, vget_low_s8, vget_low_s16, vld1q_f32, vld1q_s8, vmaxq_f32, vmaxvq_f32,
        vminq_f32, vmovl_high_s8, vmovl_high_s16, vmovl_s8, vmovl_s16, vmull_high_s8, vmull_s8,
        vmulq_f32, vorrq_u32, vpadalq_s16, vpaddq_s32, vqmovn_high_s16, vqmovn_high_s32,
        vqmovn_s16, vqmovn_s32, vreinterpretq_f32_u32, vreinterpretq_u32_f32, vrndmq_f32, vst1_s8,
        vst1q_f32, vst1q_s8,
    };

    use cact_core::kernels::round_away_from_zero;

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn dot_i8x16_neon(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let p_lo = vmull_s8(vget_low_s8(a), vget_low_s8(b));
        let p_hi = vmull_high_s8(a, b);
        vpadalq_s16(vpadalq_s16(acc, p_lo), p_hi)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn quant4_neon(
        v: float32x4_t,
        inv_sc_v: float32x4_t,
        half: float32x4_t,
        sign_mask: uint32x4_t,
        neg_127: float32x4_t,
        pos_127: float32x4_t,
    ) -> int32x4_t {
        let y = vmulq_f32(v, inv_sc_v);
        let neg = vandq_u32(vcltzq_f32(y), sign_mask);
        let r = vreinterpretq_f32_u32(vorrq_u32(
            vreinterpretq_u32_f32(vrndmq_f32(vaddq_f32(vabsq_f32(y), half))),
            neg,
        ));
        vcvtq_s32_f32(vminq_f32(vmaxq_f32(r, neg_127), pos_127))
    }

    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_lines)]
    pub unsafe fn quantize_symmetric_i8_neon(src: &[f32], dst: &mut [i8]) -> f32 {
        assert_eq!(src.len(), dst.len());
        let len = src.len();
        let src_ptr = src.as_ptr();
        let dst_ptr = dst.as_mut_ptr();

        // SAFETY: NEON enabled; all loads/stores stay within `0..len`.
        unsafe {
            let mut mx_v0 = vdupq_n_f32(0.0);
            let mut mx_v1 = vdupq_n_f32(0.0);

            let mut i = 0usize;
            while i + 8 <= len {
                let v0 = vld1q_f32(src_ptr.add(i));
                let v1 = vld1q_f32(src_ptr.add(i + 4));
                mx_v0 = vmaxq_f32(mx_v0, vabsq_f32(v0));
                mx_v1 = vmaxq_f32(mx_v1, vabsq_f32(v1));
                i += 8;
            }
            mx_v0 = vmaxq_f32(mx_v0, mx_v1);
            while i + 4 <= len {
                let v = vld1q_f32(src_ptr.add(i));
                mx_v0 = vmaxq_f32(mx_v0, vabsq_f32(v));
                i += 4;
            }

            let mut mx = vmaxvq_f32(mx_v0);
            while i < len {
                let av = (*src_ptr.add(i)).abs();
                if av > mx {
                    mx = av;
                }
                i += 1;
            }
            if mx == 0.0 {
                dst.fill(0);
                return 0.0;
            }

            let scale = mx / 127.0;
            let inv_scale = 1.0 / scale;
            let inv_sc_v = vdupq_n_f32(inv_scale);
            let half = vdupq_n_f32(0.5);
            let sign_mask = vdupq_n_u32(0x8000_0000);
            let neg_127 = vdupq_n_f32(-127.0);
            let pos_127 = vdupq_n_f32(127.0);

            let mut idx = 0usize;
            while idx + 16 <= len {
                let q0 = quant4_neon(
                    vld1q_f32(src_ptr.add(idx)),
                    inv_sc_v,
                    half,
                    sign_mask,
                    neg_127,
                    pos_127,
                );
                let q1 = quant4_neon(
                    vld1q_f32(src_ptr.add(idx + 4)),
                    inv_sc_v,
                    half,
                    sign_mask,
                    neg_127,
                    pos_127,
                );
                let q2 = quant4_neon(
                    vld1q_f32(src_ptr.add(idx + 8)),
                    inv_sc_v,
                    half,
                    sign_mask,
                    neg_127,
                    pos_127,
                );
                let q3 = quant4_neon(
                    vld1q_f32(src_ptr.add(idx + 12)),
                    inv_sc_v,
                    half,
                    sign_mask,
                    neg_127,
                    pos_127,
                );
                let p16_lo = vqmovn_high_s32(vqmovn_s32(q0), q1);
                let p16_hi = vqmovn_high_s32(vqmovn_s32(q2), q3);
                let p8 = vqmovn_high_s16(vqmovn_s16(p16_lo), p16_hi);
                vst1q_s8(dst_ptr.add(idx), p8);
                idx += 16;
            }
            while idx + 8 <= len {
                let q0 = quant4_neon(
                    vld1q_f32(src_ptr.add(idx)),
                    inv_sc_v,
                    half,
                    sign_mask,
                    neg_127,
                    pos_127,
                );
                let q1 = quant4_neon(
                    vld1q_f32(src_ptr.add(idx + 4)),
                    inv_sc_v,
                    half,
                    sign_mask,
                    neg_127,
                    pos_127,
                );
                let p16 = vqmovn_high_s32(vqmovn_s32(q0), q1);
                vst1_s8(dst_ptr.add(idx), vqmovn_s16(p16));
                idx += 8;
            }
            while idx < len {
                let v = *src_ptr.add(idx);
                *dst_ptr.add(idx) = round_away_from_zero(v * inv_scale).clamp(-127.0, 127.0) as i8;
                idx += 1;
            }
            scale
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    #[allow(clippy::incompatible_msrv)]
    pub unsafe fn dot_i8_i8_dotprod(a: &[i8], b: &[i8]) -> i32 {
        assert_eq!(a.len(), b.len());
        let len = a.len();
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        // SAFETY: NEON + dotprod enabled; all loads stay within `0..len`.
        unsafe {
            let mut acc = vdupq_n_s32(0);
            let mut i = 0usize;
            while i + 16 <= len {
                acc = vdotq_s32(acc, vld1q_s8(a_ptr.add(i)), vld1q_s8(b_ptr.add(i)));
                i += 16;
            }
            let mut sum = vaddvq_s32(acc);
            while i < len {
                sum += i32::from(*a_ptr.add(i)) * i32::from(*b_ptr.add(i));
                i += 1;
            }
            sum
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dot_i8_i8_neon(a: &[i8], b: &[i8]) -> i32 {
        assert_eq!(a.len(), b.len());
        let len = a.len();
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        // SAFETY: NEON enabled; all loads stay within `0..len`.
        unsafe {
            let mut acc = vdupq_n_s32(0);
            let mut i = 0usize;
            while i + 16 <= len {
                acc = dot_i8x16_neon(acc, vld1q_s8(a_ptr.add(i)), vld1q_s8(b_ptr.add(i)));
                i += 16;
            }
            let mut sum = vaddvq_s32(acc);
            while i < len {
                sum += i32::from(*a_ptr.add(i)) * i32::from(*b_ptr.add(i));
                i += 1;
            }
            sum
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    #[allow(clippy::incompatible_msrv)]
    pub unsafe fn dot_i8_i8_4q_dotprod(q4: &[i8], k: &[i8]) -> [i32; 4] {
        let dim = k.len();
        assert_eq!(q4.len(), 4 * dim);
        let q_ptr = q4.as_ptr();
        let k_ptr = k.as_ptr();

        // SAFETY: NEON + dotprod enabled; `q4.len() == 4 * dim` and `k.len() == dim`.
        unsafe {
            if dim == 48 {
                let k0 = vld1q_s8(k_ptr);
                let k1 = vld1q_s8(k_ptr.add(16));
                let k2 = vld1q_s8(k_ptr.add(32));
                let zero = vdupq_n_s32(0);
                let mut out = [0i32; 4];
                for (h, slot) in out.iter_mut().enumerate() {
                    let qp = q_ptr.add(h * 48);
                    let mut acc = vdotq_s32(zero, k0, vld1q_s8(qp));
                    acc = vdotq_s32(acc, k1, vld1q_s8(qp.add(16)));
                    acc = vdotq_s32(acc, k2, vld1q_s8(qp.add(32)));
                    *slot = vaddvq_s32(acc);
                }
                return out;
            }

            let mut acc = [vdupq_n_s32(0); 4];
            let mut i = 0usize;
            while i + 16 <= dim {
                let kv = vld1q_s8(k_ptr.add(i));
                for (h, a) in acc.iter_mut().enumerate() {
                    *a = vdotq_s32(*a, kv, vld1q_s8(q_ptr.add(h * dim + i)));
                }
                i += 16;
            }

            let mut out = [0i32; 4];
            for h in 0..4 {
                let mut sum = vaddvq_s32(acc[h]);
                let mut j = i;
                while j < dim {
                    sum += i32::from(*q_ptr.add(h * dim + j)) * i32::from(*k_ptr.add(j));
                    j += 1;
                }
                out[h] = sum;
            }
            out
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dot_i8_i8_4q_neon(q4: &[i8], k: &[i8]) -> [i32; 4] {
        let dim = k.len();
        assert_eq!(q4.len(), 4 * dim);
        let q_ptr = q4.as_ptr();
        let k_ptr = k.as_ptr();

        // SAFETY: NEON enabled; `q4.len() == 4 * dim` and `k.len() == dim`.
        unsafe {
            if dim == 48 {
                let k0 = vld1q_s8(k_ptr);
                let k1 = vld1q_s8(k_ptr.add(16));
                let k2 = vld1q_s8(k_ptr.add(32));
                let zero = vdupq_n_s32(0);
                let mut out = [0i32; 4];
                for (h, slot) in out.iter_mut().enumerate() {
                    let qp = q_ptr.add(h * 48);
                    let mut acc = dot_i8x16_neon(zero, k0, vld1q_s8(qp));
                    acc = dot_i8x16_neon(acc, k1, vld1q_s8(qp.add(16)));
                    acc = dot_i8x16_neon(acc, k2, vld1q_s8(qp.add(32)));
                    *slot = vaddvq_s32(acc);
                }
                return out;
            }

            let mut acc = [vdupq_n_s32(0); 4];
            let mut i = 0usize;
            while i + 16 <= dim {
                let kv = vld1q_s8(k_ptr.add(i));
                for (h, a) in acc.iter_mut().enumerate() {
                    *a = dot_i8x16_neon(*a, kv, vld1q_s8(q_ptr.add(h * dim + i)));
                }
                i += 16;
            }

            let mut out = [0i32; 4];
            for h in 0..4 {
                let mut sum = vaddvq_s32(acc[h]);
                let mut j = i;
                while j < dim {
                    sum += i32::from(*q_ptr.add(h * dim + j)) * i32::from(*k_ptr.add(j));
                    j += 1;
                }
                out[h] = sum;
            }
            out
        }
    }

    #[cfg(test)]
    #[target_feature(enable = "neon")]
    pub unsafe fn axpy_f32_i8_neon(dst: &mut [f32], v_q: &[i8], weight_times_scale: f32) {
        assert_eq!(dst.len(), v_q.len());
        let len = dst.len();
        let d_ptr = dst.as_mut_ptr();
        let v_ptr = v_q.as_ptr();

        // SAFETY: NEON enabled; all loads/stores stay within `0..len`.
        unsafe {
            let wv = vdupq_n_f32(weight_times_scale);
            let mut i = 0usize;
            while i + 16 <= len {
                let v8 = vld1q_s8(v_ptr.add(i));
                let v16_lo = vmovl_s8(vget_low_s8(v8));
                let v16_hi = vmovl_high_s8(v8);
                let vf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16_lo)));
                let vf1 = vcvtq_f32_s32(vmovl_high_s16(v16_lo));
                let vf2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16_hi)));
                let vf3 = vcvtq_f32_s32(vmovl_high_s16(v16_hi));

                let d0 = vld1q_f32(d_ptr.add(i));
                let d1 = vld1q_f32(d_ptr.add(i + 4));
                let d2 = vld1q_f32(d_ptr.add(i + 8));
                let d3 = vld1q_f32(d_ptr.add(i + 12));

                vst1q_f32(d_ptr.add(i), vaddq_f32(d0, vmulq_f32(wv, vf0)));
                vst1q_f32(d_ptr.add(i + 4), vaddq_f32(d1, vmulq_f32(wv, vf1)));
                vst1q_f32(d_ptr.add(i + 8), vaddq_f32(d2, vmulq_f32(wv, vf2)));
                vst1q_f32(d_ptr.add(i + 12), vaddq_f32(d3, vmulq_f32(wv, vf3)));
                i += 16;
            }
            while i < len {
                *d_ptr.add(i) += weight_times_scale * f32::from(*v_ptr.add(i));
                i += 1;
            }
        }
    }

    #[cfg(test)]
    #[target_feature(enable = "neon")]
    pub unsafe fn axpy_f32_i8_4q_neon(dst4: &mut [f32], v_q: &[i8], weights_times_scale: [f32; 4]) {
        let dim = v_q.len();
        assert_eq!(dst4.len(), 4 * dim);
        let d_ptr = dst4.as_mut_ptr();
        let v_ptr = v_q.as_ptr();

        // SAFETY: NEON enabled; `dst4.len() == 4 * dim` and `v_q.len() == dim` verified above.
        unsafe {
            let w = [
                vdupq_n_f32(weights_times_scale[0]),
                vdupq_n_f32(weights_times_scale[1]),
                vdupq_n_f32(weights_times_scale[2]),
                vdupq_n_f32(weights_times_scale[3]),
            ];

            let mut i = 0usize;
            while i + 16 <= dim {
                let v8 = vld1q_s8(v_ptr.add(i));
                let v16_lo = vmovl_s8(vget_low_s8(v8));
                let v16_hi = vmovl_high_s8(v8);
                let vf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16_lo)));
                let vf1 = vcvtq_f32_s32(vmovl_high_s16(v16_lo));
                let vf2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16_hi)));
                let vf3 = vcvtq_f32_s32(vmovl_high_s16(v16_hi));

                for (h, &wh) in w.iter().enumerate() {
                    let dp = d_ptr.add(h * dim + i);
                    let d0 = vld1q_f32(dp);
                    let d1 = vld1q_f32(dp.add(4));
                    let d2 = vld1q_f32(dp.add(8));
                    let d3 = vld1q_f32(dp.add(12));
                    vst1q_f32(dp, vaddq_f32(d0, vmulq_f32(wh, vf0)));
                    vst1q_f32(dp.add(4), vaddq_f32(d1, vmulq_f32(wh, vf1)));
                    vst1q_f32(dp.add(8), vaddq_f32(d2, vmulq_f32(wh, vf2)));
                    vst1q_f32(dp.add(12), vaddq_f32(d3, vmulq_f32(wh, vf3)));
                }
                i += 16;
            }
            while i < dim {
                let vf = f32::from(*v_ptr.add(i));
                for (h, &ws) in weights_times_scale.iter().enumerate() {
                    *d_ptr.add(h * dim + i) += ws * vf;
                }
                i += 1;
            }
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn hsum4_s32_neon(
        s0: int32x4_t,
        s1: int32x4_t,
        s2: int32x4_t,
        s3: int32x4_t,
    ) -> int32x4_t {
        let p01 = vpaddq_s32(s0, s1);
        let p23 = vpaddq_s32(s2, s3);
        vpaddq_s32(p01, p23)
    }

    #[target_feature(enable = "neon,dotprod")]
    #[allow(clippy::too_many_arguments, clippy::incompatible_msrv)]
    pub unsafe fn attn_scores_i8_4q_dotprod(
        q4: &[i8],
        q_scale_attn: [f32; 4],
        k_base: &[i8],
        k_stride: usize,
        k_scales_base: &[f32],
        k_scale_stride: usize,
        len: usize,
        dim: usize,
        s0: &mut [f32],
        s1: &mut [f32],
        s2: &mut [f32],
        s3: &mut [f32],
    ) {
        if dim != 48 {
            // SAFETY: NEON+dotprod enabled; caller verified all slice bounds.
            unsafe {
                for t in 0..len {
                    let k_vec = &k_base[t * k_stride..t * k_stride + dim];
                    let k_scale = *k_scales_base.get_unchecked(t * k_scale_stride);
                    let dots = dot_i8_i8_4q_dotprod(q4, k_vec);
                    *s0.get_unchecked_mut(t) = (dots[0] as f32) * (q_scale_attn[0] * k_scale);
                    *s1.get_unchecked_mut(t) = (dots[1] as f32) * (q_scale_attn[1] * k_scale);
                    *s2.get_unchecked_mut(t) = (dots[2] as f32) * (q_scale_attn[2] * k_scale);
                    *s3.get_unchecked_mut(t) = (dots[3] as f32) * (q_scale_attn[3] * k_scale);
                }
            }
            return;
        }

        let q_ptr = q4.as_ptr();
        let k_ptr = k_base.as_ptr();
        let ks_ptr = k_scales_base.as_ptr();
        let s0_ptr = s0.as_mut_ptr();
        let s1_ptr = s1.as_mut_ptr();
        let s2_ptr = s2.as_mut_ptr();
        let s3_ptr = s3.as_mut_ptr();

        // SAFETY: NEON+dotprod enabled; caller verified all bounds for `dim == 48`.
        unsafe {
            let zero = vdupq_n_s32(0);
            let q_scale_v = vld1q_f32(q_scale_attn.as_ptr());

            let q0_0 = vld1q_s8(q_ptr);
            let q0_1 = vld1q_s8(q_ptr.add(16));
            let q0_2 = vld1q_s8(q_ptr.add(32));
            let q1_0 = vld1q_s8(q_ptr.add(48));
            let q1_1 = vld1q_s8(q_ptr.add(64));
            let q1_2 = vld1q_s8(q_ptr.add(80));
            let q2_0 = vld1q_s8(q_ptr.add(96));
            let q2_1 = vld1q_s8(q_ptr.add(112));
            let q2_2 = vld1q_s8(q_ptr.add(128));
            let q3_0 = vld1q_s8(q_ptr.add(144));
            let q3_1 = vld1q_s8(q_ptr.add(160));
            let q3_2 = vld1q_s8(q_ptr.add(176));

            let mut tmp = [0.0f32; 4];
            for t in 0..len {
                let kp = k_ptr.add(t * k_stride);
                let k0 = vld1q_s8(kp);
                let k1 = vld1q_s8(kp.add(16));
                let k2 = vld1q_s8(kp.add(32));

                let a0 = vdotq_s32(vdotq_s32(vdotq_s32(zero, k0, q0_0), k1, q0_1), k2, q0_2);
                let a1 = vdotq_s32(vdotq_s32(vdotq_s32(zero, k0, q1_0), k1, q1_1), k2, q1_2);
                let a2 = vdotq_s32(vdotq_s32(vdotq_s32(zero, k0, q2_0), k1, q2_1), k2, q2_2);
                let a3 = vdotq_s32(vdotq_s32(vdotq_s32(zero, k0, q3_0), k1, q3_1), k2, q3_2);

                let dots4 = hsum4_s32_neon(a0, a1, a2, a3);
                let ks = vdupq_n_f32(*ks_ptr.add(t * k_scale_stride));
                let sc = vmulq_f32(vcvtq_f32_s32(dots4), vmulq_f32(q_scale_v, ks));
                vst1q_f32(tmp.as_mut_ptr(), sc);
                *s0_ptr.add(t) = tmp[0];
                *s1_ptr.add(t) = tmp[1];
                *s2_ptr.add(t) = tmp[2];
                *s3_ptr.add(t) = tmp[3];
            }
        }
    }

    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn_scores_i8_4q_neon(
        q4: &[i8],
        q_scale_attn: [f32; 4],
        k_base: &[i8],
        k_stride: usize,
        k_scales_base: &[f32],
        k_scale_stride: usize,
        len: usize,
        dim: usize,
        s0: &mut [f32],
        s1: &mut [f32],
        s2: &mut [f32],
        s3: &mut [f32],
    ) {
        if dim != 48 {
            // SAFETY: NEON enabled; caller verified all slice bounds.
            unsafe {
                for t in 0..len {
                    let k_vec = &k_base[t * k_stride..t * k_stride + dim];
                    let k_scale = *k_scales_base.get_unchecked(t * k_scale_stride);
                    let dots = dot_i8_i8_4q_neon(q4, k_vec);
                    *s0.get_unchecked_mut(t) = (dots[0] as f32) * (q_scale_attn[0] * k_scale);
                    *s1.get_unchecked_mut(t) = (dots[1] as f32) * (q_scale_attn[1] * k_scale);
                    *s2.get_unchecked_mut(t) = (dots[2] as f32) * (q_scale_attn[2] * k_scale);
                    *s3.get_unchecked_mut(t) = (dots[3] as f32) * (q_scale_attn[3] * k_scale);
                }
            }
            return;
        }

        let q_ptr = q4.as_ptr();
        let k_ptr = k_base.as_ptr();
        let ks_ptr = k_scales_base.as_ptr();
        let s0_ptr = s0.as_mut_ptr();
        let s1_ptr = s1.as_mut_ptr();
        let s2_ptr = s2.as_mut_ptr();
        let s3_ptr = s3.as_mut_ptr();

        // SAFETY: NEON enabled; caller verified all bounds for `dim == 48`.
        unsafe {
            let zero = vdupq_n_s32(0);
            let q_scale_v = vld1q_f32(q_scale_attn.as_ptr());

            let q0_0 = vld1q_s8(q_ptr);
            let q0_1 = vld1q_s8(q_ptr.add(16));
            let q0_2 = vld1q_s8(q_ptr.add(32));
            let q1_0 = vld1q_s8(q_ptr.add(48));
            let q1_1 = vld1q_s8(q_ptr.add(64));
            let q1_2 = vld1q_s8(q_ptr.add(80));
            let q2_0 = vld1q_s8(q_ptr.add(96));
            let q2_1 = vld1q_s8(q_ptr.add(112));
            let q2_2 = vld1q_s8(q_ptr.add(128));
            let q3_0 = vld1q_s8(q_ptr.add(144));
            let q3_1 = vld1q_s8(q_ptr.add(160));
            let q3_2 = vld1q_s8(q_ptr.add(176));

            let mut tmp = [0.0f32; 4];
            for t in 0..len {
                let kp = k_ptr.add(t * k_stride);
                let k0 = vld1q_s8(kp);
                let k1 = vld1q_s8(kp.add(16));
                let k2 = vld1q_s8(kp.add(32));

                let a0 = dot_i8x16_neon(
                    dot_i8x16_neon(dot_i8x16_neon(zero, k0, q0_0), k1, q0_1),
                    k2,
                    q0_2,
                );
                let a1 = dot_i8x16_neon(
                    dot_i8x16_neon(dot_i8x16_neon(zero, k0, q1_0), k1, q1_1),
                    k2,
                    q1_2,
                );
                let a2 = dot_i8x16_neon(
                    dot_i8x16_neon(dot_i8x16_neon(zero, k0, q2_0), k1, q2_1),
                    k2,
                    q2_2,
                );
                let a3 = dot_i8x16_neon(
                    dot_i8x16_neon(dot_i8x16_neon(zero, k0, q3_0), k1, q3_1),
                    k2,
                    q3_2,
                );

                let dots4 = hsum4_s32_neon(a0, a1, a2, a3);
                let ks = vdupq_n_f32(*ks_ptr.add(t * k_scale_stride));
                let sc = vmulq_f32(vcvtq_f32_s32(dots4), vmulq_f32(q_scale_v, ks));
                vst1q_f32(tmp.as_mut_ptr(), sc);
                *s0_ptr.add(t) = tmp[0];
                *s1_ptr.add(t) = tmp[1];
                *s2_ptr.add(t) = tmp[2];
                *s3_ptr.add(t) = tmp[3];
            }
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    #[allow(clippy::too_many_arguments, clippy::incompatible_msrv)]
    pub unsafe fn attn_scores_i8_1q_dotprod(
        q: &[i8],
        q_scale_attn: f32,
        k_base: &[i8],
        k_stride: usize,
        k_scales_base: &[f32],
        k_scale_stride: usize,
        len: usize,
        dim: usize,
        scores: &mut [f32],
    ) {
        if dim != 48 {
            // SAFETY: NEON+dotprod enabled; caller verified all slice bounds.
            unsafe {
                for t in 0..len {
                    let k_vec = &k_base[t * k_stride..t * k_stride + dim];
                    let k_scale = *k_scales_base.get_unchecked(t * k_scale_stride);
                    *scores.get_unchecked_mut(t) =
                        (dot_i8_i8_dotprod(q, k_vec) as f32) * (q_scale_attn * k_scale);
                }
            }
            return;
        }

        let q_ptr = q.as_ptr();
        let k_ptr = k_base.as_ptr();
        let ks_ptr = k_scales_base.as_ptr();
        let s_ptr = scores.as_mut_ptr();

        // SAFETY: NEON+dotprod enabled; caller verified all bounds for `dim == 48`.
        unsafe {
            let zero = vdupq_n_s32(0);
            let q_scale_v = vdupq_n_f32(q_scale_attn);
            let q0 = vld1q_s8(q_ptr);
            let q1 = vld1q_s8(q_ptr.add(16));
            let q2 = vld1q_s8(q_ptr.add(32));

            let dot48 = |kp: *const i8| -> int32x4_t {
                let mut acc = vdotq_s32(zero, q0, vld1q_s8(kp));
                acc = vdotq_s32(acc, q1, vld1q_s8(kp.add(16)));
                vdotq_s32(acc, q2, vld1q_s8(kp.add(32)))
            };

            let mut t = 0usize;
            while t + 4 <= len {
                let p0 = dot48(k_ptr.add(t * k_stride));
                let p1 = dot48(k_ptr.add((t + 1) * k_stride));
                let p2 = dot48(k_ptr.add((t + 2) * k_stride));
                let p3 = dot48(k_ptr.add((t + 3) * k_stride));
                let dots4 = hsum4_s32_neon(p0, p1, p2, p3);
                let ks_arr = [
                    *ks_ptr.add(t * k_scale_stride),
                    *ks_ptr.add((t + 1) * k_scale_stride),
                    *ks_ptr.add((t + 2) * k_scale_stride),
                    *ks_ptr.add((t + 3) * k_scale_stride),
                ];
                let ks4 = vld1q_f32(ks_arr.as_ptr());
                let sc = vmulq_f32(vcvtq_f32_s32(dots4), vmulq_f32(q_scale_v, ks4));
                vst1q_f32(s_ptr.add(t), sc);
                t += 4;
            }
            while t < len {
                let dot = vaddvq_s32(dot48(k_ptr.add(t * k_stride)));
                let k_scale = *ks_ptr.add(t * k_scale_stride);
                *s_ptr.add(t) = (dot as f32) * (q_scale_attn * k_scale);
                t += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn_scores_i8_1q_neon(
        q: &[i8],
        q_scale_attn: f32,
        k_base: &[i8],
        k_stride: usize,
        k_scales_base: &[f32],
        k_scale_stride: usize,
        len: usize,
        dim: usize,
        scores: &mut [f32],
    ) {
        if dim != 48 {
            // SAFETY: NEON enabled; caller verified all slice bounds.
            unsafe {
                for t in 0..len {
                    let k_vec = &k_base[t * k_stride..t * k_stride + dim];
                    let k_scale = *k_scales_base.get_unchecked(t * k_scale_stride);
                    *scores.get_unchecked_mut(t) =
                        (dot_i8_i8_neon(q, k_vec) as f32) * (q_scale_attn * k_scale);
                }
            }
            return;
        }

        let q_ptr = q.as_ptr();
        let k_ptr = k_base.as_ptr();
        let ks_ptr = k_scales_base.as_ptr();
        let s_ptr = scores.as_mut_ptr();

        // SAFETY: NEON enabled; caller verified all bounds for `dim == 48`.
        unsafe {
            let zero = vdupq_n_s32(0);
            let q_scale_v = vdupq_n_f32(q_scale_attn);
            let q0 = vld1q_s8(q_ptr);
            let q1 = vld1q_s8(q_ptr.add(16));
            let q2 = vld1q_s8(q_ptr.add(32));

            let dot48 = |kp: *const i8| -> int32x4_t {
                let mut acc = dot_i8x16_neon(zero, q0, vld1q_s8(kp));
                acc = dot_i8x16_neon(acc, q1, vld1q_s8(kp.add(16)));
                dot_i8x16_neon(acc, q2, vld1q_s8(kp.add(32)))
            };

            let mut t = 0usize;
            while t + 4 <= len {
                let p0 = dot48(k_ptr.add(t * k_stride));
                let p1 = dot48(k_ptr.add((t + 1) * k_stride));
                let p2 = dot48(k_ptr.add((t + 2) * k_stride));
                let p3 = dot48(k_ptr.add((t + 3) * k_stride));
                let dots4 = hsum4_s32_neon(p0, p1, p2, p3);
                let ks_arr = [
                    *ks_ptr.add(t * k_scale_stride),
                    *ks_ptr.add((t + 1) * k_scale_stride),
                    *ks_ptr.add((t + 2) * k_scale_stride),
                    *ks_ptr.add((t + 3) * k_scale_stride),
                ];
                let ks4 = vld1q_f32(ks_arr.as_ptr());
                let sc = vmulq_f32(vcvtq_f32_s32(dots4), vmulq_f32(q_scale_v, ks4));
                vst1q_f32(s_ptr.add(t), sc);
                t += 4;
            }
            while t < len {
                let dot = vaddvq_s32(dot48(k_ptr.add(t * k_stride)));
                let k_scale = *ks_ptr.add(t * k_scale_stride);
                *s_ptr.add(t) = (dot as f32) * (q_scale_attn * k_scale);
                t += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub unsafe fn attn_weighted_sum_i8_4q_neon(
        out4: &mut [f32],
        v_base: &[i8],
        v_stride: usize,
        v_scales_base: &[f32],
        v_scale_stride: usize,
        s0: &[f32],
        s1: &[f32],
        s2: &[f32],
        s3: &[f32],
        len: usize,
        dim: usize,
    ) {
        let out_ptr = out4.as_mut_ptr();
        let v_ptr = v_base.as_ptr();
        let vs_ptr = v_scales_base.as_ptr();
        let s0_ptr = s0.as_ptr();
        let s1_ptr = s1.as_ptr();
        let s2_ptr = s2.as_ptr();
        let s3_ptr = s3.as_ptr();

        // SAFETY: NEON enabled; caller verified all slice bounds.
        unsafe {
            // Tile across `dim` in 16-element strips (16 NEON accumulators live in registers).
            let mut off = 0usize;
            while off + 16 <= dim {
                let z = vdupq_n_f32(0.0);
                let (mut a0_0, mut a0_1, mut a0_2, mut a0_3) = (z, z, z, z);
                let (mut a1_0, mut a1_1, mut a1_2, mut a1_3) = (z, z, z, z);
                let (mut a2_0, mut a2_1, mut a2_2, mut a2_3) = (z, z, z, z);
                let (mut a3_0, mut a3_1, mut a3_2, mut a3_3) = (z, z, z, z);

                for t in 0..len {
                    let v8 = vld1q_s8(v_ptr.add(t * v_stride + off));
                    let v16_lo = vmovl_s8(vget_low_s8(v8));
                    let v16_hi = vmovl_high_s8(v8);
                    let vf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16_lo)));
                    let vf1 = vcvtq_f32_s32(vmovl_high_s16(v16_lo));
                    let vf2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16_hi)));
                    let vf3 = vcvtq_f32_s32(vmovl_high_s16(v16_hi));
                    let vs = *vs_ptr.add(t * v_scale_stride);

                    let w0 = vdupq_n_f32(*s0_ptr.add(t) * vs);
                    a0_0 = vfmaq_f32(a0_0, vf0, w0);
                    a0_1 = vfmaq_f32(a0_1, vf1, w0);
                    a0_2 = vfmaq_f32(a0_2, vf2, w0);
                    a0_3 = vfmaq_f32(a0_3, vf3, w0);

                    let w1 = vdupq_n_f32(*s1_ptr.add(t) * vs);
                    a1_0 = vfmaq_f32(a1_0, vf0, w1);
                    a1_1 = vfmaq_f32(a1_1, vf1, w1);
                    a1_2 = vfmaq_f32(a1_2, vf2, w1);
                    a1_3 = vfmaq_f32(a1_3, vf3, w1);

                    let w2 = vdupq_n_f32(*s2_ptr.add(t) * vs);
                    a2_0 = vfmaq_f32(a2_0, vf0, w2);
                    a2_1 = vfmaq_f32(a2_1, vf1, w2);
                    a2_2 = vfmaq_f32(a2_2, vf2, w2);
                    a2_3 = vfmaq_f32(a2_3, vf3, w2);

                    let w3 = vdupq_n_f32(*s3_ptr.add(t) * vs);
                    a3_0 = vfmaq_f32(a3_0, vf0, w3);
                    a3_1 = vfmaq_f32(a3_1, vf1, w3);
                    a3_2 = vfmaq_f32(a3_2, vf2, w3);
                    a3_3 = vfmaq_f32(a3_3, vf3, w3);
                }

                vst1q_f32(out_ptr.add(off), a0_0);
                vst1q_f32(out_ptr.add(off + 4), a0_1);
                vst1q_f32(out_ptr.add(off + 8), a0_2);
                vst1q_f32(out_ptr.add(off + 12), a0_3);
                vst1q_f32(out_ptr.add(dim + off), a1_0);
                vst1q_f32(out_ptr.add(dim + off + 4), a1_1);
                vst1q_f32(out_ptr.add(dim + off + 8), a1_2);
                vst1q_f32(out_ptr.add(dim + off + 12), a1_3);
                vst1q_f32(out_ptr.add(2 * dim + off), a2_0);
                vst1q_f32(out_ptr.add(2 * dim + off + 4), a2_1);
                vst1q_f32(out_ptr.add(2 * dim + off + 8), a2_2);
                vst1q_f32(out_ptr.add(2 * dim + off + 12), a2_3);
                vst1q_f32(out_ptr.add(3 * dim + off), a3_0);
                vst1q_f32(out_ptr.add(3 * dim + off + 4), a3_1);
                vst1q_f32(out_ptr.add(3 * dim + off + 8), a3_2);
                vst1q_f32(out_ptr.add(3 * dim + off + 12), a3_3);
                off += 16;
            }
            while off < dim {
                let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for t in 0..len {
                    let vf = f32::from(*v_ptr.add(t * v_stride + off));
                    let vs = *vs_ptr.add(t * v_scale_stride);
                    a0 = (*s0_ptr.add(t) * vs).mul_add(vf, a0);
                    a1 = (*s1_ptr.add(t) * vs).mul_add(vf, a1);
                    a2 = (*s2_ptr.add(t) * vs).mul_add(vf, a2);
                    a3 = (*s3_ptr.add(t) * vs).mul_add(vf, a3);
                }
                *out_ptr.add(off) = a0;
                *out_ptr.add(dim + off) = a1;
                *out_ptr.add(2 * dim + off) = a2;
                *out_ptr.add(3 * dim + off) = a3;
                off += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn_weighted_sum_i8_1q_neon(
        out: &mut [f32],
        v_base: &[i8],
        v_stride: usize,
        v_scales_base: &[f32],
        v_scale_stride: usize,
        scores: &[f32],
        len: usize,
        dim: usize,
    ) {
        let out_ptr = out.as_mut_ptr();
        let v_ptr = v_base.as_ptr();
        let vs_ptr = v_scales_base.as_ptr();
        let s_ptr = scores.as_ptr();

        // SAFETY: NEON enabled; caller verified all slice bounds.
        unsafe {
            // Fast path for `dim == 64`: all 16 NEON accumulators live in registers (single pass).
            if dim == 64 {
                let z = vdupq_n_f32(0.0);
                let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
                let (mut a4, mut a5, mut a6, mut a7) = (z, z, z, z);
                let (mut a8, mut a9, mut a10, mut a11) = (z, z, z, z);
                let (mut a12, mut a13, mut a14, mut a15) = (z, z, z, z);

                for t in 0..len {
                    let vp = v_ptr.add(t * v_stride);
                    let wv = vdupq_n_f32(*s_ptr.add(t) * *vs_ptr.add(t * v_scale_stride));

                    let v0 = vld1q_s8(vp);
                    let v0_lo = vmovl_s8(vget_low_s8(v0));
                    let v0_hi = vmovl_high_s8(v0);
                    a0 = vfmaq_f32(a0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v0_lo))), wv);
                    a1 = vfmaq_f32(a1, vcvtq_f32_s32(vmovl_high_s16(v0_lo)), wv);
                    a2 = vfmaq_f32(a2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v0_hi))), wv);
                    a3 = vfmaq_f32(a3, vcvtq_f32_s32(vmovl_high_s16(v0_hi)), wv);

                    let v1 = vld1q_s8(vp.add(16));
                    let v1_lo = vmovl_s8(vget_low_s8(v1));
                    let v1_hi = vmovl_high_s8(v1);
                    a4 = vfmaq_f32(a4, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v1_lo))), wv);
                    a5 = vfmaq_f32(a5, vcvtq_f32_s32(vmovl_high_s16(v1_lo)), wv);
                    a6 = vfmaq_f32(a6, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v1_hi))), wv);
                    a7 = vfmaq_f32(a7, vcvtq_f32_s32(vmovl_high_s16(v1_hi)), wv);

                    let v2 = vld1q_s8(vp.add(32));
                    let v2_lo = vmovl_s8(vget_low_s8(v2));
                    let v2_hi = vmovl_high_s8(v2);
                    a8 = vfmaq_f32(a8, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v2_lo))), wv);
                    a9 = vfmaq_f32(a9, vcvtq_f32_s32(vmovl_high_s16(v2_lo)), wv);
                    a10 = vfmaq_f32(a10, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v2_hi))), wv);
                    a11 = vfmaq_f32(a11, vcvtq_f32_s32(vmovl_high_s16(v2_hi)), wv);

                    let v3 = vld1q_s8(vp.add(48));
                    let v3_lo = vmovl_s8(vget_low_s8(v3));
                    let v3_hi = vmovl_high_s8(v3);
                    a12 = vfmaq_f32(a12, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v3_lo))), wv);
                    a13 = vfmaq_f32(a13, vcvtq_f32_s32(vmovl_high_s16(v3_lo)), wv);
                    a14 = vfmaq_f32(a14, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v3_hi))), wv);
                    a15 = vfmaq_f32(a15, vcvtq_f32_s32(vmovl_high_s16(v3_hi)), wv);
                }

                vst1q_f32(out_ptr, a0);
                vst1q_f32(out_ptr.add(4), a1);
                vst1q_f32(out_ptr.add(8), a2);
                vst1q_f32(out_ptr.add(12), a3);
                vst1q_f32(out_ptr.add(16), a4);
                vst1q_f32(out_ptr.add(20), a5);
                vst1q_f32(out_ptr.add(24), a6);
                vst1q_f32(out_ptr.add(28), a7);
                vst1q_f32(out_ptr.add(32), a8);
                vst1q_f32(out_ptr.add(36), a9);
                vst1q_f32(out_ptr.add(40), a10);
                vst1q_f32(out_ptr.add(44), a11);
                vst1q_f32(out_ptr.add(48), a12);
                vst1q_f32(out_ptr.add(52), a13);
                vst1q_f32(out_ptr.add(56), a14);
                vst1q_f32(out_ptr.add(60), a15);
                return;
            }

            let mut off = 0usize;
            while off + 16 <= dim {
                let z = vdupq_n_f32(0.0);
                let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
                for t in 0..len {
                    let v8 = vld1q_s8(v_ptr.add(t * v_stride + off));
                    let v16_lo = vmovl_s8(vget_low_s8(v8));
                    let v16_hi = vmovl_high_s8(v8);
                    let wv = vdupq_n_f32(*s_ptr.add(t) * *vs_ptr.add(t * v_scale_stride));
                    a0 = vfmaq_f32(a0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16_lo))), wv);
                    a1 = vfmaq_f32(a1, vcvtq_f32_s32(vmovl_high_s16(v16_lo)), wv);
                    a2 = vfmaq_f32(a2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16_hi))), wv);
                    a3 = vfmaq_f32(a3, vcvtq_f32_s32(vmovl_high_s16(v16_hi)), wv);
                }
                vst1q_f32(out_ptr.add(off), a0);
                vst1q_f32(out_ptr.add(off + 4), a1);
                vst1q_f32(out_ptr.add(off + 8), a2);
                vst1q_f32(out_ptr.add(off + 12), a3);
                off += 16;
            }
            while off < dim {
                let mut acc = 0.0f32;
                for t in 0..len {
                    let w = *s_ptr.add(t) * *vs_ptr.add(t * v_scale_stride);
                    acc = w.mul_add(f32::from(*v_ptr.add(t * v_stride + off)), acc);
                }
                *out_ptr.add(off) = acc;
                off += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cact_core::kernels::fake_quant8;

    #[test]
    fn quantize_symmetric_i8_matches_fake_quant8_and_all_backends() {
        for len in [0usize, 1, 7, 8, 15, 16, 31, 48, 64, 95] {
            let src: Vec<f32> = (0..len)
                .map(|i| {
                    let x = ((i as f32) * 0.371 - 4.2).sin() * 3.5;
                    if i % 11 == 0 { 0.0 } else { x }
                })
                .collect();

            let mut dst_scalar = vec![0i8; len];
            let sc_scalar = quantize_symmetric_i8_scalar(&src, &mut dst_scalar);

            let mut fq = src.clone();
            fake_quant8(&mut fq);
            for (i, (&q, &f)) in dst_scalar.iter().zip(fq.iter()).enumerate() {
                assert!(q >= -127, "len={len} idx={i}: q={q} < -127");
                let deq = f32::from(q) * sc_scalar;
                assert_eq!(
                    deq.to_bits(),
                    f.to_bits(),
                    "len={len} idx={i}: deq={deq} fake_quant8={f}"
                );
            }

            let mut dst_disp = vec![0i8; len];
            let sc_disp = quantize_symmetric_i8(&src, &mut dst_disp);
            assert_eq!(dst_disp, dst_scalar, "dispatch mismatch at len={len}");
            assert_eq!(sc_disp.to_bits(), sc_scalar.to_bits());

            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2") {
                    let mut dst = vec![0i8; len];
                    #[allow(unsafe_code)]
                    let sc = unsafe { simd_x86::quantize_symmetric_i8_avx2(&src, &mut dst) };
                    assert_eq!(dst, dst_scalar, "avx2 mismatch at len={len}");
                    assert_eq!(sc.to_bits(), sc_scalar.to_bits());
                }
                if std::arch::is_x86_feature_detected!("sse4.1") {
                    let mut dst = vec![0i8; len];
                    #[allow(unsafe_code)]
                    let sc = unsafe { simd_x86::quantize_symmetric_i8_sse41(&src, &mut dst) };
                    assert_eq!(dst, dst_scalar, "sse4.1 mismatch at len={len}");
                    assert_eq!(sc.to_bits(), sc_scalar.to_bits());
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                if std::arch::is_aarch64_feature_detected!("neon") {
                    let mut dst = vec![0i8; len];
                    #[allow(unsafe_code)]
                    let sc = unsafe { simd_aarch64::quantize_symmetric_i8_neon(&src, &mut dst) };
                    assert_eq!(dst, dst_scalar, "neon mismatch at len={len}");
                    assert_eq!(sc.to_bits(), sc_scalar.to_bits());
                }
            }
        }

        // All-zeros edge case
        let zeros = vec![0.0f32; 48];
        let mut dst = vec![42i8; 48];
        let sc = quantize_symmetric_i8(&zeros, &mut dst);
        assert_eq!(sc, 0.0);
        assert!(dst.iter().all(|&v| v == 0));
    }

    #[test]
    fn dot_i8_i8_and_4q_exact_all_backends() {
        for dim in [0usize, 1, 7, 15, 16, 31, 32, 47, 48, 64, 97] {
            let k: Vec<i8> = (0..dim)
                .map(|i| match i % 5 {
                    0 => 127,
                    1 => -127,
                    2 => -128,
                    3 => 0,
                    _ => (i32::try_from((i * 37) % 255).unwrap() - 127) as i8,
                })
                .collect();
            let q4: Vec<i8> = (0..4 * dim)
                .map(|i| match i % 7 {
                    0 => 127,
                    1 => -127,
                    2 => 0,
                    _ => (i32::try_from((i * 53 + 17) % 255).unwrap() - 127) as i8,
                })
                .collect();

            let ref_4q = dot_i8_i8_4q_scalar(&q4, &k);
            assert_eq!(dot_i8_i8_4q(&q4, &k), ref_4q, "4q dispatch dim={dim}");

            for h in 0..4 {
                let qh = &q4[h * dim..(h + 1) * dim];
                let ref_1q = dot_i8_i8_scalar(qh, &k);
                assert_eq!(ref_1q, ref_4q[h]);
                assert_eq!(dot_i8_i8(qh, &k), ref_1q, "1q dispatch dim={dim} h={h}");

                #[cfg(target_arch = "x86_64")]
                {
                    if std::arch::is_x86_feature_detected!("avx2") {
                        #[allow(unsafe_code)]
                        let got = unsafe { simd_x86::dot_i8_i8_avx2(qh, &k) };
                        assert_eq!(got, ref_1q, "avx2 1q dim={dim} h={h}");
                    }
                    if std::arch::is_x86_feature_detected!("ssse3") {
                        #[allow(unsafe_code)]
                        let got = unsafe { simd_x86::dot_i8_i8_ssse3(qh, &k) };
                        assert_eq!(got, ref_1q, "ssse3 1q dim={dim} h={h}");
                    }
                }
                #[cfg(target_arch = "aarch64")]
                {
                    if std::arch::is_aarch64_feature_detected!("dotprod") {
                        #[allow(unsafe_code)]
                        let got = unsafe { simd_aarch64::dot_i8_i8_dotprod(qh, &k) };
                        assert_eq!(got, ref_1q, "dotprod 1q dim={dim} h={h}");
                    }
                    if std::arch::is_aarch64_feature_detected!("neon") {
                        #[allow(unsafe_code)]
                        let got = unsafe { simd_aarch64::dot_i8_i8_neon(qh, &k) };
                        assert_eq!(got, ref_1q, "neon 1q dim={dim} h={h}");
                    }
                }
            }

            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2") {
                    #[allow(unsafe_code)]
                    let got = unsafe { simd_x86::dot_i8_i8_4q_avx2(&q4, &k) };
                    assert_eq!(got, ref_4q, "avx2 4q dim={dim}");
                }
                if std::arch::is_x86_feature_detected!("ssse3") {
                    #[allow(unsafe_code)]
                    let got = unsafe { simd_x86::dot_i8_i8_4q_ssse3(&q4, &k) };
                    assert_eq!(got, ref_4q, "ssse3 4q dim={dim}");
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    #[allow(unsafe_code)]
                    let got = unsafe { simd_aarch64::dot_i8_i8_4q_dotprod(&q4, &k) };
                    assert_eq!(got, ref_4q, "dotprod 4q dim={dim}");
                }
                if std::arch::is_aarch64_feature_detected!("neon") {
                    #[allow(unsafe_code)]
                    let got = unsafe { simd_aarch64::dot_i8_i8_4q_neon(&q4, &k) };
                    assert_eq!(got, ref_4q, "neon 4q dim={dim}");
                }
            }
        }
    }

    #[test]
    fn axpy_f32_i8_and_4q_match_scalar_bit_exact_all_backends() {
        let weights = [0.125f32, -0.375, 0.75, 0.03125];
        for dim in [0usize, 1, 3, 4, 7, 8, 15, 16, 48, 64, 77] {
            let v: Vec<i8> = (0..dim)
                .map(|i| (i32::try_from((i * 41 + 9) % 255).unwrap() - 127) as i8)
                .collect();
            let init4: Vec<f32> = (0..4 * dim)
                .map(|i| ((i as f32) * 0.19).cos() * 0.5)
                .collect();

            let mut ref4 = init4.clone();
            axpy_f32_i8_4q_scalar(&mut ref4, &v, weights);

            let mut disp4 = init4.clone();
            axpy_f32_i8_4q(&mut disp4, &v, weights);
            for (i, (&g, &r)) in disp4.iter().zip(ref4.iter()).enumerate() {
                assert_eq!(g.to_bits(), r.to_bits(), "4q dispatch dim={dim} idx={i}");
            }

            let mut ref1 = init4[..dim].to_vec();
            axpy_f32_i8_scalar(&mut ref1, &v, weights[0]);
            let mut disp1 = init4[..dim].to_vec();
            axpy_f32_i8(&mut disp1, &v, weights[0]);
            for (i, (&g, &r)) in disp1.iter().zip(ref1.iter()).enumerate() {
                assert_eq!(g.to_bits(), r.to_bits(), "1q dispatch dim={dim} idx={i}");
            }

            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2") {
                    let mut g1 = init4[..dim].to_vec();
                    let mut g4 = init4.clone();
                    #[allow(unsafe_code)]
                    unsafe {
                        simd_x86::axpy_f32_i8_avx2(&mut g1, &v, weights[0]);
                        simd_x86::axpy_f32_i8_4q_avx2(&mut g4, &v, weights);
                    }
                    assert_eq!(
                        g1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        ref1.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                    );
                    assert_eq!(
                        g4.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        ref4.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                    );
                }
                if std::arch::is_x86_feature_detected!("sse4.1") {
                    let mut g1 = init4[..dim].to_vec();
                    let mut g4 = init4.clone();
                    #[allow(unsafe_code)]
                    unsafe {
                        simd_x86::axpy_f32_i8_sse41(&mut g1, &v, weights[0]);
                        simd_x86::axpy_f32_i8_4q_sse41(&mut g4, &v, weights);
                    }
                    assert_eq!(
                        g1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        ref1.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                    );
                    assert_eq!(
                        g4.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        ref4.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                    );
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                if std::arch::is_aarch64_feature_detected!("neon") {
                    let mut g1 = init4[..dim].to_vec();
                    let mut g4 = init4.clone();
                    #[allow(unsafe_code)]
                    unsafe {
                        simd_aarch64::axpy_f32_i8_neon(&mut g1, &v, weights[0]);
                        simd_aarch64::axpy_f32_i8_4q_neon(&mut g4, &v, weights);
                    }
                    assert_eq!(
                        g1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        ref1.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                    );
                    assert_eq!(
                        g4.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        ref4.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                    );
                }
            }
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn sequence_attn_scores_and_weighted_sum_parity_all_backends() {
        for &(dim_qk, dim_v, len, stride_mul) in &[
            (48usize, 64usize, 0usize, 1usize),
            (48, 64, 1, 1),
            (48, 64, 5, 2),
            (48, 64, 37, 2),
            (32, 40, 11, 2),
            (53, 71, 9, 1),
        ] {
            let q4: Vec<i8> = (0..4 * dim_qk)
                .map(|i| (i32::try_from((i * 53 + 17) % 255).unwrap() - 127) as i8)
                .collect();
            let q_scale_attn = [0.013f32, 0.021, 0.017, 0.009];
            let k_stride = dim_qk * stride_mul;
            let k_scale_stride = stride_mul;
            let k_buf: Vec<i8> = (0..len * k_stride)
                .map(|i| (i32::try_from((i * 37 + 5) % 255).unwrap() - 127) as i8)
                .collect();
            let k_scales: Vec<f32> = (0..len * k_scale_stride)
                .map(|i| 0.01 + ((i % 7) as f32) * 0.003)
                .collect();

            let (mut r0, mut r1, mut r2, mut r3) = (
                vec![0.0; len],
                vec![0.0; len],
                vec![0.0; len],
                vec![0.0; len],
            );
            attn_scores_i8_4q_scalar(
                &q4,
                q_scale_attn,
                &k_buf,
                k_stride,
                &k_scales,
                k_scale_stride,
                len,
                dim_qk,
                &mut r0,
                &mut r1,
                &mut r2,
                &mut r3,
            );

            let (mut d0, mut d1, mut d2, mut d3) = (
                vec![0.0; len],
                vec![0.0; len],
                vec![0.0; len],
                vec![0.0; len],
            );
            attn_scores_i8_4q(
                &q4,
                q_scale_attn,
                &k_buf,
                k_stride,
                &k_scales,
                k_scale_stride,
                len,
                dim_qk,
                &mut d0,
                &mut d1,
                &mut d2,
                &mut d3,
            );
            assert_eq!(d0, r0);
            assert_eq!(d1, r1);
            assert_eq!(d2, r2);
            assert_eq!(d3, r3);

            for (h, r_h) in [&r0, &r1, &r2, &r3].iter().enumerate() {
                let mut s1 = vec![0.0; len];
                attn_scores_i8_1q(
                    &q4[h * dim_qk..(h + 1) * dim_qk],
                    q_scale_attn[h],
                    &k_buf,
                    k_stride,
                    &k_scales,
                    k_scale_stride,
                    len,
                    dim_qk,
                    &mut s1,
                );
                assert_eq!(s1, **r_h, "1q scores mismatch h={h}");
            }

            let v_stride = dim_v * stride_mul;
            let v_scale_stride = stride_mul;
            let v_buf: Vec<i8> = (0..len * v_stride)
                .map(|i| (i32::try_from((i * 41 + 9) % 255).unwrap() - 127) as i8)
                .collect();
            let v_scales: Vec<f32> = (0..len * v_scale_stride)
                .map(|i| 0.02 + ((i % 5) as f32) * 0.004)
                .collect();
            let s0: Vec<f32> = (0..len).map(|i| 0.05 + (i as f32) * 0.002).collect();
            let s1: Vec<f32> = (0..len)
                .map(|i| 0.03 + ((len - i) as f32) * 0.001)
                .collect();
            let s2: Vec<f32> = (0..len).map(|i| 0.04 + ((i % 4) as f32) * 0.01).collect();
            let s3: Vec<f32> = (0..len).map(|i| 0.02 + ((i % 3) as f32) * 0.015).collect();

            let mut out_ref = vec![0.0f32; 4 * dim_v];
            attn_weighted_sum_i8_4q_scalar(
                &mut out_ref,
                &v_buf,
                v_stride,
                &v_scales,
                v_scale_stride,
                &s0,
                &s1,
                &s2,
                &s3,
                len,
                dim_v,
            );
            let mut out_4q = vec![0.0f32; 4 * dim_v];
            attn_weighted_sum_i8_4q(
                &mut out_4q,
                &v_buf,
                v_stride,
                &v_scales,
                v_scale_stride,
                &s0,
                &s1,
                &s2,
                &s3,
                len,
                dim_v,
            );

            // 4q and 1q dispatched kernels must be bit-exact with each other, and within ~1e-5 of scalar (FMA rounding).
            for (h, sh) in [&s0, &s1, &s2, &s3].iter().enumerate() {
                let mut out_1q = vec![0.0f32; dim_v];
                attn_weighted_sum_i8_1q(
                    &mut out_1q,
                    &v_buf,
                    v_stride,
                    &v_scales,
                    v_scale_stride,
                    sh,
                    len,
                    dim_v,
                );
                let got4 = &out_4q[h * dim_v..(h + 1) * dim_v];
                let ref4 = &out_ref[h * dim_v..(h + 1) * dim_v];
                for i in 0..dim_v {
                    assert_eq!(
                        got4[i].to_bits(),
                        out_1q[i].to_bits(),
                        "4q vs 1q bit mismatch dim_v={dim_v} len={len} h={h} i={i}"
                    );
                    assert!(
                        (got4[i] - ref4[i]).abs() <= 1e-4,
                        "4q vs scalar diff dim_v={dim_v} len={len} h={h} i={i}: {} vs {}",
                        got4[i],
                        ref4[i]
                    );
                }
            }
        }
    }
}
