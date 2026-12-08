//! Runtime-dispatched SIMD kernels for Needle 3's symmetric int8 KV cache.
//!
//! Provides `AVX2`, `SSE4.1`, `ARM64 NEON+dotprod`, `ARM64 NEON`, and exact scalar
//! implementations for:
//! - [`quantize_symmetric_i8`]: symmetric `f32 -> i8` (`[-127, 127]`) quantization matching
//!   `cact_core::kernels::fake_quant8` bit-for-bit.
//! - [`dot_i8_i8`] and [`dot_i8_i8_6q`]: exact signed `i8 * i8 -> i32` dot products (single head
//!   and 6-head GQA grouped `12q:2kv` with a single `K` load feeding 6 `Q` heads), exact over the
//!   full `i8` range `[-128, 127]`.
//! - [`axpy_f32_i8`] and [`axpy_f32_i8_6q`]: `f32` accumulation of `i8` values (single head and
//!   6-head GQA grouped with a single `i8 -> f32` `V` load feeding 6 `f32` accumulators), using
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

/// Runtime-dispatched exact `i8 * i8 -> i32` dot product.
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
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            return unsafe { simd_x86::dot_i8_i8_sse41(a, b) };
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

/// Scalar reference 6-head grouped exact `i8 * i8 -> i32` dot product.
#[inline]
#[must_use]
pub(crate) fn dot_i8_i8_6q_scalar(q6: &[i8], k: &[i8]) -> [i32; 6] {
    let dim = k.len();
    assert_eq!(q6.len(), 6 * dim);
    let mut out = [0i32; 6];
    for (h, acc) in out.iter_mut().enumerate() {
        let qh = &q6[h * dim..(h + 1) * dim];
        let mut sum = 0i32;
        for (&qv, &kv) in qh.iter().zip(k.iter()) {
            sum += i32::from(qv) * i32::from(kv);
        }
        *acc = sum;
    }
    out
}

/// Runtime-dispatched 6-head grouped exact `i8 * i8 -> i32` dot product (1 `K` load -> 6 `Q` dots).
#[inline]
#[must_use]
pub(crate) fn dot_i8_i8_6q(q6: &[i8], k: &[i8]) -> [i32; 6] {
    assert_eq!(q6.len(), 6 * k.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support.
            #[allow(unsafe_code)]
            return unsafe { simd_x86::dot_i8_i8_6q_avx2(q6, k) };
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            return unsafe { simd_x86::dot_i8_i8_6q_sse41(q6, k) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: Runtime check confirmed NEON + dotprod support.
            #[allow(unsafe_code)]
            return unsafe { simd_aarch64::dot_i8_i8_6q_dotprod(q6, k) };
        }
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Runtime check confirmed NEON support.
            #[allow(unsafe_code)]
            return unsafe { simd_aarch64::dot_i8_i8_6q_neon(q6, k) };
        }
    }
    dot_i8_i8_6q_scalar(q6, k)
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

/// Scalar reference 6-head grouped `axpy_f32_i8`.
#[inline]
pub(crate) fn axpy_f32_i8_6q_scalar(dst6: &mut [f32], v_q: &[i8], weights_times_scale: [f32; 6]) {
    let dim = v_q.len();
    assert_eq!(dst6.len(), 6 * dim);
    for (h, &w) in weights_times_scale.iter().enumerate() {
        let dst = &mut dst6[h * dim..(h + 1) * dim];
        for (d, &v) in dst.iter_mut().zip(v_q.iter()) {
            *d += w * f32::from(v);
        }
    }
}

/// Runtime-dispatched 6-head grouped `axpy_f32_i8` (1 SIMD `i8 -> f32` load -> 6 accumulators).
#[inline]
pub(crate) fn axpy_f32_i8_6q(dst6: &mut [f32], v_q: &[i8], weights_times_scale: [f32; 6]) {
    assert_eq!(dst6.len(), 6 * v_q.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::axpy_f32_i8_6q_avx2(dst6, v_q, weights_times_scale);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::axpy_f32_i8_6q_sse41(dst6, v_q, weights_times_scale);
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
                simd_aarch64::axpy_f32_i8_6q_neon(dst6, v_q, weights_times_scale);
            }
            return;
        }
    }
    axpy_f32_i8_6q_scalar(dst6, v_q, weights_times_scale);
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code, clippy::cast_ptr_alignment)]
pub(crate) mod simd_x86 {
    use std::arch::x86_64::{
        __m128, __m128i, __m256, __m256i, _CMP_LT_OQ, _mm_add_epi32, _mm_add_ps, _mm_and_ps,
        _mm_castsi128_ps, _mm_cmplt_ps, _mm_cvtepi8_epi16, _mm_cvtepi8_epi32, _mm_cvtepi32_ps,
        _mm_cvtsi32_si128, _mm_cvtsi128_si32, _mm_cvtss_f32, _mm_cvttps_epi32, _mm_floor_ps,
        _mm_loadl_epi64, _mm_loadu_ps, _mm_loadu_si128, _mm_madd_epi16, _mm_max_ps, _mm_max_ss,
        _mm_min_ps, _mm_movehl_ps, _mm_mul_ps, _mm_or_ps, _mm_packs_epi16, _mm_packs_epi32,
        _mm_set1_epi32, _mm_set1_ps, _mm_setzero_ps, _mm_setzero_si128, _mm_shuffle_epi32,
        _mm_shuffle_ps, _mm_srli_si128, _mm_storel_epi64, _mm_storeu_ps, _mm_storeu_si128,
        _mm_unpackhi_epi64, _mm256_add_epi32, _mm256_add_ps, _mm256_and_ps, _mm256_castps256_ps128,
        _mm256_castsi256_ps, _mm256_castsi256_si128, _mm256_cmp_ps, _mm256_cvtepi8_epi16,
        _mm256_cvtepi8_epi32, _mm256_cvtepi32_ps, _mm256_cvttps_epi32, _mm256_extractf128_ps,
        _mm256_extracti128_si256, _mm256_floor_ps, _mm256_loadu_ps, _mm256_madd_epi16,
        _mm256_max_ps, _mm256_min_ps, _mm256_mul_ps, _mm256_or_ps, _mm256_packs_epi32,
        _mm256_permute4x64_epi64, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_setzero_si256, _mm256_storeu_ps,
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

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum_epi32_avx2(v: __m256i) -> i32 {
        let lo = _mm256_castsi256_si128(v);
        let hi = _mm256_extracti128_si256::<1>(v);
        // SAFETY: AVX2 implies SSE2.
        unsafe { hsum_epi32_sse(_mm_add_epi32(lo, hi)) }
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

    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_i8_i8_avx2(a: &[i8], b: &[i8]) -> i32 {
        assert_eq!(a.len(), b.len());
        let len = a.len();
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        // SAFETY: AVX2 enabled; all loads stay within `0..len`.
        // `vpmovsxbw` + `vpmaddwd` is exact over the full signed `i8` range `[-128, 127]`.
        unsafe {
            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();
            let mut acc2 = _mm256_setzero_si256();

            let mut i = 0usize;
            while i + 48 <= len {
                let a0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(a_ptr.add(i).cast::<__m128i>()));
                let b0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(b_ptr.add(i).cast::<__m128i>()));
                let a1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(a_ptr.add(i + 16).cast::<__m128i>()));
                let b1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(b_ptr.add(i + 16).cast::<__m128i>()));
                let a2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(a_ptr.add(i + 32).cast::<__m128i>()));
                let b2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(b_ptr.add(i + 32).cast::<__m128i>()));
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a0, b0));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a1, b1));
                acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(a2, b2));
                i += 48;
            }
            acc0 = _mm256_add_epi32(_mm256_add_epi32(acc0, acc1), acc2);
            while i + 16 <= len {
                let av = _mm256_cvtepi8_epi16(_mm_loadu_si128(a_ptr.add(i).cast::<__m128i>()));
                let bv = _mm256_cvtepi8_epi16(_mm_loadu_si128(b_ptr.add(i).cast::<__m128i>()));
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(av, bv));
                i += 16;
            }

            let mut sum = hsum_epi32_avx2(acc0);
            while i < len {
                sum += i32::from(*a_ptr.add(i)) * i32::from(*b_ptr.add(i));
                i += 1;
            }
            sum
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub unsafe fn dot_i8_i8_sse41(a: &[i8], b: &[i8]) -> i32 {
        assert_eq!(a.len(), b.len());
        let len = a.len();
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        // SAFETY: SSE4.1 enabled; all loads stay within `0..len`.
        // `pmovsxbw` + `pmaddwd` is exact over the full signed `i8` range `[-128, 127]`.
        unsafe {
            let mut acc0 = _mm_setzero_si128();
            let mut acc1 = _mm_setzero_si128();

            let mut i = 0usize;
            while i + 16 <= len {
                let a0 = _mm_cvtepi8_epi16(_mm_loadl_epi64(a_ptr.add(i).cast::<__m128i>()));
                let b0 = _mm_cvtepi8_epi16(_mm_loadl_epi64(b_ptr.add(i).cast::<__m128i>()));
                let a1 = _mm_cvtepi8_epi16(_mm_loadl_epi64(a_ptr.add(i + 8).cast::<__m128i>()));
                let b1 = _mm_cvtepi8_epi16(_mm_loadl_epi64(b_ptr.add(i + 8).cast::<__m128i>()));
                acc0 = _mm_add_epi32(acc0, _mm_madd_epi16(a0, b0));
                acc1 = _mm_add_epi32(acc1, _mm_madd_epi16(a1, b1));
                i += 16;
            }
            while i + 8 <= len {
                let av = _mm_cvtepi8_epi16(_mm_loadl_epi64(a_ptr.add(i).cast::<__m128i>()));
                let bv = _mm_cvtepi8_epi16(_mm_loadl_epi64(b_ptr.add(i).cast::<__m128i>()));
                acc0 = _mm_add_epi32(acc0, _mm_madd_epi16(av, bv));
                i += 8;
            }

            let mut sum = hsum_epi32_sse(_mm_add_epi32(acc0, acc1));
            while i < len {
                sum += i32::from(*a_ptr.add(i)) * i32::from(*b_ptr.add(i));
                i += 1;
            }
            sum
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_i8_i8_6q_avx2(q6: &[i8], k: &[i8]) -> [i32; 6] {
        let dim = k.len();
        assert_eq!(q6.len(), 6 * dim);
        let q_ptr = q6.as_ptr();
        let k_ptr = k.as_ptr();

        // SAFETY: AVX2 enabled; `q6.len() == 6 * dim` and `k.len() == dim` verified above.
        unsafe {
            if dim == 48 {
                let k0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(k_ptr.cast::<__m128i>()));
                let k1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(k_ptr.add(16).cast::<__m128i>()));
                let k2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(k_ptr.add(32).cast::<__m128i>()));

                let mut out = [0i32; 6];
                for (h, slot) in out.iter_mut().enumerate() {
                    let qp = q_ptr.add(h * 48);
                    let q0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(qp.cast::<__m128i>()));
                    let q1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(qp.add(16).cast::<__m128i>()));
                    let q2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(qp.add(32).cast::<__m128i>()));
                    let acc = _mm256_add_epi32(
                        _mm256_add_epi32(_mm256_madd_epi16(k0, q0), _mm256_madd_epi16(k1, q1)),
                        _mm256_madd_epi16(k2, q2),
                    );
                    *slot = hsum_epi32_avx2(acc);
                }
                return out;
            }

            let mut acc = [_mm256_setzero_si256(); 6];
            let mut i = 0usize;
            while i + 16 <= dim {
                let kv = _mm256_cvtepi8_epi16(_mm_loadu_si128(k_ptr.add(i).cast::<__m128i>()));
                for (h, a) in acc.iter_mut().enumerate() {
                    let qv = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                        q_ptr.add(h * dim + i).cast::<__m128i>(),
                    ));
                    *a = _mm256_add_epi32(*a, _mm256_madd_epi16(kv, qv));
                }
                i += 16;
            }

            let mut out = [0i32; 6];
            for h in 0..6 {
                let mut sum = hsum_epi32_avx2(acc[h]);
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

    #[target_feature(enable = "sse4.1")]
    pub unsafe fn dot_i8_i8_6q_sse41(q6: &[i8], k: &[i8]) -> [i32; 6] {
        let dim = k.len();
        assert_eq!(q6.len(), 6 * dim);
        let q_ptr = q6.as_ptr();
        let k_ptr = k.as_ptr();

        // SAFETY: SSE4.1 enabled; `q6.len() == 6 * dim` and `k.len() == dim` verified above.
        unsafe {
            if dim == 48 {
                let k0 = _mm_cvtepi8_epi16(_mm_loadl_epi64(k_ptr.cast::<__m128i>()));
                let k1 = _mm_cvtepi8_epi16(_mm_loadl_epi64(k_ptr.add(8).cast::<__m128i>()));
                let k2 = _mm_cvtepi8_epi16(_mm_loadl_epi64(k_ptr.add(16).cast::<__m128i>()));
                let k3 = _mm_cvtepi8_epi16(_mm_loadl_epi64(k_ptr.add(24).cast::<__m128i>()));
                let k4 = _mm_cvtepi8_epi16(_mm_loadl_epi64(k_ptr.add(32).cast::<__m128i>()));
                let k5 = _mm_cvtepi8_epi16(_mm_loadl_epi64(k_ptr.add(40).cast::<__m128i>()));

                let mut out = [0i32; 6];
                for (h, slot) in out.iter_mut().enumerate() {
                    let qp = q_ptr.add(h * 48);
                    let p0 = _mm_madd_epi16(k0, _mm_cvtepi8_epi16(_mm_loadl_epi64(qp.cast())));
                    let p1 =
                        _mm_madd_epi16(k1, _mm_cvtepi8_epi16(_mm_loadl_epi64(qp.add(8).cast())));
                    let p2 =
                        _mm_madd_epi16(k2, _mm_cvtepi8_epi16(_mm_loadl_epi64(qp.add(16).cast())));
                    let p3 =
                        _mm_madd_epi16(k3, _mm_cvtepi8_epi16(_mm_loadl_epi64(qp.add(24).cast())));
                    let p4 =
                        _mm_madd_epi16(k4, _mm_cvtepi8_epi16(_mm_loadl_epi64(qp.add(32).cast())));
                    let p5 =
                        _mm_madd_epi16(k5, _mm_cvtepi8_epi16(_mm_loadl_epi64(qp.add(40).cast())));
                    let s01 = _mm_add_epi32(p0, p1);
                    let s23 = _mm_add_epi32(p2, p3);
                    let s45 = _mm_add_epi32(p4, p5);
                    *slot = hsum_epi32_sse(_mm_add_epi32(_mm_add_epi32(s01, s23), s45));
                }
                return out;
            }

            let mut acc = [_mm_setzero_si128(); 6];
            let mut i = 0usize;
            while i + 8 <= dim {
                let kv = _mm_cvtepi8_epi16(_mm_loadl_epi64(k_ptr.add(i).cast::<__m128i>()));
                for (h, a) in acc.iter_mut().enumerate() {
                    let qv = _mm_cvtepi8_epi16(_mm_loadl_epi64(
                        q_ptr.add(h * dim + i).cast::<__m128i>(),
                    ));
                    *a = _mm_add_epi32(*a, _mm_madd_epi16(kv, qv));
                }
                i += 8;
            }

            let mut out = [0i32; 6];
            for h in 0..6 {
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

    #[target_feature(enable = "avx2")]
    pub unsafe fn axpy_f32_i8_6q_avx2(dst6: &mut [f32], v_q: &[i8], weights_times_scale: [f32; 6]) {
        let dim = v_q.len();
        assert_eq!(dst6.len(), 6 * dim);
        let d_ptr = dst6.as_mut_ptr();
        let v_ptr = v_q.as_ptr();

        // SAFETY: AVX2 enabled; `dst6.len() == 6 * dim` and `v_q.len() == dim` verified above.
        // Uses IEEE-754 `add(d, mul(w, v))` to preserve bit-exact parity with scalar/SSE4.1/NEON.
        unsafe {
            let w = [
                _mm256_set1_ps(weights_times_scale[0]),
                _mm256_set1_ps(weights_times_scale[1]),
                _mm256_set1_ps(weights_times_scale[2]),
                _mm256_set1_ps(weights_times_scale[3]),
                _mm256_set1_ps(weights_times_scale[4]),
                _mm256_set1_ps(weights_times_scale[5]),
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

    #[target_feature(enable = "sse4.1")]
    pub unsafe fn axpy_f32_i8_6q_sse41(
        dst6: &mut [f32],
        v_q: &[i8],
        weights_times_scale: [f32; 6],
    ) {
        let dim = v_q.len();
        assert_eq!(dst6.len(), 6 * dim);
        let d_ptr = dst6.as_mut_ptr();
        let v_ptr = v_q.as_ptr();

        // SAFETY: SSE4.1 enabled; `dst6.len() == 6 * dim` and `v_q.len() == dim` verified above.
        unsafe {
            let w = [
                _mm_set1_ps(weights_times_scale[0]),
                _mm_set1_ps(weights_times_scale[1]),
                _mm_set1_ps(weights_times_scale[2]),
                _mm_set1_ps(weights_times_scale[3]),
                _mm_set1_ps(weights_times_scale[4]),
                _mm_set1_ps(weights_times_scale[5]),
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
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
pub(crate) mod simd_aarch64 {
    use std::arch::aarch64::{
        float32x4_t, int8x16_t, int32x4_t, vabsq_f32, vaddq_f32, vaddvq_s32, vandq_u32, vcltzq_f32,
        vcvtq_f32_s32, vcvtq_s32_f32, vdotq_s32, vdupq_n_f32, vdupq_n_s32, vdupq_n_u32,
        vget_low_s8, vget_low_s16, vld1q_f32, vld1q_s8, vmaxq_f32, vmaxvq_f32, vminq_f32,
        vmovl_high_s8, vmovl_high_s16, vmovl_s8, vmovl_s16, vmull_high_s8, vmull_s8, vmulq_f32,
        vorrq_u32, vpadalq_s16, vqmovn_high_s16, vqmovn_high_s32, vqmovn_s16, vqmovn_s32,
        vreinterpretq_f32_u32, vreinterpretq_u32_f32, vrndmq_f32, vst1_s8, vst1q_f32, vst1q_s8,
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
        sign_mask: std::arch::aarch64::uint32x4_t,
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
    pub unsafe fn dot_i8_i8_6q_dotprod(q6: &[i8], k: &[i8]) -> [i32; 6] {
        let dim = k.len();
        assert_eq!(q6.len(), 6 * dim);
        let q_ptr = q6.as_ptr();
        let k_ptr = k.as_ptr();

        // SAFETY: NEON + dotprod enabled; `q6.len() == 6 * dim` and `k.len() == dim`.
        unsafe {
            if dim == 48 {
                let k0 = vld1q_s8(k_ptr);
                let k1 = vld1q_s8(k_ptr.add(16));
                let k2 = vld1q_s8(k_ptr.add(32));
                let zero = vdupq_n_s32(0);
                let mut out = [0i32; 6];
                for (h, slot) in out.iter_mut().enumerate() {
                    let qp = q_ptr.add(h * 48);
                    let mut acc = vdotq_s32(zero, k0, vld1q_s8(qp));
                    acc = vdotq_s32(acc, k1, vld1q_s8(qp.add(16)));
                    acc = vdotq_s32(acc, k2, vld1q_s8(qp.add(32)));
                    *slot = vaddvq_s32(acc);
                }
                return out;
            }

            let mut acc = [vdupq_n_s32(0); 6];
            let mut i = 0usize;
            while i + 16 <= dim {
                let kv = vld1q_s8(k_ptr.add(i));
                for (h, a) in acc.iter_mut().enumerate() {
                    *a = vdotq_s32(*a, kv, vld1q_s8(q_ptr.add(h * dim + i)));
                }
                i += 16;
            }

            let mut out = [0i32; 6];
            for h in 0..6 {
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
    pub unsafe fn dot_i8_i8_6q_neon(q6: &[i8], k: &[i8]) -> [i32; 6] {
        let dim = k.len();
        assert_eq!(q6.len(), 6 * dim);
        let q_ptr = q6.as_ptr();
        let k_ptr = k.as_ptr();

        // SAFETY: NEON enabled; `q6.len() == 6 * dim` and `k.len() == dim`.
        unsafe {
            if dim == 48 {
                let k0 = vld1q_s8(k_ptr);
                let k1 = vld1q_s8(k_ptr.add(16));
                let k2 = vld1q_s8(k_ptr.add(32));
                let zero = vdupq_n_s32(0);
                let mut out = [0i32; 6];
                for (h, slot) in out.iter_mut().enumerate() {
                    let qp = q_ptr.add(h * 48);
                    let mut acc = dot_i8x16_neon(zero, k0, vld1q_s8(qp));
                    acc = dot_i8x16_neon(acc, k1, vld1q_s8(qp.add(16)));
                    acc = dot_i8x16_neon(acc, k2, vld1q_s8(qp.add(32)));
                    *slot = vaddvq_s32(acc);
                }
                return out;
            }

            let mut acc = [vdupq_n_s32(0); 6];
            let mut i = 0usize;
            while i + 16 <= dim {
                let kv = vld1q_s8(k_ptr.add(i));
                for (h, a) in acc.iter_mut().enumerate() {
                    *a = dot_i8x16_neon(*a, kv, vld1q_s8(q_ptr.add(h * dim + i)));
                }
                i += 16;
            }

            let mut out = [0i32; 6];
            for h in 0..6 {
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
    pub unsafe fn axpy_f32_i8_neon(dst: &mut [f32], v_q: &[i8], weight_times_scale: f32) {
        assert_eq!(dst.len(), v_q.len());
        let len = dst.len();
        let d_ptr = dst.as_mut_ptr();
        let v_ptr = v_q.as_ptr();

        // SAFETY: NEON enabled; all loads/stores stay within `0..len`.
        // Uses IEEE-754 `add(d, mul(w, v))` to preserve bit-exact parity with scalar/SSE4.1/AVX2.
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

    #[target_feature(enable = "neon")]
    pub unsafe fn axpy_f32_i8_6q_neon(dst6: &mut [f32], v_q: &[i8], weights_times_scale: [f32; 6]) {
        let dim = v_q.len();
        assert_eq!(dst6.len(), 6 * dim);
        let d_ptr = dst6.as_mut_ptr();
        let v_ptr = v_q.as_ptr();

        // SAFETY: NEON enabled; `dst6.len() == 6 * dim` and `v_q.len() == dim` verified above.
        // Uses IEEE-754 `add(d, mul(w, v))` to preserve bit-exact parity with scalar/SSE4.1/AVX2.
        unsafe {
            let w = [
                vdupq_n_f32(weights_times_scale[0]),
                vdupq_n_f32(weights_times_scale[1]),
                vdupq_n_f32(weights_times_scale[2]),
                vdupq_n_f32(weights_times_scale[3]),
                vdupq_n_f32(weights_times_scale[4]),
                vdupq_n_f32(weights_times_scale[5]),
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
}
