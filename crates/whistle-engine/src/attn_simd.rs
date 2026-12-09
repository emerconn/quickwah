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

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code, clippy::cast_ptr_alignment)]
pub(crate) mod simd_x86 {
    use std::arch::x86_64::{
        __m128, __m128i, __m256, __m256i, _CMP_LT_OQ, _mm_abs_epi8, _mm_add_epi32, _mm_add_ps,
        _mm_and_ps, _mm_castsi128_ps, _mm_cmplt_ps, _mm_cvtepi8_epi32, _mm_cvtepi32_ps,
        _mm_cvtsi32_si128, _mm_cvtsi128_si32, _mm_cvtss_f32, _mm_cvttps_epi32, _mm_floor_ps,
        _mm_loadl_epi64, _mm_loadu_ps, _mm_loadu_si128, _mm_madd_epi16, _mm_maddubs_epi16,
        _mm_max_ps, _mm_max_ss, _mm_min_ps, _mm_movehl_ps, _mm_mul_ps, _mm_or_ps, _mm_packs_epi16,
        _mm_packs_epi32, _mm_set1_epi16, _mm_set1_epi32, _mm_set1_ps, _mm_setzero_ps,
        _mm_setzero_si128, _mm_shuffle_epi32, _mm_shuffle_ps, _mm_sign_epi8, _mm_srli_si128,
        _mm_storel_epi64, _mm_storeu_ps, _mm_storeu_si128, _mm_unpackhi_epi64, _mm256_abs_epi8,
        _mm256_add_epi32, _mm256_add_ps, _mm256_and_ps, _mm256_castps256_ps128,
        _mm256_castsi256_ps, _mm256_castsi256_si128, _mm256_cmp_ps, _mm256_cvtepi8_epi32,
        _mm256_cvtepi32_ps, _mm256_cvttps_epi32, _mm256_extractf128_ps, _mm256_extracti128_si256,
        _mm256_floor_ps, _mm256_loadu_ps, _mm256_loadu_si256, _mm256_madd_epi16,
        _mm256_maddubs_epi16, _mm256_max_ps, _mm256_min_ps, _mm256_mul_ps, _mm256_or_ps,
        _mm256_packs_epi32, _mm256_permute4x64_epi64, _mm256_set1_epi16, _mm256_set1_epi32,
        _mm256_set1_ps, _mm256_setzero_ps, _mm256_setzero_si256, _mm256_sign_epi8,
        _mm256_storeu_ps,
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
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
pub(crate) mod simd_aarch64 {
    use std::arch::aarch64::{
        float32x4_t, int8x16_t, int32x4_t, uint32x4_t, vabsq_f32, vaddq_f32, vaddvq_s32, vandq_u32,
        vcltzq_f32, vcvtq_f32_s32, vcvtq_s32_f32, vdotq_s32, vdupq_n_f32, vdupq_n_s32, vdupq_n_u32,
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
}
