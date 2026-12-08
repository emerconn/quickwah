//! Pure-Rust runtime-dispatched SIMD transcendental math kernels
//! (`AVX2+FMA`, `SSE4.1`, `ARM64 NEON`, scalar fallback) for `tts-engine`.
//!
//! All vector primitives target `<= 2-4 ULP` accuracy across their full domains
//! (including large phases up to `~100,000 rad` for `sin`/`cos`, subnormals and
//! saturation for `exp`/`tanh`, and all four quadrants + signed zeros for `atan2`).

#![allow(
    clippy::cast_possible_wrap,
    clippy::excessive_precision,
    clippy::many_single_char_names,
    clippy::similar_names
)]

use std::f32::consts::{FRAC_2_PI, FRAC_PI_2, LOG2_E, PI};

// ============================================================================
// Shared minimax / Padé / Cody-Waite constants
// ============================================================================

/// 3-part Cody-Waite split of `pi / 2` for FMA paths (`<= 1 ULP` up to `|x| ~ 1e5` rad).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const PI_2_FMA_HI: f32 = 1.570_796_370_506_286_6;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const PI_2_FMA_MID: f32 = -4.371_138_828_673_793e-8;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const PI_2_FMA_LO: f32 = -1.715_124_5e-15;

/// 4-part Cody-Waite split of `pi / 2` for non-FMA SSE4.1 (`k * c` exact for `|k| < 65536`).
#[cfg(target_arch = "x86_64")]
const PI_2_NOFMA_1: f32 = 1.570_312_5; // 0x3fc9_0000
#[cfg(target_arch = "x86_64")]
const PI_2_NOFMA_2: f32 = 0.000_483_512_88; // 0x39fd_8000
#[cfg(target_arch = "x86_64")]
const PI_2_NOFMA_3: f32 = 3.138_557e-7; // 0x34a8_8000
#[cfg(target_arch = "x86_64")]
const PI_2_NOFMA_4: f32 = 6.077_094_4e-11; // 0x2e85_a308

/// Minimax degree-7 odd polynomial for `sin(r)` on `[-pi/4, pi/4]` (`< 1 ULP`).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const SIN_C1: f32 = -1.666_665_461_1e-1;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const SIN_C2: f32 = 8.332_160_873_6e-3;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const SIN_C3: f32 = -1.951_529_589_1e-4;

/// Minimax degree-8 even polynomial for `cos(r)` on `[-pi/4, pi/4]` (`< 1 ULP`).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const COS_C1: f32 = 4.166_664_568_298_827e-2;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const COS_C2: f32 = -1.388_731_625_493_765e-3;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const COS_C3: f32 = 2.443_315_711_809_948e-5;

/// `exp(x)` range-reduction and degree-7 polynomial constants (`<= 1 ULP`).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const EXP_HI: f32 = 88.722_839;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const EXP_LO: f32 = -103.972_08;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const LN2_FMA_HI: f32 = 0.693_147_182_464_599_6;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const LN2_FMA_LO: f32 = -1.904_654_212_125_933_6e-9;
#[cfg(target_arch = "x86_64")]
const LN2_HI: f32 = 0.693_145_751_953_125; // 0x3f31_7200
#[cfg(target_arch = "x86_64")]
const LN2_LO: f32 = 1.428_606_765_330_187e-6; // 0x35bf_be8e
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const EXP_C2: f32 = 0.5;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const EXP_C3: f32 = 0.166_666_67;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const EXP_C4: f32 = 0.041_666_668;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const EXP_C5: f32 = 0.008_333_334;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const EXP_C6: f32 = 0.001_388_888_9;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const EXP_C7: f32 = 0.000_198_412_7;

/// Hybrid `tanh(x)` constants (`<= 2 ULP` on FMA and non-FMA):
/// - `|x| < 0.5`: degree-13 odd Taylor polynomial (zero cancellation near 0)
/// - `|x| >= 0.5`: `1 - 2 / (exp(2 * |x|) + 1)` using 1-ULP `exp_ps`
/// - `|x| >= 9.02`: exact `copysign(1.0, x)` saturation
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const TANH_SMALL: f32 = 0.5;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const TANH_SAT: f32 = 9.02;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const TANH_C1: f32 = -0.333_333_34;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const TANH_C2: f32 = 0.133_333_34;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const TANH_C3: f32 = -0.053_968_254;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const TANH_C4: f32 = 0.021_869_488;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const TANH_C5: f32 = -0.008_863_236;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const TANH_C6: f32 = 0.003_592_128;

/// Minimax degree-15 odd polynomial for `atan(z)` on `[0, 1]` (`<= 1 ULP`).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const ATAN_C1: f32 = -0.333_331_452_8;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const ATAN_C2: f32 = 0.199_935_508_5;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const ATAN_C3: f32 = -0.142_088_994_4;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const ATAN_C4: f32 = 0.106_562_639_3;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const ATAN_C5: f32 = -0.075_289_640_0;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const ATAN_C6: f32 = 0.042_909_613_8;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const ATAN_C7: f32 = -0.016_165_736_7;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const ATAN_C8: f32 = 0.002_866_225_7;

// ============================================================================
// Scalar fallbacks
// ============================================================================

#[inline]
fn snake1d_row_inplace_scalar(x: &mut [f32], alpha: f32) {
    let inv_a = 1.0 / alpha;
    for v in x.iter_mut() {
        let s = (alpha * *v).sin();
        *v += inv_a * s * s;
    }
}

#[inline]
fn exp_inplace_scalar(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = v.exp();
    }
}

#[inline]
fn sin_inplace_scalar(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = v.sin();
    }
}

#[inline]
fn sin_scale_slice_scalar(src: &[f32], dst: &mut [f32], scale: f32) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = s.sin() * scale;
    }
}

#[inline]
fn tanh_inplace_scalar(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = v.tanh();
    }
}

#[inline]
fn hypot_atan2_slice_scalar(re: &[f32], im: &[f32], mag_out: &mut [f32], phase_out: &mut [f32]) {
    for i in 0..re.len() {
        let r = re[i];
        let m = im[i];
        mag_out[i] = r.hypot(m);
        phase_out[i] = m.atan2(r);
    }
}

#[inline]
fn sincos_slice_scalar(x: &[f32], sin_out: &mut [f32], cos_out: &mut [f32]) {
    for i in 0..x.len() {
        let (s, c) = x[i].sin_cos();
        sin_out[i] = s;
        cos_out[i] = c;
    }
}

// ============================================================================
// x86_64 AVX2 + FMA kernels (8-wide f32)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod avx2 {
    use super::{
        ATAN_C1, ATAN_C2, ATAN_C3, ATAN_C4, ATAN_C5, ATAN_C6, ATAN_C7, ATAN_C8, COS_C1, COS_C2,
        COS_C3, EXP_C2, EXP_C3, EXP_C4, EXP_C5, EXP_C6, EXP_C7, EXP_HI, EXP_LO, FRAC_2_PI,
        FRAC_PI_2, LN2_FMA_HI, LN2_FMA_LO, LOG2_E, PI, PI_2_FMA_HI, PI_2_FMA_LO, PI_2_FMA_MID,
        SIN_C1, SIN_C2, SIN_C3, TANH_C1, TANH_C2, TANH_C3, TANH_C4, TANH_C5, TANH_C6, TANH_SAT,
        TANH_SMALL, exp_inplace_scalar, hypot_atan2_slice_scalar, sin_inplace_scalar,
        sin_scale_slice_scalar, sincos_slice_scalar, snake1d_row_inplace_scalar,
        tanh_inplace_scalar,
    };
    use std::arch::x86_64::{
        __m256, _CMP_EQ_OQ, _CMP_GE_OQ, _CMP_GT_OQ, _CMP_LT_OQ, _MM_FROUND_NO_EXC,
        _MM_FROUND_TO_NEAREST_INT, _mm256_add_epi32, _mm256_add_ps, _mm256_and_ps,
        _mm256_and_si256, _mm256_andnot_ps, _mm256_blendv_ps, _mm256_castsi256_ps, _mm256_cmp_ps,
        _mm256_cvtps_epi32, _mm256_div_ps, _mm256_fmadd_ps, _mm256_fnmadd_ps, _mm256_loadu_ps,
        _mm256_max_ps, _mm256_min_ps, _mm256_mul_ps, _mm256_or_ps, _mm256_round_ps,
        _mm256_set1_epi32, _mm256_set1_ps, _mm256_setzero_ps, _mm256_slli_epi32, _mm256_sqrt_ps,
        _mm256_srai_epi32, _mm256_storeu_ps, _mm256_sub_epi32, _mm256_sub_ps, _mm256_xor_ps,
    };

    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    pub(super) unsafe fn sincos_ps(x: __m256) -> (__m256, __m256) {
        let k = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm256_mul_ps(x, _mm256_set1_ps(FRAC_2_PI)),
        );
        let q = _mm256_cvtps_epi32(k);

        let mut r = _mm256_fnmadd_ps(k, _mm256_set1_ps(PI_2_FMA_HI), x);
        r = _mm256_fnmadd_ps(k, _mm256_set1_ps(PI_2_FMA_MID), r);
        r = _mm256_fnmadd_ps(k, _mm256_set1_ps(PI_2_FMA_LO), r);

        let r2 = _mm256_mul_ps(r, r);
        let r3 = _mm256_mul_ps(r2, r);
        let r4 = _mm256_mul_ps(r2, r2);

        let sp = _mm256_fmadd_ps(
            r3,
            _mm256_fmadd_ps(
                r2,
                _mm256_fmadd_ps(r2, _mm256_set1_ps(SIN_C3), _mm256_set1_ps(SIN_C2)),
                _mm256_set1_ps(SIN_C1),
            ),
            r,
        );
        let cp = _mm256_fmadd_ps(
            r4,
            _mm256_fmadd_ps(
                r2,
                _mm256_fmadd_ps(r2, _mm256_set1_ps(COS_C3), _mm256_set1_ps(COS_C2)),
                _mm256_set1_ps(COS_C1),
            ),
            _mm256_fnmadd_ps(_mm256_set1_ps(0.5), r2, _mm256_set1_ps(1.0)),
        );

        let swap = _mm256_castsi256_ps(_mm256_slli_epi32::<31>(q));
        let two = _mm256_set1_epi32(2);
        let one = _mm256_set1_epi32(1);

        let sin_sign = _mm256_castsi256_ps(_mm256_slli_epi32::<30>(_mm256_and_si256(q, two)));
        let cos_sign = _mm256_castsi256_ps(_mm256_slli_epi32::<30>(_mm256_and_si256(
            _mm256_add_epi32(q, one),
            two,
        )));

        let s = _mm256_xor_ps(_mm256_blendv_ps(sp, cp, swap), sin_sign);
        let c = _mm256_xor_ps(_mm256_blendv_ps(cp, sp, swap), cos_sign);
        (s, c)
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    pub(super) unsafe fn sin_ps(x: __m256) -> __m256 {
        // SAFETY: AVX2+FMA enabled on caller.
        unsafe { sincos_ps(x).0 }
    }

    #[cfg(test)]
    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    pub(super) unsafe fn cos_ps(x: __m256) -> __m256 {
        // SAFETY: AVX2+FMA enabled on caller.
        unsafe { sincos_ps(x).1 }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    pub(super) unsafe fn exp_ps(x: __m256) -> __m256 {
        let hi = _mm256_set1_ps(EXP_HI);
        let lo = _mm256_set1_ps(EXP_LO);
        // Put `x` as second operand so NaN propagates cleanly on x86 min/max.
        let xc = _mm256_min_ps(hi, _mm256_max_ps(lo, x));

        let k = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm256_mul_ps(xc, _mm256_set1_ps(LOG2_E)),
        );
        let r = _mm256_fnmadd_ps(
            k,
            _mm256_set1_ps(LN2_FMA_LO),
            _mm256_fnmadd_ps(k, _mm256_set1_ps(LN2_FMA_HI), xc),
        );

        let mut p = _mm256_fmadd_ps(r, _mm256_set1_ps(EXP_C7), _mm256_set1_ps(EXP_C6));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(EXP_C5));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(EXP_C4));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(EXP_C3));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(EXP_C2));
        p = _mm256_add_ps(
            _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), r),
            _mm256_set1_ps(1.0),
        );

        // Split 2^k = 2^k1 * 2^k2 so k in [-150, 128] never overflows/underflows the exponent field.
        let ki = _mm256_cvtps_epi32(k);
        let k1 = _mm256_srai_epi32::<1>(ki);
        let k2 = _mm256_sub_epi32(ki, k1);
        let bias = _mm256_set1_epi32(127);
        let s1 = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(k1, bias)));
        let s2 = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(k2, bias)));
        let mut res = _mm256_mul_ps(_mm256_mul_ps(p, s1), s2);

        let over = _mm256_cmp_ps::<_CMP_GT_OQ>(x, hi);
        let under = _mm256_cmp_ps::<_CMP_LT_OQ>(x, lo);
        res = _mm256_blendv_ps(res, _mm256_set1_ps(f32::INFINITY), over);
        res = _mm256_blendv_ps(res, _mm256_setzero_ps(), under);
        res
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    pub(super) unsafe fn tanh_ps(x: __m256) -> __m256 {
        let sign_mask = _mm256_set1_ps(-0.0);
        let abs_x = _mm256_andnot_ps(sign_mask, x);
        let one = _mm256_set1_ps(1.0);

        // Small branch (|x| < 0.5): degree-13 odd polynomial (<= 1 ULP).
        let x2 = _mm256_mul_ps(abs_x, abs_x);
        let mut p = _mm256_fmadd_ps(x2, _mm256_set1_ps(TANH_C6), _mm256_set1_ps(TANH_C5));
        p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(TANH_C4));
        p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(TANH_C3));
        p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(TANH_C2));
        p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(TANH_C1));
        let small_res = _mm256_fmadd_ps(_mm256_mul_ps(abs_x, x2), p, abs_x);

        // Large branch (|x| >= 0.5): 1 - 2 / (exp(2 * |x|) + 1) (<= 2 ULP).
        // Put `2 * abs_x` as second operand of min so NaN propagates cleanly.
        let two_ax = _mm256_min_ps(_mm256_set1_ps(20.0), _mm256_add_ps(abs_x, abs_x));
        // SAFETY: AVX2+FMA enabled on caller.
        let e = unsafe { exp_ps(two_ax) };
        let big_res = _mm256_sub_ps(
            one,
            _mm256_div_ps(_mm256_set1_ps(2.0), _mm256_add_ps(e, one)),
        );

        let is_small = _mm256_cmp_ps::<_CMP_LT_OQ>(abs_x, _mm256_set1_ps(TANH_SMALL));
        let mut res = _mm256_blendv_ps(big_res, small_res, is_small);
        let sat = _mm256_cmp_ps::<_CMP_GE_OQ>(abs_x, _mm256_set1_ps(TANH_SAT));
        res = _mm256_blendv_ps(res, one, sat);
        _mm256_or_ps(res, _mm256_and_ps(x, sign_mask))
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    pub(super) unsafe fn hypot_atan2_ps(re: __m256, im: __m256) -> (__m256, __m256) {
        let sign_mask = _mm256_set1_ps(-0.0);
        let ax = _mm256_andnot_ps(sign_mask, re);
        let ay = _mm256_andnot_ps(sign_mask, im);

        let swap = _mm256_cmp_ps::<_CMP_GT_OQ>(ay, ax);
        let num = _mm256_min_ps(ax, ay);
        let den = _mm256_max_ps(ax, ay);

        let zero = _mm256_setzero_ps();
        let den_zero = _mm256_cmp_ps::<_CMP_EQ_OQ>(den, zero);
        let z = _mm256_blendv_ps(_mm256_div_ps(num, den), zero, den_zero);
        let z2 = _mm256_mul_ps(z, z);

        // Overflow-safe hypot: den * sqrt(1 + z^2)
        let mag = _mm256_mul_ps(den, _mm256_sqrt_ps(_mm256_add_ps(_mm256_set1_ps(1.0), z2)));

        let mut p = _mm256_fmadd_ps(z2, _mm256_set1_ps(ATAN_C8), _mm256_set1_ps(ATAN_C7));
        p = _mm256_fmadd_ps(p, z2, _mm256_set1_ps(ATAN_C6));
        p = _mm256_fmadd_ps(p, z2, _mm256_set1_ps(ATAN_C5));
        p = _mm256_fmadd_ps(p, z2, _mm256_set1_ps(ATAN_C4));
        p = _mm256_fmadd_ps(p, z2, _mm256_set1_ps(ATAN_C3));
        p = _mm256_fmadd_ps(p, z2, _mm256_set1_ps(ATAN_C2));
        p = _mm256_fmadd_ps(p, z2, _mm256_set1_ps(ATAN_C1));
        let mut a = _mm256_fmadd_ps(_mm256_mul_ps(z, z2), p, z);

        a = _mm256_blendv_ps(a, _mm256_sub_ps(_mm256_set1_ps(FRAC_PI_2), a), swap);
        // `re` sign bit (bit 31) selects `pi - a`, handling `-0.0` identically to IEEE `atan2`.
        a = _mm256_blendv_ps(a, _mm256_sub_ps(_mm256_set1_ps(PI), a), re);
        let phase = _mm256_or_ps(a, _mm256_and_ps(im, sign_mask));
        (mag, phase)
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn snake1d_row_inplace(x: &mut [f32], alpha: f32) {
        let n = x.len();
        let va = _mm256_set1_ps(alpha);
        let vinv_a = _mm256_set1_ps(1.0 / alpha);
        let ptr = x.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: i + 8 <= n guarantees 8 elements are in bounds.
            unsafe {
                let vx = _mm256_loadu_ps(ptr.add(i));
                let s = sin_ps(_mm256_mul_ps(va, vx));
                let s2 = _mm256_mul_ps(s, s);
                _mm256_storeu_ps(ptr.add(i), _mm256_fmadd_ps(vinv_a, s2, vx));
            }
            i += 8;
        }
        if i < n {
            snake1d_row_inplace_scalar(&mut x[i..], alpha);
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn exp_inplace(x: &mut [f32]) {
        let n = x.len();
        let ptr = x.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: i + 8 <= n.
            unsafe {
                let vx = _mm256_loadu_ps(ptr.add(i));
                _mm256_storeu_ps(ptr.add(i), exp_ps(vx));
            }
            i += 8;
        }
        if i < n {
            exp_inplace_scalar(&mut x[i..]);
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn sin_inplace(x: &mut [f32]) {
        let n = x.len();
        let ptr = x.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: i + 8 <= n.
            unsafe {
                let vx = _mm256_loadu_ps(ptr.add(i));
                _mm256_storeu_ps(ptr.add(i), sin_ps(vx));
            }
            i += 8;
        }
        if i < n {
            sin_inplace_scalar(&mut x[i..]);
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn sin_scale_slice(src: &[f32], dst: &mut [f32], scale: f32) {
        let n = src.len();
        let vscale = _mm256_set1_ps(scale);
        let s_ptr = src.as_ptr();
        let d_ptr = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: i + 8 <= n and dst.len() >= n.
            unsafe {
                let vx = _mm256_loadu_ps(s_ptr.add(i));
                _mm256_storeu_ps(d_ptr.add(i), _mm256_mul_ps(sin_ps(vx), vscale));
            }
            i += 8;
        }
        if i < n {
            sin_scale_slice_scalar(&src[i..], &mut dst[i..], scale);
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn tanh_inplace(x: &mut [f32]) {
        let n = x.len();
        let ptr = x.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: i + 8 <= n.
            unsafe {
                let vx = _mm256_loadu_ps(ptr.add(i));
                _mm256_storeu_ps(ptr.add(i), tanh_ps(vx));
            }
            i += 8;
        }
        if i < n {
            tanh_inplace_scalar(&mut x[i..]);
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn hypot_atan2_slice(
        re: &[f32],
        im: &[f32],
        mag_out: &mut [f32],
        phase_out: &mut [f32],
    ) {
        let n = re.len();
        let re_ptr = re.as_ptr();
        let im_ptr = im.as_ptr();
        let mag_ptr = mag_out.as_mut_ptr();
        let ph_ptr = phase_out.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: i + 8 <= n for all four slices.
            unsafe {
                let vr = _mm256_loadu_ps(re_ptr.add(i));
                let vm = _mm256_loadu_ps(im_ptr.add(i));
                let (mag, ph) = hypot_atan2_ps(vr, vm);
                _mm256_storeu_ps(mag_ptr.add(i), mag);
                _mm256_storeu_ps(ph_ptr.add(i), ph);
            }
            i += 8;
        }
        if i < n {
            hypot_atan2_slice_scalar(&re[i..], &im[i..], &mut mag_out[i..], &mut phase_out[i..]);
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn sincos_slice(x: &[f32], sin_out: &mut [f32], cos_out: &mut [f32]) {
        let n = x.len();
        let x_ptr = x.as_ptr();
        let s_ptr = sin_out.as_mut_ptr();
        let c_ptr = cos_out.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: i + 8 <= n for all three slices.
            unsafe {
                let vx = _mm256_loadu_ps(x_ptr.add(i));
                let (vs, vc) = sincos_ps(vx);
                _mm256_storeu_ps(s_ptr.add(i), vs);
                _mm256_storeu_ps(c_ptr.add(i), vc);
            }
            i += 8;
        }
        if i < n {
            sincos_slice_scalar(&x[i..], &mut sin_out[i..], &mut cos_out[i..]);
        }
    }
}

// ============================================================================
// x86_64 SSE4.1 kernels (4-wide f32, non-AVX CPUs e.g. Celeron J4125)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod sse41 {
    use super::{
        ATAN_C1, ATAN_C2, ATAN_C3, ATAN_C4, ATAN_C5, ATAN_C6, ATAN_C7, ATAN_C8, COS_C1, COS_C2,
        COS_C3, EXP_C2, EXP_C3, EXP_C4, EXP_C5, EXP_C6, EXP_C7, EXP_HI, EXP_LO, FRAC_2_PI,
        FRAC_PI_2, LN2_HI, LN2_LO, LOG2_E, PI, PI_2_NOFMA_1, PI_2_NOFMA_2, PI_2_NOFMA_3,
        PI_2_NOFMA_4, SIN_C1, SIN_C2, SIN_C3, TANH_C1, TANH_C2, TANH_C3, TANH_C4, TANH_C5, TANH_C6,
        TANH_SAT, TANH_SMALL, exp_inplace_scalar, hypot_atan2_slice_scalar, sin_inplace_scalar,
        sin_scale_slice_scalar, sincos_slice_scalar, snake1d_row_inplace_scalar,
        tanh_inplace_scalar,
    };
    use std::arch::x86_64::{
        __m128, _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT, _mm_add_epi32, _mm_add_ps,
        _mm_and_ps, _mm_and_si128, _mm_andnot_ps, _mm_blendv_ps, _mm_castsi128_ps, _mm_cmpeq_ps,
        _mm_cmpge_ps, _mm_cmpgt_ps, _mm_cmplt_ps, _mm_cvtps_epi32, _mm_div_ps, _mm_loadu_ps,
        _mm_max_ps, _mm_min_ps, _mm_mul_ps, _mm_or_ps, _mm_round_ps, _mm_set1_epi32, _mm_set1_ps,
        _mm_setzero_ps, _mm_slli_epi32, _mm_sqrt_ps, _mm_srai_epi32, _mm_storeu_ps, _mm_sub_epi32,
        _mm_sub_ps, _mm_xor_ps,
    };

    #[target_feature(enable = "sse4.1")]
    #[inline]
    pub(super) unsafe fn sincos_ps(x: __m128) -> (__m128, __m128) {
        let k = _mm_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm_mul_ps(
            x,
            _mm_set1_ps(FRAC_2_PI),
        ));
        let q = _mm_cvtps_epi32(k);

        let mut r = _mm_sub_ps(x, _mm_mul_ps(k, _mm_set1_ps(PI_2_NOFMA_1)));
        r = _mm_sub_ps(r, _mm_mul_ps(k, _mm_set1_ps(PI_2_NOFMA_2)));
        r = _mm_sub_ps(r, _mm_mul_ps(k, _mm_set1_ps(PI_2_NOFMA_3)));
        r = _mm_sub_ps(r, _mm_mul_ps(k, _mm_set1_ps(PI_2_NOFMA_4)));

        let r2 = _mm_mul_ps(r, r);
        let r3 = _mm_mul_ps(r2, r);
        let r4 = _mm_mul_ps(r2, r2);

        let sp_poly = _mm_add_ps(
            _mm_set1_ps(SIN_C1),
            _mm_mul_ps(
                r2,
                _mm_add_ps(_mm_set1_ps(SIN_C2), _mm_mul_ps(r2, _mm_set1_ps(SIN_C3))),
            ),
        );
        let sp = _mm_add_ps(r, _mm_mul_ps(r3, sp_poly));

        let cp_poly = _mm_add_ps(
            _mm_set1_ps(COS_C1),
            _mm_mul_ps(
                r2,
                _mm_add_ps(_mm_set1_ps(COS_C2), _mm_mul_ps(r2, _mm_set1_ps(COS_C3))),
            ),
        );
        let cp = _mm_add_ps(
            _mm_sub_ps(_mm_set1_ps(1.0), _mm_mul_ps(_mm_set1_ps(0.5), r2)),
            _mm_mul_ps(r4, cp_poly),
        );

        let swap = _mm_castsi128_ps(_mm_slli_epi32::<31>(q));
        let two = _mm_set1_epi32(2);
        let one = _mm_set1_epi32(1);

        let sin_sign = _mm_castsi128_ps(_mm_slli_epi32::<30>(_mm_and_si128(q, two)));
        let cos_sign = _mm_castsi128_ps(_mm_slli_epi32::<30>(_mm_and_si128(
            _mm_add_epi32(q, one),
            two,
        )));

        let s = _mm_xor_ps(_mm_blendv_ps(sp, cp, swap), sin_sign);
        let c = _mm_xor_ps(_mm_blendv_ps(cp, sp, swap), cos_sign);
        (s, c)
    }

    #[target_feature(enable = "sse4.1")]
    #[inline]
    pub(super) unsafe fn sin_ps(x: __m128) -> __m128 {
        // SAFETY: SSE4.1 enabled on caller.
        unsafe { sincos_ps(x).0 }
    }

    #[cfg(test)]
    #[target_feature(enable = "sse4.1")]
    #[inline]
    pub(super) unsafe fn cos_ps(x: __m128) -> __m128 {
        // SAFETY: SSE4.1 enabled on caller.
        unsafe { sincos_ps(x).1 }
    }

    #[target_feature(enable = "sse4.1")]
    #[inline]
    pub(super) unsafe fn exp_ps(x: __m128) -> __m128 {
        let hi = _mm_set1_ps(EXP_HI);
        let lo = _mm_set1_ps(EXP_LO);
        let xc = _mm_min_ps(hi, _mm_max_ps(lo, x));

        let k = _mm_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm_mul_ps(
            xc,
            _mm_set1_ps(LOG2_E),
        ));
        let r = _mm_sub_ps(
            _mm_sub_ps(xc, _mm_mul_ps(k, _mm_set1_ps(LN2_HI))),
            _mm_mul_ps(k, _mm_set1_ps(LN2_LO)),
        );

        let mut p = _mm_add_ps(_mm_mul_ps(r, _mm_set1_ps(EXP_C7)), _mm_set1_ps(EXP_C6));
        p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(EXP_C5));
        p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(EXP_C4));
        p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(EXP_C3));
        p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(EXP_C2));
        p = _mm_add_ps(
            _mm_add_ps(_mm_mul_ps(p, _mm_mul_ps(r, r)), r),
            _mm_set1_ps(1.0),
        );

        let ki = _mm_cvtps_epi32(k);
        let k1 = _mm_srai_epi32::<1>(ki);
        let k2 = _mm_sub_epi32(ki, k1);
        let bias = _mm_set1_epi32(127);
        let s1 = _mm_castsi128_ps(_mm_slli_epi32::<23>(_mm_add_epi32(k1, bias)));
        let s2 = _mm_castsi128_ps(_mm_slli_epi32::<23>(_mm_add_epi32(k2, bias)));
        let mut res = _mm_mul_ps(_mm_mul_ps(p, s1), s2);

        let over = _mm_cmpgt_ps(x, hi);
        let under = _mm_cmplt_ps(x, lo);
        res = _mm_blendv_ps(res, _mm_set1_ps(f32::INFINITY), over);
        res = _mm_blendv_ps(res, _mm_setzero_ps(), under);
        res
    }

    #[target_feature(enable = "sse4.1")]
    #[inline]
    pub(super) unsafe fn tanh_ps(x: __m128) -> __m128 {
        let sign_mask = _mm_set1_ps(-0.0);
        let abs_x = _mm_andnot_ps(sign_mask, x);
        let one = _mm_set1_ps(1.0);

        let x2 = _mm_mul_ps(abs_x, abs_x);
        let mut p = _mm_add_ps(_mm_mul_ps(x2, _mm_set1_ps(TANH_C6)), _mm_set1_ps(TANH_C5));
        p = _mm_add_ps(_mm_mul_ps(p, x2), _mm_set1_ps(TANH_C4));
        p = _mm_add_ps(_mm_mul_ps(p, x2), _mm_set1_ps(TANH_C3));
        p = _mm_add_ps(_mm_mul_ps(p, x2), _mm_set1_ps(TANH_C2));
        p = _mm_add_ps(_mm_mul_ps(p, x2), _mm_set1_ps(TANH_C1));
        let small_res = _mm_add_ps(abs_x, _mm_mul_ps(_mm_mul_ps(abs_x, x2), p));

        let two_ax = _mm_min_ps(_mm_set1_ps(20.0), _mm_add_ps(abs_x, abs_x));
        // SAFETY: SSE4.1 enabled on caller.
        let e = unsafe { exp_ps(two_ax) };
        let big_res = _mm_sub_ps(one, _mm_div_ps(_mm_set1_ps(2.0), _mm_add_ps(e, one)));

        let is_small = _mm_cmplt_ps(abs_x, _mm_set1_ps(TANH_SMALL));
        let mut res = _mm_blendv_ps(big_res, small_res, is_small);
        let sat = _mm_cmpge_ps(abs_x, _mm_set1_ps(TANH_SAT));
        res = _mm_blendv_ps(res, one, sat);
        _mm_or_ps(res, _mm_and_ps(x, sign_mask))
    }

    #[target_feature(enable = "sse4.1")]
    #[inline]
    pub(super) unsafe fn hypot_atan2_ps(re: __m128, im: __m128) -> (__m128, __m128) {
        let sign_mask = _mm_set1_ps(-0.0);
        let ax = _mm_andnot_ps(sign_mask, re);
        let ay = _mm_andnot_ps(sign_mask, im);

        let swap = _mm_cmpgt_ps(ay, ax);
        let num = _mm_min_ps(ax, ay);
        let den = _mm_max_ps(ax, ay);

        let zero = _mm_setzero_ps();
        let den_zero = _mm_cmpeq_ps(den, zero);
        let z = _mm_blendv_ps(_mm_div_ps(num, den), zero, den_zero);
        let z2 = _mm_mul_ps(z, z);

        let mag = _mm_mul_ps(den, _mm_sqrt_ps(_mm_add_ps(_mm_set1_ps(1.0), z2)));

        let mut p = _mm_add_ps(_mm_mul_ps(z2, _mm_set1_ps(ATAN_C8)), _mm_set1_ps(ATAN_C7));
        p = _mm_add_ps(_mm_mul_ps(p, z2), _mm_set1_ps(ATAN_C6));
        p = _mm_add_ps(_mm_mul_ps(p, z2), _mm_set1_ps(ATAN_C5));
        p = _mm_add_ps(_mm_mul_ps(p, z2), _mm_set1_ps(ATAN_C4));
        p = _mm_add_ps(_mm_mul_ps(p, z2), _mm_set1_ps(ATAN_C3));
        p = _mm_add_ps(_mm_mul_ps(p, z2), _mm_set1_ps(ATAN_C2));
        p = _mm_add_ps(_mm_mul_ps(p, z2), _mm_set1_ps(ATAN_C1));
        let mut a = _mm_add_ps(z, _mm_mul_ps(_mm_mul_ps(z, z2), p));

        a = _mm_blendv_ps(a, _mm_sub_ps(_mm_set1_ps(FRAC_PI_2), a), swap);
        a = _mm_blendv_ps(a, _mm_sub_ps(_mm_set1_ps(PI), a), re);
        let phase = _mm_or_ps(a, _mm_and_ps(im, sign_mask));
        (mag, phase)
    }

    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn snake1d_row_inplace(x: &mut [f32], alpha: f32) {
        let n = x.len();
        let va = _mm_set1_ps(alpha);
        let vinv_a = _mm_set1_ps(1.0 / alpha);
        let ptr = x.as_mut_ptr();
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: i + 4 <= n.
            unsafe {
                let vx = _mm_loadu_ps(ptr.add(i));
                let s = sin_ps(_mm_mul_ps(va, vx));
                let s2 = _mm_mul_ps(s, s);
                _mm_storeu_ps(ptr.add(i), _mm_add_ps(vx, _mm_mul_ps(vinv_a, s2)));
            }
            i += 4;
        }
        if i < n {
            snake1d_row_inplace_scalar(&mut x[i..], alpha);
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn exp_inplace(x: &mut [f32]) {
        let n = x.len();
        let ptr = x.as_mut_ptr();
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: i + 4 <= n.
            unsafe {
                let vx = _mm_loadu_ps(ptr.add(i));
                _mm_storeu_ps(ptr.add(i), exp_ps(vx));
            }
            i += 4;
        }
        if i < n {
            exp_inplace_scalar(&mut x[i..]);
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn sin_inplace(x: &mut [f32]) {
        let n = x.len();
        let ptr = x.as_mut_ptr();
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: i + 4 <= n.
            unsafe {
                let vx = _mm_loadu_ps(ptr.add(i));
                _mm_storeu_ps(ptr.add(i), sin_ps(vx));
            }
            i += 4;
        }
        if i < n {
            sin_inplace_scalar(&mut x[i..]);
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn sin_scale_slice(src: &[f32], dst: &mut [f32], scale: f32) {
        let n = src.len();
        let vscale = _mm_set1_ps(scale);
        let s_ptr = src.as_ptr();
        let d_ptr = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: i + 4 <= n and dst.len() >= n.
            unsafe {
                let vx = _mm_loadu_ps(s_ptr.add(i));
                _mm_storeu_ps(d_ptr.add(i), _mm_mul_ps(sin_ps(vx), vscale));
            }
            i += 4;
        }
        if i < n {
            sin_scale_slice_scalar(&src[i..], &mut dst[i..], scale);
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn tanh_inplace(x: &mut [f32]) {
        let n = x.len();
        let ptr = x.as_mut_ptr();
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: i + 4 <= n.
            unsafe {
                let vx = _mm_loadu_ps(ptr.add(i));
                _mm_storeu_ps(ptr.add(i), tanh_ps(vx));
            }
            i += 4;
        }
        if i < n {
            tanh_inplace_scalar(&mut x[i..]);
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn hypot_atan2_slice(
        re: &[f32],
        im: &[f32],
        mag_out: &mut [f32],
        phase_out: &mut [f32],
    ) {
        let n = re.len();
        let re_ptr = re.as_ptr();
        let im_ptr = im.as_ptr();
        let mag_ptr = mag_out.as_mut_ptr();
        let ph_ptr = phase_out.as_mut_ptr();
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: i + 4 <= n for all four slices.
            unsafe {
                let vr = _mm_loadu_ps(re_ptr.add(i));
                let vm = _mm_loadu_ps(im_ptr.add(i));
                let (mag, ph) = hypot_atan2_ps(vr, vm);
                _mm_storeu_ps(mag_ptr.add(i), mag);
                _mm_storeu_ps(ph_ptr.add(i), ph);
            }
            i += 4;
        }
        if i < n {
            hypot_atan2_slice_scalar(&re[i..], &im[i..], &mut mag_out[i..], &mut phase_out[i..]);
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn sincos_slice(x: &[f32], sin_out: &mut [f32], cos_out: &mut [f32]) {
        let n = x.len();
        let x_ptr = x.as_ptr();
        let s_ptr = sin_out.as_mut_ptr();
        let c_ptr = cos_out.as_mut_ptr();
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: i + 4 <= n for all three slices.
            unsafe {
                let vx = _mm_loadu_ps(x_ptr.add(i));
                let (vs, vc) = sincos_ps(vx);
                _mm_storeu_ps(s_ptr.add(i), vs);
                _mm_storeu_ps(c_ptr.add(i), vc);
            }
            i += 4;
        }
        if i < n {
            sincos_slice_scalar(&x[i..], &mut sin_out[i..], &mut cos_out[i..]);
        }
    }
}

// ============================================================================
// ARM64 NEON kernels (4-wide f32 with FMA)
// ============================================================================

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
mod neon {
    use super::{
        ATAN_C1, ATAN_C2, ATAN_C3, ATAN_C4, ATAN_C5, ATAN_C6, ATAN_C7, ATAN_C8, COS_C1, COS_C2,
        COS_C3, EXP_C2, EXP_C3, EXP_C4, EXP_C5, EXP_C6, EXP_C7, EXP_HI, EXP_LO, FRAC_2_PI,
        FRAC_PI_2, LN2_FMA_HI, LN2_FMA_LO, LOG2_E, PI, PI_2_FMA_HI, PI_2_FMA_LO, PI_2_FMA_MID,
        SIN_C1, SIN_C2, SIN_C3, TANH_C1, TANH_C2, TANH_C3, TANH_C4, TANH_C5, TANH_C6, TANH_SAT,
        TANH_SMALL, exp_inplace_scalar, hypot_atan2_slice_scalar, sin_inplace_scalar,
        sin_scale_slice_scalar, sincos_slice_scalar, snake1d_row_inplace_scalar,
        tanh_inplace_scalar,
    };
    use std::arch::aarch64::{
        float32x4_t, vabsq_f32, vaddq_f32, vaddq_s32, vandq_u32, vbslq_f32, vceqq_f32, vcgeq_f32,
        vcgtq_f32, vcltq_f32, vcvtq_s32_f32, vdivq_f32, vdupq_n_f32, vdupq_n_s32, vdupq_n_u32,
        veorq_u32, vfmaq_f32, vfmsq_f32, vld1q_f32, vmaxq_f32, vminq_f32, vmulq_f32, vorrq_u32,
        vreinterpretq_f32_s32, vreinterpretq_f32_u32, vreinterpretq_u32_f32, vreinterpretq_u32_s32,
        vrndnq_f32, vshlq_n_s32, vshlq_n_u32, vshrq_n_s32, vsqrtq_f32, vst1q_f32, vsubq_f32,
        vsubq_s32, vtstq_s32, vtstq_u32,
    };

    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) unsafe fn sincos_ps(x: float32x4_t) -> (float32x4_t, float32x4_t) {
        let k = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(FRAC_2_PI)));
        let q = vcvtq_s32_f32(k);

        let mut r = vfmsq_f32(x, k, vdupq_n_f32(PI_2_FMA_HI));
        r = vfmsq_f32(r, k, vdupq_n_f32(PI_2_FMA_MID));
        r = vfmsq_f32(r, k, vdupq_n_f32(PI_2_FMA_LO));

        let r2 = vmulq_f32(r, r);
        let r3 = vmulq_f32(r2, r);
        let r4 = vmulq_f32(r2, r2);

        let sp = vfmaq_f32(
            r,
            r3,
            vfmaq_f32(
                vdupq_n_f32(SIN_C1),
                r2,
                vfmaq_f32(vdupq_n_f32(SIN_C2), r2, vdupq_n_f32(SIN_C3)),
            ),
        );
        let cp = vfmaq_f32(
            vfmsq_f32(vdupq_n_f32(1.0), vdupq_n_f32(0.5), r2),
            r4,
            vfmaq_f32(
                vdupq_n_f32(COS_C1),
                r2,
                vfmaq_f32(vdupq_n_f32(COS_C2), r2, vdupq_n_f32(COS_C3)),
            ),
        );

        let swap = vtstq_s32(q, vdupq_n_s32(1));
        let two_u = vdupq_n_u32(2);
        let qu = vreinterpretq_u32_s32(q);
        let q1u = vreinterpretq_u32_s32(vaddq_s32(q, vdupq_n_s32(1)));

        let sin_sign = vshlq_n_u32::<30>(vandq_u32(qu, two_u));
        let cos_sign = vshlq_n_u32::<30>(vandq_u32(q1u, two_u));

        let s = vreinterpretq_f32_u32(veorq_u32(
            vreinterpretq_u32_f32(vbslq_f32(swap, cp, sp)),
            sin_sign,
        ));
        let c = vreinterpretq_f32_u32(veorq_u32(
            vreinterpretq_u32_f32(vbslq_f32(swap, sp, cp)),
            cos_sign,
        ));
        (s, c)
    }

    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) unsafe fn sin_ps(x: float32x4_t) -> float32x4_t {
        // SAFETY: NEON enabled on caller.
        unsafe { sincos_ps(x).0 }
    }

    #[cfg(test)]
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) unsafe fn cos_ps(x: float32x4_t) -> float32x4_t {
        // SAFETY: NEON enabled on caller.
        unsafe { sincos_ps(x).1 }
    }

    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) unsafe fn exp_ps(x: float32x4_t) -> float32x4_t {
        let hi = vdupq_n_f32(EXP_HI);
        let lo = vdupq_n_f32(EXP_LO);
        let xc = vminq_f32(hi, vmaxq_f32(lo, x));

        let k = vrndnq_f32(vmulq_f32(xc, vdupq_n_f32(LOG2_E)));
        let r = vfmsq_f32(
            vfmsq_f32(xc, k, vdupq_n_f32(LN2_FMA_HI)),
            k,
            vdupq_n_f32(LN2_FMA_LO),
        );

        let mut p = vfmaq_f32(vdupq_n_f32(EXP_C6), r, vdupq_n_f32(EXP_C7));
        p = vfmaq_f32(vdupq_n_f32(EXP_C5), p, r);
        p = vfmaq_f32(vdupq_n_f32(EXP_C4), p, r);
        p = vfmaq_f32(vdupq_n_f32(EXP_C3), p, r);
        p = vfmaq_f32(vdupq_n_f32(EXP_C2), p, r);
        p = vaddq_f32(vfmaq_f32(r, p, vmulq_f32(r, r)), vdupq_n_f32(1.0));

        let ki = vcvtq_s32_f32(k);
        let k1 = vshrq_n_s32::<1>(ki);
        let k2 = vsubq_s32(ki, k1);
        let bias = vdupq_n_s32(127);
        let s1 = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(k1, bias)));
        let s2 = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(k2, bias)));
        let mut res = vmulq_f32(vmulq_f32(p, s1), s2);

        let over = vcgtq_f32(x, hi);
        let under = vcltq_f32(x, lo);
        res = vbslq_f32(over, vdupq_n_f32(f32::INFINITY), res);
        res = vbslq_f32(under, vdupq_n_f32(0.0), res);
        res
    }

    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) unsafe fn tanh_ps(x: float32x4_t) -> float32x4_t {
        let sign_mask = vdupq_n_u32(0x8000_0000);
        let abs_x = vabsq_f32(x);
        let one = vdupq_n_f32(1.0);

        let x2 = vmulq_f32(abs_x, abs_x);
        let mut p = vfmaq_f32(vdupq_n_f32(TANH_C5), x2, vdupq_n_f32(TANH_C6));
        p = vfmaq_f32(vdupq_n_f32(TANH_C4), p, x2);
        p = vfmaq_f32(vdupq_n_f32(TANH_C3), p, x2);
        p = vfmaq_f32(vdupq_n_f32(TANH_C2), p, x2);
        p = vfmaq_f32(vdupq_n_f32(TANH_C1), p, x2);
        let small_res = vfmaq_f32(abs_x, vmulq_f32(abs_x, x2), p);

        let two_ax = vminq_f32(vdupq_n_f32(20.0), vaddq_f32(abs_x, abs_x));
        // SAFETY: NEON enabled on caller.
        let e = unsafe { exp_ps(two_ax) };
        let big_res = vsubq_f32(one, vdivq_f32(vdupq_n_f32(2.0), vaddq_f32(e, one)));

        let is_small = vcltq_f32(abs_x, vdupq_n_f32(TANH_SMALL));
        let mut res = vbslq_f32(is_small, small_res, big_res);
        let sat = vcgeq_f32(abs_x, vdupq_n_f32(TANH_SAT));
        res = vbslq_f32(sat, one, res);
        vreinterpretq_f32_u32(vorrq_u32(
            vreinterpretq_u32_f32(res),
            vandq_u32(vreinterpretq_u32_f32(x), sign_mask),
        ))
    }

    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) unsafe fn hypot_atan2_ps(
        re: float32x4_t,
        im: float32x4_t,
    ) -> (float32x4_t, float32x4_t) {
        let sign_mask = vdupq_n_u32(0x8000_0000);
        let ax = vabsq_f32(re);
        let ay = vabsq_f32(im);

        let swap = vcgtq_f32(ay, ax);
        let num = vminq_f32(ax, ay);
        let den = vmaxq_f32(ax, ay);

        let zero = vdupq_n_f32(0.0);
        let den_zero = vceqq_f32(den, zero);
        let z = vbslq_f32(den_zero, zero, vdivq_f32(num, den));
        let z2 = vmulq_f32(z, z);

        let mag = vmulq_f32(den, vsqrtq_f32(vaddq_f32(vdupq_n_f32(1.0), z2)));

        let mut p = vfmaq_f32(vdupq_n_f32(ATAN_C7), z2, vdupq_n_f32(ATAN_C8));
        p = vfmaq_f32(vdupq_n_f32(ATAN_C6), p, z2);
        p = vfmaq_f32(vdupq_n_f32(ATAN_C5), p, z2);
        p = vfmaq_f32(vdupq_n_f32(ATAN_C4), p, z2);
        p = vfmaq_f32(vdupq_n_f32(ATAN_C3), p, z2);
        p = vfmaq_f32(vdupq_n_f32(ATAN_C2), p, z2);
        p = vfmaq_f32(vdupq_n_f32(ATAN_C1), p, z2);
        let mut a = vfmaq_f32(z, vmulq_f32(z, z2), p);

        a = vbslq_f32(swap, vsubq_f32(vdupq_n_f32(FRAC_PI_2), a), a);
        let re_neg = vtstq_u32(vreinterpretq_u32_f32(re), sign_mask);
        a = vbslq_f32(re_neg, vsubq_f32(vdupq_n_f32(PI), a), a);
        let phase = vreinterpretq_f32_u32(vorrq_u32(
            vreinterpretq_u32_f32(a),
            vandq_u32(vreinterpretq_u32_f32(im), sign_mask),
        ));
        (mag, phase)
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn snake1d_row_inplace(x: &mut [f32], alpha: f32) {
        let n = x.len();
        let va = vdupq_n_f32(alpha);
        let vinv_a = vdupq_n_f32(1.0 / alpha);
        let ptr = x.as_mut_ptr();
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: i + 4 <= n.
            unsafe {
                let vx = vld1q_f32(ptr.add(i));
                let s = sin_ps(vmulq_f32(va, vx));
                let s2 = vmulq_f32(s, s);
                vst1q_f32(ptr.add(i), vfmaq_f32(vx, vinv_a, s2));
            }
            i += 4;
        }
        if i < n {
            snake1d_row_inplace_scalar(&mut x[i..], alpha);
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn exp_inplace(x: &mut [f32]) {
        let n = x.len();
        let ptr = x.as_mut_ptr();
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: i + 4 <= n.
            unsafe {
                let vx = vld1q_f32(ptr.add(i));
                vst1q_f32(ptr.add(i), exp_ps(vx));
            }
            i += 4;
        }
        if i < n {
            exp_inplace_scalar(&mut x[i..]);
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn sin_inplace(x: &mut [f32]) {
        let n = x.len();
        let ptr = x.as_mut_ptr();
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: i + 4 <= n.
            unsafe {
                let vx = vld1q_f32(ptr.add(i));
                vst1q_f32(ptr.add(i), sin_ps(vx));
            }
            i += 4;
        }
        if i < n {
            sin_inplace_scalar(&mut x[i..]);
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn sin_scale_slice(src: &[f32], dst: &mut [f32], scale: f32) {
        let n = src.len();
        let vscale = vdupq_n_f32(scale);
        let s_ptr = src.as_ptr();
        let d_ptr = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: i + 4 <= n and dst.len() >= n.
            unsafe {
                let vx = vld1q_f32(s_ptr.add(i));
                vst1q_f32(d_ptr.add(i), vmulq_f32(sin_ps(vx), vscale));
            }
            i += 4;
        }
        if i < n {
            sin_scale_slice_scalar(&src[i..], &mut dst[i..], scale);
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn tanh_inplace(x: &mut [f32]) {
        let n = x.len();
        let ptr = x.as_mut_ptr();
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: i + 4 <= n.
            unsafe {
                let vx = vld1q_f32(ptr.add(i));
                vst1q_f32(ptr.add(i), tanh_ps(vx));
            }
            i += 4;
        }
        if i < n {
            tanh_inplace_scalar(&mut x[i..]);
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn hypot_atan2_slice(
        re: &[f32],
        im: &[f32],
        mag_out: &mut [f32],
        phase_out: &mut [f32],
    ) {
        let n = re.len();
        let re_ptr = re.as_ptr();
        let im_ptr = im.as_ptr();
        let mag_ptr = mag_out.as_mut_ptr();
        let ph_ptr = phase_out.as_mut_ptr();
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: i + 4 <= n for all four slices.
            unsafe {
                let vr = vld1q_f32(re_ptr.add(i));
                let vm = vld1q_f32(im_ptr.add(i));
                let (mag, ph) = hypot_atan2_ps(vr, vm);
                vst1q_f32(mag_ptr.add(i), mag);
                vst1q_f32(ph_ptr.add(i), ph);
            }
            i += 4;
        }
        if i < n {
            hypot_atan2_slice_scalar(&re[i..], &im[i..], &mut mag_out[i..], &mut phase_out[i..]);
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn sincos_slice(x: &[f32], sin_out: &mut [f32], cos_out: &mut [f32]) {
        let n = x.len();
        let x_ptr = x.as_ptr();
        let s_ptr = sin_out.as_mut_ptr();
        let c_ptr = cos_out.as_mut_ptr();
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: i + 4 <= n for all three slices.
            unsafe {
                let vx = vld1q_f32(x_ptr.add(i));
                let (vs, vc) = sincos_ps(vx);
                vst1q_f32(s_ptr.add(i), vs);
                vst1q_f32(c_ptr.add(i), vc);
            }
            i += 4;
        }
        if i < n {
            sincos_slice_scalar(&x[i..], &mut sin_out[i..], &mut cos_out[i..]);
        }
    }
}

// ============================================================================
// Runtime-dispatched public(crate) API
// ============================================================================

/// Fused in-place `Snake1D` over one channel row: `x[i] += (1 / alpha) * sin(alpha * x[i])^2`.
#[inline]
pub(crate) fn snake1d_row_inplace(x: &mut [f32], alpha: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            #[allow(unsafe_code)]
            // SAFETY: AVX2 and FMA feature presence verified at runtime.
            return unsafe { avx2::snake1d_row_inplace(x, alpha) };
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            #[allow(unsafe_code)]
            // SAFETY: SSE4.1 feature presence verified at runtime.
            return unsafe { sse41::snake1d_row_inplace(x, alpha) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            #[allow(unsafe_code)]
            // SAFETY: NEON feature presence verified at runtime.
            return unsafe { neon::snake1d_row_inplace(x, alpha) };
        }
    }
    snake1d_row_inplace_scalar(x, alpha);
}

/// In-place `x[i] = exp(x[i])`.
#[inline]
pub(crate) fn exp_inplace(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            #[allow(unsafe_code)]
            // SAFETY: AVX2 and FMA feature presence verified at runtime.
            return unsafe { avx2::exp_inplace(x) };
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            #[allow(unsafe_code)]
            // SAFETY: SSE4.1 feature presence verified at runtime.
            return unsafe { sse41::exp_inplace(x) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            #[allow(unsafe_code)]
            // SAFETY: NEON feature presence verified at runtime.
            return unsafe { neon::exp_inplace(x) };
        }
    }
    exp_inplace_scalar(x);
}

/// In-place `x[i] = sin(x[i])`.
#[inline]
pub(crate) fn sin_inplace(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            #[allow(unsafe_code)]
            // SAFETY: AVX2 and FMA feature presence verified at runtime.
            return unsafe { avx2::sin_inplace(x) };
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            #[allow(unsafe_code)]
            // SAFETY: SSE4.1 feature presence verified at runtime.
            return unsafe { sse41::sin_inplace(x) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            #[allow(unsafe_code)]
            // SAFETY: NEON feature presence verified at runtime.
            return unsafe { neon::sin_inplace(x) };
        }
    }
    sin_inplace_scalar(x);
}

/// Out-of-place `dst[i] = sin(src[i]) * scale`.
#[inline]
pub(crate) fn sin_scale_slice(src: &[f32], dst: &mut [f32], scale: f32) {
    assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            #[allow(unsafe_code)]
            // SAFETY: AVX2 and FMA feature presence verified at runtime.
            return unsafe { avx2::sin_scale_slice(src, dst, scale) };
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            #[allow(unsafe_code)]
            // SAFETY: SSE4.1 feature presence verified at runtime.
            return unsafe { sse41::sin_scale_slice(src, dst, scale) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            #[allow(unsafe_code)]
            // SAFETY: NEON feature presence verified at runtime.
            return unsafe { neon::sin_scale_slice(src, dst, scale) };
        }
    }
    sin_scale_slice_scalar(src, dst, scale);
}

/// In-place `x[i] = tanh(x[i])`.
#[inline]
pub(crate) fn tanh_inplace(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            #[allow(unsafe_code)]
            // SAFETY: AVX2 and FMA feature presence verified at runtime.
            return unsafe { avx2::tanh_inplace(x) };
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            #[allow(unsafe_code)]
            // SAFETY: SSE4.1 feature presence verified at runtime.
            return unsafe { sse41::tanh_inplace(x) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            #[allow(unsafe_code)]
            // SAFETY: NEON feature presence verified at runtime.
            return unsafe { neon::tanh_inplace(x) };
        }
    }
    tanh_inplace_scalar(x);
}

/// Fused polar conversion: `mag_out[i] = re[i].hypot(im[i])`, `phase_out[i] = im[i].atan2(re[i])`.
#[inline]
pub(crate) fn hypot_atan2_slice(
    re: &[f32],
    im: &[f32],
    mag_out: &mut [f32],
    phase_out: &mut [f32],
) {
    assert_eq!(re.len(), im.len());
    assert_eq!(re.len(), mag_out.len());
    assert_eq!(re.len(), phase_out.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            #[allow(unsafe_code)]
            // SAFETY: AVX2 and FMA feature presence verified at runtime.
            return unsafe { avx2::hypot_atan2_slice(re, im, mag_out, phase_out) };
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            #[allow(unsafe_code)]
            // SAFETY: SSE4.1 feature presence verified at runtime.
            return unsafe { sse41::hypot_atan2_slice(re, im, mag_out, phase_out) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            #[allow(unsafe_code)]
            // SAFETY: NEON feature presence verified at runtime.
            return unsafe { neon::hypot_atan2_slice(re, im, mag_out, phase_out) };
        }
    }
    hypot_atan2_slice_scalar(re, im, mag_out, phase_out);
}

/// Joint `sin_out[i] = sin(x[i])`, `cos_out[i] = cos(x[i])`.
#[inline]
pub(crate) fn sincos_slice(x: &[f32], sin_out: &mut [f32], cos_out: &mut [f32]) {
    assert_eq!(x.len(), sin_out.len());
    assert_eq!(x.len(), cos_out.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            #[allow(unsafe_code)]
            // SAFETY: AVX2 and FMA feature presence verified at runtime.
            return unsafe { avx2::sincos_slice(x, sin_out, cos_out) };
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            #[allow(unsafe_code)]
            // SAFETY: SSE4.1 feature presence verified at runtime.
            return unsafe { sse41::sincos_slice(x, sin_out, cos_out) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            #[allow(unsafe_code)]
            // SAFETY: NEON feature presence verified at runtime.
            return unsafe { neon::sincos_slice(x, sin_out, cos_out) };
        }
    }
    sincos_slice_scalar(x, sin_out, cos_out);
}

// ============================================================================
// Unit tests: ULP accuracy across all available SIMD dispatch paths + scalar
// ============================================================================

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;

    fn ulp_diff(a: f32, b: f32) -> u32 {
        if a.is_nan() && b.is_nan() {
            return 0;
        }
        if a.is_nan() || b.is_nan() {
            return u32::MAX;
        }
        if a == b {
            return 0;
        }
        let ordered = |x: f32| -> i32 {
            let bits = x.to_bits() as i32;
            if bits < 0 { i32::MIN - bits } else { bits }
        };
        ordered(a).abs_diff(ordered(b))
    }

    fn test_trig_backend<F>(name: &str, max_ulp_small: u32, max_abs_large: f32, f: F)
    where
        F: Fn(&[f32], &mut [f32], &mut [f32]),
    {
        // Dense sweep in [-100, 100] + special values
        let mut xs: Vec<f32> = (-20_000..=20_000).map(|i| (i as f32) * 0.005).collect();
        xs.extend_from_slice(&[
            0.0,
            -0.0,
            FRAC_PI_2,
            -FRAC_PI_2,
            PI,
            -PI,
            2.0 * PI,
            -2.0 * PI,
            1e-6,
            -1e-6,
        ]);
        let mut s_out = vec![0.0f32; xs.len()];
        let mut c_out = vec![0.0f32; xs.len()];
        f(&xs, &mut s_out, &mut c_out);

        let mut worst_sin = 0u32;
        let mut worst_cos = 0u32;
        for (i, &x) in xs.iter().enumerate() {
            let (rs, rc) = x.sin_cos();
            let us = ulp_diff(s_out[i], rs);
            let uc = ulp_diff(c_out[i], rc);
            worst_sin = worst_sin.max(us);
            worst_cos = worst_cos.max(uc);
            assert!(
                us <= max_ulp_small || (s_out[i] - rs).abs() <= 1e-6,
                "{name} sin({x}): got {} ref {rs} (ulp={us})",
                s_out[i]
            );
            assert!(
                uc <= max_ulp_small || (c_out[i] - rc).abs() <= 1e-6,
                "{name} cos({x}): got {} ref {rc} (ulp={uc})",
                c_out[i]
            );
        }
        assert!(
            worst_sin <= max_ulp_small,
            "{name} sin worst ULP {worst_sin} > {max_ulp_small}"
        );
        assert!(
            worst_cos <= max_ulp_small,
            "{name} cos worst ULP {worst_cos} > {max_ulp_small}"
        );

        // Large phases (~50k..100k rad, matching SourceModuleHnNsf cumulative phases)
        let large: Vec<f32> = (0..4096)
            .map(|i| {
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                sign * (50_000.0 + (i as f32) * 12.345)
            })
            .collect();
        let mut ls = vec![0.0f32; large.len()];
        let mut lc = vec![0.0f32; large.len()];
        f(&large, &mut ls, &mut lc);
        for (i, &x) in large.iter().enumerate() {
            let (rs, rc) = x.sin_cos();
            assert!(
                (ls[i] - rs).abs() <= max_abs_large,
                "{name} large sin({x}): got {} ref {rs} diff={}",
                ls[i],
                (ls[i] - rs).abs()
            );
            assert!(
                (lc[i] - rc).abs() <= max_abs_large,
                "{name} large cos({x}): got {} ref {rc} diff={}",
                lc[i],
                (lc[i] - rc).abs()
            );
        }

        // NaN / Inf edge cases
        let special = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            1.0,
            -1.0,
            2.0,
            3.0,
        ];
        let mut ss = vec![0.0f32; special.len()];
        let mut sc = vec![0.0f32; special.len()];
        f(&special, &mut ss, &mut sc);
        for idx in 0..3 {
            assert!(
                ss[idx].is_nan(),
                "{name} sin({}) should be NaN",
                special[idx]
            );
            assert!(
                sc[idx].is_nan(),
                "{name} cos({}) should be NaN",
                special[idx]
            );
        }
    }

    fn test_exp_backend<F>(name: &str, f: F)
    where
        F: Fn(&mut [f32]),
    {
        let mut xs: Vec<f32> = (-8700..=8870).map(|i| (i as f32) * 0.01).collect();
        xs.extend_from_slice(&[
            -103.5,
            -100.0,
            -90.0,
            -88.0,
            -87.3365,
            0.0,
            -0.0,
            1e-7,
            -1e-7,
            88.722_83,
            89.0,
            1000.0,
            -105.0,
            -1000.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ]);
        let orig = xs.clone();
        f(&mut xs);
        for (i, (&x, &y)) in orig.iter().zip(xs.iter()).enumerate() {
            let ref_y = x.exp();
            if x.is_nan() {
                assert!(y.is_nan(), "{name} exp(NaN) at {i} got {y}");
            } else if ref_y.is_infinite() {
                assert!(
                    y.is_infinite() && y.is_sign_positive(),
                    "{name} exp({x}) got {y}"
                );
            } else if ref_y == 0.0 {
                assert_eq!(y, 0.0, "{name} exp({x}) expected 0.0 got {y}");
            } else {
                let u = ulp_diff(y, ref_y);
                assert!(u <= 2, "{name} exp({x}): got {y} ref {ref_y} (ulp={u})");
            }
        }
    }

    fn test_tanh_backend<F>(name: &str, f: F)
    where
        F: Fn(&mut [f32]),
    {
        let mut xs: Vec<f32> = (-12_000..=12_000).map(|i| (i as f32) * 0.001).collect();
        xs.extend_from_slice(&[
            0.0,
            -0.0,
            1e-7,
            -1e-7,
            1e-4,
            -1e-4,
            7.9,
            -7.9,
            7.905_311,
            -7.905_311,
            9.0,
            -9.0,
            100.0,
            -100.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ]);
        let orig = xs.clone();
        f(&mut xs);
        for (&x, &y) in orig.iter().zip(xs.iter()) {
            let ref_y = x.tanh();
            if x.is_nan() {
                assert!(y.is_nan(), "{name} tanh(NaN) got {y}");
            } else {
                let u = ulp_diff(y, ref_y);
                assert!(u <= 2, "{name} tanh({x}): got {y} ref {ref_y} (ulp={u})");
            }
        }
    }

    fn test_hypot_atan2_backend<F>(name: &str, f: F)
    where
        F: Fn(&[f32], &[f32], &mut [f32], &mut [f32]),
    {
        let mut re = Vec::new();
        let mut im = Vec::new();
        // Full 360-degree sweep across all 4 quadrants and radii
        for deg in 0..720 {
            let theta = (deg as f32) * (PI / 360.0) - PI;
            for &r in &[1e-5_f32, 0.01, 1.0, 17.5, 1e6, 1e20] {
                re.push(r * theta.cos());
                im.push(r * theta.sin());
            }
        }
        // Axis and signed-zero edge cases
        let edges = [
            (0.0_f32, 0.0_f32),
            (0.0, -0.0),
            (-0.0, 0.0),
            (-0.0, -0.0),
            (1.0, 0.0),
            (1.0, -0.0),
            (-1.0, 0.0),
            (-1.0, -0.0),
            (0.0, 1.0),
            (-0.0, 1.0),
            (0.0, -1.0),
            (-0.0, -1.0),
            (1.0, 1.0),
            (-1.0, 1.0),
            (-1.0, -1.0),
            (1.0, -1.0),
        ];
        for &(r, m) in &edges {
            re.push(r);
            im.push(m);
        }

        let mut mag = vec![0.0f32; re.len()];
        let mut phase = vec![0.0f32; re.len()];
        f(&re, &im, &mut mag, &mut phase);

        for i in 0..re.len() {
            let ref_mag = re[i].hypot(im[i]);
            let ref_ph = im[i].atan2(re[i]);
            let um = ulp_diff(mag[i], ref_mag);
            let up = ulp_diff(phase[i], ref_ph);
            assert!(
                um <= 4,
                "{name} hypot({}, {}): got {} ref {ref_mag} (ulp={um})",
                re[i],
                im[i],
                mag[i]
            );
            assert!(
                up <= 4,
                "{name} atan2({}, {}): got {} ref {ref_ph} (ulp={up})",
                im[i],
                re[i],
                phase[i]
            );
            assert_eq!(
                phase[i].is_sign_negative(),
                ref_ph.is_sign_negative(),
                "{name} atan2({}, {}) sign mismatch: got {} ref {ref_ph}",
                im[i],
                re[i],
                phase[i]
            );
        }
    }

    #[test]
    fn scalar_accuracy() {
        test_trig_backend("scalar", 0, 0.0, sincos_slice_scalar);
        test_exp_backend("scalar", exp_inplace_scalar);
        test_tanh_backend("scalar", tanh_inplace_scalar);
        test_hypot_atan2_backend("scalar", hypot_atan2_slice_scalar);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[allow(unsafe_code)]
    fn avx2_accuracy() {
        if !(std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma"))
        {
            return;
        }
        // SAFETY: AVX2+FMA checked above.
        test_trig_backend("avx2", 2, 2e-7, |x, s, c| unsafe {
            avx2::sincos_slice(x, s, c);
        });
        test_exp_backend("avx2", |x| unsafe {
            avx2::exp_inplace(x);
        });
        test_tanh_backend("avx2", |x| unsafe {
            avx2::tanh_inplace(x);
        });
        test_hypot_atan2_backend("avx2", |r, m, mag, ph| unsafe {
            avx2::hypot_atan2_slice(r, m, mag, ph);
        });
        // Also exercise avx2::cos_ps directly.
        unsafe {
            use std::arch::x86_64::{_mm256_loadu_ps, _mm256_storeu_ps};
            let inp = [-3.0_f32, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0, 50_000.0];
            let mut out = [0.0f32; 8];
            _mm256_storeu_ps(
                out.as_mut_ptr(),
                avx2::cos_ps(_mm256_loadu_ps(inp.as_ptr())),
            );
            for (&x, &y) in inp.iter().zip(out.iter()) {
                assert!(
                    ulp_diff(y, x.cos()) <= 2,
                    "avx2 cos_ps({x}): {y} vs {}",
                    x.cos()
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[allow(unsafe_code)]
    fn sse41_accuracy() {
        if !std::arch::is_x86_feature_detected!("sse4.1") {
            return;
        }
        // SAFETY: SSE4.1 checked above.
        test_trig_backend("sse41", 2, 2e-6, |x, s, c| unsafe {
            sse41::sincos_slice(x, s, c);
        });
        test_exp_backend("sse41", |x| unsafe {
            sse41::exp_inplace(x);
        });
        test_tanh_backend("sse41", |x| unsafe {
            sse41::tanh_inplace(x);
        });
        test_hypot_atan2_backend("sse41", |r, m, mag, ph| unsafe {
            sse41::hypot_atan2_slice(r, m, mag, ph);
        });
        // Also exercise sse41::cos_ps directly.
        unsafe {
            use std::arch::x86_64::{_mm_loadu_ps, _mm_storeu_ps};
            let inp = [-3.0_f32, -0.5, 0.5, 3.0];
            let mut out = [0.0f32; 4];
            _mm_storeu_ps(out.as_mut_ptr(), sse41::cos_ps(_mm_loadu_ps(inp.as_ptr())));
            for (&x, &y) in inp.iter().zip(out.iter()) {
                assert!(
                    ulp_diff(y, x.cos()) <= 2,
                    "sse41 cos_ps({x}): {y} vs {}",
                    x.cos()
                );
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    #[allow(unsafe_code)]
    fn neon_accuracy() {
        if !std::arch::is_aarch64_feature_detected!("neon") {
            return;
        }
        // SAFETY: NEON checked above.
        test_trig_backend("neon", 2, 2e-7, |x, s, c| unsafe {
            neon::sincos_slice(x, s, c);
        });
        test_exp_backend("neon", |x| unsafe {
            neon::exp_inplace(x);
        });
        test_tanh_backend("neon", |x| unsafe {
            neon::tanh_inplace(x);
        });
        test_hypot_atan2_backend("neon", |r, m, mag, ph| unsafe {
            neon::hypot_atan2_slice(r, m, mag, ph);
        });
        unsafe {
            use std::arch::aarch64::{vld1q_f32, vst1q_f32};
            let inp = [-3.0_f32, -0.5, 0.5, 50_000.0];
            let mut out = [0.0f32; 4];
            vst1q_f32(out.as_mut_ptr(), neon::cos_ps(vld1q_f32(inp.as_ptr())));
            for (&x, &y) in inp.iter().zip(out.iter()) {
                assert!(
                    ulp_diff(y, x.cos()) <= 2,
                    "neon cos_ps({x}): {y} vs {}",
                    x.cos()
                );
            }
        }
    }

    #[test]
    fn fused_kernels_match_scalar_with_tails() {
        // Odd lengths (including < 4, 4..8, > 8) exercise both SIMD body and scalar tail.
        for &len in &[0usize, 1, 3, 4, 7, 8, 13, 35, 1027] {
            let input: Vec<f32> = (0..len)
                .map(|i| ((i as f32) - (len as f32) * 0.5) * 0.13)
                .collect();

            // snake1d_row_inplace
            let mut simd_snake = input.clone();
            let mut ref_snake = input.clone();
            snake1d_row_inplace(&mut simd_snake, 1.37);
            snake1d_row_inplace_scalar(&mut ref_snake, 1.37);
            for (i, (&a, &b)) in simd_snake.iter().zip(ref_snake.iter()).enumerate() {
                assert!(
                    ulp_diff(a, b) <= 4 || (a - b).abs() <= 1e-6,
                    "snake1d len={len} idx={i}: {a} vs {b} (ulp={})",
                    ulp_diff(a, b)
                );
            }

            // sin_inplace & sin_scale_slice
            let mut simd_sin = input.clone();
            let mut ref_sin = input.clone();
            sin_inplace(&mut simd_sin);
            sin_inplace_scalar(&mut ref_sin);
            let mut simd_scaled = vec![0.0f32; len];
            let mut ref_scaled = vec![0.0f32; len];
            sin_scale_slice(&input, &mut simd_scaled, 0.1);
            sin_scale_slice_scalar(&input, &mut ref_scaled, 0.1);
            for i in 0..len {
                assert!(ulp_diff(simd_sin[i], ref_sin[i]) <= 2);
                assert!(ulp_diff(simd_scaled[i], ref_scaled[i]) <= 2);
            }

            // exp_inplace & tanh_inplace
            let mut simd_exp = input.clone();
            let mut ref_exp = input.clone();
            exp_inplace(&mut simd_exp);
            exp_inplace_scalar(&mut ref_exp);
            let mut simd_tanh = input.clone();
            let mut ref_tanh = input.clone();
            tanh_inplace(&mut simd_tanh);
            tanh_inplace_scalar(&mut ref_tanh);
            for i in 0..len {
                if ref_exp[i].is_finite() {
                    assert!(ulp_diff(simd_exp[i], ref_exp[i]) <= 4);
                }
                assert!(ulp_diff(simd_tanh[i], ref_tanh[i]) <= 4);
            }
        }
    }
}
