//! Runtime-dispatched SIMD kernels for `conv_transpose1d` and `adain1d`
//! (`AVX2+FMA`, `SSE4.1`, `ARM64 NEON`, scalar fallback).
//!
//! Designed so runtime CPU feature detection is hoisted once per call,
//! `conv_transpose1d` is cache-tiled and parallelized across disjoint output
//! `(channel, time_strip)` regions without write races, and `adain1d` uses
//! shifted single-pass `f64` SIMD mean/variance reduction + fused `f32` affine.

#![allow(
    clippy::cast_possible_wrap,
    clippy::many_single_char_names,
    clippy::similar_names
)]

use rayon::prelude::*;

/// Selected SIMD backend, detected once per kernel invocation.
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

/// Detect the fastest supported SIMD backend at runtime.
#[inline]
#[must_use]
pub(crate) fn detect_backend() -> SimdBackend {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return SimdBackend::Avx2Fma;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            return SimdBackend::Sse41;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return SimdBackend::Neon;
        }
    }
    SimdBackend::Scalar
}

// ============================================================================
// ConvTranspose1d strip kernels
// ============================================================================

/// Accumulate a boundary input timestep `ti` into `strip` (covering `[t_start, t_start + strip.len())`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn accum_boundary_ti(
    strip: &mut [f32],
    t_start: usize,
    ti: usize,
    x: f32,
    w_slice: &[f32],
    stride: usize,
    padding: usize,
) {
    let base = (ti * stride) as isize - padding as isize - t_start as isize;
    let k_len = w_slice.len();
    let strip_len = strip.len() as isize;
    let k_start = if base < 0 { (-base) as usize } else { 0 };
    let k_end = if base + (k_len as isize) > strip_len {
        (strip_len - base).max(0) as usize
    } else {
        k_len
    };
    if k_start < k_end {
        let local_start = (base + k_start as isize) as usize;
        let dst = &mut strip[local_start..local_start + (k_end - k_start)];
        let w = &w_slice[k_start..k_end];
        for (d, &wk) in dst.iter_mut().zip(w.iter()) {
            *d += x * wk;
        }
    }
}

/// Scalar interior 1-channel scatter-AXPY: for each `idx`,
/// `strip[local_b + idx * stride .. +k] += x_in[idx] * w[..k]`.
#[inline]
fn convt_interior_1_scalar(
    strip: &mut [f32],
    local_b0: usize,
    stride: usize,
    x_in: &[f32],
    w: &[f32],
) {
    let k = w.len();
    let mut b = local_b0;
    for &x in x_in {
        let dst = &mut strip[b..b + k];
        for (d, &wk) in dst.iter_mut().zip(w.iter()) {
            *d += x * wk;
        }
        b += stride;
    }
}

/// Scalar interior 4-channel fused scatter-AXPY.
#[inline]
#[allow(clippy::too_many_arguments)]
fn convt_interior_4_scalar(
    strip: &mut [f32],
    local_b0: usize,
    stride: usize,
    x0: &[f32],
    w0: &[f32],
    x1: &[f32],
    w1: &[f32],
    x2: &[f32],
    w2: &[f32],
    x3: &[f32],
    w3: &[f32],
) {
    let k = w0.len();
    let mut b = local_b0;
    for i in 0..x0.len() {
        let v0 = x0[i];
        let v1 = x1[i];
        let v2 = x2[i];
        let v3 = x3[i];
        let dst = &mut strip[b..b + k];
        for j in 0..k {
            dst[j] += v0 * w0[j] + v1 * w1[j] + v2 * w2[j] + v3 * w3[j];
        }
        b += stride;
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod convt_avx2 {
    use std::arch::x86_64::{
        _mm_fmadd_ps, _mm_loadu_ps, _mm_set1_ps, _mm_storeu_ps, _mm256_castps256_ps128,
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_storeu_ps,
    };

    #[target_feature(enable = "avx2", enable = "fma")]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) unsafe fn interior_1(
        strip: &mut [f32],
        local_b0: usize,
        stride: usize,
        x_in: &[f32],
        w: &[f32],
    ) {
        let k = w.len();
        let w_ptr = w.as_ptr();
        let strip_ptr = strip.as_mut_ptr();
        let mut b = local_b0;

        if k == 16 {
            // SAFETY: k == 16 guarantees w[0..16] and strip[b..b+16] are in bounds.
            unsafe {
                let vw0 = _mm256_loadu_ps(w_ptr);
                let vw1 = _mm256_loadu_ps(w_ptr.add(8));
                for &x in x_in {
                    let vx = _mm256_set1_ps(x);
                    let d_ptr = strip_ptr.add(b);
                    let d0 = _mm256_loadu_ps(d_ptr);
                    let d1 = _mm256_loadu_ps(d_ptr.add(8));
                    _mm256_storeu_ps(d_ptr, _mm256_fmadd_ps(vx, vw0, d0));
                    _mm256_storeu_ps(d_ptr.add(8), _mm256_fmadd_ps(vx, vw1, d1));
                    b += stride;
                }
            }
            return;
        }

        if k == 20 {
            // SAFETY: k == 20 guarantees w[0..20] and strip[b..b+20] are in bounds.
            unsafe {
                let vw0 = _mm256_loadu_ps(w_ptr);
                let vw1 = _mm256_loadu_ps(w_ptr.add(8));
                let vw2 = _mm_loadu_ps(w_ptr.add(16));
                for &x in x_in {
                    let vx = _mm256_set1_ps(x);
                    let vx_lo = _mm256_castps256_ps128(vx);
                    let d_ptr = strip_ptr.add(b);
                    _mm256_storeu_ps(d_ptr, _mm256_fmadd_ps(vx, vw0, _mm256_loadu_ps(d_ptr)));
                    _mm256_storeu_ps(
                        d_ptr.add(8),
                        _mm256_fmadd_ps(vx, vw1, _mm256_loadu_ps(d_ptr.add(8))),
                    );
                    _mm_storeu_ps(
                        d_ptr.add(16),
                        _mm_fmadd_ps(vx_lo, vw2, _mm_loadu_ps(d_ptr.add(16))),
                    );
                    b += stride;
                }
            }
            return;
        }

        if k == 12 {
            // SAFETY: k == 12 guarantees w[0..12] and strip[b..b+12] are in bounds.
            unsafe {
                let vw0 = _mm256_loadu_ps(w_ptr);
                let vw1 = _mm_loadu_ps(w_ptr.add(8));
                for &x in x_in {
                    let vx = _mm256_set1_ps(x);
                    let vx_lo = _mm256_castps256_ps128(vx);
                    let d_ptr = strip_ptr.add(b);
                    _mm256_storeu_ps(d_ptr, _mm256_fmadd_ps(vx, vw0, _mm256_loadu_ps(d_ptr)));
                    _mm_storeu_ps(
                        d_ptr.add(8),
                        _mm_fmadd_ps(vx_lo, vw1, _mm_loadu_ps(d_ptr.add(8))),
                    );
                    b += stride;
                }
            }
            return;
        }

        if k == 8 {
            // SAFETY: k == 8 guarantees w[0..8] and strip[b..b+8] are in bounds.
            unsafe {
                let vw0 = _mm256_loadu_ps(w_ptr);
                for &x in x_in {
                    let vx = _mm256_set1_ps(x);
                    let d_ptr = strip_ptr.add(b);
                    _mm256_storeu_ps(d_ptr, _mm256_fmadd_ps(vx, vw0, _mm256_loadu_ps(d_ptr)));
                    b += stride;
                }
            }
            return;
        }

        for &x in x_in {
            let d_ptr = unsafe { strip_ptr.add(b) };
            let mut j = 0usize;
            if k >= 8 {
                let vx = _mm256_set1_ps(x);
                while j + 8 <= k {
                    // SAFETY: j + 8 <= k and b + k <= strip.len().
                    unsafe {
                        let vd = _mm256_loadu_ps(d_ptr.add(j));
                        let vw = _mm256_loadu_ps(w_ptr.add(j));
                        _mm256_storeu_ps(d_ptr.add(j), _mm256_fmadd_ps(vx, vw, vd));
                    }
                    j += 8;
                }
            }
            if j + 4 <= k {
                let vx = _mm_set1_ps(x);
                // SAFETY: j + 4 <= k and b + k <= strip.len().
                unsafe {
                    let vd = _mm_loadu_ps(d_ptr.add(j));
                    let vw = _mm_loadu_ps(w_ptr.add(j));
                    _mm_storeu_ps(d_ptr.add(j), _mm_fmadd_ps(vx, vw, vd));
                }
                j += 4;
            }
            while j < k {
                // SAFETY: j < k and b + k <= strip.len().
                unsafe {
                    *d_ptr.add(j) += x * *w_ptr.add(j);
                }
                j += 1;
            }
            b += stride;
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) unsafe fn interior_4(
        strip: &mut [f32],
        local_b0: usize,
        stride: usize,
        x0: &[f32],
        w0: &[f32],
        x1: &[f32],
        w1: &[f32],
        x2: &[f32],
        w2: &[f32],
        x3: &[f32],
        w3: &[f32],
    ) {
        let k = w0.len();
        let w0_ptr = w0.as_ptr();
        let w1_ptr = w1.as_ptr();
        let w2_ptr = w2.as_ptr();
        let w3_ptr = w3.as_ptr();
        let strip_ptr = strip.as_mut_ptr();
        let mut b = local_b0;

        if k == 16 {
            // SAFETY: k == 16 guarantees all weights[0..16] and strip[b..b+16] are in bounds.
            unsafe {
                let w0a = _mm256_loadu_ps(w0_ptr);
                let w0b = _mm256_loadu_ps(w0_ptr.add(8));
                let w1a = _mm256_loadu_ps(w1_ptr);
                let w1b = _mm256_loadu_ps(w1_ptr.add(8));
                let w2a = _mm256_loadu_ps(w2_ptr);
                let w2b = _mm256_loadu_ps(w2_ptr.add(8));
                let w3a = _mm256_loadu_ps(w3_ptr);
                let w3b = _mm256_loadu_ps(w3_ptr.add(8));
                for i in 0..x0.len() {
                    let vx0 = _mm256_set1_ps(*x0.get_unchecked(i));
                    let vx1 = _mm256_set1_ps(*x1.get_unchecked(i));
                    let vx2 = _mm256_set1_ps(*x2.get_unchecked(i));
                    let vx3 = _mm256_set1_ps(*x3.get_unchecked(i));
                    let d_ptr = strip_ptr.add(b);
                    let mut d0 = _mm256_loadu_ps(d_ptr);
                    let mut d1 = _mm256_loadu_ps(d_ptr.add(8));
                    d0 = _mm256_fmadd_ps(vx0, w0a, d0);
                    d1 = _mm256_fmadd_ps(vx0, w0b, d1);
                    d0 = _mm256_fmadd_ps(vx1, w1a, d0);
                    d1 = _mm256_fmadd_ps(vx1, w1b, d1);
                    d0 = _mm256_fmadd_ps(vx2, w2a, d0);
                    d1 = _mm256_fmadd_ps(vx2, w2b, d1);
                    d0 = _mm256_fmadd_ps(vx3, w3a, d0);
                    d1 = _mm256_fmadd_ps(vx3, w3b, d1);
                    _mm256_storeu_ps(d_ptr, d0);
                    _mm256_storeu_ps(d_ptr.add(8), d1);
                    b += stride;
                }
            }
            return;
        }

        if k == 12 {
            // SAFETY: k == 12 guarantees all weights[0..12] and strip[b..b+12] are in bounds.
            unsafe {
                let w0a = _mm256_loadu_ps(w0_ptr);
                let w0b = _mm_loadu_ps(w0_ptr.add(8));
                let w1a = _mm256_loadu_ps(w1_ptr);
                let w1b = _mm_loadu_ps(w1_ptr.add(8));
                let w2a = _mm256_loadu_ps(w2_ptr);
                let w2b = _mm_loadu_ps(w2_ptr.add(8));
                let w3a = _mm256_loadu_ps(w3_ptr);
                let w3b = _mm_loadu_ps(w3_ptr.add(8));
                for i in 0..x0.len() {
                    let vx0 = _mm256_set1_ps(*x0.get_unchecked(i));
                    let vx1 = _mm256_set1_ps(*x1.get_unchecked(i));
                    let vx2 = _mm256_set1_ps(*x2.get_unchecked(i));
                    let vx3 = _mm256_set1_ps(*x3.get_unchecked(i));
                    let d_ptr = strip_ptr.add(b);
                    let mut d0 = _mm256_loadu_ps(d_ptr);
                    d0 = _mm256_fmadd_ps(vx0, w0a, d0);
                    d0 = _mm256_fmadd_ps(vx1, w1a, d0);
                    d0 = _mm256_fmadd_ps(vx2, w2a, d0);
                    d0 = _mm256_fmadd_ps(vx3, w3a, d0);
                    _mm256_storeu_ps(d_ptr, d0);
                    let mut d1 = _mm_loadu_ps(d_ptr.add(8));
                    d1 = _mm_fmadd_ps(_mm256_castps256_ps128(vx0), w0b, d1);
                    d1 = _mm_fmadd_ps(_mm256_castps256_ps128(vx1), w1b, d1);
                    d1 = _mm_fmadd_ps(_mm256_castps256_ps128(vx2), w2b, d1);
                    d1 = _mm_fmadd_ps(_mm256_castps256_ps128(vx3), w3b, d1);
                    _mm_storeu_ps(d_ptr.add(8), d1);
                    b += stride;
                }
            }
            return;
        }

        if k == 8 {
            // SAFETY: k == 8 guarantees all weights[0..8] and strip[b..b+8] are in bounds.
            unsafe {
                let w0a = _mm256_loadu_ps(w0_ptr);
                let w1a = _mm256_loadu_ps(w1_ptr);
                let w2a = _mm256_loadu_ps(w2_ptr);
                let w3a = _mm256_loadu_ps(w3_ptr);
                for i in 0..x0.len() {
                    let vx0 = _mm256_set1_ps(*x0.get_unchecked(i));
                    let vx1 = _mm256_set1_ps(*x1.get_unchecked(i));
                    let vx2 = _mm256_set1_ps(*x2.get_unchecked(i));
                    let vx3 = _mm256_set1_ps(*x3.get_unchecked(i));
                    let d_ptr = strip_ptr.add(b);
                    let mut d0 = _mm256_loadu_ps(d_ptr);
                    d0 = _mm256_fmadd_ps(vx0, w0a, d0);
                    d0 = _mm256_fmadd_ps(vx1, w1a, d0);
                    d0 = _mm256_fmadd_ps(vx2, w2a, d0);
                    d0 = _mm256_fmadd_ps(vx3, w3a, d0);
                    _mm256_storeu_ps(d_ptr, d0);
                    b += stride;
                }
            }
            return;
        }

        for i in 0..x0.len() {
            // SAFETY: x0..x3 all have identical length and b + k <= strip.len().
            unsafe {
                let s0 = *x0.get_unchecked(i);
                let s1 = *x1.get_unchecked(i);
                let s2 = *x2.get_unchecked(i);
                let s3 = *x3.get_unchecked(i);
                let d_ptr = strip_ptr.add(b);
                let mut j = 0usize;
                if k >= 8 {
                    let vx0 = _mm256_set1_ps(s0);
                    let vx1 = _mm256_set1_ps(s1);
                    let vx2 = _mm256_set1_ps(s2);
                    let vx3 = _mm256_set1_ps(s3);
                    while j + 8 <= k {
                        let mut d = _mm256_loadu_ps(d_ptr.add(j));
                        d = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0_ptr.add(j)), d);
                        d = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1_ptr.add(j)), d);
                        d = _mm256_fmadd_ps(vx2, _mm256_loadu_ps(w2_ptr.add(j)), d);
                        d = _mm256_fmadd_ps(vx3, _mm256_loadu_ps(w3_ptr.add(j)), d);
                        _mm256_storeu_ps(d_ptr.add(j), d);
                        j += 8;
                    }
                }
                if j + 4 <= k {
                    let vx0 = _mm_set1_ps(s0);
                    let vx1 = _mm_set1_ps(s1);
                    let vx2 = _mm_set1_ps(s2);
                    let vx3 = _mm_set1_ps(s3);
                    let mut d = _mm_loadu_ps(d_ptr.add(j));
                    d = _mm_fmadd_ps(vx0, _mm_loadu_ps(w0_ptr.add(j)), d);
                    d = _mm_fmadd_ps(vx1, _mm_loadu_ps(w1_ptr.add(j)), d);
                    d = _mm_fmadd_ps(vx2, _mm_loadu_ps(w2_ptr.add(j)), d);
                    d = _mm_fmadd_ps(vx3, _mm_loadu_ps(w3_ptr.add(j)), d);
                    _mm_storeu_ps(d_ptr.add(j), d);
                    j += 4;
                }
                while j < k {
                    *d_ptr.add(j) += s0 * *w0_ptr.add(j)
                        + s1 * *w1_ptr.add(j)
                        + s2 * *w2_ptr.add(j)
                        + s3 * *w3_ptr.add(j);
                    j += 1;
                }
            }
            b += stride;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod convt_sse41 {
    use std::arch::x86_64::{_mm_add_ps, _mm_loadu_ps, _mm_mul_ps, _mm_set1_ps, _mm_storeu_ps};

    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn interior_1(
        strip: &mut [f32],
        local_b0: usize,
        stride: usize,
        x_in: &[f32],
        w: &[f32],
    ) {
        let k = w.len();
        let w_ptr = w.as_ptr();
        let strip_ptr = strip.as_mut_ptr();
        let mut b = local_b0;
        for &x in x_in {
            // SAFETY: caller guarantees b + k <= strip.len().
            unsafe {
                let d_ptr = strip_ptr.add(b);
                let mut j = 0usize;
                if k >= 4 {
                    let vx = _mm_set1_ps(x);
                    while j + 4 <= k {
                        let vd = _mm_loadu_ps(d_ptr.add(j));
                        let vw = _mm_loadu_ps(w_ptr.add(j));
                        _mm_storeu_ps(d_ptr.add(j), _mm_add_ps(vd, _mm_mul_ps(vx, vw)));
                        j += 4;
                    }
                }
                while j < k {
                    *d_ptr.add(j) += x * *w_ptr.add(j);
                    j += 1;
                }
            }
            b += stride;
        }
    }

    #[target_feature(enable = "sse4.1")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn interior_4(
        strip: &mut [f32],
        local_b0: usize,
        stride: usize,
        x0: &[f32],
        w0: &[f32],
        x1: &[f32],
        w1: &[f32],
        x2: &[f32],
        w2: &[f32],
        x3: &[f32],
        w3: &[f32],
    ) {
        let k = w0.len();
        let w0_ptr = w0.as_ptr();
        let w1_ptr = w1.as_ptr();
        let w2_ptr = w2.as_ptr();
        let w3_ptr = w3.as_ptr();
        let strip_ptr = strip.as_mut_ptr();
        let mut b = local_b0;
        for i in 0..x0.len() {
            // SAFETY: x0..x3 have equal len and caller guarantees b + k <= strip.len().
            unsafe {
                let s0 = *x0.get_unchecked(i);
                let s1 = *x1.get_unchecked(i);
                let s2 = *x2.get_unchecked(i);
                let s3 = *x3.get_unchecked(i);
                let d_ptr = strip_ptr.add(b);
                let mut j = 0usize;
                if k >= 4 {
                    let vx0 = _mm_set1_ps(s0);
                    let vx1 = _mm_set1_ps(s1);
                    let vx2 = _mm_set1_ps(s2);
                    let vx3 = _mm_set1_ps(s3);
                    while j + 4 <= k {
                        let mut d = _mm_loadu_ps(d_ptr.add(j));
                        d = _mm_add_ps(d, _mm_mul_ps(vx0, _mm_loadu_ps(w0_ptr.add(j))));
                        d = _mm_add_ps(d, _mm_mul_ps(vx1, _mm_loadu_ps(w1_ptr.add(j))));
                        d = _mm_add_ps(d, _mm_mul_ps(vx2, _mm_loadu_ps(w2_ptr.add(j))));
                        d = _mm_add_ps(d, _mm_mul_ps(vx3, _mm_loadu_ps(w3_ptr.add(j))));
                        _mm_storeu_ps(d_ptr.add(j), d);
                        j += 4;
                    }
                }
                while j < k {
                    *d_ptr.add(j) += s0 * *w0_ptr.add(j)
                        + s1 * *w1_ptr.add(j)
                        + s2 * *w2_ptr.add(j)
                        + s3 * *w3_ptr.add(j);
                    j += 1;
                }
            }
            b += stride;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
mod convt_neon {
    use std::arch::aarch64::{vdupq_n_f32, vfmaq_f32, vld1q_f32, vst1q_f32};

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn interior_1(
        strip: &mut [f32],
        local_b0: usize,
        stride: usize,
        x_in: &[f32],
        w: &[f32],
    ) {
        let k = w.len();
        let w_ptr = w.as_ptr();
        let strip_ptr = strip.as_mut_ptr();
        let mut b = local_b0;
        for &x in x_in {
            // SAFETY: caller guarantees b + k <= strip.len().
            unsafe {
                let d_ptr = strip_ptr.add(b);
                let mut j = 0usize;
                if k >= 4 {
                    let vx = vdupq_n_f32(x);
                    while j + 4 <= k {
                        let vd = vld1q_f32(d_ptr.add(j));
                        let vw = vld1q_f32(w_ptr.add(j));
                        vst1q_f32(d_ptr.add(j), vfmaq_f32(vd, vx, vw));
                        j += 4;
                    }
                }
                while j < k {
                    *d_ptr.add(j) += x * *w_ptr.add(j);
                    j += 1;
                }
            }
            b += stride;
        }
    }

    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn interior_4(
        strip: &mut [f32],
        local_b0: usize,
        stride: usize,
        x0: &[f32],
        w0: &[f32],
        x1: &[f32],
        w1: &[f32],
        x2: &[f32],
        w2: &[f32],
        x3: &[f32],
        w3: &[f32],
    ) {
        let k = w0.len();
        let w0_ptr = w0.as_ptr();
        let w1_ptr = w1.as_ptr();
        let w2_ptr = w2.as_ptr();
        let w3_ptr = w3.as_ptr();
        let strip_ptr = strip.as_mut_ptr();
        let mut b = local_b0;
        for i in 0..x0.len() {
            // SAFETY: x0..x3 have equal len and caller guarantees b + k <= strip.len().
            unsafe {
                let s0 = *x0.get_unchecked(i);
                let s1 = *x1.get_unchecked(i);
                let s2 = *x2.get_unchecked(i);
                let s3 = *x3.get_unchecked(i);
                let d_ptr = strip_ptr.add(b);
                let mut j = 0usize;
                if k >= 4 {
                    let vx0 = vdupq_n_f32(s0);
                    let vx1 = vdupq_n_f32(s1);
                    let vx2 = vdupq_n_f32(s2);
                    let vx3 = vdupq_n_f32(s3);
                    while j + 4 <= k {
                        let mut d = vld1q_f32(d_ptr.add(j));
                        d = vfmaq_f32(d, vx0, vld1q_f32(w0_ptr.add(j)));
                        d = vfmaq_f32(d, vx1, vld1q_f32(w1_ptr.add(j)));
                        d = vfmaq_f32(d, vx2, vld1q_f32(w2_ptr.add(j)));
                        d = vfmaq_f32(d, vx3, vld1q_f32(w3_ptr.add(j)));
                        vst1q_f32(d_ptr.add(j), d);
                        j += 4;
                    }
                }
                while j < k {
                    *d_ptr.add(j) += s0 * *w0_ptr.add(j)
                        + s1 * *w1_ptr.add(j)
                        + s2 * *w2_ptr.add(j)
                        + s3 * *w3_ptr.add(j);
                    j += 1;
                }
            }
            b += stride;
        }
    }
}

/// Compute one disjoint output time strip `strip` covering `[t_start, t_start + strip.len())`
/// for output channel `(ci_start..ci_start + c_in_per_group, co_in_g)` using a pre-dispatched `backend`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn conv_transpose1d_strip(
    backend: SimdBackend,
    input: &[f32],
    t_in: usize,
    weight: &[f32],
    c_out_per_group: usize,
    ci_start: usize,
    c_in_per_group: usize,
    co_in_g: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    t_start: usize,
    bias_val: f32,
    strip: &mut [f32],
) {
    strip.fill(bias_val);
    if t_in == 0 || c_in_per_group == 0 || kernel_size == 0 || strip.is_empty() {
        return;
    }

    let t_end = t_start + strip.len();
    let ti_min = (t_start + padding)
        .saturating_sub(kernel_size - 1)
        .div_ceil(stride)
        .min(t_in);
    let ti_max = (t_end + padding).div_ceil(stride).min(t_in);
    if ti_min >= ti_max {
        return;
    }

    let ti_inner_start = (t_start + padding).div_ceil(stride).clamp(ti_min, ti_max);
    let ti_inner_end = if t_end + padding >= kernel_size {
        ((t_end + padding - kernel_size) / stride + 1).clamp(ti_inner_start, ti_max)
    } else {
        ti_inner_start
    };
    let has_interior = ti_inner_start < ti_inner_end;
    let local_b0 = if has_interior {
        ti_inner_start * stride - padding - t_start
    } else {
        0
    };

    let ci_end = ci_start + c_in_per_group;
    let mut ci = ci_start;
    while ci + 4 <= ci_end {
        let in0 = &input[ci * t_in..(ci + 1) * t_in];
        let in1 = &input[(ci + 1) * t_in..(ci + 2) * t_in];
        let in2 = &input[(ci + 2) * t_in..(ci + 3) * t_in];
        let in3 = &input[(ci + 3) * t_in..(ci + 4) * t_in];

        let wb0 = (ci * c_out_per_group + co_in_g) * kernel_size;
        let wb1 = ((ci + 1) * c_out_per_group + co_in_g) * kernel_size;
        let wb2 = ((ci + 2) * c_out_per_group + co_in_g) * kernel_size;
        let wb3 = ((ci + 3) * c_out_per_group + co_in_g) * kernel_size;
        let w0 = &weight[wb0..wb0 + kernel_size];
        let w1 = &weight[wb1..wb1 + kernel_size];
        let w2 = &weight[wb2..wb2 + kernel_size];
        let w3 = &weight[wb3..wb3 + kernel_size];

        for ti in ti_min..ti_inner_start {
            accum_boundary_ti(strip, t_start, ti, in0[ti], w0, stride, padding);
            accum_boundary_ti(strip, t_start, ti, in1[ti], w1, stride, padding);
            accum_boundary_ti(strip, t_start, ti, in2[ti], w2, stride, padding);
            accum_boundary_ti(strip, t_start, ti, in3[ti], w3, stride, padding);
        }

        if has_interior {
            let s0 = &in0[ti_inner_start..ti_inner_end];
            let s1 = &in1[ti_inner_start..ti_inner_end];
            let s2 = &in2[ti_inner_start..ti_inner_end];
            let s3 = &in3[ti_inner_start..ti_inner_end];
            match backend {
                #[cfg(target_arch = "x86_64")]
                SimdBackend::Avx2Fma => {
                    #[allow(unsafe_code)]
                    // SAFETY: backend was verified to support AVX2+FMA.
                    unsafe {
                        convt_avx2::interior_4(
                            strip, local_b0, stride, s0, w0, s1, w1, s2, w2, s3, w3,
                        );
                    }
                }
                #[cfg(target_arch = "x86_64")]
                SimdBackend::Sse41 => {
                    #[allow(unsafe_code)]
                    // SAFETY: backend was verified to support SSE4.1.
                    unsafe {
                        convt_sse41::interior_4(
                            strip, local_b0, stride, s0, w0, s1, w1, s2, w2, s3, w3,
                        );
                    }
                }
                #[cfg(target_arch = "aarch64")]
                SimdBackend::Neon => {
                    #[allow(unsafe_code)]
                    // SAFETY: backend was verified to support NEON.
                    unsafe {
                        convt_neon::interior_4(
                            strip, local_b0, stride, s0, w0, s1, w1, s2, w2, s3, w3,
                        );
                    }
                }
                SimdBackend::Scalar => {
                    convt_interior_4_scalar(
                        strip, local_b0, stride, s0, w0, s1, w1, s2, w2, s3, w3,
                    );
                }
            }
        }

        for ti in ti_inner_end..ti_max {
            accum_boundary_ti(strip, t_start, ti, in0[ti], w0, stride, padding);
            accum_boundary_ti(strip, t_start, ti, in1[ti], w1, stride, padding);
            accum_boundary_ti(strip, t_start, ti, in2[ti], w2, stride, padding);
            accum_boundary_ti(strip, t_start, ti, in3[ti], w3, stride, padding);
        }

        ci += 4;
    }

    while ci < ci_end {
        let in_ch = &input[ci * t_in..(ci + 1) * t_in];
        let w_base = (ci * c_out_per_group + co_in_g) * kernel_size;
        let w_slice = &weight[w_base..w_base + kernel_size];

        for (offset, &x) in in_ch[ti_min..ti_inner_start].iter().enumerate() {
            accum_boundary_ti(strip, t_start, ti_min + offset, x, w_slice, stride, padding);
        }

        if has_interior {
            let s = &in_ch[ti_inner_start..ti_inner_end];
            match backend {
                #[cfg(target_arch = "x86_64")]
                SimdBackend::Avx2Fma => {
                    #[allow(unsafe_code)]
                    // SAFETY: backend was verified to support AVX2+FMA.
                    unsafe {
                        convt_avx2::interior_1(strip, local_b0, stride, s, w_slice);
                    }
                }
                #[cfg(target_arch = "x86_64")]
                SimdBackend::Sse41 => {
                    #[allow(unsafe_code)]
                    // SAFETY: backend was verified to support SSE4.1.
                    unsafe {
                        convt_sse41::interior_1(strip, local_b0, stride, s, w_slice);
                    }
                }
                #[cfg(target_arch = "aarch64")]
                SimdBackend::Neon => {
                    #[allow(unsafe_code)]
                    // SAFETY: backend was verified to support NEON.
                    unsafe {
                        convt_neon::interior_1(strip, local_b0, stride, s, w_slice);
                    }
                }
                SimdBackend::Scalar => {
                    convt_interior_1_scalar(strip, local_b0, stride, s, w_slice);
                }
            }
        }

        for (offset, &x) in in_ch[ti_inner_end..ti_max].iter().enumerate() {
            accum_boundary_ti(
                strip,
                t_start,
                ti_inner_end + offset,
                x,
                w_slice,
                stride,
                padding,
            );
        }

        ci += 1;
    }
}

/// Execute `conv_transpose1d_into` with a specific `SimdBackend` (hoisted once per call).
///
/// Supports `groups == 1`, depthwise (`groups == c_in && c_in == c_out`), and general
/// grouped transposed convolutions (`c_in % groups == 0 && c_out % groups == 0`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv_transpose1d_with_backend(
    backend: SimdBackend,
    input: &[f32],
    c_in: usize,
    t_in: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    groups: usize,
    t_out: usize,
    output: &mut [f32],
) {
    if c_out == 0 || t_out == 0 {
        return;
    }
    debug_assert!(groups >= 1 && c_in % groups == 0 && c_out % groups == 0);
    let output = &mut output[..c_out * t_out];
    let c_in_per_group = c_in / groups;
    let c_out_per_group = c_out / groups;

    // L1-resident output time strip size (smaller when c_out is small to expose parallelism).
    let strip_len = if c_out < 8 { 512 } else { 2048 };
    let work = c_out * c_in_per_group * kernel_size * t_in;
    let use_par = work >= 32_768 && (c_out >= 4 || t_out > strip_len);
    let par_strips = use_par && t_out > strip_len;

    let compute_channel = |co: usize, out_ch: &mut [f32]| {
        let g = co / c_out_per_group;
        let co_in_g = co % c_out_per_group;
        let ci_start = g * c_in_per_group;
        let bias_val = bias.map_or(0.0, |b| b[co]);

        if par_strips {
            out_ch
                .par_chunks_mut(strip_len)
                .enumerate()
                .for_each(|(s_idx, strip)| {
                    conv_transpose1d_strip(
                        backend,
                        input,
                        t_in,
                        weight,
                        c_out_per_group,
                        ci_start,
                        c_in_per_group,
                        co_in_g,
                        kernel_size,
                        stride,
                        padding,
                        s_idx * strip_len,
                        bias_val,
                        strip,
                    );
                });
        } else {
            for (s_idx, strip) in out_ch.chunks_mut(strip_len).enumerate() {
                conv_transpose1d_strip(
                    backend,
                    input,
                    t_in,
                    weight,
                    c_out_per_group,
                    ci_start,
                    c_in_per_group,
                    co_in_g,
                    kernel_size,
                    stride,
                    padding,
                    s_idx * strip_len,
                    bias_val,
                    strip,
                );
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
}

// ============================================================================
// AdaIN1d row kernels (f64 shifted single-pass stats + fused f32 affine)
// ============================================================================

/// Scalar shifted single-pass `f64` mean and variance.
#[inline]
fn mean_var_scalar(src: &[f32]) -> (f64, f64) {
    let t = src.len();
    let x0 = f64::from(src[0]);
    let mut sum_d = 0.0f64;
    let mut sum_d2 = 0.0f64;
    for &v in src {
        let d = f64::from(v) - x0;
        sum_d += d;
        sum_d2 += d * d;
    }
    let inv_t = 1.0 / (t as f64);
    let mean_d = sum_d * inv_t;
    let mean = x0 + mean_d;
    let var = (sum_d2 * inv_t - mean_d * mean_d).max(0.0);
    (mean, var)
}

#[inline]
fn affine_inplace_scalar(row: &mut [f32], mean: f32, scale: f32, shift: f32) {
    for v in row.iter_mut() {
        *v = (*v - mean) * scale + shift;
    }
}

#[inline]
fn affine_into_scalar(src: &[f32], dst: &mut [f32], mean: f32, scale: f32, shift: f32) {
    for (d, &v) in dst.iter_mut().zip(src.iter()) {
        *d = (v - mean) * scale + shift;
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod adain_avx2 {
    use std::arch::x86_64::{
        __m256d, _mm_add_sd, _mm_cvtsd_f64, _mm_loadu_ps, _mm_unpackhi_pd, _mm256_add_pd,
        _mm256_castpd256_pd128, _mm256_cvtps_pd, _mm256_extractf128_pd, _mm256_fmadd_pd,
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_pd, _mm256_set1_ps, _mm256_setzero_pd,
        _mm256_storeu_ps, _mm256_sub_pd, _mm256_sub_ps,
    };

    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    unsafe fn hsum_pd(v: __m256d) -> f64 {
        let lo = _mm256_castpd256_pd128(v);
        let hi = _mm256_extractf128_pd::<1>(v);
        let sum2 = std::arch::x86_64::_mm_add_pd(lo, hi);
        let hi1 = _mm_unpackhi_pd(sum2, sum2);
        _mm_cvtsd_f64(_mm_add_sd(sum2, hi1))
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn mean_var(src: &[f32]) -> (f64, f64) {
        let t = src.len();
        let x0 = f64::from(src[0]);
        let vx0 = _mm256_set1_pd(x0);
        let mut sd0 = _mm256_setzero_pd();
        let mut sd1 = _mm256_setzero_pd();
        let mut s2_0 = _mm256_setzero_pd();
        let mut s2_1 = _mm256_setzero_pd();

        let ptr = src.as_ptr();
        let mut i = 0usize;
        while i + 8 <= t {
            // SAFETY: i + 8 <= t guarantees 8 f32 elements are readable.
            unsafe {
                let d0 = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(ptr.add(i))), vx0);
                let d1 = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(ptr.add(i + 4))), vx0);
                sd0 = _mm256_add_pd(sd0, d0);
                s2_0 = _mm256_fmadd_pd(d0, d0, s2_0);
                sd1 = _mm256_add_pd(sd1, d1);
                s2_1 = _mm256_fmadd_pd(d1, d1, s2_1);
            }
            i += 8;
        }
        if i + 4 <= t {
            // SAFETY: i + 4 <= t.
            unsafe {
                let d0 = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(ptr.add(i))), vx0);
                sd0 = _mm256_add_pd(sd0, d0);
                s2_0 = _mm256_fmadd_pd(d0, d0, s2_0);
            }
            i += 4;
        }

        // SAFETY: AVX2+FMA enabled by target_feature.
        let mut sum_d = unsafe { hsum_pd(_mm256_add_pd(sd0, sd1)) };
        let mut sum_d2 = unsafe { hsum_pd(_mm256_add_pd(s2_0, s2_1)) };
        while i < t {
            let d = f64::from(src[i]) - x0;
            sum_d += d;
            sum_d2 += d * d;
            i += 1;
        }

        let inv_t = 1.0 / (t as f64);
        let mean_d = sum_d * inv_t;
        let mean = x0 + mean_d;
        let var = (sum_d2 * inv_t - mean_d * mean_d).max(0.0);
        (mean, var)
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn affine_inplace(row: &mut [f32], mean: f32, scale: f32, shift: f32) {
        let t = row.len();
        let ptr = row.as_mut_ptr();
        let vmean = _mm256_set1_ps(mean);
        let vscale = _mm256_set1_ps(scale);
        let vshift = _mm256_set1_ps(shift);
        let mut i = 0usize;
        while i + 16 <= t {
            // SAFETY: i + 16 <= t.
            unsafe {
                let v0 = _mm256_sub_ps(_mm256_loadu_ps(ptr.add(i)), vmean);
                let v1 = _mm256_sub_ps(_mm256_loadu_ps(ptr.add(i + 8)), vmean);
                _mm256_storeu_ps(ptr.add(i), _mm256_fmadd_ps(v0, vscale, vshift));
                _mm256_storeu_ps(ptr.add(i + 8), _mm256_fmadd_ps(v1, vscale, vshift));
            }
            i += 16;
        }
        while i + 8 <= t {
            // SAFETY: i + 8 <= t.
            unsafe {
                let v0 = _mm256_sub_ps(_mm256_loadu_ps(ptr.add(i)), vmean);
                _mm256_storeu_ps(ptr.add(i), _mm256_fmadd_ps(v0, vscale, vshift));
            }
            i += 8;
        }
        while i < t {
            row[i] = (row[i] - mean) * scale + shift;
            i += 1;
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn affine_into(
        src: &[f32],
        dst: &mut [f32],
        mean: f32,
        scale: f32,
        shift: f32,
    ) {
        let t = src.len();
        let s_ptr = src.as_ptr();
        let d_ptr = dst.as_mut_ptr();
        let vmean = _mm256_set1_ps(mean);
        let vscale = _mm256_set1_ps(scale);
        let vshift = _mm256_set1_ps(shift);
        let mut i = 0usize;
        while i + 16 <= t {
            // SAFETY: i + 16 <= t.
            unsafe {
                let v0 = _mm256_sub_ps(_mm256_loadu_ps(s_ptr.add(i)), vmean);
                let v1 = _mm256_sub_ps(_mm256_loadu_ps(s_ptr.add(i + 8)), vmean);
                _mm256_storeu_ps(d_ptr.add(i), _mm256_fmadd_ps(v0, vscale, vshift));
                _mm256_storeu_ps(d_ptr.add(i + 8), _mm256_fmadd_ps(v1, vscale, vshift));
            }
            i += 16;
        }
        while i + 8 <= t {
            // SAFETY: i + 8 <= t.
            unsafe {
                let v0 = _mm256_sub_ps(_mm256_loadu_ps(s_ptr.add(i)), vmean);
                _mm256_storeu_ps(d_ptr.add(i), _mm256_fmadd_ps(v0, vscale, vshift));
            }
            i += 8;
        }
        while i < t {
            dst[i] = (src[i] - mean) * scale + shift;
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod adain_sse41 {
    use std::arch::x86_64::{
        __m128d, _mm_add_pd, _mm_add_ps, _mm_add_sd, _mm_cvtps_pd, _mm_cvtsd_f64, _mm_loadu_ps,
        _mm_movehl_ps, _mm_mul_pd, _mm_mul_ps, _mm_set1_pd, _mm_set1_ps, _mm_setzero_pd,
        _mm_storeu_ps, _mm_sub_pd, _mm_sub_ps, _mm_unpackhi_pd,
    };

    #[target_feature(enable = "sse4.1")]
    #[inline]
    unsafe fn hsum_pd(v: __m128d) -> f64 {
        let hi = _mm_unpackhi_pd(v, v);
        _mm_cvtsd_f64(_mm_add_sd(v, hi))
    }

    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn mean_var(src: &[f32]) -> (f64, f64) {
        let t = src.len();
        let x0 = f64::from(src[0]);
        let vx0 = _mm_set1_pd(x0);
        let mut sd0 = _mm_setzero_pd();
        let mut sd1 = _mm_setzero_pd();
        let mut s2_0 = _mm_setzero_pd();
        let mut s2_1 = _mm_setzero_pd();

        let ptr = src.as_ptr();
        let mut i = 0usize;
        while i + 4 <= t {
            // SAFETY: i + 4 <= t.
            unsafe {
                let v = _mm_loadu_ps(ptr.add(i));
                let lo = _mm_sub_pd(_mm_cvtps_pd(v), vx0);
                let hi = _mm_sub_pd(_mm_cvtps_pd(_mm_movehl_ps(v, v)), vx0);
                sd0 = _mm_add_pd(sd0, lo);
                s2_0 = _mm_add_pd(s2_0, _mm_mul_pd(lo, lo));
                sd1 = _mm_add_pd(sd1, hi);
                s2_1 = _mm_add_pd(s2_1, _mm_mul_pd(hi, hi));
            }
            i += 4;
        }

        // SAFETY: SSE4.1 enabled by target_feature.
        let mut sum_d = unsafe { hsum_pd(_mm_add_pd(sd0, sd1)) };
        let mut sum_d2 = unsafe { hsum_pd(_mm_add_pd(s2_0, s2_1)) };
        while i < t {
            let d = f64::from(src[i]) - x0;
            sum_d += d;
            sum_d2 += d * d;
            i += 1;
        }

        let inv_t = 1.0 / (t as f64);
        let mean_d = sum_d * inv_t;
        let mean = x0 + mean_d;
        let var = (sum_d2 * inv_t - mean_d * mean_d).max(0.0);
        (mean, var)
    }

    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn affine_inplace(row: &mut [f32], mean: f32, scale: f32, shift: f32) {
        let t = row.len();
        let ptr = row.as_mut_ptr();
        let vmean = _mm_set1_ps(mean);
        let vscale = _mm_set1_ps(scale);
        let vshift = _mm_set1_ps(shift);
        let mut i = 0usize;
        while i + 8 <= t {
            // SAFETY: i + 8 <= t.
            unsafe {
                let v0 = _mm_sub_ps(_mm_loadu_ps(ptr.add(i)), vmean);
                let v1 = _mm_sub_ps(_mm_loadu_ps(ptr.add(i + 4)), vmean);
                _mm_storeu_ps(ptr.add(i), _mm_add_ps(_mm_mul_ps(v0, vscale), vshift));
                _mm_storeu_ps(ptr.add(i + 4), _mm_add_ps(_mm_mul_ps(v1, vscale), vshift));
            }
            i += 8;
        }
        while i + 4 <= t {
            // SAFETY: i + 4 <= t.
            unsafe {
                let v0 = _mm_sub_ps(_mm_loadu_ps(ptr.add(i)), vmean);
                _mm_storeu_ps(ptr.add(i), _mm_add_ps(_mm_mul_ps(v0, vscale), vshift));
            }
            i += 4;
        }
        while i < t {
            row[i] = (row[i] - mean) * scale + shift;
            i += 1;
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn affine_into(
        src: &[f32],
        dst: &mut [f32],
        mean: f32,
        scale: f32,
        shift: f32,
    ) {
        let t = src.len();
        let s_ptr = src.as_ptr();
        let d_ptr = dst.as_mut_ptr();
        let vmean = _mm_set1_ps(mean);
        let vscale = _mm_set1_ps(scale);
        let vshift = _mm_set1_ps(shift);
        let mut i = 0usize;
        while i + 8 <= t {
            // SAFETY: i + 8 <= t.
            unsafe {
                let v0 = _mm_sub_ps(_mm_loadu_ps(s_ptr.add(i)), vmean);
                let v1 = _mm_sub_ps(_mm_loadu_ps(s_ptr.add(i + 4)), vmean);
                _mm_storeu_ps(d_ptr.add(i), _mm_add_ps(_mm_mul_ps(v0, vscale), vshift));
                _mm_storeu_ps(d_ptr.add(i + 4), _mm_add_ps(_mm_mul_ps(v1, vscale), vshift));
            }
            i += 8;
        }
        while i + 4 <= t {
            // SAFETY: i + 4 <= t.
            unsafe {
                let v0 = _mm_sub_ps(_mm_loadu_ps(s_ptr.add(i)), vmean);
                _mm_storeu_ps(d_ptr.add(i), _mm_add_ps(_mm_mul_ps(v0, vscale), vshift));
            }
            i += 4;
        }
        while i < t {
            dst[i] = (src[i] - mean) * scale + shift;
            i += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
mod adain_neon {
    use std::arch::aarch64::{
        vaddq_f64, vaddvq_f64, vcvt_f64_f32, vdupq_n_f32, vdupq_n_f64, vfmaq_f32, vfmaq_f64,
        vget_high_f32, vget_low_f32, vld1q_f32, vst1q_f32, vsubq_f32, vsubq_f64,
    };

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn mean_var(src: &[f32]) -> (f64, f64) {
        let t = src.len();
        let x0 = f64::from(src[0]);
        let vx0 = vdupq_n_f64(x0);
        let mut sd0 = vdupq_n_f64(0.0);
        let mut sd1 = vdupq_n_f64(0.0);
        let mut s2_0 = vdupq_n_f64(0.0);
        let mut s2_1 = vdupq_n_f64(0.0);

        let ptr = src.as_ptr();
        let mut i = 0usize;
        while i + 4 <= t {
            // SAFETY: i + 4 <= t.
            unsafe {
                let v = vld1q_f32(ptr.add(i));
                let lo = vsubq_f64(vcvt_f64_f32(vget_low_f32(v)), vx0);
                let hi = vsubq_f64(vcvt_f64_f32(vget_high_f32(v)), vx0);
                sd0 = vaddq_f64(sd0, lo);
                s2_0 = vfmaq_f64(s2_0, lo, lo);
                sd1 = vaddq_f64(sd1, hi);
                s2_1 = vfmaq_f64(s2_1, hi, hi);
            }
            i += 4;
        }

        let mut sum_d = vaddvq_f64(vaddq_f64(sd0, sd1));
        let mut sum_d2 = vaddvq_f64(vaddq_f64(s2_0, s2_1));
        while i < t {
            let d = f64::from(src[i]) - x0;
            sum_d += d;
            sum_d2 += d * d;
            i += 1;
        }

        let inv_t = 1.0 / (t as f64);
        let mean_d = sum_d * inv_t;
        let mean = x0 + mean_d;
        let var = (sum_d2 * inv_t - mean_d * mean_d).max(0.0);
        (mean, var)
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn affine_inplace(row: &mut [f32], mean: f32, scale: f32, shift: f32) {
        let t = row.len();
        let ptr = row.as_mut_ptr();
        let vmean = vdupq_n_f32(mean);
        let vscale = vdupq_n_f32(scale);
        let vshift = vdupq_n_f32(shift);
        let mut i = 0usize;
        while i + 8 <= t {
            // SAFETY: i + 8 <= t.
            unsafe {
                let v0 = vsubq_f32(vld1q_f32(ptr.add(i)), vmean);
                let v1 = vsubq_f32(vld1q_f32(ptr.add(i + 4)), vmean);
                vst1q_f32(ptr.add(i), vfmaq_f32(vshift, v0, vscale));
                vst1q_f32(ptr.add(i + 4), vfmaq_f32(vshift, v1, vscale));
            }
            i += 8;
        }
        while i + 4 <= t {
            // SAFETY: i + 4 <= t.
            unsafe {
                let v0 = vsubq_f32(vld1q_f32(ptr.add(i)), vmean);
                vst1q_f32(ptr.add(i), vfmaq_f32(vshift, v0, vscale));
            }
            i += 4;
        }
        while i < t {
            row[i] = (row[i] - mean) * scale + shift;
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn affine_into(
        src: &[f32],
        dst: &mut [f32],
        mean: f32,
        scale: f32,
        shift: f32,
    ) {
        let t = src.len();
        let s_ptr = src.as_ptr();
        let d_ptr = dst.as_mut_ptr();
        let vmean = vdupq_n_f32(mean);
        let vscale = vdupq_n_f32(scale);
        let vshift = vdupq_n_f32(shift);
        let mut i = 0usize;
        while i + 8 <= t {
            // SAFETY: i + 8 <= t.
            unsafe {
                let v0 = vsubq_f32(vld1q_f32(s_ptr.add(i)), vmean);
                let v1 = vsubq_f32(vld1q_f32(s_ptr.add(i + 4)), vmean);
                vst1q_f32(d_ptr.add(i), vfmaq_f32(vshift, v0, vscale));
                vst1q_f32(d_ptr.add(i + 4), vfmaq_f32(vshift, v1, vscale));
            }
            i += 8;
        }
        while i + 4 <= t {
            // SAFETY: i + 4 <= t.
            unsafe {
                let v0 = vsubq_f32(vld1q_f32(s_ptr.add(i)), vmean);
                vst1q_f32(d_ptr.add(i), vfmaq_f32(vshift, v0, vscale));
            }
            i += 4;
        }
        while i < t {
            dst[i] = (src[i] - mean) * scale + shift;
            i += 1;
        }
    }
}

/// Apply `AdaIN1d` row-wise in-place on `x[..c * t]` given precomputed `(gamma, beta)` and `backend`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn adain1d_rows_inplace_with_backend(
    backend: SimdBackend,
    x: &mut [f32],
    c: usize,
    t: usize,
    gamma: &[f32],
    beta: &[f32],
    norm_w: Option<&[f32]>,
    norm_b: Option<&[f32]>,
) {
    if c == 0 || t == 0 {
        return;
    }
    let x = &mut x[..c * t];
    let use_par = c * t >= 16_384 && c >= 4;

    let process_row = |ch: usize, row: &mut [f32]| {
        let (mean, var) = match backend {
            #[cfg(target_arch = "x86_64")]
            SimdBackend::Avx2Fma => {
                #[allow(unsafe_code)]
                // SAFETY: backend was verified to support AVX2+FMA.
                unsafe {
                    adain_avx2::mean_var(row)
                }
            }
            #[cfg(target_arch = "x86_64")]
            SimdBackend::Sse41 => {
                #[allow(unsafe_code)]
                // SAFETY: backend was verified to support SSE4.1.
                unsafe {
                    adain_sse41::mean_var(row)
                }
            }
            #[cfg(target_arch = "aarch64")]
            SimdBackend::Neon => {
                #[allow(unsafe_code)]
                // SAFETY: backend was verified to support NEON.
                unsafe {
                    adain_neon::mean_var(row)
                }
            }
            SimdBackend::Scalar => mean_var_scalar(row),
        };
        let inv_std = (1.0 / (var + 1e-5_f64).sqrt()) as f32;
        let mean_f32 = mean as f32;
        let g = 1.0 + gamma[ch];
        let b = beta[ch];
        let nw = norm_w.map_or(1.0, |w| w[ch]);
        let nb = norm_b.map_or(0.0, |bb| bb[ch]);
        let scale = g * nw * inv_std;
        let shift = g * nb + b;

        match backend {
            #[cfg(target_arch = "x86_64")]
            SimdBackend::Avx2Fma => {
                #[allow(unsafe_code)]
                // SAFETY: backend was verified to support AVX2+FMA.
                unsafe {
                    adain_avx2::affine_inplace(row, mean_f32, scale, shift);
                }
            }
            #[cfg(target_arch = "x86_64")]
            SimdBackend::Sse41 => {
                #[allow(unsafe_code)]
                // SAFETY: backend was verified to support SSE4.1.
                unsafe {
                    adain_sse41::affine_inplace(row, mean_f32, scale, shift);
                }
            }
            #[cfg(target_arch = "aarch64")]
            SimdBackend::Neon => {
                #[allow(unsafe_code)]
                // SAFETY: backend was verified to support NEON.
                unsafe {
                    adain_neon::affine_inplace(row, mean_f32, scale, shift);
                }
            }
            SimdBackend::Scalar => affine_inplace_scalar(row, mean_f32, scale, shift),
        }
    };

    if use_par {
        x.par_chunks_mut(t)
            .enumerate()
            .for_each(|(ch, row)| process_row(ch, row));
    } else {
        for (ch, row) in x.chunks_mut(t).enumerate() {
            process_row(ch, row);
        }
    }
}

/// Apply `AdaIN1d` row-wise from `x[..c * t]` into `out[..c * t]` given precomputed `(gamma, beta)` and `backend`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn adain1d_rows_into_with_backend(
    backend: SimdBackend,
    x: &[f32],
    c: usize,
    t: usize,
    gamma: &[f32],
    beta: &[f32],
    norm_w: Option<&[f32]>,
    norm_b: Option<&[f32]>,
    out: &mut [f32],
) {
    if c == 0 || t == 0 {
        return;
    }
    let out = &mut out[..c * t];
    let use_par = c * t >= 16_384 && c >= 4;

    let process_row = |ch: usize, dst: &mut [f32]| {
        let src = &x[ch * t..(ch + 1) * t];
        let (mean, var) = match backend {
            #[cfg(target_arch = "x86_64")]
            SimdBackend::Avx2Fma => {
                #[allow(unsafe_code)]
                // SAFETY: backend was verified to support AVX2+FMA.
                unsafe {
                    adain_avx2::mean_var(src)
                }
            }
            #[cfg(target_arch = "x86_64")]
            SimdBackend::Sse41 => {
                #[allow(unsafe_code)]
                // SAFETY: backend was verified to support SSE4.1.
                unsafe {
                    adain_sse41::mean_var(src)
                }
            }
            #[cfg(target_arch = "aarch64")]
            SimdBackend::Neon => {
                #[allow(unsafe_code)]
                // SAFETY: backend was verified to support NEON.
                unsafe {
                    adain_neon::mean_var(src)
                }
            }
            SimdBackend::Scalar => mean_var_scalar(src),
        };
        let inv_std = (1.0 / (var + 1e-5_f64).sqrt()) as f32;
        let mean_f32 = mean as f32;
        let g = 1.0 + gamma[ch];
        let b = beta[ch];
        let nw = norm_w.map_or(1.0, |w| w[ch]);
        let nb = norm_b.map_or(0.0, |bb| bb[ch]);
        let scale = g * nw * inv_std;
        let shift = g * nb + b;

        match backend {
            #[cfg(target_arch = "x86_64")]
            SimdBackend::Avx2Fma => {
                #[allow(unsafe_code)]
                // SAFETY: backend was verified to support AVX2+FMA.
                unsafe {
                    adain_avx2::affine_into(src, dst, mean_f32, scale, shift);
                }
            }
            #[cfg(target_arch = "x86_64")]
            SimdBackend::Sse41 => {
                #[allow(unsafe_code)]
                // SAFETY: backend was verified to support SSE4.1.
                unsafe {
                    adain_sse41::affine_into(src, dst, mean_f32, scale, shift);
                }
            }
            #[cfg(target_arch = "aarch64")]
            SimdBackend::Neon => {
                #[allow(unsafe_code)]
                // SAFETY: backend was verified to support NEON.
                unsafe {
                    adain_neon::affine_into(src, dst, mean_f32, scale, shift);
                }
            }
            SimdBackend::Scalar => affine_into_scalar(src, dst, mean_f32, scale, shift),
        }
    };

    if use_par {
        out.par_chunks_mut(t)
            .enumerate()
            .for_each(|(ch, dst)| process_row(ch, dst));
    } else {
        for (ch, dst) in out.chunks_mut(t).enumerate() {
            process_row(ch, dst);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::conv_transpose1d_out_len;

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    /// Naive scalar reference for `conv_transpose1d` (supports arbitrary groups).
    #[allow(clippy::too_many_arguments)]
    fn conv_transpose1d_naive(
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
    ) -> Vec<f32> {
        let t_out = conv_transpose1d_out_len(t_in, kernel_size, stride, padding, output_padding);
        let mut out = vec![0.0f32; c_out * t_out];
        let c_in_g = c_in / groups;
        let c_out_g = c_out / groups;
        for co in 0..c_out {
            let g = co / c_out_g;
            let co_in_g = co % c_out_g;
            let b_val = bias.map_or(0.0, |b| b[co]);
            for v in &mut out[co * t_out..(co + 1) * t_out] {
                *v = b_val;
            }
            for ci in g * c_in_g..(g + 1) * c_in_g {
                for ti in 0..t_in {
                    let x = input[ci * t_in + ti];
                    let base = (ti * stride) as isize - padding as isize;
                    for k in 0..kernel_size {
                        let to = base + k as isize;
                        if to >= 0 && (to as usize) < t_out {
                            let w = weight[(ci * c_out_g + co_in_g) * kernel_size + k];
                            out[co * t_out + to as usize] += x * w;
                        }
                    }
                }
            }
        }
        out
    }

    /// Naive two-pass `f64` scalar reference for `adain1d`.
    fn adain1d_rows_naive(
        x: &[f32],
        c: usize,
        t: usize,
        gamma: &[f32],
        beta: &[f32],
        norm_w: Option<&[f32]>,
        norm_b: Option<&[f32]>,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; c * t];
        if c == 0 || t == 0 {
            return out;
        }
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
            let scale = g * nw * inv_std;
            let shift = g * nb + b;
            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                *d = (v - mean_f32) * scale + shift;
            }
        }
        out
    }

    fn available_backends() -> Vec<SimdBackend> {
        let mut backends = vec![SimdBackend::Scalar];
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("sse4.1") {
                backends.push(SimdBackend::Sse41);
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                backends.push(SimdBackend::Avx2Fma);
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                backends.push(SimdBackend::Neon);
            }
        }
        backends
    }

    struct ConvTCase {
        c_in: usize,
        c_out: usize,
        t_in: usize,
        k: usize,
        stride: usize,
        pad: usize,
        out_pad: usize,
        groups: usize,
        has_bias: bool,
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn conv_transpose1d_all_backends_match_naive() {
        // Cover:
        // - standard groups=1 with small/medium/large c_in (including non-multiple-of-4)
        // - kernel sizes 1, 3, 4, 7, 8, 10, 12, 16, 20, 23 (tail + specialized paths)
        // - strides 1, 2, 5, 6, 8, 10; paddings 0, 1, 2, 3, 4, 5; output_padding 0, 1
        // - small c_out with large t_out (exercises parallel time strips!)
        // - depthwise groups == c_in == c_out
        // - general grouped conv_transpose1d (groups == 2)
        // - with and without bias
        let cases = [
            ConvTCase {
                c_in: 1,
                c_out: 1,
                t_in: 1,
                k: 1,
                stride: 1,
                pad: 0,
                out_pad: 0,
                groups: 1,
                has_bias: false,
            },
            ConvTCase {
                c_in: 3,
                c_out: 2,
                t_in: 7,
                k: 3,
                stride: 1,
                pad: 1,
                out_pad: 0,
                groups: 1,
                has_bias: true,
            },
            ConvTCase {
                c_in: 5,
                c_out: 3,
                t_in: 11,
                k: 4,
                stride: 2,
                pad: 1,
                out_pad: 0,
                groups: 1,
                has_bias: false,
            },
            ConvTCase {
                c_in: 9,
                c_out: 5,
                t_in: 13,
                k: 7,
                stride: 3,
                pad: 2,
                out_pad: 1,
                groups: 1,
                has_bias: true,
            },
            ConvTCase {
                c_in: 8,
                c_out: 4,
                t_in: 15,
                k: 8,
                stride: 4,
                pad: 2,
                out_pad: 0,
                groups: 1,
                has_bias: true,
            },
            ConvTCase {
                c_in: 12,
                c_out: 6,
                t_in: 17,
                k: 10,
                stride: 5,
                pad: 2,
                out_pad: 1,
                groups: 1,
                has_bias: true,
            },
            ConvTCase {
                c_in: 13,
                c_out: 8,
                t_in: 19,
                k: 12,
                stride: 6,
                pad: 3,
                out_pad: 0,
                groups: 1,
                has_bias: false,
            },
            ConvTCase {
                c_in: 16,
                c_out: 8,
                t_in: 21,
                k: 16,
                stride: 8,
                pad: 4,
                out_pad: 0,
                groups: 1,
                has_bias: true,
            },
            ConvTCase {
                c_in: 17,
                c_out: 6,
                t_in: 23,
                k: 20,
                stride: 10,
                pad: 5,
                out_pad: 0,
                groups: 1,
                has_bias: true,
            },
            ConvTCase {
                c_in: 7,
                c_out: 5,
                t_in: 11,
                k: 23,
                stride: 3,
                pad: 4,
                out_pad: 1,
                groups: 1,
                has_bias: true,
            },
            // Small c_out, large t_out (> 2048) to exercise parallel disjoint time strips
            #[cfg(not(miri))]
            ConvTCase {
                c_in: 16,
                c_out: 2,
                t_in: 300,
                k: 16,
                stride: 8,
                pad: 4,
                out_pad: 0,
                groups: 1,
                has_bias: true,
            },
            #[cfg(miri)]
            ConvTCase {
                c_in: 5,
                c_out: 2,
                t_in: 260,
                k: 16,
                stride: 8,
                pad: 4,
                out_pad: 0,
                groups: 1,
                has_bias: true,
            },
            #[cfg(not(miri))]
            ConvTCase {
                c_in: 12,
                c_out: 4,
                t_in: 260,
                k: 20,
                stride: 10,
                pad: 5,
                out_pad: 0,
                groups: 1,
                has_bias: false,
            },
            // Large c_out & large t_out (parallel channels + parallel strips)
            #[cfg(not(miri))]
            ConvTCase {
                c_in: 16,
                c_out: 12,
                t_in: 260,
                k: 12,
                stride: 6,
                pad: 3,
                out_pad: 0,
                groups: 1,
                has_bias: true,
            },
            // Depthwise (AdainResBlk1d.pool pattern + large t_out)
            ConvTCase {
                c_in: 16,
                c_out: 16,
                t_in: 20,
                k: 3,
                stride: 2,
                pad: 1,
                out_pad: 1,
                groups: 16,
                has_bias: true,
            },
            #[cfg(not(miri))]
            ConvTCase {
                c_in: 32,
                c_out: 32,
                t_in: 1100,
                k: 3,
                stride: 2,
                pad: 1,
                out_pad: 1,
                groups: 32,
                has_bias: false,
            },
            // General groups > 1
            ConvTCase {
                c_in: 10,
                c_out: 6,
                t_in: 17,
                k: 8,
                stride: 4,
                pad: 2,
                out_pad: 0,
                groups: 2,
                has_bias: true,
            },
        ];

        for case in &cases {
            let ConvTCase {
                c_in,
                c_out,
                t_in,
                k,
                stride,
                pad,
                out_pad,
                groups,
                has_bias,
            } = *case;
            let input: Vec<f32> = (0..c_in * t_in)
                .map(|i| ((i as f32) * 0.13 + 0.1).sin() * 0.7)
                .collect();
            let weight: Vec<f32> = (0..c_in * (c_out / groups) * k)
                .map(|i| ((i as f32) * 0.19 - 0.3).cos() * 0.4)
                .collect();
            let bias: Vec<f32> = (0..c_out).map(|i| (i as f32) * 0.03 - 0.15).collect();
            let bias_opt = has_bias.then_some(bias.as_slice());

            let t_out = conv_transpose1d_out_len(t_in, k, stride, pad, out_pad);
            let expected = conv_transpose1d_naive(
                &input, c_in, t_in, &weight, bias_opt, c_out, k, stride, pad, out_pad, groups,
            );

            for backend in available_backends() {
                let mut got = vec![-999.0f32; c_out * t_out];
                conv_transpose1d_with_backend(
                    backend, &input, c_in, t_in, &weight, bias_opt, c_out, k, stride, pad, groups,
                    t_out, &mut got,
                );
                let diff = max_abs_diff(&got, &expected);
                assert!(
                    diff < 1e-4,
                    "conv_transpose1d mismatch for backend={backend:?} shape=({c_in},{c_out},{t_in},k={k},s={stride},p={pad},g={groups}): max_diff={diff:.3e}"
                );
            }
        }
    }

    #[test]
    fn adain1d_all_backends_match_naive_including_tails_and_large_offset() {
        let cases: &[(usize, usize, bool, f32)] = &[
            // (c, t, has_norm_affine, dc_offset)
            (1, 1, false, 0.0),
            (2, 3, true, 0.0),
            (3, 4, false, 0.0),
            (4, 7, true, 0.0),
            (4, 8, true, 0.0),
            (5, 15, false, 0.0),
            (6, 16, true, 0.0),
            (7, 17, true, 0.0),
            (8, 33, false, 0.0),
            // Large parallel workload
            (32, 1029, true, 0.0),
            (16, 2051, false, 0.0),
            // Large DC offset to verify f64 shifted variance avoids catastrophic cancellation
            (8, 515, true, 1e5),
        ];

        for &(c, t, has_affine, dc_offset) in cases {
            let x: Vec<f32> = (0..c * t)
                .map(|i| dc_offset + ((i as f32) * 0.17 + 0.2).sin() * 0.5)
                .collect();
            let gamma: Vec<f32> = (0..c).map(|i| ((i as f32) * 0.23).cos() * 0.3).collect();
            let beta: Vec<f32> = (0..c).map(|i| ((i as f32) * 0.31).sin() * 0.2).collect();
            let nw: Vec<f32> = (0..c).map(|i| 0.8 + (i as f32) * 0.02).collect();
            let nb: Vec<f32> = (0..c).map(|i| -0.1 + (i as f32) * 0.01).collect();
            let norm_w = has_affine.then_some(nw.as_slice());
            let norm_b = has_affine.then_some(nb.as_slice());

            let expected = adain1d_rows_naive(&x, c, t, &gamma, &beta, norm_w, norm_b);

            for backend in available_backends() {
                let mut got_into = vec![-999.0f32; c * t];
                adain1d_rows_into_with_backend(
                    backend,
                    &x,
                    c,
                    t,
                    &gamma,
                    &beta,
                    norm_w,
                    norm_b,
                    &mut got_into,
                );
                let diff_into = max_abs_diff(&got_into, &expected);
                assert!(
                    diff_into < 1e-5,
                    "adain1d_into mismatch for backend={backend:?} c={c} t={t} dc={dc_offset}: max_diff={diff_into:.3e}"
                );

                let mut got_inplace = x.clone();
                adain1d_rows_inplace_with_backend(
                    backend,
                    &mut got_inplace,
                    c,
                    t,
                    &gamma,
                    &beta,
                    norm_w,
                    norm_b,
                );
                let diff_inplace = max_abs_diff(&got_inplace, &expected);
                assert!(
                    diff_inplace < 1e-5,
                    "adain1d_inplace mismatch for backend={backend:?} c={c} t={t} dc={dc_offset}: max_diff={diff_inplace:.3e}"
                );
            }
        }
    }
}
