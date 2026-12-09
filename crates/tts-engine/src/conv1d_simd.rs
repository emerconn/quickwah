//! L1-time-tiled multi-channel 1D convolution kernels (`AVX2+FMA`, `SSE4.1`, `ARM64 NEON`,
//! scalar fallback) for `tts-engine`.
//!
//! Tiles output time `T_out` into L1-resident strips (`T_TILE = 256` frames, ~32–48 KB across
//! typical generator channel counts) and computes 4 output channels × 8/16 frames per SIMD
//! microkernel pass, keeping `[C_in, T_tile]` hot in L1d/L2 across all output channels and
//! holding output accumulators in SIMD registers across the full `C_in × K` reduction.

#![allow(
    clippy::cast_possible_wrap,
    clippy::many_single_char_names,
    clippy::similar_names
)]

use rayon::prelude::*;

use crate::kernels::conv1d_out_len;

/// L1-resident output time tile size in frames.
///
/// At `T_TILE = 256` frames, one input channel strip is ~1 KB (`256 * 4 B`), so `32–48` input
/// channels fit comfortably inside a 32–48 KB L1d cache while all `C_out` output channels
/// reuse the same input strip.
pub(crate) const T_TILE: usize = 256;

/// Minimum MAC work (`c_out * c_in_g * kernel_size * t_out`) to engage Rayon parallelism.
const PAR_WORK_THRESHOLD: usize = 32_768;

/// Runtime-selected SIMD backend for `conv1d`.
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
// Interior microkernels (stride == 1, guaranteed in-bounds for all ci and k)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn kernel_4ch_interior_scalar(
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[f32],
    w1: &[f32],
    w2: &[f32],
    w3: &[f32],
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
        let mut a0 = [b0; 4];
        let mut a1 = [b1; 4];
        let mut a2 = [b2; 4];
        let mut a3 = [b3; 4];
        for k in 0..kernel_size {
            let k_off = k * dilation;
            let mut w_off = k;
            for ci in 0..c_in {
                let x_idx = ci * t_in + in_base + j + k_off;
                let x0 = input[x_idx];
                let x1 = input[x_idx + 1];
                let x2 = input[x_idx + 2];
                let x3 = input[x_idx + 3];
                let kw0 = w0[w_off];
                let kw1 = w1[w_off];
                let kw2 = w2[w_off];
                let kw3 = w3[w_off];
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
        out0[j..j + 4].copy_from_slice(&a0);
        out1[j..j + 4].copy_from_slice(&a1);
        out2[j..j + 4].copy_from_slice(&a2);
        out3[j..j + 4].copy_from_slice(&a3);
        j += 4;
    }
    while j < len {
        let mut a0 = b0;
        let mut a1 = b1;
        let mut a2 = b2;
        let mut a3 = b3;
        for k in 0..kernel_size {
            let k_off = k * dilation;
            let mut w_off = k;
            for ci in 0..c_in {
                let x = input[ci * t_in + in_base + j + k_off];
                a0 += w0[w_off] * x;
                a1 += w1[w_off] * x;
                a2 += w2[w_off] * x;
                a3 += w3[w_off] * x;
                w_off += kernel_size;
            }
        }
        out0[j] = a0;
        out1[j] = a1;
        out2[j] = a2;
        out3[j] = a3;
        j += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn kernel_1ch_interior_scalar(
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[f32],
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
        let mut a0 = [b0; 4];
        for k in 0..kernel_size {
            let k_off = k * dilation;
            let mut w_off = k;
            for ci in 0..c_in {
                let x_idx = ci * t_in + in_base + j + k_off;
                let kw0 = w0[w_off];
                a0[0] += kw0 * input[x_idx];
                a0[1] += kw0 * input[x_idx + 1];
                a0[2] += kw0 * input[x_idx + 2];
                a0[3] += kw0 * input[x_idx + 3];
                w_off += kernel_size;
            }
        }
        out0[j..j + 4].copy_from_slice(&a0);
        j += 4;
    }
    while j < len {
        let mut a0 = b0;
        for k in 0..kernel_size {
            let k_off = k * dilation;
            let mut w_off = k;
            for ci in 0..c_in {
                a0 += w0[w_off] * input[ci * t_in + in_base + j + k_off];
                w_off += kernel_size;
            }
        }
        out0[j] = a0;
        j += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code, clippy::too_many_arguments, clippy::too_many_lines)]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn kernel_4ch_interior_avx2(
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[f32],
    w1: &[f32],
    w2: &[f32],
    w3: &[f32],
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
        _mm_fmadd_ps, _mm_loadu_ps, _mm_set1_ps, _mm_storeu_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_set1_ps, _mm256_storeu_ps,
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

    let mut j = 0usize;
    // 4 output channels x 16 frames (8 YMM accumulators, 0 spills)
    while j + 16 <= len {
        let mut acc00 = _mm256_set1_ps(b0);
        let mut acc01 = acc00;
        let mut acc10 = _mm256_set1_ps(b1);
        let mut acc11 = acc10;
        let mut acc20 = _mm256_set1_ps(b2);
        let mut acc21 = acc20;
        let mut acc30 = _mm256_set1_ps(b3);
        let mut acc31 = acc30;

        // SAFETY: Caller guarantees `t_start >= padding` and
        // `t_start + len + (kernel_size - 1) * dilation <= t_in + padding`,
        // `w*.len() >= c_in * kernel_size`, and `out*.len() >= len`.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let x0 = _mm256_loadu_ps(x_ptr);
                    let x1 = _mm256_loadu_ps(x_ptr.add(8));

                    let vw0 = _mm256_set1_ps(*w0_ptr.add(w_off));
                    acc00 = _mm256_fmadd_ps(vw0, x0, acc00);
                    acc01 = _mm256_fmadd_ps(vw0, x1, acc01);

                    let vw1 = _mm256_set1_ps(*w1_ptr.add(w_off));
                    acc10 = _mm256_fmadd_ps(vw1, x0, acc10);
                    acc11 = _mm256_fmadd_ps(vw1, x1, acc11);

                    let vw2 = _mm256_set1_ps(*w2_ptr.add(w_off));
                    acc20 = _mm256_fmadd_ps(vw2, x0, acc20);
                    acc21 = _mm256_fmadd_ps(vw2, x1, acc21);

                    let vw3 = _mm256_set1_ps(*w3_ptr.add(w_off));
                    acc30 = _mm256_fmadd_ps(vw3, x0, acc30);
                    acc31 = _mm256_fmadd_ps(vw3, x1, acc31);

                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            _mm256_storeu_ps(o0_ptr.add(j), acc00);
            _mm256_storeu_ps(o0_ptr.add(j + 8), acc01);
            _mm256_storeu_ps(o1_ptr.add(j), acc10);
            _mm256_storeu_ps(o1_ptr.add(j + 8), acc11);
            _mm256_storeu_ps(o2_ptr.add(j), acc20);
            _mm256_storeu_ps(o2_ptr.add(j + 8), acc21);
            _mm256_storeu_ps(o3_ptr.add(j), acc30);
            _mm256_storeu_ps(o3_ptr.add(j + 8), acc31);
        }
        j += 16;
    }

    // 4 output channels x 8 frames
    if j + 8 <= len {
        let mut acc0 = _mm256_set1_ps(b0);
        let mut acc1 = _mm256_set1_ps(b1);
        let mut acc2 = _mm256_set1_ps(b2);
        let mut acc3 = _mm256_set1_ps(b3);

        // SAFETY: `j + 8 <= len` and interior bounds hold.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let x0 = _mm256_loadu_ps(x_ptr);
                    acc0 = _mm256_fmadd_ps(_mm256_set1_ps(*w0_ptr.add(w_off)), x0, acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_set1_ps(*w1_ptr.add(w_off)), x0, acc1);
                    acc2 = _mm256_fmadd_ps(_mm256_set1_ps(*w2_ptr.add(w_off)), x0, acc2);
                    acc3 = _mm256_fmadd_ps(_mm256_set1_ps(*w3_ptr.add(w_off)), x0, acc3);
                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            _mm256_storeu_ps(o0_ptr.add(j), acc0);
            _mm256_storeu_ps(o1_ptr.add(j), acc1);
            _mm256_storeu_ps(o2_ptr.add(j), acc2);
            _mm256_storeu_ps(o3_ptr.add(j), acc3);
        }
        j += 8;
    }

    // 4 output channels x 4 frames (128-bit FMA tail)
    if j + 4 <= len {
        let mut acc0 = _mm_set1_ps(b0);
        let mut acc1 = _mm_set1_ps(b1);
        let mut acc2 = _mm_set1_ps(b2);
        let mut acc3 = _mm_set1_ps(b3);

        // SAFETY: `j + 4 <= len` and interior bounds hold.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let x0 = _mm_loadu_ps(x_ptr);
                    acc0 = _mm_fmadd_ps(_mm_set1_ps(*w0_ptr.add(w_off)), x0, acc0);
                    acc1 = _mm_fmadd_ps(_mm_set1_ps(*w1_ptr.add(w_off)), x0, acc1);
                    acc2 = _mm_fmadd_ps(_mm_set1_ps(*w2_ptr.add(w_off)), x0, acc2);
                    acc3 = _mm_fmadd_ps(_mm_set1_ps(*w3_ptr.add(w_off)), x0, acc3);
                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            _mm_storeu_ps(o0_ptr.add(j), acc0);
            _mm_storeu_ps(o1_ptr.add(j), acc1);
            _mm_storeu_ps(o2_ptr.add(j), acc2);
            _mm_storeu_ps(o3_ptr.add(j), acc3);
        }
        j += 4;
    }

    if j < len {
        kernel_4ch_interior_scalar(
            input,
            c_in,
            t_in,
            w0,
            w1,
            w2,
            w3,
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
unsafe fn kernel_1ch_interior_avx2(
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[f32],
    b0: f32,
    kernel_size: usize,
    padding: usize,
    dilation: usize,
    t_start: usize,
    len: usize,
    out0: &mut [f32],
) {
    use std::arch::x86_64::{
        _mm_fmadd_ps, _mm_loadu_ps, _mm_set1_ps, _mm_storeu_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_set1_ps, _mm256_storeu_ps,
    };

    let in_base = t_start - padding;
    let in_ptr = input.as_ptr();
    let w0_ptr = w0.as_ptr();
    let o0_ptr = out0.as_mut_ptr();

    let mut j = 0usize;
    while j + 16 <= len {
        let mut acc0 = _mm256_set1_ps(b0);
        let mut acc1 = acc0;
        // SAFETY: `j + 16 <= len` and interior bounds hold.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let vw = _mm256_set1_ps(*w0_ptr.add(w_off));
                    acc0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x_ptr), acc0);
                    acc1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x_ptr.add(8)), acc1);
                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            _mm256_storeu_ps(o0_ptr.add(j), acc0);
            _mm256_storeu_ps(o0_ptr.add(j + 8), acc1);
        }
        j += 16;
    }
    if j + 8 <= len {
        let mut acc0 = _mm256_set1_ps(b0);
        // SAFETY: `j + 8 <= len` and interior bounds hold.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let vw = _mm256_set1_ps(*w0_ptr.add(w_off));
                    acc0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x_ptr), acc0);
                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            _mm256_storeu_ps(o0_ptr.add(j), acc0);
        }
        j += 8;
    }
    if j + 4 <= len {
        let mut acc0 = _mm_set1_ps(b0);
        // SAFETY: `j + 4 <= len` and interior bounds hold.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let vw = _mm_set1_ps(*w0_ptr.add(w_off));
                    acc0 = _mm_fmadd_ps(vw, _mm_loadu_ps(x_ptr), acc0);
                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            _mm_storeu_ps(o0_ptr.add(j), acc0);
        }
        j += 4;
    }
    if j < len {
        kernel_1ch_interior_scalar(
            input,
            c_in,
            t_in,
            w0,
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
unsafe fn kernel_4ch_interior_sse41(
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[f32],
    w1: &[f32],
    w2: &[f32],
    w3: &[f32],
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
    use std::arch::x86_64::{_mm_add_ps, _mm_loadu_ps, _mm_mul_ps, _mm_set1_ps, _mm_storeu_ps};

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

    let mut j = 0usize;
    // 4 output channels x 8 frames (8 XMM accumulators, 0 spills)
    while j + 8 <= len {
        let mut acc00 = _mm_set1_ps(b0);
        let mut acc01 = acc00;
        let mut acc10 = _mm_set1_ps(b1);
        let mut acc11 = acc10;
        let mut acc20 = _mm_set1_ps(b2);
        let mut acc21 = acc20;
        let mut acc30 = _mm_set1_ps(b3);
        let mut acc31 = acc30;

        // SAFETY: `j + 8 <= len` and interior bounds hold.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let x0 = _mm_loadu_ps(x_ptr);
                    let x1 = _mm_loadu_ps(x_ptr.add(4));

                    let vw0 = _mm_set1_ps(*w0_ptr.add(w_off));
                    acc00 = _mm_add_ps(acc00, _mm_mul_ps(vw0, x0));
                    acc01 = _mm_add_ps(acc01, _mm_mul_ps(vw0, x1));

                    let vw1 = _mm_set1_ps(*w1_ptr.add(w_off));
                    acc10 = _mm_add_ps(acc10, _mm_mul_ps(vw1, x0));
                    acc11 = _mm_add_ps(acc11, _mm_mul_ps(vw1, x1));

                    let vw2 = _mm_set1_ps(*w2_ptr.add(w_off));
                    acc20 = _mm_add_ps(acc20, _mm_mul_ps(vw2, x0));
                    acc21 = _mm_add_ps(acc21, _mm_mul_ps(vw2, x1));

                    let vw3 = _mm_set1_ps(*w3_ptr.add(w_off));
                    acc30 = _mm_add_ps(acc30, _mm_mul_ps(vw3, x0));
                    acc31 = _mm_add_ps(acc31, _mm_mul_ps(vw3, x1));

                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            _mm_storeu_ps(o0_ptr.add(j), acc00);
            _mm_storeu_ps(o0_ptr.add(j + 4), acc01);
            _mm_storeu_ps(o1_ptr.add(j), acc10);
            _mm_storeu_ps(o1_ptr.add(j + 4), acc11);
            _mm_storeu_ps(o2_ptr.add(j), acc20);
            _mm_storeu_ps(o2_ptr.add(j + 4), acc21);
            _mm_storeu_ps(o3_ptr.add(j), acc30);
            _mm_storeu_ps(o3_ptr.add(j + 4), acc31);
        }
        j += 8;
    }

    // 4 output channels x 4 frames
    if j + 4 <= len {
        let mut acc0 = _mm_set1_ps(b0);
        let mut acc1 = _mm_set1_ps(b1);
        let mut acc2 = _mm_set1_ps(b2);
        let mut acc3 = _mm_set1_ps(b3);

        // SAFETY: `j + 4 <= len` and interior bounds hold.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let x0 = _mm_loadu_ps(x_ptr);
                    acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_set1_ps(*w0_ptr.add(w_off)), x0));
                    acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_set1_ps(*w1_ptr.add(w_off)), x0));
                    acc2 = _mm_add_ps(acc2, _mm_mul_ps(_mm_set1_ps(*w2_ptr.add(w_off)), x0));
                    acc3 = _mm_add_ps(acc3, _mm_mul_ps(_mm_set1_ps(*w3_ptr.add(w_off)), x0));
                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            _mm_storeu_ps(o0_ptr.add(j), acc0);
            _mm_storeu_ps(o1_ptr.add(j), acc1);
            _mm_storeu_ps(o2_ptr.add(j), acc2);
            _mm_storeu_ps(o3_ptr.add(j), acc3);
        }
        j += 4;
    }

    if j < len {
        kernel_4ch_interior_scalar(
            input,
            c_in,
            t_in,
            w0,
            w1,
            w2,
            w3,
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
unsafe fn kernel_1ch_interior_sse41(
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[f32],
    b0: f32,
    kernel_size: usize,
    padding: usize,
    dilation: usize,
    t_start: usize,
    len: usize,
    out0: &mut [f32],
) {
    use std::arch::x86_64::{_mm_add_ps, _mm_loadu_ps, _mm_mul_ps, _mm_set1_ps, _mm_storeu_ps};

    let in_base = t_start - padding;
    let in_ptr = input.as_ptr();
    let w0_ptr = w0.as_ptr();
    let o0_ptr = out0.as_mut_ptr();

    let mut j = 0usize;
    while j + 8 <= len {
        let mut acc0 = _mm_set1_ps(b0);
        let mut acc1 = acc0;
        // SAFETY: `j + 8 <= len` and interior bounds hold.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let vw = _mm_set1_ps(*w0_ptr.add(w_off));
                    acc0 = _mm_add_ps(acc0, _mm_mul_ps(vw, _mm_loadu_ps(x_ptr)));
                    acc1 = _mm_add_ps(acc1, _mm_mul_ps(vw, _mm_loadu_ps(x_ptr.add(4))));
                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            _mm_storeu_ps(o0_ptr.add(j), acc0);
            _mm_storeu_ps(o0_ptr.add(j + 4), acc1);
        }
        j += 8;
    }
    if j + 4 <= len {
        let mut acc0 = _mm_set1_ps(b0);
        // SAFETY: `j + 4 <= len` and interior bounds hold.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let vw = _mm_set1_ps(*w0_ptr.add(w_off));
                    acc0 = _mm_add_ps(acc0, _mm_mul_ps(vw, _mm_loadu_ps(x_ptr)));
                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            _mm_storeu_ps(o0_ptr.add(j), acc0);
        }
        j += 4;
    }
    if j < len {
        kernel_1ch_interior_scalar(
            input,
            c_in,
            t_in,
            w0,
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
unsafe fn kernel_4ch_interior_neon(
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[f32],
    w1: &[f32],
    w2: &[f32],
    w3: &[f32],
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

    let mut j = 0usize;
    // 4 output channels x 16 frames (16 NEON accumulators out of 32 V registers)
    while j + 16 <= len {
        let mut acc00 = vdupq_n_f32(b0);
        let mut acc01 = acc00;
        let mut acc02 = acc00;
        let mut acc03 = acc00;
        let mut acc10 = vdupq_n_f32(b1);
        let mut acc11 = acc10;
        let mut acc12 = acc10;
        let mut acc13 = acc10;
        let mut acc20 = vdupq_n_f32(b2);
        let mut acc21 = acc20;
        let mut acc22 = acc20;
        let mut acc23 = acc20;
        let mut acc30 = vdupq_n_f32(b3);
        let mut acc31 = acc30;
        let mut acc32 = acc30;
        let mut acc33 = acc30;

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

                    let kw0 = *w0_ptr.add(w_off);
                    acc00 = vfmaq_n_f32(acc00, x0, kw0);
                    acc01 = vfmaq_n_f32(acc01, x1, kw0);
                    acc02 = vfmaq_n_f32(acc02, x2, kw0);
                    acc03 = vfmaq_n_f32(acc03, x3, kw0);

                    let kw1 = *w1_ptr.add(w_off);
                    acc10 = vfmaq_n_f32(acc10, x0, kw1);
                    acc11 = vfmaq_n_f32(acc11, x1, kw1);
                    acc12 = vfmaq_n_f32(acc12, x2, kw1);
                    acc13 = vfmaq_n_f32(acc13, x3, kw1);

                    let kw2 = *w2_ptr.add(w_off);
                    acc20 = vfmaq_n_f32(acc20, x0, kw2);
                    acc21 = vfmaq_n_f32(acc21, x1, kw2);
                    acc22 = vfmaq_n_f32(acc22, x2, kw2);
                    acc23 = vfmaq_n_f32(acc23, x3, kw2);

                    let kw3 = *w3_ptr.add(w_off);
                    acc30 = vfmaq_n_f32(acc30, x0, kw3);
                    acc31 = vfmaq_n_f32(acc31, x1, kw3);
                    acc32 = vfmaq_n_f32(acc32, x2, kw3);
                    acc33 = vfmaq_n_f32(acc33, x3, kw3);

                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            vst1q_f32(o0_ptr.add(j), acc00);
            vst1q_f32(o0_ptr.add(j + 4), acc01);
            vst1q_f32(o0_ptr.add(j + 8), acc02);
            vst1q_f32(o0_ptr.add(j + 12), acc03);
            vst1q_f32(o1_ptr.add(j), acc10);
            vst1q_f32(o1_ptr.add(j + 4), acc11);
            vst1q_f32(o1_ptr.add(j + 8), acc12);
            vst1q_f32(o1_ptr.add(j + 12), acc13);
            vst1q_f32(o2_ptr.add(j), acc20);
            vst1q_f32(o2_ptr.add(j + 4), acc21);
            vst1q_f32(o2_ptr.add(j + 8), acc22);
            vst1q_f32(o2_ptr.add(j + 12), acc23);
            vst1q_f32(o3_ptr.add(j), acc30);
            vst1q_f32(o3_ptr.add(j + 4), acc31);
            vst1q_f32(o3_ptr.add(j + 8), acc32);
            vst1q_f32(o3_ptr.add(j + 12), acc33);
        }
        j += 16;
    }

    // 4 output channels x 8 frames
    if j + 8 <= len {
        let mut acc00 = vdupq_n_f32(b0);
        let mut acc01 = acc00;
        let mut acc10 = vdupq_n_f32(b1);
        let mut acc11 = acc10;
        let mut acc20 = vdupq_n_f32(b2);
        let mut acc21 = acc20;
        let mut acc30 = vdupq_n_f32(b3);
        let mut acc31 = acc30;

        // SAFETY: `j + 8 <= len` and interior bounds hold.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let x0 = vld1q_f32(x_ptr);
                    let x1 = vld1q_f32(x_ptr.add(4));

                    let kw0 = *w0_ptr.add(w_off);
                    acc00 = vfmaq_n_f32(acc00, x0, kw0);
                    acc01 = vfmaq_n_f32(acc01, x1, kw0);

                    let kw1 = *w1_ptr.add(w_off);
                    acc10 = vfmaq_n_f32(acc10, x0, kw1);
                    acc11 = vfmaq_n_f32(acc11, x1, kw1);

                    let kw2 = *w2_ptr.add(w_off);
                    acc20 = vfmaq_n_f32(acc20, x0, kw2);
                    acc21 = vfmaq_n_f32(acc21, x1, kw2);

                    let kw3 = *w3_ptr.add(w_off);
                    acc30 = vfmaq_n_f32(acc30, x0, kw3);
                    acc31 = vfmaq_n_f32(acc31, x1, kw3);

                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            vst1q_f32(o0_ptr.add(j), acc00);
            vst1q_f32(o0_ptr.add(j + 4), acc01);
            vst1q_f32(o1_ptr.add(j), acc10);
            vst1q_f32(o1_ptr.add(j + 4), acc11);
            vst1q_f32(o2_ptr.add(j), acc20);
            vst1q_f32(o2_ptr.add(j + 4), acc21);
            vst1q_f32(o3_ptr.add(j), acc30);
            vst1q_f32(o3_ptr.add(j + 4), acc31);
        }
        j += 8;
    }

    // 4 output channels x 4 frames
    if j + 4 <= len {
        let mut acc0 = vdupq_n_f32(b0);
        let mut acc1 = vdupq_n_f32(b1);
        let mut acc2 = vdupq_n_f32(b2);
        let mut acc3 = vdupq_n_f32(b3);

        // SAFETY: `j + 4 <= len` and interior bounds hold.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let x0 = vld1q_f32(x_ptr);
                    acc0 = vfmaq_n_f32(acc0, x0, *w0_ptr.add(w_off));
                    acc1 = vfmaq_n_f32(acc1, x0, *w1_ptr.add(w_off));
                    acc2 = vfmaq_n_f32(acc2, x0, *w2_ptr.add(w_off));
                    acc3 = vfmaq_n_f32(acc3, x0, *w3_ptr.add(w_off));
                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            vst1q_f32(o0_ptr.add(j), acc0);
            vst1q_f32(o1_ptr.add(j), acc1);
            vst1q_f32(o2_ptr.add(j), acc2);
            vst1q_f32(o3_ptr.add(j), acc3);
        }
        j += 4;
    }

    if j < len {
        kernel_4ch_interior_scalar(
            input,
            c_in,
            t_in,
            w0,
            w1,
            w2,
            w3,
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
#[allow(unsafe_code, clippy::too_many_arguments, clippy::too_many_lines)]
#[target_feature(enable = "neon")]
unsafe fn kernel_1ch_interior_neon(
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[f32],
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

    let mut j = 0usize;
    while j + 16 <= len {
        let mut acc0 = vdupq_n_f32(b0);
        let mut acc1 = acc0;
        let mut acc2 = acc0;
        let mut acc3 = acc0;
        // SAFETY: `j + 16 <= len` and interior bounds hold.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let kw = *w0_ptr.add(w_off);
                    acc0 = vfmaq_n_f32(acc0, vld1q_f32(x_ptr), kw);
                    acc1 = vfmaq_n_f32(acc1, vld1q_f32(x_ptr.add(4)), kw);
                    acc2 = vfmaq_n_f32(acc2, vld1q_f32(x_ptr.add(8)), kw);
                    acc3 = vfmaq_n_f32(acc3, vld1q_f32(x_ptr.add(12)), kw);
                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            vst1q_f32(o0_ptr.add(j), acc0);
            vst1q_f32(o0_ptr.add(j + 4), acc1);
            vst1q_f32(o0_ptr.add(j + 8), acc2);
            vst1q_f32(o0_ptr.add(j + 12), acc3);
        }
        j += 16;
    }
    if j + 8 <= len {
        let mut acc0 = vdupq_n_f32(b0);
        let mut acc1 = acc0;
        // SAFETY: `j + 8 <= len` and interior bounds hold.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let kw = *w0_ptr.add(w_off);
                    acc0 = vfmaq_n_f32(acc0, vld1q_f32(x_ptr), kw);
                    acc1 = vfmaq_n_f32(acc1, vld1q_f32(x_ptr.add(4)), kw);
                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            vst1q_f32(o0_ptr.add(j), acc0);
            vst1q_f32(o0_ptr.add(j + 4), acc1);
        }
        j += 8;
    }
    if j + 4 <= len {
        let mut acc0 = vdupq_n_f32(b0);
        // SAFETY: `j + 4 <= len` and interior bounds hold.
        unsafe {
            for k in 0..kernel_size {
                let mut x_ptr = in_ptr.add(in_base + j + k * dilation);
                let mut w_off = k;
                for _ci in 0..c_in {
                    let kw = *w0_ptr.add(w_off);
                    acc0 = vfmaq_n_f32(acc0, vld1q_f32(x_ptr), kw);
                    x_ptr = x_ptr.wrapping_add(t_in);
                    w_off += kernel_size;
                }
            }
            vst1q_f32(o0_ptr.add(j), acc0);
        }
        j += 4;
    }
    if j < len {
        kernel_1ch_interior_scalar(
            input,
            c_in,
            t_in,
            w0,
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
// Boundary & strided helpers (4-channel & 1-channel)
// ============================================================================

/// Exact boundary computation for `stride == 1` over `t in t_start..t_start + len` for 4 channels.
#[allow(clippy::too_many_arguments)]
fn kernel_4ch_boundary(
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[f32],
    w1: &[f32],
    w2: &[f32],
    w3: &[f32],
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
        let base = t as isize - padding as isize;
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        for k in 0..kernel_size {
            let ti = base + (k * dilation) as isize;
            if ti >= 0 && (ti as usize) < t_in {
                let ti = ti as usize;
                let mut w_off = k;
                let mut in_off = ti;
                for _ci in 0..c_in {
                    let x = input[in_off];
                    a0 += w0[w_off] * x;
                    a1 += w1[w_off] * x;
                    a2 += w2[w_off] * x;
                    a3 += w3[w_off] * x;
                    w_off += kernel_size;
                    in_off += t_in;
                }
            }
        }
        out0[j] = a0 + b0;
        out1[j] = a1 + b1;
        out2[j] = a2 + b2;
        out3[j] = a3 + b3;
    }
}

/// Exact boundary computation for `stride == 1` over `t in t_start..t_start + len` for 1 channel.
#[allow(clippy::too_many_arguments)]
fn kernel_1ch_boundary(
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[f32],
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
        let base = t as isize - padding as isize;
        let mut a0 = 0.0f32;
        for k in 0..kernel_size {
            let ti = base + (k * dilation) as isize;
            if ti >= 0 && (ti as usize) < t_in {
                let ti = ti as usize;
                let mut w_off = k;
                let mut in_off = ti;
                for _ci in 0..c_in {
                    a0 += w0[w_off] * input[in_off];
                    w_off += kernel_size;
                    in_off += t_in;
                }
            }
        }
        *out_val = a0 + b0;
    }
}

/// 4-output-channel dot product for a single contiguous input slice `x[..k]` (used by `stride > 1`,
/// `dilation == 1` interior frames).
#[inline]
fn dot4_scalar(x: &[f32], w0: &[f32], w1: &[f32], w2: &[f32], w3: &[f32]) -> [f32; 4] {
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    for i in 0..x.len() {
        let xv = x[i];
        a0 += xv * w0[i];
        a1 += xv * w1[i];
        a2 += xv * w2[i];
        a3 += xv * w3[i];
    }
    [a0, a1, a2, a3]
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot4_avx2(x: &[f32], w0: &[f32], w1: &[f32], w2: &[f32], w3: &[f32]) -> [f32; 4] {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehl_ps, _mm_shuffle_ps,
        _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_setzero_ps,
    };

    let n = x.len();
    let mut v0 = _mm256_setzero_ps();
    let mut v1 = _mm256_setzero_ps();
    let mut v2 = _mm256_setzero_ps();
    let mut v3 = _mm256_setzero_ps();
    let mut i = 0usize;
    let xp = x.as_ptr();
    let p0 = w0.as_ptr();
    let p1 = w1.as_ptr();
    let p2 = w2.as_ptr();
    let p3 = w3.as_ptr();
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` for all five slices.
        unsafe {
            let vx = _mm256_loadu_ps(xp.add(i));
            v0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(p0.add(i)), v0);
            v1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(p1.add(i)), v1);
            v2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(p2.add(i)), v2);
            v3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(p3.add(i)), v3);
        }
        i += 8;
    }
    let hsum = |acc| {
        let lo = _mm256_castps256_ps128(acc);
        let hi = _mm256_extractf128_ps::<1>(acc);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2)))
    };
    let mut a0 = hsum(v0);
    let mut a1 = hsum(v1);
    let mut a2 = hsum(v2);
    let mut a3 = hsum(v3);
    while i < n {
        let xv = x[i];
        a0 += xv * w0[i];
        a1 += xv * w1[i];
        a2 += xv * w2[i];
        a3 += xv * w3[i];
        i += 1;
    }
    [a0, a1, a2, a3]
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "sse4.1")]
unsafe fn dot4_sse41(x: &[f32], w0: &[f32], w1: &[f32], w2: &[f32], w3: &[f32]) -> [f32; 4] {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_loadu_ps, _mm_movehl_ps, _mm_mul_ps,
        _mm_setzero_ps, _mm_shuffle_ps,
    };

    let n = x.len();
    let mut v0 = _mm_setzero_ps();
    let mut v1 = _mm_setzero_ps();
    let mut v2 = _mm_setzero_ps();
    let mut v3 = _mm_setzero_ps();
    let mut i = 0usize;
    let xp = x.as_ptr();
    let p0 = w0.as_ptr();
    let p1 = w1.as_ptr();
    let p2 = w2.as_ptr();
    let p3 = w3.as_ptr();
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` for all five slices.
        unsafe {
            let vx = _mm_loadu_ps(xp.add(i));
            v0 = _mm_add_ps(v0, _mm_mul_ps(vx, _mm_loadu_ps(p0.add(i))));
            v1 = _mm_add_ps(v1, _mm_mul_ps(vx, _mm_loadu_ps(p1.add(i))));
            v2 = _mm_add_ps(v2, _mm_mul_ps(vx, _mm_loadu_ps(p2.add(i))));
            v3 = _mm_add_ps(v3, _mm_mul_ps(vx, _mm_loadu_ps(p3.add(i))));
        }
        i += 4;
    }
    let hsum = |s4| {
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2)))
    };
    let mut a0 = hsum(v0);
    let mut a1 = hsum(v1);
    let mut a2 = hsum(v2);
    let mut a3 = hsum(v3);
    while i < n {
        let xv = x[i];
        a0 += xv * w0[i];
        a1 += xv * w1[i];
        a2 += xv * w2[i];
        a3 += xv * w3[i];
        i += 1;
    }
    [a0, a1, a2, a3]
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
#[target_feature(enable = "neon")]
unsafe fn dot4_neon(x: &[f32], w0: &[f32], w1: &[f32], w2: &[f32], w3: &[f32]) -> [f32; 4] {
    use std::arch::aarch64::{vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32};

    let n = x.len();
    let mut v0 = vdupq_n_f32(0.0);
    let mut v1 = vdupq_n_f32(0.0);
    let mut v2 = vdupq_n_f32(0.0);
    let mut v3 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    let xp = x.as_ptr();
    let p0 = w0.as_ptr();
    let p1 = w1.as_ptr();
    let p2 = w2.as_ptr();
    let p3 = w3.as_ptr();
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` for all five slices.
        unsafe {
            let vx = vld1q_f32(xp.add(i));
            v0 = vfmaq_f32(v0, vx, vld1q_f32(p0.add(i)));
            v1 = vfmaq_f32(v1, vx, vld1q_f32(p1.add(i)));
            v2 = vfmaq_f32(v2, vx, vld1q_f32(p2.add(i)));
            v3 = vfmaq_f32(v3, vx, vld1q_f32(p3.add(i)));
        }
        i += 4;
    }
    let mut a0 = vaddvq_f32(v0);
    let mut a1 = vaddvq_f32(v1);
    let mut a2 = vaddvq_f32(v2);
    let mut a3 = vaddvq_f32(v3);
    while i < n {
        let xv = x[i];
        a0 += xv * w0[i];
        a1 += xv * w1[i];
        a2 += xv * w2[i];
        a3 += xv * w3[i];
        i += 1;
    }
    [a0, a1, a2, a3]
}

#[inline]
fn dispatch_dot4(
    backend: SimdBackend,
    x: &[f32],
    w0: &[f32],
    w1: &[f32],
    w2: &[f32],
    w3: &[f32],
) -> [f32; 4] {
    match backend {
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx2Fma => {
            #[allow(unsafe_code)]
            // SAFETY: `SimdBackend::Avx2Fma` is only constructed when AVX2+FMA are supported.
            unsafe {
                dot4_avx2(x, w0, w1, w2, w3)
            }
        }
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Sse41 => {
            #[allow(unsafe_code)]
            // SAFETY: `SimdBackend::Sse41` is only constructed when SSE4.1 is supported.
            unsafe {
                dot4_sse41(x, w0, w1, w2, w3)
            }
        }
        #[cfg(target_arch = "aarch64")]
        SimdBackend::Neon => {
            #[allow(unsafe_code)]
            // SAFETY: `SimdBackend::Neon` is only constructed when NEON is supported.
            unsafe {
                dot4_neon(x, w0, w1, w2, w3)
            }
        }
        SimdBackend::Scalar => dot4_scalar(x, w0, w1, w2, w3),
    }
}

/// Strided (`stride > 1`) tile kernel for 4 output channels over `t in t0..t0 + tile_len`.
#[allow(clippy::too_many_arguments)]
fn tile_4ch_strided(
    backend: SimdBackend,
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[f32],
    w1: &[f32],
    w2: &[f32],
    w3: &[f32],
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
                let [d0, d1, d2, d3] = dispatch_dot4(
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
                        a0 += w0[w_off] * x;
                        a1 += w1[w_off] * x;
                        a2 += w2[w_off] * x;
                        a3 += w3[w_off] * x;
                        w_off += kernel_size;
                        in_off += t_in;
                    }
                }
            }
        }
        out0[j] = a0 + b0;
        out1[j] = a1 + b1;
        out2[j] = a2 + b2;
        out3[j] = a3 + b3;
    }
}

/// Strided (`stride > 1`) tile kernel for 1 output channel over `t in t0..t0 + tile_len`.
#[allow(clippy::too_many_arguments)]
fn tile_1ch_strided(
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[f32],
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
                    a0 += w0[w_off] * input[in_off];
                    w_off += kernel_size;
                    in_off += t_in;
                }
            }
        }
        *out_val = a0 + b0;
    }
}

// ============================================================================
// Tile dispatchers (split each tile into left boundary, SIMD interior, right boundary)
// ============================================================================

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
#[inline]
fn dispatch_4ch_interior(
    backend: SimdBackend,
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[f32],
    w1: &[f32],
    w2: &[f32],
    w3: &[f32],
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
            // SAFETY: `SimdBackend::Avx2Fma` is only constructed when AVX2+FMA are supported.
            unsafe {
                kernel_4ch_interior_avx2(
                    input,
                    c_in,
                    t_in,
                    w0,
                    w1,
                    w2,
                    w3,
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
            // SAFETY: `SimdBackend::Sse41` is only constructed when SSE4.1 is supported.
            unsafe {
                kernel_4ch_interior_sse41(
                    input,
                    c_in,
                    t_in,
                    w0,
                    w1,
                    w2,
                    w3,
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
            // SAFETY: `SimdBackend::Neon` is only constructed when NEON is supported.
            unsafe {
                kernel_4ch_interior_neon(
                    input,
                    c_in,
                    t_in,
                    w0,
                    w1,
                    w2,
                    w3,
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
            kernel_4ch_interior_scalar(
                input,
                c_in,
                t_in,
                w0,
                w1,
                w2,
                w3,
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
fn dispatch_1ch_interior(
    backend: SimdBackend,
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[f32],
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
            // SAFETY: `SimdBackend::Avx2Fma` is only constructed when AVX2+FMA are supported.
            unsafe {
                kernel_1ch_interior_avx2(
                    input,
                    c_in,
                    t_in,
                    w0,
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
            // SAFETY: `SimdBackend::Sse41` is only constructed when SSE4.1 is supported.
            unsafe {
                kernel_1ch_interior_sse41(
                    input,
                    c_in,
                    t_in,
                    w0,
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
            // SAFETY: `SimdBackend::Neon` is only constructed when NEON is supported.
            unsafe {
                kernel_1ch_interior_neon(
                    input,
                    c_in,
                    t_in,
                    w0,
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
            kernel_1ch_interior_scalar(
                input,
                c_in,
                t_in,
                w0,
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

/// Compute one time tile `[t0, t0 + tile_len)` for 4 output channels (`stride == 1`).
#[allow(clippy::too_many_arguments)]
fn compute_tile_4ch_stride1(
    backend: SimdBackend,
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[f32],
    w1: &[f32],
    w2: &[f32],
    w3: &[f32],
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
        kernel_4ch_boundary(
            input,
            c_in,
            t_in,
            w0,
            w1,
            w2,
            w3,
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
        dispatch_4ch_interior(
            backend,
            input,
            c_in,
            t_in,
            w0,
            w1,
            w2,
            w3,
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
        kernel_4ch_boundary(
            input,
            c_in,
            t_in,
            w0,
            w1,
            w2,
            w3,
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

/// Compute one time tile `[t0, t0 + tile_len)` for 1 output channel (`stride == 1`).
#[allow(clippy::too_many_arguments)]
fn compute_tile_1ch_stride1(
    backend: SimdBackend,
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w0: &[f32],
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
        kernel_1ch_boundary(
            input,
            c_in,
            t_in,
            w0,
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
        dispatch_1ch_interior(
            backend,
            input,
            c_in,
            t_in,
            w0,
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
        kernel_1ch_boundary(
            input,
            c_in,
            t_in,
            w0,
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
unsafe fn compute_all_channels_for_tile(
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
        let w0 = &weight[co * w_stride..(co + 1) * w_stride];
        let w1 = &weight[(co + 1) * w_stride..(co + 2) * w_stride];
        let w2 = &weight[(co + 2) * w_stride..(co + 3) * w_stride];
        let w3 = &weight[(co + 3) * w_stride..(co + 4) * w_stride];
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
            compute_tile_4ch_stride1(
                backend,
                input,
                c_in,
                t_in,
                w0,
                w1,
                w2,
                w3,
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
            tile_4ch_strided(
                backend,
                input,
                c_in,
                t_in,
                w0,
                w1,
                w2,
                w3,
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
        let w0 = &weight[co * w_stride..(co + 1) * w_stride];
        let b0 = bias.map_or(0.0, |b| b[co]);
        // SAFETY: Row `co` is distinct and column range `[t0, t0 + tile_len)` is exclusively owned.
        let out0 =
            unsafe { std::slice::from_raw_parts_mut(base_ptr.add(co * t_out + t0), tile_len) };
        if stride == 1 {
            compute_tile_1ch_stride1(
                backend,
                input,
                c_in,
                t_in,
                w0,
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
            tile_1ch_strided(
                input,
                c_in,
                t_in,
                w0,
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

/// Core `groups == 1` L1-time-tiled multi-channel `conv1d` implementation.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn conv1d_single_group(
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
    let use_par = allow_par && work >= PAR_WORK_THRESHOLD;

    if use_par && num_tiles >= 4 {
        // Long sequence: parallelize across L1-sized time tiles so each thread keeps
        // `[C_in, T_tile]` hot in L1d/L2 across all `C_out` output channels.
        let out_ptr = SyncMutPtr(output.as_mut_ptr());
        (0..num_tiles).into_par_iter().for_each(|tile_idx| {
            let t0 = tile_idx * T_TILE;
            let tile_len = (t_out - t0).min(T_TILE);
            #[allow(unsafe_code)]
            // SAFETY: Each `tile_idx` owns a strictly disjoint column range `[t0, t0 + tile_len)`.
            unsafe {
                compute_all_channels_for_tile(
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
        // Short sequence with many output channels: parallelize across 4-channel output blocks
        // while still tiling `T` in `T_TILE` strips inside each block.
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
                    let w0 = &weight[co_base * w_stride..(co_base + 1) * w_stride];
                    let w1 = &weight[(co_base + 1) * w_stride..(co_base + 2) * w_stride];
                    let w2 = &weight[(co_base + 2) * w_stride..(co_base + 3) * w_stride];
                    let w3 = &weight[(co_base + 3) * w_stride..(co_base + 4) * w_stride];
                    let (b0, b1, b2, b3) = match bias {
                        Some(b) => (b[co_base], b[co_base + 1], b[co_base + 2], b[co_base + 3]),
                        None => (0.0, 0.0, 0.0, 0.0),
                    };
                    for tile_idx in 0..num_tiles {
                        let t0 = tile_idx * T_TILE;
                        let tile_len = (t_out - t0).min(T_TILE);
                        let t1 = t0 + tile_len;
                        if stride == 1 {
                            compute_tile_4ch_stride1(
                                backend,
                                input,
                                c_in,
                                t_in,
                                w0,
                                w1,
                                w2,
                                w3,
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
                            tile_4ch_strided(
                                backend,
                                input,
                                c_in,
                                t_in,
                                w0,
                                w1,
                                w2,
                                w3,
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
                        let w0 = &weight[co * w_stride..(co + 1) * w_stride];
                        let b0 = bias.map_or(0.0, |b| b[co]);
                        for tile_idx in 0..num_tiles {
                            let t0 = tile_idx * T_TILE;
                            let tile_len = (t_out - t0).min(T_TILE);
                            let t1 = t0 + tile_len;
                            if stride == 1 {
                                compute_tile_1ch_stride1(
                                    backend,
                                    input,
                                    c_in,
                                    t_in,
                                    w0,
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
                                tile_1ch_strided(
                                    input,
                                    c_in,
                                    t_in,
                                    w0,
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
        // Sequential L1-time-tiled pass: outer loop over time tiles, inner loop over 4-ch blocks.
        let out_ptr = SyncMutPtr(output.as_mut_ptr());
        for tile_idx in 0..num_tiles {
            let t0 = tile_idx * T_TILE;
            let tile_len = (t_out - t0).min(T_TILE);
            #[allow(unsafe_code)]
            // SAFETY: Single-threaded loop; `[t0, t0 + tile_len)` is in-bounds and uniquely accessed.
            unsafe {
                compute_all_channels_for_tile(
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

/// L1-time-tiled multi-channel `conv1d` supporting `groups >= 1`, using an explicit SIMD backend.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv1d_grouped_into_with_backend(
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
        conv1d_single_group(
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

    if total_work >= PAR_WORK_THRESHOLD && groups >= 4 {
        output
            .par_chunks_mut(out_g_stride)
            .enumerate()
            .for_each(|(g, out_g)| {
                let in_g = &input[g * in_g_stride..(g + 1) * in_g_stride];
                let w_g = &weight[g * w_g_stride..(g + 1) * w_g_stride];
                let b_g = bias.map(|b| &b[g * c_out_g..(g + 1) * c_out_g]);
                conv1d_single_group(
                    backend,
                    in_g,
                    c_in_g,
                    t_in,
                    w_g,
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
            let w_g = &weight[g * w_g_stride..(g + 1) * w_g_stride];
            let b_g = bias.map(|b| &b[g * c_out_g..(g + 1) * c_out_g]);
            conv1d_single_group(
                backend,
                in_g,
                c_in_g,
                t_in,
                w_g,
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

/// Runtime-dispatched L1-time-tiled multi-channel `conv1d` (`groups == 1`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv1d_into(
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
    conv1d_grouped_into_with_backend(
        SimdBackend::detect(),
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
        1,
        output,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    fn conv1d_reference(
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
        groups: usize,
    ) -> (Vec<f32>, usize) {
        let t_out = conv1d_out_len(t_in, kernel_size, stride, padding, dilation);
        let c_in_g = c_in / groups;
        let c_out_g = c_out / groups;
        let mut out = vec![0.0f32; c_out * t_out];
        for g in 0..groups {
            for co_local in 0..c_out_g {
                let co = g * c_out_g + co_local;
                let b = bias.map_or(0.0, |bv| bv[co]);
                for t in 0..t_out {
                    let mut acc = b;
                    for ci_local in 0..c_in_g {
                        let ci = g * c_in_g + ci_local;
                        for k in 0..kernel_size {
                            let ti = (t * stride + k * dilation) as isize - padding as isize;
                            if ti >= 0 && (ti as usize) < t_in {
                                let w_idx = (co * c_in_g + ci_local) * kernel_size + k;
                                acc += weight[w_idx] * input[ci * t_in + ti as usize];
                            }
                        }
                    }
                    out[co * t_out + t] = acc;
                }
            }
        }
        (out, t_out)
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

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[allow(clippy::too_many_arguments)]
    fn assert_all_backends_match(
        c_in: usize,
        c_out: usize,
        t_in: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
        with_bias: bool,
    ) {
        let c_in_g = c_in / groups;
        let input: Vec<f32> = (0..c_in * t_in)
            .map(|i| ((i as f32) * 0.137).sin() * 0.8)
            .collect();
        let weight: Vec<f32> = (0..c_out * c_in_g * kernel_size)
            .map(|i| ((i as f32) * 0.211).cos() * 0.25)
            .collect();
        let bias_vec: Vec<f32> = (0..c_out)
            .map(|i| ((i as f32) * 0.31 - 0.5).sin() * 0.4)
            .collect();
        let bias = with_bias.then_some(bias_vec.as_slice());

        let (expected, exp_t_out) = conv1d_reference(
            &input,
            c_in,
            t_in,
            &weight,
            bias,
            c_out,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
        );

        let mut scalar_out = Vec::new();
        for backend in available_backends() {
            let mut got = vec![-999.0f32; c_out * exp_t_out];
            let got_t_out = conv1d_grouped_into_with_backend(
                backend,
                &input,
                c_in,
                t_in,
                &weight,
                bias,
                c_out,
                kernel_size,
                stride,
                padding,
                dilation,
                groups,
                &mut got,
            );
            assert_eq!(got_t_out, exp_t_out);
            let err_ref = max_abs_diff(&got, &expected);
            assert!(
                err_ref < 1e-4,
                "backend={backend:?} mismatch vs ref (c_in={c_in}, c_out={c_out}, t_in={t_in}, k={kernel_size}, s={stride}, p={padding}, d={dilation}, g={groups}, bias={with_bias}): max_err={err_ref}"
            );
            if backend == SimdBackend::Scalar {
                scalar_out = got;
            } else {
                let err_scalar = max_abs_diff(&got, &scalar_out);
                assert!(
                    err_scalar < 1e-4,
                    "backend={backend:?} mismatch vs scalar (c_in={c_in}, c_out={c_out}, t_in={t_in}, k={kernel_size}, s={stride}, p={padding}, d={dilation}, g={groups}, bias={with_bias}): max_err={err_scalar}"
                );
            }
        }
    }

    #[test]
    fn conv1d_simd_odd_and_even_channels_and_lengths() {
        // Odd/even channel counts (including <4 and non-multiples of 4) and
        // odd/even lengths spanning sub-SIMD, single-tile, and multi-tile edges.
        #[cfg(not(miri))]
        let shapes = [
            (1, 1, 7, 3, 1, 1, 1),
            (3, 2, 15, 3, 1, 1, 1),
            (5, 3, 16, 3, 1, 1, 1),
            (7, 5, 17, 3, 1, 1, 1),
            (9, 13, 33, 5, 1, 2, 1),
            (16, 22, 255, 7, 1, 3, 1),
            (16, 22, 256, 7, 1, 3, 1),
            (16, 22, 257, 7, 1, 3, 1),
            (17, 19, 513, 3, 1, 1, 1),
            (12, 11, 25, 1, 1, 0, 1), // pointwise k=1, pad=0
        ];
        #[cfg(miri)]
        let shapes = [
            (1, 1, 7, 3, 1, 1, 1),
            (3, 2, 15, 3, 1, 1, 1),
            (5, 3, 16, 3, 1, 1, 1),
            (7, 5, 17, 3, 1, 1, 1),
            (9, 13, 33, 5, 1, 2, 1),
            (5, 7, 260, 3, 1, 1, 1),
            (12, 11, 25, 1, 1, 0, 1),
        ];
        for (c_in, c_out, t_in, k, s, p, d) in shapes {
            assert_all_backends_match(c_in, c_out, t_in, k, s, p, d, 1, true);
            assert_all_backends_match(c_in, c_out, t_in, k, s, p, d, 1, false);
        }
    }

    #[test]
    fn conv1d_simd_dilation_padding_and_stride() {
        let cases = [
            // Dilated generator-style convolutions (k=3, 7, 11; d=1, 3, 5)
            (12, 12, 31, 3, 1, 3, 3),
            (12, 15, 65, 7, 1, 9, 3),
            (10, 14, 130, 11, 1, 25, 5),
            // Heavy padding / short sequence where every frame is a boundary frame
            (5, 7, 6, 7, 1, 12, 3),
            (4, 6, 4, 3, 1, 0, 1),
            // Stride > 1 (noise_convs style and dilated strided)
            (10, 12, 64, 8, 4, 2, 1),
            (9, 11, 53, 5, 2, 2, 1),
            (8, 13, 55, 3, 3, 2, 2),
            (6, 5, 300, 4, 2, 1, 1),
        ];
        for (c_in, c_out, t_in, k, s, p, d) in cases {
            assert_all_backends_match(c_in, c_out, t_in, k, s, p, d, 1, true);
            assert_all_backends_match(c_in, c_out, t_in, k, s, p, d, 1, false);
        }
    }

    #[test]
    fn conv1d_simd_grouped_and_depthwise() {
        let cases = [
            // groups == 2 (odd & even per-group channels)
            (6, 10, 45, 3, 1, 1, 1, 2),
            (8, 12, 270, 5, 1, 2, 1, 2),
            // groups == 4 (parallel group path)
            (16, 20, 300, 3, 1, 1, 1, 4),
            (12, 16, 80, 5, 2, 2, 1, 4),
            // depthwise (groups == c_in == c_out)
            (9, 9, 67, 3, 1, 1, 1, 9),
            (16, 16, 520, 7, 1, 9, 3, 16),
        ];
        for (c_in, c_out, t_in, k, s, p, d, g) in cases {
            assert_all_backends_match(c_in, c_out, t_in, k, s, p, d, g, true);
            assert_all_backends_match(c_in, c_out, t_in, k, s, p, d, g, false);
        }
    }

    #[test]
    fn conv1d_simd_parallel_tile_and_parallel_channel_paths() {
        // Case 1: num_tiles >= 4 (triggers parallel-over-tiles path, T_out = 1050 > 4*256)
        assert_all_backends_match(16, 22, 1050, 3, 1, 1, 1, 1, true);
        assert_all_backends_match(16, 22, 1050, 7, 1, 9, 3, 1, false);
        // Case 2: num_tiles < 4 && c_out >= 8 && work >= 32768 (triggers parallel-over-channels path)
        assert_all_backends_match(32, 34, 60, 3, 1, 1, 1, 1, true);
        assert_all_backends_match(32, 33, 60, 5, 2, 2, 1, 1, false);
    }
}
