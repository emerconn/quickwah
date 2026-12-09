//! Runtime-dispatched 4x8 register-tiled FP32 GEMM and channel-first `LayerNorm`
//! SIMD kernels (`AVX2+FMA`, `SSE4.1`, `ARM64 NEON`, scalar fallback) for `tts-engine`.

#![allow(
    clippy::cast_possible_wrap,
    clippy::many_single_char_names,
    clippy::similar_names
)]

use rayon::prelude::*;

/// K-dimension blocking factor for L1-resident `KC x 8` weight panels (8 KB on stack).
const KC: usize = 256;

/// Minimum multiply-add count to enable Rayon parallelism in `linear_batch`.
const PAR_OPS_THRESHOLD: usize = 65_536;

/// Minimum batch rows `M` to split across Rayon threads (at least two 4-row micro-tiles).
const PAR_MIN_ROWS: usize = 8;

/// Timestep tile size for zero-allocation channel-first `LayerNorm` stack buffers.
const LN_TB: usize = 64;

// ============================================================================
// Runtime SIMD dispatch tag
// ============================================================================

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SimdKind {
    #[cfg(target_arch = "x86_64")]
    Avx2Fma,
    #[cfg(target_arch = "x86_64")]
    Sse41,
    #[cfg(target_arch = "aarch64")]
    Neon,
    Scalar,
}

#[inline]
fn detect_simd() -> SimdKind {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return SimdKind::Avx2Fma;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            return SimdKind::Sse41;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return SimdKind::Neon;
        }
    }
    SimdKind::Scalar
}

// ============================================================================
// B-panel packing: W[col..col+ncols, k0..k0+kc] -> b_pack[kc, 8]
// ============================================================================

#[inline]
fn pack_b_panel_scalar(
    w: &[f32],
    k: usize,
    col: usize,
    ncols: usize,
    k0: usize,
    kc: usize,
    b_pack: &mut [f32],
) {
    if ncols == 8 {
        let r0 = &w[col * k + k0..];
        let r1 = &w[(col + 1) * k + k0..];
        let r2 = &w[(col + 2) * k + k0..];
        let r3 = &w[(col + 3) * k + k0..];
        let r4 = &w[(col + 4) * k + k0..];
        let r5 = &w[(col + 5) * k + k0..];
        let r6 = &w[(col + 6) * k + k0..];
        let r7 = &w[(col + 7) * k + k0..];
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
                b_pack[base + j] = w[(col + j) * k + k0 + p];
            }
            for j in ncols..8 {
                b_pack[base + j] = 0.0;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx2")]
unsafe fn pack_b_panel_avx2(
    w: &[f32],
    k: usize,
    col: usize,
    ncols: usize,
    k0: usize,
    kc: usize,
    b_pack: &mut [f32],
) {
    use std::arch::x86_64::{
        _mm256_loadu_ps, _mm256_permute2f128_ps, _mm256_shuffle_ps, _mm256_storeu_ps,
        _mm256_unpackhi_ps, _mm256_unpacklo_ps,
    };

    if ncols != 8 {
        pack_b_panel_scalar(w, k, col, ncols, k0, kc, b_pack);
        return;
    }

    let w_ptr = w.as_ptr();
    let dst_ptr = b_pack.as_mut_ptr();
    let mut p = 0usize;

    // 8x8 in-register transpose: 8 contiguous rows of W -> 8 contiguous rows of b_pack[p..p+8, 0..8]
    while p + 8 <= kc {
        // SAFETY: ncols == 8 and p + 8 <= kc guarantee all 8 rows have >= 8 elements at k0 + p,
        // and b_pack has length >= kc * 8.
        unsafe {
            let r0 = _mm256_loadu_ps(w_ptr.add(col * k + k0 + p));
            let r1 = _mm256_loadu_ps(w_ptr.add((col + 1) * k + k0 + p));
            let r2 = _mm256_loadu_ps(w_ptr.add((col + 2) * k + k0 + p));
            let r3 = _mm256_loadu_ps(w_ptr.add((col + 3) * k + k0 + p));
            let r4 = _mm256_loadu_ps(w_ptr.add((col + 4) * k + k0 + p));
            let r5 = _mm256_loadu_ps(w_ptr.add((col + 5) * k + k0 + p));
            let r6 = _mm256_loadu_ps(w_ptr.add((col + 6) * k + k0 + p));
            let r7 = _mm256_loadu_ps(w_ptr.add((col + 7) * k + k0 + p));

            let t0 = _mm256_unpacklo_ps(r0, r1);
            let t1 = _mm256_unpackhi_ps(r0, r1);
            let t2 = _mm256_unpacklo_ps(r2, r3);
            let t3 = _mm256_unpackhi_ps(r2, r3);
            let t4 = _mm256_unpacklo_ps(r4, r5);
            let t5 = _mm256_unpackhi_ps(r4, r5);
            let t6 = _mm256_unpacklo_ps(r6, r7);
            let t7 = _mm256_unpackhi_ps(r6, r7);

            let s0 = _mm256_shuffle_ps::<0x44>(t0, t2);
            let s1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
            let s2 = _mm256_shuffle_ps::<0x44>(t1, t3);
            let s3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
            let s4 = _mm256_shuffle_ps::<0x44>(t4, t6);
            let s5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
            let s6 = _mm256_shuffle_ps::<0x44>(t5, t7);
            let s7 = _mm256_shuffle_ps::<0xEE>(t5, t7);

            let o0 = _mm256_permute2f128_ps::<0x20>(s0, s4);
            let o1 = _mm256_permute2f128_ps::<0x20>(s1, s5);
            let o2 = _mm256_permute2f128_ps::<0x20>(s2, s6);
            let o3 = _mm256_permute2f128_ps::<0x20>(s3, s7);
            let o4 = _mm256_permute2f128_ps::<0x31>(s0, s4);
            let o5 = _mm256_permute2f128_ps::<0x31>(s1, s5);
            let o6 = _mm256_permute2f128_ps::<0x31>(s2, s6);
            let o7 = _mm256_permute2f128_ps::<0x31>(s3, s7);

            _mm256_storeu_ps(dst_ptr.add(p * 8), o0);
            _mm256_storeu_ps(dst_ptr.add((p + 1) * 8), o1);
            _mm256_storeu_ps(dst_ptr.add((p + 2) * 8), o2);
            _mm256_storeu_ps(dst_ptr.add((p + 3) * 8), o3);
            _mm256_storeu_ps(dst_ptr.add((p + 4) * 8), o4);
            _mm256_storeu_ps(dst_ptr.add((p + 5) * 8), o5);
            _mm256_storeu_ps(dst_ptr.add((p + 6) * 8), o6);
            _mm256_storeu_ps(dst_ptr.add((p + 7) * 8), o7);
        }
        p += 8;
    }

    while p < kc {
        let base = p * 8;
        for j in 0..8 {
            b_pack[base + j] = w[(col + j) * k + k0 + p];
        }
        p += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "sse4.1")]
unsafe fn pack_b_panel_sse41(
    w: &[f32],
    k: usize,
    col: usize,
    ncols: usize,
    k0: usize,
    kc: usize,
    b_pack: &mut [f32],
) {
    use std::arch::x86_64::{
        _mm_loadu_ps, _mm_movehl_ps, _mm_movelh_ps, _mm_storeu_ps, _mm_unpackhi_ps, _mm_unpacklo_ps,
    };

    if ncols != 8 {
        pack_b_panel_scalar(w, k, col, ncols, k0, kc, b_pack);
        return;
    }

    let w_ptr = w.as_ptr();
    let dst_ptr = b_pack.as_mut_ptr();
    let mut p = 0usize;

    while p + 4 <= kc {
        // SAFETY: ncols == 8 and p + 4 <= kc guarantee valid reads/writes.
        unsafe {
            // Lower 4 columns (col..col+4)
            let r0 = _mm_loadu_ps(w_ptr.add(col * k + k0 + p));
            let r1 = _mm_loadu_ps(w_ptr.add((col + 1) * k + k0 + p));
            let r2 = _mm_loadu_ps(w_ptr.add((col + 2) * k + k0 + p));
            let r3 = _mm_loadu_ps(w_ptr.add((col + 3) * k + k0 + p));

            let t0 = _mm_unpacklo_ps(r0, r1);
            let t1 = _mm_unpacklo_ps(r2, r3);
            let t2 = _mm_unpackhi_ps(r0, r1);
            let t3 = _mm_unpackhi_ps(r2, r3);

            _mm_storeu_ps(dst_ptr.add(p * 8), _mm_movelh_ps(t0, t1));
            _mm_storeu_ps(dst_ptr.add((p + 1) * 8), _mm_movehl_ps(t1, t0));
            _mm_storeu_ps(dst_ptr.add((p + 2) * 8), _mm_movelh_ps(t2, t3));
            _mm_storeu_ps(dst_ptr.add((p + 3) * 8), _mm_movehl_ps(t3, t2));

            // Upper 4 columns (col+4..col+8)
            let r4 = _mm_loadu_ps(w_ptr.add((col + 4) * k + k0 + p));
            let r5 = _mm_loadu_ps(w_ptr.add((col + 5) * k + k0 + p));
            let r6 = _mm_loadu_ps(w_ptr.add((col + 6) * k + k0 + p));
            let r7 = _mm_loadu_ps(w_ptr.add((col + 7) * k + k0 + p));

            let t4 = _mm_unpacklo_ps(r4, r5);
            let t5 = _mm_unpacklo_ps(r6, r7);
            let t6 = _mm_unpackhi_ps(r4, r5);
            let t7 = _mm_unpackhi_ps(r6, r7);

            _mm_storeu_ps(dst_ptr.add(p * 8 + 4), _mm_movelh_ps(t4, t5));
            _mm_storeu_ps(dst_ptr.add((p + 1) * 8 + 4), _mm_movehl_ps(t5, t4));
            _mm_storeu_ps(dst_ptr.add((p + 2) * 8 + 4), _mm_movelh_ps(t6, t7));
            _mm_storeu_ps(dst_ptr.add((p + 3) * 8 + 4), _mm_movehl_ps(t7, t6));
        }
        p += 4;
    }

    while p < kc {
        let base = p * 8;
        for j in 0..8 {
            b_pack[base + j] = w[(col + j) * k + k0 + p];
        }
        p += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
#[target_feature(enable = "neon")]
unsafe fn pack_b_panel_neon(
    w: &[f32],
    k: usize,
    col: usize,
    ncols: usize,
    k0: usize,
    kc: usize,
    b_pack: &mut [f32],
) {
    use std::arch::aarch64::{
        vcombine_f32, vget_high_f32, vget_low_f32, vld1q_f32, vst1q_f32, vtrn1q_f32, vtrn2q_f32,
    };

    if ncols != 8 {
        pack_b_panel_scalar(w, k, col, ncols, k0, kc, b_pack);
        return;
    }

    let w_ptr = w.as_ptr();
    let dst_ptr = b_pack.as_mut_ptr();
    let mut p = 0usize;

    while p + 4 <= kc {
        // SAFETY: ncols == 8 and p + 4 <= kc guarantee valid reads/writes.
        unsafe {
            // Lower 4 columns
            let r0 = vld1q_f32(w_ptr.add(col * k + k0 + p));
            let r1 = vld1q_f32(w_ptr.add((col + 1) * k + k0 + p));
            let r2 = vld1q_f32(w_ptr.add((col + 2) * k + k0 + p));
            let r3 = vld1q_f32(w_ptr.add((col + 3) * k + k0 + p));

            let t0 = vtrn1q_f32(r0, r1);
            let t1 = vtrn2q_f32(r0, r1);
            let t2 = vtrn1q_f32(r2, r3);
            let t3 = vtrn2q_f32(r2, r3);

            vst1q_f32(
                dst_ptr.add(p * 8),
                vcombine_f32(vget_low_f32(t0), vget_low_f32(t2)),
            );
            vst1q_f32(
                dst_ptr.add((p + 1) * 8),
                vcombine_f32(vget_low_f32(t1), vget_low_f32(t3)),
            );
            vst1q_f32(
                dst_ptr.add((p + 2) * 8),
                vcombine_f32(vget_high_f32(t0), vget_high_f32(t2)),
            );
            vst1q_f32(
                dst_ptr.add((p + 3) * 8),
                vcombine_f32(vget_high_f32(t1), vget_high_f32(t3)),
            );

            // Upper 4 columns
            let r4 = vld1q_f32(w_ptr.add((col + 4) * k + k0 + p));
            let r5 = vld1q_f32(w_ptr.add((col + 5) * k + k0 + p));
            let r6 = vld1q_f32(w_ptr.add((col + 6) * k + k0 + p));
            let r7 = vld1q_f32(w_ptr.add((col + 7) * k + k0 + p));

            let t4 = vtrn1q_f32(r4, r5);
            let t5 = vtrn2q_f32(r4, r5);
            let t6 = vtrn1q_f32(r6, r7);
            let t7 = vtrn2q_f32(r6, r7);

            vst1q_f32(
                dst_ptr.add(p * 8 + 4),
                vcombine_f32(vget_low_f32(t4), vget_low_f32(t6)),
            );
            vst1q_f32(
                dst_ptr.add((p + 1) * 8 + 4),
                vcombine_f32(vget_low_f32(t5), vget_low_f32(t7)),
            );
            vst1q_f32(
                dst_ptr.add((p + 2) * 8 + 4),
                vcombine_f32(vget_high_f32(t4), vget_high_f32(t6)),
            );
            vst1q_f32(
                dst_ptr.add((p + 3) * 8 + 4),
                vcombine_f32(vget_high_f32(t5), vget_high_f32(t7)),
            );
        }
        p += 4;
    }

    while p < kc {
        let base = p * 8;
        for j in 0..8 {
            b_pack[base + j] = w[(col + j) * k + k0 + p];
        }
        p += 1;
    }
}

// ============================================================================
// 4x8 Register-Tiled FP32 GEMM Block Kernels
// ============================================================================

/// Scalar 4x8 register-tiled FP32 GEMM on a row block `a[rows, k] * w[n, k]^T + bias[n]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_block_scalar(
    a: &[f32],
    rows: usize,
    k: usize,
    w: &[f32],
    n: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let mut b_pack = [0.0f32; KC * 8];

    for k0 in (0..k).step_by(KC) {
        let kc = (k - k0).min(KC);
        let first_k = k0 == 0;
        let last_k = k0 + kc == k;

        for col in (0..n).step_by(8) {
            let ncols = (n - col).min(8);
            pack_b_panel_scalar(w, k, col, ncols, k0, kc, &mut b_pack);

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
                        let bv = bp[j];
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
                    if last_k && let Some(b) = bias {
                        for j in 0..ncols {
                            acc_row[j] += b[col + j];
                        }
                    }
                    out_row.copy_from_slice(&acc_row[..ncols]);
                }
                r += 4;
            }

            // Remainder rows (1..3)
            while r < rows {
                let mut acc = [0.0f32; 8];

                let ar = &a[r * k + k0..];
                for p in 0..kc {
                    let bp = &b_pack[p * 8..p * 8 + 8];
                    let av = ar[p];
                    for j in 0..8 {
                        acc[j] += av * bp[j];
                    }
                }

                let out_row = &mut out[r * n + col..r * n + col + ncols];
                if !first_k {
                    for j in 0..ncols {
                        acc[j] += out_row[j];
                    }
                }
                if last_k && let Some(b) = bias {
                    for j in 0..ncols {
                        acc[j] += b[col + j];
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
pub(crate) unsafe fn gemm_block_avx2(
    a: &[f32],
    rows: usize,
    k: usize,
    w: &[f32],
    n: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_storeu_ps,
    };

    let mut b_pack = [0.0f32; KC * 8];
    let a_ptr = a.as_ptr();
    let out_ptr = out.as_mut_ptr();

    for k0 in (0..k).step_by(KC) {
        let kc = (k - k0).min(KC);
        let first_k = k0 == 0;
        let last_k = k0 + kc == k;

        for col in (0..n).step_by(8) {
            let ncols = (n - col).min(8);
            // SAFETY: AVX2 verified by caller's target_feature.
            unsafe {
                pack_b_panel_avx2(w, k, col, ncols, k0, kc, &mut b_pack);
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

                    // Pairwise 16-step sub-blocks (2-way x 8 terms) keep FP32 accumulation error
                    // low while keeping `out` in registers for the full KC panel.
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
                            let b0 = _mm256_loadu_ps(bp_ptr.add(p * 8));
                            s0 = _mm256_fmadd_ps(_mm256_set1_ps(*a0.add(p)), b0, s0);
                            s1 = _mm256_fmadd_ps(_mm256_set1_ps(*a1.add(p)), b0, s1);
                            s2 = _mm256_fmadd_ps(_mm256_set1_ps(*a2.add(p)), b0, s2);
                            s3 = _mm256_fmadd_ps(_mm256_set1_ps(*a3.add(p)), b0, s3);

                            let b1 = _mm256_loadu_ps(bp_ptr.add((p + 1) * 8));
                            d0 = _mm256_fmadd_ps(_mm256_set1_ps(*a0.add(p + 1)), b1, d0);
                            d1 = _mm256_fmadd_ps(_mm256_set1_ps(*a1.add(p + 1)), b1, d1);
                            d2 = _mm256_fmadd_ps(_mm256_set1_ps(*a2.add(p + 1)), b1, d2);
                            d3 = _mm256_fmadd_ps(_mm256_set1_ps(*a3.add(p + 1)), b1, d3);

                            let b2 = _mm256_loadu_ps(bp_ptr.add((p + 2) * 8));
                            s0 = _mm256_fmadd_ps(_mm256_set1_ps(*a0.add(p + 2)), b2, s0);
                            s1 = _mm256_fmadd_ps(_mm256_set1_ps(*a1.add(p + 2)), b2, s1);
                            s2 = _mm256_fmadd_ps(_mm256_set1_ps(*a2.add(p + 2)), b2, s2);
                            s3 = _mm256_fmadd_ps(_mm256_set1_ps(*a3.add(p + 2)), b2, s3);

                            let b3 = _mm256_loadu_ps(bp_ptr.add((p + 3) * 8));
                            d0 = _mm256_fmadd_ps(_mm256_set1_ps(*a0.add(p + 3)), b3, d0);
                            d1 = _mm256_fmadd_ps(_mm256_set1_ps(*a1.add(p + 3)), b3, d1);
                            d2 = _mm256_fmadd_ps(_mm256_set1_ps(*a2.add(p + 3)), b3, d2);
                            d3 = _mm256_fmadd_ps(_mm256_set1_ps(*a3.add(p + 3)), b3, d3);

                            p += 4;
                        }
                        while p < p_end {
                            let bv = _mm256_loadu_ps(bp_ptr.add(p * 8));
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
                        if last_k && let Some(b) = bias {
                            let vb = _mm256_loadu_ps(b.as_ptr().add(col));
                            c0 = _mm256_add_ps(c0, vb);
                            c1 = _mm256_add_ps(c1, vb);
                            c2 = _mm256_add_ps(c2, vb);
                            c3 = _mm256_add_ps(c3, vb);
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
                            if last_k && let Some(b) = bias {
                                for j in 0..ncols {
                                    row_tmp[j] += b[col + j];
                                }
                            }
                            out_row.copy_from_slice(&row_tmp[..ncols]);
                        }
                    }
                }
                r += 4;
            }

            // Remainder rows (1..3)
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
                                _mm256_loadu_ps(bp_ptr.add(p * 8)),
                                s,
                            );
                            d = _mm256_fmadd_ps(
                                _mm256_set1_ps(*ar.add(p + 1)),
                                _mm256_loadu_ps(bp_ptr.add((p + 1) * 8)),
                                d,
                            );
                            s = _mm256_fmadd_ps(
                                _mm256_set1_ps(*ar.add(p + 2)),
                                _mm256_loadu_ps(bp_ptr.add((p + 2) * 8)),
                                s,
                            );
                            d = _mm256_fmadd_ps(
                                _mm256_set1_ps(*ar.add(p + 3)),
                                _mm256_loadu_ps(bp_ptr.add((p + 3) * 8)),
                                d,
                            );
                            p += 4;
                        }
                        while p < p_end {
                            s = _mm256_fmadd_ps(
                                _mm256_set1_ps(*ar.add(p)),
                                _mm256_loadu_ps(bp_ptr.add(p * 8)),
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
                        if last_k && let Some(b) = bias {
                            c = _mm256_add_ps(c, _mm256_loadu_ps(b.as_ptr().add(col)));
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
                        if last_k && let Some(b) = bias {
                            for j in 0..ncols {
                                tmp[j] += b[col + j];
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
pub(crate) unsafe fn gemm_block_sse41(
    a: &[f32],
    rows: usize,
    k: usize,
    w: &[f32],
    n: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_loadu_ps, _mm_mul_ps, _mm_set1_ps, _mm_setzero_ps, _mm_storeu_ps,
    };

    let mut b_pack = [0.0f32; KC * 8];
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
                pack_b_panel_sse41(w, k, col, ncols, k0, kc, &mut b_pack);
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
                        let b_lo = _mm_loadu_ps(bp_ptr.add(p * 8));
                        let b_hi = _mm_loadu_ps(bp_ptr.add(p * 8 + 4));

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
                        if last_k && let Some(b) = bias {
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
                        if last_k && let Some(b) = bias {
                            for row_tmp in &mut tmp {
                                for j in 0..ncols {
                                    row_tmp[j] += b[col + j];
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

            // Remainder rows (1..3)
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
                        let va = _mm_set1_ps(*ar.add(p));
                        c_lo = _mm_add_ps(c_lo, _mm_mul_ps(va, _mm_loadu_ps(bp_ptr.add(p * 8))));
                        c_hi =
                            _mm_add_ps(c_hi, _mm_mul_ps(va, _mm_loadu_ps(bp_ptr.add(p * 8 + 4))));
                    }

                    if ncols == 8 {
                        if last_k && let Some(b) = bias {
                            c_lo = _mm_add_ps(c_lo, _mm_loadu_ps(b.as_ptr().add(col)));
                            c_hi = _mm_add_ps(c_hi, _mm_loadu_ps(b.as_ptr().add(col + 4)));
                        }
                        _mm_storeu_ps(out_ptr.add(r * n + col), c_lo);
                        _mm_storeu_ps(out_ptr.add(r * n + col + 4), c_hi);
                    } else {
                        let mut tmp = [0.0f32; 8];
                        _mm_storeu_ps(tmp.as_mut_ptr(), c_lo);
                        _mm_storeu_ps(tmp.as_mut_ptr().add(4), c_hi);
                        if last_k && let Some(b) = bias {
                            for j in 0..ncols {
                                tmp[j] += b[col + j];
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
pub(crate) unsafe fn gemm_block_neon(
    a: &[f32],
    rows: usize,
    k: usize,
    w: &[f32],
    n: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    use std::arch::aarch64::{
        vaddq_f32, vdupq_n_f32, vfmaq_f32, vfmaq_laneq_f32, vld1q_f32, vst1q_f32,
    };

    let mut b_pack = [0.0f32; KC * 8];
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
                pack_b_panel_neon(w, k, col, ncols, k0, kc, &mut b_pack);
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
                                let b_lo = vld1q_f32(bp_ptr.add((p + $off) * 8));
                                let b_hi = vld1q_f32(bp_ptr.add((p + $off) * 8 + 4));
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
                        let b_lo = vld1q_f32(bp_ptr.add(p * 8));
                        let b_hi = vld1q_f32(bp_ptr.add(p * 8 + 4));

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
                        if last_k && let Some(b) = bias {
                            let blo = vld1q_f32(b.as_ptr().add(col));
                            let bhi = vld1q_f32(b.as_ptr().add(col + 4));
                            c0_lo = vaddq_f32(c0_lo, blo);
                            c0_hi = vaddq_f32(c0_hi, bhi);
                            c1_lo = vaddq_f32(c1_lo, blo);
                            c1_hi = vaddq_f32(c1_hi, bhi);
                            c2_lo = vaddq_f32(c2_lo, blo);
                            c2_hi = vaddq_f32(c2_hi, bhi);
                            c3_lo = vaddq_f32(c3_lo, blo);
                            c3_hi = vaddq_f32(c3_hi, bhi);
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
                        if last_k && let Some(b) = bias {
                            for row_tmp in &mut tmp {
                                for j in 0..ncols {
                                    row_tmp[j] += b[col + j];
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

            // Remainder rows (1..3)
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
                        c_lo = vfmaq_laneq_f32::<0>(c_lo, vld1q_f32(bp_ptr.add(p * 8)), va);
                        c_hi = vfmaq_laneq_f32::<0>(c_hi, vld1q_f32(bp_ptr.add(p * 8 + 4)), va);
                        c_lo = vfmaq_laneq_f32::<1>(c_lo, vld1q_f32(bp_ptr.add((p + 1) * 8)), va);
                        c_hi =
                            vfmaq_laneq_f32::<1>(c_hi, vld1q_f32(bp_ptr.add((p + 1) * 8 + 4)), va);
                        c_lo = vfmaq_laneq_f32::<2>(c_lo, vld1q_f32(bp_ptr.add((p + 2) * 8)), va);
                        c_hi =
                            vfmaq_laneq_f32::<2>(c_hi, vld1q_f32(bp_ptr.add((p + 2) * 8 + 4)), va);
                        c_lo = vfmaq_laneq_f32::<3>(c_lo, vld1q_f32(bp_ptr.add((p + 3) * 8)), va);
                        c_hi =
                            vfmaq_laneq_f32::<3>(c_hi, vld1q_f32(bp_ptr.add((p + 3) * 8 + 4)), va);
                        p += 4;
                    }
                    while p < kc {
                        let va = vdupq_n_f32(*ar.add(p));
                        c_lo = vfmaq_f32(c_lo, vld1q_f32(bp_ptr.add(p * 8)), va);
                        c_hi = vfmaq_f32(c_hi, vld1q_f32(bp_ptr.add(p * 8 + 4)), va);
                        p += 1;
                    }

                    if ncols == 8 {
                        if last_k && let Some(b) = bias {
                            c_lo = vaddq_f32(c_lo, vld1q_f32(b.as_ptr().add(col)));
                            c_hi = vaddq_f32(c_hi, vld1q_f32(b.as_ptr().add(col + 4)));
                        }
                        vst1q_f32(out_ptr.add(r * n + col), c_lo);
                        vst1q_f32(out_ptr.add(r * n + col + 4), c_hi);
                    } else {
                        let mut tmp = [0.0f32; 8];
                        vst1q_f32(tmp.as_mut_ptr(), c_lo);
                        vst1q_f32(tmp.as_mut_ptr().add(4), c_hi);
                        if last_k && let Some(b) = bias {
                            for j in 0..ncols {
                                tmp[j] += b[col + j];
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
fn dispatch_gemm_block(
    simd: SimdKind,
    a: &[f32],
    rows: usize,
    k: usize,
    w: &[f32],
    n: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    match simd {
        #[cfg(target_arch = "x86_64")]
        SimdKind::Avx2Fma => {
            #[allow(unsafe_code)]
            // SAFETY: AVX2+FMA verified by detect_simd().
            unsafe {
                gemm_block_avx2(a, rows, k, w, n, bias, out);
            }
        }
        #[cfg(target_arch = "x86_64")]
        SimdKind::Sse41 => {
            #[allow(unsafe_code)]
            // SAFETY: SSE4.1 verified by detect_simd().
            unsafe {
                gemm_block_sse41(a, rows, k, w, n, bias, out);
            }
        }
        #[cfg(target_arch = "aarch64")]
        SimdKind::Neon => {
            #[allow(unsafe_code)]
            // SAFETY: NEON verified by detect_simd().
            unsafe {
                gemm_block_neon(a, rows, k, w, n, bias, out);
            }
        }
        SimdKind::Scalar => {
            gemm_block_scalar(a, rows, k, w, n, bias, out);
        }
    }
}

/// Runtime-dispatched 4x8 register-tiled FP32 GEMM:
/// `out[M, N] = a[M, K] * w[N, K]^T + bias[N]`.
pub(crate) fn linear_batch_gemm_into(
    a: &[f32],
    m: usize,
    k: usize,
    w: &[f32],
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

    let simd = detect_simd();
    let ops = m.saturating_mul(n).saturating_mul(k);

    if ops >= PAR_OPS_THRESHOLD && m >= PAR_MIN_ROWS {
        let n_threads = rayon::current_num_threads().max(1);
        let target_chunks = n_threads.min(m / 4).max(1);
        let chunk_rows = (m.div_ceil(target_chunks) + 3) & !3;

        out.par_chunks_mut(chunk_rows * n)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let row_start = chunk_idx * chunk_rows;
                let rows = out_chunk.len() / n;
                let a_chunk = &a[row_start * k..(row_start + rows) * k];
                dispatch_gemm_block(simd, a_chunk, rows, k, w, n, bias, out_chunk);
            });
    } else {
        dispatch_gemm_block(simd, a, m, k, w, n, bias, out);
    }
}

// ============================================================================
// Channel-First LayerNorm on [H, T] (normalizes over H for each timestep t)
// ============================================================================

/// Scalar channel-first `LayerNorm` on `[channels, t]` (normalizes over `channels` per timestep).
pub(crate) fn layer_norm_channel_first_scalar(
    x: &mut [f32],
    channels: usize,
    t: usize,
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
) {
    if channels == 0 || t == 0 {
        return;
    }
    let inv_c = 1.0 / (channels as f64);
    let eps_f64 = f64::from(eps);

    let mut sum = [0.0f64; LN_TB];
    let mut var = [0.0f64; LN_TB];
    let mut mean_f32 = [0.0f32; LN_TB];
    let mut inv_std_f32 = [0.0f32; LN_TB];

    for t0 in (0..t).step_by(LN_TB) {
        let len = (t - t0).min(LN_TB);
        sum[..len].fill(0.0);
        var[..len].fill(0.0);

        for c in 0..channels {
            let row = &x[c * t + t0..c * t + t0 + len];
            for j in 0..len {
                sum[j] += f64::from(row[j]);
            }
        }
        for j in 0..len {
            let m = sum[j] * inv_c;
            sum[j] = m;
            mean_f32[j] = m as f32;
        }

        for c in 0..channels {
            let row = &x[c * t + t0..c * t + t0 + len];
            for j in 0..len {
                let d = f64::from(row[j]) - sum[j];
                var[j] += d * d;
            }
        }
        for j in 0..len {
            inv_std_f32[j] = (1.0 / (var[j] * inv_c + eps_f64).sqrt()) as f32;
        }

        for c in 0..channels {
            let row = &mut x[c * t + t0..c * t + t0 + len];
            let w_c = weight.map(|w| w[c]);
            let b_c = bias.map(|b| b[c]);
            for j in 0..len {
                let mut y = (row[j] - mean_f32[j]) * inv_std_f32[j];
                if let Some(w) = w_c {
                    y *= w;
                }
                if let Some(b) = b_c {
                    y += b;
                }
                row[j] = y;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code, clippy::too_many_lines)]
#[target_feature(enable = "avx2", enable = "fma")]
pub(crate) unsafe fn layer_norm_channel_first_avx2(
    x: &mut [f32],
    channels: usize,
    t: usize,
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
) {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_add_ps, _mm256_castps256_ps128, _mm256_cvtps_pd,
        _mm256_extractf128_ps, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_loadu_ps, _mm256_mul_ps,
        _mm256_set1_ps, _mm256_storeu_pd, _mm256_storeu_ps, _mm256_sub_pd, _mm256_sub_ps,
    };

    if channels == 0 || t == 0 {
        return;
    }
    let inv_c = 1.0 / (channels as f64);
    let eps_f64 = f64::from(eps);

    let mut sum = [0.0f64; LN_TB];
    let mut var = [0.0f64; LN_TB];
    let mut mean_f32 = [0.0f32; LN_TB];
    let mut inv_std_f32 = [0.0f32; LN_TB];

    for t0 in (0..t).step_by(LN_TB) {
        let len = (t - t0).min(LN_TB);
        let len8 = len & !7;
        sum[..len].fill(0.0);
        var[..len].fill(0.0);

        // Pass 1: accumulate f64 sum over channels
        for c in 0..channels {
            let row = &x[c * t + t0..c * t + t0 + len];
            let r_ptr = row.as_ptr();
            let s_ptr = sum.as_mut_ptr();
            let mut j = 0usize;
            while j < len8 {
                // SAFETY: j + 8 <= len <= LN_TB.
                unsafe {
                    let v = _mm256_loadu_ps(r_ptr.add(j));
                    let lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
                    let hi = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v));
                    let s0 = _mm256_add_pd(_mm256_loadu_pd(s_ptr.add(j)), lo);
                    let s1 = _mm256_add_pd(_mm256_loadu_pd(s_ptr.add(j + 4)), hi);
                    _mm256_storeu_pd(s_ptr.add(j), s0);
                    _mm256_storeu_pd(s_ptr.add(j + 4), s1);
                }
                j += 8;
            }
            while j < len {
                sum[j] += f64::from(row[j]);
                j += 1;
            }
        }
        for j in 0..len {
            let m = sum[j] * inv_c;
            sum[j] = m;
            mean_f32[j] = m as f32;
        }

        // Pass 2: accumulate f64 variance over channels
        for c in 0..channels {
            let row = &x[c * t + t0..c * t + t0 + len];
            let r_ptr = row.as_ptr();
            let m_ptr = sum.as_ptr();
            let v_ptr = var.as_mut_ptr();
            let mut j = 0usize;
            while j < len8 {
                // SAFETY: j + 8 <= len <= LN_TB.
                unsafe {
                    let v = _mm256_loadu_ps(r_ptr.add(j));
                    let lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
                    let hi = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v));
                    let d0 = _mm256_sub_pd(lo, _mm256_loadu_pd(m_ptr.add(j)));
                    let d1 = _mm256_sub_pd(hi, _mm256_loadu_pd(m_ptr.add(j + 4)));
                    let a0 = _mm256_fmadd_pd(d0, d0, _mm256_loadu_pd(v_ptr.add(j)));
                    let a1 = _mm256_fmadd_pd(d1, d1, _mm256_loadu_pd(v_ptr.add(j + 4)));
                    _mm256_storeu_pd(v_ptr.add(j), a0);
                    _mm256_storeu_pd(v_ptr.add(j + 4), a1);
                }
                j += 8;
            }
            while j < len {
                let d = f64::from(row[j]) - sum[j];
                var[j] += d * d;
                j += 1;
            }
        }
        for j in 0..len {
            inv_std_f32[j] = (1.0 / (var[j] * inv_c + eps_f64).sqrt()) as f32;
        }

        // Pass 3: normalize + optional affine transform
        let mf_ptr = mean_f32.as_ptr();
        let is_ptr = inv_std_f32.as_ptr();
        for c in 0..channels {
            let row = &mut x[c * t + t0..c * t + t0 + len];
            let r_ptr = row.as_mut_ptr();
            let w_c = weight.map(|w| w[c]);
            let b_c = bias.map(|b| b[c]);
            let vw = w_c.map(|w| _mm256_set1_ps(w));
            let vb = b_c.map(|b| _mm256_set1_ps(b));
            let mut j = 0usize;
            while j < len8 {
                // SAFETY: j + 8 <= len <= LN_TB.
                unsafe {
                    let v = _mm256_loadu_ps(r_ptr.add(j));
                    let m = _mm256_loadu_ps(mf_ptr.add(j));
                    let is = _mm256_loadu_ps(is_ptr.add(j));
                    let mut y = _mm256_mul_ps(_mm256_sub_ps(v, m), is);
                    if let Some(w_vec) = vw {
                        y = _mm256_mul_ps(y, w_vec);
                    }
                    if let Some(b_vec) = vb {
                        y = _mm256_add_ps(y, b_vec);
                    }
                    _mm256_storeu_ps(r_ptr.add(j), y);
                }
                j += 8;
            }
            while j < len {
                let mut y = (row[j] - mean_f32[j]) * inv_std_f32[j];
                if let Some(w) = w_c {
                    y *= w;
                }
                if let Some(b) = b_c {
                    y += b;
                }
                row[j] = y;
                j += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code, clippy::too_many_lines)]
#[target_feature(enable = "sse4.1")]
pub(crate) unsafe fn layer_norm_channel_first_sse41(
    x: &mut [f32],
    channels: usize,
    t: usize,
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
) {
    use std::arch::x86_64::{
        _mm_add_pd, _mm_add_ps, _mm_cvtps_pd, _mm_loadu_pd, _mm_loadu_ps, _mm_movehl_ps,
        _mm_mul_pd, _mm_mul_ps, _mm_set1_ps, _mm_storeu_pd, _mm_storeu_ps, _mm_sub_pd, _mm_sub_ps,
    };

    if channels == 0 || t == 0 {
        return;
    }
    let inv_c = 1.0 / (channels as f64);
    let eps_f64 = f64::from(eps);

    let mut sum = [0.0f64; LN_TB];
    let mut var = [0.0f64; LN_TB];
    let mut mean_f32 = [0.0f32; LN_TB];
    let mut inv_std_f32 = [0.0f32; LN_TB];

    for t0 in (0..t).step_by(LN_TB) {
        let len = (t - t0).min(LN_TB);
        let len4 = len & !3;
        sum[..len].fill(0.0);
        var[..len].fill(0.0);

        // Pass 1: accumulate f64 sum over channels
        for c in 0..channels {
            let row = &x[c * t + t0..c * t + t0 + len];
            let r_ptr = row.as_ptr();
            let s_ptr = sum.as_mut_ptr();
            let mut j = 0usize;
            while j < len4 {
                // SAFETY: j + 4 <= len <= LN_TB.
                unsafe {
                    let v = _mm_loadu_ps(r_ptr.add(j));
                    let lo = _mm_cvtps_pd(v);
                    let hi = _mm_cvtps_pd(_mm_movehl_ps(v, v));
                    _mm_storeu_pd(s_ptr.add(j), _mm_add_pd(_mm_loadu_pd(s_ptr.add(j)), lo));
                    _mm_storeu_pd(
                        s_ptr.add(j + 2),
                        _mm_add_pd(_mm_loadu_pd(s_ptr.add(j + 2)), hi),
                    );
                }
                j += 4;
            }
            while j < len {
                sum[j] += f64::from(row[j]);
                j += 1;
            }
        }
        for j in 0..len {
            let m = sum[j] * inv_c;
            sum[j] = m;
            mean_f32[j] = m as f32;
        }

        // Pass 2: accumulate f64 variance over channels
        for c in 0..channels {
            let row = &x[c * t + t0..c * t + t0 + len];
            let r_ptr = row.as_ptr();
            let m_ptr = sum.as_ptr();
            let v_ptr = var.as_mut_ptr();
            let mut j = 0usize;
            while j < len4 {
                // SAFETY: j + 4 <= len <= LN_TB.
                unsafe {
                    let v = _mm_loadu_ps(r_ptr.add(j));
                    let lo = _mm_cvtps_pd(v);
                    let hi = _mm_cvtps_pd(_mm_movehl_ps(v, v));
                    let d0 = _mm_sub_pd(lo, _mm_loadu_pd(m_ptr.add(j)));
                    let d1 = _mm_sub_pd(hi, _mm_loadu_pd(m_ptr.add(j + 2)));
                    _mm_storeu_pd(
                        v_ptr.add(j),
                        _mm_add_pd(_mm_loadu_pd(v_ptr.add(j)), _mm_mul_pd(d0, d0)),
                    );
                    _mm_storeu_pd(
                        v_ptr.add(j + 2),
                        _mm_add_pd(_mm_loadu_pd(v_ptr.add(j + 2)), _mm_mul_pd(d1, d1)),
                    );
                }
                j += 4;
            }
            while j < len {
                let d = f64::from(row[j]) - sum[j];
                var[j] += d * d;
                j += 1;
            }
        }
        for j in 0..len {
            inv_std_f32[j] = (1.0 / (var[j] * inv_c + eps_f64).sqrt()) as f32;
        }

        // Pass 3: normalize + optional affine transform
        let mf_ptr = mean_f32.as_ptr();
        let is_ptr = inv_std_f32.as_ptr();
        for c in 0..channels {
            let row = &mut x[c * t + t0..c * t + t0 + len];
            let r_ptr = row.as_mut_ptr();
            let w_c = weight.map(|w| w[c]);
            let b_c = bias.map(|b| b[c]);
            let vw = w_c.map(|w| _mm_set1_ps(w));
            let vb = b_c.map(|b| _mm_set1_ps(b));
            let mut j = 0usize;
            while j < len4 {
                // SAFETY: j + 4 <= len <= LN_TB.
                unsafe {
                    let v = _mm_loadu_ps(r_ptr.add(j));
                    let m = _mm_loadu_ps(mf_ptr.add(j));
                    let is = _mm_loadu_ps(is_ptr.add(j));
                    let mut y = _mm_mul_ps(_mm_sub_ps(v, m), is);
                    if let Some(w_vec) = vw {
                        y = _mm_mul_ps(y, w_vec);
                    }
                    if let Some(b_vec) = vb {
                        y = _mm_add_ps(y, b_vec);
                    }
                    _mm_storeu_ps(r_ptr.add(j), y);
                }
                j += 4;
            }
            while j < len {
                let mut y = (row[j] - mean_f32[j]) * inv_std_f32[j];
                if let Some(w) = w_c {
                    y *= w;
                }
                if let Some(b) = b_c {
                    y += b;
                }
                row[j] = y;
                j += 1;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code, clippy::too_many_lines)]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn layer_norm_channel_first_neon(
    x: &mut [f32],
    channels: usize,
    t: usize,
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
) {
    use std::arch::aarch64::{
        vaddq_f32, vaddq_f64, vcvt_f64_f32, vdupq_n_f32, vfmaq_f64, vget_high_f32, vget_low_f32,
        vld1q_f32, vld1q_f64, vmulq_f32, vst1q_f32, vst1q_f64, vsubq_f32, vsubq_f64,
    };

    if channels == 0 || t == 0 {
        return;
    }
    let inv_c = 1.0 / (channels as f64);
    let eps_f64 = f64::from(eps);

    let mut sum = [0.0f64; LN_TB];
    let mut var = [0.0f64; LN_TB];
    let mut mean_f32 = [0.0f32; LN_TB];
    let mut inv_std_f32 = [0.0f32; LN_TB];

    for t0 in (0..t).step_by(LN_TB) {
        let len = (t - t0).min(LN_TB);
        let len4 = len & !3;
        sum[..len].fill(0.0);
        var[..len].fill(0.0);

        // Pass 1: accumulate f64 sum over channels
        for c in 0..channels {
            let row = &x[c * t + t0..c * t + t0 + len];
            let r_ptr = row.as_ptr();
            let s_ptr = sum.as_mut_ptr();
            let mut j = 0usize;
            while j < len4 {
                // SAFETY: j + 4 <= len <= LN_TB.
                unsafe {
                    let v = vld1q_f32(r_ptr.add(j));
                    let lo = vcvt_f64_f32(vget_low_f32(v));
                    let hi = vcvt_f64_f32(vget_high_f32(v));
                    vst1q_f64(s_ptr.add(j), vaddq_f64(vld1q_f64(s_ptr.add(j)), lo));
                    vst1q_f64(s_ptr.add(j + 2), vaddq_f64(vld1q_f64(s_ptr.add(j + 2)), hi));
                }
                j += 4;
            }
            while j < len {
                sum[j] += f64::from(row[j]);
                j += 1;
            }
        }
        for j in 0..len {
            let m = sum[j] * inv_c;
            sum[j] = m;
            mean_f32[j] = m as f32;
        }

        // Pass 2: accumulate f64 variance over channels
        for c in 0..channels {
            let row = &x[c * t + t0..c * t + t0 + len];
            let r_ptr = row.as_ptr();
            let m_ptr = sum.as_ptr();
            let v_ptr = var.as_mut_ptr();
            let mut j = 0usize;
            while j < len4 {
                // SAFETY: j + 4 <= len <= LN_TB.
                unsafe {
                    let v = vld1q_f32(r_ptr.add(j));
                    let lo = vcvt_f64_f32(vget_low_f32(v));
                    let hi = vcvt_f64_f32(vget_high_f32(v));
                    let d0 = vsubq_f64(lo, vld1q_f64(m_ptr.add(j)));
                    let d1 = vsubq_f64(hi, vld1q_f64(m_ptr.add(j + 2)));
                    vst1q_f64(v_ptr.add(j), vfmaq_f64(vld1q_f64(v_ptr.add(j)), d0, d0));
                    vst1q_f64(
                        v_ptr.add(j + 2),
                        vfmaq_f64(vld1q_f64(v_ptr.add(j + 2)), d1, d1),
                    );
                }
                j += 4;
            }
            while j < len {
                let d = f64::from(row[j]) - sum[j];
                var[j] += d * d;
                j += 1;
            }
        }
        for j in 0..len {
            inv_std_f32[j] = (1.0 / (var[j] * inv_c + eps_f64).sqrt()) as f32;
        }

        // Pass 3: normalize + optional affine transform
        let mf_ptr = mean_f32.as_ptr();
        let is_ptr = inv_std_f32.as_ptr();
        for c in 0..channels {
            let row = &mut x[c * t + t0..c * t + t0 + len];
            let r_ptr = row.as_mut_ptr();
            let w_c = weight.map(|w| w[c]);
            let b_c = bias.map(|b| b[c]);
            let vw = w_c.map(|w| vdupq_n_f32(w));
            let vb = b_c.map(|b| vdupq_n_f32(b));
            let mut j = 0usize;
            while j < len4 {
                // SAFETY: j + 4 <= len <= LN_TB.
                unsafe {
                    let v = vld1q_f32(r_ptr.add(j));
                    let m = vld1q_f32(mf_ptr.add(j));
                    let is = vld1q_f32(is_ptr.add(j));
                    let mut y = vmulq_f32(vsubq_f32(v, m), is);
                    if let Some(w_vec) = vw {
                        y = vmulq_f32(y, w_vec);
                    }
                    if let Some(b_vec) = vb {
                        y = vaddq_f32(y, b_vec);
                    }
                    vst1q_f32(r_ptr.add(j), y);
                }
                j += 4;
            }
            while j < len {
                let mut y = (row[j] - mean_f32[j]) * inv_std_f32[j];
                if let Some(w) = w_c {
                    y *= w;
                }
                if let Some(b) = b_c {
                    y += b;
                }
                row[j] = y;
                j += 1;
            }
        }
    }
}

/// Runtime-dispatched channel-first `LayerNorm` on `[channels, t]`, normalizing over `channels`
/// for each timestep without transposing.
pub(crate) fn layer_norm_channel_first_inplace(
    x: &mut [f32],
    channels: usize,
    t: usize,
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
) {
    match detect_simd() {
        #[cfg(target_arch = "x86_64")]
        SimdKind::Avx2Fma => {
            #[allow(unsafe_code)]
            // SAFETY: AVX2+FMA verified by detect_simd().
            unsafe {
                layer_norm_channel_first_avx2(x, channels, t, weight, bias, eps);
            }
        }
        #[cfg(target_arch = "x86_64")]
        SimdKind::Sse41 => {
            #[allow(unsafe_code)]
            // SAFETY: SSE4.1 verified by detect_simd().
            unsafe {
                layer_norm_channel_first_sse41(x, channels, t, weight, bias, eps);
            }
        }
        #[cfg(target_arch = "aarch64")]
        SimdKind::Neon => {
            #[allow(unsafe_code)]
            // SAFETY: NEON verified by detect_simd().
            unsafe {
                layer_norm_channel_first_neon(x, channels, t, weight, bias, eps);
            }
        }
        SimdKind::Scalar => {
            layer_norm_channel_first_scalar(x, channels, t, weight, bias, eps);
        }
    }
}

// ============================================================================
// Unit Tests: Parity across Scalar, SSE4.1, AVX2+FMA, ARM64 NEON
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{layer_norm_inplace, transpose_2d};

    fn make_data(len: usize, seed: f32) -> Vec<f32> {
        (0..len)
            .map(|i| (((i as f32) * 0.137 + seed).sin() * 1.7) + (((i as f32) * 0.031).cos() * 0.4))
            .collect()
    }

    fn gemm_ref(
        a: &[f32],
        m: usize,
        k: usize,
        w: &[f32],
        n: usize,
        bias: Option<&[f32]>,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut sum = 0.0f64;
                for p in 0..k {
                    sum += f64::from(a[r * k + p]) * f64::from(w[c * k + p]);
                }
                if let Some(b) = bias {
                    sum += f64::from(b[c]);
                }
                out[r * n + c] = sum as f32;
            }
        }
        out
    }

    fn assert_close(got: &[f32], want: &[f32], tol: f32, label: &str) {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        let mut max_err = 0.0f32;
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            let err = (g - w).abs();
            if err > max_err {
                max_err = err;
            }
            assert!(
                err <= tol,
                "{label}: mismatch at {i}: got={g}, want={w}, err={err} > tol={tol}"
            );
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn gemm_all_simd_paths_match_reference_odd_and_large_shapes() {
        #[cfg(not(miri))]
        let shapes = [
            // Edge cases & remainders (<4, <8, K=0, K<4, K>KC)
            (0, 8, 16),
            (4, 0, 16),
            (4, 8, 0),
            (1, 1, 1),
            (1, 7, 5),
            (2, 9, 13),
            (3, 15, 29),
            (4, 8, 8),
            (5, 17, 33),
            (7, 23, 257),
            (11, 31, 300),
            // Realistic ALBERT / BiLSTM shapes (triggers Rayon path)
            (16, 64, 128),
            (19, 131, 263),
            (37, 256, 515),
        ];
        #[cfg(miri)]
        let shapes = [
            (0, 8, 16),
            (4, 0, 16),
            (4, 8, 0),
            (1, 1, 1),
            (1, 7, 5),
            (2, 9, 13),
            (3, 15, 29),
            (4, 8, 8),
            (5, 17, 33),
            (7, 23, 257),
            (16, 64, 128),
        ];

        for (m, n, k) in shapes {
            let a = make_data(m * k, 0.3);
            let w = make_data(n * k, 1.1);
            let bias = make_data(n, 2.7);
            let tol = (k as f32).sqrt().max(1.0) * 1e-4;

            for use_bias in [false, true] {
                let b_opt = use_bias.then_some(bias.as_slice());
                let want = gemm_ref(&a, m, k, &w, n, b_opt);

                // Dispatched entry point (including Rayon path for larger shapes)
                let mut got_dispatch = vec![99.0f32; m * n];
                linear_batch_gemm_into(&a, m, k, &w, n, b_opt, &mut got_dispatch);
                assert_close(
                    &got_dispatch,
                    &want,
                    tol,
                    &format!("dispatch ({m}x{k}x{n}, bias={use_bias})"),
                );

                if m == 0 || n == 0 || k == 0 {
                    continue;
                }

                // Scalar block kernel
                let mut got_scalar = vec![-7.0f32; m * n];
                gemm_block_scalar(&a, m, k, &w, n, b_opt, &mut got_scalar);
                assert_close(
                    &got_scalar,
                    &want,
                    tol,
                    &format!("scalar ({m}x{k}x{n}, bias={use_bias})"),
                );

                #[cfg(target_arch = "x86_64")]
                {
                    if std::arch::is_x86_feature_detected!("sse4.1") {
                        let mut got_sse = vec![-7.0f32; m * n];
                        #[allow(unsafe_code)]
                        // SAFETY: SSE4.1 verified at runtime.
                        unsafe {
                            gemm_block_sse41(&a, m, k, &w, n, b_opt, &mut got_sse);
                        }
                        assert_close(
                            &got_sse,
                            &want,
                            tol,
                            &format!("sse4.1 ({m}x{k}x{n}, bias={use_bias})"),
                        );
                    }
                    if std::arch::is_x86_feature_detected!("avx2")
                        && std::arch::is_x86_feature_detected!("fma")
                    {
                        let mut got_avx2 = vec![-7.0f32; m * n];
                        #[allow(unsafe_code)]
                        // SAFETY: AVX2+FMA verified at runtime.
                        unsafe {
                            gemm_block_avx2(&a, m, k, &w, n, b_opt, &mut got_avx2);
                        }
                        assert_close(
                            &got_avx2,
                            &want,
                            tol,
                            &format!("avx2+fma ({m}x{k}x{n}, bias={use_bias})"),
                        );
                    }
                }

                #[cfg(target_arch = "aarch64")]
                {
                    if std::arch::is_aarch64_feature_detected!("neon") {
                        let mut got_neon = vec![-7.0f32; m * n];
                        #[allow(unsafe_code)]
                        // SAFETY: NEON verified at runtime.
                        unsafe {
                            gemm_block_neon(&a, m, k, &w, n, b_opt, &mut got_neon);
                        }
                        assert_close(
                            &got_neon,
                            &want,
                            tol,
                            &format!("neon ({m}x{k}x{n}, bias={use_bias})"),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn channel_first_layer_norm_matches_transpose_reference_all_simd_paths() {
        let shapes = [
            (0, 10),
            (8, 0),
            (1, 1),
            (4, 3),
            (7, 5),
            (16, 8),
            (17, 13),
            (64, 63),
            (64, 64),
            (64, 65),
            (128, 137),
            (256, 73),
        ];

        for (h, t) in shapes {
            let input = make_data(h * t, 0.5);
            let gamma = make_data(h, 1.9);
            let beta = make_data(h, -0.8);
            let eps = 1e-5;

            for (use_w, use_b) in [(false, false), (true, false), (false, true), (true, true)] {
                let w_opt = use_w.then_some(gamma.as_slice());
                let b_opt = use_b.then_some(beta.as_slice());

                // Exact reference: transpose [H, T] -> [T, H], layer_norm_inplace, transpose back
                let want = if h == 0 || t == 0 {
                    input.clone()
                } else {
                    let mut tc = transpose_2d(&input, h, t);
                    layer_norm_inplace(&mut tc, t, h, w_opt, b_opt, eps);
                    transpose_2d(&tc, t, h)
                };

                // Dispatched
                let mut got_dispatch = input.clone();
                layer_norm_channel_first_inplace(&mut got_dispatch, h, t, w_opt, b_opt, eps);
                assert_close(
                    &got_dispatch,
                    &want,
                    1e-5,
                    &format!("ln dispatch ({h}x{t}, w={use_w}, b={use_b})"),
                );

                // Scalar
                let mut got_scalar = input.clone();
                layer_norm_channel_first_scalar(&mut got_scalar, h, t, w_opt, b_opt, eps);
                assert_close(
                    &got_scalar,
                    &want,
                    1e-6,
                    &format!("ln scalar ({h}x{t}, w={use_w}, b={use_b})"),
                );

                #[cfg(target_arch = "x86_64")]
                {
                    if std::arch::is_x86_feature_detected!("sse4.1") {
                        let mut got_sse = input.clone();
                        #[allow(unsafe_code)]
                        // SAFETY: SSE4.1 verified at runtime.
                        unsafe {
                            layer_norm_channel_first_sse41(&mut got_sse, h, t, w_opt, b_opt, eps);
                        }
                        assert_close(
                            &got_sse,
                            &want,
                            1e-6,
                            &format!("ln sse4.1 ({h}x{t}, w={use_w}, b={use_b})"),
                        );
                    }
                    if std::arch::is_x86_feature_detected!("avx2")
                        && std::arch::is_x86_feature_detected!("fma")
                    {
                        let mut got_avx2 = input.clone();
                        #[allow(unsafe_code)]
                        // SAFETY: AVX2+FMA verified at runtime.
                        unsafe {
                            layer_norm_channel_first_avx2(&mut got_avx2, h, t, w_opt, b_opt, eps);
                        }
                        assert_close(
                            &got_avx2,
                            &want,
                            1e-6,
                            &format!("ln avx2+fma ({h}x{t}, w={use_w}, b={use_b})"),
                        );
                    }
                }

                #[cfg(target_arch = "aarch64")]
                {
                    if std::arch::is_aarch64_feature_detected!("neon") {
                        let mut got_neon = input.clone();
                        #[allow(unsafe_code)]
                        // SAFETY: NEON verified at runtime.
                        unsafe {
                            layer_norm_channel_first_neon(&mut got_neon, h, t, w_opt, b_opt, eps);
                        }
                        assert_close(
                            &got_neon,
                            &want,
                            1e-6,
                            &format!("ln neon ({h}x{t}, w={use_w}, b={use_b})"),
                        );
                    }
                }
            }
        }
    }
}
