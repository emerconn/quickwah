//! Monarch Hadamard MLP (`d_model = 768`, `hada_n = 1024`, factors `32 × 32`)
//! for Cactus Needle 3 (`docs/NEEDLE_SPEC.md` §3.4).
//!
//! Includes runtime-dispatched SIMD implementations for `x86_64` (`avx2+fma`,
//! `sse4.1`) and `aarch64` (`neon`), with exact scalar reference fallbacks and
//! zero heap allocations in the hot path.
//!
//! Uses unpadded rectangular Kronecker microkernels (`24×32 -> 32×32` for `w1`,
//! `32×32 -> 32×32` for `w2`, `32×32 -> 24×32` for `w3`) with pre-transposed
//! `A^T` factors and fused SIMD permutation gather + affine + `SiLU` activations.

use crate::cact::HadaMlpWeights;
use crate::kernels::{silu, softmax_inplace};

/// Input/output model width for the padded 1024-wide Monarch Hadamard MLP.
pub const HADA_1024_D_MODEL: usize = 768;

/// Internal Hadamard / Kronecker width (`32 × 32`).
pub const HADA_1024_N: usize = 1024;

/// Kronecker factor dimension (`32 × 32 = 1024`).
pub const HADA_1024_FACTOR: usize = 32;

/// Number of unpadded 32-wide rows in `d_model = 768` (`24 × 32 = 768`).
pub const HADA_1024_IN_ROWS: usize = HADA_1024_D_MODEL / HADA_1024_FACTOR;

/// Low-rank conditioning bottleneck rank.
pub const HADA_1024_COND_RANK: usize = 8;

/// Reusable scratch buffers for [`hada_mlp_768_1024`].
#[derive(Debug, Clone)]
pub struct HadaMlp1024Scratch {
    pub z: [f32; HADA_1024_N],
    pub y: [f32; HADA_1024_N],
    pub tmp: [f32; HADA_1024_N],
}

impl Default for HadaMlp1024Scratch {
    fn default() -> Self {
        Self {
            z: [0.0; HADA_1024_N],
            y: [0.0; HADA_1024_N],
            tmp: [0.0; HADA_1024_N],
        }
    }
}

/// Verifies that `p` has at least `HADA_1024_N` entries and every entry in
/// `p[..HADA_1024_N]` is strictly less than `HADA_1024_N`.
#[inline]
fn assert_perm_bounds(p: &[usize]) {
    assert!(p.len() >= HADA_1024_N);
    // HADA_1024_N == 1024 (a power of two), so the bitwise OR of all indices
    // is `< 1024` if and only if every index is `< 1024`.
    let combined = p[..HADA_1024_N].iter().fold(0usize, |acc, &idx| acc | idx);
    assert!(
        combined < HADA_1024_N,
        "permutation index out of bounds for HADA_1024_N ({HADA_1024_N})"
    );
}

/// Scalar reference factored Kronecker product:
/// `out[k, l] = sum_{i,j} z[i, j] * A[i, k] * B[j, l]`
/// for `z: [32, 32]`, `A: [32, 32]`, `B: [32, 32]`.
#[inline]
fn kron_32x32_scalar(
    z: &[f32; HADA_1024_N],
    a: &[f32],
    b: &[f32],
    tmp: &mut [f32; HADA_1024_N],
    out: &mut [f32; HADA_1024_N],
) {
    assert!(a.len() >= HADA_1024_N);
    assert!(b.len() >= HADA_1024_N);

    // Step 1: tmp[i, l] = sum_{j=0..32} z[i, j] * B[j, l]
    for i in 0..HADA_1024_FACTOR {
        let z_row = &z[i * HADA_1024_FACTOR..(i + 1) * HADA_1024_FACTOR];
        let t_row = &mut tmp[i * HADA_1024_FACTOR..(i + 1) * HADA_1024_FACTOR];
        t_row.fill(0.0);
        for (j, &zv) in z_row.iter().enumerate() {
            let b_row = &b[j * HADA_1024_FACTOR..(j + 1) * HADA_1024_FACTOR];
            for (dst, &bv) in t_row.iter_mut().zip(b_row.iter()) {
                *dst += zv * bv;
            }
        }
    }

    // Step 2: out[k, l] = sum_{i=0..32} A[i, k] * tmp[i, l]
    out.fill(0.0);
    for i in 0..HADA_1024_FACTOR {
        let a_row = &a[i * HADA_1024_FACTOR..(i + 1) * HADA_1024_FACTOR];
        let t_row = &tmp[i * HADA_1024_FACTOR..(i + 1) * HADA_1024_FACTOR];
        for (k, &av) in a_row.iter().enumerate() {
            let o_row = &mut out[k * HADA_1024_FACTOR..(k + 1) * HADA_1024_FACTOR];
            for (dst, &tv) in o_row.iter_mut().zip(t_row.iter()) {
                *dst += av * tv;
            }
        }
    }
}

/// Dispatched factored Kronecker product:
/// `out[k, l] = sum_{i,j} z[i, j] * A[i, k] * B[j, l]`
/// for `z: [32, 32]`, `A: [32, 32]`, `B: [32, 32]`.
#[inline]
pub fn kron_32x32(
    z: &[f32; HADA_1024_N],
    a: &[f32],
    b: &[f32],
    tmp: &mut [f32; HADA_1024_N],
    out: &mut [f32; HADA_1024_N],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check confirmed AVX2 and FMA support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::kron_32x32_avx2_fma(z, a, b, tmp, out);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::kron_32x32_sse41(z, a, b, tmp, out);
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
                simd_aarch64::kron_32x32_neon(z, a, b, tmp, out);
            }
            return;
        }
    }
    kron_32x32_scalar(z, a, b, tmp, out);
}

/// Scalar reference rectangular factored Kronecker product using pre-transposed `A^T`:
/// `out[k, l] = sum_{i=0..IN_ROWS} sum_{j=0..32} z[i, j] * A^T[k, i] * B[j, l]`
/// for `z: [IN_ROWS, 32]`, `A^T: [32, 32]` (first `OUT_ROWS` rows × `IN_ROWS` cols used),
/// `B: [32, 32]`, `out: [OUT_ROWS, 32]`.
#[inline]
fn kron_rect_at_scalar<const IN_ROWS: usize, const OUT_ROWS: usize>(
    z: &[f32],
    a_t: &[f32],
    b: &[f32],
    tmp: &mut [f32; HADA_1024_N],
    out: &mut [f32],
) {
    assert!(IN_ROWS <= HADA_1024_FACTOR);
    assert!(OUT_ROWS <= HADA_1024_FACTOR);
    assert!(z.len() >= IN_ROWS * HADA_1024_FACTOR);
    assert!(a_t.len() >= OUT_ROWS * HADA_1024_FACTOR);
    assert!(b.len() >= HADA_1024_N);
    assert!(out.len() >= OUT_ROWS * HADA_1024_FACTOR);

    // Step 1: tmp[i, l] = sum_{j=0..32} z[i, j] * B[j, l] for i in 0..IN_ROWS
    for i in 0..IN_ROWS {
        let z_row = &z[i * HADA_1024_FACTOR..(i + 1) * HADA_1024_FACTOR];
        let t_row = &mut tmp[i * HADA_1024_FACTOR..(i + 1) * HADA_1024_FACTOR];
        t_row.fill(0.0);
        for (j, &zv) in z_row.iter().enumerate() {
            let b_row = &b[j * HADA_1024_FACTOR..(j + 1) * HADA_1024_FACTOR];
            for (dst, &bv) in t_row.iter_mut().zip(b_row.iter()) {
                *dst += zv * bv;
            }
        }
    }

    // Step 2: out[k, l] = sum_{i=0..IN_ROWS} A^T[k, i] * tmp[i, l] for k in 0..OUT_ROWS
    for k in 0..OUT_ROWS {
        let at_row = &a_t[k * HADA_1024_FACTOR..k * HADA_1024_FACTOR + IN_ROWS];
        let o_row = &mut out[k * HADA_1024_FACTOR..(k + 1) * HADA_1024_FACTOR];
        o_row.fill(0.0);
        for (i, &av) in at_row.iter().enumerate() {
            let t_row = &tmp[i * HADA_1024_FACTOR..(i + 1) * HADA_1024_FACTOR];
            for (dst, &tv) in o_row.iter_mut().zip(t_row.iter()) {
                *dst += av * tv;
            }
        }
    }
}

/// Dispatched rectangular factored Kronecker product using pre-transposed `A^T`.
#[inline]
fn kron_rect_at<const IN_ROWS: usize, const OUT_ROWS: usize>(
    z: &[f32],
    a_t: &[f32],
    b: &[f32],
    tmp: &mut [f32; HADA_1024_N],
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check confirmed AVX2 and FMA support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::kron_rect_at_avx2_fma::<IN_ROWS, OUT_ROWS>(z, a_t, b, tmp, out);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::kron_rect_at_sse41::<IN_ROWS, OUT_ROWS>(z, a_t, b, tmp, out);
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
                simd_aarch64::kron_rect_at_neon::<IN_ROWS, OUT_ROWS>(z, a_t, b, tmp, out);
            }
            return;
        }
    }
    kron_rect_at_scalar::<IN_ROWS, OUT_ROWS>(z, a_t, b, tmp, out);
}

/// Unpadded `24×32 -> 32×32` factored Kronecker product using pre-transposed `A^T`
/// (used for Needle 3 `w1`, avoiding zero-padding `x[768..1024]`).
#[inline]
pub fn kron_24in_32out(
    z: &[f32],
    a_t: &[f32],
    b: &[f32],
    tmp: &mut [f32; HADA_1024_N],
    out: &mut [f32; HADA_1024_N],
) {
    kron_rect_at::<HADA_1024_IN_ROWS, HADA_1024_FACTOR>(z, a_t, b, tmp, out);
}

/// Full `32×32 -> 32×32` factored Kronecker product using pre-transposed `A^T`
/// (used for Needle 3 `w2`).
#[inline]
pub fn kron_32x32_at(
    z: &[f32; HADA_1024_N],
    a_t: &[f32],
    b: &[f32],
    tmp: &mut [f32; HADA_1024_N],
    out: &mut [f32; HADA_1024_N],
) {
    kron_rect_at::<HADA_1024_FACTOR, HADA_1024_FACTOR>(z, a_t, b, tmp, out);
}

/// Unpadded `32×32 -> 24×32` factored Kronecker product using pre-transposed `A^T`
/// (used for Needle 3 `w3`, writing directly into `out[..768]`).
#[inline]
pub fn kron_32in_24out(
    z: &[f32; HADA_1024_N],
    a_t: &[f32],
    b: &[f32],
    tmp: &mut [f32; HADA_1024_N],
    out: &mut [f32],
) {
    kron_rect_at::<HADA_1024_FACTOR, HADA_1024_IN_ROWS>(z, a_t, b, tmp, out);
}

/// Scalar reference conditioning projection `sm[r] = sum_{i=0..768} x[i] * cond_v[i, r]`.
#[inline]
#[must_use]
fn hada_cond_v_768_scalar(x: &[f32], cond_v: &[f32]) -> [f32; HADA_1024_COND_RANK] {
    assert!(x.len() >= HADA_1024_D_MODEL);
    assert!(cond_v.len() >= HADA_1024_D_MODEL * HADA_1024_COND_RANK);

    let mut sm = [0.0f32; HADA_1024_COND_RANK];
    for (i, &xv) in x[..HADA_1024_D_MODEL].iter().enumerate() {
        let row = &cond_v[i * HADA_1024_COND_RANK..(i + 1) * HADA_1024_COND_RANK];
        for (dst, &cv) in sm.iter_mut().zip(row.iter()) {
            *dst += xv * cv;
        }
    }
    sm
}

/// Dispatched conditioning projection `sm[r] = sum_{i=0..768} x[i] * cond_v[i, r]`.
#[inline]
#[must_use]
fn hada_cond_v_768(x: &[f32], cond_v: &[f32]) -> [f32; HADA_1024_COND_RANK] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check confirmed AVX2 and FMA support.
            #[allow(unsafe_code)]
            return unsafe { simd_x86::hada_cond_v_768_avx2_fma(x, cond_v) };
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            return unsafe { simd_x86::hada_cond_v_768_sse41(x, cond_v) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Runtime check confirmed NEON support.
            #[allow(unsafe_code)]
            return unsafe { simd_aarch64::hada_cond_v_768_neon(x, cond_v) };
        }
    }
    hada_cond_v_768_scalar(x, cond_v)
}

/// Scalar reference conditioning scale `c[i] = 1.0 + sum_{r=0..8} sm[r] * cond_u[r, i]`
/// for `i in 0..1024`.
#[inline]
fn hada_cond_u_1024_scalar(
    sm: &[f32; HADA_1024_COND_RANK],
    cond_u: &[f32],
    out: &mut [f32; HADA_1024_N],
) {
    assert!(cond_u.len() >= HADA_1024_COND_RANK * HADA_1024_N);

    out.fill(1.0);
    for (r, &sr) in sm.iter().enumerate() {
        let row = &cond_u[r * HADA_1024_N..(r + 1) * HADA_1024_N];
        for (dst, &uv) in out.iter_mut().zip(row.iter()) {
            *dst += sr * uv;
        }
    }
}

/// Dispatched conditioning scale `c[i] = 1.0 + sum_{r=0..8} sm[r] * cond_u[r, i]`
/// for `i in 0..1024`.
#[inline]
fn hada_cond_u_1024(sm: &[f32; HADA_1024_COND_RANK], cond_u: &[f32], out: &mut [f32; HADA_1024_N]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check confirmed AVX2 and FMA support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::hada_cond_u_1024_avx2_fma(sm, cond_u, out);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::hada_cond_u_1024_sse41(sm, cond_u, out);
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
                simd_aarch64::hada_cond_u_1024_neon(sm, cond_u, out);
            }
            return;
        }
    }
    hada_cond_u_1024_scalar(sm, cond_u, out);
}

/// Scalar reference fused post-`w1` gather + affine + `SiLU`:
/// `z[i] = silu(d2[i] * cond[i] * y[p1[i]] + b2[i])` for `i in 0..1024`.
#[inline]
fn hada_post_w1_silu_scalar(
    y: &[f32; HADA_1024_N],
    p1: &[usize],
    cond: &[f32; HADA_1024_N],
    d2: &[f32],
    b2: &[f32],
    z: &mut [f32; HADA_1024_N],
) {
    assert_perm_bounds(p1);
    assert!(d2.len() >= HADA_1024_N);
    assert!(b2.len() >= HADA_1024_N);

    for i in 0..HADA_1024_N {
        let pre = d2[i] * cond[i] * y[p1[i]] + b2[i];
        z[i] = silu(pre);
    }
}

/// Dispatched fused post-`w1` gather + affine + `SiLU`:
/// `z[i] = silu(d2[i] * cond[i] * y[p1[i]] + b2[i])` for `i in 0..1024`.
#[inline]
fn hada_post_w1_silu(
    y: &[f32; HADA_1024_N],
    p1: &[usize],
    cond: &[f32; HADA_1024_N],
    d2: &[f32],
    b2: &[f32],
    z: &mut [f32; HADA_1024_N],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check confirmed AVX2 and FMA support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::hada_post_w1_silu_avx2_fma(y, p1, cond, d2, b2, z);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::hada_post_w1_silu_sse41(y, p1, cond, d2, b2, z);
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
                simd_aarch64::hada_post_w1_silu_neon(y, p1, cond, d2, b2, z);
            }
            return;
        }
    }
    hada_post_w1_silu_scalar(y, p1, cond, d2, b2, z);
}

/// Scalar reference post-`w2` gather + scale:
/// `z[i] = d3[i] * y[p2[i]]` for `i in 0..1024`.
#[inline]
fn hada_post_w2_scale_scalar(
    y: &[f32; HADA_1024_N],
    p2: &[usize],
    d3: &[f32],
    z: &mut [f32; HADA_1024_N],
) {
    assert_perm_bounds(p2);
    assert!(d3.len() >= HADA_1024_N);

    for i in 0..HADA_1024_N {
        z[i] = d3[i] * y[p2[i]];
    }
}

/// Dispatched post-`w2` gather + scale:
/// `z[i] = d3[i] * y[p2[i]]` for `i in 0..1024`.
#[inline]
fn hada_post_w2_scale(
    y: &[f32; HADA_1024_N],
    p2: &[usize],
    d3: &[f32],
    z: &mut [f32; HADA_1024_N],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check confirmed AVX2 and FMA support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::hada_post_w2_scale_avx2_fma(y, p2, d3, z);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::hada_post_w2_scale_sse41(y, p2, d3, z);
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
                simd_aarch64::hada_post_w2_scale_neon(y, p2, d3, z);
            }
            return;
        }
    }
    hada_post_w2_scale_scalar(y, p2, d3, z);
}

/// Scalar elementwise multiply `dst[i] = a[i] * b[i]` for `i in 0..768`.
#[inline]
fn mul_768_scalar(a: &[f32], b: &[f32], dst: &mut [f32]) {
    assert!(a.len() >= HADA_1024_D_MODEL);
    assert!(b.len() >= HADA_1024_D_MODEL);
    assert!(dst.len() >= HADA_1024_D_MODEL);
    for ((o, &av), &bv) in dst[..HADA_1024_D_MODEL]
        .iter_mut()
        .zip(a[..HADA_1024_D_MODEL].iter())
        .zip(b[..HADA_1024_D_MODEL].iter())
    {
        *o = av * bv;
    }
}

/// Dispatched elementwise multiply `dst[i] = a[i] * b[i]` for `i in 0..768`.
#[inline]
fn mul_768(a: &[f32], b: &[f32], dst: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check confirmed AVX2 and FMA support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::mul_768_avx2_fma(a, b, dst);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::mul_768_sse41(a, b, dst);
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
                simd_aarch64::mul_768_neon(a, b, dst);
            }
            return;
        }
    }
    mul_768_scalar(a, b, dst);
}

/// Scalar in-place elementwise multiply `dst[i] *= scale[i]` for `i in 0..768`.
#[inline]
fn mul_inplace_768_scalar(dst: &mut [f32], scale: &[f32]) {
    assert!(dst.len() >= HADA_1024_D_MODEL);
    assert!(scale.len() >= HADA_1024_D_MODEL);
    for (o, &s) in dst[..HADA_1024_D_MODEL]
        .iter_mut()
        .zip(scale[..HADA_1024_D_MODEL].iter())
    {
        *o *= s;
    }
}

/// Dispatched in-place elementwise multiply `dst[i] *= scale[i]` for `i in 0..768`.
#[inline]
fn mul_inplace_768(dst: &mut [f32], scale: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check confirmed AVX2 and FMA support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::mul_inplace_768_avx2_fma(dst, scale);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::mul_inplace_768_sse41(dst, scale);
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
                simd_aarch64::mul_inplace_768_neon(dst, scale);
            }
            return;
        }
    }
    mul_inplace_768_scalar(dst, scale);
}

/// Monarch Hadamard MLP forward pass (`d_model = 768`, `hada_n = 1024`, factors `32 × 32`,
/// conditioning rank `8`) using caller-provided scratch buffers (zero heap allocations).
///
/// Implements `docs/NEEDLE_SPEC.md` §3.4 without zero-padding `x[768..1024]` or computing
/// discarded `y[768..1024]` output rows:
/// 1. `sm   = softmax(x @ cond_v)` (`x: [768]`, `cond_v: [768, 8]` -> `sm: [8]`)
/// 2. `y    = kron_24in_32out(d1[..768] * x, w1a_t, w1b)` (`24×32 -> 32×32`)
/// 3. `cond = 1.0 + sm @ cond_u` (`cond_u: [8, 1024]` -> `cond: [1024]`)
/// 4. `z    = silu(d2 * cond * gather(y, p1) + b2)`
/// 5. `y    = kron_32x32_at(z, w2a_t, w2b)` (`32×32 -> 32×32`)
/// 6. `z    = d3 * gather(y, p2)`
/// 7. `out  = d4[..768] * kron_32in_24out(z, w3a_t, w3b)` (`32×32 -> 24×32`)
pub fn hada_mlp_768_1024(
    x: &[f32],
    w: &HadaMlpWeights,
    p1: &[usize],
    p2: &[usize],
    scratch: &mut HadaMlp1024Scratch,
    out: &mut [f32],
) {
    assert_eq!(x.len(), HADA_1024_D_MODEL);
    assert_eq!(out.len(), HADA_1024_D_MODEL);
    assert!(w.d1.len() >= HADA_1024_D_MODEL);
    assert!(w.d2.len() >= HADA_1024_N);
    assert!(w.b2.len() >= HADA_1024_N);
    assert!(w.d3.len() >= HADA_1024_N);
    assert!(w.d4.len() >= HADA_1024_D_MODEL);

    // 1. Conditioning gate: sm[r] = sum_{i=0..768} x[i] * cond_v[i, r], softmax(sm)
    let mut sm = hada_cond_v_768(x, &w.cond_v);
    softmax_inplace(&mut sm);

    // 2. Scale x[0..768] by d1[0..768] and run unpadded 24x32 -> 32x32 Kronecker
    mul_768(x, &w.d1, &mut scratch.z[..HADA_1024_D_MODEL]);
    kron_24in_32out(
        &scratch.z[..HADA_1024_D_MODEL],
        &w.w1a_t,
        &w.w1b,
        &mut scratch.tmp,
        &mut scratch.y,
    );

    // 3. cond[i] = 1.0 + sum_r sm[r] * cond_u[r, i]
    //    z[i] = silu(d2[i] * cond[i] * y[p1[i]] + b2[i])
    hada_cond_u_1024(&sm, &w.cond_u, &mut scratch.tmp);
    hada_post_w1_silu(&scratch.y, p1, &scratch.tmp, &w.d2, &w.b2, &mut scratch.z);

    // 4. y = kron_32x32_at(z, w2a_t, w2b)
    kron_32x32_at(
        &scratch.z,
        &w.w2a_t,
        &w.w2b,
        &mut scratch.tmp,
        &mut scratch.y,
    );

    // 5. z[i] = d3[i] * y[p2[i]]
    hada_post_w2_scale(&scratch.y, p2, &w.d3, &mut scratch.z);

    // 6. Unpadded 32x32 -> 24x32 Kronecker directly into out[..768], then scale by d4[..768]
    kron_32in_24out(&scratch.z, &w.w3a_t, &w.w3b, &mut scratch.tmp, out);
    mul_inplace_768(out, &w.d4);
}

/// Convenience wrapper for [`hada_mlp_768_1024`] using stack-allocated scratch
/// (`12 KiB`, zero heap allocations).
pub fn hada_mlp_768_1024_stack(
    x: &[f32],
    w: &HadaMlpWeights,
    p1: &[usize],
    p2: &[usize],
    out: &mut [f32],
) {
    let mut scratch = HadaMlp1024Scratch::default();
    hada_mlp_768_1024(x, w, p1, p2, &mut scratch, out);
}

#[cfg(target_arch = "x86_64")]
mod simd_x86 {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_div_ps, _mm_loadu_ps, _mm_mul_ps, _mm_set_ps, _mm_set1_ps, _mm_setzero_ps,
        _mm_storeu_ps, _mm_xor_ps, _mm256_add_ps, _mm256_div_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_mul_ps, _mm256_set_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps,
        _mm256_xor_ps,
    };

    use super::{
        HADA_1024_COND_RANK, HADA_1024_D_MODEL, HADA_1024_FACTOR, HADA_1024_N, assert_perm_bounds,
    };
    use crate::kernels::simd_x86::{exp_ps_avx2_fma, exp_ps_sse41};

    #[allow(unsafe_code)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn kron_32x32_avx2_fma(
        z: &[f32; HADA_1024_N],
        a: &[f32],
        b: &[f32],
        tmp: &mut [f32; HADA_1024_N],
        out: &mut [f32; HADA_1024_N],
    ) {
        assert!(a.len() >= HADA_1024_N);
        assert!(b.len() >= HADA_1024_N);

        let b_ptr = b.as_ptr();
        let tmp_ptr = tmp.as_mut_ptr();
        let out_ptr = out.as_mut_ptr();

        // SAFETY: AVX2+FMA enabled by caller; slice lengths verified above
        // (`z/tmp/out == 1024`, `a >= 1024`, `b >= 1024`).
        unsafe {
            // Step 1: tmp[i, 0..32] = sum_{j=0..32} z[i, j] * B[j, 0..32]
            for i in 0..HADA_1024_FACTOR {
                let mut t0 = _mm256_setzero_ps();
                let mut t1 = _mm256_setzero_ps();
                let mut t2 = _mm256_setzero_ps();
                let mut t3 = _mm256_setzero_ps();
                let z_base = i * HADA_1024_FACTOR;
                for j in 0..HADA_1024_FACTOR {
                    let zv = _mm256_set1_ps(z[z_base + j]);
                    let bp = b_ptr.add(j * HADA_1024_FACTOR);
                    t0 = _mm256_fmadd_ps(zv, _mm256_loadu_ps(bp), t0);
                    t1 = _mm256_fmadd_ps(zv, _mm256_loadu_ps(bp.add(8)), t1);
                    t2 = _mm256_fmadd_ps(zv, _mm256_loadu_ps(bp.add(16)), t2);
                    t3 = _mm256_fmadd_ps(zv, _mm256_loadu_ps(bp.add(24)), t3);
                }
                let tp = tmp_ptr.add(z_base);
                _mm256_storeu_ps(tp, t0);
                _mm256_storeu_ps(tp.add(8), t1);
                _mm256_storeu_ps(tp.add(16), t2);
                _mm256_storeu_ps(tp.add(24), t3);
            }

            // Step 2: out[k, 0..32] = sum_{i=0..32} A[i, k] * tmp[i, 0..32]
            for k in 0..HADA_1024_FACTOR {
                let mut o0 = _mm256_setzero_ps();
                let mut o1 = _mm256_setzero_ps();
                let mut o2 = _mm256_setzero_ps();
                let mut o3 = _mm256_setzero_ps();
                for i in 0..HADA_1024_FACTOR {
                    let av = _mm256_set1_ps(a[i * HADA_1024_FACTOR + k]);
                    let tp = tmp_ptr.add(i * HADA_1024_FACTOR);
                    o0 = _mm256_fmadd_ps(av, _mm256_loadu_ps(tp), o0);
                    o1 = _mm256_fmadd_ps(av, _mm256_loadu_ps(tp.add(8)), o1);
                    o2 = _mm256_fmadd_ps(av, _mm256_loadu_ps(tp.add(16)), o2);
                    o3 = _mm256_fmadd_ps(av, _mm256_loadu_ps(tp.add(24)), o3);
                }
                let op = out_ptr.add(k * HADA_1024_FACTOR);
                _mm256_storeu_ps(op, o0);
                _mm256_storeu_ps(op.add(8), o1);
                _mm256_storeu_ps(op.add(16), o2);
                _mm256_storeu_ps(op.add(24), o3);
            }
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sse4.1")]
    pub unsafe fn kron_32x32_sse41(
        z: &[f32; HADA_1024_N],
        a: &[f32],
        b: &[f32],
        tmp: &mut [f32; HADA_1024_N],
        out: &mut [f32; HADA_1024_N],
    ) {
        assert!(a.len() >= HADA_1024_N);
        assert!(b.len() >= HADA_1024_N);

        let b_ptr = b.as_ptr();
        let tmp_ptr = tmp.as_mut_ptr();
        let out_ptr = out.as_mut_ptr();

        // SAFETY: SSE4.1 enabled by caller; slice lengths verified above
        // (`z/tmp/out == 1024`, `a >= 1024`, `b >= 1024`).
        unsafe {
            // Step 1: tmp[i, 0..32] = sum_{j=0..32} z[i, j] * B[j, 0..32]
            // Keep all 32 floats in 8 XMM registers (zero spills).
            for i in 0..HADA_1024_FACTOR {
                let mut t0 = _mm_setzero_ps();
                let mut t1 = _mm_setzero_ps();
                let mut t2 = _mm_setzero_ps();
                let mut t3 = _mm_setzero_ps();
                let mut t4 = _mm_setzero_ps();
                let mut t5 = _mm_setzero_ps();
                let mut t6 = _mm_setzero_ps();
                let mut t7 = _mm_setzero_ps();
                let z_base = i * HADA_1024_FACTOR;
                for j in 0..HADA_1024_FACTOR {
                    let zv = _mm_set1_ps(z[z_base + j]);
                    let bp = b_ptr.add(j * HADA_1024_FACTOR);
                    t0 = _mm_add_ps(t0, _mm_mul_ps(zv, _mm_loadu_ps(bp)));
                    t1 = _mm_add_ps(t1, _mm_mul_ps(zv, _mm_loadu_ps(bp.add(4))));
                    t2 = _mm_add_ps(t2, _mm_mul_ps(zv, _mm_loadu_ps(bp.add(8))));
                    t3 = _mm_add_ps(t3, _mm_mul_ps(zv, _mm_loadu_ps(bp.add(12))));
                    t4 = _mm_add_ps(t4, _mm_mul_ps(zv, _mm_loadu_ps(bp.add(16))));
                    t5 = _mm_add_ps(t5, _mm_mul_ps(zv, _mm_loadu_ps(bp.add(20))));
                    t6 = _mm_add_ps(t6, _mm_mul_ps(zv, _mm_loadu_ps(bp.add(24))));
                    t7 = _mm_add_ps(t7, _mm_mul_ps(zv, _mm_loadu_ps(bp.add(28))));
                }
                let tp = tmp_ptr.add(z_base);
                _mm_storeu_ps(tp, t0);
                _mm_storeu_ps(tp.add(4), t1);
                _mm_storeu_ps(tp.add(8), t2);
                _mm_storeu_ps(tp.add(12), t3);
                _mm_storeu_ps(tp.add(16), t4);
                _mm_storeu_ps(tp.add(20), t5);
                _mm_storeu_ps(tp.add(24), t6);
                _mm_storeu_ps(tp.add(28), t7);
            }

            // Step 2: out[k, 0..32] = sum_{i=0..32} A[i, k] * tmp[i, 0..32]
            for k in 0..HADA_1024_FACTOR {
                let mut o0 = _mm_setzero_ps();
                let mut o1 = _mm_setzero_ps();
                let mut o2 = _mm_setzero_ps();
                let mut o3 = _mm_setzero_ps();
                let mut o4 = _mm_setzero_ps();
                let mut o5 = _mm_setzero_ps();
                let mut o6 = _mm_setzero_ps();
                let mut o7 = _mm_setzero_ps();
                for i in 0..HADA_1024_FACTOR {
                    let av = _mm_set1_ps(a[i * HADA_1024_FACTOR + k]);
                    let tp = tmp_ptr.add(i * HADA_1024_FACTOR);
                    o0 = _mm_add_ps(o0, _mm_mul_ps(av, _mm_loadu_ps(tp)));
                    o1 = _mm_add_ps(o1, _mm_mul_ps(av, _mm_loadu_ps(tp.add(4))));
                    o2 = _mm_add_ps(o2, _mm_mul_ps(av, _mm_loadu_ps(tp.add(8))));
                    o3 = _mm_add_ps(o3, _mm_mul_ps(av, _mm_loadu_ps(tp.add(12))));
                    o4 = _mm_add_ps(o4, _mm_mul_ps(av, _mm_loadu_ps(tp.add(16))));
                    o5 = _mm_add_ps(o5, _mm_mul_ps(av, _mm_loadu_ps(tp.add(20))));
                    o6 = _mm_add_ps(o6, _mm_mul_ps(av, _mm_loadu_ps(tp.add(24))));
                    o7 = _mm_add_ps(o7, _mm_mul_ps(av, _mm_loadu_ps(tp.add(28))));
                }
                let op = out_ptr.add(k * HADA_1024_FACTOR);
                _mm_storeu_ps(op, o0);
                _mm_storeu_ps(op.add(4), o1);
                _mm_storeu_ps(op.add(8), o2);
                _mm_storeu_ps(op.add(12), o3);
                _mm_storeu_ps(op.add(16), o4);
                _mm_storeu_ps(op.add(20), o5);
                _mm_storeu_ps(op.add(24), o6);
                _mm_storeu_ps(op.add(28), o7);
            }
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn kron_rect_at_avx2_fma<const IN_ROWS: usize, const OUT_ROWS: usize>(
        z: &[f32],
        a_t: &[f32],
        b: &[f32],
        tmp: &mut [f32; HADA_1024_N],
        out: &mut [f32],
    ) {
        assert!(IN_ROWS <= HADA_1024_FACTOR && IN_ROWS % 2 == 0);
        assert!(OUT_ROWS <= HADA_1024_FACTOR && OUT_ROWS % 2 == 0);
        assert!(z.len() >= IN_ROWS * HADA_1024_FACTOR);
        assert!(a_t.len() >= OUT_ROWS * HADA_1024_FACTOR);
        assert!(b.len() >= HADA_1024_N);
        assert!(out.len() >= OUT_ROWS * HADA_1024_FACTOR);

        let z_ptr = z.as_ptr();
        let at_ptr = a_t.as_ptr();
        let b_ptr = b.as_ptr();
        let tmp_ptr = tmp.as_mut_ptr();
        let out_ptr = out.as_mut_ptr();

        // SAFETY: AVX2+FMA enabled by caller; slice bounds and even row counts verified above.
        unsafe {
            // Step 1: tmp[i, 0..32] = sum_{j=0..32} z[i, j] * B[j, 0..32] for i in 0..IN_ROWS.
            // Process 2 rows at a time (8 YMM accumulators) to halve B loads and saturate FMA ports.
            let mut i = 0usize;
            while i < IN_ROWS {
                let mut t0 = _mm256_setzero_ps();
                let mut t1 = _mm256_setzero_ps();
                let mut t2 = _mm256_setzero_ps();
                let mut t3 = _mm256_setzero_ps();
                let mut u0 = _mm256_setzero_ps();
                let mut u1 = _mm256_setzero_ps();
                let mut u2 = _mm256_setzero_ps();
                let mut u3 = _mm256_setzero_ps();

                let z_row0 = z_ptr.add(i * HADA_1024_FACTOR);
                let z_row1 = z_ptr.add((i + 1) * HADA_1024_FACTOR);
                for j in 0..HADA_1024_FACTOR {
                    let bp = b_ptr.add(j * HADA_1024_FACTOR);
                    let b0 = _mm256_loadu_ps(bp);
                    let b1 = _mm256_loadu_ps(bp.add(8));
                    let b2 = _mm256_loadu_ps(bp.add(16));
                    let b3 = _mm256_loadu_ps(bp.add(24));

                    let zv0 = _mm256_set1_ps(*z_row0.add(j));
                    let zv1 = _mm256_set1_ps(*z_row1.add(j));

                    t0 = _mm256_fmadd_ps(zv0, b0, t0);
                    t1 = _mm256_fmadd_ps(zv0, b1, t1);
                    t2 = _mm256_fmadd_ps(zv0, b2, t2);
                    t3 = _mm256_fmadd_ps(zv0, b3, t3);

                    u0 = _mm256_fmadd_ps(zv1, b0, u0);
                    u1 = _mm256_fmadd_ps(zv1, b1, u1);
                    u2 = _mm256_fmadd_ps(zv1, b2, u2);
                    u3 = _mm256_fmadd_ps(zv1, b3, u3);
                }

                let tp0 = tmp_ptr.add(i * HADA_1024_FACTOR);
                _mm256_storeu_ps(tp0, t0);
                _mm256_storeu_ps(tp0.add(8), t1);
                _mm256_storeu_ps(tp0.add(16), t2);
                _mm256_storeu_ps(tp0.add(24), t3);

                let tp1 = tmp_ptr.add((i + 1) * HADA_1024_FACTOR);
                _mm256_storeu_ps(tp1, u0);
                _mm256_storeu_ps(tp1.add(8), u1);
                _mm256_storeu_ps(tp1.add(16), u2);
                _mm256_storeu_ps(tp1.add(24), u3);

                i += 2;
            }

            // Step 2: out[k, 0..32] = sum_{i=0..IN_ROWS} A^T[k, i] * tmp[i, 0..32] for k in 0..OUT_ROWS.
            // Process 2 output rows at a time with unit-stride loads from pre-transposed A^T.
            let mut k = 0usize;
            while k < OUT_ROWS {
                let mut o0 = _mm256_setzero_ps();
                let mut o1 = _mm256_setzero_ps();
                let mut o2 = _mm256_setzero_ps();
                let mut o3 = _mm256_setzero_ps();
                let mut p0 = _mm256_setzero_ps();
                let mut p1 = _mm256_setzero_ps();
                let mut p2 = _mm256_setzero_ps();
                let mut p3 = _mm256_setzero_ps();

                let at_row0 = at_ptr.add(k * HADA_1024_FACTOR);
                let at_row1 = at_ptr.add((k + 1) * HADA_1024_FACTOR);
                for i in 0..IN_ROWS {
                    let tp = tmp_ptr.add(i * HADA_1024_FACTOR);
                    let v0 = _mm256_loadu_ps(tp);
                    let v1 = _mm256_loadu_ps(tp.add(8));
                    let v2 = _mm256_loadu_ps(tp.add(16));
                    let v3 = _mm256_loadu_ps(tp.add(24));

                    let av0 = _mm256_set1_ps(*at_row0.add(i));
                    let av1 = _mm256_set1_ps(*at_row1.add(i));

                    o0 = _mm256_fmadd_ps(av0, v0, o0);
                    o1 = _mm256_fmadd_ps(av0, v1, o1);
                    o2 = _mm256_fmadd_ps(av0, v2, o2);
                    o3 = _mm256_fmadd_ps(av0, v3, o3);

                    p0 = _mm256_fmadd_ps(av1, v0, p0);
                    p1 = _mm256_fmadd_ps(av1, v1, p1);
                    p2 = _mm256_fmadd_ps(av1, v2, p2);
                    p3 = _mm256_fmadd_ps(av1, v3, p3);
                }

                let op0 = out_ptr.add(k * HADA_1024_FACTOR);
                _mm256_storeu_ps(op0, o0);
                _mm256_storeu_ps(op0.add(8), o1);
                _mm256_storeu_ps(op0.add(16), o2);
                _mm256_storeu_ps(op0.add(24), o3);

                let op1 = out_ptr.add((k + 1) * HADA_1024_FACTOR);
                _mm256_storeu_ps(op1, p0);
                _mm256_storeu_ps(op1.add(8), p1);
                _mm256_storeu_ps(op1.add(16), p2);
                _mm256_storeu_ps(op1.add(24), p3);

                k += 2;
            }
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sse4.1")]
    pub unsafe fn kron_rect_at_sse41<const IN_ROWS: usize, const OUT_ROWS: usize>(
        z: &[f32],
        a_t: &[f32],
        b: &[f32],
        tmp: &mut [f32; HADA_1024_N],
        out: &mut [f32],
    ) {
        assert!(IN_ROWS <= HADA_1024_FACTOR);
        assert!(OUT_ROWS <= HADA_1024_FACTOR);
        assert!(z.len() >= IN_ROWS * HADA_1024_FACTOR);
        assert!(a_t.len() >= OUT_ROWS * HADA_1024_FACTOR);
        assert!(b.len() >= HADA_1024_N);
        assert!(out.len() >= OUT_ROWS * HADA_1024_FACTOR);

        let z_ptr = z.as_ptr();
        let at_ptr = a_t.as_ptr();
        let b_ptr = b.as_ptr();
        let tmp_ptr = tmp.as_mut_ptr();
        let out_ptr = out.as_mut_ptr();

        // SAFETY: SSE4.1 enabled by caller; slice bounds verified above.
        unsafe {
            // Step 1: tmp[i, 0..32] = sum_{j=0..32} z[i, j] * B[j, 0..32] for i in 0..IN_ROWS.
            // Keep all 32 floats in 8 XMM registers (zero spills).
            for i in 0..IN_ROWS {
                let mut t0 = _mm_setzero_ps();
                let mut t1 = _mm_setzero_ps();
                let mut t2 = _mm_setzero_ps();
                let mut t3 = _mm_setzero_ps();
                let mut t4 = _mm_setzero_ps();
                let mut t5 = _mm_setzero_ps();
                let mut t6 = _mm_setzero_ps();
                let mut t7 = _mm_setzero_ps();
                let z_row = z_ptr.add(i * HADA_1024_FACTOR);
                for j in 0..HADA_1024_FACTOR {
                    let zv = _mm_set1_ps(*z_row.add(j));
                    let bp = b_ptr.add(j * HADA_1024_FACTOR);
                    t0 = _mm_add_ps(t0, _mm_mul_ps(zv, _mm_loadu_ps(bp)));
                    t1 = _mm_add_ps(t1, _mm_mul_ps(zv, _mm_loadu_ps(bp.add(4))));
                    t2 = _mm_add_ps(t2, _mm_mul_ps(zv, _mm_loadu_ps(bp.add(8))));
                    t3 = _mm_add_ps(t3, _mm_mul_ps(zv, _mm_loadu_ps(bp.add(12))));
                    t4 = _mm_add_ps(t4, _mm_mul_ps(zv, _mm_loadu_ps(bp.add(16))));
                    t5 = _mm_add_ps(t5, _mm_mul_ps(zv, _mm_loadu_ps(bp.add(20))));
                    t6 = _mm_add_ps(t6, _mm_mul_ps(zv, _mm_loadu_ps(bp.add(24))));
                    t7 = _mm_add_ps(t7, _mm_mul_ps(zv, _mm_loadu_ps(bp.add(28))));
                }
                let tp = tmp_ptr.add(i * HADA_1024_FACTOR);
                _mm_storeu_ps(tp, t0);
                _mm_storeu_ps(tp.add(4), t1);
                _mm_storeu_ps(tp.add(8), t2);
                _mm_storeu_ps(tp.add(12), t3);
                _mm_storeu_ps(tp.add(16), t4);
                _mm_storeu_ps(tp.add(20), t5);
                _mm_storeu_ps(tp.add(24), t6);
                _mm_storeu_ps(tp.add(28), t7);
            }

            // Step 2: out[k, 0..32] = sum_{i=0..IN_ROWS} A^T[k, i] * tmp[i, 0..32] for k in 0..OUT_ROWS.
            for k in 0..OUT_ROWS {
                let mut o0 = _mm_setzero_ps();
                let mut o1 = _mm_setzero_ps();
                let mut o2 = _mm_setzero_ps();
                let mut o3 = _mm_setzero_ps();
                let mut o4 = _mm_setzero_ps();
                let mut o5 = _mm_setzero_ps();
                let mut o6 = _mm_setzero_ps();
                let mut o7 = _mm_setzero_ps();
                let at_row = at_ptr.add(k * HADA_1024_FACTOR);
                for i in 0..IN_ROWS {
                    let av = _mm_set1_ps(*at_row.add(i));
                    let tp = tmp_ptr.add(i * HADA_1024_FACTOR);
                    o0 = _mm_add_ps(o0, _mm_mul_ps(av, _mm_loadu_ps(tp)));
                    o1 = _mm_add_ps(o1, _mm_mul_ps(av, _mm_loadu_ps(tp.add(4))));
                    o2 = _mm_add_ps(o2, _mm_mul_ps(av, _mm_loadu_ps(tp.add(8))));
                    o3 = _mm_add_ps(o3, _mm_mul_ps(av, _mm_loadu_ps(tp.add(12))));
                    o4 = _mm_add_ps(o4, _mm_mul_ps(av, _mm_loadu_ps(tp.add(16))));
                    o5 = _mm_add_ps(o5, _mm_mul_ps(av, _mm_loadu_ps(tp.add(20))));
                    o6 = _mm_add_ps(o6, _mm_mul_ps(av, _mm_loadu_ps(tp.add(24))));
                    o7 = _mm_add_ps(o7, _mm_mul_ps(av, _mm_loadu_ps(tp.add(28))));
                }
                let op = out_ptr.add(k * HADA_1024_FACTOR);
                _mm_storeu_ps(op, o0);
                _mm_storeu_ps(op.add(4), o1);
                _mm_storeu_ps(op.add(8), o2);
                _mm_storeu_ps(op.add(12), o3);
                _mm_storeu_ps(op.add(16), o4);
                _mm_storeu_ps(op.add(20), o5);
                _mm_storeu_ps(op.add(24), o6);
                _mm_storeu_ps(op.add(28), o7);
            }
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn hada_cond_v_768_avx2_fma(
        x: &[f32],
        cond_v: &[f32],
    ) -> [f32; HADA_1024_COND_RANK] {
        assert!(x.len() >= HADA_1024_D_MODEL);
        assert!(cond_v.len() >= HADA_1024_D_MODEL * HADA_1024_COND_RANK);
        let x_ptr = x.as_ptr();
        let cv_ptr = cond_v.as_ptr();

        // SAFETY: AVX2+FMA enabled by caller; bounds verified above
        // (`x >= 768`, `cond_v >= 768 * 8 = 6144`).
        unsafe {
            let mut acc = _mm256_setzero_ps();
            let mut i = 0usize;
            while i < HADA_1024_D_MODEL {
                acc = _mm256_fmadd_ps(
                    _mm256_set1_ps(*x_ptr.add(i)),
                    _mm256_loadu_ps(cv_ptr.add(i * HADA_1024_COND_RANK)),
                    acc,
                );
                i += 1;
            }
            let mut out = [0.0f32; HADA_1024_COND_RANK];
            _mm256_storeu_ps(out.as_mut_ptr(), acc);
            out
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sse4.1")]
    pub unsafe fn hada_cond_v_768_sse41(x: &[f32], cond_v: &[f32]) -> [f32; HADA_1024_COND_RANK] {
        assert!(x.len() >= HADA_1024_D_MODEL);
        assert!(cond_v.len() >= HADA_1024_D_MODEL * HADA_1024_COND_RANK);
        let x_ptr = x.as_ptr();
        let cv_ptr = cond_v.as_ptr();

        // SAFETY: SSE4.1 enabled by caller; bounds verified above
        // (`x >= 768`, `cond_v >= 768 * 8 = 6144`).
        unsafe {
            let mut acc0 = _mm_setzero_ps();
            let mut acc1 = _mm_setzero_ps();
            let mut i = 0usize;
            while i < HADA_1024_D_MODEL {
                let xv = _mm_set1_ps(*x_ptr.add(i));
                let row = cv_ptr.add(i * HADA_1024_COND_RANK);
                acc0 = _mm_add_ps(acc0, _mm_mul_ps(xv, _mm_loadu_ps(row)));
                acc1 = _mm_add_ps(acc1, _mm_mul_ps(xv, _mm_loadu_ps(row.add(4))));
                i += 1;
            }
            let mut out = [0.0f32; HADA_1024_COND_RANK];
            _mm_storeu_ps(out.as_mut_ptr(), acc0);
            _mm_storeu_ps(out.as_mut_ptr().add(4), acc1);
            out
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn hada_cond_u_1024_avx2_fma(
        sm: &[f32; HADA_1024_COND_RANK],
        cond_u: &[f32],
        out: &mut [f32; HADA_1024_N],
    ) {
        assert!(cond_u.len() >= HADA_1024_COND_RANK * HADA_1024_N);
        let cu_ptr = cond_u.as_ptr();
        let o_ptr = out.as_mut_ptr();

        // SAFETY: AVX2+FMA enabled by caller; bounds verified above
        // (`cond_u >= 8 * 1024 = 8192`, `out == 1024`).
        unsafe {
            let ones = _mm256_set1_ps(1.0);
            let s0 = _mm256_set1_ps(sm[0]);
            let s1 = _mm256_set1_ps(sm[1]);
            let s2 = _mm256_set1_ps(sm[2]);
            let s3 = _mm256_set1_ps(sm[3]);
            let s4 = _mm256_set1_ps(sm[4]);
            let s5 = _mm256_set1_ps(sm[5]);
            let s6 = _mm256_set1_ps(sm[6]);
            let s7 = _mm256_set1_ps(sm[7]);

            let mut i = 0usize;
            while i < HADA_1024_N {
                let mut c = _mm256_fmadd_ps(s0, _mm256_loadu_ps(cu_ptr.add(i)), ones);
                c = _mm256_fmadd_ps(s1, _mm256_loadu_ps(cu_ptr.add(HADA_1024_N + i)), c);
                c = _mm256_fmadd_ps(s2, _mm256_loadu_ps(cu_ptr.add(2 * HADA_1024_N + i)), c);
                c = _mm256_fmadd_ps(s3, _mm256_loadu_ps(cu_ptr.add(3 * HADA_1024_N + i)), c);
                c = _mm256_fmadd_ps(s4, _mm256_loadu_ps(cu_ptr.add(4 * HADA_1024_N + i)), c);
                c = _mm256_fmadd_ps(s5, _mm256_loadu_ps(cu_ptr.add(5 * HADA_1024_N + i)), c);
                c = _mm256_fmadd_ps(s6, _mm256_loadu_ps(cu_ptr.add(6 * HADA_1024_N + i)), c);
                c = _mm256_fmadd_ps(s7, _mm256_loadu_ps(cu_ptr.add(7 * HADA_1024_N + i)), c);
                _mm256_storeu_ps(o_ptr.add(i), c);
                i += 8;
            }
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sse4.1")]
    pub unsafe fn hada_cond_u_1024_sse41(
        sm: &[f32; HADA_1024_COND_RANK],
        cond_u: &[f32],
        out: &mut [f32; HADA_1024_N],
    ) {
        assert!(cond_u.len() >= HADA_1024_COND_RANK * HADA_1024_N);
        let cu_ptr = cond_u.as_ptr();
        let o_ptr = out.as_mut_ptr();

        // SAFETY: SSE4.1 enabled by caller; bounds verified above
        // (`cond_u >= 8 * 1024 = 8192`, `out == 1024`).
        unsafe {
            let ones = _mm_set1_ps(1.0);
            let s0 = _mm_set1_ps(sm[0]);
            let s1 = _mm_set1_ps(sm[1]);
            let s2 = _mm_set1_ps(sm[2]);
            let s3 = _mm_set1_ps(sm[3]);
            let s4 = _mm_set1_ps(sm[4]);
            let s5 = _mm_set1_ps(sm[5]);
            let s6 = _mm_set1_ps(sm[6]);
            let s7 = _mm_set1_ps(sm[7]);

            let mut i = 0usize;
            while i < HADA_1024_N {
                let mut c = _mm_add_ps(ones, _mm_mul_ps(s0, _mm_loadu_ps(cu_ptr.add(i))));
                c = _mm_add_ps(c, _mm_mul_ps(s1, _mm_loadu_ps(cu_ptr.add(HADA_1024_N + i))));
                c = _mm_add_ps(
                    c,
                    _mm_mul_ps(s2, _mm_loadu_ps(cu_ptr.add(2 * HADA_1024_N + i))),
                );
                c = _mm_add_ps(
                    c,
                    _mm_mul_ps(s3, _mm_loadu_ps(cu_ptr.add(3 * HADA_1024_N + i))),
                );
                c = _mm_add_ps(
                    c,
                    _mm_mul_ps(s4, _mm_loadu_ps(cu_ptr.add(4 * HADA_1024_N + i))),
                );
                c = _mm_add_ps(
                    c,
                    _mm_mul_ps(s5, _mm_loadu_ps(cu_ptr.add(5 * HADA_1024_N + i))),
                );
                c = _mm_add_ps(
                    c,
                    _mm_mul_ps(s6, _mm_loadu_ps(cu_ptr.add(6 * HADA_1024_N + i))),
                );
                c = _mm_add_ps(
                    c,
                    _mm_mul_ps(s7, _mm_loadu_ps(cu_ptr.add(7 * HADA_1024_N + i))),
                );
                _mm_storeu_ps(o_ptr.add(i), c);
                i += 4;
            }
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn hada_post_w1_silu_avx2_fma(
        y: &[f32; HADA_1024_N],
        p1: &[usize],
        cond: &[f32; HADA_1024_N],
        d2: &[f32],
        b2: &[f32],
        z: &mut [f32; HADA_1024_N],
    ) {
        assert_perm_bounds(p1);
        assert!(d2.len() >= HADA_1024_N);
        assert!(b2.len() >= HADA_1024_N);

        let y_ptr = y.as_ptr();
        let p_ptr = p1.as_ptr();
        let c_ptr = cond.as_ptr();
        let d2_ptr = d2.as_ptr();
        let b2_ptr = b2.as_ptr();
        let z_ptr = z.as_mut_ptr();

        // SAFETY: AVX2+FMA enabled by caller; `p1[..1024] < 1024` and all slice
        // lengths `>= 1024` verified above.
        unsafe {
            let neg_zero = _mm256_set1_ps(-0.0);
            let ones = _mm256_set1_ps(1.0);
            let mut i = 0usize;
            while i < HADA_1024_N {
                let yv = _mm256_set_ps(
                    *y_ptr.add(*p_ptr.add(i + 7)),
                    *y_ptr.add(*p_ptr.add(i + 6)),
                    *y_ptr.add(*p_ptr.add(i + 5)),
                    *y_ptr.add(*p_ptr.add(i + 4)),
                    *y_ptr.add(*p_ptr.add(i + 3)),
                    *y_ptr.add(*p_ptr.add(i + 2)),
                    *y_ptr.add(*p_ptr.add(i + 1)),
                    *y_ptr.add(*p_ptr.add(i)),
                );
                let scale = _mm256_mul_ps(
                    _mm256_loadu_ps(d2_ptr.add(i)),
                    _mm256_loadu_ps(c_ptr.add(i)),
                );
                let pre = _mm256_fmadd_ps(scale, yv, _mm256_loadu_ps(b2_ptr.add(i)));
                let ex = exp_ps_avx2_fma(_mm256_xor_ps(pre, neg_zero));
                let res = _mm256_div_ps(pre, _mm256_add_ps(ones, ex));
                _mm256_storeu_ps(z_ptr.add(i), res);
                i += 8;
            }
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sse4.1")]
    pub unsafe fn hada_post_w1_silu_sse41(
        y: &[f32; HADA_1024_N],
        p1: &[usize],
        cond: &[f32; HADA_1024_N],
        d2: &[f32],
        b2: &[f32],
        z: &mut [f32; HADA_1024_N],
    ) {
        assert_perm_bounds(p1);
        assert!(d2.len() >= HADA_1024_N);
        assert!(b2.len() >= HADA_1024_N);

        let y_ptr = y.as_ptr();
        let p_ptr = p1.as_ptr();
        let c_ptr = cond.as_ptr();
        let d2_ptr = d2.as_ptr();
        let b2_ptr = b2.as_ptr();
        let z_ptr = z.as_mut_ptr();

        // SAFETY: SSE4.1 enabled by caller; `p1[..1024] < 1024` and all slice
        // lengths `>= 1024` verified above.
        unsafe {
            let neg_zero = _mm_set1_ps(-0.0);
            let ones = _mm_set1_ps(1.0);
            let mut i = 0usize;
            while i < HADA_1024_N {
                let yv = _mm_set_ps(
                    *y_ptr.add(*p_ptr.add(i + 3)),
                    *y_ptr.add(*p_ptr.add(i + 2)),
                    *y_ptr.add(*p_ptr.add(i + 1)),
                    *y_ptr.add(*p_ptr.add(i)),
                );
                let scale = _mm_mul_ps(_mm_loadu_ps(d2_ptr.add(i)), _mm_loadu_ps(c_ptr.add(i)));
                let pre = _mm_add_ps(_mm_mul_ps(scale, yv), _mm_loadu_ps(b2_ptr.add(i)));
                let ex = exp_ps_sse41(_mm_xor_ps(pre, neg_zero));
                let res = _mm_div_ps(pre, _mm_add_ps(ones, ex));
                _mm_storeu_ps(z_ptr.add(i), res);
                i += 4;
            }
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn hada_post_w2_scale_avx2_fma(
        y: &[f32; HADA_1024_N],
        p2: &[usize],
        d3: &[f32],
        z: &mut [f32; HADA_1024_N],
    ) {
        assert_perm_bounds(p2);
        assert!(d3.len() >= HADA_1024_N);

        let y_ptr = y.as_ptr();
        let p_ptr = p2.as_ptr();
        let d3_ptr = d3.as_ptr();
        let z_ptr = z.as_mut_ptr();

        // SAFETY: AVX2+FMA enabled by caller; `p2[..1024] < 1024` and `d3.len() >= 1024` verified.
        unsafe {
            let mut i = 0usize;
            while i < HADA_1024_N {
                let yv = _mm256_set_ps(
                    *y_ptr.add(*p_ptr.add(i + 7)),
                    *y_ptr.add(*p_ptr.add(i + 6)),
                    *y_ptr.add(*p_ptr.add(i + 5)),
                    *y_ptr.add(*p_ptr.add(i + 4)),
                    *y_ptr.add(*p_ptr.add(i + 3)),
                    *y_ptr.add(*p_ptr.add(i + 2)),
                    *y_ptr.add(*p_ptr.add(i + 1)),
                    *y_ptr.add(*p_ptr.add(i)),
                );
                let res = _mm256_mul_ps(_mm256_loadu_ps(d3_ptr.add(i)), yv);
                _mm256_storeu_ps(z_ptr.add(i), res);
                i += 8;
            }
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sse4.1")]
    pub unsafe fn hada_post_w2_scale_sse41(
        y: &[f32; HADA_1024_N],
        p2: &[usize],
        d3: &[f32],
        z: &mut [f32; HADA_1024_N],
    ) {
        assert_perm_bounds(p2);
        assert!(d3.len() >= HADA_1024_N);

        let y_ptr = y.as_ptr();
        let p_ptr = p2.as_ptr();
        let d3_ptr = d3.as_ptr();
        let z_ptr = z.as_mut_ptr();

        // SAFETY: SSE4.1 enabled by caller; `p2[..1024] < 1024` and `d3.len() >= 1024` verified.
        unsafe {
            let mut i = 0usize;
            while i < HADA_1024_N {
                let yv = _mm_set_ps(
                    *y_ptr.add(*p_ptr.add(i + 3)),
                    *y_ptr.add(*p_ptr.add(i + 2)),
                    *y_ptr.add(*p_ptr.add(i + 1)),
                    *y_ptr.add(*p_ptr.add(i)),
                );
                let res = _mm_mul_ps(_mm_loadu_ps(d3_ptr.add(i)), yv);
                _mm_storeu_ps(z_ptr.add(i), res);
                i += 4;
            }
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn mul_768_avx2_fma(a: &[f32], b: &[f32], dst: &mut [f32]) {
        assert!(a.len() >= HADA_1024_D_MODEL);
        assert!(b.len() >= HADA_1024_D_MODEL);
        assert!(dst.len() >= HADA_1024_D_MODEL);
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();
        let d_ptr = dst.as_mut_ptr();
        // SAFETY: AVX2+FMA enabled by caller; all slice lengths `>= 768` verified above.
        unsafe {
            let mut i = 0usize;
            while i < HADA_1024_D_MODEL {
                let v = _mm256_mul_ps(_mm256_loadu_ps(a_ptr.add(i)), _mm256_loadu_ps(b_ptr.add(i)));
                _mm256_storeu_ps(d_ptr.add(i), v);
                i += 8;
            }
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sse4.1")]
    pub unsafe fn mul_768_sse41(a: &[f32], b: &[f32], dst: &mut [f32]) {
        assert!(a.len() >= HADA_1024_D_MODEL);
        assert!(b.len() >= HADA_1024_D_MODEL);
        assert!(dst.len() >= HADA_1024_D_MODEL);
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();
        let d_ptr = dst.as_mut_ptr();
        // SAFETY: SSE4.1 enabled by caller; all slice lengths `>= 768` verified above.
        unsafe {
            let mut i = 0usize;
            while i < HADA_1024_D_MODEL {
                let v = _mm_mul_ps(_mm_loadu_ps(a_ptr.add(i)), _mm_loadu_ps(b_ptr.add(i)));
                _mm_storeu_ps(d_ptr.add(i), v);
                i += 4;
            }
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn mul_inplace_768_avx2_fma(dst: &mut [f32], scale: &[f32]) {
        assert!(dst.len() >= HADA_1024_D_MODEL);
        assert!(scale.len() >= HADA_1024_D_MODEL);
        let d_ptr = dst.as_mut_ptr();
        let s_ptr = scale.as_ptr();
        // SAFETY: AVX2+FMA enabled by caller; all slice lengths `>= 768` verified above.
        unsafe {
            let mut i = 0usize;
            while i < HADA_1024_D_MODEL {
                let v = _mm256_mul_ps(_mm256_loadu_ps(d_ptr.add(i)), _mm256_loadu_ps(s_ptr.add(i)));
                _mm256_storeu_ps(d_ptr.add(i), v);
                i += 8;
            }
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "sse4.1")]
    pub unsafe fn mul_inplace_768_sse41(dst: &mut [f32], scale: &[f32]) {
        assert!(dst.len() >= HADA_1024_D_MODEL);
        assert!(scale.len() >= HADA_1024_D_MODEL);
        let d_ptr = dst.as_mut_ptr();
        let s_ptr = scale.as_ptr();
        // SAFETY: SSE4.1 enabled by caller; all slice lengths `>= 768` verified above.
        unsafe {
            let mut i = 0usize;
            while i < HADA_1024_D_MODEL {
                let v = _mm_mul_ps(_mm_loadu_ps(d_ptr.add(i)), _mm_loadu_ps(s_ptr.add(i)));
                _mm_storeu_ps(d_ptr.add(i), v);
                i += 4;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod simd_aarch64 {
    use std::arch::aarch64::{
        vaddq_f32, vdivq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32, vmulq_f32, vnegq_f32, vst1q_f32,
    };

    use super::{
        HADA_1024_COND_RANK, HADA_1024_D_MODEL, HADA_1024_FACTOR, HADA_1024_N, assert_perm_bounds,
    };
    use crate::kernels::simd_aarch64::exp_f32_neon;

    #[allow(unsafe_code)]
    #[target_feature(enable = "neon")]
    pub unsafe fn kron_32x32_neon(
        z: &[f32; HADA_1024_N],
        a: &[f32],
        b: &[f32],
        tmp: &mut [f32; HADA_1024_N],
        out: &mut [f32; HADA_1024_N],
    ) {
        assert!(a.len() >= HADA_1024_N);
        assert!(b.len() >= HADA_1024_N);

        let b_ptr = b.as_ptr();
        let tmp_ptr = tmp.as_mut_ptr();
        let out_ptr = out.as_mut_ptr();

        // SAFETY: NEON enabled by caller; slice lengths verified above
        // (`z/tmp/out == 1024`, `a >= 1024`, `b >= 1024`).
        unsafe {
            // Step 1: tmp[i, 0..32] = sum_{j=0..32} z[i, j] * B[j, 0..32]
            for i in 0..HADA_1024_FACTOR {
                let mut t0 = vdupq_n_f32(0.0);
                let mut t1 = vdupq_n_f32(0.0);
                let mut t2 = vdupq_n_f32(0.0);
                let mut t3 = vdupq_n_f32(0.0);
                let mut t4 = vdupq_n_f32(0.0);
                let mut t5 = vdupq_n_f32(0.0);
                let mut t6 = vdupq_n_f32(0.0);
                let mut t7 = vdupq_n_f32(0.0);
                let z_base = i * HADA_1024_FACTOR;
                for j in 0..HADA_1024_FACTOR {
                    let zv = vdupq_n_f32(z[z_base + j]);
                    let bp = b_ptr.add(j * HADA_1024_FACTOR);
                    t0 = vfmaq_f32(t0, zv, vld1q_f32(bp));
                    t1 = vfmaq_f32(t1, zv, vld1q_f32(bp.add(4)));
                    t2 = vfmaq_f32(t2, zv, vld1q_f32(bp.add(8)));
                    t3 = vfmaq_f32(t3, zv, vld1q_f32(bp.add(12)));
                    t4 = vfmaq_f32(t4, zv, vld1q_f32(bp.add(16)));
                    t5 = vfmaq_f32(t5, zv, vld1q_f32(bp.add(20)));
                    t6 = vfmaq_f32(t6, zv, vld1q_f32(bp.add(24)));
                    t7 = vfmaq_f32(t7, zv, vld1q_f32(bp.add(28)));
                }
                let tp = tmp_ptr.add(z_base);
                vst1q_f32(tp, t0);
                vst1q_f32(tp.add(4), t1);
                vst1q_f32(tp.add(8), t2);
                vst1q_f32(tp.add(12), t3);
                vst1q_f32(tp.add(16), t4);
                vst1q_f32(tp.add(20), t5);
                vst1q_f32(tp.add(24), t6);
                vst1q_f32(tp.add(28), t7);
            }

            // Step 2: out[k, 0..32] = sum_{i=0..32} A[i, k] * tmp[i, 0..32]
            for k in 0..HADA_1024_FACTOR {
                let mut o0 = vdupq_n_f32(0.0);
                let mut o1 = vdupq_n_f32(0.0);
                let mut o2 = vdupq_n_f32(0.0);
                let mut o3 = vdupq_n_f32(0.0);
                let mut o4 = vdupq_n_f32(0.0);
                let mut o5 = vdupq_n_f32(0.0);
                let mut o6 = vdupq_n_f32(0.0);
                let mut o7 = vdupq_n_f32(0.0);
                for i in 0..HADA_1024_FACTOR {
                    let av = vdupq_n_f32(a[i * HADA_1024_FACTOR + k]);
                    let tp = tmp_ptr.add(i * HADA_1024_FACTOR);
                    o0 = vfmaq_f32(o0, av, vld1q_f32(tp));
                    o1 = vfmaq_f32(o1, av, vld1q_f32(tp.add(4)));
                    o2 = vfmaq_f32(o2, av, vld1q_f32(tp.add(8)));
                    o3 = vfmaq_f32(o3, av, vld1q_f32(tp.add(12)));
                    o4 = vfmaq_f32(o4, av, vld1q_f32(tp.add(16)));
                    o5 = vfmaq_f32(o5, av, vld1q_f32(tp.add(20)));
                    o6 = vfmaq_f32(o6, av, vld1q_f32(tp.add(24)));
                    o7 = vfmaq_f32(o7, av, vld1q_f32(tp.add(28)));
                }
                let op = out_ptr.add(k * HADA_1024_FACTOR);
                vst1q_f32(op, o0);
                vst1q_f32(op.add(4), o1);
                vst1q_f32(op.add(8), o2);
                vst1q_f32(op.add(12), o3);
                vst1q_f32(op.add(16), o4);
                vst1q_f32(op.add(20), o5);
                vst1q_f32(op.add(24), o6);
                vst1q_f32(op.add(28), o7);
            }
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "neon")]
    pub unsafe fn kron_rect_at_neon<const IN_ROWS: usize, const OUT_ROWS: usize>(
        z: &[f32],
        a_t: &[f32],
        b: &[f32],
        tmp: &mut [f32; HADA_1024_N],
        out: &mut [f32],
    ) {
        assert!(IN_ROWS <= HADA_1024_FACTOR);
        assert!(OUT_ROWS <= HADA_1024_FACTOR);
        assert!(z.len() >= IN_ROWS * HADA_1024_FACTOR);
        assert!(a_t.len() >= OUT_ROWS * HADA_1024_FACTOR);
        assert!(b.len() >= HADA_1024_N);
        assert!(out.len() >= OUT_ROWS * HADA_1024_FACTOR);

        let z_ptr = z.as_ptr();
        let at_ptr = a_t.as_ptr();
        let b_ptr = b.as_ptr();
        let tmp_ptr = tmp.as_mut_ptr();
        let out_ptr = out.as_mut_ptr();

        // SAFETY: NEON enabled by caller; slice bounds verified above.
        unsafe {
            // Step 1: tmp[i, 0..32] = sum_{j=0..32} z[i, j] * B[j, 0..32] for i in 0..IN_ROWS.
            for i in 0..IN_ROWS {
                let mut t0 = vdupq_n_f32(0.0);
                let mut t1 = vdupq_n_f32(0.0);
                let mut t2 = vdupq_n_f32(0.0);
                let mut t3 = vdupq_n_f32(0.0);
                let mut t4 = vdupq_n_f32(0.0);
                let mut t5 = vdupq_n_f32(0.0);
                let mut t6 = vdupq_n_f32(0.0);
                let mut t7 = vdupq_n_f32(0.0);
                let z_row = z_ptr.add(i * HADA_1024_FACTOR);
                for j in 0..HADA_1024_FACTOR {
                    let zv = vdupq_n_f32(*z_row.add(j));
                    let bp = b_ptr.add(j * HADA_1024_FACTOR);
                    t0 = vfmaq_f32(t0, zv, vld1q_f32(bp));
                    t1 = vfmaq_f32(t1, zv, vld1q_f32(bp.add(4)));
                    t2 = vfmaq_f32(t2, zv, vld1q_f32(bp.add(8)));
                    t3 = vfmaq_f32(t3, zv, vld1q_f32(bp.add(12)));
                    t4 = vfmaq_f32(t4, zv, vld1q_f32(bp.add(16)));
                    t5 = vfmaq_f32(t5, zv, vld1q_f32(bp.add(20)));
                    t6 = vfmaq_f32(t6, zv, vld1q_f32(bp.add(24)));
                    t7 = vfmaq_f32(t7, zv, vld1q_f32(bp.add(28)));
                }
                let tp = tmp_ptr.add(i * HADA_1024_FACTOR);
                vst1q_f32(tp, t0);
                vst1q_f32(tp.add(4), t1);
                vst1q_f32(tp.add(8), t2);
                vst1q_f32(tp.add(12), t3);
                vst1q_f32(tp.add(16), t4);
                vst1q_f32(tp.add(20), t5);
                vst1q_f32(tp.add(24), t6);
                vst1q_f32(tp.add(28), t7);
            }

            // Step 2: out[k, 0..32] = sum_{i=0..IN_ROWS} A^T[k, i] * tmp[i, 0..32] for k in 0..OUT_ROWS.
            for k in 0..OUT_ROWS {
                let mut o0 = vdupq_n_f32(0.0);
                let mut o1 = vdupq_n_f32(0.0);
                let mut o2 = vdupq_n_f32(0.0);
                let mut o3 = vdupq_n_f32(0.0);
                let mut o4 = vdupq_n_f32(0.0);
                let mut o5 = vdupq_n_f32(0.0);
                let mut o6 = vdupq_n_f32(0.0);
                let mut o7 = vdupq_n_f32(0.0);
                let at_row = at_ptr.add(k * HADA_1024_FACTOR);
                for i in 0..IN_ROWS {
                    let av = vdupq_n_f32(*at_row.add(i));
                    let tp = tmp_ptr.add(i * HADA_1024_FACTOR);
                    o0 = vfmaq_f32(o0, av, vld1q_f32(tp));
                    o1 = vfmaq_f32(o1, av, vld1q_f32(tp.add(4)));
                    o2 = vfmaq_f32(o2, av, vld1q_f32(tp.add(8)));
                    o3 = vfmaq_f32(o3, av, vld1q_f32(tp.add(12)));
                    o4 = vfmaq_f32(o4, av, vld1q_f32(tp.add(16)));
                    o5 = vfmaq_f32(o5, av, vld1q_f32(tp.add(20)));
                    o6 = vfmaq_f32(o6, av, vld1q_f32(tp.add(24)));
                    o7 = vfmaq_f32(o7, av, vld1q_f32(tp.add(28)));
                }
                let op = out_ptr.add(k * HADA_1024_FACTOR);
                vst1q_f32(op, o0);
                vst1q_f32(op.add(4), o1);
                vst1q_f32(op.add(8), o2);
                vst1q_f32(op.add(12), o3);
                vst1q_f32(op.add(16), o4);
                vst1q_f32(op.add(20), o5);
                vst1q_f32(op.add(24), o6);
                vst1q_f32(op.add(28), o7);
            }
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "neon")]
    pub unsafe fn hada_cond_v_768_neon(x: &[f32], cond_v: &[f32]) -> [f32; HADA_1024_COND_RANK] {
        assert!(x.len() >= HADA_1024_D_MODEL);
        assert!(cond_v.len() >= HADA_1024_D_MODEL * HADA_1024_COND_RANK);
        let x_ptr = x.as_ptr();
        let cv_ptr = cond_v.as_ptr();

        // SAFETY: NEON enabled by caller; bounds verified above
        // (`x >= 768`, `cond_v >= 768 * 8 = 6144`).
        unsafe {
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i < HADA_1024_D_MODEL {
                let xv = vdupq_n_f32(*x_ptr.add(i));
                let row = cv_ptr.add(i * HADA_1024_COND_RANK);
                acc0 = vfmaq_f32(acc0, xv, vld1q_f32(row));
                acc1 = vfmaq_f32(acc1, xv, vld1q_f32(row.add(4)));
                i += 1;
            }
            let mut out = [0.0f32; HADA_1024_COND_RANK];
            vst1q_f32(out.as_mut_ptr(), acc0);
            vst1q_f32(out.as_mut_ptr().add(4), acc1);
            out
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "neon")]
    pub unsafe fn hada_cond_u_1024_neon(
        sm: &[f32; HADA_1024_COND_RANK],
        cond_u: &[f32],
        out: &mut [f32; HADA_1024_N],
    ) {
        assert!(cond_u.len() >= HADA_1024_COND_RANK * HADA_1024_N);
        let cu_ptr = cond_u.as_ptr();
        let o_ptr = out.as_mut_ptr();

        // SAFETY: NEON enabled by caller; bounds verified above
        // (`cond_u >= 8 * 1024 = 8192`, `out == 1024`).
        unsafe {
            let ones = vdupq_n_f32(1.0);
            let s0 = vdupq_n_f32(sm[0]);
            let s1 = vdupq_n_f32(sm[1]);
            let s2 = vdupq_n_f32(sm[2]);
            let s3 = vdupq_n_f32(sm[3]);
            let s4 = vdupq_n_f32(sm[4]);
            let s5 = vdupq_n_f32(sm[5]);
            let s6 = vdupq_n_f32(sm[6]);
            let s7 = vdupq_n_f32(sm[7]);

            let mut i = 0usize;
            while i < HADA_1024_N {
                let mut c = vfmaq_f32(ones, s0, vld1q_f32(cu_ptr.add(i)));
                c = vfmaq_f32(c, s1, vld1q_f32(cu_ptr.add(HADA_1024_N + i)));
                c = vfmaq_f32(c, s2, vld1q_f32(cu_ptr.add(2 * HADA_1024_N + i)));
                c = vfmaq_f32(c, s3, vld1q_f32(cu_ptr.add(3 * HADA_1024_N + i)));
                c = vfmaq_f32(c, s4, vld1q_f32(cu_ptr.add(4 * HADA_1024_N + i)));
                c = vfmaq_f32(c, s5, vld1q_f32(cu_ptr.add(5 * HADA_1024_N + i)));
                c = vfmaq_f32(c, s6, vld1q_f32(cu_ptr.add(6 * HADA_1024_N + i)));
                c = vfmaq_f32(c, s7, vld1q_f32(cu_ptr.add(7 * HADA_1024_N + i)));
                vst1q_f32(o_ptr.add(i), c);
                i += 4;
            }
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "neon")]
    pub unsafe fn hada_post_w1_silu_neon(
        y: &[f32; HADA_1024_N],
        p1: &[usize],
        cond: &[f32; HADA_1024_N],
        d2: &[f32],
        b2: &[f32],
        z: &mut [f32; HADA_1024_N],
    ) {
        assert_perm_bounds(p1);
        assert!(d2.len() >= HADA_1024_N);
        assert!(b2.len() >= HADA_1024_N);

        let y_ptr = y.as_ptr();
        let p_ptr = p1.as_ptr();
        let c_ptr = cond.as_ptr();
        let d2_ptr = d2.as_ptr();
        let b2_ptr = b2.as_ptr();
        let z_ptr = z.as_mut_ptr();

        // SAFETY: NEON enabled by caller; `p1[..1024] < 1024` and all slice
        // lengths `>= 1024` verified above.
        unsafe {
            let ones = vdupq_n_f32(1.0);
            let mut i = 0usize;
            while i < HADA_1024_N {
                let gathered = [
                    *y_ptr.add(*p_ptr.add(i)),
                    *y_ptr.add(*p_ptr.add(i + 1)),
                    *y_ptr.add(*p_ptr.add(i + 2)),
                    *y_ptr.add(*p_ptr.add(i + 3)),
                ];
                let yv = vld1q_f32(gathered.as_ptr());
                let scale = vmulq_f32(vld1q_f32(d2_ptr.add(i)), vld1q_f32(c_ptr.add(i)));
                let pre = vfmaq_f32(vld1q_f32(b2_ptr.add(i)), scale, yv);
                let ex = exp_f32_neon(vnegq_f32(pre));
                let res = vdivq_f32(pre, vaddq_f32(ones, ex));
                vst1q_f32(z_ptr.add(i), res);
                i += 4;
            }
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "neon")]
    pub unsafe fn hada_post_w2_scale_neon(
        y: &[f32; HADA_1024_N],
        p2: &[usize],
        d3: &[f32],
        z: &mut [f32; HADA_1024_N],
    ) {
        assert_perm_bounds(p2);
        assert!(d3.len() >= HADA_1024_N);

        let y_ptr = y.as_ptr();
        let p_ptr = p2.as_ptr();
        let d3_ptr = d3.as_ptr();
        let z_ptr = z.as_mut_ptr();

        // SAFETY: NEON enabled by caller; `p2[..1024] < 1024` and `d3.len() >= 1024` verified.
        unsafe {
            let mut i = 0usize;
            while i < HADA_1024_N {
                let gathered = [
                    *y_ptr.add(*p_ptr.add(i)),
                    *y_ptr.add(*p_ptr.add(i + 1)),
                    *y_ptr.add(*p_ptr.add(i + 2)),
                    *y_ptr.add(*p_ptr.add(i + 3)),
                ];
                let yv = vld1q_f32(gathered.as_ptr());
                let res = vmulq_f32(vld1q_f32(d3_ptr.add(i)), yv);
                vst1q_f32(z_ptr.add(i), res);
                i += 4;
            }
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "neon")]
    pub unsafe fn mul_768_neon(a: &[f32], b: &[f32], dst: &mut [f32]) {
        assert!(a.len() >= HADA_1024_D_MODEL);
        assert!(b.len() >= HADA_1024_D_MODEL);
        assert!(dst.len() >= HADA_1024_D_MODEL);
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();
        let d_ptr = dst.as_mut_ptr();
        // SAFETY: NEON enabled by caller; all slice lengths `>= 768` verified above.
        unsafe {
            let mut i = 0usize;
            while i < HADA_1024_D_MODEL {
                let v = vmulq_f32(vld1q_f32(a_ptr.add(i)), vld1q_f32(b_ptr.add(i)));
                vst1q_f32(d_ptr.add(i), v);
                i += 4;
            }
        }
    }

    #[allow(unsafe_code)]
    #[target_feature(enable = "neon")]
    pub unsafe fn mul_inplace_768_neon(dst: &mut [f32], scale: &[f32]) {
        assert!(dst.len() >= HADA_1024_D_MODEL);
        assert!(scale.len() >= HADA_1024_D_MODEL);
        let d_ptr = dst.as_mut_ptr();
        let s_ptr = scale.as_ptr();
        // SAFETY: NEON enabled by caller; all slice lengths `>= 768` verified above.
        unsafe {
            let mut i = 0usize;
            while i < HADA_1024_D_MODEL {
                let v = vmulq_f32(vld1q_f32(d_ptr.add(i)), vld1q_f32(s_ptr.add(i)));
                vst1q_f32(d_ptr.add(i), v);
                i += 4;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cact::transpose_square;
    use crate::kernels::fwht;

    /// Deterministic xorshift64 PRNG for repeatable tests.
    fn next_f32(state: &mut u64, scale: f32) -> f32 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        let u = ((x >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }

    fn make_vec(state: &mut u64, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| next_f32(state, scale)).collect()
    }

    fn make_permutation(state: &mut u64, len: usize) -> Vec<usize> {
        let mut perm: Vec<usize> = (0..len).collect();
        for i in (1..len).rev() {
            let mut x = *state;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *state = x;
            let j = (x as usize) % (i + 1);
            perm.swap(i, j);
        }
        perm
    }

    fn make_weights(seed: u64) -> (HadaMlpWeights, Vec<usize>, Vec<usize>) {
        let mut st = seed;
        let w1a = make_vec(&mut st, HADA_1024_N, 0.2);
        let w1a_t = transpose_square(&w1a, HADA_1024_FACTOR);
        let w1b = make_vec(&mut st, HADA_1024_N, 0.2);
        let w2a = make_vec(&mut st, HADA_1024_N, 0.2);
        let w2a_t = transpose_square(&w2a, HADA_1024_FACTOR);
        let w2b = make_vec(&mut st, HADA_1024_N, 0.2);
        let w3a = make_vec(&mut st, HADA_1024_N, 0.2);
        let w3a_t = transpose_square(&w3a, HADA_1024_FACTOR);
        let w3b = make_vec(&mut st, HADA_1024_N, 0.2);
        let w = HadaMlpWeights {
            d1: make_vec(&mut st, HADA_1024_N, 0.5),
            d2: make_vec(&mut st, HADA_1024_N, 0.5),
            b2: make_vec(&mut st, HADA_1024_N, 0.25),
            d3: make_vec(&mut st, HADA_1024_N, 0.5),
            d4: make_vec(&mut st, HADA_1024_N, 0.5),
            w1a,
            w1a_t,
            w1b,
            w2a,
            w2a_t,
            w2b,
            w3a,
            w3a_t,
            w3b,
            cond_v: make_vec(&mut st, HADA_1024_D_MODEL * HADA_1024_COND_RANK, 0.1),
            cond_u: make_vec(&mut st, HADA_1024_COND_RANK * HADA_1024_N, 0.25),
        };
        let p1 = make_permutation(&mut st, HADA_1024_N);
        let p2 = make_permutation(&mut st, HADA_1024_N);
        (w, p1, p2)
    }

    fn assert_slice_close(label: &str, got: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(
                (g - e).abs() <= tol,
                "{label} mismatch at {i}: got={g}, expected={e}"
            );
        }
    }

    fn hada_mlp_768_1024_scalar_ref(
        x: &[f32],
        w: &HadaMlpWeights,
        p1: &[usize],
        p2: &[usize],
        out: &mut [f32],
    ) {
        let mut sm = hada_cond_v_768_scalar(x, &w.cond_v);
        // Pure scalar softmax
        let max_v = sm.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for val in &mut sm {
            *val = (*val - max_v).exp();
            sum += *val;
        }
        for val in &mut sm {
            *val /= sum;
        }

        let mut cond = [0.0f32; HADA_1024_N];
        hada_cond_u_1024_scalar(&sm, &w.cond_u, &mut cond);

        let mut z = [0.0f32; HADA_1024_N];
        for i in 0..HADA_1024_D_MODEL {
            z[i] = w.d1[i] * x[i];
        }

        let mut tmp = [0.0f32; HADA_1024_N];
        let mut y = [0.0f32; HADA_1024_N];
        kron_32x32_scalar(&z, &w.w1a, &w.w1b, &mut tmp, &mut y);

        for i in 0..HADA_1024_N {
            let pre_act = w.d2[i] * cond[i] * y[p1[i]] + w.b2[i];
            z[i] = pre_act / (1.0 + (-pre_act).exp());
        }

        kron_32x32_scalar(&z, &w.w2a, &w.w2b, &mut tmp, &mut y);

        for i in 0..HADA_1024_N {
            z[i] = w.d3[i] * y[p2[i]];
        }

        kron_32x32_scalar(&z, &w.w3a, &w.w3b, &mut tmp, &mut y);

        for i in 0..HADA_1024_D_MODEL {
            out[i] = w.d4[i] * y[i];
        }
    }

    #[test]
    fn kron_32x32_matches_naive_einsum() {
        let mut st = 0x1234_5678_9ABC_DEF0u64;
        let mut z = [0.0f32; HADA_1024_N];
        for v in &mut z {
            *v = next_f32(&mut st, 1.0);
        }
        let a = make_vec(&mut st, HADA_1024_N, 0.25);
        let b = make_vec(&mut st, HADA_1024_N, 0.25);

        let mut tmp_scalar = [0.0f32; HADA_1024_N];
        let mut out_scalar = [0.0f32; HADA_1024_N];
        kron_32x32_scalar(&z, &a, &b, &mut tmp_scalar, &mut out_scalar);

        let mut tmp_disp = [0.0f32; HADA_1024_N];
        let mut out_disp = [0.0f32; HADA_1024_N];
        kron_32x32(&z, &a, &b, &mut tmp_disp, &mut out_disp);

        // Naive f64 einsum("ij,ik,jl->kl"): out[k, l] = sum_{i,j} z[i,j] * A[i,k] * B[j,l]
        // Under Miri, sample representative (k, l) corners/interiors instead of all 1024^2 ops.
        let coords: &[usize] = if cfg!(miri) {
            &[0, 7, 15, 31]
        } else {
            &[
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 26, 27, 28, 29, 30, 31,
            ]
        };
        for &k in coords {
            for &l in coords {
                let mut acc = 0.0f64;
                for i in 0..HADA_1024_FACTOR {
                    let aik = f64::from(a[i * HADA_1024_FACTOR + k]);
                    for j in 0..HADA_1024_FACTOR {
                        acc += f64::from(z[i * HADA_1024_FACTOR + j])
                            * aik
                            * f64::from(b[j * HADA_1024_FACTOR + l]);
                    }
                }
                let expected = acc as f32;
                let idx = k * HADA_1024_FACTOR + l;
                assert!(
                    (out_scalar[idx] - expected).abs() <= 1e-5,
                    "scalar kron_32x32 mismatch at {idx}: got={}, expected={}",
                    out_scalar[idx],
                    expected
                );
                assert!(
                    (out_disp[idx] - expected).abs() <= 1e-5,
                    "dispatched kron_32x32 mismatch at {idx}: got={}, expected={}",
                    out_disp[idx],
                    expected
                );
            }
        }
    }

    #[test]
    fn kron_32x32_simd_matches_scalar() {
        let cases: [([f32; HADA_1024_N], Vec<f32>, Vec<f32>); 3] = [
            // Randomized
            {
                let mut st = 0xCAFE_BABE_1024_0001u64;
                let mut z = [0.0f32; HADA_1024_N];
                for v in &mut z {
                    *v = next_f32(&mut st, 1.5);
                }
                let a = make_vec(&mut st, HADA_1024_N, 0.3);
                let b = make_vec(&mut st, HADA_1024_N, 0.3);
                (z, a, b)
            },
            // All zeros
            (
                [0.0f32; HADA_1024_N],
                vec![1.0; HADA_1024_N],
                vec![-1.0; HADA_1024_N],
            ),
            // Alternating signs & varying magnitudes
            {
                let mut z = [0.0f32; HADA_1024_N];
                for (i, v) in z.iter_mut().enumerate() {
                    let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                    *v = sign * ((i % 17) as f32) * 0.05;
                }
                let a: Vec<f32> = (0..HADA_1024_N)
                    .map(|i| if i % 3 == 0 { -0.1 } else { 0.07 })
                    .collect();
                let b: Vec<f32> = (0..HADA_1024_N)
                    .map(|i| if i % 5 == 0 { 0.13 } else { -0.04 })
                    .collect();
                (z, a, b)
            },
        ];

        for (case_idx, (z, a, b)) in cases.iter().enumerate() {
            let mut tmp_ref = [0.0f32; HADA_1024_N];
            let mut out_ref = [0.0f32; HADA_1024_N];
            kron_32x32_scalar(z, a, b, &mut tmp_ref, &mut out_ref);

            let mut tmp_disp = [0.0f32; HADA_1024_N];
            let mut out_disp = [0.0f32; HADA_1024_N];
            kron_32x32(z, a, b, &mut tmp_disp, &mut out_disp);
            assert_slice_close(
                &format!("case {case_idx} dispatched kron_32x32"),
                &out_disp,
                &out_ref,
                1e-5,
            );

            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("sse4.1") {
                    let mut tmp_sse = [0.0f32; HADA_1024_N];
                    let mut out_sse = [0.0f32; HADA_1024_N];
                    // SAFETY: Runtime check confirmed SSE4.1 support.
                    #[allow(unsafe_code)]
                    unsafe {
                        simd_x86::kron_32x32_sse41(z, a, b, &mut tmp_sse, &mut out_sse);
                    }
                    assert_slice_close(
                        &format!("case {case_idx} SSE4.1 kron_32x32"),
                        &out_sse,
                        &out_ref,
                        1e-5,
                    );
                }
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                {
                    let mut tmp_avx = [0.0f32; HADA_1024_N];
                    let mut out_avx = [0.0f32; HADA_1024_N];
                    // SAFETY: Runtime check confirmed AVX2+FMA support.
                    #[allow(unsafe_code)]
                    unsafe {
                        simd_x86::kron_32x32_avx2_fma(z, a, b, &mut tmp_avx, &mut out_avx);
                    }
                    assert_slice_close(
                        &format!("case {case_idx} AVX2+FMA kron_32x32"),
                        &out_avx,
                        &out_ref,
                        1e-5,
                    );
                }
            }

            #[cfg(target_arch = "aarch64")]
            {
                if std::arch::is_aarch64_feature_detected!("neon") {
                    let mut tmp_neon = [0.0f32; HADA_1024_N];
                    let mut out_neon = [0.0f32; HADA_1024_N];
                    // SAFETY: Runtime check confirmed NEON support.
                    #[allow(unsafe_code)]
                    unsafe {
                        simd_aarch64::kron_32x32_neon(z, a, b, &mut tmp_neon, &mut out_neon);
                    }
                    assert_slice_close(
                        &format!("case {case_idx} NEON kron_32x32"),
                        &out_neon,
                        &out_ref,
                        1e-5,
                    );
                }
            }
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn kron_rect_at_kernels_match_padded_32x32_and_all_simd_paths() {
        let mut st = 0x2432_3224_1024_0007u64;
        let mut z_full = [0.0f32; HADA_1024_N];
        for v in &mut z_full {
            *v = next_f32(&mut st, 1.25);
        }
        let mut z_padded = [0.0f32; HADA_1024_N];
        z_padded[..HADA_1024_D_MODEL].copy_from_slice(&z_full[..HADA_1024_D_MODEL]);

        let a = make_vec(&mut st, HADA_1024_N, 0.25);
        let a_t = transpose_square(&a, HADA_1024_FACTOR);
        let b = make_vec(&mut st, HADA_1024_N, 0.25);

        // Reference via full kron_32x32_scalar
        let mut tmp_ref = [0.0f32; HADA_1024_N];
        let mut ref_24in = [0.0f32; HADA_1024_N];
        kron_32x32_scalar(&z_padded, &a, &b, &mut tmp_ref, &mut ref_24in);

        let mut ref_32x32 = [0.0f32; HADA_1024_N];
        kron_32x32_scalar(&z_full, &a, &b, &mut tmp_ref, &mut ref_32x32);

        // 1. Scalar rectangular kernels
        let mut tmp = [0.0f32; HADA_1024_N];
        let mut out_24in = [0.0f32; HADA_1024_N];
        kron_rect_at_scalar::<HADA_1024_IN_ROWS, HADA_1024_FACTOR>(
            &z_full[..HADA_1024_D_MODEL],
            &a_t,
            &b,
            &mut tmp,
            &mut out_24in,
        );
        assert_slice_close("scalar kron_24in_32out", &out_24in, &ref_24in, 1e-5);

        let mut out_32x32 = [0.0f32; HADA_1024_N];
        kron_rect_at_scalar::<HADA_1024_FACTOR, HADA_1024_FACTOR>(
            &z_full,
            &a_t,
            &b,
            &mut tmp,
            &mut out_32x32,
        );
        assert_slice_close("scalar kron_32x32_at", &out_32x32, &ref_32x32, 1e-5);

        let mut out_24out = [0.0f32; HADA_1024_D_MODEL];
        kron_rect_at_scalar::<HADA_1024_FACTOR, HADA_1024_IN_ROWS>(
            &z_full,
            &a_t,
            &b,
            &mut tmp,
            &mut out_24out,
        );
        assert_slice_close(
            "scalar kron_32in_24out",
            &out_24out,
            &ref_32x32[..HADA_1024_D_MODEL],
            1e-5,
        );

        // 2. Dispatched entrypoints
        kron_24in_32out(
            &z_full[..HADA_1024_D_MODEL],
            &a_t,
            &b,
            &mut tmp,
            &mut out_24in,
        );
        assert_slice_close("dispatched kron_24in_32out", &out_24in, &ref_24in, 1e-5);

        kron_32x32_at(&z_full, &a_t, &b, &mut tmp, &mut out_32x32);
        assert_slice_close("dispatched kron_32x32_at", &out_32x32, &ref_32x32, 1e-5);

        kron_32in_24out(&z_full, &a_t, &b, &mut tmp, &mut out_24out);
        assert_slice_close(
            "dispatched kron_32in_24out",
            &out_24out,
            &ref_32x32[..HADA_1024_D_MODEL],
            1e-5,
        );

        // 3. Explicit per-ISA checks
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("sse4.1") {
                // SAFETY: Runtime check confirmed SSE4.1 support.
                #[allow(unsafe_code)]
                unsafe {
                    simd_x86::kron_rect_at_sse41::<HADA_1024_IN_ROWS, HADA_1024_FACTOR>(
                        &z_full[..HADA_1024_D_MODEL],
                        &a_t,
                        &b,
                        &mut tmp,
                        &mut out_24in,
                    );
                    assert_slice_close("SSE4.1 kron_24in_32out", &out_24in, &ref_24in, 1e-5);

                    simd_x86::kron_rect_at_sse41::<HADA_1024_FACTOR, HADA_1024_FACTOR>(
                        &z_full,
                        &a_t,
                        &b,
                        &mut tmp,
                        &mut out_32x32,
                    );
                    assert_slice_close("SSE4.1 kron_32x32_at", &out_32x32, &ref_32x32, 1e-5);

                    simd_x86::kron_rect_at_sse41::<HADA_1024_FACTOR, HADA_1024_IN_ROWS>(
                        &z_full,
                        &a_t,
                        &b,
                        &mut tmp,
                        &mut out_24out,
                    );
                    assert_slice_close(
                        "SSE4.1 kron_32in_24out",
                        &out_24out,
                        &ref_32x32[..HADA_1024_D_MODEL],
                        1e-5,
                    );
                }
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                // SAFETY: Runtime check confirmed AVX2+FMA support.
                #[allow(unsafe_code)]
                unsafe {
                    simd_x86::kron_rect_at_avx2_fma::<HADA_1024_IN_ROWS, HADA_1024_FACTOR>(
                        &z_full[..HADA_1024_D_MODEL],
                        &a_t,
                        &b,
                        &mut tmp,
                        &mut out_24in,
                    );
                    assert_slice_close("AVX2+FMA kron_24in_32out", &out_24in, &ref_24in, 1e-5);

                    simd_x86::kron_rect_at_avx2_fma::<HADA_1024_FACTOR, HADA_1024_FACTOR>(
                        &z_full,
                        &a_t,
                        &b,
                        &mut tmp,
                        &mut out_32x32,
                    );
                    assert_slice_close("AVX2+FMA kron_32x32_at", &out_32x32, &ref_32x32, 1e-5);

                    simd_x86::kron_rect_at_avx2_fma::<HADA_1024_FACTOR, HADA_1024_IN_ROWS>(
                        &z_full,
                        &a_t,
                        &b,
                        &mut tmp,
                        &mut out_24out,
                    );
                    assert_slice_close(
                        "AVX2+FMA kron_32in_24out",
                        &out_24out,
                        &ref_32x32[..HADA_1024_D_MODEL],
                        1e-5,
                    );
                }
            }
        }

        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: Runtime check confirmed NEON support.
                #[allow(unsafe_code)]
                unsafe {
                    simd_aarch64::kron_rect_at_neon::<HADA_1024_IN_ROWS, HADA_1024_FACTOR>(
                        &z_full[..HADA_1024_D_MODEL],
                        &a_t,
                        &b,
                        &mut tmp,
                        &mut out_24in,
                    );
                    assert_slice_close("NEON kron_24in_32out", &out_24in, &ref_24in, 1e-5);

                    simd_aarch64::kron_rect_at_neon::<HADA_1024_FACTOR, HADA_1024_FACTOR>(
                        &z_full,
                        &a_t,
                        &b,
                        &mut tmp,
                        &mut out_32x32,
                    );
                    assert_slice_close("NEON kron_32x32_at", &out_32x32, &ref_32x32, 1e-5);

                    simd_aarch64::kron_rect_at_neon::<HADA_1024_FACTOR, HADA_1024_IN_ROWS>(
                        &z_full,
                        &a_t,
                        &b,
                        &mut tmp,
                        &mut out_24out,
                    );
                    assert_slice_close(
                        "NEON kron_32in_24out",
                        &out_24out,
                        &ref_32x32[..HADA_1024_D_MODEL],
                        1e-5,
                    );
                }
            }
        }
    }

    #[test]
    fn hada_post_w1_silu_and_post_w2_scale_match_scalar_across_simd() {
        let mut st = 0x5110_FACE_1024_BEEFu64;
        let mut y = [0.0f32; HADA_1024_N];
        let mut cond = [0.0f32; HADA_1024_N];
        for i in 0..HADA_1024_N {
            y[i] = next_f32(&mut st, 3.0);
            cond[i] = 1.0 + next_f32(&mut st, 0.5);
        }
        // Include extreme values to exercise SiLU clamping/saturation paths.
        y[0] = -40.0;
        y[1] = 40.0;
        y[2] = 0.0;
        y[3] = -12.0;

        let d2 = make_vec(&mut st, HADA_1024_N, 1.5);
        let b2 = make_vec(&mut st, HADA_1024_N, 0.75);
        let d3 = make_vec(&mut st, HADA_1024_N, 1.5);
        let p1 = make_permutation(&mut st, HADA_1024_N);
        let p2 = make_permutation(&mut st, HADA_1024_N);

        let mut z1_ref = [0.0f32; HADA_1024_N];
        hada_post_w1_silu_scalar(&y, &p1, &cond, &d2, &b2, &mut z1_ref);
        let mut z2_ref = [0.0f32; HADA_1024_N];
        hada_post_w2_scale_scalar(&y, &p2, &d3, &mut z2_ref);

        let mut z1_disp = [0.0f32; HADA_1024_N];
        hada_post_w1_silu(&y, &p1, &cond, &d2, &b2, &mut z1_disp);
        assert_slice_close("dispatched hada_post_w1_silu", &z1_disp, &z1_ref, 1e-5);

        let mut z2_disp = [0.0f32; HADA_1024_N];
        hada_post_w2_scale(&y, &p2, &d3, &mut z2_disp);
        assert_eq!(
            z2_disp, z2_ref,
            "dispatched hada_post_w2_scale bit mismatch"
        );

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("sse4.1") {
                let mut z1_sse = [0.0f32; HADA_1024_N];
                let mut z2_sse = [0.0f32; HADA_1024_N];
                // SAFETY: Runtime check confirmed SSE4.1 support.
                #[allow(unsafe_code)]
                unsafe {
                    simd_x86::hada_post_w1_silu_sse41(&y, &p1, &cond, &d2, &b2, &mut z1_sse);
                    simd_x86::hada_post_w2_scale_sse41(&y, &p2, &d3, &mut z2_sse);
                }
                assert_slice_close("SSE4.1 hada_post_w1_silu", &z1_sse, &z1_ref, 1e-5);
                assert_eq!(z2_sse, z2_ref, "SSE4.1 hada_post_w2_scale bit mismatch");
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                let mut z1_avx = [0.0f32; HADA_1024_N];
                let mut z2_avx = [0.0f32; HADA_1024_N];
                // SAFETY: Runtime check confirmed AVX2+FMA support.
                #[allow(unsafe_code)]
                unsafe {
                    simd_x86::hada_post_w1_silu_avx2_fma(&y, &p1, &cond, &d2, &b2, &mut z1_avx);
                    simd_x86::hada_post_w2_scale_avx2_fma(&y, &p2, &d3, &mut z2_avx);
                }
                assert_slice_close("AVX2+FMA hada_post_w1_silu", &z1_avx, &z1_ref, 1e-5);
                assert_eq!(z2_avx, z2_ref, "AVX2+FMA hada_post_w2_scale bit mismatch");
            }
        }

        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                let mut z1_neon = [0.0f32; HADA_1024_N];
                let mut z2_neon = [0.0f32; HADA_1024_N];
                // SAFETY: Runtime check confirmed NEON support.
                #[allow(unsafe_code)]
                unsafe {
                    simd_aarch64::hada_post_w1_silu_neon(&y, &p1, &cond, &d2, &b2, &mut z1_neon);
                    simd_aarch64::hada_post_w2_scale_neon(&y, &p2, &d3, &mut z2_neon);
                }
                assert_slice_close("NEON hada_post_w1_silu", &z1_neon, &z1_ref, 1e-5);
                assert_eq!(z2_neon, z2_ref, "NEON hada_post_w2_scale bit mismatch");
            }
        }
    }

    #[test]
    #[should_panic(expected = "permutation index out of bounds")]
    fn hada_post_w1_rejects_oob_permutation() {
        let y = [0.0f32; HADA_1024_N];
        let cond = [1.0f32; HADA_1024_N];
        let d2 = vec![1.0f32; HADA_1024_N];
        let b2 = vec![0.0f32; HADA_1024_N];
        let mut p1: Vec<usize> = (0..HADA_1024_N).collect();
        p1[511] = HADA_1024_N;
        let mut z = [0.0f32; HADA_1024_N];
        hada_post_w1_silu(&y, &p1, &cond, &d2, &b2, &mut z);
    }

    #[test]
    fn mul_768_and_mul_inplace_768_match_scalar_across_simd() {
        let mut st = 0x0768_0768_1234_5678u64;
        let a = make_vec(&mut st, HADA_1024_D_MODEL, 2.0);
        let b = make_vec(&mut st, HADA_1024_D_MODEL, 2.0);

        let mut ref_out = vec![0.0f32; HADA_1024_D_MODEL];
        mul_768_scalar(&a, &b, &mut ref_out);
        let mut ref_in = a.clone();
        mul_inplace_768_scalar(&mut ref_in, &b);
        assert_eq!(ref_out, ref_in);

        let mut disp_out = vec![0.0f32; HADA_1024_D_MODEL];
        mul_768(&a, &b, &mut disp_out);
        assert_eq!(disp_out, ref_out);

        let mut disp_in = a.clone();
        mul_inplace_768(&mut disp_in, &b);
        assert_eq!(disp_in, ref_in);

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("sse4.1") {
                let mut sse_out = vec![0.0f32; HADA_1024_D_MODEL];
                let mut sse_in = a.clone();
                // SAFETY: Runtime check confirmed SSE4.1 support.
                #[allow(unsafe_code)]
                unsafe {
                    simd_x86::mul_768_sse41(&a, &b, &mut sse_out);
                    simd_x86::mul_inplace_768_sse41(&mut sse_in, &b);
                }
                assert_eq!(sse_out, ref_out);
                assert_eq!(sse_in, ref_in);
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                let mut avx_out = vec![0.0f32; HADA_1024_D_MODEL];
                let mut avx_in = a.clone();
                // SAFETY: Runtime check confirmed AVX2+FMA support.
                #[allow(unsafe_code)]
                unsafe {
                    simd_x86::mul_768_avx2_fma(&a, &b, &mut avx_out);
                    simd_x86::mul_inplace_768_avx2_fma(&mut avx_in, &b);
                }
                assert_eq!(avx_out, ref_out);
                assert_eq!(avx_in, ref_in);
            }
        }

        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                let mut neon_out = vec![0.0f32; HADA_1024_D_MODEL];
                let mut neon_in = a.clone();
                // SAFETY: Runtime check confirmed NEON support.
                #[allow(unsafe_code)]
                unsafe {
                    simd_aarch64::mul_768_neon(&a, &b, &mut neon_out);
                    simd_aarch64::mul_inplace_768_neon(&mut neon_in, &b);
                }
                assert_eq!(neon_out, ref_out);
                assert_eq!(neon_in, ref_in);
            }
        }
    }

    #[test]
    fn hada_cond_v_and_u_simd_matches_scalar() {
        let mut st = 0xDEAD_BEEF_7680_1024u64;
        let x = make_vec(&mut st, HADA_1024_D_MODEL, 1.25);
        let cond_v = make_vec(&mut st, HADA_1024_D_MODEL * HADA_1024_COND_RANK, 0.2);
        let cond_u = make_vec(&mut st, HADA_1024_COND_RANK * HADA_1024_N, 0.4);

        let sm_ref = hada_cond_v_768_scalar(&x, &cond_v);
        let mut cu_ref = [0.0f32; HADA_1024_N];
        hada_cond_u_1024_scalar(&sm_ref, &cond_u, &mut cu_ref);

        let sm_disp = hada_cond_v_768(&x, &cond_v);
        let mut cu_disp = [0.0f32; HADA_1024_N];
        hada_cond_u_1024(&sm_ref, &cond_u, &mut cu_disp);

        assert_slice_close("dispatched hada_cond_v_768", &sm_disp, &sm_ref, 1e-5);
        assert_slice_close("dispatched hada_cond_u_1024", &cu_disp, &cu_ref, 1e-5);

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("sse4.1") {
                // SAFETY: Runtime check confirmed SSE4.1 support.
                #[allow(unsafe_code)]
                let sm_sse = unsafe { simd_x86::hada_cond_v_768_sse41(&x, &cond_v) };
                assert_slice_close("SSE4.1 hada_cond_v_768", &sm_sse, &sm_ref, 1e-5);
                let mut cu_sse = [0.0f32; HADA_1024_N];
                // SAFETY: Runtime check confirmed SSE4.1 support.
                #[allow(unsafe_code)]
                unsafe {
                    simd_x86::hada_cond_u_1024_sse41(&sm_ref, &cond_u, &mut cu_sse);
                }
                assert_slice_close("SSE4.1 hada_cond_u_1024", &cu_sse, &cu_ref, 1e-5);
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                // SAFETY: Runtime check confirmed AVX2+FMA support.
                #[allow(unsafe_code)]
                let sm_avx = unsafe { simd_x86::hada_cond_v_768_avx2_fma(&x, &cond_v) };
                assert_slice_close("AVX2+FMA hada_cond_v_768", &sm_avx, &sm_ref, 1e-5);
                let mut cu_avx = [0.0f32; HADA_1024_N];
                // SAFETY: Runtime check confirmed AVX2+FMA support.
                #[allow(unsafe_code)]
                unsafe {
                    simd_x86::hada_cond_u_1024_avx2_fma(&sm_ref, &cond_u, &mut cu_avx);
                }
                assert_slice_close("AVX2+FMA hada_cond_u_1024", &cu_avx, &cu_ref, 1e-5);
            }
        }

        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: Runtime check confirmed NEON support.
                #[allow(unsafe_code)]
                let sm_neon = unsafe { simd_aarch64::hada_cond_v_768_neon(&x, &cond_v) };
                assert_slice_close("NEON hada_cond_v_768", &sm_neon, &sm_ref, 1e-5);
                let mut cu_neon = [0.0f32; HADA_1024_N];
                // SAFETY: Runtime check confirmed NEON support.
                #[allow(unsafe_code)]
                unsafe {
                    simd_aarch64::hada_cond_u_1024_neon(&sm_ref, &cond_u, &mut cu_neon);
                }
                assert_slice_close("NEON hada_cond_u_1024", &cu_neon, &cu_ref, 1e-5);
            }
        }
    }

    #[test]
    fn fwht_1024_involution_and_orthonormality() {
        let mut st = 0x517C_C1B7_2722_0A95u64;
        let orig = make_vec(&mut st, HADA_1024_N, 1.0);
        let orig_norm_sq: f64 = orig.iter().map(|&v| f64::from(v) * f64::from(v)).sum();

        let mut buf = orig.clone();
        fwht(&mut buf);

        // Parseval / orthonormality: ||H_1024 x||^2 == 1024 * ||x||^2
        let trans_norm_sq: f64 = buf.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let expected_norm_sq = (HADA_1024_N as f64) * orig_norm_sq;
        assert!(
            (trans_norm_sq - expected_norm_sq).abs() / expected_norm_sq < 1e-5,
            "FWHT-1024 Parseval mismatch: got={trans_norm_sq}, expected={expected_norm_sq}"
        );

        // Involution: (1/1024) * H_1024 (H_1024 x) == x
        fwht(&mut buf);
        let inv_n = 1.0 / (HADA_1024_N as f32);
        for (i, (&got, &expected)) in buf.iter().zip(orig.iter()).enumerate() {
            assert!(
                (got * inv_n - expected).abs() <= 1e-5,
                "FWHT-1024 involution mismatch at {i}: got={}, expected={expected}",
                got * inv_n
            );
        }
    }

    #[test]
    fn hada_mlp_768_1024_matches_scalar_reference() {
        let (w, p1, p2) = make_weights(0x9E37_79B9_7F4A_7C15);
        let mut st = 0xA076_1D64_78BD_642Fu64;
        let x = make_vec(&mut st, HADA_1024_D_MODEL, 1.0);

        let mut out_ref = vec![0.0f32; HADA_1024_D_MODEL];
        hada_mlp_768_1024_scalar_ref(&x, &w, &p1, &p2, &mut out_ref);

        let mut scratch = HadaMlp1024Scratch::default();
        let mut out_act = vec![0.0f32; HADA_1024_D_MODEL];
        hada_mlp_768_1024(&x, &w, &p1, &p2, &mut scratch, &mut out_act);

        let mut out_stack = vec![0.0f32; HADA_1024_D_MODEL];
        hada_mlp_768_1024_stack(&x, &w, &p1, &p2, &mut out_stack);

        for i in 0..HADA_1024_D_MODEL {
            assert!(
                (out_act[i] - out_ref[i]).abs() <= 1e-5,
                "hada_mlp_768_1024 mismatch at {i}: got={}, expected={}",
                out_act[i],
                out_ref[i]
            );
            assert_eq!(
                out_stack[i].to_bits(),
                out_act[i].to_bits(),
                "hada_mlp_768_1024_stack differed from scratch version at {i}"
            );
        }
    }

    #[test]
    fn hada_mlp_768_1024_zero_padding_and_slicing() {
        let (mut w_base, p1, p2) = make_weights(0xBADC_0FFE_E0DD_F00D);
        let mut st = 0x1122_3344_5566_7788u64;
        let x = make_vec(&mut st, HADA_1024_D_MODEL, 0.75);

        let mut scratch = HadaMlp1024Scratch::default();
        // Pre-poison scratch tail to prove unpadded w1 ignores z[768..1024].
        scratch.z[HADA_1024_D_MODEL..HADA_1024_N].fill(999.0);
        let mut out_base = vec![0.0f32; HADA_1024_D_MODEL];
        hada_mlp_768_1024(&x, &w_base, &p1, &p2, &mut scratch, &mut out_base);

        // Mutating d1[768..1024] and d4[768..1024] must not change the 768-element output.
        for i in HADA_1024_D_MODEL..HADA_1024_N {
            w_base.d1[i] = 123.45;
            w_base.d4[i] = -678.90;
        }
        let mut out_mutated_tail = vec![0.0f32; HADA_1024_D_MODEL];
        hada_mlp_768_1024(&x, &w_base, &p1, &p2, &mut scratch, &mut out_mutated_tail);

        assert_eq!(
            out_base, out_mutated_tail,
            "d1[768..1024] or d4[768..1024] leaked into the 768-element output"
        );

        // Mutating b2[768..1024] MUST change the output because the internal 1024-wide
        // Kronecker layers mix all 1024 channels before slicing back to 768.
        for val in &mut w_base.b2[HADA_1024_D_MODEL..HADA_1024_N] {
            *val += 2.0;
        }
        let mut out_mutated_b2 = vec![0.0f32; HADA_1024_D_MODEL];
        hada_mlp_768_1024(&x, &w_base, &p1, &p2, &mut scratch, &mut out_mutated_b2);

        let max_diff = out_base
            .iter()
            .zip(out_mutated_b2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff > 1e-3,
            "expected internal 1024-wide channels (b2[768..1024]) to influence output, max_diff={max_diff}"
        );
    }
}
