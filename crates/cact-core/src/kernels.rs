//! Core numerical kernels for Cactus (`.cact`) model inference.
//!
//! Includes runtime-dispatched SIMD implementations for `x86_64` (`avx2+fma`,
//! `sse4.1`) and `aarch64` (`neon+dotprod`, `neon`), with exact scalar
//! reference fallbacks.

use rayon::prelude::*;

use crate::cact::{HadaMlpWeights, MhcWeights, QMat};

/// Minimum number of output rows to parallelize `qmat_mat_slice` with rayon.
const PARALLEL_ROW_THRESHOLD: usize = 2048;
/// Number of output rows per rayon work chunk in `qmat_mat_slice`.
/// Sized so the `8192x512` LM head splits into at most 8 chunks, preventing
/// cross-CCX/CCD oversubscription on high-core-count CPUs.
const PARALLEL_ROW_CHUNK: usize = 1024;

/// Minimum padded MACs (`row_count * n_groups * group_size`) per Rayon shard for
/// `qmat_vec_slice` on high-throughput wide-SIMD backends (`AVX2+FMA`).
/// Keeps sub-30 us projections (`512x512`, `768x768`, `1024x512`, `1536x768`,
/// `1568x768`) single-threaded on many-core CPUs so Rayon wakeup never exceeds
/// microkernel execution, while sharding `8192x{512,768}` LM heads 5–8 way.
#[cfg(target_arch = "x86_64")]
const VEC_MIN_SHARD_WORK_WIDE_SIMD: usize = 768 * 1024;

/// Minimum padded MACs (`row_count * n_groups * group_size`) per Rayon shard for
/// `qmat_vec_slice` on narrower/edge backends (`SSSE3/SSE4.1`, `ARM64 NEON/dotprod`,
/// and `scalar`). Shards `768x576` (`o_proj`, `in_pad = 640`), `768x768`, `1536x768`,
/// and `1568x768` across all 4 cores on 4-core CPUs while keeping tiny projections
/// (`24x3072`, `96x768`, `128x512`) serial.
const VEC_MIN_SHARD_WORK_EDGE: usize = 112 * 1024;

/// Minimum output rows required before `qmat_vec_slice` considers row sharding.
const VEC_MIN_SHARD_ROWS: usize = 64;

/// Minimum output rows per shard when sharding `qmat_vec_slice`.
const VEC_MIN_ROWS_PER_SHARD: usize = 32;

/// Maximum number of Rayon shards for a single `qmat_vec_slice` call, preventing
/// cross-CCX/CCD oversubscription on high-core-count CPUs.
const VEC_MAX_SHARDS: usize = 8;

/// Minimum padded MACs (`chunk_m * row_count * n_groups * group_size`) per Rayon shard
/// for 2D `(token_chunk × row_tile)` sharding in `qmat_mat` on wide-SIMD backends (`AVX2+FMA`).
/// Sized (`768 * 640`) so `out_proj` (`768x640`), `engram_kv_proj` (`1536x768`), and
/// `qkvg_proj` (`1728x768`) saturate 16-core CPUs on 18-token suffixes and 4–12-token
/// grammar batches while keeping tiny calls serial.
#[cfg(target_arch = "x86_64")]
const MAT_MIN_SHARD_WORK_WIDE_SIMD: usize = 480 * 1024;

/// Minimum padded MACs per Rayon shard for 2D `(token_chunk × row_tile)` sharding in
/// `qmat_mat` on narrower/edge backends (`SSSE3/SSE4.1`, `ARM64 NEON/dotprod`, `scalar`).
/// Saturates all 4 cores on edge CPUs (e.g. Celeron J4125) down to `m = 2` on `out_proj`.
const MAT_MIN_SHARD_WORK_EDGE: usize = 128 * 1024;

/// Minimum output rows required before `qmat_mat` splits rows across Rayon threads.
/// Guards tiny-row projections like `mhc_proj` (`24x3072`) from row splitting.
const MAT_MIN_SHARD_ROWS: usize = 64;

/// Minimum output rows per row shard in `qmat_mat` 2D sharding.
const MAT_MIN_ROWS_PER_SHARD: usize = 32;

/// Row-tile alignment for `qmat_mat` 2D row splits (16 `f32` = 64-byte cache line,
/// and a multiple of 4 for `nf_tiled4` SIMD microkernels), eliminating false sharing
/// on frame-major `out[i * rows + r]` buffers.
const MAT_ROW_TILE_ALIGN: usize = 16;

/// Converts an IEEE 754 binary16 (`fp16`) bit pattern to `f32`.
#[inline]
#[must_use]
pub fn fp16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);

    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            // Subnormal binary16 -> normalized binary32
            let shift = frac.leading_zeros() - 21; // 1..=10
            let norm_frac = (frac << shift) & 0x03FF;
            let norm_exp = (127 - 15 + 1) - shift;
            f32::from_bits(sign | (norm_exp << 23) | (norm_frac << 13))
        }
    } else if exp == 31 {
        // Inf or NaN
        f32::from_bits(sign | (0xFF << 23) | (frac << 13))
    } else {
        let f32_exp = exp + (127 - 15);
        f32::from_bits(sign | (f32_exp << 23) | (frac << 13))
    }
}

/// Rounds half-way cases away from zero, matching Cactus's quantization helper.
#[inline]
#[must_use]
pub fn round_away_from_zero(y: f32) -> f32 {
    if y < 0.0 {
        -(0.5 - y).floor()
    } else {
        (y + 0.5).floor()
    }
}

/// Scalar reference in-place unnormalized Fast Walsh-Hadamard Transform.
#[inline]
fn fwht_scalar(data: &mut [f32]) {
    let len_total = data.len();
    debug_assert!(len_total.is_power_of_two());
    let mut half = 1usize;
    while half < len_total {
        let step = half * 2;
        let mut base = 0usize;
        while base < len_total {
            for offset in base..base + half {
                let lhs = data[offset];
                let rhs = data[offset + half];
                data[offset] = lhs + rhs;
                data[offset + half] = lhs - rhs;
            }
            base += step;
        }
        half = step;
    }
}

/// In-place unnormalized Fast Walsh-Hadamard Transform (requires power-of-2 length).
#[inline]
pub fn fwht(data: &mut [f32]) {
    debug_assert!(data.len().is_power_of_two());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::fwht_avx2(data);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1")
            && std::arch::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: Runtime check confirmed SSSE3 and SSE4.1 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::fwht_sse41(data);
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
                simd_aarch64::fwht_neon(data);
            }
            return;
        }
    }
    fwht_scalar(data);
}

/// Reusable Hadamard-rotated symmetric int8 activation buffer for CQ2/CQ4 matmuls.
#[derive(Debug, Default, Clone)]
pub struct QuantizedActivation {
    pub q: Vec<i8>,
    pub scales: Vec<f32>,
    pub group_size: usize,
    tmp: Vec<f32>,
    /// Pre-deinterleaved `q` for `group_size == 128` CQ2 kernels:
    /// 4 contiguous 32-byte lanes `[lane0(32), lane1(32), lane2(32), lane3(32)]` per group.
    q_cq2: Vec<i8>,
    /// Pre-deinterleaved `q` for `group_size == 128` CQ4 kernels:
    /// 2 contiguous 64-byte lanes `[evens(64), odds(64)]` per group.
    q_cq4: Vec<i8>,
    /// Unsigned `|q|` (`0..=128`) in `q_cq2` layout for x86 `pmaddubsw`.
    #[cfg(target_arch = "x86_64")]
    abs_q_cq2: Vec<u8>,
    /// Unsigned `|q|` (`0..=128`) in `q_cq4` layout for x86 `pmaddubsw`.
    #[cfg(target_arch = "x86_64")]
    abs_q_cq4: Vec<u8>,
}

impl QuantizedActivation {
    /// Quantizes activation vector `x` into `group_size`-element Hadamard-rotated int8 groups.
    pub fn set(&mut self, x: &[f32], group_size: usize) {
        debug_assert!(group_size.is_power_of_two());
        let n_groups = x.len().div_ceil(group_size);
        let in_pad = n_groups * group_size;

        self.group_size = group_size;
        self.q.resize(in_pad, 0);
        self.scales.resize(n_groups, 1.0);
        self.tmp.resize(group_size, 0.0);

        let inv_sqrt_g = 1.0 / (group_size as f32).sqrt();

        for gi in 0..n_groups {
            let start = gi * group_size;
            let end = (start + group_size).min(x.len());
            let copy_len = end - start;
            self.tmp[..copy_len].copy_from_slice(&x[start..end]);
            self.tmp[copy_len..group_size].fill(0.0);

            fwht(&mut self.tmp[..group_size]);

            let q_dst = &mut self.q[start..start + group_size];
            self.scales[gi] =
                quantize_rotated_group(&mut self.tmp[..group_size], inv_sqrt_g, q_dst);
        }

        self.prepare_deinterleaved();
    }

    /// Returns `true` if pre-deinterleaved `group_size == 128` buffers are ready for `in_pad` elements.
    #[inline]
    #[must_use]
    fn has_deinterleaved_g128(&self, in_pad: usize) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            self.q_cq2.len() >= in_pad
                && self.q_cq4.len() >= in_pad
                && self.abs_q_cq2.len() >= in_pad
                && self.abs_q_cq4.len() >= in_pad
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            self.q_cq2.len() >= in_pad && self.q_cq4.len() >= in_pad
        }
    }

    /// Pre-deinterleaves `self.q` (and `|self.q|` on x86-64) once for `group_size == 128`.
    fn prepare_deinterleaved(&mut self) {
        if self.group_size != 128 || self.q.is_empty() || self.q.len() % 128 != 0 {
            self.q_cq2.clear();
            self.q_cq4.clear();
            #[cfg(target_arch = "x86_64")]
            {
                self.abs_q_cq2.clear();
                self.abs_q_cq4.clear();
            }
            return;
        }

        let in_pad = self.q.len();
        self.q_cq2.resize(in_pad, 0);
        self.q_cq4.resize(in_pad, 0);

        #[cfg(target_arch = "x86_64")]
        {
            self.abs_q_cq2.resize(in_pad, 0);
            self.abs_q_cq4.resize(in_pad, 0);
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: Runtime check confirmed AVX2 support.
                #[allow(unsafe_code)]
                unsafe {
                    simd_x86::deinterleave_g128_avx2(
                        &self.q,
                        &mut self.q_cq2,
                        &mut self.abs_q_cq2,
                        &mut self.q_cq4,
                        &mut self.abs_q_cq4,
                    );
                }
                return;
            }
            if std::arch::is_x86_feature_detected!("sse4.1")
                && std::arch::is_x86_feature_detected!("ssse3")
            {
                // SAFETY: Runtime check confirmed SSSE3 and SSE4.1 support.
                #[allow(unsafe_code)]
                unsafe {
                    simd_x86::deinterleave_g128_sse41(
                        &self.q,
                        &mut self.q_cq2,
                        &mut self.abs_q_cq2,
                        &mut self.q_cq4,
                        &mut self.abs_q_cq4,
                    );
                }
                return;
            }
            deinterleave_g128_scalar(
                &self.q,
                &mut self.q_cq2,
                &mut self.q_cq4,
                Some(&mut self.abs_q_cq2),
                Some(&mut self.abs_q_cq4),
            );
        }

        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: Runtime check confirmed NEON support.
                #[allow(unsafe_code)]
                unsafe {
                    simd_aarch64::deinterleave_g128_neon(&self.q, &mut self.q_cq2, &mut self.q_cq4);
                }
                return;
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        deinterleave_g128_scalar(&self.q, &mut self.q_cq2, &mut self.q_cq4, None, None);
    }
}

/// Scalar reference pre-deinterleave for `group_size == 128` activations.
fn deinterleave_g128_scalar(
    q: &[i8],
    q_cq2: &mut [i8],
    q_cq4: &mut [i8],
    mut abs_q_cq2: Option<&mut [u8]>,
    mut abs_q_cq4: Option<&mut [u8]>,
) {
    let n_groups = q.len() / 128;
    for gi in 0..n_groups {
        let base = gi * 128;
        let src = &q[base..base + 128];

        let dst2 = &mut q_cq2[base..base + 128];
        for k in 0..32 {
            dst2[k] = src[4 * k];
            dst2[32 + k] = src[4 * k + 1];
            dst2[64 + k] = src[4 * k + 2];
            dst2[96 + k] = src[4 * k + 3];
        }
        if let Some(abs2) = abs_q_cq2.as_deref_mut() {
            for (d, &s) in abs2[base..base + 128].iter_mut().zip(dst2.iter()) {
                *d = s.unsigned_abs();
            }
        }

        let dst4 = &mut q_cq4[base..base + 128];
        for k in 0..64 {
            dst4[k] = src[2 * k];
            dst4[64 + k] = src[2 * k + 1];
        }
        if let Some(abs4) = abs_q_cq4.as_deref_mut() {
            for (d, &s) in abs4[base..base + 128].iter_mut().zip(dst4.iter()) {
                *d = s.unsigned_abs();
            }
        }
    }
}

/// Scalar reference: scales `tmp` by `inv_sqrt_g`, computes abs-max scale, and quantizes to `i8`.
#[inline]
fn quantize_rotated_group_scalar(tmp: &mut [f32], inv_sqrt_g: f32, q_dst: &mut [i8]) -> f32 {
    let mut mx = 0.0f32;
    for v in tmp.iter_mut() {
        *v *= inv_sqrt_g;
        let av = v.abs();
        if av > mx {
            mx = av;
        }
    }

    let scale = if mx > 0.0 { mx / 127.0 } else { 1.0 };
    let inv_scale = 1.0 / scale;

    for (dst, &v) in q_dst.iter_mut().zip(tmp.iter()) {
        *dst = round_away_from_zero(v * inv_scale).clamp(-127.0, 127.0) as i8;
    }
    scale
}

/// Scales Hadamard-rotated `tmp` by `inv_sqrt_g`, computes abs-max scale, and quantizes to `i8`.
#[inline]
fn quantize_rotated_group(tmp: &mut [f32], inv_sqrt_g: f32, q_dst: &mut [i8]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support.
            #[allow(unsafe_code)]
            return unsafe { simd_x86::quantize_rotated_group_avx2(tmp, inv_sqrt_g, q_dst) };
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            return unsafe { simd_x86::quantize_rotated_group_sse41(tmp, inv_sqrt_g, q_dst) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Runtime check confirmed NEON support.
            #[allow(unsafe_code)]
            return unsafe { simd_aarch64::quantize_rotated_group_neon(tmp, inv_sqrt_g, q_dst) };
        }
    }
    quantize_rotated_group_scalar(tmp, inv_sqrt_g, q_dst)
}

/// Scalar reference CQ2 group dot product (`group_size` elements = `group_size / 4` packed bytes).
#[inline]
#[must_use]
fn dot_cq2_group_scalar(packed: &[u8], table: &[i8; 16], q: &[i8]) -> i32 {
    let mut sum = 0i32;
    for (byte_idx, &b) in packed.iter().enumerate() {
        let base = byte_idx * 4;
        let w0 = i32::from(table[(b & 3) as usize]);
        let w1 = i32::from(table[((b >> 2) & 3) as usize]);
        let w2 = i32::from(table[((b >> 4) & 3) as usize]);
        let w3 = i32::from(table[((b >> 6) & 3) as usize]);
        sum += w0 * i32::from(q[base])
            + w1 * i32::from(q[base + 1])
            + w2 * i32::from(q[base + 2])
            + w3 * i32::from(q[base + 3]);
    }
    sum
}

/// CQ2 group dot product (`group_size` elements = `group_size / 4` packed bytes).
#[inline]
#[must_use]
pub fn dot_cq2_group(packed: &[u8], table: &[i8; 16], q: &[i8]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support.
            #[allow(unsafe_code)]
            return unsafe { simd_x86::dot_cq2_group_avx2(packed, table, q) };
        }
        if std::arch::is_x86_feature_detected!("sse4.1")
            && std::arch::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: Runtime check confirmed SSSE3 and SSE4.1 support.
            #[allow(unsafe_code)]
            return unsafe { simd_x86::dot_cq2_group_sse41(packed, table, q) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: Runtime check confirmed NEON + dotprod support.
            #[allow(unsafe_code)]
            return unsafe { simd_aarch64::dot_cq2_group_dotprod(packed, table, q) };
        }
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Runtime check confirmed NEON support.
            #[allow(unsafe_code)]
            return unsafe { simd_aarch64::dot_cq2_group_neon(packed, table, q) };
        }
    }
    dot_cq2_group_scalar(packed, table, q)
}

/// Scalar reference CQ4 group dot product (`group_size` elements = `group_size / 2` packed bytes).
#[inline]
#[must_use]
fn dot_cq4_group_scalar(packed: &[u8], table: &[i8; 16], q: &[i8]) -> i32 {
    let mut sum = 0i32;
    for (byte_idx, &b) in packed.iter().enumerate() {
        let base = byte_idx * 2;
        let w0 = i32::from(table[(b & 0x0F) as usize]);
        let w1 = i32::from(table[((b >> 4) & 0x0F) as usize]);
        sum += w0 * i32::from(q[base]) + w1 * i32::from(q[base + 1]);
    }
    sum
}

/// CQ4 group dot product (`group_size` elements = `group_size / 2` packed bytes).
#[inline]
#[must_use]
pub fn dot_cq4_group(packed: &[u8], table: &[i8; 16], q: &[i8]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support.
            #[allow(unsafe_code)]
            return unsafe { simd_x86::dot_cq4_group_avx2(packed, table, q) };
        }
        if std::arch::is_x86_feature_detected!("sse4.1")
            && std::arch::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: Runtime check confirmed SSSE3 and SSE4.1 support.
            #[allow(unsafe_code)]
            return unsafe { simd_x86::dot_cq4_group_sse41(packed, table, q) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: Runtime check confirmed NEON + dotprod support.
            #[allow(unsafe_code)]
            return unsafe { simd_aarch64::dot_cq4_group_dotprod(packed, table, q) };
        }
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Runtime check confirmed NEON support.
            #[allow(unsafe_code)]
            return unsafe { simd_aarch64::dot_cq4_group_neon(packed, table, q) };
        }
    }
    dot_cq4_group_scalar(packed, table, q)
}

/// Quantized matrix-vector multiply `out = mat @ act` for all rows of `mat`.
#[inline]
pub fn qmat_vec(mmap: &[u8], mat: &QMat, act: &QuantizedActivation, out: &mut [f32]) {
    qmat_vec_slice(mmap, mat, 0, mat.rows, act, out);
}

/// Scalar reference quantized matrix-vector multiply on a contiguous slice of rows.
fn qmat_vec_slice_scalar(
    mmap: &[u8],
    mat: &QMat,
    row_start: usize,
    row_count: usize,
    act: &QuantizedActivation,
    out: &mut [f32],
) {
    let g = mat.group_size;
    let n_g = mat.n_groups;
    let group_bytes = (g * usize::from(mat.bits)) / 8;
    let indices = mat.indices(mmap);
    let table = &mat.table;

    match mat.bits {
        2 => {
            for (local_r, dst) in out[..row_count].iter_mut().enumerate() {
                let r = row_start + local_r;
                let row_idx = &indices[r * mat.row_bytes..(r + 1) * mat.row_bytes];
                let row_nf = &mat.nf[r * n_g..(r + 1) * n_g];
                let mut acc = 0.0f64;
                for gi in 0..n_g {
                    let packed = &row_idx[gi * group_bytes..(gi + 1) * group_bytes];
                    let q_grp = &act.q[gi * g..(gi + 1) * g];
                    let dot = dot_cq2_group_scalar(packed, table, q_grp);
                    acc += f64::from(dot) * f64::from(row_nf[gi]) * f64::from(act.scales[gi]);
                }
                *dst = acc as f32;
            }
        }
        4 => {
            for (local_r, dst) in out[..row_count].iter_mut().enumerate() {
                let r = row_start + local_r;
                let row_idx = &indices[r * mat.row_bytes..(r + 1) * mat.row_bytes];
                let row_nf = &mat.nf[r * n_g..(r + 1) * n_g];
                let mut acc = 0.0f64;
                for gi in 0..n_g {
                    let packed = &row_idx[gi * group_bytes..(gi + 1) * group_bytes];
                    let q_grp = &act.q[gi * g..(gi + 1) * g];
                    let dot = dot_cq4_group_scalar(packed, table, q_grp);
                    acc += f64::from(dot) * f64::from(row_nf[gi]) * f64::from(act.scales[gi]);
                }
                *dst = acc as f32;
            }
        }
        other => unreachable!("unsupported CQ bit width {other}"),
    }
}

/// Active SIMD/scalar backend selected once and cached for the process lifetime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum QMatBackend {
    Scalar = 1,
    #[cfg(target_arch = "x86_64")]
    Sse41 = 2,
    #[cfg(target_arch = "x86_64")]
    Avx2Fma = 3,
    #[cfg(target_arch = "aarch64")]
    Neon = 4,
    #[cfg(target_arch = "aarch64")]
    Dotprod = 5,
}

impl QMatBackend {
    #[inline]
    fn detect() -> Self {
        use std::sync::atomic::{AtomicU8, Ordering};

        static CACHED: AtomicU8 = AtomicU8::new(0);

        match CACHED.load(Ordering::Relaxed) {
            #[cfg(target_arch = "x86_64")]
            3 => Self::Avx2Fma,
            #[cfg(target_arch = "x86_64")]
            2 => Self::Sse41,
            #[cfg(target_arch = "aarch64")]
            5 => Self::Dotprod,
            #[cfg(target_arch = "aarch64")]
            4 => Self::Neon,
            1 => Self::Scalar,
            _ => Self::detect_slow(&CACHED),
        }
    }

    #[cold]
    fn detect_slow(cache: &std::sync::atomic::AtomicU8) -> Self {
        use std::sync::atomic::Ordering;

        let backend = Self::detect_uncached();
        cache.store(backend as u8, Ordering::Relaxed);
        backend
    }

    fn detect_uncached() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                return Self::Avx2Fma;
            }
            if std::arch::is_x86_feature_detected!("sse4.1")
                && std::arch::is_x86_feature_detected!("ssse3")
            {
                return Self::Sse41;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                return Self::Dotprod;
            }
            if std::arch::is_aarch64_feature_detected!("neon") {
                return Self::Neon;
            }
        }
        Self::Scalar
    }

    /// Minimum padded MAC work (`row_count * n_groups * group_size`) per shard for
    /// `qmat_vec_slice` under this backend.
    #[inline]
    const fn vec_min_shard_work(self) -> usize {
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::Avx2Fma => VEC_MIN_SHARD_WORK_WIDE_SIMD,
            #[cfg(target_arch = "x86_64")]
            Self::Sse41 => VEC_MIN_SHARD_WORK_EDGE,
            #[cfg(target_arch = "aarch64")]
            Self::Dotprod | Self::Neon => VEC_MIN_SHARD_WORK_EDGE,
            Self::Scalar => VEC_MIN_SHARD_WORK_EDGE,
        }
    }

    /// Computes the target number of row shards for `qmat_vec_slice`.
    #[inline]
    fn vec_target_shards(self, row_count: usize, in_pad: usize, threads: usize) -> usize {
        if threads <= 1 || row_count < VEC_MIN_SHARD_ROWS {
            return 1;
        }
        let work = row_count.saturating_mul(in_pad);
        let by_work = work / self.vec_min_shard_work();
        if by_work <= 1 {
            return 1;
        }
        let max_shards = threads.min(VEC_MAX_SHARDS);
        let by_rows = row_count / VEC_MIN_ROWS_PER_SHARD;
        by_work.min(max_shards).min(by_rows).max(1)
    }

    /// Minimum padded MAC work (`chunk_m * row_count * in_pad`) per shard for 2D
    /// `(token_chunk × row_tile)` sharding in `qmat_mat` under this backend.
    #[inline]
    const fn mat_min_shard_work(self) -> usize {
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::Avx2Fma => MAT_MIN_SHARD_WORK_WIDE_SIMD,
            #[cfg(target_arch = "x86_64")]
            Self::Sse41 => MAT_MIN_SHARD_WORK_EDGE,
            #[cfg(target_arch = "aarch64")]
            Self::Dotprod | Self::Neon => MAT_MIN_SHARD_WORK_EDGE,
            Self::Scalar => MAT_MIN_SHARD_WORK_EDGE,
        }
    }

    /// Computes the target number of row shards for a single `chunk_m`-token chunk
    /// in `qmat_mat`.
    #[inline]
    fn mat_target_row_shards(
        self,
        chunk_m: usize,
        row_count: usize,
        in_pad: usize,
        max_shards: usize,
    ) -> usize {
        if max_shards <= 1 || row_count < MAT_MIN_SHARD_ROWS {
            return 1;
        }
        let work = chunk_m.saturating_mul(row_count).saturating_mul(in_pad);
        let by_work = work / self.mat_min_shard_work();
        if by_work <= 1 {
            return 1;
        }
        let by_rows = row_count / MAT_MIN_ROWS_PER_SHARD;
        by_work.min(max_shards).min(by_rows).max(1)
    }

    #[inline]
    fn run_slice(
        self,
        mmap: &[u8],
        mat: &QMat,
        row_start: usize,
        row_count: usize,
        act: &QuantizedActivation,
        out: &mut [f32],
    ) {
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::Avx2Fma => {
                // SAFETY: `Self::Avx2Fma` is only constructed after runtime AVX2+FMA detection.
                #[allow(unsafe_code)]
                unsafe {
                    simd_x86::qmat_vec_slice_avx2_fma(mmap, mat, row_start, row_count, act, out);
                }
            }
            #[cfg(target_arch = "x86_64")]
            Self::Sse41 => {
                // SAFETY: `Self::Sse41` is only constructed after runtime SSSE3+SSE4.1 detection.
                #[allow(unsafe_code)]
                unsafe {
                    simd_x86::qmat_vec_slice_sse41(mmap, mat, row_start, row_count, act, out);
                }
            }
            #[cfg(target_arch = "aarch64")]
            Self::Dotprod => {
                // SAFETY: `Self::Dotprod` is only constructed after runtime dotprod detection.
                #[allow(unsafe_code)]
                unsafe {
                    simd_aarch64::qmat_vec_slice_dotprod(mmap, mat, row_start, row_count, act, out);
                }
            }
            #[cfg(target_arch = "aarch64")]
            Self::Neon => {
                // SAFETY: `Self::Neon` is only constructed after runtime NEON detection.
                #[allow(unsafe_code)]
                unsafe {
                    simd_aarch64::qmat_vec_slice_neon(mmap, mat, row_start, row_count, act, out);
                }
            }
            Self::Scalar => qmat_vec_slice_scalar(mmap, mat, row_start, row_count, act, out),
        }
    }

    #[inline]
    fn run_mat_slice(
        self,
        mmap: &[u8],
        mat: &QMat,
        row_start: usize,
        row_count: usize,
        acts: &[&QuantizedActivation],
        outs: &mut [&mut [f32]],
    ) {
        match acts.len() {
            0 => return,
            1 => {
                self.run_slice(mmap, mat, row_start, row_count, acts[0], outs[0]);
                return;
            }
            _ if row_count == 0 => return,
            _ => {}
        }
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::Avx2Fma => {
                // SAFETY: `Self::Avx2Fma` is only constructed after runtime AVX2+FMA detection.
                #[allow(unsafe_code)]
                unsafe {
                    simd_x86::qmat_mat_slice_avx2_fma(mmap, mat, row_start, row_count, acts, outs);
                }
            }
            #[cfg(target_arch = "x86_64")]
            Self::Sse41 => {
                // SAFETY: `Self::Sse41` is only constructed after runtime SSSE3+SSE4.1 detection.
                #[allow(unsafe_code)]
                unsafe {
                    simd_x86::qmat_mat_slice_sse41(mmap, mat, row_start, row_count, acts, outs);
                }
            }
            #[cfg(target_arch = "aarch64")]
            Self::Dotprod => {
                // SAFETY: `Self::Dotprod` is only constructed after runtime dotprod detection.
                #[allow(unsafe_code)]
                unsafe {
                    simd_aarch64::qmat_mat_slice_dotprod(
                        mmap, mat, row_start, row_count, acts, outs,
                    );
                }
            }
            #[cfg(target_arch = "aarch64")]
            Self::Neon => {
                // SAFETY: `Self::Neon` is only constructed after runtime NEON detection.
                #[allow(unsafe_code)]
                unsafe {
                    simd_aarch64::qmat_mat_slice_neon(mmap, mat, row_start, row_count, acts, outs);
                }
            }
            Self::Scalar => qmat_mat_slice_scalar(mmap, mat, row_start, row_count, acts, outs),
        }
    }
}

/// Scalar reference batched quantized matrix-matrix multiply on a contiguous slice of rows
/// `[row_start .. row_start + row_count)` across `acts.len()` activation vectors.
///
/// Unpacks each weight row once and dots it against up to 8 activations simultaneously,
/// producing bit-exact results matching `qmat_vec_slice_scalar`.
#[allow(clippy::needless_range_loop)]
fn qmat_mat_slice_scalar(
    mmap: &[u8],
    mat: &QMat,
    row_start: usize,
    row_count: usize,
    acts: &[&QuantizedActivation],
    outs: &mut [&mut [f32]],
) {
    let m_total = acts.len();
    debug_assert_eq!(m_total, outs.len());
    if m_total == 0 || row_count == 0 {
        return;
    }

    let g = mat.group_size;
    let n_g = mat.n_groups;
    let group_bytes = (g * usize::from(mat.bits)) / 8;
    let indices = mat.indices(mmap);
    let table = &mat.table;

    // Process up to 8 activations per pass so accumulators stay on the stack with zero allocations.
    let mut batch_start = 0usize;
    while batch_start < m_total {
        let batch_end = (batch_start + 8).min(m_total);
        let batch_acts = &acts[batch_start..batch_end];
        let batch_outs = &mut outs[batch_start..batch_end];
        let m = batch_acts.len();

        match mat.bits {
            2 => {
                for local_r in 0..row_count {
                    let r = row_start + local_r;
                    let row_idx = &indices[r * mat.row_bytes..(r + 1) * mat.row_bytes];
                    let row_nf = &mat.nf[r * n_g..(r + 1) * n_g];
                    let mut sums = [0.0f64; 8];
                    for gi in 0..n_g {
                        let packed = &row_idx[gi * group_bytes..(gi + 1) * group_bytes];
                        let q_off = gi * g;
                        let mut dots = [0i32; 8];
                        for (byte_idx, &b) in packed.iter().enumerate() {
                            let base = q_off + byte_idx * 4;
                            let w0 = i32::from(table[(b & 3) as usize]);
                            let w1 = i32::from(table[((b >> 2) & 3) as usize]);
                            let w2 = i32::from(table[((b >> 4) & 3) as usize]);
                            let w3 = i32::from(table[((b >> 6) & 3) as usize]);
                            for mi in 0..m {
                                let q = &batch_acts[mi].q;
                                dots[mi] += w0 * i32::from(q[base])
                                    + w1 * i32::from(q[base + 1])
                                    + w2 * i32::from(q[base + 2])
                                    + w3 * i32::from(q[base + 3]);
                            }
                        }
                        let nf = f64::from(row_nf[gi]);
                        for mi in 0..m {
                            sums[mi] +=
                                f64::from(dots[mi]) * nf * f64::from(batch_acts[mi].scales[gi]);
                        }
                    }
                    for mi in 0..m {
                        batch_outs[mi][local_r] = sums[mi] as f32;
                    }
                }
            }
            4 => {
                for local_r in 0..row_count {
                    let r = row_start + local_r;
                    let row_idx = &indices[r * mat.row_bytes..(r + 1) * mat.row_bytes];
                    let row_nf = &mat.nf[r * n_g..(r + 1) * n_g];
                    let mut sums = [0.0f64; 8];
                    for gi in 0..n_g {
                        let packed = &row_idx[gi * group_bytes..(gi + 1) * group_bytes];
                        let q_off = gi * g;
                        let mut dots = [0i32; 8];
                        for (byte_idx, &b) in packed.iter().enumerate() {
                            let base = q_off + byte_idx * 2;
                            let w0 = i32::from(table[(b & 0x0F) as usize]);
                            let w1 = i32::from(table[((b >> 4) & 0x0F) as usize]);
                            for mi in 0..m {
                                let q = &batch_acts[mi].q;
                                dots[mi] += w0 * i32::from(q[base]) + w1 * i32::from(q[base + 1]);
                            }
                        }
                        let nf = f64::from(row_nf[gi]);
                        for mi in 0..m {
                            sums[mi] +=
                                f64::from(dots[mi]) * nf * f64::from(batch_acts[mi].scales[gi]);
                        }
                    }
                    for mi in 0..m {
                        batch_outs[mi][local_r] = sums[mi] as f32;
                    }
                }
            }
            other => unreachable!("unsupported CQ bit width {other}"),
        }

        batch_start = batch_end;
    }
}

/// Recursively shards `qmat_mat_slice` across `PARALLEL_ROW_CHUNK`-sized row chunks using
/// `rayon::join` with zero heap allocations for `acts.len() <= 8`.
fn run_mat_slice_parallel(
    backend: QMatBackend,
    mmap: &[u8],
    mat: &QMat,
    row_start: usize,
    row_count: usize,
    acts: &[&QuantizedActivation],
    outs: &mut [&mut [f32]],
) {
    if row_count <= PARALLEL_ROW_CHUNK {
        backend.run_mat_slice(mmap, mat, row_start, row_count, acts, outs);
        return;
    }

    let n_chunks = row_count.div_ceil(PARALLEL_ROW_CHUNK);
    let left_rows = (n_chunks / 2) * PARALLEL_ROW_CHUNK;
    let right_rows = row_count - left_rows;
    let m = outs.len();

    if m <= 8 {
        let mut left_arr: [&mut [f32]; 8] = Default::default();
        let mut right_arr: [&mut [f32]; 8] = Default::default();
        for (i, o) in outs.iter_mut().enumerate() {
            let (l, r) = o.split_at_mut(left_rows);
            left_arr[i] = l;
            right_arr[i] = r;
        }
        rayon::join(
            || {
                run_mat_slice_parallel(
                    backend,
                    mmap,
                    mat,
                    row_start,
                    left_rows,
                    acts,
                    &mut left_arr[..m],
                );
            },
            || {
                run_mat_slice_parallel(
                    backend,
                    mmap,
                    mat,
                    row_start + left_rows,
                    right_rows,
                    acts,
                    &mut right_arr[..m],
                );
            },
        );
    } else {
        let mut left_vec: Vec<&mut [f32]> = Vec::with_capacity(m);
        let mut right_vec: Vec<&mut [f32]> = Vec::with_capacity(m);
        for o in outs.iter_mut() {
            let (l, r) = o.split_at_mut(left_rows);
            left_vec.push(l);
            right_vec.push(r);
        }
        rayon::join(
            || {
                run_mat_slice_parallel(
                    backend,
                    mmap,
                    mat,
                    row_start,
                    left_rows,
                    acts,
                    &mut left_vec,
                );
            },
            || {
                run_mat_slice_parallel(
                    backend,
                    mmap,
                    mat,
                    row_start + left_rows,
                    right_rows,
                    acts,
                    &mut right_vec,
                );
            },
        );
    }
}

/// Single-threaded batched quantized matrix-matrix multiply on a contiguous slice of rows
/// `[row_start .. row_start + row_count)` across `acts.len()` activation vectors.
///
/// Writes `outs[i][local_r] = (mat @ acts[i])[row_start + local_r]`.
#[inline]
pub fn qmat_mat_slice_serial(
    mmap: &[u8],
    mat: &QMat,
    row_start: usize,
    row_count: usize,
    acts: &[&QuantizedActivation],
    outs: &mut [&mut [f32]],
) {
    debug_assert_eq!(acts.len(), outs.len());
    debug_assert!(row_start + row_count <= mat.rows);
    for (act, out) in acts.iter().zip(outs.iter()) {
        debug_assert_eq!(act.group_size, mat.group_size);
        debug_assert!(out.len() >= row_count);
    }

    match acts.len() {
        0 => {}
        1 => qmat_vec_slice_serial(mmap, mat, row_start, row_count, acts[0], outs[0]),
        _ if row_count == 0 => {}
        _ => QMatBackend::detect().run_mat_slice(mmap, mat, row_start, row_count, acts, outs),
    }
}

/// Batched quantized matrix-matrix multiply on a contiguous slice of rows
/// `[row_start .. row_start + row_count)` across `acts.len()` activation vectors.
///
/// Shards rows across Rayon threads when `row_count >= PARALLEL_ROW_THRESHOLD` (matching
/// `qmat_vec_slice`), writing `outs[i][local_r] = (mat @ acts[i])[row_start + local_r]`.
pub fn qmat_mat_slice(
    mmap: &[u8],
    mat: &QMat,
    row_start: usize,
    row_count: usize,
    acts: &[&QuantizedActivation],
    outs: &mut [&mut [f32]],
) {
    debug_assert_eq!(acts.len(), outs.len());
    debug_assert!(row_start + row_count <= mat.rows);
    for (act, out) in acts.iter().zip(outs.iter()) {
        debug_assert_eq!(act.group_size, mat.group_size);
        debug_assert!(out.len() >= row_count);
    }

    match acts.len() {
        0 => {}
        1 => qmat_vec_slice(mmap, mat, row_start, row_count, acts[0], outs[0]),
        _ if row_count == 0 => {}
        _ => {
            let backend = QMatBackend::detect();
            if row_count >= PARALLEL_ROW_THRESHOLD {
                run_mat_slice_parallel(backend, mmap, mat, row_start, row_count, acts, outs);
            } else {
                backend.run_mat_slice(mmap, mat, row_start, row_count, acts, outs);
            }
        }
    }
}

/// Single-threaded batched quantized matrix-matrix multiply `out[i, :] = mat @ acts[i]`
/// for all rows of `mat` across a contiguous slice of activation vectors.
///
/// `out` is laid out frame-major as `[acts.len(), mat.rows]` (`out.len() >= acts.len() * mat.rows`),
/// where frame `i`, row `r` is stored at `out[i * mat.rows + r]`.
/// Used inside outer Rayon parallel regions (such as encoder frame-chunk parallelism).
pub fn qmat_mat_serial(mmap: &[u8], mat: &QMat, acts: &[QuantizedActivation], out: &mut [f32]) {
    let m_total = acts.len();
    let rows = mat.rows;
    debug_assert!(out.len() >= m_total * rows);
    for act in acts {
        debug_assert_eq!(act.group_size, mat.group_size);
    }

    match m_total {
        0 => {}
        1 => qmat_vec_serial(mmap, mat, &acts[0], &mut out[..rows]),
        _ if rows == 0 => {}
        _ => {
            let backend = QMatBackend::detect();
            let mut batch_start = 0usize;
            while batch_start < m_total {
                let batch_end = (batch_start + 8).min(m_total);
                let batch_len = batch_end - batch_start;
                if batch_len == 1 {
                    backend.run_slice(
                        mmap,
                        mat,
                        0,
                        rows,
                        &acts[batch_start],
                        &mut out[batch_start * rows..batch_end * rows],
                    );
                } else {
                    let mut act_refs: [&QuantizedActivation; 8] = [&acts[batch_start]; 8];
                    for i in 0..batch_len {
                        act_refs[i] = &acts[batch_start + i];
                    }
                    let mut out_slices: [&mut [f32]; 8] = Default::default();
                    let mut rem = &mut out[batch_start * rows..batch_end * rows];
                    for slice in out_slices.iter_mut().take(batch_len) {
                        let (head, tail) = rem.split_at_mut(rows);
                        *slice = head;
                        rem = tail;
                    }
                    backend.run_mat_slice(
                        mmap,
                        mat,
                        0,
                        rows,
                        &act_refs[..batch_len],
                        &mut out_slices[..batch_len],
                    );
                }
                batch_start = batch_end;
            }
        }
    }
}

/// Greatest common divisor for balancing 2D `(token_chunk × row_tile)` waves across threads.
#[inline]
const fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Computes the 16-row-aligned split point for `run_mat_slice_sharded`.
///
/// Requires `row_start % MAT_ROW_TILE_ALIGN == 0` and `row_count >= MAT_ROW_TILE_ALIGN * 2`.
#[inline]
fn mat_aligned_split_mid(
    row_start: usize,
    row_count: usize,
    left_shards: usize,
    shards: usize,
) -> usize {
    let approx_mid = row_start + (row_count * left_shards) / shards;
    let min_mid = row_start + MAT_ROW_TILE_ALIGN;
    let max_mid = (row_start + row_count - MAT_ROW_TILE_ALIGN) & !(MAT_ROW_TILE_ALIGN - 1);
    ((approx_mid + MAT_ROW_TILE_ALIGN / 2) & !(MAT_ROW_TILE_ALIGN - 1)).clamp(min_mid, max_mid)
}

/// Recursively shards a `1..=8`-token `run_mat_slice` across `shards` balanced,
/// 16-row-aligned tiles using zero-allocation `rayon::join`.
#[allow(clippy::too_many_arguments)]
fn run_mat_slice_sharded(
    backend: QMatBackend,
    mmap: &[u8],
    mat: &QMat,
    row_start: usize,
    row_count: usize,
    acts: &[&QuantizedActivation],
    outs: &mut [&mut [f32]],
    shards: usize,
) {
    if shards <= 1 || row_count < MAT_ROW_TILE_ALIGN * 2 {
        backend.run_mat_slice(mmap, mat, row_start, row_count, acts, outs);
        return;
    }

    let left_shards = shards / 2;
    let right_shards = shards - left_shards;
    let aligned_mid = mat_aligned_split_mid(row_start, row_count, left_shards, shards);
    let left_rows = aligned_mid - row_start;
    let right_rows = row_count - left_rows;
    let m = outs.len();
    debug_assert!(m <= 8);

    let mut left_arr: [&mut [f32]; 8] = Default::default();
    let mut right_arr: [&mut [f32]; 8] = Default::default();
    for (i, o) in outs.iter_mut().enumerate() {
        let (l, r) = o.split_at_mut(left_rows);
        left_arr[i] = l;
        right_arr[i] = r;
    }

    rayon::join(
        || {
            run_mat_slice_sharded(
                backend,
                mmap,
                mat,
                row_start,
                left_rows,
                acts,
                &mut left_arr[..m],
                left_shards,
            );
        },
        || {
            run_mat_slice_sharded(
                backend,
                mmap,
                mat,
                aligned_mid,
                right_rows,
                acts,
                &mut right_arr[..m],
                right_shards,
            );
        },
    );
}

/// Executes a `1..=8`-token chunk across `row_shards` 16-row-aligned Rayon shards
/// with zero heap allocations.
fn run_mat_chunk_sharded(
    backend: QMatBackend,
    mmap: &[u8],
    mat: &QMat,
    acts: &[QuantizedActivation],
    out: &mut [f32],
    row_shards: usize,
) {
    let m = acts.len();
    let rows = mat.rows;
    debug_assert!((1..=8).contains(&m));
    debug_assert!(out.len() >= m * rows);

    let mut act_refs: [&QuantizedActivation; 8] = [&acts[0]; 8];
    for (dst, src) in act_refs.iter_mut().zip(acts.iter()).skip(1) {
        *dst = src;
    }
    let mut out_slices: [&mut [f32]; 8] = Default::default();
    let mut rem = &mut out[..m * rows];
    for slice in out_slices.iter_mut().take(m) {
        let (head, tail) = rem.split_at_mut(rows);
        *slice = head;
        rem = tail;
    }

    if row_shards <= 1 {
        backend.run_mat_slice(mmap, mat, 0, rows, &act_refs[..m], &mut out_slices[..m]);
    } else {
        run_mat_slice_sharded(
            backend,
            mmap,
            mat,
            0,
            rows,
            &act_refs[..m],
            &mut out_slices[..m],
            row_shards,
        );
    }
}

/// Rayon-parallel batched quantized matrix-matrix multiply `out[i, :] = mat @ acts[i]`
/// for all rows of `mat` across a contiguous slice of activation vectors.
///
/// Uses 1D token-chunk sharding (multiples of 8 frames) when `acts.len() >= threads * 8`,
/// and 2D `(token_chunk × row_tile)` sharding with 16-row-aligned tiles when
/// `2 <= acts.len() < threads * 8` so small batches saturate all cores without breaking
/// 8-frame SIMD weight reuse. Produces bit-for-bit identical results to [`qmat_mat_serial`].
pub fn qmat_mat(mmap: &[u8], mat: &QMat, acts: &[QuantizedActivation], out: &mut [f32]) {
    let m_total = acts.len();
    let rows = mat.rows;
    debug_assert!(out.len() >= m_total * rows);

    if m_total == 0 || rows == 0 {
        return;
    }
    if m_total == 1 {
        qmat_vec(mmap, mat, &acts[0], &mut out[..rows]);
        return;
    }

    let threads = rayon::current_num_threads();
    if threads <= 1 {
        qmat_mat_serial(mmap, mat, acts, out);
        return;
    }

    if m_total >= threads.saturating_mul(8) {
        let chunk_frames = (m_total.div_ceil(threads).div_ceil(8) * 8).max(8);
        acts.par_chunks(chunk_frames)
            .zip(out[..m_total * rows].par_chunks_mut(chunk_frames * rows))
            .for_each(|(act_chunk, out_chunk)| {
                qmat_mat_serial(mmap, mat, act_chunk, out_chunk);
            });
        return;
    }

    let backend = QMatBackend::detect();
    let in_pad = mat.n_groups.saturating_mul(mat.group_size);
    let total_work = m_total.saturating_mul(rows).saturating_mul(in_pad);
    if total_work < backend.mat_min_shard_work().saturating_mul(2) {
        qmat_mat_serial(mmap, mat, acts, out);
        return;
    }

    let full_chunks = m_total / 8;
    let tail_len = m_total % 8;
    let n_tok_chunks = full_chunks + usize::from(tail_len > 0);

    let full_row_shards = if full_chunks > 0 {
        let target = threads / gcd_usize(threads, full_chunks);
        backend.mat_target_row_shards(8, rows, in_pad, target)
    } else {
        1
    };
    let tail_row_shards = if tail_len > 0 {
        backend.mat_target_row_shards(tail_len, rows, in_pad, threads)
    } else {
        1
    };

    if n_tok_chunks == 1 {
        run_mat_chunk_sharded(
            backend,
            mmap,
            mat,
            acts,
            out,
            tail_row_shards.max(full_row_shards),
        );
        return;
    }

    acts.par_chunks(8)
        .zip(out[..m_total * rows].par_chunks_mut(8 * rows))
        .for_each(|(act_chunk, out_chunk)| {
            let row_shards = if act_chunk.len() == 8 {
                full_row_shards
            } else {
                tail_row_shards
            };
            run_mat_chunk_sharded(backend, mmap, mat, act_chunk, out_chunk, row_shards);
        });
}

/// Single-threaded quantized matrix-vector multiply `out = mat @ act` for all rows of `mat`.
///
/// Used inside outer Rayon parallel regions to avoid nested work-stealing overhead.
#[inline]
pub(crate) fn qmat_vec_serial(mmap: &[u8], mat: &QMat, act: &QuantizedActivation, out: &mut [f32]) {
    qmat_vec_slice_serial(mmap, mat, 0, mat.rows, act, out);
}

/// Single-threaded quantized matrix-vector multiply on a contiguous slice of rows
/// `[row_start .. row_start + row_count)`.
///
/// Used inside outer Rayon parallel regions (such as parallel multi-beam evaluation)
/// to avoid nested work-stealing overhead on the `lm_head` projection.
#[inline]
pub(crate) fn qmat_vec_slice_serial(
    mmap: &[u8],
    mat: &QMat,
    row_start: usize,
    row_count: usize,
    act: &QuantizedActivation,
    out: &mut [f32],
) {
    debug_assert_eq!(act.group_size, mat.group_size);
    debug_assert!(row_start + row_count <= mat.rows);
    debug_assert!(out.len() >= row_count);

    QMatBackend::detect().run_slice(mmap, mat, row_start, row_count, act, out);
}

/// Recursively shards `qmat_vec_slice` across `shards` balanced, 4-row-aligned slices
/// using zero-allocation `rayon::join`.
#[allow(clippy::too_many_arguments)]
fn run_vec_slice_parallel(
    backend: QMatBackend,
    mmap: &[u8],
    mat: &QMat,
    row_start: usize,
    row_count: usize,
    act: &QuantizedActivation,
    out: &mut [f32],
    shards: usize,
) {
    if shards <= 1 || row_count < 8 {
        backend.run_slice(mmap, mat, row_start, row_count, act, out);
        return;
    }

    let left_shards = shards / 2;
    let right_shards = shards - left_shards;
    let approx_mid = row_start + (row_count * left_shards) / shards;
    let aligned_mid = ((approx_mid + 2) & !3).clamp(row_start + 4, row_start + row_count - 4);
    let left_rows = aligned_mid - row_start;
    let right_rows = row_count - left_rows;
    let (out_left, out_right) = out[..row_count].split_at_mut(left_rows);

    rayon::join(
        || {
            run_vec_slice_parallel(
                backend,
                mmap,
                mat,
                row_start,
                left_rows,
                act,
                out_left,
                left_shards,
            );
        },
        || {
            run_vec_slice_parallel(
                backend,
                mmap,
                mat,
                aligned_mid,
                right_rows,
                act,
                out_right,
                right_shards,
            );
        },
    );
}

/// Quantized matrix-vector multiply on a contiguous slice of rows `[row_start .. row_start + row_count)`.
pub fn qmat_vec_slice(
    mmap: &[u8],
    mat: &QMat,
    row_start: usize,
    row_count: usize,
    act: &QuantizedActivation,
    out: &mut [f32],
) {
    debug_assert_eq!(act.group_size, mat.group_size);
    debug_assert!(row_start + row_count <= mat.rows);
    debug_assert!(out.len() >= row_count);

    let backend = QMatBackend::detect();
    let in_pad = mat.n_groups.saturating_mul(mat.group_size);
    if row_count < VEC_MIN_SHARD_ROWS
        || row_count.saturating_mul(in_pad) < backend.vec_min_shard_work() * 2
    {
        backend.run_slice(mmap, mat, row_start, row_count, act, out);
        return;
    }
    let shards = backend.vec_target_shards(row_count, in_pad, rayon::current_num_threads());
    if shards <= 1 {
        backend.run_slice(mmap, mat, row_start, row_count, act, out);
    } else {
        run_vec_slice_parallel(backend, mmap, mat, row_start, row_count, act, out, shards);
    }
}

#[inline]
fn unpack_cq2_scaled_scalar(packed: &[u8], scaled_table: &[f32; 4], dst: &mut [f32]) {
    for (bi, &b) in packed.iter().enumerate() {
        let base = bi * 4;
        dst[base] = scaled_table[(b & 3) as usize];
        dst[base + 1] = scaled_table[((b >> 2) & 3) as usize];
        dst[base + 2] = scaled_table[((b >> 4) & 3) as usize];
        dst[base + 3] = scaled_table[((b >> 6) & 3) as usize];
    }
}

#[inline]
fn unpack_cq4_scaled_scalar(packed: &[u8], scaled_table: &[f32; 16], dst: &mut [f32]) {
    for (bi, &b) in packed.iter().enumerate() {
        let base = bi * 2;
        dst[base] = scaled_table[(b & 0x0F) as usize];
        dst[base + 1] = scaled_table[((b >> 4) & 0x0F) as usize];
    }
}

/// Scalar reference row dequantization with `nf * inv_sqrt_g` folded into the lookup table
/// before in-place FWHT.
fn qmat_row_float_scalar(mmap: &[u8], mat: &QMat, row: usize, out: &mut [f32]) {
    debug_assert!(row < mat.rows);
    debug_assert!(out.len() >= mat.cols);

    let g = mat.group_size;
    let n_g = mat.n_groups;
    let group_bytes = (g * usize::from(mat.bits)) / 8;
    let row_idx = mat.row_indices(mmap, row);
    let row_nf = &mat.nf[row * n_g..(row + 1) * n_g];
    let inv_sqrt_g = 1.0 / (g as f32).sqrt();

    let mut tail_buf = [0.0f32; 128];
    debug_assert!(g <= tail_buf.len());

    for gi in 0..n_g {
        let scale = row_nf[gi] * inv_sqrt_g;
        let packed = &row_idx[gi * group_bytes..(gi + 1) * group_bytes];
        let dst_start = gi * g;
        let full_group = dst_start + g <= mat.cols;
        let dst = if full_group {
            &mut out[dst_start..dst_start + g]
        } else {
            &mut tail_buf[..g]
        };

        match mat.bits {
            2 => {
                let scaled_table = [
                    f32::from(mat.table[0]) * scale,
                    f32::from(mat.table[1]) * scale,
                    f32::from(mat.table[2]) * scale,
                    f32::from(mat.table[3]) * scale,
                ];
                unpack_cq2_scaled_scalar(packed, &scaled_table, dst);
            }
            4 => {
                let mut scaled_table = [0.0f32; 16];
                for i in 0..16 {
                    scaled_table[i] = f32::from(mat.table[i]) * scale;
                }
                unpack_cq4_scaled_scalar(packed, &scaled_table, dst);
            }
            other => unreachable!("unsupported CQ bit width {other}"),
        }

        fwht_scalar(dst);

        if !full_group {
            let copy_len = mat.cols - dst_start;
            out[dst_start..dst_start + copy_len].copy_from_slice(&tail_buf[..copy_len]);
        }
    }
}

/// Dequantizes a single row of a `QMat` back into float space (used for `embedding` and `engram.tables`).
pub fn qmat_row_float(mmap: &[u8], mat: &QMat, row: usize, out: &mut [f32]) {
    debug_assert!(row < mat.rows);
    debug_assert!(out.len() >= mat.cols);

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::qmat_row_float_avx2(mmap, mat, row, out);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1")
            && std::arch::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: Runtime check confirmed SSSE3 and SSE4.1 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::qmat_row_float_sse41(mmap, mat, row, out);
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
                simd_aarch64::qmat_row_float_neon(mmap, mat, row, out);
            }
            return;
        }
    }
    qmat_row_float_scalar(mmap, mat, row, out);
}

/// Scalar reference symmetric int8 fake quantization in-place.
#[inline]
fn fake_quant8_scalar(x: &mut [f32]) {
    let mut mx = 0.0f32;
    for &v in x.iter() {
        let av = v.abs();
        if av > mx {
            mx = av;
        }
    }
    if mx == 0.0 {
        return;
    }
    let sc = mx / 127.0;
    let inv_sc = 1.0 / sc;
    for v in x.iter_mut() {
        *v = round_away_from_zero(*v * inv_sc) * sc;
    }
}

/// Symmetric int8 fake quantization in-place (used on Q, K, V, and engram values).
#[inline]
pub fn fake_quant8(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::fake_quant8_avx2(x);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::fake_quant8_sse41(x);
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
                simd_aarch64::fake_quant8_neon(x);
            }
            return;
        }
    }
    fake_quant8_scalar(x);
}

/// Scalar reference zero-centered `RMSNorm`.
#[inline]
fn zc_rms_norm_scalar(x: &[f32], scale: &[f32], out: &mut [f32]) {
    debug_assert_eq!(x.len(), scale.len());
    debug_assert_eq!(x.len(), out.len());
    let mut ss = 0.0f64;
    for &v in x {
        let fv = f64::from(v);
        ss += fv * fv;
    }
    let inv = (1.0 / (ss / x.len() as f64 + 1e-6).sqrt()) as f32;
    for ((dst, &xv), &sv) in out.iter_mut().zip(x.iter()).zip(scale.iter()) {
        *dst = (1.0 + sv) * xv * inv;
    }
}

/// Zero-centered `RMSNorm`: `out[i] = (1.0 + scale[i]) * x[i] / sqrt(mean(x^2) + 1e-6)`.
#[inline]
pub fn zc_rms_norm(x: &[f32], scale: &[f32], out: &mut [f32]) {
    debug_assert_eq!(x.len(), scale.len());
    debug_assert_eq!(x.len(), out.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check confirmed AVX2 and FMA support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::zc_rms_norm_avx2_fma(x, scale, out);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::zc_rms_norm_sse41(x, scale, out);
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
                simd_aarch64::zc_rms_norm_neon(x, scale, out);
            }
            return;
        }
    }
    zc_rms_norm_scalar(x, scale, out);
}

/// Scalar reference in-place zero-centered `RMSNorm`.
#[inline]
fn zc_rms_norm_inplace_scalar(x: &mut [f32], scale: &[f32]) {
    debug_assert_eq!(x.len(), scale.len());
    let mut ss = 0.0f64;
    for &v in x.iter() {
        let fv = f64::from(v);
        ss += fv * fv;
    }
    let inv = (1.0 / (ss / x.len() as f64 + 1e-6).sqrt()) as f32;
    for (xv, &sv) in x.iter_mut().zip(scale.iter()) {
        *xv = (1.0 + sv) * (*xv) * inv;
    }
}

/// In-place zero-centered `RMSNorm`.
#[inline]
pub fn zc_rms_norm_inplace(x: &mut [f32], scale: &[f32]) {
    debug_assert_eq!(x.len(), scale.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check confirmed AVX2 and FMA support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::zc_rms_norm_inplace_avx2_fma(x, scale);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::zc_rms_norm_inplace_sse41(x, scale);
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
                simd_aarch64::zc_rms_norm_inplace_neon(x, scale);
            }
            return;
        }
    }
    zc_rms_norm_inplace_scalar(x, scale);
}

/// Scalar reference unscaled `RMSNorm`.
#[inline]
fn rms_norm_unscaled_scalar(x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(x.len(), out.len());
    let mut ss = 0.0f64;
    for &v in x {
        let fv = f64::from(v);
        ss += fv * fv;
    }
    let inv = (1.0 / (ss / x.len() as f64 + 1e-6).sqrt()) as f32;
    for (dst, &xv) in out.iter_mut().zip(x.iter()) {
        *dst = xv * inv;
    }
}

/// Unscaled `RMSNorm`: `out[i] = x[i] / sqrt(mean(x^2) + 1e-6)`.
#[inline]
pub fn rms_norm_unscaled(x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(x.len(), out.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check confirmed AVX2 and FMA support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::rms_norm_unscaled_avx2_fma(x, out);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::rms_norm_unscaled_sse41(x, out);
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
                simd_aarch64::rms_norm_unscaled_neon(x, out);
            }
            return;
        }
    }
    rms_norm_unscaled_scalar(x, out);
}

/// Fast polynomial `exp(x)` constants (Cody-Waite range reduction + Cephes minimax).
const EXP_LO: f32 = -88.0;
const EXP_HI: f32 = 88.376_25;
const EXP_LOG2E: f32 = std::f32::consts::LOG2_E;
/// Exact high 9-bit part of `ln(2)` (`355 / 512`), so `k * EXP_LN2_HI` is exact for `|k| <= 128`.
const EXP_LN2_HI: f32 = 355.0 / 512.0;
/// Low residual of `ln(2)` (`ln(2) - 355 / 512`).
const EXP_LN2_LO: f32 = -2.121_944_4e-4;
/// Cephes minimax polynomial coefficients for `exp(r) - 1 - r` on `|r| <= ln(2) / 2`.
const EXP_C2: f32 = 0.500_000_06;
const EXP_C3: f32 = 0.166_666_66;
const EXP_C4: f32 = 4.166_579_6e-2;
const EXP_C5: f32 = 8.333_452e-3;
const EXP_C6: f32 = 1.398_2e-3;
const EXP_C7: f32 = 1.987_569_2e-4;

/// Logistic sigmoid `1 / (1 + exp(-x))`.
#[inline]
#[must_use]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `SiLU` / Swish activation `x * sigmoid(x)`.
#[inline]
#[must_use]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Scalar reference in-place `exp(x)`.
#[inline]
fn exp_slice_inplace_scalar(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = v.exp();
    }
}

/// In-place elementwise `exp(x)` using runtime-dispatched SIMD polynomial approximation.
#[inline]
pub(crate) fn exp_slice_inplace(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check confirmed AVX2 and FMA support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::exp_slice_inplace_avx2_fma(x);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::exp_slice_inplace_sse41(x);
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
                simd_aarch64::exp_slice_inplace_neon(x);
            }
            return;
        }
    }
    exp_slice_inplace_scalar(x);
}

/// Scalar reference in-place `SiLU` activation.
#[inline]
fn silu_slice_scalar(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = silu(*v);
    }
}

/// In-place `SiLU` activation `x[i] = x[i] / (1 + exp(-x[i]))`.
#[inline]
pub fn silu_slice(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check confirmed AVX2 and FMA support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::silu_slice_avx2_fma(x);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::silu_slice_sse41(x);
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
                simd_aarch64::silu_slice_neon(x);
            }
            return;
        }
    }
    silu_slice_scalar(x);
}

/// Scalar reference gated multiply `dst[i] *= sigmoid(gate[i])`.
#[inline]
fn mul_sigmoid_slice_scalar(dst: &mut [f32], gate: &[f32]) {
    debug_assert_eq!(dst.len(), gate.len());
    for (d, &g) in dst.iter_mut().zip(gate.iter()) {
        *d *= sigmoid(g);
    }
}

/// In-place gated multiply `dst[i] *= sigmoid(gate[i])`.
#[inline]
pub fn mul_sigmoid_slice(dst: &mut [f32], gate: &[f32]) {
    debug_assert_eq!(dst.len(), gate.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check confirmed AVX2 and FMA support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::mul_sigmoid_slice_avx2_fma(dst, gate);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::mul_sigmoid_slice_sse41(dst, gate);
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
                simd_aarch64::mul_sigmoid_slice_neon(dst, gate);
            }
            return;
        }
    }
    mul_sigmoid_slice_scalar(dst, gate);
}

/// Scalar reference numerically stable in-place softmax.
#[inline]
fn softmax_inplace_scalar(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let mut mx = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > mx {
            mx = v;
        }
    }
    let mut sum = 0.0f64;
    for v in x.iter_mut() {
        let e = (*v - mx).exp();
        *v = e;
        sum += f64::from(e);
    }
    let inv = (1.0 / sum) as f32;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Numerically stable in-place softmax.
#[inline]
pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check confirmed AVX2 and FMA support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::softmax_inplace_avx2_fma(x);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::softmax_inplace_sse41(x);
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
                simd_aarch64::softmax_inplace_neon(x);
            }
            return;
        }
    }
    softmax_inplace_scalar(x);
}

/// Scalar reference numerically stable `log(sum(exp(x)))`.
#[inline]
#[must_use]
fn log_sum_exp_scalar(x: &[f32]) -> f32 {
    if x.is_empty() {
        return f32::NEG_INFINITY;
    }
    let mut mx = f32::NEG_INFINITY;
    for &v in x {
        if v > mx {
            mx = v;
        }
    }
    let mut sum = 0.0f64;
    for &v in x {
        sum += f64::from((v - mx).exp());
    }
    mx + (sum.ln() as f32)
}

/// Numerically stable `log(sum(exp(x)))` using runtime-dispatched SIMD.
///
/// Returns `f32::NEG_INFINITY` for an empty slice.
#[inline]
#[must_use]
pub fn log_sum_exp(x: &[f32]) -> f32 {
    if x.is_empty() {
        return f32::NEG_INFINITY;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check confirmed AVX2 and FMA support.
            #[allow(unsafe_code)]
            return unsafe { simd_x86::log_sum_exp_avx2_fma(x) };
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            return unsafe { simd_x86::log_sum_exp_sse41(x) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Runtime check confirmed NEON support.
            #[allow(unsafe_code)]
            return unsafe { simd_aarch64::log_sum_exp_neon(x) };
        }
    }
    log_sum_exp_scalar(x)
}

/// Scalar reference numerically stable in-place log-softmax.
#[inline]
fn log_softmax_inplace_scalar(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let lse = log_sum_exp_scalar(x);
    for v in x.iter_mut() {
        *v -= lse;
    }
}

/// Numerically stable in-place log-softmax.
#[inline]
pub fn log_softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check confirmed AVX2 and FMA support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::log_softmax_inplace_avx2_fma(x);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::log_softmax_inplace_sse41(x);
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
                simd_aarch64::log_softmax_inplace_neon(x);
            }
            return;
        }
    }
    log_softmax_inplace_scalar(x);
}

/// Precomputes `RoPE` inverse frequencies `1.0 / rope_theta^(2*i / dim)` for `i in 0..dim/2`.
#[must_use]
pub fn compute_rope_inv_freq(dim: usize, rope_theta: f32) -> Vec<f64> {
    let half = dim / 2;
    let theta_f = f64::from(rope_theta);
    let dim_f = dim as f64;
    (0..half)
        .map(|i| 1.0 / theta_f.powf((2 * i) as f64 / dim_f))
        .collect()
}

/// Fills `(cos_out, sin_out)` for position `pos` using precomputed `inv_freq`.
#[inline]
pub fn fill_rope_trig(pos: usize, inv_freq: &[f64], cos_out: &mut [f64], sin_out: &mut [f64]) {
    debug_assert_eq!(inv_freq.len(), cos_out.len());
    debug_assert_eq!(inv_freq.len(), sin_out.len());
    let pos_f = pos as f64;
    for ((&freq, c), s) in inv_freq
        .iter()
        .zip(cos_out.iter_mut())
        .zip(sin_out.iter_mut())
    {
        let (sin_a, cos_a) = (pos_f * freq).sin_cos();
        *c = cos_a;
        *s = sin_a;
    }
}

/// Applies split-half `RoPE` in-place using precomputed `(cos, sin)` tables of length `x.len() / 2`.
#[inline]
pub fn rope_inplace_with_trig(x: &mut [f32], cos: &[f64], sin: &[f64]) {
    let half = x.len() / 2;
    debug_assert_eq!(cos.len(), half);
    debug_assert_eq!(sin.len(), half);
    for i in 0..half {
        let x0 = f64::from(x[i]);
        let x1 = f64::from(x[half + i]);
        let c = cos[i];
        let s = sin[i];
        x[i] = (x0 * c - x1 * s) as f32;
        x[half + i] = (x1 * c + x0 * s) as f32;
    }
}

/// Split-half Rotary Position Embedding (`RoPE`) applied in-place to a single head vector.
#[inline]
pub fn rope_inplace(x: &mut [f32], pos: usize, rope_theta: f32) {
    let dim = x.len();
    let half = dim / 2;
    let pos_f = pos as f64;
    let theta_f = f64::from(rope_theta);
    let dim_f = dim as f64;
    for i in 0..half {
        let freq = 1.0 / theta_f.powf((2 * i) as f64 / dim_f);
        let angle = pos_f * freq;
        let (sin_a, cos_a) = angle.sin_cos();
        let x0 = f64::from(x[i]);
        let x1 = f64::from(x[half + i]);
        x[i] = (x0 * cos_a - x1 * sin_a) as f32;
        x[half + i] = (x1 * cos_a + x0 * sin_a) as f32;
    }
}

/// Fills `f32` `(cos_out, sin_out)` for position `pos` using `f64` `inv_freq`.
///
/// Angles and trigonometric values are evaluated in `f64` for accuracy at large
/// sequence positions and rounded once to `f32`.
#[inline]
pub fn fill_rope_trig_f32(pos: usize, inv_freq: &[f64], cos_out: &mut [f32], sin_out: &mut [f32]) {
    debug_assert_eq!(inv_freq.len(), cos_out.len());
    debug_assert_eq!(inv_freq.len(), sin_out.len());
    let pos_f = pos as f64;
    for ((&freq, c), s) in inv_freq
        .iter()
        .zip(cos_out.iter_mut())
        .zip(sin_out.iter_mut())
    {
        let (sin_a, cos_a) = (pos_f * freq).sin_cos();
        *c = cos_a as f32;
        *s = sin_a as f32;
    }
}

/// Fills contiguous `f32` `(cos_out, sin_out)` tables for positions `start_pos..start_pos + count`.
///
/// Each position occupies `inv_freq.len()` elements in both `cos_out` and `sin_out`.
pub fn fill_rope_trig_f32_range(
    start_pos: usize,
    count: usize,
    inv_freq: &[f64],
    cos_out: &mut [f32],
    sin_out: &mut [f32],
) {
    let half = inv_freq.len();
    debug_assert_eq!(cos_out.len(), count * half);
    debug_assert_eq!(sin_out.len(), count * half);
    for offset in 0..count {
        let base = offset * half;
        fill_rope_trig_f32(
            start_pos + offset,
            inv_freq,
            &mut cos_out[base..base + half],
            &mut sin_out[base..base + half],
        );
    }
}

/// Monotonically growing cache of precomputed `f32` `RoPE` `(cos, sin)` tables
/// indexed by sequence position `0..len`.
///
/// Angles are evaluated in `f64` via precomputed inverse frequencies and stored
/// as contiguous `f32` slices of length `head_dim / 2` per position so callers
/// can hoist trigonometric precomputation outside layer loops and reuse tables
/// across decode steps.
#[derive(Debug, Clone, Default)]
pub struct RopeTableF32 {
    head_dim: usize,
    half_dim: usize,
    rope_theta: f32,
    inv_freq: Vec<f64>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    len: usize,
}

impl RopeTableF32 {
    /// Creates a new `f32` `RoPE` table configured for `head_dim` and `rope_theta`.
    #[must_use]
    pub fn new(head_dim: usize, rope_theta: f32) -> Self {
        let mut table = Self::default();
        table.ensure_configured(head_dim, rope_theta);
        table
    }

    /// Configures the table for `(head_dim, rope_theta)`, resetting cached
    /// positions only when either parameter changes.
    pub fn ensure_configured(&mut self, head_dim: usize, rope_theta: f32) {
        debug_assert_eq!(head_dim % 2, 0, "RoPE head_dim must be even");
        let half = head_dim / 2;
        if self.head_dim == head_dim
            && self.rope_theta.to_bits() == rope_theta.to_bits()
            && self.inv_freq.len() == half
        {
            return;
        }
        self.head_dim = head_dim;
        self.half_dim = half;
        self.rope_theta = rope_theta;
        self.inv_freq = compute_rope_inv_freq(head_dim, rope_theta);
        self.cos.clear();
        self.sin.clear();
        self.len = 0;
    }

    /// Ensures `(cos, sin)` entries are precomputed for all positions `0..len`.
    pub fn ensure_len(&mut self, len: usize) {
        if len <= self.len {
            return;
        }
        let half = self.half_dim;
        let old_len = self.len;
        let new_elems = len * half;
        self.cos.resize(new_elems, 0.0);
        self.sin.resize(new_elems, 0.0);
        if half > 0 {
            let start_elem = old_len * half;
            fill_rope_trig_f32_range(
                old_len,
                len - old_len,
                &self.inv_freq,
                &mut self.cos[start_elem..new_elems],
                &mut self.sin[start_elem..new_elems],
            );
        }
        self.len = len;
    }

    /// Returns precomputed `(cos, sin)` slices of length `head_dim / 2` for `pos`.
    #[inline]
    #[must_use]
    pub fn trig_at(&self, pos: usize) -> (&[f32], &[f32]) {
        debug_assert!(
            pos < self.len,
            "RopeTableF32 position {pos} out of bounds (len={})",
            self.len
        );
        let base = pos * self.half_dim;
        let end = base + self.half_dim;
        (&self.cos[base..end], &self.sin[base..end])
    }

    /// Configured `RoPE` head dimension.
    #[inline]
    #[must_use]
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Configured `RoPE` base frequency `theta`.
    #[inline]
    #[must_use]
    pub fn rope_theta(&self) -> f32 {
        self.rope_theta
    }

    /// Number of cached sequence positions (`0..len`).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if no sequence positions are cached yet.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Scalar reference split-half `RoPE` in-place using precomputed `f32` `(cos, sin)`.
#[inline]
fn rope_inplace_with_trig_f32_scalar(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = (x.len() / 2).min(cos.len()).min(sin.len());
    debug_assert_eq!(x.len() % 2, 0);
    debug_assert_eq!(cos.len(), x.len() / 2);
    debug_assert_eq!(sin.len(), x.len() / 2);
    let (lo, hi) = x.split_at_mut(half);
    for i in 0..half {
        let x0 = lo[i];
        let x1 = hi[i];
        let c = cos[i];
        let s = sin[i];
        lo[i] = x0 * c - x1 * s;
        hi[i] = x1 * c + x0 * s;
    }
}

/// Applies split-half `RoPE` in-place using precomputed `f32` `(cos, sin)` tables
/// of length `x.len() / 2` with runtime SIMD dispatch (`AVX2`, `SSE4.1`, `NEON`, scalar).
#[inline]
pub fn rope_inplace_with_trig_f32(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    debug_assert_eq!(x.len() % 2, 0);
    debug_assert_eq!(cos.len(), x.len() / 2);
    debug_assert_eq!(sin.len(), x.len() / 2);
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check confirmed AVX2 and FMA support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::rope_inplace_with_trig_f32_avx2_fma(x, cos, sin);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::rope_inplace_with_trig_f32_sse41(x, cos, sin);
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
                simd_aarch64::rope_inplace_with_trig_f32_neon(x, cos, sin);
            }
            return;
        }
    }
    rope_inplace_with_trig_f32_scalar(x, cos, sin);
}

/// Scalar reference `dst[i] += w * src[i]`.
#[inline]
fn axpy_f32_scalar(dst: &mut [f32], src: &[f32], w: f32) {
    debug_assert_eq!(dst.len(), src.len());
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += w * s;
    }
}

/// Fused multiply-accumulate `dst[i] += w * src[i]`.
#[inline]
pub fn axpy_f32(dst: &mut [f32], src: &[f32], w: f32) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check confirmed AVX2 and FMA support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::axpy_f32_avx2_fma(dst, src, w);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::axpy_f32_sse41(dst, src, w);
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
                simd_aarch64::axpy_f32_neon(dst, src, w);
            }
            return;
        }
    }
    axpy_f32_scalar(dst, src, w);
}

/// Scalar reference elementwise fused multiply-accumulate `dst[i] += a[i] * b[i]`.
#[inline]
fn fma_slice_f32_scalar(dst: &mut [f32], a: &[f32], b: &[f32]) {
    debug_assert_eq!(dst.len(), a.len());
    debug_assert_eq!(dst.len(), b.len());
    for ((d, &av), &bv) in dst.iter_mut().zip(a.iter()).zip(b.iter()) {
        *d += av * bv;
    }
}

/// Elementwise multiply-accumulate `dst[i] += a[i] * b[i]`.
#[inline]
pub fn fma_slice_f32(dst: &mut [f32], a: &[f32], b: &[f32]) {
    debug_assert_eq!(dst.len(), a.len());
    debug_assert_eq!(dst.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check confirmed AVX2 and FMA support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::fma_slice_f32_avx2_fma(dst, a, b);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::fma_slice_f32_sse41(dst, a, b);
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
                simd_aarch64::fma_slice_f32_neon(dst, a, b);
            }
            return;
        }
    }
    fma_slice_f32_scalar(dst, a, b);
}

/// Scalar reference dot product of two equal-length float slices.
#[inline]
#[must_use]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

/// Dot product of two equal-length float slices.
#[inline]
#[must_use]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check confirmed AVX2 and FMA support.
            #[allow(unsafe_code)]
            return unsafe { simd_x86::dot_f32_avx2_fma(a, b) };
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            return unsafe { simd_x86::dot_f32_sse41(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Runtime check confirmed NEON support.
            #[allow(unsafe_code)]
            return unsafe { simd_aarch64::dot_f32_neon(a, b) };
        }
    }
    dot_f32_scalar(a, b)
}

/// Computed per-layer mHC routing coefficients for a single token/frame.
#[derive(Debug, Clone, Copy, Default)]
pub struct MhcStep {
    pub h_pre: [f32; 4],
    pub h_post: [f32; 4],
    pub h_res: [[f32; 4]; 4],
}

/// 20-round log-domain Sinkhorn-Knopp projection onto doubly-stochastic 4x4 matrices.
///
/// Used as an automatic fallback when `max(K) - min(K) > 60.0` (or non-finite) to avoid
/// `f32` underflow in the multiplicative path.
fn sinkhorn_4x4_log_domain(mut k: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    for _ in 0..20 {
        // Row logsumexp
        for row in &mut k {
            let m = row[0].max(row[1]).max(row[2]).max(row[3]);
            let lse = m
                + ((row[0] - m).exp()
                    + (row[1] - m).exp()
                    + (row[2] - m).exp()
                    + (row[3] - m).exp())
                .ln();
            for v in row.iter_mut() {
                *v -= lse;
            }
        }
        // Column logsumexp
        for j in 0..4 {
            let m = k[0][j].max(k[1][j]).max(k[2][j]).max(k[3][j]);
            let lse = m
                + ((k[0][j] - m).exp()
                    + (k[1][j] - m).exp()
                    + (k[2][j] - m).exp()
                    + (k[3][j] - m).exp())
                .ln();
            for row in &mut k {
                row[j] -= lse;
            }
        }
    }
    let mut h_res = [[0.0f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            h_res[i][j] = k[i][j].exp();
        }
    }
    h_res
}

/// 20-round Sinkhorn-Knopp projection onto doubly-stochastic 4x4 matrices.
///
/// Computes `P = exp(K - max(K))` followed by 20 multiplicative row/column normalizations
/// (16 `expf` instead of 336 `expf` + 160 `lnf`). Automatically falls back to log-domain
/// Sinkhorn whenever `max(K) - min(K) > 60.0` (or non-finite) to prevent `f32` underflow.
fn sinkhorn_4x4(k: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut mx = f32::NEG_INFINITY;
    let mut mn = f32::INFINITY;
    for row in &k {
        for &v in row {
            if v > mx {
                mx = v;
            }
            if v < mn {
                mn = v;
            }
        }
    }
    let span = mx - mn;
    if !span.is_finite() || span > 60.0 {
        return sinkhorn_4x4_log_domain(k);
    }

    let mut flat = [0.0f32; 16];
    for (i, row) in k.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            flat[i * 4 + j] = v - mx;
        }
    }
    exp_slice_inplace(&mut flat);

    let mut p = [
        [flat[0], flat[1], flat[2], flat[3]],
        [flat[4], flat[5], flat[6], flat[7]],
        [flat[8], flat[9], flat[10], flat[11]],
        [flat[12], flat[13], flat[14], flat[15]],
    ];

    for _ in 0..20 {
        for row in &mut p {
            let inv = 1.0 / (row[0] + row[1] + row[2] + row[3]);
            row[0] *= inv;
            row[1] *= inv;
            row[2] *= inv;
            row[3] *= inv;
        }
        for j in 0..4 {
            let inv = 1.0 / (p[0][j] + p[1][j] + p[2][j] + p[3][j]);
            p[0][j] *= inv;
            p[1][j] *= inv;
            p[2][j] *= inv;
            p[3][j] *= inv;
        }
    }

    p
}

/// Computes `mhc.begin(layer, lane_idx, stream)` and writes the mixed block input into `u_out` (`[d_model]`).
///
/// `layer` indexes the weight rows in `mhc` (`a_pre[layer]`, `b_pre[layer * 4..]`, `phi_pre[layer * 4..]`),
/// while `lane_idx` selects the residual lane bias (`lane_idx % 4`): pass `layer` at full depth, or the
/// active ordinal position `sub_pos` when running a ladder-sliced subnetwork.
/// Computes an [`MhcStep`] and writes `u_out` from pre-projected
/// `[pre(4) | post(4) | res(16)]` values produced by a fused per-layer `mHC` projection.
#[inline]
pub fn mhc_step_from_raw(
    mhc: &MhcWeights,
    layer: usize,
    lane_idx: usize,
    raw: &[f32; 24],
    stream: &[f32],
    d_model: usize,
    u_out: &mut [f32],
) -> MhcStep {
    const LANES: usize = 4;
    debug_assert_eq!(stream.len(), LANES * d_model);
    debug_assert_eq!(u_out.len(), d_model);

    let pre = &raw[0..LANES];
    let post = &raw[LANES..2 * LANES];
    let res = &raw[2 * LANES..2 * LANES + LANES * LANES];

    let lane = lane_idx % LANES;
    let a_pre = mhc.a_pre[layer];
    let a_post = mhc.a_post[layer];
    let a_res = mhc.a_res[layer];

    let mut h_pre = [0.0f32; LANES];
    let mut h_post = [0.0f32; LANES];
    for i in 0..LANES {
        let pre_bias = if i == lane { 4.0 } else { -4.0 };
        let post_bias = if i == lane { 0.0 } else { -4.0 };
        h_pre[i] = sigmoid(a_pre * pre[i] + mhc.b_pre[layer * LANES + i] + pre_bias);
        h_post[i] = 2.0 * sigmoid(a_post * post[i] + mhc.b_post[layer * LANES + i] + post_bias);
    }

    u_out.fill(0.0);
    for (i, &w) in h_pre.iter().enumerate() {
        let lane_slice = &stream[i * d_model..(i + 1) * d_model];
        axpy_f32(u_out, lane_slice, w);
    }

    // 20 rounds of Sinkhorn-Knopp for doubly-stochastic H_res.
    let mut k = [[0.0f32; LANES]; LANES];
    let b_res_base = layer * LANES * LANES;
    for (i, row) in k.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            let idx = i * LANES + j;
            *cell = a_res * res[idx] + mhc.b_res[b_res_base + idx];
        }
    }
    let h_res = sinkhorn_4x4(k);

    MhcStep {
        h_pre,
        h_post,
        h_res,
    }
}

/// Fused single-vector `mhc.begin`: computes `[pre(4) | post(4) | res(16)]` in one `qmat_vec`
/// call against a pre-concatenated per-layer `[24, 4 * d_model]` `QMat`.
#[allow(clippy::too_many_arguments)]
pub fn mhc_begin_fused(
    mmap: &[u8],
    mhc: &MhcWeights,
    fused_phi: &QMat,
    layer: usize,
    lane_idx: usize,
    stream: &[f32],
    d_model: usize,
    nx_scratch: &mut [f32],
    quant: &mut QuantizedActivation,
    u_out: &mut [f32],
) -> MhcStep {
    const LANES: usize = 4;
    debug_assert_eq!(stream.len(), LANES * d_model);
    debug_assert_eq!(nx_scratch.len(), LANES * d_model);
    debug_assert_eq!(u_out.len(), d_model);
    debug_assert_eq!(fused_phi.rows, 24);

    rms_norm_unscaled(stream, nx_scratch);
    quant.set(nx_scratch, fused_phi.group_size);

    let mut raw = [0.0f32; 24];
    qmat_vec(mmap, fused_phi, quant, &mut raw);
    mhc_step_from_raw(mhc, layer, lane_idx, &raw, stream, d_model, u_out)
}

#[allow(clippy::too_many_arguments)]
pub fn mhc_begin(
    mmap: &[u8],
    mhc: &MhcWeights,
    layer: usize,
    lane_idx: usize,
    stream: &[f32],
    d_model: usize,
    nx_scratch: &mut [f32],
    quant: &mut QuantizedActivation,
    u_out: &mut [f32],
) -> MhcStep {
    const LANES: usize = 4;
    debug_assert_eq!(stream.len(), LANES * d_model);
    debug_assert_eq!(nx_scratch.len(), LANES * d_model);
    debug_assert_eq!(u_out.len(), d_model);

    rms_norm_unscaled(stream, nx_scratch);
    quant.set(nx_scratch, mhc.phi_pre.group_size);

    let mut raw = [0.0f32; 24];
    qmat_vec_slice(
        mmap,
        &mhc.phi_pre,
        layer * LANES,
        LANES,
        quant,
        &mut raw[0..LANES],
    );
    qmat_vec_slice(
        mmap,
        &mhc.phi_post,
        layer * LANES,
        LANES,
        quant,
        &mut raw[LANES..2 * LANES],
    );
    qmat_vec_slice(
        mmap,
        &mhc.phi_res,
        layer * LANES * LANES,
        LANES * LANES,
        quant,
        &mut raw[2 * LANES..2 * LANES + LANES * LANES],
    );

    mhc_step_from_raw(mhc, layer, lane_idx, &raw, stream, d_model, u_out)
}

/// Scalar reference `mhc.finish(stream, x, u)` updating the 4-lane residual `stream` in-place.
#[inline]
fn mhc_finish_scalar(stream: &mut [f32], x: &[f32], u: &[f32], step: &MhcStep, d_model: usize) {
    const LANES: usize = 4;
    debug_assert_eq!(stream.len(), LANES * d_model);
    debug_assert_eq!(x.len(), d_model);
    debug_assert_eq!(u.len(), d_model);

    for c in 0..d_model {
        let y = x[c] - u[c];
        let s0 = stream[c];
        let s1 = stream[d_model + c];
        let s2 = stream[2 * d_model + c];
        let s3 = stream[3 * d_model + c];
        for i in 0..LANES {
            let r = &step.h_res[i];
            stream[i * d_model + c] =
                step.h_post[i] * y + r[0] * s0 + r[1] * s1 + r[2] * s2 + r[3] * s3;
        }
    }
}

/// Applies `mhc.finish(stream, x, u)` updating the 4-lane residual `stream` in-place.
#[inline]
pub fn mhc_finish(stream: &mut [f32], x: &[f32], u: &[f32], step: &MhcStep, d_model: usize) {
    const LANES: usize = 4;
    debug_assert_eq!(stream.len(), LANES * d_model);
    debug_assert_eq!(x.len(), d_model);
    debug_assert_eq!(u.len(), d_model);

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::mhc_finish_avx2(stream, x, u, step, d_model);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::mhc_finish_sse41(stream, x, u, step, d_model);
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
                simd_aarch64::mhc_finish_neon(stream, x, u, step, d_model);
            }
            return;
        }
    }
    mhc_finish_scalar(stream, x, u, step, d_model);
}

/// Reusable scratch buffers for `hada_mlp`.
#[derive(Debug, Clone)]
pub struct HadaMlpScratch {
    pub z: [f32; 512],
    pub y: [f32; 512],
    pub tmp: [f32; 512],
}

impl Default for HadaMlpScratch {
    fn default() -> Self {
        Self {
            z: [0.0; 512],
            y: [0.0; 512],
            tmp: [0.0; 512],
        }
    }
}

/// Scalar reference factored Kronecker product:
/// `out[k, l] = sum_{i,j} z[i, j] * A[i, k] * B[j, l]`
/// for `z: [16, 32]`, `A: [16, 16]`, `B: [32, 32]`.
#[inline]
fn kron_16x32_scalar(
    z: &[f32; 512],
    a: &[f32],
    b: &[f32],
    tmp: &mut [f32; 512],
    out: &mut [f32; 512],
) {
    // Step 1: tmp[i, l] = sum_{j=0..32} z[i, j] * B[j, l]
    for i in 0..16 {
        let z_row = &z[i * 32..(i + 1) * 32];
        let t_row = &mut tmp[i * 32..(i + 1) * 32];
        t_row.fill(0.0);
        for (j, &zv) in z_row.iter().enumerate() {
            let b_row = &b[j * 32..(j + 1) * 32];
            for (dst, &bv) in t_row.iter_mut().zip(b_row.iter()) {
                *dst += zv * bv;
            }
        }
    }

    // Step 2: out[k, l] = sum_{i=0..16} A[i, k] * tmp[i, l]
    out.fill(0.0);
    for i in 0..16 {
        let a_row = &a[i * 16..(i + 1) * 16];
        let t_row = &tmp[i * 32..(i + 1) * 32];
        for (k, &av) in a_row.iter().enumerate() {
            let o_row = &mut out[k * 32..(k + 1) * 32];
            for (dst, &tv) in o_row.iter_mut().zip(t_row.iter()) {
                *dst += av * tv;
            }
        }
    }
}

/// Factored Kronecker product: `out[k, l] = sum_{i,j} z[i, j] * A[i, k] * B[j, l]`
/// for `z: [16, 32]`, `A: [16, 16]`, `B: [32, 32]`.
#[inline]
fn kron_16x32(z: &[f32; 512], a: &[f32], b: &[f32], tmp: &mut [f32; 512], out: &mut [f32; 512]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check confirmed AVX2 and FMA support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::kron_16x32_avx2_fma(z, a, b, tmp, out);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::kron_16x32_sse41(z, a, b, tmp, out);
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
                simd_aarch64::kron_16x32_neon(z, a, b, tmp, out);
            }
            return;
        }
    }
    kron_16x32_scalar(z, a, b, tmp, out);
}

/// Scalar reference `hada_mlp` conditioning projection `sm[r] = sum_i x[i] * cond_v[i, r]`.
#[inline]
fn hada_cond_v_scalar(x: &[f32], cond_v: &[f32]) -> [f32; 8] {
    let mut sm = [0.0f32; 8];
    for (i, &xv) in x.iter().enumerate() {
        let row = &cond_v[i * 8..(i + 1) * 8];
        for (s, &cv) in sm.iter_mut().zip(row.iter()) {
            *s += xv * cv;
        }
    }
    sm
}

/// Dispatched `hada_mlp` conditioning projection `sm[r] = sum_i x[i] * cond_v[i, r]`.
#[inline]
fn hada_cond_v(x: &[f32], cond_v: &[f32]) -> [f32; 8] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check confirmed AVX2 and FMA support.
            #[allow(unsafe_code)]
            return unsafe { simd_x86::hada_cond_v_avx2_fma(x, cond_v) };
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            return unsafe { simd_x86::hada_cond_v_sse41(x, cond_v) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Runtime check confirmed NEON support.
            #[allow(unsafe_code)]
            return unsafe { simd_aarch64::hada_cond_v_neon(x, cond_v) };
        }
    }
    hada_cond_v_scalar(x, cond_v)
}

/// Scalar reference `hada_mlp` conditioning scale `c[i] = 1.0 + sum_r sm[r] * cond_u[r, i]`.
#[inline]
fn hada_cond_u_scalar(sm: &[f32; 8], cond_u: &[f32], out: &mut [f32; 512]) {
    out.fill(1.0);
    for (r, &sr) in sm.iter().enumerate() {
        let row = &cond_u[r * 512..(r + 1) * 512];
        for (dst, &uv) in out.iter_mut().zip(row.iter()) {
            *dst += sr * uv;
        }
    }
}

/// Dispatched `hada_mlp` conditioning scale `c[i] = 1.0 + sum_r sm[r] * cond_u[r, i]`.
#[inline]
fn hada_cond_u(sm: &[f32; 8], cond_u: &[f32], out: &mut [f32; 512]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check confirmed AVX2 and FMA support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::hada_cond_u_avx2_fma(sm, cond_u, out);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: Runtime check confirmed SSE4.1 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::hada_cond_u_sse41(sm, cond_u, out);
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
                simd_aarch64::hada_cond_u_neon(sm, cond_u, out);
            }
            return;
        }
    }
    hada_cond_u_scalar(sm, cond_u, out);
}

/// Monarch Hadamard MLP forward pass.
///
/// Dispatches to `N = 512` (`16 x 32`, rank `8`) for Whistle (`d_model == 512 && hada_n == 512`)
/// or `N = 1024` (`32 x 32`, rank `8` with zero-pad/slice) for Needle (`d_model == 768 && hada_n == 1024`).
pub fn hada_mlp(
    x: &[f32],
    w: &HadaMlpWeights,
    p1: &[usize],
    p2: &[usize],
    scratch: &mut HadaMlpScratch,
    out: &mut [f32],
) {
    if x.len() == crate::hada_1024::HADA_1024_D_MODEL && w.d1.len() == crate::hada_1024::HADA_1024_N
    {
        crate::hada_1024::hada_mlp_768_1024_stack(x, w, p1, p2, out);
        return;
    }
    debug_assert_eq!(x.len(), 512);
    debug_assert_eq!(out.len(), 512);

    // 1. Conditioning gate: sm[r] = sum_i x[i] * cond_v[i, r], softmax(sm)
    let mut sm = hada_cond_v(x, &w.cond_v);
    softmax_inplace(&mut sm);

    // 2. y = kron(d1 * x, w1a, w1b)
    for i in 0..512 {
        scratch.z[i] = w.d1[i] * x[i];
    }
    kron_16x32(&scratch.z, &w.w1a, &w.w1b, &mut scratch.tmp, &mut scratch.y);

    // 3. c[i] = 1.0 + sum_r sm[r] * cond_u[r, i]
    //    z[i] = silu(d2[i] * c[i] * y[p1[i]] + b2[i])
    hada_cond_u(&sm, &w.cond_u, &mut scratch.tmp);
    for i in 0..512 {
        scratch.z[i] = w.d2[i] * scratch.tmp[i] * scratch.y[p1[i]] + w.b2[i];
    }
    silu_slice(&mut scratch.z);

    // 4. y = kron(z, w2a, w2b)
    kron_16x32(&scratch.z, &w.w2a, &w.w2b, &mut scratch.tmp, &mut scratch.y);

    // 5. z[i] = d3[i] * y[p2[i]]
    for i in 0..512 {
        scratch.z[i] = w.d3[i] * scratch.y[p2[i]];
    }

    // 6. y = kron(z, w3a, w3b)
    kron_16x32(&scratch.z, &w.w3a, &w.w3b, &mut scratch.tmp, &mut scratch.y);

    // 7. out[i] = d4[i] * y[i]
    for i in 0..512 {
        out[i] = w.d4[i] * scratch.y[i];
    }
}

/// Computes the FNV-style n-gram hash slot for Whistle's decoder engram table lookup.
///
/// Returns `None` if `pos + 1 < order`.
#[inline]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn engram_hash_row(
    tokens: &[u32],
    pos: usize,
    table_idx: usize,
    order_idx: usize,
    head_idx: usize,
    order: usize,
    stride: usize,
    slots: usize,
) -> Option<usize> {
    if pos + 1 < order {
        return None;
    }
    let mut acc = 0x9E37_79B9u32.wrapping_mul((order_idx * stride + head_idx + 1) as u32);
    for j in 0..order {
        acc = (acc ^ tokens[pos - j]).wrapping_mul(16_777_619);
    }
    acc ^= acc >> 15;
    Some(table_idx * slots + (acc as usize % slots))
}

/// Applies a causal 1D convolution with `n_taps` and `dilation` at step `pos`.
///
/// `history` stores `[step * dim + c]` for `step = 0..=pos`, and `taps` stores `[tap * dim + c]`.
pub fn conv1d_causal_taps(
    history: &[f32],
    taps: &[f32],
    pos: usize,
    n_taps: usize,
    dilation: usize,
    dim: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(out.len(), dim);
    out.fill(0.0);
    for p in 0..n_taps {
        let lag = p * dilation;
        if pos < lag {
            break;
        }
        let src_step = pos - lag;
        let src = &history[src_step * dim..(src_step + 1) * dim];
        let tap = &taps[p * dim..(p + 1) * dim];
        for ((dst, &sv), &tv) in out.iter_mut().zip(src.iter()).zip(tap.iter()) {
            *dst += sv * tv;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code, clippy::cast_ptr_alignment)]
pub(crate) mod simd_x86 {
    use std::arch::x86_64::{
        __m128, __m128d, __m128i, __m256, __m256i, _CMP_LT_OQ, _MM_FROUND_NO_EXC,
        _MM_FROUND_TO_NEAREST_INT, _mm_abs_epi8, _mm_add_epi32, _mm_add_pd, _mm_add_ps, _mm_add_sd,
        _mm_add_ss, _mm_and_ps, _mm_and_si128, _mm_castsi128_ps, _mm_cmplt_ps, _mm_cvtepi8_epi16,
        _mm_cvtepi8_epi32, _mm_cvtepi32_pd, _mm_cvtepi32_ps, _mm_cvtps_epi32, _mm_cvtps_pd,
        _mm_cvtsd_f64, _mm_cvtsi128_si32, _mm_cvtss_f32, _mm_cvttps_epi32, _mm_div_ps,
        _mm_floor_ps, _mm_loadu_ps, _mm_loadu_si128, _mm_madd_epi16, _mm_maddubs_epi16, _mm_max_ps,
        _mm_min_ps, _mm_movehdup_ps, _mm_movehl_ps, _mm_moveldup_ps, _mm_movelh_ps, _mm_mul_pd,
        _mm_mul_ps, _mm_or_ps, _mm_packs_epi16, _mm_packs_epi32, _mm_round_ps, _mm_set1_epi8,
        _mm_set1_epi16, _mm_set1_epi32, _mm_set1_pd, _mm_set1_ps, _mm_setr_epi8, _mm_setr_pd,
        _mm_setr_ps, _mm_setzero_pd, _mm_setzero_ps, _mm_setzero_si128, _mm_shuffle_epi8,
        _mm_shuffle_ps, _mm_sign_epi8, _mm_slli_epi32, _mm_srli_epi16, _mm_srli_si128,
        _mm_storeu_pd, _mm_storeu_ps, _mm_storeu_si128, _mm_sub_ps, _mm_unpackhi_epi8,
        _mm_unpackhi_epi16, _mm_unpackhi_epi32, _mm_unpackhi_epi64, _mm_unpackhi_pd,
        _mm_unpacklo_epi8, _mm_unpacklo_epi16, _mm_unpacklo_epi32, _mm_unpacklo_epi64, _mm_xor_ps,
        _mm256_abs_epi8, _mm256_add_epi32, _mm256_add_pd, _mm256_add_ps, _mm256_and_ps,
        _mm256_and_si256, _mm256_broadcastsi128_si256, _mm256_castpd256_pd128,
        _mm256_castps128_ps256, _mm256_castps256_ps128, _mm256_castsi128_si256,
        _mm256_castsi256_ps, _mm256_castsi256_si128, _mm256_cmp_ps, _mm256_cvtepi8_epi16,
        _mm256_cvtepi8_epi32, _mm256_cvtepi32_pd, _mm256_cvtepi32_ps, _mm256_cvtps_epi32,
        _mm256_cvtps_pd, _mm256_cvttps_epi32, _mm256_div_ps, _mm256_extractf128_pd,
        _mm256_extractf128_ps, _mm256_extracti128_si256, _mm256_floor_ps, _mm256_fmadd_pd,
        _mm256_fmadd_ps, _mm256_insertf128_ps, _mm256_inserti128_si256, _mm256_loadu_ps,
        _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_max_ps, _mm256_min_ps,
        _mm256_movehdup_ps, _mm256_moveldup_ps, _mm256_mul_pd, _mm256_mul_ps, _mm256_or_ps,
        _mm256_packs_epi16, _mm256_packs_epi32, _mm256_permute_ps, _mm256_permute4x64_epi64,
        _mm256_permutevar8x32_epi32, _mm256_round_ps, _mm256_set1_epi8, _mm256_set1_epi16,
        _mm256_set1_epi32, _mm256_set1_pd, _mm256_set1_ps, _mm256_setr_epi8, _mm256_setr_epi32,
        _mm256_setr_pd, _mm256_setr_ps, _mm256_setzero_pd, _mm256_setzero_ps, _mm256_setzero_si256,
        _mm256_shuffle_epi8, _mm256_sign_epi8, _mm256_slli_epi32, _mm256_srli_epi16,
        _mm256_storeu_pd, _mm256_storeu_ps, _mm256_storeu_si256, _mm256_sub_ps,
        _mm256_unpackhi_epi8, _mm256_unpackhi_epi16, _mm256_unpackhi_epi32, _mm256_unpackhi_epi64,
        _mm256_unpacklo_epi8, _mm256_unpacklo_epi16, _mm256_unpacklo_epi32, _mm256_unpacklo_epi64,
        _mm256_xor_ps,
    };

    use super::{
        EXP_C2, EXP_C3, EXP_C4, EXP_C5, EXP_C6, EXP_C7, EXP_HI, EXP_LN2_HI, EXP_LN2_LO, EXP_LO,
        EXP_LOG2E, MhcStep, QuantizedActivation, dot_cq2_group_scalar, dot_cq4_group_scalar,
        fwht_scalar, round_away_from_zero, sigmoid, silu, unpack_cq2_scaled_scalar,
        unpack_cq4_scaled_scalar,
    };
    use crate::cact::QMat;

    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn hsum_epi32_sse(v: __m128i) -> i32 {
        let hi64 = _mm_unpackhi_epi64(v, v);
        let sum64 = _mm_add_epi32(v, hi64);
        let hi32 = _mm_srli_si128::<4>(sum64);
        _mm_cvtsi128_si32(_mm_add_epi32(sum64, hi32))
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn hsum_ps_sse(v: __m128) -> f32 {
        let shuf = _mm_shuffle_ps::<0x4E>(v, v);
        let sum2 = _mm_add_ps(v, shuf);
        let shuf2 = _mm_shuffle_ps::<0xB1>(sum2, sum2);
        _mm_cvtss_f32(_mm_add_ss(sum2, shuf2))
    }

    /// Exact 16-element signed `i8 * i8 -> 4 x i32` dot product using SSE4.1 `pmovsxbw` + `pmaddwd`.
    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn dot_i8x16_sse41(w: __m128i, q: __m128i) -> __m128i {
        let w_lo = _mm_cvtepi8_epi16(w);
        let q_lo = _mm_cvtepi8_epi16(q);
        let p_lo = _mm_madd_epi16(w_lo, q_lo);

        let w_hi = _mm_cvtepi8_epi16(_mm_srli_si128::<8>(w));
        let q_hi = _mm_cvtepi8_epi16(_mm_srli_si128::<8>(q));
        let p_hi = _mm_madd_epi16(w_hi, q_hi);

        _mm_add_epi32(p_lo, p_hi)
    }

    /// Exact 16-element signed `i8 * i8 -> 8 x i32` dot product using AVX2 `vpmovsxbw` + `vpmaddwd`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn dot_i8x16_avx2(w128: __m128i, q_ptr: *const i8) -> __m256i {
        // SAFETY: Caller guarantees AVX2 support and `q_ptr` readable for 16 bytes.
        unsafe {
            let w16 = _mm256_cvtepi8_epi16(w128);
            let q16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(q_ptr.cast::<__m128i>()));
            _mm256_madd_epi16(w16, q16)
        }
    }

    #[target_feature(enable = "ssse3,sse4.1")]
    pub unsafe fn dot_cq4_group_sse41(packed: &[u8], table: &[i8; 16], q: &[i8]) -> i32 {
        let n_bytes = packed.len();
        assert!(q.len() >= n_bytes * 2);

        let p_ptr = packed.as_ptr();
        let q_ptr = q.as_ptr();

        // SAFETY: SSSE3+SSE4.1 enabled; bounds verified above; unaligned loads used throughout.
        unsafe {
            let lut = _mm_loadu_si128(table.as_ptr().cast::<__m128i>());
            let mask_0f = _mm_set1_epi8(0x0F);
            let mut acc = _mm_setzero_si128();
            let mut byte_idx = 0usize;

            while byte_idx + 16 <= n_bytes {
                let p = _mm_loadu_si128(p_ptr.add(byte_idx).cast::<__m128i>());
                let lo_idx = _mm_and_si128(p, mask_0f);
                let hi_idx = _mm_and_si128(_mm_srli_epi16::<4>(p), mask_0f);

                let w_even = _mm_shuffle_epi8(lut, lo_idx);
                let w_odd = _mm_shuffle_epi8(lut, hi_idx);

                let w0 = _mm_unpacklo_epi8(w_even, w_odd);
                let w1 = _mm_unpackhi_epi8(w_even, w_odd);

                let q_base = byte_idx * 2;
                let q0 = _mm_loadu_si128(q_ptr.add(q_base).cast::<__m128i>());
                let q1 = _mm_loadu_si128(q_ptr.add(q_base + 16).cast::<__m128i>());

                acc = _mm_add_epi32(acc, dot_i8x16_sse41(w0, q0));
                acc = _mm_add_epi32(acc, dot_i8x16_sse41(w1, q1));
                byte_idx += 16;
            }

            let mut sum = hsum_epi32_sse(acc);
            if byte_idx < n_bytes {
                sum += dot_cq4_group_scalar(&packed[byte_idx..], table, &q[byte_idx * 2..]);
            }
            sum
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_cq4_group_avx2(packed: &[u8], table: &[i8; 16], q: &[i8]) -> i32 {
        let n_bytes = packed.len();
        assert!(q.len() >= n_bytes * 2);

        let p_ptr = packed.as_ptr();
        let q_ptr = q.as_ptr();

        // SAFETY: AVX2 enabled; bounds verified above; unaligned loads used throughout.
        unsafe {
            let lut128 = _mm_loadu_si128(table.as_ptr().cast::<__m128i>());
            let lut256 = _mm256_broadcastsi128_si256(lut128);
            let mask_0f_256 = _mm256_set1_epi8(0x0F);
            let mut acc = _mm256_setzero_si256();
            let mut byte_idx = 0usize;

            while byte_idx + 32 <= n_bytes {
                let p = _mm256_loadu_si256(p_ptr.add(byte_idx).cast::<__m256i>());
                let lo_idx = _mm256_and_si256(p, mask_0f_256);
                let hi_idx = _mm256_and_si256(_mm256_srli_epi16::<4>(p), mask_0f_256);

                let w_even = _mm256_shuffle_epi8(lut256, lo_idx);
                let w_odd = _mm256_shuffle_epi8(lut256, hi_idx);

                // In-lane unpacks: u_lo has [0..16 | 32..48], u_hi has [16..32 | 48..64].
                let u_lo = _mm256_unpacklo_epi8(w_even, w_odd);
                let u_hi = _mm256_unpackhi_epi8(w_even, w_odd);

                let q_base = byte_idx * 2;
                let p0 = dot_i8x16_avx2(_mm256_castsi256_si128(u_lo), q_ptr.add(q_base));
                let p1 = dot_i8x16_avx2(_mm256_castsi256_si128(u_hi), q_ptr.add(q_base + 16));
                let p2 =
                    dot_i8x16_avx2(_mm256_extracti128_si256::<1>(u_lo), q_ptr.add(q_base + 32));
                let p3 =
                    dot_i8x16_avx2(_mm256_extracti128_si256::<1>(u_hi), q_ptr.add(q_base + 48));

                acc = _mm256_add_epi32(
                    acc,
                    _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3)),
                );
                byte_idx += 32;
            }

            if byte_idx + 16 <= n_bytes {
                let mask_0f_128 = _mm_set1_epi8(0x0F);
                let p = _mm_loadu_si128(p_ptr.add(byte_idx).cast::<__m128i>());
                let lo_idx = _mm_and_si128(p, mask_0f_128);
                let hi_idx = _mm_and_si128(_mm_srli_epi16::<4>(p), mask_0f_128);

                let w_even = _mm_shuffle_epi8(lut128, lo_idx);
                let w_odd = _mm_shuffle_epi8(lut128, hi_idx);

                let w0 = _mm_unpacklo_epi8(w_even, w_odd);
                let w1 = _mm_unpackhi_epi8(w_even, w_odd);

                let q_base = byte_idx * 2;
                let p0 = dot_i8x16_avx2(w0, q_ptr.add(q_base));
                let p1 = dot_i8x16_avx2(w1, q_ptr.add(q_base + 16));
                acc = _mm256_add_epi32(acc, _mm256_add_epi32(p0, p1));
                byte_idx += 16;
            }

            let sum128 = _mm_add_epi32(
                _mm256_castsi256_si128(acc),
                _mm256_extracti128_si256::<1>(acc),
            );
            let mut sum = hsum_epi32_sse(sum128);
            if byte_idx < n_bytes {
                sum += dot_cq4_group_scalar(&packed[byte_idx..], table, &q[byte_idx * 2..]);
            }
            sum
        }
    }

    #[target_feature(enable = "ssse3,sse4.1")]
    pub unsafe fn dot_cq2_group_sse41(packed: &[u8], table: &[i8; 16], q: &[i8]) -> i32 {
        let n_bytes = packed.len();
        assert!(q.len() >= n_bytes * 4);

        let p_ptr = packed.as_ptr();
        let q_ptr = q.as_ptr();

        // SAFETY: SSSE3+SSE4.1 enabled; bounds verified above; unaligned loads used throughout.
        unsafe {
            let lut = _mm_loadu_si128(table.as_ptr().cast::<__m128i>());
            let mask_03 = _mm_set1_epi8(0x03);
            let mut acc = _mm_setzero_si128();
            let mut byte_idx = 0usize;

            while byte_idx + 16 <= n_bytes {
                let p = _mm_loadu_si128(p_ptr.add(byte_idx).cast::<__m128i>());
                let w0 = _mm_shuffle_epi8(lut, _mm_and_si128(p, mask_03));
                let w1 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<2>(p), mask_03));
                let w2 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<4>(p), mask_03));
                let w3 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<6>(p), mask_03));

                let w01_lo = _mm_unpacklo_epi8(w0, w1);
                let w23_lo = _mm_unpacklo_epi8(w2, w3);
                let w01_hi = _mm_unpackhi_epi8(w0, w1);
                let w23_hi = _mm_unpackhi_epi8(w2, w3);

                let v0 = _mm_unpacklo_epi16(w01_lo, w23_lo);
                let v1 = _mm_unpackhi_epi16(w01_lo, w23_lo);
                let v2 = _mm_unpacklo_epi16(w01_hi, w23_hi);
                let v3 = _mm_unpackhi_epi16(w01_hi, w23_hi);

                let q_base = byte_idx * 4;
                let q0 = _mm_loadu_si128(q_ptr.add(q_base).cast::<__m128i>());
                let q1 = _mm_loadu_si128(q_ptr.add(q_base + 16).cast::<__m128i>());
                let q2 = _mm_loadu_si128(q_ptr.add(q_base + 32).cast::<__m128i>());
                let q3 = _mm_loadu_si128(q_ptr.add(q_base + 48).cast::<__m128i>());

                let s01 = _mm_add_epi32(dot_i8x16_sse41(v0, q0), dot_i8x16_sse41(v1, q1));
                let s23 = _mm_add_epi32(dot_i8x16_sse41(v2, q2), dot_i8x16_sse41(v3, q3));
                acc = _mm_add_epi32(acc, _mm_add_epi32(s01, s23));
                byte_idx += 16;
            }

            let mut sum = hsum_epi32_sse(acc);
            if byte_idx < n_bytes {
                sum += dot_cq2_group_scalar(&packed[byte_idx..], table, &q[byte_idx * 4..]);
            }
            sum
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_cq2_group_avx2(packed: &[u8], table: &[i8; 16], q: &[i8]) -> i32 {
        let n_bytes = packed.len();
        assert!(q.len() >= n_bytes * 4);

        let p_ptr = packed.as_ptr();
        let q_ptr = q.as_ptr();

        // SAFETY: AVX2 enabled; bounds verified above; unaligned loads used throughout.
        unsafe {
            let lut128 = _mm_loadu_si128(table.as_ptr().cast::<__m128i>());
            let lut256 = _mm256_broadcastsi128_si256(lut128);
            let mask_03_256 = _mm256_set1_epi8(0x03);
            let mut acc = _mm256_setzero_si256();
            let mut byte_idx = 0usize;

            while byte_idx + 32 <= n_bytes {
                let p = _mm256_loadu_si256(p_ptr.add(byte_idx).cast::<__m256i>());
                let w0 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(p, mask_03_256));
                let w1 = _mm256_shuffle_epi8(
                    lut256,
                    _mm256_and_si256(_mm256_srli_epi16::<2>(p), mask_03_256),
                );
                let w2 = _mm256_shuffle_epi8(
                    lut256,
                    _mm256_and_si256(_mm256_srli_epi16::<4>(p), mask_03_256),
                );
                let w3 = _mm256_shuffle_epi8(
                    lut256,
                    _mm256_and_si256(_mm256_srli_epi16::<6>(p), mask_03_256),
                );

                let w01_lo = _mm256_unpacklo_epi8(w0, w1);
                let w23_lo = _mm256_unpacklo_epi8(w2, w3);
                let w01_hi = _mm256_unpackhi_epi8(w0, w1);
                let w23_hi = _mm256_unpackhi_epi8(w2, w3);

                // In-lane unpacks:
                // v0 = [0..16 | 64..80], v1 = [16..32 | 80..96],
                // v2 = [32..48 | 96..112], v3 = [48..64 | 112..128]
                let v0 = _mm256_unpacklo_epi16(w01_lo, w23_lo);
                let v1 = _mm256_unpackhi_epi16(w01_lo, w23_lo);
                let v2 = _mm256_unpacklo_epi16(w01_hi, w23_hi);
                let v3 = _mm256_unpackhi_epi16(w01_hi, w23_hi);

                let q_base = byte_idx * 4;
                let s0 = _mm256_add_epi32(
                    dot_i8x16_avx2(_mm256_castsi256_si128(v0), q_ptr.add(q_base)),
                    dot_i8x16_avx2(_mm256_castsi256_si128(v1), q_ptr.add(q_base + 16)),
                );
                let s1 = _mm256_add_epi32(
                    dot_i8x16_avx2(_mm256_castsi256_si128(v2), q_ptr.add(q_base + 32)),
                    dot_i8x16_avx2(_mm256_castsi256_si128(v3), q_ptr.add(q_base + 48)),
                );
                let s2 = _mm256_add_epi32(
                    dot_i8x16_avx2(_mm256_extracti128_si256::<1>(v0), q_ptr.add(q_base + 64)),
                    dot_i8x16_avx2(_mm256_extracti128_si256::<1>(v1), q_ptr.add(q_base + 80)),
                );
                let s3 = _mm256_add_epi32(
                    dot_i8x16_avx2(_mm256_extracti128_si256::<1>(v2), q_ptr.add(q_base + 96)),
                    dot_i8x16_avx2(_mm256_extracti128_si256::<1>(v3), q_ptr.add(q_base + 112)),
                );

                acc = _mm256_add_epi32(
                    acc,
                    _mm256_add_epi32(_mm256_add_epi32(s0, s1), _mm256_add_epi32(s2, s3)),
                );
                byte_idx += 32;
            }

            if byte_idx + 16 <= n_bytes {
                let mask_03_128 = _mm_set1_epi8(0x03);
                let p = _mm_loadu_si128(p_ptr.add(byte_idx).cast::<__m128i>());
                let w0 = _mm_shuffle_epi8(lut128, _mm_and_si128(p, mask_03_128));
                let w1 =
                    _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16::<2>(p), mask_03_128));
                let w2 =
                    _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16::<4>(p), mask_03_128));
                let w3 =
                    _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16::<6>(p), mask_03_128));

                let w01_lo = _mm_unpacklo_epi8(w0, w1);
                let w23_lo = _mm_unpacklo_epi8(w2, w3);
                let w01_hi = _mm_unpackhi_epi8(w0, w1);
                let w23_hi = _mm_unpackhi_epi8(w2, w3);

                let v0 = _mm_unpacklo_epi16(w01_lo, w23_lo);
                let v1 = _mm_unpackhi_epi16(w01_lo, w23_lo);
                let v2 = _mm_unpacklo_epi16(w01_hi, w23_hi);
                let v3 = _mm_unpackhi_epi16(w01_hi, w23_hi);

                let q_base = byte_idx * 4;
                let s0 = _mm256_add_epi32(
                    dot_i8x16_avx2(v0, q_ptr.add(q_base)),
                    dot_i8x16_avx2(v1, q_ptr.add(q_base + 16)),
                );
                let s1 = _mm256_add_epi32(
                    dot_i8x16_avx2(v2, q_ptr.add(q_base + 32)),
                    dot_i8x16_avx2(v3, q_ptr.add(q_base + 48)),
                );
                acc = _mm256_add_epi32(acc, _mm256_add_epi32(s0, s1));
                byte_idx += 16;
            }

            let sum128 = _mm_add_epi32(
                _mm256_castsi256_si128(acc),
                _mm256_extracti128_si256::<1>(acc),
            );
            let mut sum = hsum_epi32_sse(sum128);
            if byte_idx < n_bytes {
                sum += dot_cq2_group_scalar(&packed[byte_idx..], table, &q[byte_idx * 4..]);
            }
            sum
        }
    }

    /// Horizontally reduces 4 `__m128i` vectors of 4 × `i32` into one `__m128i` `[sum(v0), sum(v1), sum(v2), sum(v3)]`.
    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn hsum4_epi32_sse(v0: __m128i, v1: __m128i, v2: __m128i, v3: __m128i) -> __m128i {
        let t0 = _mm_unpacklo_epi32(v0, v1);
        let t1 = _mm_unpackhi_epi32(v0, v1);
        let t2 = _mm_unpacklo_epi32(v2, v3);
        let t3 = _mm_unpackhi_epi32(v2, v3);

        let c0 = _mm_unpacklo_epi64(t0, t2);
        let c1 = _mm_unpackhi_epi64(t0, t2);
        let c2 = _mm_unpacklo_epi64(t1, t3);
        let c3 = _mm_unpackhi_epi64(t1, t3);

        _mm_add_epi32(_mm_add_epi32(c0, c1), _mm_add_epi32(c2, c3))
    }

    /// Pre-deinterleaves `q` (and computes `|q|` as `u8` in `0..=128`) for `group_size == 128` via AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn deinterleave_g128_avx2(
        q: &[i8],
        q_cq2: &mut [i8],
        abs_q_cq2: &mut [u8],
        q_cq4: &mut [i8],
        abs_q_cq4: &mut [u8],
    ) {
        let len = q.len();
        assert_eq!(len % 128, 0);
        assert!(q_cq2.len() >= len && abs_q_cq2.len() >= len);
        assert!(q_cq4.len() >= len && abs_q_cq4.len() >= len);

        let src_ptr = q.as_ptr();
        let cq2_ptr = q_cq2.as_mut_ptr();
        let abs2_ptr = abs_q_cq2.as_mut_ptr();
        let cq4_ptr = q_cq4.as_mut_ptr();
        let abs4_ptr = abs_q_cq4.as_mut_ptr();

        // SAFETY: AVX2 enabled; bounds verified above for every 128-byte group.
        unsafe {
            let m_cq2 = _mm256_setr_epi8(
                0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2,
                6, 10, 14, 3, 7, 11, 15,
            );
            let m_cq4 = _mm256_setr_epi8(
                0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4, 6, 8, 10, 12, 14, 1,
                3, 5, 7, 9, 11, 13, 15,
            );

            let mut base = 0usize;
            while base < len {
                let sp = src_ptr.add(base);

                // CQ2: 4x4 in-lane i32 transpose with lo128 = [0..64], hi128 = [64..128].
                let a0 = _mm256_inserti128_si256::<1>(
                    _mm256_castsi128_si256(_mm_loadu_si128(sp.cast::<__m128i>())),
                    _mm_loadu_si128(sp.add(64).cast::<__m128i>()),
                );
                let a1 = _mm256_inserti128_si256::<1>(
                    _mm256_castsi128_si256(_mm_loadu_si128(sp.add(16).cast::<__m128i>())),
                    _mm_loadu_si128(sp.add(80).cast::<__m128i>()),
                );
                let a2 = _mm256_inserti128_si256::<1>(
                    _mm256_castsi128_si256(_mm_loadu_si128(sp.add(32).cast::<__m128i>())),
                    _mm_loadu_si128(sp.add(96).cast::<__m128i>()),
                );
                let a3 = _mm256_inserti128_si256::<1>(
                    _mm256_castsi128_si256(_mm_loadu_si128(sp.add(48).cast::<__m128i>())),
                    _mm_loadu_si128(sp.add(112).cast::<__m128i>()),
                );

                let s0 = _mm256_shuffle_epi8(a0, m_cq2);
                let s1 = _mm256_shuffle_epi8(a1, m_cq2);
                let s2 = _mm256_shuffle_epi8(a2, m_cq2);
                let s3 = _mm256_shuffle_epi8(a3, m_cq2);

                let t0 = _mm256_unpacklo_epi32(s0, s1);
                let t1 = _mm256_unpackhi_epi32(s0, s1);
                let t2 = _mm256_unpacklo_epi32(s2, s3);
                let t3 = _mm256_unpackhi_epi32(s2, s3);

                let l0 = _mm256_unpacklo_epi64(t0, t2);
                let l1 = _mm256_unpackhi_epi64(t0, t2);
                let l2 = _mm256_unpacklo_epi64(t1, t3);
                let l3 = _mm256_unpackhi_epi64(t1, t3);

                let d2 = cq2_ptr.add(base);
                let ad2 = abs2_ptr.add(base);
                _mm256_storeu_si256(d2.cast::<__m256i>(), l0);
                _mm256_storeu_si256(d2.add(32).cast::<__m256i>(), l1);
                _mm256_storeu_si256(d2.add(64).cast::<__m256i>(), l2);
                _mm256_storeu_si256(d2.add(96).cast::<__m256i>(), l3);
                _mm256_storeu_si256(ad2.cast::<__m256i>(), _mm256_abs_epi8(l0));
                _mm256_storeu_si256(ad2.add(32).cast::<__m256i>(), _mm256_abs_epi8(l1));
                _mm256_storeu_si256(ad2.add(64).cast::<__m256i>(), _mm256_abs_epi8(l2));
                _mm256_storeu_si256(ad2.add(96).cast::<__m256i>(), _mm256_abs_epi8(l3));

                // CQ4: [evens(64), odds(64)].
                let v0 = _mm256_loadu_si256(sp.cast::<__m256i>());
                let v1 = _mm256_loadu_si256(sp.add(32).cast::<__m256i>());
                let v2 = _mm256_loadu_si256(sp.add(64).cast::<__m256i>());
                let v3 = _mm256_loadu_si256(sp.add(96).cast::<__m256i>());

                let c0 = _mm256_shuffle_epi8(v0, m_cq4);
                let c1 = _mm256_shuffle_epi8(v1, m_cq4);
                let c2 = _mm256_shuffle_epi8(v2, m_cq4);
                let c3 = _mm256_shuffle_epi8(v3, m_cq4);

                let ev0 = _mm256_permute4x64_epi64::<0xD8>(_mm256_unpacklo_epi64(c0, c1));
                let od0 = _mm256_permute4x64_epi64::<0xD8>(_mm256_unpackhi_epi64(c0, c1));
                let ev1 = _mm256_permute4x64_epi64::<0xD8>(_mm256_unpacklo_epi64(c2, c3));
                let od1 = _mm256_permute4x64_epi64::<0xD8>(_mm256_unpackhi_epi64(c2, c3));

                let d4 = cq4_ptr.add(base);
                let ad4 = abs4_ptr.add(base);
                _mm256_storeu_si256(d4.cast::<__m256i>(), ev0);
                _mm256_storeu_si256(d4.add(32).cast::<__m256i>(), ev1);
                _mm256_storeu_si256(d4.add(64).cast::<__m256i>(), od0);
                _mm256_storeu_si256(d4.add(96).cast::<__m256i>(), od1);
                _mm256_storeu_si256(ad4.cast::<__m256i>(), _mm256_abs_epi8(ev0));
                _mm256_storeu_si256(ad4.add(32).cast::<__m256i>(), _mm256_abs_epi8(ev1));
                _mm256_storeu_si256(ad4.add(64).cast::<__m256i>(), _mm256_abs_epi8(od0));
                _mm256_storeu_si256(ad4.add(96).cast::<__m256i>(), _mm256_abs_epi8(od1));

                base += 128;
            }
        }
    }

    /// Pre-deinterleaves `q` (and computes `|q|` as `u8` in `0..=128`) for `group_size == 128` via SSSE3+SSE4.1.
    #[target_feature(enable = "ssse3,sse4.1")]
    pub unsafe fn deinterleave_g128_sse41(
        q: &[i8],
        q_cq2: &mut [i8],
        abs_q_cq2: &mut [u8],
        q_cq4: &mut [i8],
        abs_q_cq4: &mut [u8],
    ) {
        let len = q.len();
        assert_eq!(len % 128, 0);
        assert!(q_cq2.len() >= len && abs_q_cq2.len() >= len);
        assert!(q_cq4.len() >= len && abs_q_cq4.len() >= len);

        let src_ptr = q.as_ptr();
        let cq2_ptr = q_cq2.as_mut_ptr();
        let abs2_ptr = abs_q_cq2.as_mut_ptr();
        let cq4_ptr = q_cq4.as_mut_ptr();
        let abs4_ptr = abs_q_cq4.as_mut_ptr();

        // SAFETY: SSSE3+SSE4.1 enabled; bounds verified above for every 128-byte group.
        unsafe {
            let m_cq2 = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
            let m_cq4 = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);

            let mut base = 0usize;
            while base < len {
                let sp = src_ptr.add(base);
                let d2 = cq2_ptr.add(base);
                let ad2 = abs2_ptr.add(base);

                // CQ2: two 64-byte halves, each 4x4 i32 transpose.
                for half in 0..2usize {
                    let hsp = sp.add(half * 64);
                    let dst_off = half * 16;
                    let s0 = _mm_shuffle_epi8(_mm_loadu_si128(hsp.cast::<__m128i>()), m_cq2);
                    let s1 =
                        _mm_shuffle_epi8(_mm_loadu_si128(hsp.add(16).cast::<__m128i>()), m_cq2);
                    let s2 =
                        _mm_shuffle_epi8(_mm_loadu_si128(hsp.add(32).cast::<__m128i>()), m_cq2);
                    let s3 =
                        _mm_shuffle_epi8(_mm_loadu_si128(hsp.add(48).cast::<__m128i>()), m_cq2);

                    let t0 = _mm_unpacklo_epi32(s0, s1);
                    let t1 = _mm_unpackhi_epi32(s0, s1);
                    let t2 = _mm_unpacklo_epi32(s2, s3);
                    let t3 = _mm_unpackhi_epi32(s2, s3);

                    let l0 = _mm_unpacklo_epi64(t0, t2);
                    let l1 = _mm_unpackhi_epi64(t0, t2);
                    let l2 = _mm_unpacklo_epi64(t1, t3);
                    let l3 = _mm_unpackhi_epi64(t1, t3);

                    _mm_storeu_si128(d2.add(dst_off).cast::<__m128i>(), l0);
                    _mm_storeu_si128(d2.add(32 + dst_off).cast::<__m128i>(), l1);
                    _mm_storeu_si128(d2.add(64 + dst_off).cast::<__m128i>(), l2);
                    _mm_storeu_si128(d2.add(96 + dst_off).cast::<__m128i>(), l3);
                    _mm_storeu_si128(ad2.add(dst_off).cast::<__m128i>(), _mm_abs_epi8(l0));
                    _mm_storeu_si128(ad2.add(32 + dst_off).cast::<__m128i>(), _mm_abs_epi8(l1));
                    _mm_storeu_si128(ad2.add(64 + dst_off).cast::<__m128i>(), _mm_abs_epi8(l2));
                    _mm_storeu_si128(ad2.add(96 + dst_off).cast::<__m128i>(), _mm_abs_epi8(l3));
                }

                // CQ4: four 32-byte chunks -> [evens(64), odds(64)].
                let d4 = cq4_ptr.add(base);
                let ad4 = abs4_ptr.add(base);
                for chunk in 0..4usize {
                    let csp = sp.add(chunk * 32);
                    let dst_off = chunk * 16;
                    let s0 = _mm_shuffle_epi8(_mm_loadu_si128(csp.cast::<__m128i>()), m_cq4);
                    let s1 =
                        _mm_shuffle_epi8(_mm_loadu_si128(csp.add(16).cast::<__m128i>()), m_cq4);
                    let ev = _mm_unpacklo_epi64(s0, s1);
                    let od = _mm_unpackhi_epi64(s0, s1);
                    _mm_storeu_si128(d4.add(dst_off).cast::<__m128i>(), ev);
                    _mm_storeu_si128(d4.add(64 + dst_off).cast::<__m128i>(), od);
                    _mm_storeu_si128(ad4.add(dst_off).cast::<__m128i>(), _mm_abs_epi8(ev));
                    _mm_storeu_si128(ad4.add(64 + dst_off).cast::<__m128i>(), _mm_abs_epi8(od));
                }

                base += 128;
            }
        }
    }

    /// Computes one CQ2 128-element group dot product (as 8 × `i32` lanes) using single-`pshufb` `abs_q` flip.
    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn cq2_group128_vec_avx2(
        p_ptr: *const u8,
        q0: __m256i,
        q1: __m256i,
        q2: __m256i,
        q3: __m256i,
        a0: __m256i,
        a1: __m256i,
        a2: __m256i,
        a3: __m256i,
        lut256: __m256i,
        mask_03: __m256i,
        ones_16: __m256i,
    ) -> __m256i {
        // SAFETY: AVX2 enabled; caller guarantees `p_ptr` readable for 32 bytes.
        unsafe {
            let p = _mm256_loadu_si256(p_ptr.cast::<__m256i>());
            let idx0 = _mm256_and_si256(p, mask_03);
            let idx1 = _mm256_and_si256(_mm256_srli_epi16::<2>(p), mask_03);
            let idx2 = _mm256_and_si256(_mm256_srli_epi16::<4>(p), mask_03);
            let idx3 = _mm256_and_si256(_mm256_srli_epi16::<6>(p), mask_03);

            let w0 = _mm256_shuffle_epi8(lut256, idx0);
            let d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(a0, _mm256_sign_epi8(w0, q0)), ones_16);

            let w1 = _mm256_shuffle_epi8(lut256, idx1);
            let d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(a1, _mm256_sign_epi8(w1, q1)), ones_16);

            let w2 = _mm256_shuffle_epi8(lut256, idx2);
            let d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(a2, _mm256_sign_epi8(w2, q2)), ones_16);

            let w3 = _mm256_shuffle_epi8(lut256, idx3);
            let d3 = _mm256_madd_epi16(_mm256_maddubs_epi16(a3, _mm256_sign_epi8(w3, q3)), ones_16);

            _mm256_add_epi32(_mm256_add_epi32(d0, d1), _mm256_add_epi32(d2, d3))
        }
    }

    /// Computes one CQ4 128-element group dot product (as 8 × `i32` lanes) using single-`pshufb` `abs_q` flip.
    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn cq4_group128_vec_avx2(
        p_ptr: *const u8,
        q_ev_lo: __m256i,
        q_ev_hi: __m256i,
        q_od_lo: __m256i,
        q_od_hi: __m256i,
        a_ev_lo: __m256i,
        a_ev_hi: __m256i,
        a_od_lo: __m256i,
        a_od_hi: __m256i,
        lut256: __m256i,
        mask_0f: __m256i,
        ones_16: __m256i,
    ) -> __m256i {
        // SAFETY: AVX2 enabled; caller guarantees `p_ptr` readable for 64 bytes.
        unsafe {
            let p_lo = _mm256_loadu_si256(p_ptr.cast::<__m256i>());
            let p_hi = _mm256_loadu_si256(p_ptr.add(32).cast::<__m256i>());

            let lo0 = _mm256_and_si256(p_lo, mask_0f);
            let hi0 = _mm256_and_si256(_mm256_srli_epi16::<4>(p_lo), mask_0f);
            let lo1 = _mm256_and_si256(p_hi, mask_0f);
            let hi1 = _mm256_and_si256(_mm256_srli_epi16::<4>(p_hi), mask_0f);

            let w0 = _mm256_shuffle_epi8(lut256, lo0);
            let d0 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(a_ev_lo, _mm256_sign_epi8(w0, q_ev_lo)),
                ones_16,
            );

            let w1 = _mm256_shuffle_epi8(lut256, hi0);
            let d1 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(a_od_lo, _mm256_sign_epi8(w1, q_od_lo)),
                ones_16,
            );

            let w2 = _mm256_shuffle_epi8(lut256, lo1);
            let d2 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(a_ev_hi, _mm256_sign_epi8(w2, q_ev_hi)),
                ones_16,
            );

            let w3 = _mm256_shuffle_epi8(lut256, hi1);
            let d3 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(a_od_hi, _mm256_sign_epi8(w3, q_od_hi)),
                ones_16,
            );

            _mm256_add_epi32(_mm256_add_epi32(d0, d1), _mm256_add_epi32(d2, d3))
        }
    }

    /// Horizontally reduces 4 `__m256i` vectors of 8 × `i32` into one `__m128i` `[sum(v0), sum(v1), sum(v2), sum(v3)]`
    /// using unpack+add (avoids microcoded `vphaddd`).
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum4_epi32_avx2(v0: __m256i, v1: __m256i, v2: __m256i, v3: __m256i) -> __m128i {
        let t0 = _mm256_unpacklo_epi32(v0, v1);
        let t1 = _mm256_unpackhi_epi32(v0, v1);
        let t2 = _mm256_unpacklo_epi32(v2, v3);
        let t3 = _mm256_unpackhi_epi32(v2, v3);

        let c0 = _mm256_unpacklo_epi64(t0, t2);
        let c1 = _mm256_unpackhi_epi64(t0, t2);
        let c2 = _mm256_unpacklo_epi64(t1, t3);
        let c3 = _mm256_unpackhi_epi64(t1, t3);

        let sum256 = _mm256_add_epi32(_mm256_add_epi32(c0, c1), _mm256_add_epi32(c2, c3));
        _mm_add_epi32(
            _mm256_castsi256_si128(sum256),
            _mm256_extracti128_si256::<1>(sum256),
        )
    }

    /// Fast AVX2+FMA path for `group_size == 128` when `table` does not contain `i8::MIN`.
    ///
    /// Uses pre-deinterleaved `act.q_cq2`/`act.abs_q_cq2` (or `cq4`), single-`vpshufb` weight
    /// lookups with `vpsignb(w, q)` + `vpmaddubsw(|q|, sw)` + `vpmaddwd` (zero saturation even
    /// when `q == i8::MIN` since `2 * 128 * 127 = 32,512 <= 32,767`), tiled 4-row norm loads,
    /// and `vfmadd231pd` accumulation.
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_lines)]
    unsafe fn qmat_vec_slice_avx2_fma_g128_fast(
        indices: &[u8],
        mat: &QMat,
        row_start: usize,
        row_count: usize,
        act: &QuantizedActivation,
        out: &mut [f32],
    ) {
        let n_g = mat.n_groups;
        let in_pad = n_g * 128;
        let row_bytes = mat.row_bytes;
        let row_end = row_start
            .checked_add(row_count)
            .expect("qmat_vec_slice row range overflow");
        assert!(row_end <= mat.rows);
        assert!(row_bytes >= n_g * ((128 * usize::from(mat.bits)) / 8));
        assert!(indices.len() >= row_end * row_bytes);
        assert!(mat.nf.len() >= row_end * n_g);
        assert!(act.has_deinterleaved_g128(in_pad));
        assert!(act.scales.len() >= n_g);
        assert!(out.len() >= row_count);

        let use_tiled = mat.nf_tiled4.len() >= (row_end / 4) * n_g * 4;

        // SAFETY: AVX2+FMA enabled; bounds verified against `mat.rows`, `n_g`, `row_bytes`, and `in_pad`.
        unsafe {
            let lut128 = _mm_loadu_si128(mat.table.as_ptr().cast::<__m128i>());
            let lut256 = _mm256_broadcastsi128_si256(lut128);
            let ones_16 = _mm256_set1_epi16(1);

            let idx_base = indices.as_ptr();
            let nf_base = mat.nf.as_ptr();
            let nf_tiled_base = mat.nf_tiled4.as_ptr();
            let scales_ptr = act.scales.as_ptr();

            match mat.bits {
                2 => {
                    let q_ptr = act.q_cq2.as_ptr();
                    let a_ptr = act.abs_q_cq2.as_ptr();
                    let mask_03 = _mm256_set1_epi8(0x03);
                    let mut local_r = 0usize;

                    // Peel leading rows until `row_start + local_r` is 4-row aligned for tiled loads.
                    let lead = if use_tiled {
                        ((4 - (row_start % 4)) % 4).min(row_count)
                    } else {
                        0
                    };
                    while local_r < lead {
                        let r = row_start + local_r;
                        let p = idx_base.add(r * row_bytes);
                        let nf_row = nf_base.add(r * n_g);
                        let mut acc = 0.0f64;
                        for gi in 0..n_g {
                            let qg = q_ptr.add(gi * 128);
                            let ag = a_ptr.add(gi * 128);
                            let v = cq2_group128_vec_avx2(
                                p.add(gi * 32),
                                _mm256_loadu_si256(qg.cast::<__m256i>()),
                                _mm256_loadu_si256(qg.add(32).cast::<__m256i>()),
                                _mm256_loadu_si256(qg.add(64).cast::<__m256i>()),
                                _mm256_loadu_si256(qg.add(96).cast::<__m256i>()),
                                _mm256_loadu_si256(ag.cast::<__m256i>()),
                                _mm256_loadu_si256(ag.add(32).cast::<__m256i>()),
                                _mm256_loadu_si256(ag.add(64).cast::<__m256i>()),
                                _mm256_loadu_si256(ag.add(96).cast::<__m256i>()),
                                lut256,
                                mask_03,
                                ones_16,
                            );
                            let sum128 = _mm_add_epi32(
                                _mm256_castsi256_si128(v),
                                _mm256_extracti128_si256::<1>(v),
                            );
                            let dot = hsum_epi32_sse(sum128);
                            acc += f64::from(dot)
                                * f64::from(*nf_row.add(gi))
                                * f64::from(*scales_ptr.add(gi));
                        }
                        out[local_r] = acc as f32;
                        local_r += 1;
                    }

                    while local_r + 4 <= row_count {
                        let r0 = row_start + local_r;
                        let p0 = idx_base.add(r0 * row_bytes);
                        let p1 = p0.add(row_bytes);
                        let p2 = p1.add(row_bytes);
                        let p3 = p2.add(row_bytes);

                        let nf_quad = if use_tiled {
                            nf_tiled_base.add((r0 / 4) * n_g * 4)
                        } else {
                            nf_base.add(r0 * n_g)
                        };

                        let mut acc_pd = _mm256_setzero_pd();
                        for gi in 0..n_g {
                            let qg = q_ptr.add(gi * 128);
                            let ag = a_ptr.add(gi * 128);
                            let q0 = _mm256_loadu_si256(qg.cast::<__m256i>());
                            let q1 = _mm256_loadu_si256(qg.add(32).cast::<__m256i>());
                            let q2 = _mm256_loadu_si256(qg.add(64).cast::<__m256i>());
                            let q3 = _mm256_loadu_si256(qg.add(96).cast::<__m256i>());
                            let a0 = _mm256_loadu_si256(ag.cast::<__m256i>());
                            let a1 = _mm256_loadu_si256(ag.add(32).cast::<__m256i>());
                            let a2 = _mm256_loadu_si256(ag.add(64).cast::<__m256i>());
                            let a3 = _mm256_loadu_si256(ag.add(96).cast::<__m256i>());

                            let off = gi * 32;
                            let v0 = cq2_group128_vec_avx2(
                                p0.add(off),
                                q0,
                                q1,
                                q2,
                                q3,
                                a0,
                                a1,
                                a2,
                                a3,
                                lut256,
                                mask_03,
                                ones_16,
                            );
                            let v1 = cq2_group128_vec_avx2(
                                p1.add(off),
                                q0,
                                q1,
                                q2,
                                q3,
                                a0,
                                a1,
                                a2,
                                a3,
                                lut256,
                                mask_03,
                                ones_16,
                            );
                            let v2 = cq2_group128_vec_avx2(
                                p2.add(off),
                                q0,
                                q1,
                                q2,
                                q3,
                                a0,
                                a1,
                                a2,
                                a3,
                                lut256,
                                mask_03,
                                ones_16,
                            );
                            let v3 = cq2_group128_vec_avx2(
                                p3.add(off),
                                q0,
                                q1,
                                q2,
                                q3,
                                a0,
                                a1,
                                a2,
                                a3,
                                lut256,
                                mask_03,
                                ones_16,
                            );

                            let dots = hsum4_epi32_avx2(v0, v1, v2, v3);
                            let dots_pd = _mm256_cvtepi32_pd(dots);
                            let nf_pd = if use_tiled {
                                _mm256_cvtps_pd(_mm_loadu_ps(nf_quad.add(gi * 4)))
                            } else {
                                _mm256_setr_pd(
                                    f64::from(*nf_quad.add(gi)),
                                    f64::from(*nf_quad.add(n_g + gi)),
                                    f64::from(*nf_quad.add(2 * n_g + gi)),
                                    f64::from(*nf_quad.add(3 * n_g + gi)),
                                )
                            };
                            let scale_pd = _mm256_set1_pd(f64::from(*scales_ptr.add(gi)));
                            acc_pd =
                                _mm256_fmadd_pd(_mm256_mul_pd(dots_pd, nf_pd), scale_pd, acc_pd);
                        }

                        let mut sums = [0.0f64; 4];
                        _mm256_storeu_pd(sums.as_mut_ptr(), acc_pd);
                        out[local_r] = sums[0] as f32;
                        out[local_r + 1] = sums[1] as f32;
                        out[local_r + 2] = sums[2] as f32;
                        out[local_r + 3] = sums[3] as f32;
                        local_r += 4;
                    }

                    while local_r < row_count {
                        let r = row_start + local_r;
                        let p = idx_base.add(r * row_bytes);
                        let nf_row = nf_base.add(r * n_g);
                        let mut acc = 0.0f64;
                        for gi in 0..n_g {
                            let qg = q_ptr.add(gi * 128);
                            let ag = a_ptr.add(gi * 128);
                            let v = cq2_group128_vec_avx2(
                                p.add(gi * 32),
                                _mm256_loadu_si256(qg.cast::<__m256i>()),
                                _mm256_loadu_si256(qg.add(32).cast::<__m256i>()),
                                _mm256_loadu_si256(qg.add(64).cast::<__m256i>()),
                                _mm256_loadu_si256(qg.add(96).cast::<__m256i>()),
                                _mm256_loadu_si256(ag.cast::<__m256i>()),
                                _mm256_loadu_si256(ag.add(32).cast::<__m256i>()),
                                _mm256_loadu_si256(ag.add(64).cast::<__m256i>()),
                                _mm256_loadu_si256(ag.add(96).cast::<__m256i>()),
                                lut256,
                                mask_03,
                                ones_16,
                            );
                            let sum128 = _mm_add_epi32(
                                _mm256_castsi256_si128(v),
                                _mm256_extracti128_si256::<1>(v),
                            );
                            let dot = hsum_epi32_sse(sum128);
                            acc += f64::from(dot)
                                * f64::from(*nf_row.add(gi))
                                * f64::from(*scales_ptr.add(gi));
                        }
                        out[local_r] = acc as f32;
                        local_r += 1;
                    }
                }
                4 => {
                    let q_ptr = act.q_cq4.as_ptr();
                    let a_ptr = act.abs_q_cq4.as_ptr();
                    let mask_0f = _mm256_set1_epi8(0x0F);
                    let mut local_r = 0usize;

                    let lead = if use_tiled {
                        ((4 - (row_start % 4)) % 4).min(row_count)
                    } else {
                        0
                    };
                    while local_r < lead {
                        let r = row_start + local_r;
                        let p = idx_base.add(r * row_bytes);
                        let nf_row = nf_base.add(r * n_g);
                        let mut acc = 0.0f64;
                        for gi in 0..n_g {
                            let qg = q_ptr.add(gi * 128);
                            let ag = a_ptr.add(gi * 128);
                            let v = cq4_group128_vec_avx2(
                                p.add(gi * 64),
                                _mm256_loadu_si256(qg.cast::<__m256i>()),
                                _mm256_loadu_si256(qg.add(32).cast::<__m256i>()),
                                _mm256_loadu_si256(qg.add(64).cast::<__m256i>()),
                                _mm256_loadu_si256(qg.add(96).cast::<__m256i>()),
                                _mm256_loadu_si256(ag.cast::<__m256i>()),
                                _mm256_loadu_si256(ag.add(32).cast::<__m256i>()),
                                _mm256_loadu_si256(ag.add(64).cast::<__m256i>()),
                                _mm256_loadu_si256(ag.add(96).cast::<__m256i>()),
                                lut256,
                                mask_0f,
                                ones_16,
                            );
                            let sum128 = _mm_add_epi32(
                                _mm256_castsi256_si128(v),
                                _mm256_extracti128_si256::<1>(v),
                            );
                            let dot = hsum_epi32_sse(sum128);
                            acc += f64::from(dot)
                                * f64::from(*nf_row.add(gi))
                                * f64::from(*scales_ptr.add(gi));
                        }
                        out[local_r] = acc as f32;
                        local_r += 1;
                    }

                    while local_r + 4 <= row_count {
                        let r0 = row_start + local_r;
                        let p0 = idx_base.add(r0 * row_bytes);
                        let p1 = p0.add(row_bytes);
                        let p2 = p1.add(row_bytes);
                        let p3 = p2.add(row_bytes);

                        let nf_quad = if use_tiled {
                            nf_tiled_base.add((r0 / 4) * n_g * 4)
                        } else {
                            nf_base.add(r0 * n_g)
                        };

                        let mut acc_pd = _mm256_setzero_pd();
                        for gi in 0..n_g {
                            let qg = q_ptr.add(gi * 128);
                            let ag = a_ptr.add(gi * 128);
                            let q_ev_lo = _mm256_loadu_si256(qg.cast::<__m256i>());
                            let q_ev_hi = _mm256_loadu_si256(qg.add(32).cast::<__m256i>());
                            let q_od_lo = _mm256_loadu_si256(qg.add(64).cast::<__m256i>());
                            let q_od_hi = _mm256_loadu_si256(qg.add(96).cast::<__m256i>());
                            let a_ev_lo = _mm256_loadu_si256(ag.cast::<__m256i>());
                            let a_ev_hi = _mm256_loadu_si256(ag.add(32).cast::<__m256i>());
                            let a_od_lo = _mm256_loadu_si256(ag.add(64).cast::<__m256i>());
                            let a_od_hi = _mm256_loadu_si256(ag.add(96).cast::<__m256i>());

                            let off = gi * 64;
                            let v0 = cq4_group128_vec_avx2(
                                p0.add(off),
                                q_ev_lo,
                                q_ev_hi,
                                q_od_lo,
                                q_od_hi,
                                a_ev_lo,
                                a_ev_hi,
                                a_od_lo,
                                a_od_hi,
                                lut256,
                                mask_0f,
                                ones_16,
                            );
                            let v1 = cq4_group128_vec_avx2(
                                p1.add(off),
                                q_ev_lo,
                                q_ev_hi,
                                q_od_lo,
                                q_od_hi,
                                a_ev_lo,
                                a_ev_hi,
                                a_od_lo,
                                a_od_hi,
                                lut256,
                                mask_0f,
                                ones_16,
                            );
                            let v2 = cq4_group128_vec_avx2(
                                p2.add(off),
                                q_ev_lo,
                                q_ev_hi,
                                q_od_lo,
                                q_od_hi,
                                a_ev_lo,
                                a_ev_hi,
                                a_od_lo,
                                a_od_hi,
                                lut256,
                                mask_0f,
                                ones_16,
                            );
                            let v3 = cq4_group128_vec_avx2(
                                p3.add(off),
                                q_ev_lo,
                                q_ev_hi,
                                q_od_lo,
                                q_od_hi,
                                a_ev_lo,
                                a_ev_hi,
                                a_od_lo,
                                a_od_hi,
                                lut256,
                                mask_0f,
                                ones_16,
                            );

                            let dots = hsum4_epi32_avx2(v0, v1, v2, v3);
                            let dots_pd = _mm256_cvtepi32_pd(dots);
                            let nf_pd = if use_tiled {
                                _mm256_cvtps_pd(_mm_loadu_ps(nf_quad.add(gi * 4)))
                            } else {
                                _mm256_setr_pd(
                                    f64::from(*nf_quad.add(gi)),
                                    f64::from(*nf_quad.add(n_g + gi)),
                                    f64::from(*nf_quad.add(2 * n_g + gi)),
                                    f64::from(*nf_quad.add(3 * n_g + gi)),
                                )
                            };
                            let scale_pd = _mm256_set1_pd(f64::from(*scales_ptr.add(gi)));
                            acc_pd =
                                _mm256_fmadd_pd(_mm256_mul_pd(dots_pd, nf_pd), scale_pd, acc_pd);
                        }

                        let mut sums = [0.0f64; 4];
                        _mm256_storeu_pd(sums.as_mut_ptr(), acc_pd);
                        out[local_r] = sums[0] as f32;
                        out[local_r + 1] = sums[1] as f32;
                        out[local_r + 2] = sums[2] as f32;
                        out[local_r + 3] = sums[3] as f32;
                        local_r += 4;
                    }

                    while local_r < row_count {
                        let r = row_start + local_r;
                        let p = idx_base.add(r * row_bytes);
                        let nf_row = nf_base.add(r * n_g);
                        let mut acc = 0.0f64;
                        for gi in 0..n_g {
                            let qg = q_ptr.add(gi * 128);
                            let ag = a_ptr.add(gi * 128);
                            let v = cq4_group128_vec_avx2(
                                p.add(gi * 64),
                                _mm256_loadu_si256(qg.cast::<__m256i>()),
                                _mm256_loadu_si256(qg.add(32).cast::<__m256i>()),
                                _mm256_loadu_si256(qg.add(64).cast::<__m256i>()),
                                _mm256_loadu_si256(qg.add(96).cast::<__m256i>()),
                                _mm256_loadu_si256(ag.cast::<__m256i>()),
                                _mm256_loadu_si256(ag.add(32).cast::<__m256i>()),
                                _mm256_loadu_si256(ag.add(64).cast::<__m256i>()),
                                _mm256_loadu_si256(ag.add(96).cast::<__m256i>()),
                                lut256,
                                mask_0f,
                                ones_16,
                            );
                            let sum128 = _mm_add_epi32(
                                _mm256_castsi256_si128(v),
                                _mm256_extracti128_si256::<1>(v),
                            );
                            let dot = hsum_epi32_sse(sum128);
                            acc += f64::from(dot)
                                * f64::from(*nf_row.add(gi))
                                * f64::from(*scales_ptr.add(gi));
                        }
                        out[local_r] = acc as f32;
                        local_r += 1;
                    }
                }
                other => unreachable!("unsupported CQ bit width {other}"),
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn qmat_vec_slice_avx2_fma(
        mmap: &[u8],
        mat: &QMat,
        row_start: usize,
        row_count: usize,
        act: &QuantizedActivation,
        out: &mut [f32],
    ) {
        let g = mat.group_size;
        let n_g = mat.n_groups;
        let group_bytes = (g * usize::from(mat.bits)) / 8;
        let indices = mat.indices(mmap);
        let table = &mat.table;

        // SAFETY: AVX2+FMA are enabled by this function's `#[target_feature]`.
        unsafe {
            if g == 128 && !table.contains(&i8::MIN) && act.has_deinterleaved_g128(n_g * 128) {
                qmat_vec_slice_avx2_fma_g128_fast(indices, mat, row_start, row_count, act, out);
                return;
            }

            match mat.bits {
                2 => {
                    for (local_r, dst) in out[..row_count].iter_mut().enumerate() {
                        let r = row_start + local_r;
                        let row_idx = &indices[r * mat.row_bytes..(r + 1) * mat.row_bytes];
                        let row_nf = &mat.nf[r * n_g..(r + 1) * n_g];
                        let mut acc = 0.0f64;
                        for gi in 0..n_g {
                            let packed = &row_idx[gi * group_bytes..(gi + 1) * group_bytes];
                            let q_grp = &act.q[gi * g..(gi + 1) * g];
                            let dot = dot_cq2_group_avx2(packed, table, q_grp);
                            acc +=
                                f64::from(dot) * f64::from(row_nf[gi]) * f64::from(act.scales[gi]);
                        }
                        *dst = acc as f32;
                    }
                }
                4 => {
                    for (local_r, dst) in out[..row_count].iter_mut().enumerate() {
                        let r = row_start + local_r;
                        let row_idx = &indices[r * mat.row_bytes..(r + 1) * mat.row_bytes];
                        let row_nf = &mat.nf[r * n_g..(r + 1) * n_g];
                        let mut acc = 0.0f64;
                        for gi in 0..n_g {
                            let packed = &row_idx[gi * group_bytes..(gi + 1) * group_bytes];
                            let q_grp = &act.q[gi * g..(gi + 1) * g];
                            let dot = dot_cq4_group_avx2(packed, table, q_grp);
                            acc +=
                                f64::from(dot) * f64::from(row_nf[gi]) * f64::from(act.scales[gi]);
                        }
                        *dst = acc as f32;
                    }
                }
                other => unreachable!("unsupported CQ bit width {other}"),
            }
        }
    }

    /// Unpacks 4 rows of a CQ2 128-element weight group (32 packed bytes per row) into
    /// activation-ordered `[subblock 0..4][row 0..4]` `i8` vectors (`w_buf[k][r]`).
    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn unpack_cq2_group128_4rows_avx2(
        p0: *const u8,
        p1: *const u8,
        p2: *const u8,
        p3: *const u8,
        lut256: __m256i,
        mask_03: __m256i,
    ) -> [[__m256i; 4]; 4] {
        // SAFETY: AVX2 enabled; caller guarantees `p0..p3` each readable for 32 bytes.
        unsafe {
            let mut w = [[_mm256_setzero_si256(); 4]; 4];
            let ptrs = [p0, p1, p2, p3];
            for (r, &ptr) in ptrs.iter().enumerate() {
                let p = _mm256_loadu_si256(ptr.cast::<__m256i>());
                w[0][r] = _mm256_shuffle_epi8(lut256, _mm256_and_si256(p, mask_03));
                w[1][r] = _mm256_shuffle_epi8(
                    lut256,
                    _mm256_and_si256(_mm256_srli_epi16::<2>(p), mask_03),
                );
                w[2][r] = _mm256_shuffle_epi8(
                    lut256,
                    _mm256_and_si256(_mm256_srli_epi16::<4>(p), mask_03),
                );
                w[3][r] = _mm256_shuffle_epi8(
                    lut256,
                    _mm256_and_si256(_mm256_srli_epi16::<6>(p), mask_03),
                );
            }
            w
        }
    }

    /// Unpacks 4 rows of a CQ4 128-element weight group (64 packed bytes per row) into
    /// activation-ordered `[subblock 0..4][row 0..4]` `i8` vectors (`w_buf[k][r]`, matching
    /// `q_cq4` offsets `0, 32, 64, 96`).
    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn unpack_cq4_group128_4rows_avx2(
        p0: *const u8,
        p1: *const u8,
        p2: *const u8,
        p3: *const u8,
        lut256: __m256i,
        mask_0f: __m256i,
    ) -> [[__m256i; 4]; 4] {
        // SAFETY: AVX2 enabled; caller guarantees `p0..p3` each readable for 64 bytes.
        unsafe {
            let mut w = [[_mm256_setzero_si256(); 4]; 4];
            let ptrs = [p0, p1, p2, p3];
            for (r, &ptr) in ptrs.iter().enumerate() {
                let p_lo = _mm256_loadu_si256(ptr.cast::<__m256i>());
                let p_hi = _mm256_loadu_si256(ptr.add(32).cast::<__m256i>());
                w[0][r] = _mm256_shuffle_epi8(lut256, _mm256_and_si256(p_lo, mask_0f));
                w[1][r] = _mm256_shuffle_epi8(lut256, _mm256_and_si256(p_hi, mask_0f));
                w[2][r] = _mm256_shuffle_epi8(
                    lut256,
                    _mm256_and_si256(_mm256_srli_epi16::<4>(p_lo), mask_0f),
                );
                w[3][r] = _mm256_shuffle_epi8(
                    lut256,
                    _mm256_and_si256(_mm256_srli_epi16::<4>(p_hi), mask_0f),
                );
            }
            w
        }
    }

    /// Accumulates one 128-element group for 4 output rows × 2 activation columns (`m0, m1`)
    /// from pre-unpacked `w_buf[k][r]` into `acc0` and `acc1` (each 4 × `f64`).
    ///
    /// Keeps all 8 integer dot accumulators (`d[4][2]`) + `(q0, a0, q1, a1)` + `w` + `t` + `ones_16`
    /// within the 16 YMM register budget on x86-64.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
    unsafe fn accum_4x2_group128_avx2_fma(
        w_buf: &[[__m256i; 4]; 4],
        q0_ptr: *const i8,
        a0_ptr: *const u8,
        q1_ptr: *const i8,
        a1_ptr: *const u8,
        s0: f32,
        s1: f32,
        nf_pd: std::arch::x86_64::__m256d,
        ones_16: __m256i,
        acc0: &mut std::arch::x86_64::__m256d,
        acc1: &mut std::arch::x86_64::__m256d,
    ) {
        // SAFETY: AVX2+FMA enabled; caller guarantees `q*_ptr` and `a*_ptr` readable for 128 bytes.
        unsafe {
            let q0 = _mm256_loadu_si256(q0_ptr.cast::<__m256i>());
            let a0 = _mm256_loadu_si256(a0_ptr.cast::<__m256i>());
            let q1 = _mm256_loadu_si256(q1_ptr.cast::<__m256i>());
            let a1 = _mm256_loadu_si256(a1_ptr.cast::<__m256i>());

            let w0 = w_buf[0][0];
            let mut d00 =
                _mm256_madd_epi16(_mm256_maddubs_epi16(a0, _mm256_sign_epi8(w0, q0)), ones_16);
            let mut d01 =
                _mm256_madd_epi16(_mm256_maddubs_epi16(a1, _mm256_sign_epi8(w0, q1)), ones_16);
            let w1 = w_buf[0][1];
            let mut d10 =
                _mm256_madd_epi16(_mm256_maddubs_epi16(a0, _mm256_sign_epi8(w1, q0)), ones_16);
            let mut d11 =
                _mm256_madd_epi16(_mm256_maddubs_epi16(a1, _mm256_sign_epi8(w1, q1)), ones_16);
            let w2 = w_buf[0][2];
            let mut d20 =
                _mm256_madd_epi16(_mm256_maddubs_epi16(a0, _mm256_sign_epi8(w2, q0)), ones_16);
            let mut d21 =
                _mm256_madd_epi16(_mm256_maddubs_epi16(a1, _mm256_sign_epi8(w2, q1)), ones_16);
            let w3 = w_buf[0][3];
            let mut d30 =
                _mm256_madd_epi16(_mm256_maddubs_epi16(a0, _mm256_sign_epi8(w3, q0)), ones_16);
            let mut d31 =
                _mm256_madd_epi16(_mm256_maddubs_epi16(a1, _mm256_sign_epi8(w3, q1)), ones_16);

            for (k, wk) in w_buf.iter().enumerate().skip(1) {
                let off = k * 32;
                let q0 = _mm256_loadu_si256(q0_ptr.add(off).cast::<__m256i>());
                let a0 = _mm256_loadu_si256(a0_ptr.add(off).cast::<__m256i>());
                let q1 = _mm256_loadu_si256(q1_ptr.add(off).cast::<__m256i>());
                let a1 = _mm256_loadu_si256(a1_ptr.add(off).cast::<__m256i>());

                let w0 = wk[0];
                d00 = _mm256_add_epi32(
                    d00,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(a0, _mm256_sign_epi8(w0, q0)), ones_16),
                );
                d01 = _mm256_add_epi32(
                    d01,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(a1, _mm256_sign_epi8(w0, q1)), ones_16),
                );

                let w1 = wk[1];
                d10 = _mm256_add_epi32(
                    d10,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(a0, _mm256_sign_epi8(w1, q0)), ones_16),
                );
                d11 = _mm256_add_epi32(
                    d11,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(a1, _mm256_sign_epi8(w1, q1)), ones_16),
                );

                let w2 = wk[2];
                d20 = _mm256_add_epi32(
                    d20,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(a0, _mm256_sign_epi8(w2, q0)), ones_16),
                );
                d21 = _mm256_add_epi32(
                    d21,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(a1, _mm256_sign_epi8(w2, q1)), ones_16),
                );

                let w3 = wk[3];
                d30 = _mm256_add_epi32(
                    d30,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(a0, _mm256_sign_epi8(w3, q0)), ones_16),
                );
                d31 = _mm256_add_epi32(
                    d31,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(a1, _mm256_sign_epi8(w3, q1)), ones_16),
                );
            }

            let dots0 = hsum4_epi32_avx2(d00, d10, d20, d30);
            let dots1 = hsum4_epi32_avx2(d01, d11, d21, d31);
            *acc0 = _mm256_fmadd_pd(
                _mm256_mul_pd(_mm256_cvtepi32_pd(dots0), nf_pd),
                _mm256_set1_pd(f64::from(s0)),
                *acc0,
            );
            *acc1 = _mm256_fmadd_pd(
                _mm256_mul_pd(_mm256_cvtepi32_pd(dots1), nf_pd),
                _mm256_set1_pd(f64::from(s1)),
                *acc1,
            );
        }
    }

    /// Accumulates one 128-element group for 4 output rows × 1 activation column
    /// from pre-unpacked `w_buf[k][r]` into `acc` (4 × `f64`).
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn accum_4x1_group128_avx2_fma(
        w_buf: &[[__m256i; 4]; 4],
        q_ptr: *const i8,
        a_ptr: *const u8,
        s: f32,
        nf_pd: std::arch::x86_64::__m256d,
        ones_16: __m256i,
        acc: &mut std::arch::x86_64::__m256d,
    ) {
        // SAFETY: AVX2+FMA enabled; caller guarantees `q_ptr` and `a_ptr` readable for 128 bytes.
        unsafe {
            let q = _mm256_loadu_si256(q_ptr.cast::<__m256i>());
            let a = _mm256_loadu_si256(a_ptr.cast::<__m256i>());
            let mut d0 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(a, _mm256_sign_epi8(w_buf[0][0], q)),
                ones_16,
            );
            let mut d1 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(a, _mm256_sign_epi8(w_buf[0][1], q)),
                ones_16,
            );
            let mut d2 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(a, _mm256_sign_epi8(w_buf[0][2], q)),
                ones_16,
            );
            let mut d3 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(a, _mm256_sign_epi8(w_buf[0][3], q)),
                ones_16,
            );

            for (k, wk) in w_buf.iter().enumerate().skip(1) {
                let off = k * 32;
                let q = _mm256_loadu_si256(q_ptr.add(off).cast::<__m256i>());
                let a = _mm256_loadu_si256(a_ptr.add(off).cast::<__m256i>());
                d0 = _mm256_add_epi32(
                    d0,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(a, _mm256_sign_epi8(wk[0], q)), ones_16),
                );
                d1 = _mm256_add_epi32(
                    d1,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(a, _mm256_sign_epi8(wk[1], q)), ones_16),
                );
                d2 = _mm256_add_epi32(
                    d2,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(a, _mm256_sign_epi8(wk[2], q)), ones_16),
                );
                d3 = _mm256_add_epi32(
                    d3,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(a, _mm256_sign_epi8(wk[3], q)), ones_16),
                );
            }

            let dots = hsum4_epi32_avx2(d0, d1, d2, d3);
            *acc = _mm256_fmadd_pd(
                _mm256_mul_pd(_mm256_cvtepi32_pd(dots), nf_pd),
                _mm256_set1_pd(f64::from(s)),
                *acc,
            );
        }
    }

    /// Computes a single output row across `M` (`2..=8`) activation columns using SIMD `f64`
    /// horizontal reduction and FMA accumulation (no scalar stack spills per group).
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::many_single_char_names
    )]
    unsafe fn qmat_mat_1row_g128_avx2_fma<const M: usize, const BITS: u8>(
        p_row: *const u8,
        nf_row: *const f32,
        n_g: usize,
        q_ptrs: &[*const i8; M],
        a_ptrs: &[*const u8; M],
        s_ptrs: &[*const f32; M],
        out_ptrs: &[*mut f32; M],
        local_r: usize,
        lut256: __m256i,
        mask: __m256i,
        ones_16: __m256i,
    ) {
        // SAFETY: AVX2+FMA enabled; caller verified all pointer bounds.
        unsafe {
            let mut acc_lo = _mm256_setzero_pd();
            let mut acc_hi = _mm256_setzero_pd();
            let zero = _mm256_setzero_si256();

            for gi in 0..n_g {
                let q_base = gi * 128;
                let w: [__m256i; 4] = if BITS == 2 {
                    let p = _mm256_loadu_si256(p_row.add(gi * 32).cast::<__m256i>());
                    [
                        _mm256_shuffle_epi8(lut256, _mm256_and_si256(p, mask)),
                        _mm256_shuffle_epi8(
                            lut256,
                            _mm256_and_si256(_mm256_srli_epi16::<2>(p), mask),
                        ),
                        _mm256_shuffle_epi8(
                            lut256,
                            _mm256_and_si256(_mm256_srli_epi16::<4>(p), mask),
                        ),
                        _mm256_shuffle_epi8(
                            lut256,
                            _mm256_and_si256(_mm256_srli_epi16::<6>(p), mask),
                        ),
                    ]
                } else {
                    let p_lo = _mm256_loadu_si256(p_row.add(gi * 64).cast::<__m256i>());
                    let p_hi = _mm256_loadu_si256(p_row.add(gi * 64 + 32).cast::<__m256i>());
                    [
                        _mm256_shuffle_epi8(lut256, _mm256_and_si256(p_lo, mask)),
                        _mm256_shuffle_epi8(lut256, _mm256_and_si256(p_hi, mask)),
                        _mm256_shuffle_epi8(
                            lut256,
                            _mm256_and_si256(_mm256_srli_epi16::<4>(p_lo), mask),
                        ),
                        _mm256_shuffle_epi8(
                            lut256,
                            _mm256_and_si256(_mm256_srli_epi16::<4>(p_hi), mask),
                        ),
                    ]
                };

                let mut d = [zero; M];
                for m in 0..M {
                    let q = _mm256_loadu_si256(q_ptrs[m].add(q_base).cast::<__m256i>());
                    let a = _mm256_loadu_si256(a_ptrs[m].add(q_base).cast::<__m256i>());
                    d[m] = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(a, _mm256_sign_epi8(w[0], q)),
                        ones_16,
                    );
                }
                for (k, &wk) in w.iter().enumerate().skip(1) {
                    let off = q_base + k * 32;
                    for m in 0..M {
                        let q = _mm256_loadu_si256(q_ptrs[m].add(off).cast::<__m256i>());
                        let a = _mm256_loadu_si256(a_ptrs[m].add(off).cast::<__m256i>());
                        let t = _mm256_madd_epi16(
                            _mm256_maddubs_epi16(a, _mm256_sign_epi8(wk, q)),
                            ones_16,
                        );
                        d[m] = _mm256_add_epi32(d[m], t);
                    }
                }

                let nf_pd = _mm256_set1_pd(f64::from(*nf_row.add(gi)));
                let d0 = d[0];
                let d1 = if M > 1 { d[1] } else { zero };
                let d2 = if M > 2 { d[2] } else { zero };
                let d3 = if M > 3 { d[3] } else { zero };
                let dots_lo = hsum4_epi32_avx2(d0, d1, d2, d3);
                let s_lo = _mm256_setr_pd(
                    f64::from(*s_ptrs[0].add(gi)),
                    if M > 1 {
                        f64::from(*s_ptrs[1].add(gi))
                    } else {
                        0.0
                    },
                    if M > 2 {
                        f64::from(*s_ptrs[2].add(gi))
                    } else {
                        0.0
                    },
                    if M > 3 {
                        f64::from(*s_ptrs[3].add(gi))
                    } else {
                        0.0
                    },
                );
                acc_lo = _mm256_fmadd_pd(
                    _mm256_mul_pd(_mm256_cvtepi32_pd(dots_lo), nf_pd),
                    s_lo,
                    acc_lo,
                );

                if M > 4 {
                    let d4 = d[4];
                    let d5 = if M > 5 { d[5] } else { zero };
                    let d6 = if M > 6 { d[6] } else { zero };
                    let d7 = if M > 7 { d[7] } else { zero };
                    let dots_hi = hsum4_epi32_avx2(d4, d5, d6, d7);
                    let s_hi = _mm256_setr_pd(
                        f64::from(*s_ptrs[4].add(gi)),
                        if M > 5 {
                            f64::from(*s_ptrs[5].add(gi))
                        } else {
                            0.0
                        },
                        if M > 6 {
                            f64::from(*s_ptrs[6].add(gi))
                        } else {
                            0.0
                        },
                        if M > 7 {
                            f64::from(*s_ptrs[7].add(gi))
                        } else {
                            0.0
                        },
                    );
                    acc_hi = _mm256_fmadd_pd(
                        _mm256_mul_pd(_mm256_cvtepi32_pd(dots_hi), nf_pd),
                        s_hi,
                        acc_hi,
                    );
                }
            }

            let mut lo_f32 = [0.0f32; 4];
            _mm_storeu_ps(
                lo_f32.as_mut_ptr(),
                std::arch::x86_64::_mm256_cvtpd_ps(acc_lo),
            );
            for m in 0..M.min(4) {
                *out_ptrs[m].add(local_r) = lo_f32[m];
            }
            if M > 4 {
                let mut hi_f32 = [0.0f32; 4];
                _mm_storeu_ps(
                    hi_f32.as_mut_ptr(),
                    std::arch::x86_64::_mm256_cvtpd_ps(acc_hi),
                );
                for m in 4..M {
                    *out_ptrs[m].add(local_r) = hi_f32[m - 4];
                }
            }
        }
    }

    /// Runs the 4-row × `M`-col tiled loop + 1-row leading/trailing tails for `group_size == 128`
    /// and a compile-time `BITS` (`2` for CQ2, `4` for CQ4).
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::many_single_char_names
    )]
    unsafe fn qmat_mat_loop_g128_avx2_fma<const M: usize, const BITS: u8>(
        idx_base: *const u8,
        nf_base: *const f32,
        nf_tiled_base: *const f32,
        use_tiled: bool,
        lead: usize,
        row_start: usize,
        row_count: usize,
        row_bytes: usize,
        n_g: usize,
        q_ptrs: &[*const i8; M],
        a_ptrs: &[*const u8; M],
        s_ptrs: &[*const f32; M],
        out_ptrs: &[*mut f32; M],
        lut256: __m256i,
        mask: __m256i,
        ones_16: __m256i,
    ) {
        // SAFETY: AVX2+FMA enabled; caller verified all pointer bounds.
        unsafe {
            let group_bytes = if BITS == 2 { 32 } else { 64 };
            let mut local_r = 0usize;

            // Peel leading rows until `row_start + local_r` is 4-row aligned for tiled loads.
            while local_r < lead {
                let r = row_start + local_r;
                qmat_mat_1row_g128_avx2_fma::<M, BITS>(
                    idx_base.add(r * row_bytes),
                    nf_base.add(r * n_g),
                    n_g,
                    q_ptrs,
                    a_ptrs,
                    s_ptrs,
                    out_ptrs,
                    local_r,
                    lut256,
                    mask,
                    ones_16,
                );
                local_r += 1;
            }

            // Primary 4-row × M-col tile loop.
            while local_r + 4 <= row_count {
                let r0 = row_start + local_r;
                let p0 = idx_base.add(r0 * row_bytes);
                let p1 = p0.add(row_bytes);
                let p2 = p1.add(row_bytes);
                let p3 = p2.add(row_bytes);

                let nf_quad = if use_tiled {
                    nf_tiled_base.add((r0 / 4) * n_g * 4)
                } else {
                    nf_base.add(r0 * n_g)
                };

                let mut acc = [_mm256_setzero_pd(); M];

                for gi in 0..n_g {
                    let off = gi * group_bytes;
                    let w_buf = if BITS == 2 {
                        unpack_cq2_group128_4rows_avx2(
                            p0.add(off),
                            p1.add(off),
                            p2.add(off),
                            p3.add(off),
                            lut256,
                            mask,
                        )
                    } else {
                        unpack_cq4_group128_4rows_avx2(
                            p0.add(off),
                            p1.add(off),
                            p2.add(off),
                            p3.add(off),
                            lut256,
                            mask,
                        )
                    };

                    let nf_pd = if use_tiled {
                        _mm256_cvtps_pd(_mm_loadu_ps(nf_quad.add(gi * 4)))
                    } else {
                        _mm256_setr_pd(
                            f64::from(*nf_quad.add(gi)),
                            f64::from(*nf_quad.add(n_g + gi)),
                            f64::from(*nf_quad.add(2 * n_g + gi)),
                            f64::from(*nf_quad.add(3 * n_g + gi)),
                        )
                    };

                    let q_base = gi * 128;
                    let mut mp = 0usize;
                    while mp + 2 <= M {
                        let (acc_lo, acc_hi) = acc.split_at_mut(mp + 1);
                        accum_4x2_group128_avx2_fma(
                            &w_buf,
                            q_ptrs[mp].add(q_base),
                            a_ptrs[mp].add(q_base),
                            q_ptrs[mp + 1].add(q_base),
                            a_ptrs[mp + 1].add(q_base),
                            *s_ptrs[mp].add(gi),
                            *s_ptrs[mp + 1].add(gi),
                            nf_pd,
                            ones_16,
                            &mut acc_lo[mp],
                            &mut acc_hi[0],
                        );
                        mp += 2;
                    }
                    if mp < M {
                        accum_4x1_group128_avx2_fma(
                            &w_buf,
                            q_ptrs[mp].add(q_base),
                            a_ptrs[mp].add(q_base),
                            *s_ptrs[mp].add(gi),
                            nf_pd,
                            ones_16,
                            &mut acc[mp],
                        );
                    }
                }

                for m in 0..M {
                    _mm_storeu_ps(
                        out_ptrs[m].add(local_r),
                        std::arch::x86_64::_mm256_cvtpd_ps(acc[m]),
                    );
                }
                local_r += 4;
            }

            // Trailing 1..=3 rows.
            while local_r < row_count {
                let r = row_start + local_r;
                qmat_mat_1row_g128_avx2_fma::<M, BITS>(
                    idx_base.add(r * row_bytes),
                    nf_base.add(r * n_g),
                    n_g,
                    q_ptrs,
                    a_ptrs,
                    s_ptrs,
                    out_ptrs,
                    local_r,
                    lut256,
                    mask,
                    ones_16,
                );
                local_r += 1;
            }
        }
    }

    /// Fast AVX2+FMA batched matmul for `group_size == 128` across `M` activations simultaneously
    /// (`M` in `2..=8`), using a 4-row × `M`-col tiled main loop with `nf_tiled4` reuse and
    /// 4×2 register-blocked dot-product accumulation into SIMD `f64` (`__m256d`) registers.
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_lines, clippy::many_single_char_names)]
    unsafe fn qmat_mat_slice_avx2_fma_g128_m<const M: usize>(
        indices: &[u8],
        mat: &QMat,
        row_start: usize,
        row_count: usize,
        acts: &[&QuantizedActivation],
        outs: &mut [&mut [f32]],
    ) {
        assert_eq!(acts.len(), M);
        assert_eq!(outs.len(), M);

        let n_g = mat.n_groups;
        let in_pad = n_g * 128;
        let row_bytes = mat.row_bytes;
        let row_end = row_start
            .checked_add(row_count)
            .expect("qmat_mat_slice row range overflow");
        assert!(row_end <= mat.rows);
        assert!(row_bytes >= n_g * ((128 * usize::from(mat.bits)) / 8));
        assert!(indices.len() >= row_end * row_bytes);
        assert!(mat.nf.len() >= row_end * n_g);
        for m in 0..M {
            assert!(acts[m].has_deinterleaved_g128(in_pad));
            assert!(acts[m].scales.len() >= n_g);
            assert!(outs[m].len() >= row_count);
        }

        let use_tiled = mat.nf_tiled4.len() >= (row_end / 4) * n_g * 4;
        let lead = if use_tiled {
            ((4 - (row_start % 4)) % 4).min(row_count)
        } else {
            0
        };

        // SAFETY: AVX2+FMA enabled; all pointer bounds verified above.
        unsafe {
            let lut128 = _mm_loadu_si128(mat.table.as_ptr().cast::<__m128i>());
            let lut256 = _mm256_broadcastsi128_si256(lut128);
            let ones_16 = _mm256_set1_epi16(1);

            let idx_base = indices.as_ptr();
            let nf_base = mat.nf.as_ptr();
            let nf_tiled_base = mat.nf_tiled4.as_ptr();

            let mut s_ptrs = [std::ptr::null::<f32>(); M];
            let mut out_ptrs = [std::ptr::null_mut::<f32>(); M];
            for m in 0..M {
                s_ptrs[m] = acts[m].scales.as_ptr();
                out_ptrs[m] = outs[m].as_mut_ptr();
            }

            match mat.bits {
                2 => {
                    let mut q_ptrs = [std::ptr::null::<i8>(); M];
                    let mut a_ptrs = [std::ptr::null::<u8>(); M];
                    for m in 0..M {
                        q_ptrs[m] = acts[m].q_cq2.as_ptr();
                        a_ptrs[m] = acts[m].abs_q_cq2.as_ptr();
                    }
                    qmat_mat_loop_g128_avx2_fma::<M, 2>(
                        idx_base,
                        nf_base,
                        nf_tiled_base,
                        use_tiled,
                        lead,
                        row_start,
                        row_count,
                        row_bytes,
                        n_g,
                        &q_ptrs,
                        &a_ptrs,
                        &s_ptrs,
                        &out_ptrs,
                        lut256,
                        _mm256_set1_epi8(0x03),
                        ones_16,
                    );
                }
                4 => {
                    let mut q_ptrs = [std::ptr::null::<i8>(); M];
                    let mut a_ptrs = [std::ptr::null::<u8>(); M];
                    for m in 0..M {
                        q_ptrs[m] = acts[m].q_cq4.as_ptr();
                        a_ptrs[m] = acts[m].abs_q_cq4.as_ptr();
                    }
                    qmat_mat_loop_g128_avx2_fma::<M, 4>(
                        idx_base,
                        nf_base,
                        nf_tiled_base,
                        use_tiled,
                        lead,
                        row_start,
                        row_count,
                        row_bytes,
                        n_g,
                        &q_ptrs,
                        &a_ptrs,
                        &s_ptrs,
                        &out_ptrs,
                        lut256,
                        _mm256_set1_epi8(0x0F),
                        ones_16,
                    );
                }
                other => unreachable!("unsupported CQ bit width {other}"),
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_lines)]
    pub unsafe fn qmat_mat_slice_avx2_fma(
        mmap: &[u8],
        mat: &QMat,
        row_start: usize,
        row_count: usize,
        acts: &[&QuantizedActivation],
        outs: &mut [&mut [f32]],
    ) {
        let m_total = acts.len();
        assert_eq!(m_total, outs.len());
        if m_total == 0 || row_count == 0 {
            return;
        }
        // SAFETY: AVX2+FMA enabled by this function's `#[target_feature]`.
        unsafe {
            if m_total == 1 {
                qmat_vec_slice_avx2_fma(mmap, mat, row_start, row_count, acts[0], outs[0]);
                return;
            }

            let in_pad = mat.n_groups * 128;
            if mat.group_size == 128
                && !mat.table.contains(&i8::MIN)
                && acts.iter().all(|a| a.has_deinterleaved_g128(in_pad))
            {
                let indices = mat.indices(mmap);
                let mut offset = 0usize;
                while offset < m_total {
                    match m_total - offset {
                        1 => {
                            qmat_vec_slice_avx2_fma_g128_fast(
                                indices,
                                mat,
                                row_start,
                                row_count,
                                acts[offset],
                                outs[offset],
                            );
                            offset += 1;
                        }
                        2 => {
                            qmat_mat_slice_avx2_fma_g128_m::<2>(
                                indices,
                                mat,
                                row_start,
                                row_count,
                                &acts[offset..offset + 2],
                                &mut outs[offset..offset + 2],
                            );
                            offset += 2;
                        }
                        3 => {
                            qmat_mat_slice_avx2_fma_g128_m::<3>(
                                indices,
                                mat,
                                row_start,
                                row_count,
                                &acts[offset..offset + 3],
                                &mut outs[offset..offset + 3],
                            );
                            offset += 3;
                        }
                        4 => {
                            qmat_mat_slice_avx2_fma_g128_m::<4>(
                                indices,
                                mat,
                                row_start,
                                row_count,
                                &acts[offset..offset + 4],
                                &mut outs[offset..offset + 4],
                            );
                            offset += 4;
                        }
                        5 => {
                            qmat_mat_slice_avx2_fma_g128_m::<5>(
                                indices,
                                mat,
                                row_start,
                                row_count,
                                &acts[offset..offset + 5],
                                &mut outs[offset..offset + 5],
                            );
                            offset += 5;
                        }
                        6 => {
                            qmat_mat_slice_avx2_fma_g128_m::<6>(
                                indices,
                                mat,
                                row_start,
                                row_count,
                                &acts[offset..offset + 6],
                                &mut outs[offset..offset + 6],
                            );
                            offset += 6;
                        }
                        7 => {
                            qmat_mat_slice_avx2_fma_g128_m::<7>(
                                indices,
                                mat,
                                row_start,
                                row_count,
                                &acts[offset..offset + 7],
                                &mut outs[offset..offset + 7],
                            );
                            offset += 7;
                        }
                        _ => {
                            qmat_mat_slice_avx2_fma_g128_m::<8>(
                                indices,
                                mat,
                                row_start,
                                row_count,
                                &acts[offset..offset + 8],
                                &mut outs[offset..offset + 8],
                            );
                            offset += 8;
                        }
                    }
                }
                return;
            }

            for (act, out) in acts.iter().zip(outs.iter_mut()) {
                qmat_vec_slice_avx2_fma(mmap, mat, row_start, row_count, act, out);
            }
        }
    }

    /// Computes one 64-element CQ2 half-group (16 packed bytes) dot product via SSSE3+SSE4.1.
    #[inline]
    #[target_feature(enable = "ssse3,sse4.1")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn cq2_half64_vec_sse41(
        p_ptr: *const u8,
        q0: __m128i,
        q1: __m128i,
        q2: __m128i,
        q3: __m128i,
        a0: __m128i,
        a1: __m128i,
        a2: __m128i,
        a3: __m128i,
        lut: __m128i,
        mask_03: __m128i,
        ones_16: __m128i,
    ) -> __m128i {
        // SAFETY: SSSE3+SSE4.1 enabled; caller guarantees `p_ptr` readable for 16 bytes.
        unsafe {
            let p = _mm_loadu_si128(p_ptr.cast::<__m128i>());
            let w0 = _mm_shuffle_epi8(lut, _mm_and_si128(p, mask_03));
            let d0 = _mm_madd_epi16(_mm_maddubs_epi16(a0, _mm_sign_epi8(w0, q0)), ones_16);
            let w1 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<2>(p), mask_03));
            let d1 = _mm_madd_epi16(_mm_maddubs_epi16(a1, _mm_sign_epi8(w1, q1)), ones_16);
            let w2 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<4>(p), mask_03));
            let d2 = _mm_madd_epi16(_mm_maddubs_epi16(a2, _mm_sign_epi8(w2, q2)), ones_16);
            let w3 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<6>(p), mask_03));
            let d3 = _mm_madd_epi16(_mm_maddubs_epi16(a3, _mm_sign_epi8(w3, q3)), ones_16);
            _mm_add_epi32(_mm_add_epi32(d0, d1), _mm_add_epi32(d2, d3))
        }
    }

    /// Computes one 64-element CQ4 half-group (32 packed bytes) dot product via SSSE3+SSE4.1.
    #[inline]
    #[target_feature(enable = "ssse3,sse4.1")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn cq4_half64_vec_sse41(
        p_ptr: *const u8,
        q_ev0: __m128i,
        q_ev1: __m128i,
        q_od0: __m128i,
        q_od1: __m128i,
        a_ev0: __m128i,
        a_ev1: __m128i,
        a_od0: __m128i,
        a_od1: __m128i,
        lut: __m128i,
        mask_0f: __m128i,
        ones_16: __m128i,
    ) -> __m128i {
        // SAFETY: SSSE3+SSE4.1 enabled; caller guarantees `p_ptr` readable for 32 bytes.
        unsafe {
            let p0 = _mm_loadu_si128(p_ptr.cast::<__m128i>());
            let p1 = _mm_loadu_si128(p_ptr.add(16).cast::<__m128i>());

            let w0 = _mm_shuffle_epi8(lut, _mm_and_si128(p0, mask_0f));
            let d0 = _mm_madd_epi16(_mm_maddubs_epi16(a_ev0, _mm_sign_epi8(w0, q_ev0)), ones_16);
            let w1 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<4>(p0), mask_0f));
            let d1 = _mm_madd_epi16(_mm_maddubs_epi16(a_od0, _mm_sign_epi8(w1, q_od0)), ones_16);

            let w2 = _mm_shuffle_epi8(lut, _mm_and_si128(p1, mask_0f));
            let d2 = _mm_madd_epi16(_mm_maddubs_epi16(a_ev1, _mm_sign_epi8(w2, q_ev1)), ones_16);
            let w3 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<4>(p1), mask_0f));
            let d3 = _mm_madd_epi16(_mm_maddubs_epi16(a_od1, _mm_sign_epi8(w3, q_od1)), ones_16);

            _mm_add_epi32(_mm_add_epi32(d0, d1), _mm_add_epi32(d2, d3))
        }
    }

    /// Fast 4-row-unrolled SSSE3+SSE4.1 path for `group_size == 128` when `table` does not contain `i8::MIN`.
    ///
    /// Uses pre-deinterleaved `act.q_cq2`/`act.abs_q_cq2` (or `cq4`), single-`pshufb` + `psignb` +
    /// `pmaddubsw` + `pmaddwd`, tiled 4-row norm loads, and exact `f64` accumulation.
    #[target_feature(enable = "ssse3,sse4.1")]
    #[allow(clippy::too_many_lines)]
    unsafe fn qmat_vec_slice_sse41_g128_fast(
        indices: &[u8],
        mat: &QMat,
        row_start: usize,
        row_count: usize,
        act: &QuantizedActivation,
        out: &mut [f32],
    ) {
        let n_g = mat.n_groups;
        let in_pad = n_g * 128;
        let row_bytes = mat.row_bytes;
        let row_end = row_start
            .checked_add(row_count)
            .expect("qmat_vec_slice row range overflow");
        assert!(row_end <= mat.rows);
        assert!(row_bytes >= n_g * ((128 * usize::from(mat.bits)) / 8));
        assert!(indices.len() >= row_end * row_bytes);
        assert!(mat.nf.len() >= row_end * n_g);
        assert!(act.has_deinterleaved_g128(in_pad));
        assert!(act.scales.len() >= n_g);
        assert!(out.len() >= row_count);

        let use_tiled = mat.nf_tiled4.len() >= (row_end / 4) * n_g * 4;

        // SAFETY: SSSE3+SSE4.1 enabled; bounds verified above.
        unsafe {
            let lut = _mm_loadu_si128(mat.table.as_ptr().cast::<__m128i>());
            let ones_16 = _mm_set1_epi16(1);

            let idx_base = indices.as_ptr();
            let nf_base = mat.nf.as_ptr();
            let nf_tiled_base = mat.nf_tiled4.as_ptr();
            let scales_ptr = act.scales.as_ptr();

            match mat.bits {
                2 => {
                    let q_ptr = act.q_cq2.as_ptr();
                    let a_ptr = act.abs_q_cq2.as_ptr();
                    let mask_03 = _mm_set1_epi8(0x03);
                    let mut local_r = 0usize;

                    let lead = if use_tiled {
                        ((4 - (row_start % 4)) % 4).min(row_count)
                    } else {
                        0
                    };
                    while local_r < lead {
                        let r = row_start + local_r;
                        let p = idx_base.add(r * row_bytes);
                        let nf_row = nf_base.add(r * n_g);
                        let mut acc = 0.0f64;
                        for gi in 0..n_g {
                            let qg = q_ptr.add(gi * 128);
                            let ag = a_ptr.add(gi * 128);
                            let v_lo = cq2_half64_vec_sse41(
                                p.add(gi * 32),
                                _mm_loadu_si128(qg.cast::<__m128i>()),
                                _mm_loadu_si128(qg.add(32).cast::<__m128i>()),
                                _mm_loadu_si128(qg.add(64).cast::<__m128i>()),
                                _mm_loadu_si128(qg.add(96).cast::<__m128i>()),
                                _mm_loadu_si128(ag.cast::<__m128i>()),
                                _mm_loadu_si128(ag.add(32).cast::<__m128i>()),
                                _mm_loadu_si128(ag.add(64).cast::<__m128i>()),
                                _mm_loadu_si128(ag.add(96).cast::<__m128i>()),
                                lut,
                                mask_03,
                                ones_16,
                            );
                            let v_hi = cq2_half64_vec_sse41(
                                p.add(gi * 32 + 16),
                                _mm_loadu_si128(qg.add(16).cast::<__m128i>()),
                                _mm_loadu_si128(qg.add(48).cast::<__m128i>()),
                                _mm_loadu_si128(qg.add(80).cast::<__m128i>()),
                                _mm_loadu_si128(qg.add(112).cast::<__m128i>()),
                                _mm_loadu_si128(ag.add(16).cast::<__m128i>()),
                                _mm_loadu_si128(ag.add(48).cast::<__m128i>()),
                                _mm_loadu_si128(ag.add(80).cast::<__m128i>()),
                                _mm_loadu_si128(ag.add(112).cast::<__m128i>()),
                                lut,
                                mask_03,
                                ones_16,
                            );
                            let dot = hsum_epi32_sse(_mm_add_epi32(v_lo, v_hi));
                            acc += f64::from(dot)
                                * f64::from(*nf_row.add(gi))
                                * f64::from(*scales_ptr.add(gi));
                        }
                        out[local_r] = acc as f32;
                        local_r += 1;
                    }

                    while local_r + 4 <= row_count {
                        let r0 = row_start + local_r;
                        let p0 = idx_base.add(r0 * row_bytes);
                        let p1 = p0.add(row_bytes);
                        let p2 = p1.add(row_bytes);
                        let p3 = p2.add(row_bytes);

                        let nf_quad = if use_tiled {
                            nf_tiled_base.add((r0 / 4) * n_g * 4)
                        } else {
                            nf_base.add(r0 * n_g)
                        };

                        let mut acc_lo = _mm_setzero_pd();
                        let mut acc_hi = _mm_setzero_pd();
                        for gi in 0..n_g {
                            let qg = q_ptr.add(gi * 128);
                            let ag = a_ptr.add(gi * 128);
                            let off = gi * 32;

                            // First 64 elements (packed bytes 0..16)
                            let q0 = _mm_loadu_si128(qg.cast::<__m128i>());
                            let q1 = _mm_loadu_si128(qg.add(32).cast::<__m128i>());
                            let q2 = _mm_loadu_si128(qg.add(64).cast::<__m128i>());
                            let q3 = _mm_loadu_si128(qg.add(96).cast::<__m128i>());
                            let a0 = _mm_loadu_si128(ag.cast::<__m128i>());
                            let a1 = _mm_loadu_si128(ag.add(32).cast::<__m128i>());
                            let a2 = _mm_loadu_si128(ag.add(64).cast::<__m128i>());
                            let a3 = _mm_loadu_si128(ag.add(96).cast::<__m128i>());

                            let mut v0 = cq2_half64_vec_sse41(
                                p0.add(off),
                                q0,
                                q1,
                                q2,
                                q3,
                                a0,
                                a1,
                                a2,
                                a3,
                                lut,
                                mask_03,
                                ones_16,
                            );
                            let mut v1 = cq2_half64_vec_sse41(
                                p1.add(off),
                                q0,
                                q1,
                                q2,
                                q3,
                                a0,
                                a1,
                                a2,
                                a3,
                                lut,
                                mask_03,
                                ones_16,
                            );
                            let mut v2 = cq2_half64_vec_sse41(
                                p2.add(off),
                                q0,
                                q1,
                                q2,
                                q3,
                                a0,
                                a1,
                                a2,
                                a3,
                                lut,
                                mask_03,
                                ones_16,
                            );
                            let mut v3 = cq2_half64_vec_sse41(
                                p3.add(off),
                                q0,
                                q1,
                                q2,
                                q3,
                                a0,
                                a1,
                                a2,
                                a3,
                                lut,
                                mask_03,
                                ones_16,
                            );

                            // Second 64 elements (packed bytes 16..32)
                            let q0h = _mm_loadu_si128(qg.add(16).cast::<__m128i>());
                            let q1h = _mm_loadu_si128(qg.add(48).cast::<__m128i>());
                            let q2h = _mm_loadu_si128(qg.add(80).cast::<__m128i>());
                            let q3h = _mm_loadu_si128(qg.add(112).cast::<__m128i>());
                            let a0h = _mm_loadu_si128(ag.add(16).cast::<__m128i>());
                            let a1h = _mm_loadu_si128(ag.add(48).cast::<__m128i>());
                            let a2h = _mm_loadu_si128(ag.add(80).cast::<__m128i>());
                            let a3h = _mm_loadu_si128(ag.add(112).cast::<__m128i>());

                            v0 = _mm_add_epi32(
                                v0,
                                cq2_half64_vec_sse41(
                                    p0.add(off + 16),
                                    q0h,
                                    q1h,
                                    q2h,
                                    q3h,
                                    a0h,
                                    a1h,
                                    a2h,
                                    a3h,
                                    lut,
                                    mask_03,
                                    ones_16,
                                ),
                            );
                            v1 = _mm_add_epi32(
                                v1,
                                cq2_half64_vec_sse41(
                                    p1.add(off + 16),
                                    q0h,
                                    q1h,
                                    q2h,
                                    q3h,
                                    a0h,
                                    a1h,
                                    a2h,
                                    a3h,
                                    lut,
                                    mask_03,
                                    ones_16,
                                ),
                            );
                            v2 = _mm_add_epi32(
                                v2,
                                cq2_half64_vec_sse41(
                                    p2.add(off + 16),
                                    q0h,
                                    q1h,
                                    q2h,
                                    q3h,
                                    a0h,
                                    a1h,
                                    a2h,
                                    a3h,
                                    lut,
                                    mask_03,
                                    ones_16,
                                ),
                            );
                            v3 = _mm_add_epi32(
                                v3,
                                cq2_half64_vec_sse41(
                                    p3.add(off + 16),
                                    q0h,
                                    q1h,
                                    q2h,
                                    q3h,
                                    a0h,
                                    a1h,
                                    a2h,
                                    a3h,
                                    lut,
                                    mask_03,
                                    ones_16,
                                ),
                            );

                            let dots = hsum4_epi32_sse(v0, v1, v2, v3);
                            let dots_lo = _mm_cvtepi32_pd(dots);
                            let dots_hi = _mm_cvtepi32_pd(_mm_srli_si128::<8>(dots));
                            let (nf_lo, nf_hi): (__m128d, __m128d) = if use_tiled {
                                let nf_f32 = _mm_loadu_ps(nf_quad.add(gi * 4));
                                (
                                    _mm_cvtps_pd(nf_f32),
                                    _mm_cvtps_pd(_mm_movehl_ps(nf_f32, nf_f32)),
                                )
                            } else {
                                (
                                    _mm_setr_pd(
                                        f64::from(*nf_quad.add(gi)),
                                        f64::from(*nf_quad.add(n_g + gi)),
                                    ),
                                    _mm_setr_pd(
                                        f64::from(*nf_quad.add(2 * n_g + gi)),
                                        f64::from(*nf_quad.add(3 * n_g + gi)),
                                    ),
                                )
                            };
                            let scale_pd = _mm_set1_pd(f64::from(*scales_ptr.add(gi)));
                            acc_lo = _mm_add_pd(
                                acc_lo,
                                _mm_mul_pd(_mm_mul_pd(dots_lo, nf_lo), scale_pd),
                            );
                            acc_hi = _mm_add_pd(
                                acc_hi,
                                _mm_mul_pd(_mm_mul_pd(dots_hi, nf_hi), scale_pd),
                            );
                        }

                        let mut sums = [0.0f64; 4];
                        _mm_storeu_pd(sums.as_mut_ptr(), acc_lo);
                        _mm_storeu_pd(sums.as_mut_ptr().add(2), acc_hi);
                        out[local_r] = sums[0] as f32;
                        out[local_r + 1] = sums[1] as f32;
                        out[local_r + 2] = sums[2] as f32;
                        out[local_r + 3] = sums[3] as f32;
                        local_r += 4;
                    }

                    while local_r < row_count {
                        let r = row_start + local_r;
                        let p = idx_base.add(r * row_bytes);
                        let nf_row = nf_base.add(r * n_g);
                        let mut acc = 0.0f64;
                        for gi in 0..n_g {
                            let qg = q_ptr.add(gi * 128);
                            let ag = a_ptr.add(gi * 128);
                            let v_lo = cq2_half64_vec_sse41(
                                p.add(gi * 32),
                                _mm_loadu_si128(qg.cast::<__m128i>()),
                                _mm_loadu_si128(qg.add(32).cast::<__m128i>()),
                                _mm_loadu_si128(qg.add(64).cast::<__m128i>()),
                                _mm_loadu_si128(qg.add(96).cast::<__m128i>()),
                                _mm_loadu_si128(ag.cast::<__m128i>()),
                                _mm_loadu_si128(ag.add(32).cast::<__m128i>()),
                                _mm_loadu_si128(ag.add(64).cast::<__m128i>()),
                                _mm_loadu_si128(ag.add(96).cast::<__m128i>()),
                                lut,
                                mask_03,
                                ones_16,
                            );
                            let v_hi = cq2_half64_vec_sse41(
                                p.add(gi * 32 + 16),
                                _mm_loadu_si128(qg.add(16).cast::<__m128i>()),
                                _mm_loadu_si128(qg.add(48).cast::<__m128i>()),
                                _mm_loadu_si128(qg.add(80).cast::<__m128i>()),
                                _mm_loadu_si128(qg.add(112).cast::<__m128i>()),
                                _mm_loadu_si128(ag.add(16).cast::<__m128i>()),
                                _mm_loadu_si128(ag.add(48).cast::<__m128i>()),
                                _mm_loadu_si128(ag.add(80).cast::<__m128i>()),
                                _mm_loadu_si128(ag.add(112).cast::<__m128i>()),
                                lut,
                                mask_03,
                                ones_16,
                            );
                            let dot = hsum_epi32_sse(_mm_add_epi32(v_lo, v_hi));
                            acc += f64::from(dot)
                                * f64::from(*nf_row.add(gi))
                                * f64::from(*scales_ptr.add(gi));
                        }
                        out[local_r] = acc as f32;
                        local_r += 1;
                    }
                }
                4 => {
                    let q_ptr = act.q_cq4.as_ptr();
                    let a_ptr = act.abs_q_cq4.as_ptr();
                    let mask_0f = _mm_set1_epi8(0x0F);
                    let mut local_r = 0usize;

                    let lead = if use_tiled {
                        ((4 - (row_start % 4)) % 4).min(row_count)
                    } else {
                        0
                    };
                    while local_r < lead {
                        let r = row_start + local_r;
                        let p = idx_base.add(r * row_bytes);
                        let nf_row = nf_base.add(r * n_g);
                        let mut acc = 0.0f64;
                        for gi in 0..n_g {
                            let qg = q_ptr.add(gi * 128);
                            let ag = a_ptr.add(gi * 128);
                            let v_lo = cq4_half64_vec_sse41(
                                p.add(gi * 64),
                                _mm_loadu_si128(qg.cast::<__m128i>()),
                                _mm_loadu_si128(qg.add(16).cast::<__m128i>()),
                                _mm_loadu_si128(qg.add(64).cast::<__m128i>()),
                                _mm_loadu_si128(qg.add(80).cast::<__m128i>()),
                                _mm_loadu_si128(ag.cast::<__m128i>()),
                                _mm_loadu_si128(ag.add(16).cast::<__m128i>()),
                                _mm_loadu_si128(ag.add(64).cast::<__m128i>()),
                                _mm_loadu_si128(ag.add(80).cast::<__m128i>()),
                                lut,
                                mask_0f,
                                ones_16,
                            );
                            let v_hi = cq4_half64_vec_sse41(
                                p.add(gi * 64 + 32),
                                _mm_loadu_si128(qg.add(32).cast::<__m128i>()),
                                _mm_loadu_si128(qg.add(48).cast::<__m128i>()),
                                _mm_loadu_si128(qg.add(96).cast::<__m128i>()),
                                _mm_loadu_si128(qg.add(112).cast::<__m128i>()),
                                _mm_loadu_si128(ag.add(32).cast::<__m128i>()),
                                _mm_loadu_si128(ag.add(48).cast::<__m128i>()),
                                _mm_loadu_si128(ag.add(96).cast::<__m128i>()),
                                _mm_loadu_si128(ag.add(112).cast::<__m128i>()),
                                lut,
                                mask_0f,
                                ones_16,
                            );
                            let dot = hsum_epi32_sse(_mm_add_epi32(v_lo, v_hi));
                            acc += f64::from(dot)
                                * f64::from(*nf_row.add(gi))
                                * f64::from(*scales_ptr.add(gi));
                        }
                        out[local_r] = acc as f32;
                        local_r += 1;
                    }

                    while local_r + 4 <= row_count {
                        let r0 = row_start + local_r;
                        let p0 = idx_base.add(r0 * row_bytes);
                        let p1 = p0.add(row_bytes);
                        let p2 = p1.add(row_bytes);
                        let p3 = p2.add(row_bytes);

                        let nf_quad = if use_tiled {
                            nf_tiled_base.add((r0 / 4) * n_g * 4)
                        } else {
                            nf_base.add(r0 * n_g)
                        };

                        let mut acc_lo = _mm_setzero_pd();
                        let mut acc_hi = _mm_setzero_pd();
                        for gi in 0..n_g {
                            let qg = q_ptr.add(gi * 128);
                            let ag = a_ptr.add(gi * 128);
                            let off = gi * 64;

                            // First 64 elements (packed bytes 0..32)
                            let q_ev0 = _mm_loadu_si128(qg.cast::<__m128i>());
                            let q_ev1 = _mm_loadu_si128(qg.add(16).cast::<__m128i>());
                            let q_od0 = _mm_loadu_si128(qg.add(64).cast::<__m128i>());
                            let q_od1 = _mm_loadu_si128(qg.add(80).cast::<__m128i>());
                            let a_ev0 = _mm_loadu_si128(ag.cast::<__m128i>());
                            let a_ev1 = _mm_loadu_si128(ag.add(16).cast::<__m128i>());
                            let a_od0 = _mm_loadu_si128(ag.add(64).cast::<__m128i>());
                            let a_od1 = _mm_loadu_si128(ag.add(80).cast::<__m128i>());

                            let mut v0 = cq4_half64_vec_sse41(
                                p0.add(off),
                                q_ev0,
                                q_ev1,
                                q_od0,
                                q_od1,
                                a_ev0,
                                a_ev1,
                                a_od0,
                                a_od1,
                                lut,
                                mask_0f,
                                ones_16,
                            );
                            let mut v1 = cq4_half64_vec_sse41(
                                p1.add(off),
                                q_ev0,
                                q_ev1,
                                q_od0,
                                q_od1,
                                a_ev0,
                                a_ev1,
                                a_od0,
                                a_od1,
                                lut,
                                mask_0f,
                                ones_16,
                            );
                            let mut v2 = cq4_half64_vec_sse41(
                                p2.add(off),
                                q_ev0,
                                q_ev1,
                                q_od0,
                                q_od1,
                                a_ev0,
                                a_ev1,
                                a_od0,
                                a_od1,
                                lut,
                                mask_0f,
                                ones_16,
                            );
                            let mut v3 = cq4_half64_vec_sse41(
                                p3.add(off),
                                q_ev0,
                                q_ev1,
                                q_od0,
                                q_od1,
                                a_ev0,
                                a_ev1,
                                a_od0,
                                a_od1,
                                lut,
                                mask_0f,
                                ones_16,
                            );

                            // Second 64 elements (packed bytes 32..64)
                            let q_ev2 = _mm_loadu_si128(qg.add(32).cast::<__m128i>());
                            let q_ev3 = _mm_loadu_si128(qg.add(48).cast::<__m128i>());
                            let q_od2 = _mm_loadu_si128(qg.add(96).cast::<__m128i>());
                            let q_od3 = _mm_loadu_si128(qg.add(112).cast::<__m128i>());
                            let a_ev2 = _mm_loadu_si128(ag.add(32).cast::<__m128i>());
                            let a_ev3 = _mm_loadu_si128(ag.add(48).cast::<__m128i>());
                            let a_od2 = _mm_loadu_si128(ag.add(96).cast::<__m128i>());
                            let a_od3 = _mm_loadu_si128(ag.add(112).cast::<__m128i>());

                            v0 = _mm_add_epi32(
                                v0,
                                cq4_half64_vec_sse41(
                                    p0.add(off + 32),
                                    q_ev2,
                                    q_ev3,
                                    q_od2,
                                    q_od3,
                                    a_ev2,
                                    a_ev3,
                                    a_od2,
                                    a_od3,
                                    lut,
                                    mask_0f,
                                    ones_16,
                                ),
                            );
                            v1 = _mm_add_epi32(
                                v1,
                                cq4_half64_vec_sse41(
                                    p1.add(off + 32),
                                    q_ev2,
                                    q_ev3,
                                    q_od2,
                                    q_od3,
                                    a_ev2,
                                    a_ev3,
                                    a_od2,
                                    a_od3,
                                    lut,
                                    mask_0f,
                                    ones_16,
                                ),
                            );
                            v2 = _mm_add_epi32(
                                v2,
                                cq4_half64_vec_sse41(
                                    p2.add(off + 32),
                                    q_ev2,
                                    q_ev3,
                                    q_od2,
                                    q_od3,
                                    a_ev2,
                                    a_ev3,
                                    a_od2,
                                    a_od3,
                                    lut,
                                    mask_0f,
                                    ones_16,
                                ),
                            );
                            v3 = _mm_add_epi32(
                                v3,
                                cq4_half64_vec_sse41(
                                    p3.add(off + 32),
                                    q_ev2,
                                    q_ev3,
                                    q_od2,
                                    q_od3,
                                    a_ev2,
                                    a_ev3,
                                    a_od2,
                                    a_od3,
                                    lut,
                                    mask_0f,
                                    ones_16,
                                ),
                            );

                            let dots = hsum4_epi32_sse(v0, v1, v2, v3);
                            let dots_lo = _mm_cvtepi32_pd(dots);
                            let dots_hi = _mm_cvtepi32_pd(_mm_srli_si128::<8>(dots));
                            let (nf_lo, nf_hi): (__m128d, __m128d) = if use_tiled {
                                let nf_f32 = _mm_loadu_ps(nf_quad.add(gi * 4));
                                (
                                    _mm_cvtps_pd(nf_f32),
                                    _mm_cvtps_pd(_mm_movehl_ps(nf_f32, nf_f32)),
                                )
                            } else {
                                (
                                    _mm_setr_pd(
                                        f64::from(*nf_quad.add(gi)),
                                        f64::from(*nf_quad.add(n_g + gi)),
                                    ),
                                    _mm_setr_pd(
                                        f64::from(*nf_quad.add(2 * n_g + gi)),
                                        f64::from(*nf_quad.add(3 * n_g + gi)),
                                    ),
                                )
                            };
                            let scale_pd = _mm_set1_pd(f64::from(*scales_ptr.add(gi)));
                            acc_lo = _mm_add_pd(
                                acc_lo,
                                _mm_mul_pd(_mm_mul_pd(dots_lo, nf_lo), scale_pd),
                            );
                            acc_hi = _mm_add_pd(
                                acc_hi,
                                _mm_mul_pd(_mm_mul_pd(dots_hi, nf_hi), scale_pd),
                            );
                        }

                        let mut sums = [0.0f64; 4];
                        _mm_storeu_pd(sums.as_mut_ptr(), acc_lo);
                        _mm_storeu_pd(sums.as_mut_ptr().add(2), acc_hi);
                        out[local_r] = sums[0] as f32;
                        out[local_r + 1] = sums[1] as f32;
                        out[local_r + 2] = sums[2] as f32;
                        out[local_r + 3] = sums[3] as f32;
                        local_r += 4;
                    }

                    while local_r < row_count {
                        let r = row_start + local_r;
                        let p = idx_base.add(r * row_bytes);
                        let nf_row = nf_base.add(r * n_g);
                        let mut acc = 0.0f64;
                        for gi in 0..n_g {
                            let qg = q_ptr.add(gi * 128);
                            let ag = a_ptr.add(gi * 128);
                            let v_lo = cq4_half64_vec_sse41(
                                p.add(gi * 64),
                                _mm_loadu_si128(qg.cast::<__m128i>()),
                                _mm_loadu_si128(qg.add(16).cast::<__m128i>()),
                                _mm_loadu_si128(qg.add(64).cast::<__m128i>()),
                                _mm_loadu_si128(qg.add(80).cast::<__m128i>()),
                                _mm_loadu_si128(ag.cast::<__m128i>()),
                                _mm_loadu_si128(ag.add(16).cast::<__m128i>()),
                                _mm_loadu_si128(ag.add(64).cast::<__m128i>()),
                                _mm_loadu_si128(ag.add(80).cast::<__m128i>()),
                                lut,
                                mask_0f,
                                ones_16,
                            );
                            let v_hi = cq4_half64_vec_sse41(
                                p.add(gi * 64 + 32),
                                _mm_loadu_si128(qg.add(32).cast::<__m128i>()),
                                _mm_loadu_si128(qg.add(48).cast::<__m128i>()),
                                _mm_loadu_si128(qg.add(96).cast::<__m128i>()),
                                _mm_loadu_si128(qg.add(112).cast::<__m128i>()),
                                _mm_loadu_si128(ag.add(32).cast::<__m128i>()),
                                _mm_loadu_si128(ag.add(48).cast::<__m128i>()),
                                _mm_loadu_si128(ag.add(96).cast::<__m128i>()),
                                _mm_loadu_si128(ag.add(112).cast::<__m128i>()),
                                lut,
                                mask_0f,
                                ones_16,
                            );
                            let dot = hsum_epi32_sse(_mm_add_epi32(v_lo, v_hi));
                            acc += f64::from(dot)
                                * f64::from(*nf_row.add(gi))
                                * f64::from(*scales_ptr.add(gi));
                        }
                        out[local_r] = acc as f32;
                        local_r += 1;
                    }
                }
                other => unreachable!("unsupported CQ bit width {other}"),
            }
        }
    }

    #[target_feature(enable = "ssse3,sse4.1")]
    pub unsafe fn qmat_vec_slice_sse41(
        mmap: &[u8],
        mat: &QMat,
        row_start: usize,
        row_count: usize,
        act: &QuantizedActivation,
        out: &mut [f32],
    ) {
        let g = mat.group_size;
        let n_g = mat.n_groups;
        let group_bytes = (g * usize::from(mat.bits)) / 8;
        let indices = mat.indices(mmap);
        let table = &mat.table;

        // SAFETY: SSSE3+SSE4.1 are enabled by this function's `#[target_feature]`.
        unsafe {
            if g == 128 && !table.contains(&i8::MIN) && act.has_deinterleaved_g128(n_g * 128) {
                qmat_vec_slice_sse41_g128_fast(indices, mat, row_start, row_count, act, out);
                return;
            }

            match mat.bits {
                2 => {
                    for (local_r, dst) in out[..row_count].iter_mut().enumerate() {
                        let r = row_start + local_r;
                        let row_idx = &indices[r * mat.row_bytes..(r + 1) * mat.row_bytes];
                        let row_nf = &mat.nf[r * n_g..(r + 1) * n_g];
                        let mut acc = 0.0f64;
                        for gi in 0..n_g {
                            let packed = &row_idx[gi * group_bytes..(gi + 1) * group_bytes];
                            let q_grp = &act.q[gi * g..(gi + 1) * g];
                            let dot = dot_cq2_group_sse41(packed, table, q_grp);
                            acc +=
                                f64::from(dot) * f64::from(row_nf[gi]) * f64::from(act.scales[gi]);
                        }
                        *dst = acc as f32;
                    }
                }
                4 => {
                    for (local_r, dst) in out[..row_count].iter_mut().enumerate() {
                        let r = row_start + local_r;
                        let row_idx = &indices[r * mat.row_bytes..(r + 1) * mat.row_bytes];
                        let row_nf = &mat.nf[r * n_g..(r + 1) * n_g];
                        let mut acc = 0.0f64;
                        for gi in 0..n_g {
                            let packed = &row_idx[gi * group_bytes..(gi + 1) * group_bytes];
                            let q_grp = &act.q[gi * g..(gi + 1) * g];
                            let dot = dot_cq4_group_sse41(packed, table, q_grp);
                            acc +=
                                f64::from(dot) * f64::from(row_nf[gi]) * f64::from(act.scales[gi]);
                        }
                        *dst = acc as f32;
                    }
                }
                other => unreachable!("unsupported CQ bit width {other}"),
            }
        }
    }

    /// Unpacks 4 rows of a 128-element CQ2 group (32 packed bytes/row) into `[[__m128i; 4]; 8]`
    /// indexed by `[step][row]` in contiguous `q_cq2` 16-byte order (`0, 16, 32, ..., 112`).
    #[inline]
    #[target_feature(enable = "ssse3,sse4.1")]
    unsafe fn unpack_cq2_group4_sse41(
        p0: *const u8,
        p1: *const u8,
        p2: *const u8,
        p3: *const u8,
        lut: __m128i,
        mask_03: __m128i,
    ) -> [[__m128i; 4]; 8] {
        // SAFETY: SSSE3+SSE4.1 enabled; caller guarantees `p0..p3` readable for 32 bytes each.
        unsafe {
            let mut w = [[_mm_setzero_si128(); 4]; 8];
            let ptrs = [p0, p1, p2, p3];
            for r in 0..4usize {
                let b0 = _mm_loadu_si128(ptrs[r].cast::<__m128i>());
                let b1 = _mm_loadu_si128(ptrs[r].add(16).cast::<__m128i>());
                w[0][r] = _mm_shuffle_epi8(lut, _mm_and_si128(b0, mask_03));
                w[1][r] = _mm_shuffle_epi8(lut, _mm_and_si128(b1, mask_03));
                w[2][r] = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<2>(b0), mask_03));
                w[3][r] = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<2>(b1), mask_03));
                w[4][r] = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<4>(b0), mask_03));
                w[5][r] = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<4>(b1), mask_03));
                w[6][r] = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<6>(b0), mask_03));
                w[7][r] = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<6>(b1), mask_03));
            }
            w
        }
    }

    /// Unpacks 4 rows of a 128-element CQ4 group (64 packed bytes/row) into `[[__m128i; 4]; 8]`
    /// indexed by `[step][row]` in contiguous `q_cq4` 16-byte order (`0, 16, 32, ..., 112`).
    #[inline]
    #[target_feature(enable = "ssse3,sse4.1")]
    unsafe fn unpack_cq4_group4_sse41(
        p0: *const u8,
        p1: *const u8,
        p2: *const u8,
        p3: *const u8,
        lut: __m128i,
        mask_0f: __m128i,
    ) -> [[__m128i; 4]; 8] {
        // SAFETY: SSSE3+SSE4.1 enabled; caller guarantees `p0..p3` readable for 64 bytes each.
        unsafe {
            let mut w = [[_mm_setzero_si128(); 4]; 8];
            let ptrs = [p0, p1, p2, p3];
            for r in 0..4usize {
                let b0 = _mm_loadu_si128(ptrs[r].cast::<__m128i>());
                let b1 = _mm_loadu_si128(ptrs[r].add(16).cast::<__m128i>());
                let b2 = _mm_loadu_si128(ptrs[r].add(32).cast::<__m128i>());
                let b3 = _mm_loadu_si128(ptrs[r].add(48).cast::<__m128i>());
                w[0][r] = _mm_shuffle_epi8(lut, _mm_and_si128(b0, mask_0f));
                w[1][r] = _mm_shuffle_epi8(lut, _mm_and_si128(b1, mask_0f));
                w[2][r] = _mm_shuffle_epi8(lut, _mm_and_si128(b2, mask_0f));
                w[3][r] = _mm_shuffle_epi8(lut, _mm_and_si128(b3, mask_0f));
                w[4][r] = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<4>(b0), mask_0f));
                w[5][r] = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<4>(b1), mask_0f));
                w[6][r] = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<4>(b2), mask_0f));
                w[7][r] = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<4>(b3), mask_0f));
            }
            w
        }
    }

    /// Dots an already-unpacked 4-row × 128-element weight block against 2 activation columns,
    /// reusing each activation `(q, a)` load across all 4 rows and keeping all 8 `i32x4`
    /// accumulators in XMM registers with zero spilling.
    #[inline]
    #[target_feature(enable = "ssse3,sse4.1")]
    unsafe fn dot_wbuf4_2cols_sse41(
        w: &[[__m128i; 4]; 8],
        q0_ptr: *const i8,
        a0_ptr: *const u8,
        q1_ptr: *const i8,
        a1_ptr: *const u8,
        ones_16: __m128i,
    ) -> (__m128i, __m128i) {
        // SAFETY: SSSE3+SSE4.1 enabled; caller guarantees `q0_ptr`, `a0_ptr`, `q1_ptr`, `a1_ptr`
        // are readable for 128 bytes.
        unsafe {
            let mut c0 = [_mm_setzero_si128(); 4];
            let mut c1 = [_mm_setzero_si128(); 4];

            let q0 = _mm_loadu_si128(q0_ptr.cast::<__m128i>());
            let a0 = _mm_loadu_si128(a0_ptr.cast::<__m128i>());
            let q1 = _mm_loadu_si128(q1_ptr.cast::<__m128i>());
            let a1 = _mm_loadu_si128(a1_ptr.cast::<__m128i>());
            for r in 0..4usize {
                let wr = w[0][r];
                c0[r] = _mm_madd_epi16(_mm_maddubs_epi16(a0, _mm_sign_epi8(wr, q0)), ones_16);
                c1[r] = _mm_madd_epi16(_mm_maddubs_epi16(a1, _mm_sign_epi8(wr, q1)), ones_16);
            }

            for (step, wr_step) in w.iter().enumerate().skip(1) {
                let off = step * 16;
                let q0 = _mm_loadu_si128(q0_ptr.add(off).cast::<__m128i>());
                let a0 = _mm_loadu_si128(a0_ptr.add(off).cast::<__m128i>());
                let q1 = _mm_loadu_si128(q1_ptr.add(off).cast::<__m128i>());
                let a1 = _mm_loadu_si128(a1_ptr.add(off).cast::<__m128i>());
                for r in 0..4usize {
                    let wr = wr_step[r];
                    let t0 = _mm_madd_epi16(_mm_maddubs_epi16(a0, _mm_sign_epi8(wr, q0)), ones_16);
                    let t1 = _mm_madd_epi16(_mm_maddubs_epi16(a1, _mm_sign_epi8(wr, q1)), ones_16);
                    c0[r] = _mm_add_epi32(c0[r], t0);
                    c1[r] = _mm_add_epi32(c1[r], t1);
                }
            }

            (
                hsum4_epi32_sse(c0[0], c0[1], c0[2], c0[3]),
                hsum4_epi32_sse(c1[0], c1[1], c1[2], c1[3]),
            )
        }
    }

    /// Dots an already-unpacked 4-row × 128-element weight block against 1 activation column
    /// (odd-`M` tail), reusing each activation `(q, a)` load across all 4 rows.
    #[inline]
    #[target_feature(enable = "ssse3,sse4.1")]
    #[allow(clippy::many_single_char_names)]
    unsafe fn dot_wbuf4_1col_sse41(
        w: &[[__m128i; 4]; 8],
        q_ptr: *const i8,
        a_ptr: *const u8,
        ones_16: __m128i,
    ) -> __m128i {
        // SAFETY: SSSE3+SSE4.1 enabled; caller guarantees `q_ptr` and `a_ptr` readable for 128 bytes.
        unsafe {
            let mut c = [_mm_setzero_si128(); 4];
            let q0 = _mm_loadu_si128(q_ptr.cast::<__m128i>());
            let a0 = _mm_loadu_si128(a_ptr.cast::<__m128i>());
            for r in 0..4usize {
                c[r] = _mm_madd_epi16(_mm_maddubs_epi16(a0, _mm_sign_epi8(w[0][r], q0)), ones_16);
            }
            for (step, wr_step) in w.iter().enumerate().skip(1) {
                let off = step * 16;
                let q = _mm_loadu_si128(q_ptr.add(off).cast::<__m128i>());
                let a = _mm_loadu_si128(a_ptr.add(off).cast::<__m128i>());
                for r in 0..4usize {
                    let t =
                        _mm_madd_epi16(_mm_maddubs_epi16(a, _mm_sign_epi8(wr_step[r], q)), ones_16);
                    c[r] = _mm_add_epi32(c[r], t);
                }
            }
            hsum4_epi32_sse(c[0], c[1], c[2], c[3])
        }
    }

    /// Accumulates 4 rows of `i32` dot products for one column into `(acc_lo, acc_hi)` `__m128d`
    /// registers using pre-loaded `(nf_lo, nf_hi)` from `nf_tiled4` and the column's scale.
    #[inline]
    #[target_feature(enable = "ssse3,sse4.1")]
    unsafe fn accum_col4_pd_sse41(
        dots4: __m128i,
        nf_lo: __m128d,
        nf_hi: __m128d,
        scale: f32,
        acc_lo: &mut __m128d,
        acc_hi: &mut __m128d,
    ) {
        let s_pd = _mm_set1_pd(f64::from(scale));
        let d_lo = _mm_cvtepi32_pd(dots4);
        let d_hi = _mm_cvtepi32_pd(_mm_srli_si128::<8>(dots4));
        *acc_lo = _mm_add_pd(*acc_lo, _mm_mul_pd(_mm_mul_pd(d_lo, nf_lo), s_pd));
        *acc_hi = _mm_add_pd(*acc_hi, _mm_mul_pd(_mm_mul_pd(d_hi, nf_hi), s_pd));
    }

    /// Computes one 128-element CQ2 group dot product for 1 row × `m_batch` (`2..=8`) columns
    /// (lead/tail rows), unpacking each weight byte once.
    #[inline]
    #[target_feature(enable = "ssse3,sse4.1")]
    #[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
    unsafe fn cq2_group_row_batch_sse41(
        p_grp: *const u8,
        q_ptrs: &[*const i8; 8],
        a_ptrs: &[*const u8; 8],
        m_batch: usize,
        q_base: usize,
        lut: __m128i,
        mask_03: __m128i,
        ones_16: __m128i,
    ) -> [__m128i; 8] {
        // SAFETY: SSSE3+SSE4.1 enabled; caller guarantees `p_grp` readable for 32 bytes and
        // `q_ptrs[m] + q_base` / `a_ptrs[m] + q_base` readable for 128 bytes for `m in 0..m_batch`.
        unsafe {
            let mut d = [_mm_setzero_si128(); 8];
            for half in 0..2usize {
                let p = _mm_loadu_si128(p_grp.add(half * 16).cast::<__m128i>());
                let h_off = q_base + half * 16;

                let ws = [
                    (_mm_shuffle_epi8(lut, _mm_and_si128(p, mask_03)), h_off),
                    (
                        _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<2>(p), mask_03)),
                        h_off + 32,
                    ),
                    (
                        _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<4>(p), mask_03)),
                        h_off + 64,
                    ),
                    (
                        _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<6>(p), mask_03)),
                        h_off + 96,
                    ),
                ];
                for &(w, off) in &ws {
                    for m in 0..m_batch {
                        let q = _mm_loadu_si128(q_ptrs[m].add(off).cast::<__m128i>());
                        let a = _mm_loadu_si128(a_ptrs[m].add(off).cast::<__m128i>());
                        let t = _mm_madd_epi16(_mm_maddubs_epi16(a, _mm_sign_epi8(w, q)), ones_16);
                        d[m] = _mm_add_epi32(d[m], t);
                    }
                }
            }
            d
        }
    }

    /// Computes one 128-element CQ4 group dot product for 1 row × `m_batch` (`2..=8`) columns
    /// (lead/tail rows), unpacking each weight byte once.
    #[inline]
    #[target_feature(enable = "ssse3,sse4.1")]
    #[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
    unsafe fn cq4_group_row_batch_sse41(
        p_grp: *const u8,
        q_ptrs: &[*const i8; 8],
        a_ptrs: &[*const u8; 8],
        m_batch: usize,
        q_base: usize,
        lut: __m128i,
        mask_0f: __m128i,
        ones_16: __m128i,
    ) -> [__m128i; 8] {
        // SAFETY: SSSE3+SSE4.1 enabled; caller guarantees `p_grp` readable for 64 bytes and
        // `q_ptrs[m] + q_base` / `a_ptrs[m] + q_base` readable for 128 bytes for `m in 0..m_batch`.
        unsafe {
            let mut d = [_mm_setzero_si128(); 8];
            for chunk in 0..4usize {
                let p = _mm_loadu_si128(p_grp.add(chunk * 16).cast::<__m128i>());
                let c_off = q_base + chunk * 16;

                let w_ev = _mm_shuffle_epi8(lut, _mm_and_si128(p, mask_0f));
                for m in 0..m_batch {
                    let q = _mm_loadu_si128(q_ptrs[m].add(c_off).cast::<__m128i>());
                    let a = _mm_loadu_si128(a_ptrs[m].add(c_off).cast::<__m128i>());
                    let t = _mm_madd_epi16(_mm_maddubs_epi16(a, _mm_sign_epi8(w_ev, q)), ones_16);
                    d[m] = _mm_add_epi32(d[m], t);
                }

                let w_od = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<4>(p), mask_0f));
                for m in 0..m_batch {
                    let q = _mm_loadu_si128(q_ptrs[m].add(c_off + 64).cast::<__m128i>());
                    let a = _mm_loadu_si128(a_ptrs[m].add(c_off + 64).cast::<__m128i>());
                    let t = _mm_madd_epi16(_mm_maddubs_epi16(a, _mm_sign_epi8(w_od, q)), ones_16);
                    d[m] = _mm_add_epi32(d[m], t);
                }
            }
            d
        }
    }

    /// Accumulates 1 row × `m_batch` (`2..=8`) `i32x4` dot products into SIMD `__m128d` `acc[0..4]`
    /// (bit-exact with scalar `f64`).
    #[inline]
    #[target_feature(enable = "ssse3,sse4.1")]
    unsafe fn accum_row_batch_sse41(
        d: &[__m128i; 8],
        m_batch: usize,
        nf: f32,
        s_ptrs: &[*const f32; 8],
        gi: usize,
        acc: &mut [__m128d; 4],
    ) {
        // SAFETY: SSE2+SSSE3+SSE4.1 enabled; caller guarantees `s_ptrs[m] + gi` readable for `m < m_batch`.
        unsafe {
            let nf_pd = _mm_set1_pd(f64::from(nf));
            let mut m = 0usize;
            while m + 4 <= m_batch {
                let d03 = hsum4_epi32_sse(d[m], d[m + 1], d[m + 2], d[m + 3]);
                let p0 = _mm_cvtepi32_pd(d03);
                let p1 = _mm_cvtepi32_pd(_mm_srli_si128::<8>(d03));
                let s0 = _mm_setr_pd(
                    f64::from(*s_ptrs[m].add(gi)),
                    f64::from(*s_ptrs[m + 1].add(gi)),
                );
                let s1 = _mm_setr_pd(
                    f64::from(*s_ptrs[m + 2].add(gi)),
                    f64::from(*s_ptrs[m + 3].add(gi)),
                );
                acc[m / 2] = _mm_add_pd(acc[m / 2], _mm_mul_pd(_mm_mul_pd(p0, nf_pd), s0));
                acc[m / 2 + 1] = _mm_add_pd(acc[m / 2 + 1], _mm_mul_pd(_mm_mul_pd(p1, nf_pd), s1));
                m += 4;
            }
            if m + 2 <= m_batch {
                let d01 = hsum4_epi32_sse(d[m], d[m + 1], d[m], d[m + 1]);
                let p0 = _mm_cvtepi32_pd(d01);
                let s0 = _mm_setr_pd(
                    f64::from(*s_ptrs[m].add(gi)),
                    f64::from(*s_ptrs[m + 1].add(gi)),
                );
                acc[m / 2] = _mm_add_pd(acc[m / 2], _mm_mul_pd(_mm_mul_pd(p0, nf_pd), s0));
                m += 2;
            }
            if m < m_batch {
                let dm = hsum_epi32_sse(d[m]);
                let p0 = _mm_cvtepi32_pd(_mm_set1_epi32(dm));
                let s0 = _mm_setr_pd(f64::from(*s_ptrs[m].add(gi)), 0.0);
                acc[m / 2] = _mm_add_pd(acc[m / 2], _mm_mul_pd(_mm_mul_pd(p0, nf_pd), s0));
            }
        }
    }

    /// Stores `m_batch` (`2..=8`) accumulated `f64` sums from `acc` as `f32` into `out_ptrs[m][row_offset]`.
    #[inline]
    #[target_feature(enable = "ssse3,sse4.1")]
    unsafe fn store_acc_row_batch_sse41(
        acc: &[__m128d; 4],
        out_ptrs: &[*mut f32; 8],
        m_batch: usize,
        row_offset: usize,
    ) {
        // SAFETY: SSE2+SSSE3+SSE4.1 enabled; caller guarantees `out_ptrs[m] + row_offset` is writable.
        unsafe {
            let pairs = m_batch.div_ceil(2);
            for (p, &acc_p) in acc.iter().enumerate().take(pairs) {
                let m0 = p * 2;
                *out_ptrs[m0].add(row_offset) = _mm_cvtsd_f64(acc_p) as f32;
                if m0 + 1 < m_batch {
                    *out_ptrs[m0 + 1].add(row_offset) =
                        _mm_cvtsd_f64(_mm_unpackhi_pd(acc_p, acc_p)) as f32;
                }
            }
        }
    }

    /// Loads 4 row norm factors for group `gi` from `nf_tiled4` (when `use_tiled`) or strided `nf`,
    /// returning `(nf_r0_r1, nf_r2_r3)` as `__m128d` pairs.
    #[inline]
    #[target_feature(enable = "ssse3,sse4.1")]
    unsafe fn load_nf4_pd_sse41(
        nf_quad: *const f32,
        gi: usize,
        n_g: usize,
        use_tiled: bool,
    ) -> (__m128d, __m128d) {
        // SAFETY: SSE2+SSSE3+SSE4.1 enabled; caller guarantees `nf_quad` bounds for tiled/strided layout.
        unsafe {
            if use_tiled {
                let nf_f32 = _mm_loadu_ps(nf_quad.add(gi * 4));
                (
                    _mm_cvtps_pd(nf_f32),
                    _mm_cvtps_pd(_mm_movehl_ps(nf_f32, nf_f32)),
                )
            } else {
                (
                    _mm_setr_pd(
                        f64::from(*nf_quad.add(gi)),
                        f64::from(*nf_quad.add(n_g + gi)),
                    ),
                    _mm_setr_pd(
                        f64::from(*nf_quad.add(2 * n_g + gi)),
                        f64::from(*nf_quad.add(3 * n_g + gi)),
                    ),
                )
            }
        }
    }

    /// Fast SSSE3+SSE4.1 batched matmul core for `group_size == 128` across `2..=8` activations
    /// simultaneously: unpacks 4 rows of weights once per group into an L1-hot buffer, tiles
    /// columns in register-clean 4×2 passes (plus 4×1 odd tail when `FIXED_M == 0`) reusing each
    /// activation load across 4 rows, and accumulates scaled results directly in SIMD `__m128d`
    /// registers using `mat.nf_tiled4`.
    ///
    /// Instantiated only twice (`FIXED_M = 8` for the primary 8-column hot path and `FIXED_M = 0`
    /// for runtime `2..=7` tails) to combine peak `M = 8` throughput with compact code size.
    #[inline(never)]
    #[target_feature(enable = "ssse3,sse4.1")]
    #[allow(clippy::too_many_lines, clippy::many_single_char_names)]
    unsafe fn qmat_mat_slice_sse41_g128_batch<const FIXED_M: usize>(
        indices: &[u8],
        mat: &QMat,
        row_start: usize,
        row_count: usize,
        acts: &[&QuantizedActivation],
        outs: &mut [&mut [f32]],
    ) {
        let m_batch = if FIXED_M != 0 {
            assert_eq!(acts.len(), FIXED_M);
            FIXED_M
        } else {
            acts.len()
        };
        assert!((2..=8).contains(&m_batch));
        assert_eq!(outs.len(), m_batch);

        let n_g = mat.n_groups;
        let in_pad = n_g * 128;
        let row_bytes = mat.row_bytes;
        let row_end = row_start
            .checked_add(row_count)
            .expect("qmat_mat_slice row range overflow");
        assert!(row_end <= mat.rows);
        assert!(row_bytes >= n_g * ((128 * usize::from(mat.bits)) / 8));
        assert!(indices.len() >= row_end * row_bytes);
        assert!(mat.nf.len() >= row_end * n_g);
        for m in 0..m_batch {
            assert!(acts[m].has_deinterleaved_g128(in_pad));
            assert!(acts[m].scales.len() >= n_g);
            assert!(outs[m].len() >= row_count);
        }

        let use_tiled = mat.nf_tiled4.len() >= (row_end / 4) * n_g * 4;
        let lead = if use_tiled {
            ((4 - (row_start % 4)) % 4).min(row_count)
        } else {
            0
        };

        // SAFETY: SSSE3+SSE4.1 enabled; all pointer bounds verified above.
        unsafe {
            let lut = _mm_loadu_si128(mat.table.as_ptr().cast::<__m128i>());
            let ones_16 = _mm_set1_epi16(1);

            let idx_base = indices.as_ptr();
            let nf_base = mat.nf.as_ptr();
            let nf_tiled_base = mat.nf_tiled4.as_ptr();

            let mut s_ptrs = [std::ptr::null::<f32>(); 8];
            let mut out_ptrs = [std::ptr::null_mut::<f32>(); 8];
            for m in 0..m_batch {
                s_ptrs[m] = acts[m].scales.as_ptr();
                out_ptrs[m] = outs[m].as_mut_ptr();
            }

            match mat.bits {
                2 => {
                    let mut q_ptrs = [std::ptr::null::<i8>(); 8];
                    let mut a_ptrs = [std::ptr::null::<u8>(); 8];
                    for m in 0..m_batch {
                        q_ptrs[m] = acts[m].q_cq2.as_ptr();
                        a_ptrs[m] = acts[m].abs_q_cq2.as_ptr();
                    }
                    let mask_03 = _mm_set1_epi8(0x03);
                    let mut local_r = 0usize;

                    // Lead rows (0..3) to align `row_start + local_r` to a 4-row `nf_tiled4` boundary.
                    while local_r < lead {
                        let r = row_start + local_r;
                        let p_row = idx_base.add(r * row_bytes);
                        let nf_row = nf_base.add(r * n_g);
                        let mut acc = [_mm_setzero_pd(); 4];

                        for gi in 0..n_g {
                            let d = cq2_group_row_batch_sse41(
                                p_row.add(gi * 32),
                                &q_ptrs,
                                &a_ptrs,
                                m_batch,
                                gi * 128,
                                lut,
                                mask_03,
                                ones_16,
                            );
                            accum_row_batch_sse41(
                                &d,
                                m_batch,
                                *nf_row.add(gi),
                                &s_ptrs,
                                gi,
                                &mut acc,
                            );
                        }
                        store_acc_row_batch_sse41(&acc, &out_ptrs, m_batch, local_r);
                        local_r += 1;
                    }

                    // Primary 4-row × M-col tiled loop: unpacks 4 rows once per group and runs
                    // register-clean 4×2 passes (plus 4×1 odd tail) reusing `nf_tiled4`.
                    while local_r + 4 <= row_count {
                        let r0 = row_start + local_r;
                        let p0 = idx_base.add(r0 * row_bytes);
                        let p1 = p0.add(row_bytes);
                        let p2 = p1.add(row_bytes);
                        let p3 = p2.add(row_bytes);
                        let nf_quad = if use_tiled {
                            nf_tiled_base.add((r0 / 4) * n_g * 4)
                        } else {
                            nf_base.add(r0 * n_g)
                        };

                        let mut acc_lo = [_mm_setzero_pd(); 8];
                        let mut acc_hi = [_mm_setzero_pd(); 8];

                        for gi in 0..n_g {
                            let off = gi * 32;
                            let q_base = gi * 128;
                            let w = unpack_cq2_group4_sse41(
                                p0.add(off),
                                p1.add(off),
                                p2.add(off),
                                p3.add(off),
                                lut,
                                mask_03,
                            );
                            let (nf_lo, nf_hi) = load_nf4_pd_sse41(nf_quad, gi, n_g, use_tiled);

                            let mut m = 0usize;
                            while m + 2 <= m_batch {
                                let (d0, d1) = dot_wbuf4_2cols_sse41(
                                    &w,
                                    q_ptrs[m].add(q_base),
                                    a_ptrs[m].add(q_base),
                                    q_ptrs[m + 1].add(q_base),
                                    a_ptrs[m + 1].add(q_base),
                                    ones_16,
                                );
                                accum_col4_pd_sse41(
                                    d0,
                                    nf_lo,
                                    nf_hi,
                                    *s_ptrs[m].add(gi),
                                    &mut acc_lo[m],
                                    &mut acc_hi[m],
                                );
                                accum_col4_pd_sse41(
                                    d1,
                                    nf_lo,
                                    nf_hi,
                                    *s_ptrs[m + 1].add(gi),
                                    &mut acc_lo[m + 1],
                                    &mut acc_hi[m + 1],
                                );
                                m += 2;
                            }
                            if m < m_batch {
                                let d0 = dot_wbuf4_1col_sse41(
                                    &w,
                                    q_ptrs[m].add(q_base),
                                    a_ptrs[m].add(q_base),
                                    ones_16,
                                );
                                accum_col4_pd_sse41(
                                    d0,
                                    nf_lo,
                                    nf_hi,
                                    *s_ptrs[m].add(gi),
                                    &mut acc_lo[m],
                                    &mut acc_hi[m],
                                );
                            }
                        }

                        for m in 0..m_batch {
                            let dst = out_ptrs[m].add(local_r);
                            *dst = _mm_cvtsd_f64(acc_lo[m]) as f32;
                            *dst.add(1) =
                                _mm_cvtsd_f64(_mm_unpackhi_pd(acc_lo[m], acc_lo[m])) as f32;
                            *dst.add(2) = _mm_cvtsd_f64(acc_hi[m]) as f32;
                            *dst.add(3) =
                                _mm_cvtsd_f64(_mm_unpackhi_pd(acc_hi[m], acc_hi[m])) as f32;
                        }
                        local_r += 4;
                    }

                    // Tail rows (0..3).
                    while local_r < row_count {
                        let r = row_start + local_r;
                        let p_row = idx_base.add(r * row_bytes);
                        let nf_row = nf_base.add(r * n_g);
                        let mut acc = [_mm_setzero_pd(); 4];

                        for gi in 0..n_g {
                            let d = cq2_group_row_batch_sse41(
                                p_row.add(gi * 32),
                                &q_ptrs,
                                &a_ptrs,
                                m_batch,
                                gi * 128,
                                lut,
                                mask_03,
                                ones_16,
                            );
                            accum_row_batch_sse41(
                                &d,
                                m_batch,
                                *nf_row.add(gi),
                                &s_ptrs,
                                gi,
                                &mut acc,
                            );
                        }
                        store_acc_row_batch_sse41(&acc, &out_ptrs, m_batch, local_r);
                        local_r += 1;
                    }
                }
                4 => {
                    let mut q_ptrs = [std::ptr::null::<i8>(); 8];
                    let mut a_ptrs = [std::ptr::null::<u8>(); 8];
                    for m in 0..m_batch {
                        q_ptrs[m] = acts[m].q_cq4.as_ptr();
                        a_ptrs[m] = acts[m].abs_q_cq4.as_ptr();
                    }
                    let mask_0f = _mm_set1_epi8(0x0F);
                    let mut local_r = 0usize;

                    // Lead rows (0..3) to align `row_start + local_r` to a 4-row `nf_tiled4` boundary.
                    while local_r < lead {
                        let r = row_start + local_r;
                        let p_row = idx_base.add(r * row_bytes);
                        let nf_row = nf_base.add(r * n_g);
                        let mut acc = [_mm_setzero_pd(); 4];

                        for gi in 0..n_g {
                            let d = cq4_group_row_batch_sse41(
                                p_row.add(gi * 64),
                                &q_ptrs,
                                &a_ptrs,
                                m_batch,
                                gi * 128,
                                lut,
                                mask_0f,
                                ones_16,
                            );
                            accum_row_batch_sse41(
                                &d,
                                m_batch,
                                *nf_row.add(gi),
                                &s_ptrs,
                                gi,
                                &mut acc,
                            );
                        }
                        store_acc_row_batch_sse41(&acc, &out_ptrs, m_batch, local_r);
                        local_r += 1;
                    }

                    // Primary 4-row × M-col tiled loop.
                    while local_r + 4 <= row_count {
                        let r0 = row_start + local_r;
                        let p0 = idx_base.add(r0 * row_bytes);
                        let p1 = p0.add(row_bytes);
                        let p2 = p1.add(row_bytes);
                        let p3 = p2.add(row_bytes);
                        let nf_quad = if use_tiled {
                            nf_tiled_base.add((r0 / 4) * n_g * 4)
                        } else {
                            nf_base.add(r0 * n_g)
                        };

                        let mut acc_lo = [_mm_setzero_pd(); 8];
                        let mut acc_hi = [_mm_setzero_pd(); 8];

                        for gi in 0..n_g {
                            let off = gi * 64;
                            let q_base = gi * 128;
                            let w = unpack_cq4_group4_sse41(
                                p0.add(off),
                                p1.add(off),
                                p2.add(off),
                                p3.add(off),
                                lut,
                                mask_0f,
                            );
                            let (nf_lo, nf_hi) = load_nf4_pd_sse41(nf_quad, gi, n_g, use_tiled);

                            let mut m = 0usize;
                            while m + 2 <= m_batch {
                                let (d0, d1) = dot_wbuf4_2cols_sse41(
                                    &w,
                                    q_ptrs[m].add(q_base),
                                    a_ptrs[m].add(q_base),
                                    q_ptrs[m + 1].add(q_base),
                                    a_ptrs[m + 1].add(q_base),
                                    ones_16,
                                );
                                accum_col4_pd_sse41(
                                    d0,
                                    nf_lo,
                                    nf_hi,
                                    *s_ptrs[m].add(gi),
                                    &mut acc_lo[m],
                                    &mut acc_hi[m],
                                );
                                accum_col4_pd_sse41(
                                    d1,
                                    nf_lo,
                                    nf_hi,
                                    *s_ptrs[m + 1].add(gi),
                                    &mut acc_lo[m + 1],
                                    &mut acc_hi[m + 1],
                                );
                                m += 2;
                            }
                            if m < m_batch {
                                let d0 = dot_wbuf4_1col_sse41(
                                    &w,
                                    q_ptrs[m].add(q_base),
                                    a_ptrs[m].add(q_base),
                                    ones_16,
                                );
                                accum_col4_pd_sse41(
                                    d0,
                                    nf_lo,
                                    nf_hi,
                                    *s_ptrs[m].add(gi),
                                    &mut acc_lo[m],
                                    &mut acc_hi[m],
                                );
                            }
                        }

                        for m in 0..m_batch {
                            let dst = out_ptrs[m].add(local_r);
                            *dst = _mm_cvtsd_f64(acc_lo[m]) as f32;
                            *dst.add(1) =
                                _mm_cvtsd_f64(_mm_unpackhi_pd(acc_lo[m], acc_lo[m])) as f32;
                            *dst.add(2) = _mm_cvtsd_f64(acc_hi[m]) as f32;
                            *dst.add(3) =
                                _mm_cvtsd_f64(_mm_unpackhi_pd(acc_hi[m], acc_hi[m])) as f32;
                        }
                        local_r += 4;
                    }

                    // Tail rows (0..3).
                    while local_r < row_count {
                        let r = row_start + local_r;
                        let p_row = idx_base.add(r * row_bytes);
                        let nf_row = nf_base.add(r * n_g);
                        let mut acc = [_mm_setzero_pd(); 4];

                        for gi in 0..n_g {
                            let d = cq4_group_row_batch_sse41(
                                p_row.add(gi * 64),
                                &q_ptrs,
                                &a_ptrs,
                                m_batch,
                                gi * 128,
                                lut,
                                mask_0f,
                                ones_16,
                            );
                            accum_row_batch_sse41(
                                &d,
                                m_batch,
                                *nf_row.add(gi),
                                &s_ptrs,
                                gi,
                                &mut acc,
                            );
                        }
                        store_acc_row_batch_sse41(&acc, &out_ptrs, m_batch, local_r);
                        local_r += 1;
                    }
                }
                other => unreachable!("unsupported CQ bit width {other}"),
            }
        }
    }

    #[target_feature(enable = "ssse3,sse4.1")]
    pub unsafe fn qmat_mat_slice_sse41(
        mmap: &[u8],
        mat: &QMat,
        row_start: usize,
        row_count: usize,
        acts: &[&QuantizedActivation],
        outs: &mut [&mut [f32]],
    ) {
        let m_total = acts.len();
        assert_eq!(m_total, outs.len());
        if m_total == 0 || row_count == 0 {
            return;
        }
        // SAFETY: SSSE3+SSE4.1 enabled by this function's `#[target_feature]`.
        unsafe {
            if m_total == 1 {
                qmat_vec_slice_sse41(mmap, mat, row_start, row_count, acts[0], outs[0]);
                return;
            }

            let in_pad = mat.n_groups * 128;
            if mat.group_size == 128
                && !mat.table.contains(&i8::MIN)
                && acts.iter().all(|a| a.has_deinterleaved_g128(in_pad))
            {
                let indices = mat.indices(mmap);
                let mut offset = 0usize;
                while offset < m_total {
                    let rem = m_total - offset;
                    if rem == 1 {
                        qmat_vec_slice_sse41_g128_fast(
                            indices,
                            mat,
                            row_start,
                            row_count,
                            acts[offset],
                            outs[offset],
                        );
                        offset += 1;
                    } else if rem >= 8 {
                        qmat_mat_slice_sse41_g128_batch::<8>(
                            indices,
                            mat,
                            row_start,
                            row_count,
                            &acts[offset..offset + 8],
                            &mut outs[offset..offset + 8],
                        );
                        offset += 8;
                    } else {
                        qmat_mat_slice_sse41_g128_batch::<0>(
                            indices,
                            mat,
                            row_start,
                            row_count,
                            &acts[offset..offset + rem],
                            &mut outs[offset..offset + rem],
                        );
                        offset += rem;
                    }
                }
                return;
            }

            for (act, out) in acts.iter().zip(outs.iter_mut()) {
                qmat_vec_slice_sse41(mmap, mat, row_start, row_count, act, out);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
        let len = a.len().min(b.len());
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        // SAFETY: AVX2+FMA enabled; loop bounds guarantee valid reads for `len` elements.
        unsafe {
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut i = 0usize;

            while i + 16 <= len {
                acc0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(a_ptr.add(i)),
                    _mm256_loadu_ps(b_ptr.add(i)),
                    acc0,
                );
                acc1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(a_ptr.add(i + 8)),
                    _mm256_loadu_ps(b_ptr.add(i + 8)),
                    acc1,
                );
                i += 16;
            }

            if i + 8 <= len {
                acc0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(a_ptr.add(i)),
                    _mm256_loadu_ps(b_ptr.add(i)),
                    acc0,
                );
                i += 8;
            }

            let sum0 = _mm_add_ps(
                _mm256_castps256_ps128(acc0),
                _mm256_extractf128_ps::<1>(acc0),
            );
            let sum1 = _mm_add_ps(
                _mm256_castps256_ps128(acc1),
                _mm256_extractf128_ps::<1>(acc1),
            );
            let mut sum = hsum_ps_sse(_mm_add_ps(sum0, sum1));
            while i < len {
                sum += *a_ptr.add(i) * *b_ptr.add(i);
                i += 1;
            }
            sum
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub unsafe fn dot_f32_sse41(a: &[f32], b: &[f32]) -> f32 {
        let len = a.len().min(b.len());
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        // SAFETY: SSE4.1 enabled; loop bounds guarantee valid reads for `len` elements.
        unsafe {
            let mut acc0 = _mm_setzero_ps();
            let mut acc1 = _mm_setzero_ps();
            let mut acc2 = _mm_setzero_ps();
            let mut acc3 = _mm_setzero_ps();
            let mut i = 0usize;

            while i + 16 <= len {
                acc0 = _mm_add_ps(
                    acc0,
                    _mm_mul_ps(_mm_loadu_ps(a_ptr.add(i)), _mm_loadu_ps(b_ptr.add(i))),
                );
                acc1 = _mm_add_ps(
                    acc1,
                    _mm_mul_ps(
                        _mm_loadu_ps(a_ptr.add(i + 4)),
                        _mm_loadu_ps(b_ptr.add(i + 4)),
                    ),
                );
                acc2 = _mm_add_ps(
                    acc2,
                    _mm_mul_ps(
                        _mm_loadu_ps(a_ptr.add(i + 8)),
                        _mm_loadu_ps(b_ptr.add(i + 8)),
                    ),
                );
                acc3 = _mm_add_ps(
                    acc3,
                    _mm_mul_ps(
                        _mm_loadu_ps(a_ptr.add(i + 12)),
                        _mm_loadu_ps(b_ptr.add(i + 12)),
                    ),
                );
                i += 16;
            }

            let mut acc = _mm_add_ps(_mm_add_ps(acc0, acc1), _mm_add_ps(acc2, acc3));
            while i + 4 <= len {
                acc = _mm_add_ps(
                    acc,
                    _mm_mul_ps(_mm_loadu_ps(a_ptr.add(i)), _mm_loadu_ps(b_ptr.add(i))),
                );
                i += 4;
            }

            let mut sum = hsum_ps_sse(acc);
            while i < len {
                sum += *a_ptr.add(i) * *b_ptr.add(i);
                i += 1;
            }
            sum
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn fwht_avx2(data: &mut [f32]) {
        let len_total = data.len();
        if len_total < 8 {
            fwht_scalar(data);
            return;
        }
        let ptr = data.as_mut_ptr();

        // SAFETY: AVX2 enabled; `len_total` is a power of two >= 8, so all 8-float accesses are in-bounds.
        unsafe {
            // Fused in-register butterfly stages for half = 1, 2, 4.
            let sign_odd = _mm256_setr_ps(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0);
            let sign_hi = _mm256_setr_ps(0.0, 0.0, -0.0, -0.0, 0.0, 0.0, -0.0, -0.0);
            let mut base = 0usize;
            while base < len_total {
                let mut v = _mm256_loadu_ps(ptr.add(base));
                // half = 1
                let evens = _mm256_moveldup_ps(v);
                let odds = _mm256_movehdup_ps(v);
                v = _mm256_add_ps(evens, _mm256_xor_ps(odds, sign_odd));
                // half = 2
                let lo2 = _mm256_permute_ps::<0x44>(v);
                let hi2 = _mm256_permute_ps::<0xEE>(v);
                v = _mm256_add_ps(lo2, _mm256_xor_ps(hi2, sign_hi));
                // half = 4
                let lo4 = _mm256_castps256_ps128(v);
                let hi4 = _mm256_extractf128_ps::<1>(v);
                let sum4 = _mm_add_ps(lo4, hi4);
                let diff4 = _mm_sub_ps(lo4, hi4);
                v = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(sum4), diff4);
                _mm256_storeu_ps(ptr.add(base), v);
                base += 8;
            }

            let mut half = 8usize;
            while half < len_total {
                let step = half * 2;
                let mut b = 0usize;
                while b < len_total {
                    let mut offset = b;
                    let end = b + half;
                    while offset < end {
                        let lhs = _mm256_loadu_ps(ptr.add(offset));
                        let rhs = _mm256_loadu_ps(ptr.add(offset + half));
                        _mm256_storeu_ps(ptr.add(offset), _mm256_add_ps(lhs, rhs));
                        _mm256_storeu_ps(ptr.add(offset + half), _mm256_sub_ps(lhs, rhs));
                        offset += 8;
                    }
                    b += step;
                }
                half = step;
            }
        }
    }

    #[target_feature(enable = "ssse3,sse4.1")]
    pub unsafe fn fwht_sse41(data: &mut [f32]) {
        let len_total = data.len();
        if len_total < 8 {
            fwht_scalar(data);
            return;
        }
        let ptr = data.as_mut_ptr();

        // SAFETY: SSSE3+SSE4.1 enabled; `len_total` is a power of two >= 8.
        unsafe {
            // Fused in-register butterfly stages for half = 1, 2, 4.
            let sign_odd = _mm_setr_ps(0.0, -0.0, 0.0, -0.0);
            let sign_hi = _mm_setr_ps(0.0, 0.0, -0.0, -0.0);
            let mut base = 0usize;
            while base < len_total {
                let mut v0 = _mm_loadu_ps(ptr.add(base));
                let mut v1 = _mm_loadu_ps(ptr.add(base + 4));

                // half = 1
                v0 = _mm_add_ps(
                    _mm_moveldup_ps(v0),
                    _mm_xor_ps(_mm_movehdup_ps(v0), sign_odd),
                );
                v1 = _mm_add_ps(
                    _mm_moveldup_ps(v1),
                    _mm_xor_ps(_mm_movehdup_ps(v1), sign_odd),
                );

                // half = 2
                v0 = _mm_add_ps(
                    _mm_movelh_ps(v0, v0),
                    _mm_xor_ps(_mm_movehl_ps(v0, v0), sign_hi),
                );
                v1 = _mm_add_ps(
                    _mm_movelh_ps(v1, v1),
                    _mm_xor_ps(_mm_movehl_ps(v1, v1), sign_hi),
                );

                // half = 4
                _mm_storeu_ps(ptr.add(base), _mm_add_ps(v0, v1));
                _mm_storeu_ps(ptr.add(base + 4), _mm_sub_ps(v0, v1));
                base += 8;
            }

            let mut half = 8usize;
            while half < len_total {
                let step = half * 2;
                let mut b = 0usize;
                while b < len_total {
                    let mut offset = b;
                    let end = b + half;
                    while offset < end {
                        let lhs = _mm_loadu_ps(ptr.add(offset));
                        let rhs = _mm_loadu_ps(ptr.add(offset + half));
                        _mm_storeu_ps(ptr.add(offset), _mm_add_ps(lhs, rhs));
                        _mm_storeu_ps(ptr.add(offset + half), _mm_sub_ps(lhs, rhs));
                        offset += 4;
                    }
                    b += step;
                }
                half = step;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn kron_16x32_avx2_fma(
        z: &[f32; 512],
        a: &[f32],
        b: &[f32],
        tmp: &mut [f32; 512],
        out: &mut [f32; 512],
    ) {
        assert!(a.len() >= 256);
        assert!(b.len() >= 1024);

        let b_ptr = b.as_ptr();
        let tmp_ptr = tmp.as_mut_ptr();
        let out_ptr = out.as_mut_ptr();

        // SAFETY: AVX2+FMA enabled; slice lengths verified above (z/tmp/out = 512, a >= 256, b >= 1024).
        unsafe {
            // Step 1: tmp[i, 0..32] = sum_{j=0..32} z[i, j] * B[j, 0..32]
            for i in 0..16 {
                let mut t0 = _mm256_setzero_ps();
                let mut t1 = _mm256_setzero_ps();
                let mut t2 = _mm256_setzero_ps();
                let mut t3 = _mm256_setzero_ps();
                let z_base = i * 32;
                for j in 0..32 {
                    let zv = _mm256_set1_ps(z[z_base + j]);
                    let bp = b_ptr.add(j * 32);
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

            // Step 2: out[k, 0..32] = sum_{i=0..16} A[i, k] * tmp[i, 0..32]
            for k in 0..16 {
                let mut o0 = _mm256_setzero_ps();
                let mut o1 = _mm256_setzero_ps();
                let mut o2 = _mm256_setzero_ps();
                let mut o3 = _mm256_setzero_ps();
                for i in 0..16 {
                    let av = _mm256_set1_ps(a[i * 16 + k]);
                    let tp = tmp_ptr.add(i * 32);
                    o0 = _mm256_fmadd_ps(av, _mm256_loadu_ps(tp), o0);
                    o1 = _mm256_fmadd_ps(av, _mm256_loadu_ps(tp.add(8)), o1);
                    o2 = _mm256_fmadd_ps(av, _mm256_loadu_ps(tp.add(16)), o2);
                    o3 = _mm256_fmadd_ps(av, _mm256_loadu_ps(tp.add(24)), o3);
                }
                let op = out_ptr.add(k * 32);
                _mm256_storeu_ps(op, o0);
                _mm256_storeu_ps(op.add(8), o1);
                _mm256_storeu_ps(op.add(16), o2);
                _mm256_storeu_ps(op.add(24), o3);
            }
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub unsafe fn kron_16x32_sse41(
        z: &[f32; 512],
        a: &[f32],
        b: &[f32],
        tmp: &mut [f32; 512],
        out: &mut [f32; 512],
    ) {
        assert!(a.len() >= 256);
        assert!(b.len() >= 1024);

        let b_ptr = b.as_ptr();
        let tmp_ptr = tmp.as_mut_ptr();
        let out_ptr = out.as_mut_ptr();

        // SAFETY: SSE4.1 enabled; slice lengths verified above (z/tmp/out = 512, a >= 256, b >= 1024).
        unsafe {
            // Step 1: tmp[i, 0..32] = sum_{j=0..32} z[i, j] * B[j, 0..32]
            // Keep all 32 floats in 8 XMM registers (zero spills).
            for i in 0..16 {
                let mut t0 = _mm_setzero_ps();
                let mut t1 = _mm_setzero_ps();
                let mut t2 = _mm_setzero_ps();
                let mut t3 = _mm_setzero_ps();
                let mut t4 = _mm_setzero_ps();
                let mut t5 = _mm_setzero_ps();
                let mut t6 = _mm_setzero_ps();
                let mut t7 = _mm_setzero_ps();
                let z_base = i * 32;
                for j in 0..32 {
                    let zv = _mm_set1_ps(z[z_base + j]);
                    let bp = b_ptr.add(j * 32);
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

            // Step 2: out[k, 0..32] = sum_{i=0..16} A[i, k] * tmp[i, 0..32]
            for k in 0..16 {
                let mut o0 = _mm_setzero_ps();
                let mut o1 = _mm_setzero_ps();
                let mut o2 = _mm_setzero_ps();
                let mut o3 = _mm_setzero_ps();
                let mut o4 = _mm_setzero_ps();
                let mut o5 = _mm_setzero_ps();
                let mut o6 = _mm_setzero_ps();
                let mut o7 = _mm_setzero_ps();
                for i in 0..16 {
                    let av = _mm_set1_ps(a[i * 16 + k]);
                    let tp = tmp_ptr.add(i * 32);
                    o0 = _mm_add_ps(o0, _mm_mul_ps(av, _mm_loadu_ps(tp)));
                    o1 = _mm_add_ps(o1, _mm_mul_ps(av, _mm_loadu_ps(tp.add(4))));
                    o2 = _mm_add_ps(o2, _mm_mul_ps(av, _mm_loadu_ps(tp.add(8))));
                    o3 = _mm_add_ps(o3, _mm_mul_ps(av, _mm_loadu_ps(tp.add(12))));
                    o4 = _mm_add_ps(o4, _mm_mul_ps(av, _mm_loadu_ps(tp.add(16))));
                    o5 = _mm_add_ps(o5, _mm_mul_ps(av, _mm_loadu_ps(tp.add(20))));
                    o6 = _mm_add_ps(o6, _mm_mul_ps(av, _mm_loadu_ps(tp.add(24))));
                    o7 = _mm_add_ps(o7, _mm_mul_ps(av, _mm_loadu_ps(tp.add(28))));
                }
                let op = out_ptr.add(k * 32);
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

    #[target_feature(enable = "avx2")]
    pub unsafe fn quantize_rotated_group_avx2(
        tmp: &mut [f32],
        inv_sqrt_g: f32,
        q_dst: &mut [i8],
    ) -> f32 {
        let len = tmp.len();
        assert_eq!(len, q_dst.len());
        let t_ptr = tmp.as_mut_ptr();
        let q_ptr = q_dst.as_mut_ptr();

        // SAFETY: AVX2 enabled; `tmp` and `q_dst` have equal length `len`.
        unsafe {
            let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MAX));
            let sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MIN));
            let inv_sqrt_v = _mm256_set1_ps(inv_sqrt_g);
            let mut mx_v = _mm256_setzero_ps();

            let mut i = 0usize;
            while i + 8 <= len {
                let v = _mm256_mul_ps(_mm256_loadu_ps(t_ptr.add(i)), inv_sqrt_v);
                _mm256_storeu_ps(t_ptr.add(i), v);
                mx_v = _mm256_max_ps(mx_v, _mm256_and_ps(v, abs_mask));
                i += 8;
            }

            let hi128 = _mm256_extractf128_ps::<1>(mx_v);
            let mut mx128 = _mm_max_ps(_mm256_castps256_ps128(mx_v), hi128);
            mx128 = _mm_max_ps(mx128, _mm_shuffle_ps::<0x4E>(mx128, mx128));
            mx128 = _mm_max_ps(mx128, _mm_shuffle_ps::<0xB1>(mx128, mx128));
            let mut mx = _mm_cvtss_f32(mx128);

            while i < len {
                let v = *t_ptr.add(i) * inv_sqrt_g;
                *t_ptr.add(i) = v;
                let av = v.abs();
                if av > mx {
                    mx = av;
                }
                i += 1;
            }

            let scale = if mx > 0.0 { mx / 127.0 } else { 1.0 };
            let inv_scale = 1.0 / scale;
            let inv_scale_v = _mm256_set1_ps(inv_scale);
            let half = _mm256_set1_ps(0.5);
            let clamp_lo = _mm256_set1_ps(-127.0);
            let clamp_hi = _mm256_set1_ps(127.0);
            let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

            let mut j = 0usize;
            while j + 32 <= len {
                let y0 = _mm256_mul_ps(_mm256_loadu_ps(t_ptr.add(j)), inv_scale_v);
                let y1 = _mm256_mul_ps(_mm256_loadu_ps(t_ptr.add(j + 8)), inv_scale_v);
                let y2 = _mm256_mul_ps(_mm256_loadu_ps(t_ptr.add(j + 16)), inv_scale_v);
                let y3 = _mm256_mul_ps(_mm256_loadu_ps(t_ptr.add(j + 24)), inv_scale_v);

                let r0 = _mm256_or_ps(
                    _mm256_floor_ps(_mm256_add_ps(_mm256_and_ps(y0, abs_mask), half)),
                    _mm256_and_ps(y0, sign_mask),
                );
                let r1 = _mm256_or_ps(
                    _mm256_floor_ps(_mm256_add_ps(_mm256_and_ps(y1, abs_mask), half)),
                    _mm256_and_ps(y1, sign_mask),
                );
                let r2 = _mm256_or_ps(
                    _mm256_floor_ps(_mm256_add_ps(_mm256_and_ps(y2, abs_mask), half)),
                    _mm256_and_ps(y2, sign_mask),
                );
                let r3 = _mm256_or_ps(
                    _mm256_floor_ps(_mm256_add_ps(_mm256_and_ps(y3, abs_mask), half)),
                    _mm256_and_ps(y3, sign_mask),
                );

                let i0 = _mm256_cvttps_epi32(_mm256_max_ps(clamp_lo, _mm256_min_ps(clamp_hi, r0)));
                let i1 = _mm256_cvttps_epi32(_mm256_max_ps(clamp_lo, _mm256_min_ps(clamp_hi, r1)));
                let i2 = _mm256_cvttps_epi32(_mm256_max_ps(clamp_lo, _mm256_min_ps(clamp_hi, r2)));
                let i3 = _mm256_cvttps_epi32(_mm256_max_ps(clamp_lo, _mm256_min_ps(clamp_hi, r3)));

                let p01 = _mm256_packs_epi32(i0, i1);
                let p23 = _mm256_packs_epi32(i2, i3);
                let packed = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm);
                _mm256_storeu_si256(q_ptr.add(j).cast::<__m256i>(), packed);
                j += 32;
            }

            while j < len {
                *q_ptr.add(j) =
                    round_away_from_zero(*t_ptr.add(j) * inv_scale).clamp(-127.0, 127.0) as i8;
                j += 1;
            }

            scale
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub unsafe fn quantize_rotated_group_sse41(
        tmp: &mut [f32],
        inv_sqrt_g: f32,
        q_dst: &mut [i8],
    ) -> f32 {
        let len = tmp.len();
        assert_eq!(len, q_dst.len());
        let t_ptr = tmp.as_mut_ptr();
        let q_ptr = q_dst.as_mut_ptr();

        // SAFETY: SSE4.1 enabled; `tmp` and `q_dst` have equal length `len`.
        unsafe {
            let abs_mask = _mm_castsi128_ps(_mm_set1_epi32(i32::MAX));
            let sign_mask = _mm_castsi128_ps(_mm_set1_epi32(i32::MIN));
            let inv_sqrt_v = _mm_set1_ps(inv_sqrt_g);
            let mut mx_v = _mm_setzero_ps();

            let mut i = 0usize;
            while i + 4 <= len {
                let v = _mm_mul_ps(_mm_loadu_ps(t_ptr.add(i)), inv_sqrt_v);
                _mm_storeu_ps(t_ptr.add(i), v);
                mx_v = _mm_max_ps(mx_v, _mm_and_ps(v, abs_mask));
                i += 4;
            }

            let mut mx128 = _mm_max_ps(mx_v, _mm_shuffle_ps::<0x4E>(mx_v, mx_v));
            mx128 = _mm_max_ps(mx128, _mm_shuffle_ps::<0xB1>(mx128, mx128));
            let mut mx = _mm_cvtss_f32(mx128);

            while i < len {
                let v = *t_ptr.add(i) * inv_sqrt_g;
                *t_ptr.add(i) = v;
                let av = v.abs();
                if av > mx {
                    mx = av;
                }
                i += 1;
            }

            let scale = if mx > 0.0 { mx / 127.0 } else { 1.0 };
            let inv_scale = 1.0 / scale;
            let inv_scale_v = _mm_set1_ps(inv_scale);
            let half = _mm_set1_ps(0.5);
            let clamp_lo = _mm_set1_ps(-127.0);
            let clamp_hi = _mm_set1_ps(127.0);

            let mut j = 0usize;
            while j + 16 <= len {
                let y0 = _mm_mul_ps(_mm_loadu_ps(t_ptr.add(j)), inv_scale_v);
                let y1 = _mm_mul_ps(_mm_loadu_ps(t_ptr.add(j + 4)), inv_scale_v);
                let y2 = _mm_mul_ps(_mm_loadu_ps(t_ptr.add(j + 8)), inv_scale_v);
                let y3 = _mm_mul_ps(_mm_loadu_ps(t_ptr.add(j + 12)), inv_scale_v);

                let r0 = _mm_or_ps(
                    _mm_floor_ps(_mm_add_ps(_mm_and_ps(y0, abs_mask), half)),
                    _mm_and_ps(y0, sign_mask),
                );
                let r1 = _mm_or_ps(
                    _mm_floor_ps(_mm_add_ps(_mm_and_ps(y1, abs_mask), half)),
                    _mm_and_ps(y1, sign_mask),
                );
                let r2 = _mm_or_ps(
                    _mm_floor_ps(_mm_add_ps(_mm_and_ps(y2, abs_mask), half)),
                    _mm_and_ps(y2, sign_mask),
                );
                let r3 = _mm_or_ps(
                    _mm_floor_ps(_mm_add_ps(_mm_and_ps(y3, abs_mask), half)),
                    _mm_and_ps(y3, sign_mask),
                );

                let i0 = _mm_cvttps_epi32(_mm_max_ps(clamp_lo, _mm_min_ps(clamp_hi, r0)));
                let i1 = _mm_cvttps_epi32(_mm_max_ps(clamp_lo, _mm_min_ps(clamp_hi, r1)));
                let i2 = _mm_cvttps_epi32(_mm_max_ps(clamp_lo, _mm_min_ps(clamp_hi, r2)));
                let i3 = _mm_cvttps_epi32(_mm_max_ps(clamp_lo, _mm_min_ps(clamp_hi, r3)));

                let p01 = _mm_packs_epi32(i0, i1);
                let p23 = _mm_packs_epi32(i2, i3);
                let packed = _mm_packs_epi16(p01, p23);
                _mm_storeu_si128(q_ptr.add(j).cast::<__m128i>(), packed);
                j += 16;
            }

            while j < len {
                *q_ptr.add(j) =
                    round_away_from_zero(*t_ptr.add(j) * inv_scale).clamp(-127.0, 127.0) as i8;
                j += 1;
            }

            scale
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn axpy_f32_avx2_fma(dst: &mut [f32], src: &[f32], w: f32) {
        let len = dst.len().min(src.len());
        let d_ptr = dst.as_mut_ptr();
        let s_ptr = src.as_ptr();

        // SAFETY: AVX2+FMA enabled; loop bounds guarantee valid loads/stores for `len` elements.
        // Uses IEEE-754 `add(d, mul(w, s))` to preserve bit-exact parity with scalar/SSE4.1/NEON
        // and golden encoder embeddings (single-rounding FMA flips an int8 quantization boundary).
        unsafe {
            let wv = _mm256_set1_ps(w);
            let mut i = 0usize;
            while i + 32 <= len {
                let d0 = _mm256_loadu_ps(d_ptr.add(i));
                let d1 = _mm256_loadu_ps(d_ptr.add(i + 8));
                let d2 = _mm256_loadu_ps(d_ptr.add(i + 16));
                let d3 = _mm256_loadu_ps(d_ptr.add(i + 24));
                _mm256_storeu_ps(
                    d_ptr.add(i),
                    _mm256_add_ps(d0, _mm256_mul_ps(wv, _mm256_loadu_ps(s_ptr.add(i)))),
                );
                _mm256_storeu_ps(
                    d_ptr.add(i + 8),
                    _mm256_add_ps(d1, _mm256_mul_ps(wv, _mm256_loadu_ps(s_ptr.add(i + 8)))),
                );
                _mm256_storeu_ps(
                    d_ptr.add(i + 16),
                    _mm256_add_ps(d2, _mm256_mul_ps(wv, _mm256_loadu_ps(s_ptr.add(i + 16)))),
                );
                _mm256_storeu_ps(
                    d_ptr.add(i + 24),
                    _mm256_add_ps(d3, _mm256_mul_ps(wv, _mm256_loadu_ps(s_ptr.add(i + 24)))),
                );
                i += 32;
            }
            while i + 8 <= len {
                let dv = _mm256_loadu_ps(d_ptr.add(i));
                _mm256_storeu_ps(
                    d_ptr.add(i),
                    _mm256_add_ps(dv, _mm256_mul_ps(wv, _mm256_loadu_ps(s_ptr.add(i)))),
                );
                i += 8;
            }
            while i < len {
                *d_ptr.add(i) += w * *s_ptr.add(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub unsafe fn axpy_f32_sse41(dst: &mut [f32], src: &[f32], w: f32) {
        let len = dst.len().min(src.len());
        let d_ptr = dst.as_mut_ptr();
        let s_ptr = src.as_ptr();

        // SAFETY: SSE4.1 enabled; loop bounds guarantee valid loads/stores for `len` elements.
        unsafe {
            let wv = _mm_set1_ps(w);
            let mut i = 0usize;
            while i + 16 <= len {
                let d0 = _mm_loadu_ps(d_ptr.add(i));
                let d1 = _mm_loadu_ps(d_ptr.add(i + 4));
                let d2 = _mm_loadu_ps(d_ptr.add(i + 8));
                let d3 = _mm_loadu_ps(d_ptr.add(i + 12));
                _mm_storeu_ps(
                    d_ptr.add(i),
                    _mm_add_ps(d0, _mm_mul_ps(wv, _mm_loadu_ps(s_ptr.add(i)))),
                );
                _mm_storeu_ps(
                    d_ptr.add(i + 4),
                    _mm_add_ps(d1, _mm_mul_ps(wv, _mm_loadu_ps(s_ptr.add(i + 4)))),
                );
                _mm_storeu_ps(
                    d_ptr.add(i + 8),
                    _mm_add_ps(d2, _mm_mul_ps(wv, _mm_loadu_ps(s_ptr.add(i + 8)))),
                );
                _mm_storeu_ps(
                    d_ptr.add(i + 12),
                    _mm_add_ps(d3, _mm_mul_ps(wv, _mm_loadu_ps(s_ptr.add(i + 12)))),
                );
                i += 16;
            }
            while i + 4 <= len {
                let dv = _mm_loadu_ps(d_ptr.add(i));
                _mm_storeu_ps(
                    d_ptr.add(i),
                    _mm_add_ps(dv, _mm_mul_ps(wv, _mm_loadu_ps(s_ptr.add(i)))),
                );
                i += 4;
            }
            while i < len {
                *d_ptr.add(i) += w * *s_ptr.add(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn rope_inplace_with_trig_f32_avx2_fma(x: &mut [f32], cos: &[f32], sin: &[f32]) {
        let half = (x.len() / 2).min(cos.len()).min(sin.len());
        let lo_ptr = x.as_mut_ptr();
        // SAFETY: `2 * half <= x.len()`, so `lo_ptr[0..half]` and `hi_ptr[0..half]` are disjoint
        // and valid for reads/writes; `c_ptr` and `s_ptr` are valid for `half` reads.
        // Uses IEEE-754 `sub(mul, mul)` / `add(mul, mul)` to preserve bit-exact parity with
        // scalar, SSE4.1, and NEON across architectures.
        unsafe {
            let hi_ptr = lo_ptr.add(half);
            let c_ptr = cos.as_ptr();
            let s_ptr = sin.as_ptr();
            let mut i = 0usize;
            while i + 8 <= half {
                let x0 = _mm256_loadu_ps(lo_ptr.add(i));
                let x1 = _mm256_loadu_ps(hi_ptr.add(i));
                let c = _mm256_loadu_ps(c_ptr.add(i));
                let s = _mm256_loadu_ps(s_ptr.add(i));
                let out0 = _mm256_sub_ps(_mm256_mul_ps(x0, c), _mm256_mul_ps(x1, s));
                let out1 = _mm256_add_ps(_mm256_mul_ps(x1, c), _mm256_mul_ps(x0, s));
                _mm256_storeu_ps(lo_ptr.add(i), out0);
                _mm256_storeu_ps(hi_ptr.add(i), out1);
                i += 8;
            }
            while i < half {
                let x0 = *lo_ptr.add(i);
                let x1 = *hi_ptr.add(i);
                let c = *c_ptr.add(i);
                let s = *s_ptr.add(i);
                *lo_ptr.add(i) = x0 * c - x1 * s;
                *hi_ptr.add(i) = x1 * c + x0 * s;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub unsafe fn rope_inplace_with_trig_f32_sse41(x: &mut [f32], cos: &[f32], sin: &[f32]) {
        let half = (x.len() / 2).min(cos.len()).min(sin.len());
        let lo_ptr = x.as_mut_ptr();
        // SAFETY: `2 * half <= x.len()`, so `lo_ptr[0..half]` and `hi_ptr[0..half]` are disjoint
        // and valid for reads/writes; `c_ptr` and `s_ptr` are valid for `half` reads.
        unsafe {
            let hi_ptr = lo_ptr.add(half);
            let c_ptr = cos.as_ptr();
            let s_ptr = sin.as_ptr();
            let mut i = 0usize;
            while i + 4 <= half {
                let x0 = _mm_loadu_ps(lo_ptr.add(i));
                let x1 = _mm_loadu_ps(hi_ptr.add(i));
                let c = _mm_loadu_ps(c_ptr.add(i));
                let s = _mm_loadu_ps(s_ptr.add(i));
                let out0 = _mm_sub_ps(_mm_mul_ps(x0, c), _mm_mul_ps(x1, s));
                let out1 = _mm_add_ps(_mm_mul_ps(x1, c), _mm_mul_ps(x0, s));
                _mm_storeu_ps(lo_ptr.add(i), out0);
                _mm_storeu_ps(hi_ptr.add(i), out1);
                i += 4;
            }
            while i < half {
                let x0 = *lo_ptr.add(i);
                let x1 = *hi_ptr.add(i);
                let c = *c_ptr.add(i);
                let s = *s_ptr.add(i);
                *lo_ptr.add(i) = x0 * c - x1 * s;
                *hi_ptr.add(i) = x1 * c + x0 * s;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn fma_slice_f32_avx2_fma(dst: &mut [f32], a: &[f32], b: &[f32]) {
        let len = dst.len().min(a.len()).min(b.len());
        let d_ptr = dst.as_mut_ptr();
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        // SAFETY: AVX2+FMA enabled; loop bounds guarantee valid loads/stores for `len` elements.
        unsafe {
            let mut i = 0usize;
            while i + 32 <= len {
                let d0 = _mm256_loadu_ps(d_ptr.add(i));
                let d1 = _mm256_loadu_ps(d_ptr.add(i + 8));
                let d2 = _mm256_loadu_ps(d_ptr.add(i + 16));
                let d3 = _mm256_loadu_ps(d_ptr.add(i + 24));
                _mm256_storeu_ps(
                    d_ptr.add(i),
                    _mm256_fmadd_ps(
                        _mm256_loadu_ps(a_ptr.add(i)),
                        _mm256_loadu_ps(b_ptr.add(i)),
                        d0,
                    ),
                );
                _mm256_storeu_ps(
                    d_ptr.add(i + 8),
                    _mm256_fmadd_ps(
                        _mm256_loadu_ps(a_ptr.add(i + 8)),
                        _mm256_loadu_ps(b_ptr.add(i + 8)),
                        d1,
                    ),
                );
                _mm256_storeu_ps(
                    d_ptr.add(i + 16),
                    _mm256_fmadd_ps(
                        _mm256_loadu_ps(a_ptr.add(i + 16)),
                        _mm256_loadu_ps(b_ptr.add(i + 16)),
                        d2,
                    ),
                );
                _mm256_storeu_ps(
                    d_ptr.add(i + 24),
                    _mm256_fmadd_ps(
                        _mm256_loadu_ps(a_ptr.add(i + 24)),
                        _mm256_loadu_ps(b_ptr.add(i + 24)),
                        d3,
                    ),
                );
                i += 32;
            }
            while i + 8 <= len {
                let dv = _mm256_loadu_ps(d_ptr.add(i));
                _mm256_storeu_ps(
                    d_ptr.add(i),
                    _mm256_fmadd_ps(
                        _mm256_loadu_ps(a_ptr.add(i)),
                        _mm256_loadu_ps(b_ptr.add(i)),
                        dv,
                    ),
                );
                i += 8;
            }
            while i < len {
                *d_ptr.add(i) = (*a_ptr.add(i)).mul_add(*b_ptr.add(i), *d_ptr.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub unsafe fn fma_slice_f32_sse41(dst: &mut [f32], a: &[f32], b: &[f32]) {
        let len = dst.len().min(a.len()).min(b.len());
        let d_ptr = dst.as_mut_ptr();
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        // SAFETY: SSE4.1 enabled; loop bounds guarantee valid loads/stores for `len` elements.
        unsafe {
            let mut i = 0usize;
            while i + 16 <= len {
                let d0 = _mm_loadu_ps(d_ptr.add(i));
                let d1 = _mm_loadu_ps(d_ptr.add(i + 4));
                let d2 = _mm_loadu_ps(d_ptr.add(i + 8));
                let d3 = _mm_loadu_ps(d_ptr.add(i + 12));
                _mm_storeu_ps(
                    d_ptr.add(i),
                    _mm_add_ps(
                        d0,
                        _mm_mul_ps(_mm_loadu_ps(a_ptr.add(i)), _mm_loadu_ps(b_ptr.add(i))),
                    ),
                );
                _mm_storeu_ps(
                    d_ptr.add(i + 4),
                    _mm_add_ps(
                        d1,
                        _mm_mul_ps(
                            _mm_loadu_ps(a_ptr.add(i + 4)),
                            _mm_loadu_ps(b_ptr.add(i + 4)),
                        ),
                    ),
                );
                _mm_storeu_ps(
                    d_ptr.add(i + 8),
                    _mm_add_ps(
                        d2,
                        _mm_mul_ps(
                            _mm_loadu_ps(a_ptr.add(i + 8)),
                            _mm_loadu_ps(b_ptr.add(i + 8)),
                        ),
                    ),
                );
                _mm_storeu_ps(
                    d_ptr.add(i + 12),
                    _mm_add_ps(
                        d3,
                        _mm_mul_ps(
                            _mm_loadu_ps(a_ptr.add(i + 12)),
                            _mm_loadu_ps(b_ptr.add(i + 12)),
                        ),
                    ),
                );
                i += 16;
            }
            while i + 4 <= len {
                let dv = _mm_loadu_ps(d_ptr.add(i));
                _mm_storeu_ps(
                    d_ptr.add(i),
                    _mm_add_ps(
                        dv,
                        _mm_mul_ps(_mm_loadu_ps(a_ptr.add(i)), _mm_loadu_ps(b_ptr.add(i))),
                    ),
                );
                i += 4;
            }
            while i < len {
                *d_ptr.add(i) += *a_ptr.add(i) * *b_ptr.add(i);
                i += 1;
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn sum_sq_f64_avx2_fma(x: &[f32]) -> f64 {
        let len = x.len();
        let ptr = x.as_ptr();

        // SAFETY: AVX2+FMA enabled; loop bounds guarantee valid loads for `len` elements.
        unsafe {
            let mut acc0 = _mm256_setzero_pd();
            let mut acc1 = _mm256_setzero_pd();
            let mut i = 0usize;
            while i + 8 <= len {
                let v = _mm256_loadu_ps(ptr.add(i));
                let lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
                let hi = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v));
                acc0 = _mm256_fmadd_pd(lo, lo, acc0);
                acc1 = _mm256_fmadd_pd(hi, hi, acc1);
                i += 8;
            }
            let sum4 = _mm256_add_pd(acc0, acc1);
            let sum2 = _mm_add_pd(
                _mm256_castpd256_pd128(sum4),
                _mm256_extractf128_pd::<1>(sum4),
            );
            let mut ss = _mm_cvtsd_f64(_mm_add_sd(sum2, _mm_unpackhi_pd(sum2, sum2)));
            while i < len {
                let fv = f64::from(*ptr.add(i));
                ss += fv * fv;
                i += 1;
            }
            ss
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn zc_rms_norm_avx2_fma(x: &[f32], scale: &[f32], out: &mut [f32]) {
        let len = x.len().min(scale.len()).min(out.len());
        // SAFETY: AVX2+FMA enabled; slice bounds clamped to `len`.
        unsafe {
            let ss = sum_sq_f64_avx2_fma(&x[..len]);
            let inv = (1.0 / (ss / len as f64 + 1e-6).sqrt()) as f32;
            let inv_v = _mm256_set1_ps(inv);
            let ones = _mm256_set1_ps(1.0);
            let x_ptr = x.as_ptr();
            let s_ptr = scale.as_ptr();
            let o_ptr = out.as_mut_ptr();

            let mut i = 0usize;
            while i + 8 <= len {
                let xv = _mm256_loadu_ps(x_ptr.add(i));
                let sv = _mm256_add_ps(ones, _mm256_loadu_ps(s_ptr.add(i)));
                _mm256_storeu_ps(o_ptr.add(i), _mm256_mul_ps(_mm256_mul_ps(sv, xv), inv_v));
                i += 8;
            }
            while i < len {
                *o_ptr.add(i) = (1.0 + *s_ptr.add(i)) * *x_ptr.add(i) * inv;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn zc_rms_norm_inplace_avx2_fma(x: &mut [f32], scale: &[f32]) {
        let len = x.len().min(scale.len());
        // SAFETY: AVX2+FMA enabled; slice bounds clamped to `len`.
        unsafe {
            let ss = sum_sq_f64_avx2_fma(&x[..len]);
            let inv = (1.0 / (ss / len as f64 + 1e-6).sqrt()) as f32;
            let inv_v = _mm256_set1_ps(inv);
            let ones = _mm256_set1_ps(1.0);
            let x_ptr = x.as_mut_ptr();
            let s_ptr = scale.as_ptr();

            let mut i = 0usize;
            while i + 8 <= len {
                let xv = _mm256_loadu_ps(x_ptr.add(i));
                let sv = _mm256_add_ps(ones, _mm256_loadu_ps(s_ptr.add(i)));
                _mm256_storeu_ps(x_ptr.add(i), _mm256_mul_ps(_mm256_mul_ps(sv, xv), inv_v));
                i += 8;
            }
            while i < len {
                *x_ptr.add(i) = (1.0 + *s_ptr.add(i)) * *x_ptr.add(i) * inv;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn rms_norm_unscaled_avx2_fma(x: &[f32], out: &mut [f32]) {
        let len = x.len().min(out.len());
        // SAFETY: AVX2+FMA enabled; slice bounds clamped to `len`.
        unsafe {
            let ss = sum_sq_f64_avx2_fma(&x[..len]);
            let inv = (1.0 / (ss / len as f64 + 1e-6).sqrt()) as f32;
            let inv_v = _mm256_set1_ps(inv);
            let x_ptr = x.as_ptr();
            let o_ptr = out.as_mut_ptr();

            let mut i = 0usize;
            while i + 8 <= len {
                _mm256_storeu_ps(
                    o_ptr.add(i),
                    _mm256_mul_ps(_mm256_loadu_ps(x_ptr.add(i)), inv_v),
                );
                i += 8;
            }
            while i < len {
                *o_ptr.add(i) = *x_ptr.add(i) * inv;
                i += 1;
            }
        }
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn sum_sq_f64_sse41(x: &[f32]) -> f64 {
        let len = x.len();
        let ptr = x.as_ptr();

        // SAFETY: SSE4.1 enabled; loop bounds guarantee valid loads for `len` elements.
        unsafe {
            let mut acc0 = _mm_setzero_pd();
            let mut acc1 = _mm_setzero_pd();
            let mut i = 0usize;
            while i + 4 <= len {
                let v = _mm_loadu_ps(ptr.add(i));
                let lo = _mm_cvtps_pd(v);
                let hi = _mm_cvtps_pd(_mm_movehl_ps(v, v));
                acc0 = _mm_add_pd(acc0, _mm_mul_pd(lo, lo));
                acc1 = _mm_add_pd(acc1, _mm_mul_pd(hi, hi));
                i += 4;
            }
            let sum2 = _mm_add_pd(acc0, acc1);
            let mut ss = _mm_cvtsd_f64(_mm_add_sd(sum2, _mm_unpackhi_pd(sum2, sum2)));
            while i < len {
                let fv = f64::from(*ptr.add(i));
                ss += fv * fv;
                i += 1;
            }
            ss
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub unsafe fn zc_rms_norm_sse41(x: &[f32], scale: &[f32], out: &mut [f32]) {
        let len = x.len().min(scale.len()).min(out.len());
        // SAFETY: SSE4.1 enabled; slice bounds clamped to `len`.
        unsafe {
            let ss = sum_sq_f64_sse41(&x[..len]);
            let inv = (1.0 / (ss / len as f64 + 1e-6).sqrt()) as f32;
            let inv_v = _mm_set1_ps(inv);
            let ones = _mm_set1_ps(1.0);
            let x_ptr = x.as_ptr();
            let s_ptr = scale.as_ptr();
            let o_ptr = out.as_mut_ptr();

            let mut i = 0usize;
            while i + 4 <= len {
                let xv = _mm_loadu_ps(x_ptr.add(i));
                let sv = _mm_add_ps(ones, _mm_loadu_ps(s_ptr.add(i)));
                _mm_storeu_ps(o_ptr.add(i), _mm_mul_ps(_mm_mul_ps(sv, xv), inv_v));
                i += 4;
            }
            while i < len {
                *o_ptr.add(i) = (1.0 + *s_ptr.add(i)) * *x_ptr.add(i) * inv;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub unsafe fn zc_rms_norm_inplace_sse41(x: &mut [f32], scale: &[f32]) {
        let len = x.len().min(scale.len());
        // SAFETY: SSE4.1 enabled; slice bounds clamped to `len`.
        unsafe {
            let ss = sum_sq_f64_sse41(&x[..len]);
            let inv = (1.0 / (ss / len as f64 + 1e-6).sqrt()) as f32;
            let inv_v = _mm_set1_ps(inv);
            let ones = _mm_set1_ps(1.0);
            let x_ptr = x.as_mut_ptr();
            let s_ptr = scale.as_ptr();

            let mut i = 0usize;
            while i + 4 <= len {
                let xv = _mm_loadu_ps(x_ptr.add(i));
                let sv = _mm_add_ps(ones, _mm_loadu_ps(s_ptr.add(i)));
                _mm_storeu_ps(x_ptr.add(i), _mm_mul_ps(_mm_mul_ps(sv, xv), inv_v));
                i += 4;
            }
            while i < len {
                *x_ptr.add(i) = (1.0 + *s_ptr.add(i)) * *x_ptr.add(i) * inv;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub unsafe fn rms_norm_unscaled_sse41(x: &[f32], out: &mut [f32]) {
        let len = x.len().min(out.len());
        // SAFETY: SSE4.1 enabled; slice bounds clamped to `len`.
        unsafe {
            let ss = sum_sq_f64_sse41(&x[..len]);
            let inv = (1.0 / (ss / len as f64 + 1e-6).sqrt()) as f32;
            let inv_v = _mm_set1_ps(inv);
            let x_ptr = x.as_ptr();
            let o_ptr = out.as_mut_ptr();

            let mut i = 0usize;
            while i + 4 <= len {
                _mm_storeu_ps(o_ptr.add(i), _mm_mul_ps(_mm_loadu_ps(x_ptr.add(i)), inv_v));
                i += 4;
            }
            while i < len {
                *o_ptr.add(i) = *x_ptr.add(i) * inv;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn hada_cond_v_avx2_fma(x: &[f32], cond_v: &[f32]) -> [f32; 8] {
        assert!(x.len() >= 512);
        assert!(cond_v.len() >= 512 * 8);
        let x_ptr = x.as_ptr();
        let cv_ptr = cond_v.as_ptr();

        // SAFETY: AVX2+FMA enabled; bounds verified above (`x >= 512`, `cond_v >= 4096`).
        unsafe {
            let mut acc = _mm256_setzero_ps();
            let mut i = 0usize;
            while i < 512 {
                acc = _mm256_fmadd_ps(
                    _mm256_set1_ps(*x_ptr.add(i)),
                    _mm256_loadu_ps(cv_ptr.add(i * 8)),
                    acc,
                );
                i += 1;
            }
            let mut out = [0.0f32; 8];
            _mm256_storeu_ps(out.as_mut_ptr(), acc);
            out
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub unsafe fn hada_cond_v_sse41(x: &[f32], cond_v: &[f32]) -> [f32; 8] {
        assert!(x.len() >= 512);
        assert!(cond_v.len() >= 512 * 8);
        let x_ptr = x.as_ptr();
        let cv_ptr = cond_v.as_ptr();

        // SAFETY: SSE4.1 enabled; bounds verified above (`x >= 512`, `cond_v >= 4096`).
        unsafe {
            let mut acc0 = _mm_setzero_ps();
            let mut acc1 = _mm_setzero_ps();
            let mut i = 0usize;
            while i < 512 {
                let xv = _mm_set1_ps(*x_ptr.add(i));
                let row = cv_ptr.add(i * 8);
                acc0 = _mm_add_ps(acc0, _mm_mul_ps(xv, _mm_loadu_ps(row)));
                acc1 = _mm_add_ps(acc1, _mm_mul_ps(xv, _mm_loadu_ps(row.add(4))));
                i += 1;
            }
            let mut out = [0.0f32; 8];
            _mm_storeu_ps(out.as_mut_ptr(), acc0);
            _mm_storeu_ps(out.as_mut_ptr().add(4), acc1);
            out
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn hada_cond_u_avx2_fma(sm: &[f32; 8], cond_u: &[f32], out: &mut [f32; 512]) {
        assert!(cond_u.len() >= 8 * 512);
        let cu_ptr = cond_u.as_ptr();
        let o_ptr = out.as_mut_ptr();

        // SAFETY: AVX2+FMA enabled; bounds verified above (`cond_u >= 4096`, `out == 512`).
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
            while i < 512 {
                let mut c = _mm256_fmadd_ps(s0, _mm256_loadu_ps(cu_ptr.add(i)), ones);
                c = _mm256_fmadd_ps(s1, _mm256_loadu_ps(cu_ptr.add(512 + i)), c);
                c = _mm256_fmadd_ps(s2, _mm256_loadu_ps(cu_ptr.add(1024 + i)), c);
                c = _mm256_fmadd_ps(s3, _mm256_loadu_ps(cu_ptr.add(1536 + i)), c);
                c = _mm256_fmadd_ps(s4, _mm256_loadu_ps(cu_ptr.add(2048 + i)), c);
                c = _mm256_fmadd_ps(s5, _mm256_loadu_ps(cu_ptr.add(2560 + i)), c);
                c = _mm256_fmadd_ps(s6, _mm256_loadu_ps(cu_ptr.add(3072 + i)), c);
                c = _mm256_fmadd_ps(s7, _mm256_loadu_ps(cu_ptr.add(3584 + i)), c);
                _mm256_storeu_ps(o_ptr.add(i), c);
                i += 8;
            }
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub unsafe fn hada_cond_u_sse41(sm: &[f32; 8], cond_u: &[f32], out: &mut [f32; 512]) {
        assert!(cond_u.len() >= 8 * 512);
        let cu_ptr = cond_u.as_ptr();
        let o_ptr = out.as_mut_ptr();

        // SAFETY: SSE4.1 enabled; bounds verified above (`cond_u >= 4096`, `out == 512`).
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
            while i < 512 {
                let mut c = _mm_add_ps(ones, _mm_mul_ps(s0, _mm_loadu_ps(cu_ptr.add(i))));
                c = _mm_add_ps(c, _mm_mul_ps(s1, _mm_loadu_ps(cu_ptr.add(512 + i))));
                c = _mm_add_ps(c, _mm_mul_ps(s2, _mm_loadu_ps(cu_ptr.add(1024 + i))));
                c = _mm_add_ps(c, _mm_mul_ps(s3, _mm_loadu_ps(cu_ptr.add(1536 + i))));
                c = _mm_add_ps(c, _mm_mul_ps(s4, _mm_loadu_ps(cu_ptr.add(2048 + i))));
                c = _mm_add_ps(c, _mm_mul_ps(s5, _mm_loadu_ps(cu_ptr.add(2560 + i))));
                c = _mm_add_ps(c, _mm_mul_ps(s6, _mm_loadu_ps(cu_ptr.add(3072 + i))));
                c = _mm_add_ps(c, _mm_mul_ps(s7, _mm_loadu_ps(cu_ptr.add(3584 + i))));
                _mm_storeu_ps(o_ptr.add(i), c);
                i += 4;
            }
        }
    }

    /// 8-wide Cephes/Estrin polynomial `exp(x)` on AVX2+FMA (1-2 ULP accuracy).
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn exp_ps_avx2_fma(x: __m256) -> __m256 {
        let xc = _mm256_min_ps(
            _mm256_max_ps(x, _mm256_set1_ps(EXP_LO)),
            _mm256_set1_ps(EXP_HI),
        );
        let k = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm256_mul_ps(xc, _mm256_set1_ps(EXP_LOG2E)),
        );
        let r = _mm256_fmadd_ps(k, _mm256_set1_ps(-EXP_LN2_HI), xc);
        let r = _mm256_fmadd_ps(k, _mm256_set1_ps(-EXP_LN2_LO), r);

        let r2 = _mm256_mul_ps(r, r);
        let r4 = _mm256_mul_ps(r2, r2);
        let p0 = _mm256_fmadd_ps(_mm256_set1_ps(EXP_C3), r, _mm256_set1_ps(EXP_C2));
        let p1 = _mm256_fmadd_ps(_mm256_set1_ps(EXP_C5), r, _mm256_set1_ps(EXP_C4));
        let p2 = _mm256_fmadd_ps(_mm256_set1_ps(EXP_C7), r, _mm256_set1_ps(EXP_C6));
        let q0 = _mm256_fmadd_ps(p1, r2, p0);
        let q1 = _mm256_fmadd_ps(p2, r4, q0);
        let poly = _mm256_fmadd_ps(q1, r2, _mm256_add_ps(r, _mm256_set1_ps(1.0)));

        let ki = _mm256_cvtps_epi32(k);
        let pow2k = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
            ki,
            _mm256_set1_epi32(127),
        )));
        _mm256_mul_ps(poly, pow2k)
    }

    /// 4-wide Cephes/Estrin polynomial `exp(x)` on SSE4.1 (1-2 ULP accuracy).
    #[inline]
    #[target_feature(enable = "sse4.1")]
    pub(crate) unsafe fn exp_ps_sse41(x: __m128) -> __m128 {
        let xc = _mm_min_ps(_mm_max_ps(x, _mm_set1_ps(EXP_LO)), _mm_set1_ps(EXP_HI));
        let k = _mm_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm_mul_ps(
            xc,
            _mm_set1_ps(EXP_LOG2E),
        ));
        let r = _mm_sub_ps(xc, _mm_mul_ps(k, _mm_set1_ps(EXP_LN2_HI)));
        let r = _mm_sub_ps(r, _mm_mul_ps(k, _mm_set1_ps(EXP_LN2_LO)));

        let r2 = _mm_mul_ps(r, r);
        let r4 = _mm_mul_ps(r2, r2);
        let p0 = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(EXP_C3), r), _mm_set1_ps(EXP_C2));
        let p1 = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(EXP_C5), r), _mm_set1_ps(EXP_C4));
        let p2 = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(EXP_C7), r), _mm_set1_ps(EXP_C6));
        let q0 = _mm_add_ps(_mm_mul_ps(p1, r2), p0);
        let q1 = _mm_add_ps(_mm_mul_ps(p2, r4), q0);
        let poly = _mm_add_ps(_mm_mul_ps(q1, r2), _mm_add_ps(r, _mm_set1_ps(1.0)));

        let ki = _mm_cvtps_epi32(k);
        let pow2k = _mm_castsi128_ps(_mm_slli_epi32::<23>(_mm_add_epi32(ki, _mm_set1_epi32(127))));
        _mm_mul_ps(poly, pow2k)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn exp_slice_inplace_avx2_fma(x: &mut [f32]) {
        let len = x.len();
        let ptr = x.as_mut_ptr();
        // SAFETY: AVX2+FMA enabled; all pointer accesses stay within `0..len`.
        unsafe {
            let mut i = 0usize;
            while i + 8 <= len {
                let v = _mm256_loadu_ps(ptr.add(i));
                _mm256_storeu_ps(ptr.add(i), exp_ps_avx2_fma(v));
                i += 8;
            }
            while i < len {
                let p = ptr.add(i);
                *p = (*p).exp();
                i += 1;
            }
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub unsafe fn exp_slice_inplace_sse41(x: &mut [f32]) {
        let len = x.len();
        let ptr = x.as_mut_ptr();
        // SAFETY: SSE4.1 enabled; all pointer accesses stay within `0..len`.
        unsafe {
            let mut i = 0usize;
            while i + 4 <= len {
                let v = _mm_loadu_ps(ptr.add(i));
                _mm_storeu_ps(ptr.add(i), exp_ps_sse41(v));
                i += 4;
            }
            while i < len {
                let p = ptr.add(i);
                *p = (*p).exp();
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn silu_slice_avx2_fma(x: &mut [f32]) {
        let len = x.len();
        let ptr = x.as_mut_ptr();
        // SAFETY: AVX2+FMA enabled; all pointer accesses stay within `0..len`.
        unsafe {
            let neg_zero = _mm256_set1_ps(-0.0);
            let ones = _mm256_set1_ps(1.0);
            let mut i = 0usize;
            while i + 8 <= len {
                let xv = _mm256_loadu_ps(ptr.add(i));
                let ex = exp_ps_avx2_fma(_mm256_xor_ps(xv, neg_zero));
                let res = _mm256_div_ps(xv, _mm256_add_ps(ones, ex));
                _mm256_storeu_ps(ptr.add(i), res);
                i += 8;
            }
            while i < len {
                let p = ptr.add(i);
                *p = silu(*p);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub unsafe fn silu_slice_sse41(x: &mut [f32]) {
        let len = x.len();
        let ptr = x.as_mut_ptr();
        // SAFETY: SSE4.1 enabled; all pointer accesses stay within `0..len`.
        unsafe {
            let neg_zero = _mm_set1_ps(-0.0);
            let ones = _mm_set1_ps(1.0);
            let mut i = 0usize;
            while i + 4 <= len {
                let xv = _mm_loadu_ps(ptr.add(i));
                let ex = exp_ps_sse41(_mm_xor_ps(xv, neg_zero));
                let res = _mm_div_ps(xv, _mm_add_ps(ones, ex));
                _mm_storeu_ps(ptr.add(i), res);
                i += 4;
            }
            while i < len {
                let p = ptr.add(i);
                *p = silu(*p);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn mul_sigmoid_slice_avx2_fma(dst: &mut [f32], gate: &[f32]) {
        let len = dst.len();
        assert_eq!(len, gate.len());
        let d_ptr = dst.as_mut_ptr();
        let g_ptr = gate.as_ptr();
        // SAFETY: AVX2+FMA enabled; `dst` and `gate` have equal length `len`.
        unsafe {
            let neg_zero = _mm256_set1_ps(-0.0);
            let ones = _mm256_set1_ps(1.0);
            let mut i = 0usize;
            while i + 8 <= len {
                let dv = _mm256_loadu_ps(d_ptr.add(i));
                let gv = _mm256_loadu_ps(g_ptr.add(i));
                let ex = exp_ps_avx2_fma(_mm256_xor_ps(gv, neg_zero));
                let res = _mm256_div_ps(dv, _mm256_add_ps(ones, ex));
                _mm256_storeu_ps(d_ptr.add(i), res);
                i += 8;
            }
            while i < len {
                *d_ptr.add(i) *= sigmoid(*g_ptr.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub unsafe fn mul_sigmoid_slice_sse41(dst: &mut [f32], gate: &[f32]) {
        let len = dst.len();
        assert_eq!(len, gate.len());
        let d_ptr = dst.as_mut_ptr();
        let g_ptr = gate.as_ptr();
        // SAFETY: SSE4.1 enabled; `dst` and `gate` have equal length `len`.
        unsafe {
            let neg_zero = _mm_set1_ps(-0.0);
            let ones = _mm_set1_ps(1.0);
            let mut i = 0usize;
            while i + 4 <= len {
                let dv = _mm_loadu_ps(d_ptr.add(i));
                let gv = _mm_loadu_ps(g_ptr.add(i));
                let ex = exp_ps_sse41(_mm_xor_ps(gv, neg_zero));
                let res = _mm_div_ps(dv, _mm_add_ps(ones, ex));
                _mm_storeu_ps(d_ptr.add(i), res);
                i += 4;
            }
            while i < len {
                *d_ptr.add(i) *= sigmoid(*g_ptr.add(i));
                i += 1;
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hmax_ps_avx2(v: __m256) -> f32 {
        let hi128 = _mm256_extractf128_ps::<1>(v);
        let lo128 = _mm256_castps256_ps128(v);
        let m128 = _mm_max_ps(lo128, hi128);
        let shuf = _mm_shuffle_ps::<0x4E>(m128, m128);
        let m2 = _mm_max_ps(m128, shuf);
        let shuf2 = _mm_shuffle_ps::<0xB1>(m2, m2);
        _mm_cvtss_f32(_mm_max_ps(m2, shuf2))
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn hmax_ps_sse(v: __m128) -> f32 {
        let shuf = _mm_shuffle_ps::<0x4E>(v, v);
        let m2 = _mm_max_ps(v, shuf);
        let shuf2 = _mm_shuffle_ps::<0xB1>(m2, m2);
        _mm_cvtss_f32(_mm_max_ps(m2, shuf2))
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn softmax_inplace_avx2_fma(x: &mut [f32]) {
        let len = x.len();
        let ptr = x.as_mut_ptr();
        // SAFETY: AVX2+FMA enabled; all pointer accesses stay within `0..len`.
        unsafe {
            let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
            let mut i = 0usize;
            while i + 8 <= len {
                vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(ptr.add(i)));
                i += 8;
            }
            let mut mx = hmax_ps_avx2(vmax);
            while i < len {
                let v = *ptr.add(i);
                if v > mx {
                    mx = v;
                }
                i += 1;
            }

            let max_vec = _mm256_set1_ps(mx);
            let mut vsum = _mm256_setzero_pd();
            let mut i = 0usize;
            while i + 8 <= len {
                let ex = exp_ps_avx2_fma(_mm256_sub_ps(_mm256_loadu_ps(ptr.add(i)), max_vec));
                _mm256_storeu_ps(ptr.add(i), ex);
                let lo = _mm256_cvtps_pd(_mm256_castps256_ps128(ex));
                let hi = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(ex));
                vsum = _mm256_add_pd(vsum, _mm256_add_pd(lo, hi));
                i += 8;
            }
            let hi_d = _mm256_extractf128_pd::<1>(vsum);
            let lo_d = _mm256_castpd256_pd128(vsum);
            let sum2 = _mm_add_pd(lo_d, hi_d);
            let mut sum = _mm_cvtsd_f64(_mm_add_sd(sum2, _mm_unpackhi_pd(sum2, sum2)));
            while i < len {
                let e = (*ptr.add(i) - mx).exp();
                *ptr.add(i) = e;
                sum += f64::from(e);
                i += 1;
            }

            let inv = (1.0 / sum) as f32;
            let vinv = _mm256_set1_ps(inv);
            let mut i = 0usize;
            while i + 8 <= len {
                let v = _mm256_loadu_ps(ptr.add(i));
                _mm256_storeu_ps(ptr.add(i), _mm256_mul_ps(v, vinv));
                i += 8;
            }
            while i < len {
                *ptr.add(i) *= inv;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub unsafe fn softmax_inplace_sse41(x: &mut [f32]) {
        let len = x.len();
        let ptr = x.as_mut_ptr();
        // SAFETY: SSE4.1 enabled; all pointer accesses stay within `0..len`.
        unsafe {
            let mut vmax = _mm_set1_ps(f32::NEG_INFINITY);
            let mut i = 0usize;
            while i + 4 <= len {
                vmax = _mm_max_ps(vmax, _mm_loadu_ps(ptr.add(i)));
                i += 4;
            }
            let mut mx = hmax_ps_sse(vmax);
            while i < len {
                let v = *ptr.add(i);
                if v > mx {
                    mx = v;
                }
                i += 1;
            }

            let max_vec = _mm_set1_ps(mx);
            let mut vsum = _mm_setzero_pd();
            let mut i = 0usize;
            while i + 4 <= len {
                let ex = exp_ps_sse41(_mm_sub_ps(_mm_loadu_ps(ptr.add(i)), max_vec));
                _mm_storeu_ps(ptr.add(i), ex);
                let lo = _mm_cvtps_pd(ex);
                let hi = _mm_cvtps_pd(_mm_movehl_ps(ex, ex));
                vsum = _mm_add_pd(vsum, _mm_add_pd(lo, hi));
                i += 4;
            }
            let mut sum = _mm_cvtsd_f64(_mm_add_sd(vsum, _mm_unpackhi_pd(vsum, vsum)));
            while i < len {
                let e = (*ptr.add(i) - mx).exp();
                *ptr.add(i) = e;
                sum += f64::from(e);
                i += 1;
            }

            let inv = (1.0 / sum) as f32;
            let vinv = _mm_set1_ps(inv);
            let mut i = 0usize;
            while i + 4 <= len {
                let v = _mm_loadu_ps(ptr.add(i));
                _mm_storeu_ps(ptr.add(i), _mm_mul_ps(v, vinv));
                i += 4;
            }
            while i < len {
                *ptr.add(i) *= inv;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn log_sum_exp_avx2_fma(x: &[f32]) -> f32 {
        let len = x.len();
        let ptr = x.as_ptr();
        // SAFETY: AVX2+FMA enabled; all pointer accesses stay within `0..len`.
        unsafe {
            let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
            let mut i = 0usize;
            while i + 8 <= len {
                vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(ptr.add(i)));
                i += 8;
            }
            let mut mx = hmax_ps_avx2(vmax);
            while i < len {
                let v = *ptr.add(i);
                if v > mx {
                    mx = v;
                }
                i += 1;
            }

            let max_vec = _mm256_set1_ps(mx);
            let mut vsum = _mm256_setzero_pd();
            let mut i = 0usize;
            while i + 8 <= len {
                let ex = exp_ps_avx2_fma(_mm256_sub_ps(_mm256_loadu_ps(ptr.add(i)), max_vec));
                let lo = _mm256_cvtps_pd(_mm256_castps256_ps128(ex));
                let hi = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(ex));
                vsum = _mm256_add_pd(vsum, _mm256_add_pd(lo, hi));
                i += 8;
            }
            let hi_d = _mm256_extractf128_pd::<1>(vsum);
            let lo_d = _mm256_castpd256_pd128(vsum);
            let sum2 = _mm_add_pd(lo_d, hi_d);
            let mut sum = _mm_cvtsd_f64(_mm_add_sd(sum2, _mm_unpackhi_pd(sum2, sum2)));
            while i < len {
                sum += f64::from((*ptr.add(i) - mx).exp());
                i += 1;
            }

            mx + (sum.ln() as f32)
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn log_softmax_inplace_avx2_fma(x: &mut [f32]) {
        let len = x.len();
        let ptr = x.as_mut_ptr();
        // SAFETY: AVX2+FMA enabled; all pointer accesses stay within `0..len`.
        unsafe {
            let lse = log_sum_exp_avx2_fma(x);
            let vlse = _mm256_set1_ps(lse);
            let mut i = 0usize;
            while i + 8 <= len {
                let v = _mm256_loadu_ps(ptr.add(i));
                _mm256_storeu_ps(ptr.add(i), _mm256_sub_ps(v, vlse));
                i += 8;
            }
            while i < len {
                *ptr.add(i) -= lse;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub unsafe fn log_sum_exp_sse41(x: &[f32]) -> f32 {
        let len = x.len();
        let ptr = x.as_ptr();
        // SAFETY: SSE4.1 enabled; all pointer accesses stay within `0..len`.
        unsafe {
            let mut vmax = _mm_set1_ps(f32::NEG_INFINITY);
            let mut i = 0usize;
            while i + 4 <= len {
                vmax = _mm_max_ps(vmax, _mm_loadu_ps(ptr.add(i)));
                i += 4;
            }
            let mut mx = hmax_ps_sse(vmax);
            while i < len {
                let v = *ptr.add(i);
                if v > mx {
                    mx = v;
                }
                i += 1;
            }

            let max_vec = _mm_set1_ps(mx);
            let mut vsum = _mm_setzero_pd();
            let mut i = 0usize;
            while i + 4 <= len {
                let ex = exp_ps_sse41(_mm_sub_ps(_mm_loadu_ps(ptr.add(i)), max_vec));
                let lo = _mm_cvtps_pd(ex);
                let hi = _mm_cvtps_pd(_mm_movehl_ps(ex, ex));
                vsum = _mm_add_pd(vsum, _mm_add_pd(lo, hi));
                i += 4;
            }
            let mut sum = _mm_cvtsd_f64(_mm_add_sd(vsum, _mm_unpackhi_pd(vsum, vsum)));
            while i < len {
                sum += f64::from((*ptr.add(i) - mx).exp());
                i += 1;
            }

            mx + (sum.ln() as f32)
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub unsafe fn log_softmax_inplace_sse41(x: &mut [f32]) {
        let len = x.len();
        let ptr = x.as_mut_ptr();
        // SAFETY: SSE4.1 enabled; all pointer accesses stay within `0..len`.
        unsafe {
            let lse = log_sum_exp_sse41(x);
            let vlse = _mm_set1_ps(lse);
            let mut i = 0usize;
            while i + 4 <= len {
                let v = _mm_loadu_ps(ptr.add(i));
                _mm_storeu_ps(ptr.add(i), _mm_sub_ps(v, vlse));
                i += 4;
            }
            while i < len {
                *ptr.add(i) -= lse;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn fake_quant8_avx2(x: &mut [f32]) {
        let len = x.len();
        let ptr = x.as_mut_ptr();
        // SAFETY: AVX2 enabled; all pointer accesses stay within `0..len`.
        unsafe {
            let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MAX));
            let sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MIN));
            let zero = _mm256_setzero_ps();
            let mut mx_v0 = zero;
            let mut mx_v1 = zero;

            let mut i = 0usize;
            while i + 16 <= len {
                let v0 = _mm256_loadu_ps(ptr.add(i));
                let v1 = _mm256_loadu_ps(ptr.add(i + 8));
                mx_v0 = _mm256_max_ps(mx_v0, _mm256_and_ps(v0, abs_mask));
                mx_v1 = _mm256_max_ps(mx_v1, _mm256_and_ps(v1, abs_mask));
                i += 16;
            }
            mx_v0 = _mm256_max_ps(mx_v0, mx_v1);
            while i + 8 <= len {
                let v = _mm256_loadu_ps(ptr.add(i));
                mx_v0 = _mm256_max_ps(mx_v0, _mm256_and_ps(v, abs_mask));
                i += 8;
            }

            let mut mx = hmax_ps_avx2(mx_v0);
            while i < len {
                let av = (*ptr.add(i)).abs();
                if av > mx {
                    mx = av;
                }
                i += 1;
            }
            if mx == 0.0 {
                return;
            }

            let sc = mx / 127.0;
            let inv_sc = 1.0 / sc;
            let sc_v = _mm256_set1_ps(sc);
            let inv_sc_v = _mm256_set1_ps(inv_sc);
            let half = _mm256_set1_ps(0.5);

            let mut idx = 0usize;
            while idx + 16 <= len {
                let y0 = _mm256_mul_ps(_mm256_loadu_ps(ptr.add(idx)), inv_sc_v);
                let y1 = _mm256_mul_ps(_mm256_loadu_ps(ptr.add(idx + 8)), inv_sc_v);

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

                _mm256_storeu_ps(ptr.add(idx), _mm256_mul_ps(r0, sc_v));
                _mm256_storeu_ps(ptr.add(idx + 8), _mm256_mul_ps(r1, sc_v));
                idx += 16;
            }
            while idx + 8 <= len {
                let scaled = _mm256_mul_ps(_mm256_loadu_ps(ptr.add(idx)), inv_sc_v);
                let neg = _mm256_and_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(scaled, zero), sign_mask);
                let rounded = _mm256_or_ps(
                    _mm256_floor_ps(_mm256_add_ps(_mm256_and_ps(scaled, abs_mask), half)),
                    neg,
                );
                _mm256_storeu_ps(ptr.add(idx), _mm256_mul_ps(rounded, sc_v));
                idx += 8;
            }
            while idx < len {
                let elem = ptr.add(idx);
                *elem = round_away_from_zero(*elem * inv_sc) * sc;
                idx += 1;
            }
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub unsafe fn fake_quant8_sse41(x: &mut [f32]) {
        let len = x.len();
        let ptr = x.as_mut_ptr();
        // SAFETY: SSE4.1 enabled; all pointer accesses stay within `0..len`.
        unsafe {
            let abs_mask = _mm_castsi128_ps(_mm_set1_epi32(i32::MAX));
            let sign_mask = _mm_castsi128_ps(_mm_set1_epi32(i32::MIN));
            let zero = _mm_setzero_ps();
            let mut mx_v0 = zero;
            let mut mx_v1 = zero;

            let mut i = 0usize;
            while i + 8 <= len {
                let v0 = _mm_loadu_ps(ptr.add(i));
                let v1 = _mm_loadu_ps(ptr.add(i + 4));
                mx_v0 = _mm_max_ps(mx_v0, _mm_and_ps(v0, abs_mask));
                mx_v1 = _mm_max_ps(mx_v1, _mm_and_ps(v1, abs_mask));
                i += 8;
            }
            mx_v0 = _mm_max_ps(mx_v0, mx_v1);
            while i + 4 <= len {
                let v = _mm_loadu_ps(ptr.add(i));
                mx_v0 = _mm_max_ps(mx_v0, _mm_and_ps(v, abs_mask));
                i += 4;
            }

            let mut mx = hmax_ps_sse(mx_v0);
            while i < len {
                let av = (*ptr.add(i)).abs();
                if av > mx {
                    mx = av;
                }
                i += 1;
            }
            if mx == 0.0 {
                return;
            }

            let sc = mx / 127.0;
            let inv_sc = 1.0 / sc;
            let sc_v = _mm_set1_ps(sc);
            let inv_sc_v = _mm_set1_ps(inv_sc);
            let half = _mm_set1_ps(0.5);

            let mut idx = 0usize;
            while idx + 8 <= len {
                let y0 = _mm_mul_ps(_mm_loadu_ps(ptr.add(idx)), inv_sc_v);
                let y1 = _mm_mul_ps(_mm_loadu_ps(ptr.add(idx + 4)), inv_sc_v);

                let neg0 = _mm_and_ps(_mm_cmplt_ps(y0, zero), sign_mask);
                let neg1 = _mm_and_ps(_mm_cmplt_ps(y1, zero), sign_mask);

                let r0 = _mm_or_ps(
                    _mm_floor_ps(_mm_add_ps(_mm_and_ps(y0, abs_mask), half)),
                    neg0,
                );
                let r1 = _mm_or_ps(
                    _mm_floor_ps(_mm_add_ps(_mm_and_ps(y1, abs_mask), half)),
                    neg1,
                );

                _mm_storeu_ps(ptr.add(idx), _mm_mul_ps(r0, sc_v));
                _mm_storeu_ps(ptr.add(idx + 4), _mm_mul_ps(r1, sc_v));
                idx += 8;
            }
            while idx + 4 <= len {
                let scaled = _mm_mul_ps(_mm_loadu_ps(ptr.add(idx)), inv_sc_v);
                let neg = _mm_and_ps(_mm_cmplt_ps(scaled, zero), sign_mask);
                let rounded = _mm_or_ps(
                    _mm_floor_ps(_mm_add_ps(_mm_and_ps(scaled, abs_mask), half)),
                    neg,
                );
                _mm_storeu_ps(ptr.add(idx), _mm_mul_ps(rounded, sc_v));
                idx += 4;
            }
            while idx < len {
                let elem = ptr.add(idx);
                *elem = round_away_from_zero(*elem * inv_sc) * sc;
                idx += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn mhc_finish_avx2(
        stream: &mut [f32],
        x: &[f32],
        u: &[f32],
        step: &MhcStep,
        d_model: usize,
    ) {
        assert_eq!(stream.len(), 4 * d_model);
        assert_eq!(x.len(), d_model);
        assert_eq!(u.len(), d_model);

        let s_ptr = stream.as_mut_ptr();
        let x_ptr = x.as_ptr();
        let u_ptr = u.as_ptr();

        // SAFETY: AVX2 enabled; `stream.len() == 4 * d_model`, `x.len() == u.len() == d_model`.
        // Uses separate IEEE-754 `mul` + `add` in left-associative order for bit-exact parity
        // with `mhc_finish_scalar`.
        unsafe {
            let p0 = s_ptr;
            let p1 = s_ptr.add(d_model);
            let p2 = s_ptr.add(2 * d_model);
            let p3 = s_ptr.add(3 * d_model);

            let hp0 = _mm256_set1_ps(step.h_post[0]);
            let hp1 = _mm256_set1_ps(step.h_post[1]);
            let hp2 = _mm256_set1_ps(step.h_post[2]);
            let hp3 = _mm256_set1_ps(step.h_post[3]);

            let r00 = _mm256_set1_ps(step.h_res[0][0]);
            let r01 = _mm256_set1_ps(step.h_res[0][1]);
            let r02 = _mm256_set1_ps(step.h_res[0][2]);
            let r03 = _mm256_set1_ps(step.h_res[0][3]);

            let r10 = _mm256_set1_ps(step.h_res[1][0]);
            let r11 = _mm256_set1_ps(step.h_res[1][1]);
            let r12 = _mm256_set1_ps(step.h_res[1][2]);
            let r13 = _mm256_set1_ps(step.h_res[1][3]);

            let r20 = _mm256_set1_ps(step.h_res[2][0]);
            let r21 = _mm256_set1_ps(step.h_res[2][1]);
            let r22 = _mm256_set1_ps(step.h_res[2][2]);
            let r23 = _mm256_set1_ps(step.h_res[2][3]);

            let r30 = _mm256_set1_ps(step.h_res[3][0]);
            let r31 = _mm256_set1_ps(step.h_res[3][1]);
            let r32 = _mm256_set1_ps(step.h_res[3][2]);
            let r33 = _mm256_set1_ps(step.h_res[3][3]);

            let mut col = 0usize;
            while col + 8 <= d_model {
                let delta = _mm256_sub_ps(
                    _mm256_loadu_ps(x_ptr.add(col)),
                    _mm256_loadu_ps(u_ptr.add(col)),
                );
                let s0 = _mm256_loadu_ps(p0.add(col));
                let s1 = _mm256_loadu_ps(p1.add(col));
                let s2 = _mm256_loadu_ps(p2.add(col));
                let s3 = _mm256_loadu_ps(p3.add(col));

                let mut o0 = _mm256_mul_ps(hp0, delta);
                o0 = _mm256_add_ps(o0, _mm256_mul_ps(r00, s0));
                o0 = _mm256_add_ps(o0, _mm256_mul_ps(r01, s1));
                o0 = _mm256_add_ps(o0, _mm256_mul_ps(r02, s2));
                o0 = _mm256_add_ps(o0, _mm256_mul_ps(r03, s3));
                _mm256_storeu_ps(p0.add(col), o0);

                let mut o1 = _mm256_mul_ps(hp1, delta);
                o1 = _mm256_add_ps(o1, _mm256_mul_ps(r10, s0));
                o1 = _mm256_add_ps(o1, _mm256_mul_ps(r11, s1));
                o1 = _mm256_add_ps(o1, _mm256_mul_ps(r12, s2));
                o1 = _mm256_add_ps(o1, _mm256_mul_ps(r13, s3));
                _mm256_storeu_ps(p1.add(col), o1);

                let mut o2 = _mm256_mul_ps(hp2, delta);
                o2 = _mm256_add_ps(o2, _mm256_mul_ps(r20, s0));
                o2 = _mm256_add_ps(o2, _mm256_mul_ps(r21, s1));
                o2 = _mm256_add_ps(o2, _mm256_mul_ps(r22, s2));
                o2 = _mm256_add_ps(o2, _mm256_mul_ps(r23, s3));
                _mm256_storeu_ps(p2.add(col), o2);

                let mut o3 = _mm256_mul_ps(hp3, delta);
                o3 = _mm256_add_ps(o3, _mm256_mul_ps(r30, s0));
                o3 = _mm256_add_ps(o3, _mm256_mul_ps(r31, s1));
                o3 = _mm256_add_ps(o3, _mm256_mul_ps(r32, s2));
                o3 = _mm256_add_ps(o3, _mm256_mul_ps(r33, s3));
                _mm256_storeu_ps(p3.add(col), o3);

                col += 8;
            }

            while col < d_model {
                let delta = *x_ptr.add(col) - *u_ptr.add(col);
                let s0 = *p0.add(col);
                let s1 = *p1.add(col);
                let s2 = *p2.add(col);
                let s3 = *p3.add(col);
                for (lane, lane_ptr) in [p0, p1, p2, p3].into_iter().enumerate() {
                    let row = &step.h_res[lane];
                    *lane_ptr.add(col) = step.h_post[lane] * delta
                        + row[0] * s0
                        + row[1] * s1
                        + row[2] * s2
                        + row[3] * s3;
                }
                col += 1;
            }
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub unsafe fn mhc_finish_sse41(
        stream: &mut [f32],
        x: &[f32],
        u: &[f32],
        step: &MhcStep,
        d_model: usize,
    ) {
        assert_eq!(stream.len(), 4 * d_model);
        assert_eq!(x.len(), d_model);
        assert_eq!(u.len(), d_model);

        let s_ptr = stream.as_mut_ptr();
        let x_ptr = x.as_ptr();
        let u_ptr = u.as_ptr();

        // SAFETY: SSE4.1 enabled; `stream.len() == 4 * d_model`, `x.len() == u.len() == d_model`.
        // Uses separate IEEE-754 `mul` + `add` in left-associative order for bit-exact parity
        // with `mhc_finish_scalar`.
        unsafe {
            let p0 = s_ptr;
            let p1 = s_ptr.add(d_model);
            let p2 = s_ptr.add(2 * d_model);
            let p3 = s_ptr.add(3 * d_model);

            let hp0 = _mm_set1_ps(step.h_post[0]);
            let hp1 = _mm_set1_ps(step.h_post[1]);
            let hp2 = _mm_set1_ps(step.h_post[2]);
            let hp3 = _mm_set1_ps(step.h_post[3]);

            let r00 = _mm_set1_ps(step.h_res[0][0]);
            let r01 = _mm_set1_ps(step.h_res[0][1]);
            let r02 = _mm_set1_ps(step.h_res[0][2]);
            let r03 = _mm_set1_ps(step.h_res[0][3]);

            let r10 = _mm_set1_ps(step.h_res[1][0]);
            let r11 = _mm_set1_ps(step.h_res[1][1]);
            let r12 = _mm_set1_ps(step.h_res[1][2]);
            let r13 = _mm_set1_ps(step.h_res[1][3]);

            let r20 = _mm_set1_ps(step.h_res[2][0]);
            let r21 = _mm_set1_ps(step.h_res[2][1]);
            let r22 = _mm_set1_ps(step.h_res[2][2]);
            let r23 = _mm_set1_ps(step.h_res[2][3]);

            let r30 = _mm_set1_ps(step.h_res[3][0]);
            let r31 = _mm_set1_ps(step.h_res[3][1]);
            let r32 = _mm_set1_ps(step.h_res[3][2]);
            let r33 = _mm_set1_ps(step.h_res[3][3]);

            let mut col = 0usize;
            while col + 4 <= d_model {
                let delta = _mm_sub_ps(_mm_loadu_ps(x_ptr.add(col)), _mm_loadu_ps(u_ptr.add(col)));
                let s0 = _mm_loadu_ps(p0.add(col));
                let s1 = _mm_loadu_ps(p1.add(col));
                let s2 = _mm_loadu_ps(p2.add(col));
                let s3 = _mm_loadu_ps(p3.add(col));

                let mut o0 = _mm_mul_ps(hp0, delta);
                o0 = _mm_add_ps(o0, _mm_mul_ps(r00, s0));
                o0 = _mm_add_ps(o0, _mm_mul_ps(r01, s1));
                o0 = _mm_add_ps(o0, _mm_mul_ps(r02, s2));
                o0 = _mm_add_ps(o0, _mm_mul_ps(r03, s3));
                _mm_storeu_ps(p0.add(col), o0);

                let mut o1 = _mm_mul_ps(hp1, delta);
                o1 = _mm_add_ps(o1, _mm_mul_ps(r10, s0));
                o1 = _mm_add_ps(o1, _mm_mul_ps(r11, s1));
                o1 = _mm_add_ps(o1, _mm_mul_ps(r12, s2));
                o1 = _mm_add_ps(o1, _mm_mul_ps(r13, s3));
                _mm_storeu_ps(p1.add(col), o1);

                let mut o2 = _mm_mul_ps(hp2, delta);
                o2 = _mm_add_ps(o2, _mm_mul_ps(r20, s0));
                o2 = _mm_add_ps(o2, _mm_mul_ps(r21, s1));
                o2 = _mm_add_ps(o2, _mm_mul_ps(r22, s2));
                o2 = _mm_add_ps(o2, _mm_mul_ps(r23, s3));
                _mm_storeu_ps(p2.add(col), o2);

                let mut o3 = _mm_mul_ps(hp3, delta);
                o3 = _mm_add_ps(o3, _mm_mul_ps(r30, s0));
                o3 = _mm_add_ps(o3, _mm_mul_ps(r31, s1));
                o3 = _mm_add_ps(o3, _mm_mul_ps(r32, s2));
                o3 = _mm_add_ps(o3, _mm_mul_ps(r33, s3));
                _mm_storeu_ps(p3.add(col), o3);

                col += 4;
            }

            while col < d_model {
                let delta = *x_ptr.add(col) - *u_ptr.add(col);
                let s0 = *p0.add(col);
                let s1 = *p1.add(col);
                let s2 = *p2.add(col);
                let s3 = *p3.add(col);
                for (lane, lane_ptr) in [p0, p1, p2, p3].into_iter().enumerate() {
                    let row = &step.h_res[lane];
                    *lane_ptr.add(col) = step.h_post[lane] * delta
                        + row[0] * s0
                        + row[1] * s1
                        + row[2] * s2
                        + row[3] * s3;
                }
                col += 1;
            }
        }
    }

    /// Converts 16 signed `i8` lanes in `v` to `f32`, multiplies by `vscale`, and stores 16 floats at `dst`.
    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn store_i8x16_scaled_sse41(v: __m128i, vscale: __m128, dst: *mut f32) {
        // SAFETY: Caller guarantees SSE4.1 support and `dst` writable for 16 floats.
        unsafe {
            let f0 = _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(v)), vscale);
            let f1 = _mm_mul_ps(
                _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128::<4>(v))),
                vscale,
            );
            let f2 = _mm_mul_ps(
                _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128::<8>(v))),
                vscale,
            );
            let f3 = _mm_mul_ps(
                _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128::<12>(v))),
                vscale,
            );
            _mm_storeu_ps(dst, f0);
            _mm_storeu_ps(dst.add(4), f1);
            _mm_storeu_ps(dst.add(8), f2);
            _mm_storeu_ps(dst.add(12), f3);
        }
    }

    /// Converts 16 signed `i8` lanes in `v` to `f32`, multiplies by `vscale`, and stores 16 floats at `dst`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn store_i8x16_scaled_avx2(v: __m128i, vscale: __m256, dst: *mut f32) {
        // SAFETY: Caller guarantees AVX2 support and `dst` writable for 16 floats.
        unsafe {
            let f_lo = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v)), vscale);
            let f_hi = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(v))),
                vscale,
            );
            _mm256_storeu_ps(dst, f_lo);
            _mm256_storeu_ps(dst.add(8), f_hi);
        }
    }

    #[target_feature(enable = "ssse3,sse4.1")]
    #[allow(clippy::too_many_lines)]
    pub unsafe fn qmat_row_float_sse41(mmap: &[u8], mat: &QMat, row: usize, out: &mut [f32]) {
        assert!(row < mat.rows);
        assert!(out.len() >= mat.cols);

        let g = mat.group_size;
        let n_g = mat.n_groups;
        let group_bytes = (g * usize::from(mat.bits)) / 8;
        let row_idx = mat.row_indices(mmap, row);
        let row_nf = &mat.nf[row * n_g..(row + 1) * n_g];
        let inv_sqrt_g = 1.0 / (g as f32).sqrt();

        let mut tail_buf = [0.0f32; 128];
        assert!(g <= tail_buf.len());

        // SAFETY: SSSE3+SSE4.1 enabled; slice bounds verified above; unaligned loads/stores used throughout.
        unsafe {
            let lut = _mm_loadu_si128(mat.table.as_ptr().cast::<__m128i>());
            let cq2_mask = _mm_set1_epi8(0x03);
            let nibble_mask = _mm_set1_epi8(0x0F);

            for gi in 0..n_g {
                let scale = row_nf[gi] * inv_sqrt_g;
                let vscale = _mm_set1_ps(scale);
                let packed = &row_idx[gi * group_bytes..(gi + 1) * group_bytes];
                let dst_start = gi * g;
                let full_group = dst_start + g <= mat.cols;
                let dst = if full_group {
                    &mut out[dst_start..dst_start + g]
                } else {
                    &mut tail_buf[..g]
                };

                let p_ptr = packed.as_ptr();
                let dst_ptr = dst.as_mut_ptr();
                let mut byte_idx = 0usize;

                match mat.bits {
                    2 => {
                        assert!(dst.len() >= group_bytes * 4);
                        while byte_idx + 16 <= group_bytes {
                            let p = _mm_loadu_si128(p_ptr.add(byte_idx).cast::<__m128i>());
                            let w0 = _mm_shuffle_epi8(lut, _mm_and_si128(p, cq2_mask));
                            let w1 = _mm_shuffle_epi8(
                                lut,
                                _mm_and_si128(_mm_srli_epi16::<2>(p), cq2_mask),
                            );
                            let w2 = _mm_shuffle_epi8(
                                lut,
                                _mm_and_si128(_mm_srli_epi16::<4>(p), cq2_mask),
                            );
                            let w3 = _mm_shuffle_epi8(
                                lut,
                                _mm_and_si128(_mm_srli_epi16::<6>(p), cq2_mask),
                            );

                            let w01_lo = _mm_unpacklo_epi8(w0, w1);
                            let w23_lo = _mm_unpacklo_epi8(w2, w3);
                            let w01_hi = _mm_unpackhi_epi8(w0, w1);
                            let w23_hi = _mm_unpackhi_epi8(w2, w3);

                            let v0 = _mm_unpacklo_epi16(w01_lo, w23_lo);
                            let v1 = _mm_unpackhi_epi16(w01_lo, w23_lo);
                            let v2 = _mm_unpacklo_epi16(w01_hi, w23_hi);
                            let v3 = _mm_unpackhi_epi16(w01_hi, w23_hi);

                            let d = dst_ptr.add(byte_idx * 4);
                            store_i8x16_scaled_sse41(v0, vscale, d);
                            store_i8x16_scaled_sse41(v1, vscale, d.add(16));
                            store_i8x16_scaled_sse41(v2, vscale, d.add(32));
                            store_i8x16_scaled_sse41(v3, vscale, d.add(48));
                            byte_idx += 16;
                        }
                        if byte_idx < group_bytes {
                            let scaled_table = [
                                f32::from(mat.table[0]) * scale,
                                f32::from(mat.table[1]) * scale,
                                f32::from(mat.table[2]) * scale,
                                f32::from(mat.table[3]) * scale,
                            ];
                            unpack_cq2_scaled_scalar(
                                &packed[byte_idx..],
                                &scaled_table,
                                &mut dst[byte_idx * 4..],
                            );
                        }
                    }
                    4 => {
                        assert!(dst.len() >= group_bytes * 2);
                        while byte_idx + 16 <= group_bytes {
                            let p = _mm_loadu_si128(p_ptr.add(byte_idx).cast::<__m128i>());
                            let w_even = _mm_shuffle_epi8(lut, _mm_and_si128(p, nibble_mask));
                            let w_odd = _mm_shuffle_epi8(
                                lut,
                                _mm_and_si128(_mm_srli_epi16::<4>(p), nibble_mask),
                            );

                            let v0 = _mm_unpacklo_epi8(w_even, w_odd);
                            let v1 = _mm_unpackhi_epi8(w_even, w_odd);

                            let d = dst_ptr.add(byte_idx * 2);
                            store_i8x16_scaled_sse41(v0, vscale, d);
                            store_i8x16_scaled_sse41(v1, vscale, d.add(16));
                            byte_idx += 16;
                        }
                        if byte_idx < group_bytes {
                            let mut scaled_table = [0.0f32; 16];
                            for i in 0..16 {
                                scaled_table[i] = f32::from(mat.table[i]) * scale;
                            }
                            unpack_cq4_scaled_scalar(
                                &packed[byte_idx..],
                                &scaled_table,
                                &mut dst[byte_idx * 2..],
                            );
                        }
                    }
                    other => unreachable!("unsupported CQ bit width {other}"),
                }

                fwht_sse41(dst);

                if !full_group {
                    let copy_len = mat.cols - dst_start;
                    out[dst_start..dst_start + copy_len].copy_from_slice(&tail_buf[..copy_len]);
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_lines)]
    pub unsafe fn qmat_row_float_avx2(mmap: &[u8], mat: &QMat, row: usize, out: &mut [f32]) {
        assert!(row < mat.rows);
        assert!(out.len() >= mat.cols);

        let g = mat.group_size;
        let n_g = mat.n_groups;
        let group_bytes = (g * usize::from(mat.bits)) / 8;
        let row_idx = mat.row_indices(mmap, row);
        let row_nf = &mat.nf[row * n_g..(row + 1) * n_g];
        let inv_sqrt_g = 1.0 / (g as f32).sqrt();

        let mut tail_buf = [0.0f32; 128];
        assert!(g <= tail_buf.len());

        // SAFETY: AVX2 enabled; slice bounds verified above; unaligned loads/stores used throughout.
        unsafe {
            let lut128 = _mm_loadu_si128(mat.table.as_ptr().cast::<__m128i>());
            let lut256 = _mm256_broadcastsi128_si256(lut128);
            let cq2_mask_256 = _mm256_set1_epi8(0x03);
            let nibble_mask_256 = _mm256_set1_epi8(0x0F);
            let cq2_mask_128 = _mm_set1_epi8(0x03);
            let nibble_mask_128 = _mm_set1_epi8(0x0F);

            for gi in 0..n_g {
                let scale = row_nf[gi] * inv_sqrt_g;
                let vscale = _mm256_set1_ps(scale);
                let packed = &row_idx[gi * group_bytes..(gi + 1) * group_bytes];
                let dst_start = gi * g;
                let full_group = dst_start + g <= mat.cols;
                let dst = if full_group {
                    &mut out[dst_start..dst_start + g]
                } else {
                    &mut tail_buf[..g]
                };

                let p_ptr = packed.as_ptr();
                let dst_ptr = dst.as_mut_ptr();
                let mut byte_idx = 0usize;

                match mat.bits {
                    2 => {
                        assert!(dst.len() >= group_bytes * 4);
                        while byte_idx + 32 <= group_bytes {
                            let p = _mm256_loadu_si256(p_ptr.add(byte_idx).cast::<__m256i>());
                            let w0 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(p, cq2_mask_256));
                            let w1 = _mm256_shuffle_epi8(
                                lut256,
                                _mm256_and_si256(_mm256_srli_epi16::<2>(p), cq2_mask_256),
                            );
                            let w2 = _mm256_shuffle_epi8(
                                lut256,
                                _mm256_and_si256(_mm256_srli_epi16::<4>(p), cq2_mask_256),
                            );
                            let w3 = _mm256_shuffle_epi8(
                                lut256,
                                _mm256_and_si256(_mm256_srli_epi16::<6>(p), cq2_mask_256),
                            );

                            let w01_lo = _mm256_unpacklo_epi8(w0, w1);
                            let w23_lo = _mm256_unpacklo_epi8(w2, w3);
                            let w01_hi = _mm256_unpackhi_epi8(w0, w1);
                            let w23_hi = _mm256_unpackhi_epi8(w2, w3);

                            // In-lane unpacks:
                            // v0 = [0..16 | 64..80], v1 = [16..32 | 80..96],
                            // v2 = [32..48 | 96..112], v3 = [48..64 | 112..128]
                            let v0 = _mm256_unpacklo_epi16(w01_lo, w23_lo);
                            let v1 = _mm256_unpackhi_epi16(w01_lo, w23_lo);
                            let v2 = _mm256_unpacklo_epi16(w01_hi, w23_hi);
                            let v3 = _mm256_unpackhi_epi16(w01_hi, w23_hi);

                            let d = dst_ptr.add(byte_idx * 4);
                            store_i8x16_scaled_avx2(_mm256_castsi256_si128(v0), vscale, d);
                            store_i8x16_scaled_avx2(_mm256_castsi256_si128(v1), vscale, d.add(16));
                            store_i8x16_scaled_avx2(_mm256_castsi256_si128(v2), vscale, d.add(32));
                            store_i8x16_scaled_avx2(_mm256_castsi256_si128(v3), vscale, d.add(48));
                            store_i8x16_scaled_avx2(
                                _mm256_extracti128_si256::<1>(v0),
                                vscale,
                                d.add(64),
                            );
                            store_i8x16_scaled_avx2(
                                _mm256_extracti128_si256::<1>(v1),
                                vscale,
                                d.add(80),
                            );
                            store_i8x16_scaled_avx2(
                                _mm256_extracti128_si256::<1>(v2),
                                vscale,
                                d.add(96),
                            );
                            store_i8x16_scaled_avx2(
                                _mm256_extracti128_si256::<1>(v3),
                                vscale,
                                d.add(112),
                            );
                            byte_idx += 32;
                        }
                        if byte_idx + 16 <= group_bytes {
                            let p = _mm_loadu_si128(p_ptr.add(byte_idx).cast::<__m128i>());
                            let w0 = _mm_shuffle_epi8(lut128, _mm_and_si128(p, cq2_mask_128));
                            let w1 = _mm_shuffle_epi8(
                                lut128,
                                _mm_and_si128(_mm_srli_epi16::<2>(p), cq2_mask_128),
                            );
                            let w2 = _mm_shuffle_epi8(
                                lut128,
                                _mm_and_si128(_mm_srli_epi16::<4>(p), cq2_mask_128),
                            );
                            let w3 = _mm_shuffle_epi8(
                                lut128,
                                _mm_and_si128(_mm_srli_epi16::<6>(p), cq2_mask_128),
                            );

                            let w01_lo = _mm_unpacklo_epi8(w0, w1);
                            let w23_lo = _mm_unpacklo_epi8(w2, w3);
                            let w01_hi = _mm_unpackhi_epi8(w0, w1);
                            let w23_hi = _mm_unpackhi_epi8(w2, w3);

                            let v0 = _mm_unpacklo_epi16(w01_lo, w23_lo);
                            let v1 = _mm_unpackhi_epi16(w01_lo, w23_lo);
                            let v2 = _mm_unpacklo_epi16(w01_hi, w23_hi);
                            let v3 = _mm_unpackhi_epi16(w01_hi, w23_hi);

                            let d = dst_ptr.add(byte_idx * 4);
                            store_i8x16_scaled_avx2(v0, vscale, d);
                            store_i8x16_scaled_avx2(v1, vscale, d.add(16));
                            store_i8x16_scaled_avx2(v2, vscale, d.add(32));
                            store_i8x16_scaled_avx2(v3, vscale, d.add(48));
                            byte_idx += 16;
                        }
                        if byte_idx < group_bytes {
                            let scaled_table = [
                                f32::from(mat.table[0]) * scale,
                                f32::from(mat.table[1]) * scale,
                                f32::from(mat.table[2]) * scale,
                                f32::from(mat.table[3]) * scale,
                            ];
                            unpack_cq2_scaled_scalar(
                                &packed[byte_idx..],
                                &scaled_table,
                                &mut dst[byte_idx * 4..],
                            );
                        }
                    }
                    4 => {
                        assert!(dst.len() >= group_bytes * 2);
                        while byte_idx + 32 <= group_bytes {
                            let p = _mm256_loadu_si256(p_ptr.add(byte_idx).cast::<__m256i>());
                            let w_even =
                                _mm256_shuffle_epi8(lut256, _mm256_and_si256(p, nibble_mask_256));
                            let w_odd = _mm256_shuffle_epi8(
                                lut256,
                                _mm256_and_si256(_mm256_srli_epi16::<4>(p), nibble_mask_256),
                            );

                            // In-lane unpacks: u_lo = [0..16 | 32..48], u_hi = [16..32 | 48..64].
                            let u_lo = _mm256_unpacklo_epi8(w_even, w_odd);
                            let u_hi = _mm256_unpackhi_epi8(w_even, w_odd);

                            let d = dst_ptr.add(byte_idx * 2);
                            store_i8x16_scaled_avx2(_mm256_castsi256_si128(u_lo), vscale, d);
                            store_i8x16_scaled_avx2(
                                _mm256_castsi256_si128(u_hi),
                                vscale,
                                d.add(16),
                            );
                            store_i8x16_scaled_avx2(
                                _mm256_extracti128_si256::<1>(u_lo),
                                vscale,
                                d.add(32),
                            );
                            store_i8x16_scaled_avx2(
                                _mm256_extracti128_si256::<1>(u_hi),
                                vscale,
                                d.add(48),
                            );
                            byte_idx += 32;
                        }
                        if byte_idx + 16 <= group_bytes {
                            let p = _mm_loadu_si128(p_ptr.add(byte_idx).cast::<__m128i>());
                            let w_even =
                                _mm_shuffle_epi8(lut128, _mm_and_si128(p, nibble_mask_128));
                            let w_odd = _mm_shuffle_epi8(
                                lut128,
                                _mm_and_si128(_mm_srli_epi16::<4>(p), nibble_mask_128),
                            );

                            let v0 = _mm_unpacklo_epi8(w_even, w_odd);
                            let v1 = _mm_unpackhi_epi8(w_even, w_odd);

                            let d = dst_ptr.add(byte_idx * 2);
                            store_i8x16_scaled_avx2(v0, vscale, d);
                            store_i8x16_scaled_avx2(v1, vscale, d.add(16));
                            byte_idx += 16;
                        }
                        if byte_idx < group_bytes {
                            let mut scaled_table = [0.0f32; 16];
                            for i in 0..16 {
                                scaled_table[i] = f32::from(mat.table[i]) * scale;
                            }
                            unpack_cq4_scaled_scalar(
                                &packed[byte_idx..],
                                &scaled_table,
                                &mut dst[byte_idx * 2..],
                            );
                        }
                    }
                    other => unreachable!("unsupported CQ bit width {other}"),
                }

                fwht_avx2(dst);

                if !full_group {
                    let copy_len = mat.cols - dst_start;
                    out[dst_start..dst_start + copy_len].copy_from_slice(&tail_buf[..copy_len]);
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
pub(crate) mod simd_aarch64 {
    use std::arch::aarch64::{
        float32x4_t, float64x2_t, int8x16_t, int32x4_t, uint8x16_t, vabsq_f32, vadd_f32, vaddq_f32,
        vaddq_f64, vaddq_s32, vaddvq_f32, vaddvq_f64, vaddvq_s32, vandq_u8, vandq_u32, vcltzq_f32,
        vcombine_f32, vcvt_f32_f64, vcvt_f64_f32, vcvt_high_f32_f64, vcvt_high_f64_f32,
        vcvtq_f32_s32, vcvtq_f64_s64, vcvtq_s32_f32, vdivq_f32, vdotq_s32, vdupq_n_f32,
        vdupq_n_f64, vdupq_n_s32, vdupq_n_u8, vdupq_n_u32, vfmaq_f32, vfmaq_f64, vget_high_f32,
        vget_low_f32, vget_low_s8, vget_low_s16, vget_low_s32, vld1q_f32, vld1q_s8, vld1q_u8,
        vld2q_s8, vld4q_s8, vmaxq_f32, vmaxvq_f32, vminq_f32, vmovl_high_s8, vmovl_high_s16,
        vmovl_high_s32, vmovl_s8, vmovl_s16, vmovl_s32, vmull_high_s8, vmull_s8, vmulq_f32,
        vmulq_f64, vnegq_f32, vorrq_u32, vpadalq_s16, vpaddq_s32, vqmovn_high_s16, vqmovn_high_s32,
        vqmovn_s16, vqmovn_s32, vqtbl1q_s8, vreinterpretq_f32_s32, vreinterpretq_f32_u32,
        vreinterpretq_s8_s16, vreinterpretq_s16_s8, vreinterpretq_u32_f32, vrndmq_f32, vrndnq_f32,
        vshlq_n_s32, vshrq_n_u8, vst1q_f32, vst1q_f64, vst1q_s8, vsub_f32, vsubq_f32, vtrn1q_f32,
        vtrn2q_f32, vzip1q_s8, vzip1q_s16, vzip2q_s8, vzip2q_s16,
    };

    use super::{
        EXP_C2, EXP_C3, EXP_C4, EXP_C5, EXP_C6, EXP_C7, EXP_HI, EXP_LN2_HI, EXP_LN2_LO, EXP_LO,
        EXP_LOG2E, MhcStep, QuantizedActivation, dot_cq2_group_scalar, dot_cq4_group_scalar,
        fwht_scalar, round_away_from_zero, sigmoid, silu, unpack_cq2_scaled_scalar,
        unpack_cq4_scaled_scalar,
    };
    use crate::cact::QMat;

    /// Pre-deinterleaves `q` for `group_size == 128` via NEON `vld4q_s8` / `vld2q_s8`.
    #[target_feature(enable = "neon")]
    pub unsafe fn deinterleave_g128_neon(q: &[i8], q_cq2: &mut [i8], q_cq4: &mut [i8]) {
        let len = q.len();
        assert_eq!(len % 128, 0);
        assert!(q_cq2.len() >= len && q_cq4.len() >= len);

        let src_ptr = q.as_ptr();
        let cq2_ptr = q_cq2.as_mut_ptr();
        let cq4_ptr = q_cq4.as_mut_ptr();

        // SAFETY: NEON enabled; bounds verified above for every 128-byte group.
        unsafe {
            let mut base = 0usize;
            while base < len {
                let sp = src_ptr.add(base);
                let d2 = cq2_ptr.add(base);

                // CQ2: two 64-byte vld4q_s8 loads -> 4 contiguous 32-byte lanes.
                let lo4 = vld4q_s8(sp);
                let hi4 = vld4q_s8(sp.add(64));
                vst1q_s8(d2, lo4.0);
                vst1q_s8(d2.add(16), hi4.0);
                vst1q_s8(d2.add(32), lo4.1);
                vst1q_s8(d2.add(48), hi4.1);
                vst1q_s8(d2.add(64), lo4.2);
                vst1q_s8(d2.add(80), hi4.2);
                vst1q_s8(d2.add(96), lo4.3);
                vst1q_s8(d2.add(112), hi4.3);

                // CQ4: four 32-byte vld2q_s8 loads -> [evens(64), odds(64)].
                let d4 = cq4_ptr.add(base);
                for chunk in 0..4usize {
                    let pair = vld2q_s8(sp.add(chunk * 32));
                    vst1q_s8(d4.add(chunk * 16), pair.0);
                    vst1q_s8(d4.add(64 + chunk * 16), pair.1);
                }

                base += 128;
            }
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn dot_i8x16_neon(acc: int32x4_t, w: int8x16_t, q: int8x16_t) -> int32x4_t {
        let p_lo = vmull_s8(vget_low_s8(w), vget_low_s8(q));
        let p_hi = vmull_high_s8(w, q);
        vpadalq_s16(vpadalq_s16(acc, p_lo), p_hi)
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dot_cq4_group_neon(packed: &[u8], table: &[i8; 16], q: &[i8]) -> i32 {
        let n_bytes = packed.len();
        assert!(q.len() >= n_bytes * 2);

        let p_ptr = packed.as_ptr();
        let q_ptr = q.as_ptr();

        // SAFETY: NEON enabled; bounds verified above.
        unsafe {
            let lut = vld1q_s8(table.as_ptr());
            let mask_0f = vdupq_n_u8(0x0F);
            let mut acc = vdupq_n_s32(0);
            let mut byte_idx = 0usize;

            while byte_idx + 16 <= n_bytes {
                let p = vld1q_u8(p_ptr.add(byte_idx));
                let w_even = vqtbl1q_s8(lut, vandq_u8(p, mask_0f));
                let w_odd = vqtbl1q_s8(lut, vshrq_n_u8::<4>(p));

                let w0 = vzip1q_s8(w_even, w_odd);
                let w1 = vzip2q_s8(w_even, w_odd);

                let q_base = byte_idx * 2;
                let q0 = vld1q_s8(q_ptr.add(q_base));
                let q1 = vld1q_s8(q_ptr.add(q_base + 16));

                acc = dot_i8x16_neon(acc, w0, q0);
                acc = dot_i8x16_neon(acc, w1, q1);
                byte_idx += 16;
            }

            let mut sum = vaddvq_s32(acc);
            if byte_idx < n_bytes {
                sum += dot_cq4_group_scalar(&packed[byte_idx..], table, &q[byte_idx * 2..]);
            }
            sum
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot_cq4_group_dotprod(packed: &[u8], table: &[i8; 16], q: &[i8]) -> i32 {
        let n_bytes = packed.len();
        assert!(q.len() >= n_bytes * 2);

        let p_ptr = packed.as_ptr();
        let q_ptr = q.as_ptr();

        // SAFETY: NEON+dotprod enabled; bounds verified above.
        unsafe {
            let lut = vld1q_s8(table.as_ptr());
            let mask_0f = vdupq_n_u8(0x0F);
            let mut acc = vdupq_n_s32(0);
            let mut byte_idx = 0usize;

            while byte_idx + 16 <= n_bytes {
                let p = vld1q_u8(p_ptr.add(byte_idx));
                let w_even = vqtbl1q_s8(lut, vandq_u8(p, mask_0f));
                let w_odd = vqtbl1q_s8(lut, vshrq_n_u8::<4>(p));

                let w0 = vzip1q_s8(w_even, w_odd);
                let w1 = vzip2q_s8(w_even, w_odd);

                let q_base = byte_idx * 2;
                let q0 = vld1q_s8(q_ptr.add(q_base));
                let q1 = vld1q_s8(q_ptr.add(q_base + 16));

                acc = vdotq_s32(acc, w0, q0);
                acc = vdotq_s32(acc, w1, q1);
                byte_idx += 16;
            }

            let mut sum = vaddvq_s32(acc);
            if byte_idx < n_bytes {
                sum += dot_cq4_group_scalar(&packed[byte_idx..], table, &q[byte_idx * 2..]);
            }
            sum
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dot_cq2_group_neon(packed: &[u8], table: &[i8; 16], q: &[i8]) -> i32 {
        let n_bytes = packed.len();
        assert!(q.len() >= n_bytes * 4);

        let p_ptr = packed.as_ptr();
        let q_ptr = q.as_ptr();

        // SAFETY: NEON enabled; bounds verified above.
        unsafe {
            let lut = vld1q_s8(table.as_ptr());
            let mask_03 = vdupq_n_u8(0x03);
            let mut acc = vdupq_n_s32(0);
            let mut byte_idx = 0usize;

            while byte_idx + 16 <= n_bytes {
                let p = vld1q_u8(p_ptr.add(byte_idx));
                let w0 = vqtbl1q_s8(lut, vandq_u8(p, mask_03));
                let w1 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<2>(p), mask_03));
                let w2 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<4>(p), mask_03));
                let w3 = vqtbl1q_s8(lut, vshrq_n_u8::<6>(p));

                let w01_lo = vreinterpretq_s16_s8(vzip1q_s8(w0, w1));
                let w23_lo = vreinterpretq_s16_s8(vzip1q_s8(w2, w3));
                let w01_hi = vreinterpretq_s16_s8(vzip2q_s8(w0, w1));
                let w23_hi = vreinterpretq_s16_s8(vzip2q_s8(w2, w3));

                let v0 = vreinterpretq_s8_s16(vzip1q_s16(w01_lo, w23_lo));
                let v1 = vreinterpretq_s8_s16(vzip2q_s16(w01_lo, w23_lo));
                let v2 = vreinterpretq_s8_s16(vzip1q_s16(w01_hi, w23_hi));
                let v3 = vreinterpretq_s8_s16(vzip2q_s16(w01_hi, w23_hi));

                let q_base = byte_idx * 4;
                acc = dot_i8x16_neon(acc, v0, vld1q_s8(q_ptr.add(q_base)));
                acc = dot_i8x16_neon(acc, v1, vld1q_s8(q_ptr.add(q_base + 16)));
                acc = dot_i8x16_neon(acc, v2, vld1q_s8(q_ptr.add(q_base + 32)));
                acc = dot_i8x16_neon(acc, v3, vld1q_s8(q_ptr.add(q_base + 48)));
                byte_idx += 16;
            }

            let mut sum = vaddvq_s32(acc);
            if byte_idx < n_bytes {
                sum += dot_cq2_group_scalar(&packed[byte_idx..], table, &q[byte_idx * 4..]);
            }
            sum
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot_cq2_group_dotprod(packed: &[u8], table: &[i8; 16], q: &[i8]) -> i32 {
        let n_bytes = packed.len();
        assert!(q.len() >= n_bytes * 4);

        let p_ptr = packed.as_ptr();
        let q_ptr = q.as_ptr();

        // SAFETY: NEON+dotprod enabled; bounds verified above.
        unsafe {
            let lut = vld1q_s8(table.as_ptr());
            let mask_03 = vdupq_n_u8(0x03);
            let mut acc = vdupq_n_s32(0);
            let mut byte_idx = 0usize;

            while byte_idx + 16 <= n_bytes {
                let p = vld1q_u8(p_ptr.add(byte_idx));
                let w0 = vqtbl1q_s8(lut, vandq_u8(p, mask_03));
                let w1 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<2>(p), mask_03));
                let w2 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<4>(p), mask_03));
                let w3 = vqtbl1q_s8(lut, vshrq_n_u8::<6>(p));

                let w01_lo = vreinterpretq_s16_s8(vzip1q_s8(w0, w1));
                let w23_lo = vreinterpretq_s16_s8(vzip1q_s8(w2, w3));
                let w01_hi = vreinterpretq_s16_s8(vzip2q_s8(w0, w1));
                let w23_hi = vreinterpretq_s16_s8(vzip2q_s8(w2, w3));

                let v0 = vreinterpretq_s8_s16(vzip1q_s16(w01_lo, w23_lo));
                let v1 = vreinterpretq_s8_s16(vzip2q_s16(w01_lo, w23_lo));
                let v2 = vreinterpretq_s8_s16(vzip1q_s16(w01_hi, w23_hi));
                let v3 = vreinterpretq_s8_s16(vzip2q_s16(w01_hi, w23_hi));

                let q_base = byte_idx * 4;
                acc = vdotq_s32(acc, v0, vld1q_s8(q_ptr.add(q_base)));
                acc = vdotq_s32(acc, v1, vld1q_s8(q_ptr.add(q_base + 16)));
                acc = vdotq_s32(acc, v2, vld1q_s8(q_ptr.add(q_base + 32)));
                acc = vdotq_s32(acc, v3, vld1q_s8(q_ptr.add(q_base + 48)));
                byte_idx += 16;
            }

            let mut sum = vaddvq_s32(acc);
            if byte_idx < n_bytes {
                sum += dot_cq2_group_scalar(&packed[byte_idx..], table, &q[byte_idx * 4..]);
            }
            sum
        }
    }

    /// Computes one CQ2 128-element group dot product (as 4 × `i32` lanes) via dotprod without `vzip` shuffles.
    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn cq2_group128_vec_dotprod(
        p_ptr: *const u8,
        q0_lo: int8x16_t,
        q0_hi: int8x16_t,
        q1_lo: int8x16_t,
        q1_hi: int8x16_t,
        q2_lo: int8x16_t,
        q2_hi: int8x16_t,
        q3_lo: int8x16_t,
        q3_hi: int8x16_t,
        lut: int8x16_t,
        mask_03: uint8x16_t,
    ) -> int32x4_t {
        // SAFETY: NEON+dotprod enabled; caller guarantees `p_ptr` readable for 32 bytes.
        unsafe {
            let mut acc = vdupq_n_s32(0);
            let p0 = vld1q_u8(p_ptr);
            acc = vdotq_s32(acc, vqtbl1q_s8(lut, vandq_u8(p0, mask_03)), q0_lo);
            acc = vdotq_s32(
                acc,
                vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<2>(p0), mask_03)),
                q1_lo,
            );
            acc = vdotq_s32(
                acc,
                vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<4>(p0), mask_03)),
                q2_lo,
            );
            acc = vdotq_s32(acc, vqtbl1q_s8(lut, vshrq_n_u8::<6>(p0)), q3_lo);

            let p1 = vld1q_u8(p_ptr.add(16));
            acc = vdotq_s32(acc, vqtbl1q_s8(lut, vandq_u8(p1, mask_03)), q0_hi);
            acc = vdotq_s32(
                acc,
                vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<2>(p1), mask_03)),
                q1_hi,
            );
            acc = vdotq_s32(
                acc,
                vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<4>(p1), mask_03)),
                q2_hi,
            );
            vdotq_s32(acc, vqtbl1q_s8(lut, vshrq_n_u8::<6>(p1)), q3_hi)
        }
    }

    /// Computes one CQ4 128-element group dot product (as 4 × `i32` lanes) via dotprod without `vzip` shuffles.
    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn cq4_group128_vec_dotprod(
        p_ptr: *const u8,
        q_ev0: int8x16_t,
        q_ev1: int8x16_t,
        q_ev2: int8x16_t,
        q_ev3: int8x16_t,
        q_od0: int8x16_t,
        q_od1: int8x16_t,
        q_od2: int8x16_t,
        q_od3: int8x16_t,
        lut: int8x16_t,
        mask_0f: uint8x16_t,
    ) -> int32x4_t {
        // SAFETY: NEON+dotprod enabled; caller guarantees `p_ptr` readable for 64 bytes.
        unsafe {
            let mut acc = vdupq_n_s32(0);
            let p0 = vld1q_u8(p_ptr);
            acc = vdotq_s32(acc, vqtbl1q_s8(lut, vandq_u8(p0, mask_0f)), q_ev0);
            acc = vdotq_s32(acc, vqtbl1q_s8(lut, vshrq_n_u8::<4>(p0)), q_od0);

            let p1 = vld1q_u8(p_ptr.add(16));
            acc = vdotq_s32(acc, vqtbl1q_s8(lut, vandq_u8(p1, mask_0f)), q_ev1);
            acc = vdotq_s32(acc, vqtbl1q_s8(lut, vshrq_n_u8::<4>(p1)), q_od1);

            let p2 = vld1q_u8(p_ptr.add(32));
            acc = vdotq_s32(acc, vqtbl1q_s8(lut, vandq_u8(p2, mask_0f)), q_ev2);
            acc = vdotq_s32(acc, vqtbl1q_s8(lut, vshrq_n_u8::<4>(p2)), q_od2);

            let p3 = vld1q_u8(p_ptr.add(48));
            acc = vdotq_s32(acc, vqtbl1q_s8(lut, vandq_u8(p3, mask_0f)), q_ev3);
            vdotq_s32(acc, vqtbl1q_s8(lut, vshrq_n_u8::<4>(p3)), q_od3)
        }
    }

    /// Computes one CQ2 128-element group dot product (as 4 × `i32` lanes) via baseline NEON without `vzip` shuffles.
    #[inline]
    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn cq2_group128_vec_neon(
        p_ptr: *const u8,
        q0_lo: int8x16_t,
        q0_hi: int8x16_t,
        q1_lo: int8x16_t,
        q1_hi: int8x16_t,
        q2_lo: int8x16_t,
        q2_hi: int8x16_t,
        q3_lo: int8x16_t,
        q3_hi: int8x16_t,
        lut: int8x16_t,
        mask_03: uint8x16_t,
    ) -> int32x4_t {
        // SAFETY: NEON enabled; caller guarantees `p_ptr` readable for 32 bytes.
        unsafe {
            let mut acc = vdupq_n_s32(0);
            let p0 = vld1q_u8(p_ptr);
            acc = dot_i8x16_neon(acc, vqtbl1q_s8(lut, vandq_u8(p0, mask_03)), q0_lo);
            acc = dot_i8x16_neon(
                acc,
                vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<2>(p0), mask_03)),
                q1_lo,
            );
            acc = dot_i8x16_neon(
                acc,
                vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<4>(p0), mask_03)),
                q2_lo,
            );
            acc = dot_i8x16_neon(acc, vqtbl1q_s8(lut, vshrq_n_u8::<6>(p0)), q3_lo);

            let p1 = vld1q_u8(p_ptr.add(16));
            acc = dot_i8x16_neon(acc, vqtbl1q_s8(lut, vandq_u8(p1, mask_03)), q0_hi);
            acc = dot_i8x16_neon(
                acc,
                vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<2>(p1), mask_03)),
                q1_hi,
            );
            acc = dot_i8x16_neon(
                acc,
                vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<4>(p1), mask_03)),
                q2_hi,
            );
            dot_i8x16_neon(acc, vqtbl1q_s8(lut, vshrq_n_u8::<6>(p1)), q3_hi)
        }
    }

    /// Computes one CQ4 128-element group dot product (as 4 × `i32` lanes) via baseline NEON without `vzip` shuffles.
    #[inline]
    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn cq4_group128_vec_neon(
        p_ptr: *const u8,
        q_ev0: int8x16_t,
        q_ev1: int8x16_t,
        q_ev2: int8x16_t,
        q_ev3: int8x16_t,
        q_od0: int8x16_t,
        q_od1: int8x16_t,
        q_od2: int8x16_t,
        q_od3: int8x16_t,
        lut: int8x16_t,
        mask_0f: uint8x16_t,
    ) -> int32x4_t {
        // SAFETY: NEON enabled; caller guarantees `p_ptr` readable for 64 bytes.
        unsafe {
            let mut acc = vdupq_n_s32(0);
            let p0 = vld1q_u8(p_ptr);
            acc = dot_i8x16_neon(acc, vqtbl1q_s8(lut, vandq_u8(p0, mask_0f)), q_ev0);
            acc = dot_i8x16_neon(acc, vqtbl1q_s8(lut, vshrq_n_u8::<4>(p0)), q_od0);

            let p1 = vld1q_u8(p_ptr.add(16));
            acc = dot_i8x16_neon(acc, vqtbl1q_s8(lut, vandq_u8(p1, mask_0f)), q_ev1);
            acc = dot_i8x16_neon(acc, vqtbl1q_s8(lut, vshrq_n_u8::<4>(p1)), q_od1);

            let p2 = vld1q_u8(p_ptr.add(32));
            acc = dot_i8x16_neon(acc, vqtbl1q_s8(lut, vandq_u8(p2, mask_0f)), q_ev2);
            acc = dot_i8x16_neon(acc, vqtbl1q_s8(lut, vshrq_n_u8::<4>(p2)), q_od2);

            let p3 = vld1q_u8(p_ptr.add(48));
            acc = dot_i8x16_neon(acc, vqtbl1q_s8(lut, vandq_u8(p3, mask_0f)), q_ev3);
            dot_i8x16_neon(acc, vqtbl1q_s8(lut, vshrq_n_u8::<4>(p3)), q_od3)
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn accum4_f64_neon(
        v0: int32x4_t,
        v1: int32x4_t,
        v2: int32x4_t,
        v3: int32x4_t,
        nf_quad: *const f32,
        gi: usize,
        n_g: usize,
        use_tiled: bool,
        scale: f32,
        acc_lo: &mut float64x2_t,
        acc_hi: &mut float64x2_t,
    ) {
        // SAFETY: NEON enabled; caller verified `nf_quad` bounds.
        unsafe {
            let dots = vpaddq_s32(vpaddq_s32(v0, v1), vpaddq_s32(v2, v3));
            let dots_lo = vcvtq_f64_s64(vmovl_s32(vget_low_s32(dots)));
            let dots_hi = vcvtq_f64_s64(vmovl_high_s32(dots));
            let (nf_lo, nf_hi) = if use_tiled {
                let nf_f32 = vld1q_f32(nf_quad.add(gi * 4));
                (
                    vcvt_f64_f32(vget_low_f32(nf_f32)),
                    vcvt_high_f64_f32(nf_f32),
                )
            } else {
                let nf_arr = [
                    *nf_quad.add(gi),
                    *nf_quad.add(n_g + gi),
                    *nf_quad.add(2 * n_g + gi),
                    *nf_quad.add(3 * n_g + gi),
                ];
                let nf_f32 = vld1q_f32(nf_arr.as_ptr());
                (
                    vcvt_f64_f32(vget_low_f32(nf_f32)),
                    vcvt_high_f64_f32(nf_f32),
                )
            };
            let scale_pd = vdupq_n_f64(f64::from(scale));
            *acc_lo = vfmaq_f64(*acc_lo, vmulq_f64(dots_lo, nf_lo), scale_pd);
            *acc_hi = vfmaq_f64(*acc_hi, vmulq_f64(dots_hi, nf_hi), scale_pd);
        }
    }

    /// Fast 4-row-unrolled NEON+dotprod path for `group_size == 128` using pre-deinterleaved activations.
    #[target_feature(enable = "neon,dotprod")]
    #[allow(clippy::too_many_lines)]
    unsafe fn qmat_vec_slice_dotprod_g128_fast(
        indices: &[u8],
        mat: &QMat,
        row_start: usize,
        row_count: usize,
        act: &QuantizedActivation,
        out: &mut [f32],
    ) {
        let n_g = mat.n_groups;
        let in_pad = n_g * 128;
        let row_bytes = mat.row_bytes;
        let row_end = row_start
            .checked_add(row_count)
            .expect("qmat_vec_slice row range overflow");
        assert!(row_end <= mat.rows);
        assert!(row_bytes >= n_g * ((128 * usize::from(mat.bits)) / 8));
        assert!(indices.len() >= row_end * row_bytes);
        assert!(mat.nf.len() >= row_end * n_g);
        assert!(act.has_deinterleaved_g128(in_pad));
        assert!(act.scales.len() >= n_g);
        assert!(out.len() >= row_count);

        let use_tiled = mat.nf_tiled4.len() >= (row_end / 4) * n_g * 4;

        // SAFETY: NEON+dotprod enabled; bounds verified above.
        unsafe {
            let lut = vld1q_s8(mat.table.as_ptr());
            let idx_base = indices.as_ptr();
            let nf_base = mat.nf.as_ptr();
            let nf_tiled_base = mat.nf_tiled4.as_ptr();
            let scales_ptr = act.scales.as_ptr();

            match mat.bits {
                2 => {
                    let q_ptr = act.q_cq2.as_ptr();
                    let mask_03 = vdupq_n_u8(0x03);
                    let mut local_r = 0usize;

                    let lead = if use_tiled {
                        ((4 - (row_start % 4)) % 4).min(row_count)
                    } else {
                        0
                    };
                    while local_r < lead {
                        let r = row_start + local_r;
                        let p = idx_base.add(r * row_bytes);
                        let nf_row = nf_base.add(r * n_g);
                        let mut acc = 0.0f64;
                        for gi in 0..n_g {
                            let qg = q_ptr.add(gi * 128);
                            let v = cq2_group128_vec_dotprod(
                                p.add(gi * 32),
                                vld1q_s8(qg),
                                vld1q_s8(qg.add(16)),
                                vld1q_s8(qg.add(32)),
                                vld1q_s8(qg.add(48)),
                                vld1q_s8(qg.add(64)),
                                vld1q_s8(qg.add(80)),
                                vld1q_s8(qg.add(96)),
                                vld1q_s8(qg.add(112)),
                                lut,
                                mask_03,
                            );
                            let dot = vaddvq_s32(v);
                            acc += f64::from(dot)
                                * f64::from(*nf_row.add(gi))
                                * f64::from(*scales_ptr.add(gi));
                        }
                        out[local_r] = acc as f32;
                        local_r += 1;
                    }

                    while local_r + 4 <= row_count {
                        let r0 = row_start + local_r;
                        let p0 = idx_base.add(r0 * row_bytes);
                        let p1 = p0.add(row_bytes);
                        let p2 = p1.add(row_bytes);
                        let p3 = p2.add(row_bytes);
                        let nf_quad = if use_tiled {
                            nf_tiled_base.add((r0 / 4) * n_g * 4)
                        } else {
                            nf_base.add(r0 * n_g)
                        };

                        let mut acc_lo = vdupq_n_f64(0.0);
                        let mut acc_hi = vdupq_n_f64(0.0);
                        for gi in 0..n_g {
                            let qg = q_ptr.add(gi * 128);
                            let q0_lo = vld1q_s8(qg);
                            let q0_hi = vld1q_s8(qg.add(16));
                            let q1_lo = vld1q_s8(qg.add(32));
                            let q1_hi = vld1q_s8(qg.add(48));
                            let q2_lo = vld1q_s8(qg.add(64));
                            let q2_hi = vld1q_s8(qg.add(80));
                            let q3_lo = vld1q_s8(qg.add(96));
                            let q3_hi = vld1q_s8(qg.add(112));

                            let off = gi * 32;
                            let v0 = cq2_group128_vec_dotprod(
                                p0.add(off),
                                q0_lo,
                                q0_hi,
                                q1_lo,
                                q1_hi,
                                q2_lo,
                                q2_hi,
                                q3_lo,
                                q3_hi,
                                lut,
                                mask_03,
                            );
                            let v1 = cq2_group128_vec_dotprod(
                                p1.add(off),
                                q0_lo,
                                q0_hi,
                                q1_lo,
                                q1_hi,
                                q2_lo,
                                q2_hi,
                                q3_lo,
                                q3_hi,
                                lut,
                                mask_03,
                            );
                            let v2 = cq2_group128_vec_dotprod(
                                p2.add(off),
                                q0_lo,
                                q0_hi,
                                q1_lo,
                                q1_hi,
                                q2_lo,
                                q2_hi,
                                q3_lo,
                                q3_hi,
                                lut,
                                mask_03,
                            );
                            let v3 = cq2_group128_vec_dotprod(
                                p3.add(off),
                                q0_lo,
                                q0_hi,
                                q1_lo,
                                q1_hi,
                                q2_lo,
                                q2_hi,
                                q3_lo,
                                q3_hi,
                                lut,
                                mask_03,
                            );
                            accum4_f64_neon(
                                v0,
                                v1,
                                v2,
                                v3,
                                nf_quad,
                                gi,
                                n_g,
                                use_tiled,
                                *scales_ptr.add(gi),
                                &mut acc_lo,
                                &mut acc_hi,
                            );
                        }

                        let mut sums = [0.0f64; 4];
                        vst1q_f64(sums.as_mut_ptr(), acc_lo);
                        vst1q_f64(sums.as_mut_ptr().add(2), acc_hi);
                        out[local_r] = sums[0] as f32;
                        out[local_r + 1] = sums[1] as f32;
                        out[local_r + 2] = sums[2] as f32;
                        out[local_r + 3] = sums[3] as f32;
                        local_r += 4;
                    }

                    while local_r < row_count {
                        let r = row_start + local_r;
                        let p = idx_base.add(r * row_bytes);
                        let nf_row = nf_base.add(r * n_g);
                        let mut acc = 0.0f64;
                        for gi in 0..n_g {
                            let qg = q_ptr.add(gi * 128);
                            let v = cq2_group128_vec_dotprod(
                                p.add(gi * 32),
                                vld1q_s8(qg),
                                vld1q_s8(qg.add(16)),
                                vld1q_s8(qg.add(32)),
                                vld1q_s8(qg.add(48)),
                                vld1q_s8(qg.add(64)),
                                vld1q_s8(qg.add(80)),
                                vld1q_s8(qg.add(96)),
                                vld1q_s8(qg.add(112)),
                                lut,
                                mask_03,
                            );
                            let dot = vaddvq_s32(v);
                            acc += f64::from(dot)
                                * f64::from(*nf_row.add(gi))
                                * f64::from(*scales_ptr.add(gi));
                        }
                        out[local_r] = acc as f32;
                        local_r += 1;
                    }
                }
                4 => {
                    let q_ptr = act.q_cq4.as_ptr();
                    let mask_0f = vdupq_n_u8(0x0F);
                    let mut local_r = 0usize;

                    let lead = if use_tiled {
                        ((4 - (row_start % 4)) % 4).min(row_count)
                    } else {
                        0
                    };
                    while local_r < lead {
                        let r = row_start + local_r;
                        let p = idx_base.add(r * row_bytes);
                        let nf_row = nf_base.add(r * n_g);
                        let mut acc = 0.0f64;
                        for gi in 0..n_g {
                            let qg = q_ptr.add(gi * 128);
                            let v = cq4_group128_vec_dotprod(
                                p.add(gi * 64),
                                vld1q_s8(qg),
                                vld1q_s8(qg.add(16)),
                                vld1q_s8(qg.add(32)),
                                vld1q_s8(qg.add(48)),
                                vld1q_s8(qg.add(64)),
                                vld1q_s8(qg.add(80)),
                                vld1q_s8(qg.add(96)),
                                vld1q_s8(qg.add(112)),
                                lut,
                                mask_0f,
                            );
                            let dot = vaddvq_s32(v);
                            acc += f64::from(dot)
                                * f64::from(*nf_row.add(gi))
                                * f64::from(*scales_ptr.add(gi));
                        }
                        out[local_r] = acc as f32;
                        local_r += 1;
                    }

                    while local_r + 4 <= row_count {
                        let r0 = row_start + local_r;
                        let p0 = idx_base.add(r0 * row_bytes);
                        let p1 = p0.add(row_bytes);
                        let p2 = p1.add(row_bytes);
                        let p3 = p2.add(row_bytes);
                        let nf_quad = if use_tiled {
                            nf_tiled_base.add((r0 / 4) * n_g * 4)
                        } else {
                            nf_base.add(r0 * n_g)
                        };

                        let mut acc_lo = vdupq_n_f64(0.0);
                        let mut acc_hi = vdupq_n_f64(0.0);
                        for gi in 0..n_g {
                            let qg = q_ptr.add(gi * 128);
                            let q_ev0 = vld1q_s8(qg);
                            let q_ev1 = vld1q_s8(qg.add(16));
                            let q_ev2 = vld1q_s8(qg.add(32));
                            let q_ev3 = vld1q_s8(qg.add(48));
                            let q_od0 = vld1q_s8(qg.add(64));
                            let q_od1 = vld1q_s8(qg.add(80));
                            let q_od2 = vld1q_s8(qg.add(96));
                            let q_od3 = vld1q_s8(qg.add(112));

                            let off = gi * 64;
                            let v0 = cq4_group128_vec_dotprod(
                                p0.add(off),
                                q_ev0,
                                q_ev1,
                                q_ev2,
                                q_ev3,
                                q_od0,
                                q_od1,
                                q_od2,
                                q_od3,
                                lut,
                                mask_0f,
                            );
                            let v1 = cq4_group128_vec_dotprod(
                                p1.add(off),
                                q_ev0,
                                q_ev1,
                                q_ev2,
                                q_ev3,
                                q_od0,
                                q_od1,
                                q_od2,
                                q_od3,
                                lut,
                                mask_0f,
                            );
                            let v2 = cq4_group128_vec_dotprod(
                                p2.add(off),
                                q_ev0,
                                q_ev1,
                                q_ev2,
                                q_ev3,
                                q_od0,
                                q_od1,
                                q_od2,
                                q_od3,
                                lut,
                                mask_0f,
                            );
                            let v3 = cq4_group128_vec_dotprod(
                                p3.add(off),
                                q_ev0,
                                q_ev1,
                                q_ev2,
                                q_ev3,
                                q_od0,
                                q_od1,
                                q_od2,
                                q_od3,
                                lut,
                                mask_0f,
                            );
                            accum4_f64_neon(
                                v0,
                                v1,
                                v2,
                                v3,
                                nf_quad,
                                gi,
                                n_g,
                                use_tiled,
                                *scales_ptr.add(gi),
                                &mut acc_lo,
                                &mut acc_hi,
                            );
                        }

                        let mut sums = [0.0f64; 4];
                        vst1q_f64(sums.as_mut_ptr(), acc_lo);
                        vst1q_f64(sums.as_mut_ptr().add(2), acc_hi);
                        out[local_r] = sums[0] as f32;
                        out[local_r + 1] = sums[1] as f32;
                        out[local_r + 2] = sums[2] as f32;
                        out[local_r + 3] = sums[3] as f32;
                        local_r += 4;
                    }

                    while local_r < row_count {
                        let r = row_start + local_r;
                        let p = idx_base.add(r * row_bytes);
                        let nf_row = nf_base.add(r * n_g);
                        let mut acc = 0.0f64;
                        for gi in 0..n_g {
                            let qg = q_ptr.add(gi * 128);
                            let v = cq4_group128_vec_dotprod(
                                p.add(gi * 64),
                                vld1q_s8(qg),
                                vld1q_s8(qg.add(16)),
                                vld1q_s8(qg.add(32)),
                                vld1q_s8(qg.add(48)),
                                vld1q_s8(qg.add(64)),
                                vld1q_s8(qg.add(80)),
                                vld1q_s8(qg.add(96)),
                                vld1q_s8(qg.add(112)),
                                lut,
                                mask_0f,
                            );
                            let dot = vaddvq_s32(v);
                            acc += f64::from(dot)
                                * f64::from(*nf_row.add(gi))
                                * f64::from(*scales_ptr.add(gi));
                        }
                        out[local_r] = acc as f32;
                        local_r += 1;
                    }
                }
                other => unreachable!("unsupported CQ bit width {other}"),
            }
        }
    }

    /// Fast 4-row-unrolled baseline NEON path for `group_size == 128` using pre-deinterleaved activations.
    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_lines)]
    unsafe fn qmat_vec_slice_neon_g128_fast(
        indices: &[u8],
        mat: &QMat,
        row_start: usize,
        row_count: usize,
        act: &QuantizedActivation,
        out: &mut [f32],
    ) {
        let n_g = mat.n_groups;
        let in_pad = n_g * 128;
        let row_bytes = mat.row_bytes;
        let row_end = row_start
            .checked_add(row_count)
            .expect("qmat_vec_slice row range overflow");
        assert!(row_end <= mat.rows);
        assert!(row_bytes >= n_g * ((128 * usize::from(mat.bits)) / 8));
        assert!(indices.len() >= row_end * row_bytes);
        assert!(mat.nf.len() >= row_end * n_g);
        assert!(act.has_deinterleaved_g128(in_pad));
        assert!(act.scales.len() >= n_g);
        assert!(out.len() >= row_count);

        let use_tiled = mat.nf_tiled4.len() >= (row_end / 4) * n_g * 4;

        // SAFETY: NEON enabled; bounds verified above.
        unsafe {
            let lut = vld1q_s8(mat.table.as_ptr());
            let idx_base = indices.as_ptr();
            let nf_base = mat.nf.as_ptr();
            let nf_tiled_base = mat.nf_tiled4.as_ptr();
            let scales_ptr = act.scales.as_ptr();

            match mat.bits {
                2 => {
                    let q_ptr = act.q_cq2.as_ptr();
                    let mask_03 = vdupq_n_u8(0x03);
                    let mut local_r = 0usize;

                    let lead = if use_tiled {
                        ((4 - (row_start % 4)) % 4).min(row_count)
                    } else {
                        0
                    };
                    while local_r < lead {
                        let r = row_start + local_r;
                        let p = idx_base.add(r * row_bytes);
                        let nf_row = nf_base.add(r * n_g);
                        let mut acc = 0.0f64;
                        for gi in 0..n_g {
                            let qg = q_ptr.add(gi * 128);
                            let v = cq2_group128_vec_neon(
                                p.add(gi * 32),
                                vld1q_s8(qg),
                                vld1q_s8(qg.add(16)),
                                vld1q_s8(qg.add(32)),
                                vld1q_s8(qg.add(48)),
                                vld1q_s8(qg.add(64)),
                                vld1q_s8(qg.add(80)),
                                vld1q_s8(qg.add(96)),
                                vld1q_s8(qg.add(112)),
                                lut,
                                mask_03,
                            );
                            let dot = vaddvq_s32(v);
                            acc += f64::from(dot)
                                * f64::from(*nf_row.add(gi))
                                * f64::from(*scales_ptr.add(gi));
                        }
                        out[local_r] = acc as f32;
                        local_r += 1;
                    }

                    while local_r + 4 <= row_count {
                        let r0 = row_start + local_r;
                        let p0 = idx_base.add(r0 * row_bytes);
                        let p1 = p0.add(row_bytes);
                        let p2 = p1.add(row_bytes);
                        let p3 = p2.add(row_bytes);
                        let nf_quad = if use_tiled {
                            nf_tiled_base.add((r0 / 4) * n_g * 4)
                        } else {
                            nf_base.add(r0 * n_g)
                        };

                        let mut acc_lo = vdupq_n_f64(0.0);
                        let mut acc_hi = vdupq_n_f64(0.0);
                        for gi in 0..n_g {
                            let qg = q_ptr.add(gi * 128);
                            let q0_lo = vld1q_s8(qg);
                            let q0_hi = vld1q_s8(qg.add(16));
                            let q1_lo = vld1q_s8(qg.add(32));
                            let q1_hi = vld1q_s8(qg.add(48));
                            let q2_lo = vld1q_s8(qg.add(64));
                            let q2_hi = vld1q_s8(qg.add(80));
                            let q3_lo = vld1q_s8(qg.add(96));
                            let q3_hi = vld1q_s8(qg.add(112));

                            let off = gi * 32;
                            let v0 = cq2_group128_vec_neon(
                                p0.add(off),
                                q0_lo,
                                q0_hi,
                                q1_lo,
                                q1_hi,
                                q2_lo,
                                q2_hi,
                                q3_lo,
                                q3_hi,
                                lut,
                                mask_03,
                            );
                            let v1 = cq2_group128_vec_neon(
                                p1.add(off),
                                q0_lo,
                                q0_hi,
                                q1_lo,
                                q1_hi,
                                q2_lo,
                                q2_hi,
                                q3_lo,
                                q3_hi,
                                lut,
                                mask_03,
                            );
                            let v2 = cq2_group128_vec_neon(
                                p2.add(off),
                                q0_lo,
                                q0_hi,
                                q1_lo,
                                q1_hi,
                                q2_lo,
                                q2_hi,
                                q3_lo,
                                q3_hi,
                                lut,
                                mask_03,
                            );
                            let v3 = cq2_group128_vec_neon(
                                p3.add(off),
                                q0_lo,
                                q0_hi,
                                q1_lo,
                                q1_hi,
                                q2_lo,
                                q2_hi,
                                q3_lo,
                                q3_hi,
                                lut,
                                mask_03,
                            );
                            accum4_f64_neon(
                                v0,
                                v1,
                                v2,
                                v3,
                                nf_quad,
                                gi,
                                n_g,
                                use_tiled,
                                *scales_ptr.add(gi),
                                &mut acc_lo,
                                &mut acc_hi,
                            );
                        }

                        let mut sums = [0.0f64; 4];
                        vst1q_f64(sums.as_mut_ptr(), acc_lo);
                        vst1q_f64(sums.as_mut_ptr().add(2), acc_hi);
                        out[local_r] = sums[0] as f32;
                        out[local_r + 1] = sums[1] as f32;
                        out[local_r + 2] = sums[2] as f32;
                        out[local_r + 3] = sums[3] as f32;
                        local_r += 4;
                    }

                    while local_r < row_count {
                        let r = row_start + local_r;
                        let p = idx_base.add(r * row_bytes);
                        let nf_row = nf_base.add(r * n_g);
                        let mut acc = 0.0f64;
                        for gi in 0..n_g {
                            let qg = q_ptr.add(gi * 128);
                            let v = cq2_group128_vec_neon(
                                p.add(gi * 32),
                                vld1q_s8(qg),
                                vld1q_s8(qg.add(16)),
                                vld1q_s8(qg.add(32)),
                                vld1q_s8(qg.add(48)),
                                vld1q_s8(qg.add(64)),
                                vld1q_s8(qg.add(80)),
                                vld1q_s8(qg.add(96)),
                                vld1q_s8(qg.add(112)),
                                lut,
                                mask_03,
                            );
                            let dot = vaddvq_s32(v);
                            acc += f64::from(dot)
                                * f64::from(*nf_row.add(gi))
                                * f64::from(*scales_ptr.add(gi));
                        }
                        out[local_r] = acc as f32;
                        local_r += 1;
                    }
                }
                4 => {
                    let q_ptr = act.q_cq4.as_ptr();
                    let mask_0f = vdupq_n_u8(0x0F);
                    let mut local_r = 0usize;

                    let lead = if use_tiled {
                        ((4 - (row_start % 4)) % 4).min(row_count)
                    } else {
                        0
                    };
                    while local_r < lead {
                        let r = row_start + local_r;
                        let p = idx_base.add(r * row_bytes);
                        let nf_row = nf_base.add(r * n_g);
                        let mut acc = 0.0f64;
                        for gi in 0..n_g {
                            let qg = q_ptr.add(gi * 128);
                            let v = cq4_group128_vec_neon(
                                p.add(gi * 64),
                                vld1q_s8(qg),
                                vld1q_s8(qg.add(16)),
                                vld1q_s8(qg.add(32)),
                                vld1q_s8(qg.add(48)),
                                vld1q_s8(qg.add(64)),
                                vld1q_s8(qg.add(80)),
                                vld1q_s8(qg.add(96)),
                                vld1q_s8(qg.add(112)),
                                lut,
                                mask_0f,
                            );
                            let dot = vaddvq_s32(v);
                            acc += f64::from(dot)
                                * f64::from(*nf_row.add(gi))
                                * f64::from(*scales_ptr.add(gi));
                        }
                        out[local_r] = acc as f32;
                        local_r += 1;
                    }

                    while local_r + 4 <= row_count {
                        let r0 = row_start + local_r;
                        let p0 = idx_base.add(r0 * row_bytes);
                        let p1 = p0.add(row_bytes);
                        let p2 = p1.add(row_bytes);
                        let p3 = p2.add(row_bytes);
                        let nf_quad = if use_tiled {
                            nf_tiled_base.add((r0 / 4) * n_g * 4)
                        } else {
                            nf_base.add(r0 * n_g)
                        };

                        let mut acc_lo = vdupq_n_f64(0.0);
                        let mut acc_hi = vdupq_n_f64(0.0);
                        for gi in 0..n_g {
                            let qg = q_ptr.add(gi * 128);
                            let q_ev0 = vld1q_s8(qg);
                            let q_ev1 = vld1q_s8(qg.add(16));
                            let q_ev2 = vld1q_s8(qg.add(32));
                            let q_ev3 = vld1q_s8(qg.add(48));
                            let q_od0 = vld1q_s8(qg.add(64));
                            let q_od1 = vld1q_s8(qg.add(80));
                            let q_od2 = vld1q_s8(qg.add(96));
                            let q_od3 = vld1q_s8(qg.add(112));

                            let off = gi * 64;
                            let v0 = cq4_group128_vec_neon(
                                p0.add(off),
                                q_ev0,
                                q_ev1,
                                q_ev2,
                                q_ev3,
                                q_od0,
                                q_od1,
                                q_od2,
                                q_od3,
                                lut,
                                mask_0f,
                            );
                            let v1 = cq4_group128_vec_neon(
                                p1.add(off),
                                q_ev0,
                                q_ev1,
                                q_ev2,
                                q_ev3,
                                q_od0,
                                q_od1,
                                q_od2,
                                q_od3,
                                lut,
                                mask_0f,
                            );
                            let v2 = cq4_group128_vec_neon(
                                p2.add(off),
                                q_ev0,
                                q_ev1,
                                q_ev2,
                                q_ev3,
                                q_od0,
                                q_od1,
                                q_od2,
                                q_od3,
                                lut,
                                mask_0f,
                            );
                            let v3 = cq4_group128_vec_neon(
                                p3.add(off),
                                q_ev0,
                                q_ev1,
                                q_ev2,
                                q_ev3,
                                q_od0,
                                q_od1,
                                q_od2,
                                q_od3,
                                lut,
                                mask_0f,
                            );
                            accum4_f64_neon(
                                v0,
                                v1,
                                v2,
                                v3,
                                nf_quad,
                                gi,
                                n_g,
                                use_tiled,
                                *scales_ptr.add(gi),
                                &mut acc_lo,
                                &mut acc_hi,
                            );
                        }

                        let mut sums = [0.0f64; 4];
                        vst1q_f64(sums.as_mut_ptr(), acc_lo);
                        vst1q_f64(sums.as_mut_ptr().add(2), acc_hi);
                        out[local_r] = sums[0] as f32;
                        out[local_r + 1] = sums[1] as f32;
                        out[local_r + 2] = sums[2] as f32;
                        out[local_r + 3] = sums[3] as f32;
                        local_r += 4;
                    }

                    while local_r < row_count {
                        let r = row_start + local_r;
                        let p = idx_base.add(r * row_bytes);
                        let nf_row = nf_base.add(r * n_g);
                        let mut acc = 0.0f64;
                        for gi in 0..n_g {
                            let qg = q_ptr.add(gi * 128);
                            let v = cq4_group128_vec_neon(
                                p.add(gi * 64),
                                vld1q_s8(qg),
                                vld1q_s8(qg.add(16)),
                                vld1q_s8(qg.add(32)),
                                vld1q_s8(qg.add(48)),
                                vld1q_s8(qg.add(64)),
                                vld1q_s8(qg.add(80)),
                                vld1q_s8(qg.add(96)),
                                vld1q_s8(qg.add(112)),
                                lut,
                                mask_0f,
                            );
                            let dot = vaddvq_s32(v);
                            acc += f64::from(dot)
                                * f64::from(*nf_row.add(gi))
                                * f64::from(*scales_ptr.add(gi));
                        }
                        out[local_r] = acc as f32;
                        local_r += 1;
                    }
                }
                other => unreachable!("unsupported CQ bit width {other}"),
            }
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn qmat_vec_slice_dotprod(
        mmap: &[u8],
        mat: &QMat,
        row_start: usize,
        row_count: usize,
        act: &QuantizedActivation,
        out: &mut [f32],
    ) {
        let g = mat.group_size;
        let n_g = mat.n_groups;
        let group_bytes = (g * usize::from(mat.bits)) / 8;
        let indices = mat.indices(mmap);
        let table = &mat.table;

        // SAFETY: NEON+dotprod enabled by this function's `#[target_feature]`.
        unsafe {
            if g == 128 && act.has_deinterleaved_g128(n_g * 128) {
                qmat_vec_slice_dotprod_g128_fast(indices, mat, row_start, row_count, act, out);
                return;
            }

            match mat.bits {
                2 => {
                    for (local_r, dst) in out[..row_count].iter_mut().enumerate() {
                        let r = row_start + local_r;
                        let row_idx = &indices[r * mat.row_bytes..(r + 1) * mat.row_bytes];
                        let row_nf = &mat.nf[r * n_g..(r + 1) * n_g];
                        let mut acc = 0.0f64;
                        for gi in 0..n_g {
                            let packed = &row_idx[gi * group_bytes..(gi + 1) * group_bytes];
                            let q_grp = &act.q[gi * g..(gi + 1) * g];
                            let dot = dot_cq2_group_dotprod(packed, table, q_grp);
                            acc +=
                                f64::from(dot) * f64::from(row_nf[gi]) * f64::from(act.scales[gi]);
                        }
                        *dst = acc as f32;
                    }
                }
                4 => {
                    for (local_r, dst) in out[..row_count].iter_mut().enumerate() {
                        let r = row_start + local_r;
                        let row_idx = &indices[r * mat.row_bytes..(r + 1) * mat.row_bytes];
                        let row_nf = &mat.nf[r * n_g..(r + 1) * n_g];
                        let mut acc = 0.0f64;
                        for gi in 0..n_g {
                            let packed = &row_idx[gi * group_bytes..(gi + 1) * group_bytes];
                            let q_grp = &act.q[gi * g..(gi + 1) * g];
                            let dot = dot_cq4_group_dotprod(packed, table, q_grp);
                            acc +=
                                f64::from(dot) * f64::from(row_nf[gi]) * f64::from(act.scales[gi]);
                        }
                        *dst = acc as f32;
                    }
                }
                other => unreachable!("unsupported CQ bit width {other}"),
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn qmat_vec_slice_neon(
        mmap: &[u8],
        mat: &QMat,
        row_start: usize,
        row_count: usize,
        act: &QuantizedActivation,
        out: &mut [f32],
    ) {
        let g = mat.group_size;
        let n_g = mat.n_groups;
        let group_bytes = (g * usize::from(mat.bits)) / 8;
        let indices = mat.indices(mmap);
        let table = &mat.table;

        // SAFETY: NEON enabled by this function's `#[target_feature]`.
        unsafe {
            if g == 128 && act.has_deinterleaved_g128(n_g * 128) {
                qmat_vec_slice_neon_g128_fast(indices, mat, row_start, row_count, act, out);
                return;
            }

            match mat.bits {
                2 => {
                    for (local_r, dst) in out[..row_count].iter_mut().enumerate() {
                        let r = row_start + local_r;
                        let row_idx = &indices[r * mat.row_bytes..(r + 1) * mat.row_bytes];
                        let row_nf = &mat.nf[r * n_g..(r + 1) * n_g];
                        let mut acc = 0.0f64;
                        for gi in 0..n_g {
                            let packed = &row_idx[gi * group_bytes..(gi + 1) * group_bytes];
                            let q_grp = &act.q[gi * g..(gi + 1) * g];
                            let dot = dot_cq2_group_neon(packed, table, q_grp);
                            acc +=
                                f64::from(dot) * f64::from(row_nf[gi]) * f64::from(act.scales[gi]);
                        }
                        *dst = acc as f32;
                    }
                }
                4 => {
                    for (local_r, dst) in out[..row_count].iter_mut().enumerate() {
                        let r = row_start + local_r;
                        let row_idx = &indices[r * mat.row_bytes..(r + 1) * mat.row_bytes];
                        let row_nf = &mat.nf[r * n_g..(r + 1) * n_g];
                        let mut acc = 0.0f64;
                        for gi in 0..n_g {
                            let packed = &row_idx[gi * group_bytes..(gi + 1) * group_bytes];
                            let q_grp = &act.q[gi * g..(gi + 1) * g];
                            let dot = dot_cq4_group_neon(packed, table, q_grp);
                            acc +=
                                f64::from(dot) * f64::from(row_nf[gi]) * f64::from(act.scales[gi]);
                        }
                        *dst = acc as f32;
                    }
                }
                other => unreachable!("unsupported CQ bit width {other}"),
            }
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn load_nf4_f64_neon(
        nf_quad: *const f32,
        gi: usize,
        n_g: usize,
        use_tiled: bool,
    ) -> (float64x2_t, float64x2_t) {
        // SAFETY: NEON enabled; caller verified `nf_quad` bounds.
        unsafe {
            let nf_f32 = if use_tiled {
                vld1q_f32(nf_quad.add(gi * 4))
            } else {
                let nf_arr = [
                    *nf_quad.add(gi),
                    *nf_quad.add(n_g + gi),
                    *nf_quad.add(2 * n_g + gi),
                    *nf_quad.add(3 * n_g + gi),
                ];
                vld1q_f32(nf_arr.as_ptr())
            };
            (
                vcvt_f64_f32(vget_low_f32(nf_f32)),
                vcvt_high_f64_f32(nf_f32),
            )
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn accum4_f64_preloaded_neon(
        v0: int32x4_t,
        v1: int32x4_t,
        v2: int32x4_t,
        v3: int32x4_t,
        nf_lo: float64x2_t,
        nf_hi: float64x2_t,
        scale: f32,
        acc_lo: &mut float64x2_t,
        acc_hi: &mut float64x2_t,
    ) {
        let dots = vpaddq_s32(vpaddq_s32(v0, v1), vpaddq_s32(v2, v3));
        let dots_lo = vcvtq_f64_s64(vmovl_s32(vget_low_s32(dots)));
        let dots_hi = vcvtq_f64_s64(vmovl_high_s32(dots));
        let scale_pd = vdupq_n_f64(f64::from(scale));
        *acc_lo = vfmaq_f64(*acc_lo, vmulq_f64(dots_lo, nf_lo), scale_pd);
        *acc_hi = vfmaq_f64(*acc_hi, vmulq_f64(dots_hi, nf_hi), scale_pd);
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn accum2_f64_neon(
        v0: int32x4_t,
        v1: int32x4_t,
        nf_pair: float64x2_t,
        scale: f32,
        acc: float64x2_t,
    ) -> float64x2_t {
        let p01 = vpaddq_s32(v0, v1);
        let sums = vpaddq_s32(p01, p01);
        let dots = vcvtq_f64_s64(vmovl_s32(vget_low_s32(sums)));
        let scale_pd = vdupq_n_f64(f64::from(scale));
        vfmaq_f64(acc, vmulq_f64(dots, nf_pair), scale_pd)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn store4_f64_as_f32_neon(dst: *mut f32, acc_lo: float64x2_t, acc_hi: float64x2_t) {
        // SAFETY: NEON enabled; caller verified `dst` writable for 4 `f32` elements.
        unsafe {
            let f32_4 = vcvt_high_f32_f64(vcvt_f32_f64(acc_lo), acc_hi);
            vst1q_f32(dst, f32_4);
        }
    }

    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn cq2_row1_m_dotprod<const M: usize>(
        p_row: *const u8,
        nf_row: *const f32,
        q_ptrs: &[*const i8; M],
        s_ptrs: &[*const f32; M],
        n_g: usize,
        lut: int8x16_t,
        mask_03: uint8x16_t,
        out_ptrs: &[*mut f32; M],
        local_r: usize,
    ) {
        // SAFETY: NEON+dotprod enabled; caller verified all pointer bounds.
        unsafe {
            let mut acc = [0.0f64; M];
            for gi in 0..n_g {
                let q_base = gi * 128;
                let mut d = [vdupq_n_s32(0); M];

                for half in 0..2usize {
                    let p = vld1q_u8(p_row.add(gi * 32 + half * 16));
                    let h_off = q_base + half * 16;

                    let w0 = vqtbl1q_s8(lut, vandq_u8(p, mask_03));
                    for m in 0..M {
                        d[m] = vdotq_s32(d[m], w0, vld1q_s8(q_ptrs[m].add(h_off)));
                    }

                    let w1 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<2>(p), mask_03));
                    for m in 0..M {
                        d[m] = vdotq_s32(d[m], w1, vld1q_s8(q_ptrs[m].add(h_off + 32)));
                    }

                    let w2 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<4>(p), mask_03));
                    for m in 0..M {
                        d[m] = vdotq_s32(d[m], w2, vld1q_s8(q_ptrs[m].add(h_off + 64)));
                    }

                    let w3 = vqtbl1q_s8(lut, vshrq_n_u8::<6>(p));
                    for m in 0..M {
                        d[m] = vdotq_s32(d[m], w3, vld1q_s8(q_ptrs[m].add(h_off + 96)));
                    }
                }

                let nf = f64::from(*nf_row.add(gi));
                for m in 0..M {
                    let dot = vaddvq_s32(d[m]);
                    acc[m] += f64::from(dot) * nf * f64::from(*s_ptrs[m].add(gi));
                }
            }
            for m in 0..M {
                *out_ptrs[m].add(local_r) = acc[m] as f32;
            }
        }
    }

    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn cq4_row1_m_dotprod<const M: usize>(
        p_row: *const u8,
        nf_row: *const f32,
        q_ptrs: &[*const i8; M],
        s_ptrs: &[*const f32; M],
        n_g: usize,
        lut: int8x16_t,
        mask_0f: uint8x16_t,
        out_ptrs: &[*mut f32; M],
        local_r: usize,
    ) {
        // SAFETY: NEON+dotprod enabled; caller verified all pointer bounds.
        unsafe {
            let mut acc = [0.0f64; M];
            for gi in 0..n_g {
                let q_base = gi * 128;
                let mut d = [vdupq_n_s32(0); M];

                for chunk in 0..4usize {
                    let p = vld1q_u8(p_row.add(gi * 64 + chunk * 16));
                    let c_off = q_base + chunk * 16;

                    let w_ev = vqtbl1q_s8(lut, vandq_u8(p, mask_0f));
                    for m in 0..M {
                        d[m] = vdotq_s32(d[m], w_ev, vld1q_s8(q_ptrs[m].add(c_off)));
                    }

                    let w_od = vqtbl1q_s8(lut, vshrq_n_u8::<4>(p));
                    for m in 0..M {
                        d[m] = vdotq_s32(d[m], w_od, vld1q_s8(q_ptrs[m].add(c_off + 64)));
                    }
                }

                let nf = f64::from(*nf_row.add(gi));
                for m in 0..M {
                    let dot = vaddvq_s32(d[m]);
                    acc[m] += f64::from(dot) * nf * f64::from(*s_ptrs[m].add(gi));
                }
            }
            for m in 0..M {
                *out_ptrs[m].add(local_r) = acc[m] as f32;
            }
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn cq2_row1_m_neon<const M: usize>(
        p_row: *const u8,
        nf_row: *const f32,
        q_ptrs: &[*const i8; M],
        s_ptrs: &[*const f32; M],
        n_g: usize,
        lut: int8x16_t,
        mask_03: uint8x16_t,
        out_ptrs: &[*mut f32; M],
        local_r: usize,
    ) {
        // SAFETY: NEON enabled; caller verified all pointer bounds.
        unsafe {
            let mut acc = [0.0f64; M];
            for gi in 0..n_g {
                let q_base = gi * 128;
                let mut d = [vdupq_n_s32(0); M];

                for half in 0..2usize {
                    let p = vld1q_u8(p_row.add(gi * 32 + half * 16));
                    let h_off = q_base + half * 16;

                    let w0 = vqtbl1q_s8(lut, vandq_u8(p, mask_03));
                    for m in 0..M {
                        d[m] = dot_i8x16_neon(d[m], w0, vld1q_s8(q_ptrs[m].add(h_off)));
                    }

                    let w1 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<2>(p), mask_03));
                    for m in 0..M {
                        d[m] = dot_i8x16_neon(d[m], w1, vld1q_s8(q_ptrs[m].add(h_off + 32)));
                    }

                    let w2 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<4>(p), mask_03));
                    for m in 0..M {
                        d[m] = dot_i8x16_neon(d[m], w2, vld1q_s8(q_ptrs[m].add(h_off + 64)));
                    }

                    let w3 = vqtbl1q_s8(lut, vshrq_n_u8::<6>(p));
                    for m in 0..M {
                        d[m] = dot_i8x16_neon(d[m], w3, vld1q_s8(q_ptrs[m].add(h_off + 96)));
                    }
                }

                let nf = f64::from(*nf_row.add(gi));
                for m in 0..M {
                    let dot = vaddvq_s32(d[m]);
                    acc[m] += f64::from(dot) * nf * f64::from(*s_ptrs[m].add(gi));
                }
            }
            for m in 0..M {
                *out_ptrs[m].add(local_r) = acc[m] as f32;
            }
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn cq4_row1_m_neon<const M: usize>(
        p_row: *const u8,
        nf_row: *const f32,
        q_ptrs: &[*const i8; M],
        s_ptrs: &[*const f32; M],
        n_g: usize,
        lut: int8x16_t,
        mask_0f: uint8x16_t,
        out_ptrs: &[*mut f32; M],
        local_r: usize,
    ) {
        // SAFETY: NEON enabled; caller verified all pointer bounds.
        unsafe {
            let mut acc = [0.0f64; M];
            for gi in 0..n_g {
                let q_base = gi * 128;
                let mut d = [vdupq_n_s32(0); M];

                for chunk in 0..4usize {
                    let p = vld1q_u8(p_row.add(gi * 64 + chunk * 16));
                    let c_off = q_base + chunk * 16;

                    let w_ev = vqtbl1q_s8(lut, vandq_u8(p, mask_0f));
                    for m in 0..M {
                        d[m] = dot_i8x16_neon(d[m], w_ev, vld1q_s8(q_ptrs[m].add(c_off)));
                    }

                    let w_od = vqtbl1q_s8(lut, vshrq_n_u8::<4>(p));
                    for m in 0..M {
                        d[m] = dot_i8x16_neon(d[m], w_od, vld1q_s8(q_ptrs[m].add(c_off + 64)));
                    }
                }

                let nf = f64::from(*nf_row.add(gi));
                for m in 0..M {
                    let dot = vaddvq_s32(d[m]);
                    acc[m] += f64::from(dot) * nf * f64::from(*s_ptrs[m].add(gi));
                }
            }
            for m in 0..M {
                *out_ptrs[m].add(local_r) = acc[m] as f32;
            }
        }
    }

    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn cq2_halfquad_m_dotprod<const M: usize>(
        p0: *const u8,
        p1: *const u8,
        q_ptrs: &[*const i8; M],
        q_base: usize,
        lut: int8x16_t,
        mask_03: uint8x16_t,
    ) -> ([int32x4_t; M], [int32x4_t; M]) {
        // SAFETY: NEON+dotprod enabled; caller verified all pointer bounds.
        unsafe {
            let mut d0 = [vdupq_n_s32(0); M];
            let mut d1 = [vdupq_n_s32(0); M];

            for half in 0..2usize {
                let b0 = vld1q_u8(p0.add(half * 16));
                let b1 = vld1q_u8(p1.add(half * 16));
                let h_off = q_base + half * 16;

                let w0 = vqtbl1q_s8(lut, vandq_u8(b0, mask_03));
                let w1 = vqtbl1q_s8(lut, vandq_u8(b1, mask_03));
                for m in 0..M {
                    let q = vld1q_s8(q_ptrs[m].add(h_off));
                    d0[m] = vdotq_s32(d0[m], w0, q);
                    d1[m] = vdotq_s32(d1[m], w1, q);
                }

                let w0 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<2>(b0), mask_03));
                let w1 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<2>(b1), mask_03));
                for m in 0..M {
                    let q = vld1q_s8(q_ptrs[m].add(h_off + 32));
                    d0[m] = vdotq_s32(d0[m], w0, q);
                    d1[m] = vdotq_s32(d1[m], w1, q);
                }

                let w0 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<4>(b0), mask_03));
                let w1 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<4>(b1), mask_03));
                for m in 0..M {
                    let q = vld1q_s8(q_ptrs[m].add(h_off + 64));
                    d0[m] = vdotq_s32(d0[m], w0, q);
                    d1[m] = vdotq_s32(d1[m], w1, q);
                }

                let w0 = vqtbl1q_s8(lut, vshrq_n_u8::<6>(b0));
                let w1 = vqtbl1q_s8(lut, vshrq_n_u8::<6>(b1));
                for m in 0..M {
                    let q = vld1q_s8(q_ptrs[m].add(h_off + 96));
                    d0[m] = vdotq_s32(d0[m], w0, q);
                    d1[m] = vdotq_s32(d1[m], w1, q);
                }
            }
            (d0, d1)
        }
    }

    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn cq4_halfquad_m_dotprod<const M: usize>(
        p0: *const u8,
        p1: *const u8,
        q_ptrs: &[*const i8; M],
        q_base: usize,
        lut: int8x16_t,
        mask_0f: uint8x16_t,
    ) -> ([int32x4_t; M], [int32x4_t; M]) {
        // SAFETY: NEON+dotprod enabled; caller verified all pointer bounds.
        unsafe {
            let mut d0 = [vdupq_n_s32(0); M];
            let mut d1 = [vdupq_n_s32(0); M];

            for chunk in 0..4usize {
                let b0 = vld1q_u8(p0.add(chunk * 16));
                let b1 = vld1q_u8(p1.add(chunk * 16));
                let c_off = q_base + chunk * 16;

                let w0 = vqtbl1q_s8(lut, vandq_u8(b0, mask_0f));
                let w1 = vqtbl1q_s8(lut, vandq_u8(b1, mask_0f));
                for m in 0..M {
                    let q = vld1q_s8(q_ptrs[m].add(c_off));
                    d0[m] = vdotq_s32(d0[m], w0, q);
                    d1[m] = vdotq_s32(d1[m], w1, q);
                }

                let w0 = vqtbl1q_s8(lut, vshrq_n_u8::<4>(b0));
                let w1 = vqtbl1q_s8(lut, vshrq_n_u8::<4>(b1));
                for m in 0..M {
                    let q = vld1q_s8(q_ptrs[m].add(c_off + 64));
                    d0[m] = vdotq_s32(d0[m], w0, q);
                    d1[m] = vdotq_s32(d1[m], w1, q);
                }
            }
            (d0, d1)
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn cq2_halfquad_m_neon<const M: usize>(
        p0: *const u8,
        p1: *const u8,
        q_ptrs: &[*const i8; M],
        q_base: usize,
        lut: int8x16_t,
        mask_03: uint8x16_t,
    ) -> ([int32x4_t; M], [int32x4_t; M]) {
        // SAFETY: NEON enabled; caller verified all pointer bounds.
        unsafe {
            let mut d0 = [vdupq_n_s32(0); M];
            let mut d1 = [vdupq_n_s32(0); M];

            for half in 0..2usize {
                let b0 = vld1q_u8(p0.add(half * 16));
                let b1 = vld1q_u8(p1.add(half * 16));
                let h_off = q_base + half * 16;

                let w0 = vqtbl1q_s8(lut, vandq_u8(b0, mask_03));
                let w1 = vqtbl1q_s8(lut, vandq_u8(b1, mask_03));
                for m in 0..M {
                    let q = vld1q_s8(q_ptrs[m].add(h_off));
                    d0[m] = dot_i8x16_neon(d0[m], w0, q);
                    d1[m] = dot_i8x16_neon(d1[m], w1, q);
                }

                let w0 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<2>(b0), mask_03));
                let w1 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<2>(b1), mask_03));
                for m in 0..M {
                    let q = vld1q_s8(q_ptrs[m].add(h_off + 32));
                    d0[m] = dot_i8x16_neon(d0[m], w0, q);
                    d1[m] = dot_i8x16_neon(d1[m], w1, q);
                }

                let w0 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<4>(b0), mask_03));
                let w1 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<4>(b1), mask_03));
                for m in 0..M {
                    let q = vld1q_s8(q_ptrs[m].add(h_off + 64));
                    d0[m] = dot_i8x16_neon(d0[m], w0, q);
                    d1[m] = dot_i8x16_neon(d1[m], w1, q);
                }

                let w0 = vqtbl1q_s8(lut, vshrq_n_u8::<6>(b0));
                let w1 = vqtbl1q_s8(lut, vshrq_n_u8::<6>(b1));
                for m in 0..M {
                    let q = vld1q_s8(q_ptrs[m].add(h_off + 96));
                    d0[m] = dot_i8x16_neon(d0[m], w0, q);
                    d1[m] = dot_i8x16_neon(d1[m], w1, q);
                }
            }
            (d0, d1)
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn cq4_halfquad_m_neon<const M: usize>(
        p0: *const u8,
        p1: *const u8,
        q_ptrs: &[*const i8; M],
        q_base: usize,
        lut: int8x16_t,
        mask_0f: uint8x16_t,
    ) -> ([int32x4_t; M], [int32x4_t; M]) {
        // SAFETY: NEON enabled; caller verified all pointer bounds.
        unsafe {
            let mut d0 = [vdupq_n_s32(0); M];
            let mut d1 = [vdupq_n_s32(0); M];

            for chunk in 0..4usize {
                let b0 = vld1q_u8(p0.add(chunk * 16));
                let b1 = vld1q_u8(p1.add(chunk * 16));
                let c_off = q_base + chunk * 16;

                let w0 = vqtbl1q_s8(lut, vandq_u8(b0, mask_0f));
                let w1 = vqtbl1q_s8(lut, vandq_u8(b1, mask_0f));
                for m in 0..M {
                    let q = vld1q_s8(q_ptrs[m].add(c_off));
                    d0[m] = dot_i8x16_neon(d0[m], w0, q);
                    d1[m] = dot_i8x16_neon(d1[m], w1, q);
                }

                let w0 = vqtbl1q_s8(lut, vshrq_n_u8::<4>(b0));
                let w1 = vqtbl1q_s8(lut, vshrq_n_u8::<4>(b1));
                for m in 0..M {
                    let q = vld1q_s8(q_ptrs[m].add(c_off + 64));
                    d0[m] = dot_i8x16_neon(d0[m], w0, q);
                    d1[m] = dot_i8x16_neon(d1[m], w1, q);
                }
            }
            (d0, d1)
        }
    }

    /// 4-row × `M`-col NEON+dotprod batched matmul for `group_size == 128` (`M` in `2..=4`),
    /// reusing each activation load across 4 output rows, unpacking weights once across `M`
    /// columns, sharing `nf_tiled4` across all `M` columns, and accumulating in SIMD `float64x2_t`.
    #[target_feature(enable = "neon,dotprod")]
    #[allow(clippy::too_many_lines, clippy::many_single_char_names)]
    unsafe fn qmat_mat_slice_dotprod_g128_4xm<const M: usize>(
        indices: &[u8],
        mat: &QMat,
        row_start: usize,
        row_count: usize,
        acts: &[&QuantizedActivation],
        outs: &mut [&mut [f32]],
    ) {
        assert_eq!(acts.len(), M);
        assert_eq!(outs.len(), M);

        let n_g = mat.n_groups;
        let in_pad = n_g * 128;
        let row_bytes = mat.row_bytes;
        let row_end = row_start
            .checked_add(row_count)
            .expect("qmat_mat_slice row range overflow");
        assert!(row_end <= mat.rows);
        assert!(row_bytes >= n_g * ((128 * usize::from(mat.bits)) / 8));
        assert!(indices.len() >= row_end * row_bytes);
        assert!(mat.nf.len() >= row_end * n_g);
        for m in 0..M {
            assert!(acts[m].has_deinterleaved_g128(in_pad));
            assert!(acts[m].scales.len() >= n_g);
            assert!(outs[m].len() >= row_count);
        }

        let use_tiled = mat.nf_tiled4.len() >= (row_end / 4) * n_g * 4;
        let lead = if use_tiled {
            ((4 - (row_start % 4)) % 4).min(row_count)
        } else {
            0
        };

        // SAFETY: NEON+dotprod enabled; all pointer bounds verified above.
        unsafe {
            let lut = vld1q_s8(mat.table.as_ptr());
            let idx_base = indices.as_ptr();
            let nf_base = mat.nf.as_ptr();
            let nf_tiled_base = mat.nf_tiled4.as_ptr();

            let mut s_ptrs = [std::ptr::null::<f32>(); M];
            let mut out_ptrs = [std::ptr::null_mut::<f32>(); M];
            for m in 0..M {
                s_ptrs[m] = acts[m].scales.as_ptr();
                out_ptrs[m] = outs[m].as_mut_ptr();
            }

            match mat.bits {
                2 => {
                    let mut q_ptrs = [std::ptr::null::<i8>(); M];
                    for m in 0..M {
                        q_ptrs[m] = acts[m].q_cq2.as_ptr();
                    }
                    let mask_03 = vdupq_n_u8(0x03);
                    let mut local_r = 0usize;

                    while local_r < lead {
                        let r = row_start + local_r;
                        cq2_row1_m_dotprod(
                            idx_base.add(r * row_bytes),
                            nf_base.add(r * n_g),
                            &q_ptrs,
                            &s_ptrs,
                            n_g,
                            lut,
                            mask_03,
                            &out_ptrs,
                            local_r,
                        );
                        local_r += 1;
                    }

                    while local_r + 4 <= row_count {
                        let r0 = row_start + local_r;
                        let p0 = idx_base.add(r0 * row_bytes);
                        let p1 = p0.add(row_bytes);
                        let p2 = p1.add(row_bytes);
                        let p3 = p2.add(row_bytes);
                        let nf_quad = if use_tiled {
                            nf_tiled_base.add((r0 / 4) * n_g * 4)
                        } else {
                            nf_base.add(r0 * n_g)
                        };

                        let mut acc_lo = [vdupq_n_f64(0.0); M];
                        let mut acc_hi = [vdupq_n_f64(0.0); M];

                        for gi in 0..n_g {
                            let q_base = gi * 128;
                            let p_off = gi * 32;
                            let mut d0 = [vdupq_n_s32(0); M];
                            let mut d1 = [vdupq_n_s32(0); M];
                            let mut d2 = [vdupq_n_s32(0); M];
                            let mut d3 = [vdupq_n_s32(0); M];

                            for half in 0..2usize {
                                let off = p_off + half * 16;
                                let b0 = vld1q_u8(p0.add(off));
                                let b1 = vld1q_u8(p1.add(off));
                                let b2 = vld1q_u8(p2.add(off));
                                let b3 = vld1q_u8(p3.add(off));
                                let h_off = q_base + half * 16;

                                let w0 = vqtbl1q_s8(lut, vandq_u8(b0, mask_03));
                                let w1 = vqtbl1q_s8(lut, vandq_u8(b1, mask_03));
                                let w2 = vqtbl1q_s8(lut, vandq_u8(b2, mask_03));
                                let w3 = vqtbl1q_s8(lut, vandq_u8(b3, mask_03));
                                for m in 0..M {
                                    let q = vld1q_s8(q_ptrs[m].add(h_off));
                                    d0[m] = vdotq_s32(d0[m], w0, q);
                                    d1[m] = vdotq_s32(d1[m], w1, q);
                                    d2[m] = vdotq_s32(d2[m], w2, q);
                                    d3[m] = vdotq_s32(d3[m], w3, q);
                                }

                                let w0 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<2>(b0), mask_03));
                                let w1 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<2>(b1), mask_03));
                                let w2 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<2>(b2), mask_03));
                                let w3 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<2>(b3), mask_03));
                                for m in 0..M {
                                    let q = vld1q_s8(q_ptrs[m].add(h_off + 32));
                                    d0[m] = vdotq_s32(d0[m], w0, q);
                                    d1[m] = vdotq_s32(d1[m], w1, q);
                                    d2[m] = vdotq_s32(d2[m], w2, q);
                                    d3[m] = vdotq_s32(d3[m], w3, q);
                                }

                                let w0 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<4>(b0), mask_03));
                                let w1 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<4>(b1), mask_03));
                                let w2 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<4>(b2), mask_03));
                                let w3 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<4>(b3), mask_03));
                                for m in 0..M {
                                    let q = vld1q_s8(q_ptrs[m].add(h_off + 64));
                                    d0[m] = vdotq_s32(d0[m], w0, q);
                                    d1[m] = vdotq_s32(d1[m], w1, q);
                                    d2[m] = vdotq_s32(d2[m], w2, q);
                                    d3[m] = vdotq_s32(d3[m], w3, q);
                                }

                                let w0 = vqtbl1q_s8(lut, vshrq_n_u8::<6>(b0));
                                let w1 = vqtbl1q_s8(lut, vshrq_n_u8::<6>(b1));
                                let w2 = vqtbl1q_s8(lut, vshrq_n_u8::<6>(b2));
                                let w3 = vqtbl1q_s8(lut, vshrq_n_u8::<6>(b3));
                                for m in 0..M {
                                    let q = vld1q_s8(q_ptrs[m].add(h_off + 96));
                                    d0[m] = vdotq_s32(d0[m], w0, q);
                                    d1[m] = vdotq_s32(d1[m], w1, q);
                                    d2[m] = vdotq_s32(d2[m], w2, q);
                                    d3[m] = vdotq_s32(d3[m], w3, q);
                                }
                            }

                            let (nf_lo, nf_hi) = load_nf4_f64_neon(nf_quad, gi, n_g, use_tiled);
                            for m in 0..M {
                                accum4_f64_preloaded_neon(
                                    d0[m],
                                    d1[m],
                                    d2[m],
                                    d3[m],
                                    nf_lo,
                                    nf_hi,
                                    *s_ptrs[m].add(gi),
                                    &mut acc_lo[m],
                                    &mut acc_hi[m],
                                );
                            }
                        }

                        for m in 0..M {
                            store4_f64_as_f32_neon(out_ptrs[m].add(local_r), acc_lo[m], acc_hi[m]);
                        }
                        local_r += 4;
                    }

                    while local_r < row_count {
                        let r = row_start + local_r;
                        cq2_row1_m_dotprod(
                            idx_base.add(r * row_bytes),
                            nf_base.add(r * n_g),
                            &q_ptrs,
                            &s_ptrs,
                            n_g,
                            lut,
                            mask_03,
                            &out_ptrs,
                            local_r,
                        );
                        local_r += 1;
                    }
                }
                4 => {
                    let mut q_ptrs = [std::ptr::null::<i8>(); M];
                    for m in 0..M {
                        q_ptrs[m] = acts[m].q_cq4.as_ptr();
                    }
                    let mask_0f = vdupq_n_u8(0x0F);
                    let mut local_r = 0usize;

                    while local_r < lead {
                        let r = row_start + local_r;
                        cq4_row1_m_dotprod(
                            idx_base.add(r * row_bytes),
                            nf_base.add(r * n_g),
                            &q_ptrs,
                            &s_ptrs,
                            n_g,
                            lut,
                            mask_0f,
                            &out_ptrs,
                            local_r,
                        );
                        local_r += 1;
                    }

                    while local_r + 4 <= row_count {
                        let r0 = row_start + local_r;
                        let p0 = idx_base.add(r0 * row_bytes);
                        let p1 = p0.add(row_bytes);
                        let p2 = p1.add(row_bytes);
                        let p3 = p2.add(row_bytes);
                        let nf_quad = if use_tiled {
                            nf_tiled_base.add((r0 / 4) * n_g * 4)
                        } else {
                            nf_base.add(r0 * n_g)
                        };

                        let mut acc_lo = [vdupq_n_f64(0.0); M];
                        let mut acc_hi = [vdupq_n_f64(0.0); M];

                        for gi in 0..n_g {
                            let q_base = gi * 128;
                            let p_off = gi * 64;
                            let mut d0 = [vdupq_n_s32(0); M];
                            let mut d1 = [vdupq_n_s32(0); M];
                            let mut d2 = [vdupq_n_s32(0); M];
                            let mut d3 = [vdupq_n_s32(0); M];

                            for chunk in 0..4usize {
                                let off = p_off + chunk * 16;
                                let b0 = vld1q_u8(p0.add(off));
                                let b1 = vld1q_u8(p1.add(off));
                                let b2 = vld1q_u8(p2.add(off));
                                let b3 = vld1q_u8(p3.add(off));
                                let c_off = q_base + chunk * 16;

                                let w0 = vqtbl1q_s8(lut, vandq_u8(b0, mask_0f));
                                let w1 = vqtbl1q_s8(lut, vandq_u8(b1, mask_0f));
                                let w2 = vqtbl1q_s8(lut, vandq_u8(b2, mask_0f));
                                let w3 = vqtbl1q_s8(lut, vandq_u8(b3, mask_0f));
                                for m in 0..M {
                                    let q = vld1q_s8(q_ptrs[m].add(c_off));
                                    d0[m] = vdotq_s32(d0[m], w0, q);
                                    d1[m] = vdotq_s32(d1[m], w1, q);
                                    d2[m] = vdotq_s32(d2[m], w2, q);
                                    d3[m] = vdotq_s32(d3[m], w3, q);
                                }

                                let w0 = vqtbl1q_s8(lut, vshrq_n_u8::<4>(b0));
                                let w1 = vqtbl1q_s8(lut, vshrq_n_u8::<4>(b1));
                                let w2 = vqtbl1q_s8(lut, vshrq_n_u8::<4>(b2));
                                let w3 = vqtbl1q_s8(lut, vshrq_n_u8::<4>(b3));
                                for m in 0..M {
                                    let q = vld1q_s8(q_ptrs[m].add(c_off + 64));
                                    d0[m] = vdotq_s32(d0[m], w0, q);
                                    d1[m] = vdotq_s32(d1[m], w1, q);
                                    d2[m] = vdotq_s32(d2[m], w2, q);
                                    d3[m] = vdotq_s32(d3[m], w3, q);
                                }
                            }

                            let (nf_lo, nf_hi) = load_nf4_f64_neon(nf_quad, gi, n_g, use_tiled);
                            for m in 0..M {
                                accum4_f64_preloaded_neon(
                                    d0[m],
                                    d1[m],
                                    d2[m],
                                    d3[m],
                                    nf_lo,
                                    nf_hi,
                                    *s_ptrs[m].add(gi),
                                    &mut acc_lo[m],
                                    &mut acc_hi[m],
                                );
                            }
                        }

                        for m in 0..M {
                            store4_f64_as_f32_neon(out_ptrs[m].add(local_r), acc_lo[m], acc_hi[m]);
                        }
                        local_r += 4;
                    }

                    while local_r < row_count {
                        let r = row_start + local_r;
                        cq4_row1_m_dotprod(
                            idx_base.add(r * row_bytes),
                            nf_base.add(r * n_g),
                            &q_ptrs,
                            &s_ptrs,
                            n_g,
                            lut,
                            mask_0f,
                            &out_ptrs,
                            local_r,
                        );
                        local_r += 1;
                    }
                }
                other => unreachable!("unsupported CQ bit width {other}"),
            }
        }
    }

    /// 4-row (paired 2×`M` half-quads) NEON+dotprod batched matmul for `group_size == 128`
    /// (`M` in `5..=8`): keeps all `2 * M <= 16` integer dot accumulators live in `v0..v31`
    /// without spilling, unpacks every weight row once across all `M` columns, shares `nf_tiled4`
    /// across all 4 rows × `M` columns, and accumulates directly in SIMD `float64x2_t`.
    #[target_feature(enable = "neon,dotprod")]
    #[allow(clippy::too_many_lines, clippy::many_single_char_names)]
    unsafe fn qmat_mat_slice_dotprod_g128_2xm<const M: usize>(
        indices: &[u8],
        mat: &QMat,
        row_start: usize,
        row_count: usize,
        acts: &[&QuantizedActivation],
        outs: &mut [&mut [f32]],
    ) {
        assert_eq!(acts.len(), M);
        assert_eq!(outs.len(), M);

        let n_g = mat.n_groups;
        let in_pad = n_g * 128;
        let row_bytes = mat.row_bytes;
        let row_end = row_start
            .checked_add(row_count)
            .expect("qmat_mat_slice row range overflow");
        assert!(row_end <= mat.rows);
        assert!(row_bytes >= n_g * ((128 * usize::from(mat.bits)) / 8));
        assert!(indices.len() >= row_end * row_bytes);
        assert!(mat.nf.len() >= row_end * n_g);
        for m in 0..M {
            assert!(acts[m].has_deinterleaved_g128(in_pad));
            assert!(acts[m].scales.len() >= n_g);
            assert!(outs[m].len() >= row_count);
        }

        let use_tiled = mat.nf_tiled4.len() >= (row_end / 4) * n_g * 4;
        let lead = if use_tiled {
            ((4 - (row_start % 4)) % 4).min(row_count)
        } else {
            0
        };

        // SAFETY: NEON+dotprod enabled; all pointer bounds verified above.
        unsafe {
            let lut = vld1q_s8(mat.table.as_ptr());
            let idx_base = indices.as_ptr();
            let nf_base = mat.nf.as_ptr();
            let nf_tiled_base = mat.nf_tiled4.as_ptr();

            let mut s_ptrs = [std::ptr::null::<f32>(); M];
            let mut out_ptrs = [std::ptr::null_mut::<f32>(); M];
            for m in 0..M {
                s_ptrs[m] = acts[m].scales.as_ptr();
                out_ptrs[m] = outs[m].as_mut_ptr();
            }

            match mat.bits {
                2 => {
                    let mut q_ptrs = [std::ptr::null::<i8>(); M];
                    for m in 0..M {
                        q_ptrs[m] = acts[m].q_cq2.as_ptr();
                    }
                    let mask_03 = vdupq_n_u8(0x03);
                    let mut local_r = 0usize;

                    while local_r < lead {
                        let r = row_start + local_r;
                        cq2_row1_m_dotprod(
                            idx_base.add(r * row_bytes),
                            nf_base.add(r * n_g),
                            &q_ptrs,
                            &s_ptrs,
                            n_g,
                            lut,
                            mask_03,
                            &out_ptrs,
                            local_r,
                        );
                        local_r += 1;
                    }

                    while local_r + 4 <= row_count {
                        let r0 = row_start + local_r;
                        let p0 = idx_base.add(r0 * row_bytes);
                        let p1 = p0.add(row_bytes);
                        let p2 = p1.add(row_bytes);
                        let p3 = p2.add(row_bytes);
                        let nf_quad = if use_tiled {
                            nf_tiled_base.add((r0 / 4) * n_g * 4)
                        } else {
                            nf_base.add(r0 * n_g)
                        };

                        let mut acc_lo = [vdupq_n_f64(0.0); M];
                        let mut acc_hi = [vdupq_n_f64(0.0); M];

                        for gi in 0..n_g {
                            let q_base = gi * 128;
                            let p_off = gi * 32;
                            let (nf_lo, nf_hi) = load_nf4_f64_neon(nf_quad, gi, n_g, use_tiled);

                            let (d0, d1) = cq2_halfquad_m_dotprod(
                                p0.add(p_off),
                                p1.add(p_off),
                                &q_ptrs,
                                q_base,
                                lut,
                                mask_03,
                            );
                            for m in 0..M {
                                acc_lo[m] = accum2_f64_neon(
                                    d0[m],
                                    d1[m],
                                    nf_lo,
                                    *s_ptrs[m].add(gi),
                                    acc_lo[m],
                                );
                            }

                            let (d2, d3) = cq2_halfquad_m_dotprod(
                                p2.add(p_off),
                                p3.add(p_off),
                                &q_ptrs,
                                q_base,
                                lut,
                                mask_03,
                            );
                            for m in 0..M {
                                acc_hi[m] = accum2_f64_neon(
                                    d2[m],
                                    d3[m],
                                    nf_hi,
                                    *s_ptrs[m].add(gi),
                                    acc_hi[m],
                                );
                            }
                        }

                        for m in 0..M {
                            store4_f64_as_f32_neon(out_ptrs[m].add(local_r), acc_lo[m], acc_hi[m]);
                        }
                        local_r += 4;
                    }

                    while local_r < row_count {
                        let r = row_start + local_r;
                        cq2_row1_m_dotprod(
                            idx_base.add(r * row_bytes),
                            nf_base.add(r * n_g),
                            &q_ptrs,
                            &s_ptrs,
                            n_g,
                            lut,
                            mask_03,
                            &out_ptrs,
                            local_r,
                        );
                        local_r += 1;
                    }
                }
                4 => {
                    let mut q_ptrs = [std::ptr::null::<i8>(); M];
                    for m in 0..M {
                        q_ptrs[m] = acts[m].q_cq4.as_ptr();
                    }
                    let mask_0f = vdupq_n_u8(0x0F);
                    let mut local_r = 0usize;

                    while local_r < lead {
                        let r = row_start + local_r;
                        cq4_row1_m_dotprod(
                            idx_base.add(r * row_bytes),
                            nf_base.add(r * n_g),
                            &q_ptrs,
                            &s_ptrs,
                            n_g,
                            lut,
                            mask_0f,
                            &out_ptrs,
                            local_r,
                        );
                        local_r += 1;
                    }

                    while local_r + 4 <= row_count {
                        let r0 = row_start + local_r;
                        let p0 = idx_base.add(r0 * row_bytes);
                        let p1 = p0.add(row_bytes);
                        let p2 = p1.add(row_bytes);
                        let p3 = p2.add(row_bytes);
                        let nf_quad = if use_tiled {
                            nf_tiled_base.add((r0 / 4) * n_g * 4)
                        } else {
                            nf_base.add(r0 * n_g)
                        };

                        let mut acc_lo = [vdupq_n_f64(0.0); M];
                        let mut acc_hi = [vdupq_n_f64(0.0); M];

                        for gi in 0..n_g {
                            let q_base = gi * 128;
                            let p_off = gi * 64;
                            let (nf_lo, nf_hi) = load_nf4_f64_neon(nf_quad, gi, n_g, use_tiled);

                            let (d0, d1) = cq4_halfquad_m_dotprod(
                                p0.add(p_off),
                                p1.add(p_off),
                                &q_ptrs,
                                q_base,
                                lut,
                                mask_0f,
                            );
                            for m in 0..M {
                                acc_lo[m] = accum2_f64_neon(
                                    d0[m],
                                    d1[m],
                                    nf_lo,
                                    *s_ptrs[m].add(gi),
                                    acc_lo[m],
                                );
                            }

                            let (d2, d3) = cq4_halfquad_m_dotprod(
                                p2.add(p_off),
                                p3.add(p_off),
                                &q_ptrs,
                                q_base,
                                lut,
                                mask_0f,
                            );
                            for m in 0..M {
                                acc_hi[m] = accum2_f64_neon(
                                    d2[m],
                                    d3[m],
                                    nf_hi,
                                    *s_ptrs[m].add(gi),
                                    acc_hi[m],
                                );
                            }
                        }

                        for m in 0..M {
                            store4_f64_as_f32_neon(out_ptrs[m].add(local_r), acc_lo[m], acc_hi[m]);
                        }
                        local_r += 4;
                    }

                    while local_r < row_count {
                        let r = row_start + local_r;
                        cq4_row1_m_dotprod(
                            idx_base.add(r * row_bytes),
                            nf_base.add(r * n_g),
                            &q_ptrs,
                            &s_ptrs,
                            n_g,
                            lut,
                            mask_0f,
                            &out_ptrs,
                            local_r,
                        );
                        local_r += 1;
                    }
                }
                other => unreachable!("unsupported CQ bit width {other}"),
            }
        }
    }

    /// 4-row × `M`-col baseline NEON batched matmul for `group_size == 128` (`M` in `2..=4`),
    /// reusing each activation load across 4 output rows, unpacking weights once across `M`
    /// columns, sharing `nf_tiled4` across all `M` columns, and accumulating in SIMD `float64x2_t`.
    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_lines, clippy::many_single_char_names)]
    unsafe fn qmat_mat_slice_neon_g128_4xm<const M: usize>(
        indices: &[u8],
        mat: &QMat,
        row_start: usize,
        row_count: usize,
        acts: &[&QuantizedActivation],
        outs: &mut [&mut [f32]],
    ) {
        assert_eq!(acts.len(), M);
        assert_eq!(outs.len(), M);

        let n_g = mat.n_groups;
        let in_pad = n_g * 128;
        let row_bytes = mat.row_bytes;
        let row_end = row_start
            .checked_add(row_count)
            .expect("qmat_mat_slice row range overflow");
        assert!(row_end <= mat.rows);
        assert!(row_bytes >= n_g * ((128 * usize::from(mat.bits)) / 8));
        assert!(indices.len() >= row_end * row_bytes);
        assert!(mat.nf.len() >= row_end * n_g);
        for m in 0..M {
            assert!(acts[m].has_deinterleaved_g128(in_pad));
            assert!(acts[m].scales.len() >= n_g);
            assert!(outs[m].len() >= row_count);
        }

        let use_tiled = mat.nf_tiled4.len() >= (row_end / 4) * n_g * 4;
        let lead = if use_tiled {
            ((4 - (row_start % 4)) % 4).min(row_count)
        } else {
            0
        };

        // SAFETY: NEON enabled; all pointer bounds verified above.
        unsafe {
            let lut = vld1q_s8(mat.table.as_ptr());
            let idx_base = indices.as_ptr();
            let nf_base = mat.nf.as_ptr();
            let nf_tiled_base = mat.nf_tiled4.as_ptr();

            let mut s_ptrs = [std::ptr::null::<f32>(); M];
            let mut out_ptrs = [std::ptr::null_mut::<f32>(); M];
            for m in 0..M {
                s_ptrs[m] = acts[m].scales.as_ptr();
                out_ptrs[m] = outs[m].as_mut_ptr();
            }

            match mat.bits {
                2 => {
                    let mut q_ptrs = [std::ptr::null::<i8>(); M];
                    for m in 0..M {
                        q_ptrs[m] = acts[m].q_cq2.as_ptr();
                    }
                    let mask_03 = vdupq_n_u8(0x03);
                    let mut local_r = 0usize;

                    while local_r < lead {
                        let r = row_start + local_r;
                        cq2_row1_m_neon(
                            idx_base.add(r * row_bytes),
                            nf_base.add(r * n_g),
                            &q_ptrs,
                            &s_ptrs,
                            n_g,
                            lut,
                            mask_03,
                            &out_ptrs,
                            local_r,
                        );
                        local_r += 1;
                    }

                    while local_r + 4 <= row_count {
                        let r0 = row_start + local_r;
                        let p0 = idx_base.add(r0 * row_bytes);
                        let p1 = p0.add(row_bytes);
                        let p2 = p1.add(row_bytes);
                        let p3 = p2.add(row_bytes);
                        let nf_quad = if use_tiled {
                            nf_tiled_base.add((r0 / 4) * n_g * 4)
                        } else {
                            nf_base.add(r0 * n_g)
                        };

                        let mut acc_lo = [vdupq_n_f64(0.0); M];
                        let mut acc_hi = [vdupq_n_f64(0.0); M];

                        for gi in 0..n_g {
                            let q_base = gi * 128;
                            let p_off = gi * 32;
                            let mut d0 = [vdupq_n_s32(0); M];
                            let mut d1 = [vdupq_n_s32(0); M];
                            let mut d2 = [vdupq_n_s32(0); M];
                            let mut d3 = [vdupq_n_s32(0); M];

                            for half in 0..2usize {
                                let off = p_off + half * 16;
                                let b0 = vld1q_u8(p0.add(off));
                                let b1 = vld1q_u8(p1.add(off));
                                let b2 = vld1q_u8(p2.add(off));
                                let b3 = vld1q_u8(p3.add(off));
                                let h_off = q_base + half * 16;

                                let w0 = vqtbl1q_s8(lut, vandq_u8(b0, mask_03));
                                let w1 = vqtbl1q_s8(lut, vandq_u8(b1, mask_03));
                                let w2 = vqtbl1q_s8(lut, vandq_u8(b2, mask_03));
                                let w3 = vqtbl1q_s8(lut, vandq_u8(b3, mask_03));
                                for m in 0..M {
                                    let q = vld1q_s8(q_ptrs[m].add(h_off));
                                    d0[m] = dot_i8x16_neon(d0[m], w0, q);
                                    d1[m] = dot_i8x16_neon(d1[m], w1, q);
                                    d2[m] = dot_i8x16_neon(d2[m], w2, q);
                                    d3[m] = dot_i8x16_neon(d3[m], w3, q);
                                }

                                let w0 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<2>(b0), mask_03));
                                let w1 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<2>(b1), mask_03));
                                let w2 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<2>(b2), mask_03));
                                let w3 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<2>(b3), mask_03));
                                for m in 0..M {
                                    let q = vld1q_s8(q_ptrs[m].add(h_off + 32));
                                    d0[m] = dot_i8x16_neon(d0[m], w0, q);
                                    d1[m] = dot_i8x16_neon(d1[m], w1, q);
                                    d2[m] = dot_i8x16_neon(d2[m], w2, q);
                                    d3[m] = dot_i8x16_neon(d3[m], w3, q);
                                }

                                let w0 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<4>(b0), mask_03));
                                let w1 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<4>(b1), mask_03));
                                let w2 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<4>(b2), mask_03));
                                let w3 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<4>(b3), mask_03));
                                for m in 0..M {
                                    let q = vld1q_s8(q_ptrs[m].add(h_off + 64));
                                    d0[m] = dot_i8x16_neon(d0[m], w0, q);
                                    d1[m] = dot_i8x16_neon(d1[m], w1, q);
                                    d2[m] = dot_i8x16_neon(d2[m], w2, q);
                                    d3[m] = dot_i8x16_neon(d3[m], w3, q);
                                }

                                let w0 = vqtbl1q_s8(lut, vshrq_n_u8::<6>(b0));
                                let w1 = vqtbl1q_s8(lut, vshrq_n_u8::<6>(b1));
                                let w2 = vqtbl1q_s8(lut, vshrq_n_u8::<6>(b2));
                                let w3 = vqtbl1q_s8(lut, vshrq_n_u8::<6>(b3));
                                for m in 0..M {
                                    let q = vld1q_s8(q_ptrs[m].add(h_off + 96));
                                    d0[m] = dot_i8x16_neon(d0[m], w0, q);
                                    d1[m] = dot_i8x16_neon(d1[m], w1, q);
                                    d2[m] = dot_i8x16_neon(d2[m], w2, q);
                                    d3[m] = dot_i8x16_neon(d3[m], w3, q);
                                }
                            }

                            let (nf_lo, nf_hi) = load_nf4_f64_neon(nf_quad, gi, n_g, use_tiled);
                            for m in 0..M {
                                accum4_f64_preloaded_neon(
                                    d0[m],
                                    d1[m],
                                    d2[m],
                                    d3[m],
                                    nf_lo,
                                    nf_hi,
                                    *s_ptrs[m].add(gi),
                                    &mut acc_lo[m],
                                    &mut acc_hi[m],
                                );
                            }
                        }

                        for m in 0..M {
                            store4_f64_as_f32_neon(out_ptrs[m].add(local_r), acc_lo[m], acc_hi[m]);
                        }
                        local_r += 4;
                    }

                    while local_r < row_count {
                        let r = row_start + local_r;
                        cq2_row1_m_neon(
                            idx_base.add(r * row_bytes),
                            nf_base.add(r * n_g),
                            &q_ptrs,
                            &s_ptrs,
                            n_g,
                            lut,
                            mask_03,
                            &out_ptrs,
                            local_r,
                        );
                        local_r += 1;
                    }
                }
                4 => {
                    let mut q_ptrs = [std::ptr::null::<i8>(); M];
                    for m in 0..M {
                        q_ptrs[m] = acts[m].q_cq4.as_ptr();
                    }
                    let mask_0f = vdupq_n_u8(0x0F);
                    let mut local_r = 0usize;

                    while local_r < lead {
                        let r = row_start + local_r;
                        cq4_row1_m_neon(
                            idx_base.add(r * row_bytes),
                            nf_base.add(r * n_g),
                            &q_ptrs,
                            &s_ptrs,
                            n_g,
                            lut,
                            mask_0f,
                            &out_ptrs,
                            local_r,
                        );
                        local_r += 1;
                    }

                    while local_r + 4 <= row_count {
                        let r0 = row_start + local_r;
                        let p0 = idx_base.add(r0 * row_bytes);
                        let p1 = p0.add(row_bytes);
                        let p2 = p1.add(row_bytes);
                        let p3 = p2.add(row_bytes);
                        let nf_quad = if use_tiled {
                            nf_tiled_base.add((r0 / 4) * n_g * 4)
                        } else {
                            nf_base.add(r0 * n_g)
                        };

                        let mut acc_lo = [vdupq_n_f64(0.0); M];
                        let mut acc_hi = [vdupq_n_f64(0.0); M];

                        for gi in 0..n_g {
                            let q_base = gi * 128;
                            let p_off = gi * 64;
                            let mut d0 = [vdupq_n_s32(0); M];
                            let mut d1 = [vdupq_n_s32(0); M];
                            let mut d2 = [vdupq_n_s32(0); M];
                            let mut d3 = [vdupq_n_s32(0); M];

                            for chunk in 0..4usize {
                                let off = p_off + chunk * 16;
                                let b0 = vld1q_u8(p0.add(off));
                                let b1 = vld1q_u8(p1.add(off));
                                let b2 = vld1q_u8(p2.add(off));
                                let b3 = vld1q_u8(p3.add(off));
                                let c_off = q_base + chunk * 16;

                                let w0 = vqtbl1q_s8(lut, vandq_u8(b0, mask_0f));
                                let w1 = vqtbl1q_s8(lut, vandq_u8(b1, mask_0f));
                                let w2 = vqtbl1q_s8(lut, vandq_u8(b2, mask_0f));
                                let w3 = vqtbl1q_s8(lut, vandq_u8(b3, mask_0f));
                                for m in 0..M {
                                    let q = vld1q_s8(q_ptrs[m].add(c_off));
                                    d0[m] = dot_i8x16_neon(d0[m], w0, q);
                                    d1[m] = dot_i8x16_neon(d1[m], w1, q);
                                    d2[m] = dot_i8x16_neon(d2[m], w2, q);
                                    d3[m] = dot_i8x16_neon(d3[m], w3, q);
                                }

                                let w0 = vqtbl1q_s8(lut, vshrq_n_u8::<4>(b0));
                                let w1 = vqtbl1q_s8(lut, vshrq_n_u8::<4>(b1));
                                let w2 = vqtbl1q_s8(lut, vshrq_n_u8::<4>(b2));
                                let w3 = vqtbl1q_s8(lut, vshrq_n_u8::<4>(b3));
                                for m in 0..M {
                                    let q = vld1q_s8(q_ptrs[m].add(c_off + 64));
                                    d0[m] = dot_i8x16_neon(d0[m], w0, q);
                                    d1[m] = dot_i8x16_neon(d1[m], w1, q);
                                    d2[m] = dot_i8x16_neon(d2[m], w2, q);
                                    d3[m] = dot_i8x16_neon(d3[m], w3, q);
                                }
                            }

                            let (nf_lo, nf_hi) = load_nf4_f64_neon(nf_quad, gi, n_g, use_tiled);
                            for m in 0..M {
                                accum4_f64_preloaded_neon(
                                    d0[m],
                                    d1[m],
                                    d2[m],
                                    d3[m],
                                    nf_lo,
                                    nf_hi,
                                    *s_ptrs[m].add(gi),
                                    &mut acc_lo[m],
                                    &mut acc_hi[m],
                                );
                            }
                        }

                        for m in 0..M {
                            store4_f64_as_f32_neon(out_ptrs[m].add(local_r), acc_lo[m], acc_hi[m]);
                        }
                        local_r += 4;
                    }

                    while local_r < row_count {
                        let r = row_start + local_r;
                        cq4_row1_m_neon(
                            idx_base.add(r * row_bytes),
                            nf_base.add(r * n_g),
                            &q_ptrs,
                            &s_ptrs,
                            n_g,
                            lut,
                            mask_0f,
                            &out_ptrs,
                            local_r,
                        );
                        local_r += 1;
                    }
                }
                other => unreachable!("unsupported CQ bit width {other}"),
            }
        }
    }

    /// 4-row (paired 2×`M` half-quads) baseline NEON batched matmul for `group_size == 128`
    /// (`M` in `5..=8`): keeps all `2 * M <= 16` integer dot accumulators live in `v0..v31`
    /// without spilling, unpacks every weight row once across all `M` columns, shares `nf_tiled4`
    /// across all 4 rows × `M` columns, and accumulates directly in SIMD `float64x2_t`.
    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_lines, clippy::many_single_char_names)]
    unsafe fn qmat_mat_slice_neon_g128_2xm<const M: usize>(
        indices: &[u8],
        mat: &QMat,
        row_start: usize,
        row_count: usize,
        acts: &[&QuantizedActivation],
        outs: &mut [&mut [f32]],
    ) {
        assert_eq!(acts.len(), M);
        assert_eq!(outs.len(), M);

        let n_g = mat.n_groups;
        let in_pad = n_g * 128;
        let row_bytes = mat.row_bytes;
        let row_end = row_start
            .checked_add(row_count)
            .expect("qmat_mat_slice row range overflow");
        assert!(row_end <= mat.rows);
        assert!(row_bytes >= n_g * ((128 * usize::from(mat.bits)) / 8));
        assert!(indices.len() >= row_end * row_bytes);
        assert!(mat.nf.len() >= row_end * n_g);
        for m in 0..M {
            assert!(acts[m].has_deinterleaved_g128(in_pad));
            assert!(acts[m].scales.len() >= n_g);
            assert!(outs[m].len() >= row_count);
        }

        let use_tiled = mat.nf_tiled4.len() >= (row_end / 4) * n_g * 4;
        let lead = if use_tiled {
            ((4 - (row_start % 4)) % 4).min(row_count)
        } else {
            0
        };

        // SAFETY: NEON enabled; all pointer bounds verified above.
        unsafe {
            let lut = vld1q_s8(mat.table.as_ptr());
            let idx_base = indices.as_ptr();
            let nf_base = mat.nf.as_ptr();
            let nf_tiled_base = mat.nf_tiled4.as_ptr();

            let mut s_ptrs = [std::ptr::null::<f32>(); M];
            let mut out_ptrs = [std::ptr::null_mut::<f32>(); M];
            for m in 0..M {
                s_ptrs[m] = acts[m].scales.as_ptr();
                out_ptrs[m] = outs[m].as_mut_ptr();
            }

            match mat.bits {
                2 => {
                    let mut q_ptrs = [std::ptr::null::<i8>(); M];
                    for m in 0..M {
                        q_ptrs[m] = acts[m].q_cq2.as_ptr();
                    }
                    let mask_03 = vdupq_n_u8(0x03);
                    let mut local_r = 0usize;

                    while local_r < lead {
                        let r = row_start + local_r;
                        cq2_row1_m_neon(
                            idx_base.add(r * row_bytes),
                            nf_base.add(r * n_g),
                            &q_ptrs,
                            &s_ptrs,
                            n_g,
                            lut,
                            mask_03,
                            &out_ptrs,
                            local_r,
                        );
                        local_r += 1;
                    }

                    while local_r + 4 <= row_count {
                        let r0 = row_start + local_r;
                        let p0 = idx_base.add(r0 * row_bytes);
                        let p1 = p0.add(row_bytes);
                        let p2 = p1.add(row_bytes);
                        let p3 = p2.add(row_bytes);
                        let nf_quad = if use_tiled {
                            nf_tiled_base.add((r0 / 4) * n_g * 4)
                        } else {
                            nf_base.add(r0 * n_g)
                        };

                        let mut acc_lo = [vdupq_n_f64(0.0); M];
                        let mut acc_hi = [vdupq_n_f64(0.0); M];

                        for gi in 0..n_g {
                            let q_base = gi * 128;
                            let p_off = gi * 32;
                            let (nf_lo, nf_hi) = load_nf4_f64_neon(nf_quad, gi, n_g, use_tiled);

                            let (d0, d1) = cq2_halfquad_m_neon(
                                p0.add(p_off),
                                p1.add(p_off),
                                &q_ptrs,
                                q_base,
                                lut,
                                mask_03,
                            );
                            for m in 0..M {
                                acc_lo[m] = accum2_f64_neon(
                                    d0[m],
                                    d1[m],
                                    nf_lo,
                                    *s_ptrs[m].add(gi),
                                    acc_lo[m],
                                );
                            }

                            let (d2, d3) = cq2_halfquad_m_neon(
                                p2.add(p_off),
                                p3.add(p_off),
                                &q_ptrs,
                                q_base,
                                lut,
                                mask_03,
                            );
                            for m in 0..M {
                                acc_hi[m] = accum2_f64_neon(
                                    d2[m],
                                    d3[m],
                                    nf_hi,
                                    *s_ptrs[m].add(gi),
                                    acc_hi[m],
                                );
                            }
                        }

                        for m in 0..M {
                            store4_f64_as_f32_neon(out_ptrs[m].add(local_r), acc_lo[m], acc_hi[m]);
                        }
                        local_r += 4;
                    }

                    while local_r < row_count {
                        let r = row_start + local_r;
                        cq2_row1_m_neon(
                            idx_base.add(r * row_bytes),
                            nf_base.add(r * n_g),
                            &q_ptrs,
                            &s_ptrs,
                            n_g,
                            lut,
                            mask_03,
                            &out_ptrs,
                            local_r,
                        );
                        local_r += 1;
                    }
                }
                4 => {
                    let mut q_ptrs = [std::ptr::null::<i8>(); M];
                    for m in 0..M {
                        q_ptrs[m] = acts[m].q_cq4.as_ptr();
                    }
                    let mask_0f = vdupq_n_u8(0x0F);
                    let mut local_r = 0usize;

                    while local_r < lead {
                        let r = row_start + local_r;
                        cq4_row1_m_neon(
                            idx_base.add(r * row_bytes),
                            nf_base.add(r * n_g),
                            &q_ptrs,
                            &s_ptrs,
                            n_g,
                            lut,
                            mask_0f,
                            &out_ptrs,
                            local_r,
                        );
                        local_r += 1;
                    }

                    while local_r + 4 <= row_count {
                        let r0 = row_start + local_r;
                        let p0 = idx_base.add(r0 * row_bytes);
                        let p1 = p0.add(row_bytes);
                        let p2 = p1.add(row_bytes);
                        let p3 = p2.add(row_bytes);
                        let nf_quad = if use_tiled {
                            nf_tiled_base.add((r0 / 4) * n_g * 4)
                        } else {
                            nf_base.add(r0 * n_g)
                        };

                        let mut acc_lo = [vdupq_n_f64(0.0); M];
                        let mut acc_hi = [vdupq_n_f64(0.0); M];

                        for gi in 0..n_g {
                            let q_base = gi * 128;
                            let p_off = gi * 64;
                            let (nf_lo, nf_hi) = load_nf4_f64_neon(nf_quad, gi, n_g, use_tiled);

                            let (d0, d1) = cq4_halfquad_m_neon(
                                p0.add(p_off),
                                p1.add(p_off),
                                &q_ptrs,
                                q_base,
                                lut,
                                mask_0f,
                            );
                            for m in 0..M {
                                acc_lo[m] = accum2_f64_neon(
                                    d0[m],
                                    d1[m],
                                    nf_lo,
                                    *s_ptrs[m].add(gi),
                                    acc_lo[m],
                                );
                            }

                            let (d2, d3) = cq4_halfquad_m_neon(
                                p2.add(p_off),
                                p3.add(p_off),
                                &q_ptrs,
                                q_base,
                                lut,
                                mask_0f,
                            );
                            for m in 0..M {
                                acc_hi[m] = accum2_f64_neon(
                                    d2[m],
                                    d3[m],
                                    nf_hi,
                                    *s_ptrs[m].add(gi),
                                    acc_hi[m],
                                );
                            }
                        }

                        for m in 0..M {
                            store4_f64_as_f32_neon(out_ptrs[m].add(local_r), acc_lo[m], acc_hi[m]);
                        }
                        local_r += 4;
                    }

                    while local_r < row_count {
                        let r = row_start + local_r;
                        cq4_row1_m_neon(
                            idx_base.add(r * row_bytes),
                            nf_base.add(r * n_g),
                            &q_ptrs,
                            &s_ptrs,
                            n_g,
                            lut,
                            mask_0f,
                            &out_ptrs,
                            local_r,
                        );
                        local_r += 1;
                    }
                }
                other => unreachable!("unsupported CQ bit width {other}"),
            }
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    #[allow(clippy::too_many_lines)]
    pub unsafe fn qmat_mat_slice_dotprod(
        mmap: &[u8],
        mat: &QMat,
        row_start: usize,
        row_count: usize,
        acts: &[&QuantizedActivation],
        outs: &mut [&mut [f32]],
    ) {
        let m_total = acts.len();
        assert_eq!(m_total, outs.len());
        if m_total == 0 || row_count == 0 {
            return;
        }
        // SAFETY: NEON+dotprod enabled by this function's `#[target_feature]`.
        unsafe {
            if m_total == 1 {
                qmat_vec_slice_dotprod(mmap, mat, row_start, row_count, acts[0], outs[0]);
                return;
            }

            let in_pad = mat.n_groups * 128;
            if mat.group_size == 128 && acts.iter().all(|a| a.has_deinterleaved_g128(in_pad)) {
                let indices = mat.indices(mmap);
                let mut offset = 0usize;
                while offset < m_total {
                    match m_total - offset {
                        1 => {
                            qmat_vec_slice_dotprod_g128_fast(
                                indices,
                                mat,
                                row_start,
                                row_count,
                                acts[offset],
                                outs[offset],
                            );
                            offset += 1;
                        }
                        2 => {
                            qmat_mat_slice_dotprod_g128_4xm::<2>(
                                indices,
                                mat,
                                row_start,
                                row_count,
                                &acts[offset..offset + 2],
                                &mut outs[offset..offset + 2],
                            );
                            offset += 2;
                        }
                        3 => {
                            qmat_mat_slice_dotprod_g128_4xm::<3>(
                                indices,
                                mat,
                                row_start,
                                row_count,
                                &acts[offset..offset + 3],
                                &mut outs[offset..offset + 3],
                            );
                            offset += 3;
                        }
                        4 => {
                            qmat_mat_slice_dotprod_g128_4xm::<4>(
                                indices,
                                mat,
                                row_start,
                                row_count,
                                &acts[offset..offset + 4],
                                &mut outs[offset..offset + 4],
                            );
                            offset += 4;
                        }
                        5 => {
                            qmat_mat_slice_dotprod_g128_2xm::<5>(
                                indices,
                                mat,
                                row_start,
                                row_count,
                                &acts[offset..offset + 5],
                                &mut outs[offset..offset + 5],
                            );
                            offset += 5;
                        }
                        6 => {
                            qmat_mat_slice_dotprod_g128_2xm::<6>(
                                indices,
                                mat,
                                row_start,
                                row_count,
                                &acts[offset..offset + 6],
                                &mut outs[offset..offset + 6],
                            );
                            offset += 6;
                        }
                        7 => {
                            qmat_mat_slice_dotprod_g128_2xm::<7>(
                                indices,
                                mat,
                                row_start,
                                row_count,
                                &acts[offset..offset + 7],
                                &mut outs[offset..offset + 7],
                            );
                            offset += 7;
                        }
                        _ => {
                            qmat_mat_slice_dotprod_g128_2xm::<8>(
                                indices,
                                mat,
                                row_start,
                                row_count,
                                &acts[offset..offset + 8],
                                &mut outs[offset..offset + 8],
                            );
                            offset += 8;
                        }
                    }
                }
                return;
            }

            for (act, out) in acts.iter().zip(outs.iter_mut()) {
                qmat_vec_slice_dotprod(mmap, mat, row_start, row_count, act, out);
            }
        }
    }

    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_lines)]
    pub unsafe fn qmat_mat_slice_neon(
        mmap: &[u8],
        mat: &QMat,
        row_start: usize,
        row_count: usize,
        acts: &[&QuantizedActivation],
        outs: &mut [&mut [f32]],
    ) {
        let m_total = acts.len();
        assert_eq!(m_total, outs.len());
        if m_total == 0 || row_count == 0 {
            return;
        }
        // SAFETY: NEON enabled by this function's `#[target_feature]`.
        unsafe {
            if m_total == 1 {
                qmat_vec_slice_neon(mmap, mat, row_start, row_count, acts[0], outs[0]);
                return;
            }

            let in_pad = mat.n_groups * 128;
            if mat.group_size == 128 && acts.iter().all(|a| a.has_deinterleaved_g128(in_pad)) {
                let indices = mat.indices(mmap);
                let mut offset = 0usize;
                while offset < m_total {
                    match m_total - offset {
                        1 => {
                            qmat_vec_slice_neon_g128_fast(
                                indices,
                                mat,
                                row_start,
                                row_count,
                                acts[offset],
                                outs[offset],
                            );
                            offset += 1;
                        }
                        2 => {
                            qmat_mat_slice_neon_g128_4xm::<2>(
                                indices,
                                mat,
                                row_start,
                                row_count,
                                &acts[offset..offset + 2],
                                &mut outs[offset..offset + 2],
                            );
                            offset += 2;
                        }
                        3 => {
                            qmat_mat_slice_neon_g128_4xm::<3>(
                                indices,
                                mat,
                                row_start,
                                row_count,
                                &acts[offset..offset + 3],
                                &mut outs[offset..offset + 3],
                            );
                            offset += 3;
                        }
                        4 => {
                            qmat_mat_slice_neon_g128_4xm::<4>(
                                indices,
                                mat,
                                row_start,
                                row_count,
                                &acts[offset..offset + 4],
                                &mut outs[offset..offset + 4],
                            );
                            offset += 4;
                        }
                        5 => {
                            qmat_mat_slice_neon_g128_2xm::<5>(
                                indices,
                                mat,
                                row_start,
                                row_count,
                                &acts[offset..offset + 5],
                                &mut outs[offset..offset + 5],
                            );
                            offset += 5;
                        }
                        6 => {
                            qmat_mat_slice_neon_g128_2xm::<6>(
                                indices,
                                mat,
                                row_start,
                                row_count,
                                &acts[offset..offset + 6],
                                &mut outs[offset..offset + 6],
                            );
                            offset += 6;
                        }
                        7 => {
                            qmat_mat_slice_neon_g128_2xm::<7>(
                                indices,
                                mat,
                                row_start,
                                row_count,
                                &acts[offset..offset + 7],
                                &mut outs[offset..offset + 7],
                            );
                            offset += 7;
                        }
                        _ => {
                            qmat_mat_slice_neon_g128_2xm::<8>(
                                indices,
                                mat,
                                row_start,
                                row_count,
                                &acts[offset..offset + 8],
                                &mut outs[offset..offset + 8],
                            );
                            offset += 8;
                        }
                    }
                }
                return;
            }

            for (act, out) in acts.iter().zip(outs.iter_mut()) {
                qmat_vec_slice_neon(mmap, mat, row_start, row_count, act, out);
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
        let len = a.len().min(b.len());
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        // SAFETY: NEON enabled; loop bounds guarantee valid reads for `len` elements.
        unsafe {
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let mut acc2 = vdupq_n_f32(0.0);
            let mut acc3 = vdupq_n_f32(0.0);
            let mut i = 0usize;

            while i + 16 <= len {
                acc0 = vfmaq_f32(acc0, vld1q_f32(a_ptr.add(i)), vld1q_f32(b_ptr.add(i)));
                acc1 = vfmaq_f32(
                    acc1,
                    vld1q_f32(a_ptr.add(i + 4)),
                    vld1q_f32(b_ptr.add(i + 4)),
                );
                acc2 = vfmaq_f32(
                    acc2,
                    vld1q_f32(a_ptr.add(i + 8)),
                    vld1q_f32(b_ptr.add(i + 8)),
                );
                acc3 = vfmaq_f32(
                    acc3,
                    vld1q_f32(a_ptr.add(i + 12)),
                    vld1q_f32(b_ptr.add(i + 12)),
                );
                i += 16;
            }

            let mut acc = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
            while i + 4 <= len {
                acc = vfmaq_f32(acc, vld1q_f32(a_ptr.add(i)), vld1q_f32(b_ptr.add(i)));
                i += 4;
            }

            let mut sum = vaddvq_f32(acc);
            while i < len {
                sum += *a_ptr.add(i) * *b_ptr.add(i);
                i += 1;
            }
            sum
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn fwht4_neon(v: float32x4_t, sign_odd: float32x4_t) -> float32x4_t {
        let evens = vtrn1q_f32(v, v);
        let odds = vtrn2q_f32(v, v);
        let s1 = vaddq_f32(evens, vmulq_f32(odds, sign_odd));
        let lo = vget_low_f32(s1);
        let hi = vget_high_f32(s1);
        vcombine_f32(vadd_f32(lo, hi), vsub_f32(lo, hi))
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn fwht_neon(data: &mut [f32]) {
        let len_total = data.len();
        if len_total < 8 {
            fwht_scalar(data);
            return;
        }
        let ptr = data.as_mut_ptr();

        // SAFETY: NEON enabled; `len_total` is a power of two >= 8.
        unsafe {
            let sign_arr = [1.0f32, -1.0, 1.0, -1.0];
            let sign_odd = vld1q_f32(sign_arr.as_ptr());

            let mut base = 0usize;
            while base < len_total {
                let v0 = fwht4_neon(vld1q_f32(ptr.add(base)), sign_odd);
                let v1 = fwht4_neon(vld1q_f32(ptr.add(base + 4)), sign_odd);
                vst1q_f32(ptr.add(base), vaddq_f32(v0, v1));
                vst1q_f32(ptr.add(base + 4), vsubq_f32(v0, v1));
                base += 8;
            }

            let mut half = 8usize;
            while half < len_total {
                let step = half * 2;
                let mut b = 0usize;
                while b < len_total {
                    let mut offset = b;
                    let end = b + half;
                    while offset < end {
                        let lhs = vld1q_f32(ptr.add(offset));
                        let rhs = vld1q_f32(ptr.add(offset + half));
                        vst1q_f32(ptr.add(offset), vaddq_f32(lhs, rhs));
                        vst1q_f32(ptr.add(offset + half), vsubq_f32(lhs, rhs));
                        offset += 4;
                    }
                    b += step;
                }
                half = step;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn kron_16x32_neon(
        z: &[f32; 512],
        a: &[f32],
        b: &[f32],
        tmp: &mut [f32; 512],
        out: &mut [f32; 512],
    ) {
        assert!(a.len() >= 256);
        assert!(b.len() >= 1024);

        let b_ptr = b.as_ptr();
        let tmp_ptr = tmp.as_mut_ptr();
        let out_ptr = out.as_mut_ptr();

        // SAFETY: NEON enabled; slice lengths verified above (z/tmp/out = 512, a >= 256, b >= 1024).
        unsafe {
            for i in 0..16 {
                let mut t0 = vdupq_n_f32(0.0);
                let mut t1 = vdupq_n_f32(0.0);
                let mut t2 = vdupq_n_f32(0.0);
                let mut t3 = vdupq_n_f32(0.0);
                let mut t4 = vdupq_n_f32(0.0);
                let mut t5 = vdupq_n_f32(0.0);
                let mut t6 = vdupq_n_f32(0.0);
                let mut t7 = vdupq_n_f32(0.0);
                let z_base = i * 32;
                for j in 0..32 {
                    let zv = vdupq_n_f32(z[z_base + j]);
                    let bp = b_ptr.add(j * 32);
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

            for k in 0..16 {
                let mut o0 = vdupq_n_f32(0.0);
                let mut o1 = vdupq_n_f32(0.0);
                let mut o2 = vdupq_n_f32(0.0);
                let mut o3 = vdupq_n_f32(0.0);
                let mut o4 = vdupq_n_f32(0.0);
                let mut o5 = vdupq_n_f32(0.0);
                let mut o6 = vdupq_n_f32(0.0);
                let mut o7 = vdupq_n_f32(0.0);
                for i in 0..16 {
                    let av = vdupq_n_f32(a[i * 16 + k]);
                    let tp = tmp_ptr.add(i * 32);
                    o0 = vfmaq_f32(o0, av, vld1q_f32(tp));
                    o1 = vfmaq_f32(o1, av, vld1q_f32(tp.add(4)));
                    o2 = vfmaq_f32(o2, av, vld1q_f32(tp.add(8)));
                    o3 = vfmaq_f32(o3, av, vld1q_f32(tp.add(12)));
                    o4 = vfmaq_f32(o4, av, vld1q_f32(tp.add(16)));
                    o5 = vfmaq_f32(o5, av, vld1q_f32(tp.add(20)));
                    o6 = vfmaq_f32(o6, av, vld1q_f32(tp.add(24)));
                    o7 = vfmaq_f32(o7, av, vld1q_f32(tp.add(28)));
                }
                let op = out_ptr.add(k * 32);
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

    #[target_feature(enable = "neon")]
    pub unsafe fn quantize_rotated_group_neon(
        tmp: &mut [f32],
        inv_sqrt_g: f32,
        q_dst: &mut [i8],
    ) -> f32 {
        let len = tmp.len();
        assert_eq!(len, q_dst.len());
        let t_ptr = tmp.as_mut_ptr();
        let q_ptr = q_dst.as_mut_ptr();

        // SAFETY: NEON enabled; `tmp` and `q_dst` have equal length `len`.
        unsafe {
            let inv_sqrt_v = vdupq_n_f32(inv_sqrt_g);
            let mut mx_v = vdupq_n_f32(0.0);

            let mut i = 0usize;
            while i + 4 <= len {
                let v = vmulq_f32(vld1q_f32(t_ptr.add(i)), inv_sqrt_v);
                vst1q_f32(t_ptr.add(i), v);
                mx_v = vmaxq_f32(mx_v, vabsq_f32(v));
                i += 4;
            }

            let mut mx = vmaxvq_f32(mx_v);
            while i < len {
                let v = *t_ptr.add(i) * inv_sqrt_g;
                *t_ptr.add(i) = v;
                let av = v.abs();
                if av > mx {
                    mx = av;
                }
                i += 1;
            }

            let scale = if mx > 0.0 { mx / 127.0 } else { 1.0 };
            let inv_scale = 1.0 / scale;
            let inv_scale_v = vdupq_n_f32(inv_scale);
            let half = vdupq_n_f32(0.5);
            let sign_mask = vdupq_n_u32(0x8000_0000);
            let clamp_lo = vdupq_n_f32(-127.0);
            let clamp_hi = vdupq_n_f32(127.0);

            let mut j = 0usize;
            while j + 16 <= len {
                let y0 = vmulq_f32(vld1q_f32(t_ptr.add(j)), inv_scale_v);
                let y1 = vmulq_f32(vld1q_f32(t_ptr.add(j + 4)), inv_scale_v);
                let y2 = vmulq_f32(vld1q_f32(t_ptr.add(j + 8)), inv_scale_v);
                let y3 = vmulq_f32(vld1q_f32(t_ptr.add(j + 12)), inv_scale_v);

                let r0 = vreinterpretq_f32_u32(vorrq_u32(
                    vreinterpretq_u32_f32(vrndmq_f32(vaddq_f32(vabsq_f32(y0), half))),
                    vandq_u32(vreinterpretq_u32_f32(y0), sign_mask),
                ));
                let r1 = vreinterpretq_f32_u32(vorrq_u32(
                    vreinterpretq_u32_f32(vrndmq_f32(vaddq_f32(vabsq_f32(y1), half))),
                    vandq_u32(vreinterpretq_u32_f32(y1), sign_mask),
                ));
                let r2 = vreinterpretq_f32_u32(vorrq_u32(
                    vreinterpretq_u32_f32(vrndmq_f32(vaddq_f32(vabsq_f32(y2), half))),
                    vandq_u32(vreinterpretq_u32_f32(y2), sign_mask),
                ));
                let r3 = vreinterpretq_f32_u32(vorrq_u32(
                    vreinterpretq_u32_f32(vrndmq_f32(vaddq_f32(vabsq_f32(y3), half))),
                    vandq_u32(vreinterpretq_u32_f32(y3), sign_mask),
                ));

                let i0 = vcvtq_s32_f32(vmaxq_f32(clamp_lo, vminq_f32(clamp_hi, r0)));
                let i1 = vcvtq_s32_f32(vmaxq_f32(clamp_lo, vminq_f32(clamp_hi, r1)));
                let i2 = vcvtq_s32_f32(vmaxq_f32(clamp_lo, vminq_f32(clamp_hi, r2)));
                let i3 = vcvtq_s32_f32(vmaxq_f32(clamp_lo, vminq_f32(clamp_hi, r3)));

                let p01 = vqmovn_high_s32(vqmovn_s32(i0), i1);
                let p23 = vqmovn_high_s32(vqmovn_s32(i2), i3);
                let packed = vqmovn_high_s16(vqmovn_s16(p01), p23);
                vst1q_s8(q_ptr.add(j), packed);
                j += 16;
            }

            while j < len {
                *q_ptr.add(j) =
                    round_away_from_zero(*t_ptr.add(j) * inv_scale).clamp(-127.0, 127.0) as i8;
                j += 1;
            }

            scale
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn sum_sq_f64_neon(x: &[f32]) -> f64 {
        let len = x.len();
        let ptr = x.as_ptr();

        // SAFETY: NEON enabled; loop bounds guarantee valid loads for `len` elements.
        unsafe {
            let mut acc0 = vdupq_n_f64(0.0);
            let mut acc1 = vdupq_n_f64(0.0);
            let mut i = 0usize;
            while i + 4 <= len {
                let v = vld1q_f32(ptr.add(i));
                let lo = vcvt_f64_f32(vget_low_f32(v));
                let hi = vcvt_high_f64_f32(v);
                acc0 = vfmaq_f64(acc0, lo, lo);
                acc1 = vfmaq_f64(acc1, hi, hi);
                i += 4;
            }
            let mut ss = vaddvq_f64(vaddq_f64(acc0, acc1));
            while i < len {
                let fv = f64::from(*ptr.add(i));
                ss += fv * fv;
                i += 1;
            }
            ss
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn zc_rms_norm_neon(x: &[f32], scale: &[f32], out: &mut [f32]) {
        let len = x.len().min(scale.len()).min(out.len());
        // SAFETY: NEON enabled; slice bounds clamped to `len`.
        unsafe {
            let ss = sum_sq_f64_neon(&x[..len]);
            let inv = (1.0 / (ss / len as f64 + 1e-6).sqrt()) as f32;
            let inv_v = vdupq_n_f32(inv);
            let ones = vdupq_n_f32(1.0);
            let x_ptr = x.as_ptr();
            let s_ptr = scale.as_ptr();
            let o_ptr = out.as_mut_ptr();

            let mut i = 0usize;
            while i + 4 <= len {
                let xv = vld1q_f32(x_ptr.add(i));
                let sv = vaddq_f32(ones, vld1q_f32(s_ptr.add(i)));
                vst1q_f32(o_ptr.add(i), vmulq_f32(vmulq_f32(sv, xv), inv_v));
                i += 4;
            }
            while i < len {
                *o_ptr.add(i) = (1.0 + *s_ptr.add(i)) * *x_ptr.add(i) * inv;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn zc_rms_norm_inplace_neon(x: &mut [f32], scale: &[f32]) {
        let len = x.len().min(scale.len());
        // SAFETY: NEON enabled; slice bounds clamped to `len`.
        unsafe {
            let ss = sum_sq_f64_neon(&x[..len]);
            let inv = (1.0 / (ss / len as f64 + 1e-6).sqrt()) as f32;
            let inv_v = vdupq_n_f32(inv);
            let ones = vdupq_n_f32(1.0);
            let x_ptr = x.as_mut_ptr();
            let s_ptr = scale.as_ptr();

            let mut i = 0usize;
            while i + 4 <= len {
                let xv = vld1q_f32(x_ptr.add(i));
                let sv = vaddq_f32(ones, vld1q_f32(s_ptr.add(i)));
                vst1q_f32(x_ptr.add(i), vmulq_f32(vmulq_f32(sv, xv), inv_v));
                i += 4;
            }
            while i < len {
                *x_ptr.add(i) = (1.0 + *s_ptr.add(i)) * *x_ptr.add(i) * inv;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn rms_norm_unscaled_neon(x: &[f32], out: &mut [f32]) {
        let len = x.len().min(out.len());
        // SAFETY: NEON enabled; slice bounds clamped to `len`.
        unsafe {
            let ss = sum_sq_f64_neon(&x[..len]);
            let inv = (1.0 / (ss / len as f64 + 1e-6).sqrt()) as f32;
            let inv_v = vdupq_n_f32(inv);
            let x_ptr = x.as_ptr();
            let o_ptr = out.as_mut_ptr();

            let mut i = 0usize;
            while i + 4 <= len {
                vst1q_f32(o_ptr.add(i), vmulq_f32(vld1q_f32(x_ptr.add(i)), inv_v));
                i += 4;
            }
            while i < len {
                *o_ptr.add(i) = *x_ptr.add(i) * inv;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn axpy_f32_neon(dst: &mut [f32], src: &[f32], w: f32) {
        let len = dst.len().min(src.len());
        let d_ptr = dst.as_mut_ptr();
        let s_ptr = src.as_ptr();

        // SAFETY: NEON enabled; loop bounds guarantee valid loads/stores for `len` elements.
        // Uses IEEE-754 `add(d, mul(w, s))` to match scalar/SSE4.1/AVX2 bit-exactness.
        unsafe {
            let wv = vdupq_n_f32(w);
            let mut i = 0usize;
            while i + 16 <= len {
                let d0 = vld1q_f32(d_ptr.add(i));
                let d1 = vld1q_f32(d_ptr.add(i + 4));
                let d2 = vld1q_f32(d_ptr.add(i + 8));
                let d3 = vld1q_f32(d_ptr.add(i + 12));
                vst1q_f32(
                    d_ptr.add(i),
                    vaddq_f32(d0, vmulq_f32(wv, vld1q_f32(s_ptr.add(i)))),
                );
                vst1q_f32(
                    d_ptr.add(i + 4),
                    vaddq_f32(d1, vmulq_f32(wv, vld1q_f32(s_ptr.add(i + 4)))),
                );
                vst1q_f32(
                    d_ptr.add(i + 8),
                    vaddq_f32(d2, vmulq_f32(wv, vld1q_f32(s_ptr.add(i + 8)))),
                );
                vst1q_f32(
                    d_ptr.add(i + 12),
                    vaddq_f32(d3, vmulq_f32(wv, vld1q_f32(s_ptr.add(i + 12)))),
                );
                i += 16;
            }
            while i + 4 <= len {
                let dv = vld1q_f32(d_ptr.add(i));
                vst1q_f32(
                    d_ptr.add(i),
                    vaddq_f32(dv, vmulq_f32(wv, vld1q_f32(s_ptr.add(i)))),
                );
                i += 4;
            }
            while i < len {
                *d_ptr.add(i) += w * *s_ptr.add(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn rope_inplace_with_trig_f32_neon(x: &mut [f32], cos: &[f32], sin: &[f32]) {
        let half = (x.len() / 2).min(cos.len()).min(sin.len());
        let lo_ptr = x.as_mut_ptr();
        // SAFETY: `2 * half <= x.len()`, so `lo_ptr[0..half]` and `hi_ptr[0..half]` are disjoint
        // and valid for reads/writes; `c_ptr` and `s_ptr` are valid for `half` reads.
        // Uses IEEE-754 `sub(mul, mul)` / `add(mul, mul)` to match scalar/SSE4.1/AVX2 bit-exactness.
        unsafe {
            let hi_ptr = lo_ptr.add(half);
            let c_ptr = cos.as_ptr();
            let s_ptr = sin.as_ptr();
            let mut i = 0usize;
            while i + 4 <= half {
                let x0 = vld1q_f32(lo_ptr.add(i));
                let x1 = vld1q_f32(hi_ptr.add(i));
                let c = vld1q_f32(c_ptr.add(i));
                let s = vld1q_f32(s_ptr.add(i));
                let out0 = vsubq_f32(vmulq_f32(x0, c), vmulq_f32(x1, s));
                let out1 = vaddq_f32(vmulq_f32(x1, c), vmulq_f32(x0, s));
                vst1q_f32(lo_ptr.add(i), out0);
                vst1q_f32(hi_ptr.add(i), out1);
                i += 4;
            }
            while i < half {
                let x0 = *lo_ptr.add(i);
                let x1 = *hi_ptr.add(i);
                let c = *c_ptr.add(i);
                let s = *s_ptr.add(i);
                *lo_ptr.add(i) = x0 * c - x1 * s;
                *hi_ptr.add(i) = x1 * c + x0 * s;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn fma_slice_f32_neon(dst: &mut [f32], a: &[f32], b: &[f32]) {
        let len = dst.len().min(a.len()).min(b.len());
        let d_ptr = dst.as_mut_ptr();
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        // SAFETY: NEON enabled; loop bounds guarantee valid loads/stores for `len` elements.
        unsafe {
            let mut i = 0usize;
            while i + 16 <= len {
                let d0 = vld1q_f32(d_ptr.add(i));
                let d1 = vld1q_f32(d_ptr.add(i + 4));
                let d2 = vld1q_f32(d_ptr.add(i + 8));
                let d3 = vld1q_f32(d_ptr.add(i + 12));
                vst1q_f32(
                    d_ptr.add(i),
                    vfmaq_f32(d0, vld1q_f32(a_ptr.add(i)), vld1q_f32(b_ptr.add(i))),
                );
                vst1q_f32(
                    d_ptr.add(i + 4),
                    vfmaq_f32(d1, vld1q_f32(a_ptr.add(i + 4)), vld1q_f32(b_ptr.add(i + 4))),
                );
                vst1q_f32(
                    d_ptr.add(i + 8),
                    vfmaq_f32(d2, vld1q_f32(a_ptr.add(i + 8)), vld1q_f32(b_ptr.add(i + 8))),
                );
                vst1q_f32(
                    d_ptr.add(i + 12),
                    vfmaq_f32(
                        d3,
                        vld1q_f32(a_ptr.add(i + 12)),
                        vld1q_f32(b_ptr.add(i + 12)),
                    ),
                );
                i += 16;
            }
            while i + 4 <= len {
                let dv = vld1q_f32(d_ptr.add(i));
                vst1q_f32(
                    d_ptr.add(i),
                    vfmaq_f32(dv, vld1q_f32(a_ptr.add(i)), vld1q_f32(b_ptr.add(i))),
                );
                i += 4;
            }
            while i < len {
                *d_ptr.add(i) = (*a_ptr.add(i)).mul_add(*b_ptr.add(i), *d_ptr.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn hada_cond_v_neon(x: &[f32], cond_v: &[f32]) -> [f32; 8] {
        assert!(x.len() >= 512);
        assert!(cond_v.len() >= 512 * 8);
        let x_ptr = x.as_ptr();
        let cv_ptr = cond_v.as_ptr();

        // SAFETY: NEON enabled; bounds verified above (`x >= 512`, `cond_v >= 4096`).
        unsafe {
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i < 512 {
                let xv = vdupq_n_f32(*x_ptr.add(i));
                let row = cv_ptr.add(i * 8);
                acc0 = vfmaq_f32(acc0, xv, vld1q_f32(row));
                acc1 = vfmaq_f32(acc1, xv, vld1q_f32(row.add(4)));
                i += 1;
            }
            let mut out = [0.0f32; 8];
            vst1q_f32(out.as_mut_ptr(), acc0);
            vst1q_f32(out.as_mut_ptr().add(4), acc1);
            out
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn hada_cond_u_neon(sm: &[f32; 8], cond_u: &[f32], out: &mut [f32; 512]) {
        assert!(cond_u.len() >= 8 * 512);
        let cu_ptr = cond_u.as_ptr();
        let o_ptr = out.as_mut_ptr();

        // SAFETY: NEON enabled; bounds verified above (`cond_u >= 4096`, `out == 512`).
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
            while i < 512 {
                let mut c = vfmaq_f32(ones, s0, vld1q_f32(cu_ptr.add(i)));
                c = vfmaq_f32(c, s1, vld1q_f32(cu_ptr.add(512 + i)));
                c = vfmaq_f32(c, s2, vld1q_f32(cu_ptr.add(1024 + i)));
                c = vfmaq_f32(c, s3, vld1q_f32(cu_ptr.add(1536 + i)));
                c = vfmaq_f32(c, s4, vld1q_f32(cu_ptr.add(2048 + i)));
                c = vfmaq_f32(c, s5, vld1q_f32(cu_ptr.add(2560 + i)));
                c = vfmaq_f32(c, s6, vld1q_f32(cu_ptr.add(3072 + i)));
                c = vfmaq_f32(c, s7, vld1q_f32(cu_ptr.add(3584 + i)));
                vst1q_f32(o_ptr.add(i), c);
                i += 4;
            }
        }
    }

    /// 4-wide Cephes/Estrin polynomial `exp(x)` on ARM64 NEON (1-2 ULP accuracy).
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn exp_f32_neon(x: float32x4_t) -> float32x4_t {
        let xc = vminq_f32(vmaxq_f32(x, vdupq_n_f32(EXP_LO)), vdupq_n_f32(EXP_HI));
        let k = vrndnq_f32(vmulq_f32(xc, vdupq_n_f32(EXP_LOG2E)));
        let r = vfmaq_f32(xc, k, vdupq_n_f32(-EXP_LN2_HI));
        let r = vfmaq_f32(r, k, vdupq_n_f32(-EXP_LN2_LO));

        let r2 = vmulq_f32(r, r);
        let r4 = vmulq_f32(r2, r2);
        let p0 = vfmaq_f32(vdupq_n_f32(EXP_C2), vdupq_n_f32(EXP_C3), r);
        let p1 = vfmaq_f32(vdupq_n_f32(EXP_C4), vdupq_n_f32(EXP_C5), r);
        let p2 = vfmaq_f32(vdupq_n_f32(EXP_C6), vdupq_n_f32(EXP_C7), r);
        let q0 = vfmaq_f32(p0, p1, r2);
        let q1 = vfmaq_f32(q0, p2, r4);
        let poly = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.0)), q1, r2);

        let ki = vcvtq_s32_f32(k);
        let pow2k = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(ki, vdupq_n_s32(127))));
        vmulq_f32(poly, pow2k)
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn exp_slice_inplace_neon(x: &mut [f32]) {
        let len = x.len();
        let ptr = x.as_mut_ptr();
        // SAFETY: NEON enabled; all pointer accesses stay within `0..len`.
        unsafe {
            let mut i = 0usize;
            while i + 4 <= len {
                let v = vld1q_f32(ptr.add(i));
                vst1q_f32(ptr.add(i), exp_f32_neon(v));
                i += 4;
            }
            while i < len {
                let p = ptr.add(i);
                *p = (*p).exp();
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn silu_slice_neon(x: &mut [f32]) {
        let len = x.len();
        let ptr = x.as_mut_ptr();
        // SAFETY: NEON enabled; all pointer accesses stay within `0..len`.
        unsafe {
            let ones = vdupq_n_f32(1.0);
            let mut i = 0usize;
            while i + 4 <= len {
                let xv = vld1q_f32(ptr.add(i));
                let ex = exp_f32_neon(vnegq_f32(xv));
                let res = vdivq_f32(xv, vaddq_f32(ones, ex));
                vst1q_f32(ptr.add(i), res);
                i += 4;
            }
            while i < len {
                let p = ptr.add(i);
                *p = silu(*p);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn mul_sigmoid_slice_neon(dst: &mut [f32], gate: &[f32]) {
        let len = dst.len();
        assert_eq!(len, gate.len());
        let d_ptr = dst.as_mut_ptr();
        let g_ptr = gate.as_ptr();
        // SAFETY: NEON enabled; `dst` and `gate` have equal length `len`.
        unsafe {
            let ones = vdupq_n_f32(1.0);
            let mut i = 0usize;
            while i + 4 <= len {
                let dv = vld1q_f32(d_ptr.add(i));
                let gv = vld1q_f32(g_ptr.add(i));
                let ex = exp_f32_neon(vnegq_f32(gv));
                let res = vdivq_f32(dv, vaddq_f32(ones, ex));
                vst1q_f32(d_ptr.add(i), res);
                i += 4;
            }
            while i < len {
                *d_ptr.add(i) *= sigmoid(*g_ptr.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn softmax_inplace_neon(x: &mut [f32]) {
        let len = x.len();
        let ptr = x.as_mut_ptr();
        // SAFETY: NEON enabled; all pointer accesses stay within `0..len`.
        unsafe {
            let mut vmax = vdupq_n_f32(f32::NEG_INFINITY);
            let mut i = 0usize;
            while i + 4 <= len {
                vmax = vmaxq_f32(vmax, vld1q_f32(ptr.add(i)));
                i += 4;
            }
            let mut mx = vmaxvq_f32(vmax);
            while i < len {
                let v = *ptr.add(i);
                if v > mx {
                    mx = v;
                }
                i += 1;
            }

            let max_vec = vdupq_n_f32(mx);
            let mut vsum = vdupq_n_f64(0.0);
            let mut i = 0usize;
            while i + 4 <= len {
                let ex = exp_f32_neon(vsubq_f32(vld1q_f32(ptr.add(i)), max_vec));
                vst1q_f32(ptr.add(i), ex);
                let lo = vcvt_f64_f32(vget_low_f32(ex));
                let hi = vcvt_high_f64_f32(ex);
                vsum = vaddq_f64(vsum, vaddq_f64(lo, hi));
                i += 4;
            }
            let mut sum = vaddvq_f64(vsum);
            while i < len {
                let e = (*ptr.add(i) - mx).exp();
                *ptr.add(i) = e;
                sum += f64::from(e);
                i += 1;
            }

            let inv = (1.0 / sum) as f32;
            let vinv = vdupq_n_f32(inv);
            let mut i = 0usize;
            while i + 4 <= len {
                let v = vld1q_f32(ptr.add(i));
                vst1q_f32(ptr.add(i), vmulq_f32(v, vinv));
                i += 4;
            }
            while i < len {
                *ptr.add(i) *= inv;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn log_sum_exp_neon(x: &[f32]) -> f32 {
        let len = x.len();
        let ptr = x.as_ptr();
        // SAFETY: NEON enabled; all pointer accesses stay within `0..len`.
        unsafe {
            let mut vmax = vdupq_n_f32(f32::NEG_INFINITY);
            let mut i = 0usize;
            while i + 4 <= len {
                vmax = vmaxq_f32(vmax, vld1q_f32(ptr.add(i)));
                i += 4;
            }
            let mut mx = vmaxvq_f32(vmax);
            while i < len {
                let v = *ptr.add(i);
                if v > mx {
                    mx = v;
                }
                i += 1;
            }

            let max_vec = vdupq_n_f32(mx);
            let mut vsum = vdupq_n_f64(0.0);
            let mut i = 0usize;
            while i + 4 <= len {
                let ex = exp_f32_neon(vsubq_f32(vld1q_f32(ptr.add(i)), max_vec));
                let lo = vcvt_f64_f32(vget_low_f32(ex));
                let hi = vcvt_high_f64_f32(ex);
                vsum = vaddq_f64(vsum, vaddq_f64(lo, hi));
                i += 4;
            }
            let mut sum = vaddvq_f64(vsum);
            while i < len {
                sum += f64::from((*ptr.add(i) - mx).exp());
                i += 1;
            }

            mx + (sum.ln() as f32)
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn log_softmax_inplace_neon(x: &mut [f32]) {
        let len = x.len();
        let ptr = x.as_mut_ptr();
        // SAFETY: NEON enabled; all pointer accesses stay within `0..len`.
        unsafe {
            let lse = log_sum_exp_neon(x);
            let vlse = vdupq_n_f32(lse);
            let mut i = 0usize;
            while i + 4 <= len {
                let v = vld1q_f32(ptr.add(i));
                vst1q_f32(ptr.add(i), vsubq_f32(v, vlse));
                i += 4;
            }
            while i < len {
                *ptr.add(i) -= lse;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn fake_quant8_neon(x: &mut [f32]) {
        let len = x.len();
        let ptr = x.as_mut_ptr();
        // SAFETY: NEON enabled; all pointer accesses stay within `0..len`.
        unsafe {
            let mut mx_v0 = vdupq_n_f32(0.0);
            let mut mx_v1 = vdupq_n_f32(0.0);

            let mut i = 0usize;
            while i + 8 <= len {
                let v0 = vld1q_f32(ptr.add(i));
                let v1 = vld1q_f32(ptr.add(i + 4));
                mx_v0 = vmaxq_f32(mx_v0, vabsq_f32(v0));
                mx_v1 = vmaxq_f32(mx_v1, vabsq_f32(v1));
                i += 8;
            }
            mx_v0 = vmaxq_f32(mx_v0, mx_v1);
            while i + 4 <= len {
                let v = vld1q_f32(ptr.add(i));
                mx_v0 = vmaxq_f32(mx_v0, vabsq_f32(v));
                i += 4;
            }

            let mut mx = vmaxvq_f32(mx_v0);
            while i < len {
                let av = (*ptr.add(i)).abs();
                if av > mx {
                    mx = av;
                }
                i += 1;
            }
            if mx == 0.0 {
                return;
            }

            let sc = mx / 127.0;
            let inv_sc = 1.0 / sc;
            let sc_v = vdupq_n_f32(sc);
            let inv_sc_v = vdupq_n_f32(inv_sc);
            let half = vdupq_n_f32(0.5);
            let sign_mask = vdupq_n_u32(0x8000_0000);

            let mut idx = 0usize;
            while idx + 8 <= len {
                let y0 = vmulq_f32(vld1q_f32(ptr.add(idx)), inv_sc_v);
                let y1 = vmulq_f32(vld1q_f32(ptr.add(idx + 4)), inv_sc_v);

                let neg0 = vandq_u32(vcltzq_f32(y0), sign_mask);
                let neg1 = vandq_u32(vcltzq_f32(y1), sign_mask);

                let r0 = vreinterpretq_f32_u32(vorrq_u32(
                    vreinterpretq_u32_f32(vrndmq_f32(vaddq_f32(vabsq_f32(y0), half))),
                    neg0,
                ));
                let r1 = vreinterpretq_f32_u32(vorrq_u32(
                    vreinterpretq_u32_f32(vrndmq_f32(vaddq_f32(vabsq_f32(y1), half))),
                    neg1,
                ));

                vst1q_f32(ptr.add(idx), vmulq_f32(r0, sc_v));
                vst1q_f32(ptr.add(idx + 4), vmulq_f32(r1, sc_v));
                idx += 8;
            }
            while idx + 4 <= len {
                let scaled = vmulq_f32(vld1q_f32(ptr.add(idx)), inv_sc_v);
                let neg = vandq_u32(vcltzq_f32(scaled), sign_mask);
                let rounded = vreinterpretq_f32_u32(vorrq_u32(
                    vreinterpretq_u32_f32(vrndmq_f32(vaddq_f32(vabsq_f32(scaled), half))),
                    neg,
                ));
                vst1q_f32(ptr.add(idx), vmulq_f32(rounded, sc_v));
                idx += 4;
            }
            while idx < len {
                let elem = ptr.add(idx);
                *elem = round_away_from_zero(*elem * inv_sc) * sc;
                idx += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn mhc_finish_neon(
        stream: &mut [f32],
        x: &[f32],
        u: &[f32],
        step: &MhcStep,
        d_model: usize,
    ) {
        assert_eq!(stream.len(), 4 * d_model);
        assert_eq!(x.len(), d_model);
        assert_eq!(u.len(), d_model);

        let s_ptr = stream.as_mut_ptr();
        let x_ptr = x.as_ptr();
        let u_ptr = u.as_ptr();

        // SAFETY: NEON enabled; `stream.len() == 4 * d_model`, `x.len() == u.len() == d_model`.
        // Uses separate IEEE-754 `mul` + `add` in left-associative order for bit-exact parity
        // with `mhc_finish_scalar`.
        unsafe {
            let p0 = s_ptr;
            let p1 = s_ptr.add(d_model);
            let p2 = s_ptr.add(2 * d_model);
            let p3 = s_ptr.add(3 * d_model);

            let hp0 = vdupq_n_f32(step.h_post[0]);
            let hp1 = vdupq_n_f32(step.h_post[1]);
            let hp2 = vdupq_n_f32(step.h_post[2]);
            let hp3 = vdupq_n_f32(step.h_post[3]);

            let r00 = vdupq_n_f32(step.h_res[0][0]);
            let r01 = vdupq_n_f32(step.h_res[0][1]);
            let r02 = vdupq_n_f32(step.h_res[0][2]);
            let r03 = vdupq_n_f32(step.h_res[0][3]);

            let r10 = vdupq_n_f32(step.h_res[1][0]);
            let r11 = vdupq_n_f32(step.h_res[1][1]);
            let r12 = vdupq_n_f32(step.h_res[1][2]);
            let r13 = vdupq_n_f32(step.h_res[1][3]);

            let r20 = vdupq_n_f32(step.h_res[2][0]);
            let r21 = vdupq_n_f32(step.h_res[2][1]);
            let r22 = vdupq_n_f32(step.h_res[2][2]);
            let r23 = vdupq_n_f32(step.h_res[2][3]);

            let r30 = vdupq_n_f32(step.h_res[3][0]);
            let r31 = vdupq_n_f32(step.h_res[3][1]);
            let r32 = vdupq_n_f32(step.h_res[3][2]);
            let r33 = vdupq_n_f32(step.h_res[3][3]);

            let mut col = 0usize;
            while col + 4 <= d_model {
                let delta = vsubq_f32(vld1q_f32(x_ptr.add(col)), vld1q_f32(u_ptr.add(col)));
                let s0 = vld1q_f32(p0.add(col));
                let s1 = vld1q_f32(p1.add(col));
                let s2 = vld1q_f32(p2.add(col));
                let s3 = vld1q_f32(p3.add(col));

                let mut o0 = vmulq_f32(hp0, delta);
                o0 = vaddq_f32(o0, vmulq_f32(r00, s0));
                o0 = vaddq_f32(o0, vmulq_f32(r01, s1));
                o0 = vaddq_f32(o0, vmulq_f32(r02, s2));
                o0 = vaddq_f32(o0, vmulq_f32(r03, s3));
                vst1q_f32(p0.add(col), o0);

                let mut o1 = vmulq_f32(hp1, delta);
                o1 = vaddq_f32(o1, vmulq_f32(r10, s0));
                o1 = vaddq_f32(o1, vmulq_f32(r11, s1));
                o1 = vaddq_f32(o1, vmulq_f32(r12, s2));
                o1 = vaddq_f32(o1, vmulq_f32(r13, s3));
                vst1q_f32(p1.add(col), o1);

                let mut o2 = vmulq_f32(hp2, delta);
                o2 = vaddq_f32(o2, vmulq_f32(r20, s0));
                o2 = vaddq_f32(o2, vmulq_f32(r21, s1));
                o2 = vaddq_f32(o2, vmulq_f32(r22, s2));
                o2 = vaddq_f32(o2, vmulq_f32(r23, s3));
                vst1q_f32(p2.add(col), o2);

                let mut o3 = vmulq_f32(hp3, delta);
                o3 = vaddq_f32(o3, vmulq_f32(r30, s0));
                o3 = vaddq_f32(o3, vmulq_f32(r31, s1));
                o3 = vaddq_f32(o3, vmulq_f32(r32, s2));
                o3 = vaddq_f32(o3, vmulq_f32(r33, s3));
                vst1q_f32(p3.add(col), o3);

                col += 4;
            }

            while col < d_model {
                let delta = *x_ptr.add(col) - *u_ptr.add(col);
                let s0 = *p0.add(col);
                let s1 = *p1.add(col);
                let s2 = *p2.add(col);
                let s3 = *p3.add(col);
                for (lane, lane_ptr) in [p0, p1, p2, p3].into_iter().enumerate() {
                    let row = &step.h_res[lane];
                    *lane_ptr.add(col) = step.h_post[lane] * delta
                        + row[0] * s0
                        + row[1] * s1
                        + row[2] * s2
                        + row[3] * s3;
                }
                col += 1;
            }
        }
    }

    /// Converts 16 signed `i8` lanes in `v` to `f32`, multiplies by `vscale`, and stores 16 floats at `dst`.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn store_i8x16_scaled_neon(v: int8x16_t, vscale: float32x4_t, dst: *mut f32) {
        // SAFETY: Caller guarantees NEON support and `dst` writable for 16 floats.
        unsafe {
            let s16_lo = vmovl_s8(vget_low_s8(v));
            let s16_hi = vmovl_high_s8(v);

            let f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16_lo))), vscale);
            let f1 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(s16_lo)), vscale);
            let f2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16_hi))), vscale);
            let f3 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(s16_hi)), vscale);

            vst1q_f32(dst, f0);
            vst1q_f32(dst.add(4), f1);
            vst1q_f32(dst.add(8), f2);
            vst1q_f32(dst.add(12), f3);
        }
    }

    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_lines)]
    pub unsafe fn qmat_row_float_neon(mmap: &[u8], mat: &QMat, row: usize, out: &mut [f32]) {
        assert!(row < mat.rows);
        assert!(out.len() >= mat.cols);

        let g = mat.group_size;
        let n_g = mat.n_groups;
        let group_bytes = (g * usize::from(mat.bits)) / 8;
        let row_idx = mat.row_indices(mmap, row);
        let row_nf = &mat.nf[row * n_g..(row + 1) * n_g];
        let inv_sqrt_g = 1.0 / (g as f32).sqrt();

        let mut tail_buf = [0.0f32; 128];
        assert!(g <= tail_buf.len());

        // SAFETY: NEON enabled; slice bounds verified above.
        unsafe {
            let lut = vld1q_s8(mat.table.as_ptr());
            let cq2_mask = vdupq_n_u8(0x03);
            let nibble_mask = vdupq_n_u8(0x0F);

            for gi in 0..n_g {
                let scale = row_nf[gi] * inv_sqrt_g;
                let vscale = vdupq_n_f32(scale);
                let packed = &row_idx[gi * group_bytes..(gi + 1) * group_bytes];
                let dst_start = gi * g;
                let full_group = dst_start + g <= mat.cols;
                let dst = if full_group {
                    &mut out[dst_start..dst_start + g]
                } else {
                    &mut tail_buf[..g]
                };

                let p_ptr = packed.as_ptr();
                let dst_ptr = dst.as_mut_ptr();
                let mut byte_idx = 0usize;

                match mat.bits {
                    2 => {
                        assert!(dst.len() >= group_bytes * 4);
                        while byte_idx + 16 <= group_bytes {
                            let p = vld1q_u8(p_ptr.add(byte_idx));
                            let w0 = vqtbl1q_s8(lut, vandq_u8(p, cq2_mask));
                            let w1 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<2>(p), cq2_mask));
                            let w2 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<4>(p), cq2_mask));
                            let w3 = vqtbl1q_s8(lut, vshrq_n_u8::<6>(p));

                            let w01_lo = vreinterpretq_s16_s8(vzip1q_s8(w0, w1));
                            let w23_lo = vreinterpretq_s16_s8(vzip1q_s8(w2, w3));
                            let w01_hi = vreinterpretq_s16_s8(vzip2q_s8(w0, w1));
                            let w23_hi = vreinterpretq_s16_s8(vzip2q_s8(w2, w3));

                            let v0 = vreinterpretq_s8_s16(vzip1q_s16(w01_lo, w23_lo));
                            let v1 = vreinterpretq_s8_s16(vzip2q_s16(w01_lo, w23_lo));
                            let v2 = vreinterpretq_s8_s16(vzip1q_s16(w01_hi, w23_hi));
                            let v3 = vreinterpretq_s8_s16(vzip2q_s16(w01_hi, w23_hi));

                            let d = dst_ptr.add(byte_idx * 4);
                            store_i8x16_scaled_neon(v0, vscale, d);
                            store_i8x16_scaled_neon(v1, vscale, d.add(16));
                            store_i8x16_scaled_neon(v2, vscale, d.add(32));
                            store_i8x16_scaled_neon(v3, vscale, d.add(48));
                            byte_idx += 16;
                        }
                        if byte_idx < group_bytes {
                            let scaled_table = [
                                f32::from(mat.table[0]) * scale,
                                f32::from(mat.table[1]) * scale,
                                f32::from(mat.table[2]) * scale,
                                f32::from(mat.table[3]) * scale,
                            ];
                            unpack_cq2_scaled_scalar(
                                &packed[byte_idx..],
                                &scaled_table,
                                &mut dst[byte_idx * 4..],
                            );
                        }
                    }
                    4 => {
                        assert!(dst.len() >= group_bytes * 2);
                        while byte_idx + 16 <= group_bytes {
                            let p = vld1q_u8(p_ptr.add(byte_idx));
                            let w_even = vqtbl1q_s8(lut, vandq_u8(p, nibble_mask));
                            let w_odd = vqtbl1q_s8(lut, vshrq_n_u8::<4>(p));

                            let v0 = vzip1q_s8(w_even, w_odd);
                            let v1 = vzip2q_s8(w_even, w_odd);

                            let d = dst_ptr.add(byte_idx * 2);
                            store_i8x16_scaled_neon(v0, vscale, d);
                            store_i8x16_scaled_neon(v1, vscale, d.add(16));
                            byte_idx += 16;
                        }
                        if byte_idx < group_bytes {
                            let mut scaled_table = [0.0f32; 16];
                            for i in 0..16 {
                                scaled_table[i] = f32::from(mat.table[i]) * scale;
                            }
                            unpack_cq4_scaled_scalar(
                                &packed[byte_idx..],
                                &scaled_table,
                                &mut dst[byte_idx * 2..],
                            );
                        }
                    }
                    other => unreachable!("unsupported CQ bit width {other}"),
                }

                fwht_neon(dst);

                if !full_group {
                    let copy_len = mat.cols - dst_start;
                    out[dst_start..dst_start + copy_len].copy_from_slice(&tail_buf[..copy_len]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct XorShift64(u64);

    impl XorShift64 {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn next_u8(&mut self) -> u8 {
            (self.next_u64() & 0xFF) as u8
        }

        fn next_i8(&mut self) -> i8 {
            i8::from_ne_bytes([self.next_u8()])
        }

        fn next_f32(&mut self) -> f32 {
            // Deterministic float in [-2.0, 2.0]
            let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
            u * 4.0 - 2.0
        }
    }

    #[test]
    fn dot_cq2_group_matches_scalar_exact() {
        let mut rng = XorShift64::new(0xC02_CAFE_1234);
        let mut table = [0i8; 16];
        // Include extreme i8 values (-128 and 127) in the 4-entry CQ2 codebook.
        table[0] = -128;
        table[1] = -37;
        table[2] = 42;
        table[3] = 127;

        for &group_size in &[4usize, 16, 32, 64, 128, 256, 300] {
            let n_bytes = group_size / 4;
            let packed: Vec<u8> = (0..n_bytes).map(|_| rng.next_u8()).collect();
            let mut q: Vec<i8> = (0..group_size).map(|_| rng.next_i8()).collect();
            // Force worst-case -128 * -128 pair at start.
            if !q.is_empty() {
                q[0] = -128;
            }
            if q.len() > 1 {
                q[1] = -128;
            }

            let expected = dot_cq2_group_scalar(&packed, &table, &q);
            assert_eq!(
                dot_cq2_group(&packed, &table, &q),
                expected,
                "active CQ2 path mismatch for group_size={group_size}"
            );

            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("sse4.1")
                    && std::arch::is_x86_feature_detected!("ssse3")
                {
                    // SAFETY: Feature detected above.
                    #[allow(unsafe_code)]
                    let got = unsafe { simd_x86::dot_cq2_group_sse41(&packed, &table, &q) };
                    assert_eq!(
                        got, expected,
                        "SSE4.1 CQ2 mismatch for group_size={group_size}"
                    );
                }
                if std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: Feature detected above.
                    #[allow(unsafe_code)]
                    let got = unsafe { simd_x86::dot_cq2_group_avx2(&packed, &table, &q) };
                    assert_eq!(
                        got, expected,
                        "AVX2 CQ2 mismatch for group_size={group_size}"
                    );
                }
            }
        }
    }

    #[test]
    fn dot_cq4_group_matches_scalar_exact() {
        let mut rng = XorShift64::new(0xC04_BEEF_5678);
        let mut table = [0i8; 16];
        for (i, slot) in table.iter_mut().enumerate() {
            *slot = match i {
                0 => -128,
                15 => 127,
                _ => rng.next_i8(),
            };
        }

        for &group_size in &[2usize, 8, 16, 32, 64, 128, 256, 310] {
            let n_bytes = group_size / 2;
            let packed: Vec<u8> = (0..n_bytes).map(|_| rng.next_u8()).collect();
            let mut q: Vec<i8> = (0..group_size).map(|_| rng.next_i8()).collect();
            if !q.is_empty() {
                q[0] = -128;
            }
            if q.len() > 1 {
                q[1] = -128;
            }

            let expected = dot_cq4_group_scalar(&packed, &table, &q);
            assert_eq!(
                dot_cq4_group(&packed, &table, &q),
                expected,
                "active CQ4 path mismatch for group_size={group_size}"
            );

            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("sse4.1")
                    && std::arch::is_x86_feature_detected!("ssse3")
                {
                    // SAFETY: Feature detected above.
                    #[allow(unsafe_code)]
                    let got = unsafe { simd_x86::dot_cq4_group_sse41(&packed, &table, &q) };
                    assert_eq!(
                        got, expected,
                        "SSE4.1 CQ4 mismatch for group_size={group_size}"
                    );
                }
                if std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: Feature detected above.
                    #[allow(unsafe_code)]
                    let got = unsafe { simd_x86::dot_cq4_group_avx2(&packed, &table, &q) };
                    assert_eq!(
                        got, expected,
                        "AVX2 CQ4 mismatch for group_size={group_size}"
                    );
                }
            }
        }
    }

    #[test]
    fn dot_f32_matches_scalar_within_tolerance() {
        let mut rng = XorShift64::new(0xD07_F320_9999);
        for &len in &[
            0usize, 1, 3, 4, 7, 8, 15, 16, 31, 32, 48, 64, 127, 512, 1025,
        ] {
            let a: Vec<f32> = (0..len).map(|_| rng.next_f32()).collect();
            let b: Vec<f32> = (0..len).map(|_| rng.next_f32()).collect();
            let expected = dot_f32_scalar(&a, &b);

            let got = dot_f32(&a, &b);
            assert!(
                (got - expected).abs() <= 1e-4,
                "active dot_f32 mismatch at len={len}: got={got}, expected={expected}"
            );

            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("sse4.1") {
                    // SAFETY: Feature detected above.
                    #[allow(unsafe_code)]
                    let got_sse = unsafe { simd_x86::dot_f32_sse41(&a, &b) };
                    assert!(
                        (got_sse - expected).abs() <= 1e-4,
                        "SSE4.1 dot_f32 mismatch at len={len}: got={got_sse}, expected={expected}"
                    );
                }
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                {
                    // SAFETY: Feature detected above.
                    #[allow(unsafe_code)]
                    let got_avx = unsafe { simd_x86::dot_f32_avx2_fma(&a, &b) };
                    assert!(
                        (got_avx - expected).abs() <= 1e-4,
                        "AVX2+FMA dot_f32 mismatch at len={len}: got={got_avx}, expected={expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn fwht_matches_scalar_within_tolerance() {
        let mut rng = XorShift64::new(0xF007_1234_5678);
        for &len in &[1usize, 2, 4, 8, 16, 32, 64, 128, 256, 512] {
            let input: Vec<f32> = (0..len).map(|_| rng.next_f32()).collect();
            let mut expected = input.clone();
            fwht_scalar(&mut expected);

            let mut active = input.clone();
            fwht(&mut active);
            for (i, (&g, &e)) in active.iter().zip(expected.iter()).enumerate() {
                assert!(
                    (g - e).abs() <= 1e-4,
                    "active fwht mismatch at len={len} idx={i}: got={g}, expected={e}"
                );
            }

            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("sse4.1")
                    && std::arch::is_x86_feature_detected!("ssse3")
                {
                    let mut got_sse = input.clone();
                    // SAFETY: Feature detected above.
                    #[allow(unsafe_code)]
                    unsafe {
                        simd_x86::fwht_sse41(&mut got_sse);
                    }
                    for (i, (&g, &e)) in got_sse.iter().zip(expected.iter()).enumerate() {
                        assert!(
                            (g - e).abs() <= 1e-4,
                            "SSE4.1 fwht mismatch at len={len} idx={i}: got={g}, expected={e}"
                        );
                    }
                }
                if std::arch::is_x86_feature_detected!("avx2") {
                    let mut got_avx = input.clone();
                    // SAFETY: Feature detected above.
                    #[allow(unsafe_code)]
                    unsafe {
                        simd_x86::fwht_avx2(&mut got_avx);
                    }
                    for (i, (&g, &e)) in got_avx.iter().zip(expected.iter()).enumerate() {
                        assert!(
                            (g - e).abs() <= 1e-4,
                            "AVX2 fwht mismatch at len={len} idx={i}: got={g}, expected={e}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn qmat_vec_serial_and_parallel_match_scalar() {
        let mut rng = XorShift64::new(0x0A7_513D_0001);
        // Test both CQ2 and CQ4, and both below and above PARALLEL_ROW_THRESHOLD (2048).
        let cases: &[(u8, usize, usize, usize)] = if cfg!(miri) {
            &[
                (2u8, 16usize, 128usize, 64usize),
                (4u8, 33usize, 256usize, 128usize),
                (4u8, 2052usize, 128usize, 64usize),
            ]
        } else {
            &[
                (2u8, 16usize, 512usize, 64usize),
                (4u8, 64usize, 512usize, 128usize),
                (2u8, 512usize, 512usize, 128usize),
                (4u8, 2176usize, 512usize, 64usize),
            ]
        };
        for &(bits, rows, cols, group_size) in cases {
            let n_groups = cols.div_ceil(group_size);
            let row_bytes = (n_groups * group_size * usize::from(bits)) / 8;
            let mmap: Vec<u8> = (0..rows * row_bytes).map(|_| rng.next_u8()).collect();
            let nf: Vec<f32> = (0..rows * n_groups)
                .map(|_| rng.next_f32() * 0.25)
                .collect();
            let mut table = [0i8; 16];
            for slot in &mut table {
                *slot = rng.next_i8();
            }

            let nf_tiled4 = QMat::tile_nf4(&nf, rows, n_groups);
            let mat = QMat {
                rows,
                cols,
                bits,
                group_size,
                n_groups,
                row_bytes,
                data_offset: 0,
                nf,
                nf_tiled4,
                table,
                owned_indices: None,
            };

            let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
            let mut act = QuantizedActivation::default();
            act.set(&x, group_size);

            let mut expected = vec![0.0f32; rows];
            qmat_vec_slice_scalar(&mmap, &mat, 0, rows, &act, &mut expected);

            let mut actual = vec![0.0f32; rows];
            qmat_vec(&mmap, &mat, &act, &mut actual);

            let mut serial = vec![0.0f32; rows];
            qmat_vec_slice_serial(&mmap, &mat, 0, rows, &act, &mut serial);

            for (r, ((&g, &s), &e)) in actual
                .iter()
                .zip(serial.iter())
                .zip(expected.iter())
                .enumerate()
            {
                assert_eq!(
                    g.to_bits(),
                    s.to_bits(),
                    "qmat_vec_slice_serial vs qmat_vec bit mismatch bits={bits} rows={rows} row={r}: par={g}, ser={s}"
                );
                assert!(
                    (g - e).abs() <= 1e-4,
                    "qmat_vec mismatch bits={bits} rows={rows} row={r}: got={g}, expected={e}"
                );
            }
        }
    }

    #[test]
    fn kron_16x32_matches_scalar_within_tolerance() {
        let mut rng = XorShift64::new(0x4120_1632_ABCD);
        let mut z = [0.0f32; 512];
        for v in &mut z {
            *v = rng.next_f32();
        }
        let a: Vec<f32> = (0..256).map(|_| rng.next_f32() * 0.25).collect();
        let b: Vec<f32> = (0..1024).map(|_| rng.next_f32() * 0.25).collect();

        let mut tmp_ref = [0.0f32; 512];
        let mut out_ref = [0.0f32; 512];
        kron_16x32_scalar(&z, &a, &b, &mut tmp_ref, &mut out_ref);

        let mut tmp_act = [0.0f32; 512];
        let mut out_act = [0.0f32; 512];
        kron_16x32(&z, &a, &b, &mut tmp_act, &mut out_act);

        for (i, (&g, &e)) in out_act.iter().zip(out_ref.iter()).enumerate() {
            assert!(
                (g - e).abs() <= 1e-4,
                "kron_16x32 mismatch at idx={i}: got={g}, expected={e}"
            );
        }

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("sse4.1") {
                let mut tmp_sse = [0.0f32; 512];
                let mut out_sse = [0.0f32; 512];
                // SAFETY: Feature detected above.
                #[allow(unsafe_code)]
                unsafe {
                    simd_x86::kron_16x32_sse41(&z, &a, &b, &mut tmp_sse, &mut out_sse);
                }
                for (i, (&g, &e)) in out_sse.iter().zip(out_ref.iter()).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        e.to_bits(),
                        "SSE4.1 kron_16x32 bit mismatch at idx={i}: got={g}, expected={e}"
                    );
                }
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                let mut tmp_avx = [0.0f32; 512];
                let mut out_avx = [0.0f32; 512];
                // SAFETY: Feature detected above.
                #[allow(unsafe_code)]
                unsafe {
                    simd_x86::kron_16x32_avx2_fma(&z, &a, &b, &mut tmp_avx, &mut out_avx);
                }
                for (i, (&g, &e)) in out_avx.iter().zip(out_ref.iter()).enumerate() {
                    assert!(
                        (g - e).abs() <= 1e-4,
                        "AVX2+FMA kron_16x32 mismatch at idx={i}: got={g}, expected={e}"
                    );
                }
            }
        }

        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            let mut tmp_neon = [0.0f32; 512];
            let mut out_neon = [0.0f32; 512];
            // SAFETY: Feature detected above.
            #[allow(unsafe_code)]
            unsafe {
                simd_aarch64::kron_16x32_neon(&z, &a, &b, &mut tmp_neon, &mut out_neon);
            }
            for (i, (&g, &e)) in out_neon.iter().zip(out_ref.iter()).enumerate() {
                assert!(
                    (g - e).abs() <= 1e-4,
                    "NEON kron_16x32 mismatch at idx={i}: got={g}, expected={e}"
                );
            }
        }
    }

    #[test]
    fn deinterleave_g128_matches_scalar_exact() {
        let mut rng = XorShift64::new(0xDE11_7E12_0128);
        let len = 5 * 128;
        let mut q: Vec<i8> = (0..len).map(|_| rng.next_i8()).collect();
        // Force extreme values (-128, -127, 0, 127) across lanes.
        q[0] = i8::MIN;
        q[1] = -127;
        q[2] = 0;
        q[3] = 127;
        q[64] = i8::MIN;
        q[127] = i8::MIN;

        let mut ref_cq2 = vec![0i8; len];
        let mut ref_cq4 = vec![0i8; len];
        let mut ref_abs2 = vec![0u8; len];
        let mut ref_abs4 = vec![0u8; len];
        deinterleave_g128_scalar(
            &q,
            &mut ref_cq2,
            &mut ref_cq4,
            Some(&mut ref_abs2),
            Some(&mut ref_abs4),
        );
        assert_eq!(ref_abs2[0], 128u8);
        assert_eq!(ref_abs4[0], 128u8);

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("sse4.1")
                && std::arch::is_x86_feature_detected!("ssse3")
            {
                let mut got_cq2 = vec![0i8; len];
                let mut got_cq4 = vec![0i8; len];
                let mut got_abs2 = vec![0u8; len];
                let mut got_abs4 = vec![0u8; len];
                // SAFETY: Feature detected above.
                #[allow(unsafe_code)]
                unsafe {
                    simd_x86::deinterleave_g128_sse41(
                        &q,
                        &mut got_cq2,
                        &mut got_abs2,
                        &mut got_cq4,
                        &mut got_abs4,
                    );
                }
                assert_eq!(got_cq2, ref_cq2, "SSE4.1 q_cq2 mismatch");
                assert_eq!(got_abs2, ref_abs2, "SSE4.1 abs_q_cq2 mismatch");
                assert_eq!(got_cq4, ref_cq4, "SSE4.1 q_cq4 mismatch");
                assert_eq!(got_abs4, ref_abs4, "SSE4.1 abs_q_cq4 mismatch");
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                let mut got_cq2 = vec![0i8; len];
                let mut got_cq4 = vec![0i8; len];
                let mut got_abs2 = vec![0u8; len];
                let mut got_abs4 = vec![0u8; len];
                // SAFETY: Feature detected above.
                #[allow(unsafe_code)]
                unsafe {
                    simd_x86::deinterleave_g128_avx2(
                        &q,
                        &mut got_cq2,
                        &mut got_abs2,
                        &mut got_cq4,
                        &mut got_abs4,
                    );
                }
                assert_eq!(got_cq2, ref_cq2, "AVX2 q_cq2 mismatch");
                assert_eq!(got_abs2, ref_abs2, "AVX2 abs_q_cq2 mismatch");
                assert_eq!(got_cq4, ref_cq4, "AVX2 q_cq4 mismatch");
                assert_eq!(got_abs4, ref_abs4, "AVX2 abs_q_cq4 mismatch");
            }
        }

        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            let mut got_cq2 = vec![0i8; len];
            let mut got_cq4 = vec![0i8; len];
            // SAFETY: Feature detected above.
            #[allow(unsafe_code)]
            unsafe {
                simd_aarch64::deinterleave_g128_neon(&q, &mut got_cq2, &mut got_cq4);
            }
            assert_eq!(got_cq2, ref_cq2, "NEON q_cq2 mismatch");
            assert_eq!(got_cq4, ref_cq4, "NEON q_cq4 mismatch");
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn qmat_vec_avx2_fast_and_fallback_bit_exact() {
        let mut rng = XorShift64::new(0xFA57_C024_1280);
        // Cover: CQ2/CQ4, non-multiple-of-4 rows (1, 3, 5, 13, 17), non-zero unaligned row_start,
        // group_size=128 (fast path), group_size=64 (fallback), in_pad > 2048, and table with i8::MIN.
        for &(bits, rows, row_start, row_count, cols, group_size, with_min_weight) in &[
            (2u8, 1usize, 0usize, 1usize, 128usize, 128usize, false),
            (2u8, 3usize, 0usize, 3usize, 512usize, 128usize, false),
            (2u8, 13usize, 0usize, 13usize, 1280usize, 128usize, false),
            (2u8, 17usize, 1usize, 11usize, 2560usize, 128usize, false),
            (2u8, 9usize, 3usize, 2usize, 512usize, 128usize, false),
            (2u8, 9usize, 0usize, 9usize, 512usize, 128usize, true),
            (2u8, 7usize, 0usize, 7usize, 256usize, 64usize, false),
            (4u8, 1usize, 0usize, 1usize, 128usize, 128usize, false),
            (4u8, 3usize, 0usize, 3usize, 512usize, 128usize, false),
            (4u8, 15usize, 0usize, 15usize, 1280usize, 128usize, false),
            (4u8, 17usize, 2usize, 13usize, 2560usize, 128usize, false),
            (4u8, 9usize, 0usize, 9usize, 512usize, 128usize, true),
            (4u8, 7usize, 0usize, 7usize, 256usize, 64usize, false),
        ] {
            let n_groups = cols.div_ceil(group_size);
            let row_bytes = (n_groups * group_size * usize::from(bits)) / 8;
            let mmap: Vec<u8> = (0..rows * row_bytes).map(|_| rng.next_u8()).collect();
            let nf: Vec<f32> = (0..rows * n_groups)
                .map(|_| rng.next_f32() * 0.25)
                .collect();
            let mut table = [0i8; 16];
            for (idx, slot) in table.iter_mut().enumerate() {
                let mut v = rng.next_i8();
                if !with_min_weight && v == i8::MIN {
                    v = -127;
                }
                *slot = if with_min_weight && idx == 0 {
                    i8::MIN
                } else {
                    v
                };
            }

            let nf_tiled4 = QMat::tile_nf4(&nf, rows, n_groups);
            let mat = QMat {
                rows,
                cols,
                bits,
                group_size,
                n_groups,
                row_bytes,
                data_offset: 0,
                nf,
                nf_tiled4,
                table,
                owned_indices: None,
            };

            let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
            let mut act = QuantizedActivation::default();
            act.set(&x, group_size);

            let mut expected = vec![0.0f32; row_count];
            qmat_vec_slice_scalar(&mmap, &mat, row_start, row_count, &act, &mut expected);

            let mut actual = vec![0.0f32; row_count];
            qmat_vec_slice_serial(&mmap, &mat, row_start, row_count, &act, &mut actual);

            for (r, (&g, &e)) in actual.iter().zip(expected.iter()).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    e.to_bits(),
                    "qmat_vec active bit mismatch bits={bits} rows={rows} start={row_start} count={row_count} cols={cols} g={group_size} min={with_min_weight} row={r}: got={g}, expected={e}"
                );
            }

            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("sse4.1")
                    && std::arch::is_x86_feature_detected!("ssse3")
                {
                    let mut got_sse = vec![0.0f32; row_count];
                    // SAFETY: Feature detected above.
                    #[allow(unsafe_code)]
                    unsafe {
                        simd_x86::qmat_vec_slice_sse41(
                            &mmap,
                            &mat,
                            row_start,
                            row_count,
                            &act,
                            &mut got_sse,
                        );
                    }
                    for (r, (&g, &e)) in got_sse.iter().zip(expected.iter()).enumerate() {
                        assert_eq!(
                            g.to_bits(),
                            e.to_bits(),
                            "SSE4.1 qmat_vec bit mismatch bits={bits} rows={rows} start={row_start} count={row_count} cols={cols} g={group_size} min={with_min_weight} row={r}: got={g}, expected={e}"
                        );
                    }
                }
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                {
                    let mut got_avx = vec![0.0f32; row_count];
                    // SAFETY: Feature detected above.
                    #[allow(unsafe_code)]
                    unsafe {
                        simd_x86::qmat_vec_slice_avx2_fma(
                            &mmap,
                            &mat,
                            row_start,
                            row_count,
                            &act,
                            &mut got_avx,
                        );
                    }
                    for (r, (&g, &e)) in got_avx.iter().zip(expected.iter()).enumerate() {
                        assert_eq!(
                            g.to_bits(),
                            e.to_bits(),
                            "AVX2+FMA qmat_vec bit mismatch bits={bits} rows={rows} start={row_start} count={row_count} cols={cols} g={group_size} min={with_min_weight} row={r}: got={g}, expected={e}"
                        );
                    }
                }
            }

            #[cfg(target_arch = "aarch64")]
            {
                if std::arch::is_aarch64_feature_detected!("neon") {
                    let mut got_neon = vec![0.0f32; row_count];
                    // SAFETY: Feature detected above.
                    #[allow(unsafe_code)]
                    unsafe {
                        simd_aarch64::qmat_vec_slice_neon(
                            &mmap,
                            &mat,
                            row_start,
                            row_count,
                            &act,
                            &mut got_neon,
                        );
                    }
                    for (r, (&g, &e)) in got_neon.iter().zip(expected.iter()).enumerate() {
                        assert_eq!(
                            g.to_bits(),
                            e.to_bits(),
                            "NEON qmat_vec bit mismatch bits={bits} rows={rows} start={row_start} count={row_count} row={r}: got={g}, expected={e}"
                        );
                    }
                }
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    let mut got_dp = vec![0.0f32; row_count];
                    // SAFETY: Feature detected above.
                    #[allow(unsafe_code)]
                    unsafe {
                        simd_aarch64::qmat_vec_slice_dotprod(
                            &mmap,
                            &mat,
                            row_start,
                            row_count,
                            &act,
                            &mut got_dp,
                        );
                    }
                    for (r, (&g, &e)) in got_dp.iter().zip(expected.iter()).enumerate() {
                        assert_eq!(
                            g.to_bits(),
                            e.to_bits(),
                            "dotprod qmat_vec bit mismatch bits={bits} rows={rows} start={row_start} count={row_count} row={r}: got={g}, expected={e}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn qmat_vec_avx2_act_i8_min_fallback_exact() {
        let mut rng = XorShift64::new(0x1818_1280_CAFE);
        // Test worst-case i8::MIN (-128) activations paired with ±127 weights:
        // 2 * 128 * 127 = 32,512 <= 32,767 (zero i16 saturation in pmaddubsw).
        let group_size = 128usize;
        let n_groups = 33usize;
        let cols = n_groups * group_size;
        let rows = 5usize;

        let mut table = [0i8; 16];
        for (i, slot) in table.iter_mut().enumerate() {
            *slot = if i % 2 == 0 { -127 } else { 127 };
        }

        let mut q = vec![i8::MIN; cols];
        // Mix in positive and negative values while keeping all-i8::MIN chunks.
        for chunk in 0..32usize {
            q[chunk * 128 + 64] = 127;
            q[chunk * 128 + 65] = -127;
            q[chunk * 128 + 66] = 0;
        }

        let scales: Vec<f32> = (0..n_groups).map(|_| rng.next_f32() * 0.1 + 0.5).collect();
        let mut act = QuantizedActivation {
            q,
            scales,
            group_size,
            ..QuantizedActivation::default()
        };
        act.prepare_deinterleaved();

        for bits in [2u8, 4u8] {
            let row_bytes = (n_groups * group_size * usize::from(bits)) / 8;
            let mmap: Vec<u8> = (0..rows * row_bytes).map(|_| rng.next_u8()).collect();
            let nf: Vec<f32> = (0..rows * n_groups)
                .map(|_| rng.next_f32() * 0.25)
                .collect();
            let nf_tiled4 = QMat::tile_nf4(&nf, rows, n_groups);
            let mat = QMat {
                rows,
                cols,
                bits,
                group_size,
                n_groups,
                row_bytes,
                data_offset: 0,
                nf,
                nf_tiled4,
                table,
                owned_indices: None,
            };

            let mut expected = vec![0.0f32; rows];
            qmat_vec_slice_scalar(&mmap, &mat, 0, rows, &act, &mut expected);

            let mut actual = vec![0.0f32; rows];
            qmat_vec_slice_serial(&mmap, &mat, 0, rows, &act, &mut actual);

            for (r, (&g, &e)) in actual.iter().zip(expected.iter()).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    e.to_bits(),
                    "act.q i8::MIN fast path mismatch bits={bits} row={r}: got={g}, expected={e}"
                );
            }

            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("sse4.1")
                    && std::arch::is_x86_feature_detected!("ssse3")
                {
                    let mut got_sse = vec![0.0f32; rows];
                    // SAFETY: Feature detected above.
                    #[allow(unsafe_code)]
                    unsafe {
                        simd_x86::qmat_vec_slice_sse41(&mmap, &mat, 0, rows, &act, &mut got_sse);
                    }
                    for (r, (&g, &e)) in got_sse.iter().zip(expected.iter()).enumerate() {
                        assert_eq!(
                            g.to_bits(),
                            e.to_bits(),
                            "SSE4.1 act.q i8::MIN mismatch bits={bits} row={r}: got={g}, expected={e}"
                        );
                    }
                }
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                {
                    let mut got_avx = vec![0.0f32; rows];
                    // SAFETY: Feature detected above.
                    #[allow(unsafe_code)]
                    unsafe {
                        simd_x86::qmat_vec_slice_avx2_fma(&mmap, &mat, 0, rows, &act, &mut got_avx);
                    }
                    for (r, (&g, &e)) in got_avx.iter().zip(expected.iter()).enumerate() {
                        assert_eq!(
                            g.to_bits(),
                            e.to_bits(),
                            "AVX2+FMA act.q i8::MIN mismatch bits={bits} row={r}: got={g}, expected={e}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn quantize_rotated_group_matches_scalar_exact() {
        let mut rng = XorShift64::new(0x0A12_7123_4567);
        for &group_size in &[16usize, 32, 64, 128, 256] {
            let input: Vec<f32> = (0..group_size).map(|_| rng.next_f32() * 10.0).collect();
            let inv_sqrt_g = 1.0 / (group_size as f32).sqrt();

            let mut tmp_ref = input.clone();
            let mut q_ref = vec![0i8; group_size];
            let scale_ref = quantize_rotated_group_scalar(&mut tmp_ref, inv_sqrt_g, &mut q_ref);

            let mut tmp_act = input.clone();
            let mut q_act = vec![0i8; group_size];
            let scale_act = quantize_rotated_group(&mut tmp_act, inv_sqrt_g, &mut q_act);

            assert_eq!(scale_act.to_bits(), scale_ref.to_bits());
            assert_eq!(
                q_act, q_ref,
                "quantized i8 mismatch for group_size={group_size}"
            );

            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("sse4.1") {
                    let mut tmp_sse = input.clone();
                    let mut q_sse = vec![0i8; group_size];
                    // SAFETY: Feature detected above.
                    #[allow(unsafe_code)]
                    let scale_sse = unsafe {
                        simd_x86::quantize_rotated_group_sse41(&mut tmp_sse, inv_sqrt_g, &mut q_sse)
                    };
                    assert_eq!(scale_sse.to_bits(), scale_ref.to_bits());
                    assert_eq!(
                        q_sse, q_ref,
                        "SSE4.1 quantized i8 mismatch for group_size={group_size}"
                    );
                }
                if std::arch::is_x86_feature_detected!("avx2") {
                    let mut tmp_avx = input.clone();
                    let mut q_avx = vec![0i8; group_size];
                    // SAFETY: Feature detected above.
                    #[allow(unsafe_code)]
                    let scale_avx = unsafe {
                        simd_x86::quantize_rotated_group_avx2(&mut tmp_avx, inv_sqrt_g, &mut q_avx)
                    };
                    assert_eq!(scale_avx.to_bits(), scale_ref.to_bits());
                    assert_eq!(
                        q_avx, q_ref,
                        "AVX2 quantized i8 mismatch for group_size={group_size}"
                    );
                }
            }

            #[cfg(target_arch = "aarch64")]
            if std::arch::is_aarch64_feature_detected!("neon") {
                let mut tmp_neon = input.clone();
                let mut q_neon = vec![0i8; group_size];
                // SAFETY: Feature detected above.
                #[allow(unsafe_code)]
                let scale_neon = unsafe {
                    simd_aarch64::quantize_rotated_group_neon(
                        &mut tmp_neon,
                        inv_sqrt_g,
                        &mut q_neon,
                    )
                };
                assert_eq!(scale_neon.to_bits(), scale_ref.to_bits());
                assert_eq!(
                    q_neon, q_ref,
                    "NEON quantized i8 mismatch for group_size={group_size}"
                );
            }
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn axpy_and_fma_slice_match_scalar() {
        let mut rng = XorShift64::new(0xA1F0_511C_E001);
        for &len in &[0usize, 1, 7, 8, 15, 31, 32, 48, 64, 128, 512, 515] {
            let init: Vec<f32> = (0..len).map(|_| rng.next_f32()).collect();
            let a: Vec<f32> = (0..len).map(|_| rng.next_f32()).collect();
            let b: Vec<f32> = (0..len).map(|_| rng.next_f32()).collect();
            let w = rng.next_f32();

            let mut dst_ref = init.clone();
            axpy_f32_scalar(&mut dst_ref, &a, w);

            let mut dst_act = init.clone();
            axpy_f32(&mut dst_act, &a, w);
            for (i, (&g, &e)) in dst_act.iter().zip(dst_ref.iter()).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    e.to_bits(),
                    "axpy_f32 bit mismatch len={len} idx={i}: got={g}, expected={e}"
                );
            }

            let mut fma_ref = init.clone();
            fma_slice_f32_scalar(&mut fma_ref, &a, &b);
            let mut fma_exact_ref = init.clone();
            for ((d, &av), &bv) in fma_exact_ref.iter_mut().zip(a.iter()).zip(b.iter()) {
                *d = av.mul_add(bv, *d);
            }

            let mut fma_act = init.clone();
            fma_slice_f32(&mut fma_act, &a, &b);
            for (i, (&g, &e)) in fma_act.iter().zip(fma_ref.iter()).enumerate() {
                assert!(
                    (g - e).abs() <= 1e-6,
                    "fma_slice_f32 mismatch len={len} idx={i}: got={g}, expected={e}"
                );
            }

            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("sse4.1") {
                    let mut dst_sse = init.clone();
                    // SAFETY: Feature detected above.
                    #[allow(unsafe_code)]
                    unsafe {
                        simd_x86::axpy_f32_sse41(&mut dst_sse, &a, w);
                    }
                    for (i, (&g, &e)) in dst_sse.iter().zip(dst_ref.iter()).enumerate() {
                        assert_eq!(
                            g.to_bits(),
                            e.to_bits(),
                            "SSE4.1 axpy_f32 bit mismatch len={len} idx={i}: got={g}, expected={e}"
                        );
                    }

                    let mut fma_sse = init.clone();
                    // SAFETY: Feature detected above.
                    #[allow(unsafe_code)]
                    unsafe {
                        simd_x86::fma_slice_f32_sse41(&mut fma_sse, &a, &b);
                    }
                    for (i, (&g, &e)) in fma_sse.iter().zip(fma_ref.iter()).enumerate() {
                        assert_eq!(
                            g.to_bits(),
                            e.to_bits(),
                            "SSE4.1 fma_slice_f32 bit mismatch len={len} idx={i}: got={g}, expected={e}"
                        );
                    }
                }
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                {
                    let mut dst_avx = init.clone();
                    // SAFETY: Feature detected above.
                    #[allow(unsafe_code)]
                    unsafe {
                        simd_x86::axpy_f32_avx2_fma(&mut dst_avx, &a, w);
                    }
                    for (i, (&g, &e)) in dst_avx.iter().zip(dst_ref.iter()).enumerate() {
                        assert_eq!(
                            g.to_bits(),
                            e.to_bits(),
                            "AVX2+FMA axpy_f32 bit mismatch len={len} idx={i}: got={g}, expected={e}"
                        );
                    }

                    let mut fma_avx = init.clone();
                    // SAFETY: Feature detected above.
                    #[allow(unsafe_code)]
                    unsafe {
                        simd_x86::fma_slice_f32_avx2_fma(&mut fma_avx, &a, &b);
                    }
                    for (i, (&g, &e)) in fma_avx.iter().zip(fma_exact_ref.iter()).enumerate() {
                        assert_eq!(
                            g.to_bits(),
                            e.to_bits(),
                            "AVX2+FMA fma_slice_f32 bit mismatch len={len} idx={i}: got={g}, expected={e}"
                        );
                    }
                }
            }

            #[cfg(target_arch = "aarch64")]
            if std::arch::is_aarch64_feature_detected!("neon") {
                let mut dst_neon = init.clone();
                // SAFETY: Feature detected above.
                #[allow(unsafe_code)]
                unsafe {
                    simd_aarch64::axpy_f32_neon(&mut dst_neon, &a, w);
                }
                for (i, (&g, &e)) in dst_neon.iter().zip(dst_ref.iter()).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        e.to_bits(),
                        "NEON axpy_f32 bit mismatch len={len} idx={i}: got={g}, expected={e}"
                    );
                }

                let mut fma_neon = init;
                // SAFETY: Feature detected above.
                #[allow(unsafe_code)]
                unsafe {
                    simd_aarch64::fma_slice_f32_neon(&mut fma_neon, &a, &b);
                }
                for (i, (&g, &e)) in fma_neon.iter().zip(fma_exact_ref.iter()).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        e.to_bits(),
                        "NEON fma_slice_f32 bit mismatch len={len} idx={i}: got={g}, expected={e}"
                    );
                }
            }
        }
    }

    #[test]
    fn rms_norms_match_scalar() {
        let mut rng = XorShift64::new(0x0012_3456_789A);
        for &len in &[1usize, 7, 8, 15, 48, 64, 128, 512, 2048] {
            let x: Vec<f32> = (0..len).map(|_| rng.next_f32()).collect();
            let scale: Vec<f32> = (0..len).map(|_| rng.next_f32() * 0.5).collect();

            let mut out_ref = vec![0.0f32; len];
            zc_rms_norm_scalar(&x, &scale, &mut out_ref);
            let mut out_act = vec![0.0f32; len];
            zc_rms_norm(&x, &scale, &mut out_act);
            for (i, (&g, &e)) in out_act.iter().zip(out_ref.iter()).enumerate() {
                assert!(
                    (g - e).abs() <= 1e-6,
                    "zc_rms_norm mismatch len={len} idx={i}: got={g}, expected={e}"
                );
            }

            let mut inp_ref = x.clone();
            zc_rms_norm_inplace_scalar(&mut inp_ref, &scale);
            let mut inp_act = x.clone();
            zc_rms_norm_inplace(&mut inp_act, &scale);
            for (i, (&g, &e)) in inp_act.iter().zip(inp_ref.iter()).enumerate() {
                assert!(
                    (g - e).abs() <= 1e-6,
                    "zc_rms_norm_inplace mismatch len={len} idx={i}: got={g}, expected={e}"
                );
            }

            let mut uns_ref = vec![0.0f32; len];
            rms_norm_unscaled_scalar(&x, &mut uns_ref);
            let mut uns_act = vec![0.0f32; len];
            rms_norm_unscaled(&x, &mut uns_act);
            for (i, (&g, &e)) in uns_act.iter().zip(uns_ref.iter()).enumerate() {
                assert!(
                    (g - e).abs() <= 1e-6,
                    "rms_norm_unscaled mismatch len={len} idx={i}: got={g}, expected={e}"
                );
            }

            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("sse4.1") {
                let mut out_sse = vec![0.0f32; len];
                let mut inp_sse = x.clone();
                let mut uns_sse = vec![0.0f32; len];
                // SAFETY: Feature detected above.
                #[allow(unsafe_code)]
                unsafe {
                    simd_x86::zc_rms_norm_sse41(&x, &scale, &mut out_sse);
                    simd_x86::zc_rms_norm_inplace_sse41(&mut inp_sse, &scale);
                    simd_x86::rms_norm_unscaled_sse41(&x, &mut uns_sse);
                }
                for i in 0..len {
                    assert!(
                        (out_sse[i] - out_ref[i]).abs() <= 1e-6,
                        "SSE4.1 zc_rms_norm mismatch len={len} idx={i}"
                    );
                    assert!(
                        (inp_sse[i] - inp_ref[i]).abs() <= 1e-6,
                        "SSE4.1 zc_rms_norm_inplace mismatch len={len} idx={i}"
                    );
                    assert!(
                        (uns_sse[i] - uns_ref[i]).abs() <= 1e-6,
                        "SSE4.1 rms_norm_unscaled mismatch len={len} idx={i}"
                    );
                }
            }

            #[cfg(target_arch = "aarch64")]
            if std::arch::is_aarch64_feature_detected!("neon") {
                let mut out_neon = vec![0.0f32; len];
                let mut inp_neon = x.clone();
                let mut uns_neon = vec![0.0f32; len];
                // SAFETY: Feature detected above.
                #[allow(unsafe_code)]
                unsafe {
                    simd_aarch64::zc_rms_norm_neon(&x, &scale, &mut out_neon);
                    simd_aarch64::zc_rms_norm_inplace_neon(&mut inp_neon, &scale);
                    simd_aarch64::rms_norm_unscaled_neon(&x, &mut uns_neon);
                }
                for i in 0..len {
                    assert!(
                        (out_neon[i] - out_ref[i]).abs() <= 1e-6,
                        "NEON zc_rms_norm mismatch len={len} idx={i}"
                    );
                    assert!(
                        (inp_neon[i] - inp_ref[i]).abs() <= 1e-6,
                        "NEON zc_rms_norm_inplace mismatch len={len} idx={i}"
                    );
                    assert!(
                        (uns_neon[i] - uns_ref[i]).abs() <= 1e-6,
                        "NEON rms_norm_unscaled mismatch len={len} idx={i}"
                    );
                }
            }
        }
    }

    #[test]
    fn rope_inplace_with_trig_matches_rope_inplace_bit_exact() {
        let mut rng = XorShift64::new(0x0000_0000_709E_5120);
        let dim = 48usize;
        let theta = 10_000.0f32;
        let inv_freq = compute_rope_inv_freq(dim, theta);
        let mut cos = vec![0.0f64; dim / 2];
        let mut sin = vec![0.0f64; dim / 2];

        for pos in [0usize, 1, 7, 46, 137] {
            let input: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
            let mut expected = input.clone();
            rope_inplace(&mut expected, pos, theta);

            fill_rope_trig(pos, &inv_freq, &mut cos, &mut sin);
            let mut actual = input;
            rope_inplace_with_trig(&mut actual, &cos, &sin);

            for (i, (&g, &e)) in actual.iter().zip(expected.iter()).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    e.to_bits(),
                    "rope_inplace_with_trig bit mismatch pos={pos} idx={i}: got={g}, expected={e}"
                );
            }
        }
    }

    #[test]
    fn rope_table_f32_monotonic_cache_and_reconfigure() {
        let mut table = RopeTableF32::default();
        assert!(table.is_empty());
        assert_eq!(table.len(), 0);
        assert_eq!(table.head_dim(), 0);

        let dim = 48usize;
        let theta = 10_000.0f32;
        table.ensure_configured(dim, theta);
        assert_eq!(table.head_dim(), dim);
        assert_eq!(table.rope_theta().to_bits(), theta.to_bits());
        assert!(table.is_empty());

        table.ensure_len(64);
        assert_eq!(table.len(), 64);
        let (cos0_ptr, sin0_ptr) = {
            let (c, s) = table.trig_at(0);
            (c.as_ptr(), s.as_ptr())
        };

        // Re-configuring with identical params or requesting smaller len is a no-op.
        table.ensure_configured(dim, theta);
        table.ensure_len(16);
        assert_eq!(table.len(), 64);
        assert_eq!(table.trig_at(0).0.as_ptr(), cos0_ptr);
        assert_eq!(table.trig_at(0).1.as_ptr(), sin0_ptr);

        // Extending monotonically fills remaining positions accurately up to 1024.
        table.ensure_len(1024);
        assert_eq!(table.len(), 1024);

        let ref_inv = compute_rope_inv_freq(dim, theta);
        let mut ref_cos = vec![0.0f64; dim / 2];
        let mut ref_sin = vec![0.0f64; dim / 2];
        for pos in 0..1024 {
            fill_rope_trig(pos, &ref_inv, &mut ref_cos, &mut ref_sin);
            let (cos_f32, sin_f32) = table.trig_at(pos);
            assert_eq!(cos_f32.len(), dim / 2);
            assert_eq!(sin_f32.len(), dim / 2);
            for i in 0..dim / 2 {
                assert_eq!(
                    cos_f32[i].to_bits(),
                    (ref_cos[i] as f32).to_bits(),
                    "cos_f32 mismatch pos={pos} idx={i}"
                );
                assert_eq!(
                    sin_f32[i].to_bits(),
                    (ref_sin[i] as f32).to_bits(),
                    "sin_f32 mismatch pos={pos} idx={i}"
                );
            }
        }

        // Changing head_dim or rope_theta resets cached entries.
        table.ensure_configured(64, theta);
        assert_eq!(table.head_dim(), 64);
        assert!(table.is_empty());
        table.ensure_len(4);
        assert_eq!(table.len(), 4);
        assert_eq!(table.trig_at(3).0.len(), 32);

        table.ensure_configured(64, 100_000.0);
        assert!(table.is_empty());
        assert_eq!(table.rope_theta().to_bits(), 100_000.0f32.to_bits());
    }

    fn assert_rope_f32_backends_match(
        input: &[f32],
        cos_f32: &[f32],
        sin_f32: &[f32],
        ref_f64: &[f32],
        pos: usize,
    ) {
        let dim = input.len();
        let mut scalar_out = input.to_vec();
        rope_inplace_with_trig_f32_scalar(&mut scalar_out, cos_f32, sin_f32);

        let mut dispatch_out = input.to_vec();
        rope_inplace_with_trig_f32(&mut dispatch_out, cos_f32, sin_f32);

        for i in 0..dim {
            assert_eq!(
                dispatch_out[i].to_bits(),
                scalar_out[i].to_bits(),
                "dispatched f32 RoPE bit mismatch dim={dim} pos={pos} idx={i}"
            );
            let diff = (dispatch_out[i] - ref_f64[i]).abs();
            assert!(
                diff <= 2e-6,
                "f32 vs f64 RoPE drift too large dim={dim} pos={pos} idx={i}: f32={} f64={} diff={diff}",
                dispatch_out[i],
                ref_f64[i]
            );
        }

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                let mut avx2_out = input.to_vec();
                #[allow(unsafe_code)]
                unsafe {
                    simd_x86::rope_inplace_with_trig_f32_avx2_fma(&mut avx2_out, cos_f32, sin_f32);
                }
                for i in 0..dim {
                    assert_eq!(
                        avx2_out[i].to_bits(),
                        scalar_out[i].to_bits(),
                        "avx2 RoPE bit mismatch dim={dim} pos={pos} idx={i}"
                    );
                }
            }
            if std::arch::is_x86_feature_detected!("sse4.1") {
                let mut sse_out = input.to_vec();
                #[allow(unsafe_code)]
                unsafe {
                    simd_x86::rope_inplace_with_trig_f32_sse41(&mut sse_out, cos_f32, sin_f32);
                }
                for i in 0..dim {
                    assert_eq!(
                        sse_out[i].to_bits(),
                        scalar_out[i].to_bits(),
                        "sse4.1 RoPE bit mismatch dim={dim} pos={pos} idx={i}"
                    );
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                let mut neon_out = input.to_vec();
                #[allow(unsafe_code)]
                unsafe {
                    simd_aarch64::rope_inplace_with_trig_f32_neon(&mut neon_out, cos_f32, sin_f32);
                }
                for i in 0..dim {
                    assert_eq!(
                        neon_out[i].to_bits(),
                        scalar_out[i].to_bits(),
                        "neon RoPE bit mismatch dim={dim} pos={pos} idx={i}"
                    );
                }
            }
        }
    }

    #[test]
    fn rope_inplace_with_trig_f32_matches_f64_reference_and_all_simd_backends() {
        let mut rng = XorShift64::new(0x0000_0000_709E_F320);
        let theta = 10_000.0f32;

        // 1. Exhaustive positions 0..1024 for Needle's HEAD_DIM = 48.
        let dim = 48usize;
        let inv_freq = compute_rope_inv_freq(dim, theta);
        let mut ref_cos = vec![0.0f64; dim / 2];
        let mut ref_sin = vec![0.0f64; dim / 2];
        let mut table = RopeTableF32::new(dim, theta);
        table.ensure_len(1024);

        for pos in 0..1024 {
            let input: Vec<f32> = (0..dim).map(|_| rng.next_f32() * 4.0).collect();
            let mut ref_f64 = input.clone();
            fill_rope_trig(pos, &inv_freq, &mut ref_cos, &mut ref_sin);
            rope_inplace_with_trig(&mut ref_f64, &ref_cos, &ref_sin);

            let (cos_f32, sin_f32) = table.trig_at(pos);
            assert_rope_f32_backends_match(&input, cos_f32, sin_f32, &ref_f64, pos);
        }

        // 2. Other even head dims (including SIMD tail lengths) across positions up to 1023.
        for dim in [2usize, 4, 6, 8, 12, 14, 16, 20, 24, 30, 32, 48, 64, 96, 128] {
            let inv_freq = compute_rope_inv_freq(dim, theta);
            let mut ref_cos = vec![0.0f64; dim / 2];
            let mut ref_sin = vec![0.0f64; dim / 2];
            let mut cos_f32 = vec![0.0f32; dim / 2];
            let mut sin_f32 = vec![0.0f32; dim / 2];

            for pos in [0usize, 1, 7, 31, 64, 255, 512, 1023] {
                let input: Vec<f32> = (0..dim).map(|_| rng.next_f32() * 4.0).collect();
                let mut ref_f64 = input.clone();
                fill_rope_trig(pos, &inv_freq, &mut ref_cos, &mut ref_sin);
                rope_inplace_with_trig(&mut ref_f64, &ref_cos, &ref_sin);

                fill_rope_trig_f32(pos, &inv_freq, &mut cos_f32, &mut sin_f32);
                assert_rope_f32_backends_match(&input, &cos_f32, &sin_f32, &ref_f64, pos);
            }
        }
    }

    #[test]
    fn hada_cond_v_and_u_match_scalar() {
        let mut rng = XorShift64::new(0x4ADA_C01D_0001);
        let x: Vec<f32> = (0..512).map(|_| rng.next_f32()).collect();
        let cond_v: Vec<f32> = (0..512 * 8).map(|_| rng.next_f32() * 0.25).collect();
        let cond_u: Vec<f32> = (0..8 * 512).map(|_| rng.next_f32() * 0.25).collect();

        let sm_ref = hada_cond_v_scalar(&x, &cond_v);
        let mut cu_ref = [0.0f32; 512];
        hada_cond_u_scalar(&sm_ref, &cond_u, &mut cu_ref);
        assert!(sm_ref.iter().all(|v| v.is_finite()));
        assert!(cu_ref.iter().all(|v| v.is_finite()));

        // Exact FMA reference for AVX2+FMA and NEON.
        let mut sm_fma_ref = [0.0f32; 8];
        for (i, &xv) in x.iter().enumerate() {
            let row = &cond_v[i * 8..(i + 1) * 8];
            for (s, &cv) in sm_fma_ref.iter_mut().zip(row.iter()) {
                *s = xv.mul_add(cv, *s);
            }
        }
        let mut cu_fma_ref = [1.0f32; 512];
        for (r, &sr) in sm_ref.iter().enumerate() {
            let row = &cond_u[r * 512..(r + 1) * 512];
            for (dst, &uv) in cu_fma_ref.iter_mut().zip(row.iter()) {
                *dst = sr.mul_add(uv, *dst);
            }
        }

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("sse4.1") {
                // SAFETY: Feature detected above.
                #[allow(unsafe_code)]
                let sm_sse = unsafe { simd_x86::hada_cond_v_sse41(&x, &cond_v) };
                for (i, (&g, &e)) in sm_sse.iter().zip(sm_ref.iter()).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        e.to_bits(),
                        "SSE4.1 hada_cond_v bit mismatch idx={i}: got={g}, expected={e}"
                    );
                }

                let mut cu_sse = [0.0f32; 512];
                // SAFETY: Feature detected above.
                #[allow(unsafe_code)]
                unsafe {
                    simd_x86::hada_cond_u_sse41(&sm_ref, &cond_u, &mut cu_sse);
                }
                for (i, (&g, &e)) in cu_sse.iter().zip(cu_ref.iter()).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        e.to_bits(),
                        "SSE4.1 hada_cond_u bit mismatch idx={i}: got={g}, expected={e}"
                    );
                }
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                // SAFETY: Feature detected above.
                #[allow(unsafe_code)]
                let sm_act = unsafe { simd_x86::hada_cond_v_avx2_fma(&x, &cond_v) };
                for (i, (&g, &e)) in sm_act.iter().zip(sm_fma_ref.iter()).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        e.to_bits(),
                        "AVX2+FMA hada_cond_v bit mismatch idx={i}: got={g}, expected={e}"
                    );
                }

                let mut cu_act = [0.0f32; 512];
                // SAFETY: Feature detected above.
                #[allow(unsafe_code)]
                unsafe {
                    simd_x86::hada_cond_u_avx2_fma(&sm_ref, &cond_u, &mut cu_act);
                }
                for (i, (&g, &e)) in cu_act.iter().zip(cu_fma_ref.iter()).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        e.to_bits(),
                        "AVX2+FMA hada_cond_u bit mismatch idx={i}: got={g}, expected={e}"
                    );
                }
            }
        }

        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Feature detected above.
            #[allow(unsafe_code)]
            let sm_neon = unsafe { simd_aarch64::hada_cond_v_neon(&x, &cond_v) };
            for (i, (&g, &e)) in sm_neon.iter().zip(sm_fma_ref.iter()).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    e.to_bits(),
                    "NEON hada_cond_v bit mismatch idx={i}: got={g}, expected={e}"
                );
            }

            let mut cu_neon = [0.0f32; 512];
            // SAFETY: Feature detected above.
            #[allow(unsafe_code)]
            unsafe {
                simd_aarch64::hada_cond_u_neon(&sm_ref, &cond_u, &mut cu_neon);
            }
            for (i, (&g, &e)) in cu_neon.iter().zip(cu_fma_ref.iter()).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    e.to_bits(),
                    "NEON hada_cond_u bit mismatch idx={i}: got={g}, expected={e}"
                );
            }
        }
    }

    #[test]
    fn exp_slice_matches_scalar_within_two_ulps() {
        // Dense sweep across normal f32 range: verify <= 2 ULP error against libm expf.
        let mut sweep: Vec<f32> = Vec::with_capacity(4120);
        for i in 0..4096 {
            let t = (i as f32) / 4095.0;
            sweep.push(-87.0 + t * (88.0 - (-87.0)));
        }
        let specials = [
            0.0f32,
            -0.0,
            1e-6,
            -1e-6,
            std::f32::consts::LN_2 * 0.5,
            -std::f32::consts::LN_2 * 0.5,
            std::f32::consts::LN_2,
            -std::f32::consts::LN_2,
            10.0,
            -10.0,
            50.0,
            -50.0,
            -87.336_54,
            88.0,
            88.376_25,
        ];
        sweep.extend_from_slice(&specials);

        let mut expected = sweep.clone();
        exp_slice_inplace_scalar(&mut expected);

        let check_ulps = |name: &str, got: &[f32]| {
            for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
                assert!(g.is_finite(), "{name} non-finite at idx={i} x={}", sweep[i]);
                let ulp = g.to_bits().abs_diff(e.to_bits());
                assert!(
                    ulp <= 2,
                    "{name} exp ULP mismatch idx={i} x={}: got={g} ({:#x}), expected={e} ({:#x}), ulp={ulp}",
                    sweep[i],
                    g.to_bits(),
                    e.to_bits()
                );
            }
        };

        let mut disp = sweep.clone();
        exp_slice_inplace(&mut disp);
        check_ulps("dispatch", &disp);

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("sse4.1") {
                let mut got = sweep.clone();
                // SAFETY: Feature detected above.
                #[allow(unsafe_code)]
                unsafe {
                    simd_x86::exp_slice_inplace_sse41(&mut got);
                }
                check_ulps("SSE4.1", &got);
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                let mut got = sweep.clone();
                // SAFETY: Feature detected above.
                #[allow(unsafe_code)]
                unsafe {
                    simd_x86::exp_slice_inplace_avx2_fma(&mut got);
                }
                check_ulps("AVX2+FMA", &got);
            }
        }

        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            let mut got = sweep.clone();
            // SAFETY: Feature detected above.
            #[allow(unsafe_code)]
            unsafe {
                simd_aarch64::exp_slice_inplace_neon(&mut got);
            }
            check_ulps("NEON", &got);
        }
    }

    #[test]
    fn exp_slice_clamps_extremes_cleanly() {
        let extremes = [
            -1000.0f32, -100.0, -88.5, -88.0, 88.376_25, 88.5, 100.0, 1000.0,
        ];
        let check_extremes = |name: &str, got: &[f32]| {
            for (i, &g) in got.iter().enumerate() {
                assert!(
                    g.is_finite() && g >= 0.0,
                    "{name} extreme idx={i} x={}: got={g}",
                    extremes[i]
                );
                if extremes[i] <= -88.0 {
                    assert!(
                        g == 0.0,
                        "{name} expected flush-to-zero for x={}, got={g}",
                        extremes[i]
                    );
                } else {
                    assert!(
                        g > 1e38,
                        "{name} expected saturated large exp for x={}, got={g}",
                        extremes[i]
                    );
                }
            }
        };

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("sse4.1") {
                let mut ext = extremes;
                // SAFETY: Feature detected above.
                #[allow(unsafe_code)]
                unsafe {
                    simd_x86::exp_slice_inplace_sse41(&mut ext);
                }
                check_extremes("SSE4.1", &ext);
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                let mut ext = extremes;
                // SAFETY: Feature detected above.
                #[allow(unsafe_code)]
                unsafe {
                    simd_x86::exp_slice_inplace_avx2_fma(&mut ext);
                }
                check_extremes("AVX2+FMA", &ext);
            }
        }

        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            let mut ext = extremes;
            // SAFETY: Feature detected above.
            #[allow(unsafe_code)]
            unsafe {
                simd_aarch64::exp_slice_inplace_neon(&mut ext);
            }
            check_extremes("NEON", &ext);
        }
    }

    #[test]
    fn silu_and_mul_sigmoid_match_scalar() {
        let mut rng = XorShift64::new(0x5110_5163_0001);
        for len in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 128, 512] {
            let mut src: Vec<f32> = (0..len).map(|_| rng.next_f32() * 6.0).collect();
            let mut gate: Vec<f32> = (0..len).map(|_| rng.next_f32() * 6.0).collect();
            if len >= 8 {
                src[0] = -1000.0;
                src[1] = -88.0;
                src[2] = 0.0;
                src[3] = 88.0;
                src[4] = 1000.0;
                gate[0] = -1000.0;
                gate[1] = -88.0;
                gate[2] = 0.0;
                gate[3] = 88.0;
                gate[4] = 1000.0;
            }

            let mut silu_ref = src.clone();
            silu_slice_scalar(&mut silu_ref);
            let mut ms_ref = src.clone();
            mul_sigmoid_slice_scalar(&mut ms_ref, &gate);

            let check_close = |name: &str, got: &[f32], expected: &[f32]| {
                for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
                    assert!(g.is_finite(), "{name} non-finite len={len} idx={i}");
                    let tol = 1e-6_f32.max(e.abs() * 2e-6);
                    assert!(
                        (g - e).abs() <= tol,
                        "{name} mismatch len={len} idx={i}: got={g}, expected={e}, diff={}",
                        (g - e).abs()
                    );
                }
            };

            let mut silu_disp = src.clone();
            silu_slice(&mut silu_disp);
            check_close("dispatch silu", &silu_disp, &silu_ref);

            let mut ms_disp = src.clone();
            mul_sigmoid_slice(&mut ms_disp, &gate);
            check_close("dispatch mul_sigmoid", &ms_disp, &ms_ref);

            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("sse4.1") {
                    let mut s_sse = src.clone();
                    let mut m_sse = src.clone();
                    // SAFETY: Feature detected above.
                    #[allow(unsafe_code)]
                    unsafe {
                        simd_x86::silu_slice_sse41(&mut s_sse);
                        simd_x86::mul_sigmoid_slice_sse41(&mut m_sse, &gate);
                    }
                    check_close("SSE4.1 silu", &s_sse, &silu_ref);
                    check_close("SSE4.1 mul_sigmoid", &m_sse, &ms_ref);
                }
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                {
                    let mut s_avx = src.clone();
                    let mut m_avx = src.clone();
                    // SAFETY: Feature detected above.
                    #[allow(unsafe_code)]
                    unsafe {
                        simd_x86::silu_slice_avx2_fma(&mut s_avx);
                        simd_x86::mul_sigmoid_slice_avx2_fma(&mut m_avx, &gate);
                    }
                    check_close("AVX2+FMA silu", &s_avx, &silu_ref);
                    check_close("AVX2+FMA mul_sigmoid", &m_avx, &ms_ref);
                }
            }

            #[cfg(target_arch = "aarch64")]
            if std::arch::is_aarch64_feature_detected!("neon") {
                let mut s_neon = src.clone();
                let mut m_neon = src.clone();
                // SAFETY: Feature detected above.
                #[allow(unsafe_code)]
                unsafe {
                    simd_aarch64::silu_slice_neon(&mut s_neon);
                    simd_aarch64::mul_sigmoid_slice_neon(&mut m_neon, &gate);
                }
                check_close("NEON silu", &s_neon, &silu_ref);
                check_close("NEON mul_sigmoid", &m_neon, &ms_ref);
            }
        }
    }

    #[test]
    fn softmax_and_log_softmax_match_scalar() {
        let mut rng = XorShift64::new(0x50F7_3A10_0001);
        for len in [
            0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 63, 128, 512, 8192,
        ] {
            let mut input: Vec<f32> = (0..len).map(|_| rng.next_f32() * 8.0).collect();
            if len >= 4 {
                input[0] = -250.0;
                input[len - 1] = 250.0;
            }

            let mut sm_ref = input.clone();
            softmax_inplace_scalar(&mut sm_ref);
            let mut lsm_ref = input.clone();
            log_softmax_inplace_scalar(&mut lsm_ref);

            let verify_softmax = |name: &str, got: &[f32]| {
                if !got.is_empty() {
                    let sum: f64 = got.iter().map(|&v| f64::from(v)).sum();
                    assert!(
                        (sum - 1.0).abs() <= 1e-5,
                        "{name} softmax sum={sum} len={len}"
                    );
                }
                for (i, (&g, &e)) in got.iter().zip(sm_ref.iter()).enumerate() {
                    assert!(
                        (g - e).abs() <= 1e-6,
                        "{name} softmax mismatch len={len} idx={i}: got={g}, expected={e}"
                    );
                }
            };

            let verify_log_softmax = |name: &str, got: &[f32]| {
                for (i, (&g, &e)) in got.iter().zip(lsm_ref.iter()).enumerate() {
                    assert!(
                        (g - e).abs() <= 1e-5,
                        "{name} log_softmax mismatch len={len} idx={i}: got={g}, expected={e}"
                    );
                }
            };

            let mut sm_disp = input.clone();
            softmax_inplace(&mut sm_disp);
            verify_softmax("dispatch", &sm_disp);

            let mut lsm_disp = input.clone();
            log_softmax_inplace(&mut lsm_disp);
            verify_log_softmax("dispatch", &lsm_disp);

            if len == 0 {
                continue;
            }

            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("sse4.1") {
                    let mut sm_sse = input.clone();
                    let mut lsm_sse = input.clone();
                    // SAFETY: Feature detected above.
                    #[allow(unsafe_code)]
                    unsafe {
                        simd_x86::softmax_inplace_sse41(&mut sm_sse);
                        simd_x86::log_softmax_inplace_sse41(&mut lsm_sse);
                    }
                    verify_softmax("SSE4.1", &sm_sse);
                    verify_log_softmax("SSE4.1", &lsm_sse);
                }
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                {
                    let mut sm_avx = input.clone();
                    let mut lsm_avx = input.clone();
                    // SAFETY: Feature detected above.
                    #[allow(unsafe_code)]
                    unsafe {
                        simd_x86::softmax_inplace_avx2_fma(&mut sm_avx);
                        simd_x86::log_softmax_inplace_avx2_fma(&mut lsm_avx);
                    }
                    verify_softmax("AVX2+FMA", &sm_avx);
                    verify_log_softmax("AVX2+FMA", &lsm_avx);
                }
            }

            #[cfg(target_arch = "aarch64")]
            if std::arch::is_aarch64_feature_detected!("neon") {
                let mut sm_neon = input.clone();
                let mut lsm_neon = input.clone();
                // SAFETY: Feature detected above.
                #[allow(unsafe_code)]
                unsafe {
                    simd_aarch64::softmax_inplace_neon(&mut sm_neon);
                    simd_aarch64::log_softmax_inplace_neon(&mut lsm_neon);
                }
                verify_softmax("NEON", &sm_neon);
                verify_log_softmax("NEON", &lsm_neon);
            }
        }
    }

    #[test]
    fn sinkhorn_4x4_matches_log_domain_and_falls_back_on_wide_span() {
        let mut rng = XorShift64::new(0x511C_4081_0001);

        // Normal & moderately wide spans (<= 60.0): multiplicative path matches log-domain.
        for scale in [0.5f32, 2.0, 5.0, 10.0, 14.5] {
            for _ in 0..32 {
                let mut k = [[0.0f32; 4]; 4];
                for row in &mut k {
                    for cell in row.iter_mut() {
                        *cell = rng.next_f32() * scale;
                    }
                }
                let expected = sinkhorn_4x4_log_domain(k);
                let actual = sinkhorn_4x4(k);
                for i in 0..4 {
                    for j in 0..4 {
                        assert!(actual[i][j].is_finite() && actual[i][j] >= 0.0);
                        assert!(
                            (actual[i][j] - expected[i][j]).abs() <= 1e-5,
                            "sinkhorn mismatch scale={scale} ({i},{j}): got={}, expected={}",
                            actual[i][j],
                            expected[i][j]
                        );
                    }
                }
                // Column normalization runs last in each round, so columns sum to 1.0.
                for j in 0..4 {
                    let col_sum: f32 = actual.iter().map(|row| row[j]).sum();
                    assert!(
                        (col_sum - 1.0).abs() <= 1e-5,
                        "col {j} sum={col_sum} scale={scale}"
                    );
                }
            }
        }

        // Wide spans (> 60.0): automatic fallback to log-domain must be bit-exact and finite.
        for span in [60.5f32, 100.0, 250.0] {
            let k = [
                [span, 0.0, -span, 1.0],
                [-1.0, span * 0.5, 0.0, -span * 0.5],
                [0.0, -span, span * 0.25, 2.0],
                [3.0, 1.0, -2.0, span * 0.75],
            ];
            let expected = sinkhorn_4x4_log_domain(k);
            let actual = sinkhorn_4x4(k);
            for i in 0..4 {
                for j in 0..4 {
                    assert!(actual[i][j].is_finite());
                    assert_eq!(
                        actual[i][j].to_bits(),
                        expected[i][j].to_bits(),
                        "wide-span fallback mismatch span={span} ({i},{j}): got={}, expected={}",
                        actual[i][j],
                        expected[i][j]
                    );
                }
            }
        }
    }

    #[test]
    fn log_sum_exp_matches_scalar_and_log_softmax() {
        assert_eq!(log_sum_exp(&[]), f32::NEG_INFINITY);

        let mut rng = XorShift64::new(0x1065_E400_0001);
        for len in [1usize, 3, 4, 7, 8, 9, 15, 16, 63, 128, 512, 8192] {
            let input: Vec<f32> = (0..len).map(|_| rng.next_f32() * 8.0).collect();
            let expected = log_sum_exp_scalar(&input);
            let got = log_sum_exp(&input);
            assert!(
                (got - expected).abs() <= 1e-5,
                "log_sum_exp mismatch len={len}: got={got}, expected={expected}"
            );

            // Bit-exact parity with `log_softmax_inplace` under the active dispatch backend.
            let mut lsm = input.clone();
            log_softmax_inplace(&mut lsm);
            for (i, (&v, &ls)) in input.iter().zip(lsm.iter()).enumerate() {
                assert_eq!(
                    (v - got).to_bits(),
                    ls.to_bits(),
                    "log_sum_exp vs log_softmax_inplace mismatch len={len} idx={i}"
                );
            }
        }
    }

    #[test]
    fn qmat_backend_detect_cached_matches_uncached() {
        let uncached = QMatBackend::detect_uncached();
        assert_eq!(QMatBackend::detect(), uncached);
        assert_eq!(QMatBackend::detect(), uncached);
    }

    #[test]
    fn fake_quant8_matches_scalar_exact() {
        let mut rng = XorShift64::new(0xFA4E_0008_0001);

        let verify_exact = |name: &str, got: &[f32], expected: &[f32]| {
            assert_eq!(got.len(), expected.len());
            for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    e.to_bits(),
                    "{name} fake_quant8 mismatch len={} idx={i}: got={g} ({:#010x}), expected={e} ({:#010x})",
                    got.len(),
                    g.to_bits(),
                    e.to_bits()
                );
            }
        };

        // Cover empty, non-multiples, head_dim=64, d_model=512, all-zeros, -0.0, and half-way ties.
        for len in [0usize, 1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 64, 127, 512, 513] {
            let mut input: Vec<f32> = (0..len).map(|_| rng.next_f32() * 5.0).collect();
            if len >= 8 {
                input[0] = 0.0;
                input[1] = -0.0;
                input[2] = 127.0;
                input[3] = -127.0;
                input[4] = 0.5;
                input[5] = -0.5;
                input[6] = 1.5;
                input[7] = -1.5;
            }

            let mut expected = input.clone();
            fake_quant8_scalar(&mut expected);

            let mut disp = input.clone();
            fake_quant8(&mut disp);
            verify_exact("dispatch", &disp, &expected);

            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("sse4.1") {
                    let mut sse = input.clone();
                    // SAFETY: Feature detected above.
                    #[allow(unsafe_code)]
                    unsafe {
                        simd_x86::fake_quant8_sse41(&mut sse);
                    }
                    verify_exact("SSE4.1", &sse, &expected);
                }
                if std::arch::is_x86_feature_detected!("avx2") {
                    let mut avx = input.clone();
                    // SAFETY: Feature detected above.
                    #[allow(unsafe_code)]
                    unsafe {
                        simd_x86::fake_quant8_avx2(&mut avx);
                    }
                    verify_exact("AVX2", &avx, &expected);
                }
            }

            #[cfg(target_arch = "aarch64")]
            if std::arch::is_aarch64_feature_detected!("neon") {
                let mut neon = input.clone();
                // SAFETY: Feature detected above.
                #[allow(unsafe_code)]
                unsafe {
                    simd_aarch64::fake_quant8_neon(&mut neon);
                }
                verify_exact("NEON", &neon, &expected);
            }
        }

        // All-zero input (including -0.0) must return unchanged.
        let zeros = vec![0.0f32, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0];
        let mut z_exp = zeros.clone();
        fake_quant8_scalar(&mut z_exp);
        let mut z_disp = zeros;
        fake_quant8(&mut z_disp);
        verify_exact("all-zero", &z_disp, &z_exp);
    }

    #[test]
    fn mhc_finish_matches_scalar_exact() {
        let mut rng = XorShift64::new(0x34C0_F115_0001);

        let verify_exact = |name: &str, got: &[f32], expected: &[f32]| {
            assert_eq!(got.len(), expected.len());
            for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    e.to_bits(),
                    "{name} mhc_finish mismatch len={} idx={i}: got={g} ({:#010x}), expected={e} ({:#010x})",
                    got.len(),
                    g.to_bits(),
                    e.to_bits()
                );
            }
        };

        for d_model in [0usize, 1, 3, 4, 7, 8, 9, 15, 16, 63, 64, 128, 512, 515] {
            let stream: Vec<f32> = (0..4 * d_model).map(|_| rng.next_f32() * 2.0).collect();
            let x: Vec<f32> = (0..d_model).map(|_| rng.next_f32() * 2.0).collect();
            let u: Vec<f32> = (0..d_model).map(|_| rng.next_f32() * 2.0).collect();
            let step = MhcStep {
                h_pre: [
                    rng.next_f32(),
                    rng.next_f32(),
                    rng.next_f32(),
                    rng.next_f32(),
                ],
                h_post: [
                    rng.next_f32() + 1.0,
                    rng.next_f32() + 1.0,
                    rng.next_f32() + 1.0,
                    rng.next_f32() + 1.0,
                ],
                h_res: [
                    [0.7, 0.1, 0.1, 0.1],
                    [0.1, 0.6, 0.2, 0.1],
                    [0.1, 0.2, 0.5, 0.2],
                    [0.1, 0.1, 0.2, 0.6],
                ],
            };

            let mut expected = stream.clone();
            mhc_finish_scalar(&mut expected, &x, &u, &step, d_model);

            let mut disp = stream.clone();
            mhc_finish(&mut disp, &x, &u, &step, d_model);
            verify_exact("dispatch", &disp, &expected);

            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("sse4.1") {
                    let mut sse = stream.clone();
                    // SAFETY: Feature detected above.
                    #[allow(unsafe_code)]
                    unsafe {
                        simd_x86::mhc_finish_sse41(&mut sse, &x, &u, &step, d_model);
                    }
                    verify_exact("SSE4.1", &sse, &expected);
                }
                if std::arch::is_x86_feature_detected!("avx2") {
                    let mut avx = stream.clone();
                    // SAFETY: Feature detected above.
                    #[allow(unsafe_code)]
                    unsafe {
                        simd_x86::mhc_finish_avx2(&mut avx, &x, &u, &step, d_model);
                    }
                    verify_exact("AVX2", &avx, &expected);
                }
            }

            #[cfg(target_arch = "aarch64")]
            if std::arch::is_aarch64_feature_detected!("neon") {
                let mut neon = stream.clone();
                // SAFETY: Feature detected above.
                #[allow(unsafe_code)]
                unsafe {
                    simd_aarch64::mhc_finish_neon(&mut neon, &x, &u, &step, d_model);
                }
                verify_exact("NEON", &neon, &expected);
            }
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn qmat_mat_bit_exact_all_m_and_backends() {
        let mut rng = XorShift64::new(0xBA7C_4ED0_6801);

        let configs: &[(u8, usize, usize, usize, usize, usize, bool)] = if cfg!(miri) {
            &[
                // (bits, rows, row_start, row_count, cols, group_size, with_min_weight)
                (2u8, 1usize, 0usize, 1usize, 128usize, 128usize, false),
                (2u8, 17usize, 3usize, 11usize, 256usize, 128usize, false),
                (2u8, 9usize, 1usize, 5usize, 256usize, 128usize, true),
                (2u8, 7usize, 0usize, 7usize, 128usize, 64usize, false),
                (4u8, 1usize, 0usize, 1usize, 128usize, 128usize, false),
                (4u8, 17usize, 2usize, 13usize, 256usize, 128usize, false),
                (4u8, 9usize, 0usize, 9usize, 256usize, 128usize, true),
                (4u8, 7usize, 0usize, 7usize, 128usize, 64usize, false),
            ]
        } else {
            &[
                // (bits, rows, row_start, row_count, cols, group_size, with_min_weight)
                (2u8, 1usize, 0usize, 1usize, 128usize, 128usize, false),
                (2u8, 7usize, 0usize, 7usize, 300usize, 128usize, false),
                (2u8, 17usize, 3usize, 11usize, 512usize, 128usize, false),
                (2u8, 9usize, 0usize, 9usize, 1280usize, 128usize, false),
                (2u8, 9usize, 1usize, 5usize, 512usize, 128usize, true),
                (2u8, 7usize, 0usize, 7usize, 256usize, 64usize, false),
                (4u8, 1usize, 0usize, 1usize, 128usize, 128usize, false),
                (4u8, 7usize, 0usize, 7usize, 300usize, 128usize, false),
                (4u8, 17usize, 2usize, 13usize, 512usize, 128usize, false),
                (4u8, 9usize, 0usize, 9usize, 512usize, 128usize, true),
                (4u8, 7usize, 0usize, 7usize, 256usize, 64usize, false),
            ]
        };

        for &(bits, rows, row_start, row_count, cols, group_size, with_min_weight) in configs {
            let n_groups = cols.div_ceil(group_size);
            let row_bytes = (n_groups * group_size * usize::from(bits)) / 8;
            let mmap: Vec<u8> = (0..rows * row_bytes).map(|_| rng.next_u8()).collect();
            let nf: Vec<f32> = (0..rows * n_groups)
                .map(|_| rng.next_f32() * 0.25)
                .collect();
            let mut table = [0i8; 16];
            for (idx, slot) in table.iter_mut().enumerate() {
                let mut v = rng.next_i8();
                if !with_min_weight && v == i8::MIN {
                    v = -127;
                }
                *slot = if with_min_weight && idx == 0 {
                    i8::MIN
                } else {
                    v
                };
            }

            let nf_tiled4 = QMat::tile_nf4(&nf, rows, n_groups);
            let mat = QMat {
                rows,
                cols,
                bits,
                group_size,
                n_groups,
                row_bytes,
                data_offset: 0,
                nf,
                nf_tiled4,
                table,
                owned_indices: None,
            };

            let max_m = 9usize;
            let mut acts_owned = Vec::with_capacity(max_m);
            for _ in 0..max_m {
                let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
                let mut act = QuantizedActivation::default();
                act.set(&x, group_size);
                acts_owned.push(act);
            }

            // Reference outputs from single-vector scalar kernel.
            let mut expected: Vec<Vec<f32>> = vec![vec![0.0f32; row_count]; max_m];
            for mi in 0..max_m {
                qmat_vec_slice_scalar(
                    &mmap,
                    &mat,
                    row_start,
                    row_count,
                    &acts_owned[mi],
                    &mut expected[mi],
                );
            }

            let m_list: &[usize] = if cfg!(miri) {
                &[0, 1, 4, 5, 9]
            } else {
                &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
            };
            for &m in m_list {
                let act_refs: Vec<&QuantizedActivation> = acts_owned[..m].iter().collect();

                let check_exact = |label: &str, got: &[Vec<f32>]| {
                    for mi in 0..m {
                        for r in 0..row_count {
                            assert_eq!(
                                got[mi][r].to_bits(),
                                expected[mi][r].to_bits(),
                                "{label} mismatch m={m} mi={mi} bits={bits} rows={rows} start={row_start} count={row_count} cols={cols} g={group_size} min={with_min_weight} row={r}: got={}, expected={}",
                                got[mi][r],
                                expected[mi][r]
                            );
                        }
                    }
                };

                // 1. Scalar batched
                let mut got_scalar = vec![vec![0.0f32; row_count]; m];
                let mut slices: Vec<&mut [f32]> =
                    got_scalar.iter_mut().map(Vec::as_mut_slice).collect();
                qmat_mat_slice_scalar(&mmap, &mat, row_start, row_count, &act_refs, &mut slices);
                check_exact("scalar", &got_scalar);

                // 2. Active dispatch serial
                let mut got_serial = vec![vec![0.0f32; row_count]; m];
                let mut slices: Vec<&mut [f32]> =
                    got_serial.iter_mut().map(Vec::as_mut_slice).collect();
                qmat_mat_slice_serial(&mmap, &mat, row_start, row_count, &act_refs, &mut slices);
                check_exact("slice_serial", &got_serial);

                // 3. Active dispatch public qmat_mat_slice
                let mut got_slice = vec![vec![0.0f32; row_count]; m];
                let mut slices: Vec<&mut [f32]> =
                    got_slice.iter_mut().map(Vec::as_mut_slice).collect();
                qmat_mat_slice(&mmap, &mat, row_start, row_count, &act_refs, &mut slices);
                check_exact("slice", &got_slice);

                // 4. Flat frame-major qmat_mat_serial (when covering full matrix)
                if row_start == 0 && row_count == rows {
                    let mut got_flat = vec![0.0f32; m * rows];
                    qmat_mat_serial(&mmap, &mat, &acts_owned[..m], &mut got_flat);
                    for mi in 0..m {
                        for r in 0..rows {
                            assert_eq!(
                                got_flat[mi * rows + r].to_bits(),
                                expected[mi][r].to_bits(),
                                "qmat_mat_serial mismatch m={m} mi={mi} bits={bits} rows={rows} cols={cols} g={group_size} min={with_min_weight} row={r}"
                            );
                        }
                    }
                }

                // 5. Explicit SIMD backends available on host CPU
                #[cfg(target_arch = "x86_64")]
                {
                    if std::arch::is_x86_feature_detected!("sse4.1")
                        && std::arch::is_x86_feature_detected!("ssse3")
                    {
                        let mut got_sse = vec![vec![0.0f32; row_count]; m];
                        let mut slices: Vec<&mut [f32]> =
                            got_sse.iter_mut().map(Vec::as_mut_slice).collect();
                        // SAFETY: Runtime check confirmed SSSE3+SSE4.1.
                        #[allow(unsafe_code)]
                        unsafe {
                            simd_x86::qmat_mat_slice_sse41(
                                &mmap,
                                &mat,
                                row_start,
                                row_count,
                                &act_refs,
                                &mut slices,
                            );
                        }
                        check_exact("SSE4.1", &got_sse);
                    }
                    if std::arch::is_x86_feature_detected!("avx2")
                        && std::arch::is_x86_feature_detected!("fma")
                    {
                        let mut got_avx = vec![vec![0.0f32; row_count]; m];
                        let mut slices: Vec<&mut [f32]> =
                            got_avx.iter_mut().map(Vec::as_mut_slice).collect();
                        // SAFETY: Runtime check confirmed AVX2+FMA.
                        #[allow(unsafe_code)]
                        unsafe {
                            simd_x86::qmat_mat_slice_avx2_fma(
                                &mmap,
                                &mat,
                                row_start,
                                row_count,
                                &act_refs,
                                &mut slices,
                            );
                        }
                        check_exact("AVX2+FMA", &got_avx);
                    }
                }

                #[cfg(target_arch = "aarch64")]
                {
                    if std::arch::is_aarch64_feature_detected!("neon") {
                        let mut got_neon = vec![vec![0.0f32; row_count]; m];
                        let mut slices: Vec<&mut [f32]> =
                            got_neon.iter_mut().map(Vec::as_mut_slice).collect();
                        // SAFETY: Runtime check confirmed NEON.
                        #[allow(unsafe_code)]
                        unsafe {
                            simd_aarch64::qmat_mat_slice_neon(
                                &mmap,
                                &mat,
                                row_start,
                                row_count,
                                &act_refs,
                                &mut slices,
                            );
                        }
                        check_exact("NEON", &got_neon);
                    }
                    if std::arch::is_aarch64_feature_detected!("dotprod") {
                        let mut got_dp = vec![vec![0.0f32; row_count]; m];
                        let mut slices: Vec<&mut [f32]> =
                            got_dp.iter_mut().map(Vec::as_mut_slice).collect();
                        // SAFETY: Runtime check confirmed dotprod.
                        #[allow(unsafe_code)]
                        unsafe {
                            simd_aarch64::qmat_mat_slice_dotprod(
                                &mmap,
                                &mat,
                                row_start,
                                row_count,
                                &act_refs,
                                &mut slices,
                            );
                        }
                        check_exact("dotprod", &got_dp);
                    }
                }
            }
        }
    }

    #[test]
    fn qmat_mat_slice_parallel_lm_head_bit_exact() {
        let mut rng = XorShift64::new(0x1E4D_6802_BEEF);
        let rows = if cfg!(miri) {
            PARALLEL_ROW_THRESHOLD + 13
        } else {
            PARALLEL_ROW_THRESHOLD + 453 // > 2048, non-multiple of PARALLEL_ROW_CHUNK
        };
        let row_start = 7;
        let row_count = rows - row_start - 3;
        let cols = if cfg!(miri) { 128 } else { 512 };
        let group_size = 128;
        let n_groups = cols / group_size;

        for bits in [2u8, 4u8] {
            let row_bytes = (n_groups * group_size * usize::from(bits)) / 8;
            let mmap: Vec<u8> = (0..rows * row_bytes).map(|_| rng.next_u8()).collect();
            let nf: Vec<f32> = (0..rows * n_groups)
                .map(|_| rng.next_f32() * 0.25)
                .collect();
            let mut table = [0i8; 16];
            for slot in &mut table {
                let mut v = rng.next_i8();
                if v == i8::MIN {
                    v = -127;
                }
                *slot = v;
            }

            let nf_tiled4 = QMat::tile_nf4(&nf, rows, n_groups);
            let mat = QMat {
                rows,
                cols,
                bits,
                group_size,
                n_groups,
                row_bytes,
                data_offset: 0,
                nf,
                nf_tiled4,
                table,
                owned_indices: None,
            };

            let max_m = if cfg!(miri) { 5usize } else { 9usize };
            let mut acts_owned = Vec::with_capacity(max_m);
            for _ in 0..max_m {
                let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
                let mut act = QuantizedActivation::default();
                act.set(&x, group_size);
                acts_owned.push(act);
            }

            let mut expected = vec![vec![0.0f32; row_count]; max_m];
            for mi in 0..max_m {
                qmat_vec_slice_scalar(
                    &mmap,
                    &mat,
                    row_start,
                    row_count,
                    &acts_owned[mi],
                    &mut expected[mi],
                );
            }

            let m_list: &[usize] = if cfg!(miri) { &[1, 5] } else { &[1, 4, 5, 9] };
            for &m in m_list {
                let act_refs: Vec<&QuantizedActivation> = acts_owned[..m].iter().collect();
                let mut got = vec![vec![0.0f32; row_count]; m];
                let mut slices: Vec<&mut [f32]> = got.iter_mut().map(Vec::as_mut_slice).collect();
                qmat_mat_slice(&mmap, &mat, row_start, row_count, &act_refs, &mut slices);

                for mi in 0..m {
                    for r in 0..row_count {
                        assert_eq!(
                            got[mi][r].to_bits(),
                            expected[mi][r].to_bits(),
                            "parallel qmat_mat_slice mismatch bits={bits} m={m} mi={mi} row={r}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn qmat_mat_act_i8_min_exact() {
        let mut rng = XorShift64::new(0x1880_6803_C0DE);
        let rows = 9usize;
        let cols = 256usize;
        let group_size = 128usize;
        let n_groups = cols / group_size;

        for bits in [2u8, 4u8] {
            let row_bytes = (n_groups * group_size * usize::from(bits)) / 8;
            let mmap: Vec<u8> = (0..rows * row_bytes).map(|_| rng.next_u8()).collect();
            let nf: Vec<f32> = (0..rows * n_groups)
                .map(|_| rng.next_f32() * 0.25)
                .collect();
            let table = [
                -127, 127, -127, 127, -100, 100, -50, 50, -25, 25, -10, 10, -1, 1, 0, 127,
            ];
            let nf_tiled4 = QMat::tile_nf4(&nf, rows, n_groups);
            let mat = QMat {
                rows,
                cols,
                bits,
                group_size,
                n_groups,
                row_bytes,
                data_offset: 0,
                nf,
                nf_tiled4,
                table,
                owned_indices: None,
            };

            let mut acts_owned = Vec::with_capacity(5);
            for mi in 0..5 {
                let mut act = QuantizedActivation {
                    q: vec![i8::MIN; cols],
                    scales: vec![0.125 * (mi as f32 + 1.0); n_groups],
                    group_size,
                    ..QuantizedActivation::default()
                };
                for (idx, slot) in act.q.iter_mut().enumerate() {
                    if (idx + mi) % 5 == 0 {
                        *slot = 127;
                    }
                }
                act.prepare_deinterleaved();
                acts_owned.push(act);
            }

            let mut expected = vec![vec![0.0f32; rows]; 5];
            for mi in 0..5 {
                qmat_vec_slice_scalar(&mmap, &mat, 0, rows, &acts_owned[mi], &mut expected[mi]);
            }

            for m in [2usize, 4, 5] {
                let act_refs: Vec<&QuantizedActivation> = acts_owned[..m].iter().collect();
                let mut got = vec![vec![0.0f32; rows]; m];
                let mut slices: Vec<&mut [f32]> = got.iter_mut().map(Vec::as_mut_slice).collect();
                qmat_mat_slice_serial(&mmap, &mat, 0, rows, &act_refs, &mut slices);
                for mi in 0..m {
                    for r in 0..rows {
                        assert_eq!(
                            got[mi][r].to_bits(),
                            expected[mi][r].to_bits(),
                            "i8::MIN dispatch mismatch bits={bits} m={m} mi={mi} row={r}"
                        );
                    }
                }

                #[cfg(target_arch = "x86_64")]
                {
                    if std::arch::is_x86_feature_detected!("sse4.1")
                        && std::arch::is_x86_feature_detected!("ssse3")
                    {
                        let mut got_sse = vec![vec![0.0f32; rows]; m];
                        let mut slices: Vec<&mut [f32]> =
                            got_sse.iter_mut().map(Vec::as_mut_slice).collect();
                        // SAFETY: Runtime check confirmed SSSE3+SSE4.1.
                        #[allow(unsafe_code)]
                        unsafe {
                            simd_x86::qmat_mat_slice_sse41(
                                &mmap,
                                &mat,
                                0,
                                rows,
                                &act_refs,
                                &mut slices,
                            );
                        }
                        for mi in 0..m {
                            for r in 0..rows {
                                assert_eq!(
                                    got_sse[mi][r].to_bits(),
                                    expected[mi][r].to_bits(),
                                    "i8::MIN SSE4.1 mismatch bits={bits} m={m} mi={mi} row={r}"
                                );
                            }
                        }
                    }
                    if std::arch::is_x86_feature_detected!("avx2")
                        && std::arch::is_x86_feature_detected!("fma")
                    {
                        let mut got_avx = vec![vec![0.0f32; rows]; m];
                        let mut slices: Vec<&mut [f32]> =
                            got_avx.iter_mut().map(Vec::as_mut_slice).collect();
                        // SAFETY: Runtime check confirmed AVX2+FMA.
                        #[allow(unsafe_code)]
                        unsafe {
                            simd_x86::qmat_mat_slice_avx2_fma(
                                &mmap,
                                &mat,
                                0,
                                rows,
                                &act_refs,
                                &mut slices,
                            );
                        }
                        for mi in 0..m {
                            for r in 0..rows {
                                assert_eq!(
                                    got_avx[mi][r].to_bits(),
                                    expected[mi][r].to_bits(),
                                    "i8::MIN AVX2+FMA mismatch bits={bits} m={m} mi={mi} row={r}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn mhc_begin_uses_explicit_lane_idx_independently_of_layer() {
        const LANES: usize = 4;
        const D_MODEL: usize = 128;
        const LAYERS: usize = 6;
        const STREAM_DIM: usize = LANES * D_MODEL;

        let make_zero_qmat = |rows: usize| QMat {
            rows,
            cols: STREAM_DIM,
            group_size: 128,
            bits: 4,
            n_groups: STREAM_DIM / 128,
            row_bytes: STREAM_DIM / 2,
            data_offset: 0,
            table: [0i8; 16],
            nf: vec![0.0; rows * (STREAM_DIM / 128)],
            nf_tiled4: QMat::tile_nf4(
                &vec![0.0; rows * (STREAM_DIM / 128)],
                rows,
                STREAM_DIM / 128,
            ),
            owned_indices: None,
        };

        let mmap = vec![0u8; LAYERS * LANES * LANES * (STREAM_DIM / 2)];
        let mhc = MhcWeights {
            a_pre: vec![1.0; LAYERS],
            a_post: vec![1.0; LAYERS],
            a_res: vec![1.0; LAYERS],
            b_pre: vec![0.0; LAYERS * LANES],
            b_post: vec![0.0; LAYERS * LANES],
            b_res: vec![0.0; LAYERS * LANES * LANES],
            phi_pre: make_zero_qmat(LAYERS * LANES),
            phi_post: make_zero_qmat(LAYERS * LANES),
            phi_res: make_zero_qmat(LAYERS * LANES * LANES),
        };

        let mut stream = vec![0.0f32; STREAM_DIM];
        for lane in 0..LANES {
            for c in 0..D_MODEL {
                stream[lane * D_MODEL + c] = (lane + 1) as f32;
            }
        }
        let mut nx = vec![0.0f32; STREAM_DIM];
        let mut quant = QuantizedActivation::default();
        let mut u_layer_lane = vec![0.0f32; D_MODEL];
        let mut u_subpos_lane = vec![0.0f32; D_MODEL];

        // Layer 5 has `layer % 4 == 1`, while sub_pos 2 has `sub_pos % 4 == 2`.
        let step_l = mhc_begin(
            &mmap,
            &mhc,
            5,
            5,
            &stream,
            D_MODEL,
            &mut nx,
            &mut quant,
            &mut u_layer_lane,
        );
        let step_s = mhc_begin(
            &mmap,
            &mhc,
            5,
            2,
            &stream,
            D_MODEL,
            &mut nx,
            &mut quant,
            &mut u_subpos_lane,
        );

        // Dominant pre-bias (+4 vs -4) follows `lane_idx % 4`.
        assert!(step_l.h_pre[1] > 0.9 && step_l.h_pre[2] < 0.1);
        assert!(step_s.h_pre[2] > 0.9 && step_s.h_pre[1] < 0.1);
        assert!(step_l.h_post[1] > 0.9 && step_l.h_post[2] < 0.1);
        assert!(step_s.h_post[2] > 0.9 && step_s.h_post[1] < 0.1);
        // Mixed output u reflects the different selected lane.
        assert!((u_subpos_lane[0] - u_layer_lane[0]).abs() > 0.5);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn mhc_begin_fused_and_batched_raw_match_mhc_begin_bit_exact() {
        const LANES: usize = 4;
        const D_MODEL: usize = 64;
        const LAYERS: usize = 3;
        const STREAM_DIM: usize = LANES * D_MODEL;
        const GROUP_SIZE: usize = 64;
        const N_GROUPS: usize = STREAM_DIM / GROUP_SIZE;
        const ROW_BYTES: usize = STREAM_DIM / 2;

        let mut seed = 0xCAFE_BABEu64;
        let mut next_u8 = || -> u8 {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) as u8
        };
        let mut table = [0i8; 16];
        for (i, slot) in (0i16..).zip(table.iter_mut()) {
            *slot = (i * 15 - 112) as i8;
        }
        let mut mmap = Vec::new();
        let mut make_qmat = |rows: usize| -> QMat {
            let data_offset = mmap.len();
            for _ in 0..rows * ROW_BYTES {
                mmap.push(next_u8());
            }
            let nf: Vec<f32> = (0..rows * N_GROUPS)
                .map(|i| ((i as f32 * 0.23).sin()) * 0.2 + 0.05)
                .collect();
            let nf_tiled4 = QMat::tile_nf4(&nf, rows, N_GROUPS);
            QMat {
                rows,
                cols: STREAM_DIM,
                group_size: GROUP_SIZE,
                bits: 4,
                n_groups: N_GROUPS,
                row_bytes: ROW_BYTES,
                data_offset,
                table,
                nf,
                nf_tiled4,
                owned_indices: None,
            }
        };

        let mhc = MhcWeights {
            a_pre: vec![0.3, 0.5, 0.7],
            a_post: vec![0.4, 0.6, 0.8],
            a_res: vec![0.2, 0.35, 0.5],
            b_pre: (0..LAYERS * LANES).map(|i| (i as f32) * 0.05).collect(),
            b_post: (0..LAYERS * LANES).map(|i| -(i as f32) * 0.04).collect(),
            b_res: (0..LAYERS * LANES * LANES)
                .map(|i| ((i as f32 * 0.31).cos()) * 0.15)
                .collect(),
            phi_pre: make_qmat(LAYERS * LANES),
            phi_post: make_qmat(LAYERS * LANES),
            phi_res: make_qmat(LAYERS * LANES * LANES),
        };

        let batch = 3usize;
        let streams: Vec<Vec<f32>> = (0..batch)
            .map(|b| {
                (0..STREAM_DIM)
                    .map(|i| ((i + b * 17) as f32 * 0.13).sin())
                    .collect()
            })
            .collect();

        for layer in 0..LAYERS {
            let fused_phi = QMat::concat_row_slices(
                &mmap,
                &[
                    (&mhc.phi_pre, layer * LANES, LANES),
                    (&mhc.phi_post, layer * LANES, LANES),
                    (&mhc.phi_res, layer * LANES * LANES, LANES * LANES),
                ],
            )
            .expect("concat mHC slices");

            let mut quants = vec![QuantizedActivation::default(); batch];
            let mut nx = vec![0.0f32; STREAM_DIM];
            for (b, s) in streams.iter().enumerate() {
                rms_norm_unscaled(s, &mut nx);
                quants[b].set(&nx, fused_phi.group_size);
            }
            let mut raw_batch = vec![0.0f32; batch * 24];
            qmat_mat_serial(&mmap, &fused_phi, &quants, &mut raw_batch);

            for (b, s) in streams.iter().enumerate() {
                let mut u_ref = vec![0.0f32; D_MODEL];
                let mut u_fused = vec![0.0f32; D_MODEL];
                let mut u_batched = vec![0.0f32; D_MODEL];
                let mut q_tmp = QuantizedActivation::default();

                let step_ref = mhc_begin(
                    &mmap,
                    &mhc,
                    layer,
                    layer % LANES,
                    s,
                    D_MODEL,
                    &mut nx,
                    &mut q_tmp,
                    &mut u_ref,
                );
                let step_fused = mhc_begin_fused(
                    &mmap,
                    &mhc,
                    &fused_phi,
                    layer,
                    layer % LANES,
                    s,
                    D_MODEL,
                    &mut nx,
                    &mut q_tmp,
                    &mut u_fused,
                );
                let raw_b: &[f32; 24] = raw_batch[b * 24..(b + 1) * 24].try_into().unwrap();
                let step_batched = mhc_step_from_raw(
                    &mhc,
                    layer,
                    layer % LANES,
                    raw_b,
                    s,
                    D_MODEL,
                    &mut u_batched,
                );

                for i in 0..D_MODEL {
                    assert_eq!(u_fused[i].to_bits(), u_ref[i].to_bits());
                    assert_eq!(u_batched[i].to_bits(), u_ref[i].to_bits());
                }
                for i in 0..LANES {
                    assert_eq!(step_fused.h_pre[i].to_bits(), step_ref.h_pre[i].to_bits());
                    assert_eq!(step_batched.h_pre[i].to_bits(), step_ref.h_pre[i].to_bits());
                    assert_eq!(step_fused.h_post[i].to_bits(), step_ref.h_post[i].to_bits());
                    assert_eq!(
                        step_batched.h_post[i].to_bits(),
                        step_ref.h_post[i].to_bits()
                    );
                    for j in 0..LANES {
                        assert_eq!(
                            step_fused.h_res[i][j].to_bits(),
                            step_ref.h_res[i][j].to_bits()
                        );
                        assert_eq!(
                            step_batched.h_res[i][j].to_bits(),
                            step_ref.h_res[i][j].to_bits()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn qmat_mat_parallel_matches_serial_bit_exact() {
        let mut seed = 0x1234_5678u64;
        let mut next_u8 = || -> u8 {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) as u8
        };
        let rows = 128usize;
        let cols = 256usize;
        let group_size = 128usize;
        let bits = 4u8;
        let n_groups = cols.div_ceil(group_size);
        let row_bytes = (n_groups * group_size * usize::from(bits)) / 8;
        let mmap: Vec<u8> = (0..rows * row_bytes).map(|_| next_u8()).collect();
        let nf: Vec<f32> = (0..rows * n_groups)
            .map(|i| ((i as f32 * 0.17).sin()) * 0.25)
            .collect();
        let mut table = [0i8; 16];
        for (i, slot) in (0i16..).zip(table.iter_mut()) {
            *slot = (i * 15 - 112) as i8;
        }
        let nf_tiled4 = QMat::tile_nf4(&nf, rows, n_groups);
        let mat = QMat {
            rows,
            cols,
            bits,
            group_size,
            n_groups,
            row_bytes,
            data_offset: 0,
            nf,
            nf_tiled4,
            table,
            owned_indices: None,
        };

        for m in [1usize, 7, 16, 33, 64] {
            let acts: Vec<QuantizedActivation> = (0..m)
                .map(|i| {
                    let x: Vec<f32> = (0..cols)
                        .map(|c| ((i * 31 + c * 17) as f32 * 0.013).sin())
                        .collect();
                    let mut qa = QuantizedActivation::default();
                    qa.set(&x, group_size);
                    qa
                })
                .collect();

            let mut serial_out = vec![0.0f32; m * rows];
            let mut par_out = vec![0.0f32; m * rows];
            qmat_mat_serial(&mmap, &mat, &acts, &mut serial_out);
            qmat_mat(&mmap, &mat, &acts, &mut par_out);

            assert_eq!(
                par_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                serial_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "qmat_mat mismatch for m={m}"
            );
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn qmat_mat_exhaustive_rows_1_to_17_m_1_to_17_parity() {
        let mut rng = XorShift64::new(0x1550_4800_C024);
        let group_size = 128usize;
        let max_m = 17usize;
        let cols = if cfg!(miri) { 256usize } else { 512usize }; // multi-group K accumulation
        let row_list: &[usize] = if cfg!(miri) {
            &[1, 3, 4, 5, 9, 17]
        } else {
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
        };
        let m_list: &[usize] = if cfg!(miri) {
            &[1, 3, 4, 5, 9, 16, 17]
        } else {
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
        };

        let mut acts_owned = Vec::with_capacity(max_m);
        for _ in 0..max_m {
            let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
            let mut act = QuantizedActivation::default();
            act.set(&x, group_size);
            acts_owned.push(act);
        }

        for bits in [2u8, 4u8] {
            let mut table = [0i8; 16];
            for slot in &mut table {
                let mut v = rng.next_i8();
                if v == i8::MIN {
                    v = -127;
                }
                *slot = v;
            }

            for &rows in row_list {
                let mut mmap = Vec::new();
                let mat = make_test_qmat(&mut rng, &mut mmap, rows, cols, group_size, bits, table);

                // Compute scalar reference for all 17 activations once per (bits, rows).
                let all_refs: Vec<&QuantizedActivation> = acts_owned.iter().collect();
                let mut expected = vec![vec![0.0f32; rows]; max_m];
                {
                    let mut exp_slices: Vec<&mut [f32]> =
                        expected.iter_mut().map(Vec::as_mut_slice).collect();
                    qmat_mat_slice_scalar(&mmap, &mat, 0, rows, &all_refs, &mut exp_slices);
                }

                for &m in m_list {
                    let act_refs = &all_refs[..m];

                    let check_slices = |label: &str, got: &[Vec<f32>]| {
                        for mi in 0..m {
                            for r in 0..rows {
                                assert_eq!(
                                    got[mi][r].to_bits(),
                                    expected[mi][r].to_bits(),
                                    "{label} mismatch bits={bits} rows={rows} m={m} mi={mi} row={r}: got={}, expected={}",
                                    got[mi][r],
                                    expected[mi][r]
                                );
                            }
                        }
                    };

                    // 1. Public parallel `qmat_mat` (covers M=1..=17 including parallel threshold at M>=16)
                    let mut got_par = vec![0.0f32; m * rows];
                    qmat_mat(&mmap, &mat, &acts_owned[..m], &mut got_par);
                    for mi in 0..m {
                        for r in 0..rows {
                            assert_eq!(
                                got_par[mi * rows + r].to_bits(),
                                expected[mi][r].to_bits(),
                                "qmat_mat mismatch bits={bits} rows={rows} m={m} mi={mi} row={r}: got={}, expected={}",
                                got_par[mi * rows + r],
                                expected[mi][r]
                            );
                        }
                    }

                    // 2. Public serial `qmat_mat_serial` (chunks by 8 + 1..=7 tails)
                    let mut got_serial = vec![0.0f32; m * rows];
                    qmat_mat_serial(&mmap, &mat, &acts_owned[..m], &mut got_serial);
                    for mi in 0..m {
                        for r in 0..rows {
                            assert_eq!(
                                got_serial[mi * rows + r].to_bits(),
                                expected[mi][r].to_bits(),
                                "qmat_mat_serial mismatch bits={bits} rows={rows} m={m} mi={mi} row={r}: got={}, expected={}",
                                got_serial[mi * rows + r],
                                expected[mi][r]
                            );
                        }
                    }

                    // 3. Direct `qmat_mat_slice_serial` passing all M tokens at once
                    let mut got_slice = vec![vec![0.0f32; rows]; m];
                    let mut slices: Vec<&mut [f32]> =
                        got_slice.iter_mut().map(Vec::as_mut_slice).collect();
                    qmat_mat_slice_serial(&mmap, &mat, 0, rows, act_refs, &mut slices);
                    check_slices("qmat_mat_slice_serial", &got_slice);

                    // 4. Every available explicit SIMD backend on the host CPU
                    #[cfg(target_arch = "x86_64")]
                    {
                        if std::arch::is_x86_feature_detected!("sse4.1")
                            && std::arch::is_x86_feature_detected!("ssse3")
                        {
                            let mut got_sse = vec![vec![0.0f32; rows]; m];
                            let mut slices: Vec<&mut [f32]> =
                                got_sse.iter_mut().map(Vec::as_mut_slice).collect();
                            // SAFETY: Runtime check confirmed SSSE3+SSE4.1.
                            #[allow(unsafe_code)]
                            unsafe {
                                simd_x86::qmat_mat_slice_sse41(
                                    &mmap,
                                    &mat,
                                    0,
                                    rows,
                                    act_refs,
                                    &mut slices,
                                );
                            }
                            check_slices("SSE4.1", &got_sse);
                        }
                        if std::arch::is_x86_feature_detected!("avx2")
                            && std::arch::is_x86_feature_detected!("fma")
                        {
                            let mut got_avx = vec![vec![0.0f32; rows]; m];
                            let mut slices: Vec<&mut [f32]> =
                                got_avx.iter_mut().map(Vec::as_mut_slice).collect();
                            // SAFETY: Runtime check confirmed AVX2+FMA.
                            #[allow(unsafe_code)]
                            unsafe {
                                simd_x86::qmat_mat_slice_avx2_fma(
                                    &mmap,
                                    &mat,
                                    0,
                                    rows,
                                    act_refs,
                                    &mut slices,
                                );
                            }
                            check_slices("AVX2+FMA", &got_avx);
                        }
                    }

                    #[cfg(target_arch = "aarch64")]
                    {
                        if std::arch::is_aarch64_feature_detected!("neon") {
                            let mut got_neon = vec![vec![0.0f32; rows]; m];
                            let mut slices: Vec<&mut [f32]> =
                                got_neon.iter_mut().map(Vec::as_mut_slice).collect();
                            // SAFETY: Runtime check confirmed NEON.
                            #[allow(unsafe_code)]
                            unsafe {
                                simd_aarch64::qmat_mat_slice_neon(
                                    &mmap,
                                    &mat,
                                    0,
                                    rows,
                                    act_refs,
                                    &mut slices,
                                );
                            }
                            check_slices("NEON", &got_neon);
                        }
                        if std::arch::is_aarch64_feature_detected!("dotprod") {
                            let mut got_dp = vec![vec![0.0f32; rows]; m];
                            let mut slices: Vec<&mut [f32]> =
                                got_dp.iter_mut().map(Vec::as_mut_slice).collect();
                            // SAFETY: Runtime check confirmed dotprod.
                            #[allow(unsafe_code)]
                            unsafe {
                                simd_aarch64::qmat_mat_slice_dotprod(
                                    &mmap,
                                    &mat,
                                    0,
                                    rows,
                                    act_refs,
                                    &mut slices,
                                );
                            }
                            check_slices("dotprod", &got_dp);
                        }
                    }
                }
            }
        }
    }

    fn make_test_qmat(
        rng: &mut XorShift64,
        mmap: &mut Vec<u8>,
        rows: usize,
        cols: usize,
        group_size: usize,
        bits: u8,
        table: [i8; 16],
    ) -> QMat {
        let n_groups = cols.div_ceil(group_size);
        let row_bytes = (n_groups * group_size * usize::from(bits)) / 8;
        let data_offset = mmap.len();
        for _ in 0..rows * row_bytes {
            mmap.push(rng.next_u8());
        }
        let nf: Vec<f32> = (0..rows * n_groups)
            .map(|_| rng.next_f32() * 0.25)
            .collect();
        let nf_tiled4 = QMat::tile_nf4(&nf, rows, n_groups);
        QMat {
            rows,
            cols,
            group_size,
            bits,
            n_groups,
            row_bytes,
            data_offset,
            table,
            nf,
            nf_tiled4,
            owned_indices: None,
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn qmat_concat_rows_and_slices_bit_exact() {
        let mut rng = XorShift64::new(0xC0CA_7158_FACE);
        let group_size = 128usize;
        let cols = if cfg!(miri) { 256usize } else { 768usize };

        for bits in [2u8, 4u8] {
            let mut table = [0i8; 16];
            for slot in &mut table {
                let mut v = rng.next_i8();
                if v == i8::MIN {
                    v = -127;
                }
                *slot = v;
            }

            // 1. Non-contiguous matrices with non-multiple-of-4 row counts (5 + 3 + 7 = 15)
            //    and Needle-like fused projection sizes (768 + 96 + 96 + 608 = 1568).
            let row_spec_sets: &[&[usize]] = if cfg!(miri) {
                &[&[5usize, 3, 7], &[32usize, 16, 16, 21]]
            } else {
                &[&[5usize, 3, 7], &[768usize, 96, 96, 608]]
            };
            for &row_specs in row_spec_sets {
                let mut mmap = Vec::new();
                let mut mats = Vec::new();
                for &r in row_specs {
                    // Insert gap bytes so matrices are non-contiguous in mmap.
                    mmap.extend_from_slice(&[0xAA, 0x55, 0xFF]);
                    mats.push(make_test_qmat(
                        &mut rng, &mut mmap, r, cols, group_size, bits, table,
                    ));
                }
                let mat_refs: Vec<&QMat> = mats.iter().collect();
                let fused = QMat::concat_rows(&mmap, &mat_refs).expect("concat_rows succeeds");
                assert!(fused.owned_indices.is_some());
                let total_rows: usize = row_specs.iter().sum();
                assert_eq!(fused.rows, total_rows);
                assert_eq!(fused.cols, cols);

                // Verify qmat_vec bit-exact equivalence.
                let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
                let mut act = QuantizedActivation::default();
                act.set(&x, group_size);

                let mut fused_out = vec![0.0f32; total_rows];
                qmat_vec(&mmap, &fused, &act, &mut fused_out);

                let mut expected_out = Vec::with_capacity(total_rows);
                for m in &mats {
                    let mut part = vec![0.0f32; m.rows];
                    qmat_vec(&mmap, m, &act, &mut part);
                    expected_out.extend_from_slice(&part);
                }
                assert_eq!(
                    fused_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    expected_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "qmat_vec concat_rows mismatch bits={bits} rows={total_rows}"
                );

                // Verify qmat_mat bit-exact equivalence across 5 frames.
                let frames = 5usize;
                let acts: Vec<QuantizedActivation> = (0..frames)
                    .map(|_| {
                        let xf: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
                        let mut qa = QuantizedActivation::default();
                        qa.set(&xf, group_size);
                        qa
                    })
                    .collect();
                let mut fused_mat_out = vec![0.0f32; frames * total_rows];
                qmat_mat(&mmap, &fused, &acts, &mut fused_mat_out);

                let mut part_outs: Vec<Vec<f32>> = mats
                    .iter()
                    .map(|m| {
                        let mut buf = vec![0.0f32; frames * m.rows];
                        qmat_mat(&mmap, m, &acts, &mut buf);
                        buf
                    })
                    .collect();
                for f in 0..frames {
                    let mut offset = 0usize;
                    for (mi, m) in mats.iter().enumerate() {
                        let got = &fused_mat_out[f * total_rows + offset..][..m.rows];
                        let exp = &part_outs[mi][f * m.rows..][..m.rows];
                        assert_eq!(
                            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            exp.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            "qmat_mat concat_rows mismatch bits={bits} frame={f} part={mi}"
                        );
                        offset += m.rows;
                    }
                }
                part_outs.clear();
            }

            // 2. Contiguous mmap fast-path stays zero-copy (owned_indices == None).
            let mut contig_mmap = Vec::new();
            let a = make_test_qmat(&mut rng, &mut contig_mmap, 8, cols, group_size, bits, table);
            let b = make_test_qmat(
                &mut rng,
                &mut contig_mmap,
                12,
                cols,
                group_size,
                bits,
                table,
            );
            let contig_fused =
                QMat::concat_rows(&contig_mmap, &[&a, &b]).expect("contiguous concat_rows");
            assert!(contig_fused.owned_indices.is_none());
            assert_eq!(contig_fused.data_offset, a.data_offset);

            // 3. slice_rows and concat_row_slices (mHC-style stacked layer slices).
            let mut mhc_mmap = Vec::new();
            let phi_pre =
                make_test_qmat(&mut rng, &mut mhc_mmap, 16, cols, group_size, bits, table);
            mhc_mmap.push(0x99); // gap
            let phi_post =
                make_test_qmat(&mut rng, &mut mhc_mmap, 16, cols, group_size, bits, table);
            mhc_mmap.push(0x77); // gap
            let phi_res =
                make_test_qmat(&mut rng, &mut mhc_mmap, 64, cols, group_size, bits, table);

            let layer = 2usize;
            let sliced_fused = QMat::concat_row_slices(
                &mhc_mmap,
                &[
                    (&phi_pre, layer * 4, 4),
                    (&phi_post, layer * 4, 4),
                    (&phi_res, layer * 16, 16),
                ],
            )
            .expect("concat_row_slices succeeds");
            assert_eq!(sliced_fused.rows, 24);

            let s_pre = phi_pre.slice_rows(layer * 4, 4).expect("slice phi_pre");
            let s_post = phi_post.slice_rows(layer * 4, 4).expect("slice phi_post");
            let s_res = phi_res.slice_rows(layer * 16, 16).expect("slice phi_res");
            let via_slices =
                QMat::concat_rows(&mhc_mmap, &[&s_pre, &s_post, &s_res]).expect("concat slices");

            let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
            let mut act = QuantizedActivation::default();
            act.set(&x, group_size);

            let mut out_a = [0.0f32; 24];
            let mut out_b = [0.0f32; 24];
            let mut out_ref = [0.0f32; 24];
            qmat_vec(&mhc_mmap, &sliced_fused, &act, &mut out_a);
            qmat_vec(&mhc_mmap, &via_slices, &act, &mut out_b);
            qmat_vec_slice(&mhc_mmap, &phi_pre, layer * 4, 4, &act, &mut out_ref[0..4]);
            qmat_vec_slice(&mhc_mmap, &phi_post, layer * 4, 4, &act, &mut out_ref[4..8]);
            qmat_vec_slice(
                &mhc_mmap,
                &phi_res,
                layer * 16,
                16,
                &act,
                &mut out_ref[8..24],
            );

            assert_eq!(
                out_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                out_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            );
            assert_eq!(
                out_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                out_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            );
        }
    }

    #[test]
    fn qmat_concat_rows_error_cases() {
        let mut rng = XorShift64::new(0xE440_1580);
        let mut mmap = Vec::new();
        let table_a = [1i8; 16];
        let table_b = [2i8; 16];

        let m_base = make_test_qmat(&mut rng, &mut mmap, 8, 256, 128, 4, table_a);
        let m_diff_cols = make_test_qmat(&mut rng, &mut mmap, 8, 512, 128, 4, table_a);
        let m_diff_bits = make_test_qmat(&mut rng, &mut mmap, 8, 256, 128, 2, table_a);
        let m_diff_group = make_test_qmat(&mut rng, &mut mmap, 8, 256, 64, 4, table_a);
        let m_diff_table = make_test_qmat(&mut rng, &mut mmap, 8, 256, 128, 4, table_b);

        // Empty inputs
        assert!(QMat::concat_rows(&mmap, &[]).is_err());
        assert!(QMat::concat_row_slices(&mmap, &[]).is_err());

        // Metadata mismatches
        assert!(QMat::concat_rows(&mmap, &[&m_base, &m_diff_cols]).is_err());
        assert!(QMat::concat_rows(&mmap, &[&m_base, &m_diff_bits]).is_err());
        assert!(QMat::concat_rows(&mmap, &[&m_base, &m_diff_group]).is_err());
        assert!(QMat::concat_rows(&mmap, &[&m_base, &m_diff_table]).is_err());

        // Out-of-bounds row slice
        assert!(m_base.slice_rows(6, 4).is_err());
        assert!(QMat::concat_row_slices(&mmap, &[(&m_base, 6, 4)]).is_err());

        // Truncated mmap
        assert!(QMat::concat_rows(&mmap[..4], &[&m_base]).is_err());
    }

    #[test]
    fn qmat_vec_sharding_plan_per_backend() {
        // Edge/narrower backends shard 768x768, 1536x768, 1568x768 across all 4 cores
        // on 4-core CPUs, while keeping tiny projections serial.
        let mut edge_backends = vec![QMatBackend::Scalar];
        #[cfg(target_arch = "x86_64")]
        edge_backends.push(QMatBackend::Sse41);
        #[cfg(target_arch = "aarch64")]
        {
            edge_backends.push(QMatBackend::Neon);
            edge_backends.push(QMatBackend::Dotprod);
        }

        for b in edge_backends {
            assert_eq!(b.vec_target_shards(24, 3072, 4), 1);
            assert_eq!(b.vec_target_shards(96, 768, 4), 1);
            assert_eq!(b.vec_target_shards(128, 512, 4), 1);
            assert_eq!(b.vec_target_shards(768, 640, 4), 4);
            assert_eq!(b.vec_target_shards(768, 768, 4), 4);
            assert_eq!(b.vec_target_shards(1536, 768, 4), 4);
            assert_eq!(b.vec_target_shards(1568, 768, 4), 4);
            assert_eq!(b.vec_target_shards(768, 640, 2), 2);
            assert_eq!(b.vec_target_shards(768, 768, 2), 2);
            assert_eq!(b.vec_target_shards(1568, 768, 2), 2);
            assert_eq!(b.vec_target_shards(768, 768, 1), 1);
            assert_eq!(b.vec_target_shards(8192, 768, 16), VEC_MAX_SHARDS);
        }

        // Wide-SIMD AVX2+FMA keeps sub-30 us projections (including fused 1536x768
        // and 1568x768) serial on many-core CPUs so Rayon wakeup never exceeds
        // microkernel execution, while sharding LM heads 5–8 way.
        #[cfg(target_arch = "x86_64")]
        {
            let avx = QMatBackend::Avx2Fma;
            assert_eq!(avx.vec_target_shards(24, 3072, 16), 1);
            assert_eq!(avx.vec_target_shards(512, 512, 16), 1);
            assert_eq!(avx.vec_target_shards(768, 640, 16), 1);
            assert_eq!(avx.vec_target_shards(768, 768, 16), 1);
            assert_eq!(avx.vec_target_shards(1024, 512, 16), 1);
            assert_eq!(avx.vec_target_shards(1536, 768, 16), 1);
            assert_eq!(avx.vec_target_shards(1568, 768, 16), 1);
            assert_eq!(avx.vec_target_shards(8192, 512, 16), 5);
            assert_eq!(avx.vec_target_shards(8192, 768, 16), 8);
        }
    }

    #[test]
    fn qmat_vec_sharded_bit_exact_across_row_counts() {
        let mut rng = XorShift64::new(0x54A4_D158_BEEF);
        let group_size = 128usize;
        let cols = if cfg!(miri) { 256usize } else { 768usize };
        let backend = QMatBackend::detect();

        let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
        let mut act = QuantizedActivation::default();
        act.set(&x, group_size);

        let row_counts: &[usize] = if cfg!(miri) {
            &[24, 65, 128]
        } else {
            &[24, 96, 128, 576, 768, 1536, 1568, 8192]
        };
        let shard_counts: &[usize] = if cfg!(miri) {
            &[2, 3, 4]
        } else {
            &[2, 3, 4, 8]
        };

        for bits in [2u8, 4u8] {
            let mut table = [0i8; 16];
            for slot in &mut table {
                let mut v = rng.next_i8();
                if v == i8::MIN {
                    v = -127;
                }
                *slot = v;
            }

            for &rows in row_counts {
                let mut mmap = Vec::new();
                let mat = make_test_qmat(&mut rng, &mut mmap, rows, cols, group_size, bits, table);

                let mut serial_out = vec![0.0f32; rows];
                qmat_vec_serial(&mmap, &mat, &act, &mut serial_out);

                let mut par_out = vec![0.0f32; rows];
                qmat_vec(&mmap, &mat, &act, &mut par_out);
                assert_eq!(
                    par_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    serial_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "qmat_vec mismatch bits={bits} rows={rows}"
                );

                // Exercise recursive rayon::join sharding explicitly across 2, 3, 4, 8 shards
                // regardless of host backend threshold, including unaligned row_start.
                for &shards in shard_counts {
                    let mut sharded_out = vec![0.0f32; rows];
                    run_vec_slice_parallel(
                        backend,
                        &mmap,
                        &mat,
                        0,
                        rows,
                        &act,
                        &mut sharded_out,
                        shards,
                    );
                    assert_eq!(
                        sharded_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        serial_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "run_vec_slice_parallel mismatch bits={bits} rows={rows} shards={shards}"
                    );

                    if rows > 13 {
                        let r_start = 5usize;
                        let r_count = rows - 8;
                        let mut slice_sharded = vec![0.0f32; r_count];
                        run_vec_slice_parallel(
                            backend,
                            &mmap,
                            &mat,
                            r_start,
                            r_count,
                            &act,
                            &mut slice_sharded,
                            shards,
                        );
                        assert_eq!(
                            slice_sharded
                                .iter()
                                .map(|v| v.to_bits())
                                .collect::<Vec<_>>(),
                            serial_out[r_start..r_start + r_count]
                                .iter()
                                .map(|v| v.to_bits())
                                .collect::<Vec<_>>(),
                            "unaligned run_vec_slice_parallel mismatch bits={bits} rows={rows} shards={shards}"
                        );
                    }
                }
            }
        }
    }

    /// Reference pre-fold `qmat_row_float` (unpack `* nf`, then `fwht_scalar`, then `* inv_sqrt_g`)
    /// used to verify folded-scale ULP parity.
    fn qmat_row_float_unfolded_ref(mmap: &[u8], mat: &QMat, row: usize, out: &mut [f32]) {
        let g = mat.group_size;
        let n_g = mat.n_groups;
        let group_bytes = (g * usize::from(mat.bits)) / 8;
        let row_idx = mat.row_indices(mmap, row);
        let row_nf = &mat.nf[row * n_g..(row + 1) * n_g];
        let inv_sqrt_g = 1.0 / (g as f32).sqrt();
        let mut buf = [0.0f32; 128];

        for gi in 0..n_g {
            let nf = row_nf[gi];
            let packed = &row_idx[gi * group_bytes..(gi + 1) * group_bytes];
            match mat.bits {
                2 => {
                    for (bi, &b) in packed.iter().enumerate() {
                        let base = bi * 4;
                        buf[base] = f32::from(mat.table[(b & 3) as usize]) * nf;
                        buf[base + 1] = f32::from(mat.table[((b >> 2) & 3) as usize]) * nf;
                        buf[base + 2] = f32::from(mat.table[((b >> 4) & 3) as usize]) * nf;
                        buf[base + 3] = f32::from(mat.table[((b >> 6) & 3) as usize]) * nf;
                    }
                }
                4 => {
                    for (bi, &b) in packed.iter().enumerate() {
                        let base = bi * 2;
                        buf[base] = f32::from(mat.table[(b & 0x0F) as usize]) * nf;
                        buf[base + 1] = f32::from(mat.table[((b >> 4) & 0x0F) as usize]) * nf;
                    }
                }
                other => unreachable!("unsupported CQ bit width {other}"),
            }
            fwht_scalar(&mut buf[..g]);
            let dst_start = gi * g;
            let copy_len = (mat.cols - dst_start).min(g);
            for k in 0..copy_len {
                out[dst_start + k] = buf[k] * inv_sqrt_g;
            }
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn qmat_row_float_simd_bit_and_ulp_parity() {
        let mut rng = XorShift64::new(0x0157_40AF_C0DE);
        let sentinel = f32::from_bits(0x7FC0_1234);

        let cases: &[(u8, usize, usize, usize)] = &[
            (2, 4, 16, 16),
            (2, 4, 32, 32),
            (2, 4, 64, 64),
            (2, 4, 128, 128),
            (2, 4, 512, 128),
            (2, 4, 768, 128),
            (2, 4, 13, 16),
            (2, 4, 129, 128),
            (2, 4, 300, 128),
            (2, 4, 576, 128),
            (4, 4, 16, 16),
            (4, 4, 32, 32),
            (4, 4, 64, 64),
            (4, 4, 128, 128),
            (4, 4, 512, 128),
            (4, 4, 768, 128),
            (4, 4, 13, 16),
            (4, 4, 129, 128),
            (4, 4, 300, 128),
            (4, 4, 576, 128),
        ];

        for &(bits, rows, cols, group_size) in cases {
            let mut table = [0i8; 16];
            for slot in &mut table {
                *slot = rng.next_i8();
            }
            let mut mmap = Vec::new();
            let mat = make_test_qmat(&mut rng, &mut mmap, rows, cols, group_size, bits, table);

            for row in 0..rows {
                let mut ref_unfolded = vec![0.0f32; cols];
                qmat_row_float_unfolded_ref(&mmap, &mat, row, &mut ref_unfolded);

                let mut scalar_out = vec![sentinel; cols + 7];
                qmat_row_float_scalar(&mmap, &mat, row, &mut scalar_out);
                assert!(
                    scalar_out[cols..]
                        .iter()
                        .all(|v| v.to_bits() == sentinel.to_bits()),
                    "scalar overwrote past cols={cols} (bits={bits}, g={group_size})"
                );

                // Verify folded-scale scalar matches unfolded reference within tight tolerance
                // (and is bit-exact when inv_sqrt_g is an exact power of 2, i.e., g=16 or g=64).
                // For non-power-of-2 inv_sqrt_g (g=32, 128), rounding 128 terms before FWHT
                // cancellation is bounded by O(g * max_abs_term * f32::EPSILON) (~1e-4).
                let exact_pow2_inv_sqrt = group_size == 16 || group_size == 64;
                for (i, (&got, &exp)) in scalar_out[..cols]
                    .iter()
                    .zip(ref_unfolded.iter())
                    .enumerate()
                {
                    if exact_pow2_inv_sqrt {
                        assert_eq!(
                            got.to_bits(),
                            exp.to_bits(),
                            "folded scalar not bit-exact for power-of-2 inv_sqrt_g (bits={bits}, cols={cols}, g={group_size}, row={row}, idx={i}): got={got}, exp={exp}"
                        );
                    } else {
                        let diff = (got - exp).abs();
                        let scale_bound = exp.abs().max(1.0) * 1e-4;
                        assert!(
                            diff <= scale_bound,
                            "folded scalar drift too large (bits={bits}, cols={cols}, g={group_size}, row={row}, idx={i}): got={got}, exp={exp}, diff={diff}"
                        );
                    }
                }

                // Active runtime dispatch must be bit-exact with scalar.
                let mut active_out = vec![sentinel; cols + 7];
                qmat_row_float(&mmap, &mat, row, &mut active_out);
                assert_eq!(
                    active_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    scalar_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "active qmat_row_float mismatch (bits={bits}, cols={cols}, g={group_size}, row={row})"
                );

                #[cfg(target_arch = "x86_64")]
                {
                    if std::arch::is_x86_feature_detected!("sse4.1")
                        && std::arch::is_x86_feature_detected!("ssse3")
                    {
                        let mut sse_out = vec![sentinel; cols + 7];
                        // SAFETY: Feature detected above.
                        #[allow(unsafe_code)]
                        unsafe {
                            simd_x86::qmat_row_float_sse41(&mmap, &mat, row, &mut sse_out);
                        }
                        assert_eq!(
                            sse_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            scalar_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            "SSE4.1 qmat_row_float mismatch (bits={bits}, cols={cols}, g={group_size}, row={row})"
                        );
                    }
                    if std::arch::is_x86_feature_detected!("avx2") {
                        let mut avx_out = vec![sentinel; cols + 7];
                        // SAFETY: Feature detected above.
                        #[allow(unsafe_code)]
                        unsafe {
                            simd_x86::qmat_row_float_avx2(&mmap, &mat, row, &mut avx_out);
                        }
                        assert_eq!(
                            avx_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            scalar_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            "AVX2 qmat_row_float mismatch (bits={bits}, cols={cols}, g={group_size}, row={row})"
                        );
                    }
                }

                #[cfg(target_arch = "aarch64")]
                {
                    if std::arch::is_aarch64_feature_detected!("neon") {
                        let mut neon_out = vec![sentinel; cols + 7];
                        // SAFETY: Feature detected above.
                        #[allow(unsafe_code)]
                        unsafe {
                            simd_aarch64::qmat_row_float_neon(&mmap, &mat, row, &mut neon_out);
                        }
                        assert_eq!(
                            neon_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            scalar_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            "NEON qmat_row_float mismatch (bits={bits}, cols={cols}, g={group_size}, row={row})"
                        );
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn qmat_mat_sse41_exhaustive_rows_1_to_17_m_1_to_17_bit_exact() {
        if !(std::arch::is_x86_feature_detected!("sse4.1")
            && std::arch::is_x86_feature_detected!("ssse3"))
        {
            return;
        }
        let mut rng = XorShift64::new(0x55E4_1155_C0DE);
        let cols = if cfg!(miri) { 256usize } else { 512usize }; // multi-group of 128
        let group_size = 128usize;
        let n_groups = cols / group_size;
        let max_m = 17usize;
        let row_list: &[usize] = if cfg!(miri) {
            &[1, 3, 4, 5, 9, 17]
        } else {
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
        };
        let m_list: &[usize] = if cfg!(miri) {
            &[1, 3, 4, 5, 9, 17]
        } else {
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
        };

        let mut acts_owned = Vec::with_capacity(max_m);
        for _ in 0..max_m {
            let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
            let mut act = QuantizedActivation::default();
            act.set(&x, group_size);
            acts_owned.push(act);
        }

        for bits in [2u8, 4u8] {
            let row_bytes = (n_groups * group_size * usize::from(bits)) / 8;
            let mut table = [0i8; 16];
            for slot in &mut table {
                let mut v = rng.next_i8();
                if v == i8::MIN {
                    v = -127;
                }
                *slot = v;
            }

            for &rows in row_list {
                let mmap: Vec<u8> = (0..rows * row_bytes).map(|_| rng.next_u8()).collect();
                let nf: Vec<f32> = (0..rows * n_groups)
                    .map(|_| rng.next_f32() * 0.25)
                    .collect();
                let nf_tiled4 = QMat::tile_nf4(&nf, rows, n_groups);
                let mat = QMat {
                    rows,
                    cols,
                    bits,
                    group_size,
                    n_groups,
                    row_bytes,
                    data_offset: 0,
                    nf,
                    nf_tiled4,
                    table,
                    owned_indices: None,
                };

                // Exercise both row_start == 0 and non-4-aligned row_start (when rows > 1).
                let row_start = usize::from(rows > 1) * (rows % 4);
                let row_count = rows - row_start;

                let mut expected = vec![vec![0.0f32; row_count]; max_m];
                for mi in 0..max_m {
                    qmat_vec_slice_scalar(
                        &mmap,
                        &mat,
                        row_start,
                        row_count,
                        &acts_owned[mi],
                        &mut expected[mi],
                    );
                }

                for &m in m_list {
                    let act_refs: Vec<&QuantizedActivation> = acts_owned[..m].iter().collect();
                    let mut got = vec![vec![0.0f32; row_count]; m];
                    let mut slices: Vec<&mut [f32]> =
                        got.iter_mut().map(Vec::as_mut_slice).collect();
                    // SAFETY: Runtime check above confirmed SSSE3+SSE4.1.
                    #[allow(unsafe_code)]
                    unsafe {
                        simd_x86::qmat_mat_slice_sse41(
                            &mmap,
                            &mat,
                            row_start,
                            row_count,
                            &act_refs,
                            &mut slices,
                        );
                    }
                    for mi in 0..m {
                        for r in 0..row_count {
                            assert_eq!(
                                got[mi][r].to_bits(),
                                expected[mi][r].to_bits(),
                                "SSE4.1 qmat_mat mismatch bits={bits} rows={rows} start={row_start} count={row_count} m={m} mi={mi} r={r}: got={}, expected={}",
                                got[mi][r],
                                expected[mi][r]
                            );
                        }
                    }
                }
            }

            // Also verify fallback when `nf_tiled4` is empty.
            let rows = 9usize;
            let mmap: Vec<u8> = (0..rows * row_bytes).map(|_| rng.next_u8()).collect();
            let nf: Vec<f32> = (0..rows * n_groups)
                .map(|_| rng.next_f32() * 0.25)
                .collect();
            let mat = QMat {
                rows,
                cols,
                bits,
                group_size,
                n_groups,
                row_bytes,
                data_offset: 0,
                nf,
                nf_tiled4: Vec::new(),
                table,
                owned_indices: None,
            };
            let act_refs: Vec<&QuantizedActivation> = acts_owned[..8].iter().collect();
            let mut got = vec![vec![0.0f32; rows]; 8];
            let mut slices: Vec<&mut [f32]> = got.iter_mut().map(Vec::as_mut_slice).collect();
            // SAFETY: Runtime check above confirmed SSSE3+SSE4.1.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::qmat_mat_slice_sse41(&mmap, &mat, 0, rows, &act_refs, &mut slices);
            }
            for mi in 0..8 {
                let mut expected = vec![0.0f32; rows];
                qmat_vec_slice_scalar(&mmap, &mat, 0, rows, &acts_owned[mi], &mut expected);
                for r in 0..rows {
                    assert_eq!(
                        got[mi][r].to_bits(),
                        expected[r].to_bits(),
                        "SSE4.1 untiled fallback mismatch bits={bits} mi={mi} r={r}"
                    );
                }
            }
        }
    }

    #[test]
    fn qmat_mat_2d_sharding_bit_exact_parity() {
        let mut rng = XorShift64::new(0x1610_2D54_A2D1);
        let group_size = 128usize;

        // Shapes covering Needle 3 projections + edge/non-aligned row counts:
        // (rows, cols): tiny mhc_proj (24x3072), boundary (64x512), odd non-16-aligned (77x512),
        // out_proj (768x640), engram_kv_proj (1536x768), qkvg_proj (1728x768).
        let shapes: &[(usize, usize)] = if cfg!(miri) {
            &[(24, 256), (64, 256), (77, 256)]
        } else {
            &[
                (24usize, 3072usize),
                (64, 512),
                (77, 512),
                (768, 640),
                (1536, 768),
                (1728, 768),
            ]
        };
        let batch_sizes: Vec<usize> = if cfg!(miri) {
            vec![1, 4, 5, 16, 17]
        } else {
            let mut v: Vec<usize> = (1..=33).collect();
            v.push(64);
            v.push(65);
            v
        };

        for bits in [2u8, 4u8] {
            let mut table = [0i8; 16];
            for slot in &mut table {
                let mut v = rng.next_i8();
                if v == i8::MIN {
                    v = -127;
                }
                *slot = v;
            }

            for &(rows, cols) in shapes {
                let mut mmap = Vec::new();
                let mat = make_test_qmat(&mut rng, &mut mmap, rows, cols, group_size, bits, table);

                let max_m = *batch_sizes.iter().max().unwrap();
                let acts: Vec<QuantizedActivation> = (0..max_m)
                    .map(|_| {
                        let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
                        let mut qa = QuantizedActivation::default();
                        qa.set(&x, group_size);
                        qa
                    })
                    .collect();

                let mut serial_full = vec![0.0f32; max_m * rows];
                qmat_mat_serial(&mmap, &mat, &acts, &mut serial_full);

                for &m in &batch_sizes {
                    let mut par_out = vec![f32::NAN; m * rows];
                    qmat_mat(&mmap, &mat, &acts[..m], &mut par_out);

                    for i in 0..m * rows {
                        assert_eq!(
                            par_out[i].to_bits(),
                            serial_full[i].to_bits(),
                            "qmat_mat 2D parity mismatch bits={bits} rows={rows} cols={cols} m={m} idx={i}: got={}, expected={}",
                            par_out[i],
                            serial_full[i]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn qmat_mat_2d_sharding_explicit_thread_counts() {
        let mut rng = XorShift64::new(0x1610_742E_AD55);
        let group_size = 128usize;
        let shapes: &[(usize, usize)] = if cfg!(miri) {
            &[(24, 256), (77, 256)]
        } else {
            &[(24usize, 3072usize), (77, 640), (768, 640), (1728, 768)]
        };
        let batch_sizes: &[usize] = if cfg!(miri) {
            &[1, 4, 9, 17]
        } else {
            &[1usize, 2, 4, 7, 8, 9, 12, 17, 18, 24, 31, 32, 33, 64, 65]
        };
        let thread_counts: &[usize] = if cfg!(miri) { &[1, 4] } else { &[1, 4, 8, 16] };

        let mut table = [0i8; 16];
        for (i, slot) in (0i16..).zip(table.iter_mut()) {
            *slot = (i * 15 - 112) as i8;
        }

        for &(rows, cols) in shapes {
            let mut mmap = Vec::new();
            let mat = make_test_qmat(&mut rng, &mut mmap, rows, cols, group_size, 4, table);
            let max_m = *batch_sizes.iter().max().unwrap();
            let acts: Vec<QuantizedActivation> = (0..max_m)
                .map(|_| {
                    let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
                    let mut qa = QuantizedActivation::default();
                    qa.set(&x, group_size);
                    qa
                })
                .collect();

            let mut serial_full = vec![0.0f32; max_m * rows];
            qmat_mat_serial(&mmap, &mat, &acts, &mut serial_full);

            for &threads in thread_counts {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("failed to build rayon test pool");
                pool.install(|| {
                    for &m in batch_sizes {
                        let mut par_out = vec![f32::NAN; m * rows];
                        qmat_mat(&mmap, &mat, &acts[..m], &mut par_out);
                        for i in 0..m * rows {
                            assert_eq!(
                                par_out[i].to_bits(),
                                serial_full[i].to_bits(),
                                "qmat_mat mismatch threads={threads} rows={rows} cols={cols} m={m} idx={i}"
                            );
                        }
                    }
                });
            }
        }
    }

    #[test]
    fn qmat_mat_row_shard_alignment_and_planner() {
        fn collect_tiles(
            row_start: usize,
            row_count: usize,
            shards: usize,
            out: &mut Vec<(usize, usize)>,
        ) {
            assert_eq!(
                row_start % MAT_ROW_TILE_ALIGN,
                0,
                "unaligned tile start {row_start}"
            );
            if shards <= 1 || row_count < MAT_ROW_TILE_ALIGN * 2 {
                out.push((row_start, row_count));
                return;
            }
            let left_shards = shards / 2;
            let right_shards = shards - left_shards;
            let mid = mat_aligned_split_mid(row_start, row_count, left_shards, shards);
            assert_eq!(mid % MAT_ROW_TILE_ALIGN, 0, "unaligned split mid {mid}");
            assert!(mid >= row_start + MAT_ROW_TILE_ALIGN);
            assert!(row_start + row_count - mid >= MAT_ROW_TILE_ALIGN);
            collect_tiles(row_start, mid - row_start, left_shards, out);
            collect_tiles(mid, row_start + row_count - mid, right_shards, out);
        }

        assert_eq!(gcd_usize(4, 1), 1);
        assert_eq!(gcd_usize(4, 2), 2);
        assert_eq!(gcd_usize(4, 3), 1);
        assert_eq!(gcd_usize(16, 2), 2);
        assert_eq!(gcd_usize(16, 8), 8);

        // Verify tiny-row mats (`mhc_proj` = 24 rows) never split rows on any backend.
        let backend = QMatBackend::detect();
        assert_eq!(backend.mat_target_row_shards(8, 24, 3072, 16), 1);
        assert_eq!(backend.mat_target_row_shards(4, 24, 3072, 4), 1);

        // Verify Needle projections (`out_proj` 768x640, `qkvg_proj` 1728x768) saturate
        // 4 cores on Edge/Scalar and 16 cores (2x8 for m=18, 1x16 for m=8) on Wide SIMD.
        assert_eq!(QMatBackend::Scalar.mat_target_row_shards(8, 768, 640, 2), 2);
        assert_eq!(QMatBackend::Scalar.mat_target_row_shards(2, 768, 640, 4), 4);
        assert_eq!(
            QMatBackend::Scalar.mat_target_row_shards(4, 1728, 768, 4),
            4
        );
        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(
                QMatBackend::Avx2Fma.mat_target_row_shards(8, 768, 640, 8),
                8
            );
            assert_eq!(
                QMatBackend::Avx2Fma.mat_target_row_shards(8, 1728, 768, 16),
                16
            );
            assert_eq!(QMatBackend::Sse41.mat_target_row_shards(2, 768, 640, 4), 4);
        }

        // Verify every recursive split boundary is strictly 16-row aligned and covers [0, rows).
        for rows in [64usize, 65, 77, 95, 96, 128, 768, 1536, 1728] {
            for shards in [2usize, 3, 4, 5, 7, 8, 16] {
                let mut tiles = Vec::new();
                collect_tiles(0, rows, shards, &mut tiles);
                let mut cursor = 0usize;
                for (start, count) in tiles {
                    assert_eq!(start, cursor);
                    assert!(count > 0);
                    cursor += count;
                }
                assert_eq!(cursor, rows);
            }
        }
    }
}
