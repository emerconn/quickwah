//! Core numerical kernels for Cactus Whistle inference.
//!
//! Includes runtime-dispatched SIMD implementations for `x86_64` (`avx2+fma`,
//! `sse4.1`) and `aarch64` (`neon+dotprod`, `neon`), with exact scalar
//! reference fallbacks.

use rayon::prelude::*;

use crate::cact::{HadaMlpWeights, MhcWeights, QMat};

/// Minimum number of output rows to parallelize `qmat_vec_slice` with rayon.
/// Matrices with `rows <= 1024` (e.g. `512x512` and `1024x512` projections) run in
/// tens of microseconds under SIMD, where rayon fork-join overhead dominates;
/// large projections such as the `8192x512` LM head benefit strongly from rayon.
const PARALLEL_ROW_THRESHOLD: usize = 2048;
/// Number of output rows per rayon work chunk.
/// Sized so the `8192x512` LM head splits into at most 8 chunks, preventing
/// cross-CCX/CCD oversubscription on high-core-count CPUs.
const PARALLEL_ROW_CHUNK: usize = 1024;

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

/// Active SIMD/scalar backend selected once per `qmat_vec_slice` call.
#[derive(Clone, Copy)]
enum QMatBackend {
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Sse41,
    #[cfg(target_arch = "aarch64")]
    Dotprod,
    #[cfg(target_arch = "aarch64")]
    Neon,
    Scalar,
}

impl QMatBackend {
    #[inline]
    fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                return Self::Avx2;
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
            Self::Avx2 => {
                // SAFETY: `Self::Avx2` is only constructed after runtime AVX2 detection.
                #[allow(unsafe_code)]
                unsafe {
                    simd_x86::qmat_vec_slice_avx2(mmap, mat, row_start, row_count, act, out);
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
    if row_count >= PARALLEL_ROW_THRESHOLD {
        out[..row_count]
            .par_chunks_mut(PARALLEL_ROW_CHUNK)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let r_start = row_start + chunk_idx * PARALLEL_ROW_CHUNK;
                backend.run_slice(mmap, mat, r_start, out_chunk.len(), act, out_chunk);
            });
    } else {
        backend.run_slice(mmap, mat, row_start, row_count, act, out);
    }
}

/// Dequantizes a single row of a `QMat` back into float space (used for `embedding` and `engram.tables`).
pub fn qmat_row_float(mmap: &[u8], mat: &QMat, row: usize, out: &mut [f32]) {
    debug_assert!(row < mat.rows);
    debug_assert!(out.len() >= mat.cols);

    let g = mat.group_size;
    let n_g = mat.n_groups;
    let group_bytes = (g * usize::from(mat.bits)) / 8;
    let row_idx = mat.row_indices(mmap, row);
    let row_nf = &mat.nf[row * n_g..(row + 1) * n_g];
    let inv_sqrt_g = 1.0 / (g as f32).sqrt();

    let mut buf = [0.0f32; 128];
    debug_assert!(g <= buf.len());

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

        fwht(&mut buf[..g]);

        let dst_start = gi * g;
        let copy_len = (mat.cols - dst_start).min(g);
        for k in 0..copy_len {
            out[dst_start + k] = buf[k] * inv_sqrt_g;
        }
    }
}

/// Symmetric int8 fake quantization in-place (used on Q, K, V, and engram values).
#[inline]
pub fn fake_quant8(x: &mut [f32]) {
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
    }
    rms_norm_unscaled_scalar(x, out);
}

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

/// Numerically stable in-place softmax.
#[inline]
pub fn softmax_inplace(x: &mut [f32]) {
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

/// Numerically stable in-place log-softmax.
#[inline]
pub fn log_softmax_inplace(x: &mut [f32]) {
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
    for &v in x.iter() {
        sum += f64::from((v - mx).exp());
    }
    let lse = mx + (sum.ln() as f32);
    for v in x.iter_mut() {
        *v -= lse;
    }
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
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::axpy_f32_avx2(dst, src, w);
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
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::fma_slice_f32_avx2(dst, a, b);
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

/// Computes `mhc.begin(layer, stream)` and writes the mixed block input into `u_out` (`[d_model]`).
#[allow(clippy::too_many_arguments)]
pub fn mhc_begin(
    mmap: &[u8],
    mhc: &MhcWeights,
    layer: usize,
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

    let mut pre = [0.0f32; LANES];
    let mut post = [0.0f32; LANES];
    let mut res = [0.0f32; LANES * LANES];
    qmat_vec_slice(mmap, &mhc.phi_pre, layer * LANES, LANES, quant, &mut pre);
    qmat_vec_slice(mmap, &mhc.phi_post, layer * LANES, LANES, quant, &mut post);
    qmat_vec_slice(
        mmap,
        &mhc.phi_res,
        layer * LANES * LANES,
        LANES * LANES,
        quant,
        &mut res,
    );

    let lane = layer % LANES;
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

    // 20 rounds of log-domain Sinkhorn-Knopp for doubly-stochastic H_res.
    let mut k = [[0.0f32; LANES]; LANES];
    let b_res_base = layer * LANES * LANES;
    for (i, row) in k.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            let idx = i * LANES + j;
            *cell = a_res * res[idx] + mhc.b_res[b_res_base + idx];
        }
    }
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
        for j in 0..LANES {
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
    let mut h_res = [[0.0f32; LANES]; LANES];
    for i in 0..LANES {
        for j in 0..LANES {
            h_res[i][j] = k[i][j].exp();
        }
    }

    MhcStep {
        h_pre,
        h_post,
        h_res,
    }
}

/// Applies `mhc.finish(stream, x, u)` updating the 4-lane residual `stream` in-place.
pub fn mhc_finish(stream: &mut [f32], x: &[f32], u: &[f32], step: &MhcStep, d_model: usize) {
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

/// Monarch Hadamard MLP forward pass (`N = 512`, factors `16 x 32`, rank `8`).
pub fn hada_mlp(
    x: &[f32],
    w: &HadaMlpWeights,
    p1: &[usize],
    p2: &[usize],
    scratch: &mut HadaMlpScratch,
    out: &mut [f32],
) {
    debug_assert_eq!(x.len(), 512);
    debug_assert_eq!(out.len(), 512);

    // 1. Conditioning gate: sm[r] = sum_i x[i] * cond_v[i, r], softmax(sm)
    let mut sm = {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: Runtime check confirmed AVX2 support.
                #[allow(unsafe_code)]
                unsafe {
                    simd_x86::hada_cond_v_avx2(x, &w.cond_v)
                }
            } else {
                hada_cond_v_scalar(x, &w.cond_v)
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            hada_cond_v_scalar(x, &w.cond_v)
        }
    };
    softmax_inplace(&mut sm);

    // 2. y = kron(d1 * x, w1a, w1b)
    for i in 0..512 {
        scratch.z[i] = w.d1[i] * x[i];
    }
    kron_16x32(&scratch.z, &w.w1a, &w.w1b, &mut scratch.tmp, &mut scratch.y);

    // 3. c[i] = 1.0 + sum_r sm[r] * cond_u[r, i]
    //    z[i] = silu(d2[i] * c[i] * y[p1[i]] + b2[i])
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::hada_cond_u_avx2(&sm, &w.cond_u, &mut scratch.tmp);
            }
        } else {
            hada_cond_u_scalar(&sm, &w.cond_u, &mut scratch.tmp);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        hada_cond_u_scalar(&sm, &w.cond_u, &mut scratch.tmp);
    }
    for i in 0..512 {
        scratch.z[i] = silu(w.d2[i] * scratch.tmp[i] * scratch.y[p1[i]] + w.b2[i]);
    }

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
mod simd_x86 {
    use std::arch::x86_64::{
        __m128, __m128i, __m256i, _mm_add_epi32, _mm_add_pd, _mm_add_ps, _mm_add_sd, _mm_add_ss,
        _mm_and_si128, _mm_cvtepi8_epi16, _mm_cvtsd_f64, _mm_cvtsi128_si32, _mm_cvtss_f32,
        _mm_loadu_ps, _mm_loadu_si128, _mm_madd_epi16, _mm_max_ps, _mm_movehdup_ps, _mm_movehl_ps,
        _mm_moveldup_ps, _mm_movelh_ps, _mm_mul_ps, _mm_set1_epi8, _mm_setr_ps, _mm_setzero_ps,
        _mm_setzero_si128, _mm_shuffle_epi8, _mm_shuffle_ps, _mm_srli_epi16, _mm_srli_si128,
        _mm_storeu_ps, _mm_sub_ps, _mm_unpackhi_epi8, _mm_unpackhi_epi16, _mm_unpackhi_epi64,
        _mm_unpackhi_pd, _mm_unpacklo_epi8, _mm_unpacklo_epi16, _mm_xor_ps, _mm256_add_epi32,
        _mm256_add_pd, _mm256_add_ps, _mm256_and_ps, _mm256_and_si256, _mm256_broadcastsi128_si256,
        _mm256_castpd256_pd128, _mm256_castps128_ps256, _mm256_castps256_ps128,
        _mm256_castsi256_ps, _mm256_castsi256_si128, _mm256_cmpeq_epi8, _mm256_cvtepi8_epi16,
        _mm256_cvtepi32_pd, _mm256_cvtps_pd, _mm256_cvttps_epi32, _mm256_extractf128_pd,
        _mm256_extractf128_ps, _mm256_extracti128_si256, _mm256_floor_ps, _mm256_fmadd_pd,
        _mm256_fmadd_ps, _mm256_hadd_epi32, _mm256_insertf128_ps, _mm256_loadu_ps,
        _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_max_ps, _mm256_min_ps,
        _mm256_movehdup_ps, _mm256_moveldup_ps, _mm256_movemask_epi8, _mm256_mul_pd, _mm256_mul_ps,
        _mm256_or_ps, _mm256_or_si256, _mm256_packs_epi16, _mm256_packs_epi32, _mm256_permute_ps,
        _mm256_permutevar8x32_epi32, _mm256_set1_epi8, _mm256_set1_epi16, _mm256_set1_epi32,
        _mm256_set1_pd, _mm256_set1_ps, _mm256_setr_epi32, _mm256_setr_pd, _mm256_setr_ps,
        _mm256_setzero_pd, _mm256_setzero_ps, _mm256_setzero_si256, _mm256_shuffle_epi8,
        _mm256_sign_epi8, _mm256_srli_epi16, _mm256_storeu_pd, _mm256_storeu_ps,
        _mm256_storeu_si256, _mm256_sub_ps, _mm256_unpackhi_epi8, _mm256_unpackhi_epi16,
        _mm256_unpacklo_epi8, _mm256_unpacklo_epi16, _mm256_xor_ps,
    };

    use super::{
        QuantizedActivation, dot_cq2_group_scalar, dot_cq4_group_scalar, fwht_scalar,
        round_away_from_zero,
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

    /// Returns `true` if any element in `q` equals `i8::MIN` (-128).
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn has_i8_min_avx2(q: &[i8]) -> bool {
        let len = q.len();
        let ptr = q.as_ptr();
        // SAFETY: AVX2 enabled; loop bounds guarantee valid 32-byte unaligned loads.
        unsafe {
            let min_v = _mm256_set1_epi8(i8::MIN);
            let mut acc = _mm256_setzero_si256();
            let mut i = 0usize;
            while i + 32 <= len {
                let v = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
                acc = _mm256_or_si256(acc, _mm256_cmpeq_epi8(v, min_v));
                i += 32;
            }
            if _mm256_movemask_epi8(acc) != 0 {
                return true;
            }
            while i < len {
                if *ptr.add(i) == i8::MIN {
                    return true;
                }
                i += 1;
            }
            false
        }
    }

    /// Computes one CQ2 128-element group dot product (as 8 × `i32` lanes) using pre-deinterleaved `q0..q3`.
    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn cq2_group128_vec_avx2(
        p_ptr: *const u8,
        q0: __m256i,
        q1: __m256i,
        q2: __m256i,
        q3: __m256i,
        abs_lut256: __m256i,
        sign_lut256: __m256i,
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

            let aw0 = _mm256_shuffle_epi8(abs_lut256, idx0);
            let sw0 = _mm256_shuffle_epi8(sign_lut256, idx0);
            let d0 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(aw0, _mm256_sign_epi8(q0, sw0)),
                ones_16,
            );

            let aw1 = _mm256_shuffle_epi8(abs_lut256, idx1);
            let sw1 = _mm256_shuffle_epi8(sign_lut256, idx1);
            let d1 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(aw1, _mm256_sign_epi8(q1, sw1)),
                ones_16,
            );

            let aw2 = _mm256_shuffle_epi8(abs_lut256, idx2);
            let sw2 = _mm256_shuffle_epi8(sign_lut256, idx2);
            let d2 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(aw2, _mm256_sign_epi8(q2, sw2)),
                ones_16,
            );

            let aw3 = _mm256_shuffle_epi8(abs_lut256, idx3);
            let sw3 = _mm256_shuffle_epi8(sign_lut256, idx3);
            let d3 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(aw3, _mm256_sign_epi8(q3, sw3)),
                ones_16,
            );

            _mm256_add_epi32(_mm256_add_epi32(d0, d1), _mm256_add_epi32(d2, d3))
        }
    }

    /// Computes one CQ4 128-element group dot product (as 8 × `i32` lanes) using pre-deinterleaved `q0..q3`.
    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn cq4_group128_vec_avx2(
        p_ptr: *const u8,
        q0_lo: __m256i,
        q1_lo: __m256i,
        q0_hi: __m256i,
        q1_hi: __m256i,
        abs_lut256: __m256i,
        sign_lut256: __m256i,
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

            let aw0 = _mm256_shuffle_epi8(abs_lut256, lo0);
            let sw0 = _mm256_shuffle_epi8(sign_lut256, lo0);
            let d0 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(aw0, _mm256_sign_epi8(q0_lo, sw0)),
                ones_16,
            );

            let aw1 = _mm256_shuffle_epi8(abs_lut256, hi0);
            let sw1 = _mm256_shuffle_epi8(sign_lut256, hi0);
            let d1 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(aw1, _mm256_sign_epi8(q1_lo, sw1)),
                ones_16,
            );

            let aw2 = _mm256_shuffle_epi8(abs_lut256, lo1);
            let sw2 = _mm256_shuffle_epi8(sign_lut256, lo1);
            let d2 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(aw2, _mm256_sign_epi8(q0_hi, sw2)),
                ones_16,
            );

            let aw3 = _mm256_shuffle_epi8(abs_lut256, hi1);
            let sw3 = _mm256_shuffle_epi8(sign_lut256, hi1);
            let d3 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(aw3, _mm256_sign_epi8(q1_hi, sw3)),
                ones_16,
            );

            _mm256_add_epi32(_mm256_add_epi32(d0, d1), _mm256_add_epi32(d2, d3))
        }
    }

    /// Horizontally reduces 4 `__m256i` vectors of 8 × `i32` into one `__m128i` `[sum(v0), sum(v1), sum(v2), sum(v3)]`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum4_epi32_avx2(v0: __m256i, v1: __m256i, v2: __m256i, v3: __m256i) -> __m128i {
        let h01 = _mm256_hadd_epi32(v0, v1);
        let h23 = _mm256_hadd_epi32(v2, v3);
        let h0123 = _mm256_hadd_epi32(h01, h23);
        _mm_add_epi32(
            _mm256_castsi256_si128(h0123),
            _mm256_extracti128_si256::<1>(h0123),
        )
    }

    /// Fast AVX2 path for `group_size == 128` when neither `table` nor `act.q` contains `i8::MIN`.
    ///
    /// Pre-deinterleaves `act.q` once per call (stack buffer for `in_pad <= 2048`), computes
    /// `abs_lut`/`sign_lut` once, and unrolls 4 rows at a time using `vpmaddubs_epi16` +
    /// `vpsignb` + `vpmaddwd` (zero saturation since `2 * 127^2 = 32258 <= 32767`).
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_lines)]
    unsafe fn qmat_vec_slice_avx2_g128_fast(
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
        assert!(act.q.len() >= in_pad);
        assert!(act.scales.len() >= n_g);
        assert!(out.len() >= row_count);

        let mut stack_buf = [0i8; 2048];
        let mut heap_buf: Vec<i8>;
        let q_deint: &mut [i8] = if in_pad <= stack_buf.len() {
            &mut stack_buf[..in_pad]
        } else {
            heap_buf = vec![0i8; in_pad];
            &mut heap_buf
        };

        let mut abs_table = [0u8; 16];
        for (dst, &w) in abs_table.iter_mut().zip(mat.table.iter()) {
            *dst = w.unsigned_abs();
        }

        // SAFETY: AVX2 enabled; bounds verified against `mat.rows`, `n_g`, `row_bytes`, and `in_pad`.
        unsafe {
            let abs_lut128 = _mm_loadu_si128(abs_table.as_ptr().cast::<__m128i>());
            let abs_lut256 = _mm256_broadcastsi128_si256(abs_lut128);
            let sign_lut128 = _mm_loadu_si128(mat.table.as_ptr().cast::<__m128i>());
            let sign_lut256 = _mm256_broadcastsi128_si256(sign_lut128);
            let ones_16 = _mm256_set1_epi16(1);

            let idx_base = indices.as_ptr();
            let nf_base = mat.nf.as_ptr();
            let scales_ptr = act.scales.as_ptr();
            let q_ptr = q_deint.as_ptr();

            match mat.bits {
                2 => {
                    // Pre-deinterleave act.q into 4 contiguous 32-byte lanes per 128-element group.
                    for gi in 0..n_g {
                        let src = &act.q[gi * 128..(gi + 1) * 128];
                        let dst = &mut q_deint[gi * 128..(gi + 1) * 128];
                        for k in 0..32 {
                            dst[k] = src[4 * k];
                            dst[32 + k] = src[4 * k + 1];
                            dst[64 + k] = src[4 * k + 2];
                            dst[96 + k] = src[4 * k + 3];
                        }
                    }

                    let mask_03 = _mm256_set1_epi8(0x03);
                    let mut local_r = 0usize;

                    while local_r + 4 <= row_count {
                        let r0 = row_start + local_r;
                        let p0 = idx_base.add(r0 * row_bytes);
                        let p1 = p0.add(row_bytes);
                        let p2 = p1.add(row_bytes);
                        let p3 = p2.add(row_bytes);

                        let nf0_row = nf_base.add(r0 * n_g);
                        let nf1_row = nf0_row.add(n_g);
                        let nf2_row = nf1_row.add(n_g);
                        let nf3_row = nf2_row.add(n_g);

                        let mut acc_pd = _mm256_setzero_pd();
                        for gi in 0..n_g {
                            let qg = q_ptr.add(gi * 128);
                            let q0 = _mm256_loadu_si256(qg.cast::<__m256i>());
                            let q1 = _mm256_loadu_si256(qg.add(32).cast::<__m256i>());
                            let q2 = _mm256_loadu_si256(qg.add(64).cast::<__m256i>());
                            let q3 = _mm256_loadu_si256(qg.add(96).cast::<__m256i>());

                            let off = gi * 32;
                            let v0 = cq2_group128_vec_avx2(
                                p0.add(off),
                                q0,
                                q1,
                                q2,
                                q3,
                                abs_lut256,
                                sign_lut256,
                                mask_03,
                                ones_16,
                            );
                            let v1 = cq2_group128_vec_avx2(
                                p1.add(off),
                                q0,
                                q1,
                                q2,
                                q3,
                                abs_lut256,
                                sign_lut256,
                                mask_03,
                                ones_16,
                            );
                            let v2 = cq2_group128_vec_avx2(
                                p2.add(off),
                                q0,
                                q1,
                                q2,
                                q3,
                                abs_lut256,
                                sign_lut256,
                                mask_03,
                                ones_16,
                            );
                            let v3 = cq2_group128_vec_avx2(
                                p3.add(off),
                                q0,
                                q1,
                                q2,
                                q3,
                                abs_lut256,
                                sign_lut256,
                                mask_03,
                                ones_16,
                            );

                            let dots = hsum4_epi32_avx2(v0, v1, v2, v3);
                            let dots_pd = _mm256_cvtepi32_pd(dots);
                            let nf_pd = _mm256_setr_pd(
                                f64::from(*nf0_row.add(gi)),
                                f64::from(*nf1_row.add(gi)),
                                f64::from(*nf2_row.add(gi)),
                                f64::from(*nf3_row.add(gi)),
                            );
                            let scale_pd = _mm256_set1_pd(f64::from(*scales_ptr.add(gi)));
                            acc_pd = _mm256_add_pd(
                                acc_pd,
                                _mm256_mul_pd(_mm256_mul_pd(dots_pd, nf_pd), scale_pd),
                            );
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
                            let q0 = _mm256_loadu_si256(qg.cast::<__m256i>());
                            let q1 = _mm256_loadu_si256(qg.add(32).cast::<__m256i>());
                            let q2 = _mm256_loadu_si256(qg.add(64).cast::<__m256i>());
                            let q3 = _mm256_loadu_si256(qg.add(96).cast::<__m256i>());
                            let v = cq2_group128_vec_avx2(
                                p.add(gi * 32),
                                q0,
                                q1,
                                q2,
                                q3,
                                abs_lut256,
                                sign_lut256,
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
                    // Pre-deinterleave act.q into 2 × 2 contiguous 32-byte lanes per 128-element group.
                    for gi in 0..n_g {
                        let src = &act.q[gi * 128..(gi + 1) * 128];
                        let dst = &mut q_deint[gi * 128..(gi + 1) * 128];
                        for k in 0..32 {
                            dst[k] = src[2 * k];
                            dst[32 + k] = src[2 * k + 1];
                            dst[64 + k] = src[64 + 2 * k];
                            dst[96 + k] = src[64 + 2 * k + 1];
                        }
                    }

                    let mask_0f = _mm256_set1_epi8(0x0F);
                    let mut local_r = 0usize;

                    while local_r + 4 <= row_count {
                        let r0 = row_start + local_r;
                        let p0 = idx_base.add(r0 * row_bytes);
                        let p1 = p0.add(row_bytes);
                        let p2 = p1.add(row_bytes);
                        let p3 = p2.add(row_bytes);

                        let nf0_row = nf_base.add(r0 * n_g);
                        let nf1_row = nf0_row.add(n_g);
                        let nf2_row = nf1_row.add(n_g);
                        let nf3_row = nf2_row.add(n_g);

                        let mut acc_pd = _mm256_setzero_pd();
                        for gi in 0..n_g {
                            let qg = q_ptr.add(gi * 128);
                            let q0_lo = _mm256_loadu_si256(qg.cast::<__m256i>());
                            let q1_lo = _mm256_loadu_si256(qg.add(32).cast::<__m256i>());
                            let q0_hi = _mm256_loadu_si256(qg.add(64).cast::<__m256i>());
                            let q1_hi = _mm256_loadu_si256(qg.add(96).cast::<__m256i>());

                            let off = gi * 64;
                            let v0 = cq4_group128_vec_avx2(
                                p0.add(off),
                                q0_lo,
                                q1_lo,
                                q0_hi,
                                q1_hi,
                                abs_lut256,
                                sign_lut256,
                                mask_0f,
                                ones_16,
                            );
                            let v1 = cq4_group128_vec_avx2(
                                p1.add(off),
                                q0_lo,
                                q1_lo,
                                q0_hi,
                                q1_hi,
                                abs_lut256,
                                sign_lut256,
                                mask_0f,
                                ones_16,
                            );
                            let v2 = cq4_group128_vec_avx2(
                                p2.add(off),
                                q0_lo,
                                q1_lo,
                                q0_hi,
                                q1_hi,
                                abs_lut256,
                                sign_lut256,
                                mask_0f,
                                ones_16,
                            );
                            let v3 = cq4_group128_vec_avx2(
                                p3.add(off),
                                q0_lo,
                                q1_lo,
                                q0_hi,
                                q1_hi,
                                abs_lut256,
                                sign_lut256,
                                mask_0f,
                                ones_16,
                            );

                            let dots = hsum4_epi32_avx2(v0, v1, v2, v3);
                            let dots_pd = _mm256_cvtepi32_pd(dots);
                            let nf_pd = _mm256_setr_pd(
                                f64::from(*nf0_row.add(gi)),
                                f64::from(*nf1_row.add(gi)),
                                f64::from(*nf2_row.add(gi)),
                                f64::from(*nf3_row.add(gi)),
                            );
                            let scale_pd = _mm256_set1_pd(f64::from(*scales_ptr.add(gi)));
                            acc_pd = _mm256_add_pd(
                                acc_pd,
                                _mm256_mul_pd(_mm256_mul_pd(dots_pd, nf_pd), scale_pd),
                            );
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
                            let q0_lo = _mm256_loadu_si256(qg.cast::<__m256i>());
                            let q1_lo = _mm256_loadu_si256(qg.add(32).cast::<__m256i>());
                            let q0_hi = _mm256_loadu_si256(qg.add(64).cast::<__m256i>());
                            let q1_hi = _mm256_loadu_si256(qg.add(96).cast::<__m256i>());
                            let v = cq4_group128_vec_avx2(
                                p.add(gi * 64),
                                q0_lo,
                                q1_lo,
                                q0_hi,
                                q1_hi,
                                abs_lut256,
                                sign_lut256,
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

    #[target_feature(enable = "avx2")]
    pub unsafe fn qmat_vec_slice_avx2(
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

        // SAFETY: AVX2 is enabled by this function's `#[target_feature]`.
        unsafe {
            if g == 128 && !table.contains(&i8::MIN) && !has_i8_min_avx2(&act.q[..n_g * 128]) {
                qmat_vec_slice_avx2_g128_fast(indices, mat, row_start, row_count, act, out);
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

    #[target_feature(enable = "avx2")]
    pub unsafe fn axpy_f32_avx2(dst: &mut [f32], src: &[f32], w: f32) {
        let len = dst.len().min(src.len());
        let d_ptr = dst.as_mut_ptr();
        let s_ptr = src.as_ptr();

        // SAFETY: AVX2 enabled; loop bounds guarantee valid loads/stores for `len` elements.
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

    #[target_feature(enable = "avx2")]
    pub unsafe fn fma_slice_f32_avx2(dst: &mut [f32], a: &[f32], b: &[f32]) {
        let len = dst.len().min(a.len()).min(b.len());
        let d_ptr = dst.as_mut_ptr();
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        // SAFETY: AVX2 enabled; loop bounds guarantee valid loads/stores for `len` elements.
        unsafe {
            let mut i = 0usize;
            while i + 32 <= len {
                let d0 = _mm256_loadu_ps(d_ptr.add(i));
                let d1 = _mm256_loadu_ps(d_ptr.add(i + 8));
                let d2 = _mm256_loadu_ps(d_ptr.add(i + 16));
                let d3 = _mm256_loadu_ps(d_ptr.add(i + 24));
                _mm256_storeu_ps(
                    d_ptr.add(i),
                    _mm256_add_ps(
                        d0,
                        _mm256_mul_ps(_mm256_loadu_ps(a_ptr.add(i)), _mm256_loadu_ps(b_ptr.add(i))),
                    ),
                );
                _mm256_storeu_ps(
                    d_ptr.add(i + 8),
                    _mm256_add_ps(
                        d1,
                        _mm256_mul_ps(
                            _mm256_loadu_ps(a_ptr.add(i + 8)),
                            _mm256_loadu_ps(b_ptr.add(i + 8)),
                        ),
                    ),
                );
                _mm256_storeu_ps(
                    d_ptr.add(i + 16),
                    _mm256_add_ps(
                        d2,
                        _mm256_mul_ps(
                            _mm256_loadu_ps(a_ptr.add(i + 16)),
                            _mm256_loadu_ps(b_ptr.add(i + 16)),
                        ),
                    ),
                );
                _mm256_storeu_ps(
                    d_ptr.add(i + 24),
                    _mm256_add_ps(
                        d3,
                        _mm256_mul_ps(
                            _mm256_loadu_ps(a_ptr.add(i + 24)),
                            _mm256_loadu_ps(b_ptr.add(i + 24)),
                        ),
                    ),
                );
                i += 32;
            }
            while i + 8 <= len {
                let dv = _mm256_loadu_ps(d_ptr.add(i));
                _mm256_storeu_ps(
                    d_ptr.add(i),
                    _mm256_add_ps(
                        dv,
                        _mm256_mul_ps(_mm256_loadu_ps(a_ptr.add(i)), _mm256_loadu_ps(b_ptr.add(i))),
                    ),
                );
                i += 8;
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

    #[target_feature(enable = "avx2")]
    pub unsafe fn hada_cond_v_avx2(x: &[f32], cond_v: &[f32]) -> [f32; 8] {
        assert!(x.len() >= 512);
        assert!(cond_v.len() >= 512 * 8);
        let x_ptr = x.as_ptr();
        let cv_ptr = cond_v.as_ptr();

        // SAFETY: AVX2 enabled; bounds verified above (`x >= 512`, `cond_v >= 4096`).
        unsafe {
            let mut acc = _mm256_setzero_ps();
            let mut i = 0usize;
            while i < 512 {
                acc = _mm256_add_ps(
                    acc,
                    _mm256_mul_ps(
                        _mm256_set1_ps(*x_ptr.add(i)),
                        _mm256_loadu_ps(cv_ptr.add(i * 8)),
                    ),
                );
                i += 1;
            }
            let mut out = [0.0f32; 8];
            _mm256_storeu_ps(out.as_mut_ptr(), acc);
            out
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn hada_cond_u_avx2(sm: &[f32; 8], cond_u: &[f32], out: &mut [f32; 512]) {
        assert!(cond_u.len() >= 8 * 512);
        let cu_ptr = cond_u.as_ptr();
        let o_ptr = out.as_mut_ptr();

        // SAFETY: AVX2 enabled; bounds verified above (`cond_u >= 4096`, `out == 512`).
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
                let mut c = _mm256_add_ps(ones, _mm256_mul_ps(s0, _mm256_loadu_ps(cu_ptr.add(i))));
                c = _mm256_add_ps(c, _mm256_mul_ps(s1, _mm256_loadu_ps(cu_ptr.add(512 + i))));
                c = _mm256_add_ps(c, _mm256_mul_ps(s2, _mm256_loadu_ps(cu_ptr.add(1024 + i))));
                c = _mm256_add_ps(c, _mm256_mul_ps(s3, _mm256_loadu_ps(cu_ptr.add(1536 + i))));
                c = _mm256_add_ps(c, _mm256_mul_ps(s4, _mm256_loadu_ps(cu_ptr.add(2048 + i))));
                c = _mm256_add_ps(c, _mm256_mul_ps(s5, _mm256_loadu_ps(cu_ptr.add(2560 + i))));
                c = _mm256_add_ps(c, _mm256_mul_ps(s6, _mm256_loadu_ps(cu_ptr.add(3072 + i))));
                c = _mm256_add_ps(c, _mm256_mul_ps(s7, _mm256_loadu_ps(cu_ptr.add(3584 + i))));
                _mm256_storeu_ps(o_ptr.add(i), c);
                i += 8;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
mod simd_aarch64 {
    use std::arch::aarch64::{
        float32x4_t, int8x16_t, int32x4_t, vadd_f32, vaddq_f32, vaddvq_f32, vaddvq_s32, vandq_u8,
        vcombine_f32, vdotq_s32, vdupq_n_f32, vdupq_n_s32, vdupq_n_u8, vfmaq_f32, vget_high_f32,
        vget_low_f32, vget_low_s8, vld1q_f32, vld1q_s8, vld1q_u8, vmull_high_s8, vmull_s8,
        vmulq_f32, vpadalq_s16, vqtbl1q_s8, vreinterpretq_s8_s16, vreinterpretq_s16_s8, vshrq_n_u8,
        vst1q_f32, vsub_f32, vsubq_f32, vtrn1q_f32, vtrn2q_f32, vzip1q_s8, vzip1q_s16, vzip2q_s8,
        vzip2q_s16,
    };

    use super::{QuantizedActivation, dot_cq2_group_scalar, dot_cq4_group_scalar, fwht_scalar};
    use crate::cact::QMat;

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
        for &(bits, rows, cols, group_size) in &[
            (2u8, 16usize, 512usize, 64usize),
            (4u8, 64usize, 512usize, 128usize),
            (2u8, 512usize, 512usize, 128usize),
            (4u8, 2176usize, 512usize, 64usize),
        ] {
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

            let mat = QMat {
                rows,
                cols,
                bits,
                group_size,
                n_groups,
                row_bytes,
                data_offset: 0,
                nf,
                table,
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
    }

    #[test]
    fn qmat_vec_avx2_fast_and_fallback_bit_exact() {
        let mut rng = XorShift64::new(0xFA57_C024_1280);
        // Cover: CQ2/CQ4, non-multiple-of-4 rows (1, 3, 5, 13, 17), group_size=128 (fast path),
        // group_size=64 (fallback), in_pad > 2048 (heap deinterleave), and table with i8::MIN (fallback).
        for &(bits, rows, cols, group_size, with_min_weight) in &[
            (2u8, 1usize, 128usize, 128usize, false),
            (2u8, 3usize, 512usize, 128usize, false),
            (2u8, 13usize, 1280usize, 128usize, false),
            (2u8, 17usize, 2560usize, 128usize, false),
            (2u8, 9usize, 512usize, 128usize, true),
            (2u8, 7usize, 256usize, 64usize, false),
            (4u8, 1usize, 128usize, 128usize, false),
            (4u8, 3usize, 512usize, 128usize, false),
            (4u8, 15usize, 1280usize, 128usize, false),
            (4u8, 11usize, 2560usize, 128usize, false),
            (4u8, 9usize, 512usize, 128usize, true),
            (4u8, 7usize, 256usize, 64usize, false),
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

            let mat = QMat {
                rows,
                cols,
                bits,
                group_size,
                n_groups,
                row_bytes,
                data_offset: 0,
                nf,
                table,
            };

            let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
            let mut act = QuantizedActivation::default();
            act.set(&x, group_size);

            let mut expected = vec![0.0f32; rows];
            qmat_vec_slice_scalar(&mmap, &mat, 0, rows, &act, &mut expected);

            let mut actual = vec![0.0f32; rows];
            qmat_vec_slice_serial(&mmap, &mat, 0, rows, &act, &mut actual);

            for (r, (&g, &e)) in actual.iter().zip(expected.iter()).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    e.to_bits(),
                    "qmat_vec bit mismatch bits={bits} rows={rows} cols={cols} g={group_size} min={with_min_weight} row={r}: got={g}, expected={e}"
                );
            }
        }
    }

    #[test]
    fn qmat_vec_avx2_act_i8_min_fallback_exact() {
        let mut rng = XorShift64::new(0x1818_1280_CAFE);
        // 33 groups × 128 = 4224 bytes (132 chunks of 32 bytes): exercises the 128-full + 1-partial
        // chunk pattern where naive i32 addition of cmpeq_epi8 masks would cancel out.
        let group_size = 128usize;
        let n_groups = 33usize;
        let cols = n_groups * group_size;
        let rows = 5usize;

        let mut table = [0i8; 16];
        for (i, slot) in table.iter_mut().enumerate() {
            *slot = if i % 2 == 0 { -63 } else { 71 };
        }

        let mut q = vec![17i8; cols];
        // 128 chunks with all 4 bytes of dword 0 == i8::MIN, plus 1 chunk with byte 0 == i8::MIN.
        for chunk in 0..128usize {
            let base = chunk * 32;
            q[base] = i8::MIN;
            q[base + 1] = i8::MIN;
            q[base + 2] = i8::MIN;
            q[base + 3] = i8::MIN;
        }
        q[128 * 32] = i8::MIN;

        let scales: Vec<f32> = (0..n_groups).map(|_| rng.next_f32() * 0.1 + 0.5).collect();
        let act = QuantizedActivation {
            q,
            scales,
            group_size,
            tmp: Vec::new(),
        };

        for bits in [2u8, 4u8] {
            let row_bytes = (n_groups * group_size * usize::from(bits)) / 8;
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
                table,
            };

            let mut expected = vec![0.0f32; rows];
            qmat_vec_slice_scalar(&mmap, &mat, 0, rows, &act, &mut expected);

            let mut actual = vec![0.0f32; rows];
            qmat_vec_slice_serial(&mmap, &mat, 0, rows, &act, &mut actual);

            for (r, (&g, &e)) in actual.iter().zip(expected.iter()).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    e.to_bits(),
                    "act.q i8::MIN fallback mismatch bits={bits} row={r}: got={g}, expected={e}"
                );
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
        }
    }

    #[test]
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
            let mut fma_act = init;
            fma_slice_f32(&mut fma_act, &a, &b);
            for (i, (&g, &e)) in fma_act.iter().zip(fma_ref.iter()).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    e.to_bits(),
                    "fma_slice_f32 bit mismatch len={len} idx={i}: got={g}, expected={e}"
                );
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

        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Feature detected above.
            #[allow(unsafe_code)]
            let sm_act = unsafe { simd_x86::hada_cond_v_avx2(&x, &cond_v) };
            for (i, (&g, &e)) in sm_act.iter().zip(sm_ref.iter()).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    e.to_bits(),
                    "hada_cond_v bit mismatch idx={i}: got={g}, expected={e}"
                );
            }

            let mut cu_act = [0.0f32; 512];
            // SAFETY: Feature detected above.
            #[allow(unsafe_code)]
            unsafe {
                simd_x86::hada_cond_u_avx2(&sm_ref, &cond_u, &mut cu_act);
            }
            for (i, (&g, &e)) in cu_act.iter().zip(cu_ref.iter()).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    e.to_bits(),
                    "hada_cond_u bit mismatch idx={i}: got={g}, expected={e}"
                );
            }
        }
    }
}
