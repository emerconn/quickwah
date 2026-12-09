//! Comprehensive parity and edge-case tests for symmetric per-output-channel INT8 weight-only
//! SIMD microkernels (`Linear` / GEMM, `matvec`, and `Conv1d`).

#![allow(
    clippy::cast_possible_wrap,
    clippy::many_single_char_names,
    clippy::similar_names
)]

#[path = "../src/int8_simd.rs"]
mod int8_simd;

use int8_simd::{
    SimdBackend, conv1d_int8_into, conv1d_int8_into_with_backend, linear_batch_int8_into,
    linear_batch_int8_into_with_backend, matvec_int8, matvec_int8_with_backend,
};
use tts_engine::kernels::{conv1d, conv1d_out_len, linear_batch};

fn available_backends() -> Vec<SimdBackend> {
    let mut backends = vec![SimdBackend::Scalar];
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sse4.1") {
            backends.push(SimdBackend::Sse41);
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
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

fn assert_all_finite(xs: &[f32], label: &str) {
    for (idx, &v) in xs.iter().enumerate() {
        assert!(
            v.is_finite(),
            "{label}: non-finite value {v} at index {idx}"
        );
    }
}

/// Deterministic `i8` generator covering full `[-128, 127]` range including `i8::MIN` & `i8::MAX`.
fn make_i8_weights(len: usize, seed: usize) -> Vec<i8> {
    (0..len)
        .map(|i| {
            let x = i.wrapping_mul(73).wrapping_add(seed.wrapping_mul(37)) % 256;
            (x as i32 - 128) as i8
        })
        .collect()
}

fn make_scales(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let s = (((i + seed) as f32) * 0.27).sin().abs() * 0.015 + 0.001;
            if i % 11 == 0 { 0.0 } else { s }
        })
        .collect()
}

fn dequantize_per_channel(w_q: &[i8], scales: &[f32], stride: usize) -> Vec<f32> {
    let mut w_f32 = vec![0.0f32; w_q.len()];
    for (co, &scale) in scales.iter().enumerate() {
        let base = co * stride;
        for j in 0..stride {
            w_f32[base + j] = f32::from(w_q[base + j]) * scale;
        }
    }
    w_f32
}

/// Independent f64-accumulated reference for `out[m, n] = (a[m, k] * w_f32[n, k]^T) + bias[n]`.
fn linear_reference(
    a: &[f32],
    m: usize,
    k: usize,
    w_q: &[i8],
    scales: &[f32],
    n: usize,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let scale = f64::from(scales[c]);
            let mut acc = 0.0f64;
            for p in 0..k {
                acc += f64::from(a[r * k + p]) * (f64::from(w_q[c * k + p]) * scale);
            }
            if let Some(b) = bias {
                acc += f64::from(b[c]);
            }
            out[r * n + c] = acc as f32;
        }
    }
    out
}

/// Independent f64-accumulated reference for `conv1d` on dequantized INT8 weights.
#[allow(clippy::too_many_arguments)]
fn conv1d_reference(
    input: &[f32],
    c_in: usize,
    t_in: usize,
    w_q: &[i8],
    scales: &[f32],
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
            let scale = f64::from(scales[co]);
            let b = f64::from(bias.map_or(0.0, |bv| bv[co]));
            for t in 0..t_out {
                let mut acc = 0.0f64;
                for ci_local in 0..c_in_g {
                    let ci = g * c_in_g + ci_local;
                    for k in 0..kernel_size {
                        let ti = (t * stride + k * dilation) as isize - padding as isize;
                        if ti >= 0 && (ti as usize) < t_in {
                            let w_idx = (co * c_in_g + ci_local) * kernel_size + k;
                            acc += (f64::from(w_q[w_idx]) * scale)
                                * f64::from(input[ci * t_in + ti as usize]);
                        }
                    }
                }
                out[co * t_out + t] = (acc + b) as f32;
            }
        }
    }
    (out, t_out)
}

fn check_linear_case(m: usize, k: usize, n: usize, with_bias: bool) {
    let a: Vec<f32> = (0..m * k)
        .map(|i| ((i as f32) * 0.173).sin() * 0.9)
        .collect();
    let w_q = make_i8_weights(n * k, m + k + n);
    let scales = make_scales(n, k + 3);
    let bias_vec: Vec<f32> = (0..n)
        .map(|i| ((i as f32) * 0.29 - 0.4).cos() * 0.5)
        .collect();
    let bias = with_bias.then_some(bias_vec.as_slice());

    let expected = linear_reference(&a, m, k, &w_q, &scales, n, bias);
    let w_f32 = dequantize_per_channel(&w_q, &scales, k);
    let fp32_ref = linear_batch(&a, m, k, &w_f32, n, bias);

    let mut scalar_out = Vec::new();
    for backend in available_backends() {
        let mut got = vec![-777.0f32; m * n];
        linear_batch_int8_into_with_backend(backend, &a, m, k, &w_q, &scales, n, bias, &mut got);
        assert_all_finite(&got, &format!("linear {backend:?} m={m} k={k} n={n}"));

        let err_ref = max_abs_diff(&got, &expected);
        assert!(
            err_ref < 2e-4,
            "linear backend={backend:?} vs f64 ref (m={m}, k={k}, n={n}, bias={with_bias}): max_err={err_ref}"
        );
        let err_fp32 = max_abs_diff(&got, &fp32_ref);
        assert!(
            err_fp32 < 2e-4,
            "linear backend={backend:?} vs fp32 linear_batch (m={m}, k={k}, n={n}, bias={with_bias}): max_err={err_fp32}"
        );

        if backend == SimdBackend::Scalar {
            scalar_out = got;
        } else {
            let err_scalar = max_abs_diff(&got, &scalar_out);
            assert!(
                err_scalar < 1e-4,
                "linear backend={backend:?} vs scalar (m={m}, k={k}, n={n}, bias={with_bias}): max_err={err_scalar}"
            );
        }
    }

    // Also verify runtime-dispatched entry point matches expected.
    let mut dispatched = vec![-777.0f32; m * n];
    linear_batch_int8_into(&a, m, k, &w_q, &scales, n, bias, &mut dispatched);
    assert_all_finite(&dispatched, &format!("linear dispatched m={m} k={k} n={n}"));
    assert!(max_abs_diff(&dispatched, &expected) < 2e-4);
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn check_conv1d_case(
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
    let w_q = make_i8_weights(c_out * c_in_g * kernel_size, c_in + c_out + t_in);
    let scales = make_scales(c_out, kernel_size + groups);
    let bias_vec: Vec<f32> = (0..c_out)
        .map(|i| ((i as f32) * 0.31 - 0.5).sin() * 0.4)
        .collect();
    let bias = with_bias.then_some(bias_vec.as_slice());

    let (expected, exp_t_out) = conv1d_reference(
        &input,
        c_in,
        t_in,
        &w_q,
        &scales,
        bias,
        c_out,
        kernel_size,
        stride,
        padding,
        dilation,
        groups,
    );

    let fp32_ref = (groups == 1).then(|| {
        let w_f32 = dequantize_per_channel(&w_q, &scales, c_in_g * kernel_size);
        conv1d(
            &input,
            c_in,
            t_in,
            &w_f32,
            bias,
            c_out,
            kernel_size,
            stride,
            padding,
            dilation,
        )
        .0
    });

    let mut scalar_out = Vec::new();
    for backend in available_backends() {
        let mut got = vec![-999.0f32; c_out * exp_t_out];
        let got_t_out = conv1d_int8_into_with_backend(
            backend,
            &input,
            c_in,
            t_in,
            &w_q,
            &scales,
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
        assert_all_finite(
            &got,
            &format!(
                "conv1d {backend:?} c_in={c_in} c_out={c_out} t_in={t_in} k={kernel_size} s={stride} p={padding} d={dilation} g={groups}"
            ),
        );

        let err_ref = max_abs_diff(&got, &expected);
        assert!(
            err_ref < 5e-4,
            "conv1d backend={backend:?} vs f64 ref (c_in={c_in}, c_out={c_out}, t_in={t_in}, k={kernel_size}, s={stride}, p={padding}, d={dilation}, g={groups}, bias={with_bias}): max_err={err_ref}"
        );
        if let Some(ref fp32) = fp32_ref {
            let err_fp32 = max_abs_diff(&got, fp32);
            assert!(
                err_fp32 < 5e-4,
                "conv1d backend={backend:?} vs fp32 conv1d (c_in={c_in}, c_out={c_out}, t_in={t_in}, k={kernel_size}, s={stride}, p={padding}, d={dilation}, bias={with_bias}): max_err={err_fp32}"
            );
        }
        if backend == SimdBackend::Scalar {
            scalar_out = got;
        } else {
            let err_scalar = max_abs_diff(&got, &scalar_out);
            assert!(
                err_scalar < 2e-4,
                "conv1d backend={backend:?} vs scalar (c_in={c_in}, c_out={c_out}, t_in={t_in}, k={kernel_size}, s={stride}, p={padding}, d={dilation}, g={groups}, bias={with_bias}): max_err={err_scalar}"
            );
        }
    }

    // Verify runtime-dispatched entry point.
    let mut dispatched = vec![-999.0f32; c_out * exp_t_out];
    let got_t_out = conv1d_int8_into(
        &input,
        c_in,
        t_in,
        &w_q,
        &scales,
        bias,
        c_out,
        kernel_size,
        stride,
        padding,
        dilation,
        groups,
        &mut dispatched,
    );
    assert_eq!(got_t_out, exp_t_out);
    assert_all_finite(&dispatched, "conv1d dispatched");
    assert!(max_abs_diff(&dispatched, &expected) < 5e-4);
}

#[test]
fn matvec_int8_parity_and_edge_shapes() {
    let cases = [
        (0, 0),
        (0, 13),
        (7, 0),
        (1, 1),
        (1, 7),
        (3, 15),
        (4, 16),
        (5, 17),
        (7, 31),
        (8, 32),
        (9, 33),
        (15, 65),
        (17, 257),
        (67, 513),
    ];
    for (n, k) in cases {
        for with_bias in [true, false] {
            let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.19).cos() * 0.85).collect();
            let w_q = make_i8_weights(n * k, n * 3 + k);
            let scales = make_scales(n, k + 1);
            let bias_vec: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.23).sin() * 0.3).collect();
            let bias = with_bias.then_some(bias_vec.as_slice());

            let expected = linear_reference(&x, 1, k, &w_q, &scales, n, bias);
            let mut scalar_out = Vec::new();
            for backend in available_backends() {
                let mut got = vec![-555.0f32; n];
                matvec_int8_with_backend(backend, &w_q, &scales, bias, &x, &mut got);
                assert_all_finite(&got, &format!("matvec {backend:?} n={n} k={k}"));
                let err = max_abs_diff(&got, &expected);
                assert!(
                    err < 2e-4,
                    "matvec backend={backend:?} n={n} k={k} bias={with_bias}: max_err={err}"
                );
                if backend == SimdBackend::Scalar {
                    scalar_out = got;
                } else {
                    assert!(max_abs_diff(&got, &scalar_out) < 1e-4);
                }
            }

            let mut dispatched = vec![-555.0f32; n];
            matvec_int8(&w_q, &scales, bias, &x, &mut dispatched);
            assert!(max_abs_diff(&dispatched, &expected) < 2e-4);
        }
    }
}

#[test]
fn linear_batch_int8_edge_and_tiled_shapes() {
    #[cfg(not(miri))]
    let shapes = [
        // Zero dimensions
        (0, 8, 8),
        (4, 0, 8),
        (4, 8, 0),
        // Single-frame T=1 (matvec fast path)
        (1, 1, 1),
        (1, 17, 13),
        (1, 257, 33),
        // Odd/small batch & feature dimensions
        (2, 5, 7),
        (3, 9, 15),
        (4, 16, 16),
        (5, 17, 19),
        (7, 33, 25),
        // Multi-KC (K > 256) with odd & even N
        (7, 256, 17),
        (7, 257, 17),
        (9, 300, 23),
        (13, 513, 33),
        // Large T hitting KC=256 and Rayon parallel row-chunking (ops >= 65_536 && m >= 8)
        (256, 33, 19),
        (300, 41, 29),
        (32, 300, 67),
        (17, 260, 45),
    ];
    #[cfg(miri)]
    let shapes = [
        (0, 8, 8),
        (4, 0, 8),
        (4, 8, 0),
        (1, 1, 1),
        (1, 17, 13),
        (2, 5, 7),
        (3, 9, 15),
        (4, 16, 16),
        (5, 17, 19),
        (7, 257, 17),
        (16, 64, 67),
    ];
    for (m, k, n) in shapes {
        check_linear_case(m, k, n, true);
        check_linear_case(m, k, n, false);
    }
}

#[test]
fn linear_batch_int8_extreme_i8_bounds() {
    // Verify i8::MIN (-128) and i8::MAX (127) do not overflow or diverge across backends.
    let m = 9;
    let k = 273;
    let n = 19;
    let a: Vec<f32> = (0..m * k)
        .map(|i| if i % 2 == 0 { 1.25 } else { -0.75 })
        .collect();
    let w_q: Vec<i8> = (0..n * k)
        .map(|i| match i % 3 {
            0 => i8::MIN,
            1 => i8::MAX,
            _ => 0,
        })
        .collect();
    let scales: Vec<f32> = (0..n).map(|i| 0.005 * ((i + 1) as f32)).collect();
    let bias: Vec<f32> = (0..n).map(|i| -0.1 * (i as f32)).collect();

    let expected = linear_reference(&a, m, k, &w_q, &scales, n, Some(&bias));
    for backend in available_backends() {
        let mut got = vec![0.0f32; m * n];
        linear_batch_int8_into_with_backend(
            backend,
            &a,
            m,
            k,
            &w_q,
            &scales,
            n,
            Some(&bias),
            &mut got,
        );
        assert_all_finite(&got, &format!("extreme i8 linear {backend:?}"));
        let err = max_abs_diff(&got, &expected);
        assert!(
            err < 1e-3,
            "extreme i8 linear backend={backend:?}: max_err={err}"
        );
    }
}

#[test]
fn conv1d_int8_odd_and_even_channels_and_lengths() {
    #[cfg(not(miri))]
    let shapes = [
        (1, 1, 1, 1, 1, 0, 1),
        (1, 1, 7, 3, 1, 1, 1),
        (3, 2, 15, 3, 1, 1, 1),
        (5, 3, 16, 3, 1, 1, 1),
        (7, 5, 17, 3, 1, 1, 1),
        (9, 13, 33, 5, 1, 2, 1),
        (16, 22, 255, 7, 1, 3, 1),
        (16, 22, 256, 7, 1, 3, 1),
        (16, 22, 257, 7, 1, 3, 1),
        (13, 17, 300, 5, 1, 2, 1),
        (17, 19, 513, 3, 1, 1, 1),
        (12, 11, 25, 1, 1, 0, 1), // pointwise k=1, pad=0
    ];
    #[cfg(miri)]
    let shapes = [
        (1, 1, 1, 1, 1, 0, 1),
        (1, 1, 7, 3, 1, 1, 1),
        (3, 2, 15, 3, 1, 1, 1),
        (5, 3, 16, 3, 1, 1, 1),
        (7, 5, 17, 3, 1, 1, 1),
        (9, 13, 33, 5, 1, 2, 1),
        (5, 7, 260, 3, 1, 1, 1),
        (12, 11, 25, 1, 1, 0, 1),
    ];
    for (c_in, c_out, t_in, k, s, p, d) in shapes {
        check_conv1d_case(c_in, c_out, t_in, k, s, p, d, 1, true);
        check_conv1d_case(c_in, c_out, t_in, k, s, p, d, 1, false);
    }
}

#[test]
fn conv1d_int8_dilation_padding_and_stride() {
    let cases = [
        // Dilated generator-style convolutions
        (12, 12, 31, 3, 1, 3, 3),
        (12, 15, 65, 7, 1, 9, 3),
        (10, 14, 130, 11, 1, 25, 5),
        // Heavy padding / short sequence where every frame is a boundary frame
        (5, 7, 6, 7, 1, 12, 3),
        (4, 6, 4, 3, 1, 0, 1),
        // Stride > 1 (exercises dot4_i8 SIMD for k=8, 9, 11 and scalar/general for dilated)
        (10, 12, 64, 8, 4, 2, 1),
        (9, 11, 53, 9, 2, 4, 1),
        (8, 13, 55, 3, 3, 2, 2),
        (6, 5, 300, 4, 2, 1, 1),
    ];
    for (c_in, c_out, t_in, k, s, p, d) in cases {
        check_conv1d_case(c_in, c_out, t_in, k, s, p, d, 1, true);
        check_conv1d_case(c_in, c_out, t_in, k, s, p, d, 1, false);
    }
}

#[test]
fn conv1d_int8_grouped_and_depthwise() {
    let cases = [
        // groups == 2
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
        check_conv1d_case(c_in, c_out, t_in, k, s, p, d, g, true);
        check_conv1d_case(c_in, c_out, t_in, k, s, p, d, g, false);
    }
}

#[test]
fn conv1d_int8_parallel_tile_and_parallel_channel_paths() {
    // Parallel over time tiles (num_tiles >= 4)
    check_conv1d_case(16, 22, 1050, 3, 1, 1, 1, 1, true);
    check_conv1d_case(16, 22, 1050, 7, 1, 9, 3, 1, false);
    // Parallel over 4-ch output blocks (num_tiles < 4 && c_out >= 8 && work >= 32768)
    check_conv1d_case(32, 34, 60, 3, 1, 1, 1, 1, true);
    check_conv1d_case(32, 33, 60, 5, 2, 2, 1, 1, false);
}
