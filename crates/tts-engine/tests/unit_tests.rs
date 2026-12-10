//! Offline unit tests for `tts-engine` (no model files required in CI).

#![allow(
    clippy::cast_possible_wrap,
    clippy::many_single_char_names,
    clippy::similar_names
)]

use std::collections::HashMap;

use tts_engine::frontend::{
    END_TOKEN_ID, postprocess_chunk, samples_to_pcm16, split_sentences, tokenize_with_vocab,
};
use tts_engine::kernels::{
    BiLstmWeights, LstmDirWeights, adain1d, axpy_f32, axpy4_f32, bilstm, conv_transpose1d, conv1d,
    dot_f32, gelu_new_inplace, interpolate_linear_1d, layer_norm_inplace, leaky_relu_inplace,
    linear_batch, reflection_pad_left_1, snake1d_inplace, upsample_nearest_1d,
};
use tts_engine::stft::{SimpleRng, SourceModuleHnNsf, TorchStft};
use tts_engine::weights::{SafeTensors, parse_npy_f32_2d, parse_npz_bytes};

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "slice length mismatch");
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn simd_dot_and_axpy_match_scalar() {
    #[cfg(miri)]
    let lengths: &[usize] = &[1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65];
    #[cfg(not(miri))]
    let lengths: &[usize] = &[1, 3, 4, 7, 8, 15, 16, 17, 63, 129, 513];
    for &len in lengths {
        let a: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.13).sin()).collect();
        let b: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.27).cos()).collect();
        let expected: f32 = a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum();
        let got = dot_f32(&a, &b);
        assert!(
            (got - expected).abs() < 1e-4,
            "len={len}: got={got}, expected={expected}"
        );

        let mut dst_simd = a.clone();
        let mut dst_ref = a.clone();
        axpy_f32(&mut dst_simd, &b, -0.75);
        for (d, &s) in dst_ref.iter_mut().zip(b.iter()) {
            *d += -0.75 * s;
        }
        assert!(max_abs_diff(&dst_simd, &dst_ref) < 1e-5);

        let c: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.05).sin()).collect();
        let d: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.09).cos()).collect();
        let mut dst4_simd = a.clone();
        let mut dst4_ref = a.clone();
        axpy4_f32(&mut dst4_simd, &a, 0.3, &b, -0.5, &c, 0.7, &d, -0.2);
        for i in 0..len {
            dst4_ref[i] += 0.3 * a[i] - 0.5 * b[i] + 0.7 * c[i] - 0.2 * d[i];
        }
        assert!(max_abs_diff(&dst4_simd, &dst4_ref) < 1e-5);
    }
}

#[test]
fn conv1d_standard_and_dilated_match_naive() {
    let c_in = 10;
    let c_out = 12;
    let t_in = 25;
    let k = 3;
    let input: Vec<f32> = (0..c_in * t_in)
        .map(|i| ((i as f32) * 0.11).sin())
        .collect();
    let weight: Vec<f32> = (0..c_out * c_in * k)
        .map(|i| ((i as f32) * 0.17).cos() * 0.3)
        .collect();
    let bias: Vec<f32> = (0..c_out).map(|i| (i as f32) * 0.05 - 0.2).collect();

    for (stride, dilation) in [(1, 1), (1, 3), (1, 5), (2, 1)] {
        let pad = (k * dilation - dilation) / 2;
        let (got, t_out) = conv1d(
            &input,
            c_in,
            t_in,
            &weight,
            Some(&bias),
            c_out,
            k,
            stride,
            pad,
            dilation,
        );
        let eff_k = dilation * (k - 1) + 1;
        let exp_t = (t_in + 2 * pad - eff_k) / stride + 1;
        assert_eq!(t_out, exp_t);
        let mut expected = vec![0.0f32; c_out * t_out];
        for co in 0..c_out {
            for t in 0..t_out {
                let mut acc = bias[co];
                for ci in 0..c_in {
                    for ki in 0..k {
                        let ti = (t * stride + ki * dilation) as isize - pad as isize;
                        if ti >= 0 && (ti as usize) < t_in {
                            acc +=
                                weight[(co * c_in + ci) * k + ki] * input[ci * t_in + ti as usize];
                        }
                    }
                }
                expected[co * t_out + t] = acc;
            }
        }
        assert!(
            max_abs_diff(&got, &expected) < 1e-4,
            "stride={stride}, dilation={dilation}"
        );
    }
}

#[test]
fn conv_transpose1d_standard_and_depthwise_match_naive() {
    let c_in = 8;
    let c_out = 4;
    let t_in = 12;
    let k = 6;
    let stride = 3;
    let pad = 1;
    let input: Vec<f32> = (0..c_in * t_in)
        .map(|i| ((i as f32) * 0.07).sin())
        .collect();
    let weight: Vec<f32> = (0..c_in * c_out * k)
        .map(|i| ((i as f32) * 0.13).cos() * 0.25)
        .collect();
    let bias: Vec<f32> = (0..c_out).map(|i| (i as f32) * 0.1).collect();

    let (got, t_out) = conv_transpose1d(
        &input,
        c_in,
        t_in,
        &weight,
        Some(&bias),
        c_out,
        k,
        stride,
        pad,
        0,
        1,
    );
    let mut expected = vec![0.0f32; c_out * t_out];
    for co in 0..c_out {
        for t in 0..t_out {
            expected[co * t_out + t] = bias[co];
        }
    }
    for ci in 0..c_in {
        for ti in 0..t_in {
            let x = input[ci * t_in + ti];
            for co in 0..c_out {
                for ki in 0..k {
                    let to = (ti * stride + ki) as isize - pad as isize;
                    if to >= 0 && (to as usize) < t_out {
                        expected[co * t_out + to as usize] +=
                            x * weight[(ci * c_out + co) * k + ki];
                    }
                }
            }
        }
    }
    assert!(max_abs_diff(&got, &expected) < 1e-4);

    // Depthwise (groups == c_in)
    let dw_w: Vec<f32> = (0..c_in * 3).map(|i| (i as f32) * 0.05).collect();
    let dw_b: Vec<f32> = vec![0.1; c_in];
    let (dw_got, dw_t) = conv_transpose1d(
        &input,
        c_in,
        t_in,
        &dw_w,
        Some(&dw_b),
        c_in,
        3,
        2,
        1,
        1,
        c_in,
    );
    assert_eq!(dw_t, t_in * 2);
    assert_eq!(dw_got.len(), c_in * dw_t);
}

#[test]
fn linear_bilstm_adain_snake_and_stft_roundtrip() {
    // Linear batch
    let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let w = vec![1.0, 0.0, -1.0, 0.5, 0.5, 0.5];
    let b = vec![0.25, -0.25];
    let out = linear_batch(&a, 2, 3, &w, 2, Some(&b));
    assert!((out[0] - (-1.75)).abs() < 1e-5);
    assert!((out[1] - 2.75).abs() < 1e-5);

    // BiLSTM sanity (zero weights -> zero output)
    let lstm = BiLstmWeights {
        input_size: 4,
        hidden_size: 2,
        fwd: LstmDirWeights {
            w_ih: vec![0.0; 8 * 4],
            w_hh: vec![0.0; 8 * 2],
            bias: vec![0.0; 8],
        },
        rev: LstmDirWeights {
            w_ih: vec![0.0; 8 * 4],
            w_hh: vec![0.0; 8 * 2],
            bias: vec![0.0; 8],
        },
    };
    let y = bilstm(&[1.0; 3 * 4], 3, &lstm);
    assert_eq!(y.len(), 3 * 4);
    assert!(y.iter().all(|&v| v.abs() < 1e-6));

    // AdaIN1d & Snake1D & GELU & LeakyReLU & LayerNorm
    let mut v = vec![-1.0, 0.0, 1.0, 2.0];
    leaky_relu_inplace(&mut v, 0.2);
    assert!((v[0] - (-0.2)).abs() < 1e-6);
    gelu_new_inplace(&mut v);
    assert!(v[3] > 1.9);
    layer_norm_inplace(&mut v, 1, 4, None, None, 1e-5);
    let mean: f32 = v.iter().sum::<f32>() / 4.0;
    assert!(mean.abs() < 1e-5);

    let mut sn = vec![0.5, -0.5, 1.0, -1.0];
    snake1d_inplace(&mut sn, 2, 2, &[2.0, 0.5]);
    assert!((sn[0] - (0.5 + 0.5 * (1.0f32).sin().powi(2))).abs() < 1e-6);

    let adain_out = adain1d(
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        2,
        3,
        &[1.0, 0.0],
        &[0.0; 4 * 2],
        &[0.0, 0.0, 1.0, -1.0],
        None,
        None,
    );
    assert!((adain_out[1] - 1.0).abs() < 1e-4);
    assert!((adain_out[4] - (-1.0)).abs() < 1e-4);

    // Interpolation & padding
    let up = upsample_nearest_1d(&[1.0, 2.0], 1, 2, 3);
    assert_eq!(up, vec![1.0, 1.0, 1.0, 2.0, 2.0, 2.0]);
    let lin = interpolate_linear_1d(&[0.0, 1.0], 1, 2, 4);
    assert_eq!(lin.len(), 4);
    let pad = reflection_pad_left_1(&[10.0, 20.0, 30.0], 1, 3);
    assert_eq!(pad, vec![20.0, 10.0, 20.0, 30.0]);

    // TorchStft exact roundtrip (n_fft=20, hop=5)
    let stft = TorchStft::new(20, 5);
    let sig: Vec<f32> = (0..600)
        .map(|i| (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 24_000.0).sin() * 0.5)
        .collect();
    let (mag, phase, n_frames) = stft.transform(&sig);
    assert_eq!(n_frames, 600 / 5 + 1);
    let rec = stft.inverse(&mag, &phase, n_frames);
    assert_eq!(rec.len(), sig.len());
    assert!(
        max_abs_diff(&sig, &rec) < 1e-4,
        "STFT roundtrip err={}",
        max_abs_diff(&sig, &rec)
    );

    // Deterministic SourceModuleHnNsf
    let src = SourceModuleHnNsf {
        sampling_rate: 24_000.0,
        upsample_scale: 300,
        harmonic_num: 8,
        sine_amp: 0.1,
        noise_std: 0.003,
        voiced_threshold: 10.0,
        linear_weight: vec![0.1; 9],
        linear_bias: 0.0,
    };
    let mut rng1 = SimpleRng::new(0);
    let mut rng2 = SimpleRng::new(0);
    let h1 = src.forward(&[0.0, 180.0, 200.0, 0.0], true, &mut rng1);
    let h2 = src.forward(&[0.0, 180.0, 200.0, 0.0], true, &mut rng2);
    assert_eq!(h1.len(), 1200);
    assert_eq!(h1, h2);
}

#[test]
fn safetensors_weight_norm_and_npy_npz_parsers() {
    // Build a synthetic safetensors with weight_g and weight_v
    let g_bytes: Vec<u8> = [2.0f32, 3.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let v_bytes: Vec<u8> = [3.0f32, 4.0, 0.0, 5.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let hdr = r#"{"conv.weight_g":{"dtype":"F32","shape":[2,1,1],"data_offsets":[0,8]},"conv.weight_v":{"dtype":"F32","shape":[2,1,2],"data_offsets":[8,24]}}"#;
    let mut st_bytes = (hdr.len() as u64).to_le_bytes().to_vec();
    st_bytes.extend_from_slice(hdr.as_bytes());
    st_bytes.extend_from_slice(&g_bytes);
    st_bytes.extend_from_slice(&v_bytes);

    let st = SafeTensors::from_bytes(st_bytes).expect("parse safetensors");
    let (w, shape) = st.get_weight_norm("conv").expect("fold weight_norm");
    assert_eq!(shape, vec![2, 1, 2]);
    // Row 0: ||[3,4]||=5, scaled by 2 -> [1.2, 1.6]; Row 1: ||[0,5]||=5, scaled by 3 -> [0.0, 3.0]
    assert!(max_abs_diff(&w, &[1.2, 1.6, 0.0, 3.0]) < 1e-6);

    // Synthetic .npy v1.0
    let mut npy = b"\x93NUMPY\x01\x00".to_vec();
    let dict = b"{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }\n";
    npy.extend_from_slice(&(dict.len() as u16).to_le_bytes());
    npy.extend_from_slice(dict);
    for v in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0] {
        npy.extend_from_slice(&v.to_le_bytes());
    }
    let pack = parse_npy_f32_2d(&npy).expect("parse npy");
    assert_eq!(pack.rows, 2);
    assert_eq!(pack.cols, 3);
    assert_eq!(pack.style_for_tokens(1), &[1.0, 2.0, 3.0]);
    assert_eq!(pack.style_for_tokens(99), &[4.0, 5.0, 6.0]);

    // Wrap into a minimal stored ZIP (.npz)
    let fname = b"eleanor.npy";
    let mut zip = Vec::new();
    // Local file header
    zip.extend_from_slice(&[0x50, 0x4b, 0x03, 0x04]);
    zip.extend_from_slice(&20u16.to_le_bytes()); // version
    zip.extend_from_slice(&0u16.to_le_bytes()); // flags
    zip.extend_from_slice(&0u16.to_le_bytes()); // method = stored
    zip.extend_from_slice(&0u32.to_le_bytes()); // time/date
    zip.extend_from_slice(&0u32.to_le_bytes()); // crc
    zip.extend_from_slice(&(npy.len() as u32).to_le_bytes());
    zip.extend_from_slice(&(npy.len() as u32).to_le_bytes());
    zip.extend_from_slice(&(fname.len() as u16).to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes()); // extra len
    zip.extend_from_slice(fname);
    zip.extend_from_slice(&npy);
    let cd_offset = zip.len() as u32;
    // Central directory header
    zip.extend_from_slice(&[0x50, 0x4b, 0x01, 0x02]);
    zip.extend_from_slice(&20u16.to_le_bytes());
    zip.extend_from_slice(&20u16.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&0u32.to_le_bytes());
    zip.extend_from_slice(&0u32.to_le_bytes());
    zip.extend_from_slice(&(npy.len() as u32).to_le_bytes());
    zip.extend_from_slice(&(npy.len() as u32).to_le_bytes());
    zip.extend_from_slice(&(fname.len() as u16).to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&0u32.to_le_bytes());
    zip.extend_from_slice(&0u32.to_le_bytes()); // lfh offset
    zip.extend_from_slice(fname);
    let cd_size = (zip.len() as u32) - cd_offset;
    // EOCD
    zip.extend_from_slice(&[0x50, 0x4b, 0x05, 0x06]);
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&1u16.to_le_bytes());
    zip.extend_from_slice(&1u16.to_le_bytes());
    zip.extend_from_slice(&cd_size.to_le_bytes());
    zip.extend_from_slice(&cd_offset.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());

    let map = parse_npz_bytes(&zip).expect("parse npz");
    assert!(map.contains_key("eleanor"));
    assert_eq!(map["eleanor"].data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
}

#[test]
fn tokenizer_sentence_split_and_postprocessing() {
    let mut vocab = HashMap::new();
    vocab.insert('a', 43);
    vocab.insert(',', 3);
    vocab.insert(' ', 16);
    assert_eq!(
        tokenize_with_vocab("a (a)", &vocab),
        vec![0, 43, 16, 3, 43, 3, END_TOKEN_ID, 0]
    );

    let sents = split_sentences("Turned on the lights. Temperature is 72.5 degrees! Done?");
    assert_eq!(
        sents,
        vec![
            "Turned on the lights.",
            "Temperature is 72.5 degrees!",
            "Done?"
        ]
    );

    let wav = vec![1.5f32; 6000];
    let durs = vec![2, 5, 3]; // sum=10, spf=600 -> trail=(3-1)*600=1200 -> len=4800
    let post = postprocess_chunk(&wav, &durs, true);
    assert_eq!(post.len(), 4800);
    assert!(post[0].abs() < 1e-6);
    assert!(post[post.len() - 1].abs() < 1e-6);
    assert!((post[2400] - 1.0).abs() < 1e-6);

    let pcm = samples_to_pcm16(&[-1.5, -1.0, 0.0, 1.0, 1.5]);
    assert_eq!(pcm, vec![-32_767, -32_767, 0, 32_767, 32_767]);
}

#[test]
fn confirmation_replies_phonemize_cleanly() {
    assert_eq!(
        tts_engine::frontend::normalize_tts_text("Outside is 34 °F and clear night."),
        "Outside is 34 degrees Fahrenheit and clear night."
    );
    assert_eq!(
        tts_engine::frontend::normalize_tts_text("Inside is 21°C."),
        "Inside is 21 degrees Celsius."
    );
    assert_eq!(
        tts_engine::frontend::normalize_tts_text("Set all lights to 1%."),
        "Set all lights to 1%."
    );

    let fe = tts_engine::frontend::EnglishFrontend::from_vocab(HashMap::new())
        .expect("init EnglishFrontend");
    for (reply, expected_phoneme_substr) in [
        ("Set all lights to 1%.", "pəɹsˈɛnt"),
        ("Outside is 34 °F and clear night.", "dəɡɹˈiz"),
        ("Set the Thermostat to fan only.", "ˈOnli"),
    ] {
        let chunks = fe.phonemize_chunks(reply);
        eprintln!("[tts-g2p] {reply:?} => {chunks:?}");
        assert!(!chunks.is_empty(), "empty phoneme chunks for {reply:?}");
        let joined = chunks.join(" ");
        assert!(
            !joined.contains('%') && !joined.contains('°'),
            "raw symbol leaked into phonemes for {reply:?}: {joined:?}"
        );
        assert!(
            joined.contains(expected_phoneme_substr),
            "expected {expected_phoneme_substr:?} in phonemes for {reply:?}, got {joined:?}"
        );
    }
}
