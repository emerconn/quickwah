//! Mandatory encoder numerical parity verification gate against Cactus Whistle golden fixtures.

use std::fs;
use std::path::{Path, PathBuf};

use whistle_engine::WhistleModel;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crate lives under <repo>/crates/whistle-engine")
        .to_path_buf()
}

/// Minimal 16-bit PCM mono WAV reader (parses RIFF/WAVE chunks cleanly).
fn read_wav_f32(path: &Path) -> Vec<f32> {
    let data = fs::read(path).expect("read wav fixture");
    assert!(data.len() >= 44 && &data[0..4] == b"RIFF" && &data[8..12] == b"WAVE");

    let mut pos = 12usize;
    while pos + 8 <= data.len() {
        let chunk_id = &data[pos..pos + 4];
        let chunk_size =
            u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]])
                as usize;
        pos += 8;
        if chunk_id == b"data" {
            let pcm_bytes = &data[pos..pos + chunk_size];
            let mut out = Vec::with_capacity(chunk_size / 2);
            for chunk in pcm_bytes.chunks_exact(2) {
                let s = i16::from_le_bytes([chunk[0], chunk[1]]);
                out.push(f32::from(s) / 32768.0);
            }
            return out;
        }
        pos += chunk_size + (chunk_size & 1);
    }
    panic!("no data chunk found in {}", path.display());
}

fn read_embed_f32(path: &Path) -> Vec<f32> {
    let data = fs::read(path).expect("read embed.f32 fixture");
    assert_eq!(data.len() % 4, 0);
    data.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

struct ParityMetrics {
    max_abs_diff: f32,
    rmse: f64,
    cosine_sim: f64,
}

fn compute_metrics(actual: &[f32], expected: &[f32]) -> ParityMetrics {
    assert_eq!(actual.len(), expected.len());
    let mut max_abs_diff = 0.0f32;
    let mut sq_err = 0.0f64;
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;

    for (&a, &b) in actual.iter().zip(expected.iter()) {
        let diff = (a - b).abs();
        if diff > max_abs_diff {
            max_abs_diff = diff;
        }
        let af = f64::from(a);
        let bf = f64::from(b);
        let d = af - bf;
        sq_err += d * d;
        dot += af * bf;
        norm_a += af * af;
        norm_b += bf * bf;
    }

    let rmse = (sq_err / (actual.len() as f64)).sqrt();
    let cosine_sim = dot / (norm_a.sqrt() * norm_b.sqrt());
    ParityMetrics {
        max_abs_diff,
        rmse,
        cosine_sim,
    }
}

#[test]
fn tokenizer_and_model_metadata_parity() {
    let model_path = repo_root().join("models/whistle.cact");
    if !model_path.is_file() {
        eprintln!("skipping: {} not present", model_path.display());
        return;
    }

    let model = WhistleModel::from_file(&model_path).expect("load whistle.cact");
    let tok = &model.cact().tokenizer;

    assert_eq!(tok.vocab_size(), 8199);
    assert_eq!(tok.pad_id, 0);
    assert_eq!(tok.eos_id, 1);
    assert_eq!(tok.bos_id, 2);
    assert_eq!(tok.unk_id, 3);
    assert!(!tok.add_dummy_prefix);
    assert!(tok.byte_fallback);

    assert_eq!(tok.piece(8192).map(|p| p.surface.as_str()), Some("<|en|>"));
    assert_eq!(tok.piece(8198).map(|p| p.surface.as_str()), Some("<|pl|>"));

    // Encode/decode roundtrip on sample transcripts
    for sample in [
        "And so my fellow Americans.",
        " fellow Americans",
        "country",
        "hello world",
    ] {
        let ids = tok.encode(sample);
        assert_ne!(ids.len(), 0);
        assert_eq!(tok.decode(&ids), sample);
    }
}

#[test]
fn encoder_embed_parity_against_golden_fixtures() {
    let root = repo_root();
    let model_path = root.join("models/whistle.cact");
    if !model_path.is_file() {
        eprintln!("skipping: {} not present", model_path.display());
        return;
    }

    let model = WhistleModel::from_file(&model_path).expect("load whistle.cact");
    let mut ws = model.new_workspace();

    let cases = [
        ("jfk_short", 47usize, false),
        ("jfk", 138usize, false),
        ("silence", 13usize, true),
    ];

    for (name, expected_frames, expected_silence) in cases {
        let wav_path = root.join(format!("tests/fixtures/{name}.wav"));
        let embed_path = root.join(format!("tests/fixtures/{name}.embed.f32"));
        let pcm = read_wav_f32(&wav_path);
        let expected = read_embed_f32(&embed_path);

        // Verify silence gate classification
        let feat = model.frontend().extract(&pcm, &model.cact().mel_filterbank);
        assert_eq!(
            feat.is_silence, expected_silence,
            "{name}: silence gate mismatch (band_db_range={:.3} dB)",
            feat.band_db_range
        );

        let actual = model.embed(&pcm, &mut ws).expect("embed");
        assert_eq!(
            actual.len(),
            expected_frames * 512,
            "{name}: unexpected embedding length"
        );
        assert_eq!(actual.len(), expected.len());

        let m = compute_metrics(&actual, &expected);
        eprintln!(
            "[parity] {name}: frames={expected_frames}, max_abs_diff={:.6}, rmse={:.6}, cosine_sim={:.8}, band_db_range={:.2} dB",
            m.max_abs_diff, m.rmse, m.cosine_sim, feat.band_db_range
        );

        assert!(
            m.cosine_sim > 0.999,
            "{name}: cosine similarity {:.8} <= 0.999 (max_diff={:.6}, rmse={:.6})",
            m.cosine_sim,
            m.max_abs_diff,
            m.rmse
        );
        assert!(
            m.rmse < 0.03,
            "{name}: rmse {:.6} >= 0.03 (max_diff={:.6})",
            m.rmse,
            m.max_abs_diff
        );
    }

    // Verify cross-attention pre-projection helper runs cleanly on jfk_short
    let pcm = read_wav_f32(&root.join("tests/fixtures/jfk_short.wav"));
    let emb = model.embed(&pcm, &mut ws).expect("embed jfk_short");
    let cache =
        whistle_engine::encoder::prepare_cross_attention(model.cact(), &emb, 47, &mut ws.encoder);
    assert_eq!(cache.frames, 47);
    assert_eq!(cache.k.len(), 8);
    assert_eq!(cache.v.len(), 8);
    assert_eq!(cache.k[0].len(), 47 * 384);
    assert_eq!(cache.k_scales[0].len(), 47 * 8);
    assert_eq!(cache.v[0].len(), 47 * 512);
    assert_eq!(cache.v_scales[0].len(), 47 * 8);
    assert!(cache.k_scales[0].iter().all(|v| v.is_finite()));
    assert!(cache.v_scales[0].iter().all(|v| v.is_finite()));
}

#[test]
fn encoder_and_cross_attention_serial_vs_parallel_bit_exact_parity() {
    let root = repo_root();
    let model_path = root.join("models/whistle.cact");
    if !model_path.is_file() {
        eprintln!("skipping: {} not present", model_path.display());
        return;
    }

    let model = WhistleModel::from_file(&model_path).expect("load whistle.cact");
    let pool_1t = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("build 1T rayon pool");
    let pool_8t = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .expect("build 8T rayon pool");

    let mut ws_1t = model.new_workspace();
    let mut ws_8t = model.new_workspace();

    for wav_name in ["jfk_short.wav", "jfk.wav"] {
        let pcm = read_wav_f32(&root.join("tests/fixtures").join(wav_name));

        let (emb_1t, cross_1t) = pool_1t.install(|| {
            let emb = model.embed(&pcm, &mut ws_1t).expect("1T embed");
            let frames = emb.len() / model.cact().header.d_model;
            let cross = whistle_engine::encoder::prepare_cross_attention(
                model.cact(),
                &emb,
                frames,
                &mut ws_1t.encoder,
            );
            (emb, cross)
        });

        let (emb_8t, cross_8t) = pool_8t.install(|| {
            let emb = model.embed(&pcm, &mut ws_8t).expect("8T embed");
            let frames = emb.len() / model.cact().header.d_model;
            let cross = whistle_engine::encoder::prepare_cross_attention(
                model.cact(),
                &emb,
                frames,
                &mut ws_8t.encoder,
            );
            (emb, cross)
        });

        assert_eq!(emb_1t.len(), emb_8t.len());
        for (i, (&a, &b)) in emb_1t.iter().zip(emb_8t.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{wav_name}: encoder embedding bit mismatch at {i}: 1T={a}, 8T={b}"
            );
        }

        assert_eq!(cross_1t.frames, cross_8t.frames);
        for l in 0..cross_1t.k.len() {
            assert_eq!(
                cross_1t.k[l], cross_8t.k[l],
                "{wav_name}: cross K int8 mismatch layer={l}"
            );
            for (i, (&a, &b)) in cross_1t.k_scales[l]
                .iter()
                .zip(cross_8t.k_scales[l].iter())
                .enumerate()
            {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{wav_name}: cross K scale mismatch layer={l} idx={i}: 1T={a}, 8T={b}"
                );
            }
            assert_eq!(
                cross_1t.v[l], cross_8t.v[l],
                "{wav_name}: cross V int8 mismatch layer={l}"
            );
            for (i, (&a, &b)) in cross_1t.v_scales[l]
                .iter()
                .zip(cross_8t.v_scales[l].iter())
                .enumerate()
            {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{wav_name}: cross V scale mismatch layer={l} idx={i}: 1T={a}, 8T={b}"
                );
            }
        }
    }
}
