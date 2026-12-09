//! Layer-by-layer golden parity test against `PyTorch` `TorchModel` fixtures.
//!
//! Run with:
//! ```text
//! KITTEN_GOLDEN_DIR=/tmp/kitten_golden KITTEN_REF_DIR=/tmp/kitten_ref \
//!   cargo test --release -p tts-engine --test golden_parity -- --ignored --nocapture
//! ```

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use tts_engine::{TtsEngine, TtsWorkspace, postprocess_chunk};

#[derive(Debug, Deserialize)]
struct GoldenMeta {
    text: String,
    phonemes: String,
    tokens: Vec<usize>,
    voice: String,
    speed: f32,
    durations: Vec<usize>,
}

fn read_f32_file(path: &Path) -> Vec<f32> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn report_tensor(name: &str, got: &[f32], golden: &[f32]) -> (f32, f64) {
    assert_eq!(
        got.len(),
        golden.len(),
        "{name}: length mismatch (got {} vs golden {})",
        got.len(),
        golden.len()
    );
    let mut max_err = 0.0f32;
    let mut sum_sq = 0.0f64;
    for (&a, &b) in got.iter().zip(golden.iter()) {
        let diff = (a - b).abs();
        if diff > max_err {
            max_err = diff;
        }
        sum_sq += f64::from(diff) * f64::from(diff);
    }
    let rmse = (sum_sq / (got.len() as f64)).sqrt();
    println!(
        "  {name:<22} len={:<7} max_abs_err={max_err:.6e}  rmse={rmse:.6e}",
        got.len()
    );
    (max_err, rmse)
}

fn check_tensor(name: &str, got: &[f32], golden: &[f32], tol: f32) -> f32 {
    let (max_err, _) = report_tensor(name, got, golden);
    assert!(
        max_err < tol,
        "{name}: max_abs_err {max_err:.6e} >= tol {tol:.6e}"
    );
    max_err
}

#[allow(clippy::too_many_lines)]
fn verify_variant(variant: &str, model_dir: &Path, golden_dir: &Path) {
    println!("\n=== Golden Parity: {variant} ===");
    let meta: GoldenMeta = serde_json::from_str(
        &fs::read_to_string(golden_dir.join("meta.json")).expect("read meta.json"),
    )
    .expect("parse meta.json");

    let engine = TtsEngine::load_from_dir(model_dir).expect("load TtsEngine");

    // 1. Check loqui-g2p output vs upstream phonemes (informational + tokenization parity)
    let rust_ps = engine.frontend().phonemize(&meta.text);
    println!("  upstream phonemes: {:?}", meta.phonemes);
    println!("  loqui-g2p output : {rust_ps:?}");
    let rust_tokens = engine.frontend().tokenize_phonemes(&meta.phonemes);
    assert_eq!(rust_tokens, meta.tokens, "{variant}: token ID mismatch");

    // 2. Check style vector
    let style_ref = read_f32_file(&golden_dir.join("style.f32"));
    let style_got = engine
        .voice_pack(Some(&meta.voice))
        .expect("voice")
        .style_for_tokens(meta.tokens.len());
    check_tensor("style", style_got, &style_ref, 1e-6);

    // 3. Run full forward pass with zero_noise = true
    let trace = engine
        .synthesize_tokens(&meta.tokens, Some(&meta.voice), meta.speed, true)
        .expect("synthesize_tokens");

    check_tensor(
        "01_text_encoder",
        &trace.text_encoder,
        &read_f32_file(&golden_dir.join("01_text_encoder.f32")),
        1e-4,
    );
    check_tensor(
        "02_albert",
        &trace.albert,
        &read_f32_file(&golden_dir.join("02_albert.f32")),
        1e-4,
    );
    check_tensor(
        "03_bert_encoder",
        &trace.bert_encoder,
        &read_f32_file(&golden_dir.join("03_bert_encoder.f32")),
        1e-4,
    );
    check_tensor(
        "04_duration_enc",
        &trace.duration_enc,
        &read_f32_file(&golden_dir.join("04_duration_enc.f32")),
        1e-4,
    );
    assert_eq!(
        trace.durations, meta.durations,
        "{variant}: integer durations mismatch!"
    );
    println!(
        "  05_durations           EXACT MATCH ({} tokens, sum={})",
        trace.durations.len(),
        trace.durations.iter().sum::<usize>()
    );

    // 06_f0 is pitch in Hz (~200-300 Hz, where 1 f32 ULP ≈ 1.5e-5; even exact f64 GEMM
    // differs from PyTorch FP32 MKL by 1.60e-4, i.e. < 1e-6 relative error).
    check_tensor(
        "06_f0",
        &trace.f0,
        &read_f32_file(&golden_dir.join("06_f0.f32")),
        2e-4,
    );
    check_tensor(
        "07_n",
        &trace.n,
        &read_f32_file(&golden_dir.join("07_n.f32")),
        1e-4,
    );
    check_tensor(
        "08_decoder_pre_gen",
        &trace.decoder_pre_gen,
        &read_f32_file(&golden_dir.join("08_decoder_pre_gen.f32")),
        1e-4,
    );
    let f0_ref = read_f32_file(&golden_dir.join("06_f0.f32"));
    let har_ref = read_f32_file(&golden_dir.join("09_har_source.f32"));
    let har_stft_ref = read_f32_file(&golden_dir.join("10_har_stft.f32"));
    let wav_ref = read_f32_file(&golden_dir.join("11_wav_zero_noise.f32"));
    let post_ref = read_f32_file(&golden_dir.join("12_wav_post.f32"));

    // Isolated SineGen check using exact reference f0 (at phase ~50,000 rad, 1 f32 ULP ≈ 0.0039 rad -> ~1.3e-3)
    let har_isolated = engine.model().forward_source_from_f0(&f0_ref, true, 0);
    check_tensor("09_har_source(iso)", &har_isolated, &har_ref, 2e-3);

    // Check STFT magnitude parity on all frames (phase is undefined on 0-energy unvoiced bins!)
    let n_frames = har_stft_ref.len() / 22;
    let mag_len = 11 * n_frames;
    check_tensor(
        "10_har_stft_mag",
        &trace.har_stft[..mag_len],
        &har_stft_ref[..mag_len],
        1e-2,
    );

    // Isolated Generator + iSTFT check using our decoder_pre_gen + reference har_stft
    // (eliminates atan2(+-1e-8, +-1e-8) sign flip on constant zero-noise unvoiced frames!)
    let t_pre_gen = f0_ref.len();
    let wav_iso = engine.model().forward_generator_with_har(
        &trace.decoder_pre_gen,
        t_pre_gen,
        style_got,
        &har_stft_ref,
        n_frames,
    );
    check_tensor("11_wav_gen(iso)", &wav_iso, &wav_ref, 1e-4);

    let post_iso = postprocess_chunk(&wav_iso, &trace.durations, true);
    check_tensor("12_wav_post(iso)", &post_iso, &post_ref, 1e-4);

    // Also report end-to-end zero-noise waveform metrics (informational)
    let (har_err, _) = report_tensor("09_har_source(e2e)", &trace.har_source, &har_ref);
    let (wav_err, wav_rmse) = report_tensor("11_wav_e2e(zero_n)", &trace.wav, &wav_ref);
    println!(
        "  [{variant}] e2e zero-noise: har={har_err:.2e}, wav_max={wav_err:.2e}, wav_rmse={wav_rmse:.2e}"
    );

    // 4. Verify bit-identical parity between TtsWorkspace fast path and forward_with_trace
    let mut ws = TtsWorkspace::new();
    let (ws_wav, ws_durs) = engine.model().forward_with_workspace(
        &meta.tokens,
        style_got,
        meta.speed,
        true,
        0,
        &mut ws,
    );
    assert_eq!(
        ws_durs, trace.durations,
        "{variant}: workspace durations mismatch"
    );
    assert_eq!(
        ws_wav.len(),
        trace.wav.len(),
        "{variant}: workspace wav len mismatch"
    );
    for (idx, (&a, &b)) in ws_wav.iter().zip(trace.wav.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{variant}: workspace wav bit mismatch at {idx}: {a} != {b}"
        );
    }
    println!(
        "  [{variant}] workspace vs trace: BIT-IDENTICAL ({} samples)",
        ws_wav.len()
    );
}

#[test]
#[ignore = "requires KITTEN_GOLDEN_DIR and KITTEN_REF_DIR (external PyTorch reference fixtures)"]
fn golden_parity_pico_and_nano() {
    let golden_root = PathBuf::from(
        env::var("KITTEN_GOLDEN_DIR").unwrap_or_else(|_| "/tmp/kitten_golden".to_owned()),
    );
    let ref_root =
        PathBuf::from(env::var("KITTEN_REF_DIR").unwrap_or_else(|_| "/tmp/kitten_ref".to_owned()));
    verify_variant("pico", &ref_root.join("pico"), &golden_root.join("pico"));
    verify_variant("nano", &ref_root.join("nano"), &golden_root.join("nano"));
}
