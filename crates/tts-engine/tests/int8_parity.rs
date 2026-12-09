//! End-to-end INT8 vs FP32 parity integration test on real `KittenTTS` 2 (`pico` & `nano`)
//! checkpoints per `docs/TTS_SPEC.md` Section 7.
//!
//! Run with:
//! ```text
//! cargo test --release -p tts-engine --test int8_parity -- --ignored --nocapture
//! ```

use std::env;
use std::f32::consts::PI;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use tts_engine::{TtsEngine, quantize_model_dir};

const PROMPTS: &[(&str, &str)] = &[
    ("short_confirm", "Done."),
    ("light_on", "Turned on the kitchen lights."),
    (
        "thermostat",
        "The living room thermostat is set to seventy two degrees.",
    ),
    (
        "timer_multi",
        "Timer set for fifteen minutes. I will let you know when it finishes.",
    ),
];

fn read_vm_hwm_mib() -> Option<f64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb: f64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb / 1024.0);
        }
    }
    None
}

fn cosine_similarity(lhs: &[f32], rhs: &[f32]) -> f64 {
    let len = lhs.len().min(rhs.len());
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for idx in 0..len {
        let va = f64::from(lhs[idx]);
        let vb = f64::from(rhs[idx]);
        dot += va * vb;
        norm_a += va * va;
        norm_b += vb * vb;
    }
    dot / (norm_a.sqrt() * norm_b.sqrt() + 1e-12)
}

/// Compute log-magnitude STFT frames (`n_fft = 512`, `hop = 256`, Hann window) and return the
/// Pearson correlation between two waveforms' spectrograms over their overlapping frames.
fn log_stft_spectral_correlation(a: &[f32], b: &[f32]) -> f64 {
    const N_FFT: usize = 512;
    const HOP: usize = 256;
    const N_BINS: usize = N_FFT / 2 + 1;

    let min_len = a.len().min(b.len());
    if min_len < N_FFT {
        return cosine_similarity(a, b);
    }
    let n_frames = (min_len - N_FFT) / HOP + 1;

    let window: Vec<f32> = (0..N_FFT)
        .map(|n| 0.5 - 0.5 * (2.0 * PI * (n as f32) / (N_FFT as f32)).cos())
        .collect();
    let cos_tbl: Vec<f32> = (0..N_BINS)
        .flat_map(|k| {
            (0..N_FFT).map(move |n| (2.0 * PI * (k as f32) * (n as f32) / (N_FFT as f32)).cos())
        })
        .collect();
    let sin_tbl: Vec<f32> = (0..N_BINS)
        .flat_map(|k| {
            (0..N_FFT).map(move |n| -(2.0 * PI * (k as f32) * (n as f32) / (N_FFT as f32)).sin())
        })
        .collect();

    let compute_log_mag = |sig: &[f32]| -> Vec<f64> {
        let mut out = Vec::with_capacity(n_frames * N_BINS);
        let mut framed = [0.0f32; N_FFT];
        for f in 0..n_frames {
            let start = f * HOP;
            for n in 0..N_FFT {
                framed[n] = sig[start + n] * window[n];
            }
            for k in 0..N_BINS {
                let row_off = k * N_FFT;
                let mut re = 0.0f32;
                let mut im = 0.0f32;
                for n in 0..N_FFT {
                    let x = framed[n];
                    re += x * cos_tbl[row_off + n];
                    im += x * sin_tbl[row_off + n];
                }
                let mag = (re * re + im * im).sqrt();
                out.push(f64::from((mag + 1e-5).ln()));
            }
        }
        out
    };

    let sa = compute_log_mag(a);
    let sb = compute_log_mag(b);
    let count = sa.len() as f64;
    let mean_a = sa.iter().sum::<f64>() / count;
    let mean_b = sb.iter().sum::<f64>() / count;
    let mut num = 0.0f64;
    let mut da = 0.0f64;
    let mut db = 0.0f64;
    for (&x, &y) in sa.iter().zip(sb.iter()) {
        let dx = x - mean_a;
        let dy = y - mean_b;
        num += dx * dy;
        da += dx * dx;
        db += dy * dy;
    }
    num / (da.sqrt() * db.sqrt() + 1e-12)
}

#[test]
#[ignore = "requires local FP32 KittenTTS 2 checkpoints in /tmp/kitten_ref/{pico,nano}"]
fn int8_vs_fp32_parity_pico_and_nano() {
    let ref_root =
        PathBuf::from(env::var("KITTEN_REF_DIR").unwrap_or_else(|_| "/tmp/kitten_ref".to_owned()));
    let tmp_root = env::temp_dir().join(format!("quickwah_int8_parity_{}", std::process::id()));

    for variant in ["pico", "nano"] {
        let fp32_dir = ref_root.join(variant);
        let int8_dir = tmp_root.join(variant);
        let _ = fs::remove_dir_all(&int8_dir);

        let t_quant = Instant::now();
        let stats = quantize_model_dir(&fp32_dir, &int8_dir).expect("quantize_model_dir");
        let quant_ms = t_quant.elapsed().as_secs_f64() * 1000.0;

        let t_fp32 = Instant::now();
        let fp32_engine = TtsEngine::load_from_dir(&fp32_dir).expect("load FP32 TtsEngine");
        let fp32_load_ms = t_fp32.elapsed().as_secs_f64() * 1000.0;

        let t_int8 = Instant::now();
        let int8_engine = TtsEngine::load_from_dir(&int8_dir).expect("load INT8 TtsEngine");
        let int8_load_ms = t_int8.elapsed().as_secs_f64() * 1000.0;

        println!(
            "\n=== INT8 Parity: {variant} ===\n  weights: {:.2} MB -> {:.2} MB ({:.1}%) in {:.1} ms\n  load_ms: fp32={fp32_load_ms:.1} ms | int8={int8_load_ms:.1} ms",
            stats.fp32_bytes as f64 / 1e6,
            stats.int8_bytes as f64 / 1e6,
            100.0 * (stats.int8_bytes as f64) / (stats.fp32_bytes as f64),
            quant_ms,
        );

        for &(label, text) in PROMPTS {
            let t0 = Instant::now();
            let out_fp32 = fp32_engine
                .synthesize(text, Some("eleanor"), 1.0)
                .expect("fp32 synthesize");
            let fp32_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let t1 = Instant::now();
            let out_int8 = int8_engine
                .synthesize(text, Some("eleanor"), 1.0)
                .expect("int8 synthesize");
            let int8_ms = t1.elapsed().as_secs_f64() * 1000.0;

            assert!(
                !out_int8.samples.is_empty(),
                "{variant}/{label}: empty INT8 waveform"
            );
            assert!(
                out_int8.samples.iter().all(|v| v.is_finite()),
                "{variant}/{label}: non-finite sample in INT8 waveform"
            );

            let wav_cos = cosine_similarity(&out_fp32.samples, &out_int8.samples);
            let spec_corr = log_stft_spectral_correlation(&out_fp32.samples, &out_int8.samples);
            let len_ratio = (out_int8.samples.len() as f64) / (out_fp32.samples.len() as f64);

            println!(
                "  {label:<14} len_ratio={len_ratio:.4}  wav_cos={wav_cos:+.4}  log_stft_corr={spec_corr:.4}  fp32={fp32_ms:.1}ms  int8={int8_ms:.1}ms"
            );
            assert!(
                (0.90..=1.10).contains(&len_ratio),
                "{variant}/{label}: duration ratio out of bounds: {len_ratio:.4}"
            );
            assert!(
                spec_corr >= 0.85,
                "{variant}/{label}: log-STFT spectral correlation {spec_corr:.4} < 0.85"
            );
        }

        if let Some(rss) = read_vm_hwm_mib() {
            println!("  peak_RSS (process VmHWM): {rss:.1} MiB");
        }
    }

    let _ = fs::remove_dir_all(&tmp_root);
}
