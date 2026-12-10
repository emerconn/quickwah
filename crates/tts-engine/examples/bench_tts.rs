//! Release benchmark harness for `KittenTTS` 2 (`nano` & `pico`) pure-Rust TTS synthesis.
//!
//! Usage:
//! ```text
//! cargo run --release --example bench_tts -- \
//!   --model-dir /tmp/kitten_ref/pico [--voice eleanor] [--runs 5] [--warmup 1] [--speed 1.0] \
//!   [--write-int8 /tmp/kitten_ref/pico_int8]
//! ```

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

use tts_engine::TtsEngine;
use tts_engine::config::RepoConfig;
use tts_engine::weights::{SafeTensors, quantize_safetensors_to_int8};

const DEFAULT_RUNS: usize = 5;
const DEFAULT_WARMUP: usize = 1;
const DEFAULT_SPEED: f32 = 1.0;

const BENCH_PHRASES: &[(&str, &str)] = &[
    ("confirm_1pct", "Set all lights to 1%."),
    ("light_on", "Turned on the kitchen lights."),
    ("weather", "Outside is 34 °F and clear night."),
    (
        "timer_multi",
        "Timer set for fifteen minutes. I will let you know when it finishes.",
    ),
];

const SMOKE_PHRASES: &[(&str, &str)] = &[("confirm_1pct", "Set all lights to 1%.")];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tier {
    Full,
    Smoke,
}

struct Config {
    model_dir: PathBuf,
    voice: Option<String>,
    runs: usize,
    warmup: usize,
    speed: f32,
    tier: Tier,
    write_int8: Option<PathBuf>,
}

fn parse_args() -> Result<Config, String> {
    let mut model_dir: Option<PathBuf> = None;
    let mut voice: Option<String> = None;
    let mut runs = DEFAULT_RUNS;
    let mut runs_explicit = false;
    let mut warmup = DEFAULT_WARMUP;
    let mut speed = DEFAULT_SPEED;
    let mut tier = Tier::Full;
    let mut write_int8: Option<PathBuf> = None;

    // Benchmark CLI flags only; argv[0] is skipped and never used for security decisions.
    // nosemgrep
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model-dir" => {
                let val = args.next().ok_or("--model-dir requires a path")?;
                model_dir = Some(PathBuf::from(val));
            }
            "--voice" => {
                voice = Some(args.next().ok_or("--voice requires a name")?);
            }
            "--runs" => {
                let val = args.next().ok_or("--runs requires a positive integer")?;
                runs = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --runs: {val}"))?;
                if runs == 0 {
                    return Err("--runs must be >= 1".to_owned());
                }
                runs_explicit = true;
            }
            "--tier" => {
                let val = args.next().ok_or("--tier requires 'full' or 'smoke'")?;
                tier = match val.as_str() {
                    "full" => Tier::Full,
                    "smoke" => Tier::Smoke,
                    other => return Err(format!("invalid --tier: {other} (expected full|smoke)")),
                };
            }
            "--warmup" => {
                let val = args.next().ok_or("--warmup requires an integer")?;
                warmup = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --warmup: {val}"))?;
            }
            "--speed" => {
                let val = args.next().ok_or("--speed requires a float")?;
                speed = val
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --speed: {val}"))?;
            }
            "--write-int8" => {
                let val = args
                    .next()
                    .ok_or("--write-int8 requires a directory path")?;
                write_int8 = Some(PathBuf::from(val));
            }
            "--help" | "-h" => {
                println!(
                    "Usage: bench_tts --model-dir <DIR> [--voice <NAME>] [--tier full|smoke] [--runs N] [--warmup N] [--speed F] [--write-int8 <OUT_DIR>]"
                );
                process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    if tier == Tier::Smoke && !runs_explicit {
        runs = 3;
    }

    let model_dir = model_dir.ok_or("--model-dir is required")?;
    Ok(Config {
        model_dir,
        voice,
        runs,
        warmup,
        speed,
        tier,
        write_int8,
    })
}

fn export_int8_model_dir(src_dir: &Path, dst_dir: &Path) -> Result<(), String> {
    let repo_cfg = RepoConfig::load(src_dir).map_err(|e| format!("load config.json: {e}"))?;
    let lang = repo_cfg
        .languages
        .get("en")
        .ok_or_else(|| "missing `en` language entry in config.json".to_owned())?;
    fs::create_dir_all(dst_dir).map_err(|e| format!("create {}: {e}", dst_dir.display()))?;
    for file in ["config.json", "vocab.json", lang.voices.as_str()] {
        let src = src_dir.join(file);
        let dst = dst_dir.join(file);
        fs::copy(&src, &dst)
            .map_err(|e| format!("copy {} -> {}: {e}", src.display(), dst.display()))?;
    }
    let st_src = src_dir.join(&lang.weights_file);
    let st = SafeTensors::load(&st_src).map_err(|e| format!("load {}: {e}", st_src.display()))?;
    let int8_bytes =
        quantize_safetensors_to_int8(&st).map_err(|e| format!("quantize to INT8: {e}"))?;
    let st_dst = dst_dir.join(&lang.weights_file);
    fs::write(&st_dst, &int8_bytes).map_err(|e| format!("write {}: {e}", st_dst.display()))?;
    let fp32_len = fs::metadata(&st_src).map_or(0, |m| m.len());
    println!(
        "Exported INT8 checkpoint to {} ({:.2} MB -> {:.2} MB)",
        dst_dir.display(),
        fp32_len as f64 / 1e6,
        int8_bytes.len() as f64 / 1e6
    );
    Ok(())
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        f64::midpoint(values[mid - 1], values[mid])
    }
}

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

fn main() {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            process::exit(2);
        }
    };

    if let Some(out_dir) = &cfg.write_int8 {
        if let Err(e) = export_int8_model_dir(&cfg.model_dir, out_dir) {
            eprintln!("failed to export INT8 model: {e}");
            process::exit(1);
        }
        return;
    }

    let t_load = Instant::now();
    let engine = TtsEngine::load_from_dir(&cfg.model_dir).unwrap_or_else(|e| {
        eprintln!("failed to load model from {}: {e}", cfg.model_dir.display());
        process::exit(1);
    });
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let voice_key = engine
        .resolve_voice_key(cfg.voice.as_deref())
        .unwrap_or_else(|e| {
            eprintln!("invalid voice: {e}");
            process::exit(1);
        })
        .to_owned();

    println!(
        "Model: {} | voice: {} | sr: {} Hz | load: {:.1} ms | runs: {} (warmup: {})",
        engine.model_name(),
        voice_key,
        engine.sample_rate(),
        load_ms,
        cfg.runs,
        cfg.warmup
    );
    println!(
        "{:<14} {:>9} {:>9} {:>9} {:>8}  Text",
        "Phrase", "Median ms", "TTFA ms", "Audio s", "RTF"
    );

    let phrases = match cfg.tier {
        Tier::Full => BENCH_PHRASES,
        Tier::Smoke => SMOKE_PHRASES,
    };
    let mut all_rtfs = Vec::with_capacity(phrases.len());
    let mut all_latencies = Vec::with_capacity(phrases.len());

    for &(name, text) in phrases {
        for _ in 0..cfg.warmup {
            let _ = engine
                .synthesize_streaming(text, Some(&voice_key), cfg.speed, |_| true)
                .expect("warmup synthesis");
        }
        let mut times_ms = Vec::with_capacity(cfg.runs);
        let mut ttfas_ms = Vec::with_capacity(cfg.runs);
        let mut audio_secs = 0.0f64;
        for _ in 0..cfg.runs {
            let t0 = Instant::now();
            let mut first_ms: Option<f64> = None;
            let total_samples = engine
                .synthesize_streaming(text, Some(&voice_key), cfg.speed, |_pcm| {
                    if first_ms.is_none() {
                        first_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                    }
                    true
                })
                .expect("synthesis");
            let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
            times_ms.push(total_ms);
            ttfas_ms.push(first_ms.unwrap_or(total_ms));
            audio_secs = (total_samples as f64) / f64::from(engine.sample_rate());
        }
        let med_ms = median(&mut times_ms);
        let med_ttfa_ms = median(&mut ttfas_ms);
        let rtf = if audio_secs > 0.0 {
            (med_ms / 1000.0) / audio_secs
        } else {
            0.0
        };
        all_latencies.push(med_ms);
        all_rtfs.push(rtf);
        println!(
            "{name:<14} {med_ms:>9.1} {med_ttfa_ms:>9.1} {audio_secs:>9.2} {rtf:>8.3}  \"{text}\""
        );
    }

    let overall_med_ms = median(&mut all_latencies);
    let overall_med_rtf = median(&mut all_rtfs);
    let rss = read_vm_hwm_mib().map_or_else(|| "n/a".to_owned(), |m| format!("{m:.1} MiB"));
    println!("---");
    println!(
        "Summary: median_latency={overall_med_ms:.1} ms | median_RTF={overall_med_rtf:.3} | peak_RSS={rss}"
    );
}
