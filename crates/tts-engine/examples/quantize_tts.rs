//! Pure-Rust FP32 -> per-channel INT8 weight-only safetensors converter for `KittenTTS` 2.
//!
//! Usage:
//! ```text
//! cargo run --release -p tts-engine --example quantize_tts -- \
//!   --src /tmp/kitten_ref/pico --dst /tmp/kitten_ref/pico_int8
//! ```

use std::env;
use std::path::PathBuf;
use std::process;
use std::time::Instant;

use tts_engine::quantize_model_dir;

struct Args {
    src: PathBuf,
    dst: PathBuf,
}

fn parse_args() -> Result<Args, String> {
    let mut src: Option<PathBuf> = None;
    let mut dst: Option<PathBuf> = None;

    // CLI tool flags only; argv[0] is skipped and never used for security decisions.
    // nosemgrep
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--src" => {
                let val = args.next().ok_or("--src requires a directory path")?;
                src = Some(PathBuf::from(val));
            }
            "--dst" => {
                let val = args.next().ok_or("--dst requires a directory path")?;
                dst = Some(PathBuf::from(val));
            }
            "--help" | "-h" => {
                println!("Usage: quantize_tts --src <FP32_MODEL_DIR> --dst <INT8_MODEL_DIR>");
                process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    let src = src.ok_or("--src is required")?;
    let dst = dst.ok_or("--dst is required")?;
    Ok(Args { src, dst })
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            process::exit(2);
        }
    };

    let t0 = Instant::now();
    let stats = quantize_model_dir(&args.src, &args.dst).unwrap_or_else(|e| {
        eprintln!(
            "quantize_tts failed ({} -> {}): {e}",
            args.src.display(),
            args.dst.display()
        );
        process::exit(1);
    });
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let pct = if stats.fp32_bytes > 0 {
        100.0 * (stats.int8_bytes as f64) / (stats.fp32_bytes as f64)
    } else {
        0.0
    };

    println!(
        "Quantized {} file(s) in {:.1} ms: {:.2} MB -> {:.2} MB ({:.1}%) -> {}",
        stats.quantized_files,
        elapsed_ms,
        stats.fp32_bytes as f64 / 1e6,
        stats.int8_bytes as f64 / 1e6,
        pct,
        args.dst.display()
    );
}
