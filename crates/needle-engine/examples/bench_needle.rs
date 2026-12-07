//! Release benchmark harness for Cactus Needle 3 (`needle3.cact`) across ladder depths.
//!
//! Measures median prompt prefill latency (ms and tok/s), single-token greedy decode
//! latency (ms/tok and tok/s), end-to-end generation latency, KV cache memory footprint,
//! and process peak RSS (`VmHWM` on Linux) across ladder depths `L = 2, 4, 8, 12, 16, 20`.
//!
//! Usage:
//! ```text
//! cargo run --release --example bench_needle -- [--model models/needle3.cact] [--runs 5] [--warmup 1] [--depths 2,4,8,12,16,20] [--max-tokens 128]
//! ```

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;
use std::time::Instant;

use needle_engine::decoder::{DecoderWorkspace, argmax, decode_step, prefill_inner};
use needle_engine::kv_cache::KvCache;
use needle_engine::model::NeedleModel;
use needle_engine::prompt::{format_single_turn_prompt, parse_response};
use needle_engine::tokenizer::{STOP_TOKEN_IDS, THINK_OPEN_ID};
use serde_json::{Value, json};

const DEFAULT_MODEL_PATH: &str = "models/needle3.cact";
const DEFAULT_RUNS: usize = 5;
const DEFAULT_WARMUP: usize = 1;
const DEFAULT_MAX_TOKENS: usize = 128;
const DEFAULT_DEPTHS: &[usize] = &[2, 4, 8, 12, 16, 20];

struct Config {
    model_path: PathBuf,
    runs: usize,
    warmup: usize,
    max_tokens: usize,
    depths: Vec<usize>,
}

struct BenchPrompt {
    name: &'static str,
    description: &'static str,
    system: Option<&'static str>,
    tools: Vec<Value>,
    utterance: &'static str,
}

struct IterationMetrics {
    prefill_ms: f64,
    decode_ms: f64,
    e2e_ms: f64,
    decode_steps: usize,
    generated_tokens: Vec<u32>,
    kv_bytes: usize,
}

struct DepthSummary {
    depth: usize,
    prompt_tokens: usize,
    gen_tokens: usize,
    prefill_ms: f64,
    prefill_tok_s: f64,
    decode_ms_per_tok: f64,
    decode_tok_s: f64,
    e2e_ms: f64,
    kv_kib: f64,
    output_summary: String,
}

fn parse_args() -> Result<Config, String> {
    let mut model_path = PathBuf::from(DEFAULT_MODEL_PATH);
    let mut runs = DEFAULT_RUNS;
    let mut warmup = DEFAULT_WARMUP;
    let mut max_tokens = DEFAULT_MAX_TOKENS;
    let mut depths = DEFAULT_DEPTHS.to_vec();

    // Benchmark CLI flags only; argv[0] is skipped and never used for security decisions.
    // nosemgrep
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" => {
                let val = args.next().ok_or("--model requires a path")?;
                model_path = PathBuf::from(val);
            }
            "--runs" => {
                let val = args.next().ok_or("--runs requires a positive integer")?;
                runs = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --runs value: {val}"))?;
                if runs == 0 {
                    return Err("--runs must be >= 1".to_owned());
                }
            }
            "--warmup" => {
                let val = args.next().ok_or("--warmup requires an integer")?;
                warmup = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --warmup value: {val}"))?;
            }
            "--max-tokens" => {
                let val = args
                    .next()
                    .ok_or("--max-tokens requires a positive integer")?;
                max_tokens = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --max-tokens value: {val}"))?;
                if max_tokens == 0 {
                    return Err("--max-tokens must be >= 1".to_owned());
                }
            }
            "--depths" => {
                let val = args
                    .next()
                    .ok_or("--depths requires a comma-separated list")?;
                depths = val
                    .split(',')
                    .map(|part| {
                        part.trim()
                            .parse::<usize>()
                            .map_err(|_| format!("invalid depth: {part}"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                if depths.is_empty() {
                    return Err("--depths must not be empty".to_owned());
                }
            }
            "-h" | "--help" => {
                println!(
                    "Usage: bench_needle [--model PATH] [--runs N] [--warmup N] [--depths 2,4,8,12,16,20] [--max-tokens N]"
                );
                process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    Ok(Config {
        model_path,
        runs,
        warmup,
        max_tokens,
        depths,
    })
}

fn build_prompts() -> Vec<BenchPrompt> {
    let set_lights_tool = json!({
        "name": "set_lights",
        "description": "Turn lights on or off in a room, optionally setting brightness.",
        "parameters": {
            "type": "object",
            "properties": {
                "room": { "type": "string", "description": "Room name" },
                "state": { "type": "string", "enum": ["on", "off"] },
                "brightness": { "type": "integer", "description": "Brightness 0-100" }
            },
            "required": ["room", "state"]
        }
    });

    let ha_assist_tools = vec![
        set_lights_tool.clone(),
        json!({
            "name": "set_temperature",
            "description": "Set target temperature on a thermostat in a room.",
            "parameters": {
                "type": "object",
                "properties": {
                    "room": { "type": "string", "description": "Room or zone name" },
                    "temperature": { "type": "number", "description": "Target temperature" },
                    "unit": { "type": "string", "enum": ["celsius", "fahrenheit"] }
                },
                "required": ["room", "temperature"]
            }
        }),
        json!({
            "name": "set_cover_position",
            "description": "Open, close, or set position of blinds, shades, or garage doors.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": { "type": "string", "description": "Cover or room name" },
                    "position": { "type": "integer", "description": "0 closed to 100 open" }
                },
                "required": ["name", "position"]
            }
        }),
        json!({
            "name": "set_lock",
            "description": "Lock or unlock a door lock.",
            "parameters": {
                "type": "object",
                "properties": {
                    "door": { "type": "string", "description": "Door name" },
                    "locked": { "type": "boolean" }
                },
                "required": ["door", "locked"]
            }
        }),
        json!({
            "name": "set_timer",
            "description": "Start a countdown timer with an optional label.",
            "parameters": {
                "type": "object",
                "properties": {
                    "duration_seconds": { "type": "integer", "description": "Timer length in seconds" },
                    "label": { "type": "string", "description": "Optional timer name" }
                },
                "required": ["duration_seconds"]
            }
        }),
        json!({
            "name": "control_media",
            "description": "Control media playback or volume on a speaker or TV.",
            "parameters": {
                "type": "object",
                "properties": {
                    "device": { "type": "string", "description": "Speaker or TV name" },
                    "action": { "type": "string", "enum": ["play", "pause", "stop", "next", "volume"] },
                    "volume": { "type": "integer", "description": "Volume 0-100" }
                },
                "required": ["device", "action"]
            }
        }),
    ];

    vec![
        BenchPrompt {
            name: "kitchen_lights",
            description: "1 tool (`set_lights`): \"turn on the kitchen lights\"",
            system: Some("date: 2026-09-18 Fri 09:41"),
            tools: vec![set_lights_tool],
            utterance: "turn on the kitchen lights",
        },
        BenchPrompt {
            name: "ha_assist_multi",
            description: "6 HA Assist tools: \"set the living room thermostat to 70 degrees fahrenheit\"",
            system: Some("date: 2026-09-18 Fri 09:41"),
            tools: ha_assist_tools,
            utterance: "set the living room thermostat to 70 degrees fahrenheit",
        },
    ]
}

fn run_single_iteration(
    model: &NeedleModel,
    active_layers: &[usize],
    prompt_tokens: &[u32],
    max_tokens: usize,
    cache: &mut KvCache,
    ws: &mut DecoderWorkspace,
) -> Result<IterationMetrics, needle_engine::NeedleError> {
    cache.reset();
    let e2e_start = Instant::now();

    // Prefill (skipping lm_head since `<think>` = 6 is forced as first generated token,
    // matching `generate_greedy` default behavior).
    let prefill_start = Instant::now();
    prefill_inner(model, active_layers, cache, prompt_tokens, false, ws)?;
    let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;

    // Autoregressive greedy decode starting with forced `<think>` (6).
    let decode_start = Instant::now();
    let mut generated = Vec::with_capacity(max_tokens.min(128));
    generated.push(THINK_OPEN_ID);
    let mut decode_steps = 0usize;

    if generated.len() < max_tokens {
        let logits = decode_step(model, active_layers, cache, THINK_OPEN_ID, true, ws)?
            .expect("decode_step with compute_logits=true returns Some");
        decode_steps += 1;
        let mut next_token = argmax(logits);

        while !STOP_TOKEN_IDS.contains(&next_token) {
            generated.push(next_token);
            if generated.len() >= max_tokens {
                break;
            }
            let logits = decode_step(model, active_layers, cache, next_token, true, ws)?
                .expect("decode_step with compute_logits=true returns Some");
            decode_steps += 1;
            next_token = argmax(logits);
        }
    }

    let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
    let e2e_ms = e2e_start.elapsed().as_secs_f64() * 1000.0;
    let kv_bytes = cache.memory_bytes();

    Ok(IterationMetrics {
        prefill_ms,
        decode_ms,
        e2e_ms,
        decode_steps,
        generated_tokens: generated,
        kv_bytes,
    })
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 0 {
        f64::midpoint(sorted[mid - 1], sorted[mid])
    } else {
        sorted[mid]
    }
}

/// Reads a kilobyte field (e.g. `VmHWM:` or `VmRSS:`) from `/proc/self/status` on Linux.
fn read_proc_status_kib(field: &str) -> Option<f64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix(field) {
            let kib_str = rest.split_whitespace().next()?;
            let kib = kib_str.parse::<f64>().ok()?;
            return Some(kib);
        }
    }
    None
}

fn summarize_output(raw: &str) -> String {
    match parse_response(raw) {
        Ok(parsed) if parsed.has_tool_call_block => {
            if parsed.tool_calls.is_empty() {
                "[]".to_owned()
            } else {
                parsed
                    .tool_calls
                    .iter()
                    .map(|c| format!("{}({})", c.name, c.arguments))
                    .collect::<Vec<_>>()
                    .join(", ")
            }
        }
        _ => {
            let trimmed = raw.replace('\n', " ");
            if trimmed.len() > 60 {
                format!("{}...", &trimmed[..60])
            } else {
                trimmed
            }
        }
    }
}

fn bench_prompt_at_depth(
    model: &NeedleModel,
    prompt_tokens: &[u32],
    depth: usize,
    cfg: &Config,
    ws: &mut DecoderWorkspace,
) -> Result<DepthSummary, needle_engine::NeedleError> {
    let active_layers = model.active_layers(depth)?;
    let max_seq = prompt_tokens.len() + cfg.max_tokens + 16;
    let mut cache = model.new_kv_cache_with_max_seq(max_seq);

    for _ in 0..cfg.warmup {
        run_single_iteration(
            model,
            &active_layers,
            prompt_tokens,
            cfg.max_tokens,
            &mut cache,
            ws,
        )?;
    }

    let mut prefill_ms_runs = Vec::with_capacity(cfg.runs);
    let mut decode_ms_per_tok_runs = Vec::with_capacity(cfg.runs);
    let mut e2e_ms_runs = Vec::with_capacity(cfg.runs);
    let mut last_metrics = None;

    for _ in 0..cfg.runs {
        let m = run_single_iteration(
            model,
            &active_layers,
            prompt_tokens,
            cfg.max_tokens,
            &mut cache,
            ws,
        )?;
        prefill_ms_runs.push(m.prefill_ms);
        let ms_per_tok = if m.decode_steps > 0 {
            m.decode_ms / (m.decode_steps as f64)
        } else {
            0.0
        };
        decode_ms_per_tok_runs.push(ms_per_tok);
        e2e_ms_runs.push(m.e2e_ms);
        last_metrics = Some(m);
    }

    let last = last_metrics.expect("runs >= 1");
    let prefill_ms = median(&prefill_ms_runs);
    let decode_ms_per_tok = median(&decode_ms_per_tok_runs);
    let e2e_ms = median(&e2e_ms_runs);

    let prefill_tok_s = if prefill_ms > 0.0 {
        (prompt_tokens.len() as f64) / (prefill_ms / 1000.0)
    } else {
        0.0
    };
    let decode_tok_s = if decode_ms_per_tok > 0.0 {
        1000.0 / decode_ms_per_tok
    } else {
        0.0
    };
    let decoded = model.tokenizer().decode(&last.generated_tokens);

    Ok(DepthSummary {
        depth,
        prompt_tokens: prompt_tokens.len(),
        gen_tokens: last.generated_tokens.len(),
        prefill_ms,
        prefill_tok_s,
        decode_ms_per_tok,
        decode_tok_s,
        e2e_ms,
        kv_kib: (last.kv_bytes as f64) / 1024.0,
        output_summary: summarize_output(&decoded),
    })
}

fn main() {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(err) => {
            eprintln!("error: {err}");
            process::exit(2);
        }
    };

    let load_start = Instant::now();
    let model = match NeedleModel::from_file(&cfg.model_path) {
        Ok(m) => m,
        Err(err) => {
            eprintln!("failed to load {}: {err}", cfg.model_path.display());
            process::exit(1);
        }
    };
    let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;

    let rss_after_load_mib = read_proc_status_kib("VmRSS:").map(|k| k / 1024.0);
    println!("# Needle 3 Release Benchmarks");
    println!();
    println!(
        "- Model: `{}` ({:.2} MiB, load: {load_ms:.1} ms)",
        cfg.model_path.display(),
        (model.raw_bytes().len() as f64) / (1024.0 * 1024.0)
    );
    println!(
        "- Config: warmup={}, runs={} (median), max_tokens={}, rayon_threads={}",
        cfg.warmup,
        cfg.runs,
        cfg.max_tokens,
        rayon::current_num_threads()
    );
    if let Some(rss) = rss_after_load_mib {
        println!("- RSS after load: {rss:.1} MiB");
    }

    let prompts = build_prompts();
    let mut ws = model.new_workspace();

    for prompt in &prompts {
        let wire_prompt = format_single_turn_prompt(prompt.system, &prompt.tools, prompt.utterance)
            .expect("valid benchmark prompt");
        let prompt_tokens = model.tokenizer().encode_prompt(&wire_prompt);

        println!();
        println!(
            "## Prompt: `{}` ({}, {} prompt tokens)",
            prompt.name,
            prompt.description,
            prompt_tokens.len()
        );
        println!();
        println!(
            "| Depth | Prompt Tok | Gen Tok | Prefill (ms) | Prefill (tok/s) | Decode (ms/tok) | Decode (tok/s) | E2E (ms) | KV Cache (KiB) | Output |"
        );
        println!("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|");

        for &depth in &cfg.depths {
            match bench_prompt_at_depth(&model, &prompt_tokens, depth, &cfg, &mut ws) {
                Ok(s) => {
                    println!(
                        "| `L={}` | {} | {} | {:.2} | {:.1} | {:.2} | {:.1} | {:.2} | {:.1} | `{}` |",
                        s.depth,
                        s.prompt_tokens,
                        s.gen_tokens,
                        s.prefill_ms,
                        s.prefill_tok_s,
                        s.decode_ms_per_tok,
                        s.decode_tok_s,
                        s.e2e_ms,
                        s.kv_kib,
                        s.output_summary.replace('|', "\\|"),
                    );
                }
                Err(err) => {
                    eprintln!("benchmark failed for {} at L={depth}: {err}", prompt.name);
                    process::exit(1);
                }
            }
        }
    }

    if let (Some(rss_kib), Some(hwm_kib)) = (
        read_proc_status_kib("VmRSS:"),
        read_proc_status_kib("VmHWM:"),
    ) {
        println!();
        println!(
            "- Process RSS (end / peak `VmHWM`): **{:.1} / {:.1} MiB**",
            rss_kib / 1024.0,
            hwm_kib / 1024.0
        );
    }
}
