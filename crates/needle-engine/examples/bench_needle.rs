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

use needle_engine::MAX_LAYERS;
use needle_engine::decoder::{
    DecoderWorkspace, GenerateOptions, argmax, decode_step, prefill_inner,
};
use needle_engine::grammar::{
    TokenGrammarMask, ToolCallGrammar, generate_constrained, generate_constrained_with_probe,
};
use needle_engine::kv_cache::KvCache;
use needle_engine::model::NeedleModel;
use needle_engine::prefix_cache::PrefixKvCache;
use needle_engine::probe::{
    ProbeAccumulator, confidence_score, forward_with_probe, l2_normalize, probe_pool,
};
use needle_engine::prompt::{format_prefix, format_single_turn_prompt, parse_response};
use needle_engine::tokenizer::{STOP_TOKEN_IDS, THINK_CLOSE_ID, THINK_OPEN_ID};
use serde_json::{Value, json};

const DEFAULT_MODEL_PATH: &str = "models/needle3.cact";
const DEFAULT_RUNS: usize = 5;
const DEFAULT_WARMUP: usize = 1;
const DEFAULT_MAX_TOKENS: usize = 128;
const DEFAULT_DEPTHS: &[usize] = &[2, 4, 8, 12, 16, 20];
const DEFAULT_THINK_BUDGETS: &[Option<usize>] = &[Some(0), Some(8), Some(16), Some(32), None];

struct Config {
    model_path: PathBuf,
    runs: usize,
    warmup: usize,
    max_tokens: usize,
    depths: Vec<usize>,
    think_budgets: Vec<Option<usize>>,
    skip_cold: bool,
    skip_agent: bool,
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

#[allow(clippy::too_many_lines)]
fn parse_args() -> Result<Config, String> {
    let mut model_path = PathBuf::from(DEFAULT_MODEL_PATH);
    let mut runs = DEFAULT_RUNS;
    let mut warmup = DEFAULT_WARMUP;
    let mut max_tokens = DEFAULT_MAX_TOKENS;
    let mut depths = DEFAULT_DEPTHS.to_vec();
    let mut think_budgets = DEFAULT_THINK_BUDGETS.to_vec();
    let mut skip_cold = false;
    let mut skip_agent = false;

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
            "--think-budgets" => {
                let val = args.next().ok_or(
                    "--think-budgets requires a comma-separated list (e.g. 0,8,16,32,none)",
                )?;
                think_budgets = val
                    .split(',')
                    .map(|part| {
                        let p = part.trim();
                        if p.eq_ignore_ascii_case("none") || p.eq_ignore_ascii_case("unlimited") {
                            Ok(None)
                        } else {
                            p.parse::<usize>()
                                .map(Some)
                                .map_err(|_| format!("invalid think budget: {p}"))
                        }
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                if think_budgets.is_empty() {
                    return Err("--think-budgets must not be empty".to_owned());
                }
            }
            "--skip-cold" => {
                skip_cold = true;
            }
            "--skip-agent" => {
                skip_agent = true;
            }
            "-h" | "--help" => {
                println!(
                    "Usage: bench_needle [--model PATH] [--runs N] [--warmup N] [--depths 2,4,8,12,16,20] [--max-tokens N] [--think-budgets 0,8,16,32,none] [--skip-cold] [--skip-agent]"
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
        think_budgets,
        skip_cold,
        skip_agent,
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

struct PrefixBenchSummary {
    depth: usize,
    prefix_build_ms: f64,
    cold_prefill_ms: f64,
    cached_prefill_ms: f64,
    cold_e2e_ms: f64,
    cached_e2e_ms: f64,
    prefix_kib: f64,
    exact_parity: bool,
}

struct GrammarBenchSummary {
    depth: usize,
    unconstrained_e2e_ms: f64,
    constrained_e2e_ms: f64,
    unconstrained_gen_tok: usize,
    constrained_gen_tok: usize,
    valid_json_call: bool,
    output_summary: String,
}

struct ProbeBenchSummary {
    depth: usize,
    forward_with_probe_ms: f64,
    probe_pool_ms: f64,
    l2_norm_us: f64,
    confidence_head_us: f64,
    confidence: f32,
}

fn run_cached_iteration(
    model: &NeedleModel,
    prefix_cache: &PrefixKvCache,
    suffix_tokens: &[u32],
    max_tokens: usize,
    cache: &mut KvCache,
    ws: &mut DecoderWorkspace,
) -> Result<IterationMetrics, needle_engine::NeedleError> {
    let active_layers = prefix_cache.active_layers();
    let e2e_start = Instant::now();

    let prefill_start = Instant::now();
    prefix_cache.restore_into(cache);
    prefill_inner(model, active_layers, cache, suffix_tokens, false, ws)?;
    let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;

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

fn bench_prefix_at_depth(
    model: &NeedleModel,
    prefix_tokens: &[u32],
    suffix_tokens: &[u32],
    full_tokens: &[u32],
    depth: usize,
    cfg: &Config,
    ws: &mut DecoderWorkspace,
) -> Result<PrefixBenchSummary, needle_engine::NeedleError> {
    let active_layers = model.active_layers(depth)?;
    let max_seq = full_tokens.len() + cfg.max_tokens + 16;

    // Measure one-time PrefixKvCache::build.
    let build_start = Instant::now();
    let prefix_cache = PrefixKvCache::build(model, prefix_tokens, depth, max_seq, ws)?;
    let prefix_build_ms = build_start.elapsed().as_secs_f64() * 1000.0;

    let mut cold_cache = model.new_kv_cache_with_max_seq(max_seq);
    let mut cached_cache = prefix_cache.clone_kv();

    for _ in 0..cfg.warmup {
        run_single_iteration(
            model,
            &active_layers,
            full_tokens,
            cfg.max_tokens,
            &mut cold_cache,
            ws,
        )?;
        run_cached_iteration(
            model,
            &prefix_cache,
            suffix_tokens,
            cfg.max_tokens,
            &mut cached_cache,
            ws,
        )?;
    }

    let mut cold_prefill = Vec::with_capacity(cfg.runs);
    let mut cold_e2e = Vec::with_capacity(cfg.runs);
    let mut cached_prefill = Vec::with_capacity(cfg.runs);
    let mut cached_e2e = Vec::with_capacity(cfg.runs);
    let mut cold_tokens = Vec::new();
    let mut cached_tokens = Vec::new();

    for _ in 0..cfg.runs {
        let cold = run_single_iteration(
            model,
            &active_layers,
            full_tokens,
            cfg.max_tokens,
            &mut cold_cache,
            ws,
        )?;
        cold_prefill.push(cold.prefill_ms);
        cold_e2e.push(cold.e2e_ms);
        cold_tokens = cold.generated_tokens;

        let cached = run_cached_iteration(
            model,
            &prefix_cache,
            suffix_tokens,
            cfg.max_tokens,
            &mut cached_cache,
            ws,
        )?;
        cached_prefill.push(cached.prefill_ms);
        cached_e2e.push(cached.e2e_ms);
        cached_tokens = cached.generated_tokens;
    }

    Ok(PrefixBenchSummary {
        depth,
        prefix_build_ms,
        cold_prefill_ms: median(&cold_prefill),
        cached_prefill_ms: median(&cached_prefill),
        cold_e2e_ms: median(&cold_e2e),
        cached_e2e_ms: median(&cached_e2e),
        prefix_kib: (prefix_cache.memory_bytes() as f64) / 1024.0,
        exact_parity: cold_tokens == cached_tokens,
    })
}

fn bench_grammar_at_depth(
    model: &NeedleModel,
    prefix_tokens: &[u32],
    suffix_tokens: &[u32],
    mask: &TokenGrammarMask,
    depth: usize,
    cfg: &Config,
    ws: &mut DecoderWorkspace,
) -> Result<GrammarBenchSummary, needle_engine::NeedleError> {
    let max_seq = prefix_tokens.len() + suffix_tokens.len() + cfg.max_tokens + 16;
    let prefix_cache = PrefixKvCache::build(model, prefix_tokens, depth, max_seq, ws)?;
    let mut cache = prefix_cache.clone_kv();
    let opts = GenerateOptions {
        depth,
        max_new_tokens: cfg.max_tokens,
        ..GenerateOptions::default()
    };

    for _ in 0..cfg.warmup {
        prefix_cache.restore_into(&mut cache);
        generate_constrained(model, suffix_tokens, &opts, None, &mut cache, ws)?;
        prefix_cache.restore_into(&mut cache);
        generate_constrained(model, suffix_tokens, &opts, Some(mask), &mut cache, ws)?;
    }

    let mut unc_ms = Vec::with_capacity(cfg.runs);
    let mut con_ms = Vec::with_capacity(cfg.runs);
    let mut unc_toks = 0usize;
    let mut last_con_tokens = Vec::new();

    for _ in 0..cfg.runs {
        let t0 = Instant::now();
        prefix_cache.restore_into(&mut cache);
        let unc = generate_constrained(model, suffix_tokens, &opts, None, &mut cache, ws)?;
        unc_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        unc_toks = unc.tokens.len();

        let t1 = Instant::now();
        prefix_cache.restore_into(&mut cache);
        let con = generate_constrained(model, suffix_tokens, &opts, Some(mask), &mut cache, ws)?;
        con_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
        last_con_tokens = con.tokens;
    }

    let decoded = model.tokenizer().decode(&last_con_tokens);
    let valid_json_call = parse_response(&decoded).is_ok_and(|p| p.has_tool_call_block);

    Ok(GrammarBenchSummary {
        depth,
        unconstrained_e2e_ms: median(&unc_ms),
        constrained_e2e_ms: median(&con_ms),
        unconstrained_gen_tok: unc_toks,
        constrained_gen_tok: last_con_tokens.len(),
        valid_json_call,
        output_summary: summarize_output(&decoded),
    })
}

fn bench_probe_at_depth(
    model: &NeedleModel,
    tokens: &[u32],
    depth: usize,
    cfg: &Config,
    ws: &mut DecoderWorkspace,
) -> Result<ProbeBenchSummary, needle_engine::NeedleError> {
    let active_layers = model.active_layers(depth)?;
    let head = model
        .probe_heads()
        .and_then(|h| h.confidence.as_ref())
        .ok_or_else(|| {
            needle_engine::NeedleError::InvalidModelFormat(
                "model archive lacks confidence_head".into(),
            )
        })?;
    let h = model.header();
    let num_rows = h.num_layers + 1;
    // Synthetic non-zero residual cells of exact shape [T, L+1, D] for isolating `probe_pool`
    // arithmetic cost (values do not affect branchless dot/softmax/axpy/rmsnorm latency).
    let cells: Vec<f32> = (0..tokens.len() * num_rows * h.d_model)
        .map(|i| ((i % 97) as f32 - 48.0) * 0.01)
        .collect();
    let mut active_rows = vec![false; num_rows];
    active_rows[0] = true;
    for &l in &active_layers {
        active_rows[l + 1] = true;
    }
    let mmap = model.raw_bytes();

    for _ in 0..cfg.warmup {
        let _ = forward_with_probe(model, tokens, depth, ws)?;
    }

    let mut fwd_ms = Vec::with_capacity(cfg.runs);
    let mut pool_ms = Vec::with_capacity(cfg.runs);
    let mut norm_us = Vec::with_capacity(cfg.runs);
    let mut conf_us = Vec::with_capacity(cfg.runs);
    let mut last_conf = 0.0f32;

    for _ in 0..cfg.runs {
        let t_fwd = Instant::now();
        let out = forward_with_probe(model, tokens, depth, ws)?;
        fwd_ms.push(t_fwd.elapsed().as_secs_f64() * 1000.0);
        last_conf = out.confidence.unwrap_or(0.0);

        let t_pool = Instant::now();
        let pooled =
            std::hint::black_box(probe_pool(mmap, head, &cells, tokens.len(), &active_rows));
        pool_ms.push(t_pool.elapsed().as_secs_f64() * 1000.0);
        drop(pooled);

        let t_norm = Instant::now();
        let emb = std::hint::black_box(l2_normalize(&out.pooled));
        norm_us.push(t_norm.elapsed().as_secs_f64() * 1_000_000.0);
        drop(emb);

        let t_conf = Instant::now();
        let conf_pair = std::hint::black_box(confidence_score(mmap, head, &out.pooled));
        conf_us.push(t_conf.elapsed().as_secs_f64() * 1_000_000.0);
        let _ = conf_pair;
    }

    Ok(ProbeBenchSummary {
        depth,
        forward_with_probe_ms: median(&fwd_ms),
        probe_pool_ms: median(&pool_ms),
        l2_norm_us: median(&norm_us),
        confidence_head_us: median(&conf_us),
        confidence: last_conf,
    })
}

fn agent_depths(depths: &[usize]) -> Vec<usize> {
    let filtered: Vec<usize> = depths.iter().copied().filter(|&d| d >= 8).collect();
    if filtered.is_empty() {
        depths.to_vec()
    } else {
        filtered
    }
}

fn run_prefix_benchmarks(
    model: &NeedleModel,
    prompts: &[BenchPrompt],
    depths: &[usize],
    cfg: &Config,
    ws: &mut DecoderWorkspace,
) {
    for prompt in prompts {
        let prefix_str =
            format_prefix(prompt.system, &prompt.tools).expect("valid benchmark prefix");
        let full_str = format_single_turn_prompt(prompt.system, &prompt.tools, prompt.utterance)
            .expect("valid benchmark prompt");
        let prefix_tokens = model.tokenizer().encode_prompt(&prefix_str);
        let full_tokens = model.tokenizer().encode_prompt(&full_str);
        assert!(
            full_tokens.starts_with(&prefix_tokens),
            "full prompt tokens must start with prefix tokens"
        );
        let suffix_tokens = &full_tokens[prefix_tokens.len()..];

        println!();
        println!(
            "## Prefix KV Cache: `{}` ({} prefix + {} suffix = {} tokens)",
            prompt.name,
            prefix_tokens.len(),
            suffix_tokens.len(),
            full_tokens.len()
        );
        println!();
        println!(
            "| Depth | Prefix Build (ms) | Cold Prefill (ms) | Cached Prefill (ms) | Prefill Speedup | Cold E2E (ms) | Cached E2E (ms) | E2E Speedup | Prefix KV (KiB) | Parity |"
        );
        println!("|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|");

        for &depth in depths {
            match bench_prefix_at_depth(
                model,
                &prefix_tokens,
                suffix_tokens,
                &full_tokens,
                depth,
                cfg,
                ws,
            ) {
                Ok(s) => {
                    let prefill_speedup = if s.cached_prefill_ms > 0.0 {
                        s.cold_prefill_ms / s.cached_prefill_ms
                    } else {
                        0.0
                    };
                    let e2e_speedup = if s.cached_e2e_ms > 0.0 {
                        s.cold_e2e_ms / s.cached_e2e_ms
                    } else {
                        0.0
                    };
                    let parity = if s.exact_parity { "yes" } else { "NO" };
                    println!(
                        "| `L={}` | {:.2} | {:.2} | {:.2} | **{:.2}x** | {:.2} | {:.2} | **{:.2}x** | {:.1} | {} |",
                        s.depth,
                        s.prefix_build_ms,
                        s.cold_prefill_ms,
                        s.cached_prefill_ms,
                        prefill_speedup,
                        s.cold_e2e_ms,
                        s.cached_e2e_ms,
                        e2e_speedup,
                        s.prefix_kib,
                        parity,
                    );
                }
                Err(err) => {
                    eprintln!(
                        "prefix benchmark failed for {} at L={depth}: {err}",
                        prompt.name
                    );
                    process::exit(1);
                }
            }
        }
    }
}

fn run_grammar_benchmarks(
    model: &NeedleModel,
    prompts: &[BenchPrompt],
    depths: &[usize],
    cfg: &Config,
    ws: &mut DecoderWorkspace,
) {
    let Some(ha_prompt) = prompts.iter().find(|p| p.name == "ha_assist_multi") else {
        return;
    };

    let prefix_str = format_prefix(ha_prompt.system, &ha_prompt.tools).expect("valid ha prefix");
    let full_str =
        format_single_turn_prompt(ha_prompt.system, &ha_prompt.tools, ha_prompt.utterance)
            .expect("valid ha prompt");
    let prefix_tokens = model.tokenizer().encode_prompt(&prefix_str);
    let full_tokens = model.tokenizer().encode_prompt(&full_str);
    let suffix_tokens = &full_tokens[prefix_tokens.len()..];

    let t_compile = Instant::now();
    let grammar =
        ToolCallGrammar::from_tools(&ha_prompt.tools).expect("compile ha_assist_multi grammar");
    let mask = TokenGrammarMask::new(model.tokenizer(), grammar);
    let compile_ms = t_compile.elapsed().as_secs_f64() * 1000.0;

    println!();
    println!(
        "## Grammar-Constrained Decoding: `ha_assist_multi` (cached prefix, grammar+mask build: {compile_ms:.2} ms)"
    );
    println!();
    println!(
        "| Depth | Unconstrained E2E (ms) | Constrained E2E (ms) | Overhead (ms) | Overhead (%) | Gen Tok (unc/con) | Valid JSON | Output |"
    );
    println!("|---:|---:|---:|---:|---:|---:|:---:|---|");

    for &depth in depths {
        match bench_grammar_at_depth(model, &prefix_tokens, suffix_tokens, &mask, depth, cfg, ws) {
            Ok(s) => {
                let overhead_ms = s.constrained_e2e_ms - s.unconstrained_e2e_ms;
                let overhead_pct = if s.unconstrained_e2e_ms > 0.0 {
                    (overhead_ms / s.unconstrained_e2e_ms) * 100.0
                } else {
                    0.0
                };
                let valid = if s.valid_json_call { "yes" } else { "NO" };
                println!(
                    "| `L={}` | {:.2} | {:.2} | {:+.2} | {:+.1}% | {}/{} | {} | `{}` |",
                    s.depth,
                    s.unconstrained_e2e_ms,
                    s.constrained_e2e_ms,
                    overhead_ms,
                    overhead_pct,
                    s.unconstrained_gen_tok,
                    s.constrained_gen_tok,
                    valid,
                    s.output_summary.replace('|', "\\|"),
                );
            }
            Err(err) => {
                eprintln!("grammar benchmark failed at L={depth}: {err}");
                process::exit(1);
            }
        }
    }
}

fn run_probe_benchmarks(
    model: &NeedleModel,
    prompts: &[BenchPrompt],
    depths: &[usize],
    cfg: &Config,
    ws: &mut DecoderWorkspace,
) {
    let short_tokens = model
        .tokenizer()
        .encode_prompt("turn on the kitchen lights");
    let full_prompt_str = prompts
        .iter()
        .find(|p| p.name == "kitchen_lights")
        .map(|p| {
            format_single_turn_prompt(p.system, &p.tools, p.utterance)
                .expect("valid kitchen prompt")
        })
        .unwrap_or_default();
    let full_tokens = model.tokenizer().encode_prompt(&full_prompt_str);

    let probe_cases: [(&str, &[u32]); 2] = [
        ("short_utterance", &short_tokens),
        ("kitchen_lights_prompt", &full_tokens),
    ];

    println!();
    println!(
        "## Probe Heads (`forward_with_probe` / `probe_pool` / `cactus_embed` / `confidence_head`)"
    );
    println!();
    println!(
        "| Input | Tokens | Depth | `forward_with_probe` (ms) | `probe_pool` (ms) | `l2_normalize` (us) | `confidence_head` (us) | Confidence |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");

    for (label, toks) in probe_cases {
        for &depth in depths {
            match bench_probe_at_depth(model, toks, depth, cfg, ws) {
                Ok(s) => {
                    println!(
                        "| `{label}` | {} | `L={}` | {:.2} | {:.2} | {:.1} | {:.1} | {:.4} |",
                        toks.len(),
                        s.depth,
                        s.forward_with_probe_ms,
                        s.probe_pool_ms,
                        s.l2_norm_us,
                        s.confidence_head_us,
                        s.confidence,
                    );
                }
                Err(err) => {
                    eprintln!("probe benchmark failed for {label} at L={depth}: {err}");
                    process::exit(1);
                }
            }
        }
    }
}

fn count_think_tokens(tokens: &[u32]) -> usize {
    let mut in_think = false;
    let mut count = 0usize;
    for &tok in tokens {
        if tok == THINK_OPEN_ID {
            in_think = true;
        } else if tok == THINK_CLOSE_ID {
            in_think = false;
        } else if in_think {
            count += 1;
        }
    }
    count
}

fn is_ha_assist_thermostat_correct(raw: &str) -> bool {
    let Ok(parsed) = parse_response(raw) else {
        return false;
    };
    if !parsed.has_tool_call_block || parsed.tool_calls.len() != 1 {
        return false;
    }
    let call = &parsed.tool_calls[0];
    if call.name != "set_temperature" {
        return false;
    }
    let room_ok = call
        .arguments
        .get("room")
        .and_then(Value::as_str)
        .is_some_and(|r| r.to_ascii_lowercase().contains("living"));
    let temp_ok = call
        .arguments
        .get("temperature")
        .and_then(Value::as_f64)
        .is_some_and(|t| (t - 70.0).abs() < 1e-6);
    room_ok && temp_ok
}

struct ThinkBudgetBenchSummary {
    depth: usize,
    budget: Option<usize>,
    e2e_ms: f64,
    gen_tokens: usize,
    think_tokens: usize,
    valid_json: bool,
    correct_call: bool,
    output_summary: String,
}

#[allow(clippy::too_many_arguments)]
fn bench_think_budget_at_depth(
    model: &NeedleModel,
    prefix_cache: &PrefixKvCache,
    suffix_tokens: &[u32],
    mask: &TokenGrammarMask,
    depth: usize,
    budget: Option<usize>,
    cfg: &Config,
    cache: &mut KvCache,
    ws: &mut DecoderWorkspace,
) -> Result<ThinkBudgetBenchSummary, needle_engine::NeedleError> {
    let opts = GenerateOptions {
        depth,
        max_new_tokens: cfg.max_tokens,
        forced_first_token: Some(THINK_OPEN_ID),
        max_think_tokens: budget,
        think_repetition_penalty: if depth < MAX_LAYERS { 1.15 } else { 1.0 },
        force_tool_call_after_think: true,
        ..GenerateOptions::default()
    };

    for _ in 0..cfg.warmup {
        prefix_cache.restore_into(cache);
        generate_constrained(model, suffix_tokens, &opts, Some(mask), cache, ws)?;
    }

    let mut e2e_ms = Vec::with_capacity(cfg.runs);
    let mut last_tokens = Vec::new();
    for _ in 0..cfg.runs {
        let t0 = Instant::now();
        prefix_cache.restore_into(cache);
        let out = generate_constrained(model, suffix_tokens, &opts, Some(mask), cache, ws)?;
        e2e_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        last_tokens = out.tokens;
    }

    let decoded = model.tokenizer().decode(&last_tokens);
    let valid_json = parse_response(&decoded).is_ok_and(|p| p.has_tool_call_block);
    let correct_call = is_ha_assist_thermostat_correct(&decoded);

    Ok(ThinkBudgetBenchSummary {
        depth,
        budget,
        e2e_ms: median(&e2e_ms),
        gen_tokens: last_tokens.len(),
        think_tokens: count_think_tokens(&last_tokens),
        valid_json,
        correct_call,
        output_summary: summarize_output(&decoded),
    })
}

fn run_think_budget_benchmarks(
    model: &NeedleModel,
    prompts: &[BenchPrompt],
    depths: &[usize],
    cfg: &Config,
    ws: &mut DecoderWorkspace,
) {
    let Some(ha_prompt) = prompts.iter().find(|p| p.name == "ha_assist_multi") else {
        return;
    };

    let prefix_str = format_prefix(ha_prompt.system, &ha_prompt.tools).expect("valid ha prefix");
    let full_str =
        format_single_turn_prompt(ha_prompt.system, &ha_prompt.tools, ha_prompt.utterance)
            .expect("valid ha prompt");
    let prefix_tokens = model.tokenizer().encode_prompt(&prefix_str);
    let full_tokens = model.tokenizer().encode_prompt(&full_str);
    let suffix_tokens = &full_tokens[prefix_tokens.len()..];
    let max_seq = full_tokens.len() + cfg.max_tokens + 16;

    let grammar =
        ToolCallGrammar::from_tools(&ha_prompt.tools).expect("compile ha_assist_multi grammar");
    let mask = TokenGrammarMask::new(model.tokenizer(), grammar);

    println!();
    println!(
        "## Think-Token Budget Sweep (`max_think_tokens`): `ha_assist_multi` (cached prefix, `restore_into`, probe off)"
    );
    println!();
    println!("| Depth | Budget | E2E (ms) | Gen Tok | Think Tok | Valid JSON | Correct | Output |");
    println!("|---:|---:|---:|---:|---:|:---:|:---:|---|");

    for &depth in depths {
        let prefix_cache =
            match PrefixKvCache::build_with_probe(model, &prefix_tokens, depth, max_seq, false, ws)
            {
                Ok(pc) => pc,
                Err(err) => {
                    eprintln!("prefix build failed at L={depth}: {err}");
                    process::exit(1);
                }
            };
        let mut cache = prefix_cache.clone_kv();

        for &budget in &cfg.think_budgets {
            match bench_think_budget_at_depth(
                model,
                &prefix_cache,
                suffix_tokens,
                &mask,
                depth,
                budget,
                cfg,
                &mut cache,
                ws,
            ) {
                Ok(s) => {
                    let budget_str = s
                        .budget
                        .map_or_else(|| "unlimited".to_owned(), |b| b.to_string());
                    let valid = if s.valid_json { "yes" } else { "NO" };
                    let correct = if s.correct_call { "yes" } else { "NO" };
                    println!(
                        "| `L={}` | `{}` | {:.2} | {} | {} | {} | {} | `{}` |",
                        s.depth,
                        budget_str,
                        s.e2e_ms,
                        s.gen_tokens,
                        s.think_tokens,
                        valid,
                        correct,
                        s.output_summary.replace('|', "\\|"),
                    );
                }
                Err(err) => {
                    eprintln!(
                        "think budget benchmark failed at L={depth} budget={budget:?}: {err}"
                    );
                    process::exit(1);
                }
            }
        }
    }
}

#[allow(clippy::too_many_lines)]
fn run_cached_probe_toggle_benchmarks(
    model: &NeedleModel,
    prompts: &[BenchPrompt],
    depths: &[usize],
    cfg: &Config,
    ws: &mut DecoderWorkspace,
) {
    let Some(ha_prompt) = prompts.iter().find(|p| p.name == "ha_assist_multi") else {
        return;
    };

    let prefix_str = format_prefix(ha_prompt.system, &ha_prompt.tools).expect("valid ha prefix");
    let full_str =
        format_single_turn_prompt(ha_prompt.system, &ha_prompt.tools, ha_prompt.utterance)
            .expect("valid ha prompt");
    let prefix_tokens = model.tokenizer().encode_prompt(&prefix_str);
    let full_tokens = model.tokenizer().encode_prompt(&full_str);
    let suffix_tokens = &full_tokens[prefix_tokens.len()..];
    let max_seq = full_tokens.len() + cfg.max_tokens + 16;

    let grammar =
        ToolCallGrammar::from_tools(&ha_prompt.tools).expect("compile ha_assist_multi grammar");
    let mask = TokenGrammarMask::new(model.tokenizer(), grammar);

    println!();
    println!(
        "## Cached-Prefix `ProbeAccumulator` Off vs On (`ha_assist_multi`, `restore_into` + `finalize_confidence`)"
    );
    println!();
    println!(
        "| Depth | Probe Off E2E (ms) | Probe On E2E (ms) | Savings (ms) | Savings (%) | Confidence |"
    );
    println!("|---:|---:|---:|---:|---:|---:|");

    for &depth in depths {
        let opts = GenerateOptions {
            depth,
            max_new_tokens: cfg.max_tokens,
            forced_first_token: Some(THINK_OPEN_ID),
            think_repetition_penalty: if depth < MAX_LAYERS { 1.15 } else { 1.0 },
            force_tool_call_after_think: true,
            ..GenerateOptions::default()
        };
        let prefix_off =
            PrefixKvCache::build_with_probe(model, &prefix_tokens, depth, max_seq, false, ws)
                .expect("build prefix without probe");
        let prefix_on =
            PrefixKvCache::build_with_probe(model, &prefix_tokens, depth, max_seq, true, ws)
                .expect("build prefix with probe");
        let mut cache = prefix_off.clone_kv();
        let mut working_probe: Option<ProbeAccumulator> = None;

        for _ in 0..cfg.warmup {
            prefix_off.restore_into(&mut cache);
            let _ = generate_constrained_with_probe(
                model,
                suffix_tokens,
                &opts,
                Some(&mask),
                &mut cache,
                None,
                ws,
            )
            .expect("warmup probe off");

            prefix_on.restore_into(&mut cache);
            prefix_on.restore_probe_into(&mut working_probe);
            let _ = generate_constrained_with_probe(
                model,
                suffix_tokens,
                &opts,
                Some(&mask),
                &mut cache,
                working_probe.as_mut(),
                ws,
            )
            .expect("warmup probe on");
            let _ = working_probe
                .as_ref()
                .map(|acc| acc.finalize_confidence(model))
                .transpose()
                .expect("finalize confidence");
        }

        let mut off_ms = Vec::with_capacity(cfg.runs);
        let mut on_ms = Vec::with_capacity(cfg.runs);
        let mut last_conf = 0.0f32;

        for _ in 0..cfg.runs {
            let t0 = Instant::now();
            prefix_off.restore_into(&mut cache);
            let _ = generate_constrained_with_probe(
                model,
                suffix_tokens,
                &opts,
                Some(&mask),
                &mut cache,
                None,
                ws,
            )
            .expect("bench probe off");
            off_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

            let t1 = Instant::now();
            prefix_on.restore_into(&mut cache);
            prefix_on.restore_probe_into(&mut working_probe);
            let _ = generate_constrained_with_probe(
                model,
                suffix_tokens,
                &opts,
                Some(&mask),
                &mut cache,
                working_probe.as_mut(),
                ws,
            )
            .expect("bench probe on");
            last_conf = working_probe
                .as_ref()
                .map(|acc| acc.finalize_confidence(model))
                .transpose()
                .expect("finalize confidence")
                .flatten()
                .unwrap_or(0.0);
            on_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
        }

        let med_off = median(&off_ms);
        let med_on = median(&on_ms);
        let savings_ms = med_on - med_off;
        let savings_pct = if med_on > 0.0 {
            (savings_ms / med_on) * 100.0
        } else {
            0.0
        };
        println!(
            "| `L={depth}` | {med_off:.2} | {med_on:.2} | {savings_ms:+.2} | {savings_pct:+.1}% | {last_conf:.4} |"
        );
    }
}

fn run_agent_benchmarks(
    model: &NeedleModel,
    prompts: &[BenchPrompt],
    cfg: &Config,
    ws: &mut DecoderWorkspace,
) {
    let depths = agent_depths(&cfg.depths);
    run_prefix_benchmarks(model, prompts, &depths, cfg, ws);
    run_grammar_benchmarks(model, prompts, &depths, cfg, ws);
    run_think_budget_benchmarks(model, prompts, &depths, cfg, ws);
    run_cached_probe_toggle_benchmarks(model, prompts, &depths, cfg, ws);
    run_probe_benchmarks(model, prompts, &depths, cfg, ws);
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

    if !cfg.skip_cold {
        for prompt in &prompts {
            let wire_prompt =
                format_single_turn_prompt(prompt.system, &prompt.tools, prompt.utterance)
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
    }

    if !cfg.skip_agent {
        run_agent_benchmarks(&model, &prompts, &cfg, &mut ws);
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
