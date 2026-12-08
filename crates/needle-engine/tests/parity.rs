//! End-to-end Cactus Needle 3 numerical, tokenizer, ladder, and tool-call parity tests
//! against pinned quantized float32 (`quant=True`) oracle fixtures in `tests/fixtures/`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use needle_engine::prompt::{BOS_TAG, ToolCall, format_single_turn_prompt, parse_response};
use needle_engine::tokenizer::{
    BOS_ID, CONTEXT_CLOSE_ID, CONTEXT_OPEN_ID, EOS_ID, IM_END_ID, IM_START_ID, NEEDLE_VOCAB_SIZE,
    PAD_ID, THINK_CLOSE_ID, THINK_OPEN_ID, TOOL_CALL_CLOSE_ID, TOOL_CALL_OPEN_ID,
    TOOL_RESULT_CLOSE_ID, TOOL_RESULT_OPEN_ID, TOOLS_CLOSE_ID, TOOLS_OPEN_ID, UNK_ID,
};
use needle_engine::{
    GenerateOptions, MAX_LAYERS, MIN_LAYERS, NEEDLE3_LADDER_ORDER, NeedleError, NeedleModel,
    active_layers, argmax,
};
use serde::Deserialize;
use serde_json::Value;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crate lives under <repo>/crates/needle-engine")
        .to_path_buf()
}

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
}

fn load_model_or_skip() -> Option<NeedleModel> {
    let model_path = repo_root().join("models/needle3.cact");
    if !model_path.is_file() {
        eprintln!("skipping: {} not present", model_path.display());
        return None;
    }
    Some(NeedleModel::from_file(&model_path).expect("load models/needle3.cact"))
}

fn read_logits_f32(path: &Path) -> Vec<f32> {
    let data = fs::read(path).expect("read logits.f32 fixture");
    assert_eq!(
        data.len() % 4,
        0,
        "logits fixture {} byte length must be a multiple of 4",
        path.display()
    );
    data.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

struct LogitMetrics {
    max_abs_diff: f32,
    rmse: f64,
    cosine_sim: f64,
}

fn compute_logit_metrics(actual: &[f32], expected: &[f32]) -> LogitMetrics {
    assert_eq!(actual.len(), expected.len());
    let mut max_abs_diff = 0.0f32;
    let mut sq_err = 0.0f64;
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;

    for (&a, &b) in actual.iter().zip(expected.iter()) {
        assert!(a.is_finite(), "non-finite actual logit: {a}");
        assert!(b.is_finite(), "non-finite expected logit: {b}");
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
    LogitMetrics {
        max_abs_diff,
        rmse,
        cosine_sim,
    }
}

#[derive(Debug, Deserialize)]
struct GoldenFile {
    oracle: OracleMeta,
    tokenizer: TokenizerGolden,
    prompts: BTreeMap<String, PromptGolden>,
}

#[derive(Debug, Deserialize)]
struct OracleMeta {
    ladder_order: Vec<usize>,
    ladder_depths: Vec<usize>,
    forced_first_token_id: u32,
    max_decode_tokens: usize,
}

#[derive(Debug, Deserialize)]
struct TokenizerGolden {
    vocab_size: usize,
    pad_id: u32,
    eos_id: u32,
    bos_id: u32,
    unk_id: u32,
    add_dummy_prefix: bool,
    byte_fallback: bool,
    special_tokens_0_to_15: Vec<SpecialTokenGolden>,
    cases: Vec<TokenizerCaseGolden>,
}

#[derive(Debug, Deserialize)]
struct SpecialTokenGolden {
    id: u32,
    piece: String,
    #[serde(rename = "type")]
    token_type: u8,
}

#[derive(Debug, Deserialize)]
struct TokenizerCaseGolden {
    name: String,
    text: String,
    token_ids: Vec<u32>,
    decoded: String,
}

#[derive(Debug, Deserialize)]
struct PromptGolden {
    system: Option<String>,
    tools: Vec<Value>,
    utterance: String,
    wire_prompt: String,
    prompt_token_ids: Vec<u32>,
    depths: BTreeMap<String, DepthGolden>,
}

#[derive(Debug, Deserialize)]
struct DepthGolden {
    logits_file: String,
    logits_len: usize,
    top1_token_id: u32,
    logits_head_8: Vec<f32>,
    generated_token_ids: Vec<u32>,
    decoded_text: String,
    tool_calls: Vec<ToolCall>,
    is_refusal: bool,
}

fn load_golden() -> GoldenFile {
    let path = fixtures_dir().join("golden.json");
    let raw =
        fs::read_to_string(&path).expect("read crates/needle-engine/tests/fixtures/golden.json");
    serde_json::from_str(&raw).expect("parse golden.json")
}

#[test]
#[allow(clippy::too_many_lines)]
fn tokenizer_and_prompt_parity_against_golden_fixtures() {
    let golden = load_golden();

    // Verify exported ladder order matches oracle metadata even without model weights.
    assert_eq!(
        NEEDLE3_LADDER_ORDER.as_slice(),
        golden.oracle.ladder_order.as_slice()
    );
    assert_eq!(golden.oracle.forced_first_token_id, THINK_OPEN_ID);

    let Some(model) = load_model_or_skip() else {
        return;
    };

    let tok = model.tokenizer();
    let inner = tok.inner();

    assert_eq!(tok.vocab_size(), golden.tokenizer.vocab_size);
    assert_eq!(tok.vocab_size(), NEEDLE_VOCAB_SIZE);
    assert_eq!(inner.pad_id, golden.tokenizer.pad_id);
    assert_eq!(inner.eos_id, golden.tokenizer.eos_id);
    assert_eq!(inner.bos_id, golden.tokenizer.bos_id);
    assert_eq!(inner.unk_id, golden.tokenizer.unk_id);
    assert_eq!(inner.add_dummy_prefix, golden.tokenizer.add_dummy_prefix);
    assert_eq!(inner.byte_fallback, golden.tokenizer.byte_fallback);

    // Special token ID constants 0..=15
    let expected_constants: [(u32, &str); 16] = [
        (PAD_ID, "<pad>"),
        (EOS_ID, "</s>"),
        (BOS_ID, "<s>"),
        (UNK_ID, "<unk>"),
        (IM_START_ID, "<|im_start|>"),
        (IM_END_ID, "<|im_end|>"),
        (THINK_OPEN_ID, "<think>"),
        (THINK_CLOSE_ID, "</think>"),
        (TOOLS_OPEN_ID, "<tools>"),
        (TOOLS_CLOSE_ID, "</tools>"),
        (TOOL_CALL_OPEN_ID, "<tool_call>"),
        (TOOL_CALL_CLOSE_ID, "</tool_call>"),
        (TOOL_RESULT_OPEN_ID, "<tool_result>"),
        (TOOL_RESULT_CLOSE_ID, "</tool_result>"),
        (CONTEXT_OPEN_ID, "<context>"),
        (CONTEXT_CLOSE_ID, "</context>"),
    ];
    assert_eq!(golden.tokenizer.special_tokens_0_to_15.len(), 16);
    for (spec, &(const_id, const_piece)) in golden
        .tokenizer
        .special_tokens_0_to_15
        .iter()
        .zip(expected_constants.iter())
    {
        assert_eq!(spec.id, const_id);
        assert_eq!(spec.piece, const_piece);
        let piece = tok.piece(spec.id).expect("special piece exists");
        assert_eq!(piece.surface, spec.piece);
        assert_eq!(piece.piece_type as u8, spec.token_type);
    }

    // All 9 tokenizer parity cases (byte-for-byte token ID & decoded text match)
    for case in &golden.tokenizer.cases {
        let actual_ids = tok.encode(&case.text);
        assert_eq!(
            actual_ids, case.token_ids,
            "tokenizer encode mismatch on case {:?}",
            case.name
        );
        let actual_decoded = tok.decode(&actual_ids);
        assert_eq!(
            actual_decoded, case.decoded,
            "tokenizer decode mismatch on case {:?}",
            case.name
        );
    }

    // Full wire prompt formatting & encoding parity for every golden prompt
    for (name, prompt) in &golden.prompts {
        let formatted =
            format_single_turn_prompt(prompt.system.as_deref(), &prompt.tools, &prompt.utterance)
                .expect("format single-turn prompt");

        // `format_single_turn_prompt` prepends `<s>` and serializes `serde_json::Value`
        // objects with alphabetically ordered keys; verify exact outer wire framing and
        // semantic JSON equality of the minified `<tools>...</tools>` payload.
        let expected_with_bos = format!("{BOS_TAG}{}", prompt.wire_prompt);
        let (fmt_before, fmt_rest) = formatted
            .split_once("<tools>")
            .expect("formatted prompt contains <tools>");
        let (fmt_tools_json, fmt_after) = fmt_rest
            .split_once("</tools>")
            .expect("formatted prompt contains </tools>");
        let (exp_before, exp_rest) = expected_with_bos
            .split_once("<tools>")
            .expect("expected prompt contains <tools>");
        let (exp_tools_json, exp_after) = exp_rest
            .split_once("</tools>")
            .expect("expected prompt contains </tools>");

        assert_eq!(
            fmt_before, exp_before,
            "wire prompt prefix mismatch on {name}"
        );
        assert_eq!(
            fmt_after, exp_after,
            "wire prompt suffix mismatch on {name}"
        );
        assert_eq!(
            serde_json::from_str::<Value>(fmt_tools_json).expect("parse formatted tools JSON"),
            serde_json::from_str::<Value>(exp_tools_json).expect("parse expected tools JSON"),
            "minified tools JSON semantic mismatch on {name}"
        );

        let ids_from_expected = tok.encode_prompt(&expected_with_bos);
        assert_eq!(
            ids_from_expected, prompt.prompt_token_ids,
            "encode_prompt(wire_prompt) mismatch on {name}"
        );

        let ids_from_wire = tok.encode_with_bos(&prompt.wire_prompt);
        assert_eq!(
            ids_from_wire, prompt.prompt_token_ids,
            "encode_with_bos(wire_prompt) mismatch on {name}"
        );
    }
}

#[test]
fn logit_parity_against_quantized_float32_oracle() {
    let Some(model) = load_model_or_skip() else {
        return;
    };

    let golden = load_golden();
    let fdir = fixtures_dir();
    let mut ws = model.new_workspace();

    let mut min_cosine = 1.0f64;
    let mut max_diff_overall = 0.0f32;
    let mut checks = 0usize;

    for (name, prompt) in &golden.prompts {
        for &depth in &golden.oracle.ladder_depths {
            let depth_key = depth.to_string();
            let expected = prompt
                .depths
                .get(&depth_key)
                .unwrap_or_else(|| panic!("missing depth {depth} for prompt {name}"));

            let expected_logits = read_logits_f32(&fdir.join(&expected.logits_file));
            assert_eq!(expected_logits.len(), expected.logits_len);
            assert_eq!(expected_logits.len(), NEEDLE_VOCAB_SIZE);
            for (i, (&loaded, &head_val)) in expected_logits
                .iter()
                .zip(expected.logits_head_8.iter())
                .enumerate()
            {
                assert!(
                    (loaded - head_val).abs() < 1e-4,
                    "{name} L={depth}: fixture head[{i}] mismatch ({loaded} vs {head_val})"
                );
            }

            let actual_logits = model
                .forward_logits(&prompt.prompt_token_ids, depth, &mut ws)
                .unwrap_or_else(|e| panic!("forward_logits failed on {name} L={depth}: {e}"));
            assert_eq!(actual_logits.len(), NEEDLE_VOCAB_SIZE);

            let actual_top1 = argmax(&actual_logits);
            let expected_top1 = argmax(&expected_logits);
            assert_eq!(expected_top1, expected.top1_token_id);

            let m = compute_logit_metrics(&actual_logits, &expected_logits);
            min_cosine = min_cosine.min(m.cosine_sim);
            max_diff_overall = max_diff_overall.max(m.max_abs_diff);
            checks += 1;

            eprintln!(
                "[needle logit parity] {name:<16} L={depth:<2}: cosine_sim={:.8}, rmse={:.6}, max_abs_diff={:.6}, top1={actual_top1} (expected {})",
                m.cosine_sim, m.rmse, m.max_abs_diff, expected.top1_token_id
            );

            assert!(
                m.cosine_sim > 0.999,
                "{name} L={depth}: cosine similarity {:.8} <= 0.999 (rmse={:.6}, max_abs_diff={:.6})",
                m.cosine_sim,
                m.rmse,
                m.max_abs_diff
            );
            assert_eq!(
                actual_top1, expected.top1_token_id,
                "{name} L={depth}: top-1 token mismatch (actual={actual_top1}, expected={})",
                expected.top1_token_id
            );
        }
    }

    eprintln!(
        "[needle logit parity] summary: {checks} checks passed, min_cosine={min_cosine:.8}, max_abs_diff={max_diff_overall:.6}"
    );
    assert_eq!(
        checks,
        golden.prompts.len() * golden.oracle.ladder_depths.len()
    );
}

#[test]
fn ladder_greedy_decode_and_tool_call_parity() {
    let Some(model) = load_model_or_skip() else {
        return;
    };

    let golden = load_golden();
    let tok = model.tokenizer();
    let mut ws = model.new_workspace();

    // Verify invalid depths are rejected cleanly.
    for bad in [0usize, 1, MAX_LAYERS + 1] {
        let err = active_layers(bad).expect_err("invalid depth must fail");
        assert!(matches!(
            err,
            NeedleError::InvalidDepth {
                requested,
                min: MIN_LAYERS,
                max: MAX_LAYERS
            } if requested == bad
        ));
        let err = model
            .forward_logits(&[BOS_ID], bad, &mut ws)
            .expect_err("forward_logits with invalid depth must fail");
        assert!(matches!(err, NeedleError::InvalidDepth { .. }));
    }

    for (name, prompt) in &golden.prompts {
        for &depth in &golden.oracle.ladder_depths {
            let depth_key = depth.to_string();
            let expected = prompt
                .depths
                .get(&depth_key)
                .unwrap_or_else(|| panic!("missing depth {depth} for prompt {name}"));

            let opts = GenerateOptions {
                depth,
                max_new_tokens: golden.oracle.max_decode_tokens,
                forced_first_token: Some(golden.oracle.forced_first_token_id),
                stop_tokens: vec![EOS_ID, IM_END_ID, TOOL_CALL_CLOSE_ID],
                ..GenerateOptions::default()
            };

            let out = model
                .generate_greedy(&prompt.prompt_token_ids, &opts, &mut ws)
                .unwrap_or_else(|e| panic!("generate_greedy failed on {name} L={depth}: {e}"));

            // Reconstruct the oracle's inclusive token list (oracle appends the terminating stop token).
            let mut actual_ids = out.tokens.clone();
            if let Some(stop) = out.stop_token {
                actual_ids.push(stop);
            }

            let actual_text = tok.decode(&actual_ids);
            let parsed = parse_response(&actual_text).unwrap_or_else(|e| {
                panic!("parse_response failed on {name} L={depth} ({actual_text:?}): {e}")
            });

            let exact_tokens = actual_ids == expected.generated_token_ids;
            eprintln!(
                "[needle decode parity] {name:<16} L={depth:<2}: tokens={}, stop={:?}, exact_tokens={exact_tokens}, calls={}, refusal={}",
                actual_ids.len(),
                out.stop_token,
                parsed.tool_calls.len(),
                parsed.is_refusal()
            );

            assert!(
                parsed.has_tool_call_block,
                "{name} L={depth}: missing <tool_call> block in {actual_text:?}"
            );
            assert!(
                parsed.thinking.as_deref().is_some_and(|t| !t.is_empty()),
                "{name} L={depth}: missing non-empty <think> block in {actual_text:?}"
            );
            assert_eq!(
                parsed.tool_calls, expected.tool_calls,
                "{name} L={depth}: parsed tool_calls mismatch\n  actual:   {actual_text:?}\n  expected: {:?}",
                expected.decoded_text
            );
            assert_eq!(
                parsed.is_refusal(),
                expected.is_refusal,
                "{name} L={depth}: refusal flag mismatch"
            );
            if depth == MAX_LAYERS {
                assert_eq!(
                    actual_ids, expected.generated_token_ids,
                    "{name} L={depth}: full-depth greedy token IDs mismatch\n  actual:   {actual_text:?}\n  expected: {:?}",
                    expected.decoded_text
                );
                assert_eq!(
                    actual_text, expected.decoded_text,
                    "{name} L={depth}: full-depth decoded text mismatch"
                );
            }
        }
    }
}
