//! Unit and integration tests for Needle 3 byte-level JSON Schema grammar constraints
//! and constrained decoding (`needle_engine::grammar`).

use std::path::Path;

use needle_engine::decoder::{decode_step, prefill_inner};
use needle_engine::prompt::{
    ToolCall, format_single_turn_prompt, normalize_openai_tools, parse_response,
};
use needle_engine::tokenizer::{
    BOS_ID, CONTEXT_CLOSE_ID, CONTEXT_OPEN_ID, EOS_ID, IM_END_ID, IM_START_ID, NeedleTokenizer,
    PAD_ID, THINK_CLOSE_ID, THINK_OPEN_ID, TOOL_CALL_CLOSE_ID, TOOL_CALL_OPEN_ID,
    TOOL_RESULT_CLOSE_ID, TOOL_RESULT_OPEN_ID, TOOLS_CLOSE_ID, TOOLS_OPEN_ID, UNK_ID,
};
use needle_engine::{
    GenerateOptions, GenerateOutput, NeedleModel, ProbeAccumulator, TokenGrammarMask,
    ToolCallGrammar, argmax, generate_constrained, generate_constrained_with_probe,
};
use serde_json::{Value, json};

fn accepts(grammar: &ToolCallGrammar, input: &str) -> bool {
    let mut st = grammar.initial_state();
    st.advance_bytes(input.as_bytes()) && st.is_complete()
}

fn accepts_bytes(grammar: &ToolCallGrammar, input: &[u8]) -> bool {
    let mut st = grammar.initial_state();
    st.advance_bytes(input) && st.is_complete()
}

fn home_assistant_tools() -> Vec<Value> {
    let raw = vec![
        json!({
            "type": "function",
            "function": {
                "name": "HassTurnOn",
                "description": "Turn on a device or area",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "areaName": {"type": "string"},
                        "name": {"type": "string"},
                        "domain": {"type": "string", "enum": ["light", "switch", "fan"]}
                    },
                    "required": ["areaName"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "HassTurnOff",
                "description": "Turn off a device or area",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "areaName": {"type": "string"},
                        "all": {"type": "boolean"}
                    },
                    "required": ["areaName"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "HassLightSet",
                "description": "Set light brightness and color",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "areaName": {"type": "string"},
                        "brightness": {"type": "integer"},
                        "temperature": {"type": "number"},
                        "color": {"type": ["string", "null"]},
                        "preset": {"enum": ["warm", "cool", 1, 10, 100]},
                        "tags": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 1,
                            "maxItems": 3
                        },
                        "meta": {
                            "type": "object",
                            "properties": {
                                "transition": {"type": "number"},
                                "force": {"type": "boolean"}
                            },
                            "required": ["transition"]
                        }
                    },
                    "required": ["areaName", "brightness"]
                }
            }
        }),
    ];
    normalize_openai_tools(&raw).unwrap().tools
}

fn make_synthetic_tokenizer() -> NeedleTokenizer {
    let special = [
        (PAD_ID, 2u8, "<pad>"),
        (EOS_ID, 2, "</s>"),
        (BOS_ID, 2, "<s>"),
        (UNK_ID, 1, "<unk>"),
        (IM_START_ID, 3, "<|im_start|>"),
        (IM_END_ID, 3, "<|im_end|>"),
        (THINK_OPEN_ID, 3, "<think>"),
        (THINK_CLOSE_ID, 3, "</think>"),
        (TOOLS_OPEN_ID, 3, "<tools>"),
        (TOOLS_CLOSE_ID, 3, "</tools>"),
        (TOOL_CALL_OPEN_ID, 3, "<tool_call>"),
        (TOOL_CALL_CLOSE_ID, 3, "</tool_call>"),
        (TOOL_RESULT_OPEN_ID, 3, "<tool_result>"),
        (TOOL_RESULT_CLOSE_ID, 3, "</tool_result>"),
        (CONTEXT_OPEN_ID, 3, "<context>"),
        (CONTEXT_CLOSE_ID, 3, "</context>"),
    ];
    let mut pieces: Vec<(f32, u8, String)> = Vec::new();
    for (_, ptype, surf) in special {
        pieces.push((0.0, ptype, surf.to_owned()));
    }
    for b in 0u8..=255 {
        pieces.push((0.0, 4, format!("<0x{b:02X}>")));
    }
    // Realistic multi-byte BPE pieces crossing JSON boundaries (including \u{2581} spaces).
    let normal_pieces = [
        "[{\"name\":\"",
        "\",\"arguments\":{",
        "\":",
        "\":\u{2581}",
        "\",",
        "\",\u{2581}",
        "\"}",
        "\"}]",
        "}]",
        "},\u{2581}{",
        "[]",
        "hass_turn_on",
        "hass_turn_off",
        "hass_light_set",
        "area_name",
        "brightness",
        "kitchen",
        "living\u{2581}room",
        "light",
        "true",
        "false",
        "null",
        "100",
        "50",
        "3.14",
        "\u{2581}",
        "\\\"",
        "\\n",
        "café",
    ];
    for (idx, surf) in normal_pieces.iter().enumerate() {
        pieces.push((-(idx as f32), 0, (*surf).to_owned()));
    }

    let mut blob = Vec::new();
    blob.extend_from_slice(&(pieces.len() as u32).to_le_bytes());
    blob.extend_from_slice(&PAD_ID.to_le_bytes());
    blob.extend_from_slice(&EOS_ID.to_le_bytes());
    blob.extend_from_slice(&BOS_ID.to_le_bytes());
    blob.extend_from_slice(&UNK_ID.to_le_bytes());
    blob.push(0); // add_dummy_prefix = false
    blob.push(1); // byte_fallback = true
    blob.extend_from_slice(&[0u8; 2]);
    for (score, ptype, surf) in &pieces {
        blob.extend_from_slice(&score.to_le_bytes());
        blob.push(*ptype);
        blob.extend_from_slice(&(surf.len() as u16).to_le_bytes());
        blob.extend_from_slice(surf.as_bytes());
    }
    NeedleTokenizer::from_bytes(&blob).expect("build synthetic tokenizer")
}

#[test]
fn empty_refusal_is_always_allowed() {
    let empty_grammar = ToolCallGrammar::from_tools(&[]).unwrap();
    assert!(accepts(&empty_grammar, "[]"));
    assert!(accepts(&empty_grammar, " [ ] \n"));
    assert!(!accepts(
        &empty_grammar,
        r#"[{"name":"anything","arguments":{}}]"#
    ));

    let ha_grammar = ToolCallGrammar::from_tools(&home_assistant_tools()).unwrap();
    assert!(accepts(&ha_grammar, "[]"));
    assert!(accepts(&ha_grammar, "[  ]"));
}

#[test]
fn declared_tool_names_and_shared_prefixes() {
    let grammar = ToolCallGrammar::from_tools(&home_assistant_tools()).unwrap();

    assert!(accepts(
        &grammar,
        r#"[{"name":"hass_turn_on","arguments":{"area_name":"kitchen"}}]"#
    ));
    assert!(accepts(
        &grammar,
        r#"[{"name":"hass_turn_off","arguments":{"area_name":"kitchen","all":true}}]"#
    ));
    // Undeclared tool name rejected.
    assert!(!accepts(
        &grammar,
        r#"[{"name":"hass_turn_up","arguments":{"area_name":"kitchen"}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"unknown_tool","arguments":{}}]"#
    ));
    // Multiple tool calls in one array.
    assert!(accepts(
        &grammar,
        r#"[{"name":"hass_turn_on","arguments":{"area_name":"kitchen"}},{"name":"hass_turn_off","arguments":{"area_name":"bedroom"}}]"#
    ));
    // Trailing comma rejected.
    assert!(!accepts(
        &grammar,
        r#"[{"name":"hass_turn_on","arguments":{"area_name":"kitchen"}},]"#
    ));
}

#[test]
fn required_optional_ordering_and_no_duplicates() {
    let grammar = ToolCallGrammar::from_tools(&home_assistant_tools()).unwrap();

    // Missing required `brightness`.
    assert!(!accepts(
        &grammar,
        r#"[{"name":"hass_light_set","arguments":{"area_name":"kitchen"}}]"#
    ));
    // Missing required `area_name`.
    assert!(!accepts(
        &grammar,
        r#"[{"name":"hass_light_set","arguments":{"brightness":80}}]"#
    ));
    // Required fields in reverse order.
    assert!(accepts(
        &grammar,
        r#"[{"name":"hass_light_set","arguments":{"brightness":80,"area_name":"kitchen"}}]"#
    ));
    // Duplicate key rejected.
    assert!(!accepts(
        &grammar,
        r#"[{"name":"hass_turn_on","arguments":{"area_name":"kitchen","area_name":"hall"}}]"#
    ));
    // Undeclared property key rejected.
    assert!(!accepts(
        &grammar,
        r#"[{"name":"hass_turn_on","arguments":{"area_name":"kitchen","bogus":1}}]"#
    ));
}

#[test]
fn all_json_types_enums_nested_and_edge_cases() {
    let grammar = ToolCallGrammar::from_tools(&home_assistant_tools()).unwrap();

    // Full valid call exercising string, integer, number, nullable union, mixed enum,
    // bounded array, and nested object with required/optional fields.
    assert!(accepts(
        &grammar,
        r#"[{"name":"hass_light_set","arguments":{"area_name":"kitchen \"main\"\n\u00e9 café 💡","brightness":-50,"temperature":2700.5e-1,"color":null,"preset":10,"tags":["a","b"],"meta":{"transition":1.5,"force":false}}}]"#
    ));
    // Enum prefix disambiguation: 1, 10, 100 all accepted; 1000 or 2 rejected.
    assert!(accepts(
        &grammar,
        r#"[{"name":"hass_light_set","arguments":{"area_name":"k","brightness":0,"preset":1}}]"#
    ));
    assert!(accepts(
        &grammar,
        r#"[{"name":"hass_light_set","arguments":{"area_name":"k","brightness":0,"preset":100}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"hass_light_set","arguments":{"area_name":"k","brightness":0,"preset":1000}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"hass_light_set","arguments":{"area_name":"k","brightness":0,"preset":"hot"}}]"#
    ));

    // Nullable union `["string", "null"]`.
    assert!(accepts(
        &grammar,
        r#"[{"name":"hass_light_set","arguments":{"area_name":"k","brightness":50,"color":"red"}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"hass_light_set","arguments":{"area_name":"k","brightness":50,"color":123}}]"#
    ));

    // Integer rejects floats, leading zeros, bare minus, strings.
    assert!(!accepts(
        &grammar,
        r#"[{"name":"hass_light_set","arguments":{"area_name":"k","brightness":50.5}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"hass_light_set","arguments":{"area_name":"k","brightness":01}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"hass_light_set","arguments":{"area_name":"k","brightness":"50"}}]"#
    ));

    // Number rejects malformed numbers.
    assert!(!accepts(
        &grammar,
        r#"[{"name":"hass_light_set","arguments":{"area_name":"k","brightness":50,"temperature":1.}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"hass_light_set","arguments":{"area_name":"k","brightness":50,"temperature":1e+}}]"#
    ));

    // Array minItems / maxItems.
    assert!(!accepts(
        &grammar,
        r#"[{"name":"hass_light_set","arguments":{"area_name":"k","brightness":50,"tags":[]}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"hass_light_set","arguments":{"area_name":"k","brightness":50,"tags":["a","b","c","d"]}}]"#
    ));

    // Nested object required field enforced.
    assert!(!accepts(
        &grammar,
        r#"[{"name":"hass_light_set","arguments":{"area_name":"k","brightness":50,"meta":{"force":true}}}]"#
    ));

    // Invalid string escapes and unescaped control bytes rejected.
    assert!(!accepts(
        &grammar,
        r#"[{"name":"hass_turn_on","arguments":{"area_name":"bad\xescape"}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"hass_turn_on","arguments":{"area_name":"bad\u123G"}}]"#
    ));
    assert!(!accepts_bytes(
        &grammar,
        b"[{\"name\":\"hass_turn_on\",\"arguments\":{\"area_name\":\"line1\nline2\"}}]"
    ));
    // Invalid UTF-8 bytes rejected inside string.
    assert!(!accepts_bytes(
        &grammar,
        b"[{\"name\":\"hass_turn_on\",\"arguments\":{\"area_name\":\"\xFF\"}}]"
    ));
    // Overlong UTF-8 rejected.
    assert!(!accepts_bytes(
        &grammar,
        b"[{\"name\":\"hass_turn_on\",\"arguments\":{\"area_name\":\"\xC0\x80\"}}]"
    ));
}

#[test]
fn free_form_object_empty_params_const_and_over_64_props() {
    let mut big_props = serde_json::Map::new();
    for i in 0..70 {
        big_props.insert(format!("p_{i:02}"), json!({"type": "integer"}));
    }
    let tools = vec![
        json!({
            "name": "ping"
        }),
        json!({
            "name": "free_meta",
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {"const": "event"},
                    "payload": {"type": "object"}
                },
                "required": ["kind"]
            }
        }),
        json!({
            "name": "wide_tool",
            "parameters": {
                "type": "object",
                "properties": Value::Object(big_props),
                "required": ["p_00", "p_69"]
            }
        }),
    ];
    let grammar = ToolCallGrammar::from_tools(&tools).unwrap();

    assert!(accepts(&grammar, r#"[{"name":"ping","arguments":{}}]"#));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"ping","arguments":{"x":1}}]"#
    ));

    assert!(accepts(
        &grammar,
        r#"[{"name":"free_meta","arguments":{"kind":"event","payload":{"nested":[1,true,null,{"a":"b"}]}}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"free_meta","arguments":{"kind":"other"}}]"#
    ));

    assert!(accepts(
        &grammar,
        r#"[{"name":"wide_tool","arguments":{"p_69":69,"p_00":0,"p_35":35}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"wide_tool","arguments":{"p_00":0}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"wide_tool","arguments":{"p_69":1,"p_69":2,"p_00":0}}]"#
    ));
}

#[test]
fn rejects_malformed_tool_definitions() {
    assert!(ToolCallGrammar::from_tools(&[json!("not_an_object")]).is_err());
    assert!(ToolCallGrammar::from_tools(&[json!({"description": "no name"})]).is_err());
    assert!(
        ToolCallGrammar::from_tools(&[json!({"name": "dup"}), json!({"name": "dup"})]).is_err()
    );
    assert!(
        ToolCallGrammar::from_tools(&[json!({
            "name": "bad_enum",
            "parameters": {
                "type": "object",
                "properties": {"x": {"enum": []}}
            }
        })])
        .is_err()
    );
    assert!(
        ToolCallGrammar::from_tools(&[json!({
            "name": "bad_bounds",
            "parameters": {
                "type": "object",
                "properties": {"a": {"type": "array", "minItems": 3, "maxItems": 1}}
            }
        })])
        .is_err()
    );
}

#[test]
fn token_mask_matches_brute_force() {
    let tok = make_synthetic_tokenizer();
    let tools = home_assistant_tools();
    let grammar = ToolCallGrammar::from_tools(&tools).unwrap();
    let mask = TokenGrammarMask::new(&tok, grammar.clone());
    let vocab_size = tok.vocab_size();

    // Check fast-path equivalence against brute-force at several grammar states (including inside string).
    let prefixes = [
        "",
        "[",
        r#"[{"name":"hass_turn_on","arguments":{"area_name":""#,
        r#"[{"name":"hass_turn_on","arguments":{"area_name":"kit"#,
        r#"[{"name":"hass_light_set","arguments":{"area_name":"k","brightness":5"#,
        r#"[{"name":"hass_turn_on","arguments":{"area_name":"kitchen"}}]"#,
    ];
    for prefix in prefixes {
        let mut st = grammar.initial_state();
        assert!(
            st.advance_bytes(prefix.as_bytes()),
            "prefix should be valid: {prefix}"
        );
        let mut logits = vec![1.0f32; vocab_size];
        mask.mask_logits(&st, &mut logits);

        for tid in 0..vocab_size as u32 {
            let mut probe = st.clone();
            let expected = mask.advance_token(&mut probe, tid);
            let actual = logits[tid as usize].is_finite();
            assert_eq!(
                actual,
                expected,
                "mask mismatch for token {tid} ({:?}) at prefix {prefix:?}",
                tok.piece(tid).map(|p| &p.surface)
            );
        }

        // Special tokens other than TOOL_CALL_CLOSE_ID must always be masked out.
        for special_id in [
            PAD_ID,
            EOS_ID,
            BOS_ID,
            UNK_ID,
            IM_START_ID,
            IM_END_ID,
            THINK_OPEN_ID,
            THINK_CLOSE_ID,
            TOOLS_OPEN_ID,
            TOOLS_CLOSE_ID,
            TOOL_CALL_OPEN_ID,
        ] {
            assert!(
                !logits[special_id as usize].is_finite(),
                "special token {special_id} must be masked"
            );
        }
        assert_eq!(
            logits[TOOL_CALL_CLOSE_ID as usize].is_finite(),
            st.is_complete()
        );
    }
}

#[test]
fn random_constrained_rollouts_produce_100pct_valid_tool_calls() {
    let tok = make_synthetic_tokenizer();
    let tools = home_assistant_tools();
    let grammar = ToolCallGrammar::from_tools(&tools).unwrap();
    let mask = TokenGrammarMask::new(&tok, grammar.clone());
    let vocab_size = tok.vocab_size();

    // Run 60 deterministic pseudo-random constrained rollouts with adversarial random logits.
    let mut rng: u64 = 0x5EED_CAFE_BABE_1234;
    let mut next_u64 = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    let allowed_names = ["hass_turn_on", "hass_turn_off", "hass_light_set"];
    for trial in 0..60 {
        let mut st = grammar.initial_state();
        let mut emitted_tokens = Vec::new();
        let mut closed = false;

        for step in 0..120 {
            let mut logits = vec![0.0f32; vocab_size];
            for (i, l) in logits.iter_mut().enumerate() {
                // Random logits in [-10, 10], biasing toward multi-byte BPE pieces and closing
                // after step 30 so rollouts finish within 120 tokens.
                let r = (next_u64() % 2000) as f32 / 100.0 - 10.0;
                *l = r;
                if step > 25 && i == TOOL_CALL_CLOSE_ID as usize {
                    *l = 50.0;
                } else if step > 18 && i >= 272 {
                    *l += 4.0;
                }
            }
            mask.mask_logits(&st, &mut logits);
            let chosen = argmax(&logits);
            assert!(
                logits[chosen as usize].is_finite(),
                "trial {trial} step {step}: dead-end grammar state"
            );
            if chosen == TOOL_CALL_CLOSE_ID {
                assert!(st.is_complete());
                closed = true;
                break;
            }
            assert!(mask.advance_token(&mut st, chosen));
            emitted_tokens.push(chosen);
        }

        if closed {
            let json_text = tok.decode(&emitted_tokens);
            let calls: Vec<ToolCall> = serde_json::from_str(&json_text)
                .unwrap_or_else(|e| panic!("trial {trial} invalid JSON {json_text:?}: {e}"));
            for call in &calls {
                assert!(
                    allowed_names.contains(&call.name.as_str()),
                    "unexpected tool name: {}",
                    call.name
                );
                let args = call.arguments.as_object().expect("arguments object");
                assert!(
                    args.get("area_name").and_then(Value::as_str).is_some(),
                    "missing required string area_name in {call:?}"
                );
                if call.name == "hass_light_set" {
                    assert!(
                        args.get("brightness").and_then(Value::as_i64).is_some(),
                        "missing required integer brightness in {call:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn any_of_one_of_shared_prefix_keys_and_atomic_advance() {
    let tools = vec![json!({
        "name": "configure",
        "parameters": {
            "type": "object",
            "properties": {
                "a": {"type": "integer"},
                "ab": {"type": "string"},
                "target": {
                    "anyOf": [
                        {
                            "type": "object",
                            "properties": {"entity_id": {"type": "string"}},
                            "required": ["entity_id"]
                        },
                        {
                            "type": "object",
                            "properties": {"area_id": {"type": "string"}},
                            "required": ["area_id"]
                        }
                    ]
                }
            },
            "required": ["a", "target"]
        }
    })];

    let grammar = ToolCallGrammar::from_tools(&tools).unwrap();

    // Shared-prefix keys in both orders; duplicate rejected.
    assert!(accepts(
        &grammar,
        r#"[{"name":"configure","arguments":{"a":1,"ab":"x","target":{"entity_id":"light.k"}}}]"#
    ));
    assert!(accepts(
        &grammar,
        r#"[{"name":"configure","arguments":{"ab":"x","a":1,"target":{"area_id":"kitchen"}}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"configure","arguments":{"a":1,"a":2,"target":{"area_id":"kitchen"}}}]"#
    ));
    // Union rejects object matching neither branch.
    assert!(!accepts(
        &grammar,
        r#"[{"name":"configure","arguments":{"a":1,"target":{"floor_id":"upstairs"}}}]"#
    ));

    // Atomicity: failed advance_byte / advance_bytes leaves state unchanged.
    let mut st = grammar.initial_state();
    assert!(st.advance_bytes(b"[{\"name\":\"configure\",\"arguments\":{"));
    assert!(!st.advance_byte(b'x'));
    assert!(!st.advance_bytes(b"\"unknown\":1"));
    assert!(st.advance_bytes(b"\"a\":7,\"target\":{\"area_id\":\"hall\"}}}]"));
    assert!(st.is_complete());
}

#[test]
fn real_needle3_constrained_generation_across_ladder_depths_if_present() {
    let model_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/needle3.cact");
    if !model_path.is_file() {
        return;
    }

    let model = NeedleModel::from_file(&model_path).expect("load models/needle3.cact");
    let tools = vec![
        json!({
            "name": "set_lights",
            "description": "Turn lights on or off in a room",
            "parameters": {
                "type": "object",
                "properties": {
                    "room": {"type": "string"},
                    "state": {"type": "string", "enum": ["on", "off"]}
                },
                "required": ["room", "state"]
            }
        }),
        json!({
            "name": "set_thermostat",
            "description": "Set target temperature in degrees Fahrenheit",
            "parameters": {
                "type": "object",
                "properties": {
                    "temperature": {"type": "integer"}
                },
                "required": ["temperature"]
            }
        }),
    ];

    let grammar = ToolCallGrammar::from_tools(&tools).expect("compile grammar");
    let mask = TokenGrammarMask::new(model.tokenizer(), grammar);

    let prompt = format_single_turn_prompt(
        Some("date: 2026-09-18 Fri 09:41"),
        &tools,
        "turn on the kitchen lights",
    )
    .expect("format prompt");
    let prompt_tokens = model.tokenizer().encode_prompt(&prompt);

    let mut ws = model.new_workspace();
    for depth in [8usize, 12, 16, 20] {
        let mut cache = model.new_kv_cache_with_max_seq(prompt_tokens.len() + 128);
        let opts = GenerateOptions {
            depth,
            max_new_tokens: 128,
            ..GenerateOptions::default()
        };
        let out = generate_constrained(
            &model,
            &prompt_tokens,
            &opts,
            Some(&mask),
            &mut cache,
            &mut ws,
        )
        .expect("generate_constrained");
        assert_eq!(
            out.tokens.first().copied(),
            Some(THINK_OPEN_ID),
            "depth {depth}: first generated token must be <think>"
        );

        let decoded = model.tokenizer().decode(&out.tokens);
        let parsed = parse_response(&decoded)
            .unwrap_or_else(|e| panic!("depth {depth}: failed to parse {decoded:?}: {e}"));
        for call in &parsed.tool_calls {
            assert!(
                matches!(call.name.as_str(), "set_lights" | "set_thermostat"),
                "depth {depth}: unexpected tool name {}",
                call.name
            );
            let args = call.arguments.as_object().expect("arguments object");
            if call.name == "set_lights" {
                assert!(args.get("room").and_then(Value::as_str).is_some());
                assert!(matches!(
                    args.get("state").and_then(Value::as_str),
                    Some("on" | "off")
                ));
            } else {
                assert!(args.get("temperature").and_then(Value::as_i64).is_some());
            }
        }
    }
}

#[test]
fn peek_and_drain_forced_tokens_handle_singletons_root_complete_and_bounds() {
    let tok = make_synthetic_tokenizer();
    let vocab_size = tok.vocab_size();

    // Schema with a unique `const` string value `"xyz"` and a boolean `true` const so we have
    // byte sequences with no overlapping multi-byte BPE pieces in the synthetic tokenizer.
    let tools = vec![json!({
        "name": "z_op",
        "parameters": {
            "type": "object",
            "properties": {
                "k": {"const": true}
            },
            "required": ["k"]
        }
    })];
    let grammar = ToolCallGrammar::from_tools(&tools).unwrap();
    let mask = TokenGrammarMask::new(&tok, grammar.clone());

    // 1. Initial state allows `[`, `[{`, whitespace -> NOT forced.
    let mut st = grammar.initial_state();
    assert!(!st.is_root_complete());
    assert_eq!(mask.peek_forced_token(&st, vocab_size), None);

    // 2. Inside `"k":t` -> remaining bytes of `true` are `r`, `u`, `e` (each has popcount == 1
    //    in the synthetic vocab: only single-byte pieces `r`, `u`, `e` exist).
    assert!(st.advance_bytes(br#"[{"name":"z_op","arguments":{"k":t"#));
    let expected_r = mask.peek_forced_token(&st, vocab_size);
    assert!(expected_r.is_some(), "expected singleton token for 'r'");
    assert_eq!(tok.decode(&[expected_r.unwrap()]), "r");

    // Draining up to 2 tokens respects `max_tokens`.
    let mut st_capped = st.clone();
    let capped = mask.drain_forced_tokens(&mut st_capped, vocab_size, 2);
    assert_eq!(tok.decode(&capped), "ru");

    // Draining without cap drains `r`, `u`, `e` and stops before `}` (where whitespace is allowed).
    let drained = mask.drain_forced_tokens(&mut st, vocab_size, 16);
    assert_eq!(tok.decode(&drained), "rue");
    assert_eq!(mask.peek_forced_token(&st, vocab_size), None);

    // 3. Respects `out_vocab` bound: if `out_vocab` excludes the matching byte token, returns None.
    let mut st_bound = grammar.initial_state();
    assert!(st_bound.advance_bytes(br#"[{"name":"z_op","arguments":{"k":t"#));
    assert_eq!(mask.peek_forced_token(&st_bound, 16), None);

    // 4. After closing root `]`, `is_root_complete()` is true and `peek_forced_token` returns
    //    `TOOL_CALL_CLOSE_ID` (even though trailing whitespace is allowed by `advance_byte`).
    assert!(st.advance_bytes(b"}}]"));
    assert!(st.is_root_complete());
    assert_eq!(
        mask.peek_forced_token(&st, vocab_size),
        Some(TOOL_CALL_CLOSE_ID)
    );
    assert_eq!(
        mask.drain_forced_tokens(&mut st, vocab_size, 16),
        vec![TOOL_CALL_CLOSE_ID]
    );
    // Out-of-bounds `out_vocab` <= TOOL_CALL_CLOSE_ID returns None.
    assert_eq!(
        mask.peek_forced_token(&st, TOOL_CALL_CLOSE_ID as usize),
        None
    );
}

/// Reference pre-#160 sequential constrained decoder (one `decode_step` per token, no
/// fast-forwarding and no terminal short-circuiting) for bit-exact parity testing.
#[allow(clippy::too_many_lines)]
fn reference_sequential_generate_constrained(
    model: &NeedleModel,
    prompt_tokens: &[u32],
    opts: &GenerateOptions,
    grammar: Option<&TokenGrammarMask>,
    cache: &mut needle_engine::KvCache,
    ws: &mut needle_engine::DecoderWorkspace,
) -> GenerateOutput {
    let active_layers = model.active_layers(opts.depth).expect("active layers");
    let out_vocab = model.out_vocab();
    let post_think_newline_id = {
        let encoded = model.tokenizer().encode("</think>\n<tool_call>");
        if encoded.len() == 3
            && encoded[0] == THINK_CLOSE_ID
            && encoded[2] == TOOL_CALL_OPEN_ID
            && (encoded[1] as usize) < out_vocab
        {
            Some(encoded[1])
        } else {
            None
        }
    };
    let mut generated = Vec::new();
    let mut grammar_state = None;
    let mut masked_logits = Vec::with_capacity(out_vocab);
    let mut in_think = false;
    let mut think_tokens = 0usize;
    let mut post_think_step: u8 = 0; // 0 = none, 1 = emit newline, 2 = emit <tool_call>
    let mut min_call_token_prob: Option<f32> = None;

    let select = |logits: &[f32],
                  st: Option<&needle_engine::GrammarState>,
                  in_think_now: bool,
                  think_count: usize,
                  post_step: u8,
                  buf: &mut Vec<f32>,
                  min_prob: &mut Option<f32>|
     -> u32 {
        if post_step == 1 {
            return post_think_newline_id.expect("post_step==1 requires newline id");
        }
        if post_step == 2 {
            return TOOL_CALL_OPEN_ID;
        }
        if in_think_now && opts.max_think_tokens.is_some_and(|cap| think_count >= cap) {
            return THINK_CLOSE_ID;
        }
        if let (Some(mask), Some(state)) = (grammar, st) {
            buf.clear();
            buf.extend_from_slice(logits);
            mask.mask_logits(state, buf);
            let chosen = argmax(buf);
            if !state.is_root_complete() {
                let mut allowed_count = 0usize;
                let mut max_val = f32::NEG_INFINITY;
                for &v in buf.iter() {
                    if v.is_finite() {
                        allowed_count += 1;
                        if v > max_val {
                            max_val = v;
                        }
                    }
                }
                if allowed_count > 1 && max_val.is_finite() {
                    let sum: f64 = buf
                        .iter()
                        .filter(|v| v.is_finite())
                        .map(|&v| f64::from(v - max_val).exp())
                        .sum();
                    if sum > 0.0 && sum.is_finite() {
                        let p = (f64::from(buf[chosen as usize] - max_val).exp() / sum) as f32;
                        let p = p.clamp(0.0, 1.0);
                        *min_prob = Some(min_prob.map_or(p, |cur| cur.min(p)));
                    }
                }
            }
            chosen
        } else {
            argmax(logits)
        }
    };

    let update = |tok: u32,
                  st: &mut Option<needle_engine::GrammarState>,
                  in_think_now: &mut bool,
                  think_count: &mut usize,
                  post_step: &mut u8| {
        let prev_step = *post_step;
        *post_step = 0;
        if tok == THINK_OPEN_ID {
            *in_think_now = true;
            *think_count = 0;
        } else if tok == THINK_CLOSE_ID {
            *in_think_now = false;
            if opts.force_tool_call_after_think && grammar.is_some() {
                *post_step = if post_think_newline_id.is_some() {
                    1
                } else {
                    2
                };
            }
        } else if prev_step == 1 && Some(tok) == post_think_newline_id {
            *post_step = 2;
        } else if *in_think_now {
            *think_count += 1;
        }

        if tok == TOOL_CALL_OPEN_ID {
            if let Some(mask) = grammar {
                *st = Some(mask.grammar().initial_state());
            }
        } else if let (Some(mask), Some(state)) = (grammar, st.as_mut()) {
            if tok == TOOL_CALL_CLOSE_ID {
                *st = None;
            } else {
                assert!(mask.advance_token(state, tok));
            }
        }
    };

    let mut next_token = if let Some(first) = opts.forced_first_token {
        prefill_inner(model, &active_layers, cache, prompt_tokens, false, ws).expect("prefill");
        if opts.stop_tokens.contains(&first) {
            return GenerateOutput {
                tokens: generated,
                stop_token: Some(first),
                min_call_token_prob,
            };
        }
        generated.push(first);
        update(
            first,
            &mut grammar_state,
            &mut in_think,
            &mut think_tokens,
            &mut post_think_step,
        );
        if generated.len() >= opts.max_new_tokens {
            return GenerateOutput {
                tokens: generated,
                stop_token: None,
                min_call_token_prob,
            };
        }
        let logits = decode_step(model, &active_layers, cache, first, true, ws)
            .expect("decode")
            .expect("logits");
        select(
            logits,
            grammar_state.as_ref(),
            in_think,
            think_tokens,
            post_think_step,
            &mut masked_logits,
            &mut min_call_token_prob,
        )
    } else {
        let logits = prefill_inner(model, &active_layers, cache, prompt_tokens, true, ws)
            .expect("prefill")
            .expect("logits");
        select(
            logits,
            grammar_state.as_ref(),
            in_think,
            think_tokens,
            post_think_step,
            &mut masked_logits,
            &mut min_call_token_prob,
        )
    };

    loop {
        if opts.stop_tokens.contains(&next_token) {
            return GenerateOutput {
                tokens: generated,
                stop_token: Some(next_token),
                min_call_token_prob,
            };
        }
        generated.push(next_token);
        let closed_forced = next_token == TOOL_CALL_CLOSE_ID
            && opts.force_tool_call_after_think
            && grammar.is_some();
        update(
            next_token,
            &mut grammar_state,
            &mut in_think,
            &mut think_tokens,
            &mut post_think_step,
        );
        if closed_forced {
            return GenerateOutput {
                tokens: generated,
                stop_token: Some(TOOL_CALL_CLOSE_ID),
                min_call_token_prob,
            };
        }
        if generated.len() >= opts.max_new_tokens {
            return GenerateOutput {
                tokens: generated,
                stop_token: None,
                min_call_token_prob,
            };
        }
        let logits = decode_step(model, &active_layers, cache, next_token, true, ws)
            .expect("decode")
            .expect("logits");
        next_token = select(
            logits,
            grammar_state.as_ref(),
            in_think,
            think_tokens,
            post_think_step,
            &mut masked_logits,
            &mut min_call_token_prob,
        );
    }
}

fn assert_generate_output_eq(actual: &GenerateOutput, expected: &GenerateOutput, ctx: &str) {
    assert_eq!(actual.tokens, expected.tokens, "{ctx}: tokens mismatch");
    assert_eq!(
        actual.stop_token, expected.stop_token,
        "{ctx}: stop_token mismatch"
    );
    match (actual.min_call_token_prob, expected.min_call_token_prob) {
        (Some(a), Some(e)) => assert!(
            (a - e).abs() < 1e-5,
            "{ctx}: min_call_token_prob mismatch ({a} vs {e})"
        ),
        (None, None) => {}
        (a, e) => panic!("{ctx}: min_call_token_prob presence mismatch ({a:?} vs {e:?})"),
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn fast_forward_matches_sequential_bit_exact_on_ha_assist_multi_if_present() {
    let model_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/needle3.cact");
    if !model_path.is_file() {
        return;
    }

    let model = NeedleModel::from_file(&model_path).expect("load models/needle3.cact");
    let ha_assist_tools = vec![
        json!({
            "name": "hass_turn_on",
            "description": "Turn on a device or area in Home Assistant",
            "parameters": {
                "type": "object",
                "properties": {
                    "area_name": {"type": "string"},
                    "name": {"type": "string"},
                    "domain": {"type": "string", "enum": ["light", "switch", "fan", "cover"]}
                },
                "required": ["area_name"]
            }
        }),
        json!({
            "name": "hass_turn_off",
            "description": "Turn off a device or area in Home Assistant",
            "parameters": {
                "type": "object",
                "properties": {
                    "area_name": {"type": "string"},
                    "name": {"type": "string"},
                    "domain": {"type": "string", "enum": ["light", "switch", "fan", "cover"]}
                },
                "required": ["area_name"]
            }
        }),
        json!({
            "name": "hass_light_set",
            "description": "Set brightness or color of lights",
            "parameters": {
                "type": "object",
                "properties": {
                    "area_name": {"type": "string"},
                    "brightness": {"type": "integer"},
                    "color": {"type": "string"}
                },
                "required": ["area_name"]
            }
        }),
        json!({
            "name": "hass_climate_set_temperature",
            "description": "Set target temperature on a thermostat",
            "parameters": {
                "type": "object",
                "properties": {
                    "area_name": {"type": "string"},
                    "temperature": {"type": "number"},
                    "unit": {"type": "string", "enum": ["F", "C"]}
                },
                "required": ["area_name", "temperature"]
            }
        }),
        json!({
            "name": "hass_timer_start",
            "description": "Start a countdown timer",
            "parameters": {
                "type": "object",
                "properties": {
                    "hours": {"type": "integer"},
                    "minutes": {"type": "integer"},
                    "seconds": {"type": "integer"},
                    "name": {"type": "string"}
                },
                "required": []
            }
        }),
        json!({
            "name": "hass_get_state",
            "description": "Query current state of a device or sensor",
            "parameters": {
                "type": "object",
                "properties": {
                    "area_name": {"type": "string"},
                    "name": {"type": "string"}
                },
                "required": []
            }
        }),
    ];

    let grammar = ToolCallGrammar::from_tools(&ha_assist_tools).expect("compile grammar");
    let mask = TokenGrammarMask::new(model.tokenizer(), grammar);
    let prompt = format_single_turn_prompt(
        Some("date: 2026-09-18 Fri 09:41"),
        &ha_assist_tools,
        "set the living room thermostat to 70 degrees fahrenheit",
    )
    .expect("format prompt");
    let prompt_tokens = model.tokenizer().encode_prompt(&prompt);
    let mut ws = model.new_workspace();

    // 1. Default mode (`force_tool_call_after_think = false`): bit-exact tokens, stop_token,
    //    KV cache sequence length & token history, and streaming probe confidence.
    for depth in [8usize, 12] {
        let opts = GenerateOptions {
            depth,
            max_new_tokens: 128,
            ..GenerateOptions::default()
        };
        let mut cache_seq = model.new_kv_cache_with_max_seq(prompt_tokens.len() + 128);
        let out_seq = reference_sequential_generate_constrained(
            &model,
            &prompt_tokens,
            &opts,
            Some(&mask),
            &mut cache_seq,
            &mut ws,
        );

        let mut cache_ff = model.new_kv_cache_with_max_seq(prompt_tokens.len() + 128);
        let mut probe_acc = ProbeAccumulator::new(&model, depth).expect("probe acc");
        let out_ff = generate_constrained_with_probe(
            &model,
            &prompt_tokens,
            &opts,
            Some(&mask),
            &mut cache_ff,
            probe_acc.as_mut(),
            &mut ws,
        )
        .expect("fast-forward generate");

        assert_generate_output_eq(
            &out_ff,
            &out_seq,
            &format!("depth {depth}: default mode token/stop parity"),
        );
        assert_eq!(
            cache_ff.seq_len(),
            cache_seq.seq_len(),
            "depth {depth}: KV cache seq_len must match when force_tool_call_after_think=false"
        );
        assert_eq!(
            cache_ff.tokens(),
            cache_seq.tokens(),
            "depth {depth}: KV cache token history must match"
        );
        if let Some(acc) = probe_acc {
            let probe_out = acc.finalize(&model).expect("finalize probe");
            assert!(probe_out.confidence.is_some());
        }
    }

    // 2. Production agent mode (`force_tool_call_after_think = true`, `max_think_tokens = Some(4)`):
    //    exercises `max_think_tokens` -> `</think>` -> `<tool_call>` chaining AND terminal
    //    `</tool_call>` short-circuiting (0 extra forward passes after root `]`).
    let opts_forced = GenerateOptions {
        depth: 12,
        max_new_tokens: 128,
        max_think_tokens: Some(4),
        force_tool_call_after_think: true,
        ..GenerateOptions::default()
    };
    let mut cache_seq = model.new_kv_cache_with_max_seq(prompt_tokens.len() + 128);
    let out_seq = reference_sequential_generate_constrained(
        &model,
        &prompt_tokens,
        &opts_forced,
        Some(&mask),
        &mut cache_seq,
        &mut ws,
    );

    let mut cache_ff = model.new_kv_cache_with_max_seq(prompt_tokens.len() + 128);
    let out_ff = generate_constrained(
        &model,
        &prompt_tokens,
        &opts_forced,
        Some(&mask),
        &mut cache_ff,
        &mut ws,
    )
    .expect("fast-forward forced generate");

    assert_generate_output_eq(&out_ff, &out_seq, "forced mode token/stop parity");
    assert_eq!(out_ff.stop_token, Some(TOOL_CALL_CLOSE_ID));
    assert_eq!(out_ff.tokens.last().copied(), Some(TOOL_CALL_CLOSE_ID));
    // Skipping the redundant forward pass on root `]` means cache_ff processed 1 fewer token.
    assert_eq!(
        cache_ff.seq_len() + 1,
        cache_seq.seq_len(),
        "expected terminal </tool_call> short-circuit to skip final forward pass"
    );

    // 3. `max_new_tokens` truncation right inside a forced chain (`<think>` + 4 + `</think>` = 6,
    //    so `<tool_call>` must NOT be emitted).
    let opts_trunc = GenerateOptions {
        depth: 8,
        max_new_tokens: 6,
        max_think_tokens: Some(4),
        force_tool_call_after_think: true,
        ..GenerateOptions::default()
    };
    let mut cache_seq_t = model.new_kv_cache_with_max_seq(prompt_tokens.len() + 16);
    let out_seq_t = reference_sequential_generate_constrained(
        &model,
        &prompt_tokens,
        &opts_trunc,
        Some(&mask),
        &mut cache_seq_t,
        &mut ws,
    );
    let mut cache_ff_t = model.new_kv_cache_with_max_seq(prompt_tokens.len() + 16);
    let out_ff_t = generate_constrained(
        &model,
        &prompt_tokens,
        &opts_trunc,
        Some(&mask),
        &mut cache_ff_t,
        &mut ws,
    )
    .expect("truncated fast-forward");
    assert_generate_output_eq(&out_ff_t, &out_seq_t, "truncated mode");
    assert_eq!(out_ff_t.tokens.len(), 6);
    assert_eq!(out_ff_t.stop_token, None);

    // 4. `TOOL_CALL_CLOSE_ID` in `stop_tokens`: stops without pushing `TOOL_CALL_CLOSE_ID` and
    //    still skips the final forward pass.
    let opts_stop_close = GenerateOptions {
        depth: 8,
        max_new_tokens: 128,
        stop_tokens: vec![EOS_ID, IM_END_ID, TOOL_CALL_CLOSE_ID],
        force_tool_call_after_think: true,
        ..GenerateOptions::default()
    };
    let mut cache_seq_s = model.new_kv_cache_with_max_seq(prompt_tokens.len() + 128);
    let out_seq_s = reference_sequential_generate_constrained(
        &model,
        &prompt_tokens,
        &opts_stop_close,
        Some(&mask),
        &mut cache_seq_s,
        &mut ws,
    );
    let mut cache_ff_s = model.new_kv_cache_with_max_seq(prompt_tokens.len() + 128);
    let out_ff_s = generate_constrained(
        &model,
        &prompt_tokens,
        &opts_stop_close,
        Some(&mask),
        &mut cache_ff_s,
        &mut ws,
    )
    .expect("stop_tokens close fast-forward");
    assert_generate_output_eq(&out_ff_s, &out_seq_s, "stop_tokens close mode");
    assert_eq!(out_ff_s.stop_token, Some(TOOL_CALL_CLOSE_ID));
    assert_ne!(out_ff_s.tokens.last().copied(), Some(TOOL_CALL_CLOSE_ID));
    assert_eq!(cache_ff_s.seq_len() + 1, cache_seq_s.seq_len());
}

/// Regression test for `</think>\n<tool_call>` wire-format preservation under production
/// `quickwah-agent` `GenerateOptions` (`think_repetition_penalty = 1.15`,
/// `force_tool_call_after_think = true`, `max_think_tokens = Some(96)`).
///
/// Previously, forcing `<tool_call>` directly after `</think>` without `\n` caused `L=20` to
/// collapse to an empty `[]` tool call across all think-token budgets.
#[test]
#[allow(clippy::too_many_lines)]
fn production_agent_options_emit_accurate_tool_calls_across_depths_if_model_present() {
    let model_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/needle3.cact");
    if !model_path.exists() {
        eprintln!(
            "skipping production_agent_options_emit_accurate_tool_calls_across_depths_if_model_present: {} not present",
            model_path.display()
        );
        return;
    }

    let model = NeedleModel::from_file(&model_path).expect("load needle3.cact");
    let tools = vec![
        json!({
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
        }),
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

    let prompt = format_single_turn_prompt(
        Some("date: 2026-09-18 Fri 09:41"),
        &tools,
        "set the living room thermostat to 70 degrees fahrenheit",
    )
    .expect("format prompt");
    let prompt_tokens = model.tokenizer().encode_prompt(&prompt);
    let grammar = ToolCallGrammar::from_tools(&tools).expect("compile grammar");
    let mask = TokenGrammarMask::new(model.tokenizer(), grammar);
    let mut ws = model.new_workspace();

    for (depth, max_think) in [
        (12, Some(96)),
        (16, Some(96)),
        (20, Some(96)),
        (20, Some(0)),
    ] {
        let opts = GenerateOptions {
            depth,
            max_new_tokens: 128,
            forced_first_token: Some(THINK_OPEN_ID),
            max_think_tokens: max_think,
            think_repetition_penalty: if depth < needle_engine::MAX_LAYERS {
                1.15
            } else {
                1.0
            },
            force_tool_call_after_think: true,
            ..GenerateOptions::default()
        };
        let mut cache = model.new_kv_cache_with_max_seq(prompt_tokens.len() + 128);
        let out = generate_constrained(
            &model,
            &prompt_tokens,
            &opts,
            Some(&mask),
            &mut cache,
            &mut ws,
        )
        .expect("generate_constrained");

        let decoded = model.tokenizer().decode(&out.tokens);
        assert!(
            decoded.contains("</think>\n<tool_call>"),
            "L={depth} budget={max_think:?}: expected `</think>\\n<tool_call>` wire format, got {decoded:?}"
        );
        let parsed = parse_response(&decoded).expect("parse response");
        assert!(
            parsed.has_tool_call_block,
            "L={depth} budget={max_think:?}: missing tool_call block: {decoded:?}"
        );
        assert_eq!(
            parsed.tool_calls.len(),
            1,
            "L={depth} budget={max_think:?}: expected non-empty single tool call, got {:?} (raw: {decoded:?})",
            parsed.tool_calls
        );
        let call = &parsed.tool_calls[0];
        assert_eq!(
            call.name, "set_temperature",
            "L={depth} budget={max_think:?}: wrong tool name"
        );
        let room = call
            .arguments
            .get("room")
            .and_then(Value::as_str)
            .unwrap_or_default();
        assert!(
            room.to_ascii_lowercase().contains("living"),
            "L={depth} budget={max_think:?}: unexpected room {room:?}"
        );
        let temp = call
            .arguments
            .get("temperature")
            .and_then(Value::as_f64)
            .unwrap_or_default();
        assert!(
            (temp - 70.0).abs() < 1e-6,
            "L={depth} budget={max_think:?}: unexpected temperature {temp}"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn repetition_loop_guard_breaks_l20_think_and_l12_loops_if_model_present() {
    let model_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/needle3.cact");
    if !model_path.exists() {
        eprintln!(
            "skipping repetition_loop_guard_breaks_l20_think_and_l12_loops_if_model_present: {} not present",
            model_path.display()
        );
        return;
    }
    let model = NeedleModel::from_file(&model_path).expect("load needle3.cact");

    let tools = vec![
        json!({
            "name": "hass_turn_off",
            "description": "Turns off/closes a device or entity",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "area": {"type": "string"},
                    "floor": {"type": "string"},
                    "domain": {"type": "array", "items": {"type": "string"}},
                    "device_class": {"type": "array", "items": {"type": "string"}}
                }
            }
        }),
        json!({
            "name": "hass_turn_on",
            "description": "Turns on/opens a device or entity",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "area": {"type": "string"},
                    "floor": {"type": "string"},
                    "domain": {"type": "array", "items": {"type": "string"}},
                    "device_class": {"type": "array", "items": {"type": "string"}}
                }
            }
        }),
        json!({
            "name": "hass_climate_set_temperature",
            "description": "Sets the target temperature of a climate device or area",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "area": {"type": "string"},
                    "temperature": {"type": "number"}
                },
                "required": ["temperature"]
            }
        }),
        json!({
            "name": "assist_satellite_broadcast",
            "description": "Broadcast a message to all assist satellites",
            "parameters": {
                "type": "object",
                "properties": {
                    "message": {"type": "string"}
                },
                "required": ["message"]
            }
        }),
    ];

    let grammar = ToolCallGrammar::from_tools(&tools).expect("compile grammar");
    let mask = TokenGrammarMask::new(model.tokenizer(), grammar);
    let mut ws = model.new_workspace();

    let system = "You are a voice assistant for Home Assistant. Answer in plain text. Keep it simple and to the point.";
    let entity_ctx = "<context>Kitchen Light (Kitchen); Kitchen Island (Kitchen); BedroomLamp1 (Bedroom); BedroomLamp2 (Bedroom); Living Room Lamp (Living Room); Living Room Thermostat (Living Room); Hallway Light (Hallway); Office Desk Light (Office); Porch Light (Porch)</context>";

    let build_prompt = |ctx: Option<&str>, utterance: &str| {
        let mut p = needle_engine::format_prefix(Some(system), &tools).expect("format_prefix");
        if let Some(c) = ctx {
            p.push('\n');
            p.push_str(c);
        }
        p.push_str(&needle_engine::format_first_user_turn(utterance));
        model.tokenizer().encode_prompt(&p)
    };

    // 1. Non-looping L=20 prompt must remain bit-exact with `guard_repetition_loops = false`.
    {
        let prompt_tokens = build_prompt(None, "All lights off.");
        let opts_guarded = GenerateOptions {
            depth: 20,
            max_new_tokens: 384,
            forced_first_token: Some(THINK_OPEN_ID),
            think_repetition_penalty: 1.0,
            force_tool_call_after_think: true,
            guard_repetition_loops: true,
            ..GenerateOptions::default()
        };
        let opts_raw = GenerateOptions {
            guard_repetition_loops: false,
            ..opts_guarded.clone()
        };
        let mut c1 = model.new_kv_cache_with_max_seq(prompt_tokens.len() + 384);
        let out_guarded = generate_constrained(
            &model,
            &prompt_tokens,
            &opts_guarded,
            Some(&mask),
            &mut c1,
            &mut ws,
        )
        .expect("guarded");
        let mut c2 = model.new_kv_cache_with_max_seq(prompt_tokens.len() + 384);
        let out_raw = generate_constrained(
            &model,
            &prompt_tokens,
            &opts_raw,
            Some(&mask),
            &mut c2,
            &mut ws,
        )
        .expect("raw");
        assert_eq!(
            out_guarded, out_raw,
            "non-looping L=20 trace must stay bit-exact when loop guard is enabled"
        );
    }

    // 2. L=20 prompts with entity context that previously looped to 384 tokens must break early
    //    and emit valid `hass_turn_off` tool calls.
    for utterance in ["All lights off.", "Kitchen lights off."] {
        let prompt_tokens = build_prompt(Some(entity_ctx), utterance);
        let opts = GenerateOptions {
            depth: 20,
            max_new_tokens: 384,
            forced_first_token: Some(THINK_OPEN_ID),
            think_repetition_penalty: 1.0,
            force_tool_call_after_think: true,
            ..GenerateOptions::default()
        };
        let mut cache = model.new_kv_cache_with_max_seq(prompt_tokens.len() + 384);
        let out = generate_constrained(
            &model,
            &prompt_tokens,
            &opts,
            Some(&mask),
            &mut cache,
            &mut ws,
        )
        .expect("L=20 generate_constrained");
        assert!(
            out.tokens.len() < 200,
            "L=20 '{utterance}': expected loop guard to break well below 384 tokens, got {}",
            out.tokens.len()
        );
        let decoded = model.tokenizer().decode(&out.tokens);
        let parsed = parse_response(&decoded).expect("parse L=20 response");
        assert!(
            parsed.has_tool_call_block && !parsed.tool_calls.is_empty(),
            "L=20 '{utterance}': expected non-empty tool_calls, got {decoded:?}"
        );
        assert!(
            parsed.tool_calls.iter().any(|c| c.name == "hass_turn_off"),
            "L=20 '{utterance}': expected hass_turn_off, got {:?}",
            parsed.tool_calls
        );
    }

    // 3. L=12 with `max_think_tokens = None` and `max_think_tokens = Some(0)` on
    //    "Set thermostat to 70 degrees." must both terminate cleanly well below 384 tokens.
    for max_think in [None, Some(0usize)] {
        let prompt_tokens = build_prompt(Some(entity_ctx), "Set thermostat to 70 degrees.");
        let opts = GenerateOptions {
            depth: 12,
            max_new_tokens: 384,
            forced_first_token: Some(THINK_OPEN_ID),
            max_think_tokens: max_think,
            think_repetition_penalty: 1.15,
            force_tool_call_after_think: true,
            ..GenerateOptions::default()
        };
        let mut cache = model.new_kv_cache_with_max_seq(prompt_tokens.len() + 384);
        let out = generate_constrained(
            &model,
            &prompt_tokens,
            &opts,
            Some(&mask),
            &mut cache,
            &mut ws,
        )
        .expect("L=12 generate_constrained");
        assert!(
            out.tokens.len() < 200,
            "L=12 max_think={max_think:?}: expected < 200 tokens, got {}",
            out.tokens.len()
        );
        let decoded = model.tokenizer().decode(&out.tokens);
        let parsed = parse_response(&decoded).expect("parse L=12 response");
        assert!(
            parsed.has_tool_call_block && !parsed.tool_calls.is_empty(),
            "L=12 max_think={max_think:?}: expected tool_calls, got {decoded:?}"
        );
        assert!(
            parsed
                .tool_calls
                .iter()
                .any(|c| c.name == "hass_climate_set_temperature"),
            "L=12 max_think={max_think:?}: expected hass_climate_set_temperature, got {:?}",
            parsed.tool_calls
        );
    }
}
