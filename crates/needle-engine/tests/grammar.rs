//! Unit and integration tests for Needle 3 byte-level JSON Schema grammar constraints
//! and constrained decoding (`needle_engine::grammar`).

use std::path::Path;

use needle_engine::prompt::{
    ToolCall, format_single_turn_prompt, normalize_openai_tools, parse_response,
};
use needle_engine::tokenizer::{
    BOS_ID, CONTEXT_CLOSE_ID, CONTEXT_OPEN_ID, EOS_ID, IM_END_ID, IM_START_ID, NeedleTokenizer,
    PAD_ID, THINK_CLOSE_ID, THINK_OPEN_ID, TOOL_CALL_CLOSE_ID, TOOL_CALL_OPEN_ID,
    TOOL_RESULT_CLOSE_ID, TOOL_RESULT_OPEN_ID, TOOLS_CLOSE_ID, TOOLS_OPEN_ID, UNK_ID,
};
use needle_engine::{
    GenerateOptions, NeedleModel, TokenGrammarMask, ToolCallGrammar, argmax, generate_constrained,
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
