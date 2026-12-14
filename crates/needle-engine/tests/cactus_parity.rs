//! Comprehensive unit and synthetic-model integration tests for `libcactus` parity in
//! `needle-engine`:
//! - Lookahead trigger matching and prefix-invariant tool normalization.
//! - System fact formatting.
//! - Bounded JSON Schema grammar (`integer`, `number`, `string`, `array`, `min_calls`,
//!   `max_calls`, `allowed_tools`, 4-call multi-action turns).
//! - Post-decode validation and grounding gates (negation with `"do not disturb"` exemption,
//!   schema `default` restoration, standalone numeric span grounding, word-boundary enum
//!   grounding & single-option snap, dual-signal confidence floor).
//! - Final-batch `ProbeAccumulator` flush parity against `score_confidence` and
//!   `min_call_token_prob` tracking during constrained decoding.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use cact_core::cact::{CACT_MAGIC, Dtype};
use needle_engine::tokenizer::{
    BOS_ID, CONTEXT_CLOSE_ID, CONTEXT_OPEN_ID, EOS_ID, IM_END_ID, IM_START_ID, PAD_ID,
    THINK_CLOSE_ID, THINK_OPEN_ID, TOOL_CALL_CLOSE_ID, TOOL_CALL_OPEN_ID, TOOL_RESULT_CLOSE_ID,
    TOOL_RESULT_OPEN_ID, TOOLS_CLOSE_ID, TOOLS_OPEN_ID, UNK_ID,
};
use needle_engine::{
    ENGINE_CONFIDENCE_FLOOR, GenerateOptions, NeedleModel, ProbeAccumulator, TokenGrammarMask,
    ToolCall, ToolCallGrammar, ToolCallGrammarOptions, ValidationOptions, combine_confidence,
    format_prefix, format_system_facts, generate_constrained_with_probe, is_negated_request,
    is_negated_request_for_tools, match_triggered_tools, normalize_openai_tools, score_confidence,
    validate_and_ground_calls,
};
use serde_json::{Value, json};

fn accepts(grammar: &ToolCallGrammar, s: &str) -> bool {
    let mut state = grammar.initial_state();
    state.advance_bytes(s.as_bytes()) && state.is_complete()
}

// ---------------------------------------------------------------------------
// 1. Triggers, Normalization Invariance, and System Facts
// ---------------------------------------------------------------------------

#[test]
fn triggers_extracted_and_wire_prefix_stays_invariant() {
    let without_triggers = vec![json!({
        "type": "function",
        "function": {
            "name": "SetLights",
            "description": "Control room lights",
            "parameters": {
                "type": "object",
                "properties": {
                    "room": {"type": "string"},
                    "state": {"type": "string", "enum": ["on", "off"]}
                },
                "required": ["state"]
            }
        }
    })];

    let with_triggers = vec![json!({
        "type": "function",
        "function": {
            "name": "SetLights",
            "description": "Control room lights",
            "triggers": [
                r"^(?![\s\S]*\b(and|then|also)\b)[\s\S]*\blights?\b"
            ],
            "parameters": {
                "type": "object",
                "properties": {
                    "room": {"type": "string"},
                    "state": {"type": "string", "enum": ["on", "off"]}
                },
                "required": ["state"]
            }
        }
    })];

    let norm_plain = normalize_openai_tools(&without_triggers).unwrap();
    let norm_trig = normalize_openai_tools(&with_triggers).unwrap();

    assert_eq!(norm_plain.tools, norm_trig.tools);
    assert_eq!(
        format_prefix(Some("location: kitchen"), &norm_plain.tools).unwrap(),
        format_prefix(Some("location: kitchen"), &norm_trig.tools).unwrap()
    );
    assert_eq!(
        norm_trig.triggers.get("set_lights"),
        Some(&vec![
            r"^(?![\s\S]*\b(and|then|also)\b)[\s\S]*\blights?\b".to_owned()
        ])
    );

    assert_eq!(
        match_triggered_tools(&norm_trig.triggers, "Turn OFF the kitchen lights"),
        vec!["set_lights".to_owned()]
    );
    assert_eq!(
        match_triggered_tools(
            &norm_trig.triggers,
            "Turn off the kitchen lights and lock the front door"
        ),
        Vec::<String>::new()
    );
    assert_eq!(
        match_triggered_tools(&norm_trig.triggers, "Dim the lights then also play jazz"),
        Vec::<String>::new()
    );
}

#[test]
fn match_triggered_tools_skips_malformed_patterns() {
    let mut triggers = HashMap::new();
    triggers.insert(
        "broken_tool".to_owned(),
        vec!["(?invalid".to_owned(), "[unclosed".to_owned()],
    );
    triggers.insert(
        "good_tool".to_owned(),
        vec!["(?invalid".to_owned(), r"\btimer\b".to_owned()],
    );

    assert_eq!(
        match_triggered_tools(&triggers, "Set a TIMER for 5 minutes"),
        vec!["good_tool".to_owned()]
    );
}

#[test]
fn format_system_facts_formats_and_skips_empty() {
    assert_eq!(format_system_facts(&[]), None);
    assert_eq!(format_system_facts(&[("", "val"), ("key", "   ")]), None);
    assert_eq!(
        format_system_facts(&[
            ("date", "2026-09-18 Fri 09:41"),
            ("location", "kitchen"),
            ("empty", ""),
            ("  ", "ignored"),
        ]),
        Some("date: 2026-09-18 Fri 09:41; location: kitchen".to_owned())
    );
}

// ---------------------------------------------------------------------------
// 2. Bounded JSON Schema Grammar & ToolCallGrammarOptions
// ---------------------------------------------------------------------------

#[test]
#[allow(clippy::too_many_lines)]
fn bounded_integer_schema_enforces_min_and_max_byte_by_byte() {
    let tools = vec![json!({
        "name": "set_light",
        "parameters": {
            "type": "object",
            "properties": {
                "brightness": {"type": "integer", "minimum": 0, "maximum": 100},
                "temp": {"type": "integer", "minimum": 10, "maximum": 30},
                "offset": {"type": "integer", "minimum": -20, "maximum": -5},
                "strict_pct": {"type": "integer", "exclusiveMinimum": 0, "exclusiveMaximum": 100}
            }
        }
    })];
    let grammar = ToolCallGrammar::from_tools(&tools).unwrap();

    // 0..=100
    assert!(accepts(
        &grammar,
        r#"[{"name":"set_light","arguments":{"brightness":0}}]"#
    ));
    assert!(accepts(
        &grammar,
        r#"[{"name":"set_light","arguments":{"brightness":1}}]"#
    ));
    assert!(accepts(
        &grammar,
        r#"[{"name":"set_light","arguments":{"brightness":50}}]"#
    ));
    assert!(accepts(
        &grammar,
        r#"[{"name":"set_light","arguments":{"brightness":100}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"set_light","arguments":{"brightness":-1}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"set_light","arguments":{"brightness":101}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"set_light","arguments":{"brightness":150}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"set_light","arguments":{"brightness":15.5}}]"#
    ));

    // 10..=30
    assert!(accepts(
        &grammar,
        r#"[{"name":"set_light","arguments":{"temp":10}}]"#
    ));
    assert!(accepts(
        &grammar,
        r#"[{"name":"set_light","arguments":{"temp":22}}]"#
    ));
    assert!(accepts(
        &grammar,
        r#"[{"name":"set_light","arguments":{"temp":30}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"set_light","arguments":{"temp":0}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"set_light","arguments":{"temp":1}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"set_light","arguments":{"temp":9}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"set_light","arguments":{"temp":31}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"set_light","arguments":{"temp":40}}]"#
    ));

    // Negative range -20..=-5
    assert!(accepts(
        &grammar,
        r#"[{"name":"set_light","arguments":{"offset":-20}}]"#
    ));
    assert!(accepts(
        &grammar,
        r#"[{"name":"set_light","arguments":{"offset":-5}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"set_light","arguments":{"offset":-4}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"set_light","arguments":{"offset":-21}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"set_light","arguments":{"offset":0}}]"#
    ));

    // Exclusive bounds (0, 100) -> 1..=99
    assert!(accepts(
        &grammar,
        r#"[{"name":"set_light","arguments":{"strict_pct":1}}]"#
    ));
    assert!(accepts(
        &grammar,
        r#"[{"name":"set_light","arguments":{"strict_pct":99}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"set_light","arguments":{"strict_pct":0}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"set_light","arguments":{"strict_pct":100}}]"#
    ));
}

#[test]
fn bounded_number_string_and_default_array_max_items() {
    let tools = vec![json!({
        "name": "configure",
        "parameters": {
            "type": "object",
            "properties": {
                "temp": {"type": "number", "minimum": 0.0, "maximum": 30.0},
                "label": {"type": "string", "minLength": 2, "maxLength": 4},
                "tags": {"type": "array", "items": {"type": "integer"}}
            }
        }
    })];
    let grammar = ToolCallGrammar::from_tools(&tools).unwrap();

    // Float bounds + 20-char literal cap
    assert!(accepts(
        &grammar,
        r#"[{"name":"configure","arguments":{"temp":21.5}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"configure","arguments":{"temp":-1.0}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"configure","arguments":{"temp":40.0}}]"#
    ));
    // 21-char float literal rejected by MAX_NUMBER_CHARS = 20
    assert!(!accepts(
        &grammar,
        r#"[{"name":"configure","arguments":{"temp":21.123456789012345678}}]"#
    ));

    // String minLength / maxLength (UTF-8 codepoints)
    assert!(!accepts(
        &grammar,
        r#"[{"name":"configure","arguments":{"label":""}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"configure","arguments":{"label":"a"}}]"#
    ));
    assert!(accepts(
        &grammar,
        r#"[{"name":"configure","arguments":{"label":"ab"}}]"#
    ));
    assert!(accepts(
        &grammar,
        r#"[{"name":"configure","arguments":{"label":"éé"}}]"#
    ));
    assert!(accepts(
        &grammar,
        r#"[{"name":"configure","arguments":{"label":"abcd"}}]"#
    ));
    assert!(!accepts(
        &grammar,
        r#"[{"name":"configure","arguments":{"label":"abcde"}}]"#
    ));

    // Array defaults to max_items = 64 when maxItems is omitted
    let items_64 = vec!["1"; 64].join(",");
    let items_65 = vec!["1"; 65].join(",");
    assert!(accepts(
        &grammar,
        &format!(r#"[{{"name":"configure","arguments":{{"tags":[{items_64}]}}}}]"#)
    ));
    assert!(!accepts(
        &grammar,
        &format!(r#"[{{"name":"configure","arguments":{{"tags":[{items_65}]}}}}]"#)
    ));
}

#[test]
fn grammar_options_filter_tools_force_min_calls_and_allow_4_calls() {
    let tools = vec![
        json!({"name": "lights_off", "parameters": {"type": "object", "properties": {}}}),
        json!({"name": "lock_door", "parameters": {"type": "object", "properties": {}}}),
        json!({"name": "stop_music", "parameters": {"type": "object", "properties": {}}}),
    ];

    // Default grammar allows 3 and 4 calls, rejects 5.
    let default_grammar = ToolCallGrammar::from_tools(&tools).unwrap();
    let three_calls = r#"[{"name":"lights_off","arguments":{}},{"name":"lock_door","arguments":{}},{"name":"stop_music","arguments":{}}]"#;
    let four_calls = r#"[{"name":"lights_off","arguments":{}},{"name":"lock_door","arguments":{}},{"name":"stop_music","arguments":{}},{"name":"lights_off","arguments":{}}]"#;
    let five_calls = r#"[{"name":"lights_off","arguments":{}},{"name":"lock_door","arguments":{}},{"name":"stop_music","arguments":{}},{"name":"lights_off","arguments":{}},{"name":"lock_door","arguments":{}}]"#;
    assert!(accepts(&default_grammar, "[]"));
    assert!(accepts(&default_grammar, three_calls));
    assert!(accepts(&default_grammar, four_calls));
    assert!(!accepts(&default_grammar, five_calls));

    // Filtered + min_calls = 1 disallows [] and unlisted tools.
    let opts = ToolCallGrammarOptions {
        allowed_tools: Some(HashSet::from(["lock_door".to_owned()])),
        min_calls: 1,
        max_calls: Some(2),
    };
    let filtered = ToolCallGrammar::from_tools_with_options(&tools, &opts).unwrap();
    assert!(!accepts(&filtered, "[]"));
    assert!(accepts(
        &filtered,
        r#"[{"name":"lock_door","arguments":{}}]"#
    ));
    assert!(!accepts(
        &filtered,
        r#"[{"name":"lights_off","arguments":{}}]"#
    ));

    // Non-matching allowed_tools returns an error.
    let bad_opts = ToolCallGrammarOptions {
        allowed_tools: Some(HashSet::from(["nonexistent".to_owned()])),
        ..ToolCallGrammarOptions::default()
    };
    assert!(ToolCallGrammar::from_tools_with_options(&tools, &bad_opts).is_err());
}

// ---------------------------------------------------------------------------
// 3. Post-decode Validation & Grounding Gates
// ---------------------------------------------------------------------------

#[test]
fn negation_gate_exempts_do_not_disturb_and_blocks_prohibited_requests() {
    let tools = vec![
        json!({
            "name": "set_mode",
            "parameters": {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "enum": ["normal", "do not disturb", "sleep"]}
                },
                "required": ["mode"]
            }
        }),
        json!({
            "name": "set_lights",
            "parameters": {
                "type": "object",
                "properties": {
                    "area": {"type": "string", "enum": ["study", "office", "kitchen"]},
                    "state": {"type": "string", "enum": ["on", "off"]}
                },
                "required": ["state"]
            }
        }),
    ];

    assert!(!is_negated_request("turn on do not disturb"));
    assert!(!is_negated_request_for_tools(
        "turn on do not disturb",
        &tools
    ));
    assert!(is_negated_request("don't turn on the study lights"));
    assert!(is_negated_request("do not lock the front door"));
    assert!(is_negated_request("please don't turn on do not disturb"));
    assert!(is_negated_request("she told me to turn off the lights"));
    assert!(is_negated_request(r#"he said "turn on the lights""#));

    // Benign "do not disturb" keeps the call.
    let dnd_turn = validate_and_ground_calls(
        vec![ToolCall {
            name: "set_mode".to_owned(),
            arguments: json!({"mode": "do not disturb"}),
        }],
        &tools,
        "turn on do not disturb",
        None,
        Some(0.9),
        Some(0.9),
        ValidationOptions::default(),
    );
    assert!(!dnd_turn.negation);
    assert_eq!(dnd_turn.function_calls.len(), 1);

    // Negated request suppresses call even when `triggered: true`.
    let neg_turn = validate_and_ground_calls(
        vec![ToolCall {
            name: "set_lights".to_owned(),
            arguments: json!({"area": "study", "state": "on"}),
        }],
        &tools,
        "don't turn on the study lights",
        None,
        Some(0.95),
        Some(0.95),
        ValidationOptions {
            triggered: true,
            ..ValidationOptions::default()
        },
    );
    assert!(neg_turn.negation);
    assert_eq!(neg_turn.function_calls, Vec::<ToolCall>::new());
    assert_eq!(neg_turn.suppressed_calls.len(), 1);
    assert!(neg_turn.rules_applied.contains(&"negation"));
}

#[test]
fn numeric_span_grounding_rejects_substrings_and_accepts_number_words() {
    let tools = vec![json!({
        "name": "set_lights",
        "parameters": {
            "type": "object",
            "properties": {
                "brightness": {"type": "integer", "minimum": 0, "maximum": 100},
                "temp": {"type": "integer"}
            },
            "required": ["brightness"]
        }
    })];

    // "150" must NOT ground `15`.
    let ungrounded_turn = validate_and_ground_calls(
        vec![ToolCall {
            name: "set_lights".to_owned(),
            arguments: json!({"brightness": 15}),
        }],
        &tools,
        "set brightness to 150",
        None,
        Some(0.9),
        Some(0.9),
        ValidationOptions::default(),
    );
    assert_eq!(ungrounded_turn.function_calls, Vec::<ToolCall>::new());
    assert_eq!(ungrounded_turn.suppressed_calls.len(), 1);
    assert_eq!(ungrounded_turn.ungrounded, vec!["set_lights.brightness"]);

    // "72" must NOT ground `2`.
    let ungrounded_72 = validate_and_ground_calls(
        vec![ToolCall {
            name: "set_lights".to_owned(),
            arguments: json!({"brightness": 2}),
        }],
        &tools,
        "set it to 72",
        None,
        Some(0.9),
        Some(0.9),
        ValidationOptions::default(),
    );
    assert_eq!(ungrounded_72.function_calls, Vec::<ToolCall>::new());
    assert_eq!(ungrounded_72.suppressed_calls.len(), 1);

    // English number words ("twenty five", "half") DO ground numeric args.
    let word_turn = validate_and_ground_calls(
        vec![ToolCall {
            name: "set_lights".to_owned(),
            arguments: json!({"brightness": 25}),
        }],
        &tools,
        "dim lights to twenty five percent",
        None,
        Some(0.9),
        Some(0.9),
        ValidationOptions::default(),
    );
    assert_eq!(word_turn.function_calls.len(), 1);

    let half_turn = validate_and_ground_calls(
        vec![ToolCall {
            name: "set_lights".to_owned(),
            arguments: json!({"brightness": 50}),
        }],
        &tools,
        "set lights to half",
        None,
        Some(0.9),
        Some(0.9),
        ValidationOptions::default(),
    );
    assert_eq!(half_turn.function_calls.len(), 1);
}

#[test]
fn enum_word_boundary_off_never_matches_office_and_single_option_snaps() {
    let tools = vec![json!({
        "name": "set_lights",
        "parameters": {
            "type": "object",
            "properties": {
                "state": {"type": "string", "enum": ["on", "off"]},
                "area": {"type": "string", "enum": ["kitchen", "office", "living_room"]},
                "color": {"type": "string", "enum": ["red", "blue", "warm_white"]}
            },
            "required": ["state"]
        }
    })];

    // "turn off the lights" (triggered) -> "office" is NOT evidenced by "off", and "red" is not
    // mentioned -> both optional properties are dropped while "state": "off" is kept.
    let turn = validate_and_ground_calls(
        vec![ToolCall {
            name: "set_lights".to_owned(),
            arguments: json!({"state": "on", "area": "office", "color": "red"}),
        }],
        &tools,
        "turn off the lights",
        None,
        Some(0.9),
        Some(0.9),
        ValidationOptions {
            triggered: true,
            ..ValidationOptions::default()
        },
    );
    assert_eq!(turn.function_calls.len(), 1);
    // Single-option snap fixed `state` from "on" -> "off"!
    assert_eq!(turn.function_calls[0].arguments, json!({"state": "off"}));
    assert!(turn.rules_applied.contains(&"snap_single_enum"));
    assert!(turn.rules_applied.contains(&"drop_ungrounded_optional"));

    // "turn on the office lights" -> "off" must NOT snap `state` to "off"!
    let office_turn = validate_and_ground_calls(
        vec![ToolCall {
            name: "set_lights".to_owned(),
            arguments: json!({"state": "on", "area": "office"}),
        }],
        &tools,
        "turn on the office lights",
        None,
        Some(0.9),
        Some(0.9),
        ValidationOptions::default(),
    );
    assert_eq!(office_turn.function_calls.len(), 1);
    assert_eq!(
        office_turn.function_calls[0].arguments,
        json!({"state": "on", "area": "office"})
    );
}

#[test]
fn ungrounded_optional_non_location_enum_is_dropped() {
    let tools = vec![json!({
        "name": "set_thermostat",
        "parameters": {
            "type": "object",
            "properties": {
                "temperature": {"type": "number", "minimum": 50, "maximum": 90},
                "mode": {"type": "string", "enum": ["heat", "cool", "fan only", "off"]}
            },
            "required": ["temperature"]
        }
    })];

    // Hallucinated optional `mode="cool"` when user only spoke temperature -> dropped.
    let dropped_turn = validate_and_ground_calls(
        vec![ToolCall {
            name: "set_thermostat".to_owned(),
            arguments: json!({"temperature": 69, "mode": "cool"}),
        }],
        &tools,
        "Set the thermostat to 69 degrees.",
        None,
        Some(0.8),
        Some(0.6),
        ValidationOptions::default(),
    );
    assert_eq!(dropped_turn.function_calls.len(), 1);
    assert_eq!(
        dropped_turn.function_calls[0].arguments,
        json!({"temperature": 69})
    );
    assert!(
        dropped_turn
            .ungrounded
            .contains(&"set_thermostat.mode".to_owned())
    );
    assert!(
        dropped_turn
            .rules_applied
            .contains(&"drop_ungrounded_optional")
    );

    // Explicitly spoken `mode="heat"` is preserved.
    let kept_turn = validate_and_ground_calls(
        vec![ToolCall {
            name: "set_thermostat".to_owned(),
            arguments: json!({"temperature": 69, "mode": "heat"}),
        }],
        &tools,
        "Set the thermostat to heat at 69 degrees.",
        None,
        Some(0.8),
        Some(0.9),
        ValidationOptions::default(),
    );
    assert_eq!(kept_turn.function_calls.len(), 1);
    assert_eq!(
        kept_turn.function_calls[0].arguments,
        json!({"temperature": 69, "mode": "heat"})
    );
    assert_eq!(kept_turn.ungrounded, Vec::<String>::new());

    // System `<context>` device names (e.g. "Bedroom Fan", "Cool White Lamp") must NOT ground
    // unspoken optional action-modifier enums such as `mode="fan only"` or `mode="cool"`.
    let sys_ctx = "<context>Devices: Bedroom Fan, Cool White Lamp</context>";
    for hallucinated_mode in ["fan only", "cool"] {
        let ctx_turn = validate_and_ground_calls(
            vec![ToolCall {
                name: "set_thermostat".to_owned(),
                arguments: json!({"temperature": 69, "mode": hallucinated_mode}),
            }],
            &tools,
            "Set the thermostat to 69 degrees.",
            Some(sys_ctx),
            Some(0.85),
            Some(0.75),
            ValidationOptions::default(),
        );
        assert_eq!(ctx_turn.function_calls.len(), 1);
        assert_eq!(
            ctx_turn.function_calls[0].arguments,
            json!({"temperature": 69}),
            "system context must not ground unspoken optional mode={hallucinated_mode:?}"
        );
        assert!(
            ctx_turn
                .ungrounded
                .contains(&"set_thermostat.mode".to_owned())
        );
        assert!(ctx_turn.rules_applied.contains(&"drop_ungrounded_optional"));
    }
}

#[test]
fn required_empty_tool_with_only_ungrounded_optional_arg_is_withheld() {
    let tools = vec![
        json!({
            "name": "get_state",
            "parameters": {
                "type": "object",
                "properties": {
                    "domain": {"type": "string", "enum": ["light", "climate", "cover"]}
                },
                "required": []
            }
        }),
        json!({
            "name": "get_time",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }),
    ];

    // Dropping the only argument on a `required: []` tool withholds the call instead of
    // emitting an empty `{}` call.
    let withheld_turn = validate_and_ground_calls(
        vec![ToolCall {
            name: "get_state".to_owned(),
            arguments: json!({"domain": "cover"}),
        }],
        &tools,
        "Is the garage door closed?",
        None,
        Some(0.85),
        Some(0.8),
        ValidationOptions::default(),
    );
    assert_eq!(withheld_turn.function_calls, Vec::<ToolCall>::new());
    assert_eq!(withheld_turn.suppressed_calls.len(), 1);
    assert_eq!(withheld_turn.suppressed_calls[0].name, "get_state");
    assert!(
        withheld_turn
            .ungrounded
            .contains(&"get_state.domain".to_owned())
    );
    assert!(
        withheld_turn
            .rules_applied
            .contains(&"withhold_ungrounded_required")
    );

    // Genuine zero-argument calls (originally `{}`) are preserved.
    let zero_arg_turn = validate_and_ground_calls(
        vec![ToolCall {
            name: "get_time".to_owned(),
            arguments: json!({}),
        }],
        &tools,
        "What time is it?",
        None,
        Some(0.9),
        Some(0.9),
        ValidationOptions::default(),
    );
    assert_eq!(zero_arg_turn.function_calls.len(), 1);
    assert_eq!(zero_arg_turn.function_calls[0].arguments, json!({}));
    assert_eq!(zero_arg_turn.suppressed_calls, Vec::<ToolCall>::new());
}

#[test]
fn non_triggered_ungrounded_required_target_and_unknown_room_withheld() {
    let tools = vec![
        json!({
            "name": "get_state",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "enum": ["living room", "kitchen", "thermostat"]}
                },
                "required": ["target"]
            }
        }),
        json!({
            "name": "set_lights",
            "parameters": {
                "type": "object",
                "properties": {
                    "area": {"type": "string", "enum": ["kitchen", "garage", "all"]},
                    "state": {"type": "string", "enum": ["on", "off"]}
                },
                "required": ["state"]
            }
        }),
    ];

    // Non-triggered irrelevant query emitting hallucinated required `target="living room"` -> withheld.
    let joke_turn = validate_and_ground_calls(
        vec![ToolCall {
            name: "get_state".to_owned(),
            arguments: json!({"target": "living room"}),
        }],
        &tools,
        "Tell me a joke about robots.",
        None,
        Some(0.8),
        Some(0.52),
        ValidationOptions::default(),
    );
    assert_eq!(joke_turn.function_calls, Vec::<ToolCall>::new());
    assert_eq!(joke_turn.suppressed_calls.len(), 1);
    assert_eq!(joke_turn.ungrounded, vec!["get_state.target"]);

    // Non-triggered unknown room ("swimming pool") where model hallucinates `area="garage"` ->
    // withheld instead of dropping `area` and turning on all house lights!
    let pool_turn = validate_and_ground_calls(
        vec![ToolCall {
            name: "set_lights".to_owned(),
            arguments: json!({"area": "garage", "state": "on"}),
        }],
        &tools,
        "Turn on the swimming pool lights.",
        None,
        Some(0.8),
        Some(0.7),
        ValidationOptions::default(),
    );
    assert_eq!(pool_turn.function_calls, Vec::<ToolCall>::new());
    assert_eq!(pool_turn.suppressed_calls.len(), 1);
    assert_eq!(pool_turn.ungrounded, vec!["set_lights.area"]);

    // Non-triggered unknown room ("swimming pool") where model hallucinates `area="all"` ->
    // withheld because query has no universal quantifier ("all"/"every"/"everywhere"/"whole")!
    let pool_all_turn = validate_and_ground_calls(
        vec![ToolCall {
            name: "set_lights".to_owned(),
            arguments: json!({"area": "all", "state": "on"}),
        }],
        &tools,
        "Turn on the swimming pool lights.",
        None,
        Some(0.8),
        Some(0.7),
        ValidationOptions::default(),
    );
    assert_eq!(pool_all_turn.function_calls, Vec::<ToolCall>::new());
    assert_eq!(pool_all_turn.suppressed_calls.len(), 1);
    assert_eq!(pool_all_turn.ungrounded, vec!["set_lights.area"]);

    // Non-triggered wildcard `area="all"` IS evidenced by universal quantifier "everywhere" -> kept!
    let all_turn = validate_and_ground_calls(
        vec![ToolCall {
            name: "set_lights".to_owned(),
            arguments: json!({"area": "all", "state": "off"}),
        }],
        &tools,
        "lights out everywhere",
        None,
        Some(0.8),
        Some(0.7),
        ValidationOptions::default(),
    );
    assert_eq!(all_turn.function_calls.len(), 1);
    assert_eq!(
        all_turn.function_calls[0].arguments,
        json!({"area": "all", "state": "off"})
    );
}

#[test]
fn restore_default_and_dual_signal_confidence_floor() {
    let tools = vec![json!({
        "name": "get_weather",
        "parameters": {
            "type": "object",
            "properties": {
                "unit": {"type": "string", "default": "celsius"}
            },
            "required": ["unit"]
        }
    })];

    assert_eq!(combine_confidence(Some(0.8), Some(0.05)), Some(0.05));
    assert_eq!(combine_confidence(Some(0.8), None), Some(0.8));
    assert_eq!(combine_confidence(None, Some(0.4)), Some(0.4));
    assert_eq!(combine_confidence(None, None), None);

    // Missing/placeholder required default restored; low min_call_token_prob suppresses non-triggered call.
    let low_conf = validate_and_ground_calls(
        vec![ToolCall {
            name: "get_weather".to_owned(),
            arguments: json!({"unit": "weather"}),
        }],
        &tools,
        "what is the weather",
        None,
        Some(0.85),
        Some(0.05),
        ValidationOptions::default(),
    );
    assert_eq!(low_conf.confidence, Some(0.05));
    assert_eq!(low_conf.function_calls, Vec::<ToolCall>::new());
    assert_eq!(low_conf.suppressed_calls.len(), 1);
    assert_eq!(
        low_conf.suppressed_calls[0].arguments,
        json!({"unit": "celsius"})
    );
    assert!(low_conf.rules_applied.contains(&"restore_default"));
    assert!(low_conf.rules_applied.contains(&"confidence_floor"));

    // Triggered turn bypasses confidence floor gate.
    let trig_turn = validate_and_ground_calls(
        vec![ToolCall {
            name: "get_weather".to_owned(),
            arguments: json!({}),
        }],
        &tools,
        "what is the weather",
        None,
        Some(0.85),
        Some(ENGINE_CONFIDENCE_FLOOR * 0.5),
        ValidationOptions {
            triggered: true,
            ..ValidationOptions::default()
        },
    );
    assert_eq!(trig_turn.function_calls.len(), 1);
    assert_eq!(
        trig_turn.function_calls[0].arguments,
        json!({"unit": "celsius"})
    );
}

// ---------------------------------------------------------------------------
// 4. Synthetic Model Integration: Final-Batch ProbeAccumulator Flush & min_call_token_prob
// ---------------------------------------------------------------------------

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(0);

struct TempCactFile {
    path: PathBuf,
}

impl TempCactFile {
    fn write(bytes: &[u8]) -> Self {
        let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "quickwah-cactus-parity-{}-{id}.cact",
            std::process::id()
        ));
        fs::write(&path, bytes).expect("write synthetic .cact");
        Self { path }
    }
}

impl Drop for TempCactFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn f32_to_fp16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = i32::from(((bits >> 23) & 0xFF) as u16);
    let frac = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | u16::from(frac != 0);
    }
    let unbiased = exp - 127;
    if unbiased < -14 {
        return sign;
    }
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    sign | (((unbiased + 15) as u16) << 10) | ((frac >> 13) as u16)
}

fn make_synthetic_tokenizer_blob() -> Vec<u8> {
    let special: [(u32, u8, &str); 16] = [
        (PAD_ID, 2, "<pad>"),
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
    let mut pieces: Vec<(f32, u8, String)> = Vec::with_capacity(276);
    for (_, ptype, surf) in special {
        pieces.push((0.0, ptype, surf.to_owned()));
    }
    for b in 0u8..=255 {
        pieces.push((0.0, 4, format!("<0x{b:02X}>")));
    }
    for (i, surf) in [
        "\u{2581}lights",
        "\u{2581}kitchen",
        "\u{2581}on",
        "\u{2581}off",
    ]
    .into_iter()
    .enumerate()
    {
        pieces.push((-(i as f32), 0, surf.to_owned()));
    }
    let mut blob = Vec::new();
    blob.extend_from_slice(&(pieces.len() as u32).to_le_bytes());
    blob.extend_from_slice(&PAD_ID.to_le_bytes());
    blob.extend_from_slice(&EOS_ID.to_le_bytes());
    blob.extend_from_slice(&BOS_ID.to_le_bytes());
    blob.extend_from_slice(&UNK_ID.to_le_bytes());
    blob.push(1u8);
    blob.push(1u8);
    blob.extend_from_slice(&[0u8; 2]);
    for (score, ptype, surf) in &pieces {
        blob.extend_from_slice(&score.to_le_bytes());
        blob.push(*ptype);
        blob.extend_from_slice(&(surf.len() as u16).to_le_bytes());
        blob.extend_from_slice(surf.as_bytes());
    }
    blob
}

struct DirEntry {
    dtype: Dtype,
    ndim: usize,
    shape: [usize; 4],
    payload: Vec<u8>,
    group_size: usize,
    bits: usize,
}

struct SyntheticCactBuilder {
    entries: Vec<DirEntry>,
}

impl SyntheticCactBuilder {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    fn push_fp16(&mut self, shape: &[usize], values: &[f32]) {
        let mut payload = Vec::with_capacity(values.len() * 2);
        for &v in values {
            payload.extend_from_slice(&f32_to_fp16(v).to_le_bytes());
        }
        let mut shape4 = [0usize; 4];
        shape4[..shape.len()].copy_from_slice(shape);
        self.entries.push(DirEntry {
            dtype: Dtype::Fp16,
            ndim: shape.len(),
            shape: shape4,
            payload,
            group_size: 0,
            bits: 0,
        });
    }

    fn push_fp32(&mut self, shape: &[usize], values: &[f32]) {
        let mut payload = Vec::with_capacity(values.len() * 4);
        for &v in values {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let mut shape4 = [0usize; 4];
        shape4[..shape.len()].copy_from_slice(shape);
        self.entries.push(DirEntry {
            dtype: Dtype::Fp32,
            ndim: shape.len(),
            shape: shape4,
            payload,
            group_size: 0,
            bits: 0,
        });
    }

    fn push_cq(&mut self, rows: usize, cols: usize, bits: usize, seed: usize) {
        let group_size = 128usize;
        let n_groups = cols.div_ceil(group_size);
        let row_bytes = (n_groups * group_size * bits) / 8;
        let idx_bytes = rows * row_bytes;
        let norm_bytes = rows * n_groups * 2;
        let mut payload = Vec::with_capacity(idx_bytes + norm_bytes);
        for r in 0..rows {
            for b in 0..row_bytes {
                let v = ((r.wrapping_mul(37) ^ b.wrapping_mul(13) ^ seed) & 0xFF) as u8;
                payload.push(v);
            }
        }
        let norm_fp16 = f32_to_fp16(0.25).to_le_bytes();
        for _ in 0..(rows * n_groups) {
            payload.extend_from_slice(&norm_fp16);
        }
        self.entries.push(DirEntry {
            dtype: Dtype::Cq,
            ndim: 2,
            shape: [rows, cols, 0, 0],
            payload,
            group_size,
            bits,
        });
    }

    fn push_raw(&mut self, payload: Vec<u8>) {
        self.entries.push(DirEntry {
            dtype: Dtype::Raw,
            ndim: 0,
            shape: [0; 4],
            payload,
            group_size: 0,
            bits: 0,
        });
    }

    fn finish(self, sliding_window: usize) -> Vec<u8> {
        let num_layers = 2usize;
        let num_tensors = self.entries.len();
        let mut header_words = [0u32; 48];
        header_words[0] = CACT_MAGIC;
        header_words[1] = num_tensors as u32;
        header_words[2] = 28;
        header_words[3] = 256;
        header_words[4] = 8;
        header_words[5] = 8192;
        header_words[6] = 8192;
        header_words[7] = 768;
        header_words[8] = 12;
        header_words[9] = 2;
        header_words[10] = num_layers as u32;
        header_words[11] = 48;
        header_words[12] = 64;
        header_words[13] = 128;
        header_words[14] = 1024;
        header_words[15] = 4;
        header_words[16] = sliding_window as u32;
        header_words[17] = 0b10;
        header_words[18] = 0;
        header_words[19] = 3;

        let mut out = Vec::new();
        for w in header_words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out.extend_from_slice(&100_000.0f32.to_le_bytes());
        for i in 0..28usize {
            let v = (i as f32 - 13.5) / 14.0;
            out.extend_from_slice(&v.to_le_bytes());
        }

        let dir_end = 308 + num_tensors * 44;
        let mut cursor = (dir_end + 63) & !63;
        let mut offsets = Vec::with_capacity(num_tensors);
        for entry in &self.entries {
            offsets.push(cursor);
            cursor = (cursor + entry.payload.len() + 63) & !63;
        }
        for (entry, &offset) in self.entries.iter().zip(offsets.iter()) {
            out.push(entry.dtype as u8);
            out.push(entry.ndim as u8);
            out.extend_from_slice(&0u16.to_le_bytes());
            for s in entry.shape {
                out.extend_from_slice(&(s as u32).to_le_bytes());
            }
            out.extend_from_slice(&(offset as u64).to_le_bytes());
            out.extend_from_slice(&(entry.payload.len() as u64).to_le_bytes());
            out.extend_from_slice(&(entry.group_size as u32).to_le_bytes());
            out.extend_from_slice(&(entry.bits as u32).to_le_bytes());
        }
        for (entry, &offset) in self.entries.iter().zip(offsets.iter()) {
            out.resize(offset, 0);
            out.extend_from_slice(&entry.payload);
        }
        out
    }
}

fn build_synthetic_needle_cact() -> Vec<u8> {
    let mut b = SyntheticCactBuilder::new();
    let num_layers = 2usize;

    b.push_cq(8192, 768, 4, 1);
    for l in 0..num_layers {
        let s = (l + 1) * 100;
        b.push_fp16(&[768], &vec![1.0; 768]);
        b.push_cq(576, 768, 2, s + 1);
        b.push_cq(96, 768, 2, s + 2);
        b.push_cq(128, 768, 2, s + 3);
        b.push_fp16(&[3, 576], &vec![0.33; 3 * 576]);
        b.push_fp16(&[3, 96], &vec![0.33; 3 * 96]);
        b.push_fp16(&[3, 128], &vec![0.33; 3 * 128]);
        b.push_fp16(&[48], &[1.0; 48]);
        b.push_fp16(&[48], &[1.0; 48]);
        b.push_cq(768, 768, 2, s + 9);
        b.push_cq(768, 768, 2, s + 10);
        b.push_fp16(&[768], &vec![1.0; 768]);
        b.push_fp16(&[1], &[0.0]);
        b.push_fp16(&[768], &vec![1.0; 768]);
        for _ in 0..5 {
            b.push_fp16(&[1024], &vec![0.5; 1024]);
        }
        for _ in 0..6 {
            b.push_fp16(&[32, 32], &vec![0.05; 32 * 32]);
        }
        b.push_fp16(&[768, 8], &vec![0.05; 768 * 8]);
        b.push_fp16(&[8, 1024], &vec![0.05; 8 * 1024]);
    }
    b.push_fp16(&[num_layers], &vec![0.1; num_layers]);
    b.push_fp16(&[num_layers], &vec![0.1; num_layers]);
    b.push_fp16(&[num_layers], &vec![0.1; num_layers]);
    b.push_fp16(&[num_layers, 4], &vec![0.0; num_layers * 4]);
    b.push_fp16(&[num_layers, 4], &vec![0.0; num_layers * 4]);
    b.push_fp16(&[num_layers, 4, 4], &vec![0.0; num_layers * 16]);
    b.push_cq(num_layers * 4, 3072, 4, 501);
    b.push_cq(num_layers * 4, 3072, 4, 502);
    b.push_cq(num_layers * 16, 3072, 4, 503);

    let p1: Vec<f32> = (0..1024).map(|i| i as f32).collect();
    let p2: Vec<f32> = (0..1024).rev().map(|i| i as f32).collect();
    b.push_fp32(&[1024], &p1);
    b.push_fp32(&[1024], &p2);
    b.push_fp16(&[768], &vec![1.0; 768]);

    // confidence_head
    b.push_fp16(&[1], &[2.0]);
    let num_rows = num_layers + 1;
    b.push_cq(num_rows * 4, 768, 4, 601);
    b.push_fp16(&[num_rows, 4], &vec![1.0; num_rows * 4]);
    b.push_cq(4, 768, 4, 602);
    b.push_fp16(&[4, num_rows, 4], &vec![0.0; 4 * num_rows * 4]);
    b.push_cq(1, 3072, 4, 603);
    b.push_fp16(&[1], &[0.25]);

    b.push_raw(make_synthetic_tokenizer_blob());
    b.finish(64)
}

#[test]
fn final_batch_probe_accumulator_matches_score_confidence_and_tracks_min_prob() {
    let tmp = TempCactFile::write(&build_synthetic_needle_cact());
    let model = NeedleModel::from_file(&tmp.path).expect("load synthetic needle model");

    let tools: Vec<Value> = vec![
        json!({
            "name": "a",
            "parameters": {
                "type": "object",
                "properties": {
                    "s": {"type": "string", "enum": ["on", "off"]}
                },
                "required": ["s"]
            }
        }),
        json!({
            "name": "b",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }),
    ];
    // Case A: empty tool list forces `[]</tool_call>` in a final fast-forwarded batch, hitting
    // the `closed_forced_tool_call` early return. Streaming ProbeAccumulator MUST flush that
    // final batch and match standalone `score_confidence` over the exact full sequence.
    let empty_grammar = ToolCallGrammar::from_tools(&[]).unwrap();
    let empty_mask = TokenGrammarMask::new(model.tokenizer(), empty_grammar);
    let prompt_tokens = vec![BOS_ID, IM_START_ID, 16 + u32::from(b'h'), IM_END_ID];
    let opts = GenerateOptions {
        depth: 2,
        max_new_tokens: 32,
        forced_first_token: Some(THINK_OPEN_ID),
        max_think_tokens: Some(1),
        force_tool_call_after_think: true,
        ..GenerateOptions::default()
    };

    let mut cache = model.new_kv_cache_with_max_seq(128);
    let mut ws = model.new_workspace();
    let mut probe_acc = ProbeAccumulator::new(&model, 2)
        .expect("probe acc init")
        .expect("synthetic model has probe heads");

    let out_closed = generate_constrained_with_probe(
        &model,
        &prompt_tokens,
        &opts,
        Some(&empty_mask),
        &mut cache,
        Some(&mut probe_acc),
        &mut ws,
    )
    .expect("generate_constrained_with_probe (closed)");

    assert_eq!(out_closed.stop_token, Some(TOOL_CALL_CLOSE_ID));
    assert_eq!(out_closed.tokens.last(), Some(&TOOL_CALL_CLOSE_ID));

    let mut full_seq_closed = prompt_tokens.clone();
    full_seq_closed.extend_from_slice(&out_closed.tokens);
    let streamed_closed = probe_acc
        .finalize_confidence(&model)
        .expect("finalize_confidence")
        .expect("confidence_head present");
    let ref_closed =
        score_confidence(&model, &full_seq_closed, 2, &mut ws).expect("score_confidence");
    assert!(
        (streamed_closed - ref_closed).abs() < 1e-4,
        "closed_forced_tool_call streamed confidence {streamed_closed} diverged from reference {ref_closed}"
    );

    // Case B: multi-tool grammar produces non-forced choices inside `<tool_call>` -> tracks
    // `min_call_token_prob` in [0, 1] and flushes ProbeAccumulator cleanly on termination.
    let grammar = ToolCallGrammar::from_tools_with_options(
        &tools,
        &ToolCallGrammarOptions {
            max_calls: Some(1),
            ..ToolCallGrammarOptions::default()
        },
    )
    .unwrap();
    let mask = TokenGrammarMask::new(model.tokenizer(), grammar);

    cache.reset();
    let mut probe_acc_b = ProbeAccumulator::new(&model, 2)
        .expect("probe acc init")
        .expect("synthetic model has probe heads");

    let out = generate_constrained_with_probe(
        &model,
        &prompt_tokens,
        &opts,
        Some(&mask),
        &mut cache,
        Some(&mut probe_acc_b),
        &mut ws,
    )
    .expect("generate_constrained_with_probe (multi-tool)");

    let min_p = out
        .min_call_token_prob
        .expect("min_call_token_prob should be tracked inside <tool_call>");
    assert!((0.0..=1.0).contains(&min_p), "min_p out of range: {min_p}");

    let mut full_seq = prompt_tokens;
    full_seq.extend_from_slice(&out.tokens);
    let streamed_conf = probe_acc_b
        .finalize_confidence(&model)
        .expect("finalize_confidence")
        .expect("confidence_head present");
    let ref_conf = score_confidence(&model, &full_seq, 2, &mut ws).expect("score_confidence");

    assert!(
        (streamed_conf - ref_conf).abs() < 1e-4,
        "streamed confidence {streamed_conf} diverged from reference {ref_conf}"
    );
}
