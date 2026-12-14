//! Generic, domain-agnostic, schema-driven post-decode grounding, contradiction, and
//! confidence-floor validation gates for Needle 3 tool calls.
//!
//! Mirrors official `libcactus` post-decode validation without any intent-specific utterance
//! parsing:
//! 1. Negation / prohibition / reported-speech contradiction gate (respecting declared enum
//!    literals such as `"do not disturb"`).
//! 2. Schema `"default"` restoration for missing or placeholder required properties.
//! 3. Numeric span grounding against standalone numeric tokens and English number words in
//!    `query` / `system`.
//! 4. Word-boundary enum grounding and single-option snap (`"off"` never matches `"office"`).
//! 5. Dual-signal confidence floor (`min(head_confidence, min_call_token_prob)`).

use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value};

use crate::prompt::ToolCall;

/// Default minimum combined confidence required for non-triggered tool calls.
pub const ENGINE_CONFIDENCE_FLOOR: f32 = 0.10;

/// Combines the probe `confidence_head` score and the minimum grammar-masked token probability
/// inside `<tool_call>...</tool_call>` via `min(h, p)`.
#[must_use]
pub fn combine_confidence(
    head_confidence: Option<f32>,
    min_call_token_prob: Option<f32>,
) -> Option<f32> {
    match (head_confidence, min_call_token_prob) {
        (Some(h), Some(p)) => Some(h.min(p)),
        (Some(h), None) => Some(h),
        (None, Some(p)) => Some(p),
        (None, None) => None,
    }
}

/// Configuration for [`validate_and_ground_calls`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ValidationOptions {
    /// Whether this turn was matched by a tool trigger regex (exempts calls from the
    /// confidence floor gate, while still enforcing negation and grounding gates).
    pub triggered: bool,
    /// Minimum combined confidence required when `triggered == false`.
    pub confidence_floor: f32,
    /// When `true`, withholds calls whose required enum arguments (without a schema `default`)
    /// have no word-boundary evidence in `query` or `system`.
    pub strict_required_enums: bool,
}

impl Default for ValidationOptions {
    fn default() -> Self {
        Self {
            triggered: false,
            confidence_floor: ENGINE_CONFIDENCE_FLOOR,
            strict_required_enums: false,
        }
    }
}

/// Outcome of [`validate_and_ground_calls`].
#[derive(Debug, Clone, PartialEq)]
pub struct ValidatedTurn {
    /// Tool calls that passed all validation and grounding gates.
    pub function_calls: Vec<ToolCall>,
    /// Tool calls withheld by negation, ungrounded required arguments, or confidence floor.
    pub suppressed_calls: Vec<ToolCall>,
    /// Fully-qualified `<tool>.<property>` names that failed grounding checks.
    pub ungrounded: Vec<String>,
    /// `true` if the user utterance was classified as a negated/prohibited/reported request.
    pub negation: bool,
    /// Ordered list of gate rule identifiers applied during validation.
    pub rules_applied: Vec<&'static str>,
    /// Combined dual-signal confidence score (`min(head_confidence, min_call_token_prob)`).
    pub confidence: Option<f32>,
}

/// Returns `true` if `query` expresses a negated/prohibited command or quoted reported speech
/// (e.g. `"don't turn on the lights"`, `"do not lock the door"`, `"never play music"`,
/// `"she told me to turn off the lights"`, `"he said \"turn on the lights\""`), while avoiding
/// false positives on benign phrases like `"do not disturb"`.
#[must_use]
pub fn is_negated_request(query: &str) -> bool {
    is_negated_request_with_exclusions(query, &[])
}

/// Like [`is_negated_request`], but also treats any declared enum literal from `normalized_tools`
/// (such as `"do not disturb"`) as non-negation text before evaluating negation/reported-speech
/// patterns.
#[must_use]
pub fn is_negated_request_for_tools(query: &str, normalized_tools: &[Value]) -> bool {
    let mut enum_literals = Vec::new();
    for tool in normalized_tools {
        collect_enum_literals(tool, &mut enum_literals);
    }
    is_negated_request_with_exclusions(query, &enum_literals)
}

fn collect_enum_literals(val: &Value, out: &mut Vec<String>) {
    let Some(obj) = val.as_object() else {
        return;
    };
    if let Some(arr) = obj.get("enum").and_then(Value::as_array) {
        for item in arr {
            if let Some(s) = item.as_str() {
                let norm = normalize_phrase(s);
                if norm.contains(' ') {
                    out.push(norm);
                }
            }
        }
    }
    if let Some(s) = obj.get("const").and_then(Value::as_str) {
        let norm = normalize_phrase(s);
        if norm.contains(' ') {
            out.push(norm);
        }
    }
    for key in ["function", "parameters", "items"] {
        if let Some(sub) = obj.get(key) {
            collect_enum_literals(sub, out);
        }
    }
    if let Some(props) = obj.get("properties").and_then(Value::as_object) {
        for sub in props.values() {
            collect_enum_literals(sub, out);
        }
    }
    for key in ["anyOf", "oneOf", "allOf"] {
        if let Some(arr) = obj.get(key).and_then(Value::as_array) {
            for sub in arr {
                collect_enum_literals(sub, out);
            }
        }
    }
}

const NEGATION_PHRASES: &[&str] = &[
    "don't",
    "dont",
    "do not",
    "never",
    "shouldn't",
    "should not",
    "mustn't",
    "must not",
    "no need to",
];

const REPORTED_SPEECH_PHRASES: &[&str] = &[
    "she told me to",
    "he told me to",
    "they told me to",
    "someone told me to",
    "she asked me to",
    "he asked me to",
    "they asked me to",
    "she said",
    "he said",
    "they said",
    "someone said",
    "told me \"",
    "said \"",
];

fn is_negated_request_with_exclusions(query: &str, enum_literals: &[String]) -> bool {
    let mut cleaned = query.to_lowercase().replace('\u{2019}', "'");

    // Mask built-in benign phrase and any declared multi-word enum literals before checking negation.
    cleaned = strip_whole_phrase(&cleaned, "do not disturb");
    for lit in enum_literals {
        if !lit.is_empty() {
            cleaned = strip_whole_phrase(&cleaned, lit);
        }
    }

    // 1. Direct prohibition / negation phrases at word boundaries.
    for phrase in NEGATION_PHRASES {
        if contains_whole_phrase_raw(&cleaned, phrase) {
            return true;
        }
    }

    // 2. Reported / quoted speech (e.g. `she said "..."`, `he told me to ...`).
    for phrase in REPORTED_SPEECH_PHRASES {
        if phrase.ends_with('"') {
            if cleaned.contains(phrase) {
                return true;
            }
        } else if contains_whole_phrase_raw(&cleaned, phrase) {
            return true;
        }
    }

    false
}

/// Validates and grounds decoded tool calls against their normalized JSON schemas, user `query`,
/// optional `system` facts, and dual-signal confidence scores.
#[allow(clippy::too_many_lines)]
#[must_use]
pub fn validate_and_ground_calls(
    calls: Vec<ToolCall>,
    normalized_tools: &[Value],
    query: &str,
    system: Option<&str>,
    head_confidence: Option<f32>,
    min_call_token_prob: Option<f32>,
    opts: ValidationOptions,
) -> ValidatedTurn {
    let confidence = combine_confidence(head_confidence, min_call_token_prob);
    let mut rules_applied: Vec<&'static str> = Vec::new();
    let mut suppressed_calls: Vec<ToolCall> = Vec::new();
    let mut ungrounded: Vec<String> = Vec::new();

    // (a) Contradiction / negation gate (applies even when `opts.triggered == true`).
    let negation = is_negated_request_for_tools(query, normalized_tools);
    if negation {
        if !calls.is_empty() {
            suppressed_calls.extend(calls);
            push_rule(&mut rules_applied, "negation");
        }
        return ValidatedTurn {
            function_calls: Vec::new(),
            suppressed_calls,
            ungrounded,
            negation: true,
            rules_applied,
            confidence,
        };
    }

    // Index tool schemas by name.
    let mut tool_schemas: HashMap<&str, &Map<String, Value>> =
        HashMap::with_capacity(normalized_tools.len());
    for raw in normalized_tools {
        if let Some(obj) = raw.as_object() {
            let inner = if obj.get("type").and_then(Value::as_str) == Some("function") {
                obj.get("function").and_then(Value::as_object)
            } else {
                Some(obj)
            };
            if let Some(inner_obj) = inner {
                if let Some(name) = inner_obj.get("name").and_then(Value::as_str) {
                    tool_schemas.insert(name, inner_obj);
                }
            }
        }
    }

    let query_norm = normalize_phrase(query);
    let system_norm = system.map(normalize_phrase).unwrap_or_default();
    let combined_text = match system {
        Some(sys) if !sys.is_empty() => format!("{query} {sys}"),
        _ => query.to_owned(),
    };
    let grounded_numbers = extract_grounded_numbers(&combined_text);
    let system_location = system.and_then(extract_system_location);

    let mut kept_calls: Vec<ToolCall> = Vec::with_capacity(calls.len());

    for mut call in calls {
        let Some(schema_obj) = tool_schemas.get(call.name.as_str()).copied() else {
            kept_calls.push(call);
            continue;
        };
        let Some(params) = schema_obj.get("parameters").and_then(Value::as_object) else {
            kept_calls.push(call);
            continue;
        };
        let properties = params.get("properties").and_then(Value::as_object);
        let required: HashSet<&str> = params
            .get("required")
            .and_then(Value::as_array)
            .map(|arr| arr.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();

        if !call.arguments.is_object() {
            call.arguments = Value::Object(Map::new());
        }
        let Some(args_map) = call.arguments.as_object_mut() else {
            kept_calls.push(call);
            continue;
        };

        // (b) Schema `default` restoration for required properties.
        if let Some(props) = properties {
            let name_tokens: Vec<String> = call
                .name
                .split('_')
                .filter(|t| !t.is_empty())
                .map(str::to_lowercase)
                .collect();
            for &req_prop in &required {
                let Some(prop_schema) = props.get(req_prop).and_then(Value::as_object) else {
                    continue;
                };
                let Some(default_val) = prop_schema.get("default") else {
                    continue;
                };
                let should_restore = match args_map.get(req_prop) {
                    None => true,
                    Some(Value::String(s)) => {
                        let s_low = s.to_lowercase();
                        name_tokens.iter().any(|tok| tok == &s_low)
                            && Value::String(s.clone()) != *default_val
                    }
                    Some(_) => false,
                };
                if should_restore {
                    args_map.insert(req_prop.to_owned(), default_val.clone());
                    push_rule(&mut rules_applied, "restore_default");
                }
            }
        }

        let mut withhold_call = false;
        let mut keys_to_drop: Vec<String> = Vec::new();

        if let Some(props) = properties {
            // Collect keys first so we can mutate `args_map` cleanly.
            let prop_keys: Vec<String> = args_map.keys().cloned().collect();
            for prop_name in prop_keys {
                let Some(prop_schema) = props.get(&prop_name).and_then(Value::as_object) else {
                    continue;
                };
                let is_required = required.contains(prop_name.as_str());
                let has_default = prop_schema.contains_key("default");

                // (c) Numeric span grounding.
                if is_numeric_schema(prop_schema) {
                    if let Some(num_val) = args_map.get(&prop_name).and_then(Value::as_f64) {
                        let matches_default = prop_schema
                            .get("default")
                            .and_then(Value::as_f64)
                            .is_some_and(|d| (d - num_val).abs() < 1e-6);
                        if !matches_default && !number_is_grounded(num_val, &grounded_numbers) {
                            ungrounded.push(format!("{}.{prop_name}", call.name));
                            if is_required && !has_default {
                                withhold_call = true;
                            } else {
                                keys_to_drop.push(prop_name.clone());
                                push_rule(&mut rules_applied, "drop_ungrounded_optional");
                            }
                            continue;
                        }
                    }
                }

                // (d) Word-boundary enum grounding & single-option snap.
                if let Some(enum_arr) = prop_schema.get("enum").and_then(Value::as_array) {
                    let enum_strs: Vec<&str> = enum_arr.iter().filter_map(Value::as_str).collect();
                    if enum_strs.is_empty() {
                        continue;
                    }

                    // Single-option snap when >= 2 options and query mentions exactly one.
                    if enum_strs.len() >= 2 {
                        if let Some(unique_opt) = unique_enum_match(&query_norm, &enum_strs) {
                            let current = args_map.get(&prop_name).and_then(Value::as_str);
                            if current != Some(unique_opt) {
                                args_map.insert(
                                    prop_name.clone(),
                                    Value::String(unique_opt.to_owned()),
                                );
                                push_rule(&mut rules_applied, "snap_single_enum");
                            }
                        }
                    }

                    let Some(emitted) = args_map.get(&prop_name).and_then(Value::as_str) else {
                        continue;
                    };

                    if is_required
                        && !has_default
                        && (opts.strict_required_enums
                            || (!opts.triggered
                                && (is_location_prop(&prop_name) || prop_name == "name")))
                    {
                        let evidenced = enum_value_evidenced(&query_norm, emitted)
                            || enum_value_evidenced(&system_norm, emitted);
                        if !evidenced {
                            ungrounded.push(format!("{}.{prop_name}", call.name));
                            withhold_call = true;
                            continue;
                        }
                    }

                    if !is_required && !has_default {
                        if is_location_prop(&prop_name) {
                            let is_room_prop = matches!(
                                prop_name.as_str(),
                                "area" | "room" | "location" | "floor" | "zone"
                            );
                            let is_wildcard = matches!(
                                emitted.to_ascii_lowercase().as_str(),
                                "all" | "everywhere"
                            );
                            let wildcard_evidenced = is_room_prop
                                && is_wildcard
                                && ["all", "every", "everywhere", "whole"]
                                    .iter()
                                    .any(|w| contains_whole_phrase_raw(&query_norm, w));
                            let evidenced_in_query =
                                wildcard_evidenced || enum_value_evidenced(&query_norm, emitted);
                            let evidenced_in_sys = system_location
                                .as_deref()
                                .is_some_and(|loc| enum_value_evidenced(loc, emitted));
                            if !evidenced_in_query && !evidenced_in_sys {
                                ungrounded.push(format!("{}.{prop_name}", call.name));
                                if !opts.triggered && is_room_prop {
                                    withhold_call = true;
                                } else {
                                    keys_to_drop.push(prop_name.clone());
                                    push_rule(&mut rules_applied, "drop_ungrounded_optional");
                                }
                            }
                        } else if is_color_prop(&prop_name) {
                            let any_color_in_query = enum_strs
                                .iter()
                                .any(|opt| enum_value_evidenced(&query_norm, opt))
                                || has_any_color_word(&query_norm);
                            if !any_color_in_query {
                                ungrounded.push(format!("{}.{prop_name}", call.name));
                                keys_to_drop.push(prop_name.clone());
                                push_rule(&mut rules_applied, "drop_ungrounded_optional");
                            }
                        } else if !enum_value_evidenced(&query_norm, emitted) {
                            ungrounded.push(format!("{}.{prop_name}", call.name));
                            keys_to_drop.push(prop_name.clone());
                            push_rule(&mut rules_applied, "drop_ungrounded_optional");
                        }
                    }
                }
            }
        }

        if withhold_call {
            suppressed_calls.push(call);
            push_rule(&mut rules_applied, "withhold_ungrounded_required");
        } else {
            let had_args = call.arguments.as_object().is_some_and(|m| !m.is_empty());
            if let Some(args_map) = call.arguments.as_object_mut() {
                for key in keys_to_drop {
                    args_map.remove(&key);
                }
            }
            if had_args && call.arguments.as_object().is_some_and(Map::is_empty) {
                suppressed_calls.push(call);
                push_rule(&mut rules_applied, "withhold_ungrounded_required");
            } else {
                kept_calls.push(call);
            }
        }
    }

    // (e) Confidence floor gate (bypassed when `opts.triggered == true`).
    if !opts.triggered
        && !kept_calls.is_empty()
        && confidence.is_some_and(|c| c < opts.confidence_floor)
    {
        suppressed_calls.append(&mut kept_calls);
        push_rule(&mut rules_applied, "confidence_floor");
    }

    ValidatedTurn {
        function_calls: kept_calls,
        suppressed_calls,
        ungrounded,
        negation: false,
        rules_applied,
        confidence,
    }
}

fn push_rule(rules: &mut Vec<&'static str>, rule: &'static str) {
    if !rules.contains(&rule) {
        rules.push(rule);
    }
}

fn is_numeric_schema(prop_schema: &Map<String, Value>) -> bool {
    match prop_schema.get("type") {
        Some(Value::String(s)) => matches!(s.as_str(), "integer" | "number"),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(Value::as_str)
            .any(|s| matches!(s, "integer" | "number")),
        _ => false,
    }
}

fn is_location_prop(name: &str) -> bool {
    matches!(
        name,
        "area" | "room" | "location" | "floor" | "target" | "zone"
    )
}

fn is_color_prop(name: &str) -> bool {
    name == "color" || name.contains("color")
}

fn has_any_color_word(query_norm: &str) -> bool {
    const COLOR_WORDS: &[&str] = &[
        "red", "green", "blue", "yellow", "orange", "purple", "pink", "white", "warm", "cool",
        "daylight", "cyan", "magenta", "violet", "amber", "gold", "teal", "indigo", "lavender",
        "crimson", "coral",
    ];
    COLOR_WORDS
        .iter()
        .any(|w| contains_whole_phrase_raw(query_norm, w))
}

fn normalize_phrase(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = true;
    for ch in s.chars() {
        let c = if matches!(ch, '_' | '-') {
            ' '
        } else {
            ch.to_ascii_lowercase()
        };
        if c.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(c);
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn contains_whole_phrase_raw(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let bytes = haystack.as_bytes();
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(needle) {
        let idx = start + rel;
        let end = idx + needle.len();
        let before_ok = idx == 0 || !is_word_char(haystack[..idx].chars().next_back());
        let after_ok = end == bytes.len() || !is_word_char(haystack[end..].chars().next());
        if before_ok && after_ok {
            return true;
        }
        start = idx + 1;
        while start < haystack.len() && !haystack.is_char_boundary(start) {
            start += 1;
        }
    }
    false
}

fn strip_whole_phrase(haystack: &str, needle: &str) -> String {
    if needle.is_empty() {
        return haystack.to_owned();
    }
    let mut out = String::with_capacity(haystack.len());
    let mut cursor = 0usize;
    while let Some(rel) = haystack[cursor..].find(needle) {
        let idx = cursor + rel;
        let end = idx + needle.len();
        let before_ok = idx == 0 || !is_word_char(haystack[..idx].chars().next_back());
        let after_ok = end == haystack.len() || !is_word_char(haystack[end..].chars().next());
        if before_ok && after_ok {
            out.push_str(&haystack[cursor..idx]);
            out.push(' ');
            cursor = end;
        } else {
            let next_char_len = haystack[idx..].chars().next().map_or(1, char::len_utf8);
            out.push_str(&haystack[cursor..idx + next_char_len]);
            cursor = idx + next_char_len;
        }
    }
    out.push_str(&haystack[cursor..]);
    out
}

#[inline]
fn is_word_char(ch: Option<char>) -> bool {
    ch.is_some_and(char::is_alphanumeric)
}

fn unique_enum_match<'a>(query_norm: &str, options: &[&'a str]) -> Option<&'a str> {
    let mut matches: Vec<(&'a str, String)> = Vec::new();
    for &opt in options {
        let opt_norm = normalize_phrase(opt);
        if !opt_norm.is_empty() && contains_whole_phrase_raw(query_norm, &opt_norm) {
            matches.push((opt, opt_norm));
        }
    }
    if matches.len() <= 1 {
        return matches.first().map(|(opt, _)| *opt);
    }
    // Remove any matching option that is a strict phrase substring of another matching option
    // (e.g. `"warm"` subsumed by `"warm white"`).
    let maximal: Vec<&'a str> = matches
        .iter()
        .filter(|(_, norm)| {
            !matches.iter().any(|(_, other)| {
                other.len() > norm.len() && contains_whole_phrase_raw(other, norm)
            })
        })
        .map(|(opt, _)| *opt)
        .collect();
    if maximal.len() == 1 {
        Some(maximal[0])
    } else {
        None
    }
}

fn enum_value_evidenced(text_norm: &str, emitted: &str) -> bool {
    let emitted_norm = normalize_phrase(emitted);
    if emitted_norm.is_empty() {
        return false;
    }
    if contains_whole_phrase_raw(text_norm, &emitted_norm) {
        return true;
    }
    emitted_norm
        .split_whitespace()
        .filter(|w| w.len() >= 3)
        .any(|w| contains_whole_phrase_raw(text_norm, w))
}

fn extract_system_location(system: &str) -> Option<String> {
    for part in system.split(';') {
        if let Some((k, v)) = part.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            if matches!(key.as_str(), "location" | "room" | "area") {
                let norm = normalize_phrase(v);
                if !norm.is_empty() {
                    return Some(norm);
                }
            }
        }
    }
    None
}

fn number_is_grounded(val: f64, grounded: &[f64]) -> bool {
    grounded.iter().any(|&g| (g - val).abs() < 1e-6)
}

/// Extracts standalone numeric literals and English number words from `text`.
///
/// Standalone numeric spans require non-digit/non-dot boundaries on both sides (so `"72"`
/// yields `72.0` and never `7.0` or `2.0`, and `"150"` yields `150.0` and never `15.0`).
fn extract_grounded_numbers(text: &str) -> Vec<f64> {
    let mut nums = Vec::new();
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;

    // 1. Standalone numeric tokens.
    while i < n {
        let is_neg_start = bytes[i] == b'-'
            && i + 1 < n
            && bytes[i + 1].is_ascii_digit()
            && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric());
        let is_digit_start = bytes[i].is_ascii_digit()
            && (i == 0 || (!bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'.'));

        if is_neg_start || is_digit_start {
            let start = i;
            if bytes[i] == b'-' {
                i += 1;
            }
            while i < n && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i + 1 < n && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
                i += 1;
                while i < n && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let end = i;
            // Reject if immediately followed by a digit or a decimal point + digit.
            let next_ok = end == n || !bytes[end].is_ascii_digit();
            if next_ok {
                if let Ok(v) = text[start..end].parse::<f64>() {
                    if v.is_finite() {
                        nums.push(v);
                    }
                }
            }
        } else {
            i += 1;
        }
    }

    // 2. English number words (including compound tens+ones and semantic percentage words).
    let words: Vec<String> = text
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_ascii_lowercase)
        .collect();

    let mut wi = 0usize;
    while wi < words.len() {
        let w = words[wi].as_str();
        if let Some(special) = semantic_number_word(w) {
            nums.push(special);
            wi += 1;
            continue;
        }
        if let Some(tens) = tens_word(w) {
            if let Some(ones) = words.get(wi + 1).and_then(|nw| ones_word(nw.as_str())) {
                nums.push(f64::from(tens + ones));
                wi += 2;
                continue;
            }
            nums.push(f64::from(tens));
            wi += 1;
            continue;
        }
        if let Some(ones) = ones_word(w) {
            if words.get(wi + 1).map(String::as_str) == Some("hundred") {
                let mut total = i32::from(ones) * 100;
                wi += 2;
                if words.get(wi).map(String::as_str) == Some("and") {
                    wi += 1;
                }
                if let Some(t) = words.get(wi).and_then(|nw| tens_word(nw.as_str())) {
                    total += i32::from(t);
                    wi += 1;
                    if let Some(o) = words.get(wi).and_then(|nw| ones_word(nw.as_str())) {
                        total += i32::from(o);
                        wi += 1;
                    }
                } else if let Some(u) = words.get(wi).and_then(|nw| small_word(nw.as_str())) {
                    total += i32::from(u);
                    wi += 1;
                }
                nums.push(f64::from(total));
                continue;
            }
            nums.push(f64::from(ones));
            wi += 1;
            continue;
        }
        if let Some(small) = small_word(w) {
            nums.push(f64::from(small));
            wi += 1;
            continue;
        }
        if w == "hundred" {
            nums.push(100.0);
            wi += 1;
            continue;
        }
        wi += 1;
    }

    nums
}

fn ones_word(w: &str) -> Option<u8> {
    match w {
        "one" => Some(1),
        "two" => Some(2),
        "three" => Some(3),
        "four" => Some(4),
        "five" => Some(5),
        "six" => Some(6),
        "seven" => Some(7),
        "eight" => Some(8),
        "nine" => Some(9),
        _ => None,
    }
}

fn small_word(w: &str) -> Option<u8> {
    match w {
        "zero" => Some(0),
        "ten" => Some(10),
        "eleven" => Some(11),
        "twelve" => Some(12),
        "thirteen" => Some(13),
        "fourteen" => Some(14),
        "fifteen" => Some(15),
        "sixteen" => Some(16),
        "seventeen" => Some(17),
        "eighteen" => Some(18),
        "nineteen" => Some(19),
        _ => ones_word(w),
    }
}

fn tens_word(w: &str) -> Option<u8> {
    match w {
        "twenty" => Some(20),
        "thirty" => Some(30),
        "forty" => Some(40),
        "fifty" => Some(50),
        "sixty" => Some(60),
        "seventy" => Some(70),
        "eighty" => Some(80),
        "ninety" => Some(90),
        _ => None,
    }
}

fn semantic_number_word(w: &str) -> Option<f64> {
    match w {
        "half" => Some(50.0),
        "quarter" => Some(25.0),
        "full" | "max" | "maximum" => Some(100.0),
        _ => None,
    }
}
