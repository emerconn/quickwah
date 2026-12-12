//! Needle 3 wire prompt formatting, `OpenAI` tool normalization, and assistant output parsing.
//!
//! Implements the wire contract documented in `docs/NEEDLE_SPEC.md` §6.2–§6.3:
//! - Static prompt prefix (`<s><|im_start|>system...`, `<tools>[...]</tools>`) for prefix KV caching.
//! - Turn suffixes for first user turn, follow-up user turn, and tool result turn.
//! - `OpenAI` tool schema normalization (unwrapping `function` wrappers, `snake_case` renaming with
//!   alias restoration, and stripping untrained schema keys such as `triggers`).
//! - Parsing of `<think>...</think>\n<tool_call>[...]</tool_call>` outputs, cleanly distinguishing
//!   explicit refusals (`<tool_call>[]</tool_call>`).

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Beginning-of-sequence marker prepended to wire prompts.
pub const BOS_TAG: &str = "<s>";
/// End-of-sequence marker.
pub const EOS_TAG: &str = "</s>";
/// Turn open marker.
pub const IM_START: &str = "<|im_start|>";
/// Turn close marker.
pub const IM_END: &str = "<|im_end|>";
/// Reasoning block open marker.
pub const THINK_OPEN: &str = "<think>";
/// Reasoning block close marker.
pub const THINK_CLOSE: &str = "</think>";
/// Tool definitions open marker.
pub const TOOLS_OPEN: &str = "<tools>";
/// Tool definitions close marker.
pub const TOOLS_CLOSE: &str = "</tools>";
/// Tool call array open marker.
pub const TOOL_CALL_OPEN: &str = "<tool_call>";
/// Tool call array close marker.
pub const TOOL_CALL_CLOSE: &str = "</tool_call>";
/// Tool execution result open marker.
pub const TOOL_RESULT_OPEN: &str = "<tool_result>";
/// Tool execution result close marker.
pub const TOOL_RESULT_CLOSE: &str = "</tool_result>";
/// Context block open marker.
pub const CONTEXT_OPEN: &str = "<context>";
/// Context block close marker.
pub const CONTEXT_CLOSE: &str = "</context>";
/// Prefix opening an assistant generation turn.
pub const ASSISTANT_TURN_PREFIX: &str = "<|im_start|>assistant\n";

/// Untrained schema keys stripped from normalized tool definitions and parameter schemas.
const UNTRAINED_SCHEMA_KEYS: &[&str] = &[
    "triggers",
    "strict",
    "$schema",
    "additionalProperties",
    "title",
];

/// Errors produced by Needle 3 prompt formatting, tool normalization, or output parsing.
#[derive(Debug, thiserror::Error)]
pub enum PromptError {
    /// Failed to serialize tool definitions or tool results to JSON.
    #[error("JSON serialization error: {0}")]
    JsonSerialize(#[from] serde_json::Error),

    /// Tool definition did not have the expected JSON object shape.
    #[error("invalid tool definition: {0}")]
    InvalidToolDefinition(String),

    /// Assistant output opened `<tool_call>` without a closing `</tool_call>`.
    #[error("unclosed <tool_call> tag in model output")]
    UnclosedToolCall,

    /// JSON inside `<tool_call>...</tool_call>` could not be parsed as a tool call array.
    #[error("invalid JSON inside <tool_call>: {0}")]
    InvalidToolCallJson(String),
}

/// Convenience result alias for prompt operations.
pub type Result<T> = std::result::Result<T, PromptError>;

/// A single parsed tool call emitted inside `<tool_call>[...]</tool_call>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    /// Tool function name.
    pub name: String,
    /// JSON object of arguments passed to the tool.
    #[serde(default = "default_arguments")]
    pub arguments: Value,
}

fn default_arguments() -> Value {
    Value::Object(Map::new())
}

/// Parsed assistant response from Needle 3 generation output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedResponse {
    /// Reasoning text extracted from `<think>...</think>`, if present.
    pub thinking: Option<String>,
    /// Parsed tool calls from `<tool_call>[...]</tool_call>`.
    ///
    /// Empty when no tool call block was emitted or when the model explicitly refused
    /// with `<tool_call>[]</tool_call>` (check [`Self::is_refusal`]).
    pub tool_calls: Vec<ToolCall>,
    /// Whether a `<tool_call>...</tool_call>` block was present in the output.
    pub has_tool_call_block: bool,
    /// Any remaining non-whitespace text outside `<think>` and `<tool_call>` blocks.
    pub text: Option<String>,
}

impl ParsedResponse {
    /// Returns `true` when the model emitted an explicit refusal (`<tool_call>[]</tool_call>`).
    #[must_use]
    pub fn is_refusal(&self) -> bool {
        self.has_tool_call_block && self.tool_calls.is_empty()
    }
}

/// Mapping from normalized `snake_case` tool and property names back to their original names.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolAliasMap {
    /// `normalized_tool_name` -> `original_tool_name`.
    pub tool_names: HashMap<String, String>,
    /// `normalized_tool_name` -> (`normalized_property_name` -> `original_property_name`).
    pub property_names: HashMap<String, HashMap<String, String>>,
}

impl ToolAliasMap {
    /// Restores the original tool name for a normalized `snake_case` tool name.
    #[must_use]
    pub fn restore_tool_name<'a>(&'a self, normalized: &'a str) -> &'a str {
        self.tool_names
            .get(normalized)
            .map_or(normalized, String::as_str)
    }

    /// Restores original tool and argument property names on a single [`ToolCall`] in place.
    pub fn restore_call(&self, call: &mut ToolCall) {
        if let Some(prop_map) = self.property_names.get(&call.name) {
            restore_json_keys(&mut call.arguments, prop_map);
        }
        if let Some(original) = self.tool_names.get(&call.name) {
            call.name.clone_from(original);
        }
    }

    /// Restores original tool and argument property names on a slice of [`ToolCall`]s in place.
    pub fn restore_calls(&self, calls: &mut [ToolCall]) {
        for call in calls {
            self.restore_call(call);
        }
    }
}

fn restore_json_keys(value: &mut Value, prop_map: &HashMap<String, String>) {
    match value {
        Value::Object(map) => {
            let old = std::mem::take(map);
            for (k, mut v) in old {
                restore_json_keys(&mut v, prop_map);
                let restored_key = prop_map.get(&k).cloned().unwrap_or(k);
                map.insert(restored_key, v);
            }
        }
        Value::Array(items) => {
            for item in items {
                restore_json_keys(item, prop_map);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {}
    }
}

/// Result of normalizing OpenAI-style tool definitions for Needle 3.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormalizedTools {
    /// Normalized tool schema JSON objects ready for `<tools>[...]</tools>`.
    pub tools: Vec<Value>,
    /// Alias table for restoring original tool and property names on returned calls.
    pub aliases: ToolAliasMap,
    /// Optional trigger regex patterns extracted from raw tool definitions before stripping,
    /// keyed by normalized `snake_case` tool name.
    pub triggers: HashMap<String, Vec<String>>,
}

/// Converts an identifier (`PascalCase`, `camelCase`, `kebab-case`, space/dot separated)
/// into `snake_case`.
#[must_use]
pub fn to_snake_case(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let mut out = String::with_capacity(input.len() + 4);
    let mut prev_is_sep = true;

    for (i, &ch) in chars.iter().enumerate() {
        if matches!(ch, '_' | '-' | ' ' | '.' | '/') {
            if !prev_is_sep {
                out.push('_');
                prev_is_sep = true;
            }
            continue;
        }

        if ch.is_uppercase() {
            let prev = i.checked_sub(1).map(|idx| chars[idx]);
            let next = chars.get(i + 1).copied();
            let need_underscore = !prev_is_sep
                && match (prev, next) {
                    (Some(p), _) if p.is_lowercase() || p.is_ascii_digit() => true,
                    (Some(p), Some(n)) if p.is_uppercase() && n.is_lowercase() => true,
                    _ => false,
                };
            if need_underscore {
                out.push('_');
            }
            for lower in ch.to_lowercase() {
                out.push(lower);
            }
            prev_is_sep = false;
        } else {
            out.push(ch);
            prev_is_sep = false;
        }
    }

    while out.ends_with('_') && !input.ends_with('_') {
        out.pop();
    }
    out
}

/// Normalizes OpenAI-style tool definitions into Needle 3 wire schemas:
/// 1. Unwraps `{"type": "function", "function": {...}}` wrappers.
/// 2. Converts tool names and parameter property names (and `required` entries) to `snake_case`,
///    recording a [`ToolAliasMap`] to restore original names.
/// 3. Strips untrained schema keys (e.g., `triggers`, `strict`, `$schema`,
///    `additionalProperties`, `title`).
pub fn normalize_openai_tools(raw_tools: &[Value]) -> Result<NormalizedTools> {
    let mut tools = Vec::with_capacity(raw_tools.len());
    let mut aliases = ToolAliasMap::default();
    let mut triggers: HashMap<String, Vec<String>> = HashMap::new();

    for (idx, raw) in raw_tools.iter().enumerate() {
        let obj = raw.as_object().ok_or_else(|| {
            PromptError::InvalidToolDefinition(format!("tool[{idx}] must be a JSON object"))
        })?;

        let is_wrapped = obj.get("type").and_then(Value::as_str) == Some("function");
        let inner = if is_wrapped {
            obj.get("function")
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    PromptError::InvalidToolDefinition(format!(
                        "tool[{idx}] has type=\"function\" without a function object"
                    ))
                })?
        } else {
            obj
        };

        let orig_name = inner.get("name").and_then(Value::as_str).ok_or_else(|| {
            PromptError::InvalidToolDefinition(format!("tool[{idx}] is missing a string \"name\""))
        })?;

        let snake_name = to_snake_case(orig_name);
        if snake_name != orig_name {
            aliases
                .tool_names
                .insert(snake_name.clone(), orig_name.to_owned());
        }

        let mut tool_triggers = Vec::new();
        for source in if is_wrapped {
            [Some(obj), Some(inner)]
        } else {
            [Some(inner), None]
        }
        .into_iter()
        .flatten()
        {
            if let Some(arr) = source.get("triggers").and_then(Value::as_array) {
                for item in arr {
                    if let Some(pat) = item.as_str().filter(|s| !s.is_empty()) {
                        tool_triggers.push(pat.to_owned());
                    }
                }
            }
        }
        if !tool_triggers.is_empty() {
            triggers
                .entry(snake_name.clone())
                .or_default()
                .extend(tool_triggers);
        }

        let mut prop_aliases = HashMap::new();
        let mut normalized = Map::new();

        for (k, v) in inner {
            if UNTRAINED_SCHEMA_KEYS.contains(&k.as_str()) {
                continue;
            }
            if k == "name" {
                normalized.insert("name".to_owned(), Value::String(snake_name.clone()));
            } else if k == "parameters" {
                normalized.insert(
                    "parameters".to_owned(),
                    normalize_schema_value(v, &mut prop_aliases),
                );
            } else {
                normalized.insert(k.clone(), v.clone());
            }
        }

        if !prop_aliases.is_empty() {
            aliases.property_names.insert(snake_name, prop_aliases);
        }
        tools.push(Value::Object(normalized));
    }

    Ok(NormalizedTools {
        tools,
        aliases,
        triggers,
    })
}

fn normalize_schema_value(value: &Value, prop_aliases: &mut HashMap<String, String>) -> Value {
    let Some(obj) = value.as_object() else {
        return value.clone();
    };

    let mut out = Map::new();
    for (k, v) in obj {
        if UNTRAINED_SCHEMA_KEYS.contains(&k.as_str()) {
            continue;
        }
        match k.as_str() {
            "properties" => {
                if let Some(props) = v.as_object() {
                    let mut norm_props = Map::new();
                    for (prop_name, prop_schema) in props {
                        let snake_prop = to_snake_case(prop_name);
                        if snake_prop != *prop_name {
                            prop_aliases
                                .entry(snake_prop.clone())
                                .or_insert_with(|| prop_name.clone());
                        }
                        norm_props.insert(
                            snake_prop,
                            normalize_schema_value(prop_schema, prop_aliases),
                        );
                    }
                    out.insert("properties".to_owned(), Value::Object(norm_props));
                } else {
                    out.insert(k.clone(), v.clone());
                }
            }
            "required" => {
                if let Some(req_arr) = v.as_array() {
                    let norm_req = req_arr
                        .iter()
                        .map(|item| match item.as_str() {
                            Some(s) => Value::String(to_snake_case(s)),
                            None => item.clone(),
                        })
                        .collect();
                    out.insert("required".to_owned(), Value::Array(norm_req));
                } else {
                    out.insert(k.clone(), v.clone());
                }
            }
            "items" => {
                out.insert("items".to_owned(), normalize_schema_value(v, prop_aliases));
            }
            "anyOf" | "oneOf" | "allOf" => {
                if let Some(arr) = v.as_array() {
                    let norm_arr = arr
                        .iter()
                        .map(|sub| normalize_schema_value(sub, prop_aliases))
                        .collect();
                    out.insert(k.clone(), Value::Array(norm_arr));
                } else {
                    out.insert(k.clone(), v.clone());
                }
            }
            _ => {
                out.insert(k.clone(), v.clone());
            }
        }
    }
    Value::Object(out)
}

/// Formats non-empty `(key, value)` system facts as `"key: value; key2: value2"`.
///
/// Pairs whose trimmed key or value is empty are skipped. Returns `None` when no valid pairs remain.
#[must_use]
pub fn format_system_facts(facts: &[(&str, &str)]) -> Option<String> {
    let mut out = String::new();
    for &(k, v) in facts {
        let k = k.trim();
        let v = v.trim();
        if k.is_empty() || v.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push_str("; ");
        }
        out.push_str(k);
        out.push_str(": ");
        out.push_str(v);
    }
    if out.is_empty() { None } else { Some(out) }
}

/// Formats the static Needle 3 prompt prefix (optional system turn + minified `<tools>[...]</tools>`),
/// suitable for prefix KV caching across user utterances.
///
/// The returned string leaves the first `user` turn open so [`format_first_user_turn`] can be
/// appended directly.
pub fn format_prefix(system: Option<&str>, tools: &[Value]) -> Result<String> {
    let tools_json = serde_json::to_string(tools)?;
    let mut out = String::with_capacity(tools_json.len() + 96);
    out.push_str(BOS_TAG);
    if let Some(sys) = system.filter(|s| !s.is_empty()) {
        out.push_str(IM_START);
        out.push_str("system\n");
        out.push_str(sys);
        out.push_str(IM_END);
        out.push('\n');
    }
    out.push_str(IM_START);
    out.push_str("user\n");
    out.push_str(TOOLS_OPEN);
    out.push_str(&tools_json);
    out.push_str(TOOLS_CLOSE);
    Ok(out)
}

/// Formats the first user turn suffix that continues the open `user` block from [`format_prefix`].
#[must_use]
pub fn format_first_user_turn(utterance: &str) -> String {
    format!("\n{utterance}{IM_END}\n{ASSISTANT_TURN_PREFIX}")
}

/// Formats a follow-up user turn appended after a completed assistant turn (`...<|im_end|>`).
#[must_use]
pub fn format_followup_user_turn(utterance: &str) -> String {
    format!("\n{IM_START}user\n{utterance}{IM_END}\n{ASSISTANT_TURN_PREFIX}")
}

/// Formats a tool result turn with a minified JSON payload.
pub fn format_tool_result_turn(result: &Value) -> Result<String> {
    let json = serde_json::to_string(result)?;
    Ok(format_tool_result_turn_raw(&json))
}

/// Formats a tool result turn from an already-minified JSON string.
#[must_use]
pub fn format_tool_result_turn_raw(result_json: &str) -> String {
    format!(
        "\n{IM_START}tool\n{TOOL_RESULT_OPEN}{result_json}{TOOL_RESULT_CLOSE}{IM_END}\n{ASSISTANT_TURN_PREFIX}"
    )
}

/// Returns the assistant turn prefix (`<|im_start|>assistant\n`).
#[must_use]
pub const fn format_assistant_turn_prefix() -> &'static str {
    ASSISTANT_TURN_PREFIX
}

/// Formats a complete single-turn Needle 3 prompt ready for tokenization and prefill.
pub fn format_single_turn_prompt(
    system: Option<&str>,
    tools: &[Value],
    utterance: &str,
) -> Result<String> {
    let mut prompt = format_prefix(system, tools)?;
    prompt.push_str(&format_first_user_turn(utterance));
    Ok(prompt)
}

/// Parses a Needle 3 assistant turn output of the form
/// `<think>...</think>\n<tool_call>[...]</tool_call>` (with optional trailing `<|im_end|>`/`</s>`).
///
/// Cleanly distinguishes explicit refusals (`<tool_call>[]</tool_call>` -> `is_refusal() == true`)
/// from responses without a `<tool_call>` block (`has_tool_call_block == false`).
pub fn parse_response(raw: &str) -> Result<ParsedResponse> {
    let raw_trimmed = raw.trim_end();
    let trimmed = raw_trimmed
        .strip_suffix(EOS_TAG)
        .unwrap_or(raw_trimmed)
        .trim_end();
    let trimmed = trimmed.strip_suffix(IM_END).unwrap_or(trimmed).trim();

    // 1. Extract optional <think>...</think> (also handles caller omitting the forced <think> open tag).
    let (thinking, after_think) = if let Some(open_pos) = trimmed.find(THINK_OPEN) {
        let after_open = &trimmed[open_pos + THINK_OPEN.len()..];
        if let Some(close_pos) = after_open.find(THINK_CLOSE) {
            let thought = after_open[..close_pos].trim().to_owned();
            let before = trimmed[..open_pos].trim();
            let rest = &after_open[close_pos + THINK_CLOSE.len()..];
            let remainder = if before.is_empty() {
                rest.to_owned()
            } else {
                format!("{before}\n{rest}")
            };
            (Some(thought), remainder)
        } else {
            (Some(after_open.trim().to_owned()), String::new())
        }
    } else if let Some(close_pos) = trimmed.find(THINK_CLOSE) {
        let thought = trimmed[..close_pos].trim().to_owned();
        let rest = trimmed[close_pos + THINK_CLOSE.len()..].to_owned();
        (Some(thought), rest)
    } else {
        (None, trimmed.to_owned())
    };

    // 2. Extract optional <tool_call>...</tool_call>.
    let (tool_calls, has_tool_call_block, leftover) =
        if let Some(open_pos) = after_think.find(TOOL_CALL_OPEN) {
            let after_open = &after_think[open_pos + TOOL_CALL_OPEN.len()..];
            let close_pos = after_open
                .find(TOOL_CALL_CLOSE)
                .ok_or(PromptError::UnclosedToolCall)?;
            let json_str = after_open[..close_pos].trim();
            let calls: Vec<ToolCall> = serde_json::from_str(json_str)
                .map_err(|e| PromptError::InvalidToolCallJson(e.to_string()))?;

            let before = after_think[..open_pos].trim();
            let after = after_open[close_pos + TOOL_CALL_CLOSE.len()..].trim();
            let leftover = match (before.is_empty(), after.is_empty()) {
                (true, true) => String::new(),
                (false, true) => before.to_owned(),
                (true, false) => after.to_owned(),
                (false, false) => format!("{before}\n{after}"),
            };
            (calls, true, leftover)
        } else {
            (Vec::new(), false, after_think.trim().to_owned())
        };

    let text = if leftover.is_empty() {
        None
    } else {
        Some(leftover)
    };

    Ok(ParsedResponse {
        thinking,
        tool_calls,
        has_tool_call_block,
        text,
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn snake_case_conversions() {
        assert_eq!(to_snake_case("HassTurnOn"), "hass_turn_on");
        assert_eq!(to_snake_case("HassLightSet"), "hass_light_set");
        assert_eq!(to_snake_case("set_lights"), "set_lights");
        assert_eq!(to_snake_case("setLights"), "set_lights");
        assert_eq!(to_snake_case("getHTTPResponse"), "get_http_response");
        assert_eq!(to_snake_case("HTTPServer"), "http_server");
        assert_eq!(to_snake_case("room-name"), "room_name");
        assert_eq!(to_snake_case("room name"), "room_name");
        assert_eq!(to_snake_case("colorTemp"), "color_temp");
    }

    #[test]
    fn format_single_turn_with_system_matches_spec() {
        let tools = vec![json!({
            "name": "set_lights",
            "description": "Control lights",
            "parameters": {
                "type": "object",
                "properties": {
                    "room": {"type": "string"},
                    "state": {"type": "string"}
                },
                "required": ["room", "state"]
            }
        })];

        let prompt = format_single_turn_prompt(
            Some("date: 2026-09-18 Fri 09:41"),
            &tools,
            "turn on the kitchen lights",
        )
        .unwrap();

        let expected_tools = serde_json::to_string(&tools).unwrap();
        let expected = format!(
            "<s><|im_start|>system\ndate: 2026-09-18 Fri 09:41<|im_end|>\n\
             <|im_start|>user\n<tools>{expected_tools}</tools>\n\
             turn on the kitchen lights<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(prompt, expected);
    }

    #[test]
    fn format_prefix_omits_empty_system() {
        let tools = vec![json!({"name": "ping", "parameters": {"type": "object"}})];
        let p_none = format_prefix(None, &tools).unwrap();
        let p_empty = format_prefix(Some(""), &tools).unwrap();
        assert_eq!(p_none, p_empty);
        assert!(p_none.starts_with("<s><|im_start|>user\n<tools>["));
        assert!(p_none.ends_with("]</tools>"));
    }

    #[test]
    fn format_followup_and_tool_result_turns() {
        assert_eq!(
            format_followup_user_turn("also dim them to 50%"),
            "\n<|im_start|>user\nalso dim them to 50%<|im_end|>\n<|im_start|>assistant\n"
        );
        let tr = format_tool_result_turn(&json!({"ok": true, "brightness": 50})).unwrap();
        assert_eq!(
            tr,
            "\n<|im_start|>tool\n<tool_result>{\"brightness\":50,\"ok\":true}</tool_result><|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(format_assistant_turn_prefix(), "<|im_start|>assistant\n");
    }

    #[test]
    fn parse_response_with_tool_calls() {
        let raw = "<think>User wants kitchen lights on.</think>\n\
                   <tool_call>[{\"name\":\"set_lights\",\"arguments\":{\"room\":\"kitchen\",\"state\":\"on\"}}]</tool_call><|im_end|>";
        let parsed = parse_response(raw).unwrap();
        assert_eq!(
            parsed.thinking.as_deref(),
            Some("User wants kitchen lights on.")
        );
        assert!(parsed.has_tool_call_block);
        assert!(!parsed.is_refusal());
        assert_eq!(parsed.text, None);
        assert_eq!(
            parsed.tool_calls,
            vec![ToolCall {
                name: "set_lights".to_owned(),
                arguments: json!({"room": "kitchen", "state": "on"}),
            }]
        );
    }

    #[test]
    fn parse_response_distinguishes_refusal_from_no_tool_block() {
        let refusal =
            "<think>No matching tool for weather joke.</think>\n<tool_call>[]</tool_call>";
        let parsed = parse_response(refusal).unwrap();
        assert!(parsed.has_tool_call_block);
        assert!(parsed.is_refusal());
        assert_eq!(parsed.tool_calls, []);

        let plain = "<think>Just replying.</think>\nHello there!";
        let parsed_plain = parse_response(plain).unwrap();
        assert!(!parsed_plain.has_tool_call_block);
        assert!(!parsed_plain.is_refusal());
        assert_eq!(parsed_plain.text.as_deref(), Some("Hello there!"));
    }

    #[test]
    fn parse_response_handles_missing_opening_think_tag() {
        let raw = "Turn on kitchen lights.</think>\n<tool_call>[{\"name\":\"set_lights\",\"arguments\":{\"room\":\"kitchen\"}}]</tool_call>";
        let parsed = parse_response(raw).unwrap();
        assert_eq!(parsed.thinking.as_deref(), Some("Turn on kitchen lights."));
        assert_eq!(parsed.tool_calls.len(), 1);
    }

    #[test]
    fn parse_response_rejects_unclosed_or_invalid_tool_call() {
        assert!(matches!(
            parse_response("<think>x</think>\n<tool_call>[{\"name\":\"a\"}"),
            Err(PromptError::UnclosedToolCall)
        ));
        assert!(matches!(
            parse_response("<think>x</think>\n<tool_call>{bad json}</tool_call>"),
            Err(PromptError::InvalidToolCallJson(_))
        ));
    }

    #[test]
    fn normalize_openai_tools_unwraps_renames_strips_and_restores() {
        let raw = vec![json!({
            "type": "function",
            "function": {
                "name": "HassTurnOn",
                "description": "Turn on a device",
                "strict": true,
                "triggers": ["turn on"],
                "parameters": {
                    "type": "object",
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "additionalProperties": false,
                    "title": "HassTurnOnArgs",
                    "properties": {
                        "areaName": {
                            "type": "string",
                            "description": "Area name"
                        },
                        "deviceClass": {
                            "type": "string",
                            "triggers": ["ignore me"]
                        }
                    },
                    "required": ["areaName"]
                }
            }
        })];

        let norm = normalize_openai_tools(&raw).unwrap();
        assert_eq!(norm.tools.len(), 1);
        let t = &norm.tools[0];
        assert_eq!(t["name"], "hass_turn_on");
        assert!(t.get("strict").is_none());
        assert!(t.get("triggers").is_none());
        assert_eq!(
            norm.triggers.get("hass_turn_on"),
            Some(&vec!["turn on".to_owned()])
        );
        assert!(t["parameters"].get("$schema").is_none());
        assert!(t["parameters"].get("additionalProperties").is_none());
        assert!(t["parameters"].get("title").is_none());
        assert!(t["parameters"]["properties"].get("area_name").is_some());
        assert!(t["parameters"]["properties"].get("device_class").is_some());
        assert!(
            t["parameters"]["properties"]["device_class"]
                .get("triggers")
                .is_none()
        );
        assert_eq!(t["parameters"]["required"], json!(["area_name"]));

        let mut calls = vec![ToolCall {
            name: "hass_turn_on".to_owned(),
            arguments: json!({"area_name": "kitchen", "device_class": "light"}),
        }];
        norm.aliases.restore_calls(&mut calls);
        assert_eq!(calls[0].name, "HassTurnOn");
        assert_eq!(
            calls[0].arguments,
            json!({"areaName": "kitchen", "deviceClass": "light"})
        );
    }
}
