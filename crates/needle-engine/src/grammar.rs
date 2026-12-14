//! Pure-Rust byte-level JSON Schema grammar state machine and constrained decoding
//! for Needle 3 tool calls (`docs/NEEDLE_SPEC.md` §6.3).
//!
//! Compiles declared JSON tool schemas into a deterministic/NFA byte-level automaton that:
//! - Enforces valid RFC 8259 JSON syntax and valid UTF-8 at the byte level.
//! - Always allows an empty array `[]` (explicit tool-call refusal).
//! - Restricts tool call objects to `{"name":"<declared_tool>","arguments":{...}}`.
//! - Enforces declared property names, required fields, no duplicate keys, types
//!   (`string`, `integer`, `number`, `boolean`, `array`, `object`, `null`), `enum`,
//!   `const`, `anyOf`/`oneOf`, type unions (`["string", "null"]`), and `minItems`/`maxItems`.
//! - Integrates with [`NeedleTokenizer`] and [`crate::decoder`] via [`TokenGrammarMask`] and
//!   [`generate_constrained`], forcing `opts.forced_first_token` (default `<think>` = `6`) and
//!   masking logits after `<tool_call>` (`10`) until `</tool_call>` (`11`).

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;

use cact_core::cact::PieceType;
use serde::Serialize;
use serde_json::Value;

use crate::decoder::{
    DecoderWorkspace, GenerateOptions, GenerateOutput, argmax, detect_ngram_loop,
    detect_repeating_tail, is_unconstrained_loop, prefill_inner_with_probe,
};
use crate::kv_cache::KvCache;
use crate::model::NeedleModel;
use crate::probe::ProbeAccumulator;
use crate::prompt::PromptError;
use crate::tokenizer::{
    NeedleTokenizer, THINK_CLOSE_ID, THINK_OPEN_ID, TOOL_CALL_CLOSE_ID, TOOL_CALL_OPEN_ID,
};
use crate::{NeedleError, Result};

/// Maximum number of active NFA branches retained for `anyOf`/`oneOf` unions.
const MAX_ACTIVE_BRANCHES: usize = 64;

/// Maximum number of tool call objects permitted in a single `<tool_call>[...]` array by default.
/// Prevents greedy decode repetition loops from emitting unbounded duplicate calls while still
/// allowing multi-action commands (e.g. 3-4 independent actions in one turn).
const MAX_TOOL_CALLS_PER_TURN: u8 = 4;

/// Maximum number of characters allowed in a single JSON number literal.
const MAX_NUMBER_CHARS: u8 = 20;

/// Default upper bound on array elements when `maxItems` is omitted from a JSON Schema.
const DEFAULT_ARRAY_MAX_ITEMS: usize = 64;

/// Index into [`CompiledSchema::nodes`].
type SchemaId = usize;

/// Compact bitset for tracking emitted object properties with zero heap allocation
/// for objects with up to 64 properties.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct PropBitSet {
    low: u64,
    extra: Vec<u64>,
}

impl PropBitSet {
    fn new(num_props: usize) -> Self {
        let extra_words = num_props.saturating_sub(64).div_ceil(64);
        Self {
            low: 0,
            extra: if extra_words == 0 {
                Vec::new()
            } else {
                vec![0; extra_words]
            },
        }
    }

    #[inline]
    fn get(&self, idx: usize) -> bool {
        if idx < 64 {
            ((self.low >> idx) & 1) != 0
        } else {
            let word = (idx - 64) / 64;
            let bit = (idx - 64) % 64;
            self.extra.get(word).is_some_and(|w| ((w >> bit) & 1) != 0)
        }
    }

    #[inline]
    fn set(&mut self, idx: usize) {
        if idx < 64 {
            self.low |= 1u64 << idx;
        } else {
            let word = (idx - 64) / 64;
            let bit = (idx - 64) % 64;
            if word >= self.extra.len() {
                self.extra.resize(word + 1, 0);
            }
            self.extra[word] |= 1u64 << bit;
        }
    }

    #[inline]
    fn contains_all(&self, required: &Self) -> bool {
        if (self.low & required.low) != required.low {
            return false;
        }
        for (i, &req_word) in required.extra.iter().enumerate() {
            let have = self.extra.get(i).copied().unwrap_or(0);
            if (have & req_word) != req_word {
                return false;
            }
        }
        true
    }

    #[inline]
    fn count_ones(&self) -> usize {
        let mut total = self.low.count_ones() as usize;
        for &w in &self.extra {
            total += w.count_ones() as usize;
        }
        total
    }
}

#[derive(Debug, Clone)]
struct ObjectProperty {
    /// Canonical JSON-encoded key string including surrounding quotes (e.g. `b"\"room\""`).
    key_json: Vec<u8>,
    schema: SchemaId,
}

#[derive(Debug, Clone)]
struct ToolEntry {
    /// Canonical JSON-encoded tool name including surrounding quotes (e.g. `b"\"set_lights\""`).
    name_json: Vec<u8>,
    args_schema: SchemaId,
}

#[derive(Debug, Clone)]
enum SchemaNode {
    Any,
    String {
        min_len: usize,
        max_len: Option<usize>,
    },
    Integer {
        min: Option<i64>,
        max: Option<i64>,
    },
    Number {
        min: Option<f64>,
        max: Option<f64>,
        exclusive_min: Option<f64>,
        exclusive_max: Option<f64>,
    },
    Boolean,
    Null,
    /// Sorted, deduplicated list of exact JSON-encoded literal byte sequences.
    Enum(Vec<Vec<u8>>),
    Array {
        item: SchemaId,
        min_items: usize,
        max_items: Option<usize>,
    },
    Object {
        /// Properties sorted lexicographically by `key_json`.
        properties: Vec<ObjectProperty>,
        required_mask: PropBitSet,
        allow_additional: bool,
    },
    Union(Vec<SchemaId>),
    ToolCallArray {
        /// Tools sorted lexicographically by `name_json`.
        tools: Vec<ToolEntry>,
        min_calls: u8,
        max_calls: u8,
    },
}

/// Options controlling compiled [`ToolCallGrammar`] behavior.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolCallGrammarOptions {
    /// Optional whitelist of normalized tool names to permit in `<tool_call>[...]`.
    /// When `Some`, only tools matching a name in this set are compiled (returns an error if none match).
    pub allowed_tools: Option<HashSet<String>>,
    /// Minimum number of tool call objects required before closing `]` (default `0`, allowing `[]`).
    pub min_calls: u8,
    /// Optional maximum number of tool call objects allowed (defaults to `4`).
    pub max_calls: Option<u8>,
}

#[derive(Debug, Clone)]
struct CompiledSchema {
    nodes: Vec<SchemaNode>,
    root: SchemaId,
    any_id: SchemaId,
}

impl CompiledSchema {
    fn from_tools_with_options(tools: &[Value], opts: &ToolCallGrammarOptions) -> Result<Self> {
        let mut nodes = vec![SchemaNode::Any];
        let any_id = 0;

        let max_calls = opts.max_calls.unwrap_or(MAX_TOOL_CALLS_PER_TURN);
        if opts.min_calls > max_calls {
            return Err(NeedleError::Prompt(PromptError::InvalidToolDefinition(
                format!(
                    "grammar min_calls ({}) exceeds max_calls ({max_calls})",
                    opts.min_calls
                ),
            )));
        }

        let mut seen_names = HashSet::with_capacity(tools.len());
        let mut entries = Vec::with_capacity(tools.len());

        for (idx, raw) in tools.iter().enumerate() {
            let obj = raw.as_object().ok_or_else(|| {
                NeedleError::Prompt(PromptError::InvalidToolDefinition(format!(
                    "tool[{idx}] must be a JSON object"
                )))
            })?;

            let inner = if obj.get("type").and_then(Value::as_str) == Some("function") {
                obj.get("function")
                    .and_then(Value::as_object)
                    .ok_or_else(|| {
                        NeedleError::Prompt(PromptError::InvalidToolDefinition(format!(
                            "tool[{idx}] has type=\"function\" without a function object"
                        )))
                    })?
            } else {
                obj
            };

            let name = inner.get("name").and_then(Value::as_str).ok_or_else(|| {
                NeedleError::Prompt(PromptError::InvalidToolDefinition(format!(
                    "tool[{idx}] is missing a string \"name\""
                )))
            })?;
            if name.is_empty() {
                return Err(NeedleError::Prompt(PromptError::InvalidToolDefinition(
                    format!("tool[{idx}] \"name\" must not be empty"),
                )));
            }
            if !seen_names.insert(name.to_owned()) {
                return Err(NeedleError::Prompt(PromptError::InvalidToolDefinition(
                    format!("duplicate tool name {name:?}"),
                )));
            }

            if let Some(allowed) = &opts.allowed_tools {
                let norm = crate::prompt::to_snake_case(name);
                if !allowed.contains(name) && !allowed.contains(&norm) {
                    continue;
                }
            }

            let name_json =
                serde_json::to_vec(&Value::String(name.to_owned())).map_err(PromptError::from)?;

            let args_schema = match inner.get("parameters") {
                Some(params) if !params.is_null() => {
                    compile_schema_node(params, &mut nodes, any_id)?
                }
                _ => {
                    let id = nodes.len();
                    nodes.push(SchemaNode::Object {
                        properties: Vec::new(),
                        required_mask: PropBitSet::new(0),
                        allow_additional: false,
                    });
                    id
                }
            };

            entries.push(ToolEntry {
                name_json,
                args_schema,
            });
        }

        if opts.allowed_tools.is_some() && entries.is_empty() {
            return Err(NeedleError::Prompt(PromptError::InvalidToolDefinition(
                "no tools matched allowed_tools filter".into(),
            )));
        }
        if opts.min_calls >= 1 && entries.is_empty() {
            return Err(NeedleError::Prompt(PromptError::InvalidToolDefinition(
                "grammar min_calls >= 1 requires at least one declared tool".into(),
            )));
        }

        entries.sort_by(|a, b| a.name_json.cmp(&b.name_json));
        let root = nodes.len();
        nodes.push(SchemaNode::ToolCallArray {
            tools: entries,
            min_calls: opts.min_calls,
            max_calls,
        });

        Ok(Self {
            nodes,
            root,
            any_id,
        })
    }
}

#[allow(clippy::too_many_lines)]
fn compile_schema_node(
    schema: &Value,
    nodes: &mut Vec<SchemaNode>,
    any_id: SchemaId,
) -> Result<SchemaId> {
    let Some(obj) = schema.as_object() else {
        return Ok(any_id);
    };

    // 1. `const` -> single-entry Enum.
    if let Some(const_val) = obj.get("const") {
        let encoded = serde_json::to_vec(const_val).map_err(PromptError::from)?;
        let id = nodes.len();
        nodes.push(SchemaNode::Enum(vec![encoded]));
        return Ok(id);
    }

    // 2. `enum` -> sorted, deduplicated set of JSON literals.
    if let Some(enum_val) = obj.get("enum") {
        let arr = enum_val.as_array().ok_or_else(|| {
            NeedleError::Prompt(PromptError::InvalidToolDefinition(
                "\"enum\" must be a JSON array".into(),
            ))
        })?;
        if arr.is_empty() {
            return Err(NeedleError::Prompt(PromptError::InvalidToolDefinition(
                "\"enum\" must not be empty".into(),
            )));
        }
        let mut choices = Vec::with_capacity(arr.len());
        for item in arr {
            choices.push(serde_json::to_vec(item).map_err(PromptError::from)?);
        }
        choices.sort();
        choices.dedup();
        let id = nodes.len();
        nodes.push(SchemaNode::Enum(choices));
        return Ok(id);
    }

    // 3. `anyOf` / `oneOf` -> Union.
    for union_key in ["anyOf", "oneOf"] {
        if let Some(arr) = obj.get(union_key).and_then(Value::as_array) {
            if arr.is_empty() {
                return Err(NeedleError::Prompt(PromptError::InvalidToolDefinition(
                    format!("\"{union_key}\" must not be empty"),
                )));
            }
            let mut members = Vec::with_capacity(arr.len());
            for sub in arr {
                members.push(compile_schema_node(sub, nodes, any_id)?);
            }
            if members.len() == 1 {
                return Ok(members[0]);
            }
            let id = nodes.len();
            nodes.push(SchemaNode::Union(members));
            return Ok(id);
        }
    }

    // 4. `type` (single string or array of type strings).
    if let Some(type_val) = obj.get("type") {
        if let Some(type_str) = type_val.as_str() {
            return compile_typed_schema(type_str, obj, nodes, any_id);
        }
        if let Some(type_arr) = type_val.as_array() {
            if type_arr.is_empty() {
                return Err(NeedleError::Prompt(PromptError::InvalidToolDefinition(
                    "\"type\" array must not be empty".into(),
                )));
            }
            let mut members = Vec::with_capacity(type_arr.len());
            for item in type_arr {
                let ts = item.as_str().ok_or_else(|| {
                    NeedleError::Prompt(PromptError::InvalidToolDefinition(
                        "\"type\" array entries must be strings".into(),
                    ))
                })?;
                members.push(compile_typed_schema(ts, obj, nodes, any_id)?);
            }
            if members.len() == 1 {
                return Ok(members[0]);
            }
            let id = nodes.len();
            nodes.push(SchemaNode::Union(members));
            return Ok(id);
        }
    }

    // 5. Infer implicit object/array if `properties` or `items` is present without `type`.
    if obj.contains_key("properties") || obj.contains_key("required") {
        return compile_object_schema(obj, nodes, any_id);
    }
    if obj.contains_key("items") {
        return compile_array_schema(obj, nodes, any_id);
    }

    Ok(any_id)
}

fn parse_int_bound_min(val: &Value, exclusive: bool) -> Option<i64> {
    if let Some(i) = val.as_i64() {
        return Some(if exclusive { i.saturating_add(1) } else { i });
    }
    let f = val.as_f64()?;
    if !f.is_finite() {
        return None;
    }
    let v = if exclusive { f.floor() + 1.0 } else { f.ceil() };
    if v >= i64::MAX as f64 {
        Some(i64::MAX)
    } else if v <= i64::MIN as f64 {
        Some(i64::MIN)
    } else {
        Some(v as i64)
    }
}

fn parse_int_bound_max(val: &Value, exclusive: bool) -> Option<i64> {
    if let Some(i) = val.as_i64() {
        return Some(if exclusive { i.saturating_sub(1) } else { i });
    }
    let f = val.as_f64()?;
    if !f.is_finite() {
        return None;
    }
    let v = if exclusive { f.ceil() - 1.0 } else { f.floor() };
    if v >= i64::MAX as f64 {
        Some(i64::MAX)
    } else if v <= i64::MIN as f64 {
        Some(i64::MIN)
    } else {
        Some(v as i64)
    }
}

#[allow(clippy::too_many_lines)]
fn compile_typed_schema(
    type_str: &str,
    obj: &serde_json::Map<String, Value>,
    nodes: &mut Vec<SchemaNode>,
    any_id: SchemaId,
) -> Result<SchemaId> {
    match type_str {
        "string" => {
            let min_len = obj
                .get("minLength")
                .and_then(Value::as_u64)
                .map_or(0, |v| usize::try_from(v).unwrap_or(usize::MAX));
            let max_len = obj
                .get("maxLength")
                .and_then(Value::as_u64)
                .map(|v| usize::try_from(v).unwrap_or(usize::MAX));
            if let Some(max) = max_len {
                if min_len > max {
                    return Err(NeedleError::Prompt(PromptError::InvalidToolDefinition(
                        format!("string minLength ({min_len}) exceeds maxLength ({max})"),
                    )));
                }
            }
            let id = nodes.len();
            nodes.push(SchemaNode::String { min_len, max_len });
            Ok(id)
        }
        "integer" => {
            let min_inc = obj
                .get("minimum")
                .and_then(|v| parse_int_bound_min(v, false));
            let min_exc = obj
                .get("exclusiveMinimum")
                .and_then(|v| parse_int_bound_min(v, true));
            let min = match (min_inc, min_exc) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (a, b) => a.or(b),
            };

            let max_inc = obj
                .get("maximum")
                .and_then(|v| parse_int_bound_max(v, false));
            let max_exc = obj
                .get("exclusiveMaximum")
                .and_then(|v| parse_int_bound_max(v, true));
            let max = match (max_inc, max_exc) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };

            if let (Some(lo), Some(hi)) = (min, max) {
                if lo > hi {
                    return Err(NeedleError::Prompt(PromptError::InvalidToolDefinition(
                        format!("integer minimum ({lo}) exceeds maximum ({hi})"),
                    )));
                }
            }

            let id = nodes.len();
            nodes.push(SchemaNode::Integer { min, max });
            Ok(id)
        }
        "number" => {
            let min = obj
                .get("minimum")
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite());
            let max = obj
                .get("maximum")
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite());
            let exclusive_min = obj
                .get("exclusiveMinimum")
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite());
            let exclusive_max = obj
                .get("exclusiveMaximum")
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite());
            if let (Some(lo), Some(hi)) = (min, max) {
                if lo > hi {
                    return Err(NeedleError::Prompt(PromptError::InvalidToolDefinition(
                        format!("number minimum ({lo}) exceeds maximum ({hi})"),
                    )));
                }
            }
            let id = nodes.len();
            nodes.push(SchemaNode::Number {
                min,
                max,
                exclusive_min,
                exclusive_max,
            });
            Ok(id)
        }
        "boolean" => {
            let id = nodes.len();
            nodes.push(SchemaNode::Boolean);
            Ok(id)
        }
        "null" => {
            let id = nodes.len();
            nodes.push(SchemaNode::Null);
            Ok(id)
        }
        "array" => compile_array_schema(obj, nodes, any_id),
        "object" => compile_object_schema(obj, nodes, any_id),
        other => Err(NeedleError::Prompt(PromptError::InvalidToolDefinition(
            format!("unsupported JSON Schema type {other:?}"),
        ))),
    }
}

fn compile_array_schema(
    obj: &serde_json::Map<String, Value>,
    nodes: &mut Vec<SchemaNode>,
    any_id: SchemaId,
) -> Result<SchemaId> {
    let item = match obj.get("items") {
        Some(item_schema) => compile_schema_node(item_schema, nodes, any_id)?,
        None => any_id,
    };
    let min_items = obj
        .get("minItems")
        .and_then(Value::as_u64)
        .map_or(0, |v| usize::try_from(v).unwrap_or(usize::MAX));
    let max_items = match obj.get("maxItems").and_then(Value::as_u64) {
        Some(v) => Some(usize::try_from(v).unwrap_or(usize::MAX)),
        None => Some(DEFAULT_ARRAY_MAX_ITEMS.max(min_items)),
    };
    if let Some(max) = max_items {
        if min_items > max {
            return Err(NeedleError::Prompt(PromptError::InvalidToolDefinition(
                format!("array minItems ({min_items}) exceeds maxItems ({max})"),
            )));
        }
    }
    let id = nodes.len();
    nodes.push(SchemaNode::Array {
        item,
        min_items,
        max_items,
    });
    Ok(id)
}

fn compile_object_schema(
    obj: &serde_json::Map<String, Value>,
    nodes: &mut Vec<SchemaNode>,
    any_id: SchemaId,
) -> Result<SchemaId> {
    let mut required_names: HashSet<String> = HashSet::new();
    if let Some(req_arr) = obj.get("required").and_then(Value::as_array) {
        for item in req_arr {
            if let Some(s) = item.as_str() {
                required_names.insert(s.to_owned());
            }
        }
    }

    let has_properties_key = obj.get("properties").and_then(Value::as_object).is_some();
    let mut raw_props: Vec<(Vec<u8>, SchemaId, bool)> = Vec::new();
    let mut declared_names: HashSet<String> = HashSet::new();

    if let Some(props_obj) = obj.get("properties").and_then(Value::as_object) {
        for (prop_name, prop_schema) in props_obj {
            let prop_id = compile_schema_node(prop_schema, nodes, any_id)?;
            let key_json =
                serde_json::to_vec(&Value::String(prop_name.clone())).map_err(PromptError::from)?;
            let is_req = required_names.contains(prop_name);
            declared_names.insert(prop_name.clone());
            raw_props.push((key_json, prop_id, is_req));
        }
    }

    // Ensure any required property omitted from `properties` is still enforced (as `Any`).
    for req_name in &required_names {
        if !declared_names.contains(req_name) {
            let key_json =
                serde_json::to_vec(&Value::String(req_name.clone())).map_err(PromptError::from)?;
            raw_props.push((key_json, any_id, true));
        }
    }

    raw_props.sort_by(|a, b| a.0.cmp(&b.0));

    let mut required_mask = PropBitSet::new(raw_props.len());
    let mut properties = Vec::with_capacity(raw_props.len());
    for (idx, (key_json, schema, is_req)) in raw_props.into_iter().enumerate() {
        if is_req {
            required_mask.set(idx);
        }
        properties.push(ObjectProperty { key_json, schema });
    }

    let allow_additional = !has_properties_key && properties.is_empty();
    let id = nodes.len();
    nodes.push(SchemaNode::Object {
        properties,
        required_mask,
        allow_additional,
    });
    Ok(id)
}

/// Compiled byte-level JSON grammar for Needle 3 tool calls (`<tool_call>[...]</tool_call>`).
#[derive(Debug, Clone)]
pub struct ToolCallGrammar {
    schema: Arc<CompiledSchema>,
}

impl ToolCallGrammar {
    /// Compiles a byte-level JSON grammar from normalized (or raw OpenAI-wrapped) tool
    /// definitions. Always allows an empty array `[]` for explicit refusal.
    pub fn from_tools(tools: &[Value]) -> Result<Self> {
        Self::from_tools_with_options(tools, &ToolCallGrammarOptions::default())
    }

    /// Compiles a byte-level JSON grammar with custom [`ToolCallGrammarOptions`] (e.g.
    /// `allowed_tools` whitelist, `min_calls`, or `max_calls`).
    pub fn from_tools_with_options(tools: &[Value], opts: &ToolCallGrammarOptions) -> Result<Self> {
        let schema = CompiledSchema::from_tools_with_options(tools, opts)?;
        Ok(Self {
            schema: Arc::new(schema),
        })
    }

    /// Returns the initial [`GrammarState`] right after `<tool_call>` (token `10`).
    #[must_use]
    pub fn initial_state(&self) -> GrammarState {
        GrammarState {
            schema: Arc::clone(&self.schema),
            branches: vec![Branch {
                stack: vec![Frame::ExpectValue(self.schema.root)],
                tool_calls_emitted: 0,
            }],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum StringStage {
    OpenQuote,
    Body {
        utf8_remaining: u8,
        utf8_min_next: u8,
        utf8_max_next: u8,
    },
    Escape,
    UnicodeHex {
        remaining: u8,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumberStage {
    Start,
    AfterMinus,
    Zero,
    IntDigits,
    AfterDot,
    FracDigits,
    AfterExp,
    AfterExpSign,
    ExpDigits,
}

impl NumberStage {
    #[inline]
    const fn is_accepting(self) -> bool {
        matches!(
            self,
            Self::Zero | Self::IntDigits | Self::FracDigits | Self::ExpDigits
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArrayStage {
    OpenBracket,
    AfterOpenBracket,
    AfterElement,
    ExpectNextElement,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ObjectStage {
    OpenBrace,
    AfterOpenBrace,
    MatchKey { pos: usize, lo: usize, hi: usize },
    ExpectColon { prop_idx: usize },
    AfterValue,
    ExpectNextKey,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FreeObjectStage {
    OpenBrace,
    AfterOpenBrace,
    ExpectColon,
    AfterValue,
    ExpectNextKey,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolCallArrayStage {
    OpenBracket,
    AfterOpenBracket,
    ExpectNameKey {
        pos: usize,
    },
    ExpectNameColon,
    MatchToolName {
        started: bool,
        lo: usize,
        hi: usize,
        pos: usize,
    },
    ExpectArgsComma {
        tool_idx: usize,
    },
    ExpectArgsKey {
        tool_idx: usize,
        pos: usize,
    },
    ExpectArgsColon {
        tool_idx: usize,
    },
    ExpectCallClose,
    AfterCallClose,
    ExpectNextCallOpen,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Frame {
    ExpectValue(SchemaId),
    String {
        stage: StringStage,
        min_len: usize,
        max_len: Option<usize>,
        chars: usize,
    },
    Number {
        schema_id: Option<SchemaId>,
        allow_float: bool,
        stage: NumberStage,
        negative: bool,
        int_mag: u64,
        chars: u8,
    },
    Literal {
        bytes: &'static [u8],
        pos: usize,
    },
    Enum {
        schema_id: SchemaId,
        lo: usize,
        hi: usize,
        pos: usize,
    },
    Array {
        item: SchemaId,
        min_items: usize,
        max_items: Option<usize>,
        count: usize,
        stage: ArrayStage,
    },
    Object {
        schema_id: SchemaId,
        emitted: PropBitSet,
        stage: ObjectStage,
    },
    FreeObject {
        stage: FreeObjectStage,
    },
    ToolCallArray {
        schema_id: SchemaId,
        stage: ToolCallArrayStage,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Branch {
    stack: Vec<Frame>,
    tool_calls_emitted: u8,
}

/// Active byte-level parse state for a [`ToolCallGrammar`].
#[derive(Debug, Clone)]
pub struct GrammarState {
    schema: Arc<CompiledSchema>,
    branches: Vec<Branch>,
}

impl GrammarState {
    /// Advances the state by a single byte `b`.
    ///
    /// Returns `true` if `b` is valid and the state was updated, or `false` if `b` is
    /// disallowed (leaving `self` unchanged).
    pub fn advance_byte(&mut self, b: u8) -> bool {
        let mut next_branches = Vec::with_capacity(self.branches.len());
        for branch in &self.branches {
            step_branch(&self.schema, branch, b, &mut next_branches);
        }
        if next_branches.is_empty() {
            return false;
        }
        dedup_branches(&mut next_branches);
        self.branches = next_branches;
        true
    }

    /// Atomically advances the state by all bytes in `bytes`.
    ///
    /// If any byte is invalid, `self` is left unchanged and `false` is returned.
    pub fn advance_bytes(&mut self, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return true;
        }
        let mut trial = self.clone();
        for &b in bytes {
            if !trial.advance_byte(b) {
                return false;
            }
        }
        *self = trial;
        true
    }

    /// Returns `true` iff `bytes` can be accepted from the current state without mutating `self`.
    #[must_use]
    pub fn can_accept_bytes(&self, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return true;
        }
        let mut trial = self.clone();
        for &b in bytes {
            if !trial.advance_byte(b) {
                return false;
            }
        }
        true
    }

    /// Returns `true` iff the bytes consumed so far form a complete, valid JSON tool-call array.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.branches
            .iter()
            .any(|br| branch_is_complete(&self.schema, br))
    }

    /// Returns `true` iff every active branch has closed the root JSON value (so only optional
    /// trailing JSON whitespace and [`TOOL_CALL_CLOSE_ID`] remain).
    #[must_use]
    pub fn is_root_complete(&self) -> bool {
        !self.branches.is_empty() && self.branches.iter().all(|br| br.stack.is_empty())
    }

    /// Returns `true` if there is a single active branch currently inside an unconstrained
    /// JSON string body at a UTF-8 character boundary.
    fn is_unconstrained_string_body(&self) -> bool {
        if self.branches.len() != 1 {
            return false;
        }
        matches!(
            self.branches[0].stack.last(),
            Some(Frame::String {
                stage: StringStage::Body {
                    utf8_remaining: 0,
                    ..
                },
                min_len: 0,
                max_len: None,
                ..
            })
        )
    }

    /// Returns a human-readable label describing the active JSON Schema grammar FSM state
    /// (used by opt-in X-Ray decode tracing).
    #[must_use]
    pub fn state_label(&self) -> String {
        if self.is_root_complete() {
            return "tool_call:complete".to_owned();
        }
        let Some(top) = self.branches.first().and_then(|br| br.stack.last()) else {
            return "tool_call:idle".to_owned();
        };
        let label = match top {
            Frame::ToolCallArray { stage, .. } => match stage {
                ToolCallArrayStage::OpenBracket => "tool_call:open_array",
                ToolCallArrayStage::AfterOpenBracket => "tool_call:array_start",
                ToolCallArrayStage::ExpectNameKey { .. } => "tool_call:name_key",
                ToolCallArrayStage::ExpectNameColon => "tool_call:name_colon",
                ToolCallArrayStage::MatchToolName { .. } => "tool_call:tool_name",
                ToolCallArrayStage::ExpectArgsComma { .. } => "tool_call:args_comma",
                ToolCallArrayStage::ExpectArgsKey { .. } => "tool_call:args_key",
                ToolCallArrayStage::ExpectArgsColon { .. } => "tool_call:args_colon",
                ToolCallArrayStage::ExpectCallClose => "tool_call:close_call",
                ToolCallArrayStage::AfterCallClose => "tool_call:after_call",
                ToolCallArrayStage::ExpectNextCallOpen => "tool_call:next_call",
            },
            Frame::Object { stage, .. } => match stage {
                ObjectStage::OpenBrace => "object:open",
                ObjectStage::AfterOpenBrace => "object:first_key",
                ObjectStage::MatchKey { .. } => "object:property_key",
                ObjectStage::ExpectColon { .. } => "object:colon",
                ObjectStage::AfterValue => "object:after_value",
                ObjectStage::ExpectNextKey => "object:next_key",
            },
            Frame::FreeObject { stage } => match stage {
                FreeObjectStage::OpenBrace => "free_object:open",
                FreeObjectStage::AfterOpenBrace => "free_object:first_key",
                FreeObjectStage::ExpectColon => "free_object:colon",
                FreeObjectStage::AfterValue => "free_object:after_value",
                FreeObjectStage::ExpectNextKey => "free_object:next_key",
            },
            Frame::Enum { .. } => "value:enum",
            Frame::Number {
                allow_float: false, ..
            } => "value:integer",
            Frame::Number {
                allow_float: true, ..
            } => "value:number",
            Frame::String { .. } => "value:string",
            Frame::Literal { .. } => "value:literal",
            Frame::Array { .. } => "value:array",
            Frame::ExpectValue(id) => match self.schema.nodes.get(*id) {
                Some(SchemaNode::Enum(_)) => "expect:enum",
                Some(SchemaNode::Integer { .. }) => "expect:integer",
                Some(SchemaNode::Number { .. }) => "expect:number",
                Some(SchemaNode::String { .. }) => "expect:string",
                Some(SchemaNode::Boolean) => "expect:boolean",
                Some(SchemaNode::Null) => "expect:null",
                Some(SchemaNode::Array { .. }) => "expect:array",
                Some(SchemaNode::Object { .. }) => "expect:object",
                Some(SchemaNode::Union(_)) => "expect:union",
                Some(SchemaNode::ToolCallArray { .. }) => "tool_call:open_array",
                Some(SchemaNode::Any) | None => "expect:any",
            },
        };
        label.to_owned()
    }
}

#[inline]
const fn is_json_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

fn dedup_branches(branches: &mut Vec<Branch>) {
    if branches.len() <= 1 {
        return;
    }
    let mut i = 0;
    while i < branches.len() {
        let mut j = i + 1;
        while j < branches.len() {
            if branches[i] == branches[j] {
                branches.swap_remove(j);
            } else {
                j += 1;
            }
        }
        i += 1;
    }
    if branches.len() > MAX_ACTIVE_BRANCHES {
        branches.truncate(MAX_ACTIVE_BRANCHES);
    }
}

fn branch_is_complete(schema: &CompiledSchema, branch: &Branch) -> bool {
    for frame in branch.stack.iter().rev() {
        match frame {
            Frame::Number {
                schema_id,
                stage,
                negative,
                int_mag,
                ..
            } if stage.is_accepting()
                && number_can_accept(schema, *schema_id, *stage, *negative, *int_mag) => {}
            Frame::Enum {
                schema_id, lo, pos, ..
            } => {
                if let SchemaNode::Enum(choices) = &schema.nodes[*schema_id] {
                    if choices[*lo].len() != *pos {
                        return false;
                    }
                } else {
                    return false;
                }
            }
            _ => return false,
        }
    }
    true
}

fn push_branch(out: &mut Vec<Branch>, branch: Branch) {
    if out.len() < MAX_ACTIVE_BRANCHES {
        out.push(branch);
    }
}

/// Binary-searches the subrange `lo..hi` of sorted byte slices for all slices with `slice.get(pos) == Some(&b)`.
fn narrow_sorted_prefix<T, F>(
    items: &[T],
    lo: usize,
    hi: usize,
    pos: usize,
    b: u8,
    key_fn: F,
) -> (usize, usize)
where
    F: Fn(&T) -> &[u8],
{
    let sub = &items[lo..hi];
    let start = sub.partition_point(|item| key_fn(item).get(pos).is_none_or(|&c| c < b));
    let end = sub[start..].partition_point(|item| key_fn(item).get(pos).is_some_and(|&c| c <= b));
    (lo + start, lo + start + end)
}

#[allow(clippy::too_many_lines)]
fn step_branch(schema: &CompiledSchema, branch: &Branch, b: u8, out: &mut Vec<Branch>) {
    let Some(top) = branch.stack.last() else {
        // Root value complete: allow trailing JSON whitespace only.
        if is_json_ws(b) {
            push_branch(out, branch.clone());
        }
        return;
    };

    match top {
        Frame::ExpectValue(schema_id) => {
            if is_json_ws(b) {
                push_branch(out, branch.clone());
                return;
            }
            let sid = *schema_id;
            match &schema.nodes[sid] {
                SchemaNode::Any => {
                    let mut next = branch.clone();
                    next.stack.pop();
                    match b {
                        b'{' => {
                            next.stack.push(Frame::FreeObject {
                                stage: FreeObjectStage::AfterOpenBrace,
                            });
                            push_branch(out, next);
                        }
                        b'[' => {
                            next.stack.push(Frame::Array {
                                item: schema.any_id,
                                min_items: 0,
                                max_items: None,
                                count: 0,
                                stage: ArrayStage::AfterOpenBracket,
                            });
                            push_branch(out, next);
                        }
                        b'"' => {
                            next.stack.push(Frame::String {
                                stage: StringStage::Body {
                                    utf8_remaining: 0,
                                    utf8_min_next: 0x80,
                                    utf8_max_next: 0xBF,
                                },
                                min_len: 0,
                                max_len: None,
                                chars: 0,
                            });
                            push_branch(out, next);
                        }
                        b'-' | b'0'..=b'9' => {
                            next.stack.push(Frame::Number {
                                schema_id: None,
                                allow_float: true,
                                stage: NumberStage::Start,
                                negative: false,
                                int_mag: 0,
                                chars: 0,
                            });
                            step_branch(schema, &next, b, out);
                        }
                        b't' => {
                            next.stack.push(Frame::Literal {
                                bytes: b"true",
                                pos: 1,
                            });
                            push_branch(out, next);
                        }
                        b'f' => {
                            next.stack.push(Frame::Literal {
                                bytes: b"false",
                                pos: 1,
                            });
                            push_branch(out, next);
                        }
                        b'n' => {
                            next.stack.push(Frame::Literal {
                                bytes: b"null",
                                pos: 1,
                            });
                            push_branch(out, next);
                        }
                        _ => {}
                    }
                }
                SchemaNode::String { min_len, max_len } => {
                    let mut next = branch.clone();
                    *next.stack.last_mut().unwrap() = Frame::String {
                        stage: StringStage::OpenQuote,
                        min_len: *min_len,
                        max_len: *max_len,
                        chars: 0,
                    };
                    step_branch(schema, &next, b, out);
                }
                SchemaNode::Integer { .. } => {
                    let mut next = branch.clone();
                    *next.stack.last_mut().unwrap() = Frame::Number {
                        schema_id: Some(sid),
                        allow_float: false,
                        stage: NumberStage::Start,
                        negative: false,
                        int_mag: 0,
                        chars: 0,
                    };
                    step_branch(schema, &next, b, out);
                }
                SchemaNode::Number { .. } => {
                    let mut next = branch.clone();
                    *next.stack.last_mut().unwrap() = Frame::Number {
                        schema_id: Some(sid),
                        allow_float: true,
                        stage: NumberStage::Start,
                        negative: false,
                        int_mag: 0,
                        chars: 0,
                    };
                    step_branch(schema, &next, b, out);
                }
                SchemaNode::Boolean => {
                    let mut next = branch.clone();
                    match b {
                        b't' => {
                            *next.stack.last_mut().unwrap() = Frame::Literal {
                                bytes: b"true",
                                pos: 1,
                            };
                            push_branch(out, next);
                        }
                        b'f' => {
                            *next.stack.last_mut().unwrap() = Frame::Literal {
                                bytes: b"false",
                                pos: 1,
                            };
                            push_branch(out, next);
                        }
                        _ => {}
                    }
                }
                SchemaNode::Null => {
                    if b == b'n' {
                        let mut next = branch.clone();
                        *next.stack.last_mut().unwrap() = Frame::Literal {
                            bytes: b"null",
                            pos: 1,
                        };
                        push_branch(out, next);
                    }
                }
                SchemaNode::Enum(choices) => {
                    let mut next = branch.clone();
                    *next.stack.last_mut().unwrap() = Frame::Enum {
                        schema_id: sid,
                        lo: 0,
                        hi: choices.len(),
                        pos: 0,
                    };
                    step_branch(schema, &next, b, out);
                }
                SchemaNode::Array {
                    item,
                    min_items,
                    max_items,
                } => {
                    let mut next = branch.clone();
                    *next.stack.last_mut().unwrap() = Frame::Array {
                        item: *item,
                        min_items: *min_items,
                        max_items: *max_items,
                        count: 0,
                        stage: ArrayStage::OpenBracket,
                    };
                    step_branch(schema, &next, b, out);
                }
                SchemaNode::Object {
                    properties,
                    allow_additional,
                    ..
                } => {
                    let mut next = branch.clone();
                    if *allow_additional {
                        *next.stack.last_mut().unwrap() = Frame::FreeObject {
                            stage: FreeObjectStage::OpenBrace,
                        };
                    } else {
                        *next.stack.last_mut().unwrap() = Frame::Object {
                            schema_id: sid,
                            emitted: PropBitSet::new(properties.len()),
                            stage: ObjectStage::OpenBrace,
                        };
                    }
                    step_branch(schema, &next, b, out);
                }
                SchemaNode::Union(members) => {
                    for &member_id in members {
                        let mut next = branch.clone();
                        *next.stack.last_mut().unwrap() = Frame::ExpectValue(member_id);
                        step_branch(schema, &next, b, out);
                    }
                }
                SchemaNode::ToolCallArray { .. } => {
                    let mut next = branch.clone();
                    *next.stack.last_mut().unwrap() = Frame::ToolCallArray {
                        schema_id: sid,
                        stage: ToolCallArrayStage::OpenBracket,
                    };
                    step_branch(schema, &next, b, out);
                }
            }
        }

        Frame::String {
            stage,
            min_len,
            max_len,
            chars,
        } => {
            step_string(branch, stage, *min_len, *max_len, *chars, b, out);
        }

        Frame::Number {
            schema_id,
            allow_float,
            stage,
            negative,
            int_mag,
            chars,
        } => {
            step_number(
                schema,
                branch,
                *schema_id,
                *allow_float,
                *stage,
                *negative,
                *int_mag,
                *chars,
                b,
                out,
            );
        }

        Frame::Literal { bytes, pos } => {
            if bytes.get(*pos) == Some(&b) {
                let mut next = branch.clone();
                if *pos + 1 == bytes.len() {
                    next.stack.pop();
                } else {
                    *next.stack.last_mut().unwrap() = Frame::Literal {
                        bytes,
                        pos: *pos + 1,
                    };
                }
                push_branch(out, next);
            }
        }

        Frame::Enum {
            schema_id,
            lo,
            hi,
            pos,
        } => {
            step_enum(schema, branch, *schema_id, *lo, *hi, *pos, b, out);
        }

        Frame::Array {
            item,
            min_items,
            max_items,
            count,
            stage,
        } => {
            step_array(
                schema, branch, *item, *min_items, *max_items, *count, *stage, b, out,
            );
        }

        Frame::Object {
            schema_id,
            emitted,
            stage,
        } => {
            step_object(schema, branch, *schema_id, emitted, *stage, b, out);
        }

        Frame::FreeObject { stage } => {
            step_free_object(schema, branch, *stage, b, out);
        }

        Frame::ToolCallArray { schema_id, stage } => {
            step_tool_call_array(schema, branch, *schema_id, *stage, b, out);
        }
    }
}

#[allow(clippy::too_many_lines)]
fn step_string(
    branch: &Branch,
    stage: &StringStage,
    min_len: usize,
    max_len: Option<usize>,
    chars: usize,
    b: u8,
    out: &mut Vec<Branch>,
) {
    match stage {
        StringStage::OpenQuote => {
            if b == b'"' {
                let mut next = branch.clone();
                *next.stack.last_mut().unwrap() = Frame::String {
                    stage: StringStage::Body {
                        utf8_remaining: 0,
                        utf8_min_next: 0x80,
                        utf8_max_next: 0xBF,
                    },
                    min_len,
                    max_len,
                    chars: 0,
                };
                push_branch(out, next);
            }
        }
        StringStage::Body {
            utf8_remaining: 0, ..
        } => {
            if b == b'"' {
                if chars >= min_len {
                    let mut next = branch.clone();
                    next.stack.pop();
                    push_branch(out, next);
                }
                return;
            }
            if max_len.is_some_and(|max| chars >= max) {
                return;
            }
            let next_chars = chars.saturating_add(1);
            match b {
                b'\\' => {
                    let mut next = branch.clone();
                    *next.stack.last_mut().unwrap() = Frame::String {
                        stage: StringStage::Escape,
                        min_len,
                        max_len,
                        chars: next_chars,
                    };
                    push_branch(out, next);
                }
                0x20..=0x7F => {
                    let mut next = branch.clone();
                    *next.stack.last_mut().unwrap() = Frame::String {
                        stage: StringStage::Body {
                            utf8_remaining: 0,
                            utf8_min_next: 0x80,
                            utf8_max_next: 0xBF,
                        },
                        min_len,
                        max_len,
                        chars: next_chars,
                    };
                    push_branch(out, next);
                }
                0xC2..=0xDF => {
                    let mut next = branch.clone();
                    *next.stack.last_mut().unwrap() = Frame::String {
                        stage: StringStage::Body {
                            utf8_remaining: 1,
                            utf8_min_next: 0x80,
                            utf8_max_next: 0xBF,
                        },
                        min_len,
                        max_len,
                        chars: next_chars,
                    };
                    push_branch(out, next);
                }
                0xE0 => {
                    let mut next = branch.clone();
                    *next.stack.last_mut().unwrap() = Frame::String {
                        stage: StringStage::Body {
                            utf8_remaining: 2,
                            utf8_min_next: 0xA0,
                            utf8_max_next: 0xBF,
                        },
                        min_len,
                        max_len,
                        chars: next_chars,
                    };
                    push_branch(out, next);
                }
                0xE1..=0xEC | 0xEE..=0xEF => {
                    let mut next = branch.clone();
                    *next.stack.last_mut().unwrap() = Frame::String {
                        stage: StringStage::Body {
                            utf8_remaining: 2,
                            utf8_min_next: 0x80,
                            utf8_max_next: 0xBF,
                        },
                        min_len,
                        max_len,
                        chars: next_chars,
                    };
                    push_branch(out, next);
                }
                0xED => {
                    let mut next = branch.clone();
                    *next.stack.last_mut().unwrap() = Frame::String {
                        stage: StringStage::Body {
                            utf8_remaining: 2,
                            utf8_min_next: 0x80,
                            utf8_max_next: 0x9F,
                        },
                        min_len,
                        max_len,
                        chars: next_chars,
                    };
                    push_branch(out, next);
                }
                0xF0 => {
                    let mut next = branch.clone();
                    *next.stack.last_mut().unwrap() = Frame::String {
                        stage: StringStage::Body {
                            utf8_remaining: 3,
                            utf8_min_next: 0x90,
                            utf8_max_next: 0xBF,
                        },
                        min_len,
                        max_len,
                        chars: next_chars,
                    };
                    push_branch(out, next);
                }
                0xF1..=0xF3 => {
                    let mut next = branch.clone();
                    *next.stack.last_mut().unwrap() = Frame::String {
                        stage: StringStage::Body {
                            utf8_remaining: 3,
                            utf8_min_next: 0x80,
                            utf8_max_next: 0xBF,
                        },
                        min_len,
                        max_len,
                        chars: next_chars,
                    };
                    push_branch(out, next);
                }
                0xF4 => {
                    let mut next = branch.clone();
                    *next.stack.last_mut().unwrap() = Frame::String {
                        stage: StringStage::Body {
                            utf8_remaining: 3,
                            utf8_min_next: 0x80,
                            utf8_max_next: 0x8F,
                        },
                        min_len,
                        max_len,
                        chars: next_chars,
                    };
                    push_branch(out, next);
                }
                _ => {}
            }
        }
        StringStage::Body {
            utf8_remaining,
            utf8_min_next,
            utf8_max_next,
        } => {
            if b >= *utf8_min_next && b <= *utf8_max_next {
                let mut next = branch.clone();
                *next.stack.last_mut().unwrap() = Frame::String {
                    stage: StringStage::Body {
                        utf8_remaining: utf8_remaining - 1,
                        utf8_min_next: 0x80,
                        utf8_max_next: 0xBF,
                    },
                    min_len,
                    max_len,
                    chars,
                };
                push_branch(out, next);
            }
        }
        StringStage::Escape => match b {
            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                let mut next = branch.clone();
                *next.stack.last_mut().unwrap() = Frame::String {
                    stage: StringStage::Body {
                        utf8_remaining: 0,
                        utf8_min_next: 0x80,
                        utf8_max_next: 0xBF,
                    },
                    min_len,
                    max_len,
                    chars,
                };
                push_branch(out, next);
            }
            b'u' => {
                let mut next = branch.clone();
                *next.stack.last_mut().unwrap() = Frame::String {
                    stage: StringStage::UnicodeHex { remaining: 4 },
                    min_len,
                    max_len,
                    chars,
                };
                push_branch(out, next);
            }
            _ => {}
        },
        StringStage::UnicodeHex { remaining } => {
            if b.is_ascii_hexdigit() {
                let mut next = branch.clone();
                if *remaining == 1 {
                    *next.stack.last_mut().unwrap() = Frame::String {
                        stage: StringStage::Body {
                            utf8_remaining: 0,
                            utf8_min_next: 0x80,
                            utf8_max_next: 0xBF,
                        },
                        min_len,
                        max_len,
                        chars,
                    };
                } else {
                    *next.stack.last_mut().unwrap() = Frame::String {
                        stage: StringStage::UnicodeHex {
                            remaining: remaining - 1,
                        },
                        min_len,
                        max_len,
                        chars,
                    };
                }
                push_branch(out, next);
            }
        }
    }
}

fn int_prefix_feasible(negative: bool, mag: u64, rem_chars: u8, lo: i128, hi: i128) -> bool {
    let p = i128::from(mag);
    let mut pow10 = 1i128;
    for _ in 0..=rem_chars {
        if negative {
            let abs_lo = p.saturating_mul(pow10);
            let abs_hi = abs_lo.saturating_add(pow10 - 1);
            let range_lo = -abs_hi;
            let range_hi = -abs_lo;
            if range_lo <= hi && range_hi >= lo {
                return true;
            }
            if range_hi < lo {
                break;
            }
        } else {
            let range_lo = p.saturating_mul(pow10);
            let range_hi = range_lo.saturating_add(pow10 - 1);
            if range_lo <= hi && range_hi >= lo {
                return true;
            }
            if range_lo > hi {
                break;
            }
        }
        let Some(next_pow) = pow10.checked_mul(10) else {
            break;
        };
        pow10 = next_pow;
    }
    false
}

fn float_int_part_bounds(
    min: Option<f64>,
    max: Option<f64>,
    exclusive_min: Option<f64>,
    exclusive_max: Option<f64>,
) -> (i128, i128, bool) {
    let min_non_neg = min.is_some_and(|m| m >= 0.0) || exclusive_min.is_some_and(|m| m >= 0.0);
    let eff_min = match (min, exclusive_min) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    };
    let eff_max = match (max, exclusive_max) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    let lo = eff_min.map_or(i128::from(i64::MIN), |v| {
        if v <= i64::MIN as f64 {
            i128::from(i64::MIN)
        } else if v >= i64::MAX as f64 {
            i128::from(i64::MAX)
        } else {
            v.trunc() as i128
        }
    });
    let hi = eff_max.map_or(i128::from(i64::MAX), |v| {
        if v <= i64::MIN as f64 {
            i128::from(i64::MIN)
        } else if v >= i64::MAX as f64 {
            i128::from(i64::MAX)
        } else if exclusive_max
            .is_some_and(|em| (em - v).abs() == 0.0 && v.fract() == 0.0 && v > 0.0)
        {
            (v as i128) - 1
        } else {
            v.trunc() as i128
        }
    });
    (lo, hi, min_non_neg)
}

fn number_can_accept(
    schema: &CompiledSchema,
    schema_id: Option<SchemaId>,
    stage: NumberStage,
    negative: bool,
    int_mag: u64,
) -> bool {
    if !stage.is_accepting() {
        return false;
    }
    let Some(sid) = schema_id else {
        return true;
    };
    match &schema.nodes[sid] {
        SchemaNode::Integer { min, max } => {
            let val = if negative {
                -i128::from(int_mag)
            } else {
                i128::from(int_mag)
            };
            let lo = i128::from(min.unwrap_or(i64::MIN));
            let hi = i128::from(max.unwrap_or(i64::MAX));
            val >= lo && val <= hi
        }
        SchemaNode::Number {
            min,
            max,
            exclusive_min,
            exclusive_max,
        } => {
            if matches!(stage, NumberStage::Zero | NumberStage::IntDigits) {
                let val = if negative {
                    -(int_mag as f64)
                } else {
                    int_mag as f64
                };
                min.is_none_or(|m| val >= m)
                    && max.is_none_or(|m| val <= m)
                    && exclusive_min.is_none_or(|m| val > m)
                    && exclusive_max.is_none_or(|m| val < m)
            } else {
                true
            }
        }
        _ => true,
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn step_number(
    schema: &CompiledSchema,
    branch: &Branch,
    schema_id: Option<SchemaId>,
    allow_float: bool,
    stage: NumberStage,
    negative: bool,
    int_mag: u64,
    chars: u8,
    b: u8,
    out: &mut Vec<Branch>,
) {
    let next_chars = chars.saturating_add(1);
    let within_cap = chars < MAX_NUMBER_CHARS;
    let rem_chars = MAX_NUMBER_CHARS.saturating_sub(next_chars);

    let (int_lo, int_hi, min_non_neg, has_bounds) = match schema_id.map(|sid| &schema.nodes[sid]) {
        Some(SchemaNode::Integer { min, max }) => {
            let lo = i128::from(min.unwrap_or(i64::MIN));
            let hi = i128::from(max.unwrap_or(i64::MAX));
            (lo, hi, lo >= 0, min.is_some() || max.is_some())
        }
        Some(SchemaNode::Number {
            min,
            max,
            exclusive_min,
            exclusive_max,
        }) => {
            let has = min.is_some()
                || max.is_some()
                || exclusive_min.is_some()
                || exclusive_max.is_some();
            let (lo, hi, non_neg) =
                float_int_part_bounds(*min, *max, *exclusive_min, *exclusive_max);
            (lo, hi, non_neg, has)
        }
        _ => (i128::from(i64::MIN), i128::from(i64::MAX), false, false),
    };

    let next_transition = if within_cap {
        match stage {
            NumberStage::Start => match b {
                b'-' => {
                    if min_non_neg {
                        None
                    } else {
                        Some((NumberStage::AfterMinus, true, 0u64))
                    }
                }
                b'0' => {
                    if has_bounds && !(int_lo <= 0 && 0 <= int_hi) {
                        None
                    } else {
                        Some((NumberStage::Zero, false, 0u64))
                    }
                }
                b'1'..=b'9' => {
                    let d = u64::from(b - b'0');
                    if has_bounds && !int_prefix_feasible(false, d, rem_chars, int_lo, int_hi) {
                        None
                    } else {
                        Some((NumberStage::IntDigits, false, d))
                    }
                }
                _ => None,
            },
            NumberStage::AfterMinus => match b {
                b'0' => {
                    if has_bounds && !(int_lo <= 0 && 0 <= int_hi) {
                        None
                    } else {
                        Some((NumberStage::Zero, true, 0u64))
                    }
                }
                b'1'..=b'9' => {
                    let d = u64::from(b - b'0');
                    if has_bounds && !int_prefix_feasible(true, d, rem_chars, int_lo, int_hi) {
                        None
                    } else {
                        Some((NumberStage::IntDigits, true, d))
                    }
                }
                _ => None,
            },
            NumberStage::Zero => match b {
                b'.' if allow_float => Some((NumberStage::AfterDot, negative, int_mag)),
                b'e' | b'E' if allow_float => Some((NumberStage::AfterExp, negative, int_mag)),
                _ => None,
            },
            NumberStage::IntDigits => match b {
                b'0'..=b'9' => {
                    let d = u64::from(b - b'0');
                    int_mag
                        .checked_mul(10)
                        .and_then(|v| v.checked_add(d))
                        .and_then(|new_mag| {
                            if has_bounds
                                && !int_prefix_feasible(
                                    negative, new_mag, rem_chars, int_lo, int_hi,
                                )
                            {
                                None
                            } else {
                                Some((NumberStage::IntDigits, negative, new_mag))
                            }
                        })
                }
                b'.' if allow_float => Some((NumberStage::AfterDot, negative, int_mag)),
                b'e' | b'E' if allow_float => Some((NumberStage::AfterExp, negative, int_mag)),
                _ => None,
            },
            NumberStage::AfterDot => match b {
                b'0'..=b'9' => Some((NumberStage::FracDigits, negative, int_mag)),
                _ => None,
            },
            NumberStage::FracDigits => match b {
                b'0'..=b'9' => Some((NumberStage::FracDigits, negative, int_mag)),
                b'e' | b'E' => Some((NumberStage::AfterExp, negative, int_mag)),
                _ => None,
            },
            NumberStage::AfterExp => match b {
                b'+' | b'-' => Some((NumberStage::AfterExpSign, negative, int_mag)),
                b'0'..=b'9' => Some((NumberStage::ExpDigits, negative, int_mag)),
                _ => None,
            },
            NumberStage::AfterExpSign | NumberStage::ExpDigits => match b {
                b'0'..=b'9' => Some((NumberStage::ExpDigits, negative, int_mag)),
                _ => None,
            },
        }
    } else {
        None
    };

    if let Some((ns, next_neg, next_mag)) = next_transition {
        let mut next = branch.clone();
        *next.stack.last_mut().unwrap() = Frame::Number {
            schema_id,
            allow_float,
            stage: ns,
            negative: next_neg,
            int_mag: next_mag,
            chars: next_chars,
        };
        push_branch(out, next);
    } else if number_can_accept(schema, schema_id, stage, negative, int_mag) {
        let mut popped = branch.clone();
        popped.stack.pop();
        step_branch(schema, &popped, b, out);
    }
}

#[allow(clippy::too_many_arguments)]
fn step_enum(
    schema: &CompiledSchema,
    branch: &Branch,
    schema_id: SchemaId,
    lo: usize,
    hi: usize,
    pos: usize,
    b: u8,
    out: &mut Vec<Branch>,
) {
    let SchemaNode::Enum(choices) = &schema.nodes[schema_id] else {
        return;
    };

    // If `choices[lo]` already ended at `pos`, we can finish the enum and re-dispatch `b`.
    let has_exact_match = pos > 0 && choices[lo].len() == pos;

    let (new_lo, new_hi) = narrow_sorted_prefix(choices, lo, hi, pos, b, Vec::as_slice);
    if new_lo < new_hi {
        let new_pos = pos + 1;
        let mut next = branch.clone();
        if new_hi == new_lo + 1 && choices[new_lo].len() == new_pos {
            next.stack.pop();
        } else {
            *next.stack.last_mut().unwrap() = Frame::Enum {
                schema_id,
                lo: new_lo,
                hi: new_hi,
                pos: new_pos,
            };
        }
        push_branch(out, next);
    }

    if has_exact_match {
        let mut popped = branch.clone();
        popped.stack.pop();
        step_branch(schema, &popped, b, out);
    }
}

#[allow(clippy::too_many_arguments)]
fn step_array(
    schema: &CompiledSchema,
    branch: &Branch,
    item: SchemaId,
    min_items: usize,
    max_items: Option<usize>,
    count: usize,
    stage: ArrayStage,
    b: u8,
    out: &mut Vec<Branch>,
) {
    match stage {
        ArrayStage::OpenBracket => {
            if b == b'[' {
                let mut next = branch.clone();
                *next.stack.last_mut().unwrap() = Frame::Array {
                    item,
                    min_items,
                    max_items,
                    count: 0,
                    stage: ArrayStage::AfterOpenBracket,
                };
                push_branch(out, next);
            }
        }
        ArrayStage::AfterOpenBracket => {
            if is_json_ws(b) {
                push_branch(out, branch.clone());
                return;
            }
            if b == b']' {
                if count >= min_items {
                    let mut next = branch.clone();
                    next.stack.pop();
                    push_branch(out, next);
                }
                return;
            }
            if max_items.is_none_or(|max| count < max) {
                let mut next = branch.clone();
                *next.stack.last_mut().unwrap() = Frame::Array {
                    item,
                    min_items,
                    max_items,
                    count: count + 1,
                    stage: ArrayStage::AfterElement,
                };
                next.stack.push(Frame::ExpectValue(item));
                step_branch(schema, &next, b, out);
            }
        }
        ArrayStage::AfterElement => {
            if is_json_ws(b) {
                push_branch(out, branch.clone());
                return;
            }
            if b == b']' && count >= min_items {
                let mut next = branch.clone();
                next.stack.pop();
                push_branch(out, next);
            } else if b == b',' && max_items.is_none_or(|max| count < max) {
                let mut next = branch.clone();
                *next.stack.last_mut().unwrap() = Frame::Array {
                    item,
                    min_items,
                    max_items,
                    count,
                    stage: ArrayStage::ExpectNextElement,
                };
                push_branch(out, next);
            }
        }
        ArrayStage::ExpectNextElement => {
            if is_json_ws(b) {
                push_branch(out, branch.clone());
                return;
            }
            let mut next = branch.clone();
            *next.stack.last_mut().unwrap() = Frame::Array {
                item,
                min_items,
                max_items,
                count: count + 1,
                stage: ArrayStage::AfterElement,
            };
            next.stack.push(Frame::ExpectValue(item));
            step_branch(schema, &next, b, out);
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn step_object(
    schema: &CompiledSchema,
    branch: &Branch,
    schema_id: SchemaId,
    emitted: &PropBitSet,
    stage: ObjectStage,
    b: u8,
    out: &mut Vec<Branch>,
) {
    let SchemaNode::Object {
        properties,
        required_mask,
        ..
    } = &schema.nodes[schema_id]
    else {
        return;
    };

    match stage {
        ObjectStage::OpenBrace => {
            if b == b'{' {
                let mut next = branch.clone();
                *next.stack.last_mut().unwrap() = Frame::Object {
                    schema_id,
                    emitted: emitted.clone(),
                    stage: ObjectStage::AfterOpenBrace,
                };
                push_branch(out, next);
            }
        }
        ObjectStage::AfterOpenBrace => {
            if is_json_ws(b) {
                push_branch(out, branch.clone());
                return;
            }
            if b == b'}' {
                if emitted.contains_all(required_mask) {
                    let mut next = branch.clone();
                    next.stack.pop();
                    push_branch(out, next);
                }
                return;
            }
            if b == b'"' && emitted.count_ones() < properties.len() {
                let mut next = branch.clone();
                *next.stack.last_mut().unwrap() = Frame::Object {
                    schema_id,
                    emitted: emitted.clone(),
                    stage: ObjectStage::MatchKey {
                        pos: 1,
                        lo: 0,
                        hi: properties.len(),
                    },
                };
                push_branch(out, next);
            }
        }
        ObjectStage::MatchKey { pos, lo, hi } => {
            let (new_lo, new_hi) =
                narrow_sorted_prefix(properties, lo, hi, pos, b, |p| p.key_json.as_slice());
            if new_lo >= new_hi {
                return;
            }
            let has_unemitted = (new_lo..new_hi).any(|i| !emitted.get(i));
            if !has_unemitted {
                return;
            }
            let new_pos = pos + 1;
            let mut next = branch.clone();
            if properties[new_lo].key_json.len() == new_pos {
                // Closing quote matched: unique property found.
                let mut next_emitted = emitted.clone();
                next_emitted.set(new_lo);
                *next.stack.last_mut().unwrap() = Frame::Object {
                    schema_id,
                    emitted: next_emitted,
                    stage: ObjectStage::ExpectColon { prop_idx: new_lo },
                };
            } else {
                *next.stack.last_mut().unwrap() = Frame::Object {
                    schema_id,
                    emitted: emitted.clone(),
                    stage: ObjectStage::MatchKey {
                        pos: new_pos,
                        lo: new_lo,
                        hi: new_hi,
                    },
                };
            }
            push_branch(out, next);
        }
        ObjectStage::ExpectColon { prop_idx } => {
            if is_json_ws(b) {
                push_branch(out, branch.clone());
                return;
            }
            if b == b':' {
                let prop_schema = properties[prop_idx].schema;
                let mut next = branch.clone();
                *next.stack.last_mut().unwrap() = Frame::Object {
                    schema_id,
                    emitted: emitted.clone(),
                    stage: ObjectStage::AfterValue,
                };
                next.stack.push(Frame::ExpectValue(prop_schema));
                push_branch(out, next);
            }
        }
        ObjectStage::AfterValue => {
            if is_json_ws(b) {
                push_branch(out, branch.clone());
                return;
            }
            if b == b'}' && emitted.contains_all(required_mask) {
                let mut next = branch.clone();
                next.stack.pop();
                push_branch(out, next);
            } else if b == b',' && emitted.count_ones() < properties.len() {
                let mut next = branch.clone();
                *next.stack.last_mut().unwrap() = Frame::Object {
                    schema_id,
                    emitted: emitted.clone(),
                    stage: ObjectStage::ExpectNextKey,
                };
                push_branch(out, next);
            }
        }
        ObjectStage::ExpectNextKey => {
            if is_json_ws(b) {
                push_branch(out, branch.clone());
                return;
            }
            if b == b'"' && emitted.count_ones() < properties.len() {
                let mut next = branch.clone();
                *next.stack.last_mut().unwrap() = Frame::Object {
                    schema_id,
                    emitted: emitted.clone(),
                    stage: ObjectStage::MatchKey {
                        pos: 1,
                        lo: 0,
                        hi: properties.len(),
                    },
                };
                push_branch(out, next);
            }
        }
    }
}

fn step_free_object(
    schema: &CompiledSchema,
    branch: &Branch,
    stage: FreeObjectStage,
    b: u8,
    out: &mut Vec<Branch>,
) {
    match stage {
        FreeObjectStage::OpenBrace => {
            if b == b'{' {
                let mut next = branch.clone();
                *next.stack.last_mut().unwrap() = Frame::FreeObject {
                    stage: FreeObjectStage::AfterOpenBrace,
                };
                push_branch(out, next);
            }
        }
        FreeObjectStage::AfterOpenBrace => {
            if is_json_ws(b) {
                push_branch(out, branch.clone());
                return;
            }
            if b == b'}' {
                let mut next = branch.clone();
                next.stack.pop();
                push_branch(out, next);
            } else if b == b'"' {
                let mut next = branch.clone();
                *next.stack.last_mut().unwrap() = Frame::FreeObject {
                    stage: FreeObjectStage::ExpectColon,
                };
                next.stack.push(Frame::String {
                    stage: StringStage::Body {
                        utf8_remaining: 0,
                        utf8_min_next: 0x80,
                        utf8_max_next: 0xBF,
                    },
                    min_len: 0,
                    max_len: None,
                    chars: 0,
                });
                push_branch(out, next);
            }
        }
        FreeObjectStage::ExpectColon => {
            if is_json_ws(b) {
                push_branch(out, branch.clone());
                return;
            }
            if b == b':' {
                let mut next = branch.clone();
                *next.stack.last_mut().unwrap() = Frame::FreeObject {
                    stage: FreeObjectStage::AfterValue,
                };
                next.stack.push(Frame::ExpectValue(schema.any_id));
                push_branch(out, next);
            }
        }
        FreeObjectStage::AfterValue => {
            if is_json_ws(b) {
                push_branch(out, branch.clone());
                return;
            }
            if b == b'}' {
                let mut next = branch.clone();
                next.stack.pop();
                push_branch(out, next);
            } else if b == b',' {
                let mut next = branch.clone();
                *next.stack.last_mut().unwrap() = Frame::FreeObject {
                    stage: FreeObjectStage::ExpectNextKey,
                };
                push_branch(out, next);
            }
        }
        FreeObjectStage::ExpectNextKey => {
            if is_json_ws(b) {
                push_branch(out, branch.clone());
                return;
            }
            if b == b'"' {
                let mut next = branch.clone();
                *next.stack.last_mut().unwrap() = Frame::FreeObject {
                    stage: FreeObjectStage::ExpectColon,
                };
                next.stack.push(Frame::String {
                    stage: StringStage::Body {
                        utf8_remaining: 0,
                        utf8_min_next: 0x80,
                        utf8_max_next: 0xBF,
                    },
                    min_len: 0,
                    max_len: None,
                    chars: 0,
                });
                push_branch(out, next);
            }
        }
    }
}

#[allow(clippy::too_many_lines)]
fn step_tool_call_array(
    schema: &CompiledSchema,
    branch: &Branch,
    schema_id: SchemaId,
    stage: ToolCallArrayStage,
    b: u8,
    out: &mut Vec<Branch>,
) {
    const NAME_KEY: &[u8] = b"\"name\"";
    const ARGS_KEY: &[u8] = b"\"arguments\"";

    let SchemaNode::ToolCallArray {
        tools,
        min_calls,
        max_calls,
    } = &schema.nodes[schema_id]
    else {
        return;
    };

    match stage {
        ToolCallArrayStage::OpenBracket => {
            if b == b'[' {
                let mut next = branch.clone();
                *next.stack.last_mut().unwrap() = Frame::ToolCallArray {
                    schema_id,
                    stage: ToolCallArrayStage::AfterOpenBracket,
                };
                push_branch(out, next);
            }
        }
        ToolCallArrayStage::AfterOpenBracket => {
            if is_json_ws(b) {
                push_branch(out, branch.clone());
                return;
            }
            if b == b']' && branch.tool_calls_emitted >= *min_calls {
                let mut next = branch.clone();
                next.stack.pop();
                push_branch(out, next);
            } else if b == b'{' && !tools.is_empty() && branch.tool_calls_emitted < *max_calls {
                let mut next = branch.clone();
                *next.stack.last_mut().unwrap() = Frame::ToolCallArray {
                    schema_id,
                    stage: ToolCallArrayStage::ExpectNameKey { pos: 0 },
                };
                push_branch(out, next);
            }
        }
        ToolCallArrayStage::ExpectNameKey { pos } => {
            if pos == 0 && is_json_ws(b) {
                push_branch(out, branch.clone());
                return;
            }
            if NAME_KEY.get(pos) == Some(&b) {
                let mut next = branch.clone();
                let next_stage = if pos + 1 == NAME_KEY.len() {
                    ToolCallArrayStage::ExpectNameColon
                } else {
                    ToolCallArrayStage::ExpectNameKey { pos: pos + 1 }
                };
                *next.stack.last_mut().unwrap() = Frame::ToolCallArray {
                    schema_id,
                    stage: next_stage,
                };
                push_branch(out, next);
            }
        }
        ToolCallArrayStage::ExpectNameColon => {
            if is_json_ws(b) {
                push_branch(out, branch.clone());
                return;
            }
            if b == b':' {
                let mut next = branch.clone();
                *next.stack.last_mut().unwrap() = Frame::ToolCallArray {
                    schema_id,
                    stage: ToolCallArrayStage::MatchToolName {
                        started: false,
                        lo: 0,
                        hi: tools.len(),
                        pos: 0,
                    },
                };
                push_branch(out, next);
            }
        }
        ToolCallArrayStage::MatchToolName {
            started,
            lo,
            hi,
            pos,
        } => {
            if !started && is_json_ws(b) {
                push_branch(out, branch.clone());
                return;
            }
            let (new_lo, new_hi) =
                narrow_sorted_prefix(tools, lo, hi, pos, b, |t| t.name_json.as_slice());
            if new_lo >= new_hi {
                return;
            }
            let new_pos = pos + 1;
            let mut next = branch.clone();
            let next_stage = if tools[new_lo].name_json.len() == new_pos {
                ToolCallArrayStage::ExpectArgsComma { tool_idx: new_lo }
            } else {
                ToolCallArrayStage::MatchToolName {
                    started: true,
                    lo: new_lo,
                    hi: new_hi,
                    pos: new_pos,
                }
            };
            *next.stack.last_mut().unwrap() = Frame::ToolCallArray {
                schema_id,
                stage: next_stage,
            };
            push_branch(out, next);
        }
        ToolCallArrayStage::ExpectArgsComma { tool_idx } => {
            if is_json_ws(b) {
                push_branch(out, branch.clone());
                return;
            }
            if b == b',' {
                let mut next = branch.clone();
                *next.stack.last_mut().unwrap() = Frame::ToolCallArray {
                    schema_id,
                    stage: ToolCallArrayStage::ExpectArgsKey { tool_idx, pos: 0 },
                };
                push_branch(out, next);
            }
        }
        ToolCallArrayStage::ExpectArgsKey { tool_idx, pos } => {
            if pos == 0 && is_json_ws(b) {
                push_branch(out, branch.clone());
                return;
            }
            if ARGS_KEY.get(pos) == Some(&b) {
                let mut next = branch.clone();
                let next_stage = if pos + 1 == ARGS_KEY.len() {
                    ToolCallArrayStage::ExpectArgsColon { tool_idx }
                } else {
                    ToolCallArrayStage::ExpectArgsKey {
                        tool_idx,
                        pos: pos + 1,
                    }
                };
                *next.stack.last_mut().unwrap() = Frame::ToolCallArray {
                    schema_id,
                    stage: next_stage,
                };
                push_branch(out, next);
            }
        }
        ToolCallArrayStage::ExpectArgsColon { tool_idx } => {
            if is_json_ws(b) {
                push_branch(out, branch.clone());
                return;
            }
            if b == b':' {
                let args_schema = tools[tool_idx].args_schema;
                let mut next = branch.clone();
                *next.stack.last_mut().unwrap() = Frame::ToolCallArray {
                    schema_id,
                    stage: ToolCallArrayStage::ExpectCallClose,
                };
                next.stack.push(Frame::ExpectValue(args_schema));
                push_branch(out, next);
            }
        }
        ToolCallArrayStage::ExpectCallClose => {
            if is_json_ws(b) {
                push_branch(out, branch.clone());
                return;
            }
            if b == b'}' {
                let mut next = branch.clone();
                next.tool_calls_emitted = next.tool_calls_emitted.saturating_add(1);
                *next.stack.last_mut().unwrap() = Frame::ToolCallArray {
                    schema_id,
                    stage: ToolCallArrayStage::AfterCallClose,
                };
                push_branch(out, next);
            }
        }
        ToolCallArrayStage::AfterCallClose => {
            if is_json_ws(b) {
                push_branch(out, branch.clone());
                return;
            }
            if b == b']' && branch.tool_calls_emitted >= *min_calls {
                let mut next = branch.clone();
                next.stack.pop();
                push_branch(out, next);
            } else if b == b',' && branch.tool_calls_emitted < *max_calls {
                let mut next = branch.clone();
                *next.stack.last_mut().unwrap() = Frame::ToolCallArray {
                    schema_id,
                    stage: ToolCallArrayStage::ExpectNextCallOpen,
                };
                push_branch(out, next);
            }
        }
        ToolCallArrayStage::ExpectNextCallOpen => {
            if is_json_ws(b) {
                push_branch(out, branch.clone());
                return;
            }
            if b == b'{' {
                let mut next = branch.clone();
                *next.stack.last_mut().unwrap() = Frame::ToolCallArray {
                    schema_id,
                    stage: ToolCallArrayStage::ExpectNameKey { pos: 0 },
                };
                push_branch(out, next);
            }
        }
    }
}

#[derive(Debug, Clone)]
enum VocabToken {
    Disallowed,
    ToolCallClose,
    Bytes(Vec<u8>),
}

/// Pre-indexed vocabulary mask combining a [`NeedleTokenizer`] with a [`ToolCallGrammar`]
/// for fast per-step logit masking inside `<tool_call>...</tool_call>`.
#[derive(Debug, Clone)]
pub struct TokenGrammarMask {
    grammar: ToolCallGrammar,
    vocab: Vec<VocabToken>,
    /// Token IDs bucketed by their first decoded byte for O(1) first-byte pre-filtering.
    tokens_by_first_byte: Box<[Vec<u32>; 256]>,
    /// Tokens whose decoded bytes are valid UTF-8 with no `"`, `\`, or control chars (`< 0x20`).
    /// Always valid in O(1) when inside an unconstrained JSON string body.
    plain_string_safe_tokens: Vec<u32>,
    /// All byte-producing tokens that are NOT in `plain_string_safe_tokens`.
    non_plain_string_tokens: Vec<u32>,
}

impl TokenGrammarMask {
    /// Builds a token-level grammar mask for `tokenizer` and `grammar`.
    #[must_use]
    pub fn new(tokenizer: &NeedleTokenizer, grammar: ToolCallGrammar) -> Self {
        let vocab_size = tokenizer.vocab_size();
        let mut vocab = Vec::with_capacity(vocab_size);
        let mut tokens_by_first_byte: Box<[Vec<u32>; 256]> =
            Box::new(std::array::from_fn(|_| Vec::new()));
        let mut plain_string_safe_tokens = Vec::with_capacity(vocab_size);
        let mut non_plain_string_tokens = Vec::new();

        for id in 0..vocab_size {
            let id_u32 = id as u32;
            if id_u32 == TOOL_CALL_CLOSE_ID {
                vocab.push(VocabToken::ToolCallClose);
                continue;
            }
            let Some(piece) = tokenizer.piece(id_u32) else {
                vocab.push(VocabToken::Disallowed);
                continue;
            };
            let bytes = match piece.piece_type {
                PieceType::Control | PieceType::Unknown | PieceType::UserDefined => {
                    vocab.push(VocabToken::Disallowed);
                    continue;
                }
                PieceType::Byte => {
                    let Some(b) = piece.byte_val else {
                        vocab.push(VocabToken::Disallowed);
                        continue;
                    };
                    vec![b]
                }
                PieceType::Normal => piece.surface.replace('\u{2581}', " ").into_bytes(),
            };

            if bytes.is_empty() {
                vocab.push(VocabToken::Disallowed);
                continue;
            }

            tokens_by_first_byte[bytes[0] as usize].push(id_u32);

            let is_plain_safe = std::str::from_utf8(&bytes).is_ok()
                && !bytes.iter().any(|&b| b == b'"' || b == b'\\' || b < 0x20);
            if is_plain_safe {
                plain_string_safe_tokens.push(id_u32);
            } else {
                non_plain_string_tokens.push(id_u32);
            }

            vocab.push(VocabToken::Bytes(bytes));
        }

        Self {
            grammar,
            vocab,
            tokens_by_first_byte,
            plain_string_safe_tokens,
            non_plain_string_tokens,
        }
    }

    /// Returns a reference to the underlying compiled [`ToolCallGrammar`].
    #[inline]
    #[must_use]
    pub const fn grammar(&self) -> &ToolCallGrammar {
        &self.grammar
    }

    /// Populates `allowed[0..n]` (where `n = out_vocab.min(self.vocab.len())`) with `true` for
    /// every token accepted by `state`, returning `(allowed_count, first_allowed)`.
    fn populate_allowed_mask(
        &self,
        state: &GrammarState,
        out_vocab: usize,
        allowed: &mut Vec<bool>,
    ) -> (usize, u32) {
        let n = out_vocab.min(self.vocab.len());
        allowed.clear();
        allowed.resize(n, false);

        let mut count = 0usize;
        let mut first = 0u32;
        let mut mark = |idx: usize| {
            if !allowed[idx] {
                allowed[idx] = true;
                if count == 0 {
                    first = idx as u32;
                }
                count += 1;
            }
        };

        if state.is_complete() && (TOOL_CALL_CLOSE_ID as usize) < n {
            mark(TOOL_CALL_CLOSE_ID as usize);
        }

        if state.is_unconstrained_string_body() {
            for &tid in &self.plain_string_safe_tokens {
                let idx = tid as usize;
                if idx < n {
                    mark(idx);
                }
            }
            for &tid in &self.non_plain_string_tokens {
                let idx = tid as usize;
                if idx < n {
                    if let VocabToken::Bytes(bytes) = &self.vocab[idx] {
                        if state.can_accept_bytes(bytes) {
                            mark(idx);
                        }
                    }
                }
            }
        } else {
            let mut scratch = Vec::with_capacity(state.branches.len().max(2));
            for b in 0u8..=255 {
                let bucket = &self.tokens_by_first_byte[b as usize];
                if bucket.is_empty() {
                    continue;
                }
                scratch.clear();
                let mut byte_allowed = false;
                for branch in &state.branches {
                    step_branch(&state.schema, branch, b, &mut scratch);
                    if !scratch.is_empty() {
                        byte_allowed = true;
                        break;
                    }
                }
                if !byte_allowed {
                    continue;
                }
                for &tid in bucket {
                    let idx = tid as usize;
                    if idx >= n {
                        continue;
                    }
                    if let VocabToken::Bytes(bytes) = &self.vocab[idx] {
                        if bytes.len() == 1 || state.can_accept_bytes(bytes) {
                            mark(idx);
                        }
                    }
                }
            }
        }

        (count, first)
    }

    /// Populates `allowed` for `state` in a single pass and returns the deterministically forced
    /// token ID if one exists:
    ///
    /// - Returns `Some(TOOL_CALL_CLOSE_ID)` immediately when `state.is_root_complete()` and
    ///   `TOOL_CALL_CLOSE_ID < out_vocab.min(vocab_size)` (without touching `allowed`).
    /// - Otherwise populates `allowed[0..n]` and returns `Some(tid)` iff `allowed` has popcount
    ///   == 1; when `None` is returned, `allowed` is ready to mask model logits with zero re-scan.
    pub(crate) fn fill_allowed_mask(
        &self,
        state: &GrammarState,
        out_vocab: usize,
        allowed: &mut Vec<bool>,
    ) -> Option<u32> {
        let n = out_vocab.min(self.vocab.len());
        if state.is_root_complete() {
            return ((TOOL_CALL_CLOSE_ID as usize) < n).then_some(TOOL_CALL_CLOSE_ID);
        }
        let (count, first) = self.populate_allowed_mask(state, out_vocab, allowed);
        (count == 1).then_some(first)
    }

    /// Returns the highest-logit allowed token whose decoded bytes begin with `first_byte`.
    ///
    /// Used by the grammar-aware repetition loop guard to close runaway JSON strings (`b'"'`) or
    /// arrays/objects (`b']'`, `b'}'`) cleanly while staying 100% schema-valid.
    pub(crate) fn best_allowed_token_with_first_byte(
        &self,
        logits: &[f32],
        allowed: &[bool],
        first_byte: u8,
    ) -> Option<u32> {
        let n = logits.len().min(allowed.len());
        let mut best: Option<(u32, f32)> = None;
        for &tid in &self.tokens_by_first_byte[first_byte as usize] {
            let idx = tid as usize;
            if idx < n && allowed[idx] {
                let v = logits[idx];
                if best.is_none_or(|(_, bv)| v > bv) {
                    best = Some((tid, v));
                }
            }
        }
        best.map(|(tid, _)| tid)
    }

    /// Masks `logits` in-place by setting all tokens disallowed in `state` to `f32::NEG_INFINITY`.
    ///
    /// Allows [`TOOL_CALL_CLOSE_ID`] (`11`) if and only if `state.is_complete()`.
    pub fn mask_logits(&self, state: &GrammarState, logits: &mut [f32]) {
        let mut allowed = Vec::new();
        self.populate_allowed_mask(state, logits.len(), &mut allowed);
        let n = allowed.len();
        for (i, logit) in logits.iter_mut().enumerate() {
            if i >= n || !allowed[i] {
                *logit = f32::NEG_INFINITY;
            }
        }
    }

    /// Returns the deterministically forced next token ID `< out_vocab` for `state`, if any.
    ///
    /// - Returns `Some(TOOL_CALL_CLOSE_ID)` once `state.is_root_complete()` and
    ///   `TOOL_CALL_CLOSE_ID < out_vocab`, since only optional trailing JSON whitespace and
    ///   `</tool_call>` remain after the root JSON array closes.
    /// - Otherwise, returns `Some(tid)` if and only if `tid` is the unique token in
    ///   `0..out_vocab.min(vocab_size)` accepted by `state` (allowed-set popcount == 1).
    /// - Returns `None` if zero or multiple tokens are allowed.
    #[must_use]
    pub fn peek_forced_token(&self, state: &GrammarState, out_vocab: usize) -> Option<u32> {
        let n = out_vocab.min(self.vocab.len());
        if state.is_root_complete() {
            return ((TOOL_CALL_CLOSE_ID as usize) < n).then_some(TOOL_CALL_CLOSE_ID);
        }

        let mut forced: Option<u32> = None;
        if state.is_complete() && (TOOL_CALL_CLOSE_ID as usize) < n {
            forced = Some(TOOL_CALL_CLOSE_ID);
        }

        if state.is_unconstrained_string_body() {
            for &tid in &self.plain_string_safe_tokens {
                if (tid as usize) < n {
                    if forced.is_some() {
                        return None;
                    }
                    forced = Some(tid);
                }
            }
            for &tid in &self.non_plain_string_tokens {
                let idx = tid as usize;
                if idx < n {
                    if let VocabToken::Bytes(bytes) = &self.vocab[idx] {
                        if state.can_accept_bytes(bytes) {
                            if forced.is_some() {
                                return None;
                            }
                            forced = Some(tid);
                        }
                    }
                }
            }
            return forced;
        }

        let mut scratch = Vec::with_capacity(state.branches.len().max(2));
        for b in 0u8..=255 {
            let bucket = &self.tokens_by_first_byte[b as usize];
            if bucket.is_empty() {
                continue;
            }
            scratch.clear();
            let mut byte_allowed = false;
            for branch in &state.branches {
                step_branch(&state.schema, branch, b, &mut scratch);
                if !scratch.is_empty() {
                    byte_allowed = true;
                    break;
                }
            }
            if !byte_allowed {
                continue;
            }
            for &tid in bucket {
                let idx = tid as usize;
                if idx >= n {
                    continue;
                }
                if let VocabToken::Bytes(bytes) = &self.vocab[idx] {
                    if bytes.len() == 1 || state.can_accept_bytes(bytes) {
                        if forced.is_some() {
                            return None;
                        }
                        forced = Some(tid);
                    }
                }
            }
        }
        forced
    }

    /// Repeatedly drains deterministically forced tokens from `state` via
    /// [`Self::peek_forced_token`], advancing `state` in place until a non-forced state is
    /// reached, [`TOOL_CALL_CLOSE_ID`] is emitted, or `max_tokens` tokens have been drained.
    #[must_use]
    pub fn drain_forced_tokens(
        &self,
        state: &mut GrammarState,
        out_vocab: usize,
        max_tokens: usize,
    ) -> Vec<u32> {
        let mut drained = Vec::new();
        while drained.len() < max_tokens {
            let Some(tok) = self.peek_forced_token(state, out_vocab) else {
                break;
            };
            drained.push(tok);
            if tok == TOOL_CALL_CLOSE_ID {
                break;
            }
            let ok = self.advance_token(state, tok);
            debug_assert!(ok, "forced grammar token {tok} failed to advance state");
        }
        drained
    }

    /// Advances `state` by the decoded bytes of `token`.
    ///
    /// For [`TOOL_CALL_CLOSE_ID`] (`11`), returns `state.is_complete()` without mutating `state`.
    /// For any disallowed token, leaves `state` unchanged and returns `false`.
    pub fn advance_token(&self, state: &mut GrammarState, token: u32) -> bool {
        let Some(vtok) = self.vocab.get(token as usize) else {
            return false;
        };
        match vtok {
            VocabToken::Disallowed => false,
            VocabToken::ToolCallClose => state.is_complete(),
            VocabToken::Bytes(bytes) => state.advance_bytes(bytes),
        }
    }
}

/// Single candidate token scored before grammar masking at a decode step.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TokenCandidate {
    /// Vocabulary token ID (`0..8192`).
    pub token_id: u32,
    /// Human-readable rendered token piece.
    pub piece: String,
    /// Raw pre-mask softmax probability (`0.0..=1.0`).
    pub raw_prob: f32,
    /// Whether the active [`ToolCallGrammar`] mask permitted this token (`true` when unconstrained).
    pub allowed: bool,
}

/// Per-token X-Ray decode trace entry captured during opt-in traced generation.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TokenDecodeStep {
    /// Zero-based generated token step index.
    pub step: usize,
    /// Selected token ID emitted at this step.
    pub chosen_id: u32,
    /// Human-readable rendered piece for `chosen_id`.
    pub chosen_piece: String,
    /// Selected token probability (masked probability when grammar-constrained, raw otherwise,
    /// `1.0` for deterministically forced tokens).
    pub chosen_prob: f32,
    /// Active grammar FSM or generation stage label (e.g. `"think"`, `"tool_call:tool_name"`,
    /// `"value:enum"`, `"forced:tool_call_open"`).
    pub grammar_state: String,
    /// Number of vocabulary tokens permitted by the grammar mask at this step (`1` when forced,
    /// `out_vocab` when unconstrained).
    pub allowed_vocab_count: usize,
    /// Top-5 tokens by **raw pre-mask probability** (plus `chosen_id` if outside raw top-5),
    /// annotated with `allowed` so UIs can visually cross out grammar-forbidden logits.
    pub top_candidates: Vec<TokenCandidate>,
}

/// Result of opt-in traced constrained generation, including per-step decode traces and
/// separate suffix prefill vs autoregressive decode timings.
#[derive(Debug, Clone, PartialEq)]
pub struct TracedGenerateOutput {
    /// Standard [`GenerateOutput`] (tokens, stop token, `min_call_token_prob`).
    pub output: GenerateOutput,
    /// Per-token decode steps (1:1 with `output.tokens`).
    pub token_steps: Vec<TokenDecodeStep>,
    /// Elapsed milliseconds spent in suffix prompt prefill.
    pub prefill_ms: f64,
    /// Elapsed milliseconds spent in autoregressive decoding.
    pub decode_ms: f64,
}

/// Formats a single vocabulary token ID into a readable display string for X-Ray token chips.
#[must_use]
pub fn format_token_piece(tokenizer: &NeedleTokenizer, id: u32) -> String {
    match tokenizer.piece(id) {
        Some(p) => match p.piece_type {
            PieceType::Byte => match p.byte_val {
                Some(b'\n') => "\\n".to_owned(),
                Some(b'\r') => "\\r".to_owned(),
                Some(b'\t') => "\\t".to_owned(),
                Some(b) if b.is_ascii_graphic() || b == b' ' => (b as char).to_string(),
                Some(b) => format!("<0x{b:02X}>"),
                None => p.surface.clone(),
            },
            PieceType::Normal | PieceType::UserDefined => p.surface.replace('\u{2581}', " "),
            PieceType::Control | PieceType::Unknown => p.surface.clone(),
        },
        None => format!("<id:{id}>"),
    }
}

/// Builds a [`TokenDecodeStep`] from raw pre-mask `logits`, optional grammar `allowed` bitmask,
/// and the selected `chosen_id`.
#[must_use]
pub fn build_token_decode_step(
    tokenizer: &NeedleTokenizer,
    step: usize,
    logits: &[f32],
    allowed: Option<&[bool]>,
    chosen_id: u32,
    grammar_state: String,
) -> TokenDecodeStep {
    const TOP_K: usize = 5;

    let n = logits.len();
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_exp = 0.0f64;
    if max_val.is_finite() {
        for &v in logits {
            if v.is_finite() {
                sum_exp += f64::from(v - max_val).exp();
            }
        }
    }
    let raw_prob_of = |idx: usize| -> f32 {
        if idx >= n || !max_val.is_finite() || sum_exp <= 0.0 || !sum_exp.is_finite() {
            return 0.0;
        }
        let v = logits[idx];
        if !v.is_finite() {
            return 0.0;
        }
        ((f64::from(v - max_val).exp() / sum_exp) as f32).clamp(0.0, 1.0)
    };

    // Maintain a tiny sorted top-5 array by descending logit (O(vocab * 5), zero heap sort).
    let mut top: [(usize, f32); TOP_K] = [(usize::MAX, f32::NEG_INFINITY); TOP_K];
    let mut top_len = 0usize;
    for (idx, &v) in logits.iter().enumerate() {
        if top_len == TOP_K && v <= top[TOP_K - 1].1 {
            continue;
        }
        let insert_at = top[..top_len]
            .iter()
            .position(|&(_, tv)| v > tv)
            .unwrap_or(top_len);
        if insert_at < TOP_K {
            let shift_end = top_len.min(TOP_K - 1);
            for j in (insert_at..shift_end).rev() {
                top[j + 1] = top[j];
            }
            top[insert_at] = (idx, v);
            if top_len < TOP_K {
                top_len += 1;
            }
        }
    }

    let is_allowed =
        |idx: usize| -> bool { allowed.is_none_or(|mask| mask.get(idx).copied().unwrap_or(false)) };

    let allowed_vocab_count = match allowed {
        Some(mask) => mask.iter().take(n).filter(|&&b| b).count(),
        None => n,
    };

    let mut top_candidates = Vec::with_capacity(TOP_K + 1);
    let mut chosen_in_top = false;
    for &(idx, _) in &top[..top_len] {
        let tid = idx as u32;
        if tid == chosen_id {
            chosen_in_top = true;
        }
        top_candidates.push(TokenCandidate {
            token_id: tid,
            piece: format_token_piece(tokenizer, tid),
            raw_prob: raw_prob_of(idx),
            allowed: is_allowed(idx),
        });
    }

    let chosen_idx = chosen_id as usize;
    let chosen_piece = format_token_piece(tokenizer, chosen_id);
    if !chosen_in_top {
        top_candidates.push(TokenCandidate {
            token_id: chosen_id,
            piece: chosen_piece.clone(),
            raw_prob: raw_prob_of(chosen_idx),
            allowed: is_allowed(chosen_idx),
        });
    }

    let chosen_prob = match allowed {
        Some(mask) => {
            if allowed_vocab_count <= 1 {
                1.0
            } else {
                masked_token_prob(logits, mask, chosen_idx)
                    .unwrap_or_else(|| raw_prob_of(chosen_idx))
            }
        }
        None => raw_prob_of(chosen_idx),
    };

    TokenDecodeStep {
        step,
        chosen_id,
        chosen_piece,
        chosen_prob,
        grammar_state,
        allowed_vocab_count,
        top_candidates,
    }
}

fn build_forced_decode_step(
    tokenizer: &NeedleTokenizer,
    step: usize,
    chosen_id: u32,
    grammar_state: String,
) -> TokenDecodeStep {
    let piece = format_token_piece(tokenizer, chosen_id);
    TokenDecodeStep {
        step,
        chosen_id,
        chosen_piece: piece.clone(),
        chosen_prob: 1.0,
        grammar_state,
        allowed_vocab_count: 1,
        top_candidates: vec![TokenCandidate {
            token_id: chosen_id,
            piece,
            raw_prob: 1.0,
            allowed: true,
        }],
    }
}

/// Runs batched prompt prefill followed by grammar-constrained greedy decoding.
///
/// - Works on both cold (`cache.seq_len() == 0`) and prefix-cached (`cache.seq_len() > 0`)
///   [`KvCache`] instances.
/// - Forces `opts.forced_first_token` (default `Some(6)` = `<think>`) as the first generated token.
/// - When `grammar` is `Some(mask)`, activates byte-level JSON schema logit masking after
///   [`TOOL_CALL_OPEN_ID`] (`10`) until [`TOOL_CALL_CLOSE_ID`] (`11`).
pub fn generate_constrained(
    model: &NeedleModel,
    prompt_tokens: &[u32],
    opts: &GenerateOptions,
    grammar: Option<&TokenGrammarMask>,
    cache: &mut KvCache,
    ws: &mut DecoderWorkspace,
) -> Result<GenerateOutput> {
    generate_constrained_with_probe(model, prompt_tokens, opts, grammar, cache, None, ws)
}

/// Runs batched prompt prefill followed by grammar-constrained greedy decoding, optionally
/// updating a streaming [`ProbeAccumulator`] inline across suffix prefill and every decoded token.
pub fn generate_constrained_with_probe(
    model: &NeedleModel,
    prompt_tokens: &[u32],
    opts: &GenerateOptions,
    grammar: Option<&TokenGrammarMask>,
    cache: &mut KvCache,
    probe_acc: Option<&mut ProbeAccumulator>,
    ws: &mut DecoderWorkspace,
) -> Result<GenerateOutput> {
    let (output, _, _) = generate_constrained_inner(
        model,
        prompt_tokens,
        opts,
        grammar,
        cache,
        probe_acc,
        None,
        ws,
    )?;
    Ok(output)
}

/// Opt-in X-Ray traced variant of [`generate_constrained_with_probe`].
///
/// Records a [`TokenDecodeStep`] for every generated token (including raw pre-mask top-5 token
/// probabilities and grammar mask `allowed` flags) plus separate `prefill_ms` and `decode_ms`
/// timings. Standard [`generate_constrained_with_probe`] keeps zero trace overhead.
pub fn generate_constrained_with_trace(
    model: &NeedleModel,
    prompt_tokens: &[u32],
    opts: &GenerateOptions,
    grammar: Option<&TokenGrammarMask>,
    cache: &mut KvCache,
    probe_acc: Option<&mut ProbeAccumulator>,
    ws: &mut DecoderWorkspace,
) -> Result<TracedGenerateOutput> {
    let mut token_steps = Vec::with_capacity(opts.max_new_tokens.min(256));
    let (output, prefill_ms, decode_ms) = generate_constrained_inner(
        model,
        prompt_tokens,
        opts,
        grammar,
        cache,
        probe_acc,
        Some(&mut token_steps),
        ws,
    )?;
    Ok(TracedGenerateOutput {
        output,
        token_steps,
        prefill_ms,
        decode_ms,
    })
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn generate_constrained_inner(
    model: &NeedleModel,
    prompt_tokens: &[u32],
    opts: &GenerateOptions,
    grammar: Option<&TokenGrammarMask>,
    cache: &mut KvCache,
    mut probe_acc: Option<&mut ProbeAccumulator>,
    mut trace_steps: Option<&mut Vec<TokenDecodeStep>>,
    ws: &mut DecoderWorkspace,
) -> Result<(GenerateOutput, f64, f64)> {
    let active_layers = model.active_layers(opts.depth)?;

    if opts.max_new_tokens == 0 {
        let prefill_start = trace_steps.is_some().then(Instant::now);
        if !prompt_tokens.is_empty() {
            prefill_inner_with_probe(
                model,
                &active_layers,
                cache,
                prompt_tokens,
                false,
                probe_acc,
                ws,
            )?;
        }
        let prefill_ms = prefill_start.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
        return Ok((
            GenerateOutput {
                tokens: Vec::new(),
                stop_token: None,
                min_call_token_prob: None,
            },
            prefill_ms,
            0.0,
        ));
    }

    let out_vocab = model.out_vocab();
    let tokenizer = model.tokenizer();
    // Needle 3's wire format places a single `\n` token between `</think>` and `<tool_call>`
    // (`docs/NEEDLE_SPEC.md` §6). Look it up via the model's tokenizer so synthetic test
    // tokenizers without `\n` fall back directly to `TOOL_CALL_OPEN_ID`.
    let post_think_newline_id = {
        let encoded = tokenizer.encode("</think>\n<tool_call>");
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
    let mut generated = Vec::with_capacity(opts.max_new_tokens.min(256));
    let mut batch: Vec<u32> = Vec::with_capacity(16);
    let mut grammar_state: Option<GrammarState> = None;
    let mut masked_logits = Vec::with_capacity(out_vocab);
    let mut allowed_buf = Vec::with_capacity(out_vocab);
    let mut in_think = false;
    let mut think_tokens = 0usize;
    let mut post_think_force = PostThinkForce::None;
    let mut segment_start = 0usize;
    let mut in_unconstrained_string = false;
    let mut string_start = 0usize;
    let mut min_call_token_prob: Option<f32> = None;
    let mut pending_step: Option<TokenDecodeStep> = None;

    let select_token = |logits: &[f32],
                        g: Option<&TokenGrammarMask>,
                        st: Option<&GrammarState>,
                        in_think_now: bool,
                        think_count: usize,
                        post_think: PostThinkForce,
                        history: &[u32],
                        buf: &mut Vec<f32>|
     -> u32 {
        match post_think {
            PostThinkForce::EmitNewline(nl) => return nl,
            PostThinkForce::EmitToolCallOpen => return TOOL_CALL_OPEN_ID,
            PostThinkForce::None => {}
        }
        if in_think_now && opts.max_think_tokens.is_some_and(|cap| think_count >= cap) {
            return THINK_CLOSE_ID;
        }
        if let (Some(mask), Some(state)) = (g, st) {
            buf.clear();
            buf.extend_from_slice(logits);
            mask.mask_logits(state, buf);
            argmax(buf)
        } else if opts.think_repetition_penalty > 1.0 && !history.is_empty() {
            buf.clear();
            buf.extend_from_slice(logits);
            apply_think_repetition_penalty(
                buf,
                history,
                opts.think_repetition_penalty,
                &opts.stop_tokens,
            );
            argmax(buf)
        } else {
            argmax(logits)
        }
    };

    let update_state = |tok: u32,
                        gen_len: usize,
                        g: Option<&TokenGrammarMask>,
                        st: &mut Option<GrammarState>,
                        in_think_now: &mut bool,
                        think_count: &mut usize,
                        post_think: &mut PostThinkForce,
                        seg_start: &mut usize,
                        in_string: &mut bool,
                        str_start: &mut usize| {
        let prev_post_think = *post_think;
        *post_think = PostThinkForce::None;
        if tok == THINK_OPEN_ID && !*in_think_now {
            *in_think_now = true;
            *think_count = 0;
            *seg_start = gen_len;
        } else if tok == THINK_CLOSE_ID {
            *in_think_now = false;
            *seg_start = gen_len;
            if opts.force_tool_call_after_think && g.is_some() {
                *post_think = post_think_newline_id.map_or(
                    PostThinkForce::EmitToolCallOpen,
                    PostThinkForce::EmitNewline,
                );
            }
        } else if matches!(prev_post_think, PostThinkForce::EmitNewline(nl) if tok == nl) {
            *post_think = PostThinkForce::EmitToolCallOpen;
        } else if *in_think_now {
            *think_count += 1;
        }

        if tok == TOOL_CALL_OPEN_ID {
            *seg_start = gen_len;
            *in_string = false;
            *str_start = gen_len;
            if let Some(mask) = g {
                *st = Some(mask.grammar().initial_state());
            }
        } else if let (Some(mask), Some(state)) = (g, st.as_mut()) {
            if tok == TOOL_CALL_CLOSE_ID {
                *st = None;
                *seg_start = gen_len;
                *in_string = false;
                *str_start = gen_len;
            } else {
                let ok = mask.advance_token(state, tok);
                debug_assert!(ok, "grammar-selected token {tok} failed to advance state");
                let now_in_string = state.is_unconstrained_string_body();
                if now_in_string && !*in_string {
                    *str_start = gen_len;
                }
                *in_string = now_in_string;
            }
        }
    };

    let prefill_start = trace_steps.is_some().then(Instant::now);
    let mut next_token = if let Some(first) = opts.forced_first_token {
        if !prompt_tokens.is_empty() {
            prefill_inner_with_probe(
                model,
                &active_layers,
                cache,
                prompt_tokens,
                false,
                probe_acc.as_deref_mut(),
                ws,
            )?;
        } else if cache.seq_len() == 0 {
            return Err(NeedleError::EmptyPrompt);
        }
        if trace_steps.is_some() {
            let label = if first == THINK_OPEN_ID {
                "forced:think_open"
            } else {
                "forced:first_token"
            };
            pending_step = Some(build_forced_decode_step(
                tokenizer,
                0,
                first,
                label.to_owned(),
            ));
        }
        first
    } else {
        let logits = prefill_inner_with_probe(
            model,
            &active_layers,
            cache,
            prompt_tokens,
            true,
            probe_acc.as_deref_mut(),
            ws,
        )?
        .ok_or(NeedleError::EmptyPrompt)?;
        let chosen = select_token(
            logits,
            grammar,
            grammar_state.as_ref(),
            in_think,
            think_tokens,
            post_think_force,
            &generated,
            &mut masked_logits,
        );
        if trace_steps.is_some() {
            pending_step = Some(build_token_decode_step(
                tokenizer,
                0,
                logits,
                None,
                chosen,
                "free_text".to_owned(),
            ));
        }
        chosen
    };
    let prefill_ms = prefill_start.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
    let decode_start = trace_steps.is_some().then(Instant::now);
    let finish_timings = || -> (f64, f64) {
        let decode_ms = decode_start.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
        (prefill_ms, decode_ms)
    };

    loop {
        batch.clear();
        let mut cur = next_token;
        let mut allowed_mask_ready = false;
        loop {
            if opts.stop_tokens.contains(&cur) {
                if probe_acc.is_some() && !batch.is_empty() {
                    prefill_inner_with_probe(
                        model,
                        &active_layers,
                        cache,
                        &batch,
                        false,
                        probe_acc.as_deref_mut(),
                        ws,
                    )?;
                }
                let (p_ms, d_ms) = finish_timings();
                return Ok((
                    GenerateOutput {
                        tokens: generated,
                        stop_token: Some(cur),
                        min_call_token_prob,
                    },
                    p_ms,
                    d_ms,
                ));
            }
            let step_idx = generated.len();
            generated.push(cur);
            batch.push(cur);
            if let Some(steps) = trace_steps.as_deref_mut() {
                let mut step = pending_step.take().unwrap_or_else(|| {
                    build_forced_decode_step(tokenizer, step_idx, cur, "forced".to_owned())
                });
                step.step = step_idx;
                steps.push(step);
            }

            let closed_forced_tool_call =
                cur == TOOL_CALL_CLOSE_ID && opts.force_tool_call_after_think && grammar.is_some();
            update_state(
                cur,
                generated.len(),
                grammar,
                &mut grammar_state,
                &mut in_think,
                &mut think_tokens,
                &mut post_think_force,
                &mut segment_start,
                &mut in_unconstrained_string,
                &mut string_start,
            );
            if closed_forced_tool_call {
                if probe_acc.is_some() && !batch.is_empty() {
                    prefill_inner_with_probe(
                        model,
                        &active_layers,
                        cache,
                        &batch,
                        false,
                        probe_acc.as_deref_mut(),
                        ws,
                    )?;
                }
                let (p_ms, d_ms) = finish_timings();
                return Ok((
                    GenerateOutput {
                        tokens: generated,
                        stop_token: Some(TOOL_CALL_CLOSE_ID),
                        min_call_token_prob,
                    },
                    p_ms,
                    d_ms,
                ));
            }
            if generated.len() >= opts.max_new_tokens {
                if probe_acc.is_some() && !batch.is_empty() {
                    prefill_inner_with_probe(
                        model,
                        &active_layers,
                        cache,
                        &batch,
                        false,
                        probe_acc.as_deref_mut(),
                        ws,
                    )?;
                }
                let (p_ms, d_ms) = finish_timings();
                return Ok((
                    GenerateOutput {
                        tokens: generated,
                        stop_token: None,
                        min_call_token_prob,
                    },
                    p_ms,
                    d_ms,
                ));
            }
            if !in_think
                && grammar_state.is_none()
                && post_think_force == PostThinkForce::None
                && opts.guard_repetition_loops
                && is_unconstrained_loop(&generated[segment_start..])
            {
                if probe_acc.is_some() && !batch.is_empty() {
                    prefill_inner_with_probe(
                        model,
                        &active_layers,
                        cache,
                        &batch,
                        false,
                        probe_acc.as_deref_mut(),
                        ws,
                    )?;
                }
                let (p_ms, d_ms) = finish_timings();
                return Ok((
                    GenerateOutput {
                        tokens: generated,
                        stop_token: opts.stop_tokens.first().copied(),
                        min_call_token_prob,
                    },
                    p_ms,
                    d_ms,
                ));
            }

            if let Some(forced) = next_forced_token(
                opts,
                grammar,
                grammar_state.as_ref(),
                in_think,
                think_tokens,
                post_think_force,
                &generated[segment_start..],
                out_vocab,
                &mut allowed_buf,
                &mut allowed_mask_ready,
            ) {
                if trace_steps.is_some() {
                    let label = match post_think_force {
                        PostThinkForce::EmitNewline(_) => "forced:post_think_newline".to_owned(),
                        PostThinkForce::EmitToolCallOpen => "forced:tool_call_open".to_owned(),
                        PostThinkForce::None => {
                            if in_think && forced == THINK_CLOSE_ID {
                                "forced:think_close".to_owned()
                            } else if let Some(st) = grammar_state.as_ref() {
                                format!("{} (forced)", st.state_label())
                            } else {
                                "forced".to_owned()
                            }
                        }
                    };
                    pending_step = Some(build_forced_decode_step(
                        tokenizer,
                        generated.len(),
                        forced,
                        label,
                    ));
                }
                cur = forced;
            } else {
                break;
            }
        }

        let logits = prefill_inner_with_probe(
            model,
            &active_layers,
            cache,
            &batch,
            true,
            probe_acc.as_deref_mut(),
            ws,
        )?
        .ok_or(NeedleError::EmptyPrompt)?;
        next_token = if allowed_mask_ready {
            let chosen = select_grammar_token(
                logits,
                &allowed_buf,
                opts,
                grammar,
                grammar_state.as_ref(),
                &generated[segment_start..],
                &generated[string_start..],
            );
            if grammar_state.is_some() {
                if let Some(p) = masked_token_prob(logits, &allowed_buf, chosen as usize) {
                    min_call_token_prob = Some(min_call_token_prob.map_or(p, |cur| cur.min(p)));
                }
            }
            if trace_steps.is_some() {
                let label = grammar_state
                    .as_ref()
                    .map_or_else(|| "tool_call".to_owned(), GrammarState::state_label);
                pending_step = Some(build_token_decode_step(
                    tokenizer,
                    generated.len(),
                    logits,
                    Some(&allowed_buf),
                    chosen,
                    label,
                ));
            }
            chosen
        } else {
            let chosen = select_token(
                logits,
                grammar,
                grammar_state.as_ref(),
                in_think,
                think_tokens,
                post_think_force,
                &generated,
                &mut masked_logits,
            );
            if trace_steps.is_some() {
                let label = if let Some(st) = grammar_state.as_ref() {
                    st.state_label()
                } else if in_think {
                    "think".to_owned()
                } else {
                    "free_text".to_owned()
                };
                pending_step = Some(build_token_decode_step(
                    tokenizer,
                    generated.len(),
                    logits,
                    None,
                    chosen,
                    label,
                ));
            }
            chosen
        };
    }
}

/// Deterministic post-`</think>` transition state when `force_tool_call_after_think` is active.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PostThinkForce {
    None,
    EmitNewline(u32),
    EmitToolCallOpen,
}

/// Returns the next deterministically forced token ID (if any) without consulting model logits.
///
/// When a grammar state is active and not forced, populates `allowed_buf` in a single pass and
/// sets `*allowed_mask_ready = true` so the caller can mask logits without re-scanning the grammar.
#[allow(clippy::too_many_arguments)]
#[inline]
fn next_forced_token(
    opts: &GenerateOptions,
    grammar: Option<&TokenGrammarMask>,
    grammar_state: Option<&GrammarState>,
    in_think: bool,
    think_tokens: usize,
    post_think_force: PostThinkForce,
    segment: &[u32],
    out_vocab: usize,
    allowed_buf: &mut Vec<bool>,
    allowed_mask_ready: &mut bool,
) -> Option<u32> {
    *allowed_mask_ready = false;
    match post_think_force {
        PostThinkForce::EmitNewline(nl) => return Some(nl),
        PostThinkForce::EmitToolCallOpen => return Some(TOOL_CALL_OPEN_ID),
        PostThinkForce::None => {}
    }
    if in_think
        && (opts.max_think_tokens.is_some_and(|cap| think_tokens >= cap)
            || (opts.guard_repetition_loops && is_unconstrained_loop(segment)))
    {
        return Some(THINK_CLOSE_ID);
    }
    if let (Some(mask), Some(state)) = (grammar, grammar_state) {
        let forced = mask.fill_allowed_mask(state, out_vocab, allowed_buf);
        if forced.is_none() {
            *allowed_mask_ready = true;
        }
        return forced;
    }
    None
}

/// Selects the next grammar-constrained token from `logits` and `allowed`, breaking runaway
/// repetition loops inside JSON string literals (`"BedroomLamp2/BedroomLamp2/..."`) or repeated
/// tool-call arrays while staying 100% schema-valid.
#[inline]
fn select_grammar_token(
    logits: &[f32],
    allowed: &[bool],
    opts: &GenerateOptions,
    grammar: Option<&TokenGrammarMask>,
    grammar_state: Option<&GrammarState>,
    tool_call_segment: &[u32],
    string_segment: &[u32],
) -> u32 {
    if opts.guard_repetition_loops {
        if let (Some(mask), Some(state)) = (grammar, grammar_state) {
            if state.is_unconstrained_string_body() {
                if detect_repeating_tail(string_segment, 3, 24).is_some()
                    || detect_ngram_loop(string_segment, 4, 4, 64)
                {
                    if let Some(close_quote) =
                        mask.best_allowed_token_with_first_byte(logits, allowed, b'"')
                    {
                        return close_quote;
                    }
                }
            } else if let Some(period) = detect_repeating_tail(tool_call_segment, 3, 48) {
                let close_idx = TOOL_CALL_CLOSE_ID as usize;
                if close_idx < allowed.len() && allowed[close_idx] {
                    return TOOL_CALL_CLOSE_ID;
                }
                if let Some(close_arr) =
                    mask.best_allowed_token_with_first_byte(logits, allowed, b']')
                {
                    return close_arr;
                }
                if let Some(close_obj) =
                    mask.best_allowed_token_with_first_byte(logits, allowed, b'}')
                {
                    return close_obj;
                }
                // Break mid-cycle repetition by avoiding the exact token that would repeat the
                // cycle, provided at least one alternative token is allowed by the grammar.
                let avoid_tok = tool_call_segment[tool_call_segment.len() - period];
                if let Some(alt) = argmax_masked_excluding(logits, allowed, avoid_tok) {
                    return alt;
                }
            }
        }
    }
    argmax_masked(logits, allowed)
}

/// Returns the highest-logit allowed token ID other than `excluded`, if any exists.
#[inline]
fn argmax_masked_excluding(logits: &[f32], allowed: &[bool], excluded: u32) -> Option<u32> {
    let mut best: Option<(u32, f32)> = None;
    let n = logits.len().min(allowed.len());
    for i in 0..n {
        if allowed[i] && (i as u32) != excluded {
            let v = logits[i];
            if best.is_none_or(|(_, bv)| v > bv) {
                best = Some((i as u32, v));
            }
        }
    }
    best.map(|(idx, _)| idx)
}

/// Computes the masked softmax probability of `chosen` restricted strictly to `allowed[i] == true`.
///
/// Returns `None` if fewer than 2 tokens are allowed or `chosen` is not allowed.
#[inline]
fn masked_token_prob(logits: &[f32], allowed: &[bool], chosen: usize) -> Option<f32> {
    let n = logits.len().min(allowed.len());
    if chosen >= n || !allowed[chosen] {
        return None;
    }
    let mut allowed_count = 0usize;
    let mut max_val = f32::NEG_INFINITY;
    for i in 0..n {
        if allowed[i] {
            allowed_count += 1;
            if logits[i] > max_val {
                max_val = logits[i];
            }
        }
    }
    if allowed_count <= 1 || !max_val.is_finite() {
        return None;
    }
    let mut sum = 0.0f64;
    for i in 0..n {
        if allowed[i] {
            sum += f64::from(logits[i] - max_val).exp();
        }
    }
    if sum <= 0.0 || !sum.is_finite() {
        return None;
    }
    let p = (f64::from(logits[chosen] - max_val).exp() / sum) as f32;
    Some(p.clamp(0.0, 1.0))
}

/// Returns the token ID with the largest logit among indices where `allowed[i]` is `true`
/// (ties broken to the lowest ID, matching `mask_logits` + `argmax`).
#[inline]
fn argmax_masked(logits: &[f32], allowed: &[bool]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    let n = logits.len().min(allowed.len());
    for i in 0..n {
        if allowed[i] {
            let v = logits[i];
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
    }
    best_idx as u32
}

/// Applies a mild repetition penalty to recently generated tokens while inside `<think>...</think>`
/// (never penalizing `</think>`, `<tool_call>`, or stop tokens) to break greedy repetition loops
/// at reduced ladder depths (`L < 20`).
fn apply_think_repetition_penalty(
    logits: &mut [f32],
    history: &[u32],
    penalty: f32,
    stop_tokens: &[u32],
) {
    const WINDOW: usize = 64;
    let start = history.len().saturating_sub(WINDOW);
    let mut seen = [0u32; WINDOW];
    let mut seen_len = 0usize;

    for &tok in &history[start..] {
        if tok == THINK_OPEN_ID
            || tok == THINK_CLOSE_ID
            || tok == TOOL_CALL_OPEN_ID
            || tok == TOOL_CALL_CLOSE_ID
            || stop_tokens.contains(&tok)
        {
            continue;
        }
        if seen[..seen_len].contains(&tok) {
            continue;
        }
        if seen_len < WINDOW {
            seen[seen_len] = tok;
            seen_len += 1;
        }
        let idx = tok as usize;
        if let Some(val) = logits.get_mut(idx) {
            if *val > 0.0 {
                *val /= penalty;
            } else {
                *val *= penalty;
            }
        }
    }
}

#[cfg(test)]
mod loop_guard_tests {
    use serde_json::json;

    use super::*;
    use crate::tokenizer::{BOS_ID, EOS_ID, NeedleTokenizer, PAD_ID, UNK_ID};

    fn build_minimal_tokenizer(extra: &[&str]) -> NeedleTokenizer {
        let mut pieces: Vec<(f32, u8, String)> = vec![
            (0.0, 2, "<pad>".to_owned()),
            (0.0, 2, "</s>".to_owned()),
            (0.0, 2, "<s>".to_owned()),
            (0.0, 1, "<unk>".to_owned()),
        ];
        for surf in [
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "<tools>",
            "</tools>",
            "<tool_call>",
            "</tool_call>",
            "<tool_result>",
            "</tool_result>",
            "<context>",
            "</context>",
        ] {
            pieces.push((0.0, 3, surf.to_owned()));
        }
        // Single-byte tokens for all ASCII/UTF-8 bytes so any JSON punctuation is representable.
        for b in 0u8..=255 {
            pieces.push((0.0, 4, format!("<0x{b:02X}>")));
        }
        for s in extra {
            pieces.push((-0.5, 0, (*s).to_owned()));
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
        NeedleTokenizer::from_bytes(&blob).expect("valid needle tokenizer")
    }

    #[test]
    fn select_grammar_token_closes_runaway_json_string_loop() {
        let tok = build_minimal_tokenizer(&["BedroomLamp2", "broadcast", "message"]);
        let tools = vec![json!({
            "name": "broadcast",
            "parameters": {
                "type": "object",
                "properties": {
                    "message": {"type": "string"}
                },
                "required": ["message"]
            }
        })];
        let grammar = ToolCallGrammar::from_tools(&tools).expect("compile grammar");
        let mask = TokenGrammarMask::new(&tok, grammar);

        // Advance grammar into the `"message": "` unconstrained string body.
        let mut state = mask.grammar().initial_state();
        for &b in br#"[{"name":"broadcast","arguments":{"message":""# {
            assert!(
                state.advance_byte(b),
                "failed to advance byte {:?}",
                b as char
            );
        }
        assert!(state.is_unconstrained_string_body());

        let vocab_size = tok.vocab_size();
        let mut allowed = Vec::new();
        assert!(
            mask.fill_allowed_mask(&state, vocab_size, &mut allowed)
                .is_none()
        );

        let lamp_id = tok.encode("BedroomLamp2")[0];
        let slash_id = tok.encode("/")[0];
        let quote_id = tok.encode("\"")[0];
        assert!(allowed[lamp_id as usize]);
        assert!(allowed[quote_id as usize]);

        // Model strongly prefers repeating `BedroomLamp2` over closing `"`.
        let mut logits = vec![-5.0f32; vocab_size];
        logits[lamp_id as usize] = 15.0;
        logits[quote_id as usize] = 1.0;

        let opts = GenerateOptions::default();

        // Before 3 repeats, normal argmax wins (`BedroomLamp2`).
        let non_loop = [lamp_id, slash_id, lamp_id, slash_id];
        assert_eq!(
            select_grammar_token(
                &logits,
                &allowed,
                &opts,
                Some(&mask),
                Some(&state),
                &non_loop,
                &non_loop
            ),
            lamp_id
        );

        // Once `BedroomLamp2/` repeats 3 times consecutively, loop guard closes the string with `"`.
        let looping = [lamp_id, slash_id, lamp_id, slash_id, lamp_id, slash_id];
        assert_eq!(
            select_grammar_token(
                &logits,
                &allowed,
                &opts,
                Some(&mask),
                Some(&state),
                &looping,
                &looping
            ),
            quote_id
        );

        // With `guard_repetition_loops = false`, raw greedy choice is preserved.
        let unguarded = GenerateOptions {
            guard_repetition_loops: false,
            ..GenerateOptions::default()
        };
        assert_eq!(
            select_grammar_token(
                &logits,
                &allowed,
                &unguarded,
                Some(&mask),
                Some(&state),
                &looping,
                &looping
            ),
            lamp_id
        );
    }

    #[test]
    fn select_grammar_token_closes_repeated_tool_call_array_loop() {
        let tok = build_minimal_tokenizer(&["ping"]);
        let tools = vec![json!({
            "name": "ping",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        })];
        let grammar = ToolCallGrammar::from_tools(&tools).expect("compile grammar");
        let mask = TokenGrammarMask::new(&tok, grammar);

        // Advance to right after a completed object inside the array: `[{"name":"ping","arguments":{}}`
        let mut state = mask.grammar().initial_state();
        for &b in br#"[{"name":"ping","arguments":{}}"# {
            assert!(state.advance_byte(b));
        }
        assert!(!state.is_unconstrained_string_body());

        let vocab_size = tok.vocab_size();
        let mut allowed = Vec::new();
        assert!(
            mask.fill_allowed_mask(&state, vocab_size, &mut allowed)
                .is_none()
        );

        let comma_id = tok.encode(",")[0];
        let close_bracket_id = tok.encode("]")[0];
        assert!(allowed[comma_id as usize]);
        assert!(allowed[close_bracket_id as usize]);

        // Model strongly prefers `,` (starting yet another duplicate tool call) over `]`.
        let mut logits = vec![-5.0f32; vocab_size];
        logits[comma_id as usize] = 12.0;
        logits[close_bracket_id as usize] = 0.5;

        // Simulate 3 identical repeated object token spans in `tool_call_segment`.
        let obj_span = [100u32, 101, 102, 103];
        let mut looping = Vec::new();
        for _ in 0..3 {
            looping.extend_from_slice(&obj_span);
        }

        let opts = GenerateOptions::default();
        assert_eq!(
            select_grammar_token(
                &logits,
                &allowed,
                &opts,
                Some(&mask),
                Some(&state),
                &looping,
                &[]
            ),
            close_bracket_id
        );
    }

    #[test]
    fn token_decode_step_captures_raw_top5_and_marks_forbidden_candidates() {
        let tok = build_minimal_tokenizer(&[
            "set_lights",
            "state",
            "on",
            "off",
            "blue",
            "purple",
            "dim",
            "bright",
            "warm",
        ]);
        let tools = vec![json!({
            "name": "set_lights",
            "parameters": {
                "type": "object",
                "properties": {
                    "state": { "type": "string", "enum": ["on", "off"] }
                },
                "required": ["state"]
            }
        })];
        let grammar = ToolCallGrammar::from_tools(&tools).expect("compile grammar");
        let mask = TokenGrammarMask::new(&tok, grammar.clone());

        let mut state = grammar.initial_state();
        assert_eq!(state.state_label(), "tool_call:open_array");
        assert!(state.advance_bytes(b"[{\"name\":\"set_lights\",\"arguments\":{\"state\":\""));
        assert_eq!(state.state_label(), "value:enum");

        let vocab_size = tok.vocab_size();
        let mut allowed = Vec::new();
        assert!(
            mask.fill_allowed_mask(&state, vocab_size, &mut allowed)
                .is_none()
        );

        let piece_id = |surf: &str| -> u32 {
            (0..tok.vocab_size() as u32)
                .find(|&id| tok.piece(id).is_some_and(|p| p.surface == surf))
                .unwrap_or_else(|| panic!("missing piece {surf:?}"))
        };
        let on_id = piece_id("on");
        let off_id = piece_id("off");
        let forbidden: Vec<u32> = ["blue", "purple", "dim", "bright", "warm"]
            .iter()
            .map(|s| piece_id(s))
            .collect();
        assert!(allowed[on_id as usize]);
        assert!(allowed[off_id as usize]);
        for &fid in &forbidden {
            assert!(!allowed[fid as usize], "expected {fid} to be forbidden");
        }

        // Put 5 forbidden tokens above `on` and `off` so `on` falls outside raw top-5.
        let mut logits = vec![-10.0f32; vocab_size];
        for (rank, &fid) in forbidden.iter().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            {
                logits[fid as usize] = 10.0 - rank as f32;
            }
        }
        logits[on_id as usize] = 4.0;
        logits[off_id as usize] = 2.0;

        let chosen = argmax_masked(&logits, &allowed);
        assert_eq!(chosen, on_id);

        let step = build_token_decode_step(
            &tok,
            7,
            &logits,
            Some(&allowed),
            chosen,
            state.state_label(),
        );
        assert_eq!(step.step, 7);
        assert_eq!(step.chosen_id, on_id);
        assert_eq!(step.grammar_state, "value:enum");
        assert_eq!(
            step.allowed_vocab_count,
            allowed.iter().filter(|&&b| b).count()
        );
        // Raw top-5 were all forbidden, so chosen token is appended as #6!
        assert_eq!(step.top_candidates.len(), 6);
        for cand in &step.top_candidates[..5] {
            assert!(!cand.allowed, "raw top-5 candidate should be masked out");
        }
        let chosen_cand = &step.top_candidates[5];
        assert_eq!(chosen_cand.token_id, on_id);
        assert!(chosen_cand.allowed);
        // Masked chosen_prob is softmax([4.0, 2.0]) -> e^4 / (e^4 + e^2) ~= 0.8808 (assuming only on/off/o prefix allowed).
        assert!(step.chosen_prob > 0.5 && step.chosen_prob <= 1.0);
    }
}
