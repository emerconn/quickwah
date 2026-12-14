//! Tool & entity shortlisting to keep active Needle 3 prompts under ~20–24 items.
//!
//! Combines lexical token overlap / substring matching with optional cosine similarity over
//! L2-normalized 3,072-float `probe_pool` embeddings (`cactus_embed`). Designed to match
//! the `ha-client::shortlist` contract so `ha-client` can be plugged in seamlessly.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::{DEFAULT_MAX_ENTITIES, DEFAULT_MAX_TOOLS, HARD_MAX_TOOLS};
use crate::trace::{ShortlistedEntityTrace, ShortlistedToolTrace};

/// Shortlisting weights and item cap.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShortlistConfig {
    /// Maximum number of retained items (clamped to `1..=24`).
    pub max_items: usize,
    /// Weight applied to lexical relevance score (`0.0..=1.0`).
    pub lexical_weight: f32,
    /// Weight applied to cosine similarity over `probe_pool` embeddings (`0.0..=1.0`).
    pub embedding_weight: f32,
}

impl Default for ShortlistConfig {
    fn default() -> Self {
        Self {
            max_items: DEFAULT_MAX_TOOLS,
            lexical_weight: 0.65,
            embedding_weight: 0.35,
        }
    }
}

impl ShortlistConfig {
    /// Default configuration for Home Assistant entity shortlisting.
    #[must_use]
    pub const fn for_entities() -> Self {
        Self {
            max_items: DEFAULT_MAX_ENTITIES,
            lexical_weight: 0.65,
            embedding_weight: 0.35,
        }
    }

    /// Returns the effective item cap clamped to `1..=24`.
    #[must_use]
    pub fn effective_max_items(&self) -> usize {
        self.max_items.clamp(1, HARD_MAX_TOOLS)
    }
}

/// Lightweight Home Assistant entity summary used for optional entity context shortlisting.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntitySummary {
    /// Full entity ID (e.g. `"light.kitchen_ceiling"`).
    pub entity_id: String,
    /// Entity domain (e.g. `"light"`).
    pub domain: String,
    /// Display or friendly name (e.g. `"Kitchen Ceiling"`).
    pub name: String,
    /// Optional area name (e.g. `"Kitchen"`).
    pub area: Option<String>,
    /// Optional voice aliases.
    pub aliases: Vec<String>,
}

impl EntitySummary {
    /// Converts a synced [`ha_client::HaRegistry`] snapshot into [`EntitySummary`] entries
    /// from its precomputed entity summary cache.
    #[must_use]
    pub fn from_ha_registry(registry: &ha_client::HaRegistry) -> Vec<Self> {
        registry
            .entity_summaries_slice()
            .iter()
            .map(|e| Self {
                entity_id: e.entity_id.clone(),
                domain: e.domain.clone(),
                name: e.name.clone(),
                area: e.area.clone(),
                aliases: e.aliases.clone(),
            })
            .collect()
    }
}

/// Trait for selecting a compact subset of `OpenAI` tool definitions for a user utterance.
pub trait ToolShortlister: Send + Sync + 'static {
    /// Returns the indices of `tools` to retain (ordered by original position or relevance,
    /// length `<= config.effective_max_items()`).
    fn shortlist_tools(
        &self,
        tools: &[Value],
        query: &str,
        query_embedding: Option<&[f32]>,
        tool_embeddings: Option<&[Vec<f32>]>,
        config: &ShortlistConfig,
    ) -> Vec<usize>;
}

/// Default hybrid lexical + cosine-embedding shortlister.
#[derive(Debug, Default, Clone, Copy)]
pub struct HybridShortlister;

impl ToolShortlister for HybridShortlister {
    fn shortlist_tools(
        &self,
        tools: &[Value],
        query: &str,
        query_embedding: Option<&[f32]>,
        tool_embeddings: Option<&[Vec<f32>]>,
        config: &ShortlistConfig,
    ) -> Vec<usize> {
        let cap = config.effective_max_items();
        if tools.len() <= cap {
            return (0..tools.len()).collect();
        }

        let query_tokens = tokenize(query);
        let filtered_query_tokens = filter_query_tokens(&query_tokens);
        let query_lower = query.to_lowercase();
        let intents = QueryIntents::from_query(&query_tokens, &query_lower);

        let mut scored: Vec<(usize, f32)> = tools
            .iter()
            .enumerate()
            .map(|(idx, tool)| {
                let text = extract_tool_search_text(tool);
                let tool_name = extract_tool_name(tool).unwrap_or("");
                let synonyms = ha_tool_synonyms(tool_name);
                let lex = lexical_score_with_synonyms(
                    &filtered_query_tokens,
                    &query_lower,
                    &text,
                    synonyms,
                    &[],
                );
                let emb = match (query_embedding, tool_embeddings.and_then(|e| e.get(idx))) {
                    (Some(q), Some(t)) => cosine_similarity(q, t).max(0.0),
                    _ => 0.0,
                };
                let base_score = if query_embedding.is_some() && tool_embeddings.is_some() {
                    config.lexical_weight * lex + config.embedding_weight * emb
                } else {
                    lex
                };
                let intent_boost = ha_intent_boost(tool_name, &intents, &query_tokens);
                let core_priority = ha_core_priority(tool_name);
                (idx, base_score + intent_boost + core_priority)
            })
            .collect();

        // Sort descending by score; break ties by original index for deterministic prefix caching.
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut selected: Vec<usize> = scored.into_iter().take(cap).map(|(i, _)| i).collect();
        // Preserve original tool order so identical tool subsets produce identical prefix hashes!
        selected.sort_unstable();
        selected
    }
}

/// Shortlists Home Assistant entities to at most `config.effective_max_items()` (`<= 24`).
#[must_use]
pub fn shortlist_entities<'a>(
    entities: &'a [EntitySummary],
    query: &str,
    query_embedding: Option<&[f32]>,
    entity_embeddings: Option<&[Vec<f32>]>,
    config: &ShortlistConfig,
) -> Vec<&'a EntitySummary> {
    let cap = config.effective_max_items();
    if entities.len() <= cap {
        return entities.iter().collect();
    }

    let query_tokens = tokenize(query);
    let mut scored: Vec<(usize, f32)> = entities
        .iter()
        .enumerate()
        .map(|(idx, entity)| {
            let mut text = format!("{} {} {}", entity.name, entity.domain, entity.entity_id);
            if let Some(area) = &entity.area {
                text.push(' ');
                text.push_str(area);
            }
            let lex = lexical_score(&query_tokens, query, &text, &entity.aliases);
            let emb = match (query_embedding, entity_embeddings.and_then(|e| e.get(idx))) {
                (Some(q), Some(e)) => cosine_similarity(q, e).max(0.0),
                _ => 0.0,
            };
            let score = if query_embedding.is_some() && entity_embeddings.is_some() {
                config.lexical_weight * lex + config.embedding_weight * emb
            } else {
                lex
            };
            (idx, score)
        })
        .collect();

    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored
        .into_iter()
        .take(cap)
        .map(|(i, _)| &entities[i])
        .collect()
}

/// Scores and shortlists Home Assistant entities with full lexical + embedding score breakdown
/// for opt-in X-Ray tracing (`ShortlistTrace`).
#[must_use]
pub fn score_entities_detailed(
    entities: &[EntitySummary],
    query: &str,
    query_embedding: Option<&[f32]>,
    entity_embeddings: Option<&[Vec<f32>]>,
    config: &ShortlistConfig,
) -> Vec<ShortlistedEntityTrace> {
    let cap = config.effective_max_items();
    let query_tokens = tokenize(query);
    let mut scored: Vec<(usize, ShortlistedEntityTrace)> = entities
        .iter()
        .enumerate()
        .map(|(idx, entity)| {
            let mut text = format!("{} {} {}", entity.name, entity.domain, entity.entity_id);
            if let Some(area) = &entity.area {
                text.push(' ');
                text.push_str(area);
            }
            let lex = lexical_score(&query_tokens, query, &text, &entity.aliases);
            let emb = match (query_embedding, entity_embeddings.and_then(|e| e.get(idx))) {
                (Some(q), Some(e)) => cosine_similarity(q, e).max(0.0),
                _ => 0.0,
            };
            let combined = if query_embedding.is_some() && entity_embeddings.is_some() {
                config.lexical_weight * lex + config.embedding_weight * emb
            } else {
                lex
            };
            (
                idx,
                ShortlistedEntityTrace {
                    entity_id: entity.entity_id.clone(),
                    name: entity.name.clone(),
                    domain: entity.domain.clone(),
                    area: entity.area.clone(),
                    lexical_score: lex,
                    embedding_score: emb,
                    combined_score: combined,
                },
            )
        })
        .collect();

    scored.sort_by(|a, b| {
        b.1.combined_score
            .total_cmp(&a.1.combined_score)
            .then_with(|| a.0.cmp(&b.0))
    });
    scored.into_iter().take(cap).map(|(_, t)| t).collect()
}

/// Scores tools with full lexical + embedding score breakdown for opt-in X-Ray tracing.
///
/// If `selected_indices` is `Some`, scores and returns those exact shortlisted tool indices
/// sorted by descending `combined_score`; otherwise scores all `tools` up to `config.effective_max_items()`.
#[must_use]
pub fn score_tools_detailed(
    tools: &[Value],
    selected_indices: Option<&[usize]>,
    query: &str,
    query_embedding: Option<&[f32]>,
    tool_embeddings: Option<&[Vec<f32>]>,
    config: &ShortlistConfig,
) -> Vec<ShortlistedToolTrace> {
    let query_tokens = tokenize(query);
    let filtered_query_tokens = filter_query_tokens(&query_tokens);
    let query_lower = query.to_lowercase();
    let intents = QueryIntents::from_query(&query_tokens, &query_lower);

    let score_one = |idx: usize, tool: &Value| -> ShortlistedToolTrace {
        let inner = unwrap_tool_function(tool);
        let tool_name = inner.get("name").and_then(Value::as_str).unwrap_or("");
        let description = inner
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned();
        let text = extract_tool_search_text(tool);
        let synonyms = ha_tool_synonyms(tool_name);
        let lex =
            lexical_score_with_synonyms(&filtered_query_tokens, &query_lower, &text, synonyms, &[]);
        let emb = match (query_embedding, tool_embeddings.and_then(|e| e.get(idx))) {
            (Some(q), Some(t)) => cosine_similarity(q, t).max(0.0),
            _ => 0.0,
        };
        let base_score = if query_embedding.is_some() && tool_embeddings.is_some() {
            config.lexical_weight * lex + config.embedding_weight * emb
        } else {
            lex
        };
        let intent_boost = ha_intent_boost(tool_name, &intents, &query_tokens);
        let core_priority = ha_core_priority(tool_name);
        ShortlistedToolTrace {
            name: tool_name.to_owned(),
            description,
            lexical_score: lex,
            embedding_score: emb,
            combined_score: base_score + intent_boost + core_priority,
        }
    };

    let mut scored: Vec<(usize, ShortlistedToolTrace)> = if let Some(indices) = selected_indices {
        indices
            .iter()
            .filter_map(|&idx| tools.get(idx).map(|t| (idx, score_one(idx, t))))
            .collect()
    } else {
        tools
            .iter()
            .enumerate()
            .map(|(idx, t)| (idx, score_one(idx, t)))
            .collect()
    };

    scored.sort_by(|a, b| {
        b.1.combined_score
            .total_cmp(&a.1.combined_score)
            .then_with(|| a.0.cmp(&b.0))
    });
    let cap = if selected_indices.is_some() {
        scored.len()
    } else {
        config.effective_max_items()
    };
    scored.into_iter().take(cap).map(|(_, t)| t).collect()
}

/// Computes cosine similarity between two equal-length float vectors.
///
/// Returns `0.0` for empty, mismatched, or zero-norm inputs.
#[must_use]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }
    let denom = (norm_a * norm_b).sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        (dot / denom) as f32
    }
}

/// Extracts concise searchable text (name, truncated description, parameter property names)
/// from an `OpenAI` tool JSON.
///
/// Keeping this compact improves both cold-turn `probe_pool` embedding latency and
/// lexical signal-to-noise ratio.
#[must_use]
pub fn extract_tool_search_text(tool: &Value) -> String {
    let inner = unwrap_tool_function(tool);

    let mut parts = Vec::new();
    if let Some(name) = inner.get("name").and_then(Value::as_str) {
        parts.push(split_camel_and_snake(name));
    }
    if let Some(desc) = inner.get("description").and_then(Value::as_str) {
        let trimmed = desc.trim();
        if trimmed.chars().count() <= 160 {
            if !trimmed.is_empty() {
                parts.push(trimmed.to_owned());
            }
        } else {
            let cut: String = trimmed.chars().take(160).collect();
            parts.push(cut);
        }
    }
    if let Some(props) = inner
        .get("parameters")
        .and_then(|p| p.get("properties"))
        .and_then(Value::as_object)
    {
        for k in props.keys() {
            parts.push(split_camel_and_snake(k));
        }
    }
    parts.join(" ")
}

fn unwrap_tool_function(tool: &Value) -> &Value {
    if tool.get("type").and_then(Value::as_str) == Some("function") {
        tool.get("function").unwrap_or(tool)
    } else {
        tool
    }
}

fn extract_tool_name(tool: &Value) -> Option<&str> {
    unwrap_tool_function(tool)
        .get("name")
        .and_then(Value::as_str)
}

/// Splits an optional `<domain>__<intent>` Home Assistant tool name into `(domain, canonical)`.
///
/// `canonical` is lowercased with all non-alphanumeric characters removed
/// (e.g. `"climate__HassClimateSetTemperature"` -> `(Some("climate"), "hassclimatesettemperature")`).
fn split_canonical_ha_intent(tool_name: &str) -> (Option<String>, String) {
    let trimmed = tool_name.trim();
    let (domain, base) = trimmed
        .split_once("__")
        .map_or((None, trimmed), |(dom, rest)| {
            (Some(dom.to_ascii_lowercase()), rest)
        });
    let canonical = base
        .chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect();
    (domain, canonical)
}

fn split_camel_and_snake(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len() + 8);
    for (idx, &ch) in chars.iter().enumerate() {
        if matches!(ch, '_' | '-' | '.' | '/') {
            if !out.ends_with(' ') && !out.is_empty() {
                out.push(' ');
            }
        } else if ch.is_uppercase() {
            let prev_is_lower_or_digit =
                idx > 0 && (chars[idx - 1].is_lowercase() || chars[idx - 1].is_ascii_digit());
            let next_is_lower = idx + 1 < chars.len() && chars[idx + 1].is_lowercase();
            let prev_is_upper = idx > 0 && chars[idx - 1].is_uppercase();
            if (prev_is_lower_or_digit || (prev_is_upper && next_is_lower))
                && !out.ends_with(' ')
                && !out.is_empty()
            {
                out.push(' ');
            }
            for lower in ch.to_lowercase() {
                out.push(lower);
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn tokenize(s: &str) -> Vec<String> {
    split_camel_and_snake(s)
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.len() >= 2)
        .map(str::to_lowercase)
        .collect()
}

/// Pure English function-word stopwords excluded from lexical scoring so they do not
/// dilute match scores or inflate unrelated tools (e.g. `"to"` in `"Set thermostat to 70"`).
///
/// Action-critical short words (`"on"`, `"off"`, `"up"`, `"down"`, `"in"`, `"out"`, `"tv"`, `"ac"`)
/// are intentionally NOT in this list.
fn is_lexical_stopword(token: &str) -> bool {
    matches!(
        token,
        "the"
            | "an"
            | "to"
            | "of"
            | "for"
            | "and"
            | "or"
            | "at"
            | "by"
            | "is"
            | "are"
            | "was"
            | "be"
            | "it"
            | "its"
            | "my"
            | "our"
            | "your"
            | "this"
            | "that"
            | "these"
            | "those"
            | "please"
            | "can"
            | "could"
            | "would"
            | "will"
            | "just"
            | "me"
            | "from"
            | "with"
            | "into"
            | "as"
    )
}

fn filter_query_tokens(tokens: &[String]) -> Vec<String> {
    let filtered: Vec<String> = tokens
        .iter()
        .filter(|t| !is_lexical_stopword(t))
        .cloned()
        .collect();
    if filtered.is_empty() {
        tokens.to_vec()
    } else {
        filtered
    }
}

fn lexical_score(
    query_tokens: &[String],
    raw_query: &str,
    candidate_text: &str,
    aliases: &[String],
) -> f32 {
    let filtered = filter_query_tokens(query_tokens);
    let query_lower = raw_query.to_lowercase();
    lexical_score_with_synonyms(&filtered, &query_lower, candidate_text, &[], aliases)
}

fn lexical_score_with_synonyms(
    query_tokens: &[String],
    query_lower: &str,
    candidate_text: &str,
    synonyms: &[&str],
    aliases: &[String],
) -> f32 {
    if query_tokens.is_empty() {
        return 0.0;
    }

    let cand_lower = candidate_text.to_lowercase();
    let cand_tokens = tokenize(candidate_text);

    let mut hits = 0.0f32;
    for qt in query_tokens {
        if cand_tokens.iter().any(|ct| ct == qt) {
            hits += 1.0;
        } else if synonyms.iter().any(|&syn| syn == qt) {
            hits += 0.85;
        } else if qt.len() >= 3
            && (cand_tokens.iter().any(|ct| {
                ct.len() >= 3 && (ct.starts_with(qt.as_str()) || qt.starts_with(ct.as_str()))
            }) || synonyms.iter().any(|&syn| {
                syn.len() >= 3 && (syn.starts_with(qt.as_str()) || qt.starts_with(syn))
            }))
        {
            hits += 0.6;
        } else if qt.len() >= 4 && cand_lower.contains(qt.as_str()) {
            hits += 0.35;
        }
    }

    let mut alias_bonus = 0.0f32;
    for alias in aliases {
        let a_lower = alias.trim().to_lowercase();
        if !a_lower.is_empty() && query_lower.contains(&a_lower) {
            alias_bonus = 0.5;
            break;
        }
    }

    ((hits / query_tokens.len() as f32) + alias_bonus).min(1.0)
}

/// Parsed high-level smart-home intent signals extracted from a user utterance.
#[derive(Debug, Default, Clone, Copy)]
#[allow(clippy::struct_excessive_bools)]
struct QueryIntents {
    has_off: bool,
    has_on: bool,
    has_light: bool,
    has_light_attr: bool,
    has_climate: bool,
    has_cover: bool,
    has_lock: bool,
    has_timer: bool,
    has_media: bool,
    has_volume: bool,
    has_todo: bool,
    has_broadcast: bool,
    has_weather: bool,
    has_time_date: bool,
    is_question: bool,
}

impl QueryIntents {
    #[allow(clippy::too_many_lines)]
    fn from_query(tokens: &[String], query_lower: &str) -> Self {
        let has_any = |words: &[&str]| tokens.iter().any(|t| words.contains(&t.as_str()));

        let has_light = has_any(&[
            "light",
            "lights",
            "lamp",
            "lamps",
            "bulb",
            "bulbs",
            "sconce",
            "chandelier",
            "strip",
        ]);
        let has_light_attr = has_any(&[
            "dim",
            "dimmer",
            "bright",
            "brighten",
            "brighter",
            "brightness",
            "darker",
            "color",
            "colour",
            "kelvin",
            "red",
            "green",
            "blue",
            "white",
            "yellow",
            "orange",
            "purple",
            "pink",
            "cyan",
            "magenta",
            "daylight",
        ]) || (has_light
            && has_any(&["warm", "warmer", "cool", "cooler", "soft", "percent"]));

        let has_climate = has_any(&[
            "thermostat",
            "temperature",
            "temp",
            "degree",
            "degrees",
            "heat",
            "heating",
            "cooling",
            "ac",
            "aircon",
            "hvac",
            "fahrenheit",
            "celsius",
            "climate",
            "furnace",
        ]) || (!has_light && has_any(&["warmer", "cooler", "cool"]));

        let has_off = has_any(&[
            "off",
            "shut",
            "close",
            "closing",
            "unlock",
            "darken",
            "extinguish",
            "kill",
            "disable",
            "deactivate",
        ]) || query_lower.contains("turn off")
            || query_lower.contains("switch off")
            || query_lower.contains("power off");

        let has_on = has_any(&[
            "on",
            "open",
            "opening",
            "lock",
            "illuminate",
            "enable",
            "activate",
            "press",
        ]) || query_lower.contains("turn on")
            || query_lower.contains("switch on")
            || query_lower.contains("power on");

        let has_cover = has_any(&[
            "blinds", "blind", "curtain", "curtains", "shade", "shades", "cover", "covers",
            "shutter", "shutters", "garage",
        ]);
        let has_lock = has_any(&["lock", "locks", "unlock", "deadbolt"]);
        let has_timer = has_any(&["timer", "timers", "countdown", "alarm"]);
        let has_media = has_any(&[
            "music", "song", "songs", "track", "podcast", "spotify", "media", "player", "video",
            "movie", "pause", "unpause", "resume", "skip", "next", "previous",
        ]);
        let has_volume = has_any(&[
            "volume", "louder", "quieter", "softer", "mute", "unmute", "sound", "audio",
        ]);
        let has_todo = has_any(&["todo", "shopping", "grocery", "groceries", "list", "lists"]);
        let has_broadcast = has_any(&["broadcast", "announce", "announcement", "intercom"]);
        let has_weather = has_any(&["weather", "forecast", "rain", "snow", "raining", "snowing"]);
        let has_time_date =
            has_any(&["clock", "date", "today"]) || query_lower.contains("what time");

        let is_question = query_lower.trim_end().ends_with('?')
            || has_any(&[
                "what", "whats", "which", "where", "who", "how", "is", "are", "check", "status",
                "state",
            ]);

        Self {
            has_off,
            has_on,
            has_light,
            has_light_attr,
            has_climate,
            has_cover,
            has_lock,
            has_timer,
            has_media,
            has_volume,
            has_todo,
            has_broadcast,
            has_weather,
            has_time_date,
            is_question,
        }
    }
}

/// Curated domain/verb synonyms for standard Home Assistant Assist intents.
///
/// HA's built-in descriptions are intentionally generic (e.g. `HassTurnOff` says
/// `"Turns off/closes a device or entity"` without mentioning lights, lamps, fans, or switches,
/// and `HassClimateSetTemperature` never mentions `"thermostat"` or `"degrees"`).
#[allow(clippy::too_many_lines)]
fn ha_tool_synonyms(tool_name: &str) -> &'static [&'static str] {
    let (domain, canonical) = split_canonical_ha_intent(tool_name);
    match canonical.as_str() {
        "hassturnoff" => &[
            "off", "turn", "shut", "close", "unlock", "kill", "darken", "disable", "light",
            "lights", "lamp", "lamps", "switch", "fan", "plug", "outlet", "tv", "blinds",
            "curtains", "shades", "garage", "door", "lock", "cover", "heater", "ac",
        ],
        "hassturnon" => &[
            "on", "turn", "open", "lock", "enable", "activate", "press", "light", "lights", "lamp",
            "lamps", "switch", "fan", "plug", "outlet", "tv", "blinds", "curtains", "shades",
            "garage", "door", "cover", "scene", "script", "heater", "ac",
        ],
        "hasslightset" => &[
            "light",
            "lights",
            "lamp",
            "lamps",
            "bulb",
            "bulbs",
            "set",
            "dim",
            "dimmer",
            "bright",
            "brighten",
            "brighter",
            "brightness",
            "darker",
            "color",
            "colour",
            "warm",
            "cool",
            "percent",
            "red",
            "green",
            "blue",
            "white",
            "yellow",
            "orange",
            "purple",
            "violet",
            "pink",
            "cyan",
            "magenta",
            "teal",
            "indigo",
            "amber",
            "gold",
            "daylight",
        ],
        "hassclimatesettemperature" => &[
            "thermostat",
            "temperature",
            "temp",
            "degree",
            "degrees",
            "heat",
            "heating",
            "cool",
            "cooling",
            "ac",
            "aircon",
            "hvac",
            "warmer",
            "cooler",
            "climate",
            "fahrenheit",
            "celsius",
            "set",
        ],
        "hassclimategettemperature" => &[
            "thermostat",
            "temperature",
            "temp",
            "degree",
            "degrees",
            "warm",
            "cold",
            "hot",
            "climate",
            "current",
        ],
        "hasssetposition" => &[
            "position", "blinds", "blind", "curtain", "curtains", "shade", "shades", "cover",
            "shutter", "garage", "halfway", "raise", "lower", "open", "close", "percent",
        ],
        "hassstarttimer" => &[
            "timer",
            "timers",
            "countdown",
            "alarm",
            "start",
            "set",
            "minute",
            "minutes",
            "second",
            "seconds",
            "hour",
            "hours",
        ],
        "hasscanceltimer" | "hasscancelalltimers" => &[
            "timer", "timers", "cancel", "stop", "delete", "clear", "remove", "all",
        ],
        "hasspausetimer" => &["timer", "timers", "pause", "hold"],
        "hassunpausetimer" => &["timer", "timers", "unpause", "resume", "continue"],
        "hassincreasetimer" => &["timer", "timers", "increase", "add", "extend", "more"],
        "hassdecreasetimer" => &["timer", "timers", "decrease", "subtract", "less", "shorten"],
        "hasstimerstatus" => &["timer", "timers", "status", "left", "remaining", "time"],
        "hassmediapause" => &[
            "media", "music", "song", "video", "pause", "stop", "tv", "player",
        ],
        "hassmediaunpause" => &[
            "media", "music", "song", "video", "unpause", "resume", "play", "tv", "player",
        ],
        "hassmedianext" => &["media", "music", "song", "track", "next", "skip"],
        "hassmediaprevious" => &[
            "media", "music", "song", "track", "previous", "prev", "back",
        ],
        "hasssetvolume" | "hasssetvolumerelative" => &[
            "volume", "louder", "quieter", "softer", "sound", "audio", "speaker", "tv", "up",
            "down",
        ],
        "hassmediaplayermute" => &["mute", "silence", "quiet", "volume", "tv", "speaker"],
        "hassmediaplayerunmute" => &["unmute", "volume", "sound", "tv", "speaker"],
        "hasslistadditem" => &[
            "list",
            "todo",
            "shopping",
            "grocery",
            "groceries",
            "add",
            "buy",
            "item",
        ],
        "hasslistcompleteitem" => &[
            "list", "todo", "shopping", "grocery", "complete", "check", "done", "remove", "item",
        ],
        "getitems" if domain.as_deref() == Some("todo") => &[
            "list",
            "todo",
            "shopping",
            "grocery",
            "groceries",
            "items",
            "show",
            "read",
        ],
        "hassshoppinglistgetitems" | "hasslistitems" => &[
            "list",
            "todo",
            "shopping",
            "grocery",
            "groceries",
            "items",
            "show",
            "read",
        ],
        "hassgetstate" | "getlivecontext" => &[
            "state", "status", "context", "check", "what", "which", "current", "overview",
        ],
        "hassbroadcast" => &["broadcast", "announce", "announcement", "intercom"],
        "hassgetweather" => &["weather", "forecast", "rain", "snow", "outside"],
        "hassgetcurrenttime" => &["time", "clock"],
        "hassgetcurrentdate" => &["date", "day", "today"],
        _ => &[],
    }
}

/// Intent-aware score boost for Home Assistant tools so core action commands never lose
/// to unrelated query/list tools when shortlisting to small caps (e.g. 6–8 tools).
#[allow(clippy::too_many_lines)]
fn ha_intent_boost(tool_name: &str, intents: &QueryIntents, query_tokens: &[String]) -> f32 {
    let (domain, canonical) = split_canonical_ha_intent(tool_name);
    let has_any = |words: &[&str]| query_tokens.iter().any(|t| words.contains(&t.as_str()));

    match canonical.as_str() {
        "hassturnoff" => {
            if intents.has_off {
                1.5
            } else if intents.has_light || intents.has_cover || intents.has_lock {
                0.5
            } else {
                0.0
            }
        }
        "hassturnon" => {
            if intents.has_on {
                1.5
            } else if intents.has_light || intents.has_cover || intents.has_lock {
                0.5
            } else {
                0.0
            }
        }
        "hasslightset" => {
            if intents.has_light_attr {
                1.5
            } else if intents.has_light {
                0.6
            } else {
                0.0
            }
        }
        "hassclimatesettemperature" => {
            if intents.has_climate && !intents.is_question {
                1.5
            } else if intents.has_climate {
                0.9
            } else {
                0.0
            }
        }
        "hassclimategettemperature" => {
            if intents.has_climate && intents.is_question {
                1.5
            } else if intents.has_climate {
                0.8
            } else {
                0.0
            }
        }
        "hasssetposition" => {
            if intents.has_cover {
                1.2
            } else {
                0.0
            }
        }
        "hassstarttimer" if intents.has_timer => {
            if has_any(&[
                "start", "set", "create", "new", "for", "minute", "minutes", "second", "seconds",
                "hour", "hours",
            ]) {
                1.5
            } else {
                0.8
            }
        }
        "hasscancelalltimers" if intents.has_timer => {
            if has_any(&["cancel", "stop", "delete", "clear", "remove"]) && has_any(&["all"]) {
                1.5
            } else {
                0.8
            }
        }
        "hasscanceltimer" if intents.has_timer => {
            if has_any(&["cancel", "stop", "delete", "clear", "remove"]) {
                1.5
            } else {
                0.8
            }
        }
        "hasspausetimer" if intents.has_timer => {
            if has_any(&["pause", "hold"]) {
                1.5
            } else {
                0.6
            }
        }
        "hassunpausetimer" if intents.has_timer => {
            if has_any(&["unpause", "resume", "continue"]) {
                1.5
            } else {
                0.6
            }
        }
        "hassincreasetimer" if intents.has_timer => {
            if has_any(&["increase", "add", "extend", "more"]) {
                1.5
            } else {
                0.6
            }
        }
        "hassdecreasetimer" if intents.has_timer => {
            if has_any(&["decrease", "subtract", "less", "shorten"]) {
                1.5
            } else {
                0.6
            }
        }
        "hasstimerstatus" if intents.has_timer => {
            if intents.is_question || has_any(&["status", "left", "remaining"]) {
                1.5
            } else {
                0.7
            }
        }
        "hassmediapause" if intents.has_media => {
            if has_any(&["pause", "stop"]) {
                1.5
            } else {
                0.7
            }
        }
        "hassmediaunpause" if intents.has_media => {
            if has_any(&["unpause", "resume", "play"]) {
                1.5
            } else {
                0.7
            }
        }
        "hassmedianext" if intents.has_media => {
            if has_any(&["next", "skip"]) {
                1.5
            } else {
                0.7
            }
        }
        "hassmediaprevious" if intents.has_media => {
            if has_any(&["previous", "prev", "back"]) {
                1.5
            } else {
                0.7
            }
        }
        "hasssetvolumerelative" if intents.has_volume => {
            if has_any(&[
                "up", "down", "louder", "quieter", "softer", "increase", "decrease", "raise",
                "lower",
            ]) {
                1.5
            } else {
                0.9
            }
        }
        "hasssetvolume" if intents.has_volume => {
            let has_number = query_tokens
                .iter()
                .any(|t| t.chars().all(|c| c.is_ascii_digit()));
            if has_number || has_any(&["set", "percent"]) {
                1.5
            } else {
                0.9
            }
        }
        "hasssetvolume" | "hasssetvolumerelative" if intents.has_light && !intents.has_media => {
            -0.5
        }
        "hassmediaplayermute" if intents.has_volume => {
            if has_any(&["mute", "silence"]) {
                1.5
            } else {
                0.6
            }
        }
        "hassmediaplayerunmute" if intents.has_volume => {
            if has_any(&["unmute"]) {
                1.5
            } else {
                0.6
            }
        }
        "hasslistadditem" if intents.has_todo => {
            if has_any(&["add", "put", "buy"]) {
                1.5
            } else {
                0.8
            }
        }
        "hasslistcompleteitem" if intents.has_todo => {
            if has_any(&["complete", "check", "done", "remove", "cross"]) {
                1.5
            } else {
                0.8
            }
        }
        "getitems" if domain.as_deref() == Some("todo") && intents.has_todo => {
            if intents.is_question || has_any(&["get", "show", "read"]) {
                1.5
            } else {
                0.8
            }
        }
        "hassshoppinglistgetitems" | "hasslistitems" if intents.has_todo => {
            if intents.is_question || has_any(&["get", "show", "read"]) {
                1.5
            } else {
                0.8
            }
        }
        "hassgetstate" if intents.is_question => 1.2,
        "getlivecontext" if intents.is_question => 1.1,
        "hassbroadcast" if intents.has_broadcast => 1.5,
        "hassgetweather" if intents.has_weather => 1.5,
        "hassgetcurrenttime" | "hassgetcurrentdate" if intents.has_time_date => 1.5,
        _ => 0.0,
    }
}

/// Small deterministic baseline priority for core Home Assistant home-control tools.
///
/// Sits just above pure embedding noise (`<= 0.35` at default `embedding_weight = 0.35`)
/// so everyday light/switch/fan/lock/climate commands produce an identical canonical tool
/// subset (maximizing Needle 3 `PrefixKey` KV cache hits), while remaining well below
/// explicit intent boosts (`1.1..=1.5`) or strong lexical matches so specialized domains
/// (timers, media, volume, lists, custom tools) always claim slots when requested.
fn ha_core_priority(tool_name: &str) -> f32 {
    let (_, canonical) = split_canonical_ha_intent(tool_name);
    match canonical.as_str() {
        "hassturnon" | "hassturnoff" | "hasslightset" | "hassclimatesettemperature" => 0.40,
        "hassgetstate" => 0.38,
        "getlivecontext" => 0.37,
        "hasssetposition" => 0.36,
        "hassclimategettemperature" => 0.355,
        _ => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn shortlists_over_24_tools_to_cap_preserving_relevant() {
        let mut tools = Vec::new();
        for i in 0..30 {
            tools.push(json!({
                "type": "function",
                "function": {
                    "name": format!("UnusedTool{i}"),
                    "description": format!("Does unrelated task {i}"),
                    "parameters": {"type": "object", "properties": {}}
                }
            }));
        }
        tools.push(json!({
            "type": "function",
            "function": {
                "name": "HassLightSet",
                "description": "Set brightness or color of lights in a room",
                "parameters": {"type": "object", "properties": {"brightness": {"type": "integer"}}}
            }
        }));

        let shortlister = HybridShortlister;
        let cfg = ShortlistConfig {
            max_items: 20,
            ..ShortlistConfig::default()
        };
        let selected = shortlister.shortlist_tools(
            &tools,
            "dim the kitchen lights to 50 percent brightness",
            None,
            None,
            &cfg,
        );
        assert_eq!(selected.len(), 20);
        assert!(selected.contains(&30), "HassLightSet must be retained");
    }

    #[test]
    fn cosine_similarity_handles_orthogonal_and_identical() {
        assert!((cosine_similarity(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-6);
        assert!(cosine_similarity(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-6);
        assert!(cosine_similarity(&[], &[]).abs() < 1e-6);
    }

    #[test]
    fn shortlists_entities_by_area_and_alias() {
        let mut entities: Vec<EntitySummary> = (0..25)
            .map(|i| EntitySummary {
                entity_id: format!("sensor.dummy_{i}"),
                domain: "sensor".to_owned(),
                name: format!("Dummy Sensor {i}"),
                area: Some("Garage".to_owned()),
                aliases: vec![],
            })
            .collect();
        entities.push(EntitySummary {
            entity_id: "light.kitchen_pendant".to_owned(),
            domain: "light".to_owned(),
            name: "Kitchen Pendant".to_owned(),
            area: Some("Kitchen".to_owned()),
            aliases: vec!["island lights".to_owned()],
        });

        let selected = shortlist_entities(
            &entities,
            "turn on the island lights",
            None,
            None,
            &ShortlistConfig::for_entities(),
        );
        assert_eq!(selected.len(), 20);
        assert!(
            selected
                .iter()
                .any(|e| e.entity_id == "light.kitchen_pendant")
        );
    }

    /// Realistic 24-tool Home Assistant Assist payload mirroring live HA `OpenAI` Conversation requests.
    #[allow(clippy::too_many_lines)]
    fn realistic_ha_24_tools() -> Vec<Value> {
        let ha_tool = |name: &str, desc: &str, props: Value| {
            json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": {
                        "type": "object",
                        "properties": props
                    }
                }
            })
        };

        let target_props = || {
            json!({
                "name": {"type": "string", "description": "Name of the entity"},
                "area": {"type": "string", "description": "Name of the area"},
                "floor": {"type": "string", "description": "Name of the floor"},
                "domain": {"type": "array", "items": {"type": "string"}},
                "device_class": {"type": "array", "items": {"type": "string"}}
            })
        };

        vec![
            ha_tool(
                "HassTurnOn",
                "Turns on/opens/presses a device or entity. For locks, this performs a 'lock' action.",
                target_props(),
            ),
            ha_tool(
                "HassTurnOff",
                "Turns off/closes a device or entity. For locks, this performs an 'unlock' action.",
                target_props(),
            ),
            ha_tool("HassCancelAllTimers", "Cancels all timers.", json!({})),
            ha_tool(
                "HassSetPosition",
                "Sets the position of a device or entity",
                json!({
                    "name": {"type": "string"},
                    "area": {"type": "string"},
                    "position": {"type": "integer"}
                }),
            ),
            ha_tool(
                "HassStartTimer",
                "Starts a timer",
                json!({
                    "hours": {"type": "integer"},
                    "minutes": {"type": "integer"},
                    "seconds": {"type": "integer"},
                    "name": {"type": "string"}
                }),
            ),
            ha_tool(
                "HassCancelTimer",
                "Cancels a timer",
                json!({"name": {"type": "string"}, "start_minutes": {"type": "integer"}}),
            ),
            ha_tool(
                "HassIncreaseTimer",
                "Increases a timer",
                json!({"minutes": {"type": "integer"}, "name": {"type": "string"}}),
            ),
            ha_tool(
                "HassDecreaseTimer",
                "Decreases a timer",
                json!({"minutes": {"type": "integer"}, "name": {"type": "string"}}),
            ),
            ha_tool(
                "HassPauseTimer",
                "Pauses a timer",
                json!({"name": {"type": "string"}}),
            ),
            ha_tool(
                "HassUnpauseTimer",
                "Unpauses a timer",
                json!({"name": {"type": "string"}}),
            ),
            ha_tool(
                "HassTimerStatus",
                "Gets the status of timers",
                json!({"name": {"type": "string"}}),
            ),
            ha_tool(
                "HassLightSet",
                "Sets the brightness percentage or color of a light",
                json!({
                    "name": {"type": "string"},
                    "area": {"type": "string"},
                    "brightness": {"type": "integer"},
                    "color": {"type": "string"}
                }),
            ),
            ha_tool(
                "HassListAddItem",
                "Add item to a to-do list",
                json!({"item": {"type": "string"}, "name": {"type": "string"}}),
            ),
            ha_tool(
                "HassListCompleteItem",
                "Complete item on a to-do list",
                json!({"item": {"type": "string"}, "name": {"type": "string"}}),
            ),
            ha_tool(
                "HassMediaUnpause",
                "Resumes a media player",
                json!({"name": {"type": "string"}, "area": {"type": "string"}}),
            ),
            ha_tool(
                "HassMediaPause",
                "Pauses a media player",
                json!({"name": {"type": "string"}, "area": {"type": "string"}}),
            ),
            ha_tool(
                "HassMediaNext",
                "Skips a media player to the next item",
                json!({"name": {"type": "string"}, "area": {"type": "string"}}),
            ),
            ha_tool(
                "HassMediaPrevious",
                "Skips a media player to the previous item",
                json!({"name": {"type": "string"}, "area": {"type": "string"}}),
            ),
            ha_tool(
                "HassSetVolume",
                "Sets the volume percentage of a media player",
                json!({"name": {"type": "string"}, "area": {"type": "string"}, "volume_level": {"type": "integer"}}),
            ),
            ha_tool(
                "HassSetVolumeRelative",
                "Increases or decreases the volume of a media player",
                json!({"name": {"type": "string"}, "area": {"type": "string"}, "volume_step": {"type": "string"}}),
            ),
            ha_tool(
                "HassClimateSetTemperature",
                "Sets the target temperature of a climate device or entity",
                json!({
                    "name": {"type": "string"},
                    "area": {"type": "string"},
                    "temperature": {"type": "number"}
                }),
            ),
            ha_tool(
                "HassClimateGetTemperature",
                "Gets the current temperature of a climate device or entity",
                json!({"name": {"type": "string"}, "area": {"type": "string"}}),
            ),
            ha_tool(
                "homeassistant__GetLiveContext",
                "Provides the current state of all devices and entities in the home.",
                json!({}),
            ),
            ha_tool(
                "todo__get_items",
                "Get items of a to-do list",
                json!({"entity_id": {"type": "string"}}),
            ),
        ]
    }

    fn selected_names<'a>(tools: &'a [Value], indices: &[usize]) -> Vec<&'a str> {
        indices
            .iter()
            .filter_map(|&i| extract_tool_name(&tools[i]))
            .collect()
    }

    #[test]
    fn ha_24_tools_retains_core_action_tools_at_cap_6() {
        let tools = realistic_ha_24_tools();
        assert_eq!(tools.len(), 24);

        let shortlister = HybridShortlister;
        let cfg = ShortlistConfig {
            max_items: 6,
            ..ShortlistConfig::default()
        };

        // Adversarial embeddings: query aligns 1.0 with GetLiveContext & todo__get_items,
        // and 0.0 with HassTurnOff / HassClimateSetTemperature.
        let query_emb = vec![1.0_f32, 0.0, 0.0, 0.0];
        let tool_embs: Vec<Vec<f32>> = tools
            .iter()
            .map(|t| match extract_tool_name(t) {
                Some("homeassistant__GetLiveContext" | "todo__get_items") => {
                    vec![1.0, 0.0, 0.0, 0.0]
                }
                _ => vec![0.0, 1.0, 0.0, 0.0],
            })
            .collect();

        let cases: &[(&str, &str)] = &[
            ("All lights off.", "HassTurnOff"),
            ("Kitchen lights off.", "HassTurnOff"),
            ("Turn all kitchen lights off.", "HassTurnOff"),
            ("Bedroom lights off.", "HassTurnOff"),
            ("Set thermostat to 70 degrees.", "HassClimateSetTemperature"),
            ("Turn on the bedroom lights.", "HassTurnOn"),
            ("Dim the kitchen lights to 50 percent.", "HassLightSet"),
            ("Set a timer for 5 minutes.", "HassStartTimer"),
            ("Cancel all timers.", "HassCancelAllTimers"),
            ("Pause the living room music.", "HassMediaPause"),
            ("Turn up the volume.", "HassSetVolumeRelative"),
            ("Add milk to my shopping list.", "HassListAddItem"),
            ("Close the living room blinds.", "HassTurnOff"),
            ("Lock the front door.", "HassTurnOn"),
            (
                "What is the temperature in the living room?",
                "HassClimateGetTemperature",
            ),
        ];

        for &(utterance, expected_tool) in cases {
            let no_emb = shortlister.shortlist_tools(&tools, utterance, None, None, &cfg);
            assert_eq!(no_emb.len(), 6);
            let names_no_emb = selected_names(&tools, &no_emb);
            assert!(
                names_no_emb.contains(&expected_tool),
                "utterance `{utterance}` (no emb) missing `{expected_tool}`; got {names_no_emb:?}"
            );

            let with_emb = shortlister.shortlist_tools(
                &tools,
                utterance,
                Some(&query_emb),
                Some(&tool_embs),
                &cfg,
            );
            assert_eq!(with_emb.len(), 6);
            let names_with_emb = selected_names(&tools, &with_emb);
            assert!(
                names_with_emb.contains(&expected_tool),
                "utterance `{utterance}` (adversarial emb) missing `{expected_tool}`; got {names_with_emb:?}"
            );
        }
    }

    #[test]
    fn ha_24_tools_ranks_exact_action_tool_first_at_cap_1() {
        let tools = realistic_ha_24_tools();
        let shortlister = HybridShortlister;
        let cfg = ShortlistConfig {
            max_items: 1,
            ..ShortlistConfig::default()
        };

        for &(utterance, expected) in &[
            ("All lights off.", "HassTurnOff"),
            ("Kitchen lights off.", "HassTurnOff"),
            ("Turn all kitchen lights off.", "HassTurnOff"),
            ("Bedroom lights off.", "HassTurnOff"),
            ("Set thermostat to 70 degrees.", "HassClimateSetTemperature"),
            ("Turn on the kitchen lights.", "HassTurnOn"),
            ("Dim the bedroom lights to 30 percent.", "HassLightSet"),
        ] {
            let selected = shortlister.shortlist_tools(&tools, utterance, None, None, &cfg);
            assert_eq!(
                selected_names(&tools, &selected),
                vec![expected],
                "top-1 for `{utterance}` must be `{expected}`"
            );
        }
    }

    #[test]
    fn everyday_light_commands_produce_identical_subset_for_prefix_cache_hits() {
        let tools = realistic_ha_24_tools();
        let shortlister = HybridShortlister;
        let cfg = ShortlistConfig {
            max_items: 6,
            ..ShortlistConfig::default()
        };

        let baseline = shortlister.shortlist_tools(&tools, "All lights off.", None, None, &cfg);
        assert!(selected_names(&tools, &baseline).contains(&"HassTurnOff"));

        for utterance in [
            "Kitchen lights off.",
            "Bedroom lights off.",
            "Turn all kitchen lights off.",
            "Turn on the kitchen lights.",
            "Dim the kitchen lights to 50 percent.",
        ] {
            let subset = shortlister.shortlist_tools(&tools, utterance, None, None, &cfg);
            assert_eq!(
                subset, baseline,
                "utterance `{utterance}` should share canonical 6-tool prefix with `All lights off.`"
            );
        }
    }

    #[test]
    fn short_stopword_of_does_not_prefix_match_off() {
        let query_tokens = tokenize("off");
        let score = lexical_score(&query_tokens, "off", "Gets the status of timers", &[]);
        assert!(
            score < 1e-6,
            "`of` must not prefix-match `off`, got score={score}"
        );
    }

    #[test]
    fn custom_non_ha_tool_still_ranks_first_when_lexically_matched() {
        let mut tools = realistic_ha_24_tools();
        tools.push(json!({
            "type": "function",
            "function": {
                "name": "send_email",
                "description": "Send an email message to a recipient",
                "parameters": {"type": "object", "properties": {"to": {"type": "string"}, "body": {"type": "string"}}}
            }
        }));
        let shortlister = HybridShortlister;
        let cfg = ShortlistConfig {
            max_items: 6,
            ..ShortlistConfig::default()
        };
        let selected =
            shortlister.shortlist_tools(&tools, "send an email to Alice", None, None, &cfg);
        assert!(
            selected_names(&tools, &selected).contains(&"send_email"),
            "custom non-HA tool `send_email` must be retained"
        );
    }

    #[test]
    fn shortlisted_6_ha_tools_stay_comfortably_under_1024_token_budget() {
        let tools = realistic_ha_24_tools();
        let shortlister = HybridShortlister;
        let cfg = ShortlistConfig {
            max_items: 6,
            ..ShortlistConfig::default()
        };
        let indices = shortlister.shortlist_tools(&tools, "All lights off.", None, None, &cfg);
        let retained_tools: Vec<Value> = indices.into_iter().map(|i| tools[i].clone()).collect();

        let normalized =
            needle_engine::normalize_openai_tools(&retained_tools).expect("normalize HA tools");
        let system = "You are a Home Assistant voice assistant. Call the matching tool to control devices or query state.";
        let prefix =
            needle_engine::format_prefix(Some(system), &normalized.tools).expect("format prefix");
        let user_turn = needle_engine::format_first_user_turn("All lights off.");
        let full_prompt = format!("{prefix}{user_turn}");

        // Conservative upper-bound estimate: even at 2.5 chars/token (JSON punctuation is denser
        // than prose), 6 shortlisted HA tools stay well under Needle 3's 1,024-token sliding window.
        let conservative_est_tokens = full_prompt.len().div_ceil(3);
        assert!(
            conservative_est_tokens < 900,
            "estimated prompt tokens ({conservative_est_tokens}, {} chars) must stay comfortably under 1,024",
            full_prompt.len()
        );

        // When the real Needle 3 model file is present locally, verify exact BPE token count too.
        let model_path = std::path::Path::new(
            "/home/emerconn/workspace/gh/emerconn/quickwah/models/needle3.cact",
        );
        if model_path.exists() {
            let model =
                needle_engine::NeedleModel::from_file(model_path).expect("open local needle3.cact");
            let exact_tokens = model.tokenizer().encode(&full_prompt).len();
            assert!(
                exact_tokens < 800,
                "exact Needle 3 prompt_tokens ({exact_tokens}) must stay comfortably under 1,024"
            );
        }
    }
}
