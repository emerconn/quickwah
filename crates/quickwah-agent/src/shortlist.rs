//! Tool & entity shortlisting to keep active Needle 3 prompts under ~20–24 items.
//!
//! Combines lexical token overlap / substring matching with optional cosine similarity over
//! L2-normalized 3,072-float `probe_pool` embeddings (`cactus_embed`). Designed to match
//! the `ha-client::shortlist` contract so `ha-client` can be plugged in seamlessly.

use serde_json::Value;

use crate::config::{DEFAULT_MAX_ENTITIES, DEFAULT_MAX_TOOLS, HARD_MAX_TOOLS};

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
#[derive(Debug, Clone, PartialEq, Eq)]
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
    /// with resolved area names for entity shortlisting.
    #[must_use]
    pub fn from_ha_registry(registry: &ha_client::HaRegistry) -> Vec<Self> {
        let area_names: std::collections::HashMap<&str, &str> = registry
            .areas
            .iter()
            .map(|a| (a.area_id.as_str(), a.name.as_str()))
            .collect();

        registry
            .entities
            .iter()
            .map(|e| {
                let name = e
                    .name
                    .as_deref()
                    .or(e.friendly_name.as_deref())
                    .or(e.original_name.as_deref())
                    .unwrap_or(e.entity_id.as_str())
                    .to_owned();
                let area = e
                    .area_id
                    .as_deref()
                    .and_then(|id| area_names.get(id).copied())
                    .map(str::to_owned);
                Self {
                    entity_id: e.entity_id.clone(),
                    domain: e.domain.clone(),
                    name,
                    area,
                    aliases: e.aliases.clone(),
                }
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
        let mut scored: Vec<(usize, f32)> = tools
            .iter()
            .enumerate()
            .map(|(idx, tool)| {
                let text = extract_tool_search_text(tool);
                let lex = lexical_score(&query_tokens, query, &text, &[]);
                let emb = match (query_embedding, tool_embeddings.and_then(|e| e.get(idx))) {
                    (Some(q), Some(t)) => cosine_similarity(q, t).max(0.0),
                    _ => 0.0,
                };
                let score = if query_embedding.is_some() && tool_embeddings.is_some() {
                    config.lexical_weight * lex + config.embedding_weight * emb
                } else {
                    lex
                };
                (idx, score)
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

/// Extracts searchable text (name, description, parameter property names) from an `OpenAI` tool JSON.
#[must_use]
pub fn extract_tool_search_text(tool: &Value) -> String {
    let inner = if tool.get("type").and_then(Value::as_str) == Some("function") {
        tool.get("function").unwrap_or(tool)
    } else {
        tool
    };

    let mut parts = Vec::new();
    if let Some(name) = inner.get("name").and_then(Value::as_str) {
        parts.push(split_camel_and_snake(name));
    }
    if let Some(desc) = inner.get("description").and_then(Value::as_str) {
        parts.push(desc.to_owned());
    }
    if let Some(props) = inner
        .get("parameters")
        .and_then(|p| p.get("properties"))
        .and_then(Value::as_object)
    {
        for (k, v) in props {
            parts.push(split_camel_and_snake(k));
            if let Some(d) = v.get("description").and_then(Value::as_str) {
                parts.push(d.to_owned());
            }
        }
    }
    parts.join(" ")
}

fn split_camel_and_snake(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    let mut prev_lower = false;
    for ch in s.chars() {
        if matches!(ch, '_' | '-' | '.' | '/') {
            out.push(' ');
            prev_lower = false;
        } else if ch.is_uppercase() {
            if prev_lower {
                out.push(' ');
            }
            for lower in ch.to_lowercase() {
                out.push(lower);
            }
            prev_lower = false;
        } else {
            out.push(ch);
            prev_lower = ch.is_lowercase() || ch.is_ascii_digit();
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

fn lexical_score(
    query_tokens: &[String],
    raw_query: &str,
    candidate_text: &str,
    aliases: &[String],
) -> f32 {
    if query_tokens.is_empty() {
        return 0.0;
    }

    let cand_lower = candidate_text.to_lowercase();
    let cand_tokens = tokenize(candidate_text);
    let query_lower = raw_query.to_lowercase();

    let mut hits = 0.0f32;
    for qt in query_tokens {
        if cand_tokens.iter().any(|ct| ct == qt) {
            hits += 1.0;
        } else if cand_tokens
            .iter()
            .any(|ct| ct.starts_with(qt.as_str()) || qt.starts_with(ct.as_str()))
        {
            hits += 0.6;
        } else if cand_lower.contains(qt.as_str()) {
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
}
