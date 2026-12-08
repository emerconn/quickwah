//! Hybrid lexical + embedding shortlisting for Home Assistant tools and entities.
//!
//! Needle 3's tool-calling accuracy degrades past roughly 24 tools/entities in
//! the active prompt. This module ranks candidate tools and exposed Home
//! Assistant entities by combining normalized lexical/fuzzy matching (names,
//! aliases, areas, floors, domains) with cosine similarity over L2-normalized
//! 3,072-float `probe_pool` embeddings (`cactus_embed`), keeping the active
//! shortlist capped at `<= 24` items.
//!
//! The shortlister is intentionally decoupled from `needle-engine`: callers
//! pass precomputed embeddings (or implement [`TextEmbedder`]) so `ha-client`
//! stays lightweight and fast to test.

use std::collections::{HashMap, HashSet};

use anyhow::Result;

use crate::registry::{HaArea, HaEntity, HaEntitySummary, HaFloor, HaRegistry};

/// Default maximum number of tools kept in an active prompt.
pub const DEFAULT_MAX_TOOLS: usize = 20;

/// Default maximum number of entities kept in an active prompt.
pub const DEFAULT_MAX_ENTITIES: usize = 20;

/// Hard upper bound on shortlisted tools or entities to preserve Needle 3 accuracy.
pub const MAX_SHORTLIST_CAP: usize = 24;

/// Expected dimensionality of Needle 3 `probe_pool` / `cactus_embed` vectors.
pub const PROBE_EMBED_DIM: usize = 3072;

/// Configuration for hybrid lexical + embedding shortlisting.
#[derive(Clone, Debug, PartialEq)]
pub struct ShortlistConfig {
    /// Maximum items to return (clamped to [`MAX_SHORTLIST_CAP`] = 24).
    pub max_items: usize,
    /// Weight applied to the lexical similarity score in `[0.0, 1.0]`.
    pub lexical_weight: f32,
    /// Weight applied to the embedding similarity score in `[0.0, 1.0]`.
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
    /// Default configuration for tool shortlisting (`max_items = 20`).
    #[must_use]
    pub fn for_tools() -> Self {
        Self {
            max_items: DEFAULT_MAX_TOOLS,
            ..Self::default()
        }
    }

    /// Default configuration for entity shortlisting (`max_items = 20`).
    #[must_use]
    pub fn for_entities() -> Self {
        Self {
            max_items: DEFAULT_MAX_ENTITIES,
            ..Self::default()
        }
    }

    /// Returns the effective item cap, always `<= MAX_SHORTLIST_CAP` (24).
    #[must_use]
    pub fn effective_max_items(&self) -> usize {
        self.max_items.min(MAX_SHORTLIST_CAP)
    }
}

/// A pre-normalized and pre-tokenized phrase for zero-allocation lexical scoring.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrecomputedPhrase {
    /// Normalized lowercase alphanumeric text separated by single spaces.
    pub normalized: String,
    /// Pre-split whitespace tokens of `normalized`.
    pub tokens: Vec<String>,
}

impl PrecomputedPhrase {
    /// Normalizes and tokenizes `raw` once.
    #[must_use]
    pub fn from_raw(raw: &str) -> Self {
        let normalized = normalize_text(raw);
        let tokens = tokenize(&normalized)
            .into_iter()
            .map(ToOwned::to_owned)
            .collect();
        Self { normalized, tokens }
    }
}

/// Pre-normalized and pre-tokenized lexical lookup terms for a single entity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntityLexicalTerms {
    /// Primary searchable phrase (entity names, domain, `entity_id`, aliases, area, floor).
    pub primary: PrecomputedPhrase,
    /// Individual non-empty alias phrases (entity names, aliases, area/floor names and aliases).
    pub aliases: Vec<PrecomputedPhrase>,
    /// Deduplicated union of all tokens across `primary` and `aliases`.
    pub dedup_tokens: Vec<String>,
}

impl EntityLexicalTerms {
    pub(crate) fn from_fields(primary_text: &str, raw_aliases: &[String]) -> Self {
        let primary = PrecomputedPhrase::from_raw(primary_text);
        let mut aliases = Vec::with_capacity(raw_aliases.len());
        let mut seen: HashSet<String> = HashSet::new();
        let mut dedup_tokens: Vec<String> = Vec::new();

        for tok in &primary.tokens {
            if seen.insert(tok.clone()) {
                dedup_tokens.push(tok.clone());
            }
        }

        for raw_alias in raw_aliases {
            let phrase = PrecomputedPhrase::from_raw(raw_alias);
            if phrase.normalized.is_empty() {
                continue;
            }
            for tok in &phrase.tokens {
                if seen.insert(tok.clone()) {
                    dedup_tokens.push(tok.clone());
                }
            }
            aliases.push(phrase);
        }

        Self {
            primary,
            aliases,
            dedup_tokens,
        }
    }
}

/// A candidate item (e.g. a tool definition) to rank during shortlisting.
#[derive(Clone, Debug)]
pub struct ShortlistCandidate<'a, T> {
    /// Underlying item reference.
    pub item: &'a T,
    /// Primary searchable text (e.g. tool name + description).
    pub text: &'a str,
    /// Additional aliases, synonyms, or tags for lexical matching.
    pub aliases: &'a [String],
    /// Optional precomputed embedding (e.g. 3,072-float L2-normalized `cactus_embed`).
    pub embedding: Option<&'a [f32]>,
}

/// Optional lightweight embedding provider decoupled from `needle-engine`.
pub trait TextEmbedder {
    /// Produces an embedding vector for `text`.
    fn embed(&self, text: &str) -> Result<Vec<f32>>;
}

/// Computes cosine similarity between two equal-length float vectors, returning
/// a value in `[-1.0, 1.0]` (or `0.0` if empty, mismatched, or zero-norm).
#[must_use]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }

    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;

    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }

    if norm_a <= 1e-12 || norm_b <= 1e-12 {
        return 0.0;
    }

    let cos = dot / (norm_a.sqrt() * norm_b.sqrt());
    if !cos.is_finite() {
        return 0.0;
    }

    (cos as f32).clamp(-1.0, 1.0)
}

/// Shortlists candidate tools (or arbitrary items) for `query`, returning the
/// indices into `candidates` ordered by descending hybrid relevance score.
///
/// Always returns at most `config.max_items.min(MAX_SHORTLIST_CAP)` indices.
#[must_use]
pub fn shortlist_tools<T>(
    candidates: &[ShortlistCandidate<'_, T>],
    query: &str,
    query_embedding: Option<&[f32]>,
    config: &ShortlistConfig,
) -> Vec<usize> {
    let cap = config.effective_max_items();
    if cap == 0 || candidates.is_empty() {
        return Vec::new();
    }

    let query_norm = normalize_text(query);
    let query_tokens = tokenize(&query_norm);

    let mut scored: Vec<(usize, f32)> = candidates
        .iter()
        .enumerate()
        .map(|(idx, cand)| {
            let lex = lexical_score_candidate(&query_norm, &query_tokens, cand.text, cand.aliases);
            let score = combine_scores(lex, query_embedding, cand.embedding, config);
            (idx, score)
        })
        .collect();

    sort_scored_indices(&mut scored);
    scored.truncate(cap);
    scored.into_iter().map(|(idx, _)| idx).collect()
}

/// Shortlists exposed Home Assistant entities from `registry` for `query`,
/// combining lexical matching across entity names, aliases, domains, areas,
/// and floors with optional cosine similarity over precomputed entity embeddings.
///
/// Uses the registry's pre-tokenized [`EntityLexicalTerms`] cache to avoid
/// per-entity string allocations on every turn.
///
/// Always returns at most `config.max_items.min(MAX_SHORTLIST_CAP)` entities.
#[must_use]
#[allow(clippy::implicit_hasher)]
pub fn shortlist_entities<'a>(
    registry: &'a HaRegistry,
    query: &str,
    query_embedding: Option<&[f32]>,
    entity_embeddings: Option<&HashMap<String, Vec<f32>>>,
    config: &ShortlistConfig,
) -> Vec<&'a HaEntity> {
    shortlist_entity_indices(registry, query, query_embedding, entity_embeddings, config)
        .into_iter()
        .map(|idx| &registry.entities[idx])
        .collect()
}

/// Shortlists precomputed [`HaEntitySummary`] entries from `registry` for `query`,
/// using the registry's pre-tokenized lexical lookup terms and optional entity embeddings.
///
/// Always returns at most `config.max_items.min(MAX_SHORTLIST_CAP)` summaries.
#[must_use]
#[allow(clippy::implicit_hasher)]
pub fn shortlist_entity_summaries<'a>(
    registry: &'a HaRegistry,
    query: &str,
    query_embedding: Option<&[f32]>,
    entity_embeddings: Option<&HashMap<String, Vec<f32>>>,
    config: &ShortlistConfig,
) -> Vec<&'a HaEntitySummary> {
    let summaries = registry.entity_summaries_slice();
    shortlist_entity_indices(registry, query, query_embedding, entity_embeddings, config)
        .into_iter()
        .filter_map(|idx| summaries.get(idx))
        .collect()
}

fn shortlist_entity_indices(
    registry: &HaRegistry,
    query: &str,
    query_embedding: Option<&[f32]>,
    entity_embeddings: Option<&HashMap<String, Vec<f32>>>,
    config: &ShortlistConfig,
) -> Vec<usize> {
    let cap = config.effective_max_items();
    if cap == 0 || registry.entities.is_empty() {
        return Vec::new();
    }

    let query_norm = normalize_text(query);
    let query_tokens = tokenize(&query_norm);
    let cached_terms = registry.entity_lexical_terms_slice();
    let use_cache = cached_terms.len() == registry.entities.len();

    let mut scored: Vec<(usize, f32)> = registry
        .entities
        .iter()
        .enumerate()
        .map(|(idx, entity)| {
            let lex = if use_cache {
                lexical_score_precomputed(&query_norm, &query_tokens, &cached_terms[idx])
            } else {
                let (primary_text, aliases) = build_entity_search_fields(registry, entity);
                lexical_score_candidate(&query_norm, &query_tokens, &primary_text, &aliases)
            };
            let emb = entity_embeddings
                .and_then(|map| map.get(&entity.entity_id))
                .map(Vec::as_slice);
            let score = combine_scores(lex, query_embedding, emb, config);
            (idx, score)
        })
        .collect();

    sort_scored_indices(&mut scored);
    scored.truncate(cap);
    scored.into_iter().map(|(idx, _)| idx).collect()
}

/// Builds a canonical descriptive string for an entity (incorporating its area
/// and floor when available), suitable for embedding with [`TextEmbedder`].
#[must_use]
pub fn entity_embedding_text(registry: &HaRegistry, entity: &HaEntity) -> String {
    let (primary, aliases) = build_entity_search_fields(registry, entity);
    if aliases.is_empty() {
        primary
    } else {
        format!("{primary} ({})", aliases.join(", "))
    }
}

/// Precomputes embeddings for every entity in `registry` using `embedder`.
pub fn embed_registry_entities<E: TextEmbedder>(
    registry: &HaRegistry,
    embedder: &E,
) -> Result<HashMap<String, Vec<f32>>> {
    let mut out = HashMap::with_capacity(registry.entities.len());
    for entity in &registry.entities {
        let text = entity_embedding_text(registry, entity);
        let vec = embedder.embed(&text)?;
        out.insert(entity.entity_id.clone(), vec);
    }
    Ok(out)
}

pub(crate) fn build_entity_lexical_terms_with_maps(
    entity: &HaEntity,
    areas_by_id: &HashMap<&str, &HaArea>,
    floors_by_id: &HashMap<&str, &HaFloor>,
) -> EntityLexicalTerms {
    let (primary_text, aliases) =
        build_entity_search_fields_with_maps(entity, areas_by_id, floors_by_id);
    EntityLexicalTerms::from_fields(&primary_text, &aliases)
}

fn build_entity_search_fields_with_maps(
    entity: &HaEntity,
    areas_by_id: &HashMap<&str, &HaArea>,
    floors_by_id: &HashMap<&str, &HaFloor>,
) -> (String, Vec<String>) {
    let mut parts: Vec<String> = Vec::new();
    let mut aliases: Vec<String> = Vec::new();

    if let Some(name) = &entity.name {
        parts.push(name.clone());
        aliases.push(name.clone());
    }
    if let Some(friendly) = &entity.friendly_name {
        parts.push(friendly.clone());
        aliases.push(friendly.clone());
    }
    if let Some(orig) = &entity.original_name {
        parts.push(orig.clone());
        aliases.push(orig.clone());
    }

    parts.push(entity.domain.clone());
    parts.push(entity.entity_id.replace(['.', '_'], " "));

    for alias in &entity.aliases {
        parts.push(alias.clone());
        aliases.push(alias.clone());
    }

    if let Some(area_id) = &entity.area_id {
        if let Some(area) = areas_by_id.get(area_id.as_str()).copied() {
            parts.push(area.name.clone());
            aliases.push(area.name.clone());
            for alias in &area.aliases {
                parts.push(alias.clone());
                aliases.push(alias.clone());
            }
            if let Some(floor_id) = &area.floor_id
                && let Some(floor) = floors_by_id.get(floor_id.as_str()).copied()
            {
                parts.push(floor.name.clone());
                aliases.push(floor.name.clone());
                for alias in &floor.aliases {
                    parts.push(alias.clone());
                    aliases.push(alias.clone());
                }
            }
        } else {
            parts.push(area_id.replace('_', " "));
        }
    }

    (parts.join(" "), aliases)
}

fn build_entity_search_fields(registry: &HaRegistry, entity: &HaEntity) -> (String, Vec<String>) {
    let mut parts: Vec<String> = Vec::new();
    let mut aliases: Vec<String> = Vec::new();

    if let Some(name) = &entity.name {
        parts.push(name.clone());
        aliases.push(name.clone());
    }
    if let Some(friendly) = &entity.friendly_name {
        parts.push(friendly.clone());
        aliases.push(friendly.clone());
    }
    if let Some(orig) = &entity.original_name {
        parts.push(orig.clone());
        aliases.push(orig.clone());
    }

    parts.push(entity.domain.clone());
    parts.push(entity.entity_id.replace(['.', '_'], " "));

    for alias in &entity.aliases {
        parts.push(alias.clone());
        aliases.push(alias.clone());
    }

    if let Some(area_id) = &entity.area_id {
        if let Some(area) = registry.area_by_id(area_id) {
            parts.push(area.name.clone());
            aliases.push(area.name.clone());
            for alias in &area.aliases {
                parts.push(alias.clone());
                aliases.push(alias.clone());
            }
            if let Some(floor_id) = &area.floor_id
                && let Some(floor) = registry.floor_by_id(floor_id)
            {
                parts.push(floor.name.clone());
                aliases.push(floor.name.clone());
                for alias in &floor.aliases {
                    parts.push(alias.clone());
                    aliases.push(alias.clone());
                }
            }
        } else {
            parts.push(area_id.replace('_', " "));
        }
    }

    (parts.join(" "), aliases)
}

fn combine_scores(
    lexical_score: f32,
    query_embedding: Option<&[f32]>,
    candidate_embedding: Option<&[f32]>,
    config: &ShortlistConfig,
) -> f32 {
    let lex = sanitize_score(lexical_score);
    let lex_w = config.lexical_weight.max(0.0);
    let emb_w = config.embedding_weight.max(0.0);

    if let (Some(q_emb), Some(c_emb)) = (query_embedding, candidate_embedding)
        && !q_emb.is_empty()
        && q_emb.len() == c_emb.len()
    {
        let cos = cosine_similarity(q_emb, c_emb);
        // Map cosine similarity [-1, 1] monotonically to [0, 1].
        let emb_score = f32::midpoint(cos, 1.0);
        return sanitize_score(lex_w * lex + emb_w * emb_score);
    }

    sanitize_score(lex_w * lex)
}

fn sanitize_score(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

fn sort_scored_indices(scored: &mut [(usize, f32)]) {
    scored.sort_by(|(idx_a, score_a), (idx_b, score_b)| {
        score_b.total_cmp(score_a).then_with(|| idx_a.cmp(idx_b))
    });
}

/// Normalizes text to lowercase alphanumeric tokens separated by single spaces.
fn normalize_text(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev_space = true;

    for ch in input.chars() {
        if ch.is_alphanumeric() {
            for lower in ch.to_lowercase() {
                out.push(lower);
            }
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }

    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn tokenize(normalized: &str) -> Vec<&str> {
    normalized.split_whitespace().collect()
}

fn lexical_score_precomputed(
    query_norm: &str,
    query_tokens: &[&str],
    terms: &EntityLexicalTerms,
) -> f32 {
    if query_tokens.is_empty() {
        return 0.0;
    }

    let mut best = score_precomputed_phrase(query_norm, query_tokens, &terms.primary);

    for alias in &terms.aliases {
        let alias_score = score_precomputed_phrase(query_norm, query_tokens, alias);
        if alias_score > best {
            best = alias_score;
        }
    }

    let bag_score = token_overlap_score(query_tokens, &terms.dedup_tokens);
    if bag_score > best {
        best = bag_score;
    }

    best.clamp(0.0, 1.0)
}

fn score_precomputed_phrase(
    query_norm: &str,
    query_tokens: &[&str],
    phrase: &PrecomputedPhrase,
) -> f32 {
    let cand_norm = phrase.normalized.as_str();
    if cand_norm.is_empty() {
        return 0.0;
    }
    if query_norm == cand_norm {
        return 1.0;
    }

    let mut score: f32 = 0.0;
    if cand_norm.len() >= 2 && contains_phrase(query_norm, cand_norm) {
        let coverage = (cand_norm.len() as f32 / query_norm.len().max(1) as f32).min(1.0);
        score = score.max(0.80 + 0.15 * coverage);
    } else if query_norm.len() >= 2 && contains_phrase(cand_norm, query_norm) {
        let coverage = (query_norm.len() as f32 / cand_norm.len().max(1) as f32).min(1.0);
        score = score.max(0.75 + 0.15 * coverage);
    }

    score.max(token_overlap_score(query_tokens, &phrase.tokens))
}

fn lexical_score_candidate(
    query_norm: &str,
    query_tokens: &[&str],
    primary_text: &str,
    aliases: &[String],
) -> f32 {
    if query_tokens.is_empty() {
        return 0.0;
    }

    let primary_norm = normalize_text(primary_text);
    let mut best = score_phrase_pair(query_norm, query_tokens, &primary_norm);

    // Check individual aliases (an exact or phrase alias match should rank very high).
    let mut combined_tokens: Vec<String> = tokenize(&primary_norm)
        .into_iter()
        .map(ToOwned::to_owned)
        .collect();

    for alias in aliases {
        let alias_norm = normalize_text(alias);
        if alias_norm.is_empty() {
            continue;
        }
        let alias_score = score_phrase_pair(query_norm, query_tokens, &alias_norm);
        if alias_score > best {
            best = alias_score;
        }
        for tok in tokenize(&alias_norm) {
            combined_tokens.push(tok.to_owned());
        }
    }

    // Also score against the deduplicated union of tokens across primary + aliases,
    // so queries spanning e.g. area + domain + alias ("galley ceiling light") match strongly.
    let mut seen = HashSet::new();
    let dedup_tokens: Vec<&str> = combined_tokens
        .iter()
        .map(String::as_str)
        .filter(|tok| seen.insert(*tok))
        .collect();
    let bag_score = token_overlap_score(query_tokens, &dedup_tokens);
    if bag_score > best {
        best = bag_score;
    }

    best.clamp(0.0, 1.0)
}

fn score_phrase_pair(query_norm: &str, query_tokens: &[&str], cand_norm: &str) -> f32 {
    if cand_norm.is_empty() {
        return 0.0;
    }
    if query_norm == cand_norm {
        return 1.0;
    }

    let mut score: f32 = 0.0;
    if cand_norm.len() >= 2 && contains_phrase(query_norm, cand_norm) {
        // Candidate phrase appears verbatim as a word-bounded phrase in the query.
        let coverage = (cand_norm.len() as f32 / query_norm.len().max(1) as f32).min(1.0);
        score = score.max(0.80 + 0.15 * coverage);
    } else if query_norm.len() >= 2 && contains_phrase(cand_norm, query_norm) {
        let coverage = (query_norm.len() as f32 / cand_norm.len().max(1) as f32).min(1.0);
        score = score.max(0.75 + 0.15 * coverage);
    }

    let cand_tokens = tokenize(cand_norm);
    score.max(token_overlap_score(query_tokens, &cand_tokens))
}

/// Checks whether `needle` appears in `haystack` on whitespace/string boundaries.
fn contains_phrase(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() || needle.len() > haystack.len() {
        return false;
    }
    let bytes = haystack.as_bytes();
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(needle) {
        let abs = start + pos;
        let left_ok = abs == 0 || bytes[abs - 1] == b' ';
        let right_idx = abs + needle.len();
        let right_ok = right_idx == bytes.len() || bytes[right_idx] == b' ';
        if left_ok && right_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

fn token_overlap_score<S: AsRef<str>>(query_tokens: &[&str], cand_tokens: &[S]) -> f32 {
    if query_tokens.is_empty() || cand_tokens.is_empty() {
        return 0.0;
    }

    let mut query_match_sum = 0.0_f32;
    let mut matched_cand_count = 0usize;

    for &q_tok in query_tokens {
        let best_tok = cand_tokens
            .iter()
            .map(|c_tok| single_token_similarity(q_tok, c_tok.as_ref()))
            .fold(0.0_f32, f32::max);
        query_match_sum += best_tok;
    }

    for c_tok in cand_tokens {
        let c_str = c_tok.as_ref();
        if query_tokens
            .iter()
            .any(|&q_tok| single_token_similarity(q_tok, c_str) >= 0.6)
        {
            matched_cand_count += 1;
        }
    }

    let recall = query_match_sum / query_tokens.len() as f32;
    let precision = matched_cand_count as f32 / cand_tokens.len() as f32;

    // Weight recall higher than precision since voice utterances often contain
    // carrier words ("please turn on the ..."), while precision breaks ties.
    (0.80 * recall + 0.20 * precision).clamp(0.0, 0.95)
}

fn single_token_similarity(a: &str, b: &str) -> f32 {
    if a == b {
        return 1.0;
    }
    let min_len = a.chars().count().min(b.chars().count());
    if min_len >= 3 && (a.starts_with(b) || b.starts_with(a)) {
        return 0.78;
    }
    if min_len >= 4 {
        let max_dist = if min_len >= 7 { 2 } else { 1 };
        if bounded_levenshtein(a, b, max_dist).is_some() {
            return 0.65;
        }
    }
    0.0
}

/// Computes Levenshtein edit distance if it is `<= max_dist`, else `None`.
fn bounded_levenshtein(a: &str, b: &str, max_dist: usize) -> Option<usize> {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let m = a_chars.len();
    let n = b_chars.len();

    if m.abs_diff(n) > max_dist {
        return None;
    }

    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];

    for (i, &ca) in a_chars.iter().enumerate() {
        curr[0] = i + 1;
        let mut row_min = curr[0];
        for (j, &cb) in b_chars.iter().enumerate() {
            let cost = usize::from(ca != cb);
            let del = prev[j + 1] + 1;
            let ins = curr[j] + 1;
            let sub = prev[j] + cost;
            let best = del.min(ins).min(sub);
            curr[j + 1] = best;
            row_min = row_min.min(best);
        }
        if row_min > max_dist {
            return None;
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    (prev[n] <= max_dist).then_some(prev[n])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::{HaArea, HaFloor};

    fn make_unit_vec(dim: usize, hot_index: usize) -> Vec<f32> {
        let mut v = vec![0.0_f32; dim];
        v[hot_index] = 1.0;
        v
    }

    #[test]
    fn cosine_similarity_handles_unit_orthogonal_opposite_and_edge_cases() {
        let a = make_unit_vec(PROBE_EMBED_DIM, 0);
        let b = make_unit_vec(PROBE_EMBED_DIM, 0);
        let c = make_unit_vec(PROBE_EMBED_DIM, 1);
        let neg: Vec<f32> = a.iter().map(|x| -x).collect();

        assert!((cosine_similarity(&a, &b) - 1.0).abs() < 1e-6);
        assert!(cosine_similarity(&a, &c).abs() < 1e-6);
        assert!((cosine_similarity(&a, &neg) + 1.0).abs() < 1e-6);
        assert!(cosine_similarity(&[], &[]).abs() < 1e-6);
        assert!(cosine_similarity(&[1.0, 0.0], &[1.0]).abs() < 1e-6);
        assert!(cosine_similarity(&[0.0; 4], &[1.0, 0.0, 0.0, 0.0]).abs() < 1e-6);
    }

    #[test]
    fn shortlist_tools_enforces_hard_cap_at_24() {
        let items: Vec<String> = (0..50).map(|i| format!("tool_{i}")).collect();
        let candidates: Vec<ShortlistCandidate<'_, String>> = items
            .iter()
            .map(|name| ShortlistCandidate {
                item: name,
                text: name.as_str(),
                aliases: &[],
                embedding: None,
            })
            .collect();

        // Default cap is 20.
        let default_res = shortlist_tools(&candidates, "tool", None, &ShortlistConfig::for_tools());
        assert_eq!(default_res.len(), DEFAULT_MAX_TOOLS);

        // Requesting > 24 is clamped to MAX_SHORTLIST_CAP (24).
        let huge_cfg = ShortlistConfig {
            max_items: 100,
            ..ShortlistConfig::default()
        };
        let capped_res = shortlist_tools(&candidates, "tool", None, &huge_cfg);
        assert_eq!(capped_res.len(), MAX_SHORTLIST_CAP);
    }

    #[test]
    fn shortlist_tools_reranks_with_3072_embeddings() {
        let tools = [
            ("hass_turn_on", "Turn on a device or light"),
            ("hass_climate_set", "Set thermostat temperature"),
            ("hass_media_pause", "Pause media playback"),
        ];
        let e0 = make_unit_vec(PROBE_EMBED_DIM, 10);
        let e1 = make_unit_vec(PROBE_EMBED_DIM, 20);
        let e2 = make_unit_vec(PROBE_EMBED_DIM, 30);
        let embs = [e0, e1, e2];

        let candidates: Vec<ShortlistCandidate<'_, (&str, &str)>> = tools
            .iter()
            .enumerate()
            .map(|(i, t)| ShortlistCandidate {
                item: t,
                text: t.1,
                aliases: &[],
                embedding: Some(embs[i].as_slice()),
            })
            .collect();

        // Semantic query with zero lexical overlap ("it is freezing in here")
        // should rank `hass_climate_set` (index 1) first via embedding cosine similarity.
        let query_emb = make_unit_vec(PROBE_EMBED_DIM, 20);
        let cfg = ShortlistConfig {
            max_items: 3,
            lexical_weight: 0.5,
            embedding_weight: 0.5,
        };
        let ranked = shortlist_tools(
            &candidates,
            "it is freezing in here",
            Some(&query_emb),
            &cfg,
        );
        assert_eq!(ranked[0], 1);
    }

    #[test]
    fn shortlist_entities_matches_aliases_areas_and_floors_and_caps_at_20() {
        let mut entities = Vec::new();
        for i in 0..30 {
            entities.push(HaEntity {
                entity_id: format!("sensor.filler_{i}"),
                domain: "sensor".to_owned(),
                name: Some(format!("Filler Sensor {i}")),
                original_name: None,
                friendly_name: None,
                area_id: None,
                aliases: vec![],
                state: Some("ok".to_owned()),
            });
        }
        entities.push(HaEntity {
            entity_id: "light.kitchen_ceiling".to_owned(),
            domain: "light".to_owned(),
            name: Some("Ceiling".to_owned()),
            original_name: Some("Kitchen Light".to_owned()),
            friendly_name: Some("Kitchen Ceiling".to_owned()),
            area_id: Some("kitchen".to_owned()),
            aliases: vec!["Counter Lights".to_owned()],
            state: Some("off".to_owned()),
        });
        entities.push(HaEntity {
            entity_id: "climate.living_room".to_owned(),
            domain: "climate".to_owned(),
            name: Some("Main Thermostat".to_owned()),
            original_name: None,
            friendly_name: None,
            area_id: Some("living_room".to_owned()),
            aliases: vec!["Heater".to_owned()],
            state: Some("21".to_owned()),
        });

        let registry = HaRegistry::new(
            entities,
            vec![
                HaArea {
                    area_id: "kitchen".to_owned(),
                    name: "Kitchen".to_owned(),
                    floor_id: Some("downstairs".to_owned()),
                    aliases: vec!["Galley".to_owned()],
                },
                HaArea {
                    area_id: "living_room".to_owned(),
                    name: "Living Room".to_owned(),
                    floor_id: Some("downstairs".to_owned()),
                    aliases: vec!["Lounge".to_owned()],
                },
            ],
            vec![HaFloor {
                floor_id: "downstairs".to_owned(),
                name: "Downstairs".to_owned(),
                aliases: vec!["First Floor".to_owned()],
            }],
        );

        let cfg = ShortlistConfig::for_entities();

        // Match via area alias ("galley") + domain ("light").
        let res = shortlist_entities(&registry, "turn on the galley lights", None, None, &cfg);
        assert_eq!(res.len(), DEFAULT_MAX_ENTITIES);
        assert_eq!(res[0].entity_id, "light.kitchen_ceiling");

        // Match via entity alias ("counter lights").
        let res_alias = shortlist_entities(&registry, "dim the counter lights", None, None, &cfg);
        assert_eq!(res_alias[0].entity_id, "light.kitchen_ceiling");

        // Match via fuzzy typo ("thermostt" -> "thermostat").
        let res_fuzzy = shortlist_entities(&registry, "set the thermostt to 22", None, None, &cfg);
        assert_eq!(res_fuzzy[0].entity_id, "climate.living_room");
    }

    #[test]
    fn shortlist_entities_reranks_with_embeddings() {
        let registry = HaRegistry::new(
            vec![
                HaEntity {
                    entity_id: "light.bedroom".to_owned(),
                    domain: "light".to_owned(),
                    name: Some("Bedroom Lamp".to_owned()),
                    original_name: None,
                    friendly_name: None,
                    area_id: None,
                    aliases: vec![],
                    state: None,
                },
                HaEntity {
                    entity_id: "climate.bedroom".to_owned(),
                    domain: "climate".to_owned(),
                    name: Some("Bedroom AC".to_owned()),
                    original_name: None,
                    friendly_name: None,
                    area_id: None,
                    aliases: vec![],
                    state: None,
                },
            ],
            vec![],
            vec![],
        );

        let mut embs = HashMap::new();
        embs.insert(
            "light.bedroom".to_owned(),
            make_unit_vec(PROBE_EMBED_DIM, 1),
        );
        embs.insert(
            "climate.bedroom".to_owned(),
            make_unit_vec(PROBE_EMBED_DIM, 2),
        );

        let query_emb = make_unit_vec(PROBE_EMBED_DIM, 2);
        let cfg = ShortlistConfig {
            max_items: 2,
            lexical_weight: 0.4,
            embedding_weight: 0.6,
        };

        let res = shortlist_entities(
            &registry,
            "it is too hot in the bedroom",
            Some(&query_emb),
            Some(&embs),
            &cfg,
        );
        assert_eq!(res[0].entity_id, "climate.bedroom");
    }

    #[test]
    fn precomputed_lexical_score_matches_uncached_scoring_bit_exact() {
        let registry = HaRegistry::new(
            vec![
                HaEntity {
                    entity_id: "light.kitchen_ceiling".to_owned(),
                    domain: "light".to_owned(),
                    name: Some("Ceiling".to_owned()),
                    original_name: Some("Kitchen Light".to_owned()),
                    friendly_name: Some("Kitchen Ceiling".to_owned()),
                    area_id: Some("kitchen".to_owned()),
                    aliases: vec!["Counter Lights".to_owned(), "  ".to_owned()],
                    state: Some("off".to_owned()),
                },
                HaEntity {
                    entity_id: "climate.living_room".to_owned(),
                    domain: "climate".to_owned(),
                    name: Some("Main Thermostat".to_owned()),
                    original_name: None,
                    friendly_name: None,
                    area_id: Some("living_room".to_owned()),
                    aliases: vec!["Heater".to_owned()],
                    state: Some("21".to_owned()),
                },
                HaEntity {
                    entity_id: "switch.garage_door".to_owned(),
                    domain: "switch".to_owned(),
                    name: None,
                    original_name: None,
                    friendly_name: None,
                    area_id: Some("unmapped_garage".to_owned()),
                    aliases: vec![],
                    state: None,
                },
            ],
            vec![
                HaArea {
                    area_id: "kitchen".to_owned(),
                    name: "Kitchen".to_owned(),
                    floor_id: Some("downstairs".to_owned()),
                    aliases: vec!["Galley".to_owned()],
                },
                HaArea {
                    area_id: "living_room".to_owned(),
                    name: "Living Room".to_owned(),
                    floor_id: Some("downstairs".to_owned()),
                    aliases: vec!["Lounge".to_owned()],
                },
            ],
            vec![HaFloor {
                floor_id: "downstairs".to_owned(),
                name: "Downstairs".to_owned(),
                aliases: vec!["First Floor".to_owned()],
            }],
        );

        let queries = [
            "",
            "   !!! ",
            "Kitchen Ceiling",
            "turn on the galley lights",
            "dim the counter lights",
            "set the thermostt to 22",
            "first floor heater",
            "unmapped garage switch",
            "lounge",
        ];

        let cached_terms = registry.entity_lexical_terms_slice();
        assert_eq!(cached_terms.len(), registry.entities.len());

        for query in queries {
            let query_norm = normalize_text(query);
            let query_tokens = tokenize(&query_norm);
            for (entity, terms) in registry.entities.iter().zip(cached_terms.iter()) {
                let (primary_text, aliases) = build_entity_search_fields(&registry, entity);
                let uncached =
                    lexical_score_candidate(&query_norm, &query_tokens, &primary_text, &aliases);
                let cached = lexical_score_precomputed(&query_norm, &query_tokens, terms);
                assert_eq!(
                    cached.to_bits(),
                    uncached.to_bits(),
                    "score mismatch for query={query:?}, entity={}",
                    entity.entity_id
                );
            }
        }
    }

    #[test]
    fn shortlist_entity_summaries_matches_shortlist_entities_and_updates_on_rebuild() {
        let mut registry = HaRegistry::new(
            vec![
                HaEntity {
                    entity_id: "light.kitchen".to_owned(),
                    domain: "light".to_owned(),
                    name: Some("Kitchen Ceiling".to_owned()),
                    original_name: None,
                    friendly_name: None,
                    area_id: Some("kitchen".to_owned()),
                    aliases: vec!["Counter Lights".to_owned()],
                    state: Some("on".to_owned()),
                },
                HaEntity {
                    entity_id: "climate.living_room".to_owned(),
                    domain: "climate".to_owned(),
                    name: Some("Main Thermostat".to_owned()),
                    original_name: None,
                    friendly_name: None,
                    area_id: Some("living_room".to_owned()),
                    aliases: vec!["Heater".to_owned()],
                    state: Some("21".to_owned()),
                },
            ],
            vec![
                HaArea {
                    area_id: "kitchen".to_owned(),
                    name: "Kitchen".to_owned(),
                    floor_id: None,
                    aliases: vec!["Galley".to_owned()],
                },
                HaArea {
                    area_id: "living_room".to_owned(),
                    name: "Living Room".to_owned(),
                    floor_id: None,
                    aliases: vec![],
                },
            ],
            vec![],
        );

        let cfg = ShortlistConfig::for_entities();
        let entities = shortlist_entities(&registry, "turn on the galley", None, None, &cfg);
        let summaries =
            shortlist_entity_summaries(&registry, "turn on the galley", None, None, &cfg);
        let entity_ids: Vec<&str> = entities.iter().map(|e| e.entity_id.as_str()).collect();
        let summary_ids: Vec<&str> = summaries.iter().map(|s| s.entity_id.as_str()).collect();
        assert_eq!(summary_ids, entity_ids);
        assert_eq!(summaries[0].entity_id, "light.kitchen");
        assert_eq!(summaries[0].area.as_deref(), Some("Kitchen"));

        // Update aliases and rebuild cache; new alias must immediately rank first.
        registry.entities[1]
            .aliases
            .push("Fireplace Blower".to_owned());
        registry.rebuild_cache();

        let updated =
            shortlist_entity_summaries(&registry, "turn on the fireplace blower", None, None, &cfg);
        assert_eq!(updated[0].entity_id, "climate.living_room");
        assert_eq!(updated[0].area.as_deref(), Some("Living Room"));
    }
}
