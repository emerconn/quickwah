//! Home Assistant registry data models (entities, areas, floors) and keyword extraction.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::shortlist::{EntityLexicalTerms, build_entity_lexical_terms_with_maps};

/// An exposed Home Assistant entity from the entity registry and state machine.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HaEntity {
    /// Full entity ID (e.g. `"light.kitchen_ceiling"`).
    pub entity_id: String,
    /// Domain prefix parsed from `entity_id` (e.g. `"light"`).
    pub domain: String,
    /// User-customized entity registry name, if set.
    pub name: Option<String>,
    /// Original integration-provided name, if set.
    pub original_name: Option<String>,
    /// Friendly name from `get_states` attributes, if set.
    pub friendly_name: Option<String>,
    /// Optional area ID from the entity registry.
    pub area_id: Option<String>,
    /// Configured conversation aliases for the entity.
    pub aliases: Vec<String>,
    /// Current state string from `get_states` (e.g. `"on"`, `"21.5"`), if available.
    pub state: Option<String>,
}

impl HaEntity {
    /// Returns the preferred human-readable display name for this entity.
    #[must_use]
    pub fn display_name(&self) -> &str {
        self.name
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                self.friendly_name
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
            })
            .or_else(|| {
                self.original_name
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
            })
            .unwrap_or(self.entity_id.as_str())
    }
}

/// A Home Assistant area from `config/area_registry/list`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HaArea {
    /// Unique area identifier (e.g. `"kitchen"`).
    pub area_id: String,
    /// Human-readable area name (e.g. `"Kitchen"`).
    pub name: String,
    /// Optional floor identifier this area belongs to.
    pub floor_id: Option<String>,
    /// Configured aliases for the area.
    pub aliases: Vec<String>,
}

/// A Home Assistant floor from `config/floor_registry/list`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HaFloor {
    /// Unique floor identifier (e.g. `"downstairs"`).
    pub floor_id: String,
    /// Human-readable floor name (e.g. `"Downstairs"`).
    pub name: String,
    /// Configured aliases for the floor.
    pub aliases: Vec<String>,
}

/// Precomputed lightweight summary of an exposed Home Assistant entity with
/// its resolved area name.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HaEntitySummary {
    /// Full entity ID (e.g. `"light.kitchen_ceiling"`).
    pub entity_id: String,
    /// Entity domain (e.g. `"light"`).
    pub domain: String,
    /// Preferred display or friendly name (e.g. `"Kitchen Ceiling"`).
    pub name: String,
    /// Optional resolved area name (e.g. `"Kitchen"`).
    pub area: Option<String>,
    /// Configured voice aliases.
    pub aliases: Vec<String>,
}

/// Snapshot of exposed Home Assistant entities, areas, and floors, together with
/// precomputed [`HaEntitySummary`] entries and pre-tokenized [`EntityLexicalTerms`]
/// for zero-allocation per-turn shortlisting.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(from = "HaRegistrySerde")]
pub struct HaRegistry {
    /// Exposed conversation entities.
    pub entities: Vec<HaEntity>,
    /// Areas from the area registry.
    pub areas: Vec<HaArea>,
    /// Floors from the floor registry (empty on older HA instances without floor support).
    pub floors: Vec<HaFloor>,
    /// Precomputed lightweight entity summaries shared via `Arc::clone` across turns.
    #[serde(skip)]
    entity_summaries: Arc<Vec<HaEntitySummary>>,
    /// Pre-normalized and pre-tokenized lexical lookup terms index-aligned with `entities`.
    #[serde(skip)]
    entity_lexical_terms: Arc<Vec<EntityLexicalTerms>>,
}

#[derive(Deserialize)]
struct HaRegistrySerde {
    entities: Vec<HaEntity>,
    areas: Vec<HaArea>,
    floors: Vec<HaFloor>,
}

impl From<HaRegistrySerde> for HaRegistry {
    fn from(raw: HaRegistrySerde) -> Self {
        Self::new(raw.entities, raw.areas, raw.floors)
    }
}

impl Default for HaRegistry {
    fn default() -> Self {
        Self {
            entities: Vec::new(),
            areas: Vec::new(),
            floors: Vec::new(),
            entity_summaries: Arc::new(Vec::new()),
            entity_lexical_terms: Arc::new(Vec::new()),
        }
    }
}

impl PartialEq for HaRegistry {
    fn eq(&self, other: &Self) -> bool {
        self.entities == other.entities && self.areas == other.areas && self.floors == other.floors
    }
}

impl Eq for HaRegistry {}

impl HaRegistry {
    /// Constructs a [`HaRegistry`] snapshot and precomputes its cached entity
    /// summaries and pre-tokenized lexical lookup terms.
    #[must_use]
    pub fn new(entities: Vec<HaEntity>, areas: Vec<HaArea>, floors: Vec<HaFloor>) -> Self {
        let (entity_summaries, entity_lexical_terms) = build_caches(&entities, &areas, &floors);
        Self {
            entities,
            areas,
            floors,
            entity_summaries,
            entity_lexical_terms,
        }
    }

    /// Recomputes the cached entity summaries and pre-tokenized lexical lookup
    /// terms from the current `entities`, `areas`, and `floors`.
    pub fn rebuild_cache(&mut self) {
        let (entity_summaries, entity_lexical_terms) =
            build_caches(&self.entities, &self.areas, &self.floors);
        self.entity_summaries = entity_summaries;
        self.entity_lexical_terms = entity_lexical_terms;
    }

    /// Returns a shared handle (`Arc::clone`) to the precomputed entity summaries.
    #[must_use]
    pub fn entity_summaries(&self) -> Arc<Vec<HaEntitySummary>> {
        Arc::clone(&self.entity_summaries)
    }

    /// Returns a borrowed slice of the precomputed entity summaries.
    #[must_use]
    pub fn entity_summaries_slice(&self) -> &[HaEntitySummary] {
        &self.entity_summaries
    }

    /// Returns a shared handle (`Arc::clone`) to the pre-tokenized lexical lookup
    /// terms (index-aligned with `self.entities` and `self.entity_summaries()`).
    #[must_use]
    pub fn entity_lexical_terms(&self) -> Arc<Vec<EntityLexicalTerms>> {
        Arc::clone(&self.entity_lexical_terms)
    }

    /// Returns a borrowed slice of the pre-tokenized lexical lookup terms.
    #[must_use]
    pub fn entity_lexical_terms_slice(&self) -> &[EntityLexicalTerms] {
        &self.entity_lexical_terms
    }
    /// Looks up an area by `area_id`.
    #[must_use]
    pub fn area_by_id(&self, area_id: &str) -> Option<&HaArea> {
        self.areas.iter().find(|area| area.area_id == area_id)
    }

    /// Looks up a floor by `floor_id`.
    #[must_use]
    pub fn floor_by_id(&self, floor_id: &str) -> Option<&HaFloor> {
        self.floors.iter().find(|floor| floor.floor_id == floor_id)
    }

    /// Extracts, cleans, deduplicates, and sorts all biasing keywords from the
    /// registry (entity names/aliases/friendly names, area names/aliases, floor
    /// names/aliases) merged with `extra_keywords`.
    #[must_use]
    pub fn keywords(&self, extra_keywords: &[String]) -> Vec<String> {
        let mut raw_keywords: Vec<String> = Vec::new();

        for entity in &self.entities {
            if let Some(name) = &entity.name {
                raw_keywords.push(name.clone());
            }
            if let Some(original_name) = &entity.original_name {
                raw_keywords.push(original_name.clone());
            }
            if let Some(friendly_name) = &entity.friendly_name {
                raw_keywords.push(friendly_name.clone());
            }
            raw_keywords.extend(entity.aliases.iter().cloned());
        }

        for area in &self.areas {
            raw_keywords.push(area.name.clone());
            raw_keywords.extend(area.aliases.iter().cloned());
        }

        for floor in &self.floors {
            raw_keywords.push(floor.name.clone());
            raw_keywords.extend(floor.aliases.iter().cloned());
        }

        raw_keywords.extend(extra_keywords.iter().cloned());

        clean_and_dedupe_keywords(raw_keywords)
    }

    /// Parses a [`HaRegistry`] from the raw Home Assistant WebSocket command responses.
    pub(crate) fn from_ws_responses(
        expose_resp: &Value,
        entity_reg_resp: &Value,
        area_reg_resp: &Value,
        floor_reg_resp: &Value,
        states_resp: &Value,
    ) -> Self {
        let exposed_ids = extract_exposed_conversation_entities(expose_resp);
        let mut entity_map: BTreeMap<String, HaEntity> = BTreeMap::new();

        if let Some(entities) = result_array(entity_reg_resp) {
            for entity in entities {
                let Some(entity_id) = entity.get("entity_id").and_then(Value::as_str) else {
                    continue;
                };
                if !exposed_ids.contains(entity_id) {
                    continue;
                }
                let entry = entity_map
                    .entry(entity_id.to_owned())
                    .or_insert_with(|| new_entity_stub(entity_id));
                entry.name = opt_non_empty_str(entity.get("name"));
                entry.original_name = opt_non_empty_str(entity.get("original_name"));
                entry.area_id = opt_non_empty_str(entity.get("area_id"));
                entry.aliases = extract_str_array(entity.get("aliases"));
            }
        }

        if let Some(states) = result_array(states_resp) {
            for state in states {
                let Some(entity_id) = state.get("entity_id").and_then(Value::as_str) else {
                    continue;
                };
                if !exposed_ids.contains(entity_id) {
                    continue;
                }
                let entry = entity_map
                    .entry(entity_id.to_owned())
                    .or_insert_with(|| new_entity_stub(entity_id));
                entry.friendly_name = opt_non_empty_str(
                    state
                        .get("attributes")
                        .and_then(|attrs| attrs.get("friendly_name")),
                );
                entry.state = opt_non_empty_str(state.get("state"));
            }
        }

        let mut areas = Vec::new();
        if let Some(raw_areas) = result_array(area_reg_resp) {
            for area in raw_areas {
                let Some(name) = opt_non_empty_str(area.get("name")) else {
                    continue;
                };
                let area_id =
                    opt_non_empty_str(area.get("area_id")).unwrap_or_else(|| name.to_lowercase());
                areas.push(HaArea {
                    area_id,
                    name,
                    floor_id: opt_non_empty_str(area.get("floor_id")),
                    aliases: extract_str_array(area.get("aliases")),
                });
            }
        }

        let mut floors = Vec::new();
        if floor_reg_resp
            .get("success")
            .and_then(Value::as_bool)
            .unwrap_or(false)
            && let Some(raw_floors) = result_array(floor_reg_resp)
        {
            for floor in raw_floors {
                let Some(name) = opt_non_empty_str(floor.get("name")) else {
                    continue;
                };
                let floor_id =
                    opt_non_empty_str(floor.get("floor_id")).unwrap_or_else(|| name.to_lowercase());
                floors.push(HaFloor {
                    floor_id,
                    name,
                    aliases: extract_str_array(floor.get("aliases")),
                });
            }
        }

        Self::new(entity_map.into_values().collect(), areas, floors)
    }
}

fn build_caches(
    entities: &[HaEntity],
    areas: &[HaArea],
    floors: &[HaFloor],
) -> (Arc<Vec<HaEntitySummary>>, Arc<Vec<EntityLexicalTerms>>) {
    let mut areas_by_id: HashMap<&str, &HaArea> = HashMap::with_capacity(areas.len());
    for area in areas {
        areas_by_id.entry(area.area_id.as_str()).or_insert(area);
    }

    let mut floors_by_id: HashMap<&str, &HaFloor> = HashMap::with_capacity(floors.len());
    for floor in floors {
        floors_by_id.entry(floor.floor_id.as_str()).or_insert(floor);
    }

    let mut summaries = Vec::with_capacity(entities.len());
    let mut lexical_terms = Vec::with_capacity(entities.len());

    for entity in entities {
        let area_name = entity
            .area_id
            .as_deref()
            .and_then(|id| areas_by_id.get(id).copied())
            .map(|a| a.name.clone());

        summaries.push(HaEntitySummary {
            entity_id: entity.entity_id.clone(),
            domain: entity.domain.clone(),
            name: entity.display_name().to_owned(),
            area: area_name,
            aliases: entity.aliases.clone(),
        });

        lexical_terms.push(build_entity_lexical_terms_with_maps(
            entity,
            &areas_by_id,
            &floors_by_id,
        ));
    }

    (Arc::new(summaries), Arc::new(lexical_terms))
}

/// Cleans, deduplicates (case-insensitively), and sorts a list of keyword candidates.
///
/// Filters out empty strings, single-character noise, and strings without any
/// alphanumeric characters.
#[must_use]
pub fn clean_and_dedupe_keywords(candidates: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut seen_lower = HashSet::new();
    let mut out = Vec::new();

    for raw in candidates {
        let trimmed = raw.trim();
        if trimmed.chars().count() < 2 {
            continue;
        }
        if !trimmed.chars().any(char::is_alphanumeric) {
            continue;
        }
        let lower = trimmed.to_lowercase();
        if seen_lower.insert(lower) {
            out.push(trimmed.to_owned());
        }
    }

    out.sort();
    out
}

fn new_entity_stub(entity_id: &str) -> HaEntity {
    let domain = entity_id
        .split_once('.')
        .map_or_else(String::new, |(d, _)| d.to_owned());
    HaEntity {
        entity_id: entity_id.to_owned(),
        domain,
        name: None,
        original_name: None,
        friendly_name: None,
        area_id: None,
        aliases: Vec::new(),
        state: None,
    }
}

fn extract_exposed_conversation_entities(resp: &Value) -> HashSet<String> {
    let mut exposed = HashSet::new();
    let Some(result) = resp.get("result") else {
        return exposed;
    };

    let map = result
        .get("exposed_entities")
        .and_then(Value::as_object)
        .or_else(|| result.as_object());

    if let Some(entries) = map {
        for (entity_id, assistants) in entries {
            if assistants
                .get("conversation")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                exposed.insert(entity_id.clone());
            }
        }
    }

    exposed
}

fn result_array(resp: &Value) -> Option<&Vec<Value>> {
    resp.get("result").and_then(Value::as_array)
}

fn opt_non_empty_str(val: Option<&Value>) -> Option<String> {
    val.and_then(Value::as_str).map(ToOwned::to_owned)
}

fn extract_str_array(val: Option<&Value>) -> Vec<String> {
    val.and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(ToOwned::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_and_dedupe_filters_and_sorts() {
        let cleaned = clean_and_dedupe_keywords([
            "  Kitchen  ".to_owned(),
            "kitchen".to_owned(),
            "KITCHEN".to_owned(),
            String::new(),
            "a".to_owned(),
            "---".to_owned(),
            "Living Room".to_owned(),
            "Thermostat".to_owned(),
        ]);
        assert_eq!(cleaned, vec!["Kitchen", "Living Room", "Thermostat"]);
    }

    #[test]
    fn entity_display_name_priority() {
        let mut e = HaEntity {
            entity_id: "light.kitchen".to_owned(),
            domain: "light".to_owned(),
            name: Some("Ceiling".to_owned()),
            original_name: Some("Original".to_owned()),
            friendly_name: Some("Friendly".to_owned()),
            area_id: None,
            aliases: Vec::new(),
            state: None,
        };
        assert_eq!(e.display_name(), "Ceiling");
        e.name = None;
        assert_eq!(e.display_name(), "Friendly");
        e.friendly_name = None;
        assert_eq!(e.display_name(), "Original");
        e.original_name = None;
        assert_eq!(e.display_name(), "light.kitchen");
    }

    #[test]
    fn cached_summaries_and_lexical_terms_share_arc_and_resolve_areas() {
        let reg = HaRegistry::new(
            vec![
                HaEntity {
                    entity_id: "light.kitchen_ceiling".to_owned(),
                    domain: "light".to_owned(),
                    name: Some("Kitchen Ceiling".to_owned()),
                    original_name: Some("Original Ceiling".to_owned()),
                    friendly_name: Some("Friendly Ceiling".to_owned()),
                    area_id: Some("kitchen".to_owned()),
                    aliases: vec!["Counter Lights".to_owned()],
                    state: Some("on".to_owned()),
                },
                HaEntity {
                    entity_id: "climate.hallway".to_owned(),
                    domain: "climate".to_owned(),
                    name: None,
                    original_name: None,
                    friendly_name: Some("Hallway Thermostat".to_owned()),
                    area_id: Some("unknown_area".to_owned()),
                    aliases: vec![],
                    state: None,
                },
            ],
            vec![HaArea {
                area_id: "kitchen".to_owned(),
                name: "Kitchen".to_owned(),
                floor_id: Some("downstairs".to_owned()),
                aliases: vec!["Galley".to_owned()],
            }],
            vec![HaFloor {
                floor_id: "downstairs".to_owned(),
                name: "Downstairs".to_owned(),
                aliases: vec!["First Floor".to_owned()],
            }],
        );

        let s1 = reg.entity_summaries();
        let s2 = reg.entity_summaries();
        assert!(Arc::ptr_eq(&s1, &s2));
        assert_eq!(s1.len(), 2);
        assert_eq!(
            s1[0],
            HaEntitySummary {
                entity_id: "light.kitchen_ceiling".to_owned(),
                domain: "light".to_owned(),
                name: "Kitchen Ceiling".to_owned(),
                area: Some("Kitchen".to_owned()),
                aliases: vec!["Counter Lights".to_owned()],
            }
        );
        assert_eq!(
            s1[1],
            HaEntitySummary {
                entity_id: "climate.hallway".to_owned(),
                domain: "climate".to_owned(),
                name: "Hallway Thermostat".to_owned(),
                area: None,
                aliases: vec![],
            }
        );

        let t1 = reg.entity_lexical_terms();
        let t2 = reg.entity_lexical_terms();
        assert!(Arc::ptr_eq(&t1, &t2));
        assert_eq!(t1.len(), 2);
        assert!(t1[0].dedup_tokens.contains(&"galley".to_owned()));
        assert!(t1[0].dedup_tokens.contains(&"downstairs".to_owned()));
        assert!(t1[0].dedup_tokens.contains(&"counter".to_owned()));
    }

    #[test]
    fn rebuild_cache_and_serde_roundtrip_keep_caches_in_sync() {
        let mut reg = HaRegistry::new(
            vec![HaEntity {
                entity_id: "light.office".to_owned(),
                domain: "light".to_owned(),
                name: Some("Desk Lamp".to_owned()),
                original_name: None,
                friendly_name: None,
                area_id: Some("office".to_owned()),
                aliases: vec!["Work Light".to_owned()],
                state: None,
            }],
            vec![HaArea {
                area_id: "office".to_owned(),
                name: "Office".to_owned(),
                floor_id: None,
                aliases: vec!["Study".to_owned()],
            }],
            vec![],
        );

        let old_summaries = reg.entity_summaries();
        let old_terms = reg.entity_lexical_terms();

        reg.areas[0].name = "Home Office".to_owned();
        reg.entities[0].aliases.push("Studio Lamp".to_owned());
        reg.rebuild_cache();

        let new_summaries = reg.entity_summaries();
        let new_terms = reg.entity_lexical_terms();
        assert!(!Arc::ptr_eq(&old_summaries, &new_summaries));
        assert!(!Arc::ptr_eq(&old_terms, &new_terms));
        assert_eq!(new_summaries[0].area.as_deref(), Some("Home Office"));
        assert!(new_terms[0].dedup_tokens.contains(&"studio".to_owned()));

        // Serde roundtrip must also repopulate caches automatically.
        let json = serde_json::to_string(&reg).unwrap();
        let decoded: HaRegistry = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, reg);
        assert_eq!(
            decoded.entity_summaries_slice(),
            reg.entity_summaries_slice()
        );
        assert_eq!(
            decoded.entity_lexical_terms_slice(),
            reg.entity_lexical_terms_slice()
        );
    }
}
