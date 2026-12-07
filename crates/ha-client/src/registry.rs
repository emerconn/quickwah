//! Home Assistant registry data models (entities, areas, floors) and keyword extraction.

use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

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

/// Snapshot of exposed Home Assistant entities, areas, and floors.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HaRegistry {
    /// Exposed conversation entities.
    pub entities: Vec<HaEntity>,
    /// Areas from the area registry.
    pub areas: Vec<HaArea>,
    /// Floors from the floor registry (empty on older HA instances without floor support).
    pub floors: Vec<HaFloor>,
}

impl HaRegistry {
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

        Self {
            entities: entity_map.into_values().collect(),
            areas,
            floors,
        }
    }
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
}
