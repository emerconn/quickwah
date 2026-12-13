//! Confidence-head sigmoid gating (`act` / `confirm` / `refuse`).
//!
//! Implements the three-tier decision policy documented in `docs/NEEDLE_SPEC.md` §5.1:
//! - `confidence >= act`: execute tool call(s) automatically.
//! - `confirm <= confidence < act`: ask the user to confirm before executing.
//! - `confidence < confirm`: refuse gracefully without emitting tool calls.

pub use needle_engine::ENGINE_CONFIDENCE_FLOOR;
use needle_engine::ToolCall;

use crate::config::ConfidenceThresholds;

/// Default refusal message returned when no tool matches or confidence is below threshold.
pub const DEFAULT_REFUSAL_MESSAGE: &str = "Sorry, I'm not sure how to help with that.";

/// Gating decision produced from the model's `confidence_head` sigmoid score.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfidenceDecision {
    /// Confidence is high enough to emit and execute the tool call(s) immediately.
    Act,
    /// Confidence is moderate; ask the user for confirmation before acting.
    Confirm {
        /// Spoken confirmation question returned to the user.
        prompt: String,
    },
    /// Confidence is too low; refuse without emitting tool calls.
    Refuse {
        /// Spoken refusal message returned to the user.
        message: String,
    },
}

/// Evaluates `confidence` against `thresholds` for the proposed (already alias-restored) `calls`.
///
/// Enforces [`ENGINE_CONFIDENCE_FLOOR`] (`0.10`) by default on non-triggered calls when
/// `confidence` is `Some(score)`. When `confidence` is `None` (e.g. a sliced model exported
/// without `confidence_head`), defaults to [`ConfidenceDecision::Act`].
#[must_use]
pub fn evaluate_confidence(
    confidence: Option<f32>,
    thresholds: ConfidenceThresholds,
    calls: &[ToolCall],
) -> ConfidenceDecision {
    evaluate_confidence_with_trigger(confidence, thresholds, calls, false)
}

/// Evaluates `confidence` against `thresholds` with trigger-bypass semantics:
///
/// - Non-triggered calls enforce `thresholds.confirm.max(ENGINE_CONFIDENCE_FLOOR)` (`0.10` floor).
/// - Triggered calls (`triggered == true`) bypass the `0.10` floor and `confirm` threshold unless
///   `thresholds.confirm > ENGINE_CONFIDENCE_FLOOR` was explicitly configured by the user.
#[must_use]
pub fn evaluate_confidence_with_trigger(
    confidence: Option<f32>,
    thresholds: ConfidenceThresholds,
    calls: &[ToolCall],
    triggered: bool,
) -> ConfidenceDecision {
    let Some(score) = confidence else {
        return ConfidenceDecision::Act;
    };

    if score.is_nan() {
        return ConfidenceDecision::Refuse {
            message: DEFAULT_REFUSAL_MESSAGE.to_owned(),
        };
    }

    let effective_confirm = if triggered {
        if thresholds.confirm > ENGINE_CONFIDENCE_FLOOR {
            thresholds.confirm
        } else {
            0.0
        }
    } else {
        thresholds.confirm.max(ENGINE_CONFIDENCE_FLOOR)
    };

    if score < effective_confirm {
        return ConfidenceDecision::Refuse {
            message: DEFAULT_REFUSAL_MESSAGE.to_owned(),
        };
    }

    let effective_act = if triggered && thresholds.confirm <= ENGINE_CONFIDENCE_FLOOR {
        0.0
    } else {
        thresholds.act
    };

    if score < effective_act {
        return ConfidenceDecision::Confirm {
            prompt: format_confirmation_question(calls),
        };
    }

    ConfidenceDecision::Act
}

/// Formats a concise spoken confirmation question describing the proposed tool call(s).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn format_confirmation_question(calls: &[ToolCall]) -> String {
    let Some(first) = calls.first() else {
        return DEFAULT_REFUSAL_MESSAGE.to_owned();
    };

    let target = extract_target_label(first);
    let intent_name = first
        .name
        .split_once("__")
        .map_or(first.name.as_str(), |(_, intent)| intent);
    let action = match intent_name {
        "HassTurnOn" | "hass_turn_on" | "turn_on" => format!("turn on {target}"),
        "HassTurnOff" | "hass_turn_off" | "turn_off" => format!("turn off {target}"),
        "HassLightSet" | "hass_light_set" | "set_lights" | "adjust_lights" => {
            if target == "that device" {
                "adjust the lights".to_owned()
            } else {
                format!("adjust {target}")
            }
        }
        "HassClimateSetTemperature" | "hass_climate_set_temperature" | "set_temperature" => {
            if let Some(temp) = first.arguments.get("temperature") {
                format!("set {target} to {temp} degrees")
            } else {
                format!("adjust {target}")
            }
        }
        "set_thermostat_mode" => {
            if let Some(mode) = first
                .arguments
                .get("mode")
                .and_then(serde_json::Value::as_str)
            {
                format!("set the thermostat to {mode}")
            } else {
                "change the thermostat mode".to_owned()
            }
        }
        "adjust_thermostat" => {
            if let Some(dir) = first
                .arguments
                .get("direction")
                .and_then(serde_json::Value::as_str)
            {
                format!("make the thermostat {dir}")
            } else {
                "adjust the thermostat".to_owned()
            }
        }
        "set_lock" => {
            let verb = first
                .arguments
                .get("state")
                .or_else(|| first.arguments.get("action"))
                .and_then(serde_json::Value::as_str)
                .map(str::to_ascii_lowercase);
            let door = if target == "that device" {
                "the door".to_owned()
            } else {
                target
            };
            match verb.as_deref() {
                Some("unlock" | "unlocked") => format!("unlock {door}"),
                _ => format!("lock {door}"),
            }
        }
        "run_scene" => {
            if let Some(scene) = first
                .arguments
                .get("scene")
                .or_else(|| first.arguments.get("name"))
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                format!("activate the {scene} scene")
            } else {
                "activate that scene".to_owned()
            }
        }
        "control_media" => {
            let media_action = first
                .arguments
                .get("action")
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            match (media_action, target.as_str()) {
                (Some(act), "that device") => format!("{act} media playback"),
                (Some(act), t) => format!("{act} media on {t}"),
                (None, "that device") => "control media playback".to_owned(),
                (None, t) => format!("control media on {t}"),
            }
        }
        "control_vacuum" => {
            if let Some(act) = first
                .arguments
                .get("action")
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                format!("{act} the vacuum")
            } else {
                "control the vacuum".to_owned()
            }
        }
        "HassLock" | "hass_lock" => format!("lock {target}"),
        "HassUnlock" | "hass_unlock" => format!("unlock {target}"),
        "HassCoverOpen" | "hass_cover_open" => format!("open {target}"),
        "HassCoverClose" | "hass_cover_close" => format!("close {target}"),
        other => format!("run {other} on {target}"),
    };

    if calls.len() > 1 {
        format!(
            "Just to confirm, did you want me to {action} (and {} other action{})?",
            calls.len() - 1,
            if calls.len() == 2 { "" } else { "s" }
        )
    } else {
        format!("Just to confirm, did you want me to {action}?")
    }
}

fn extract_target_label(call: &ToolCall) -> String {
    if let Some(name) = call
        .arguments
        .get("name")
        .or_else(|| call.arguments.get("door"))
        .or_else(|| call.arguments.get("target"))
        .and_then(serde_json::Value::as_str)
    {
        if !name.trim().is_empty() {
            return format!("the {}", name.trim());
        }
    }
    if let Some(area) = call
        .arguments
        .get("area")
        .or_else(|| call.arguments.get("area_name"))
        .or_else(|| call.arguments.get("room"))
        .and_then(serde_json::Value::as_str)
    {
        if !area.trim().is_empty() {
            return format!("the {}", area.trim());
        }
    }
    "that device".to_owned()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn sample_call() -> ToolCall {
        ToolCall {
            name: "HassTurnOn".to_owned(),
            arguments: json!({"name": "kitchen lights"}),
        }
    }

    #[test]
    fn high_confidence_acts() {
        let decision = evaluate_confidence(
            Some(0.85),
            ConfidenceThresholds::new(0.70, 0.35),
            &[sample_call()],
        );
        assert_eq!(decision, ConfidenceDecision::Act);
    }

    #[test]
    fn medium_confidence_confirms() {
        let decision = evaluate_confidence(
            Some(0.50),
            ConfidenceThresholds::new(0.70, 0.35),
            &[sample_call()],
        );
        assert_eq!(
            decision,
            ConfidenceDecision::Confirm {
                prompt: "Just to confirm, did you want me to turn on the kitchen lights?"
                    .to_owned()
            }
        );
    }

    #[test]
    fn low_confidence_refuses() {
        let decision = evaluate_confidence(
            Some(0.20),
            ConfidenceThresholds::new(0.70, 0.35),
            &[sample_call()],
        );
        assert_eq!(
            decision,
            ConfidenceDecision::Refuse {
                message: DEFAULT_REFUSAL_MESSAGE.to_owned()
            }
        );
    }

    #[test]
    fn missing_confidence_defaults_to_act() {
        let decision = evaluate_confidence(None, ConfidenceThresholds::default(), &[sample_call()]);
        assert_eq!(decision, ConfidenceDecision::Act);
    }

    #[test]
    fn nan_confidence_refuses() {
        let decision = evaluate_confidence(
            Some(f32::NAN),
            ConfidenceThresholds::default(),
            &[sample_call()],
        );
        assert!(matches!(decision, ConfidenceDecision::Refuse { .. }));
    }

    #[test]
    fn engine_floor_enforced_by_default_and_bypassed_when_triggered() {
        let defaults = ConfidenceThresholds::default();
        // Non-triggered score below 0.10 floor -> Refuse.
        assert_eq!(
            evaluate_confidence_with_trigger(Some(0.08), defaults, &[sample_call()], false),
            ConfidenceDecision::Refuse {
                message: DEFAULT_REFUSAL_MESSAGE.to_owned()
            }
        );
        // Non-triggered score at/above 0.10 floor -> Act.
        assert_eq!(
            evaluate_confidence_with_trigger(Some(0.15), defaults, &[sample_call()], false),
            ConfidenceDecision::Act
        );
        // Triggered score below 0.10 floor -> bypasses floor and Acts.
        assert_eq!(
            evaluate_confidence_with_trigger(Some(0.05), defaults, &[sample_call()], true),
            ConfidenceDecision::Act
        );
        // Triggered call with explicit user confirm threshold > 0.10 still respects user threshold.
        let strict = ConfidenceThresholds::new(0.70, 0.35);
        assert_eq!(
            evaluate_confidence_with_trigger(Some(0.20), strict, &[sample_call()], true),
            ConfidenceDecision::Refuse {
                message: DEFAULT_REFUSAL_MESSAGE.to_owned()
            }
        );
    }

    #[test]
    fn confirmation_questions_cover_cactus_parity_tools() {
        let cases = [
            (
                ToolCall {
                    name: "adjust_lights".to_owned(),
                    arguments: json!({"area": "kitchen", "direction": "dimmer"}),
                },
                "Just to confirm, did you want me to adjust the kitchen?",
            ),
            (
                ToolCall {
                    name: "set_thermostat_mode".to_owned(),
                    arguments: json!({"mode": "cool"}),
                },
                "Just to confirm, did you want me to set the thermostat to cool?",
            ),
            (
                ToolCall {
                    name: "adjust_thermostat".to_owned(),
                    arguments: json!({"direction": "warmer"}),
                },
                "Just to confirm, did you want me to make the thermostat warmer?",
            ),
            (
                ToolCall {
                    name: "set_lock".to_owned(),
                    arguments: json!({"door": "front door", "state": "lock"}),
                },
                "Just to confirm, did you want me to lock the front door?",
            ),
            (
                ToolCall {
                    name: "run_scene".to_owned(),
                    arguments: json!({"scene": "movie night"}),
                },
                "Just to confirm, did you want me to activate the movie night scene?",
            ),
            (
                ToolCall {
                    name: "control_media".to_owned(),
                    arguments: json!({"action": "pause", "area": "living room"}),
                },
                "Just to confirm, did you want me to pause media on the living room?",
            ),
            (
                ToolCall {
                    name: "control_vacuum".to_owned(),
                    arguments: json!({"action": "dock"}),
                },
                "Just to confirm, did you want me to dock the vacuum?",
            ),
        ];
        for (call, expected) in cases {
            assert_eq!(format_confirmation_question(&[call]), expected);
        }
    }
}
