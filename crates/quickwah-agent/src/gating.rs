//! Confidence-head sigmoid gating (`act` / `confirm` / `refuse`).
//!
//! Implements the three-tier decision policy documented in `docs/NEEDLE_SPEC.md` §5.1:
//! - `confidence >= act`: execute tool call(s) automatically.
//! - `confirm <= confidence < act`: ask the user to confirm before executing.
//! - `confidence < confirm`: refuse gracefully without emitting tool calls.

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
/// When `confidence` is `None` (e.g. a sliced model exported without `confidence_head`),
/// defaults to [`ConfidenceDecision::Act`].
#[must_use]
pub fn evaluate_confidence(
    confidence: Option<f32>,
    thresholds: ConfidenceThresholds,
    calls: &[ToolCall],
) -> ConfidenceDecision {
    let Some(score) = confidence else {
        return ConfidenceDecision::Act;
    };

    if score.is_nan() || score < thresholds.confirm {
        return ConfidenceDecision::Refuse {
            message: DEFAULT_REFUSAL_MESSAGE.to_owned(),
        };
    }

    if score < thresholds.act {
        return ConfidenceDecision::Confirm {
            prompt: format_confirmation_question(calls),
        };
    }

    ConfidenceDecision::Act
}

/// Formats a concise spoken confirmation question describing the proposed tool call(s).
#[must_use]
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
        "HassLightSet" | "hass_light_set" | "set_lights" => format!("adjust {target}"),
        "HassClimateSetTemperature" | "hass_climate_set_temperature" => {
            if let Some(temp) = first.arguments.get("temperature") {
                format!("set {target} to {temp} degrees")
            } else {
                format!("adjust {target}")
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
}
