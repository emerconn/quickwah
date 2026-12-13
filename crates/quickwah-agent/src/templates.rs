//! Fast templated confirmations for Home Assistant action intents and natural reply
//! formatting for query/state intents.
//!
//! After Home Assistant executes a tool call and sends the `role: "tool"` result back to
//! `/v1/chat/completions`, simple action commands (`HassTurnOn`, `HassTurnOff`, `HassLightSet`,
//! `HassClimateSetTemperature`, etc.) return an instant spoken confirmation without running a
//! second autoregressive LLM pass. Query/state intents (`HassGetState`, weather, time, timers)
//! are formatted as natural spoken answers (or fall back to the model when unstructured).

use serde_json::Value;

/// Whether a Home Assistant tool represents a state-mutating action or an information query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntentKind {
    /// State-mutating command eligible for a fast templated confirmation.
    Action,
    /// Read-only / informational query requiring a natural reply with the retrieved state.
    Query,
}

/// Paired tool invocation and its execution result from the `role: "tool"` turn.
#[derive(Debug, Clone)]
pub struct ExecutedToolCall {
    /// Original Home Assistant tool name (e.g. `"HassTurnOn"` or `"HassGetState"`).
    pub name: String,
    /// Parsed arguments object passed to the tool call.
    pub arguments: Value,
    /// Raw string content from the `role: "tool"` message.
    pub result_raw: String,
    /// Parsed JSON value of `result_raw`, if valid JSON.
    pub result_json: Option<Value>,
}

/// Resolution of a `role: "tool"` follow-up turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FollowupResolution {
    /// Fast templated confirmation for action command(s); skips a second model pass.
    FastConfirmation(String),
    /// Natural spoken reply formatted from structured query/state tool output.
    NaturalQueryReply(String),
    /// Unstructured query output that should be passed to the model for natural reply formatting.
    NeedsModelReply,
}

/// Strips an optional Home Assistant `<domain>__` tool prefix (e.g.
/// `climate__HassClimateSetTemperature` -> `HassClimateSetTemperature`).
fn strip_domain_prefix(tool_name: &str) -> &str {
    let trimmed = tool_name.trim();
    trimmed
        .split_once("__")
        .map_or(trimmed, |(_, intent)| intent)
}

/// Classifies a tool name (original `PascalCase` or normalized `snake_case`) as `Action` or `Query`.
#[must_use]
pub fn classify_intent(tool_name: &str) -> IntentKind {
    let lower = strip_domain_prefix(tool_name).to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "hassgetstate"
            | "hass_get_state"
            | "hassgetcurrentdate"
            | "hass_get_current_date"
            | "hassgetcurrenttime"
            | "hass_get_current_time"
            | "hassgetweather"
            | "hass_get_weather"
            | "hasstimerstatus"
            | "hass_timer_status"
            | "hassshoppinglistgetitems"
            | "hass_shopping_list_get_items"
            | "hasslistitems"
            | "hass_list_items"
            | "getlivecontext"
            | "get_live_context"
    ) || lower.starts_with("get_")
        || lower.starts_with("hassget")
        || lower.starts_with("hass_get_")
        || lower.contains("_get_")
        || lower.starts_with("query_")
        || lower.starts_with("fetch_")
        || lower.starts_with("check_")
        || lower.ends_with("_status")
        || lower.ends_with("status")
        || lower.contains("weather")
    {
        IntentKind::Query
    } else {
        IntentKind::Action
    }
}

/// Resolves a batch of executed tool calls from a `role: "tool"` follow-up turn.
#[must_use]
pub fn resolve_tool_followup(calls: &[ExecutedToolCall]) -> FollowupResolution {
    if calls.is_empty() {
        return FollowupResolution::FastConfirmation("Done.".to_owned());
    }

    let has_query = calls
        .iter()
        .any(|c| classify_intent(&c.name) == IntentKind::Query);

    if !has_query {
        let mut successes = Vec::new();
        let mut first_error: Option<String> = None;
        for call in calls {
            if let Some(err) = extract_error_message(call) {
                if first_error.is_none() {
                    first_error = Some(err);
                }
            } else {
                let msg = format_action_confirmation(call);
                if !successes.contains(&msg) {
                    successes.push(msg);
                }
            }
        }
        if !successes.is_empty() {
            return FollowupResolution::FastConfirmation(successes.join(" "));
        }
        return FollowupResolution::FastConfirmation(
            first_error.unwrap_or_else(|| "Sorry, I couldn't complete that action.".to_owned()),
        );
    }

    let mut formatted = Vec::with_capacity(calls.len());
    for call in calls {
        if classify_intent(&call.name) == IntentKind::Action {
            formatted.push(format_action_confirmation(call));
        } else if let Some(reply) = format_query_reply(call) {
            formatted.push(reply);
        } else {
            return FollowupResolution::NeedsModelReply;
        }
    }
    FollowupResolution::NaturalQueryReply(formatted.join(" "))
}

/// Formats a fast templated confirmation for a single executed action tool call.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn format_action_confirmation(call: &ExecutedToolCall) -> String {
    if let Some(err_msg) = extract_error_message(call) {
        return err_msg;
    }

    // If HA already provided an explicit plain speech string, prefer it when concise.
    if let Some(speech) = extract_ha_speech(call.result_json.as_ref()) {
        return speech;
    }

    let target = extract_target(&call.arguments, call.result_json.as_ref());
    let lower = strip_domain_prefix(&call.name).to_ascii_lowercase();

    match lower.as_str() {
        "hassturnon" | "hass_turn_on" | "turn_on" => match target {
            Some(t) => format!("Turned on {t}."),
            None => "Turned it on.".to_owned(),
        },
        "hassturnoff" | "hass_turn_off" | "turn_off" => match target {
            Some(t) => format!("Turned off {t}."),
            None => "Turned it off.".to_owned(),
        },
        "hasslightset" | "hass_light_set" | "set_lights" => {
            format_light_set(&call.arguments, target.as_deref())
        }
        "adjust_lights" => format_adjust_lights(&call.arguments, target.as_deref()),
        "hassclimatesettemperature" | "hass_climate_set_temperature" | "set_temperature" => {
            let temp = call.arguments.get("temperature").and_then(value_as_display);
            match (target, temp) {
                (Some(t), Some(v)) => format!("Set {t} to {v} degrees."),
                (None, Some(v)) => format!("Set the temperature to {v} degrees."),
                (Some(t), None) => format!("Updated {t}."),
                (None, None) => "Updated the temperature.".to_owned(),
            }
        }
        "set_thermostat_mode" => {
            if let Some(mode) = call
                .arguments
                .get("mode")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                format!("Set the thermostat to {mode}.")
            } else {
                "Updated the thermostat mode.".to_owned()
            }
        }
        "adjust_thermostat" => format_adjust_thermostat(&call.arguments),
        "set_lock" => format_set_lock(&call.arguments, target.as_deref()),
        "run_scene" => {
            if let Some(scene) = call
                .arguments
                .get("scene")
                .or_else(|| call.arguments.get("name"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                format!("Activated {} scene.", with_the(scene))
            } else {
                "Activated the scene.".to_owned()
            }
        }
        "control_media" => format_control_media(&call.arguments, target.as_deref()),
        "control_vacuum" => format_control_vacuum(&call.arguments),
        "hasssetvolume" | "hass_set_volume" | "set_volume" => {
            let vol = call
                .arguments
                .get("volume_level")
                .or_else(|| call.arguments.get("volume"))
                .and_then(value_as_display);
            match (target, vol) {
                (Some(t), Some(v)) => format!("Set {t} volume to {v}%."),
                (None, Some(v)) => format!("Set the volume to {v}%."),
                (Some(t), None) => format!("Adjusted {t} volume."),
                (None, None) => "Adjusted the volume.".to_owned(),
            }
        }
        "hasscoveropen" | "hass_cover_open" => match target {
            Some(t) => format!("Opened {t}."),
            None => "Opened it.".to_owned(),
        },
        "hasscoverclose" | "hass_cover_close" => match target {
            Some(t) => format!("Closed {t}."),
            None => "Closed it.".to_owned(),
        },
        "hasslock" | "hass_lock" => match target {
            Some(t) => format!("Locked {t}."),
            None => "Locked it.".to_owned(),
        },
        "hassunlock" | "hass_unlock" => match target {
            Some(t) => format!("Unlocked {t}."),
            None => "Unlocked it.".to_owned(),
        },
        "hassmediapause" | "hass_media_pause" => match target {
            Some(t) => format!("Paused {t}."),
            None => "Paused playback.".to_owned(),
        },
        "hassmediaunpause" | "hass_media_unpause" => match target {
            Some(t) => format!("Resumed {t}."),
            None => "Resumed playback.".to_owned(),
        },
        "hassmedianext" | "hass_media_next" => "Skipped to the next track.".to_owned(),
        "hassmediaprevious" | "hass_media_previous" => {
            "Went back to the previous track.".to_owned()
        }
        "hassstarttimer" | "hass_start_timer" => format_timer_start(&call.arguments),
        "hasscanceltimer" | "hass_cancel_timer" => "Cancelled the timer.".to_owned(),
        "hasspausetimer" | "hass_pause_timer" => "Paused the timer.".to_owned(),
        "hassresumetimer" | "hass_resume_timer" => "Resumed the timer.".to_owned(),
        "hasslistadditem" | "hass_list_add_item" => {
            if let Some(item) = call.arguments.get("item").and_then(Value::as_str) {
                format!("Added {item} to the list.")
            } else {
                "Added the item to the list.".to_owned()
            }
        }
        "hasslistcompleteitem" | "hass_list_complete_item" => {
            if let Some(item) = call.arguments.get("item").and_then(Value::as_str) {
                format!("Checked off {item}.")
            } else {
                "Completed the item.".to_owned()
            }
        }
        "hassvacuumstart" | "hass_vacuum_start" => "Started the vacuum.".to_owned(),
        "hassvacuumreturntobase" | "hass_vacuum_return_to_base" => {
            "Sending the vacuum back to its dock.".to_owned()
        }
        _ => match target {
            Some(t) => format!("Done with {t}."),
            None => "Done.".to_owned(),
        },
    }
}

/// Formats a natural spoken reply from structured query/state tool output (e.g. `HassGetState`).
///
/// Returns `None` if the result cannot be cleanly formatted without a model pass.
#[must_use]
pub fn format_query_reply(call: &ExecutedToolCall) -> Option<String> {
    if let Some(err_msg) = extract_error_message(call) {
        return Some(err_msg);
    }

    let json = call.result_json.as_ref()?;

    // 1. Explicit HA speech block (`{"speech": {"plain": {"speech": "..."}}}`).
    if let Some(speech) = extract_ha_speech(Some(json)) {
        return Some(speech);
    }

    // 2. HA Assist `data.success` entity state list (`HassGetState`).
    if let Some(items) = json
        .get("data")
        .and_then(|d| d.get("success"))
        .and_then(Value::as_array)
        .filter(|arr| !arr.is_empty())
    {
        let mut sentences = Vec::new();
        for item in items {
            let name = item
                .get("name")
                .or_else(|| item.get("friendly_name"))
                .or_else(|| item.get("id"))
                .and_then(Value::as_str);
            let state = item.get("state").and_then(value_as_display);
            let unit = item
                .get("unit_of_measurement")
                .or_else(|| {
                    item.get("attributes")
                        .and_then(|a| a.get("unit_of_measurement"))
                })
                .and_then(Value::as_str);

            if let (Some(n), Some(s)) = (name, state) {
                if let Some(u) = unit {
                    sentences.push(format!("{n} is {s} {u}."));
                } else {
                    sentences.push(format!("{n} is {s}."));
                }
            }
        }
        if !sentences.is_empty() {
            return Some(sentences.join(" "));
        }
    }

    // 3. Direct flat state object (`{"name": "...", "state": "...", "unit": "..."}`).
    if let Some(state) = json.get("state").and_then(value_as_display) {
        let name = json
            .get("name")
            .or_else(|| json.get("friendly_name"))
            .or_else(|| call.arguments.get("name"))
            .and_then(Value::as_str);
        let unit = json
            .get("unit")
            .or_else(|| json.get("unit_of_measurement"))
            .and_then(Value::as_str);
        let subject = name.unwrap_or("It");
        return Some(match unit {
            Some(u) => format!("{subject} is {state} {u}."),
            None => format!("{subject} is {state}."),
        });
    }

    // 4. Weather object (`{"temperature": 72, "condition": "sunny", ...}`).
    if let Some(temp) = json.get("temperature").and_then(value_as_display) {
        let unit = json
            .get("temperature_unit")
            .or_else(|| json.get("unit"))
            .and_then(Value::as_str)
            .unwrap_or("degrees");
        let cond = json.get("condition").and_then(Value::as_str);
        return Some(match cond {
            Some(c) => format!("It's currently {temp} {unit} and {c}."),
            None => format!("It's currently {temp} {unit}."),
        });
    }

    // 5. Home Assistant list/todo items (`{"data": {"items": [...]}}` or `{"items": [...]}`).
    if let Some(items) = json
        .get("data")
        .and_then(|d| d.get("items"))
        .or_else(|| json.get("items"))
        .and_then(Value::as_array)
    {
        return Some(format_list_items_reply(items, &call.arguments));
    }

    // 6. Simple single-line `{"result": "..."}` / `{"data": {"result": "..."}}` or `time`/`date`/`remaining`.
    //    Multi-line or oversized blobs (e.g. `GetLiveContext` YAML dumps) fall back to the model.
    for key in ["result", "time", "date", "remaining"] {
        let candidate = json
            .get(key)
            .or_else(|| json.get("data").and_then(|d| d.get(key)))
            .and_then(Value::as_str);
        if let Some(val) = candidate {
            let trimmed = val.trim();
            if !trimmed.is_empty() && !trimmed.contains('\n') && trimmed.len() <= 200 {
                return Some(if trimmed.ends_with('.') {
                    trimmed.to_owned()
                } else {
                    format!("{trimmed}.")
                });
            }
        }
    }

    None
}

fn format_list_items_reply(items: &[Value], args: &Value) -> String {
    let list_name = args
        .get("name")
        .or_else(|| args.get("entity_id"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let mut names = Vec::new();
    for item in items.iter().take(10) {
        let label = item
            .as_str()
            .or_else(|| {
                item.get("summary")
                    .or_else(|| item.get("item"))
                    .or_else(|| item.get("name"))
                    .and_then(Value::as_str)
            })
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(l) = label {
            names.push(l);
        }
    }

    if names.is_empty() {
        return match list_name {
            Some(list) => format!("There are no items on {}.", with_the(list)),
            None => "There are no items on the list.".to_owned(),
        };
    }

    let joined = names.join(", ");
    let suffix = if items.len() > names.len() {
        format!(", and {} more", items.len() - names.len())
    } else {
        String::new()
    };
    match list_name {
        Some(list) => format!("On {}: {joined}{suffix}.", with_the(list)),
        None => format!("On the list: {joined}{suffix}."),
    }
}

/// Returns `true` if `text` appears to be raw JSON or unstripped tool markup that must never be
/// spoken verbatim to TTS.
#[must_use]
pub fn looks_like_raw_json_or_markup(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    if trimmed.contains("<tool_call>")
        || trimmed.contains("</tool_call>")
        || trimmed.contains("<tool_result>")
        || trimmed.contains("</tool_result>")
        || trimmed.contains("<think>")
        || trimmed.contains("</think>")
    {
        return true;
    }
    if ((trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']')))
        && serde_json::from_str::<Value>(trimmed).is_ok()
    {
        return true;
    }
    // Catch truncated JSON envelopes like `{"data":{"result":...`
    trimmed.starts_with("{\"") || trimmed.starts_with("[{\"")
}

/// Safe spoken fallback when a query tool's output is unstructured or multi-line (e.g.
/// `GetLiveContext`) so raw JSON/tool markup is never spoken verbatim to TTS.
#[must_use]
pub fn safe_query_followup_fallback(calls: &[ExecutedToolCall]) -> String {
    for call in calls {
        if let Some(err) = extract_error_message(call) {
            return err;
        }
        if let Some(reply) = format_query_reply(call) {
            return reply;
        }
    }
    for call in calls {
        if let Some(summary) = summarize_live_context_result(call) {
            return summary;
        }
    }
    for call in calls {
        let raw = call.result_raw.trim();
        if !raw.is_empty()
            && !looks_like_raw_json_or_markup(raw)
            && !raw.contains('\n')
            && raw.len() <= 200
        {
            return if raw.ends_with('.') {
                raw.to_owned()
            } else {
                format!("{raw}.")
            };
        }
    }
    "Sorry, I couldn't summarize that information.".to_owned()
}

/// Summarizes up to 5 bulleted `- <name>: <state>` lines from a multi-line `GetLiveContext`
/// `result` payload into concise spoken sentences.
fn summarize_live_context_result(call: &ExecutedToolCall) -> Option<String> {
    let text = call
        .result_json
        .as_ref()
        .and_then(|json| {
            json.get("result")
                .or_else(|| json.get("data").and_then(|d| d.get("result")))
                .and_then(Value::as_str)
        })
        .unwrap_or(call.result_raw.as_str());

    if !text.contains('\n') {
        return None;
    }

    let mut sentences = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        let Some(entry) = trimmed.strip_prefix("- ") else {
            continue;
        };
        let Some((lhs, rhs)) = entry.split_once(':') else {
            continue;
        };
        let subject = lhs.trim();
        let state = rhs.trim();
        if subject.is_empty()
            || state.is_empty()
            || matches!(
                subject.to_ascii_lowercase().as_str(),
                "names" | "domain" | "areas" | "aliases" | "description"
            )
        {
            continue;
        }
        let clean_subject = subject
            .split_once('.')
            .map_or(subject, |(_, entity_part)| entity_part)
            .replace('_', " ");
        sentences.push(format!("{clean_subject} is {state}."));
        if sentences.len() >= 5 {
            break;
        }
    }

    if sentences.is_empty() {
        None
    } else {
        Some(sentences.join(" "))
    }
}

fn format_light_set(args: &Value, target: Option<&str>) -> String {
    let area_lights = if args
        .get("name")
        .and_then(Value::as_str)
        .is_none_or(|s| s.trim().is_empty())
        && args.get("domain").is_none()
    {
        args.get("area")
            .or_else(|| args.get("area_name"))
            .or_else(|| args.get("room"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|a| format!("the {a} lights"))
    } else {
        None
    };
    let subject = area_lights.as_deref().or(target).unwrap_or("all lights");
    let brightness = args.get("brightness").and_then(value_as_display);
    let color = args.get("color").and_then(Value::as_str);
    let color_temp = args
        .get("temperature")
        .or_else(|| args.get("color_temp"))
        .and_then(value_as_display);

    if let Some(state) = args.get("state").and_then(Value::as_str) {
        if state.eq_ignore_ascii_case("on") && brightness.is_none() && color.is_none() {
            return format!("Turned on {subject}.");
        }
        if state.eq_ignore_ascii_case("off") {
            return format!("Turned off {subject}.");
        }
    }

    match (brightness, color, color_temp) {
        (Some(b), Some(c), _) => format!("Set {subject} to {c} at {b}% brightness."),
        (Some(b), None, _) => format!("Set {subject} to {b}%."),
        (None, Some(c), _) => format!("Set {subject} to {c}."),
        (None, None, Some(ct)) => format!("Set {subject} color temperature to {ct}."),
        (None, None, None) => format!("Updated {subject}."),
    }
}

fn format_adjust_lights(args: &Value, target: Option<&str>) -> String {
    let area_lights = args
        .get("area")
        .or_else(|| args.get("area_name"))
        .or_else(|| args.get("room"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("all"))
        .map(|a| format!("the {a} lights"));
    let subject = area_lights.as_deref().or(target).unwrap_or("the lights");
    let dir = args
        .get("direction")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase());
    match dir.as_deref() {
        Some("brighten" | "brighter" | "up" | "increase") => format!("Brightened {subject}."),
        Some("dim" | "dimmer" | "down" | "decrease") => format!("Dimmed {subject}."),
        _ => format!("Adjusted {subject}."),
    }
}

fn format_adjust_thermostat(args: &Value) -> String {
    let dir = args
        .get("direction")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase());
    let delta = args
        .get("delta")
        .or_else(|| args.get("step"))
        .or_else(|| args.get("degrees"))
        .and_then(value_as_display);
    match (dir.as_deref(), delta) {
        (Some("warmer" | "up" | "increase"), Some(d)) => {
            format!("Turned the thermostat up by {d} degrees.")
        }
        (Some("warmer" | "up" | "increase"), None) => "Turned the thermostat up.".to_owned(),
        (Some("cooler" | "down" | "decrease"), Some(d)) => {
            format!("Turned the thermostat down by {d} degrees.")
        }
        (Some("cooler" | "down" | "decrease"), None) => "Turned the thermostat down.".to_owned(),
        _ => "Adjusted the thermostat.".to_owned(),
    }
}

fn format_set_lock(args: &Value, target: Option<&str>) -> String {
    let door = args
        .get("door")
        .or_else(|| args.get("target"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("all"))
        .map(with_the);
    let subject = door.as_deref().or(target).unwrap_or("the door");
    let state = args
        .get("state")
        .or_else(|| args.get("action"))
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase());
    match state.as_deref() {
        Some("lock" | "locked") => format!("Locked {subject}."),
        Some("unlock" | "unlocked") => format!("Unlocked {subject}."),
        _ => format!("Updated {subject}."),
    }
}

fn format_control_media(args: &Value, target: Option<&str>) -> String {
    let action = args
        .get("action")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase());
    match action.as_deref() {
        Some("play" | "resume") => match target {
            Some(t) => format!("Resumed {t}."),
            None => "Resumed playback.".to_owned(),
        },
        Some("pause") => match target {
            Some(t) => format!("Paused {t}."),
            None => "Paused playback.".to_owned(),
        },
        Some("stop") => match target {
            Some(t) => format!("Stopped {t}."),
            None => "Stopped playback.".to_owned(),
        },
        Some("next") => "Skipped to the next track.".to_owned(),
        Some("previous") => "Went back to the previous track.".to_owned(),
        Some("mute") => "Muted playback.".to_owned(),
        Some("unmute") => "Unmuted playback.".to_owned(),
        Some("louder" | "volume_up" | "volume up") => "Turned the volume up.".to_owned(),
        Some("quieter" | "volume_down" | "volume down") => "Turned the volume down.".to_owned(),
        _ => "Updated media playback.".to_owned(),
    }
}

fn format_control_vacuum(args: &Value) -> String {
    let action = args
        .get("action")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase());
    match action.as_deref() {
        Some("start" | "clean") => "Started the vacuum.".to_owned(),
        Some("stop") => "Stopped the vacuum.".to_owned(),
        Some("pause") => "Paused the vacuum.".to_owned(),
        Some("dock" | "return" | "return_to_base" | "return to base") => {
            "Sending the vacuum back to its dock.".to_owned()
        }
        Some("locate") => "Locating the vacuum.".to_owned(),
        _ => "Updated the vacuum.".to_owned(),
    }
}

fn format_timer_start(args: &Value) -> String {
    let mut parts = Vec::new();
    for (key, unit) in [
        ("hours", "hour"),
        ("minutes", "minute"),
        ("seconds", "second"),
    ] {
        if let Some(n) = args.get(key).and_then(Value::as_u64).filter(|&v| v > 0) {
            let plural = if n == 1 { "" } else { "s" };
            parts.push(format!("{n} {unit}{plural}"));
        }
    }
    if parts.is_empty() {
        "Started the timer.".to_owned()
    } else {
        format!("Started a {} timer.", parts.join(" and "))
    }
}

fn extract_error_message(call: &ExecutedToolCall) -> Option<String> {
    let json = call.result_json.as_ref()?;
    if let Some(err) = json.get("error").and_then(Value::as_str) {
        return Some(format!("Sorry, I couldn't complete that: {err}."));
    }
    if json.get("error").and_then(Value::as_bool) == Some(true) {
        let detail = json
            .get("data")
            .and_then(|d| {
                d.get("error_text")
                    .or_else(|| d.get("message"))
                    .or_else(|| d.get("error"))
            })
            .or_else(|| json.get("error_text"))
            .or_else(|| json.get("message"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        return Some(match detail {
            Some(msg) => {
                let trimmed = msg.trim_end_matches('.');
                format!("Sorry, I couldn't complete that: {trimmed}.")
            }
            None => "Sorry, I couldn't complete that action.".to_owned(),
        });
    }
    if json.get("success").and_then(Value::as_bool) == Some(false) {
        if let Some(msg) = json
            .get("message")
            .or_else(|| json.get("reason"))
            .and_then(Value::as_str)
        {
            return Some(format!("Sorry, I couldn't complete that: {msg}."));
        }
        return Some("Sorry, I couldn't complete that action.".to_owned());
    }
    None
}

fn extract_ha_speech(result_json: Option<&Value>) -> Option<String> {
    let json = result_json?;
    let speech = json
        .get("speech")
        .or_else(|| json.get("data").and_then(|d| d.get("speech")))?
        .get("plain")?
        .get("speech")?
        .as_str()?
        .trim();
    if speech.is_empty() {
        None
    } else {
        Some(speech.to_owned())
    }
}

fn extract_target(args: &Value, result_json: Option<&Value>) -> Option<String> {
    if let Some(name) = args.get("name").and_then(Value::as_str) {
        let trimmed = name.trim();
        if !trimmed.is_empty() {
            return Some(with_the(trimmed));
        }
    }

    let area = args
        .get("area")
        .or_else(|| args.get("area_name"))
        .or_else(|| args.get("room"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let domain = args
        .get("domain")
        .and_then(|d| {
            d.as_str()
                .or_else(|| d.as_array().and_then(|a| a.first()).and_then(Value::as_str))
        })
        .map(str::trim)
        .filter(|s| !s.is_empty());

    if let Some(a) = area {
        return Some(match domain {
            Some("light") => format!("the {a} lights"),
            Some("fan") => format!("the {a} fan"),
            Some("cover") => format!("the {a} blinds"),
            Some("switch") => format!("the {a} switches"),
            Some(d) => format!("the {a} {d}"),
            None => with_the(a),
        });
    }

    if let Some(d) = domain {
        return Some(match d {
            "light" => "all lights".to_owned(),
            "fan" => "all fans".to_owned(),
            "cover" => "all blinds".to_owned(),
            "switch" => "all switches".to_owned(),
            "lock" => "all locks".to_owned(),
            other => format!("all {other}s"),
        });
    }

    // Fallback: inspect HA `data.success[0].name` if present.
    if let Some(name) = result_json
        .and_then(|j| j.get("data"))
        .and_then(|d| d.get("success"))
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(|item| item.get("name"))
        .and_then(Value::as_str)
    {
        let trimmed = name.trim();
        if !trimmed.is_empty() {
            return Some(with_the(trimmed));
        }
    }

    None
}

fn with_the(name: &str) -> String {
    let lower = name.to_ascii_lowercase();
    if lower.starts_with("the ")
        || lower.starts_with("all ")
        || lower.starts_with("every ")
        || lower.starts_with("my ")
        || lower.starts_with("our ")
        || lower.starts_with("your ")
    {
        name.to_owned()
    } else {
        format!("the {name}")
    }
}

fn value_as_display(v: &Value) -> Option<String> {
    match v {
        Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_owned()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn classifies_actions_vs_queries() {
        assert_eq!(classify_intent("HassTurnOn"), IntentKind::Action);
        assert_eq!(classify_intent("HassLightSet"), IntentKind::Action);
        assert_eq!(
            classify_intent("HassClimateSetTemperature"),
            IntentKind::Action
        );
        assert_eq!(classify_intent("HassGetState"), IntentKind::Query);
        assert_eq!(classify_intent("hass_get_state"), IntentKind::Query);
        assert_eq!(classify_intent("HassGetWeather"), IntentKind::Query);
        assert_eq!(classify_intent("HassTimerStatus"), IntentKind::Query);
    }

    #[test]
    fn fast_confirmation_for_action_intents() {
        let call = ExecutedToolCall {
            name: "HassTurnOn".to_owned(),
            arguments: json!({"area": "kitchen", "domain": ["light"]}),
            result_raw: r#"{"success":true}"#.to_owned(),
            result_json: Some(json!({"success": true})),
        };
        assert_eq!(
            resolve_tool_followup(&[call]),
            FollowupResolution::FastConfirmation("Turned on the kitchen lights.".to_owned())
        );

        let dim = ExecutedToolCall {
            name: "HassLightSet".to_owned(),
            arguments: json!({"name": "living room lamp", "brightness": 40}),
            result_raw: r#"{"success":true}"#.to_owned(),
            result_json: Some(json!({"success": true})),
        };
        assert_eq!(
            resolve_tool_followup(&[dim]),
            FollowupResolution::FastConfirmation("Set the living room lamp to 40%.".to_owned())
        );

        let all_off = ExecutedToolCall {
            name: "intent__HassTurnOff".to_owned(),
            arguments: json!({"domain": ["light"]}),
            result_raw: r#"{"success":true}"#.to_owned(),
            result_json: Some(json!({"success": true})),
        };
        assert_eq!(
            resolve_tool_followup(&[all_off]),
            FollowupResolution::FastConfirmation("Turned off all lights.".to_owned())
        );

        let all_on = ExecutedToolCall {
            name: "intent__HassTurnOn".to_owned(),
            arguments: json!({"name": "all lights"}),
            result_raw: r#"{"success":true}"#.to_owned(),
            result_json: Some(json!({"success": true})),
        };
        assert_eq!(
            resolve_tool_followup(&[all_on]),
            FollowupResolution::FastConfirmation("Turned on all lights.".to_owned())
        );

        let all_green = ExecutedToolCall {
            name: "light__HassLightSet".to_owned(),
            arguments: json!({"color": "green"}),
            result_raw: r#"{"success":true}"#.to_owned(),
            result_json: Some(json!({"success": true})),
        };
        assert_eq!(
            resolve_tool_followup(&[all_green]),
            FollowupResolution::FastConfirmation("Set all lights to green.".to_owned())
        );

        let kitchen_green = ExecutedToolCall {
            name: "light__HassLightSet".to_owned(),
            arguments: json!({"area": "kitchen", "color": "green"}),
            result_raw: r#"{"success":true}"#.to_owned(),
            result_json: Some(json!({"success": true})),
        };
        assert_eq!(
            resolve_tool_followup(&[kitchen_green]),
            FollowupResolution::FastConfirmation("Set the kitchen lights to green.".to_owned())
        );

        // HA LiteLLM wraps tool results in `{"data": ..., "error": false}`.
        let litellm_action = ExecutedToolCall {
            name: "set_thermostat_mode".to_owned(),
            arguments: json!({"mode": "cool"}),
            result_raw: r#"{"data":{"speech":{"plain":{"speech":"Set the thermostat to cool."}}},"error":false}"#.to_owned(),
            result_json: Some(json!({
                "data": {"speech": {"plain": {"speech": "Set the thermostat to cool."}}},
                "error": false
            })),
        };
        assert_eq!(
            resolve_tool_followup(&[litellm_action]),
            FollowupResolution::FastConfirmation("Set the thermostat to cool.".to_owned())
        );

        let litellm_query = ExecutedToolCall {
            name: "get_state".to_owned(),
            arguments: json!({"target": "thermostat"}),
            result_raw: r#"{"data":{"speech":{"plain":{"speech":"Thermostat is set to cool at 68 degrees."}}},"error":false}"#.to_owned(),
            result_json: Some(json!({
                "data": {"speech": {"plain": {"speech": "Thermostat is set to cool at 68 degrees."}}},
                "error": false
            })),
        };
        assert_eq!(
            resolve_tool_followup(&[litellm_query]),
            FollowupResolution::NaturalQueryReply(
                "Thermostat is set to cool at 68 degrees.".to_owned()
            )
        );
    }

    #[test]
    fn natural_reply_for_hass_get_state_query() {
        let call = ExecutedToolCall {
            name: "HassGetState".to_owned(),
            arguments: json!({"name": "kitchen temperature"}),
            result_raw: String::new(),
            result_json: Some(json!({
                "data": {
                    "success": [{
                        "name": "Kitchen Temperature",
                        "state": "71",
                        "attributes": {"unit_of_measurement": "°F"}
                    }]
                }
            })),
        };
        assert_eq!(
            resolve_tool_followup(&[call]),
            FollowupResolution::NaturalQueryReply("Kitchen Temperature is 71 °F.".to_owned())
        );
    }

    #[test]
    fn unstructured_query_falls_back_to_model() {
        let call = ExecutedToolCall {
            name: "HassGetState".to_owned(),
            arguments: json!({}),
            result_raw: r#"{"custom_blob":[1,2,3]}"#.to_owned(),
            result_json: Some(json!({"custom_blob": [1, 2, 3]})),
        };
        assert_eq!(
            resolve_tool_followup(&[call]),
            FollowupResolution::NeedsModelReply
        );
    }

    #[test]
    fn ha_boolean_error_collapses_multiple_failures_into_single_error() {
        let err_payload = json!({
            "error": true,
            "data": {
                "error": "MatchFailedError",
                "error_text": "The area does not exist"
            }
        });
        let c1 = ExecutedToolCall {
            name: "climate__HassClimateSetTemperature".to_owned(),
            arguments: json!({"name": "thermostat", "area": "thermostat", "temperature": 70}),
            result_raw: err_payload.to_string(),
            result_json: Some(err_payload.clone()),
        };
        let c2 = c1.clone();
        assert_eq!(
            resolve_tool_followup(&[c1, c2]),
            FollowupResolution::FastConfirmation(
                "Sorry, I couldn't complete that: The area does not exist.".to_owned()
            )
        );
    }

    #[test]
    fn domain_prefixed_action_formats_naturally_and_deduplicates_successes() {
        let ok = ExecutedToolCall {
            name: "climate__HassClimateSetTemperature".to_owned(),
            arguments: json!({"name": "thermostat", "temperature": 70}),
            result_raw: r#"{"success":true}"#.to_owned(),
            result_json: Some(json!({"success": true})),
        };
        let dup = ok.clone();
        assert_eq!(
            resolve_tool_followup(&[ok, dup]),
            FollowupResolution::FastConfirmation("Set the thermostat to 70 degrees.".to_owned())
        );
    }

    #[test]
    fn get_live_context_is_classified_as_query_not_action() {
        assert_eq!(
            classify_intent("homeassistant_get_live_context"),
            IntentKind::Query
        );
        assert_eq!(classify_intent("GetLiveContext"), IntentKind::Query);
        assert_eq!(
            classify_intent("homeassistant__GetLiveContext"),
            IntentKind::Query
        );

        let call = ExecutedToolCall {
            name: "homeassistant_get_live_context".to_owned(),
            arguments: json!({}),
            result_raw: r#"{"result":"Live Context:\n- climate.thermostat: 63"}"#.to_owned(),
            result_json: Some(json!({"result": "Live Context:\n- climate.thermostat: 63"})),
        };
        assert_eq!(
            resolve_tool_followup(&[call]),
            FollowupResolution::NeedsModelReply
        );
    }

    #[test]
    fn todo_get_items_formats_empty_and_non_empty_lists_without_raw_json() {
        let empty = ExecutedToolCall {
            name: "todo__get_items".to_owned(),
            arguments: json!({"name": "Shopping List"}),
            result_raw: r#"{"data":{"items":[]},"error":false}"#.to_owned(),
            result_json: Some(json!({"data": {"items": []}, "error": false})),
        };
        assert_eq!(
            resolve_tool_followup(&[empty]),
            FollowupResolution::NaturalQueryReply(
                "There are no items on the Shopping List.".to_owned()
            )
        );

        let populated = ExecutedToolCall {
            name: "todo__get_items".to_owned(),
            arguments: json!({}),
            result_raw:
                r#"{"data":{"items":[{"summary":"Milk"},{"summary":"Eggs"}]},"error":false}"#
                    .to_owned(),
            result_json: Some(json!({
                "data": {"items": [{"summary": "Milk"}, {"summary": "Eggs"}]},
                "error": false
            })),
        };
        assert_eq!(
            resolve_tool_followup(&[populated]),
            FollowupResolution::NaturalQueryReply("On the list: Milk, Eggs.".to_owned())
        );
    }

    #[test]
    fn raw_json_detector_and_safe_fallback_block_envelopes_to_tts() {
        assert!(looks_like_raw_json_or_markup(
            r#"{"data":{"result":"Live Context: ..."},"error":false}"#
        ));
        assert!(looks_like_raw_json_or_markup(
            r#"{"data":{"items":[]},"error":false}"#
        ));
        assert!(looks_like_raw_json_or_markup("<tool_call>[]</tool_call>"));
        assert!(!looks_like_raw_json_or_markup(
            "The living room thermostat is currently 70 degrees."
        ));

        let live_ctx = ExecutedToolCall {
            name: "homeassistant__GetLiveContext".to_owned(),
            arguments: json!({}),
            result_raw: r#"{"data":{"result":"Live Context:\n- light.kitchen: on"},"error":false}"#
                .to_owned(),
            result_json: Some(json!({
                "data": {"result": "Live Context:\n- light.kitchen: on"},
                "error": false
            })),
        };
        let fallback = safe_query_followup_fallback(&[live_ctx]);
        assert!(!looks_like_raw_json_or_markup(&fallback));
        assert_eq!(fallback, "kitchen is on.");

        let unstructured_blob = ExecutedToolCall {
            name: "HassGetState".to_owned(),
            arguments: json!({}),
            result_raw: r#"{"custom_blob":[1,2,3]}"#.to_owned(),
            result_json: Some(json!({"custom_blob": [1, 2, 3]})),
        };
        assert_eq!(
            safe_query_followup_fallback(&[unstructured_blob]),
            "Sorry, I couldn't summarize that information."
        );
    }

    #[test]
    fn fast_confirmation_covers_cactus_parity_action_tools() {
        let cases = [
            (
                "adjust_lights",
                json!({"area": "kitchen", "direction": "dimmer"}),
                "Dimmed the kitchen lights.",
            ),
            (
                "set_thermostat_mode",
                json!({"mode": "heat"}),
                "Set the thermostat to heat.",
            ),
            (
                "adjust_thermostat",
                json!({"direction": "warmer", "delta": 2}),
                "Turned the thermostat up by 2 degrees.",
            ),
            (
                "set_lock",
                json!({"door": "front door", "state": "lock"}),
                "Locked the front door.",
            ),
            (
                "run_scene",
                json!({"scene": "movie night"}),
                "Activated the movie night scene.",
            ),
            (
                "control_media",
                json!({"action": "pause"}),
                "Paused playback.",
            ),
            (
                "control_vacuum",
                json!({"action": "dock"}),
                "Sending the vacuum back to its dock.",
            ),
        ];

        for (name, args, expected) in cases {
            let call = ExecutedToolCall {
                name: name.to_owned(),
                arguments: args,
                result_raw: r#"{"success":true}"#.to_owned(),
                result_json: Some(json!({"success": true})),
            };
            assert_eq!(
                resolve_tool_followup(&[call]),
                FollowupResolution::FastConfirmation(expected.to_owned()),
                "mismatch for {name}"
            );
        }
    }

    #[test]
    fn extract_ha_speech_handles_flat_and_nested_litellm_envelopes() {
        // Flat HA speech envelope: `{"speech": {"plain": {"speech": "..."}}}`
        let flat = json!({
            "speech": {
                "plain": {
                    "speech": "  Set all lights to red.  "
                }
            }
        });
        assert_eq!(
            extract_ha_speech(Some(&flat)).as_deref(),
            Some("Set all lights to red.")
        );

        // Nested HA LiteLLM envelope: `{"data": {"speech": {"plain": {"speech": "..."}}}, "error": false}`
        let nested = json!({
            "data": {
                "result": "Outside is 34 °F and clear night.",
                "speech": {
                    "plain": {
                        "speech": "Outside is 34 °F and clear night."
                    }
                }
            },
            "error": false
        });
        assert_eq!(
            extract_ha_speech(Some(&nested)).as_deref(),
            Some("Outside is 34 °F and clear night.")
        );

        // Empty / whitespace-only / missing speech returns None.
        let blank = json!({"data": {"speech": {"plain": {"speech": "   "}}}});
        assert_eq!(extract_ha_speech(Some(&blank)), None);
        let no_speech = json!({"data": {"result": "ok"}, "error": false});
        assert_eq!(extract_ha_speech(Some(&no_speech)), None);
        assert_eq!(extract_ha_speech(None), None);

        // End-to-end through `resolve_tool_followup` for a `get_state` query with nested speech.
        let query_call = ExecutedToolCall {
            name: "get_state".to_owned(),
            arguments: json!({"target": "outside"}),
            result_raw: nested.to_string(),
            result_json: Some(nested),
        };
        assert_eq!(
            resolve_tool_followup(&[query_call]),
            FollowupResolution::NaturalQueryReply("Outside is 34 °F and clear night.".to_owned())
        );
    }
}
