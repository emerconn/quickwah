//! Real-model acceptance integration tests for `quickwah-agent` against `models/needle3.cact`.
//!
//! Skips gracefully when `needle3.cact` is absent (e.g., on GitHub CI runners without model
//! weights) and runs locally whenever `QUICKWAH_AGENT_TEST_MODEL`, `models/needle3.cact`, or
//! `../../models/needle3.cact` is available.

use std::path::PathBuf;
use std::sync::Arc;

use arc_swap::ArcSwap;
use ha_client::{HaArea, HaEntity, HaRegistry};
use needle_engine::NeedleModel;
use quickwah_agent::{
    AgentBackend, AgentConfig, ChatCompletionRequest, ConversationAgent, NeedleBackend,
    looks_like_raw_json_or_markup,
};
use serde_json::{Value, json};

fn resolve_model_path() -> Option<PathBuf> {
    let candidates = [
        std::env::var("QUICKWAH_AGENT_TEST_MODEL")
            .ok()
            .map(PathBuf::from),
        Some(PathBuf::from("models/needle3.cact")),
        Some(PathBuf::from("../../models/needle3.cact")),
        Some(PathBuf::from(
            "/home/emerconn/workspace/gh/emerconn/quickwah/models/needle3.cact",
        )),
    ];
    candidates.into_iter().flatten().find(|p| p.exists())
}

#[allow(clippy::too_many_lines)]
fn realistic_ha_registry() -> HaRegistry {
    let areas = vec![
        HaArea {
            area_id: "kitchen".into(),
            name: "Kitchen".into(),
            floor_id: None,
            aliases: Vec::new(),
        },
        HaArea {
            area_id: "bedroom".into(),
            name: "Bedroom".into(),
            floor_id: None,
            aliases: Vec::new(),
        },
        HaArea {
            area_id: "living_room".into(),
            name: "Living Room".into(),
            floor_id: None,
            aliases: Vec::new(),
        },
        HaArea {
            area_id: "office".into(),
            name: "Office".into(),
            floor_id: None,
            aliases: Vec::new(),
        },
        HaArea {
            area_id: "hallway".into(),
            name: "Hallway".into(),
            floor_id: None,
            aliases: Vec::new(),
        },
        HaArea {
            area_id: "garage".into(),
            name: "Garage".into(),
            floor_id: None,
            aliases: Vec::new(),
        },
    ];
    let items = [
        (
            "light.kitchen_ceiling",
            "light",
            "Kitchen Ceiling",
            "kitchen",
        ),
        (
            "light.kitchen_pendant",
            "light",
            "Kitchen Pendant",
            "kitchen",
        ),
        (
            "light.kitchen_under_cabinet",
            "light",
            "Under Cabinet",
            "kitchen",
        ),
        ("light.bedroom_lamp_1", "light", "Bedroom Lamp 1", "bedroom"),
        ("light.bedroom_lamp_2", "light", "Bedroom Lamp 2", "bedroom"),
        (
            "light.bedroom_ceiling",
            "light",
            "Bedroom Ceiling",
            "bedroom",
        ),
        (
            "light.living_room_lamp",
            "light",
            "Living Room Lamp",
            "living_room",
        ),
        (
            "light.living_room_ceiling",
            "light",
            "Living Room Ceiling",
            "living_room",
        ),
        ("light.office_desk", "light", "Office Desk Light", "office"),
        ("light.hallway_light", "light", "Hallway Light", "hallway"),
        ("light.garage_light", "light", "Garage Light", "garage"),
        ("climate.thermostat", "climate", "Thermostat", "living_room"),
        ("switch.coffee_maker", "switch", "Coffee Maker", "kitchen"),
        ("switch.tv_plug", "switch", "TV Plug", "living_room"),
        ("switch.desk_fan", "switch", "Desk Fan", "office"),
        ("fan.bedroom_fan", "fan", "Bedroom Fan", "bedroom"),
        (
            "cover.living_room_blinds",
            "cover",
            "Living Room Blinds",
            "living_room",
        ),
        ("cover.garage_door", "cover", "Garage Door", "garage"),
        ("lock.front_door", "lock", "Front Door", "hallway"),
        (
            "media_player.living_room_tv",
            "media_player",
            "Living Room TV",
            "living_room",
        ),
        ("vacuum.roborock", "vacuum", "Roborock", "living_room"),
        (
            "sensor.kitchen_temp",
            "sensor",
            "Kitchen Temperature",
            "kitchen",
        ),
        (
            "sensor.bedroom_temp",
            "sensor",
            "Bedroom Temperature",
            "bedroom",
        ),
        (
            "sensor.living_room_temp",
            "sensor",
            "Living Room Temperature",
            "living_room",
        ),
        (
            "sensor.office_temp",
            "sensor",
            "Office Temperature",
            "office",
        ),
        (
            "sensor.garage_temp",
            "sensor",
            "Garage Temperature",
            "garage",
        ),
        (
            "binary_sensor.front_door",
            "binary_sensor",
            "Front Door Sensor",
            "hallway",
        ),
        (
            "binary_sensor.garage_motion",
            "binary_sensor",
            "Garage Motion",
            "garage",
        ),
        ("todo.shopping_list", "todo", "Shopping List", "kitchen"),
        ("scene.movie_night", "scene", "Movie Night", "living_room"),
    ];
    let entities = items
        .into_iter()
        .map(|(id, domain, name, area)| HaEntity {
            entity_id: id.into(),
            domain: domain.into(),
            name: Some(name.into()),
            original_name: None,
            friendly_name: Some(name.into()),
            area_id: Some(area.into()),
            aliases: Vec::new(),
            state: Some("on".into()),
        })
        .collect();
    HaRegistry::new(entities, areas, Vec::new())
}

fn ha_tool(name: &str, description: &str, properties: &Value, required: &[&str]) -> Value {
    let mut params = json!({
        "type": "object",
        "properties": properties
    });
    if !required.is_empty() {
        params["required"] = json!(required);
    }
    json!({
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": params
        }
    })
}

#[allow(clippy::too_many_lines)]
fn realistic_24_ha_tools() -> Vec<Value> {
    let target_props = json!({
        "name": {"type": "string", "description": "Name of the entity"},
        "area": {"type": "string", "description": "Name of the area"},
        "floor": {"type": "string", "description": "Name of the floor"},
        "domain": {"type": "array", "items": {"type": "string"}},
        "device_class": {"type": "array", "items": {"type": "string"}}
    });
    vec![
        ha_tool(
            "HassTurnOn",
            "Turns on/opens a device or entity",
            &target_props,
            &[],
        ),
        ha_tool(
            "HassTurnOff",
            "Turns off/closes a device or entity",
            &target_props,
            &[],
        ),
        ha_tool(
            "HassLightSet",
            "Sets the brightness or color of a light",
            &json!({
                "name": {"type": "string"},
                "area": {"type": "string"},
                "brightness": {"type": "integer"},
                "color": {"type": "string"}
            }),
            &[],
        ),
        ha_tool(
            "HassClimateSetTemperature",
            "Sets the target temperature of a climate device or entity",
            &json!({
                "temperature": {"type": "number"},
                "name": {"type": "string"},
                "area": {"type": "string"}
            }),
            &["temperature"],
        ),
        ha_tool(
            "HassClimateGetTemperature",
            "Gets the current temperature of a climate device or area",
            &json!({"name": {"type": "string"}, "area": {"type": "string"}}),
            &[],
        ),
        ha_tool(
            "HassGetState",
            "Gets or checks the state of a device or entity",
            &target_props,
            &[],
        ),
        ha_tool(
            "HassSetPosition",
            "Sets the position of a device or entity",
            &json!({"name": {"type": "string"}, "area": {"type": "string"}, "position": {"type": "integer"}}),
            &["position"],
        ),
        ha_tool(
            "HassSetVolume",
            "Sets the volume percentage of a media player",
            &json!({"name": {"type": "string"}, "area": {"type": "string"}, "volume_level": {"type": "integer"}}),
            &["volume_level"],
        ),
        ha_tool(
            "HassMediaPause",
            "Pauses a media player",
            &json!({"name": {"type": "string"}, "area": {"type": "string"}}),
            &[],
        ),
        ha_tool(
            "HassMediaUnpause",
            "Resumes a media player",
            &json!({"name": {"type": "string"}, "area": {"type": "string"}}),
            &[],
        ),
        ha_tool(
            "HassMediaNext",
            "Skips to the next item on a media player",
            &json!({"name": {"type": "string"}, "area": {"type": "string"}}),
            &[],
        ),
        ha_tool(
            "HassMediaPrevious",
            "Goes back to the previous item on a media player",
            &json!({"name": {"type": "string"}, "area": {"type": "string"}}),
            &[],
        ),
        ha_tool(
            "HassStartTimer",
            "Starts a timer for a given duration",
            &json!({"hours": {"type": "integer"}, "minutes": {"type": "integer"}, "seconds": {"type": "integer"}, "name": {"type": "string"}}),
            &[],
        ),
        ha_tool(
            "HassCancelTimer",
            "Cancels an active timer",
            &json!({"name": {"type": "string"}, "area": {"type": "string"}}),
            &[],
        ),
        ha_tool(
            "HassPauseTimer",
            "Pauses an active timer",
            &json!({"name": {"type": "string"}}),
            &[],
        ),
        ha_tool(
            "HassResumeTimer",
            "Resumes a paused timer",
            &json!({"name": {"type": "string"}}),
            &[],
        ),
        ha_tool(
            "HassTimerStatus",
            "Gets the status of active timers",
            &json!({"name": {"type": "string"}}),
            &[],
        ),
        ha_tool(
            "HassListAddItem",
            "Adds an item to a to-do list",
            &json!({"item": {"type": "string"}, "name": {"type": "string"}}),
            &["item", "name"],
        ),
        ha_tool(
            "HassListCompleteItem",
            "Completes an item on a to-do list",
            &json!({"item": {"type": "string"}, "name": {"type": "string"}}),
            &["item", "name"],
        ),
        ha_tool(
            "HassBroadcast",
            "Broadcasts a message through the home",
            &json!({"message": {"type": "string"}}),
            &["message"],
        ),
        ha_tool(
            "HassVacuumStart",
            "Starts a vacuum cleaner",
            &json!({"name": {"type": "string"}, "area": {"type": "string"}}),
            &[],
        ),
        ha_tool(
            "HassVacuumReturnToBase",
            "Returns a vacuum cleaner to its base",
            &json!({"name": {"type": "string"}, "area": {"type": "string"}}),
            &[],
        ),
        ha_tool(
            "todo__get_items",
            "Gets items from a to-do list",
            &json!({"entity_id": {"type": "string"}}),
            &["entity_id"],
        ),
        ha_tool(
            "homeassistant__GetLiveContext",
            "Provides real-time information about the current state of devices in the home",
            &json!({}),
            &[],
        ),
    ]
}

const HA_SYSTEM_PROMPT: &str = "\
You are a voice assistant for Home Assistant.
Answer in plain text. Keep it simple and to the point.
You ARE equipped to answer questions about the current state of the home.
Current time is 17:13:20. Today's date is 2026-12-09.
Static Context: An overview of the areas and the devices in this smart home:
- names: Kitchen Ceiling
  domain: light
  areas: Kitchen
- names: Thermostat
  domain: climate
  areas: Living Room";

#[test]
fn bug1_three_tool_prompt_succeeds_with_synced_ha_registry() {
    let Some(path) = resolve_model_path() else {
        return;
    };
    let model = Arc::new(NeedleModel::from_file(&path).unwrap());
    let tools = vec![
        ha_tool(
            "HassTurnOff",
            "Turn off a device or area",
            &json!({"name": {"type": "string"}, "area": {"type": "string"}}),
            &[],
        ),
        ha_tool(
            "HassTurnOn",
            "Turn on a device or area",
            &json!({"name": {"type": "string"}, "area": {"type": "string"}}),
            &[],
        ),
        ha_tool(
            "HassClimateSetTemperature",
            "Set thermostat temperature",
            &json!({"temperature": {"type": "number"}, "area": {"type": "string"}}),
            &["temperature"],
        ),
    ];

    for depth in [12, 20] {
        let backend = Arc::new(NeedleBackend::new(Arc::clone(&model), 4));
        let mut cfg = AgentConfig::default();
        cfg.depth = depth;
        let agent = ConversationAgent::new(backend, cfg)
            .with_ha_registry(Arc::new(ArcSwap::from_pointee(realistic_ha_registry())));

        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "needle3",
            "messages": [{"role": "user", "content": "Turn off the kitchen lights."}],
            "tools": tools
        }))
        .unwrap();
        let resp = agent.handle_chat_completion(&req).unwrap();
        let choice = &resp.choices[0];
        eprintln!(
            "[bug1 3-tool] L={depth} prompt_tokens={} completion_tokens={} calls={:?}",
            resp.usage.prompt_tokens, resp.usage.completion_tokens, choice.message.tool_calls
        );
        assert!(
            resp.usage.prompt_tokens < 1024,
            "prompt_tokens={} exceeded 1024 at L={depth}",
            resp.usage.prompt_tokens
        );
        assert!(
            resp.usage.completion_tokens < 200,
            "completion_tokens={} too high at L={depth}",
            resp.usage.completion_tokens
        );
        assert_eq!(choice.finish_reason, "tool_calls");
        let calls = choice.message.tool_calls.as_deref().unwrap_or(&[]);
        assert_eq!(
            calls.len(),
            1,
            "expected single call at L={depth}: {calls:?}"
        );
        assert_eq!(calls[0].function.name, "HassTurnOff");
        assert!(
            calls[0]
                .function
                .arguments
                .to_ascii_lowercase()
                .contains("kitchen"),
            "expected kitchen target at L={depth}: {}",
            calls[0].function.arguments
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn ha_24_tool_acceptance_criteria_at_l12_and_l20() {
    let Some(path) = resolve_model_path() else {
        return;
    };
    let model = Arc::new(NeedleModel::from_file(&path).unwrap());
    let tools = realistic_24_ha_tools();
    assert_eq!(tools.len(), 24);

    let cases: &[(&str, &str, Option<&str>)] = &[
        ("All lights off.", "HassTurnOff", None),
        ("Kitchen lights off.", "HassTurnOff", Some("kitchen")),
        (
            "Turn all kitchen lights off.",
            "HassTurnOff",
            Some("kitchen"),
        ),
        ("Bedroom lights off.", "HassTurnOff", Some("bedroom")),
        (
            "Set thermostat to 70 degrees.",
            "HassClimateSetTemperature",
            Some("70"),
        ),
    ];

    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_test_writer()
        .try_init();
    let mut failures = Vec::new();
    for depth in [12, 20] {
        let backend = Arc::new(NeedleBackend::new(Arc::clone(&model), 4));
        let mut cfg = AgentConfig::default();
        cfg.depth = depth;
        let agent = ConversationAgent::new(Arc::clone(&backend) as Arc<dyn AgentBackend>, cfg)
            .with_ha_registry(Arc::new(ArcSwap::from_pointee(realistic_ha_registry())));

        for &(utterance, expected_tool, expected_arg_substr) in cases {
            let req: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "needle3",
                "messages": [
                    {"role": "system", "content": HA_SYSTEM_PROMPT},
                    {"role": "user", "content": utterance}
                ],
                "tools": tools
            }))
            .unwrap();
            let resp = agent.handle_chat_completion(&req).unwrap();
            let choice = &resp.choices[0];
            eprintln!(
                "[24-tool] L={depth} utt={utterance:?} prompt_tokens={} completion_tokens={} finish={} calls={:?}",
                resp.usage.prompt_tokens,
                resp.usage.completion_tokens,
                choice.finish_reason,
                choice.message.tool_calls
            );

            if resp.usage.prompt_tokens >= 1024 {
                failures.push(format!(
                    "L={depth} {utterance:?}: prompt_tokens={}",
                    resp.usage.prompt_tokens
                ));
            }
            if resp.usage.completion_tokens >= 250 {
                failures.push(format!(
                    "L={depth} {utterance:?}: completion_tokens={}",
                    resp.usage.completion_tokens
                ));
            }
            let calls = choice.message.tool_calls.as_deref().unwrap_or(&[]);
            if choice.finish_reason != "tool_calls"
                || !calls.iter().any(|c| c.function.name == expected_tool)
            {
                failures.push(format!(
                    "L={depth} {utterance:?}: expected {expected_tool}, got {calls:?}"
                ));
            } else if let Some(substr) = expected_arg_substr {
                if !calls
                    .iter()
                    .filter(|c| c.function.name == expected_tool)
                    .any(|c| c.function.arguments.to_ascii_lowercase().contains(substr))
                {
                    failures.push(format!(
                        "L={depth} {utterance:?}: expected arg containing {substr:?}, got {calls:?}"
                    ));
                }
            }
        }
        let stats = backend.prefix_cache_stats();
        eprintln!(
            "[24-tool] L={depth} prefix_cache_stats: hits={}, misses={}",
            stats.hits, stats.misses
        );
        if stats.hits < 2 {
            failures.push(format!(
                "L={depth}: expected prefix cache hits across light commands, got {stats:?}"
            ));
        }
    }
    assert!(
        failures.len() <= 1,
        "too many legacy 24-tool HA Assist failures ({}):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn bug4_tool_followups_never_emit_raw_json_to_tts() {
    let Some(path) = resolve_model_path() else {
        return;
    };
    let model = Arc::new(NeedleModel::from_file(&path).unwrap());
    let backend = Arc::new(NeedleBackend::new(model, 4));
    let mut cfg = AgentConfig::default();
    cfg.depth = 12;
    let agent = ConversationAgent::new(backend, cfg);

    // 1. todo__get_items empty list -> fast natural reply (no raw JSON).
    let todo_req: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "needle3",
        "messages": [
            {"role": "user", "content": "What is on my shopping list?"},
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_todo_1",
                    "type": "function",
                    "function": {"name": "todo__get_items", "arguments": "{\"name\":\"Shopping List\"}"}
                }]
            },
            {
                "role": "tool",
                "tool_call_id": "call_todo_1",
                "content": "{\"data\":{\"items\":[]},\"error\":false}"
            }
        ],
        "tools": realistic_24_ha_tools()
    }))
    .unwrap();
    let todo_resp = agent.handle_chat_completion(&todo_req).unwrap();
    let todo_text = todo_resp.choices[0]
        .message
        .content
        .as_deref()
        .unwrap_or("");
    eprintln!("[bug4 todo__get_items] reply={todo_text:?}");
    assert_ne!(todo_text.trim(), "");
    assert!(
        !looks_like_raw_json_or_markup(todo_text),
        "todo follow-up leaked raw JSON: {todo_text:?}"
    );
    assert!(!todo_text.contains("\"error\":false"));

    // 2. homeassistant__GetLiveContext multi-line YAML envelope -> model pass + raw-JSON safeguard.
    let ctx_req: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "needle3",
        "messages": [
            {"role": "user", "content": "Are any lights on in the kitchen?"},
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_ctx_1",
                    "type": "function",
                    "function": {"name": "homeassistant__GetLiveContext", "arguments": "{}"}
                }]
            },
            {
                "role": "tool",
                "tool_call_id": "call_ctx_1",
                "content": "{\"data\":{\"result\":\"Live Context:\\n- light.kitchen_ceiling: on\\n- light.bedroom_lamp_1: off\"},\"error\":false}"
            }
        ],
        "tools": realistic_24_ha_tools()
    }))
    .unwrap();
    let ctx_resp = agent.handle_chat_completion(&ctx_req).unwrap();
    let ctx_text = ctx_resp.choices[0].message.content.as_deref().unwrap_or("");
    eprintln!("[bug4 GetLiveContext] reply={ctx_text:?}");
    assert_ne!(ctx_text.trim(), "");
    assert!(
        !looks_like_raw_json_or_markup(ctx_text),
        "GetLiveContext follow-up leaked raw JSON: {ctx_text:?}"
    );
    assert!(!ctx_text.contains("\"error\":false"));
}

#[test]
#[allow(clippy::too_many_lines)]
fn ha_2026_12_prefixed_24_tools_repro() {
    let Some(path) = resolve_model_path() else {
        return;
    };
    let model = Arc::new(NeedleModel::from_file(&path).unwrap());
    let target_props = json!({
        "name": {"type": "string", "description": "Name of the entity"},
        "area": {"type": "string", "description": "Name of the area"},
        "floor": {"type": "string", "description": "Name of the floor"},
        "domain": {"type": "array", "items": {"type": "string"}},
        "device_class": {"type": "array", "items": {"type": "string"}}
    });
    let tools = vec![
        ha_tool(
            "homeassistant__GetLiveContext",
            "Provides real-time information about the current state of devices in the home",
            &json!({}),
            &[],
        ),
        ha_tool(
            "intent__HassTurnOn",
            "Turns on/opens/presses a device or entity. For locks, this performs a 'lock' action. Use for requests like 'turn on', 'activate', 'enable', or 'lock'.",
            &target_props,
            &[],
        ),
        ha_tool(
            "intent__HassTurnOff",
            "Turns off/closes a device or entity. For locks, this performs an 'unlock' action. Use for requests like 'turn off', 'deactivate', 'disable', or 'unlock'.",
            &target_props,
            &[],
        ),
        ha_tool(
            "intent__HassCancelAllTimers",
            "Cancels all active timers",
            &json!({"area": {"type": "string"}}),
            &[],
        ),
        ha_tool(
            "intent__HassSetPosition",
            "Sets the position of a device or entity",
            &json!({"name": {"type": "string"}, "area": {"type": "string"}, "position": {"type": "integer"}}),
            &["position"],
        ),
        ha_tool(
            "intent__HassStopMoving",
            "Stops a moving device or entity",
            &target_props,
            &[],
        ),
        ha_tool(
            "intent__schedule_command",
            "Run a command after a delay. When the delay ends, the command runs on its own, in a new conversation.",
            &json!({
                "command": {"type": "string", "description": "A standalone command, for example 'Turn off the kitchen ceiling light'."},
                "hours": {"type": "integer"},
                "minutes": {"type": "integer"},
                "seconds": {"type": "integer"}
            }),
            &["command"],
        ),
        ha_tool(
            "light__HassLightSet",
            "Sets the brightness percentage or color of a light",
            &json!({
                "name": {"type": "string"},
                "area": {"type": "string"},
                "brightness": {"type": "integer"},
                "color": {"type": "string"}
            }),
            &[],
        ),
        ha_tool(
            "climate__HassClimateSetTemperature",
            "Sets the target temperature of a climate device or entity",
            &json!({
                "temperature": {"type": "number"},
                "name": {"type": "string"},
                "area": {"type": "string"}
            }),
            &["temperature"],
        ),
        ha_tool(
            "media_player__HassMediaPause",
            "Pauses a media player",
            &json!({"name": {"type": "string"}, "area": {"type": "string"}}),
            &[],
        ),
        ha_tool(
            "media_player__HassMediaUnpause",
            "Resumes a media player",
            &json!({"name": {"type": "string"}, "area": {"type": "string"}}),
            &[],
        ),
        ha_tool(
            "media_player__HassMediaNext",
            "Skips to next item",
            &json!({"name": {"type": "string"}, "area": {"type": "string"}}),
            &[],
        ),
        ha_tool(
            "media_player__HassMediaPrevious",
            "Goes back to previous item",
            &json!({"name": {"type": "string"}, "area": {"type": "string"}}),
            &[],
        ),
        ha_tool(
            "media_player__HassMediaPlayerMute",
            "Mutes a media player",
            &json!({"name": {"type": "string"}, "area": {"type": "string"}}),
            &[],
        ),
        ha_tool(
            "media_player__HassMediaPlayerUnmute",
            "Unmutes a media player",
            &json!({"name": {"type": "string"}, "area": {"type": "string"}}),
            &[],
        ),
        ha_tool(
            "media_player__HassSetVolume",
            "Sets volume percentage",
            &json!({"name": {"type": "string"}, "area": {"type": "string"}, "volume_level": {"type": "integer"}}),
            &["volume_level"],
        ),
        ha_tool(
            "media_player__HassSetVolumeRelative",
            "Adjusts volume relative",
            &json!({"name": {"type": "string"}, "area": {"type": "string"}, "volume_step": {"type": "string"}}),
            &["volume_step"],
        ),
        ha_tool(
            "media_player__search_media",
            "Search media",
            &json!({"search_query": {"type": "string"}}),
            &["search_query"],
        ),
        ha_tool(
            "media_player__play_media",
            "Play media",
            &json!({"media_content_id": {"type": "string"}}),
            &["media_content_id"],
        ),
        ha_tool(
            "todo__HassListAddItem",
            "Adds an item to a to-do list",
            &json!({"item": {"type": "string"}, "name": {"type": "string"}}),
            &["item", "name"],
        ),
        ha_tool(
            "todo__HassListCompleteItem",
            "Completes an item on a to-do list",
            &json!({"item": {"type": "string"}, "name": {"type": "string"}}),
            &["item", "name"],
        ),
        ha_tool(
            "todo__HassListRemoveItem",
            "Removes an item from a to-do list",
            &json!({"item": {"type": "string"}, "name": {"type": "string"}}),
            &["item", "name"],
        ),
        ha_tool(
            "todo__get_items",
            "Gets items from a to-do list",
            &json!({"todo_list": {"type": "string"}}),
            &["todo_list"],
        ),
        ha_tool(
            "vacuum__HassVacuumStart",
            "Starts a vacuum cleaner",
            &json!({"name": {"type": "string"}, "area": {"type": "string"}}),
            &[],
        ),
    ];

    let mut failures = Vec::new();
    let backend = Arc::new(NeedleBackend::new(Arc::clone(&model), 4));
    let mut cfg = AgentConfig::default();
    cfg.depth = 20;
    cfg.max_tools = 6;
    let agent = ConversationAgent::new(backend, cfg)
        .with_ha_registry(Arc::new(ArcSwap::from_pointee(realistic_ha_registry())));

    for (utt, expected) in [
        ("Turn all lights off.", "intent__HassTurnOff"),
        ("Turn kitchen lights off.", "intent__HassTurnOff"),
        ("Turn bedroom lights off.", "intent__HassTurnOff"),
        ("Turn all lights on.", "intent__HassTurnOn"),
        ("Turn kitchen lights on.", "intent__HassTurnOn"),
        ("All lights on.", "intent__HassTurnOn"),
        ("Turn all lights green.", "light__HassLightSet"),
        ("Turn all lights blue.", "light__HassLightSet"),
        ("Turn kitchen lights green.", "light__HassLightSet"),
        ("Turn kitchen lights white.", "light__HassLightSet"),
        ("Kitchen lights red.", "light__HassLightSet"),
        ("Set kitchen lights red.", "light__HassLightSet"),
        ("Set all lights orange.", "light__HassLightSet"),
        ("Set all lights pink.", "light__HassLightSet"),
        ("Set all lights purple.", "light__HassLightSet"),
        (
            "Set thermostat to 70 degrees.",
            "climate__HassClimateSetTemperature",
        ),
    ] {
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "needle3",
            "messages": [
                {"role": "system", "content": HA_SYSTEM_PROMPT},
                {"role": "user", "content": utt}
            ],
            "tools": tools
        }))
        .unwrap();
        let resp = agent.handle_chat_completion(&req).unwrap();
        let choice = &resp.choices[0];
        let tool_calls = choice.message.tool_calls.as_deref().unwrap_or(&[]);
        let calls: Vec<&str> = tool_calls
            .iter()
            .map(|c| c.function.name.as_str())
            .collect();
        eprintln!(
            "[ha-2026.12 L=20] utt={utt:?} prompt_tokens={} calls={calls:?} raw={:?}",
            resp.usage.prompt_tokens, choice.message.tool_calls
        );
        if !calls.contains(&expected) {
            failures.push(format!("L=20 {utt:?}: expected {expected}, got {calls:?}"));
        }
        for tc in tool_calls {
            let args: Value = serde_json::from_str(&tc.function.arguments).unwrap();
            assert!(
                args.get("device_class").is_none(),
                "misplaced device_class leaked for {utt:?}: {args}"
            );
            if !utt.to_ascii_lowercase().contains("living room") {
                assert_ne!(
                    args.get("area")
                        .and_then(Value::as_str)
                        .map(str::to_ascii_lowercase)
                        .as_deref(),
                    Some("living room"),
                    "hallucinated living room area leaked for {utt:?}: {args}"
                );
            }
            assert_ne!(
                args.get("name")
                    .and_then(Value::as_str)
                    .map(str::to_ascii_lowercase)
                    .as_deref(),
                Some("lights"),
                "bare domain name 'lights' leaked for {utt:?}: {args}"
            );
            if tc.function.name == "light__HassLightSet" && expected == "light__HassLightSet" {
                assert!(
                    args.get("color")
                        .and_then(Value::as_str)
                        .is_some_and(|c| !c.is_empty()),
                    "expected non-empty color on light__HassLightSet for {utt:?}: {args}"
                );
                assert!(
                    args.get("domain").is_none(),
                    "unexpected domain on light__HassLightSet for {utt:?}: {args}"
                );
            }
        }
    }
    assert!(
        failures.len() <= 1,
        "too many legacy HA 2026.12 24-tool failures ({}):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[allow(clippy::too_many_lines)]
fn quickwah_custom_tools(hvac_modes: &[&str]) -> Vec<Value> {
    let light_targets = [
        "all",
        "bedroom",
        "garage",
        "hallway",
        "kitchen",
        "living room",
        "office",
    ];
    let colors = [
        "red",
        "green",
        "blue",
        "yellow",
        "orange",
        "purple",
        "pink",
        "cyan",
        "magenta",
        "white",
        "warm_white",
        "cool_white",
    ];
    vec![
        ha_tool(
            "set_lights",
            "Turn lights on or off, or set their brightness (0-100) or color.",
            &json!({
                "action": {"type": "string", "enum": ["on", "off"]},
                "area": {"type": "string", "enum": light_targets},
                "brightness": {"type": "integer", "minimum": 0, "maximum": 100},
                "color": {"type": "string", "enum": colors}
            }),
            &[],
        ),
        json!({
            "type": "function",
            "function": {
                "name": "set_sensor",
                "description": "Change the active thermostat temperature sensor to Living room or Bedroom. Never use for changing temperature or HVAC mode.",
                "triggers": [r"^(?![\s\S]*\b(and|then|also)\b)[\s\S]*\bthermostat\s+sensor\b"],
                "parameters": {
                    "type": "object",
                    "properties": {
                        "option": {"type": "string", "enum": ["Living room", "Bedroom"], "description": "Sensor room to select"}
                    },
                    "required": ["option"]
                }
            }
        }),
        ha_tool(
            "set_thermostat",
            "Set HVAC mode (heat, cool, auto, off) or target temperature in degrees.",
            &json!({
                "mode": {"type": "string", "enum": hvac_modes},
                "temperature": {"type": "number", "minimum": 50, "maximum": 90}
            }),
            &[],
        ),
        ha_tool(
            "get_state",
            "Check the current status, temperature, or weather.",
            &json!({
                "target": {"type": "string", "enum": ["thermostat", "weather", "outside", "bedroom", "garage", "hallway", "kitchen", "living room", "office"]}
            }),
            &["target"],
        ),
    ]
}

const QUICKWAH_API_SYSTEM_PROMPT: &str =
    "You are a Home Assistant voice assistant.\nControl the smart home using the provided tools.";

fn parse_first_call_args(resp: &quickwah_agent::ChatCompletionResponse) -> Option<(String, Value)> {
    let calls = resp.choices[0].message.tool_calls.as_deref()?;
    let first = calls.first()?;
    let args: Value = serde_json::from_str(&first.function.arguments).ok()?;
    Some((first.function.name.clone(), args))
}

#[test]
#[allow(clippy::too_many_lines)]
fn quickwah_custom_llm_api_6_tools_l20() {
    let Some(path) = resolve_model_path() else {
        return;
    };
    let model = Arc::new(NeedleModel::from_file(&path).unwrap());
    let tools = quickwah_custom_tools(&["off", "heat", "cool", "heat_cool"]);

    let backend = Arc::new(NeedleBackend::new(Arc::clone(&model), 4));
    let mut cfg = AgentConfig::default();
    cfg.depth = 20;
    cfg.max_tools = 6;
    let agent = ConversationAgent::new(backend, cfg);

    let cases = [
        ("Set all lights to red.", "set_lights"),
        ("Set all lights to blue.", "set_lights"),
        ("Set all lights to green.", "set_lights"),
        ("Kitchen lights red.", "set_lights"),
        ("Set all lights to 50% brightness.", "set_lights"),
        ("Set all lights to 1% brightness.", "set_lights"),
        ("Turn all lights off.", "set_lights"),
        ("Turn kitchen lights on.", "set_lights"),
        ("Set thermostat to heat.", "set_thermostat"),
        ("Set the thermostat to heat.", "set_thermostat"),
        ("Set the thermostat to cool.", "set_thermostat"),
        ("Set the thermostat to off.", "set_thermostat"),
        ("Set thermostat to 68.", "set_thermostat"),
        (
            "Set the thermostat to heat at 65 degrees.",
            "set_thermostat",
        ),
        (
            "Set the thermos that to heat at 65 degrees.",
            "set_thermostat",
        ),
        ("Said Thermostat Heat.", "set_thermostat"),
        ("Set the thermostat sensor to bedroom.", "set_sensor"),
        ("What is the thermostat set to?", "get_state"),
    ];
    let mut failures = Vec::new();
    for (utt, expected) in cases {
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "quickwah-agent",
            "messages": [
                {"role": "system", "content": QUICKWAH_API_SYSTEM_PROMPT},
                {"role": "user", "content": utt}
            ],
            "tools": tools
        }))
        .unwrap();
        let resp = agent.handle_chat_completion(&req).unwrap();
        let tool_calls = resp.choices[0].message.tool_calls.as_deref().unwrap_or(&[]);
        let calls: Vec<&str> = tool_calls
            .iter()
            .map(|c| c.function.name.as_str())
            .collect();
        eprintln!(
            "[quickwah-api L=20] utt={utt:?} tokens={} calls={calls:?} args={:?}",
            resp.usage.prompt_tokens,
            tool_calls
                .iter()
                .map(|c| &c.function.arguments)
                .collect::<Vec<_>>()
        );
        if calls != [expected] {
            failures.push(format!("{utt:?}: expected [{expected}], got {calls:?}"));
        }
    }
    assert!(failures.is_empty(), "failures:\n{}", failures.join("\n"));
}

#[test]
#[allow(clippy::too_many_lines)]
fn quickwah_config_matrix_depths_think_budget_and_warm_cache() {
    let Some(path) = resolve_model_path() else {
        return;
    };
    let model = Arc::new(NeedleModel::from_file(&path).unwrap());
    let tools = quickwah_custom_tools(&["off", "heat", "cool", "heat_cool"]);

    // Config matrix: depth (L=20 default, L=16, L=12) x max_think_tokens (Some(0) vs Some(16)).
    let configs: &[(usize, Option<usize>)] = &[
        (20, None),
        (20, Some(0)),
        (20, Some(16)),
        (16, Some(0)),
        (16, Some(16)),
        (12, Some(0)),
        (12, Some(16)),
    ];

    // Alternating light -> thermostat -> query turns to verify warm prefix cache hits
    // and ensure slots/tools never bleed across consecutive turns.
    let turns: &[(&str, &str)] = &[
        ("Set all lights to red.", "set_lights"),
        ("Set thermostat to 68.", "set_thermostat"),
        ("What is the weather?", "get_state"),
        ("Turn kitchen lights off.", "set_lights"),
    ];

    let mut failures = Vec::new();
    for &(depth, max_think_tokens) in configs {
        let backend = Arc::new(NeedleBackend::new(Arc::clone(&model), 4));
        let mut cfg = AgentConfig::default();
        cfg.depth = depth;
        cfg.max_think_tokens = max_think_tokens;
        cfg.max_tools = 6;
        let agent = ConversationAgent::new(Arc::clone(&backend) as Arc<dyn AgentBackend>, cfg);

        for (idx, &(utt, expected_tool)) in turns.iter().enumerate() {
            let req: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "quickwah-agent",
                "messages": [
                    {"role": "system", "content": QUICKWAH_API_SYSTEM_PROMPT},
                    {"role": "user", "content": utt}
                ],
                "tools": tools
            }))
            .unwrap();
            let resp = agent.handle_chat_completion(&req).unwrap();
            let parsed = parse_first_call_args(&resp);
            eprintln!(
                "[matrix L={depth} think={max_think_tokens:?} turn={idx}] utt={utt:?} parsed={parsed:?}"
            );
            match parsed {
                Some((ref name, ref args)) if name == expected_tool => {
                    // Verify no slot bleed from previous turns.
                    if expected_tool == "set_lights"
                        && utt.contains("red")
                        && max_think_tokens.is_none()
                        && (args.get("brightness").is_some() || args.get("level").is_some())
                    {
                        failures.push(format!(
                            "L={depth} think={max_think_tokens:?} {utt:?}: unexpected brightness/level in {args}"
                        ));
                    }
                    if expected_tool == "set_thermostat" && args.get("color").is_some() {
                        failures.push(format!(
                            "L={depth} think={max_think_tokens:?} {utt:?}: color bled into thermostat call {args}"
                        ));
                    }
                    if expected_tool == "set_lights"
                        && utt.contains("off")
                        && args.get("color").is_some()
                    {
                        failures.push(format!(
                            "L={depth} think={max_think_tokens:?} {utt:?}: previous color bled into off call {args}"
                        ));
                    }
                }
                other => {
                    failures.push(format!(
                        "L={depth} think={max_think_tokens:?} {utt:?}: expected {expected_tool}, got {other:?}"
                    ));
                }
            }
        }

        // First turn is cold (1 miss), remaining 3 turns must reuse the cached prefix (3 hits).
        let stats = backend.prefix_cache_stats();
        eprintln!(
            "[matrix L={depth} think={max_think_tokens:?}] prefix_cache hits={} misses={}",
            stats.hits, stats.misses
        );
        if stats.misses < 1 || stats.hits < 3 {
            failures.push(format!(
                "L={depth} think={max_think_tokens:?}: expected >=1 miss and >=3 warm hits, got {stats:?}"
            ));
        }
    }
    assert!(failures.is_empty(), "failures:\n{}", failures.join("\n"));
}

#[test]
#[allow(clippy::too_many_lines)]
fn quickwah_lights_thermostat_selectors_queries_and_stt_mishearings_l20() {
    let Some(path) = resolve_model_path() else {
        return;
    };
    let model = Arc::new(NeedleModel::from_file(&path).unwrap());
    let tools = quickwah_custom_tools(&["off", "heat", "cool", "auto", "fan_only"]);

    let backend = Arc::new(NeedleBackend::new(Arc::clone(&model), 4));
    let mut cfg = AgentConfig::default();
    cfg.depth = 20;
    cfg.max_tools = 6;
    let agent = ConversationAgent::new(Arc::clone(&backend) as Arc<dyn AgentBackend>, cfg);

    let run = |utt: &str| {
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "quickwah-agent",
            "messages": [
                {"role": "system", "content": QUICKWAH_API_SYSTEM_PROMPT},
                {"role": "user", "content": utt}
            ],
            "tools": tools
        }))
        .unwrap();
        agent.handle_chat_completion(&req).unwrap()
    };

    let mut failures = Vec::new();

    // 1. Lights: color-only must not emit brightness/level.
    for (utt, expected_color) in [
        ("Set all lights to red.", "red"),
        ("Kitchen lights red.", "red"),
    ] {
        let resp = run(utt);
        let parsed = parse_first_call_args(&resp);
        eprintln!("[lights color-only] {utt:?} => {parsed:?}");
        match parsed {
            Some((name, args)) if name == "set_lights" => {
                if args.get("color").and_then(Value::as_str) != Some(expected_color) {
                    failures.push(format!(
                        "{utt:?}: expected color={expected_color}, got {args}"
                    ));
                }
                if args.get("brightness").is_some() || args.get("level").is_some() {
                    failures.push(format!(
                        "{utt:?}: color-only emitted brightness/level: {args}"
                    ));
                }
            }
            other => failures.push(format!("{utt:?}: expected set_lights, got {other:?}")),
        }
    }

    // 2. Lights: brightness-only must not emit color.
    for (utt, expected_brightness) in [
        ("Set all lights to 1 percent.", 1),
        ("Set all lights to 50%.", 50),
        ("Set all lights to 100%.", 100),
    ] {
        let resp = run(utt);
        let parsed = parse_first_call_args(&resp);
        eprintln!("[lights brightness-only] {utt:?} => {parsed:?}");
        match parsed {
            Some((name, args)) if name == "set_lights" => {
                if args.get("brightness").and_then(Value::as_i64) != Some(expected_brightness) {
                    failures.push(format!(
                        "{utt:?}: expected brightness={expected_brightness}, got {args}"
                    ));
                }
                if args.get("color").is_some() {
                    failures.push(format!("{utt:?}: brightness-only emitted color: {args}"));
                }
            }
            other => failures.push(format!("{utt:?}: expected set_lights, got {other:?}")),
        }
    }

    // 3. Lights: combined color + brightness + area, and on/off.
    {
        let utt = "Set kitchen lights to blue at 20 percent.";
        let resp = run(utt);
        let parsed = parse_first_call_args(&resp);
        eprintln!("[lights combined] {utt:?} => {parsed:?}");
        match parsed {
            Some((name, args)) if name == "set_lights" => {
                if args.get("area").and_then(Value::as_str) != Some("kitchen")
                    || args.get("color").and_then(Value::as_str) != Some("blue")
                    || args.get("brightness").and_then(Value::as_i64) != Some(20)
                {
                    failures.push(format!(
                        "{utt:?}: expected area=kitchen color=blue brightness=20, got {args}"
                    ));
                }
            }
            other => failures.push(format!("{utt:?}: expected set_lights, got {other:?}")),
        }
    }

    // 4. Thermostat: HVAC modes (heat, cool, auto, off, fan_only), temp-only, mode+temp.
    for (utt, expected_mode, expected_temp) in [
        ("Set the thermostat to heat.", Some("heat"), None),
        ("Set the thermostat to cool.", Some("cool"), None),
        ("Set the thermostat to auto.", Some("auto"), None),
        ("Set the thermostat to off.", Some("off"), None),
        ("Set the thermostat to fan only.", Some("fan_only"), None),
        ("Set thermostat to 68.", None, Some(68.0)),
        (
            "Set the thermostat to heat at 65 degrees.",
            Some("heat"),
            Some(65.0),
        ),
    ] {
        let resp = run(utt);
        let parsed = parse_first_call_args(&resp);
        eprintln!("[thermostat] {utt:?} => {parsed:?}");
        match parsed {
            Some((name, args)) if name == "set_thermostat" => {
                if let Some(m) = expected_mode {
                    if args.get("mode").and_then(Value::as_str) != Some(m) {
                        failures.push(format!("{utt:?}: expected mode={m}, got {args}"));
                    }
                }
                if let Some(t) = expected_temp {
                    let got_t = args.get("temperature").and_then(Value::as_f64);
                    if got_t.is_none_or(|v| (v - t).abs() > 0.5) {
                        failures.push(format!("{utt:?}: expected temperature={t}, got {args}"));
                    }
                }
            }
            other => failures.push(format!("{utt:?}: expected set_thermostat, got {other:?}")),
        }
    }

    // 5. Dynamic selectors: must route to `set_sensor` and not collide with `set_thermostat`.
    {
        let (utt, expected_opt) = ("Set the thermostat sensor to bedroom.", "Bedroom");
        let resp = run(utt);
        let parsed = parse_first_call_args(&resp);
        eprintln!("[selector] {utt:?} => {parsed:?}");
        match parsed {
            Some((name, args)) if name == "set_sensor" => {
                if args.get("option").and_then(Value::as_str) != Some(expected_opt) {
                    failures.push(format!(
                        "{utt:?}: expected option={expected_opt}, got {args}"
                    ));
                }
            }
            other => failures.push(format!("{utt:?}: expected set_sensor, got {other:?}")),
        }
    }

    // 5b. Multi-select fallback (`select_option`) routing.
    {
        let select_tools = vec![
            quickwah_custom_tools(&["off", "heat", "cool", "auto", "fan_only"])
                .into_iter()
                .next()
                .unwrap(),
            json!({
                "type": "function",
                "function": {
                    "name": "select_option",
                    "description": "Select an option for a helper such as Thermostat sensor or Away mode.",
                    "triggers": [r"^(?![\s\S]*\b(and|then|also)\b)[\s\S]*\b(away\s+mode|thermostat\s+sensor)\b"],
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "option": {"type": "string", "enum": ["Living room", "Bedroom", "Home", "Away"]},
                            "target": {"type": "string", "enum": ["thermostat sensor", "away mode"]}
                        },
                        "required": ["option", "target"]
                    }
                }
            }),
        ];
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "quickwah-agent",
            "messages": [
                {"role": "system", "content": QUICKWAH_API_SYSTEM_PROMPT},
                {"role": "user", "content": "Select Away for away mode."}
            ],
            "tools": select_tools
        }))
        .unwrap();
        let resp = agent.handle_chat_completion(&req).unwrap();
        let parsed = parse_first_call_args(&resp);
        eprintln!("[select_option] \"Select Away for away mode.\" => {parsed:?}");
        match parsed {
            Some((name, args)) if name == "select_option" => {
                if args.get("option").and_then(Value::as_str) != Some("Away") {
                    failures.push(format!("select_option: expected option=Away, got {args}"));
                }
            }
            other => failures.push(format!(
                "select_option: expected select_option, got {other:?}"
            )),
        }
    }

    // 6. State & weather queries (`get_state`).
    for (utt, expected_targets) in [
        ("What is the thermostat set to?", &["thermostat"][..]),
        ("What is the weather?", &["weather", "outside"][..]),
        (
            "What is the temperature outside?",
            &["outside", "weather"][..],
        ),
        ("What is the status of the kitchen?", &["kitchen"][..]),
    ] {
        let resp = run(utt);
        let parsed = parse_first_call_args(&resp);
        eprintln!("[get_state] {utt:?} => {parsed:?}");
        match parsed {
            Some((name, args)) if name == "get_state" => {
                let got = args.get("target").and_then(Value::as_str).unwrap_or("");
                if !expected_targets.contains(&got) {
                    failures.push(format!(
                        "{utt:?}: expected target in {expected_targets:?}, got {args}"
                    ));
                }
            }
            other => failures.push(format!("{utt:?}: expected get_state, got {other:?}")),
        }
    }

    // 7. Realistic Whistle STT mishearings.
    for (utt, expected_tool) in [
        ("Said all lights to blue.", "set_lights"),
        ("Set the thermos that to 68.", "set_thermostat"),
        ("What is the thermostat said to?", "get_state"),
    ] {
        let resp = run(utt);
        let parsed = parse_first_call_args(&resp);
        eprintln!("[stt-mishearing] {utt:?} => {parsed:?}");
        match parsed {
            Some((name, _)) if name == expected_tool => {}
            other => failures.push(format!("{utt:?}: expected {expected_tool}, got {other:?}")),
        }
    }

    // 8. Negative / out-of-scope prompts must not fire a random control tool.
    let control_tools = [
        "set_lights",
        "set_thermostat",
        "set_sensor",
        "set_switch",
        "set_cover",
    ];
    for utt in [
        "Tell me a short joke about cats.",
        "What is the capital of France?",
    ] {
        let resp = run(utt);
        let tool_calls = resp.choices[0].message.tool_calls.as_deref().unwrap_or(&[]);
        eprintln!(
            "[out-of-scope] {utt:?} => finish={} calls={tool_calls:?} content={:?}",
            resp.choices[0].finish_reason, resp.choices[0].message.content
        );
        if tool_calls
            .iter()
            .any(|c| control_tools.contains(&c.function.name.as_str()))
        {
            failures.push(format!(
                "{utt:?}: out-of-scope prompt unexpectedly fired a control tool: {tool_calls:?}"
            ));
        }
    }
    {
        let resp = run("What is the capital of France?");
        let tool_calls = resp.choices[0].message.tool_calls.as_deref().unwrap_or(&[]);
        if !tool_calls.is_empty() {
            failures.push(format!(
                "general knowledge question unexpectedly fired tools: {tool_calls:?}"
            ));
        }
    }

    assert!(failures.is_empty(), "failures:\n{}", failures.join("\n"));
}

#[test]
#[allow(clippy::too_many_lines)]
fn cactus_parity_smart_home_suite_l20() {
    let Some(path) = resolve_model_path() else {
        return;
    };
    let model = Arc::new(NeedleModel::from_file(&path).unwrap());

    let areas = [
        "all",
        "bedroom",
        "garage",
        "hallway",
        "kitchen",
        "living room",
        "office",
    ];
    let colors = [
        "red",
        "green",
        "blue",
        "yellow",
        "orange",
        "purple",
        "pink",
        "cyan",
        "white",
        "warm white",
        "cool white",
    ];

    let tools = vec![
        json!({
            "type": "function",
            "function": {
                "name": "set_lights",
                "description": "Turn lights on or off, or set exact brightness (1-100) or color. Never use for relative dim/brighten.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "state": {"type": "string", "enum": ["on", "off"], "default": "on", "description": "Whether lights should be on or off"},
                        "area": {"type": "string", "enum": areas, "description": "Room or 'all'"},
                        "brightness": {"type": "integer", "minimum": 1, "maximum": 100, "description": "Brightness percent (1-100)"},
                        "color": {"type": "string", "enum": colors, "description": "Light color name"}
                    },
                    "required": ["state"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "adjust_lights",
                "description": "Make lights brighter or dimmer by a relative step. Never use for exact percentage.",
                "triggers": [r"^(?![\s\S]*\b(and|then|also)\b)[\s\S]*\b(dim|dimmer|brighten|brighter)\b"],
                "parameters": {
                    "type": "object",
                    "properties": {
                        "direction": {"type": "string", "enum": ["dim", "brighten"], "description": "Relative brightness direction"},
                        "area": {"type": "string", "enum": areas, "description": "Room or 'all'"}
                    },
                    "required": ["direction"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "set_thermostat",
                "description": "Set the target thermostat temperature in degrees (50-90).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "temperature": {"type": "integer", "minimum": 50, "maximum": 90, "description": "Target temperature in degrees"},
                        "mode": {"type": "string", "enum": ["off", "heat", "cool", "auto", "heat cool", "fan only"], "description": "Optional HVAC mode"}
                    },
                    "required": ["temperature"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "set_thermostat_mode",
                "description": "Switch the thermostat HVAC mode without changing temperature.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "mode": {"type": "string", "enum": ["off", "heat", "cool", "auto", "heat cool", "fan only"], "description": "HVAC mode"}
                    },
                    "required": ["mode"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "adjust_thermostat",
                "description": "Make the home warmer or cooler by a relative delta.",
                "triggers": [r"^(?![\s\S]*\b(and|then|also)\b)[\s\S]*\b(warmer|cooler|too\s+cold|too\s+hot|freezing|chilly)\b"],
                "parameters": {
                    "type": "object",
                    "properties": {
                        "direction": {"type": "string", "enum": ["warmer", "cooler"], "description": "Relative temperature direction"},
                        "degrees": {"type": "integer", "minimum": 1, "maximum": 10, "default": 2, "description": "Relative degree step"}
                    },
                    "required": ["direction"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "set_lock",
                "description": "Lock or unlock a door.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "state": {"type": "string", "enum": ["lock", "unlock"], "description": "Desired lock state"},
                        "target": {"type": "string", "enum": ["front door", "back door"], "default": "front door", "description": "Door to lock or unlock"}
                    },
                    "required": ["state"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "control_media",
                "description": "Control music, TV, or media playback: pause, resume, stop, next, previous, louder, or quieter.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["pause", "resume", "stop", "next", "previous", "louder", "quieter"], "description": "Playback action"}
                    },
                    "required": ["action"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "get_state",
                "description": "Check the current thermostat, weather, or room status. Never use to change settings.",
                "triggers": [r"^(?![\s\S]*\b(and|then|also)\b)[\s\S]*\b(what(?:'s| is)\b.*\b(weather|temperature|thermostat|status)|how\s+(?:warm|cold|hot)\s+is)\b"],
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target": {"type": "string", "enum": ["thermostat", "weather", "outside", "kitchen", "bedroom", "living room", "office"], "description": "Entity or room to inspect"}
                    },
                    "required": ["target"]
                }
            }
        }),
    ];

    let backend = Arc::new(NeedleBackend::new(Arc::clone(&model), 4));
    let agent = ConversationAgent::new(
        Arc::clone(&backend) as Arc<dyn AgentBackend>,
        AgentConfig::default(),
    );

    let run = |utt: &str| {
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "quickwah-agent",
            "messages": [{"role": "user", "content": utt}],
            "tools": tools
        }))
        .unwrap();
        agent.handle_chat_completion(&req).unwrap()
    };

    // 1. "All lights off." must NOT hallucinate `area: "office"`.
    let resp_off = run("All lights off.");
    let (name_off, args_off) =
        parse_first_call_args(&resp_off).expect("All lights off should call set_lights");
    assert_eq!(name_off, "set_lights");
    assert_eq!(args_off["state"], "off");
    assert_ne!(args_off.get("area").and_then(Value::as_str), Some("office"));

    // 2. Color-only light command restores required `state: "on"` via default.
    let resp_blue = run("Set kitchen lights to blue.");
    let (name_blue, args_blue) =
        parse_first_call_args(&resp_blue).expect("blue lights should call set_lights");
    assert_eq!(name_blue, "set_lights");
    assert_eq!(args_blue["state"], "on");
    assert_eq!(args_blue["area"], "kitchen");
    assert_eq!(args_blue["color"], "blue");

    // 3. Triggered relative commands (`adjust_lights`, `adjust_thermostat`) + warm prefix cache.
    let resp_dim = run("Dim the kitchen lights.");
    let (name_dim, args_dim) =
        parse_first_call_args(&resp_dim).expect("dim should trigger adjust_lights");
    assert_eq!(name_dim, "adjust_lights");
    assert_eq!(args_dim["direction"], "dim");

    let resp_warm = run("Make it warmer.");
    let (name_warm, args_warm) =
        parse_first_call_args(&resp_warm).expect("warmer should trigger adjust_thermostat");
    assert_eq!(name_warm, "adjust_thermostat");
    assert_eq!(args_warm["direction"], "warmer");

    // 4. Negation refusal (withheld even if a trigger would match).
    let resp_neg = run("Don't turn on the kitchen lights.");
    assert!(
        resp_neg.choices[0].message.tool_calls.is_none(),
        "negated command must be refused, got: {:?}",
        resp_neg.choices[0].message.tool_calls
    );

    // 5. Out-of-bounds number (150 > maximum 100) must not fabricate a valid in-range number.
    let resp_oob = run("Set the thermostat to 150 degrees.");
    assert!(
        resp_oob.choices[0].message.tool_calls.is_none(),
        "out-of-bounds thermostat temperature must be refused, got: {:?}",
        resp_oob.choices[0].message.tool_calls
    );

    // 6. Irrelevant question refusal.
    let resp_irr = run("What is the capital of France?");
    assert!(
        resp_irr.choices[0].message.tool_calls.is_none(),
        "irrelevant question must be refused, got: {:?}",
        resp_irr.choices[0].message.tool_calls
    );

    // 7. Parallel multi-call command (multiple actions in one turn).
    let resp_multi = run("Turn off the kitchen lights, lock the front door, and pause the music.");
    let multi_calls = resp_multi.choices[0]
        .message
        .tool_calls
        .as_deref()
        .unwrap_or(&[]);
    let multi_names: Vec<&str> = multi_calls
        .iter()
        .map(|c| c.function.name.as_str())
        .collect();
    assert!(
        multi_names.len() >= 2
            && multi_names.contains(&"set_lights")
            && multi_names.contains(&"set_lock"),
        "expected parallel calls including set_lights and set_lock, got: {multi_names:?}"
    );

    // 8. 100% warm PrefixKvCache reuse across all 8 turns (including triggered turns!).
    let stats = backend.prefix_cache_stats();
    assert_eq!(
        stats.misses, 1,
        "expected exactly 1 cold prefix miss, got {stats:?}"
    );
    assert_eq!(
        stats.hits, 7,
        "expected 7 warm prefix hits across all turns, got {stats:?}"
    );
}
