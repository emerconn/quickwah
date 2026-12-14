//! End-to-end HTTP integration tests for `quickwah-agent`'s OpenAI-compatible
//! `/v1/chat/completions` server against realistic Home Assistant Assist payloads.

use std::collections::HashSet;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use needle_engine::{NeedleModel, parse_response};
use quickwah_agent::{
    AgentBackend, AgentConfig, AgentError, ChatCompletionResponse, ConfidenceThresholds,
    ConversationAgent, HttpServerState, InferenceRequest, InferenceResult, ModelsResponse,
    NeedleBackend, PrefixCacheStats, PrefixKey, run_http_server,
};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;

/// Deterministic mock inference backend that records every request and tracks prefix cache hits.
struct MockBackend {
    seen_prefixes: Mutex<HashSet<PrefixKey>>,
    requests: Mutex<Vec<InferenceRequest>>,
    stats: Mutex<PrefixCacheStats>,
    next_output: Mutex<String>,
    next_confidence: Mutex<Option<f32>>,
}

impl MockBackend {
    fn new(raw_output: impl Into<String>, confidence: Option<f32>) -> Self {
        Self {
            seen_prefixes: Mutex::new(HashSet::new()),
            requests: Mutex::new(Vec::new()),
            stats: Mutex::new(PrefixCacheStats::default()),
            next_output: Mutex::new(raw_output.into()),
            next_confidence: Mutex::new(confidence),
        }
    }

    fn set_response(&self, raw_output: impl Into<String>, confidence: Option<f32>) {
        *self.next_output.lock().unwrap() = raw_output.into();
        *self.next_confidence.lock().unwrap() = confidence;
    }

    fn call_count(&self) -> usize {
        self.requests.lock().unwrap().len()
    }

    fn last_request(&self) -> InferenceRequest {
        self.requests.lock().unwrap().last().unwrap().clone()
    }
}

impl AgentBackend for MockBackend {
    fn infer(&self, req: &InferenceRequest) -> Result<InferenceResult, AgentError> {
        let mut seen = self.seen_prefixes.lock().unwrap();
        let hit = !seen.insert(req.prefix_key.clone());
        {
            let mut st = self.stats.lock().unwrap();
            if hit {
                st.hits += 1;
            } else {
                st.misses += 1;
            }
        }
        self.requests.lock().unwrap().push(req.clone());

        let raw = self.next_output.lock().unwrap().clone();
        let confidence = *self.next_confidence.lock().unwrap();
        let parsed = parse_response(&raw)?;

        Ok(InferenceResult {
            raw_output: raw,
            parsed,
            confidence,
            triggered: false,
            prefix_cache_hit: hit,
            prompt_tokens: req.prefix_text.len() / 4 + req.turn_suffix.len() / 4,
            completion_tokens: 16,
            trace: None,
        })
    }

    fn prefix_cache_stats(&self) -> PrefixCacheStats {
        *self.stats.lock().unwrap()
    }
}

async fn start_test_server(
    agent: Arc<ConversationAgent>,
) -> (std::net::SocketAddr, watch::Sender<bool>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let state = Arc::new(HttpServerState::new(agent, 2));
    let (tx, rx) = watch::channel(false);
    tokio::spawn(async move {
        let _ = run_http_server(listener, state, rx).await;
    });
    (addr, tx)
}

async fn send_raw_http(addr: std::net::SocketAddr, raw_request: &str) -> (u16, String, String) {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    stream.write_all(raw_request.as_bytes()).await.unwrap();
    stream.flush().await.unwrap();

    let mut resp_bytes = Vec::new();
    stream.read_to_end(&mut resp_bytes).await.unwrap();
    let resp_str = String::from_utf8(resp_bytes).unwrap();
    let (headers_part, body_part) = resp_str.split_once("\r\n\r\n").unwrap();
    let status_line = headers_part.lines().next().unwrap();
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (status, headers_part.to_owned(), body_part.to_owned())
}

async fn post_chat(
    addr: std::net::SocketAddr,
    payload: &Value,
    auth_header: Option<&str>,
) -> (u16, String, String) {
    let body = serde_json::to_string(payload).unwrap();
    let auth = auth_header.map_or_else(String::new, |h| format!("Authorization: {h}\r\n"));
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: localhost\r\n\
         Content-Type: application/json\r\n\
         {auth}\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         \r\n\
         {body}",
        body.len()
    );
    send_raw_http(addr, &req).await
}

fn ha_assist_tools() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "HassTurnOn",
                "description": "Turns on/opens a device or entity",
                "strict": true,
                "triggers": ["turn on", "switch on"],
                "parameters": {
                    "type": "object",
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "additionalProperties": false,
                    "properties": {
                        "name": {"type": "string"},
                        "areaName": {"type": "string"},
                        "deviceClass": {"type": "string", "triggers": ["light"]},
                        "domain": {"type": "array", "items": {"type": "string"}}
                    }
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "HassLightSet",
                "description": "Sets the brightness or color of a light",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "area": {"type": "string"},
                        "brightness": {"type": "integer"}
                    }
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "HassGetState",
                "description": "Gets the current state of an entity or sensor",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "area": {"type": "string"}
                    }
                }
            }
        }),
    ]
}

#[tokio::test]
async fn action_intent_normalization_alias_restoration_prefix_cache_and_fast_confirmation() {
    let backend = Arc::new(MockBackend::new(
        r#"<think>User wants kitchen lights on.</think>
<tool_call>[{"name":"hass_turn_on","arguments":{"area_name":"kitchen","device_class":"light","domain":["light"]}}]</tool_call>"#,
        Some(0.92),
    ));
    let agent = Arc::new(ConversationAgent::new(
        Arc::clone(&backend) as Arc<dyn AgentBackend>,
        AgentConfig::default(),
    ));
    let (addr, shutdown) = start_test_server(agent).await;

    // Turn 1a: initial utterance -> cold prefix cache miss, emits restored HA tool call.
    let turn1_payload = json!({
        "model": "needle3",
        "messages": [
            {"role": "system", "content": "date: 2026-09-18 Fri 09:41"},
            {"role": "user", "content": "it's dark in the kitchen"}
        ],
        "tools": ha_assist_tools()
    });
    let (status, _, body) = post_chat(addr, &turn1_payload, None).await;
    assert_eq!(status, 200);
    let resp1: ChatCompletionResponse = serde_json::from_str(&body).unwrap();
    assert_eq!(resp1.choices[0].finish_reason, "tool_calls");
    let calls = resp1.choices[0].message.tool_calls.as_ref().unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].function.name, "HassTurnOn");
    let args: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
    assert_eq!(args["areaName"], "kitchen");
    assert_eq!(args["deviceClass"], "light");

    // Verify schema normalization stripped untrained keys & unwrapped function wrappers.
    let recorded = backend.last_request();
    assert_eq!(recorded.normalized_tools[0]["name"], "hass_turn_on");
    assert!(recorded.normalized_tools[0].get("triggers").is_none());
    assert!(recorded.normalized_tools[0].get("strict").is_none());
    assert!(
        recorded.normalized_tools[0]["parameters"]
            .get("$schema")
            .is_none()
    );
    assert!(
        recorded.normalized_tools[0]["parameters"]["properties"]["device_class"]
            .get("triggers")
            .is_none()
    );
    assert_eq!(backend.prefix_cache_stats().misses, 1);
    assert_eq!(backend.prefix_cache_stats().hits, 0);

    // Turn 1b: second utterance with identical tool prefix -> prefix KV cache HIT!
    let repeat_payload = json!({
        "model": "needle3",
        "messages": [
            {"role": "system", "content": "date: 2026-09-18 Fri 09:41"},
            {"role": "user", "content": "please turn on the kitchen lights"}
        ],
        "tools": ha_assist_tools()
    });
    let (status_b, _, _) = post_chat(addr, &repeat_payload, None).await;
    assert_eq!(status_b, 200);
    assert_eq!(backend.prefix_cache_stats().hits, 1);
    assert_eq!(backend.call_count(), 2);

    // Turn 2: Home Assistant sends `role: "tool"` result -> fast templated confirmation, 0 LLM calls!
    let call_id = calls[0].id.clone();
    let turn2_payload = json!({
        "model": "needle3",
        "messages": [
            {"role": "system", "content": "date: 2026-09-18 Fri 09:41"},
            {"role": "user", "content": "it's dark in the kitchen"},
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "HassTurnOn",
                        "arguments": "{\"area\":\"kitchen\",\"domain\":[\"light\"]}"
                    }
                }]
            },
            {
                "role": "tool",
                "tool_call_id": call_id,
                "content": "{\"success\":true}"
            }
        ],
        "tools": ha_assist_tools()
    });
    let (status2, _, body2) = post_chat(addr, &turn2_payload, None).await;
    assert_eq!(status2, 200);
    let resp2: ChatCompletionResponse = serde_json::from_str(&body2).unwrap();
    assert_eq!(resp2.choices[0].finish_reason, "stop");
    assert!(resp2.choices[0].message.tool_calls.is_none());
    assert_eq!(
        resp2.choices[0].message.content.as_deref(),
        Some("Turned on the kitchen lights.")
    );
    // Crucial: fast templated confirmation skipped the second autoregressive model pass!
    assert_eq!(backend.call_count(), 2);

    let _ = shutdown.send(true);
}

#[tokio::test]
async fn query_intent_returns_natural_reply_from_state_or_model() {
    let backend = Arc::new(MockBackend::new(
        r#"<think>User asks kitchen temperature.</think>
<tool_call>[{"name":"hass_get_state","arguments":{"name":"kitchen temperature"}}]</tool_call>"#,
        Some(0.95),
    ));
    let agent = Arc::new(ConversationAgent::new(
        Arc::clone(&backend) as Arc<dyn AgentBackend>,
        AgentConfig::default(),
    ));
    let (addr, shutdown) = start_test_server(agent).await;

    // Turn 1: emits HassGetState.
    let (status1, _, body1) = post_chat(
        addr,
        &json!({
            "model": "needle3",
            "messages": [{"role": "user", "content": "what's the temperature in the kitchen?"}],
            "tools": ha_assist_tools()
        }),
        None,
    )
    .await;
    assert_eq!(status1, 200);
    let resp1: ChatCompletionResponse = serde_json::from_str(&body1).unwrap();
    let call = &resp1.choices[0].message.tool_calls.as_ref().unwrap()[0];
    assert_eq!(call.function.name, "HassGetState");

    // Turn 2a: structured HA state result -> natural spoken reply.
    let (status2, _, body2) = post_chat(
        addr,
        &json!({
            "model": "needle3",
            "messages": [
                {"role": "user", "content": "what's the temperature in the kitchen?"},
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [call]
                },
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": "{\"data\":{\"success\":[{\"name\":\"Kitchen Temperature\",\"state\":\"71\",\"attributes\":{\"unit_of_measurement\":\"°F\"}}]}}"
                }
            ],
            "tools": ha_assist_tools()
        }),
        None,
    )
    .await;
    assert_eq!(status2, 200);
    let resp2: ChatCompletionResponse = serde_json::from_str(&body2).unwrap();
    assert_eq!(resp2.choices[0].finish_reason, "stop");
    assert_eq!(
        resp2.choices[0].message.content.as_deref(),
        Some("Kitchen Temperature is 71 °F.")
    );

    // Turn 2b: unstructured query result -> deterministic fallback with 0 extra model passes.
    let (status3, _, body3) = post_chat(
        addr,
        &json!({
            "model": "needle3",
            "messages": [
                {"role": "user", "content": "will it rain today?"},
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_weather_1",
                        "type": "function",
                        "function": {"name": "HassGetWeather", "arguments": "{}"}
                    }]
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_weather_1",
                    "content": "{\"hourly\":[{\"precip_prob\":80}]}"
                }
            ],
            "tools": ha_assist_tools()
        }),
        None,
    )
    .await;
    assert_eq!(status3, 200);
    let resp3: ChatCompletionResponse = serde_json::from_str(&body3).unwrap();
    assert_eq!(
        resp3.choices[0].message.content.as_deref(),
        Some("Sorry, I couldn't summarize that information.")
    );
    assert_eq!(backend.call_count(), 1);

    let _ = shutdown.send(true);
}

#[tokio::test]
async fn empty_tools_and_confidence_gating_refuse_or_confirm() {
    let backend = Arc::new(MockBackend::new(
        r#"<think>Uncertain match.</think>
<tool_call>[{"name":"hass_turn_on","arguments":{"name":"kitchen lights"}}]</tool_call>"#,
        Some(0.50),
    ));
    let mut config = AgentConfig::default();
    config.confidence = ConfidenceThresholds::new(0.70, 0.35);
    let agent = Arc::new(ConversationAgent::new(
        Arc::clone(&backend) as Arc<dyn AgentBackend>,
        config,
    ));
    let (addr, shutdown) = start_test_server(agent).await;

    // 1. Empty tool list `[]` -> immediate refusal, 0 backend calls.
    let (status_empty, _, body_empty) = post_chat(
        addr,
        &json!({
            "model": "needle3",
            "messages": [{"role": "user", "content": "tell me a joke"}],
            "tools": []
        }),
        None,
    )
    .await;
    assert_eq!(status_empty, 200);
    let resp_empty: ChatCompletionResponse = serde_json::from_str(&body_empty).unwrap();
    assert_eq!(resp_empty.choices[0].finish_reason, "stop");
    assert!(resp_empty.choices[0].message.tool_calls.is_none());
    assert_eq!(backend.call_count(), 0);

    // 2. Medium confidence (0.50 in [0.35, 0.70)) -> asks confirmation, no tool_calls.
    let (status_confirm, _, body_confirm) = post_chat(
        addr,
        &json!({
            "model": "needle3",
            "messages": [{"role": "user", "content": "maybe the kitchen"}],
            "tools": ha_assist_tools()
        }),
        None,
    )
    .await;
    assert_eq!(status_confirm, 200);
    let resp_confirm: ChatCompletionResponse = serde_json::from_str(&body_confirm).unwrap();
    assert_eq!(resp_confirm.choices[0].finish_reason, "stop");
    assert!(resp_confirm.choices[0].message.tool_calls.is_none());
    assert!(
        resp_confirm.choices[0]
            .message
            .content
            .as_deref()
            .unwrap()
            .contains("Just to confirm")
    );

    // 3. Low confidence (0.15 < 0.35) -> refuses.
    backend.set_response(
        r#"<think>Very unsure.</think>
<tool_call>[{"name":"hass_turn_on","arguments":{"name":"kitchen lights"}}]</tool_call>"#,
        Some(0.15),
    );
    let (status_refuse, _, body_refuse) = post_chat(
        addr,
        &json!({
            "model": "needle3",
            "messages": [{"role": "user", "content": "what is quantum gravity"}],
            "tools": ha_assist_tools()
        }),
        None,
    )
    .await;
    assert_eq!(status_refuse, 200);
    let resp_refuse: ChatCompletionResponse = serde_json::from_str(&body_refuse).unwrap();
    assert_eq!(resp_refuse.choices[0].finish_reason, "stop");
    assert!(resp_refuse.choices[0].message.tool_calls.is_none());
    assert!(
        resp_refuse.choices[0]
            .message
            .content
            .as_deref()
            .unwrap()
            .contains("Sorry")
    );

    // 4. Explicit model refusal `<tool_call>[]</tool_call>`.
    backend.set_response(
        "<think>No matching tool.</think>\n<tool_call>[]</tool_call>",
        Some(0.95),
    );
    let (status_model_ref, _, body_model_ref) = post_chat(
        addr,
        &json!({
            "model": "needle3",
            "messages": [{"role": "user", "content": "play chess with me"}],
            "tools": ha_assist_tools()
        }),
        None,
    )
    .await;
    assert_eq!(status_model_ref, 200);
    let resp_model_ref: ChatCompletionResponse = serde_json::from_str(&body_model_ref).unwrap();
    assert_eq!(resp_model_ref.choices[0].finish_reason, "stop");
    assert!(resp_model_ref.choices[0].message.tool_calls.is_none());

    let _ = shutdown.send(true);
}

#[tokio::test]
async fn shortlists_large_tool_catalogs_and_supports_sse_and_models_endpoint() {
    let backend = Arc::new(MockBackend::new(
        r#"<think>Adjusting light.</think>
<tool_call>[{"name":"hass_light_set","arguments":{"name":"desk lamp","brightness":60}}]</tool_call>"#,
        Some(0.91),
    ));
    let mut config = AgentConfig::default();
    config.max_tools = 20;
    let agent = Arc::new(ConversationAgent::new(
        Arc::clone(&backend) as Arc<dyn AgentBackend>,
        config,
    ));
    let (addr, shutdown) = start_test_server(agent).await;

    // GET /v1/models
    let (status_models, _, body_models) = send_raw_http(
        addr,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert_eq!(status_models, 200);
    let models: ModelsResponse = serde_json::from_str(&body_models).unwrap();
    assert_eq!(models.data[0].id, "quickwah-agent");

    // GET /healthz
    let (status_health, _, body_health) = send_raw_http(
        addr,
        "GET /healthz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert_eq!(status_health, 200);
    let health_json: Value = serde_json::from_str(&body_health).unwrap();
    assert_eq!(health_json["status"], "ok");
    assert_eq!(health_json["version"], env!("CARGO_PKG_VERSION"));

    // >24 tools shortlisted down to 20, with `stream: true` SSE response.
    let mut big_tools: Vec<Value> = (0..30)
        .map(|i| {
            json!({
                "type": "function",
                "function": {
                    "name": format!("ExtraTool{i}"),
                    "description": format!("Unrelated helper {i}"),
                    "parameters": {"type": "object", "properties": {}}
                }
            })
        })
        .collect();
    big_tools.extend(ha_assist_tools());

    let (status_sse, headers_sse, body_sse) = post_chat(
        addr,
        &json!({
            "model": "needle3",
            "stream": true,
            "messages": [{"role": "user", "content": "set the desk lamp brightness to 60"}],
            "tools": big_tools
        }),
        None,
    )
    .await;
    assert_eq!(status_sse, 200);
    assert!(headers_sse.contains("text/event-stream"));
    assert!(body_sse.contains("HassLightSet"));
    assert!(body_sse.ends_with("data: [DONE]\n\n"));
    assert_eq!(backend.last_request().normalized_tools.len(), 20);

    let _ = shutdown.send(true);
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn entity_context_preserves_prefix_cache_and_caches_tool_embeddings() {
    use quickwah_agent::EntitySummary;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingEmbedBackend {
        inner: MockBackend,
        embed_calls: AtomicUsize,
    }

    impl AgentBackend for CountingEmbedBackend {
        fn infer(&self, req: &InferenceRequest) -> Result<InferenceResult, AgentError> {
            self.inner.infer(req)
        }

        fn embed(&self, text: &str, _depth: usize) -> Result<Option<Vec<f32>>, AgentError> {
            self.embed_calls.fetch_add(1, Ordering::SeqCst);
            let mut v = vec![0.0f32; 8];
            for (i, b) in text.bytes().enumerate() {
                v[i % 8] += f32::from(b) / 255.0;
            }
            Ok(Some(v))
        }

        fn prefix_cache_stats(&self) -> PrefixCacheStats {
            self.inner.prefix_cache_stats()
        }
    }

    let backend = Arc::new(CountingEmbedBackend {
        inner: MockBackend::new(
            "<think>No match.</think>\n<tool_call>[]</tool_call>",
            Some(0.9),
        ),
        embed_calls: AtomicUsize::new(0),
    });

    // 32 entities (> 20 cap) + 12 tools (> max_tools = 6) mimics the NAS HA setup.
    let entities: Vec<EntitySummary> = (0..32)
        .map(|i| EntitySummary {
            entity_id: format!("light.room_{i}"),
            domain: "light".to_owned(),
            name: format!("Room {i} Light"),
            area: Some(format!("Room {i}")),
            aliases: Vec::new(),
        })
        .collect();
    let tools: Vec<Value> = (0..12)
        .map(|i| {
            json!({
                "type": "function",
                "function": {
                    "name": format!("HassAction{i}"),
                    "description": format!("Shared smart home action {i}"),
                    "parameters": {"type": "object", "properties": {"name": {"type": "string"}}}
                }
            })
        })
        .collect();

    let mut cfg = AgentConfig::default();
    cfg.max_tools = 12; // keep tool set constant first to verify entity context doesn't bust prefix cache
    let agent = Arc::new(ConversationAgent::new(backend.clone(), cfg).with_entities(entities));
    let (addr, shutdown) = start_test_server(agent).await;

    let body1 = json!({
        "model": "needle3",
        "messages": [
            {"role": "system", "content": "You are a voice assistant."},
            {"role": "user", "content": "turn on room 1 light"}
        ],
        "tools": tools
    });
    let body2 = json!({
        "model": "needle3",
        "messages": [
            {"role": "system", "content": "You are a voice assistant."},
            {"role": "user", "content": "turn off room 28 light"}
        ],
        "tools": tools
    });

    let (s1, _, _) = post_chat(addr, &body1, None).await;
    let (s2, _, _) = post_chat(addr, &body2, None).await;
    assert_eq!(s1, 200);
    assert_eq!(s2, 200);
    // Different utterances shortlist different entities, yet static prefix_key must HIT!
    assert_eq!(backend.prefix_cache_stats().misses, 1);
    assert_eq!(backend.prefix_cache_stats().hits, 1);
    assert!(
        backend
            .inner
            .last_request()
            .prefix_text
            .contains("<context>")
    );
    assert!(
        !backend
            .inner
            .last_request()
            .turn_suffix
            .contains("<context>")
    );
    let _ = shutdown.send(true);

    // Now verify tool embedding cache when raw_tools.len() > max_tools.
    let backend2 = Arc::new(CountingEmbedBackend {
        inner: MockBackend::new(
            "<think>No match.</think>\n<tool_call>[]</tool_call>",
            Some(0.9),
        ),
        embed_calls: AtomicUsize::new(0),
    });
    let mut cfg2 = AgentConfig::default();
    cfg2.max_tools = 6;
    let agent2 = Arc::new(ConversationAgent::new(backend2.clone(), cfg2));
    let (addr2, shutdown2) = start_test_server(agent2).await;

    let (s3, _, _) = post_chat(addr2, &body1, None).await;
    assert_eq!(s3, 200);
    // First turn embeds 1 query + 12 tools = 13 calls.
    assert_eq!(backend2.embed_calls.load(Ordering::SeqCst), 13);

    let (s4, _, _) = post_chat(addr2, &body2, None).await;
    assert_eq!(s4, 200);
    // Second turn only embeds the new query (all 12 tool embeddings are cached) = 14 calls total.
    assert_eq!(backend2.embed_calls.load(Ordering::SeqCst), 14);
    let _ = shutdown2.send(true);
}

#[derive(Clone, Default)]
struct SharedLogBuffer(Arc<Mutex<Vec<u8>>>);

impl Write for SharedLogBuffer {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[tokio::test]
async fn ha_token_and_bearer_key_are_never_logged() {
    let ha_secret = "ha-super-secret-long-lived-token-98765";
    let api_secret = "sk-agent-secret-bearer-key-54321";

    let buf = SharedLogBuffer::default();
    let writer_buf = buf.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::DEBUG)
        .with_writer(move || writer_buf.clone())
        .with_ansi(false)
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);

    let config = AgentConfig::default()
        .with_ha_token(Some(ha_secret.to_owned()))
        .with_api_key(Some(api_secret.to_owned()));
    tracing::debug!(?config, "loaded agent config");

    let backend = Arc::new(MockBackend::new(
        "<think>No match.</think>\n<tool_call>[]</tool_call>",
        Some(0.9),
    ));
    let agent = Arc::new(ConversationAgent::new(backend, config));
    let (addr, shutdown) = start_test_server(agent).await;

    // Missing auth -> 401
    let (status_unauth, _, _) = post_chat(
        addr,
        &json!({"model": "needle3", "messages": [{"role": "user", "content": "hi"}], "tools": []}),
        None,
    )
    .await;
    assert_eq!(status_unauth, 401);

    // Valid auth -> 200
    let (status_ok, _, _) = post_chat(
        addr,
        &json!({"model": "needle3", "messages": [{"role": "user", "content": "hi"}], "tools": []}),
        Some(&format!("Bearer {api_secret}")),
    )
    .await;
    assert_eq!(status_ok, 200);

    let logs = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
    assert!(!logs.contains(ha_secret), "HA_TOKEN leaked into logs!");
    assert!(!logs.contains(api_secret), "API key leaked into logs!");
    assert!(logs.contains("[REDACTED]"));

    let _ = shutdown.send(true);
}

#[tokio::test]
async fn ha_dynamic_clock_and_static_catalog_do_not_bust_prefix_cache() {
    let backend = Arc::new(MockBackend::new(
        r#"<think>Turn on vacuum.</think>
<tool_call>[{"name":"hass_turn_on","arguments":{"name":"Living Room Vacuum"}}]</tool_call>"#,
        Some(0.95),
    ));
    let entities = vec![
        quickwah_agent::EntitySummary {
            entity_id: "vacuum.roborock".to_owned(),
            name: "Living Room Vacuum".to_owned(),
            domain: "vacuum".to_owned(),
            area: Some("Living Room".to_owned()),
            aliases: vec!["vacuum".to_owned()],
        },
        quickwah_agent::EntitySummary {
            entity_id: "light.kitchen".to_owned(),
            name: "Kitchen Light".to_owned(),
            domain: "light".to_owned(),
            area: Some("Kitchen".to_owned()),
            aliases: vec![],
        },
    ];
    let agent = Arc::new(
        ConversationAgent::new(
            Arc::clone(&backend) as Arc<dyn AgentBackend>,
            AgentConfig::default(),
        )
        .with_entities(entities),
    );
    let (addr, shutdown) = start_test_server(agent).await;

    let make_ha_system = |time: &str| {
        format!(
            "You are a voice assistant for Home Assistant.\n\
             Answer in plain text.\n\
             Current time is {time}. Today's date is 2026-12-07.\n\
             Static Context: An overview of the areas and the devices in this smart home:\n\
             - names: Kitchen Light\n  domain: light\n  areas: Kitchen\n\
             - names: Living Room Vacuum\n  domain: vacuum\n  areas: Living Room"
        )
    };

    let turn1 = json!({
        "model": "needle3",
        "messages": [
            {"role": "system", "content": make_ha_system("17:13:20")},
            {"role": "user", "content": "turn on the kitchen light"}
        ],
        "tools": ha_assist_tools()
    });
    let turn2 = json!({
        "model": "needle3",
        "messages": [
            {"role": "system", "content": make_ha_system("17:14:05")},
            {"role": "user", "content": "turn my vacuum on"}
        ],
        "tools": ha_assist_tools()
    });

    let (s1, _, _) = post_chat(addr, &turn1, None).await;
    let (s2, _, _) = post_chat(addr, &turn2, None).await;
    assert_eq!(s1, 200);
    assert_eq!(s2, 200);

    // Different timestamps + full HA Static Context must still hit the prefix KV cache.
    assert_eq!(backend.prefix_cache_stats().misses, 1);
    assert_eq!(backend.prefix_cache_stats().hits, 1);

    let last = backend.last_request();
    assert!(!last.prefix_text.contains("Current time is"));
    assert!(!last.prefix_text.contains("Static Context:"));
    assert!(!last.turn_suffix.contains("Current time is"));
    assert!(last.prefix_text.contains("<context>"));
    assert!(last.prefix_text.contains("Living Room Vacuum"));
    assert!(!last.turn_suffix.contains("<context>"));

    // Time-related utterances include the live clock in the `system` turn (never in `turn_suffix`).
    let time_turn = json!({
        "model": "needle3",
        "messages": [
            {"role": "system", "content": make_ha_system("17:15:30")},
            {"role": "user", "content": "what time is it today"}
        ],
        "tools": ha_assist_tools()
    });
    let (s3, _, _) = post_chat(addr, &time_turn, None).await;
    assert_eq!(s3, 200);
    let time_req = backend.last_request();
    assert!(time_req.prefix_text.contains("date: 2026-12-07 Mon 17:15"));
    assert!(!time_req.turn_suffix.contains("Current time is"));

    let _ = shutdown.send(true);
}

#[tokio::test]
async fn real_needle_model_end_to_end_when_weights_present() {
    let model_path = std::env::var("QUICKWAH_AGENT_TEST_MODEL")
        .map_or_else(|_| PathBuf::from("models/needle3.cact"), PathBuf::from);
    if !model_path.exists() {
        return;
    }

    let model = Arc::new(NeedleModel::from_file(&model_path).unwrap());
    let backend = Arc::new(NeedleBackend::new(model, 4));
    let agent = Arc::new(ConversationAgent::new(backend, AgentConfig::default()));
    let (addr, shutdown) = start_test_server(agent).await;

    let (status, _, body) = post_chat(
        addr,
        &json!({
            "model": "needle3",
            "messages": [{"role": "user", "content": "turn on the kitchen lights"}],
            "tools": ha_assist_tools()
        }),
        None,
    )
    .await;
    assert_eq!(status, 200);
    let resp: ChatCompletionResponse = serde_json::from_str(&body).unwrap();
    assert_eq!(resp.choices.len(), 1);

    let _ = shutdown.send(true);
}

#[tokio::test]
async fn confidence_gating_flag_and_max_think_tokens_propagate_to_backend() {
    let backend = Arc::new(MockBackend::new(
        r#"<think></think>
<tool_call>[{"name":"hass_turn_on","arguments":{"name":"kitchen lights"}}]</tool_call>"#,
        Some(0.88),
    ));

    // Default config: confidence gating disabled (0.0/0.0), max_think_tokens None.
    let agent_default = Arc::new(ConversationAgent::new(
        Arc::clone(&backend) as Arc<dyn AgentBackend>,
        AgentConfig::default(),
    ));
    let (addr1, shutdown1) = start_test_server(agent_default).await;
    let payload = json!({
        "model": "needle3",
        "messages": [{"role": "user", "content": "turn on the kitchen lights"}],
        "tools": ha_assist_tools()
    });
    let (s1, _, _) = post_chat(addr1, &payload, None).await;
    assert_eq!(s1, 200);
    let req1 = backend.last_request();
    assert!(!req1.compute_confidence);
    assert_eq!(req1.max_think_tokens, None);
    let _ = shutdown1.send(true);

    // Enabled confidence gating + max_think_tokens = Some(0).
    let mut cfg_enabled = AgentConfig::default();
    cfg_enabled.confidence = ConfidenceThresholds::new(0.70, 0.35);
    cfg_enabled.max_think_tokens = Some(0);
    let agent_enabled = Arc::new(ConversationAgent::new(
        Arc::clone(&backend) as Arc<dyn AgentBackend>,
        cfg_enabled,
    ));
    let (addr2, shutdown2) = start_test_server(agent_enabled).await;
    let (s2, _, _) = post_chat(addr2, &payload, None).await;
    assert_eq!(s2, 200);
    let req2 = backend.last_request();
    assert!(req2.compute_confidence);
    assert_eq!(req2.max_think_tokens, Some(0));
    let _ = shutdown2.send(true);

    // max_think_tokens = Some(8).
    let mut cfg_eight = AgentConfig::default();
    cfg_eight.max_think_tokens = Some(8);
    let agent_eight = Arc::new(ConversationAgent::new(
        Arc::clone(&backend) as Arc<dyn AgentBackend>,
        cfg_eight,
    ));
    let (addr3, shutdown3) = start_test_server(agent_eight).await;
    let (s3, _, _) = post_chat(addr3, &payload, None).await;
    assert_eq!(s3, 200);
    let req3 = backend.last_request();
    assert!(!req3.compute_confidence);
    assert_eq!(req3.max_think_tokens, Some(8));
    let _ = shutdown3.send(true);
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn ha_registry_shares_precomputed_entity_summaries_and_shortlists_zero_clone() {
    use arc_swap::ArcSwap;
    use ha_client::{HaArea, HaEntity, HaRegistry};

    let mut entities: Vec<HaEntity> = (0..25)
        .map(|i| HaEntity {
            entity_id: format!("sensor.dummy_{i}"),
            domain: "sensor".to_owned(),
            name: Some(format!("Dummy Sensor {i}")),
            original_name: None,
            friendly_name: None,
            area_id: Some("garage".to_owned()),
            aliases: Vec::new(),
            state: Some("ok".to_owned()),
        })
        .collect();
    entities.push(HaEntity {
        entity_id: "light.kitchen_pendant".to_owned(),
        domain: "light".to_owned(),
        name: Some("Kitchen Pendant".to_owned()),
        original_name: None,
        friendly_name: None,
        area_id: Some("kitchen".to_owned()),
        aliases: vec!["island lights".to_owned()],
        state: Some("off".to_owned()),
    });
    let areas = vec![
        HaArea {
            area_id: "garage".to_owned(),
            name: "Garage".to_owned(),
            floor_id: None,
            aliases: Vec::new(),
        },
        HaArea {
            area_id: "kitchen".to_owned(),
            name: "Kitchen".to_owned(),
            floor_id: None,
            aliases: Vec::new(),
        },
    ];

    let reg_v1 = HaRegistry::new(entities, areas.clone(), Vec::new());
    // Verify Arc snapshot sharing returns identical pointer with zero cloning.
    assert!(Arc::ptr_eq(
        &reg_v1.entity_summaries(),
        &reg_v1.entity_summaries()
    ));
    assert!(Arc::ptr_eq(
        &reg_v1.entity_lexical_terms(),
        &reg_v1.entity_lexical_terms()
    ));

    let shared_reg = Arc::new(ArcSwap::from_pointee(reg_v1));
    let backend = Arc::new(MockBackend::new(
        r#"<think>Turn on island lights.</think>
<tool_call>[{"name":"hass_turn_on","arguments":{"name":"Kitchen Pendant"}}]</tool_call>"#,
        None,
    ));
    let agent = Arc::new(
        ConversationAgent::new(
            Arc::clone(&backend) as Arc<dyn AgentBackend>,
            AgentConfig::default(),
        )
        .with_ha_registry(Arc::clone(&shared_reg)),
    );
    let (addr, shutdown) = start_test_server(agent).await;

    let (s1, _, _) = post_chat(
        addr,
        &json!({
            "model": "needle3",
            "messages": [{"role": "user", "content": "turn on the island lights"}],
            "tools": ha_assist_tools()
        }),
        None,
    )
    .await;
    assert_eq!(s1, 200);
    let req1 = backend.last_request();
    assert!(req1.prefix_text.contains("<context>"));
    assert!(req1.prefix_text.contains("Kitchen Pendant"));
    assert!(!req1.turn_suffix.contains("<context>"));

    // Hot-swap the HaRegistry snapshot and verify the next turn sees updated entities
    // while still hitting the static prefix KV cache.
    let reg_v2 = HaRegistry::new(
        vec![HaEntity {
            entity_id: "light.office_lamp".to_owned(),
            domain: "light".to_owned(),
            name: Some("Office Lamp".to_owned()),
            original_name: None,
            friendly_name: None,
            area_id: Some("kitchen".to_owned()),
            aliases: vec!["desk lamp".to_owned()],
            state: Some("off".to_owned()),
        }],
        areas,
        Vec::new(),
    );
    shared_reg.store(Arc::new(reg_v2));

    let (s2, _, _) = post_chat(
        addr,
        &json!({
            "model": "needle3",
            "messages": [{"role": "user", "content": "turn on the desk lamp"}],
            "tools": ha_assist_tools()
        }),
        None,
    )
    .await;
    assert_eq!(s2, 200);
    let req2 = backend.last_request();
    assert!(req2.prefix_text.contains("Office Lamp"));
    assert!(!req2.turn_suffix.contains("<context>"));
    // Hot-swapping the registry updates the static system `<context>` prefix (new miss),
    // and a subsequent utterance against the swapped registry hits the cache.
    assert_eq!(backend.prefix_cache_stats().misses, 2);
    assert_eq!(backend.prefix_cache_stats().hits, 0);

    let (s3, _, _) = post_chat(
        addr,
        &json!({
            "model": "needle3",
            "messages": [{"role": "user", "content": "turn off the desk lamp"}],
            "tools": ha_assist_tools()
        }),
        None,
    )
    .await;
    assert_eq!(s3, 200);
    assert_eq!(backend.prefix_cache_stats().misses, 2);
    assert_eq!(backend.prefix_cache_stats().hits, 1);

    let _ = shutdown.send(true);
}

#[test]
fn real_needle_working_kv_reuse_conditional_probe_and_think_budget() {
    let model_path = std::env::var("QUICKWAH_AGENT_TEST_MODEL").map_or_else(
        |_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/needle3.cact"),
        PathBuf::from,
    );
    if !model_path.exists() {
        return;
    }

    let model = Arc::new(NeedleModel::from_file(&model_path).unwrap());
    let backend = NeedleBackend::new(Arc::clone(&model), 4);

    let raw_tools = ha_assist_tools();
    let normalized = needle_engine::normalize_openai_tools(&raw_tools).unwrap();
    let prefix_text = needle_engine::format_prefix(
        Some("You are a Home Assistant voice assistant."),
        &normalized.tools,
    )
    .unwrap();
    let depth = 8;
    let prefix_key = PrefixKey::compute(&prefix_text, depth);

    let make_req = |utterance: &str, max_think_tokens: Option<usize>, compute_confidence: bool| {
        InferenceRequest {
            system: Some("You are a Home Assistant voice assistant.".to_owned()),
            normalized_tools: normalized.tools.clone(),
            triggers: normalized.triggers.clone(),
            utterance: utterance.to_owned(),
            prefix_key: prefix_key.clone(),
            prefix_text: prefix_text.clone(),
            turn_suffix: needle_engine::format_first_user_turn(utterance),
            depth,
            max_new_tokens: 96,
            max_think_tokens,
            use_grammar: true,
            compute_confidence,
            capture_trace: false,
        }
    };

    // 1. Default confidence floor active (probe always enabled when confidence head is present)
    //    + max_think_tokens = Some(0).
    let r1 = backend
        .infer(&make_req("turn on the kitchen lights", Some(0), false))
        .unwrap();
    assert!(!r1.prefix_cache_hit);
    assert!(
        r1.confidence
            .is_some_and(|c| (0.0..=1.0).contains(&c) && !c.is_nan()),
        "expected calibrated confidence in [0.0, 1.0], got {:?}",
        r1.confidence
    );
    assert!(
        r1.raw_output.starts_with("<think></think>"),
        "max_think_tokens=0 should force immediate </think>, got: {}",
        r1.raw_output
    );

    // 2. Different utterance reusing `working_kv` via `restore_into` (cache hit).
    let r2 = backend
        .infer(&make_req("turn off the bedroom lamp", Some(8), false))
        .unwrap();
    assert!(r2.prefix_cache_hit);
    assert!(
        r2.confidence
            .is_some_and(|c| (0.0..=1.0).contains(&c) && !c.is_nan())
    );
    if let Some(thinking) = &r2.parsed.thinking {
        let think_toks = model.tokenizer().encode(thinking);
        assert!(
            think_toks.len() <= 8,
            "max_think_tokens=8 exceeded: {} tokens ({thinking:?})",
            think_toks.len()
        );
    }

    // 3. Repeat Turn 1 utterance on the same `working_kv` — must be bit-identical (no stale KV/conv/engram leakage).
    let r3 = backend
        .infer(&make_req("turn on the kitchen lights", Some(0), false))
        .unwrap();
    assert!(r3.prefix_cache_hit);
    assert_eq!(r3.raw_output, r1.raw_output);
    assert_eq!(r3.confidence, r1.confidence);
    assert_eq!(r3.prompt_tokens, r1.prompt_tokens);
    assert_eq!(r3.completion_tokens, r1.completion_tokens);

    // 4. Confidence-gating enabled upgrades the probe-less cached prefix and computes dual-signal confidence.
    let r4 = backend
        .infer(&make_req("turn on the kitchen lights", Some(0), true))
        .unwrap();
    assert!(
        r4.confidence
            .is_some_and(|c| (0.0..=1.0).contains(&c) && !c.is_nan()),
        "expected calibrated confidence in [0.0, 1.0], got {:?}",
        r4.confidence
    );
    assert_eq!(r4.raw_output, r1.raw_output);

    // 5. Subsequent confidence-enabled turn hits the upgraded prefix cache and returns identical confidence.
    let r5 = backend
        .infer(&make_req("turn on the kitchen lights", Some(0), true))
        .unwrap();
    assert!(r5.prefix_cache_hit);
    assert_eq!(r5.confidence, r4.confidence);
    assert_eq!(r5.raw_output, r1.raw_output);
}
