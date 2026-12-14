//! Integration tests for Needle 3 X-Ray tracing, sandbox dry-run execution, and the
//! `HttpServerState` custom route + SSE streaming hook.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use needle_engine::{TokenCandidate, TokenDecodeStep, parse_response};
use quickwah_agent::{
    AgentBackend, AgentConfig, AgentError, AgentTraceObserver, AgentTurnTrace, BoxRouteFuture,
    ChatCompletionRequest, ChatMessage, ConversationAgent, CustomHttpResponse, CustomRouteHandler,
    EntitySummary, HttpServerState, InferenceRequest, InferenceResult, InferenceTraceDetails,
    MessageContent, PrefixCacheStats, RawHttpRequest, run_http_server,
};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, watch};

struct TracingMockBackend {
    seen_capture_flags: Mutex<Vec<bool>>,
    seen_depths: Mutex<Vec<usize>>,
}

impl TracingMockBackend {
    fn new() -> Self {
        Self {
            seen_capture_flags: Mutex::new(Vec::new()),
            seen_depths: Mutex::new(Vec::new()),
        }
    }
}

impl AgentBackend for TracingMockBackend {
    fn infer(&self, req: &InferenceRequest) -> Result<InferenceResult, AgentError> {
        self.seen_capture_flags
            .lock()
            .unwrap()
            .push(req.capture_trace);
        self.seen_depths.lock().unwrap().push(req.depth);

        let raw = r#"<think>Turn on the kitchen lights.</think>
<tool_call>[{"name":"set_lights","arguments":{"room":"kitchen","state":"on"}}]</tool_call>"#
            .to_owned();
        let parsed = parse_response(&raw)?;
        let trace = if req.capture_trace {
            Some(InferenceTraceDetails {
                prefill_ms: 4.5,
                decode_ms: 9.2,
                cached_prefix_tokens: 120,
                prefilled_tokens: 18,
                matched_triggers: vec!["set_lights".to_owned()],
                min_calls_forced: true,
                token_steps: vec![TokenDecodeStep {
                    step: 0,
                    chosen_id: 42,
                    chosen_piece: "\"on\"".to_owned(),
                    chosen_prob: 0.91,
                    grammar_state: "value:enum".to_owned(),
                    allowed_vocab_count: 2,
                    top_candidates: vec![
                        TokenCandidate {
                            token_id: 99,
                            piece: "\"blue\"".to_owned(),
                            raw_prob: 0.48,
                            allowed: false,
                        },
                        TokenCandidate {
                            token_id: 42,
                            piece: "\"on\"".to_owned(),
                            raw_prob: 0.41,
                            allowed: true,
                        },
                    ],
                }],
                head_confidence: Some(0.94),
                min_call_token_prob: Some(0.91),
                negated: false,
                ungrounded: Vec::new(),
                rules_applied: Vec::new(),
                suppressed_calls: 0,
            })
        } else {
            None
        };

        Ok(InferenceResult {
            raw_output: raw,
            parsed,
            confidence: Some(0.91),
            triggered: true,
            prefix_cache_hit: true,
            prompt_tokens: 138,
            completion_tokens: 14,
            trace,
        })
    }

    fn prefix_cache_stats(&self) -> PrefixCacheStats {
        PrefixCacheStats {
            hits: 3,
            misses: 1,
            cached_tokens: 120,
        }
    }

    fn unpaged_bytes_saved(&self, depth: usize) -> usize {
        if depth >= 20 { 0 } else { 12_345_678 }
    }

    fn active_engram_sites(&self, depth: usize) -> Vec<usize> {
        if depth <= 8 {
            vec![11, 19]
        } else {
            vec![3, 7, 11, 15, 19]
        }
    }
}

struct RecordingObserver {
    enabled: AtomicBool,
    traces: Mutex<Vec<AgentTurnTrace>>,
}

impl RecordingObserver {
    fn new(enabled: bool) -> Self {
        Self {
            enabled: AtomicBool::new(enabled),
            traces: Mutex::new(Vec::new()),
        }
    }
}

impl AgentTraceObserver for RecordingObserver {
    fn should_capture(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    fn on_turn_trace(&self, trace: AgentTurnTrace) {
        self.traces.lock().unwrap().push(trace);
    }
}

fn demo_tools() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "set_lights",
                "description": "Turn lights on or off in a room",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "room": { "type": "string" },
                        "state": { "type": "string", "enum": ["on", "off"] }
                    },
                    "required": ["room", "state"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "set_temperature",
                "description": "Set thermostat target temperature",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "temperature": { "type": "integer", "minimum": 55, "maximum": 85 }
                    },
                    "required": ["temperature"]
                }
            }
        }),
    ]
}

fn demo_entities() -> Vec<EntitySummary> {
    vec![
        EntitySummary {
            entity_id: "light.kitchen_ceiling".to_owned(),
            domain: "light".to_owned(),
            name: "Kitchen Ceiling".to_owned(),
            area: Some("Kitchen".to_owned()),
            aliases: vec!["kitchen lights".to_owned()],
        },
        EntitySummary {
            entity_id: "climate.hallway_thermostat".to_owned(),
            domain: "climate".to_owned(),
            name: "Hallway Thermostat".to_owned(),
            area: Some("Hallway".to_owned()),
            aliases: Vec::new(),
        },
    ]
}

#[test]
fn trace_observer_is_zero_overhead_when_disabled_and_emits_when_enabled() {
    let backend = Arc::new(TracingMockBackend::new());
    let observer = Arc::new(RecordingObserver::new(false));
    let agent = ConversationAgent::new(backend.clone(), AgentConfig::default())
        .with_entities(demo_entities())
        .with_trace_observer(observer.clone());

    let req = ChatCompletionRequest {
        model: "quickwah-agent".to_owned(),
        messages: vec![ChatMessage {
            role: "user".to_owned(),
            content: Some(MessageContent::Text(
                "turn on the kitchen lights".to_owned(),
            )),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }],
        tools: Some(demo_tools()),
        tool_choice: None,
        stream: false,
        max_tokens: None,
        max_completion_tokens: None,
        temperature: None,
        user: None,
    };

    // 1. Observer disabled -> backend receives capture_trace == false and no trace is recorded.
    let resp1 = agent.handle_chat_completion(&req).expect("turn 1");
    assert!(resp1.choices[0].message.tool_calls.is_some());
    assert_eq!(*backend.seen_capture_flags.lock().unwrap(), vec![false]);
    assert!(observer.traces.lock().unwrap().is_empty());

    // 2. Observer enabled -> backend receives capture_trace == true and full trace is emitted.
    observer.enabled.store(true, Ordering::Relaxed);
    let resp2 = agent.handle_chat_completion(&req).expect("turn 2");
    assert!(resp2.choices[0].message.tool_calls.is_some());
    assert_eq!(
        *backend.seen_capture_flags.lock().unwrap(),
        vec![false, true]
    );

    let traces = observer.traces.lock().unwrap();
    assert_eq!(traces.len(), 1);
    let tr = &traces[0];
    assert_eq!(tr.prompt_user, "turn on the kitchen lights");
    assert_eq!(tr.tool_calls.len(), 1);
    assert_eq!(tr.tool_calls[0].name, "set_lights");
    assert_eq!(tr.shortlist.total_entities, 2);
    assert_eq!(tr.shortlist.total_tools, 2);
    assert!(tr.shortlist.shortlisted_entities[0].lexical_score > 0.0);
    assert!(tr.prefix_cache.hit);
    assert_eq!(tr.prefix_cache.cached_tokens, 120);
    assert_eq!(tr.prefix_cache.prefilled_tokens, 18);
    assert_eq!(tr.triggers.matched_tools, vec!["set_lights"]);
    assert!(tr.triggers.min_calls_forced);
    assert_eq!(tr.token_steps.len(), 1);
    assert_eq!(tr.confidence.decision, "act");
    assert_eq!(tr.confidence.head_score, Some(0.94));
    assert_eq!(tr.confidence.min_call_token_prob, Some(0.91));
    assert!(tr.confidence.grounded);
    assert!(!tr.confidence.negated);

    // JSON serialization check.
    let json = serde_json::to_value(tr).expect("serialize AgentTurnTrace");
    assert_eq!(json["prompt_user"], "turn on the kitchen lights");
    assert_eq!(json["token_steps"][0]["grammar_state"], "value:enum");
}

#[test]
fn sandbox_dry_run_respects_depth_override_and_fallback_catalog() {
    let backend = Arc::new(TracingMockBackend::new());
    let observer = Arc::new(RecordingObserver::new(true));
    let agent = ConversationAgent::new(backend.clone(), AgentConfig::default())
        .with_trace_observer(observer.clone());

    let tools = demo_tools();
    let entities = demo_entities();
    let trace = agent
        .run_sandbox_dry_run(
            "turn on the kitchen lights",
            Some(8),
            Some(&tools),
            Some(&entities),
        )
        .expect("sandbox dry run");

    assert_eq!(trace.depth, 8);
    assert_eq!(trace.max_layers, 20);
    assert_eq!(trace.active_layers, vec![0, 4, 6, 9, 11, 14, 16, 19]);
    assert_eq!(trace.active_engram_sites, vec![11, 19]);
    assert_eq!(trace.global_attention_layers, vec![4, 9, 14, 19]);
    assert_eq!(trace.sliding_window, 1024);
    assert_eq!(trace.unpaged_bytes_saved, 12_345_678);
    assert_eq!(trace.shortlist.total_entities, 2);
    assert_eq!(trace.shortlist.total_tools, 2);
    assert_eq!(trace.tool_calls.len(), 1);
    assert_eq!(trace.tool_calls[0].name, "set_lights");
    assert_eq!(trace.token_steps.len(), 1);
    assert_eq!(*backend.seen_depths.lock().unwrap(), vec![8]);
    // Dry-run returns trace directly without double-emitting to live observer.
    assert!(observer.traces.lock().unwrap().is_empty());

    // Empty prompt -> InvalidRequest.
    assert!(matches!(
        agent.run_sandbox_dry_run("   ", None, Some(&tools), None),
        Err(AgentError::InvalidRequest(_))
    ));

    // Empty tools -> graceful refusal trace without calling backend.
    let no_tools_trace = agent
        .run_sandbox_dry_run("hello", Some(4), None, Some(&entities))
        .expect("no-tools dry run");
    assert_eq!(no_tools_trace.confidence.decision, "refuse");
    assert!(no_tools_trace.reply_text.is_some());
    assert_eq!(no_tools_trace.active_layers, vec![0, 9, 14, 19]);
}

async fn send_raw_http(addr: std::net::SocketAddr, request: &str) -> String {
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    stream
        .write_all(request.as_bytes())
        .await
        .expect("write request");
    let mut response = Vec::new();
    stream
        .read_to_end(&mut response)
        .await
        .expect("read response");
    String::from_utf8_lossy(&response).into_owned()
}

struct TestUiHandler {
    calls: AtomicUsize,
}

impl CustomRouteHandler for TestUiHandler {
    fn handle(&self, req: RawHttpRequest) -> BoxRouteFuture<'_> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            match (req.method.as_str(), req.path.as_str()) {
                ("GET", "/") => Some(CustomHttpResponse::buffered_with_cache(
                    200,
                    "OK",
                    "text/html; charset=utf-8",
                    "no-cache",
                    b"<!doctype html><h1>Quickwah UI</h1>".to_vec(),
                )),
                ("GET", "/api/ui/echo") => {
                    let body = serde_json::to_vec(&json!({
                        "path": req.path,
                        "query": req.query,
                    }))
                    .unwrap();
                    Some(CustomHttpResponse::json(200, "OK", body))
                }
                ("GET", "/api/ui/events") => {
                    let (tx, rx) = mpsc::channel(4);
                    tokio::spawn(async move {
                        let _ = tx
                            .send("event: state\ndata: {\"ok\":true}\n\n".to_owned())
                            .await;
                        let _ = tx
                            .send("event: turn\ndata: {\"id\":1}\n\n".to_owned())
                            .await;
                    });
                    Some(CustomHttpResponse::sse(rx))
                }
                _ => None,
            }
        })
    }
}

#[tokio::test]
async fn http_server_returns_404_without_custom_handler_and_routes_buffered_and_sse_with_handler() {
    // 1. Standalone server (custom_handler = None) returns 404 on `/` and `/api/ui/state`.
    let agent = Arc::new(ConversationAgent::new(
        Arc::new(TracingMockBackend::new()),
        AgentConfig::default(),
    ));
    let standalone_state = Arc::new(HttpServerState::new(agent.clone(), 2));
    let listener1 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr1 = listener1.local_addr().unwrap();
    let (tx1, rx1) = watch::channel(false);
    let srv1 = tokio::spawn(run_http_server(listener1, standalone_state, rx1));

    let resp_root = send_raw_http(
        addr1,
        "GET / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert!(
        resp_root.starts_with("HTTP/1.1 404 Not Found\r\n"),
        "standalone agent must return 404 on /: {resp_root}"
    );
    let resp_health = send_raw_http(
        addr1,
        "GET /healthz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert!(resp_health.starts_with("HTTP/1.1 200 OK\r\n"));
    let _ = tx1.send(true);
    srv1.await.unwrap().unwrap();

    // 2. Server with CustomRouteHandler serves buffered assets, query routes, SSE, and 404 fallback
    //    while never intercepting `/healthz`, `/v1/models`, or `/v1/chat/completions`.
    let handler = Arc::new(TestUiHandler {
        calls: AtomicUsize::new(0),
    });
    let ui_state = Arc::new(HttpServerState::new(agent, 2).with_custom_handler(handler.clone()));
    let listener2 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr2 = listener2.local_addr().unwrap();
    let (tx2, rx2) = watch::channel(false);
    let srv2 = tokio::spawn(run_http_server(listener2, ui_state, rx2));

    // Built-in routes bypass custom handler completely.
    let resp_models = send_raw_http(
        addr2,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert!(resp_models.starts_with("HTTP/1.1 200 OK\r\n"));
    assert_eq!(handler.calls.load(Ordering::SeqCst), 0);

    // Buffered HTML route with Cache-Control.
    let resp_html = send_raw_http(
        addr2,
        "GET / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert!(resp_html.starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(resp_html.contains("Content-Type: text/html; charset=utf-8\r\n"));
    assert!(resp_html.contains("Cache-Control: no-cache\r\n"));
    assert!(resp_html.ends_with("<!doctype html><h1>Quickwah UI</h1>"));

    // Query parsing route.
    let resp_echo = send_raw_http(
        addr2,
        "GET /api/ui/echo?depth=8&foo=bar HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert!(resp_echo.starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(resp_echo.contains("\"path\":\"/api/ui/echo\""));
    assert!(resp_echo.contains("\"query\":\"depth=8&foo=bar\""));

    // Streaming SSE route over TCP socket.
    let resp_sse = send_raw_http(
        addr2,
        "GET /api/ui/events HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert!(resp_sse.starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(resp_sse.contains("Content-Type: text/event-stream; charset=utf-8\r\n"));
    assert!(resp_sse.contains("event: state\ndata: {\"ok\":true}\n\n"));
    assert!(resp_sse.contains("event: turn\ndata: {\"id\":1}\n\n"));

    // Unrecognized custom path falls back to 404.
    let resp_404 = send_raw_http(
        addr2,
        "GET /does-not-exist HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert!(resp_404.starts_with("HTTP/1.1 404 Not Found\r\n"));

    let _ = tx2.send(true);
    srv2.await.unwrap().unwrap();
}
