//! Integration test verifying `quickwah-agent` emits structured `INFO` turn timing logs.
//!
//! Kept in its own integration test binary so a process-wide global `tracing` subscriber
//! can be installed without racing against thread-local subscribers or `NoSubscriber`
//! callsite caching in parallel tests.

use std::io::Write;
use std::sync::{Arc, Mutex};

use needle_engine::parse_response;
use quickwah_agent::{
    AgentBackend, AgentConfig, AgentError, ChatCompletionRequest, ConversationAgent,
    InferenceRequest, InferenceResult, PrefixCacheStats,
};
use serde_json::json;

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

struct StaticBackend;

impl AgentBackend for StaticBackend {
    fn infer(&self, req: &InferenceRequest) -> Result<InferenceResult, AgentError> {
        let raw = r#"<think>Turn on vacuum.</think>
<tool_call>[{"name":"hass_turn_on","arguments":{"name":"Living Room Vacuum"}}]</tool_call>"#
            .to_owned();
        let parsed = parse_response(&raw)?;
        Ok(InferenceResult {
            raw_output: raw,
            parsed,
            confidence: Some(0.95),
            triggered: false,
            prefix_cache_hit: true,
            prompt_tokens: req.prefix_text.len() / 4 + req.turn_suffix.len() / 4,
            completion_tokens: 16,
            trace: None,
        })
    }

    fn prefix_cache_stats(&self) -> PrefixCacheStats {
        PrefixCacheStats::default()
    }
}

#[test]
fn agent_tool_calling_turn_logs_timings_at_info() {
    let buf = SharedLogBuffer::default();
    let writer_buf = buf.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_writer(move || writer_buf.clone())
        .with_ansi(false)
        .finish();
    tracing::subscriber::set_global_default(subscriber).unwrap();

    let agent = ConversationAgent::new(Arc::new(StaticBackend), AgentConfig::default());
    let req: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "needle3",
        "messages": [
            {"role": "system", "content": "You are a voice assistant."},
            {"role": "user", "content": "turn my vacuum on"}
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "HassTurnOn",
                    "description": "Turns on a device",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"}
                        }
                    }
                }
            }
        ]
    }))
    .unwrap();

    let resp = agent.handle_chat_completion(&req).unwrap();
    assert_eq!(resp.choices[0].finish_reason, "tool_calls");

    let logs = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
    assert!(logs.contains("completed agent tool-calling turn"));
    assert!(logs.contains("utterance=turn my vacuum on"));
    assert!(logs.contains("calls=[\"hass_turn_on\"]"));
    assert!(logs.contains("prefix_cache_hit=true"));
    assert!(logs.contains("prompt_tokens="));
    assert!(logs.contains("elapsed_ms="));
}
