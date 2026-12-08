//! OpenAI-compatible `/v1/chat/completions` and `/v1/models` wire types.
//!
//! Designed for drop-in compatibility with Home Assistant's OpenAI-compatible
//! Conversation Agent integration (both `stream: false` JSON and `stream: true` SSE).

use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Incoming `POST /v1/chat/completions` request payload.
#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    /// Requested model identifier (e.g. `"needle3"` or `"quickwah-agent"`).
    #[serde(default = "default_model_name")]
    pub model: String,
    /// Conversation message history in chronological order.
    pub messages: Vec<ChatMessage>,
    /// Optional OpenAI-format tool definitions (`{"type":"function","function":{...}}`).
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    /// Optional `OpenAI` `tool_choice` (`"auto"`, `"none"`, `"required"`, or object).
    #[serde(default)]
    pub tool_choice: Option<Value>,
    /// Optional maximum completion tokens (`max_tokens`).
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// Optional newer `OpenAI` `max_completion_tokens` alias.
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    /// Whether to stream Server-Sent Events (`text/event-stream`).
    #[serde(default)]
    pub stream: bool,
    /// Optional sampling temperature (accepted for compatibility; Needle 3 runs greedy decode).
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Optional end-user / conversation identifier.
    #[serde(default)]
    pub user: Option<String>,
}

fn default_model_name() -> String {
    "quickwah-agent".to_owned()
}

impl ChatCompletionRequest {
    /// Returns the effective token cap from `max_completion_tokens` or `max_tokens`.
    #[must_use]
    pub const fn requested_max_tokens(&self) -> Option<usize> {
        match (self.max_completion_tokens, self.max_tokens) {
            (Some(v), _) | (None, Some(v)) => Some(v),
            (None, None) => None,
        }
    }

    /// Returns `true` when the caller explicitly disabled tool calling via `tool_choice: "none"`.
    #[must_use]
    pub fn tool_choice_is_none(&self) -> bool {
        self.tool_choice.as_ref().and_then(Value::as_str) == Some("none")
    }
}

/// A single message in an `OpenAI` chat completion history.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    /// Message role (`"system"`, `"developer"`, `"user"`, `"assistant"`, or `"tool"`).
    pub role: String,
    /// Optional textual or structured multi-part message content.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<MessageContent>,
    /// Optional tool name (present on some `"tool"` messages).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Tool calls emitted by an `"assistant"` turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallOutput>>,
    /// Matching `tool_call_id` on a `"tool"` result message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    /// Extracts plain text content from either a string or multi-part text array.
    #[must_use]
    pub fn text_content(&self) -> String {
        self.content
            .as_ref()
            .map(MessageContent::as_plain_text)
            .unwrap_or_default()
    }
}

/// `OpenAI` message content: either a plain string or an array of content parts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    /// Plain string content.
    Text(String),
    /// Multi-part content array (e.g. `[{"type": "text", "text": "..."}]`).
    Parts(Vec<ContentPart>),
}

impl MessageContent {
    /// Flattens content into a single plain string.
    #[must_use]
    pub fn as_plain_text(&self) -> String {
        match self {
            Self::Text(s) => s.clone(),
            Self::Parts(parts) => {
                let mut out = String::new();
                for part in parts {
                    if let Some(text) = &part.text {
                        if !out.is_empty() {
                            out.push('\n');
                        }
                        out.push_str(text);
                    }
                }
                out
            }
        }
    }
}

/// Single element of an `OpenAI` multi-part content array.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContentPart {
    /// Part type (e.g. `"text"`).
    #[serde(rename = "type")]
    pub kind: String,
    /// Text payload when `kind == "text"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

/// A single `OpenAI` function tool call in an assistant message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallOutput {
    /// Unique call identifier referenced by the subsequent `role: "tool"` message.
    pub id: String,
    /// Always `"function"`.
    #[serde(rename = "type")]
    pub kind: String,
    /// Invoked function name and JSON-encoded arguments string.
    pub function: FunctionCallOutput,
}

/// Function name and JSON-stringified arguments for [`ToolCallOutput`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FunctionCallOutput {
    /// Original (restored) function name expected by Home Assistant (e.g. `"HassTurnOn"`).
    pub name: String,
    /// JSON object serialized as a string per the `OpenAI` Chat Completions contract.
    pub arguments: String,
}

/// Non-streaming `POST /v1/chat/completions` response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    /// Completion identifier (e.g. `"chatcmpl-..."`).
    pub id: String,
    /// Always `"chat.completion"`.
    pub object: String,
    /// Unix timestamp in seconds.
    pub created: u64,
    /// Model identifier echoed back.
    pub model: String,
    /// Completion choices (always length 1).
    pub choices: Vec<Choice>,
    /// Token accounting.
    pub usage: Usage,
}

/// Single choice inside [`ChatCompletionResponse`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Choice {
    /// Zero-based choice index.
    pub index: usize,
    /// Assistant message payload.
    pub message: AssistantMessage,
    /// Finish reason (`"stop"` or `"tool_calls"`).
    pub finish_reason: String,
}

/// Assistant message returned in [`Choice`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssistantMessage {
    /// Always `"assistant"`.
    pub role: String,
    /// Text reply when `finish_reason == "stop"`, or `None` when emitting tool calls.
    pub content: Option<String>,
    /// Emitted tool calls when `finish_reason == "tool_calls"`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallOutput>>,
}

/// Token usage summary returned in [`ChatCompletionResponse`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    /// Prompt tokens processed.
    pub prompt_tokens: usize,
    /// Newly generated tokens.
    pub completion_tokens: usize,
    /// Sum of `prompt_tokens + completion_tokens`.
    pub total_tokens: usize,
}

impl Usage {
    /// Constructs a [`Usage`] with `total_tokens = prompt_tokens + completion_tokens`.
    #[must_use]
    pub const fn new(prompt_tokens: usize, completion_tokens: usize) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
        }
    }
}

/// Streaming SSE chunk for `stream: true`.
#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionChunk {
    /// Completion identifier matching the stream.
    pub id: String,
    /// Always `"chat.completion.chunk"`.
    pub object: String,
    /// Unix timestamp in seconds.
    pub created: u64,
    /// Model identifier.
    pub model: String,
    /// Delta choices.
    pub choices: Vec<ChunkChoice>,
}

/// Single choice in [`ChatCompletionChunk`].
#[derive(Debug, Clone, Serialize)]
pub struct ChunkChoice {
    /// Zero-based choice index.
    pub index: usize,
    /// Incremental delta.
    pub delta: ChunkDelta,
    /// `None` on content/tool-call chunks, `Some(reason)` on the terminal chunk.
    pub finish_reason: Option<String>,
}

/// Incremental delta inside [`ChunkChoice`].
#[derive(Debug, Clone, Default, Serialize)]
pub struct ChunkDelta {
    /// Assistant role (included on the first chunk).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    /// Text content delta.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// Tool call deltas.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ChunkToolCall>>,
}

/// Tool call delta for streaming SSE responses.
#[derive(Debug, Clone, Serialize)]
pub struct ChunkToolCall {
    /// Tool call index within the turn.
    pub index: usize,
    /// Tool call ID.
    pub id: String,
    /// Always `"function"`.
    #[serde(rename = "type")]
    pub kind: String,
    /// Function name and serialized arguments.
    pub function: FunctionCallOutput,
}

/// `GET /v1/models` response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelsResponse {
    /// Always `"list"`.
    pub object: String,
    /// Available model descriptors.
    pub data: Vec<ModelObject>,
}

/// Single model entry in [`ModelsResponse`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelObject {
    /// Model identifier.
    pub id: String,
    /// Always `"model"`.
    pub object: String,
    /// Unix timestamp.
    pub created: u64,
    /// Owner label.
    pub owned_by: String,
}

/// OpenAI-style JSON error envelope.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiErrorResponse {
    /// Error details.
    pub error: OpenAiErrorBody,
}

/// Inner body of [`OpenAiErrorResponse`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiErrorBody {
    /// Human-readable error message.
    pub message: String,
    /// Error category (e.g. `"invalid_request_error"`, `"server_error"`).
    #[serde(rename = "type")]
    pub kind: String,
    /// Optional machine-readable error code.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
}

impl OpenAiErrorResponse {
    /// Builds a standard `OpenAI` error response.
    #[must_use]
    pub fn new(kind: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            error: OpenAiErrorBody {
                message: message.into(),
                kind: kind.into(),
                code: None,
            },
        }
    }
}

/// Returns the current Unix timestamp in seconds.
#[must_use]
pub fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

impl ChatCompletionResponse {
    /// Builds a text reply (`finish_reason = "stop"`) response.
    #[must_use]
    pub fn text_reply(id: String, model: String, content: String, usage: Usage) -> Self {
        Self {
            id,
            object: "chat.completion".to_owned(),
            created: unix_timestamp_secs(),
            model,
            choices: vec![Choice {
                index: 0,
                message: AssistantMessage {
                    role: "assistant".to_owned(),
                    content: Some(content),
                    tool_calls: None,
                },
                finish_reason: "stop".to_owned(),
            }],
            usage,
        }
    }

    /// Builds a tool-call (`finish_reason = "tool_calls"`) response.
    #[must_use]
    pub fn tool_calls_reply(
        id: String,
        model: String,
        tool_calls: Vec<ToolCallOutput>,
        usage: Usage,
    ) -> Self {
        Self {
            id,
            object: "chat.completion".to_owned(),
            created: unix_timestamp_secs(),
            model,
            choices: vec![Choice {
                index: 0,
                message: AssistantMessage {
                    role: "assistant".to_owned(),
                    content: None,
                    tool_calls: Some(tool_calls),
                },
                finish_reason: "tool_calls".to_owned(),
            }],
            usage,
        }
    }

    /// Renders this response into an `OpenAI` SSE event stream (`data: {...}\n\n` + `data: [DONE]\n\n`).
    #[must_use]
    pub fn to_sse_body(&self) -> String {
        let mut out = String::new();
        let Some(choice) = self.choices.first() else {
            out.push_str("data: [DONE]\n\n");
            return out;
        };

        let delta = if let Some(calls) = &choice.message.tool_calls {
            ChunkDelta {
                role: Some("assistant".to_owned()),
                content: None,
                tool_calls: Some(
                    calls
                        .iter()
                        .enumerate()
                        .map(|(index, c)| ChunkToolCall {
                            index,
                            id: c.id.clone(),
                            kind: c.kind.clone(),
                            function: c.function.clone(),
                        })
                        .collect(),
                ),
            }
        } else {
            ChunkDelta {
                role: Some("assistant".to_owned()),
                content: choice.message.content.clone(),
                tool_calls: None,
            }
        };

        let chunk1 = ChatCompletionChunk {
            id: self.id.clone(),
            object: "chat.completion.chunk".to_owned(),
            created: self.created,
            model: self.model.clone(),
            choices: vec![ChunkChoice {
                index: 0,
                delta,
                finish_reason: None,
            }],
        };
        if let Ok(json) = serde_json::to_string(&chunk1) {
            out.push_str("data: ");
            out.push_str(&json);
            out.push_str("\n\n");
        }

        let chunk2 = ChatCompletionChunk {
            id: self.id.clone(),
            object: "chat.completion.chunk".to_owned(),
            created: self.created,
            model: self.model.clone(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: ChunkDelta::default(),
                finish_reason: Some(choice.finish_reason.clone()),
            }],
        };
        if let Ok(json) = serde_json::to_string(&chunk2) {
            out.push_str("data: ");
            out.push_str(&json);
            out.push_str("\n\n");
        }

        out.push_str("data: [DONE]\n\n");
        out
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn parses_multipart_and_plain_messages() {
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "needle3",
            "messages": [
                {"role": "system", "content": "You are a Home Assistant agent."},
                {"role": "user", "content": [
                    {"type": "text", "text": "Turn on the"},
                    {"type": "text", "text": "kitchen lights"}
                ]}
            ]
        }))
        .unwrap();

        assert_eq!(
            req.messages[0].text_content(),
            "You are a Home Assistant agent."
        );
        assert_eq!(
            req.messages[1].text_content(),
            "Turn on the\nkitchen lights"
        );
    }

    #[test]
    fn sse_body_contains_chunks_and_done() {
        let resp = ChatCompletionResponse::text_reply(
            "chatcmpl-1".to_owned(),
            "needle3".to_owned(),
            "Turned on the kitchen lights.".to_owned(),
            Usage::new(10, 5),
        );
        let sse = resp.to_sse_body();
        assert!(sse.contains("\"chat.completion.chunk\""));
        assert!(sse.contains("Turned on the kitchen lights."));
        assert!(sse.contains("\"finish_reason\":\"stop\""));
        assert!(sse.ends_with("data: [DONE]\n\n"));
    }
}
