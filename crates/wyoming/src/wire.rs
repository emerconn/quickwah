//! Wyoming wire framing (`read_event` / `write_event`) and `tcp://` URI parsing.

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWrite, AsyncWriteExt};

/// Maximum allowed length for an incoming Wyoming JSON header line (1 MiB).
pub const MAX_HEADER_LINE_BYTES: usize = 1024 * 1024;

/// Maximum allowed `data_length` for an incoming Wyoming event (1 MiB).
pub const MAX_DATA_LENGTH: usize = 1024 * 1024;

/// Maximum allowed `payload_length` for a single Wyoming event (16 MiB).
pub const MAX_PAYLOAD_LENGTH: usize = 16 * 1024 * 1024;

/// Wyoming protocol event consisting of a type, JSON data map, and optional binary payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WyomingEvent {
    /// Event type name (e.g. `"describe"`, `"info"`, `"audio-chunk"`, `"transcript"`, `"synthesize"`).
    pub event_type: String,
    /// Optional protocol version string.
    pub version: Option<String>,
    /// Merged JSON metadata object (inline `data` + `data_length` payload).
    pub data: Map<String, Value>,
    /// Optional binary payload bytes.
    pub payload: Vec<u8>,
}

impl WyomingEvent {
    /// Creates a new event with empty data and no payload.
    #[must_use]
    pub fn new(event_type: impl Into<String>) -> Self {
        Self {
            event_type: event_type.into(),
            version: None,
            data: Map::new(),
            payload: Vec::new(),
        }
    }

    /// Creates a new event with the provided JSON object map.
    #[must_use]
    pub fn with_data(event_type: impl Into<String>, data: Map<String, Value>) -> Self {
        Self {
            event_type: event_type.into(),
            version: None,
            data,
            payload: Vec::new(),
        }
    }

    /// Creates a new event with JSON data and binary payload.
    #[must_use]
    pub fn with_data_and_payload(
        event_type: impl Into<String>,
        data: Map<String, Value>,
        payload: Vec<u8>,
    ) -> Self {
        Self {
            event_type: event_type.into(),
            version: None,
            data,
            payload,
        }
    }
}

#[derive(Debug, Deserialize)]
struct WireHeaderIn {
    #[serde(rename = "type")]
    event_type: String,
    #[serde(default)]
    version: Option<String>,
    #[serde(default)]
    data: Option<Value>,
    #[serde(default)]
    data_length: Option<usize>,
    #[serde(default)]
    payload_length: Option<usize>,
}

#[derive(Debug, Serialize)]
struct WireHeaderOut<'a> {
    #[serde(rename = "type")]
    event_type: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    version: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    data: Option<&'a Map<String, Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    payload_length: Option<usize>,
}

/// Reads a single Wyoming event from an async buffered reader.
///
/// Returns `Ok(None)` on clean EOF before the next event header.
pub async fn read_event<R: AsyncBufRead + Unpin>(reader: &mut R) -> Result<Option<WyomingEvent>> {
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .await
            .context("failed to read Wyoming event header line")?;
        if n == 0 {
            return Ok(None);
        }
        if line.len() > MAX_HEADER_LINE_BYTES {
            bail!(
                "Wyoming header line exceeds limit ({} > {MAX_HEADER_LINE_BYTES} bytes)",
                line.len()
            );
        }
        if !line.trim().is_empty() {
            break;
        }
    }

    let header: WireHeaderIn =
        serde_json::from_str(line.trim()).context("failed to parse Wyoming header JSON")?;

    let mut data = match header.data {
        Some(Value::Object(map)) => map,
        Some(Value::Null) | None => Map::new(),
        Some(other) => bail!("expected JSON object for Wyoming `data`, got {other}"),
    };

    if let Some(data_len) = header.data_length.filter(|&len| len > 0) {
        if data_len > MAX_DATA_LENGTH {
            bail!("Wyoming data_length exceeds limit ({data_len} > {MAX_DATA_LENGTH} bytes)");
        }
        let mut data_buf = vec![0u8; data_len];
        reader
            .read_exact(&mut data_buf)
            .await
            .context("failed to read Wyoming additional data bytes")?;
        let extra: Value = serde_json::from_slice(&data_buf)
            .context("failed to parse Wyoming additional data JSON")?;
        match extra {
            Value::Object(extra_map) => {
                for (k, v) in extra_map {
                    data.insert(k, v);
                }
            }
            other => bail!("expected JSON object for Wyoming additional data, got {other}"),
        }
    }

    let payload = if let Some(payload_len) = header.payload_length.filter(|&len| len > 0) {
        if payload_len > MAX_PAYLOAD_LENGTH {
            bail!(
                "Wyoming payload_length exceeds limit ({payload_len} > {MAX_PAYLOAD_LENGTH} bytes)"
            );
        }
        let mut buf = vec![0u8; payload_len];
        reader
            .read_exact(&mut buf)
            .await
            .context("failed to read Wyoming payload bytes")?;
        buf
    } else {
        Vec::new()
    };

    Ok(Some(WyomingEvent {
        event_type: header.event_type,
        version: header.version,
        data,
        payload,
    }))
}

/// Writes a single Wyoming event to an async writer and flushes it.
pub async fn write_event<W: AsyncWrite + Unpin>(
    writer: &mut W,
    event: &WyomingEvent,
) -> Result<()> {
    let header = WireHeaderOut {
        event_type: &event.event_type,
        version: event.version.as_deref(),
        data: (!event.data.is_empty()).then_some(&event.data),
        payload_length: (!event.payload.is_empty()).then_some(event.payload.len()),
    };

    let mut header_bytes =
        serde_json::to_vec(&header).context("failed to serialize Wyoming header")?;
    header_bytes.push(b'\n');

    writer
        .write_all(&header_bytes)
        .await
        .context("failed to write Wyoming header")?;

    if !event.payload.is_empty() {
        writer
            .write_all(&event.payload)
            .await
            .context("failed to write Wyoming payload")?;
    }

    writer
        .flush()
        .await
        .context("failed to flush Wyoming writer")?;

    Ok(())
}

/// Parses a `tcp://host:port` Wyoming bind URI and returns the `host:port` bind address.
pub fn parse_wyoming_uri(uri: &str) -> Result<String> {
    let trimmed = uri.trim();
    let addr = trimmed.strip_prefix("tcp://").ok_or_else(|| {
        anyhow!("unsupported Wyoming URI `{trimmed}`: expected `tcp://host:port`")
    })?;

    if addr.is_empty() || addr.contains('/') {
        bail!("invalid Wyoming TCP address in URI `{trimmed}`");
    }

    // Validate that a port separator is present (handling IPv6 `[::]:port` and IPv4/host `host:port`).
    let port_part = if let Some(rest) = addr.strip_prefix('[') {
        let Some((_, after_bracket)) = rest.split_once("]:") else {
            bail!("invalid IPv6 Wyoming URI `{trimmed}`: expected `tcp://[addr]:port`");
        };
        after_bracket
    } else {
        let Some((host, port)) = addr.rsplit_once(':') else {
            bail!("missing port in Wyoming URI `{trimmed}`: expected `tcp://host:port`");
        };
        if host.is_empty() {
            bail!("missing host in Wyoming URI `{trimmed}`");
        }
        port
    };

    let _port: u16 = port_part
        .parse()
        .with_context(|| format!("invalid TCP port `{port_part}` in Wyoming URI `{trimmed}`"))?;

    Ok(addr.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::BufReader;

    #[test]
    fn parse_wyoming_uri_variants() {
        assert_eq!(
            parse_wyoming_uri("tcp://0.0.0.0:10300").unwrap(),
            "0.0.0.0:10300"
        );
        assert_eq!(
            parse_wyoming_uri("tcp://127.0.0.1:0").unwrap(),
            "127.0.0.1:0"
        );
        assert_eq!(
            parse_wyoming_uri("tcp://[::1]:10300").unwrap(),
            "[::1]:10300"
        );
        assert_eq!(
            parse_wyoming_uri("  tcp://0.0.0.0:10200  ").unwrap(),
            "0.0.0.0:10200"
        );
        assert!(parse_wyoming_uri("unix:///tmp/wyoming.sock").is_err());
        assert!(parse_wyoming_uri("tcp://0.0.0.0").is_err());
        assert!(parse_wyoming_uri("tcp://0.0.0.0:notaport").is_err());
        assert!(parse_wyoming_uri("tcp://:10300").is_err());
        assert!(parse_wyoming_uri("tcp://[::1]").is_err());
        assert!(parse_wyoming_uri("tcp://0.0.0.0:10300/extra").is_err());
    }

    #[tokio::test]
    async fn framing_roundtrip_with_inline_and_separate_data_and_payload() {
        let extra_data = br#"{"language":"de","extra":42}"#;
        let payload = vec![1u8, 2, 3, 4, 5, 6];
        let header = format!(
            "{{\"type\":\"audio-chunk\",\"version\":\"1.5.2\",\"data\":{{\"rate\":16000}},\"data_length\":{},\"payload_length\":{}}}\n",
            extra_data.len(),
            payload.len()
        );

        let mut wire = Vec::new();
        wire.extend_from_slice(header.as_bytes());
        wire.extend_from_slice(extra_data);
        wire.extend_from_slice(&payload);

        let mut reader = BufReader::new(wire.as_slice());
        let event = read_event(&mut reader).await.unwrap().unwrap();
        assert_eq!(event.event_type, "audio-chunk");
        assert_eq!(event.version.as_deref(), Some("1.5.2"));
        assert_eq!(event.data.get("rate").and_then(Value::as_u64), Some(16_000));
        assert_eq!(
            event.data.get("language").and_then(Value::as_str),
            Some("de")
        );
        assert_eq!(event.data.get("extra").and_then(Value::as_u64), Some(42));
        assert_eq!(event.payload, payload);

        // Clean EOF after last event.
        assert!(read_event(&mut reader).await.unwrap().is_none());

        // Write back and re-read.
        let mut out = Vec::new();
        write_event(&mut out, &event).await.unwrap();
        let mut reader2 = BufReader::new(out.as_slice());
        let reparsed = read_event(&mut reader2).await.unwrap().unwrap();
        assert_eq!(reparsed, event);
    }

    #[tokio::test]
    async fn rejects_oversized_data_and_payload_lengths() {
        let bad_data = format!(
            "{{\"type\":\"describe\",\"data_length\":{}}}\n",
            MAX_DATA_LENGTH + 1
        );
        let mut reader = BufReader::new(bad_data.as_bytes());
        let err = read_event(&mut reader).await.unwrap_err();
        assert!(err.to_string().contains("data_length exceeds limit"));

        let bad_payload = format!(
            "{{\"type\":\"audio-chunk\",\"payload_length\":{}}}\n",
            MAX_PAYLOAD_LENGTH + 1
        );
        let mut reader = BufReader::new(bad_payload.as_bytes());
        let err = read_event(&mut reader).await.unwrap_err();
        assert!(err.to_string().contains("payload_length exceeds limit"));
    }

    #[tokio::test]
    async fn rejects_non_object_data() {
        let wire = b"{\"type\":\"describe\",\"data\":[1,2,3]}\n";
        let mut reader = BufReader::new(wire.as_slice());
        assert!(read_event(&mut reader).await.is_err());
    }
}
