//! Loopback TCP integration tests for `quickwah-tts`.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use quickwah_tts::{ServerConfig, ServerState, Synthesizer, run_server};
use tokio::io::{BufReader, BufWriter};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;
use tts_engine::{SynthesisOutput, TtsEngine, TtsError, VoiceMeta};
use wyoming::{
    Info, SynthesizeRequest, SynthesizeVoice, WyomingEvent, build_describe_event, f32_to_pcm16_le,
    read_event, write_event,
};

#[derive(Debug, Clone)]
struct SynthCall {
    text: String,
    voice: Option<String>,
    speed: f32,
}

struct MockSynthesizer {
    voices: Vec<VoiceMeta>,
    samples: Vec<f32>,
    delay: Duration,
    calls: Mutex<Vec<SynthCall>>,
    in_flight: AtomicUsize,
    max_in_flight: AtomicUsize,
}

impl MockSynthesizer {
    fn new(samples: Vec<f32>) -> Self {
        Self {
            voices: vec![
                VoiceMeta {
                    key: "eleanor".to_owned(),
                    name: "Eleanor".to_owned(),
                    description: "Warm English female voice".to_owned(),
                },
                VoiceMeta {
                    key: "otis".to_owned(),
                    name: "Otis".to_owned(),
                    description: "Calm English male voice".to_owned(),
                },
            ],
            samples,
            delay: Duration::ZERO,
            calls: Mutex::new(Vec::new()),
            in_flight: AtomicUsize::new(0),
            max_in_flight: AtomicUsize::new(0),
        }
    }

    fn with_delay(mut self, delay: Duration) -> Self {
        self.delay = delay;
        self
    }

    fn recorded_calls(&self) -> Vec<SynthCall> {
        self.calls.lock().unwrap().clone()
    }

    fn peak_in_flight(&self) -> usize {
        self.max_in_flight.load(Ordering::SeqCst)
    }
}

impl Synthesizer for MockSynthesizer {
    fn model_name(&self) -> &'static str {
        "Kitten TTS 2 Pico"
    }

    fn sample_rate(&self) -> u32 {
        24_000
    }

    fn available_voices(&self) -> &[VoiceMeta] {
        &self.voices
    }

    fn default_voice(&self) -> &'static str {
        "eleanor"
    }

    fn resolve_voice_key(&self, voice: Option<&str>) -> Result<&str, TtsError> {
        let Some(query) = voice.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok("eleanor");
        };
        for meta in &self.voices {
            if meta.key.eq_ignore_ascii_case(query) || meta.name.eq_ignore_ascii_case(query) {
                return Ok(meta.key.as_str());
            }
        }
        Err(TtsError::UnknownVoice(query.to_owned()))
    }

    fn synthesize(
        &self,
        text: &str,
        voice: Option<&str>,
        speed: f32,
    ) -> Result<SynthesisOutput, TtsError> {
        let resolved = self.resolve_voice_key(voice)?.to_owned();
        let active = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_in_flight.fetch_max(active, Ordering::SeqCst);

        if !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }

        self.calls.lock().unwrap().push(SynthCall {
            text: text.to_owned(),
            voice: Some(resolved),
            speed,
        });

        self.in_flight.fetch_sub(1, Ordering::SeqCst);

        Ok(SynthesisOutput {
            samples: self.samples.clone(),
            sample_rate: 24_000,
            durations: vec![1],
        })
    }
}

async fn start_test_server<S: Synthesizer>(
    synth: Arc<S>,
    config: ServerConfig,
) -> (
    std::net::SocketAddr,
    watch::Sender<bool>,
    tokio::task::JoinHandle<anyhow::Result<()>>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let state = Arc::new(ServerState::new(synth, config));
    let handle = tokio::spawn(async move { run_server(listener, state, shutdown_rx).await });
    (addr, shutdown_tx, handle)
}

#[tokio::test]
async fn describe_returns_info_with_voices_and_attribution() {
    let synth = Arc::new(MockSynthesizer::new(vec![0.0; 10]));
    let (addr, shutdown_tx, server) = start_test_server(synth, ServerConfig::default()).await;

    let stream = TcpStream::connect(addr).await.unwrap();
    let (read_half, write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut writer = BufWriter::new(write_half);

    write_event(&mut writer, &build_describe_event())
        .await
        .unwrap();
    let reply = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(reply.event_type, "info");

    let info: Info = serde_json::from_value(serde_json::Value::Object(reply.data)).unwrap();
    assert_eq!(info.asr.len(), 0);
    assert_eq!(info.tts.len(), 1);
    let tts = &info.tts[0];
    assert_eq!(tts.name, "quickwah-tts");
    assert!(tts.installed);
    assert_eq!(tts.attribution.name, "KittenML");
    assert_eq!(tts.voices.len(), 2);
    assert_eq!(tts.voices[0].name, "Eleanor");
    assert_eq!(tts.voices[0].languages, vec!["en"]);
    assert!(tts.voices[0].installed);
    assert_eq!(tts.voices[1].name, "Otis");

    drop(writer);
    drop(reader);
    shutdown_tx.send(true).unwrap();
    server.await.unwrap().unwrap();
}

#[tokio::test]
async fn synthesize_streams_audio_start_chunks_and_stop_with_exact_pcm() {
    // 10 samples split across chunk_samples = 4 -> chunks of 4, 4, 2 samples (8, 8, 4 bytes).
    let samples = vec![0.0, 0.25, -0.25, 0.5, -0.5, 0.75, -0.75, 1.0, -1.0, 0.125];
    let expected_pcm = f32_to_pcm16_le(&samples);

    let synth = Arc::new(MockSynthesizer::new(samples));
    let config = ServerConfig {
        default_voice: Some("otis".to_owned()),
        speed: 1.25,
        chunk_samples: 4,
        max_concurrent: 2,
    };
    let (addr, shutdown_tx, server) = start_test_server(Arc::clone(&synth), config).await;

    let stream = TcpStream::connect(addr).await.unwrap();
    let (read_half, write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut writer = BufWriter::new(write_half);

    // Request without explicit voice -> should use server default voice ("otis") and speed (1.25).
    let req = SynthesizeRequest {
        text: "Turned on the kitchen lights.".to_owned(),
        voice: None,
    };
    write_event(&mut writer, &req.to_event()).await.unwrap();

    let start = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(start.event_type, "audio-start");
    assert_eq!(start.data["rate"], 24_000);
    assert_eq!(start.data["width"], 2);
    assert_eq!(start.data["channels"], 1);

    let mut received_pcm = Vec::new();
    let mut chunk_lengths = Vec::new();
    loop {
        let ev = read_event(&mut reader).await.unwrap().unwrap();
        match ev.event_type.as_str() {
            "audio-chunk" => {
                assert_eq!(ev.data["rate"], 24_000);
                assert_eq!(ev.data["width"], 2);
                assert_eq!(ev.data["channels"], 1);
                chunk_lengths.push(ev.payload.len());
                received_pcm.extend_from_slice(&ev.payload);
            }
            "audio-stop" => break,
            other => panic!("unexpected event type: {other}"),
        }
    }

    assert_eq!(chunk_lengths, vec![8, 8, 4]);
    assert_eq!(received_pcm, expected_pcm);

    let calls = synth.recorded_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].text, "Turned on the kitchen lights.");
    assert_eq!(calls[0].voice.as_deref(), Some("otis"));
    assert!((calls[0].speed - 1.25).abs() < 1e-6);

    drop(writer);
    drop(reader);
    shutdown_tx.send(true).unwrap();
    server.await.unwrap().unwrap();
}

#[tokio::test]
async fn errors_keep_connection_clean_for_subsequent_requests() {
    let synth = Arc::new(MockSynthesizer::new(vec![0.1, -0.1, 0.2, -0.2]));
    let (addr, shutdown_tx, server) = start_test_server(synth, ServerConfig::default()).await;

    let stream = TcpStream::connect(addr).await.unwrap();
    let (read_half, write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut writer = BufWriter::new(write_half);

    // 1. Unknown voice -> error event.
    let bad_voice = SynthesizeRequest {
        text: "Hello".to_owned(),
        voice: Some(SynthesizeVoice {
            name: Some("nonexistent".to_owned()),
            language: Some("en".to_owned()),
            speaker: None,
        }),
    };
    write_event(&mut writer, &bad_voice.to_event())
        .await
        .unwrap();
    let err1 = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(err1.event_type, "error");
    assert_eq!(err1.data["code"], "unknown_voice");

    // 2. Empty text -> error event.
    let empty_text = SynthesizeRequest {
        text: "   ".to_owned(),
        voice: None,
    };
    write_event(&mut writer, &empty_text.to_event())
        .await
        .unwrap();
    let err2 = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(err2.event_type, "error");
    assert_eq!(err2.data["code"], "empty_text");

    // 3. Unsupported language -> error event.
    let bad_lang = SynthesizeRequest {
        text: "Bonjour".to_owned(),
        voice: Some(SynthesizeVoice {
            name: Some("Eleanor".to_owned()),
            language: Some("fr-FR".to_owned()),
            speaker: None,
        }),
    };
    write_event(&mut writer, &bad_lang.to_event())
        .await
        .unwrap();
    let err3 = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(err3.event_type, "error");
    assert_eq!(err3.data["code"], "unsupported_language");

    // 4. Malformed synthesize event (missing `text`) -> error event.
    write_event(&mut writer, &WyomingEvent::new("synthesize"))
        .await
        .unwrap();
    let err4 = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(err4.event_type, "error");
    assert_eq!(err4.data["code"], "invalid_request");

    // 5. Same connection still handles a valid synthesize request cleanly.
    let valid = SynthesizeRequest {
        text: "Kitchen lights are on.".to_owned(),
        voice: Some(SynthesizeVoice {
            name: Some("Eleanor".to_owned()),
            language: Some("en-US".to_owned()),
            speaker: None,
        }),
    };
    write_event(&mut writer, &valid.to_event()).await.unwrap();
    let start = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(start.event_type, "audio-start");
    let chunk = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(chunk.event_type, "audio-chunk");
    assert_eq!(chunk.payload.len(), 8);
    let stop = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(stop.event_type, "audio-stop");

    drop(writer);
    drop(reader);
    shutdown_tx.send(true).unwrap();
    server.await.unwrap().unwrap();
}

#[tokio::test]
async fn concurrent_requests_respect_semaphore_and_complete() {
    let samples = vec![0.25_f32; 16];
    let expected_pcm = f32_to_pcm16_le(&samples);
    let synth = Arc::new(MockSynthesizer::new(samples).with_delay(Duration::from_millis(40)));
    let config = ServerConfig {
        default_voice: None,
        speed: 1.0,
        chunk_samples: 8,
        max_concurrent: 2,
    };
    let (addr, shutdown_tx, server) = start_test_server(Arc::clone(&synth), config).await;

    let mut clients = Vec::new();
    for idx in 0..6_usize {
        let expected = expected_pcm.clone();
        clients.push(tokio::spawn(async move {
            let stream = TcpStream::connect(addr).await.unwrap();
            let (read_half, write_half) = stream.into_split();
            let mut reader = BufReader::new(read_half);
            let mut writer = BufWriter::new(write_half);

            let req = SynthesizeRequest {
                text: format!("Client message {idx}"),
                voice: None,
            };
            write_event(&mut writer, &req.to_event()).await.unwrap();

            let start = read_event(&mut reader).await.unwrap().unwrap();
            assert_eq!(start.event_type, "audio-start");
            let mut pcm = Vec::new();
            loop {
                let ev = read_event(&mut reader).await.unwrap().unwrap();
                match ev.event_type.as_str() {
                    "audio-chunk" => pcm.extend_from_slice(&ev.payload),
                    "audio-stop" => break,
                    other => panic!("unexpected event: {other}"),
                }
            }
            assert_eq!(pcm, expected);
        }));
    }

    for client in clients {
        client.await.unwrap();
    }

    assert!(
        synth.peak_in_flight() <= 2,
        "expected peak concurrency <= 2, observed {}",
        synth.peak_in_flight()
    );
    assert_eq!(synth.recorded_calls().len(), 6);

    shutdown_tx.send(true).unwrap();
    server.await.unwrap().unwrap();
}

#[tokio::test]
async fn graceful_shutdown_drains_in_flight_synthesis() {
    let synth = Arc::new(MockSynthesizer::new(vec![0.5; 4]).with_delay(Duration::from_millis(60)));
    let (addr, shutdown_tx, server) = start_test_server(synth, ServerConfig::default()).await;

    let stream = TcpStream::connect(addr).await.unwrap();
    let (read_half, write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut writer = BufWriter::new(write_half);

    let req = SynthesizeRequest {
        text: "Shutting down gracefully.".to_owned(),
        voice: None,
    };
    write_event(&mut writer, &req.to_event()).await.unwrap();

    // Give the server a moment to enter synthesis, then trigger shutdown.
    tokio::time::sleep(Duration::from_millis(15)).await;
    shutdown_tx.send(true).unwrap();

    // In-flight request must still complete cleanly before the server exits.
    let start = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(start.event_type, "audio-start");
    let chunk = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(chunk.event_type, "audio-chunk");
    let stop = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(stop.event_type, "audio-stop");

    drop(writer);
    drop(reader);
    server.await.unwrap().unwrap();
}

#[tokio::test]
#[ignore = "requires local KittenTTS 2 Pico artifacts at /tmp/kitten_ref/pico"]
async fn e2e_real_kitten_pico_over_wyoming_tcp() {
    let model_dir = Path::new("/tmp/kitten_ref/pico");
    let engine = Arc::new(
        TtsEngine::load_from_dir(model_dir)
            .expect("failed to load /tmp/kitten_ref/pico for e2e test"),
    );

    let (addr, shutdown_tx, server) = start_test_server(engine, ServerConfig::default()).await;

    let stream = TcpStream::connect(addr).await.unwrap();
    let (read_half, write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut writer = BufWriter::new(write_half);

    // 1. Describe
    write_event(&mut writer, &build_describe_event())
        .await
        .unwrap();
    let info_ev = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(info_ev.event_type, "info");
    let info: Info = serde_json::from_value(serde_json::Value::Object(info_ev.data)).unwrap();
    assert_eq!(info.tts.len(), 1);
    assert_ne!(info.tts[0].voices.len(), 0);

    // 2. Synthesize real phrase
    let req = SynthesizeRequest {
        text: "Turned on the kitchen lights.".to_owned(),
        voice: Some(SynthesizeVoice {
            name: Some("eleanor".to_owned()),
            language: Some("en".to_owned()),
            speaker: None,
        }),
    };
    write_event(&mut writer, &req.to_event()).await.unwrap();

    let start = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(start.event_type, "audio-start");
    assert_eq!(start.data["rate"], 24_000);
    assert_eq!(start.data["width"], 2);
    assert_eq!(start.data["channels"], 1);

    let mut pcm = Vec::new();
    let mut chunks = 0_usize;
    loop {
        let ev = read_event(&mut reader).await.unwrap().unwrap();
        match ev.event_type.as_str() {
            "audio-chunk" => {
                assert_ne!(ev.payload.len(), 0);
                assert_eq!(ev.payload.len() % 2, 0);
                pcm.extend_from_slice(&ev.payload);
                chunks += 1;
            }
            "audio-stop" => break,
            other => panic!("unexpected event during real synthesis: {other}"),
        }
    }

    let sample_count = pcm.len() / 2;
    assert!(chunks >= 5, "expected multiple PCM chunks, got {chunks}");
    assert!(
        sample_count > 12_000,
        "expected >0.5s of 24kHz audio, got {sample_count} samples"
    );

    let sum_sq: f64 = pcm
        .chunks_exact(2)
        .map(|c| f64::from(i16::from_le_bytes([c[0], c[1]])) / 32_768.0)
        .map(|s| s * s)
        .sum();
    let rms = (sum_sq / (sample_count as f64)).sqrt();
    assert!(rms > 0.01, "expected audible RMS > 0.01, got {rms:.6}");

    drop(writer);
    drop(reader);
    shutdown_tx.send(true).unwrap();
    server.await.unwrap().unwrap();
}

/// Multi-sentence mock synthesizer with a controllable gate after sentence 1
/// for deterministic TTFA, cancellation, and bit-parity streaming tests.
struct StreamingMockSynthesizer {
    voices: Vec<VoiceMeta>,
    sentences: Vec<Vec<f32>>,
    gate: Option<Arc<(Mutex<bool>, Condvar)>>,
    per_sentence_delay: Duration,
    fail_on_sentence: Option<usize>,
    fail_once: AtomicBool,
    sentences_completed: AtomicUsize,
}

impl StreamingMockSynthesizer {
    fn new(sentences: Vec<Vec<f32>>) -> Self {
        Self {
            voices: vec![VoiceMeta {
                key: "eleanor".to_owned(),
                name: "Eleanor".to_owned(),
                description: "Warm English female voice".to_owned(),
            }],
            sentences,
            gate: None,
            per_sentence_delay: Duration::ZERO,
            fail_on_sentence: None,
            fail_once: AtomicBool::new(false),
            sentences_completed: AtomicUsize::new(0),
        }
    }

    fn with_gate(mut self, gate: Arc<(Mutex<bool>, Condvar)>) -> Self {
        self.gate = Some(gate);
        self
    }

    fn with_per_sentence_delay(mut self, delay: Duration) -> Self {
        self.per_sentence_delay = delay;
        self
    }

    fn with_fail_once_on_sentence(mut self, sentence_idx: usize) -> Self {
        self.fail_on_sentence = Some(sentence_idx);
        self.fail_once = AtomicBool::new(true);
        self
    }

    fn sentences_completed(&self) -> usize {
        self.sentences_completed.load(Ordering::SeqCst)
    }
}

impl Synthesizer for StreamingMockSynthesizer {
    fn model_name(&self) -> &'static str {
        "Kitten TTS 2 Pico"
    }

    fn sample_rate(&self) -> u32 {
        24_000
    }

    fn available_voices(&self) -> &[VoiceMeta] {
        &self.voices
    }

    fn default_voice(&self) -> &'static str {
        "eleanor"
    }

    fn resolve_voice_key(&self, voice: Option<&str>) -> Result<&str, TtsError> {
        match voice.map(str::trim).filter(|s| !s.is_empty()) {
            None => Ok("eleanor"),
            Some(v) if v.eq_ignore_ascii_case("eleanor") => Ok("eleanor"),
            Some(v) => Err(TtsError::UnknownVoice(v.to_owned())),
        }
    }

    fn synthesize(
        &self,
        _text: &str,
        voice: Option<&str>,
        _speed: f32,
    ) -> Result<SynthesisOutput, TtsError> {
        let _ = self.resolve_voice_key(voice)?;
        let mut samples = Vec::new();
        for s in &self.sentences {
            samples.extend_from_slice(s);
        }
        Ok(SynthesisOutput {
            samples,
            sample_rate: 24_000,
            durations: vec![1; self.sentences.len()],
        })
    }

    fn synthesize_streaming(
        &self,
        _text: &str,
        voice: Option<&str>,
        _speed: f32,
        on_chunk: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<usize, TtsError> {
        let _ = self.resolve_voice_key(voice)?;
        let mut total = 0_usize;
        for (idx, chunk) in self.sentences.iter().enumerate() {
            if self.fail_on_sentence == Some(idx) && self.fail_once.swap(false, Ordering::SeqCst) {
                return Err(TtsError::G2p(format!(
                    "synthetic failure at sentence {idx}"
                )));
            }
            if idx > 0 {
                if let Some(gate) = &self.gate {
                    let (lock, cvar) = &**gate;
                    let mut open = lock.lock().unwrap();
                    while !*open {
                        open = cvar.wait(open).unwrap();
                    }
                }
                if !self.per_sentence_delay.is_zero() {
                    std::thread::sleep(self.per_sentence_delay);
                }
            }
            self.sentences_completed.fetch_add(1, Ordering::SeqCst);
            if !on_chunk(chunk) {
                break;
            }
            total += chunk.len();
        }
        Ok(total)
    }
}

#[tokio::test]
async fn streaming_emits_first_chunk_before_later_sentences_complete() {
    let s1 = vec![0.1, 0.2, 0.3, 0.4];
    let s2 = vec![-0.1, -0.2, -0.3, -0.4];
    let s3 = vec![0.5, -0.5, 0.25];
    let mut expected_all = Vec::new();
    expected_all.extend_from_slice(&s1);
    expected_all.extend_from_slice(&s2);
    expected_all.extend_from_slice(&s3);
    let expected_s1_pcm = f32_to_pcm16_le(&s1);
    let expected_all_pcm = f32_to_pcm16_le(&expected_all);

    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let synth =
        Arc::new(StreamingMockSynthesizer::new(vec![s1, s2, s3]).with_gate(Arc::clone(&gate)));
    let config = ServerConfig {
        chunk_samples: 4,
        ..ServerConfig::default()
    };
    let (addr, shutdown_tx, server) = start_test_server(Arc::clone(&synth), config).await;

    let stream = TcpStream::connect(addr).await.unwrap();
    let (read_half, write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut writer = BufWriter::new(write_half);

    let req = SynthesizeRequest {
        text: "First sentence. Second sentence. Third sentence.".to_owned(),
        voice: None,
    };
    write_event(&mut writer, &req.to_event()).await.unwrap();

    // Sentence 1's audio-start and audio-chunk must arrive while sentence 2+ is still blocked!
    let start = tokio::time::timeout(Duration::from_secs(2), read_event(&mut reader))
        .await
        .expect("timed out waiting for audio-start")
        .unwrap()
        .unwrap();
    assert_eq!(start.event_type, "audio-start");

    let first_chunk = tokio::time::timeout(Duration::from_secs(2), read_event(&mut reader))
        .await
        .expect("timed out waiting for sentence 1 audio-chunk")
        .unwrap()
        .unwrap();
    assert_eq!(first_chunk.event_type, "audio-chunk");
    assert_eq!(first_chunk.payload, expected_s1_pcm);
    assert_eq!(
        synth.sentences_completed(),
        1,
        "sentence 1 must stream over TCP before sentence 2+ completes"
    );

    // Release gate so sentences 2 and 3 synthesize and stream to completion.
    {
        let (lock, cvar) = &*gate;
        *lock.lock().unwrap() = true;
        cvar.notify_all();
    }

    let mut received_pcm = first_chunk.payload;
    loop {
        let ev = read_event(&mut reader).await.unwrap().unwrap();
        match ev.event_type.as_str() {
            "audio-chunk" => received_pcm.extend_from_slice(&ev.payload),
            "audio-stop" => break,
            other => panic!("unexpected event type: {other}"),
        }
    }

    assert_eq!(synth.sentences_completed(), 3);
    assert_eq!(received_pcm, expected_all_pcm);

    drop(writer);
    drop(reader);
    shutdown_tx.send(true).unwrap();
    server.await.unwrap().unwrap();
}

#[tokio::test]
async fn streaming_concatenated_pcm_is_bit_identical_to_non_streaming() {
    // Deliberately choose sentence lengths that do not evenly divide chunk_samples (4).
    let s1 = vec![0.0, 0.125, -0.125, 0.25, -0.25];
    let s2 = vec![0.5, -0.5, 0.75, -0.75, 1.0, -1.0, 0.333];
    let s3 = vec![-0.333, 0.666, -0.666];
    let synth = Arc::new(StreamingMockSynthesizer::new(vec![s1, s2, s3]));

    let non_streaming = synth
        .synthesize("One. Two. Three.", Some("eleanor"), 1.0)
        .unwrap();
    let expected_pcm = f32_to_pcm16_le(&non_streaming.samples);

    let config = ServerConfig {
        chunk_samples: 4,
        ..ServerConfig::default()
    };
    let (addr, shutdown_tx, server) = start_test_server(Arc::clone(&synth), config).await;

    let stream = TcpStream::connect(addr).await.unwrap();
    let (read_half, write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut writer = BufWriter::new(write_half);

    let req = SynthesizeRequest {
        text: "One. Two. Three.".to_owned(),
        voice: None,
    };
    write_event(&mut writer, &req.to_event()).await.unwrap();

    let start = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(start.event_type, "audio-start");

    let mut streamed_pcm = Vec::new();
    loop {
        let ev = read_event(&mut reader).await.unwrap().unwrap();
        match ev.event_type.as_str() {
            "audio-chunk" => streamed_pcm.extend_from_slice(&ev.payload),
            "audio-stop" => break,
            other => panic!("unexpected event type: {other}"),
        }
    }

    assert_eq!(
        streamed_pcm, expected_pcm,
        "concatenated streaming PCM must be bit-identical to non-streaming synthesize"
    );

    drop(writer);
    drop(reader);
    shutdown_tx.send(true).unwrap();
    server.await.unwrap().unwrap();
}

#[tokio::test]
async fn streaming_dropped_connection_cancels_remaining_synthesis() {
    // 20 sentences of 4,800 samples each (2 Wyoming chunks per sentence at chunk_samples = 2,400).
    let sentences: Vec<Vec<f32>> = (0..20).map(|i| vec![(i as f32) * 0.01; 4_800]).collect();
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let synth = Arc::new(
        StreamingMockSynthesizer::new(sentences)
            .with_gate(Arc::clone(&gate))
            .with_per_sentence_delay(Duration::from_millis(5)),
    );
    let config = ServerConfig {
        chunk_samples: 2_400,
        max_concurrent: 1,
        ..ServerConfig::default()
    };
    let (addr, shutdown_tx, server) = start_test_server(Arc::clone(&synth), config).await;

    // Client 1 reads audio-start and only the first audio-chunk, then drops the socket mid-stream.
    {
        let stream = TcpStream::connect(addr).await.unwrap();
        let (read_half, write_half) = stream.into_split();
        let mut reader = BufReader::new(read_half);
        let mut writer = BufWriter::new(write_half);

        let req = SynthesizeRequest {
            text: "Many sentences to cancel mid-stream.".to_owned(),
            voice: None,
        };
        write_event(&mut writer, &req.to_event()).await.unwrap();

        let start = read_event(&mut reader).await.unwrap().unwrap();
        assert_eq!(start.event_type, "audio-start");
        let chunk = read_event(&mut reader).await.unwrap().unwrap();
        assert_eq!(chunk.event_type, "audio-chunk");
        // Drop reader & writer here while the 2nd chunk of sentence 1 is unread -> peer RST.
    }

    // Release gate so synthesis attempts to continue and hits the closed TCP connection.
    {
        let (lock, cvar) = &*gate;
        *lock.lock().unwrap() = true;
        cvar.notify_all();
    }

    // Verify a subsequent client can connect and receive a clean response after the aborted stream.
    let stream2 = TcpStream::connect(addr).await.unwrap();
    let (read_half2, write_half2) = stream2.into_split();
    let mut reader2 = BufReader::new(read_half2);
    let mut writer2 = BufWriter::new(write_half2);

    write_event(&mut writer2, &build_describe_event())
        .await
        .unwrap();
    let info_ev = read_event(&mut reader2).await.unwrap().unwrap();
    assert_eq!(info_ev.event_type, "info");

    drop(writer2);
    drop(reader2);
    shutdown_tx.send(true).unwrap();
    server.await.unwrap().unwrap();

    let completed = synth.sentences_completed();
    assert!(
        completed < 20,
        "expected dropped connection to cancel synthesis before all 20 sentences, completed {completed}"
    );
}

#[tokio::test]
async fn streaming_synthesis_errors_keep_connection_clean() {
    let synth = Arc::new(
        StreamingMockSynthesizer::new(vec![vec![0.25; 4], vec![-0.25; 4]])
            .with_fail_once_on_sentence(0),
    );
    let (addr, shutdown_tx, server) = start_test_server(synth, ServerConfig::default()).await;

    let stream = TcpStream::connect(addr).await.unwrap();
    let (read_half, write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut writer = BufWriter::new(write_half);

    // 1. Pre-stream synthesis error -> Wyoming error event with code "g2p_error".
    let req1 = SynthesizeRequest {
        text: "Triggers first-call failure.".to_owned(),
        voice: None,
    };
    write_event(&mut writer, &req1.to_event()).await.unwrap();
    let err_ev = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(err_ev.event_type, "error");
    assert_eq!(err_ev.data["code"], "g2p_error");

    // 2. Subsequent valid request on the same connection streams cleanly.
    let req2 = SynthesizeRequest {
        text: "Recovers cleanly.".to_owned(),
        voice: None,
    };
    write_event(&mut writer, &req2.to_event()).await.unwrap();
    let start = read_event(&mut reader).await.unwrap().unwrap();
    assert_eq!(start.event_type, "audio-start");
    let mut received = Vec::new();
    loop {
        let ev = read_event(&mut reader).await.unwrap().unwrap();
        match ev.event_type.as_str() {
            "audio-chunk" => received.extend_from_slice(&ev.payload),
            "audio-stop" => break,
            other => panic!("unexpected event: {other}"),
        }
    }
    assert_eq!(received.len(), 16);

    drop(writer);
    drop(reader);
    shutdown_tx.send(true).unwrap();
    server.await.unwrap().unwrap();
}
