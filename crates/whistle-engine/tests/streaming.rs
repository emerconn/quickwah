//! End-to-end streaming transcription tests for `whistle_engine::stream`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use whistle_engine::{
    Language, StreamConfig, StreamSession, TranscribeOptions, WhistleError, WhistleModel,
};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crate lives under <repo>/crates/whistle-engine")
        .to_path_buf()
}

fn load_model() -> Option<Arc<WhistleModel>> {
    let model_path = repo_root().join("models/whistle.cact");
    if !model_path.is_file() {
        eprintln!("skipping: {} not present", model_path.display());
        return None;
    }
    Some(Arc::new(
        WhistleModel::from_file(&model_path).expect("load whistle.cact"),
    ))
}

fn read_wav_i16(path: &Path) -> Vec<i16> {
    let data = fs::read(path).expect("read wav fixture");
    assert!(data.len() >= 44 && &data[0..4] == b"RIFF" && &data[8..12] == b"WAVE");

    let mut pos = 12usize;
    while pos + 8 <= data.len() {
        let chunk_id = &data[pos..pos + 4];
        let chunk_size =
            u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]])
                as usize;
        pos += 8;
        if chunk_id == b"data" {
            let pcm_bytes = &data[pos..pos + chunk_size];
            return pcm_bytes
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]))
                .collect();
        }
        pos += chunk_size + (chunk_size & 1);
    }
    panic!("no data chunk found in {}", path.display());
}

fn read_wav_f32(path: &Path) -> Vec<f32> {
    read_wav_i16(path)
        .into_iter()
        .map(|s| f32::from(s) / 32768.0)
        .collect()
}

fn normalize_words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|w| {
            w.trim_end_matches(['.', ',', '!', '?', ';', ':'])
                .to_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect()
}

#[test]
fn stream_session_validation_errors_and_into_workspace() {
    let Some(model) = load_model() else {
        return;
    };

    // Invalid layer counts
    for bad_layers in [0usize, 1, 9] {
        let ws = model.new_workspace();
        let err = StreamSession::new(
            Arc::clone(&model),
            TranscribeOptions {
                layers: bad_layers,
                ..TranscribeOptions::default()
            },
            StreamConfig::default(),
            ws,
        )
        .expect_err("invalid layer count must fail");
        assert!(matches!(err, WhistleError::InvalidLayerCount { .. }));
    }

    // Invalid stream configs
    let bad_configs = [
        StreamConfig {
            step_interval_ms: 249,
            ..StreamConfig::default()
        },
        StreamConfig {
            max_window_ms: 30_001,
            ..StreamConfig::default()
        },
        StreamConfig {
            max_window_ms: 2000,
            window_overlap_ms: 2000,
            ..StreamConfig::default()
        },
        StreamConfig {
            max_window_ms: 2000,
            window_overlap_ms: 2500,
            ..StreamConfig::default()
        },
        StreamConfig {
            interim_layers: Some(1),
            ..StreamConfig::default()
        },
        StreamConfig {
            interim_layers: Some(9),
            ..StreamConfig::default()
        },
        StreamConfig {
            interim_beam_size: 0,
            ..StreamConfig::default()
        },
    ];
    for cfg in bad_configs {
        let ws = model.new_workspace();
        let err = StreamSession::new(Arc::clone(&model), TranscribeOptions::default(), cfg, ws)
            .expect_err("invalid stream config must fail");
        assert!(matches!(err, WhistleError::InvalidStreamConfig(_)));
    }

    // Valid session + into_workspace recycling
    let ws = model.new_workspace();
    let session = StreamSession::new(
        Arc::clone(&model),
        TranscribeOptions::default(),
        StreamConfig::default(),
        ws,
    )
    .expect("valid stream session");
    assert_eq!(session.confirmed_text(), "");
    assert_eq!(session.language(), None);
    let _recycled_ws = session.into_workspace();
}

#[test]
fn stream_silence_only_commits_nothing() {
    let Some(model) = load_model() else {
        return;
    };

    let root = repo_root();
    let silence = read_wav_f32(&root.join("tests/fixtures/silence.wav"));
    // 3 seconds of silence
    let mut long_silence = Vec::with_capacity(silence.len() * 3);
    for _ in 0..3 {
        long_silence.extend_from_slice(&silence);
    }

    let ws = model.new_workspace();
    let mut session = StreamSession::new(
        Arc::clone(&model),
        TranscribeOptions::default(),
        StreamConfig::default(),
        ws,
    )
    .expect("create session");

    let mut committed_chunks = 0usize;
    for chunk in long_silence.chunks(1600) {
        for delta in session.push_pcm_f32(chunk) {
            if !delta.committed.is_empty() {
                committed_chunks += 1;
            }
            assert_eq!(delta.confirmed_text, "");
            assert_eq!(delta.pending, "");
            assert_eq!(delta.language, None);
            assert_eq!(delta.full_text(), "");
        }
    }

    assert_eq!(committed_chunks, 0);
    assert_eq!(session.confirmed_text(), "");
    assert_eq!(session.language(), None);

    let final_text = session.finish().expect("finish silence");
    assert_eq!(final_text, "");
}

fn assert_golden_stream(
    model: &Arc<WhistleModel>,
    wav_path: &Path,
    label_prefix: &str,
    min_commits: usize,
) {
    let mut ws = model.new_workspace();
    let float_samples = read_wav_f32(wav_path);
    let int_samples = read_wav_i16(wav_path);
    let batch = model
        .transcribe(&float_samples, &TranscribeOptions::default(), &mut ws)
        .expect("batch transcribe");

    for (suffix, chunk_samples, use_i16) in [
        ("100ms f32", 1600usize, false),
        ("320ms i16", 5120usize, true),
    ] {
        let label = format!("{label_prefix} {suffix}");
        let mut session = StreamSession::new(
            Arc::clone(model),
            TranscribeOptions::default(),
            StreamConfig::default(),
            ws,
        )
        .expect("create session");

        let mut prev_confirmed = String::new();
        let mut deltas_count = 0usize;
        let mut non_empty_commits = 0usize;

        if use_i16 {
            for chunk in int_samples.chunks(chunk_samples) {
                for delta in session.push_pcm_i16(chunk) {
                    deltas_count += 1;
                    if !delta.committed.is_empty() {
                        non_empty_commits += 1;
                    }
                    assert!(
                        delta.confirmed_text.starts_with(&prev_confirmed),
                        "{label}: confirmed_text regressed: {:?} -> {:?}",
                        prev_confirmed,
                        delta.confirmed_text
                    );
                    prev_confirmed = delta.confirmed_text;
                }
            }
        } else {
            for chunk in float_samples.chunks(chunk_samples) {
                for delta in session.push_pcm_f32(chunk) {
                    deltas_count += 1;
                    if !delta.committed.is_empty() {
                        non_empty_commits += 1;
                    }
                    assert!(
                        delta.confirmed_text.starts_with(&prev_confirmed),
                        "{label}: confirmed_text regressed: {:?} -> {:?}",
                        prev_confirmed,
                        delta.confirmed_text
                    );
                    prev_confirmed = delta.confirmed_text;
                }
            }
        }

        assert_eq!(session.language(), Some(Language::En));
        let (transcript, recycled_ws) = session.finish_with_workspace().expect("finish session");
        ws = recycled_ws;

        eprintln!(
            "[stream] {label}: deltas={deltas_count} commits={non_empty_commits} lang={} text={:?}",
            transcript.language, transcript.text
        );
        assert!(
            deltas_count >= 2,
            "{label}: expected multiple interim passes"
        );
        assert!(
            non_empty_commits >= min_commits,
            "{label}: expected >= {min_commits} interim commits, got {non_empty_commits}"
        );
        assert_eq!(transcript.language, Language::En);
        assert_eq!(
            transcript.text, batch.text,
            "{label}: clean final transcript must match batch verbatim (no interim punctuation pollution)"
        );
        assert_eq!(
            normalize_words(&transcript.text),
            normalize_words(&batch.text),
            "{label}: streamed words must match batch {:?}",
            batch.text
        );
    }
}

#[test]
fn stream_golden_jfk_short() {
    let Some(model) = load_model() else {
        return;
    };
    let wav = repo_root().join("tests/fixtures/jfk_short.wav");
    assert_golden_stream(&model, &wav, "jfk_short", 1);
}

#[test]
fn stream_golden_jfk() {
    let Some(model) = load_model() else {
        return;
    };
    let wav = repo_root().join("tests/fixtures/jfk.wav");
    assert_golden_stream(&model, &wav, "jfk", 2);
}

#[test]
fn stream_window_roll_over_30s() {
    let Some(model) = load_model() else {
        return;
    };

    let root = repo_root();
    let jfk = read_wav_f32(&root.join("tests/fixtures/jfk.wav")); // 11.0 s (176,000 samples)

    // Concatenate 3x jfk.wav = 33.0 s (528,000 samples > 480,000 single-pass limit)
    let mut long_audio = Vec::with_capacity(jfk.len() * 3);
    for _ in 0..3 {
        long_audio.extend_from_slice(&jfk);
    }
    assert!(long_audio.len() > whistle_engine::audio::MAX_AUDIO_SAMPLES);

    // Use a larger step_interval_ms (4000 ms) to keep this 33 s test fast while still
    // exercising multiple interim passes and the 28 s sliding-window roll.
    let cfg = StreamConfig {
        min_audio_ms: 4000,
        step_interval_ms: 4000,
        max_window_ms: 28_000,
        window_overlap_ms: 1500,
        ..StreamConfig::default()
    };

    let ws = model.new_workspace();
    let mut session = StreamSession::new(Arc::clone(&model), TranscribeOptions::default(), cfg, ws)
        .expect("create session");

    let mut prev_confirmed = String::new();
    for chunk in long_audio.chunks(5120) {
        for delta in session.push_pcm_f32(chunk) {
            assert!(
                delta.confirmed_text.starts_with(&prev_confirmed),
                "window roll confirmed_text regressed: {:?} -> {:?}",
                prev_confirmed,
                delta.confirmed_text
            );
            prev_confirmed = delta.confirmed_text;
        }
    }

    let (transcript, _ws) = session.finish_with_workspace().expect("finish >30s stream");
    eprintln!(
        "[stream] 33s window roll: lang={} words={} text={:?}",
        transcript.language,
        transcript.text.split_whitespace().count(),
        transcript.text
    );
    assert_eq!(transcript.language, Language::En);
    // 3x jfk.wav (22 words each = 66 words); allow minor boundary variance but ensure all 3 segments ran
    let word_count = transcript.text.split_whitespace().count();
    assert!(
        word_count >= 50,
        "expected >= 50 words across 33s rolled stream, got {word_count}: {:?}",
        transcript.text
    );
}

#[test]
fn stream_cancel_mid_pass_preserves_audio_and_finishes_cleanly() {
    let Some(model) = load_model() else {
        return;
    };

    let wav = repo_root().join("tests/fixtures/jfk.wav");
    let float_samples = read_wav_f32(&wav);
    let int_samples = read_wav_i16(&wav);

    let mut ws = model.new_workspace();
    let batch = model
        .transcribe(&float_samples, &TranscribeOptions::default(), &mut ws)
        .expect("batch transcribe");

    // 1. Pre-set cancel on f32 push: first half runs normally, second half cancels immediately
    // while preserving all pushed samples, confirmed_text, and workspace for finish_with_workspace().
    {
        let mut session = StreamSession::new(
            Arc::clone(&model),
            TranscribeOptions::default(),
            StreamConfig::default(),
            ws,
        )
        .expect("create session");

        let split = float_samples.len() / 2;
        let cancel = AtomicBool::new(false);
        for chunk in float_samples[..split].chunks(5120) {
            let _ = session
                .push_pcm_f32_cancellable(chunk, &cancel)
                .expect("uncancelled push");
        }
        let confirmed_before_cancel = session.confirmed_text().to_owned();

        cancel.store(true, Ordering::Relaxed);
        let err = session
            .push_pcm_f32_cancellable(&float_samples[split..], &cancel)
            .expect_err("push with cancel=true must return Cancelled");
        assert!(matches!(err, WhistleError::Cancelled));
        assert_eq!(
            session.confirmed_text(),
            confirmed_before_cancel,
            "confirmed_text must remain intact after cancellation"
        );

        let (transcript, recycled_ws) = session
            .finish_with_workspace()
            .expect("finish_with_workspace after cancel");
        ws = recycled_ws;
        assert_eq!(transcript.language, Language::En);
        assert_eq!(
            transcript.text, batch.text,
            "final transcript after cancelled push must match batch verbatim"
        );
    }

    // 2. Concurrent mid-pass cancellation on i16 push from another thread.
    {
        let mut session = StreamSession::new(
            Arc::clone(&model),
            TranscribeOptions::default(),
            StreamConfig {
                interim_layers: None,
                interim_beam_size: 5,
                ..StreamConfig::default()
            },
            ws,
        )
        .expect("create session");

        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_trigger = Arc::clone(&cancel);
        let handle = thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            cancel_trigger.store(true, Ordering::Relaxed);
        });

        let res = session.push_pcm_i16_cancellable(&int_samples, &cancel);
        handle.join().expect("join cancel thread");

        // On very fast CPUs the pass might finish before 20ms, but if cancelled it must be Cancelled.
        if let Err(err) = res {
            assert!(matches!(err, WhistleError::Cancelled));
        }

        let (transcript, _recycled_ws) = session
            .finish_with_workspace()
            .expect("finish_with_workspace after concurrent cancel");
        assert_eq!(transcript.language, Language::En);
        assert_eq!(transcript.text, batch.text);
    }
}

#[test]
fn stream_buffer_pcm_skips_interim_passes_and_matches_batch() {
    let Some(model) = load_model() else {
        return;
    };

    let wav = repo_root().join("tests/fixtures/jfk_short.wav");
    let float_samples = read_wav_f32(&wav);
    let int_samples = read_wav_i16(&wav);

    let mut ws = model.new_workspace();
    let batch = model
        .transcribe(&float_samples, &TranscribeOptions::default(), &mut ws)
        .expect("batch transcribe");

    // f32 buffer_pcm_f32
    let mut session = StreamSession::new(
        Arc::clone(&model),
        TranscribeOptions::default(),
        StreamConfig::default(),
        ws,
    )
    .expect("create session");
    session.buffer_pcm_f32(&float_samples);
    assert_eq!(session.confirmed_text(), "");
    assert_eq!(session.language(), None);
    let (transcript, ws) = session.finish_with_workspace().expect("finish f32 buffer");
    assert_eq!(transcript.text, batch.text);
    assert_eq!(transcript.language, Language::En);

    // i16 buffer_pcm_i16
    let mut session = StreamSession::new(
        Arc::clone(&model),
        TranscribeOptions::default(),
        StreamConfig::default(),
        ws,
    )
    .expect("create session");
    session.buffer_pcm_i16(&int_samples);
    assert_eq!(session.confirmed_text(), "");
    let (transcript, _ws) = session.finish_with_workspace().expect("finish i16 buffer");
    assert_eq!(transcript.text, batch.text);
    assert_eq!(transcript.language, Language::En);
}

#[test]
fn stream_cancel_crossing_max_window_preserves_overflow_samples() {
    let Some(model) = load_model() else {
        return;
    };

    let wav = repo_root().join("tests/fixtures/jfk.wav"); // 11.0 s (176,000 samples)
    let float_samples = read_wav_f32(&wav);
    let int_samples = read_wav_i16(&wav);

    // max_window_ms = 6000 ms (96,000 samples) so pushing the full 11 s clip crosses
    // max_window_samples mid-call and triggers roll_full_window.
    let cfg = StreamConfig {
        min_audio_ms: 2000,
        step_interval_ms: 2000,
        max_window_ms: 6000,
        window_overlap_ms: 1000,
        ..StreamConfig::default()
    };

    // Baseline: uncancelled buffer_pcm_f32 + finish_with_workspace with the same windowing.
    let ws = model.new_workspace();
    let mut baseline_session =
        StreamSession::new(Arc::clone(&model), TranscribeOptions::default(), cfg, ws)
            .expect("create baseline session");
    baseline_session.buffer_pcm_f32(&float_samples);
    let (baseline, ws) = baseline_session
        .finish_with_workspace()
        .expect("finish baseline");

    // 1. f32 push crossing max_window_samples with cancel=true must preserve all overflow samples.
    let mut session = StreamSession::new(Arc::clone(&model), TranscribeOptions::default(), cfg, ws)
        .expect("create f32 session");
    let cancel = AtomicBool::new(true);
    let err = session
        .push_pcm_f32_cancellable(&float_samples, &cancel)
        .expect_err("push crossing max_window with cancel=true must return Cancelled");
    assert!(matches!(err, WhistleError::Cancelled));

    let (transcript, ws) = session
        .finish_with_workspace()
        .expect("finish_with_workspace after f32 overflow cancel");
    assert_eq!(transcript.language, Language::En);
    assert_eq!(
        transcript.text, baseline.text,
        "f32 overflow samples must be preserved across cancelled window roll"
    );

    // 2. i16 push crossing max_window_samples with cancel=true must preserve all overflow samples.
    let mut session = StreamSession::new(Arc::clone(&model), TranscribeOptions::default(), cfg, ws)
        .expect("create i16 session");
    let err = session
        .push_pcm_i16_cancellable(&int_samples, &cancel)
        .expect_err("i16 push crossing max_window with cancel=true must return Cancelled");
    assert!(matches!(err, WhistleError::Cancelled));

    let (transcript, _ws) = session
        .finish_with_workspace()
        .expect("finish_with_workspace after i16 overflow cancel");
    assert_eq!(transcript.language, Language::En);
    assert_eq!(
        transcript.text, baseline.text,
        "i16 overflow samples must be preserved across cancelled window roll"
    );
}
