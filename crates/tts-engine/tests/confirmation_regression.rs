//! Real-model `KittenTTS` 2 confirmation-reply regression tests.
//!
//! Skips gracefully when no local `KittenTTS` 2 model directory is available (e.g., CI runners),
//! and runs locally whenever `QUICKWAH_TTS_TEST_MODEL_DIR` or `/tmp/kitten_ref/pico` exists.

use std::path::PathBuf;

use tts_engine::TtsEngine;

fn resolve_tts_model_dir() -> Option<PathBuf> {
    let candidates = [
        std::env::var("QUICKWAH_TTS_TEST_MODEL_DIR")
            .ok()
            .map(PathBuf::from),
        Some(PathBuf::from("/tmp/kitten_ref/pico")),
        Some(PathBuf::from("/tmp/kitten_ref/pico_int8")),
        Some(PathBuf::from("/tmp/kitten_ref/nano")),
    ];
    candidates
        .into_iter()
        .flatten()
        .find(|p| p.join("config.json").is_file())
}

#[test]
fn confirmation_replies_synthesize_cleanly() {
    let Some(model_dir) = resolve_tts_model_dir() else {
        eprintln!("skipping: no local KittenTTS model dir found");
        return;
    };

    let engine = TtsEngine::load_from_dir(&model_dir).expect("load KittenTTS engine");
    let sr = f64::from(engine.sample_rate());

    let replies = [
        "Set all lights to 1%.",
        "Outside is 34 °F and clear night.",
        "Set the Thermostat to fan only.",
    ];

    for reply in replies {
        let out = engine
            .synthesize(reply, None, 1.0)
            .unwrap_or_else(|e| panic!("synthesis failed for {reply:?}: {e}"));
        let samples = &out.samples;
        assert!(!samples.is_empty(), "empty audio synthesized for {reply:?}");
        assert!(
            samples.iter().all(|s| s.is_finite()),
            "non-finite sample in audio for {reply:?}"
        );

        let duration_s = (samples.len() as f64) / sr;
        let peak = samples.iter().fold(0.0f32, |acc, &s| acc.max(s.abs()));
        let sum_sq: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
        let rms = (sum_sq / (samples.len() as f64)).sqrt();

        eprintln!(
            "[tts-confirm] {reply:?} => duration={duration_s:.2}s peak={peak:.3} rms={rms:.4}"
        );

        assert!(
            (0.5..=8.0).contains(&duration_s),
            "unexpected duration {duration_s:.2}s for {reply:?}"
        );
        assert!(
            peak <= 1.001,
            "peak amplitude {peak:.3} exceeded [-1, 1] for {reply:?}"
        );
        assert!(
            rms > 0.01,
            "synthesized audio looks silent (rms={rms:.5}) for {reply:?}"
        );
    }
}
