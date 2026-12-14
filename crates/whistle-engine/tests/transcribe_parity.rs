//! End-to-end Whistle transcription parity tests against `tests/fixtures/golden.json`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use whistle_engine::{Language, TranscribeOptions, WhistleError, WhistleModel};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crate lives under <repo>/crates/whistle-engine")
        .to_path_buf()
}

/// Minimal 16-bit PCM mono WAV reader (parses RIFF/WAVE chunks cleanly).
fn read_wav_f32(path: &Path) -> Vec<f32> {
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
            let mut out = Vec::with_capacity(chunk_size / 2);
            for chunk in pcm_bytes.chunks_exact(2) {
                let s = i16::from_le_bytes([chunk[0], chunk[1]]);
                out.push(f32::from(s) / 32768.0);
            }
            return out;
        }
        pos += chunk_size + (chunk_size & 1);
    }
    panic!("no data chunk found in {}", path.display());
}

#[test]
#[allow(clippy::too_many_lines)]
fn transcribe_golden_parity() {
    let root = repo_root();
    let model_path = root.join("models/whistle.cact");
    if !model_path.is_file() {
        eprintln!("skipping: {} not present", model_path.display());
        return;
    }

    let model = WhistleModel::from_file(&model_path).expect("load whistle.cact");
    let mut ws = model.new_workspace();

    // 1. Silence gate short-circuit
    let silence_pcm = read_wav_f32(&root.join("tests/fixtures/silence.wav"));
    let t0 = Instant::now();
    let silence_res = model
        .transcribe(&silence_pcm, &TranscribeOptions::default(), &mut ws)
        .expect("transcribe silence");
    let silence_ms = t0.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "[transcribe] silence: text={:?} ({silence_ms:.2} ms)",
        silence_res.text
    );
    assert_eq!(silence_res.text, "");
    assert_eq!(silence_res.tokens, Vec::<u32>::new());

    // 2. jfk_short.wav: auto-detect, forced en, forced pl, keywords
    let jfk_short_pcm = read_wav_f32(&root.join("tests/fixtures/jfk_short.wav"));
    let expected_short = "And so my fellow Americans.";

    let t0 = Instant::now();
    let short_auto = model
        .transcribe(&jfk_short_pcm, &TranscribeOptions::default(), &mut ws)
        .expect("transcribe jfk_short auto");
    let short_ms = t0.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "[transcribe] jfk_short (auto): lang={} text={:?} ({short_ms:.1} ms)",
        short_auto.language, short_auto.text
    );
    assert_eq!(short_auto.language, Language::En);
    assert_eq!(short_auto.text, expected_short);

    let short_en = model
        .transcribe(
            &jfk_short_pcm,
            &TranscribeOptions {
                language: Some(Language::En),
                ..TranscribeOptions::default()
            },
            &mut ws,
        )
        .expect("transcribe jfk_short forced en");
    assert_eq!(short_en.language, Language::En);
    assert_eq!(short_en.text, expected_short);

    let short_pl = model
        .transcribe(
            &jfk_short_pcm,
            &TranscribeOptions {
                language: Some(Language::Pl),
                ..TranscribeOptions::default()
            },
            &mut ws,
        )
        .expect("transcribe jfk_short forced pl");
    eprintln!(
        "[transcribe] jfk_short (forced pl): lang={} text={:?}",
        short_pl.language, short_pl.text
    );
    assert_eq!(short_pl.language, Language::Pl);
    assert_eq!(short_pl.text, expected_short);

    let kw_americans = Arc::new(model.compile_keywords(&["Americans".to_owned()]));
    assert!(!kw_americans.is_empty());
    let short_kw = model
        .transcribe(
            &jfk_short_pcm,
            &TranscribeOptions {
                keywords: Some(kw_americans),
                ..TranscribeOptions::default()
            },
            &mut ws,
        )
        .expect("transcribe jfk_short keywords");
    assert_eq!(short_kw.language, Language::En);
    assert_eq!(short_kw.text, expected_short);

    // 3. jfk.wav: auto-detect, forced en, forced pl, keywords
    let jfk_pcm = read_wav_f32(&root.join("tests/fixtures/jfk.wav"));
    let expected_jfk = "And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.";

    let t0 = Instant::now();
    let jfk_auto = model
        .transcribe(&jfk_pcm, &TranscribeOptions::default(), &mut ws)
        .expect("transcribe jfk auto");
    let jfk_ms = t0.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "[transcribe] jfk (auto): lang={} text={:?} ({jfk_ms:.1} ms)",
        jfk_auto.language, jfk_auto.text
    );
    assert_eq!(jfk_auto.language, Language::En);
    assert_eq!(jfk_auto.text, expected_jfk);

    let jfk_en = model
        .transcribe(
            &jfk_pcm,
            &TranscribeOptions {
                language: Some(Language::En),
                ..TranscribeOptions::default()
            },
            &mut ws,
        )
        .expect("transcribe jfk forced en");
    assert_eq!(jfk_en.language, Language::En);
    assert_eq!(jfk_en.text, expected_jfk);

    let jfk_pl = model
        .transcribe(
            &jfk_pcm,
            &TranscribeOptions {
                language: Some(Language::Pl),
                ..TranscribeOptions::default()
            },
            &mut ws,
        )
        .expect("transcribe jfk forced pl");
    eprintln!(
        "[transcribe] jfk (forced pl): lang={} text={:?}",
        jfk_pl.language, jfk_pl.text
    );
    assert_eq!(jfk_pl.language, Language::Pl);
    assert_ne!(jfk_pl.text.trim(), "");

    let kw_jfk =
        Arc::new(model.compile_keywords(&["fellow Americans".to_owned(), "country".to_owned()]));
    assert!(!kw_jfk.is_empty());
    let jfk_kw = model
        .transcribe(
            &jfk_pcm,
            &TranscribeOptions {
                keywords: Some(kw_jfk),
                ..TranscribeOptions::default()
            },
            &mut ws,
        )
        .expect("transcribe jfk keywords");
    eprintln!(
        "[transcribe] jfk (keywords): lang={} text={:?}",
        jfk_kw.language, jfk_kw.text
    );
    assert_eq!(jfk_kw.language, Language::En);
    assert_eq!(
        normalize_words(&jfk_kw.text),
        normalize_words(expected_jfk),
        "jfk keyword transcript words must match golden (got {:?})",
        jfk_kw.text
    );
}

fn normalize_words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect()
}

#[test]
fn transcribe_dynamic_depth_ladder() {
    let root = repo_root();
    let model_path = root.join("models/whistle.cact");
    if !model_path.is_file() {
        eprintln!("skipping: {} not present", model_path.display());
        return;
    }

    let model = WhistleModel::from_file(&model_path).expect("load whistle.cact");
    let mut ws = model.new_workspace();
    let jfk_short_pcm = read_wav_f32(&root.join("tests/fixtures/jfk_short.wav"));

    // Invalid depths rejected cleanly
    for bad in [0usize, 1, 9] {
        let err = model
            .transcribe(
                &jfk_short_pcm,
                &TranscribeOptions {
                    layers: bad,
                    ..TranscribeOptions::default()
                },
                &mut ws,
            )
            .expect_err("invalid depth must fail");
        assert!(matches!(err, WhistleError::InvalidLayerCount { .. }));
    }

    // Dynamic depths 6 and 4 produce valid non-empty English transcripts
    for depth in [6usize, 4] {
        let t0 = Instant::now();
        let res = model
            .transcribe(
                &jfk_short_pcm,
                &TranscribeOptions {
                    layers: depth,
                    ..TranscribeOptions::default()
                },
                &mut ws,
            )
            .expect("transcribe dynamic depth");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[transcribe] jfk_short (layers={depth}): lang={} text={:?} ({ms:.1} ms)",
            res.language, res.text
        );
        assert_eq!(res.language, Language::En);
        assert_ne!(res.text.trim(), "");
    }
}

#[test]
fn beam_search_serial_vs_parallel_bit_exact_parity() {
    let root = repo_root();
    let model_path = root.join("models/whistle.cact");
    if !model_path.is_file() {
        eprintln!("skipping: {} not present", model_path.display());
        return;
    }

    let model = WhistleModel::from_file(&model_path).expect("load whistle.cact");
    let pool_1t = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("build 1T rayon pool");
    let pool_5t = rayon::ThreadPoolBuilder::new()
        .num_threads(5)
        .build()
        .expect("build 5T rayon pool");

    let kw_jfk =
        Arc::new(model.compile_keywords(&["fellow Americans".to_owned(), "country".to_owned()]));

    let fixtures = [
        ("jfk_short.wav", None),
        ("jfk_short.wav", Some(Arc::clone(&kw_jfk))),
        ("jfk.wav", None),
        ("jfk.wav", Some(kw_jfk)),
    ];

    let mut ws_1t = model.new_workspace();
    let mut ws_5t = model.new_workspace();

    for (wav_name, keywords) in fixtures {
        let pcm = read_wav_f32(&root.join("tests/fixtures").join(wav_name));
        let opts = TranscribeOptions {
            keywords,
            ..TranscribeOptions::default()
        };

        let res_1t = pool_1t
            .install(|| model.transcribe(&pcm, &opts, &mut ws_1t))
            .expect("1T transcribe");
        let res_5t = pool_5t
            .install(|| model.transcribe(&pcm, &opts, &mut ws_5t))
            .expect("5T transcribe");

        assert_eq!(
            res_1t.language, res_5t.language,
            "language mismatch on {wav_name}"
        );
        assert_eq!(
            res_1t.tokens, res_5t.tokens,
            "token sequence mismatch on {wav_name}"
        );
        assert_eq!(res_1t.text, res_5t.text, "text mismatch on {wav_name}");
    }
}

fn resolve_whistle_model_path(root: &Path) -> Option<PathBuf> {
    let candidates = [
        std::env::var("QUICKWAH_STT_TEST_MODEL")
            .ok()
            .map(PathBuf::from),
        Some(root.join("models/whistle.cact")),
        Some(PathBuf::from(
            "/home/emerconn/workspace/gh/emerconn/quickwah/models/whistle.cact",
        )),
    ];
    candidates.into_iter().flatten().find(|p| p.is_file())
}

/// Word Error Rate (Levenshtein edit distance on normalized word tokens / reference word count).
fn word_error_rate(reference: &str, hypothesis: &str) -> f64 {
    let ref_words = normalize_words(reference);
    let hyp_words = normalize_words(hypothesis);
    if ref_words.is_empty() {
        return if hyp_words.is_empty() { 0.0 } else { 1.0 };
    }
    let m = ref_words.len();
    let n = hyp_words.len();
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];
    for i in 1..=m {
        curr[0] = i;
        for j in 1..=n {
            let cost = usize::from(ref_words[i - 1] != hyp_words[j - 1]);
            curr[j] = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    (prev[n] as f64) / (m as f64)
}

#[test]
fn smart_home_commands_wer_regression() {
    let root = repo_root();
    let Some(model_path) = resolve_whistle_model_path(&root) else {
        eprintln!("skipping: whistle.cact not present");
        return;
    };

    let fixtures_dir = root.join("tests/fixtures/stt_commands");
    let model = WhistleModel::from_file(&model_path).expect("load whistle.cact");
    let mut ws = model.new_workspace();

    // Curated smart-home voice command clips covering tricky pairs (`set`/`said`,
    // `thermostat`, `1 percent`/`one person`, and room names).
    let cases: &[(&str, &str)] = &[
        ("set_lights_red.wav", "Set all lights to red."),
        ("kitchen_lights_off.wav", "Turn off the kitchen lights."),
        ("thermostat_68.wav", "Set the thermostat to 68 degrees."),
        ("one_percent.wav", "Set all lights to 1 percent."),
        ("one_person.wav", "There is one person in the bedroom."),
        ("living_room_lights.wav", "Turn on the living room lights."),
    ];

    let opts = TranscribeOptions {
        language: Some(Language::En),
        ..TranscribeOptions::default()
    };

    let mut total_wer = 0.0f64;
    for &(fname, reference) in cases {
        let pcm = read_wav_f32(&fixtures_dir.join(fname));
        let res = model
            .transcribe(&pcm, &opts, &mut ws)
            .unwrap_or_else(|e| panic!("transcribe {fname} failed: {e}"));
        let wer = word_error_rate(reference, &res.text);
        eprintln!(
            "[stt-cmd] {fname:<24} wer={wer:.2} ref={reference:?} hyp={:?}",
            res.text
        );
        assert_eq!(res.language, Language::En);
        assert!(!res.text.trim().is_empty(), "empty transcript for {fname}");
        // Individual clip WER cap (allows minor digit/word spelling variance like "68" vs "sixty eight").
        assert!(
            wer <= 0.5,
            "WER regression on {fname}: wer={wer:.2} ref={reference:?} hyp={:?}",
            res.text
        );
        total_wer += wer;
    }

    let mean_wer = total_wer / (cases.len() as f64);
    eprintln!("[stt-cmd] mean_wer={mean_wer:.3}");
    assert!(
        mean_wer <= 0.25,
        "mean WER regression across smart-home commands: {mean_wer:.3}"
    );
}

#[test]
fn transcribe_pcm_with_trace_and_cact_info_parity() {
    let root = repo_root();
    let Some(model_path) = resolve_whistle_model_path(&root) else {
        eprintln!("skipping: whistle.cact not present");
        return;
    };
    let wav_path = root.join("tests/fixtures/stt_commands/kitchen_lights_off.wav");
    if !wav_path.is_file() {
        eprintln!("skipping: {} not present", wav_path.display());
        return;
    }

    let model = WhistleModel::from_file(&model_path).expect("load whistle.cact");
    let info = model.cact_info();
    assert_eq!(info.magic_tag, "0x05E12A84");
    assert_eq!(info.num_tensors, 681);
    assert!(info.file_bytes > 10_000_000);
    assert_eq!(info.mhc_lanes, 4);
    assert_eq!(info.hada_n, 512);
    assert_eq!(info.kv_bits, 8);
    assert_eq!(info.codebooks.cq2.len(), 4);
    assert_eq!(info.codebooks.cq3.len(), 8);
    assert_eq!(info.codebooks.cq4.len(), 16);
    let total_cat_tensors: usize = info.categories.iter().map(|c| c.tensor_count).sum();
    assert_eq!(total_cat_tensors, info.num_tensors);
    assert_eq!(
        info.categories.iter().map(|c| c.bytes).sum::<usize>(),
        info.tensor_payload_bytes
    );

    let kw = Arc::new(model.compile_keywords(&[
        "kitchen".to_owned(),
        "living room".to_owned(),
        "lights".to_owned(),
    ]));
    assert_eq!(kw.keyword_count(), 3);
    assert_eq!(
        kw.sample_keywords(2),
        vec!["kitchen".to_owned(), "living room".to_owned()]
    );

    let pcm = read_wav_f32(&wav_path);
    let opts = TranscribeOptions {
        language: Some(Language::En),
        layers: 8,
        keywords: Some(kw),
    };
    let mut ws = model.new_workspace();
    let plain = model.transcribe(&pcm, &opts, &mut ws).expect("plain");
    let (traced, trace) = model
        .transcribe_pcm_with_trace(&pcm, &opts, &mut ws)
        .expect("traced");

    assert_eq!(traced, plain);
    assert_eq!(trace.transcript, plain.text);
    assert_eq!(trace.language, "en");
    assert_eq!(trace.active_layers, vec![0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(trace.max_layers, 8);
    assert!(!trace.is_silence);
    assert!(trace.audio_duration_ms > 500.0);
    assert!(trace.total_ms > 0.0);
    assert!(trace.rtf > 0.0);
    assert_ne!(trace.waveform_peaks.len(), 0);
    assert!(trace.waveform_peaks.len() <= 240);
    assert_eq!(trace.mel_spectrogram.bins, 80);
    assert!(trace.mel_spectrogram.frames > 0);
    assert!(trace.mel_spectrogram.frames <= 180);
    assert!(trace.mel_spectrogram.encoder_frames_80ms > 0);
    assert_ne!(trace.beams.len(), 0);
    assert_eq!(trace.beams[0].text, plain.text);
    assert!(trace.beams[0].keyword_bonus > 0.0);
    assert_ne!(trace.keyword_hits.len(), 0);
    assert!(
        trace
            .keyword_hits
            .iter()
            .any(|h| h.keyword.to_lowercase().contains("kitchen"))
    );
}
