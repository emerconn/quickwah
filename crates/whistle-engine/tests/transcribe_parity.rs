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
