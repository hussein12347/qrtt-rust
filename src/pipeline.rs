//! Pipeline orchestration, ported from src/__init__.py.
//!
//! Audio -> VAD -> fbank -> streaming CTC -> timeline assembly -> speech recovery
//! -> CTC alignment -> word matching -> qiraat mapping -> artifact export.

use crate::aligner::ctc_aligner;
#[cfg(not(target_arch = "wasm32"))]
use crate::audio;
#[cfg(target_arch = "wasm32")]
use crate::audio_wasm as audio;
use crate::config;
use crate::dephonemizer;
use crate::matching;
use crate::models;
use crate::np;
use crate::transcriber;
use crate::vad;

pub struct Config {
    pub audio_path: String,
    pub pcm_in: String,
    pub data_dir: String,
    pub export_dir: String,
    pub model: String,
    pub zip_model: String,
    pub tokens_path: String,
    pub decoder: String,
    pub blank_penalty: f32,
    pub qiraat: String,
    pub progress: bool,
    pub enable_letters: bool,
}

fn emit_progress(v: serde_json::Value) {
    println!("{v}");
}

/// The ORT environment is process-wide and can only be created once, so embedders
/// that call the pipeline more than once (the worker, the C API) reuse this one.
pub fn ort_env() -> Result<&'static ort::environment::Environment, String> {
    static ENV: std::sync::OnceLock<ort::environment::Environment> = std::sync::OnceLock::new();
    if let Some(e) = ENV.get() {
        return Ok(e);
    }
    let e = ort::environment::init().build().map_err(|x| format!("ort env: {x}"))?;
    Ok(ENV.get_or_init(|| e))
}

/// Reads the input audio (a file, or raw f32 PCM when `pcm_in` is set).
pub fn load_audio(cfg: &Config) -> Result<Vec<f32>, String> {
    let p = vad::Params::default();
    if !cfg.pcm_in.is_empty() {
        let raw = std::fs::read(&cfg.pcm_in).map_err(|e| format!("pcm-in: {e}"))?;
        Ok(raw
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect::<Vec<f32>>())
    } else {
        audio::load_audio_file_with(&cfg.audio_path, p.clip_audio_peaks, &cfg.decoder)
            .map_err(|e| format!("audio error: {e}"))
    }
}

/// Runs the pipeline on one audio file and writes the JSON artifacts to `export_dir`.
pub fn run(cfg: &Config) -> Result<(), String> {
    let audio = load_audio(cfg)?;
    let arts = run_audio(&audio, cfg)?;
    let files = models::write_all(&cfg.export_dir, &arts)?;
    println!("export -> {} ({} artifacts)", cfg.export_dir, files.len());
    Ok(())
}

/// Runs the pipeline on 16 kHz mono f32 samples and returns the artifacts in memory,
/// as `(file name, document)` pairs. This is the entry point embedders use.
pub fn run_audio(audio: &[f32], cfg: &Config) -> Result<Vec<(String, serde_json::Value)>, String> {
    let p = vad::Params::default();

    let dur = audio.len() as f64 / vad::SR as f64;

    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(4);
    let env = ort_env()?;
    let mut sess = vad::Silero::new(&cfg.model, threads, env).map_err(|e| format!("model error: {e}"))?;
    let t_vad = std::time::Instant::now();
    let res = vad::detect(audio, &p, &mut sess).map_err(|e| format!("vad error: {e}"))?;
    if cfg.progress {
        emit_progress(serde_json::json!({"stage": "vad", "elapsed": np::round_dec(t_vad.elapsed().as_secs_f64(), 2)}));
    }

    // fbank and streaming transcription, one pass per VAD segment.
    let fb = transcriber::compute(audio);
    let total_fb = fb.len() / transcriber::NUM_BINS;
    let ctc_threads = std::env::var("ONNX_NUM_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);
    let mut c = transcriber::Ctc::new(&cfg.zip_model, &cfg.tokens_path, ctc_threads, env)
        .map_err(|e| format!("ctc model: {e}"))?;
    let mut all_results: Vec<transcriber::SegResult> = Vec::new();
    let asr_start = std::time::Instant::now();
    let mut last_prog = asr_start;
    let n_segs_all = res.segments.len().max(1);
    for (seg_i, seg) in res.segments.iter().enumerate() {
        let s_fb = (seg.padded_start * 100.0).round_ties_even().max(0.0) as usize;
        let e_fb = ((seg.padded_end * 100.0).round_ties_even().max(0.0) as usize).min(total_fb);
        let feats = if e_fb > s_fb {
            fb[s_fb * transcriber::NUM_BINS..e_fb * transcriber::NUM_BINS].to_vec()
        } else {
            vec![]
        };
        let r = c.transcribe(&feats, true).map_err(|e| format!("ctc: {e}"))?;
        all_results.push(r);
        if cfg.progress {
            let now = std::time::Instant::now();
            let pct = (((seg_i + 1) as f64 / n_segs_all as f64) * 100.0).min(100.0);
            let elp = now.duration_since(asr_start).as_secs_f64().max(0.001);
            let spd = seg.padded_end / elp;
            if now.duration_since(last_prog).as_secs_f64() >= 0.25 || pct >= 100.0 {
                last_prog = now;
                emit_progress(serde_json::json!({
                    "stage": "transcribing",
                    "percent": np::round_dec(pct, 1),
                    "elapsed": np::round_dec(elp, 1),
                    "speed_x": np::round_dec(spd, 1),
                }));
            }
        }
    }

    // Global timeline, then the speech-recovery pass over untranscribed gaps.
    let mut asm = config::assemble(dur, &res.segments, &all_results);
    let raw_phonemes = asm.phonemes.clone();
    let t_rec = std::time::Instant::now();
    let rec = transcriber::recover(audio, dur, &mut asm.phonemes, &mut asm.logprobs, asm.vocab, &mut c);
    let rec_time_s = t_rec.elapsed().as_secs_f64();

    // CTC alignment of the (recovered) phoneme timeline.
    let map = c.token_to_id();
    let b_id: i32 = config::BLANK_ID as i32;
    let token_ids: Vec<i32> = asm
        .phonemes
        .iter()
        .map(|p| *map.get(&p.phoneme).unwrap_or(&b_id))
        .collect();
    let peaks: Vec<i32> = asm.phonemes.iter().map(|p| p.peak_frame as i32).collect();
    if cfg.progress {
        emit_progress(serde_json::json!({"stage": "aligning", "percent": 0.0, "message": "Aligning word timings (CTC)..."}));
    }
    let t_align = std::time::Instant::now();
    let core = ctc_aligner::align_core(
        &asm.logprobs,
        asm.vocab,
        asm.total_frames,
        &token_ids,
        b_id,
        cfg.blank_penalty,
        &peaks,
    );
    let pauses: Vec<(f64, f64)> = res.pauses.iter().map(|q| (q.start, q.end)).collect();
    let names: Vec<String> = asm.phonemes.iter().map(|p| p.phoneme.clone()).collect();
    let mut pl = ctc_aligner::run_pipeline(
        &core.raw_starts,
        &core.raw_ends,
        &core.peak_frames,
        &core.peak_conf,
        &names,
        audio,
        &pauses,
        asm.total_frames,
        &asm.logprobs,
        asm.vocab,
        &token_ids,
        &map,
        b_id,
        6.375,
        0.04,
        dur,
    );
    if cfg.progress {
        emit_progress(serde_json::json!({"stage": "aligning", "percent": 100.0, "elapsed": np::round_dec(t_align.elapsed().as_secs_f64(), 2)}));
    }
    for (k, t) in pl.tokens.iter_mut().enumerate() {
        if let Some(p) = asm.phonemes.get(k) {
            t["raw_start"] = serde_json::json!(np::round_dec(p.start, 3));
            t["raw_end"] = serde_json::json!(np::round_dec(p.end, 3));
            t["is_recovered"] = serde_json::json!(p.is_recovered);
        }
    }

    // Word matching against the surah reference data, then qiraat mapping.
    let verses = matching::reference::load_verses(&format!("{}/ordered_quran_phonemes.json", cfg.data_dir));
    let mut held_starts = matching::matcher::HeldMap::new();
    let mut held_ends = matching::matcher::HeldMap::new();
    let mut mtoks: Vec<matching::matcher::Tok> = Vec::new();
    for t in pl.tokens.iter() {
        let pf = t["peak_frame"].as_i64();
        let ph = t["phoneme"].as_str().unwrap_or_default().to_string();
        if let Some(b) = t["baseline_start"].as_f64() {
            held_starts.insert((pf, ph.clone()), b);
        }
        if let Some(b) = t["baseline_end"].as_f64() {
            held_ends.insert((pf, ph.clone()), b);
        }
        mtoks.push(matching::matcher::Tok {
            phoneme: ph,
            start: t["start"].as_f64().unwrap_or(0.0),
            end: t["end"].as_f64().unwrap_or(0.0),
            confidence: t["confidence"].as_f64().unwrap_or(0.0),
            peak_frame: pf,
            peak_timestamp: t["peak_timestamp"].as_f64(),
            raw_start: t["raw_start"].as_f64(),
            raw_end: t["raw_end"].as_f64(),
            is_recovered: t["is_recovered"].as_bool().unwrap_or(false),
        });
    }
    let mut ps = matching::detector::PhoneticSearch::new();
    ps.load(
        &format!("{}/ref_norm_ph.txt", cfg.data_dir),
        &format!("{}/ph_index.npy", cfg.data_dir),
    )
    .map_err(|e| format!("phonetic index: {e}"))?;
    let det = matching::detector::SurahDetector::new(ps);
    let ref1 = matching::reference::SurahReferenceData::new(1, &verses);
    let mcfg = matching::matcher::MatchConfig::default();
    if cfg.progress {
        emit_progress(serde_json::json!({"stage": "matching", "percent": 0.0, "message": "Matching verses"}));
    }
    let t_match = std::time::Instant::now();
    let (segs, _sections) = matching::pipeline::match_segments_full(
        &mtoks,
        audio,
        &held_starts,
        &held_ends,
        &verses,
        &det,
        &ref1,
        &mcfg,
        None,
        None,
        &asm.logprobs,
        asm.vocab,
        &map,
        b_id,
        6.375,
    );
    if cfg.progress {
        emit_progress(serde_json::json!({"stage": "matching", "percent": 100.0, "elapsed": np::round_dec(t_match.elapsed().as_secs_f64(), 2)}));
    }
    let mut segs = matching::qiraat::apply(&segs, &cfg.qiraat, &cfg.data_dir)
        .map_err(|e| format!("qiraat error: {e}"))?;

    if cfg.enable_letters {
        dephonemizer::populate_letter_timings(&mut segs, &verses);
    }

    models::build_all(
        dur,
        &raw_phonemes,
        &res.pauses,
        &rec,
        rec_time_s,
        &pl.tokens,
        &segs,
        &cfg.qiraat,
        Some(&verses),
    )
}
