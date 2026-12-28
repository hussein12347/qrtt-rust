//! Persistent JSON-lines worker, the Rust replacement for
//! app/src-tauri/python/local_word_timing_segmenter.py --worker.
//!
//! Protocol (see NEXT_STAGE_6.md):
//!   stdin  : {"cmd":"shutdown"} or {"audio_path":..., "fast":bool, "qiraat":"hafs"}
//!   stdout : one JSON line per job (the result object) or {"error","details"}
//!   stderr : "STATUS:{json}" lines with step/stage/message/progress/...

use std::io::{BufRead, Write};

use serde_json::{json, Map, Value};

use crate::audio;
use crate::matching;
use crate::np;
use crate::vad;

pub struct Engine {
    silero: crate::vad::Silero,
    ctc: crate::transcriber::Ctc,
    verses: Map<String, Value>,
    det: matching::detector::SurahDetector,
    data_dir: String,
}

fn status(out: &mut impl Write, step: &str, stage: &str, message: &str, progress: Option<i64>) {
    let mut payload = Map::new();
    payload.insert("step".into(), json!(step));
    payload.insert("stage".into(), json!(stage));
    payload.insert("message".into(), json!(message));
    if let Some(p) = progress {
        payload.insert("progress".into(), json!(p));
    }
    let _ = writeln!(out, "STATUS:{}", Value::Object(payload));
    let _ = out.flush();
}

/// Python's round(x, 3) then clamp, used by normalize_word_boundaries.
fn normalize_words(words: &[Value], duration: f64) -> Vec<Value> {
    if words.is_empty() {
        return Vec::new();
    }
    let mut starts: Vec<f64> = Vec::with_capacity(words.len());
    let mut prev = 0.0f64;
    for (i, w) in words.iter().enumerate() {
        let raw = if i == 0 { 0.0 } else { w.get("start").and_then(|v| v.as_f64()).unwrap_or(0.0) };
        let s = prev.max(duration.min(raw));
        starts.push(s);
        prev = s;
    }
    let mut out = Vec::with_capacity(words.len());
    for (i, w) in words.iter().enumerate() {
        let start = starts[i];
        let end = if i + 1 < words.len() { starts[i + 1] } else { duration };
        let mut m = match w.as_object() {
            Some(o) => o.clone(),
            None => Map::new(),
        };
        m.insert("start".into(), json!(np::round_dec(start, 3)));
        m.insert("end".into(), json!(np::round_dec(start.max(end), 3)));
        out.push(Value::Object(m));
    }
    out
}

impl Engine {
    pub fn new(data_dir: &str) -> Result<Self, String> {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(4);
        let env = ort::environment::init().build().map_err(|e| format!("ort env: {e}"))?;
        let silero = crate::vad::Silero::new(&format!("{data_dir}/onnx/silero_vad_half.onnx"), threads, &env)?;
        let ctc = crate::transcriber::Ctc::new(
            &format!("{data_dir}/onnx/zipformer_p_arabic_v3.int8.onnx"),
            &format!("{data_dir}/onnx/tokens.txt"),
            2,
            &env,
        )?;
        let verses = matching::reference::load_verses(&format!("{data_dir}/ordered_quran_phonemes.json"));
        let mut ps = matching::detector::PhoneticSearch::new();
        ps.load(&format!("{data_dir}/ref_norm_ph.txt"), &format!("{data_dir}/ph_index.npy"))
            .map_err(|e| format!("phonetic index: {e}"))?;
        let det = matching::detector::SurahDetector::new(ps);
        Ok(Self { silero, ctc, verses, det, data_dir: data_dir.to_string() })
    }

    fn run_job(&mut self, audio_path: &str, qiraat: &str, err: &mut impl Write) -> Result<Value, String> {
        if !std::path::Path::new(audio_path).exists() {
            return Err(format!("Audio file not found: {audio_path}"));
        }
        let p = vad::Params::default();
        status(err, "preparing", "vad", "Decoding audio...", Some(10));
        let audio = audio::load_audio_file_with(audio_path, p.clip_audio_peaks, "miniaudio")?;
        let dur = audio.len() as f64 / vad::SR as f64;

        let res = vad::detect(&audio, &p, &mut self.silero)?;
        status(err, "segmenting", "vad", "Speech detected", Some(15));

        let fb = crate::transcriber::compute(&audio);
        let total_fb = fb.len() / crate::transcriber::NUM_BINS;
        let mut all_results: Vec<crate::transcriber::SegResult> = Vec::new();
        let n_segs = res.segments.len().max(1);
        for (seg_i, seg) in res.segments.iter().enumerate() {
            let s_fb = ((seg.padded_start * 100.0).round().max(0.0)) as usize;
            let e_fb = (((seg.padded_end * 100.0).round()) as usize).min(total_fb);
            let feats = if e_fb > s_fb {
                fb[s_fb * crate::transcriber::NUM_BINS..e_fb * crate::transcriber::NUM_BINS].to_vec()
            } else {
                vec![]
            };
            let r = self.ctc.transcribe(&feats, true)?;
            all_results.push(r);
            let pct = 15.0 + ((seg_i + 1) as f64 / n_segs as f64) * 60.0;
            status(
                err,
                "transcribing",
                "transcribing",
                &format!("Transcribing {:.0}%", ((seg_i + 1) as f64 / n_segs as f64) * 100.0),
                Some(pct.round() as i64),
            );
        }

        let mut asm = crate::config::assemble(dur, &res.segments, &all_results);
        let _rec = crate::transcriber::recover(&audio, dur, &mut asm.phonemes, &mut asm.logprobs, asm.vocab, &mut self.ctc);
        status(err, "transcribing", "recovering", "Recovered speech", Some(78));

        let map = self.ctc.token_to_id();
        let b_id: i32 = crate::config::BLANK_ID as i32;
        let token_ids: Vec<i32> = asm
            .phonemes
            .iter()
            .map(|p| *map.get(&p.phoneme).unwrap_or(&b_id))
            .collect();
        let peaks: Vec<i32> = asm.phonemes.iter().map(|p| p.peak_frame as i32).collect();
        status(err, "matching", "aligning", "Aligning word timings (CTC)...", Some(79));
        let core = crate::aligner::ctc_aligner::align_core(
            &asm.logprobs,
            asm.vocab,
            asm.total_frames,
            &token_ids,
            b_id,
            4.0,
            &peaks,
        );
        let pauses: Vec<(f64, f64)> = res.pauses.iter().map(|q| (q.start, q.end)).collect();
        let names: Vec<String> = asm.phonemes.iter().map(|p| p.phoneme.clone()).collect();
        let mut pl = crate::aligner::ctc_aligner::run_pipeline(
            &core.raw_starts,
            &core.raw_ends,
            &core.peak_frames,
            &core.peak_conf,
            &names,
            &audio,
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
        for (k, t) in pl.tokens.iter_mut().enumerate() {
            if let Some(p) = asm.phonemes.get(k) {
                t["raw_start"] = json!(np::round_dec(p.start, 3));
                t["raw_end"] = json!(np::round_dec(p.end, 3));
                t["is_recovered"] = json!(p.is_recovered);
            }
        }
        status(err, "matching", "aligning", "Word timings aligned", Some(88));

        let mut held_starts = matching::matcher::HeldMap::new();
        let mut held_ends = matching::matcher::HeldMap::new();
        let mut mtoks: Vec<matching::matcher::Tok> = Vec::new();
        for t in pl.tokens.iter() {
            let pf = t["peak_frame"].as_i64();
            let ph = t["phoneme"].as_str().unwrap_or("").to_string();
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
        let ref1 = matching::reference::SurahReferenceData::new(1, &self.verses);
        let cfg = matching::matcher::MatchConfig::default();
        status(err, "matching", "matching", "Matching verses", Some(89));
        let (segs, _sections) = matching::pipeline::match_segments_full(
            &mtoks,
            &audio,
            &held_starts,
            &held_ends,
            &self.verses,
            &self.det,
            &ref1,
            &cfg,
            None,
            None,
            &asm.logprobs,
            asm.vocab,
            &map,
            b_id,
            6.375,
        );
        let mut segs = if qiraat.trim().to_lowercase() != "hafs" {
            matching::qiraat::apply(&segs, qiraat, &self.data_dir)?
        } else {
            segs
        };
        crate::dephonemizer::populate_letter_timings(&mut segs, &self.verses);
        status(err, "building", "matching", "Formatting word timestamps...", Some(96));

        status(err, "building", "exporting", "Building subtitle timeline...", Some(92));

        // QuranCaption timeline with the sidecar's overlap clamp and re-index.
        let mut timeline = match crate::models::qurancaption_segments(&segs, 0.0) {
            Value::Array(a) => a,
            _ => Vec::new(),
        };
        timeline.sort_by(|a, b| {
            let ta = a.get("time_from").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let tb = b.get("time_from").and_then(|v| v.as_f64()).unwrap_or(0.0);
            ta.partial_cmp(&tb).unwrap_or(std::cmp::Ordering::Equal)
        });
        for i in 0..timeline.len().saturating_sub(1) {
            let next_from = timeline[i + 1].get("time_from").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let cur_to = timeline[i].get("time_to").and_then(|v| v.as_f64()).unwrap_or(0.0);
            if cur_to > next_from {
                if let Some(o) = timeline[i].as_object_mut() {
                    o.insert("time_to".into(), json!(next_from));
                }
                let from = timeline[i].get("time_from").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let d = 0.0f64.max(np::round_dec(next_from - from, 3));
                let words = timeline[i]
                    .get("words")
                    .and_then(|v| v.as_array())
                    .cloned()
                    .unwrap_or_default();
                if !words.is_empty() {
                    let norm = normalize_words(&words, d);
                    if let Some(o) = timeline[i].as_object_mut() {
                        o.insert("words".into(), Value::Array(norm));
                    }
                }
            }
        }
        for (i, s) in timeline.iter_mut().enumerate() {
            if let Some(o) = s.as_object_mut() {
                o.insert("segment".into(), json!(i + 1));
            }
        }

        // Surah blocks: each ayah dict plus surah/surah_number, grouped in first-seen order.
        let mut order: Vec<i64> = Vec::new();
        let mut by_surah: std::collections::HashMap<i64, Vec<Value>> = std::collections::HashMap::new();
        for seg in segs.iter() {
            let s_num = seg.get("surah_number").and_then(|v| v.as_i64()).unwrap_or(1);
            let mut d = match crate::models::segment_dict(seg) {
                Value::Object(o) => o,
                _ => Map::new(),
            };
            d.insert("surah".into(), json!(s_num));
            d.insert("surah_number".into(), json!(s_num));
            if !by_surah.contains_key(&s_num) {
                order.push(s_num);
            }
            by_surah.entry(s_num).or_default().push(Value::Object(d));
        }
        let first_intro = segs
            .first()
            .and_then(|s| s.get("intro"))
            .filter(|v| !v.is_null())
            .cloned();
        let mut surahs: Vec<Value> = Vec::new();
        for s_num in order.iter() {
            let mut intro: Option<Value> = None;
            for seg in segs.iter() {
                let k = seg.get("surah_number").and_then(|v| v.as_i64()).unwrap_or(1);
                if k == *s_num {
                    if let Some(i) = seg.get("intro").filter(|v| !v.is_null()) {
                        intro = Some(i.clone());
                        break;
                    }
                }
            }
            if intro.is_none() {
                intro = first_intro.clone();
            }
            let mut entry = Map::new();
            entry.insert("surah".into(), json!(s_num));
            entry.insert("surah_number".into(), json!(s_num));
            entry.insert(
                "ayahs".into(),
                Value::Array(by_surah.get(s_num).cloned().unwrap_or_default()),
            );
            if let Some(i) = intro {
                entry.insert("intro".into(), i);
            }
            surahs.push(Value::Object(entry));
        }

        status(err, "building", "completed", "Segmentation complete", Some(100));
        let total = if surahs.is_empty() { 1 } else { surahs.len() };
        Ok(json!({
            "total_surahs": total,
            "surahs": surahs,
            "segments": Value::Array(timeline),
        }))
    }
}

pub fn run(fast: bool, data_dir: &str) -> i32 {
    let _ = fast;
    let mut err = std::io::stderr();
    status(&mut err, "loading", "loading", "Loading models...", Some(5));
    let mut engine = match Engine::new(data_dir) {
        Ok(e) => e,
        Err(e) => {
            status(&mut err, "error", "error", &format!("engine init failed: {e}"), None);
            return 1;
        }
    };
    status(&mut err, "loading", "loading", "Loading Zipformer & Quran lexicon...", Some(8));
    status(&mut err, "ready", "loading", "Alignment engine warm and ready", Some(10));

    let idle_timeout_s: u64 = std::env::var("QC_WORKER_IDLE_TIMEOUT_S")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(900);

    // Reader thread + timeout receive, so an idle worker exits like the Python one.
    let (tx, rx) = std::sync::mpsc::channel::<Option<String>>();
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        loop {
            let mut line = String::new();
            match stdin.lock().read_line(&mut line) {
                Ok(0) => {
                    let _ = tx.send(None);
                    break;
                }
                Ok(_) => {
                    if tx.send(Some(line)).is_err() {
                        break;
                    }
                }
                Err(_) => {
                    let _ = tx.send(None);
                    break;
                }
            }
        }
    });

    let mut out = std::io::stdout();
    loop {
        let line = match rx.recv_timeout(std::time::Duration::from_secs(idle_timeout_s)) {
            Ok(Some(l)) => l,
            Ok(None) => break,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => break,
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let _ = writeln!(out, "{}", json!({"error": format!("Invalid worker request: {e}")}));
                let _ = out.flush();
                continue;
            }
        };
        if req.get("cmd").and_then(|v| v.as_str()) == Some("shutdown") {
            break;
        }
        let audio_path = req.get("audio_path").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let job_qiraat = req
            .get("qiraat")
            .and_then(|v| v.as_str())
            .unwrap_or("hafs")
            .to_string();
        match engine.run_job(&audio_path, &job_qiraat, &mut err) {
            Ok(res) => {
                let _ = writeln!(out, "{res}");
                let _ = out.flush();
            }
            Err(e) => {
                let _ = writeln!(out, "{}", json!({"error": e, "details": ""}));
                let _ = out.flush();
            }
        }
    }
    0
}
