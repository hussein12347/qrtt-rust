//! The JSON artifacts `run.py --export-dir` writes (models.py PipelineResult.export_json).

use std::fs;
use serde_json::{json, Map, Value};
use crate::config::GlobalPhoneme;
use crate::models::segment_dict;
use crate::np;
use crate::transcriber::{RecoveryOut, ENERGY_THRESHOLD_DB, MIN_HOLE_DURATION_S};

fn r3(x: f64) -> f64 {
    np::round_dec(x, 3)
}

fn pause_dict(p: &crate::vad::Pause) -> Value {
    let cut = p.cut_point.unwrap_or((p.start + p.end) / 2.0);
    let mut d = Map::new();
    d.insert("start".into(), json!(r3(p.start)));
    d.insert("end".into(), json!(r3(p.end)));
    d.insert("duration".into(), json!(r3(p.duration)));
    d.insert("type".into(), json!(p.pause_type));
    d.insert("cut_point".into(), json!(r3(cut)));
    if let Some(e) = p.min_energy_db {
        d.insert("min_energy_db".into(), json!(np::round_dec(e, 1)));
    }
    Value::Object(d)
}

fn raw_token_dict(i: usize, p: &GlobalPhoneme) -> Value {
    let mut d = Map::new();
    d.insert("index".into(), json!(i));
    d.insert("phoneme".into(), json!(p.phoneme));
    d.insert("start".into(), json!(r3(p.start)));
    d.insert("end".into(), json!(r3(p.end)));
    d.insert("duration".into(), json!(r3(p.end - p.start)));
    d.insert("confidence".into(), json!(np::round_dec(p.confidence, 2)));
    d.insert("start_frame".into(), json!(p.start_frame));
    d.insert("end_frame".into(), json!(p.end_frame));
    d.insert("peak_frame".into(), json!(p.peak_frame));
    d.insert("peak_timestamp".into(), json!(r3(p.peak_timestamp)));
    if p.is_recovered {
        d.insert("is_recovered".into(), json!(true));
    }
    Value::Object(d)
}

fn aligned_token_dict(i: usize, t: &Value) -> Value {
    let start = t["start"].as_f64().unwrap_or(0.0);
    let end = t["end"].as_f64().unwrap_or(0.0);
    let mut d = Map::new();
    d.insert("index".into(), json!(i));
    d.insert("phoneme".into(), t["phoneme"].clone());
    d.insert("start_seconds".into(), json!(r3(start)));
    d.insert("end_seconds".into(), json!(r3(end)));
    d.insert("duration_seconds".into(), json!(r3(end - start)));
    d.insert("confidence".into(), t["confidence"].clone());
    d.insert("is_recovered".into(), json!(t["is_recovered"].as_bool().unwrap_or(false)));
    if let Some(f) = t["start_frame"].as_i64() {
        d.insert("start_frame".into(), json!(f));
    }
    if let Some(f) = t["end_frame"].as_i64() {
        d.insert("end_frame".into(), json!(f));
    }
    if let Some(v) = t["raw_start"].as_f64() {
        d.insert("raw_start".into(), json!(r3(v)));
    }
    if let Some(v) = t["raw_end"].as_f64() {
        d.insert("raw_end".into(), json!(r3(v)));
        d.insert("held_ms".into(), json!(np::round_dec((end - v).max(0.0) * 1000.0, 1)));
    }
    Value::Object(d)
}

fn merge_block_intros(intros: &[Value]) -> Option<Value> {
    if intros.is_empty() {
        return None;
    }
    if intros.len() == 1 {
        return Some(intros[0].clone());
    }
    let mut merged_words: Vec<Value> = Vec::new();
    let mut starts: Vec<f64> = Vec::new();
    let mut ends: Vec<f64> = Vec::new();
    for intro in intros {
        if let Some(arr) = intro.get("words").and_then(|v| v.as_array()) {
            merged_words.extend(arr.iter().cloned());
        }
        if let Some(s) = intro.get("start").and_then(|v| v.as_f64()) {
            starts.push(s);
        }
        if let Some(e) = intro.get("end").and_then(|v| v.as_f64()) {
            ends.push(e);
        }
    }
    merged_words.sort_by(|a, b| {
        let sa = a.get("start").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let sb = b.get("start").and_then(|v| v.as_f64()).unwrap_or(0.0);
        sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut m = Map::new();
    m.insert("words".into(), Value::Array(merged_words));
    if let Some(min_s) = starts.iter().cloned().reduce(f64::min) {
        m.insert("start".into(), json!(min_s));
    }
    if let Some(max_e) = ends.iter().cloned().reduce(f64::max) {
        m.insert("end".into(), json!(max_e));
    }
    Some(Value::Object(m))
}

pub fn output_dict(segments: &[Value]) -> Value {
    let mut blocks: Vec<(i64, Vec<Value>, Vec<Value>)> = Vec::new();
    for seg in segments {
        let k = seg.get("surah_number").and_then(|v| v.as_i64()).unwrap_or(1);
        let intro = seg.get("intro").filter(|v| !v.is_null()).cloned();
        match blocks.last_mut() {
            Some(last) if last.0 == k => {
                last.1.push(segment_dict(seg));
                if let Some(i) = intro {
                    last.2.push(i);
                }
            }
            _ => {
                let intros = intro.into_iter().collect();
                blocks.push((k, vec![segment_dict(seg)], intros));
            }
        }
    }
    let surahs: Vec<Value> = blocks
        .iter()
        .map(|(k, ayahs, intros)| {
            let mut m = Map::new();
            m.insert("surah".into(), json!(k));
            if let Some(i) = merge_block_intros(intros) {
                m.insert("intro".into(), i);
            }
            m.insert("ayahs".into(), Value::Array(ayahs.clone()));
            Value::Object(m)
        })
        .collect();
    json!({ "total_surahs": surahs.len(), "surahs": surahs })
}

pub fn build_all(
    dur: f64,
    raw: &[GlobalPhoneme],
    pauses: &[crate::vad::Pause],
    rec: &RecoveryOut,
    rec_time_s: f64,
    tokens: &[Value],
    segments: &[Value],
    qiraat: &str,
    verses: &Map<String, Value>,
) -> Result<Vec<(String, Value)>, String> {
    let dur3 = r3(dur);
    let mut out: Vec<(String, Value)> = Vec::new();

    let raw_text: String = raw.iter().map(|p| p.phoneme.clone()).collect();
    let doc = json!({
        "audio_duration_seconds": dur3,
        "total_tokens": raw.len(),
        "raw_text": raw_text,
        "pause_intervals": pauses.iter().map(pause_dict).collect::<Vec<_>>(),
        "pause_timestamps": pauses.iter().map(|p| json!(r3(p.cut_point.unwrap_or((p.start + p.end) / 2.0)))).collect::<Vec<_>>(),
        "phoneme_tokens": raw.iter().enumerate().map(|(i, p)| raw_token_dict(i + 1, p)).collect::<Vec<_>>(),
    });
    out.push(("raw_transcription.json".to_string(), doc));

    let events: Vec<Value> = rec
        .events
        .iter()
        .map(|e| {
            json!({
                "event_id": e.event_id,
                "gap_start": r3(e.gap_start),
                "gap_end": r3(e.gap_end),
                "gap_duration": r3(e.gap_duration),
                "padded_start": r3(e.padded_start),
                "padded_end": r3(e.padded_end),
                "energy_db": np::round_dec(e.energy_db, 1),
                "recovered_text": e.recovered_text,
                "phoneme_count": e.phonemes.len(),
                "recovered_phonemes": e.phonemes.iter().map(|p| json!({
                    "phoneme": p.phoneme,
                    "start": r3(p.start),
                    "end": r3(p.end),
                    "duration": r3(p.end - p.start),
                    "confidence": np::round_dec(p.confidence, 2),
                })).collect::<Vec<_>>(),
            })
        })
        .collect();
    let doc = json!({
        "audio_duration_seconds": dur3,
        "recovery_summary": {
            "recovery_time_seconds": r3(rec_time_s),
            "scanned_gaps_count": rec.scanned_gaps,
            "speech_holes_detected": rec.events.len(),
            "recovered_events_count": rec.events.len(),
            "recovered_phonemes_count": rec.recovered_phonemes,
            "energy_threshold_db": ENERGY_THRESHOLD_DB,
            "min_hole_duration_s": MIN_HOLE_DURATION_S,
        },
        "recovery_events": events,
    });
    out.push(("recovered_speech.json".to_string(), doc));

    let aligned_text: String = tokens
        .iter()
        .map(|t| t["phoneme"].as_str().unwrap_or("").to_string())
        .collect();
    let doc = json!({
        "audio_duration_seconds": dur3,
        "total_phonemes": tokens.len(),
        "raw_text": aligned_text,
        "aligned_phonemes": tokens.iter().enumerate().map(|(i, t)| aligned_token_dict(i + 1, t)).collect::<Vec<_>>(),
    });
    out.push(("ctc_aligned_phonemes.json".to_string(), doc));

    let doc = output_dict(segments);
    if qiraat.trim().is_empty() || qiraat.trim().eq_ignore_ascii_case("hafs") {
        match crate::minimal_export::encode_minimal_timings(&doc, verses) {
            Ok(min_doc) => out.push(("output_min.json".to_string(), min_doc)),
            Err(e) => eprintln!("warning: skipping output_min.json: {e}"),
        }
    }

    out.push(("output.json".to_string(), doc));

    Ok(out)
}

/// Writes the artifacts returned by `build_all` into `dir` and returns the paths.
pub fn write_all(dir: &str, arts: &[(String, Value)]) -> Result<Vec<String>, String> {
    fs::create_dir_all(dir).map_err(|e| format!("mkdir {dir}: {e}"))?;
    let mut written: Vec<String> = Vec::new();
    for (name, doc) in arts {
        let p = format!("{dir}/{name}");
        let body = if name == "output_min.json" { doc.to_string() } else { format!("{doc:#}") };
        fs::write(&p, body).map_err(|e| format!("{p}: {e}"))?;
        written.push(p);
    }
    Ok(written)
}
