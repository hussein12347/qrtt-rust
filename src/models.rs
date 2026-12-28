//! Result models and canonical JSON artifacts, ported from src/models.py
//! (PipelineResult.export_json / to_qurancaption_response and the to_*_dict helpers).

use std::fs;
use std::path::Path;
use serde_json::{json, Map, Value};
use crate::config::GlobalPhoneme;
use crate::np;
use crate::transcriber::RecoveryOut;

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

fn word_dict(w: &Value) -> Value {
    let mut d = Map::new();
    d.insert("word".into(), w["word"].clone());
    d.insert("location".into(), w["location"].clone());
    d.insert("ref".into(), w["ref"].clone());
    d.insert("start".into(), w["start"].clone());
    d.insert("end".into(), w["end"].clone());
    d.insert("score".into(), w["score"].clone());
    d.insert(
        "phonemes".into(),
        w.get("phonemes").cloned().unwrap_or(json!([])),
    );
    if let Some(letters) = w.get("letters") {
        if !letters.is_null() {
            d.insert("letters".into(), letters.clone());
        }
    }
    if w.get("is_repetition").and_then(|v| v.as_bool()).unwrap_or(false) {
        d.insert("is_repetition".into(), json!(true));
    }
    Value::Object(d)
}

fn words_of(v: &Value) -> Value {
    let arr = v.get("words").and_then(|x| x.as_array()).cloned().unwrap_or_default();
    Value::Array(arr.iter().map(word_dict).collect())
}

fn asr_text_of_words(v: &Value) -> String {
    let arr = v.get("words").and_then(|x| x.as_array()).cloned().unwrap_or_default();
    let mut out: Vec<String> = Vec::new();
    for w in arr.iter() {
        if let Some(phs) = w.get("phonemes").and_then(|x| x.as_array()) {
            if !phs.is_empty() {
                let s: String = phs
                    .iter()
                    .map(|p| p.get("phoneme").and_then(|x| x.as_str()).unwrap_or("").to_string())
                    .collect();
                out.push(s);
            }
        }
    }
    out.join(" ")
}

pub(crate) fn segment_dict(seg: &Value) -> Value {
    let mut real_ayah = seg.get("ayah").and_then(|v| v.as_i64()).unwrap_or_else(|| {
        seg.get("segment_number").and_then(|v| v.as_i64()).unwrap_or(1)
    });
    if let Some(mr) = seg.get("matched_ref").and_then(|v| v.as_str()) {
        if mr.contains(':') {
            if let Some(part) = mr.split(':').nth(1) {
                if let Ok(v) = part.parse::<i64>() {
                    real_ayah = v;
                }
            }
        }
    }
    let start = seg.get("start_time").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let end = seg.get("end_time").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let mut d = Map::new();
    d.insert("ayah".into(), json!(real_ayah));
    d.insert("start".into(), json!(r3(start)));
    d.insert("end".into(), json!(r3(end)));
    d.insert(
        "matched_ref".into(),
        seg.get("matched_ref").cloned().unwrap_or(json!("")),
    );
    if let Some(rr) = seg.get("repeated_ranges") {
        if rr.as_array().map(|a| !a.is_empty()).unwrap_or(false) {
            d.insert("repeated_ranges".into(), rr.clone());
        }
    }
    if let Some(rt) = seg.get("repeated_text") {
        if rt.as_array().map(|a| !a.is_empty()).unwrap_or(false) {
            d.insert("repeated_text".into(), rt.clone());
        }
    }
    let subs = seg.get("sub_segments").and_then(|v| v.as_array()).cloned();
    match subs {
        Some(list) if !list.is_empty() => {
            let mut out: Vec<Value> = Vec::new();
            for s in list.iter() {
                let mut sd = Map::new();
                sd.insert(
                    "segment".into(),
                    s.get("sub_segment_number").cloned().unwrap_or(json!(1)),
                );
                sd.insert("start".into(), json!(r3(s.get("start_time").and_then(|v| v.as_f64()).unwrap_or(0.0))));
                sd.insert("end".into(), json!(r3(s.get("end_time").and_then(|v| v.as_f64()).unwrap_or(0.0))));
                sd.insert("transcribed_text".into(), s.get("text").cloned().unwrap_or(json!("")));
                sd.insert("words".into(), words_of(s));
                if let Some(wr) = s.get("words_range").and_then(|v| v.as_str()) {
                    if !wr.is_empty() {
                        sd.insert("words_range".into(), json!(wr));
                    }
                }
                if s.get("is_repetition").and_then(|v| v.as_bool()).unwrap_or(false) {
                    sd.insert("is_repetition".into(), json!(true));
                }
                out.push(Value::Object(sd));
            }
            d.insert("segments".into(), Value::Array(out));
        }
        _ => {
            let single = json!({
                "segment": 1,
                "start": r3(start),
                "end": r3(end),
                "transcribed_text": asr_text_of_words(seg),
                "words": words_of(seg),
            });
            d.insert("segments".into(), Value::Array(vec![single]));
        }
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
    verses: Option<&Map<String, Value>>,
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
            "speech_holes_detected": rec.holes,
            "recovered_events_count": rec.events.len(),
            "recovered_phonemes_count": rec.recovered_phonemes,
            "energy_threshold_db": np::round_dec(rec.energy_threshold_db, 1),
            "min_hole_duration_s": rec.min_hole_duration_s,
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
    let qc = serde_json::json!({
        "segments": crate::models::qurancaption_segments(segments, 0.0),
    });

    if qiraat.trim().is_empty() || qiraat.trim().eq_ignore_ascii_case("hafs") {
        if let Some(v) = verses {
            match crate::minimal_export::encode_minimal_timings(&doc, v) {
                Ok(min_doc) => out.push(("output_min.json".to_string(), min_doc)),
                Err(e) => eprintln!("warning: skipping output_min.json: {e}"),
            }
        }
    }

    out.push(("output.json".to_string(), doc));
    out.push(("qurancaption_segments.json".to_string(), qc));

    Ok(out)
}

/// Writes the artifacts returned by `build_all` into `dir` and returns the paths.
#[cfg(not(target_arch = "wasm32"))]
pub fn write_all(dir: &str, arts: &[(String, Value)]) -> Result<Vec<String>, String> {
    fs::create_dir_all(dir).map_err(|e| format!("mkdir {dir}: {e}"))?;
    let mut written: Vec<String> = Vec::new();
    for (name, doc) in arts {
        let p = format!("{dir}/{name}");
        let body = if name == "output_min.json" {
            serde_json::to_string(doc).map_err(|e| e.to_string())?
        } else {
            serde_json::to_string_pretty(doc).map_err(|e| e.to_string())?
        };
        fs::write(&p, body).map_err(|e| e.to_string())?;
        written.push(p);
    }
    for p in &written {
        if !Path::new(p).exists() {
            return Err(format!("missing {p}"));
        }
    }
    Ok(written)
}

fn s_of(v: &Value, key: &str) -> String {
    v.get(key).and_then(|x| x.as_str()).unwrap_or("").to_string()
}

fn f_of(v: &Value, key: &str) -> Option<f64> {
    v.get(key).and_then(|x| x.as_f64())
}

fn intro_spec_type(w: &Value) -> &'static str {
    let loc = s_of(w, "location");
    if loc.starts_with("0:2:") {
        "Takbeer"
    } else if loc.starts_with("0:3:") {
        "Tasmee"
    } else if loc.starts_with("0:1:") {
        "Isti'adha"
    } else {
        "Basmala"
    }
}

fn word_texts(words: &[Value]) -> String {
    words
        .iter()
        .map(|w| s_of(w, "word"))
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn process_intro(intro: &Value, offset: f64) -> Vec<Value> {
    let words = match intro.get("words").and_then(|w| w.as_array()) {
        Some(a) if !a.is_empty() => a.clone(),
        _ => return Vec::new(),
    };
    let intro_start = f_of(intro, "start").unwrap_or(0.0);
    let intro_end = f_of(intro, "end").unwrap_or(0.0);

    let mut groups: Vec<(&'static str, Vec<Value>)> = Vec::new();
    let mut cur_type: Option<&'static str> = None;
    for w in words.iter() {
        let st = intro_spec_type(w);
        if Some(st) != cur_type {
            if let Some(t) = cur_type {
                if let Some(last) = groups.last_mut() {
                    if last.0 == t && !last.1.is_empty() {
                        // closed by the new group below
                    }
                }
            }
            cur_type = Some(st);
            groups.push((st, vec![w.clone()]));
        } else if let Some(last) = groups.last_mut() {
            last.1.push(w.clone());
        }
    }

    let mut out: Vec<Value> = Vec::new();
    for (spec_type, g_words) in groups.iter() {
        let mut starts: Vec<f64> = Vec::new();
        let mut ends: Vec<f64> = Vec::new();
        for w in g_words.iter() {
            starts.push(f_of(w, "start").unwrap_or(intro_start));
            ends.push(f_of(w, "end").unwrap_or(intro_end));
        }
        let g_min = starts.iter().cloned().fold(f64::INFINITY, f64::min);
        let g_max = ends.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let g_abs_s = r3(g_min + offset);
        let g_abs_e = r3(g_max + offset);
        let g_dur = 0.0f64.max(r3(g_abs_e - g_abs_s));

        let mut w_list: Vec<Value> = Vec::new();
        for w in g_words.iter() {
            let ws = f_of(w, "start").unwrap_or(g_abs_s) + offset;
            let we = f_of(w, "end").unwrap_or(g_abs_e) + offset;
            let mut m = Map::new();
            m.insert("word".into(), json!(s_of(w, "word")));
            m.insert("location".into(), json!(s_of(w, "location")));
            m.insert("start".into(), json!(0.0f64.max(r3(ws - g_abs_s))));
            m.insert("end".into(), json!(g_dur.min(0.0f64.max(r3(we - g_abs_s)))));
            m.insert("_abs_start".into(), json!(ws));
            m.insert("_abs_end".into(), json!(we));
            if let Some(ph) = w.get("phonemes") {
                if ph.as_array().map(|a| !a.is_empty()).unwrap_or(false) {
                    m.insert("phonemes".into(), ph.clone());
                }
            }
            w_list.push(Value::Object(m));
        }
        let text = word_texts(&w_list);
        let mut d = Map::new();
        d.insert("segment".into(), json!(0));
        d.insert("time_from".into(), json!(g_abs_s));
        d.insert("time_to".into(), json!(g_abs_e));
        d.insert("ref_from".into(), json!(spec_type));
        d.insert("ref_to".into(), json!(spec_type));
        d.insert("special_type".into(), json!(spec_type));
        d.insert("matched_text".into(), json!(text));
        d.insert("confidence".into(), json!(1.0));
        d.insert("error".into(), Value::Null);
        d.insert("has_missing_words".into(), json!(false));
        d.insert("potentially_undersegmented".into(), json!(false));
        d.insert("words".into(), Value::Array(w_list));
        out.push(Value::Object(d));
    }
    out
}

fn split_ref(s: &str) -> (String, String) {
    match s.split_once('-') {
        Some((a, b)) => (a.to_string(), b.to_string()),
        None => (s.to_string(), s.to_string()),
    }
}

pub fn qurancaption_segments(segments: &[Value], offset_s: f64) -> Value {
    let mut raw: Vec<Value> = Vec::new();

    // 1. Intros
    for seg in segments {
        if let Some(intro) = seg.get("intro") {
            if !intro.is_null() {
                raw.extend(process_intro(intro, offset_s));
            }
        }
    }

    // 2. Ayahs and sub-segments
    for seg in segments {
        let surah = seg.get("surah_number").and_then(|v| v.as_i64()).unwrap_or(1);
        let ayah = seg.get("ayah").and_then(|v| v.as_i64()).unwrap_or(1);
        let seg_start = f_of(seg, "start_time").unwrap_or(0.0);
        let seg_end = f_of(seg, "end_time").unwrap_or(0.0);
        let matched_ref = s_of(seg, "matched_ref");
        let words = seg.get("words").and_then(|w| w.as_array()).cloned().unwrap_or_default();

        let subs: Vec<Value> = match seg.get("sub_segments").and_then(|s| s.as_array()) {
            Some(a) if !a.is_empty() => a.clone(),
            _ => {
                let text = words
                    .iter()
                    .map(|w| s_of(w, "word"))
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
                    .join(" ");
                vec![json!({
                    "sub_segment_number": 1,
                    "start_time": seg_start,
                    "end_time": seg_end,
                    "text": text,
                    "words_range": matched_ref,
                    "words": words,
                    "is_repetition": false,
                })]
            }
        };

        for sub in subs.iter() {
            let sub_start = f_of(sub, "start_time").unwrap_or(0.0);
            let sub_end = f_of(sub, "end_time").unwrap_or(0.0);
            let sub_abs_s = r3(sub_start + offset_s);
            let sub_abs_e = r3(sub_end + offset_s);
            let sub_dur = 0.0f64.max(r3(sub_abs_e - sub_abs_s));
            let sub_words = sub.get("words").and_then(|w| w.as_array()).cloned().unwrap_or_default();

            let mut words_list: Vec<Value> = Vec::new();
            let mut scores: Vec<f64> = Vec::new();
            for w in sub_words.iter() {
                let w_s = f_of(w, "start").unwrap_or(sub_start) + offset_s;
                let w_e = f_of(w, "end").unwrap_or(sub_end) + offset_s;
                if let Some(sc) = f_of(w, "score") {
                    scores.push(sc);
                }
                let mut m = Map::new();
                m.insert("word".into(), json!(s_of(w, "word")));
                let loc = s_of(w, "location");
                if loc.is_empty() {
                    m.insert("location".into(), json!(format!("{surah}:{ayah}:1")));
                } else {
                    m.insert("location".into(), json!(loc));
                }
                m.insert("start".into(), json!(0.0f64.max(r3(w_s - sub_abs_s))));
                m.insert("end".into(), json!(sub_dur.min(0.0f64.max(r3(w_e - sub_abs_s)))));
                m.insert("_abs_start".into(), json!(w_s));
                m.insert("_abs_end".into(), json!(w_e));
                if let Some(ph) = w.get("phonemes") {
                    if ph.as_array().map(|a| !a.is_empty()).unwrap_or(false) {
                        m.insert("phonemes".into(), ph.clone());
                    }
                }
                if let Some(sc) = f_of(w, "score") {
                    m.insert("score".into(), json!(np::round_dec(sc, 2)));
                }
                if w.get("is_repetition").and_then(|v| v.as_bool()).unwrap_or(false) {
                    m.insert("is_repetition".into(), json!(true));
                }
                words_list.push(Value::Object(m));
            }

            let first_loc = words_list.first().map(|w| s_of(w, "location")).unwrap_or_default();
            let last_loc = words_list.last().map(|w| s_of(w, "location")).unwrap_or_default();
            let (ref_from, ref_to, matched_text) = if !first_loc.is_empty() && !last_loc.is_empty() {
                (first_loc, last_loc, word_texts(&words_list))
            } else {
                let wr = s_of(sub, "words_range");
                let base = if !wr.is_empty() { wr } else { matched_ref.clone() };
                let (a, b) = split_ref(&base);
                let text = {
                    let t = word_texts(&words_list);
                    if t.is_empty() { s_of(sub, "text") } else { t }
                };
                (a, b, text)
            };
            let conf = if scores.is_empty() {
                1.0
            } else {
                r3(scores.iter().sum::<f64>() / scores.len() as f64)
            };

            let mut d = Map::new();
            d.insert("segment".into(), json!(0));
            d.insert("time_from".into(), json!(sub_abs_s));
            d.insert("time_to".into(), json!(sub_abs_e));
            d.insert("ref_from".into(), json!(ref_from));
            d.insert("ref_to".into(), json!(ref_to));
            d.insert("matched_text".into(), json!(matched_text));
            d.insert("confidence".into(), json!(conf));
            d.insert("error".into(), Value::Null);
            d.insert("has_missing_words".into(), json!(false));
            d.insert("potentially_undersegmented".into(), json!(false));
            if sub.get("is_repetition").and_then(|v| v.as_bool()).unwrap_or(false) {
                d.insert("is_repetition".into(), json!(true));
            }
            d.insert("words".into(), Value::Array(words_list));
            raw.push(Value::Object(d));
        }
    }

    // 3. Sort by time_from (stable)
    raw.sort_by(|a, b| {
        let ta = f_of(a, "time_from").unwrap_or(0.0);
        let tb = f_of(b, "time_from").unwrap_or(0.0);
        ta.partial_cmp(&tb).unwrap_or(std::cmp::Ordering::Equal)
    });

    // 3.1 Canonical word-anchored boundaries
    for s in raw.iter_mut() {
        let bounds = {
            let words = match s.get("words").and_then(|w| w.as_array()) {
                Some(a) if !a.is_empty() => a,
                _ => continue,
            };
            let ss = words
                .first()
                .and_then(|w| w.get("_abs_start"))
                .and_then(|v| v.as_f64())
                .unwrap_or_else(|| s.get("time_from").and_then(|v| v.as_f64()).unwrap_or(0.0));
            let se = words
                .last()
                .and_then(|w| w.get("_abs_end"))
                .and_then(|v| v.as_f64())
                .unwrap_or_else(|| s.get("time_to").and_then(|v| v.as_f64()).unwrap_or(0.0));
            (ss, se)
        };
        let (seg_s, seg_e) = bounds;
        let seg_dur = 0.0f64.max(r3(seg_e - seg_s));
        if let Some(o) = s.as_object_mut() {
            o.insert("time_from".into(), json!(seg_s));
            o.insert("time_to".into(), json!(seg_e));
        }
        let words = match s.get_mut("words").and_then(|w| w.as_array_mut()) {
            Some(a) => a,
            None => continue,
        };
        for wd in words.iter_mut() {
            let obj = match wd.as_object_mut() {
                Some(o) => o,
                None => continue,
            };
            let abs_s = obj.remove("_abs_start").and_then(|v| v.as_f64());
            let abs_e = obj.remove("_abs_end").and_then(|v| v.as_f64());
            if let Some(a) = abs_s {
                let e = abs_e.unwrap_or(a);
                obj.insert("start".into(), json!(0.0f64.max(r3(a - seg_s))));
                obj.insert("end".into(), json!(seg_dur.min(0.0f64.max(r3(e - seg_s)))));
            }
        }
    }

    // 4. Drop zero-duration segments, re-index from 1
    let mut out: Vec<Value> = Vec::new();
    for s in raw.into_iter() {
        let tf = f_of(&s, "time_from").unwrap_or(0.0);
        let tt = f_of(&s, "time_to").unwrap_or(0.0);
        if tt > tf {
            out.push(s);
        }
    }
    for (i, s) in out.iter_mut().enumerate() {
        if let Some(o) = s.as_object_mut() {
            o.insert("segment".into(), json!(i + 1));
        }
    }
    Value::Array(out)
}
