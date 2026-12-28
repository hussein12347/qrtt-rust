//! Dictionary form of matched segments (QuranSegment/QuranWord.to_dict in src/models.py).

use serde_json::{json, Map, Value};

use crate::np;

fn r3(x: f64) -> f64 {
    np::round_dec(x, 3)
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
