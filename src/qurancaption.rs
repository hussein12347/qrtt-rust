//! Segments in the QuranCaption response shape, which the web app's worker consumes.

use serde_json::{json, Map, Value};

use crate::np;

fn r3(x: f64) -> f64 {
    np::round_dec(x, 3)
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
