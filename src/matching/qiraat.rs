//! Cross-qiraat ayah mapping, ported from src/matching/qiraat_mapper.py.
//!
//! Translates Hafs (Kufi) verse coordinates into the other counting traditions and
//! rawis: verse renumbering, verse splits (Al-Fatiha) and merges (Al-Baqarah 1).
//! Hafs is a zero-overhead identity bypass.

use std::collections::HashMap;

use serde_json::{json, Value};

pub const KUFI: &str = "kufi";
pub const MADANI_LAST: &str = "madani-last";
pub const MADANI_FIRST: &str = "madani-first";
pub const MAKKI: &str = "makki";
pub const BASRI: &str = "basri";
pub const DIMASHQI: &str = "dimashqi";

/// Rawi -> (counting system, mapping file). The order matters: partial names resolve to the
/// first entry they contain.
const REGISTRY: [(&str, &str, &str); 36] = [
    ("hafs", KUFI, "hafs"),
    ("shubah", KUFI, "hafs"),
    ("shuba", KUFI, "hafs"),
    ("asim", KUFI, "hafs"),
    ("hamza", KUFI, "hafs"),
    ("khalaf", KUFI, "hafs"),
    ("khallad", KUFI, "hafs"),
    ("kisai", KUFI, "hafs"),
    ("abu_al_harith", KUFI, "hafs"),
    ("duri_kisai", KUFI, "hafs"),
    ("ishaq", KUFI, "hafs"),
    ("idris", KUFI, "hafs"),
    ("khalaf_al_ashir", KUFI, "hafs"),
    ("warsh", MADANI_LAST, "warsh-to-hafs"),
    ("qaloon", MADANI_LAST, "qaloon-to-hafs"),
    ("qalun", MADANI_LAST, "qaloon-to-hafs"),
    ("nafi", MADANI_LAST, "warsh-to-hafs"),
    ("ibn_wardan", MADANI_FIRST, "madani-first-to-hafs"),
    ("wardan", MADANI_FIRST, "madani-first-to-hafs"),
    ("ibn_jammaz", MADANI_FIRST, "madani-first-to-hafs"),
    ("jammaz", MADANI_FIRST, "madani-first-to-hafs"),
    ("abu_jafar", MADANI_FIRST, "madani-first-to-hafs"),
    ("bazzi", MAKKI, "bazzi-to-hafs"),
    ("qunbul", MAKKI, "qunbul-to-hafs"),
    ("ibn_kathir", MAKKI, "bazzi-to-hafs"),
    ("duri", BASRI, "duri-to-hafs"),
    ("duri_abu_amr", BASRI, "duri-to-hafs"),
    ("susi", BASRI, "susi-to-hafs"),
    ("abu_amr", BASRI, "duri-to-hafs"),
    ("ruways", BASRI, "duri-to-hafs"),
    ("rawh", BASRI, "duri-to-hafs"),
    ("yaqub", BASRI, "duri-to-hafs"),
    ("hisham", DIMASHQI, "dimashqi-to-hafs"),
    ("ibn_dhakwan", DIMASHQI, "dimashqi-to-hafs"),
    ("dhakwan", DIMASHQI, "dimashqi-to-hafs"),
    ("ibn_amir", DIMASHQI, "dimashqi-to-hafs"),
];

fn rawi(key: &str) -> (&'static str, &'static str) {
    REGISTRY.iter().find(|r| r.0 == key).map_or((KUFI, "hafs"), |r| (r.1, r.2))
}

fn arabic_aliases() -> Vec<(&'static str, &'static str)> {
    vec![
        ("حفص", "hafs"),
        ("حفص عن عاصم", "hafs"),
        ("عاصم", "hafs"),
        ("شعبة", "shubah"),
        ("ورش", "warsh"),
        ("ورش عن نافع", "warsh"),
        ("نافع", "warsh"),
        ("قالون", "qaloon"),
        ("قالون عن نافع", "qaloon"),
        ("الدوري", "duri"),
        ("الدوري عن أبي عمرو", "duri"),
        ("أبو عمرو", "duri"),
        ("السوسي", "susi"),
        ("السوسي عن أبي عمرو", "susi"),
        ("البزي", "bazzi"),
        ("البزي عن ابن كثير", "bazzi"),
        ("ابن كثير", "bazzi"),
        ("قنبل", "qunbul"),
        ("قنبل عن ابن كثير", "qunbul"),
        ("هشام", "hisham"),
        ("هشام عن ابن عامر", "hisham"),
        ("ابن عامر", "hisham"),
        ("ابن ذكوان", "ibn_dhakwan"),
        ("ابن وردان", "ibn_wardan"),
        ("أبو جعفر", "ibn_wardan"),
        ("ابن جماز", "ibn_jammaz"),
        ("رويس", "ruways"),
        ("يعقوب", "ruways"),
        ("روح", "rawh"),
        ("حمزة", "hafs"),
        ("خلف", "hafs"),
        ("خلاد", "hafs"),
        ("الكسائي", "hafs"),
    ]
}

pub fn normalize_qiraat_name(name: &str) -> String {
    if name.is_empty() {
        return "hafs".to_string();
    }
    let raw = name.trim();
    let aliases = arabic_aliases();
    for (k, v) in aliases.iter() {
        if raw == *k {
            return (*v).to_string();
        }
    }
    for (k, v) in aliases.iter() {
        if raw.contains(k) {
            return (*v).to_string();
        }
    }
    let clean = raw.to_lowercase().replace('-', "_").replace('\'', "").replace(' ', "_");
    if REGISTRY.iter().any(|r| r.0 == clean) {
        return clean;
    }
    if let Some(r) = REGISTRY.iter().find(|r| clean.contains(r.0)) {
        return r.0.to_string();
    }
    "hafs".to_string()
}

fn loc_parts(loc: &str) -> Vec<String> {
    loc.split(':').map(|s| s.to_string()).collect()
}

pub struct QiraatMapper {
    pub system: String,
    pub is_identity: bool,
    source_counts: HashMap<i64, i64>,
    hafs_counts: HashMap<i64, i64>,
    hafs_to_source: HashMap<(i64, i64), Vec<i64>>,
    hafs_word_counts: HashMap<(i64, i64), i64>,
    hafs_to_target_offset: HashMap<(i64, i64), i64>,
    hafs_to_target_ayah: HashMap<(i64, i64), i64>,
}

impl QiraatMapper {
    #[cfg(feature = "native")]
    pub fn load(qiraat: &str, data_dir: &str) -> Result<Self, String> {
        let key = normalize_qiraat_name(qiraat);
        let (system, prefix) = rawi(&key);
        if system == KUFI {
            return Self::load_from_str(qiraat, None, None);
        }
        let path = format!("{data_dir}/mappings/{prefix}.json");
        let txt = std::fs::read_to_string(&path)
            .map_err(|e| format!("mapping file for qiraat '{key}' not found at {path}: {e}"))?;
        let surah_info_txt = std::fs::read_to_string(format!("{data_dir}/surah_info.json")).ok();
        Self::load_from_str(qiraat, Some(&txt), surah_info_txt.as_deref())
    }

    #[cfg(feature = "wasm")]
    pub fn mapping_prefix(qiraat: &str) -> &'static str {
        rawi(&normalize_qiraat_name(qiraat)).1
    }

    pub fn load_from_str(
        qiraat: &str,
        mapping_json: Option<&str>,
        surah_info_json: Option<&str>,
    ) -> Result<Self, String> {
        let key = normalize_qiraat_name(qiraat);
        let (system, _prefix) = rawi(&key);
        let mut m = Self {
            system: system.to_string(),
            is_identity: system == KUFI,
            source_counts: HashMap::new(),
            hafs_counts: HashMap::new(),
            hafs_to_source: HashMap::new(),
            hafs_word_counts: HashMap::new(),
            hafs_to_target_offset: HashMap::new(),
            hafs_to_target_ayah: HashMap::new(),
        };
        if m.is_identity {
            return Ok(m);
        }
        let txt = mapping_json
            .ok_or_else(|| format!("mapping json required for qiraat '{key}'"))?;
        let data: Value = serde_json::from_str(txt).map_err(|e| format!("mapping json: {e}"))?;
        let surah_info: Option<Value> = surah_info_json.and_then(|s| serde_json::from_str(s).ok());
        m.init_data_value(&data, surah_info.as_ref());
        Ok(m)
    }

    fn init_data_value(&mut self, data: &Value, surah_info: Option<&Value>) {
        if let Some(info) = surah_info {
            if let Some(obj) = info.as_object() {
                for (s_str, s_obj) in obj.iter() {
                    let s_num: i64 = match s_str.parse() {
                        Ok(v) => v,
                        Err(_) => continue,
                    };
                    if let Some(verses) = s_obj.get("verses").and_then(|v| v.as_array()) {
                        for v_obj in verses {
                            let verse = v_obj.get("verse").and_then(|v| v.as_i64()).unwrap_or(0);
                            let nw = v_obj.get("num_words").and_then(|v| v.as_i64()).unwrap_or(0);
                            self.hafs_word_counts.insert((s_num, verse), nw);
                        }
                    }
                }
            }
        }

        let surahs = match data.get("surahs").and_then(|v| v.as_object()) {
            Some(s) => s,
            None => return,
        };
        // Iterate surahs and ayahs in numeric order (the Python loader sees file order).
        let mut s_keys: Vec<i64> = surahs.keys().filter_map(|k| k.parse().ok()).collect();
        s_keys.sort_unstable();
        for s in s_keys {
            let s_data = match surahs.get(&s.to_string()) {
                Some(d) => d,
                None => continue,
            };
            self.source_counts.insert(
                s,
                s_data.get("source_ayah_count").and_then(|v| v.as_i64()).unwrap_or(0),
            );
            self.hafs_counts.insert(
                s,
                s_data.get("hafs_ayah_count").and_then(|v| v.as_i64()).unwrap_or(0),
            );
            let ayahs = match s_data.get("ayahs").and_then(|v| v.as_object()) {
                Some(a) => a,
                None => continue,
            };
            let mut a_keys: Vec<i64> = ayahs.keys().filter_map(|k| k.parse().ok()).collect();
            a_keys.sort_unstable();
            for src_a in a_keys {
                let a_data = match ayahs.get(&src_a.to_string()) {
                    Some(d) => d,
                    None => continue,
                };
                let mut h_list: Vec<i64> = Vec::new();
                if let Some(arr) = a_data.get("hafs_ayahs").and_then(|v| v.as_array()) {
                    for x in arr {
                        if let Some(n) = x.as_i64() {
                            h_list.push(n);
                        }
                    }
                } else if let Some(n) = a_data.get("hafs_ayah").and_then(|v| v.as_i64()) {
                    h_list.push(n);
                }
                for (idx, h) in h_list.iter().enumerate() {
                    self.hafs_to_source.entry((s, *h)).or_default().push(src_a);
                    if !self.hafs_to_target_ayah.contains_key(&(s, *h)) {
                        self.hafs_to_target_ayah.insert((s, *h), src_a);
                        let mut offset = 0i64;
                        for prev in h_list.iter().take(idx) {
                            offset += *self.hafs_word_counts.get(&(s, *prev)).unwrap_or(&0);
                        }
                        self.hafs_to_target_offset.insert((s, *h), offset);
                    }
                }
            }
        }
    }

    pub fn get_source_ayahs(&self, surah: i64, hafs_ayah: i64) -> Vec<i64> {
        if self.is_identity {
            return vec![hafs_ayah];
        }
        self.hafs_to_source
            .get(&(surah, hafs_ayah))
            .cloned()
            .unwrap_or_else(|| vec![hafs_ayah])
    }

    pub fn remap_segments(&self, segments: &[Value]) -> Vec<Value> {
        if self.is_identity || segments.is_empty() {
            return segments.to_vec();
        }
        let mut remapped: Vec<Value> = Vec::new();
        for seg in segments.iter() {
            let surah = seg.get("surah_number").and_then(|v| v.as_i64()).unwrap_or(1);
            let hafs_ay = seg.get("ayah").and_then(|v| v.as_i64()).unwrap_or(1);
            if surah == 1
                && (self.system == MADANI_LAST || self.system == MADANI_FIRST || self.system == BASRI)
            {
                remapped.extend(self.remap_fatiha_segment(seg));
                continue;
            }
            let mut target_ay = self
                .hafs_to_target_ayah
                .get(&(surah, hafs_ay))
                .copied()
                .unwrap_or_else(|| {
                    let src = self.get_source_ayahs(surah, hafs_ay);
                    src.first().copied().unwrap_or(hafs_ay)
                });
            if !self.hafs_to_target_ayah.contains_key(&(surah, hafs_ay)) {
                let src = self.get_source_ayahs(surah, hafs_ay);
                target_ay = src.first().copied().unwrap_or(hafs_ay);
            }
            let offset = *self.hafs_to_target_offset.get(&(surah, hafs_ay)).unwrap_or(&0);
            let mut s = seg.clone();
            update_segment_ayah(&mut s, surah, target_ay, offset);
            remapped.push(s);
        }
        let mut merged = merge_adjacent_same_ayah(remapped);
        for (i, s) in merged.iter_mut().enumerate() {
            if let Some(o) = s.as_object_mut() {
                o.insert("segment_number".into(), json!(i + 1));
            }
        }
        merged
    }

    fn remap_fatiha_segment(&self, seg: &Value) -> Vec<Value> {
        let hafs_ay = seg.get("ayah").and_then(|v| v.as_i64()).unwrap_or(1);
        if hafs_ay == 1 {
            let mut s = seg.clone();
            if let Some(o) = s.as_object_mut() {
                o.insert("ayah".into(), json!(0));
            }
            let words = s.get("words").and_then(|v| v.as_array()).cloned().unwrap_or_default();
            if !words.is_empty() {
                if let Some(arr) = s.get_mut("words").and_then(|v| v.as_array_mut()) {
                    for (i, w) in arr.iter_mut().enumerate() {
                        if let Some(o) = w.as_object_mut() {
                            o.insert("location".into(), json!(format!("1:0:{}", i + 1)));
                        }
                    }
                }
                if let Some(o) = s.as_object_mut() {
                    o.insert("matched_ref".into(), json!(format!("1:0:1-1:0:{}", words.len())));
                }
            }
            if let Some(subs) = s.get_mut("sub_segments").and_then(|v| v.as_array_mut()) {
                for sub in subs.iter_mut() {
                    let sw = sub.get("words").and_then(|v| v.as_array()).cloned().unwrap_or_default();
                    if sw.is_empty() {
                        continue;
                    }
                    let first = sw[0].get("location").and_then(|v| v.as_str()).unwrap_or("1:0:1");
                    let last = sw[sw.len() - 1].get("location").and_then(|v| v.as_str()).unwrap_or("1:0:1");
                    let f: Vec<String> = loc_parts(first);
                    let l: Vec<String> = loc_parts(last);
                    if let Some(o) = sub.as_object_mut() {
                        o.insert(
                            "words_range".into(),
                            json!(format!(
                                "1:0:{}-1:0:{}",
                                f.get(2).cloned().unwrap_or_default(),
                                l.get(2).cloned().unwrap_or_default()
                            )),
                        );
                    }
                }
            }
            return vec![s];
        }
        if (2..=6).contains(&hafs_ay) {
            let mut s = seg.clone();
            update_segment_ayah(&mut s, 1, hafs_ay - 1, 0);
            return vec![s];
        }
        let words = seg.get("words").and_then(|v| v.as_array()).cloned().unwrap_or_default();
        if hafs_ay == 7 && !words.is_empty() {
            if words.len() <= 4 {
                let mut s = seg.clone();
                update_segment_ayah(&mut s, 1, 6, 0);
                return vec![s];
            }
            let word_num = |w: &Value| -> i64 {
                let loc = w.get("location").and_then(|v| v.as_str()).unwrap_or("1:7:1");
                loc_parts(loc).get(2).and_then(|s| s.parse().ok()).unwrap_or(1)
            };
            if words.iter().all(|w| word_num(w) > 4) {
                let mut s = seg.clone();
                if let Some(arr) = s.get_mut("words").and_then(|v| v.as_array_mut()) {
                    for (i, w) in arr.iter_mut().enumerate() {
                        if let Some(o) = w.as_object_mut() {
                            o.insert("location".into(), json!(format!("1:7:{}", i + 1)));
                        }
                    }
                }
                if let Some(o) = s.as_object_mut() {
                    o.insert("ayah".into(), json!(7));
                    o.insert("matched_ref".into(), json!(format!("1:7:1-1:7:{}", words.len())));
                }
                if let Some(subs) = s.get_mut("sub_segments").and_then(|v| v.as_array_mut()) {
                    for sub in subs.iter_mut() {
                        let sw = sub.get("words").and_then(|v| v.as_array()).cloned().unwrap_or_default();
                        if sw.is_empty() {
                            continue;
                        }
                        let first = sw[0].get("location").and_then(|v| v.as_str()).unwrap_or("1:7:1");
                        let last = sw[sw.len() - 1].get("location").and_then(|v| v.as_str()).unwrap_or("1:7:1");
                        let f = loc_parts(first);
                        let l = loc_parts(last);
                        if let Some(o) = sub.as_object_mut() {
                            o.insert(
                                "words_range".into(),
                                json!(format!(
                                    "1:7:{}-1:7:{}",
                                    f.get(2).cloned().unwrap_or_default(),
                                    l.get(2).cloned().unwrap_or_default()
                                )),
                            );
                        }
                    }
                }
                return vec![s];
            }
            // Spans both halves: split into two segments.
            let w_first: Vec<Value> = words.iter().filter(|w| word_num(w) <= 4).cloned().collect();
            let w_second: Vec<Value> = words.iter().filter(|w| word_num(w) > 4).cloned().collect();
            let mut res: Vec<Value> = Vec::new();
            if !w_first.is_empty() {
                let mut s1 = seg.clone();
                if let Some(o) = s1.as_object_mut() {
                    o.insert("ayah".into(), json!(6));
                    o.insert("words".into(), Value::Array(w_first.clone()));
                    let st = w_first[0].get("start").and_then(|v| v.as_f64());
                    if let Some(st) = st {
                        o.insert("start_time".into(), json!(st));
                    }
                    let en = w_first[w_first.len() - 1].get("end").and_then(|v| v.as_f64());
                    if let Some(en) = en {
                        o.insert("end_time".into(), json!(en));
                    }
                }
                if let Some(arr) = s1.get_mut("words").and_then(|v| v.as_array_mut()) {
                    for (i, w) in arr.iter_mut().enumerate() {
                        if let Some(o) = w.as_object_mut() {
                            o.insert("location".into(), json!(format!("1:6:{}", i + 1)));
                        }
                    }
                }
                if let Some(o) = s1.as_object_mut() {
                    o.insert("matched_ref".into(), json!(format!("1:6:1-1:6:{}", w_first.len())));
                }
                if let Some(subs) = s1.get_mut("sub_segments").and_then(|v| v.as_array_mut()) {
                    for sub in subs.iter_mut() {
                        let kept: Vec<Value> = sub
                            .get("words")
                            .and_then(|v| v.as_array())
                            .cloned()
                            .unwrap_or_default()
                            .into_iter()
                            .filter(|w| word_num(w) <= 4)
                            .collect();
                        let n = kept.len();
                        if let Some(o) = sub.as_object_mut() {
                            o.insert("words".into(), Value::Array(kept));
                        }
                        if let Some(arr) = sub.get_mut("words").and_then(|v| v.as_array_mut()) {
                            for (i, w) in arr.iter_mut().enumerate() {
                                if let Some(o) = w.as_object_mut() {
                                    o.insert("location".into(), json!(format!("1:6:{}", i + 1)));
                                }
                            }
                        }
                        if n > 0 {
                            if let Some(o) = sub.as_object_mut() {
                                o.insert("words_range".into(), json!(format!("1:6:1-1:6:{n}")));
                            }
                        }
                    }
                }
                res.push(s1);
            }
            if !w_second.is_empty() {
                let mut s2 = seg.clone();
                if let Some(o) = s2.as_object_mut() {
                    o.insert("ayah".into(), json!(7));
                    o.insert("words".into(), Value::Array(w_second.clone()));
                    let st = w_second[0].get("start").and_then(|v| v.as_f64());
                    if let Some(st) = st {
                        o.insert("start_time".into(), json!(st));
                    }
                    let en = w_second[w_second.len() - 1].get("end").and_then(|v| v.as_f64());
                    if let Some(en) = en {
                        o.insert("end_time".into(), json!(en));
                    }
                }
                if let Some(arr) = s2.get_mut("words").and_then(|v| v.as_array_mut()) {
                    for (i, w) in arr.iter_mut().enumerate() {
                        if let Some(o) = w.as_object_mut() {
                            o.insert("location".into(), json!(format!("1:7:{}", i + 1)));
                        }
                    }
                }
                if let Some(o) = s2.as_object_mut() {
                    o.insert("matched_ref".into(), json!(format!("1:7:1-1:7:{}", w_second.len())));
                }
                if let Some(subs) = s2.get_mut("sub_segments").and_then(|v| v.as_array_mut()) {
                    for sub in subs.iter_mut() {
                        let kept: Vec<Value> = sub
                            .get("words")
                            .and_then(|v| v.as_array())
                            .cloned()
                            .unwrap_or_default()
                            .into_iter()
                            .filter(|w| word_num(w) > 4)
                            .collect();
                        let n = kept.len();
                        if let Some(o) = sub.as_object_mut() {
                            o.insert("words".into(), Value::Array(kept));
                        }
                        if let Some(arr) = sub.get_mut("words").and_then(|v| v.as_array_mut()) {
                            for (i, w) in arr.iter_mut().enumerate() {
                                if let Some(o) = w.as_object_mut() {
                                    o.insert("location".into(), json!(format!("1:7:{}", i + 1)));
                                }
                            }
                        }
                        if n > 0 {
                            if let Some(o) = sub.as_object_mut() {
                                o.insert("words_range".into(), json!(format!("1:7:1-1:7:{n}")));
                            }
                        }
                    }
                }
                res.push(s2);
            }
            if !res.is_empty() {
                return res;
            }
        }
        vec![seg.clone()]
    }
}

fn update_segment_ayah(seg: &mut Value, surah: i64, target_ay: i64, word_offset: i64) {
    if let Some(o) = seg.as_object_mut() {
        o.insert("ayah".into(), json!(target_ay));
    }
    let n_words = seg
        .get("words")
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .unwrap_or(0);
    if n_words > 0 {
        if let Some(arr) = seg.get_mut("words").and_then(|v| v.as_array_mut()) {
            for (i, w) in arr.iter_mut().enumerate() {
                let w_idx = i as i64 + 1;
                let loc = w.get("location").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let new_loc = if loc.contains(':') {
                    let parts = loc_parts(&loc);
                    let base = parts
                        .get(2)
                        .and_then(|s| s.parse::<i64>().ok())
                        .unwrap_or(w_idx);
                    format!("{surah}:{target_ay}:{}", base + word_offset)
                } else {
                    format!("{surah}:{target_ay}:{}", w_idx + word_offset)
                };
                if let Some(o) = w.as_object_mut() {
                    o.insert("location".into(), json!(new_loc));
                }
            }
        }
        let first = seg
            .get("words")
            .and_then(|v| v.as_array())
            .and_then(|a| a.first())
            .and_then(|w| w.get("location"))
            .and_then(|v| v.as_str())
            .map(|s| loc_parts(s).get(2).cloned().unwrap_or_default())
            .unwrap_or_default();
        let last = seg
            .get("words")
            .and_then(|v| v.as_array())
            .and_then(|a| a.last())
            .and_then(|w| w.get("location"))
            .and_then(|v| v.as_str())
            .map(|s| loc_parts(s).get(2).cloned().unwrap_or_default())
            .unwrap_or_default();
        if let Some(o) = seg.as_object_mut() {
            o.insert(
                "matched_ref".into(),
                json!(format!("{surah}:{target_ay}:{first}-{surah}:{target_ay}:{last}")),
            );
        }
    } else if let Some(o) = seg.as_object_mut() {
        o.insert("matched_ref".into(), json!(format!("{surah}:{target_ay}:1")));
    }

    if let Some(subs) = seg.get_mut("sub_segments").and_then(|v| v.as_array_mut()) {
        for sub in subs.iter_mut() {
            let n = sub.get("words").and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(0);
            if n == 0 {
                continue;
            }
            if let Some(arr) = sub.get_mut("words").and_then(|v| v.as_array_mut()) {
                for (i, w) in arr.iter_mut().enumerate() {
                    let w_idx = i as i64 + 1;
                    let loc = w.get("location").and_then(|v| v.as_str()).unwrap_or("").to_string();
                    if loc.contains(':') {
                        let parts = loc_parts(&loc);
                        let base = parts
                            .get(2)
                            .and_then(|s| s.parse::<i64>().ok())
                            .unwrap_or(w_idx);
                        if parts.get(1).map(|s| s.as_str()) != Some(target_ay.to_string().as_str()) {
                            if let Some(o) = w.as_object_mut() {
                                o.insert(
                                    "location".into(),
                                    json!(format!("{surah}:{target_ay}:{}", base + word_offset)),
                                );
                            }
                        }
                    }
                }
            }
            let first = sub
                .get("words")
                .and_then(|v| v.as_array())
                .and_then(|a| a.first())
                .and_then(|w| w.get("location"))
                .and_then(|v| v.as_str())
                .map(|s| loc_parts(s).get(2).cloned().unwrap_or_default())
                .unwrap_or_default();
            let last = sub
                .get("words")
                .and_then(|v| v.as_array())
                .and_then(|a| a.last())
                .and_then(|w| w.get("location"))
                .and_then(|v| v.as_str())
                .map(|s| loc_parts(s).get(2).cloned().unwrap_or_default())
                .unwrap_or_default();
            if let Some(o) = sub.as_object_mut() {
                o.insert(
                    "words_range".into(),
                    json!(format!("{surah}:{target_ay}:{first}-{surah}:{target_ay}:{last}")),
                );
            }
        }
    }
}

fn merge_adjacent_same_ayah(segments: Vec<Value>) -> Vec<Value> {
    if segments.len() <= 1 {
        return segments;
    }
    let mut merged: Vec<Value> = Vec::new();
    let mut i = 0usize;
    while i < segments.len() {
        let mut curr = segments[i].clone();
        while i + 1 < segments.len() {
            let (cs, ca) = (
                curr.get("surah_number").and_then(|v| v.as_i64()).unwrap_or(1),
                curr.get("ayah").and_then(|v| v.as_i64()).unwrap_or(1),
            );
            let (ns, na) = (
                segments[i + 1].get("surah_number").and_then(|v| v.as_i64()).unwrap_or(1),
                segments[i + 1].get("ayah").and_then(|v| v.as_i64()).unwrap_or(1),
            );
            if ns != cs || na != ca {
                break;
            }
            let nxt = segments[i + 1].clone();
            let ce = curr.get("end_time").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let ne = nxt.get("end_time").and_then(|v| v.as_f64()).unwrap_or(0.0);
            if let Some(o) = curr.as_object_mut() {
                o.insert("end_time".into(), json!(ce.max(ne)));
            }
            let cw = curr.get("words").and_then(|v| v.as_array()).cloned().unwrap_or_default();
            let nw = nxt.get("words").and_then(|v| v.as_array()).cloned().unwrap_or_default();
            if !cw.is_empty() && !nw.is_empty() {
                let mut all = cw.clone();
                all.extend(nw.iter().cloned());
                if let Some(o) = curr.as_object_mut() {
                    o.insert("words".into(), Value::Array(all));
                }
            } else if cw.is_empty() && !nw.is_empty() {
                if let Some(o) = curr.as_object_mut() {
                    o.insert("words".into(), Value::Array(nw.clone()));
                }
            }
            let all_words = curr.get("words").and_then(|v| v.as_array()).cloned().unwrap_or_default();
            if !all_words.is_empty() {
                let first = all_words[0]
                    .get("location")
                    .and_then(|v| v.as_str())
                    .map(|s| loc_parts(s).get(2).cloned().unwrap_or_default())
                    .unwrap_or_default();
                let last = all_words[all_words.len() - 1]
                    .get("location")
                    .and_then(|v| v.as_str())
                    .map(|s| loc_parts(s).get(2).cloned().unwrap_or_default())
                    .unwrap_or_default();
                if let Some(o) = curr.as_object_mut() {
                    o.insert(
                        "matched_ref".into(),
                        json!(format!("{cs}:{ca}:{first}-{cs}:{ca}:{last}")),
                    );
                }
            }
            let cs_sub = curr.get("sub_segments").and_then(|v| v.as_array()).cloned().unwrap_or_default();
            let ns_sub = nxt.get("sub_segments").and_then(|v| v.as_array()).cloned().unwrap_or_default();
            if !cs_sub.is_empty() && !ns_sub.is_empty() {
                let mut all = cs_sub.clone();
                all.extend(ns_sub.iter().cloned());
                if let Some(o) = curr.as_object_mut() {
                    o.insert("sub_segments".into(), Value::Array(all));
                }
            } else if cs_sub.is_empty() && !ns_sub.is_empty() {
                if let Some(o) = curr.as_object_mut() {
                    o.insert("sub_segments".into(), Value::Array(ns_sub.clone()));
                }
            }
            i += 1;
        }
        merged.push(curr);
        i += 1;
    }
    merged
}

/// Apply the qiraat mapping from in-memory JSON strings.
#[cfg(feature = "wasm")]
pub fn apply_from_str(
    segments: &[Value],
    qiraat: &str,
    mapping_json: Option<&str>,
    surah_info_json: Option<&str>,
) -> Result<Vec<Value>, String> {
    let mapper = QiraatMapper::load_from_str(qiraat, mapping_json, surah_info_json)?;
    if mapper.is_identity {
        return Ok(segments.to_vec());
    }
    Ok(mapper.remap_segments(segments))
}

/// Apply the qiraat mapping to a segment list when the requested qiraat is not Hafs.
#[cfg(feature = "native")]
pub fn apply(segments: &[Value], qiraat: &str, data_dir: &str) -> Result<Vec<Value>, String> {
    let mapper = QiraatMapper::load(qiraat, data_dir)?;
    if mapper.is_identity {
        return Ok(segments.to_vec());
    }
    Ok(mapper.remap_segments(segments))
}
