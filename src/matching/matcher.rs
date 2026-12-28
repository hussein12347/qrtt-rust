//! Ayah packaging and word/onset refinement (mirrors matching/matcher.py).

use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use super::kernels::global_viterbi;
use super::phonetics::{deletion_costs, insertion_costs};
use super::reference::SurahReferenceData;
use crate::np::round_dec;

#[derive(Clone, Debug, Default)]
pub struct Tok {
    pub phoneme: String,
    pub start: f64,
    pub end: f64,
    pub confidence: f64,
    pub peak_frame: Option<i64>,
    pub peak_timestamp: Option<f64>,
    pub raw_start: Option<f64>,
    pub raw_end: Option<f64>,
    pub is_recovered: bool,
}

pub fn tok_to_dict(t: &Tok) -> Value {
    let mut m = serde_json::Map::new();
    m.insert("phoneme".into(), json!(t.phoneme));
    m.insert("start".into(), json!(round_dec(t.start, 3)));
    m.insert("end".into(), json!(round_dec(t.end, 3)));
    if t.is_recovered {
        m.insert("is_recovered".into(), json!(true));
    }
    if let Some(ts) = t.peak_timestamp {
        m.insert("peak_timestamp".into(), json!(round_dec(ts, 3)));
    }
    if let Some(pf) = t.peak_frame {
        m.insert("peak_frame".into(), json!(pf));
    }
    Value::Object(m)
}

#[derive(Clone, Debug)]
pub struct MatchConfig {
    pub cost_substitution: f64,
    pub cost_deletion: f64,
    pub cost_insertion: f64,
    pub acoustic_confusion_cost: f64,
    pub wrap_penalty: f64,
    pub wrap_span_weight: f64,
    pub min_word_coverage: f64,
    pub window_back_words: usize,
    pub window_pad_words: usize,
    pub window_forward_words: usize,
    pub min_phonemes_per_word: f64,
    pub word_boundary_tolerance_s: f64,
}

impl Default for MatchConfig {
    fn default() -> Self {
        Self {
            cost_substitution: 1.0,
            cost_deletion: 1.0,
            cost_insertion: 0.75,
            acoustic_confusion_cost: 0.25,
            wrap_penalty: 0.80,
            wrap_span_weight: 0.05,
            min_word_coverage: 0.35,
            window_back_words: 2,
            window_pad_words: 150,
            window_forward_words: 30,
            min_phonemes_per_word: 4.0,
            word_boundary_tolerance_s: 0.0,
        }
    }
}

fn build_qword(rw: &super::reference::RefWord, tokens: &[Tok], score: f64) -> Value {
    let r_start = tokens[0].raw_start.unwrap_or(tokens[0].start);
    let r_end = tokens[tokens.len() - 1].raw_end.unwrap_or(tokens[tokens.len() - 1].end);
    json!({
        "word": rw.uthmani,
        "location": rw.location,
        "ref": rw.phoneme,
        "start": round_dec(tokens[0].start, 3),
        "end": round_dec(tokens[tokens.len() - 1].end, 3),
        "score": round_dec(score, 2),
        "phonemes": tokens.iter().map(tok_to_dict).collect::<Vec<_>>(),
        "raw_start": round_dec(r_start, 3),
        "raw_end": round_dec(r_end, 3),
        "is_repetition": false,
    })
}

pub fn align_and_package_ayahs(
    aligned_tokens: &[Tok],
    ref_data: &SurahReferenceData,
    start_word_index: usize,
    target_end_ayah: Option<i32>,
    cfg: &MatchConfig,
) -> Vec<Value> {
    if aligned_tokens.is_empty() || ref_data.num_words == 0 {
        return Vec::new();
    }
    let total_tokens = aligned_tokens.len();
    let asr_str: String = aligned_tokens.iter().map(|t| t.phoneme.as_str()).collect();

    let mut char_to_tok: Vec<usize> = Vec::new();
    for (idx, t) in aligned_tokens.iter().enumerate() {
        for _ in 0..t.phoneme.chars().count() {
            char_to_tok.push(idx);
        }
    }
    char_to_tok.push(total_tokens);

    let word_count = ref_data.num_words;
    let win_back = cfg.window_back_words;
    let win_pad = cfg.window_pad_words;
    let win_forward = cfg.window_forward_words;
    let min_phonemes_per_word = cfg.min_phonemes_per_word.max(1.0);
    let win_start = start_word_index.saturating_sub(win_back);

    let m_chars = asr_str.chars().count();
    let est_words = ((m_chars as f64) / min_phonemes_per_word).ceil() as usize + win_pad;
    let min_required_end = start_word_index + est_words;

    let win_end = match target_end_ayah {
        Some(te) if ref_data.ayah_to_words.contains_key(&te) => {
            let last = *ref_data.ayah_to_words.get(&te).unwrap().last().unwrap();
            let target_end_word = last + 1;
            word_count.min(min_required_end.max(target_end_word + win_forward))
        }
        _ => word_count.min(min_required_end),
    };

    let p_start = ref_data.word_boundaries[win_start];
    let p_end = if win_end < word_count {
        ref_data.word_boundaries[win_end]
    } else {
        ref_data.flat_phone_to_word.len()
    };
    if p_end <= p_start {
        return Vec::new();
    }
    let all_chars: Vec<char> = ref_data.full_phonemes.chars().collect();
    let sub_r: Vec<char> = all_chars[p_start..p_end].to_vec();
    let n = sub_r.len();
    if n == 0 {
        return Vec::new();
    }
    let sub_phone_to_word: Vec<i32> = ref_data.flat_phone_to_word[p_start..p_end].to_vec();

    let p_codes: Vec<i32> = asr_str.chars().map(|c| c as i32).collect();
    let r_codes: Vec<i32> = sub_r.iter().map(|&c| c as i32).collect();

    let mut word_starts_mask = vec![false; n + 1];
    let mut word_ends_mask = vec![false; n + 1];
    word_starts_mask[0] = true;
    for j in 1..n {
        let d = sub_phone_to_word[j] != sub_phone_to_word[j - 1];
        word_starts_mask[j] = d;
        word_ends_mask[j] = d;
    }
    word_starts_mask[n] = false;
    word_ends_mask[n] = true;

    let ins_costs = insertion_costs(&p_codes, cfg.cost_insertion, cfg.acoustic_confusion_cost);
    let del_costs = deletion_costs(&r_codes, cfg.cost_deletion, cfg.acoustic_confusion_cost);

    let vout = global_viterbi(
        &p_codes,
        &r_codes,
        &sub_phone_to_word,
        &word_starts_mask,
        &word_ends_mask,
        &del_costs,
        &ins_costs,
        cfg.wrap_penalty,
        cfg.wrap_span_weight,
        cfg.acoustic_confusion_cost,
    );
    let char_word_map = vout.char_word_map;
    let char_j_map = vout.char_j_map;

    // word passes
    let mut word_passes: Vec<(i32, i32, i32)> = Vec::new();
    let mut curr_w: i32 = -1;
    let mut span_s: i32 = -1;
    let m = p_codes.len();
    for i in 0..m {
        let w = char_word_map[i];
        let is_jump = i > 0
            && char_j_map[i] >= 0
            && char_j_map[i - 1] >= 0
            && char_j_map[i] < char_j_map[i - 1];
        if w != curr_w || is_jump {
            if curr_w >= 0 && span_s >= 0 {
                word_passes.push((curr_w, span_s, i as i32));
            }
            curr_w = w;
            span_s = if w >= 0 { i as i32 } else { -1 };
        }
    }
    if curr_w >= 0 && span_s >= 0 {
        word_passes.push((curr_w, span_s, m as i32));
    }

    let min_cov = cfg.min_word_coverage;
    let mut skip_next_start_tok: i64 = -1;

    let mut matched_word_tokens: std::collections::BTreeMap<usize, Vec<Vec<Tok>>> =
        std::collections::BTreeMap::new();
    let mut matched_word_scores: std::collections::HashMap<usize, f64> =
        std::collections::HashMap::new();

    for (w, s_char, e_char) in word_passes {
        if e_char > s_char {
            let mut t_s = char_to_tok[s_char as usize];
            let mut t_e = char_to_tok[e_char as usize];
            if skip_next_start_tok >= 0 {
                if t_s as i64 == skip_next_start_tok && t_s + 1 <= t_e {
                    t_s += 1;
                }
                skip_next_start_tok = -1;
            }
            if w >= 0 && (w as usize) < word_count {
                let rw = &ref_data.words[w as usize];
                if (e_char as usize) < m
                    && t_e < total_tokens
                    && char_to_tok[e_char as usize] == char_to_tok[(e_char - 1) as usize]
                {
                    let sph: Vec<char> = aligned_tokens[t_e].phoneme.chars().collect();
                    if sph.len() == 2
                        && AR_SHORT_VOWELS.contains(&sph[1])
                        && sph[0] != sph[1]
                        && rw.phoneme.ends_with(sph[0])
                    {
                        let w_next = char_word_map[e_char as usize];
                        let next_starts = w_next >= 0
                            && (w_next as usize) < word_count
                            && ref_data.words[w_next as usize].phoneme.starts_with(sph[0]);
                        if !next_starts {
                            t_e += 1;
                            skip_next_start_tok = char_to_tok[e_char as usize] as i64;
                        }
                    }
                }
            }
            if t_e > t_s && w >= 0 && (w as usize) < word_count {
                let wu = w as usize;
                let rw = &ref_data.words[wu];
                let ref_len = rw.phoneme.chars().count();
                let w_j_start = (ref_data.word_boundaries[wu] as i64) - (p_start as i64);
                let w_j_end = (ref_data.word_boundaries[wu + 1] as i64) - (p_start as i64);

                let mut covered: std::collections::BTreeSet<i64> = std::collections::BTreeSet::new();
                for i in s_char..e_char {
                    let j = char_j_map[i as usize] as i64;
                    if w_j_start <= j && j < w_j_end {
                        covered.insert(j);
                    }
                }
                let ref_covered = covered.len();
                let coverage = ref_covered as f64 / 1f64.max(ref_len as f64);
                if ref_len <= 2 {
                    if ref_covered < 1 {
                        continue;
                    }
                } else if ref_covered < 2 || coverage < min_cov {
                    continue;
                }

                let w_toks: Vec<Tok> = aligned_tokens[t_s..t_e].to_vec();
                let conf_sum: f64 = w_toks.iter().map(|t| t.confidence).sum();
                let w_conf = conf_sum / w_toks.len() as f64;
                matched_word_scores.insert(wu, round_dec(1.0f64.min(w_conf), 2));
                matched_word_tokens.entry(wu).or_default().push(w_toks);
            }
        }
    }

    if matched_word_tokens.is_empty() {
        return Vec::new();
    }

    let min_w = *matched_word_tokens.keys().next().unwrap();
    let max_w = *matched_word_tokens.keys().last().unwrap();
    let start_ay = if min_w < word_count { ref_data.words[min_w].ayah } else { 1 };
    let end_ay = if max_w < word_count {
        ref_data.words[max_w].ayah
    } else {
        ref_data.words[ref_data.words.len() - 1].ayah
    };

    let mut segments: Vec<Value> = Vec::new();
    let mut seg_number = 1;

    for ay in start_ay..=end_ay {
        let ay_word_idx: Vec<usize> = match ref_data.ayah_to_words.get(&ay) {
            Some(v) => v.clone(),
            None => continue,
        };
        if ay_word_idx.is_empty() {
            continue;
        }

        let mut qwords: Vec<Value> = Vec::new();
        let mut has_repeated = false;

        for &w_idx in &ay_word_idx {
            if let Some(passes) = matched_word_tokens.get(&w_idx) {
                if passes.len() > 1 {
                    has_repeated = true;
                }
                let chosen = passes.last().unwrap();
                let score = *matched_word_scores.get(&w_idx).unwrap_or(&1.0);
                qwords.push(build_qword(&ref_data.words[w_idx], chosen, score));
            }
        }

        if qwords.is_empty() {
            continue;
        }

        if has_repeated && qwords.len() > 1 {
            let mut chosen_tokens: Vec<(usize, Vec<Tok>)> = Vec::new();
            let mut next_start = f64::INFINITY;
            for &w_idx in ay_word_idx.iter().rev() {
                let passes = match matched_word_tokens.get(&w_idx) {
                    Some(p) => p,
                    None => continue,
                };
                if passes.is_empty() {
                    continue;
                }
                let word_tol = cfg.word_boundary_tolerance_s;
                let valid: Vec<&Vec<Tok>> = passes
                    .iter()
                    .filter(|p| {
                        !p.is_empty()
                            && p[p.len() - 1].end <= next_start + word_tol
                    })
                    .collect();
                let chosen = if !valid.is_empty() { valid[valid.len() - 1] } else { &passes[0] };
                chosen_tokens.push((w_idx, chosen.clone()));
                if !chosen.is_empty() {
                    next_start = chosen[0].start;
                }
            }
            chosen_tokens.reverse();
            qwords = chosen_tokens
                .iter()
                .map(|(w_idx, p)| {
                    let score = *matched_word_scores.get(w_idx).unwrap_or(&1.0);
                    build_qword(&ref_data.words[*w_idx], p, score)
                })
                .collect();
        }

        // pass grouping
        let mut passes: Vec<(Vec<Value>, bool)> = Vec::new();
        if has_repeated {
            let mut all_instances: Vec<(usize, Value)> = Vec::new();
            for &w_idx in &ay_word_idx {
                if let Some(ps) = matched_word_tokens.get(&w_idx) {
                    for p in ps {
                        if !p.is_empty() {
                            let score = *matched_word_scores.get(&w_idx).unwrap_or(&1.0);
                            all_instances.push((w_idx, build_qword(&ref_data.words[w_idx], p, score)));
                        }
                    }
                }
            }
            all_instances.sort_by(|a, b| {
                let sa = a.1.get("start").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let sb = b.1.get("start").and_then(|v| v.as_f64()).unwrap_or(0.0);
                sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut current_pass: Vec<Value> = Vec::new();
            let mut prev_w_idx: i64 = -1;
            for (w_idx, inst) in all_instances {
                if !current_pass.is_empty() && (w_idx as i64) <= prev_w_idx {
                    let is_rep = !passes.is_empty();
                    passes.push((current_pass.clone(), is_rep));
                    current_pass.clear();
                }
                current_pass.push(inst);
                prev_w_idx = w_idx as i64;
            }
            if !current_pass.is_empty() {
                let is_rep = !passes.is_empty();
                passes.push((current_pass, is_rep));
            }
        } else {
            passes.push((qwords.clone(), false));
        }

        let mut sub_segs: Vec<Value> = Vec::new();
        let mut seen_locations: std::collections::HashSet<String> = std::collections::HashSet::new();

        let build_sub = |pass_words: &[Value], is_rep: bool, num: usize| -> Value {
            let mut text_parts: Vec<String> = Vec::new();
            for w in pass_words {
                let mut s = String::new();
                if let Some(phs) = w.get("phonemes").and_then(|v| v.as_array()) {
                    for p in phs {
                        if let Some(txt) = p.get("phoneme").and_then(|v| v.as_str()) {
                            s.push_str(txt);
                        }
                    }
                }
                if !s.is_empty() {
                    text_parts.push(s);
                }
            }
            let start = pass_words[0].get("start").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let end = pass_words[pass_words.len() - 1]
                .get("end")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);
            let loc_first = pass_words[0].get("location").and_then(|v| v.as_str()).unwrap_or("");
            let loc_last = pass_words[pass_words.len() - 1]
                .get("location")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            json!({
                "sub_segment_number": num,
                "start_time": start,
                "end_time": end,
                "text": text_parts.join(" "),
                "words_range": format!("{loc_first}-{loc_last}"),
                "is_repetition": is_rep,
                "words": pass_words,
            })
        };

        for (mut pass_words, _is_rep) in passes.clone() {
            if pass_words.is_empty() {
                continue;
            }
            let is_rep_chunk = has_repeated
                && pass_words.iter().any(|w| {
                    w.get("location")
                        .and_then(|v| v.as_str())
                        .map(|l| seen_locations.contains(l))
                        .unwrap_or(false)
                });
            for w in pass_words.iter_mut() {
                let loc = w.get("location").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let mark = has_repeated && !loc.is_empty() && seen_locations.contains(&loc);
                if let Some(obj) = w.as_object_mut() {
                    obj.insert("is_repetition".into(), json!(mark));
                }
                if !loc.is_empty() {
                    seen_locations.insert(loc);
                }
            }
            let num = sub_segs.len() + 1;
            let sub = build_sub(&pass_words, is_rep_chunk, num);
            sub_segs.push(sub);
        }

        let mut sub_segments: Option<Value> = None;
        let mut repeated_ranges: Option<Value> = None;
        let mut repeated_text: Option<Value> = None;
        if has_repeated && !sub_segs.is_empty() {
            sub_segments = Some(Value::Array(sub_segs.clone()));
            let rr: Vec<Value> = sub_segs
                .iter()
                .filter(|s| s.get("is_repetition").and_then(|v| v.as_bool()).unwrap_or(false))
                .map(|s| s.get("words_range").cloned().unwrap_or(Value::Null))
                .collect();
            let rt: Vec<Value> = sub_segs
                .iter()
                .filter(|s| s.get("is_repetition").and_then(|v| v.as_bool()).unwrap_or(false))
                .map(|s| s.get("text").cloned().unwrap_or(Value::Null))
                .collect();
            if !rr.is_empty() {
                repeated_ranges = Some(Value::Array(rr));
                repeated_text = Some(Value::Array(rt));
            }
        }

        let (seg_start, seg_end) = if let Some(ss) = sub_segments.as_ref() {
            let arr = ss.as_array().unwrap();
            (
                arr[0].get("start_time").and_then(|v| v.as_f64()).unwrap_or(0.0),
                arr[arr.len() - 1]
                    .get("end_time")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0),
            )
        } else if !qwords.is_empty() {
            (
                qwords[0].get("start").and_then(|v| v.as_f64()).unwrap_or(0.0),
                qwords[qwords.len() - 1]
                    .get("end")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0),
            )
        } else {
            (0.0, 0.0)
        };

        let matched_ref = format!("{}:{}:1-{}:{}:{}", ref_data.surah, ay, ref_data.surah, ay, ay_word_idx.len());

        segments.push(json!({
            "segment_number": seg_number,
            "ayah": ay,
            "surah_number": ref_data.surah,
            "start_time": round_dec(seg_start, 3),
            "end_time": round_dec(seg_end, 3),
            "matched_ref": matched_ref,
            "words": qwords,
            "repeated_ranges": repeated_ranges,
            "repeated_text": repeated_text,
            "sub_segments": sub_segments,
            "intro": Value::Null,
        }));
        seg_number += 1;
    }

    segments
}
pub const ISTIAADHA_TEXT: &str = "\u{623}\u{64e}\u{639}\u{64f}\u{648}\u{630}\u{64f}\u{20}\u{628}\u{650}\u{671}\u{644}\u{644}\u{651}\u{64e}\u{647}\u{650}\u{20}\u{645}\u{650}\u{646}\u{64e}\u{20}\u{671}\u{644}\u{634}\u{651}\u{64e}\u{64a}\u{652}\u{637}\u{64e}\u{640}\u{670}\u{646}\u{650}\u{20}\u{671}\u{644}\u{631}\u{651}\u{64e}\u{62c}\u{650}\u{64a}\u{645}\u{650}";
pub const ISTIAADHA_PH: &str = "\u{621}\u{64e}\u{639}\u{64f}\u{6e5}\u{6e5}\u{630}\u{64f}\u{628}\u{650}\u{644}\u{644}\u{64e}\u{627}\u{627}\u{647}\u{650}\u{645}\u{650}\u{646}\u{64e}\u{634}\u{634}\u{64e}\u{64a}\u{637}\u{64e}\u{627}\u{627}\u{646}\u{650}\u{631}\u{631}\u{64e}\u{62c}\u{650}\u{6e6}\u{6e6}\u{6e6}\u{6e6}\u{645}";
pub const TAKBEER_TEXT: &str = "\u{627}\u{644}\u{644}\u{651}\u{64e}\u{647}\u{64f}\u{20}\u{623}\u{64e}\u{643}\u{652}\u{628}\u{64e}\u{631}\u{64f}";
pub const TAKBEER_PH: &str = "\u{621}\u{64e}\u{644}\u{644}\u{64e}\u{627}\u{627}\u{647}\u{64f}\u{621}\u{64e}\u{643}\u{687}\u{628}\u{64e}\u{631}";
pub const TASMEE_TEXT: &str = "\u{633}\u{64e}\u{645}\u{650}\u{639}\u{64e}\u{20}\u{627}\u{644}\u{644}\u{651}\u{64e}\u{647}\u{64f}\u{20}\u{644}\u{650}\u{645}\u{64e}\u{646}\u{652}\u{20}\u{62d}\u{64e}\u{645}\u{650}\u{62f}\u{64e}\u{647}\u{64f}";
pub const TASMEE_PH: &str = "\u{633}\u{64e}\u{645}\u{650}\u{639}\u{64e}\u{644}\u{644}\u{64e}\u{627}\u{627}\u{647}\u{64f}\u{644}\u{650}\u{645}\u{64e}\u{6ba}\u{6ba}\u{6ba}\u{62d}\u{64e}\u{645}\u{650}\u{62f}\u{64e}\u{647}";
pub const ISTIAADHA_WORDS: [&str; 5] = ["\u{621}\u{64e}\u{639}\u{64f}\u{6e5}\u{6e5}\u{630}\u{64f}", "\u{628}\u{650}\u{644}\u{644}\u{64e}\u{627}\u{627}\u{647}\u{650}", "\u{645}\u{650}\u{646}\u{64e}", "\u{634}\u{634}\u{64e}\u{64a}\u{637}\u{64e}\u{627}\u{627}\u{646}\u{650}", "\u{631}\u{631}\u{64e}\u{62c}\u{650}\u{6e6}\u{6e6}\u{6e6}\u{6e6}\u{645}"];
pub const ISTIAADHA_TEXTS: [&str; 5] = ["\u{623}\u{64e}\u{639}\u{64f}\u{648}\u{630}\u{64f}", "\u{628}\u{650}\u{671}\u{644}\u{644}\u{651}\u{64e}\u{647}\u{650}", "\u{645}\u{650}\u{646}\u{64e}", "\u{671}\u{644}\u{634}\u{651}\u{64e}\u{64a}\u{652}\u{637}\u{64e}\u{640}\u{670}\u{646}\u{650}", "\u{671}\u{644}\u{631}\u{651}\u{64e}\u{62c}\u{650}\u{64a}\u{645}\u{650}"];
pub const ISTIAADHA_AYA: &str = "\u{30}\u{3a}\u{31}";
pub const TAKBEER_WORDS: [&str; 2] = ["\u{621}\u{64e}\u{644}\u{644}\u{64e}\u{627}\u{627}\u{647}\u{64f}", "\u{621}\u{64e}\u{643}\u{687}\u{628}\u{64e}\u{631}"];
pub const TAKBEER_TEXTS: [&str; 2] = ["\u{627}\u{644}\u{644}\u{651}\u{64e}\u{647}\u{64f}", "\u{623}\u{64e}\u{643}\u{652}\u{628}\u{64e}\u{631}\u{64f}"];
pub const TAKBEER_AYA: &str = "\u{30}\u{3a}\u{32}";
pub const TASMEE_WORDS: [&str; 4] = ["\u{633}\u{64e}\u{645}\u{650}\u{639}\u{64e}", "\u{644}\u{644}\u{64e}\u{627}\u{627}\u{647}\u{64f}", "\u{644}\u{650}\u{645}\u{64e}\u{6ba}\u{6ba}\u{6ba}", "\u{62d}\u{64e}\u{645}\u{650}\u{62f}\u{64e}\u{647}"];
pub const TASMEE_TEXTS: [&str; 4] = ["\u{633}\u{64e}\u{645}\u{650}\u{639}\u{64e}", "\u{627}\u{644}\u{644}\u{651}\u{64e}\u{647}\u{64f}", "\u{644}\u{650}\u{645}\u{64e}\u{646}\u{652}", "\u{62d}\u{64e}\u{645}\u{650}\u{62f}\u{64e}\u{647}\u{64f}"];
pub const TASMEE_AYA: &str = "\u{30}\u{3a}\u{33}";

fn preamble_ref(aya: &str, texts: &[&str], words: &[&str]) -> SurahReferenceData {
    let mut m = serde_json::Map::new();
    m.insert(
        aya.to_string(),
        json!({"aya_text": texts.join(" "), "aya_phonemes_list": words}),
    );
    SurahReferenceData::new(0, &m)
}

pub fn preamble_refs() -> (SurahReferenceData, SurahReferenceData, SurahReferenceData) {
    (
        preamble_ref(ISTIAADHA_AYA, &ISTIAADHA_TEXTS, &ISTIAADHA_WORDS),
        preamble_ref(TAKBEER_AYA, &TAKBEER_TEXTS, &TAKBEER_WORDS),
        preamble_ref(TASMEE_AYA, &TASMEE_TEXTS, &TASMEE_WORDS),
    )
}

pub fn slice_preamble_match(
    pattern: &str,
    tokens: &[Tok],
    max_dist: Option<i32>,
    max_error_ratio: f64,
) -> (Option<(f64, f64, Vec<Tok>)>, Vec<Tok>) {
    if tokens.is_empty() {
        return (None, tokens.to_vec());
    }
    let plen = pattern.chars().count();
    let head_len = tokens.len().min(plen + 30);
    let head_str: String = tokens[..head_len].iter().map(|t| t.phoneme.as_str()).collect();
    let max_d = max_dist.unwrap_or_else(|| 2.max((plen as f64 * max_error_ratio) as i32));

    let matches = super::detector::find_near_matches(
        pattern,
        &super::detector::str_to_codes(&head_str),
        max_d,
    );
    if let Some(m) = matches.first() {
        if m.start <= 14 {
            let mut consumed = 0usize;
            let mut start_tok_idx = 0usize;
            let mut start_t: Option<f64> = None;
            let mut end_t: Option<f64> = None;
            let mut k = tokens.len();
            for (idx, tok) in tokens.iter().enumerate() {
                consumed += tok.phoneme.chars().count();
                if start_t.is_none() && consumed > m.start {
                    start_t = Some(tok.start);
                    start_tok_idx = idx;
                }
                if consumed >= m.end {
                    end_t = Some(tok.end);
                    k = idx + 1;
                    break;
                }
            }
            let matched = tokens[start_tok_idx..k].to_vec();
            let st = start_t.unwrap_or_else(|| {
                if matched.is_empty() {
                    tokens[0].start
                } else {
                    matched[0].start
                }
            });
            let et = end_t.unwrap_or_else(|| {
                if matched.is_empty() {
                    tokens[tokens.len() - 1].end
                } else {
                    matched[matched.len() - 1].end
                }
            });
            return (Some((st, et, matched)), tokens[k..].to_vec());
        }
    }
    (None, tokens.to_vec())
}

/// QuranWord.to_dict(): the compact form used inside the intro preamble.
fn qword_to_dict(w: &Value) -> Value {
    let mut m = serde_json::Map::new();
    for k in ["word", "location", "ref", "start", "end", "score", "phonemes"] {
        if let Some(v) = w.get(k) {
            m.insert(k.to_string(), v.clone());
        }
    }
    if w.get("is_repetition").and_then(|v| v.as_bool()).unwrap_or(false) {
        m.insert("is_repetition".into(), json!(true));
    }
    Value::Object(m)
}

fn word_dict_phonemes(w: &Value) -> String {
    let mut s = String::new();
    if let Some(phs) = w.get("phonemes").and_then(|v| v.as_array()) {
        for p in phs {
            if let Some(txt) = p.get("phoneme").and_then(|v| v.as_str()) {
                s.push_str(txt);
            }
        }
    }
    s
}

struct IntroAcc {
    words: Vec<Value>,
    texts: Vec<String>,
    starts: Vec<f64>,
    ends: Vec<f64>,
}

fn preamble_match_and_align(
    pattern: &str,
    refd: &SurahReferenceData,
    max_dist: Option<i32>,
    curr: &mut Vec<Tok>,
    acc: &mut IntroAcc,
    cfg: &MatchConfig,
) {
    let (res, rest) = slice_preamble_match(pattern, curr, max_dist, 0.28);
    *curr = rest;
    if let Some((st, et, toks)) = res {
        acc.starts.push(st);
        acc.ends.push(et);
        let segs = align_and_package_ayahs(&toks, refd, 0, None, cfg);
        if let Some(seg0) = segs.first() {
            let subs = seg0.get("sub_segments").and_then(|v| v.as_array()).cloned();
            if let Some(subs) = subs {
                for sub in subs {
                    if let Some(txt) = sub.get("text").and_then(|v| v.as_str()) {
                        acc.texts.push(txt.to_string());
                    }
                    if let Some(ws) = sub.get("words").and_then(|v| v.as_array()) {
                        for w in ws {
                            acc.words.push(qword_to_dict(w));
                        }
                    }
                }
            } else if let Some(ws) = seg0.get("words").and_then(|v| v.as_array()) {
                if !ws.is_empty() {
                    let joined: Vec<String> =
                        ws.iter().map(word_dict_phonemes).filter(|s| !s.is_empty()).collect();
                    acc.texts.push(joined.join(" "));
                    for w in ws {
                        acc.words.push(qword_to_dict(w));
                    }
                }
            }
        }
    }
}

pub fn extract_opening_preamble(
    aligned_tokens: &[Tok],
    surah: i32,
    start_ayah: i32,
    ref_surah_1: &SurahReferenceData,
    cfg: &MatchConfig,
) -> (Option<Value>, Vec<Tok>) {
    if aligned_tokens.is_empty() {
        return (None, aligned_tokens.to_vec());
    }
    let (ist_ref, tak_ref, tas_ref) = preamble_refs();
    let mut curr: Vec<Tok> = aligned_tokens.to_vec();
    let mut acc = IntroAcc {
        words: Vec::new(),
        texts: Vec::new(),
        starts: Vec::new(),
        ends: Vec::new(),
    };

    let excluded = super::phonetics::PRAYER_EXCLUDED_VERSES
        .iter()
        .any(|&(s, a)| s == surah && a == start_ayah);
    if !excluded {
        for _ in 0..6 {
            let prev_len = curr.len();
            preamble_match_and_align(TAKBEER_PH, &tak_ref, Some(3), &mut curr, &mut acc, cfg);
            if curr.len() < prev_len {
                continue;
            }
            preamble_match_and_align(TASMEE_PH, &tas_ref, Some(5), &mut curr, &mut acc, cfg);
            if curr.len() < prev_len {
                continue;
            }
            break;
        }
    }

    preamble_match_and_align(ISTIAADHA_PH, &ist_ref, None, &mut curr, &mut acc, cfg);

    if surah != 1 && surah != 9 {
        if let Some(idxs) = ref_surah_1.ayah_to_words.get(&1) {
            let basmalah_ph: String = idxs
                .iter()
                .map(|&i| ref_surah_1.words[i].phoneme.as_str())
                .collect();
            preamble_match_and_align(&basmalah_ph, ref_surah_1, None, &mut curr, &mut acc, cfg);
        }
    }

    if !acc.texts.is_empty() {
        let start = acc.starts.iter().cloned().fold(f64::INFINITY, f64::min);
        let end = acc.ends.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let intro = json!({
            "start": round_dec(start, 3),
            "end": round_dec(end, 3),
            "transcribed_text": acc.texts.join(" "),
            "words": acc.words,
        });
        return (Some(intro), curr);
    }
    (None, curr)
}

// ---------------------------------------------------------------- word/onset refinement

pub type HeldMap = HashMap<(Option<i64>, String), f64>;

const FRAME_STEP: f64 = 0.04;

// ---------------------------------------------------------------------------
// Character classes (matcher.py module constants)
// ---------------------------------------------------------------------------

fn is_ar_diacritic(c: char) -> bool {
    matches!(
        c as u32,
        0x64b..=0x657 | 0x670 | 0x6df | 0x6e1 | 0x6e2 | 0x6ed | 0x6e5 | 0x6e6
    )
}

fn is_idgham_diac(c: char) -> bool {
    matches!(c as u32, 0x64b..=0x65f | 0x670 | 0x640 | 0x6d6..=0x6ed)
}

const AR_SHORT_VOWELS: [char; 3] = ['\u{64e}', '\u{64f}', '\u{650}'];
const TANWEEN: [char; 3] = ['\u{64b}', '\u{64c}', '\u{64d}'];
const TANWEEN_MARKS: [char; 3] = ['\u{64b}', '\u{64c}', '\u{64d}'];
const SUKUN_MARKS: [char; 2] = ['\u{652}', '\u{6e1}'];
const HAMZAT_WASL: char = '\u{671}';
const PURE_MADD_BASE: &str = "\u{627}\u{648}\u{64a}\u{6e5}\u{6e6}\u{640}";

const VOICELESS_OBSTRUENT_CONSONANTS: &str = "صخثكشفقسطتحس";
const VOICELESS_FRICATIVE_CONSONANTS: &str = "فشصسثحخ";
const PLOSIVE_ENDINGS: &str = "قتطكدبج";
const CLOSING_ONSET_EXTRA: &str = "جمضظ";
const STOP_FRIC_ENDINGS: &str = "تكقطدبجفسشخحذزثصضظ";
const VOWEL_OR_MADD_ENDINGS: &str = "اويۦۥ\u{64e}\u{64f}\u{650}";
const VOICED_IKHFA_RELEASES: &str = "دطجذزظ";
const SONORANT_MEL_ONSETS: &str = "ملنعيهرذز";
const MADD_VOWEL_TOKENS: [&str; 6] = ["اا", "اااا", "ۦۦ", "ۦۦۦۦ", "ۥۥ", "ۥۥۥۥ"];
const MADD_SUFFIX_TOKENS: [&str; 6] = ["اااا", "اا", "ۥۥۥۥ", "ۥۥ", "ۦۦۦۦ", "ۦۦ"];

fn is_vowel_mark(c: char) -> bool {
    matches!(c as u32, 0x64e | 0x64f | 0x650 | 0x64b | 0x64c | 0x64d | 0x670)
}

// ---------------------------------------------------------------------------
// Small numeric helpers
// ---------------------------------------------------------------------------

fn ri(x: f64) -> i64 {
    x.round_ties_even() as i64
}

fn r3(x: f64) -> f64 {
    round_dec(x, 3)
}

fn pct(vals: &[f32], q: f64) -> f64 {
    let mut v = vals.to_vec();
    crate::np::percentile_linear(&mut v, q) as f64
}

fn argmin(v: &[f32]) -> usize {
    let mut bi = 0usize;
    for i in 1..v.len() {
        if v[i] < v[bi] {
            bi = i;
        }
    }
    bi
}

fn maxv(v: &[f32]) -> f32 {
    let mut m = f32::NEG_INFINITY;
    for &x in v {
        if x > m {
            m = x;
        }
    }
    m
}

fn minv(v: &[f32]) -> f32 {
    let mut m = f32::INFINITY;
    for &x in v {
        if x < m {
            m = x;
        }
    }
    m
}

fn mean(v: &[f32]) -> f64 {
    crate::np::mean_f32(v) as f64
}

// ---------------------------------------------------------------------------
// Word access (segments are serde_json values shaped like dataclasses.asdict)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WordRef {
    pub seg: usize,
    pub sub: Option<usize>,
    pub w: usize,
}

pub fn wget(segs: &[Value], r: WordRef) -> &Value {
    match r.sub {
        None => &segs[r.seg]["words"][r.w],
        Some(s) => &segs[r.seg]["sub_segments"][s]["words"][r.w],
    }
}

pub fn wget_mut<'a>(segs: &'a mut [Value], r: WordRef) -> &'a mut Value {
    match r.sub {
        None => &mut segs[r.seg]["words"][r.w],
        Some(s) => &mut segs[r.seg]["sub_segments"][s]["words"][r.w],
    }
}

fn fnum(w: &Value, k: &str) -> f64 {
    w.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0)
}

fn fnum_or(w: &Value, k: &str, d: f64) -> f64 {
    w.get(k).and_then(|v| v.as_f64()).unwrap_or(d)
}

fn sstr<'a>(w: &'a Value, k: &str) -> &'a str {
    w.get(k).and_then(|v| v.as_str()).unwrap_or("")
}

fn phs(w: &Value) -> &[Value] {
    w.get("phonemes")
        .and_then(|v| v.as_array())
        .map(|a| a.as_slice())
        .unwrap_or(&[])
}

fn tph(tok: &Value) -> &str {
    tok.get("phoneme").and_then(|v| v.as_str()).unwrap_or("")
}

fn tstart(tok: &Value, d: f64) -> f64 {
    tok.get("start").and_then(|v| v.as_f64()).unwrap_or(d)
}

fn tend(tok: &Value, d: f64) -> f64 {
    tok.get("end").and_then(|v| v.as_f64()).unwrap_or(d)
}

fn tpeak(tok: &Value, d: f64) -> f64 {
    tok.get("peak_timestamp").and_then(|v| v.as_f64()).unwrap_or(d)
}

fn peak_frame_of(tok: &Value) -> Option<i64> {
    tok.get("peak_frame").and_then(|v| v.as_i64())
}

fn held_lookup(map: &HeldMap, tok: &Value) -> Option<f64> {
    map.get(&(peak_frame_of(tok), tph(tok).to_string())).copied()
}

fn first_ch(s: &str) -> Option<char> {
    s.chars().next()
}

fn last_ch(s: &str) -> Option<char> {
    s.chars().next_back()
}

fn last4(s: &str) -> Vec<char> {
    let v: Vec<char> = s.chars().collect();
    let n = v.len();
    if n <= 4 {
        v
    } else {
        v[n - 4..].to_vec()
    }
}

// ---------------------------------------------------------------------------
// Word text / phoneme classifiers
// ---------------------------------------------------------------------------

fn strip_ar_marks(text: &str) -> String {
    text.chars().filter(|&c| !is_ar_diacritic(c)).collect()
}

fn ends_sakin_letter(word: &str, letter: char) -> bool {
    let base = strip_ar_marks(word);
    if !base.ends_with(letter) {
        return false;
    }
    let wc: Vec<char> = word.chars().collect();
    let pos = match wc.iter().rposition(|&c| c == letter) {
        Some(p) => p,
        None => return false,
    };
    !wc[pos + 1..]
        .iter()
        .any(|&c| AR_SHORT_VOWELS.contains(&c) || TANWEEN.contains(&c))
}

fn is_geminate_consonant_token(phoneme: &str) -> bool {
    let ch: Vec<char> = phoneme.chars().collect();
    if ch.len() < 2 || phoneme.starts_with('<') {
        return false;
    }
    let uniq: HashSet<char> = ch.iter().cloned().collect();
    if PURE_MADD_BASE.contains(ch[0]) && uniq.len() == 1 {
        return false;
    }
    ch[0] == ch[1] || phoneme.contains('ں') || phoneme.contains('۾')
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Direct,
    CrossAyahWm,
    CrossAyahDroppedLam,
}

fn first_base_cons(r_base: &[char]) -> Option<char> {
    if r_base.is_empty() {
        return None;
    }
    if r_base[0] != HAMZAT_WASL {
        Some(r_base[0])
    } else if r_base.len() > 1 {
        Some(r_base[1])
    } else {
        None
    }
}

fn should_refine_wasl_geminate(pw: &Value, cw: &Value) -> bool {
    let pphs = phs(pw);
    let cphs = phs(cw);
    if pphs.is_empty() || cphs.is_empty() {
        return false;
    }
    let cph0 = tph(&cphs[0]);
    if !is_geminate_consonant_token(cph0) {
        return false;
    }
    let left_uth = sstr(pw, "word");
    let right_uth = sstr(cw, "word");
    let right_ref = sstr(cw, "ref");
    if left_uth.is_empty() || right_uth.is_empty() {
        return false;
    }
    let l_base = strip_ar_marks(left_uth);
    let r_base_s = strip_ar_marks(right_uth);
    if l_base.is_empty() || r_base_s.is_empty() {
        return false;
    }
    let r_base: Vec<char> = r_base_s.chars().collect();

    let l_ends_tanween = last4(left_uth).iter().any(|c| TANWEEN.contains(c));
    let l_ends_sakin_nun = ends_sakin_letter(left_uth, 'ن');
    let l_ends_sakin_lam = ends_sakin_letter(left_uth, 'ل');
    let l_ends_sakin_mim = ends_sakin_letter(left_uth, 'م');

    let has_hamzat_wasl = right_uth.starts_with(HAMZAT_WASL)
        || (r_base.len() >= 2
            && r_base[0] == 'ا'
            && !right_ref.is_empty()
            && !right_ref.starts_with('ء'));

    if has_hamzat_wasl {
        if l_ends_tanween || l_ends_sakin_nun {
            return false;
        }
        if l_ends_sakin_mim && (r_base[0] == 'م' || r_base[0] == 'ب') {
            return false;
        }
        return true;
    }

    if let Some(frc) = first_base_cons(&r_base) {
        if ends_sakin_letter(left_uth, frc) {
            return false;
        }
    }

    if let Some(c0) = first_ch(cph0) {
        if c0 == 'ل' || c0 == 'ر' {
            if let Some(frc) = first_base_cons(&r_base) {
                if frc == 'ل' || frc == 'ر' {
                    if l_ends_tanween || l_ends_sakin_nun {
                        return true;
                    }
                    if l_ends_sakin_lam && frc == 'ر' {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn is_cross_ayah_boundary(pw: &Value, cw: &Value) -> bool {
    let ploc: Vec<&str> = sstr(pw, "location").split(':').collect();
    let cloc: Vec<&str> = sstr(cw, "location").split(':').collect();
    if ploc.len() < 3 || cloc.len() < 3 || cloc[2] != "1" {
        return false;
    }
    ploc[0] != cloc[0] || ploc[1] != cloc[1]
}

fn classify_wasl_refinement(pw: &Value, cw: &Value) -> Option<Mode> {
    if should_refine_wasl_geminate(pw, cw) {
        return Some(Mode::Direct);
    }
    if !is_cross_ayah_boundary(pw, cw) {
        return None;
    }
    let pphs = phs(pw);
    let cphs = phs(cw);
    let left_uth = sstr(pw, "word");
    let right_uth = sstr(cw, "word");
    if pphs.is_empty() || cphs.is_empty() || left_uth.is_empty() || right_uth.is_empty() {
        return None;
    }
    if !last4(left_uth).iter().any(|c| TANWEEN.contains(c)) {
        return None;
    }
    let cph0 = tph(&cphs[0]);
    if !is_geminate_consonant_token(cph0) {
        return None;
    }
    let r_base_s = strip_ar_marks(right_uth);
    if r_base_s.is_empty() {
        return None;
    }
    let r_base: Vec<char> = r_base_s.chars().collect();
    let frc = first_base_cons(&r_base);
    let c0 = first_ch(cph0)?;

    if let Some(f) = frc {
        let prev_ref = sstr(pw, "ref");
        if (f == 'و' || f == 'م')
            && c0 == f
            && !prev_ref.ends_with("وو")
            && !prev_ref.ends_with("مم")
        {
            return Some(Mode::CrossAyahWm);
        }
    }

    let curr_ref = sstr(cw, "ref");
    if r_base_s.starts_with('ل') && curr_ref.starts_with('ل') && c0 != 'ل' {
        let after: String = curr_ref.chars().skip(1).collect();
        let after = after.trim_start_matches(|c: char| AR_SHORT_VOWELS.contains(&c));
        if after.starts_with(c0) {
            return Some(Mode::CrossAyahDroppedLam);
        }
    }
    None
}

fn resolve_wasl_peak_time(pw: &Value, mode: Mode) -> f64 {
    let pphs = phs(pw);
    let wstart = fnum(pw, "start");
    let pk = match pphs.last() {
        Some(t) => tpeak(t, wstart),
        None => wstart,
    };
    if mode != Mode::Direct && pphs.len() >= 2 {
        let l_base = strip_ar_marks(sstr(pw, "word"));
        let last_tok = tph(&pphs[pphs.len() - 1]);
        if l_base.ends_with('ا') && (last_tok == "ا" || last_tok == "اا") {
            if let Some(v) = pphs[pphs.len() - 2]
                .get("peak_timestamp")
                .and_then(|x| x.as_f64())
            {
                return v;
            }
        }
    }
    pk
}

fn parse_word_location(loc: &str) -> Option<(i64, i64, i64)> {
    let parts: Vec<&str> = loc.split(':').collect();
    if parts.len() != 3 {
        return None;
    }
    let a = parts[0].parse::<i64>().ok()?;
    let b = parts[1].parse::<i64>().ok()?;
    let c = parts[2].parse::<i64>().ok()?;
    Some((a, b, c))
}

fn is_sequential_word_pair(segs: &[Value], prev: WordRef, cur: WordRef, same_ayah_only: bool) -> bool {
    let pw = wget(segs, prev);
    let cw = wget(segs, cur);
    let lp = match parse_word_location(sstr(pw, "location")) {
        Some(v) => v,
        None => return false,
    };
    let lc = match parse_word_location(sstr(cw, "location")) {
        Some(v) => v,
        None => return false,
    };
    if lp.0 != lc.0 {
        return false;
    }
    if lp.1 == lc.1 && lc.2 == lp.2 + 1 {
        if prev.sub.is_none() && cur.sub.is_none() {
            return true;
        }
        return prev.sub.is_some() && prev.sub == cur.sub && prev.seg == cur.seg;
    }
    if !same_ayah_only && lc.1 == lp.1 + 1 && lc.2 == 1 {
        let p_is_seg_end = match prev.sub {
            None => segs[prev.seg]["words"]
                .as_array()
                .map(|a| a.len() > 0 && a.len() - 1 == prev.w)
                .unwrap_or(false),
            Some(s) => {
                let nsub = segs[prev.seg]["sub_segments"]
                    .as_array()
                    .map(|a| a.len())
                    .unwrap_or(0);
                let nw = segs[prev.seg]["sub_segments"][s]["words"]
                    .as_array()
                    .map(|a| a.len())
                    .unwrap_or(0);
                nsub > 0 && s == nsub - 1 && nw > 0 && prev.w == nw - 1
            }
        };
        let c_is_seg_start = match cur.sub {
            None => cur.w == 0,
            Some(s) => s == 0 && cur.w == 0,
        };
        return p_is_seg_end && c_is_seg_start;
    }
    false
}

fn is_intra_idgham_hold(pw: &Value, cw: &Value) -> bool {
    let cphs = phs(cw);
    let pphs = phs(pw);
    if cphs.is_empty() || pphs.is_empty() {
        return false;
    }
    let c0_ph: Vec<char> = tph(&cphs[0]).chars().collect();
    if c0_ph.len() < 2 || c0_ph[0] != c0_ph[1] {
        return false;
    }
    let w1 = sstr(pw, "word");
    let w2 = sstr(cw, "word");
    if w1.is_empty() || w2.is_empty() {
        return false;
    }
    let mut c2 = None;
    for ch in w2.chars() {
        if !is_idgham_diac(ch) {
            c2 = Some(ch);
            break;
        }
    }
    let c2 = match c2 {
        Some(c) => c,
        None => return false,
    };
    if c2 == HAMZAT_WASL {
        return false;
    }
    if last4(w1).iter().any(|c| TANWEEN_MARKS.contains(c)) {
        return matches!(c2, 'و' | 'ي' | 'م' | 'ن');
    }
    let w1c: Vec<char> = w1.chars().collect();
    let mut i = w1c.len() as i64 - 1;
    let mut trailing: Vec<char> = Vec::new();
    while i >= 0 && is_idgham_diac(w1c[i as usize]) {
        trailing.push(w1c[i as usize]);
        i -= 1;
    }
    if i < 0 {
        return false;
    }
    let c1 = w1c[i as usize];
    let is_sakin = trailing.iter().any(|c| SUKUN_MARKS.contains(c))
        || !trailing.iter().any(|c| is_vowel_mark(*c));
    if !is_sakin {
        return false;
    }
    if c1 == 'ن' && matches!(c2, 'و' | 'ي' | 'م' | 'ن') {
        return true;
    }
    if c1 == 'م' && c2 == 'م' {
        return true;
    }
    c1 == c2 && !matches!(c1, 'ا' | 'ى' | 'و' | 'ي' | 'ل')
}

// ---------------------------------------------------------------------------
// Boundary writers
// ---------------------------------------------------------------------------

fn clamp_left_word_phonemes(segs: &mut [Value], r: WordRef, new_t: f64) {
    let w = wget_mut(segs, r);
    w["end"] = Value::from(new_t);
    if let Some(arr) = w.get_mut("phonemes").and_then(|v| v.as_array_mut()) {
        for tok in arr.iter_mut() {
            if tstart(tok, 0.0) > new_t {
                tok["start"] = Value::from(new_t);
            }
            if tend(tok, 0.0) > new_t {
                tok["end"] = Value::from(new_t);
            }
        }
        if let Some(last) = arr.last_mut() {
            last["end"] = Value::from(new_t);
        }
    }
}

fn update_word_right_boundary(segs: &mut [Value], r: WordRef, new_t: f64) {
    match r.sub {
        Some(s) => {
            let nsub = segs[r.seg]["sub_segments"]
                .as_array()
                .map(|a| a.len())
                .unwrap_or(0);
            let nw = segs[r.seg]["sub_segments"][s]["words"]
                .as_array()
                .map(|a| a.len())
                .unwrap_or(0);
            if nw > 0 && r.w == nw - 1 {
                segs[r.seg]["sub_segments"][s]["end_time"] = Value::from(new_t);
                if nsub > 0 && s == nsub - 1 {
                    segs[r.seg]["end_time"] = Value::from(new_t);
                }
            }
        }
        None => {
            let nw = segs[r.seg]["words"]
                .as_array()
                .map(|a| a.len())
                .unwrap_or(0);
            if nw > 0 && r.w == nw - 1 {
                segs[r.seg]["end_time"] = Value::from(new_t);
            }
        }
    }
}

fn update_adjacent_segment_ends(segs: &mut [Value], prev: WordRef, cur: WordRef, new_t: f64) {
    update_word_right_boundary(segs, prev, new_t);
    match cur.sub {
        Some(s) => {
            let nw = segs[cur.seg]["sub_segments"][s]["words"]
                .as_array()
                .map(|a| a.len())
                .unwrap_or(0);
            if nw > 0 && cur.w == 0 {
                segs[cur.seg]["sub_segments"][s]["start_time"] = Value::from(new_t);
                if s == 0 {
                    segs[cur.seg]["start_time"] = Value::from(new_t);
                }
            }
        }
        None => {
            let nw = segs[cur.seg]["words"]
                .as_array()
                .map(|a| a.len())
                .unwrap_or(0);
            if nw > 0 && cur.w == 0 {
                segs[cur.seg]["start_time"] = Value::from(new_t);
            }
        }
    }
}

fn set_contiguous_word_boundary(segs: &mut [Value], prev: WordRef, cur: WordRef, new_t: f64) {
    clamp_left_word_phonemes(segs, prev, new_t);
    {
        let w = wget_mut(segs, cur);
        w["start"] = Value::from(new_t);
        if let Some(arr) = w.get_mut("phonemes").and_then(|v| v.as_array_mut()) {
            for tok in arr.iter_mut() {
                if tstart(tok, 0.0) < new_t {
                    tok["start"] = Value::from(new_t);
                }
                if tend(tok, 0.0) < new_t {
                    tok["end"] = Value::from(new_t);
                }
            }
            if let Some(first) = arr.first_mut() {
                first["start"] = Value::from(new_t);
                if tpeak(first, new_t) < new_t {
                    first["peak_timestamp"] = Value::from(new_t);
                }
            }
        }
    }
    update_adjacent_segment_ends(segs, prev, cur, new_t);
}

// ---------------------------------------------------------------------------
// 10 ms acoustic dip finders
// ---------------------------------------------------------------------------

fn find_10ms_release_onset(rms10: &[f32], lo_s: f64, hi_s: f64) -> Option<f64> {
    let i0 = ri(lo_s / 0.010).max(0) as usize;
    let i1 = ri(hi_s / 0.010).min(rms10.len() as i64).max(0) as usize;
    if (i1 as i64) - (i0 as i64) < 4 {
        return None;
    }
    let seg = &rms10[i0..i1];
    let n = seg.len();
    let mut best_j: i64 = -1;
    let mut best_jump = -999.0f64;
    for j in 2..n.saturating_sub(2) {
        let a = j.saturating_sub(3);
        let pre_min = minv(&seg[a..j + 1]) as f64;
        let b = (j + 4).min(n);
        let post_mean = mean(&seg[j + 1..b]);
        let jump = post_mean - pre_min;
        if jump > best_jump {
            best_jump = jump;
            best_j = j as i64;
        }
    }
    if best_j >= 0 && best_jump >= 2.5 {
        return Some(r3((i0 as i64 + best_j - 1) as f64 * 0.010));
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn scan_dip(
    rms10: &[f32],
    sa: usize,
    sb: usize,
    left_lvl: f64,
    ref_lvl: f64,
    drop_db: f64,
    is_ikh_fric: bool,
    pw_start: f64,
    v_lo: usize,
    check_post_peak: bool,
) -> Option<f64> {
    if v_lo >= sb {
        return None;
    }
    let min_idx = v_lo + argmin(&rms10[v_lo..sb]);
    if (rms10[min_idx] as f64) > ref_lvl - drop_db {
        return None;
    }
    let thresh = left_lvl - (4.0f64).max(drop_db - 2.0);
    let mut enter = min_idx;
    while enter > sa && (rms10[enter - 1] as f64) <= thresh {
        enter -= 1;
    }
    if check_post_peak {
        let mut exit_i = min_idx;
        while exit_i + 1 < sb && (rms10[exit_i + 1] as f64) <= thresh {
            exit_i += 1;
        }
        let post_peak = if exit_i + 1 < sb {
            maxv(&rms10[exit_i + 1..sb]) as f64
        } else {
            -99.0
        };
        if post_peak >= left_lvl - 2.0 {
            return None;
        }
    }
    let target_idx = if is_ikh_fric { min_idx } else { enter };
    if (sb as i64) - (target_idx as i64) >= 3 && (target_idx as f64) * 0.010 > pw_start {
        return Some(r3(target_idx as f64 * 0.010));
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn find_10ms_closure_dip_entry(
    rms10: &[f32],
    pw: &Value,
    ps: f64,
    drop_db: f64,
    max_pull_s: f64,
    right_win_frames: usize,
    f0_ch: &str,
) -> Option<f64> {
    let pphs = phs(pw);
    if pphs.is_empty() || rms10.is_empty() {
        return None;
    }
    let nlen = rms10.len();
    let last = &pphs[pphs.len() - 1];
    let lph = tph(last);
    if let Some(lc) = last_ch(lph) {
        if STOP_FRIC_ENDINGS.contains(lc) {
            return None;
        }
    }
    let allowed = ["ا", "اا", "ۦ", "ۦۦ", "ۥ", "ۥۥ", "ںںں", "۾۾۾"];
    if let Some(rc) = last_ch(sstr(pw, "ref")) {
        if STOP_FRIC_ENDINGS.contains(rc) && !allowed.contains(&lph) {
            return None;
        }
    }
    let pk_prev = tpeak(last, ps);
    if pk_prev >= ps - 0.060 || (ps - pk_prev) >= 0.500 {
        return None;
    }
    let wstart = fnum(pw, "start");
    let sa = ri((wstart + 0.040).max(pk_prev + 0.020).max(ps - max_pull_s) / 0.010).max(0) as usize;
    let sb = ri(ps / 0.010).min(nlen as i64).max(0) as usize;
    let la = ri(tstart(last, wstart) / 0.010).max(0) as usize;
    let lb = (la + 1).max(sa);
    let ra = sb;
    let rb = (sb + right_win_frames).min(nlen);
    if (sb as i64) - (sa as i64) < 3 || lb <= la || rb <= ra {
        return None;
    }
    let left_lvl = pct(&rms10[la.min(nlen)..lb.min(nlen)], 85.0);
    let right_lvl = pct(&rms10[ra.min(nlen)..rb.min(nlen)], 85.0);
    let ref_lvl = left_lvl.min(right_lvl);
    let is_ikh_fric = (lph == "ںںں" || lph == "۾۾۾")
        && first_ch(f0_ch)
            .map(|c| VOICELESS_FRICATIVE_CONSONANTS.contains(c))
            .unwrap_or(false);

    let res = scan_dip(
        rms10,
        sa,
        sb,
        left_lvl,
        ref_lvl,
        drop_db,
        is_ikh_fric,
        wstart,
        sa.max(sb.saturating_sub(6)),
        false,
    );
    if res.is_some() || is_ikh_fric {
        return res;
    }
    if sa < sa.max(sb.saturating_sub(6)) {
        return scan_dip(
            rms10, sa, sb, left_lvl, ref_lvl, drop_db, is_ikh_fric, wstart, sa, true,
        );
    }
    None
}

fn find_10ms_ba_forward_dip_entry(
    rms10: &[f32],
    pw: &Value,
    cw: &Value,
    drop_db: f64,
    max_push_s: f64,
) -> Option<f64> {
    let ps = fnum(cw, "start");
    let cend = fnum(cw, "end");
    let pw_start = fnum(pw, "start");
    if let Some(t_back) = find_10ms_closure_dip_entry(rms10, pw, ps, 5.5, 0.110, 8, "ب") {
        if pw_start < t_back && t_back < cend {
            return Some(t_back);
        }
    }
    if rms10.is_empty() {
        return None;
    }
    let nlen = rms10.len();
    let sa = ri((ps - 0.050) / 0.010).max(0) as usize;
    let sb = ri(ps / 0.010).min(nlen as i64).max(0) as usize;
    let ra = (sb + 1).min(nlen);
    let rb = ri((cend - 0.030).min(ps + max_push_s) / 0.010)
        .min(nlen as i64)
        .max(0) as usize;
    if (sb as i64) <= (sa as i64) + 1 || (rb as i64) - (ra as i64) < 3 {
        return None;
    }
    let left_lvl = pct(&rms10[sa.min(nlen)..sb.min(nlen)], 85.0);
    let min_idx = ra + argmin(&rms10[ra..rb]);
    if (rms10[min_idx] as f64) > left_lvl - drop_db {
        return None;
    }
    let thresh = left_lvl - (2.5f64).max(drop_db - 1.5);
    let mut enter = min_idx;
    while enter > ra && (rms10[enter - 1] as f64) <= thresh {
        enter -= 1;
    }
    let mut exit_i = min_idx;
    while exit_i + 1 < rb && (rms10[exit_i + 1] as f64) <= thresh {
        exit_i += 1;
    }
    if exit_i as i64 - enter as i64 + 1 >= 2 {
        let cand = enter as f64 * 0.010;
        if fnum(pw, "start") < cand && cand < cend {
            return Some(r3(cand));
        }
    }
    None
}

fn find_10ms_waw_mel_dip(
    audio: &[f32],
    pw: &Value,
    cw: &Value,
    max_right_s: f64,
    min_dip: f64,
) -> Option<f64> {
    let ps = fnum(cw, "start");
    let cend = fnum(cw, "end");
    let end_s = (cend - 0.020).min(ps + max_right_s);
    let (i0, band) = crate::aligner::ctc_aligner::mel_band(audio, ps, end_s, 4, 14);
    let band = band?;
    if band.len() < 3 {
        return None;
    }
    let km = argmin(&band);
    if km == 0 {
        return None;
    }
    let drop = (band[0] - band[km]) as f64;
    let rise = if km < band.len() - 1 {
        (maxv(&band[km..]) - band[km]) as f64
    } else {
        0.0
    };
    if drop.max(rise) >= min_dip {
        let cand = r3((i0 + km) as f64 * 0.010);
        if fnum(pw, "start") < cand && cand < cend {
            return Some(cand);
        }
    }
    None
}

fn find_small_gap_wasl_closure_entry(
    rms10: &[f32],
    pw: &Value,
    pk_prev: f64,
    curr_start_s: f64,
    drop_db: f64,
) -> Option<f64> {
    let pphs = phs(pw);
    if pphs.is_empty() || rms10.is_empty() {
        return None;
    }
    let nlen = rms10.len();
    let last = &pphs[pphs.len() - 1];
    let wstart = fnum(pw, "start");
    let wend = fnum(pw, "end");
    let sa = ri((pk_prev + 0.020) / 0.010).max(0) as usize;
    let sb = ri(curr_start_s / 0.010).min(nlen as i64).max(0) as usize;
    let la = ri(tstart(last, wstart) / 0.010).max(0) as usize;
    let lb = (la + 1).max((sb as i64).min(ri((wend - 0.020) / 0.010)).max(0) as usize);
    let ra = sb;
    let rb = (sb + 10).min(nlen);
    if (sb as i64) - (sa as i64) < 3 || lb <= la || rb <= ra {
        return None;
    }
    let left_lvl = pct(&rms10[la.min(nlen)..lb.min(nlen)], 85.0);
    let right_lvl = pct(&rms10[ra.min(nlen)..rb.min(nlen)], 85.0);
    let min_idx = sa + argmin(&rms10[sa..sb]);
    if (rms10[min_idx] as f64) > left_lvl.min(right_lvl) - drop_db {
        return None;
    }
    let thresh = left_lvl - 4.0;
    let mut enter = min_idx;
    while enter > sa && (rms10[enter - 1] as f64) <= thresh {
        enter -= 1;
    }
    if (sb as i64) - (enter as i64) >= 3 {
        return Some(r3(enter as f64 * 0.010));
    }
    None
}

fn find_10ms_sonorant_mel_dip(
    audio: &[f32],
    pw: &Value,
    cw: &Value,
    drop_m: f64,
    min_held_s: f64,
) -> Option<f64> {
    let pphs = phs(pw);
    if pphs.is_empty() {
        return None;
    }
    let last = &pphs[pphs.len() - 1];
    let ps = fnum(cw, "start");
    let cend = fnum(cw, "end");
    let wstart = fnum(pw, "start");
    let lph = tph(last);
    let pk_prev = tpeak(last, ps);
    let is_cons_end = matches!(last_ch(lph), Some('م') | Some('ن') | Some('ل'));
    if !is_cons_end && ps - pk_prev < min_held_s {
        return None;
    }
    let lo_s = if is_cons_end {
        (wstart + 0.030).max(ps - 0.140)
    } else {
        (wstart + 0.040).max(pk_prev + 0.020).max(ps - 0.130)
    };
    if lo_s + 0.050 >= ps {
        return None;
    }
    let (i0, mel_mid) = crate::aligner::ctc_aligner::mel_band(audio, lo_s, cend.min(ps + 0.060), 4, 14);
    let mel_mid = mel_mid?;
    if mel_mid.len() < 8 {
        return None;
    }
    let sb_k = ri(ps / 0.010) - i0 as i64;
    if !(sb_k >= 4 && sb_k < mel_mid.len() as i64 - 2) {
        return None;
    }
    let sbi = sb_k as usize;
    let left_m = pct(&mel_mid[..(sb_k - 4).max(2) as usize], 80.0);
    let right_m = pct(&mel_mid[sbi..], 80.0);
    let km = 2 + argmin(&mel_mid[2..sbi]);
    if left_m - (mel_mid[km] as f64) < drop_m
        || right_m - (mel_mid[km] as f64) < drop_m.min(0.55)
    {
        return None;
    }
    let th_m = left_m - (0.75f64).max(drop_m - 0.35);
    let mut enter_k = km;
    while enter_k > 1 && (mel_mid[enter_k - 1] as f64) <= th_m {
        enter_k -= 1;
    }
    let mut exit_k = km;
    while exit_k + 1 < sbi && (mel_mid[exit_k + 1] as f64) <= th_m {
        exit_k += 1;
    }
    let post_peak = if exit_k + 1 < sbi {
        maxv(&mel_mid[exit_k + 1..sbi]) as f64
    } else {
        -99.0
    };
    if (sbi as i64) - (enter_k as i64) >= 3 && (sbi - exit_k <= 5 || post_peak < left_m - 0.35) {
        let cand = r3((i0 + enter_k) as f64 * 0.010);
        if wstart < cand && cand < cend && cand < ps && (cand - pk_prev) >= 0.085 {
            return Some(cand);
        }
    }
    None
}

fn find_10ms_forward_dip_entry(
    audio: &[f32],
    rms10: &[f32],
    pw: &Value,
    cw: &Value,
    use_mel: bool,
    drop_thr: f64,
    max_right_s: f64,
) -> Option<f64> {
    let ps = fnum(cw, "start");
    let cend = fnum(cw, "end");
    let wstart = fnum(pw, "start");
    let hi_t = (cend - 0.020).min(ps + max_right_s);
    if hi_t - ps < 0.040 {
        return None;
    }
    let lo_t = wstart.max(ps - 0.060);
    let plateau_tol;
    let edge_step;
    let i0: i64;
    let arr: Vec<f32>;
    if use_mel {
        let (ii, a) = crate::aligner::ctc_aligner::mel_band(audio, lo_t, hi_t + 0.060, 4, 14);
        i0 = ii as i64;
        arr = a?;
        plateau_tol = 0.35f64;
        edge_step = 0.70f64;
    } else {
        if rms10.is_empty() {
            return None;
        }
        let nlen = rms10.len();
        let ii = ri(lo_t / 0.010).max(0);
        let i1 = ri((hi_t + 0.060) / 0.010).min(nlen as i64).max(0);
        let a0 = (ii as usize).min(nlen);
        let a1 = (i1 as usize).min(nlen);
        if a1 <= a0 {
            return None;
        }
        i0 = ii;
        arr = rms10[a0..a1].to_vec();
        plateau_tol = 2.5f64;
        edge_step = (3.5f64).max(drop_thr - 2.0);
    }
    if arr.len() < 10 {
        return None;
    }
    let ps_k = ri(ps / 0.010) - i0;
    let hi_k = ((arr.len() as i64 - 3).min(ri(hi_t / 0.010) - i0)) as i64;
    if ps_k < 3 || hi_k - ps_k < 3 {
        return None;
    }
    let psk = ps_k as usize;
    let hik = hi_k as usize;
    let left_v = pct(&arr[..psk], if use_mel { 80.0 } else { 85.0 });
    if (arr[psk] as f64) < left_v - plateau_tol {
        return None;
    }
    let km = psk + 1 + argmin(&arr[psk + 1..hik]);
    let right_v = if km < arr.len() - 2 {
        let hi_b = if use_mel { arr.len() } else { (km + 8).min(arr.len()) };
        pct(&arr[km..hi_b], 85.0)
    } else {
        left_v
    };
    if left_v.min(right_v) - (arr[km] as f64) < drop_thr {
        return None;
    }
    let th = left_v - edge_step;
    let mut enter = km;
    while enter > psk && (arr[enter - 1] as f64) <= th {
        enter -= 1;
    }
    if enter > psk + 1 {
        let cand = r3((i0 + enter as i64) as f64 * 0.010);
        if wstart < cand && cand < cend {
            return Some(cand);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Pause-dip guard
// ---------------------------------------------------------------------------

fn argmax(v: &[f32]) -> usize {
    let mut bi = 0usize;
    for i in 1..v.len() {
        if v[i] > v[bi] {
            bi = i;
        }
    }
    bi
}

fn has_pause_dip_between(
    rms_db: &[f32],
    global_p01: f64,
    peak_time_s: f64,
    curr_start_s: f64,
    left_window_only: bool,
) -> bool {
    let n_rms = rms_db.len();
    if n_rms == 0 {
        return false;
    }
    let f0 = (ri(peak_time_s / FRAME_STEP) + 1).max(0) as usize;
    let f1 = ((curr_start_s / FRAME_STEP + 1e-6) as i64)
        .min(n_rms as i64)
        .max(0) as usize;
    if (f1 as i64) - (f0 as i64) < 4 {
        return false;
    }
    let hi = if left_window_only { f1.min(f0 + 10) } else { f1 };
    let a = f0.min(n_rms);
    let b = hi.min(n_rms);
    if b <= a {
        return false;
    }
    let seg = &rms_db[a..b];
    if seg.len() < 4 {
        return false;
    }
    let kp = (4i64).min(seg.len() as i64 - 3).max(0) as usize;
    let lv = argmax(&seg[..kp + 1]);
    let left_db = maxv(&seg[..lv + 1]) as f64;
    let thresh = left_db - 10.5;
    let noise_thresh = global_p01 + 5.0;
    let mut run = 0;
    for &val in &seg[lv + 1..] {
        let v = val as f64;
        if v <= thresh || v <= noise_thresh {
            run += 1;
            if run >= 3 {
                return true;
            }
        } else {
            run = 0;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Pause-tail trimming and held-baseline boundary restoration
// ---------------------------------------------------------------------------

fn refine_pause_word_tails(segs: &mut [Value], linear: &[WordRef], rms10_db: &[f32]) {
    let n10 = rms10_db.len();
    if n10 == 0 || linear.is_empty() {
        return;
    }
    let valid: Vec<f32> = rms10_db.iter().copied().filter(|&v| v > -65.0).collect();
    let global_floor10 = if valid.len() > 50 {
        pct(&valid, 2.0)
    } else {
        pct(rms10_db, 5.0)
    };

    for i in 0..linear.len() {
        let r = linear[i];
        let is_last = i == linear.len() - 1;
        let (ps, pe) = {
            let pw = wget(segs, r);
            (fnum(pw, "start"), fnum(pw, "end"))
        };
        let nw_start = if !is_last {
            Some(fnum(wget(segs, linear[i + 1]), "start"))
        } else {
            None
        };
        let gap = match nw_start {
            Some(s) => s - pe,
            None => 999.0,
        };
        if gap <= 0.040 {
            continue;
        }
        let pw = wget(segs, r);
        let pphs = phs(pw);
        if pphs.is_empty() {
            continue;
        }
        let last = &pphs[pphs.len() - 1];
        let lph_str = tph(last);
        let is_madd = MADD_VOWEL_TOKENS.contains(&lph_str);
        let lph_s = ps.max(tstart(last, ps));

        let sil_lvl;
        if is_last {
            let a = ri((pe + 0.040) / 0.010).max(0);
            let sil_a = a.min((n10 as i64 - 2).max(0)) as usize;
            let sil_b = ri((pe + 0.600) / 0.010).min(n10 as i64).max(0) as usize;
            if (sil_b as i64) - (sil_a as i64) >= 6 {
                sil_lvl = pct(&rms10_db[sil_a..sil_b], 25.0);
            } else {
                sil_lvl = global_floor10;
            }
        } else {
            let a = ri((pe + 0.020) / 0.010).max(0);
            let sil_a = a.min((n10 as i64 - 2).max(0)) as usize;
            let sil_b = ri((nw_start.unwrap() - 0.010) / 0.010)
                .min(n10 as i64)
                .max(0) as usize;
            if (sil_b as i64) - (sil_a as i64) < 3 {
                continue;
            }
            sil_lvl = pct(&rms10_db[sil_a..sil_b], 25.0);
        }

        let lp_a = ri(ps.max(lph_s.min(pe - 0.120)) / 0.010).max(0) as usize;
        let lp_b = ri(pe / 0.010)
            .max(lp_a as i64 + 2)
            .min(n10 as i64)
            .max(0) as usize;
        if lp_b <= lp_a {
            continue;
        }
        let lp_sp = pct(&rms10_db[lp_a..lp_b], 85.0);
        if lp_sp - sil_lvl < 9.0 {
            continue;
        }

        let th;
        let min_i;
        let ovh;
        let min_trim_s;
        if is_madd {
            th = (lp_sp - 6.0).min(sil_lvl + 8.5);
            min_i = ri((lph_s + 0.040) / 0.010).max(ri((pe - 0.700) / 0.010));
            ovh = 0.020f64;
            min_trim_s = 0.030f64;
        } else {
            th = (lp_sp - 8.0).min(sil_lvl + 5.0);
            let pk_t = tpeak(last, lph_s);
            min_i = ri((pk_t + 0.040) / 0.010).max(ri((pe - 0.900) / 0.010));
            ovh = 0.060f64;
            min_trim_s = 0.100f64;
        }

        let end_i = ri(pe / 0.010).min(n10 as i64).max(0);
        let mut cur = end_i;
        let mut blips = 0;
        while cur > min_i {
            if cur - 1 < 0 {
                break;
            }
            let v = rms10_db[(cur - 1) as usize] as f64;
            if v <= th {
                cur -= 1;
                blips = 0;
            } else if blips < 1 && v <= th + 1.5 {
                cur -= 1;
                blips += 1;
            } else {
                break;
            }
        }

        if cur < end_i && (end_i - cur) as f64 * 0.010 >= min_trim_s {
            let new_t = pe.min(r3(cur as f64 * 0.010 + ovh));
            if ps < new_t && new_t < pe {
                clamp_left_word_phonemes(segs, r, new_t);
                update_word_right_boundary(segs, r, new_t);
            }
        }
    }
}

fn restore_held_cross_word_boundaries(
    segs: &mut [Value],
    linear: &[WordRef],
    starts: &HeldMap,
    ends: &HeldMap,
) {
    if (starts.is_empty() && ends.is_empty()) || linear.is_empty() {
        return;
    }
    if !starts.is_empty() {
        for idx in 0..linear.len() {
            let cur = linear[idx];
            let b_start = {
                let cw = wget(segs, cur);
                let cphs = phs(cw);
                if cphs.is_empty() {
                    continue;
                }
                match held_lookup(starts, &cphs[0]) {
                    Some(v) => r3(v),
                    None => continue,
                }
            };
            let (cw_start, cw_end) = {
                let cw = wget(segs, cur);
                (fnum(cw, "start"), fnum(cw, "end"))
            };
            if idx > 0 {
                let prev = linear[idx - 1];
                let (pw_start, pw_end) = {
                    let pw = wget(segs, prev);
                    (fnum(pw, "start"), fnum(pw, "end"))
                };
                if (cw_start - pw_end).abs() <= 0.002 && pw_start < b_start && b_start < cw_end {
                    set_contiguous_word_boundary(segs, prev, cur, b_start);
                    continue;
                }
            }
            if cw_start < b_start && b_start < cw_end {
                {
                    let w = wget_mut(segs, cur);
                    w["start"] = Value::from(b_start);
                    if let Some(arr) = w.get_mut("phonemes").and_then(|v| v.as_array_mut()) {
                        if let Some(t0) = arr.first_mut() {
                            t0["start"] = Value::from(b_start);
                        }
                    }
                }
                match cur.sub {
                    Some(s) => {
                        if cur.w == 0 {
                            segs[cur.seg]["sub_segments"][s]["start_time"] = Value::from(b_start);
                        }
                    }
                    None => {
                        if cur.w == 0 {
                            segs[cur.seg]["start_time"] = Value::from(b_start);
                        }
                    }
                }
            }
        }
    }
    if !ends.is_empty() {
        for idx in 0..linear.len() {
            let r = linear[idx];
            let b_end = {
                let pw = wget(segs, r);
                let pphs = phs(pw);
                if pphs.is_empty() {
                    continue;
                }
                match held_lookup(ends, &pphs[pphs.len() - 1]) {
                    Some(v) => r3(v),
                    None => continue,
                }
            };
            let pw_end = fnum(wget(segs, r), "end");
            let next_start = if idx + 1 < linear.len() {
                Some(fnum(wget(segs, linear[idx + 1]), "start"))
            } else {
                None
            };
            let ok = pw_end < b_end
                && match next_start {
                    None => true,
                    Some(ns) => b_end <= ns + 0.002,
                };
            if ok {
                {
                    let w = wget_mut(segs, r);
                    w["end"] = Value::from(b_end);
                    if let Some(arr) = w.get_mut("phonemes").and_then(|v| v.as_array_mut()) {
                        if let Some(t) = arr.last_mut() {
                            t["end"] = Value::from(b_end);
                        }
                    }
                }
                update_word_right_boundary(segs, r, b_end);
            }
        }
    }
}

fn apply_baseline_intra_word_starts(
    segs: &mut [Value],
    linear: &[WordRef],
    starts: &HeldMap,
) -> Vec<(WordRef, usize, f64)> {
    let mut saved: Vec<(WordRef, usize, f64)> = Vec::new();
    if starts.is_empty() || linear.is_empty() {
        return saved;
    }
    let mut seen: HashSet<WordRef> = HashSet::new();
    for &r in linear {
        if !seen.insert(r) {
            continue;
        }
        let nphs = wget(segs, r)
            .get("phonemes")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .unwrap_or(0);
        if nphs < 2 {
            continue;
        }
        let (ws, we) = {
            let w = wget(segs, r);
            (fnum(w, "start"), fnum(w, "end"))
        };
        for j in 1..nphs {
            let (b_start, cur_s, prev_s, hi) = {
                let w = wget(segs, r);
                let arr = w.get("phonemes").and_then(|v| v.as_array()).unwrap();
                let tok = &arr[j];
                let bs = match held_lookup(starts, tok) {
                    Some(v) => v,
                    None => continue,
                };
                let cs = tstart(tok, ws);
                let ps2 = tstart(&arr[j - 1], ws);
                let h = if j + 1 >= nphs { we } else { tend(&arr[j + 1], we) };
                (bs, cs, ps2, h)
            };
            let b_clamped = r3(we.min(hi.min(ws.max(prev_s.max(b_start)))));
            if (b_clamped - cur_s).abs() > 1e-4 {
                saved.push((r, j, cur_s));
                let w = wget_mut(segs, r);
                if let Some(arr) = w.get_mut("phonemes").and_then(|v| v.as_array_mut()) {
                    arr[j]["start"] = Value::from(b_clamped);
                    arr[j - 1]["end"] = Value::from(b_clamped);
                }
            }
        }
    }
    saved
}

fn restore_saved_intra_word_splits(segs: &mut [Value], saved: &[(WordRef, usize, f64)]) {
    for &(r, j, new_split) in saved {
        let nphs = wget(segs, r)
            .get("phonemes")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .unwrap_or(0);
        if j == 0 || j >= nphs {
            continue;
        }
        let (lo, hi) = {
            let w = wget(segs, r);
            let ws = fnum(w, "start");
            let we = fnum(w, "end");
            let arr = w.get("phonemes").and_then(|v| v.as_array()).unwrap();
            (ws.max(tstart(&arr[j - 1], ws)), we.min(tend(&arr[j], we)))
        };
        if lo > hi {
            continue;
        }
        let split_t = r3(hi.min(lo.max(new_split)));
        let w = wget_mut(segs, r);
        if let Some(arr) = w.get_mut("phonemes").and_then(|v| v.as_array_mut()) {
            arr[j - 1]["end"] = Value::from(split_t);
            arr[j]["start"] = Value::from(split_t);
        }
    }
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

pub fn refine_wasl_geminate_boundaries(
    segments: &mut Vec<Value>,
    audio: &[f32],
    held_starts: &HeldMap,
    held_ends: &HeldMap,
) {
    if segments.is_empty() {
        return;
    }
    let mut linear: Vec<WordRef> = Vec::new();
    for si in 0..segments.len() {
        let nsub = segments[si]
            .get("sub_segments")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .unwrap_or(0);
        if nsub > 0 {
            for s in 0..nsub {
                let nw = segments[si]["sub_segments"][s]["words"]
                    .as_array()
                    .map(|a| a.len())
                    .unwrap_or(0);
                for w in 0..nw {
                    linear.push(WordRef {
                        seg: si,
                        sub: Some(s),
                        w,
                    });
                }
            }
        } else {
            let nw = segments[si]["words"]
                .as_array()
                .map(|a| a.len())
                .unwrap_or(0);
            for w in 0..nw {
                linear.push(WordRef {
                    seg: si,
                    sub: None,
                    w,
                });
            }
        }
    }
    if linear.is_empty() {
        return;
    }

    restore_held_cross_word_boundaries(segments, &linear, held_starts, held_ends);

    if audio.is_empty() {
        return;
    }

    let saved_intra = apply_baseline_intra_word_starts(segments, &linear, held_starts);

    let rms_db = crate::aligner::ctc_aligner::frame_rms_db(audio, FRAME_STEP, 16000.0);
    let global_p01 = if rms_db.is_empty() {
        -55.0
    } else {
        pct(&rms_db, 1.0)
    };
    let rms10_db = crate::aligner::ctc_aligner::frame_rms_db(audio, 0.010, 16000.0);

    for i in 1..linear.len() {
        let prev = linear[i - 1];
        let cur = linear[i];
        let (pw_start, pw_end) = {
            let w = wget(segments, prev);
            (fnum(w, "start"), fnum(w, "end"))
        };
        let (cw_start, cw_end) = {
            let w = wget(segments, cur);
            (fnum(w, "start"), fnum(w, "end"))
        };
        let gap = cw_start - pw_end;
        let mode = {
            let pw = wget(segments, prev);
            let cw = wget(segments, cur);
            classify_wasl_refinement(pw, cw)
        };

        if gap.abs() > 0.02 {
            if mode == Some(Mode::Direct)
                && gap > 0.02
                && gap <= 0.24
                && is_sequential_word_pair(segments, prev, cur, false)
            {
                let c0_ok = {
                    let cw = wget(segments, cur);
                    let cphs = phs(cw);
                    if cphs.is_empty() {
                        false
                    } else {
                        first_ch(tph(&cphs[0]))
                            .map(|c| VOICELESS_OBSTRUENT_CONSONANTS.contains(c))
                            .unwrap_or(false)
                    }
                };
                if c0_ok {
                    let new_t = {
                        let pw = wget(segments, prev);
                        let pk_prev = resolve_wasl_peak_time(pw, Mode::Direct);
                        find_small_gap_wasl_closure_entry(&rms10_db, pw, pk_prev, cw_start, 6.0)
                    };
                    if let Some(nt) = new_t {
                        if pw_start < nt && nt < cw_end {
                            set_contiguous_word_boundary(segments, prev, cur, nt);
                        }
                    }
                }
            } else if gap > 0.02
                && gap <= 0.14
                && is_sequential_word_pair(segments, prev, cur, true)
            {
                let lph_ok = {
                    let pw = wget(segments, prev);
                    let pphs = phs(pw);
                    if let Some(last) = pphs.last() {
                        let lph = tph(last);
                        let mut chs = lph.chars();
                        if let (Some(c0), None) = (chs.next(), chs.next()) {
                            PLOSIVE_ENDINGS.contains(c0)
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                };
                if lph_ok {
                    let f0 = (ri(pw_end / FRAME_STEP)).max(0) as usize;
                    let f1 = ((ri(cw_start / FRAME_STEP)) + 1).min(rms_db.len() as i64).max(0) as usize;
                    if f1 > f0 && (minv(&rms_db[f0..f1]) as f64) > global_p01 + 4.0 {
                        set_contiguous_word_boundary(segments, prev, cur, cw_start);
                    }
                }
            }
            continue;
        }

        if let Some(m) = mode {
            if !is_sequential_word_pair(segments, prev, cur, false) {
                continue;
            }
            let pk_prev = {
                let pw = wget(segments, prev);
                resolve_wasl_peak_time(pw, m)
            };

            if m != Mode::Direct {
                let skip = if m == Mode::CrossAyahWm {
                    has_pause_dip_between(&rms_db, global_p01, pk_prev, cw_start, false)
                } else {
                    (cw_start - pk_prev) < 0.20
                        || has_pause_dip_between(&rms_db, global_p01, pk_prev, cw_start, true)
                };
                if skip {
                    continue;
                }
            }

            let new_t = {
                let pw = wget(segments, prev);
                let pphs = phs(pw);
                let last_lph = if pphs.is_empty() {
                    String::new()
                } else {
                    tph(&pphs[pphs.len() - 1]).to_string()
                };
                let dropped = m == Mode::CrossAyahDroppedLam
                    && !strip_ar_marks(sstr(pw, "word")).ends_with('ا')
                    && (last_lph == "م" || last_lph == "ن");
                if dropped {
                    Some(r3((ri(pk_prev / FRAME_STEP) + 1) as f64 * FRAME_STEP))
                } else {
                    crate::aligner::ctc_aligner::find_wasl_spectral_boundary(audio, pk_prev, cw_start, FRAME_STEP)
                }
            };
            if let Some(nt) = new_t {
                if pw_start < nt && nt < cw_end && nt < cw_start {
                    set_contiguous_word_boundary(segments, prev, cur, nt);
                }
            }
            continue;
        }

        let intra = {
            let pw = wget(segments, prev);
            let cw = wget(segments, cur);
            is_intra_idgham_hold(pw, cw)
        };
        if intra && is_sequential_word_pair(segments, prev, cur, true) {
            let mut new_t: Option<f64> = None;
            {
                let pw = wget(segments, prev);
                let cw = wget(segments, cur);
                let pphs = phs(pw);
                let cphs = phs(cw);
                let c0_s = tstart(&cphs[0], cw_start);
                let c0_e = tend(&cphs[0], cw_end);
                let c0_ph = tph(&cphs[0]).to_string();
                let pk_prev = if pphs.is_empty() {
                    pw_start
                } else {
                    tpeak(&pphs[pphs.len() - 1], pw_start)
                };
                let c0c = first_ch(&c0_ph).unwrap_or(' ');
                let mut skip = false;
                if matches!(c0c, 'و' | 'ي' | 'م' | 'ن')
                    && (cw_start - pk_prev) >= 0.30
                    && has_pause_dip_between(&rms_db, global_p01, pk_prev, cw_start, false)
                {
                    skip = true;
                }
                if !skip
                    && has_pause_dip_between(
                        &rms_db,
                        global_p01,
                        c0_s,
                        c0_e.min(c0_s + 0.16),
                        false,
                    )
                {
                    skip = true;
                }
                if !skip {
                    let idg_hor = if matches!(c0c, 'و' | 'ي' | 'ع') && (c0_e - c0_s) >= 0.20 {
                        0.20
                    } else {
                        0.16
                    };
                    new_t = crate::aligner::ctc_aligner::find_idgham_release_boundary(
                        audio,
                        c0_s,
                        c0_e,
                        idg_hor,
                        FRAME_STEP,
                        matches!(c0c, 'م' | 'ن'),
                    );
                }
            }
            if let Some(nt) = new_t {
                if pw_start < nt && nt < cw_end {
                    set_contiguous_word_boundary(segments, prev, cur, nt);
                }
            }
            continue;
        }

        if !is_sequential_word_pair(segments, prev, cur, false) {
            continue;
        }

        let (lph, fph) = {
            let pw = wget(segments, prev);
            let cw = wget(segments, cur);
            let pphs = phs(pw);
            let cphs = phs(cw);
            if pphs.is_empty() || cphs.is_empty() {
                continue;
            }
            (
                tph(&pphs[pphs.len() - 1]).to_string(),
                tph(&cphs[0]).to_string(),
            )
        };
        let f0_ch = first_ch(&fph).unwrap_or(' ');
        let fphc: Vec<char> = fph.chars().collect();
        let is_gem_f0 = fphc.len() >= 2 && fphc[0] == fphc[1];
        let lph_end_vowel_madd = last_ch(&lph)
            .map(|c| VOWEL_OR_MADD_ENDINGS.contains(c))
            .unwrap_or(false);
        let lph_stop_fric = last_ch(&lph)
            .map(|c| STOP_FRIC_ENDINGS.contains(c))
            .unwrap_or(false);

        let ikhfa_or_iqlab =
            (lph == "۾۾۾" && f0_ch == 'ب') || (lph == "ںںں" && VOICED_IKHFA_RELEASES.contains(f0_ch));

        if ikhfa_or_iqlab {
            let new_t = {
                let pw = wget(segments, prev);
                let pphs = phs(pw);
                let anchor_t = if pphs.len() >= 2 {
                    tpeak(&pphs[pphs.len() - 2], pw_start)
                } else {
                    pw_start
                };
                if has_pause_dip_between(&rms_db, global_p01, anchor_t, cw_start, false) {
                    None
                } else {
                    let lo_s = (tstart(&pphs[pphs.len() - 1], pw_start) + 0.020).max(pw_end - 0.020);
                    let hi_s = (cw_end - 0.040).min(pw_end + 0.160);
                    find_10ms_release_onset(&rms10_db, lo_s, hi_s)
                }
            };
            if let Some(nt) = new_t {
                if pw_start < nt && nt < cw_end {
                    set_contiguous_word_boundary(segments, prev, cur, nt);
                }
            }
            continue;
        }

        let cross_ayah = {
            let pw = wget(segments, prev);
            let cw = wget(segments, cur);
            is_cross_ayah_boundary(pw, cw)
        };
        if cross_ayah || is_gem_f0 {
            continue;
        }

        // Onset-class refinements (each applied independently, in order).
        let nt1 = {
            let pw = wget(segments, prev);
            let cw = wget(segments, cur);
            if VOICELESS_OBSTRUENT_CONSONANTS.contains(f0_ch)
                || CLOSING_ONSET_EXTRA.contains(f0_ch)
                || (f0_ch == 'ء' && (fph == "ءِ" || !lph_stop_fric))
            {
                let drop_db = if f0_ch == 'ج' {
                    4.0
                } else if (f0_ch == 'ء' && fph != "ءِ") || f0_ch == 'ظ' {
                    5.5
                } else {
                    4.5
                };
                let rw_f = if VOICELESS_FRICATIVE_CONSONANTS.contains(f0_ch) {
                    10
                } else {
                    8
                };
                let f0s = f0_ch.to_string();
                find_10ms_closure_dip_entry(&rms10_db, pw, cw_start, drop_db, 0.110, rw_f, &f0s)
            } else if f0_ch == 'ب' {
                find_10ms_ba_forward_dip_entry(&rms10_db, pw, cw, 4.0, 0.080)
            } else if f0_ch == 'و' {
                let max_r = if lph_end_vowel_madd { 0.065 } else { 0.050 };
                find_10ms_waw_mel_dip(audio, pw, cw, max_r, 0.12)
            } else if SONORANT_MEL_ONSETS.contains(f0_ch)
                && (lph_end_vowel_madd || matches!(last_ch(&lph), Some('م') | Some('ن') | Some('ل')))
                && !(last_ch(sstr(pw, "ref"))
                    .map(|c| STOP_FRIC_ENDINGS.contains(c))
                    .unwrap_or(false))
            {
                find_10ms_sonorant_mel_dip(audio, pw, cw, 0.90, 0.06)
            } else if f0_ch == 'د' && lph_end_vowel_madd {
                find_10ms_forward_dip_entry(audio, &rms10_db, pw, cw, false, 6.0, 0.140)
            } else {
                None
            }
        };
        if let Some(t) = nt1 {
            if pw_start < t && t < cw_end {
                set_contiguous_word_boundary(segments, prev, cur, t);
            }
        }

        if lph == "ںںں" {
            let nt = {
                let pw = wget(segments, prev);
                let cw = wget(segments, cur);
                find_10ms_forward_dip_entry(audio, &rms10_db, pw, cw, false, 8.0, 0.120)
            };
            if let Some(t) = nt {
                if pw_start < t && t < cw_end {
                    set_contiguous_word_boundary(segments, prev, cur, t);
                }
            }
        } else if f0_ch == 'ه' && lph_end_vowel_madd {
            let nt = {
                let pw = wget(segments, prev);
                let cw = wget(segments, cur);
                find_10ms_waw_mel_dip(audio, pw, cw, 0.075, 0.25)
            };
            if let Some(t) = nt {
                if pw_start < t && t < cw_end {
                    set_contiguous_word_boundary(segments, prev, cur, t);
                }
            }
        } else if matches!(f0_ch, 'ل' | 'ن' | 'ي') && lph_end_vowel_madd {
            let nt = {
                let pw = wget(segments, prev);
                let cw = wget(segments, cur);
                find_10ms_forward_dip_entry(audio, &rms10_db, pw, cw, true, 0.95, 0.110)
            };
            if let Some(t) = nt {
                if pw_start < t && t < cw_end {
                    set_contiguous_word_boundary(segments, prev, cur, t);
                }
            }
        }
    }

    refine_pause_word_tails(segments, &linear, &rms10_db);
    restore_saved_intra_word_splits(segments, &saved_intra);
}

// ---------------------------------------------------------------------------
// Finalization helpers (mirrors _finalize_segment_boundaries in matcher.py)
// ---------------------------------------------------------------------------

pub fn collect_linear_words(segments: &[Value]) -> Vec<WordRef> {
    let mut linear: Vec<WordRef> = Vec::new();
    for si in 0..segments.len() {
        let nsub = segments[si]
            .get("sub_segments")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .unwrap_or(0);
        if nsub > 0 {
            for s in 0..nsub {
                let nw = segments[si]["sub_segments"][s]["words"]
                    .as_array()
                    .map(|a| a.len())
                    .unwrap_or(0);
                for w in 0..nw {
                    linear.push(WordRef {
                        seg: si,
                        sub: Some(s),
                        w,
                    });
                }
            }
        } else {
            let nw = segments[si]["words"]
                .as_array()
                .map(|a| a.len())
                .unwrap_or(0);
            for w in 0..nw {
                linear.push(WordRef {
                    seg: si,
                    sub: None,
                    w,
                });
            }
        }
    }
    linear
}

fn snapshot_trailing_phoneme_ends(segments: &[Value], linear: &[WordRef]) -> HashMap<WordRef, f64> {
    let mut ends = HashMap::new();
    for &r in linear {
        if ends.contains_key(&r) {
            continue;
        }
        let w = wget(segments, r);
        if let Some(last) = phs(w).last() {
            if let Some(e) = last.get("end").and_then(|v| v.as_f64()) {
                ends.insert(r, e);
            }
        }
    }
    ends
}

#[allow(clippy::too_many_arguments)]
fn reclaim_trailing_unconsumed_madd(
    segments: &mut [Value],
    linear: &[WordRef],
    aligned_phonemes: &[Tok],
    lp: &[f32],
    vocab: usize,
    blank_id: i32,
    lookahead_frames: f64,
) {
    if linear.is_empty() || aligned_phonemes.is_empty() || lp.is_empty() || vocab == 0 {
        return;
    }
    let num_frames = lp.len() / vocab;
    let use_slice = blank_id == (vocab as i32) - 1;
    let lookahead_s = lookahead_frames * FRAME_STEP;

    let mut consumed_starts: HashSet<i64> = HashSet::new();
    for &r in linear {
        for p in phs(wget(segments, r)) {
            if let Some(s) = p.get("start").and_then(|v| v.as_f64()) {
                consumed_starts.insert((r3(s) * 1000.0).round() as i64);
            }
        }
    }
    let mut ap_by_start: HashMap<i64, &Tok> = HashMap::new();
    for ap in aligned_phonemes {
        let key = (r3(ap.start) * 1000.0).round() as i64;
        ap_by_start.entry(key).or_insert(ap);
    }

    for i in 0..linear.len() {
        let r = linear[i];
        let nw_start = if i + 1 < linear.len() {
            Some(fnum(wget(segments, linear[i + 1]), "start"))
        } else {
            None
        };
        let pw_end = fnum(wget(segments, r), "end");
        let gap = nw_start.map(|s| s - pw_end).unwrap_or(999.0);
        if gap < 0.250 {
            continue;
        }
        let tail_madd: Option<char> = {
            let pw = wget(segments, r);
            let pphs = phs(pw);
            let wref = sstr(pw, "ref");
            if pphs.is_empty() || wref.is_empty() {
                None
            } else {
                let lph = tph(&pphs[pphs.len() - 1]);
                let mut found = None;
                for m_tok in MADD_SUFFIX_TOKENS {
                    let mc = m_tok.chars().next().unwrap();
                    if wref.ends_with(m_tok) && !lph.starts_with(mc) {
                        found = Some(mc);
                        break;
                    }
                }
                found
            }
        };
        let tail_madd = match tail_madd {
            Some(c) => c,
            None => continue,
        };
        let pw_e = r3(pw_end);
        let mut cand_ap: Option<&Tok> = None;
        for dt_ms in [0i64, 5, -5, 10, -10, 15, -15] {
            let key = (r3(pw_e + dt_ms as f64 / 1000.0) * 1000.0).round() as i64;
            if let Some(&ap) = ap_by_start.get(&key) {
                if ap.phoneme.starts_with(tail_madd) && !consumed_starts.contains(&key) {
                    cand_ap = Some(ap);
                    break;
                }
            }
        }
        let cand_ap = match cand_ap {
            Some(a) => a,
            None => continue,
        };
        let hi_cap = match nw_start {
            Some(ns) => cand_ap.end.min(ns),
            None => cand_ap.end,
        };
        let f0 = 0i64.max(ri((pw_e + lookahead_s) / FRAME_STEP) + 1) as usize;
        let f1 = ((num_frames as i64 - 1).max(0)).min(ri((hi_cap + lookahead_s) / FRAME_STEP).max(0)) as usize;
        let mut bound_t = r3(hi_cap);
        if f0 <= f1 && f1 < num_frames {
            for fi in f0..=f1 {
                let row = &lp[fi * vocab..(fi + 1) * vocab];
                let limit = if use_slice { blank_id as usize } else { vocab };
                let mut top_nb = f32::NEG_INFINITY;
                for c in 0..limit {
                    if !use_slice && c as i32 == blank_id {
                        continue;
                    }
                    if row[c] > top_nb {
                        top_nb = row[c];
                    }
                }
                if (top_nb as f64) >= -2.5 {
                    bound_t = bound_t.min(r3(fi as f64 * FRAME_STEP - lookahead_s));
                    break;
                }
            }
        }
        if bound_t > pw_e + 0.020 {
            let mut ph_dict = tok_to_dict(cand_ap);
            ph_dict["start"] = json!(pw_e);
            ph_dict["end"] = json!(bound_t);
            {
                let pw = wget_mut(segments, r);
                if let Some(arr) = pw.get_mut("phonemes").and_then(|v| v.as_array_mut()) {
                    arr.push(ph_dict);
                }
                pw["end"] = json!(bound_t);
            }
            update_word_right_boundary(segments, r, bound_t);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn recover_missing_leading_phonemes_from_logprobs(
    segments: &mut [Value],
    linear: &[WordRef],
    lp: &[f32],
    vocab: usize,
    token2id: &HashMap<String, i32>,
    blank_id: i32,
    lookahead_frames: f64,
) {
    if linear.is_empty() || lp.is_empty() || vocab == 0 || token2id.is_empty() {
        return;
    }
    let num_frames = lp.len() / vocab;
    let use_slice = blank_id == (vocab as i32) - 1;
    let lookahead_s = lookahead_frames * FRAME_STEP;

    for i in 0..linear.len() {
        let r = linear[i];
        let (cand_id_to_tok, old_start) = {
            let w = wget(segments, r);
            let wphs = phs(w);
            let wref = sstr(w, "ref");
            let wtxt = sstr(w, "word");
            if wphs.is_empty() || wref.is_empty() || wtxt.starts_with(HAMZAT_WASL) {
                continue;
            }
            let ref_clean: Vec<char> = wref
                .chars()
                .filter(|c| !super::phonetics::ZERO_COST_MARKERS.contains(&(*c as i32)))
                .collect();
            if ref_clean.is_empty() {
                continue;
            }
            let ph0 = tph(&wphs[0]);
            let ph0_c = match ph0.chars().next() {
                Some(c) => c,
                None => continue,
            };
            if ph0_c == ref_clean[0] {
                continue;
            }
            if ref_clean[0] == 'و' && ph0_c == 'ۥ' {
                continue;
            }
            let slice_end = 3.min(ref_clean.len());
            if slice_end <= 1 || !ref_clean[1..slice_end].contains(&ph0_c) {
                continue;
            }
            let r0 = ref_clean[0].to_string();
            let exp_tok = if ref_clean.len() >= 2 && AR_SHORT_VOWELS.contains(&ref_clean[1]) {
                format!("{}{}", ref_clean[0], ref_clean[1])
            } else {
                r0.clone()
            };
            let mut m: HashMap<i32, String> = HashMap::new();
            for tok in [exp_tok, r0] {
                if let Some(&tid) = token2id.get(&tok) {
                    if tid != blank_id {
                        m.entry(tid).or_insert(tok);
                    }
                }
            }
            if m.is_empty() {
                continue;
            }
            (m, fnum(w, "start"))
        };

        let prv_ref = if i > 0 { Some(linear[i - 1]) } else { None };
        let (prv_pk, prv_start) = match prv_ref {
            Some(pr) => {
                let pw = wget(segments, pr);
                let pk = match phs(pw).last() {
                    Some(t) => tpeak(t, fnum(pw, "end")),
                    None => fnum(pw, "end"),
                };
                (pk, Some(fnum(pw, "start")))
            }
            None => (old_start - 2.5, None),
        };
        let lo_t = 0.0f64.max((prv_pk + 0.08).max(old_start - 3.0));
        let hi_t = old_start - 0.04;
        if hi_t <= lo_t {
            continue;
        }
        let f0 = 0i64.max(((lo_t + lookahead_s) / FRAME_STEP) as i64) as usize;
        let f1 = num_frames.min(0i64.max(((hi_t + lookahead_s) / FRAME_STEP) as i64) as usize);
        if f1 <= f0 {
            continue;
        }

        let mut cluster: Vec<(usize, f64, String)> = Vec::new();
        for fi in f0..f1 {
            let row = &lp[fi * vocab..(fi + 1) * vocab];
            let limit = if use_slice { blank_id as usize } else { vocab };
            let mut bk = 0usize;
            let mut blp = f64::NEG_INFINITY;
            for c in 0..limit {
                let v = if !use_slice && c as i32 == blank_id {
                    -1e9f64
                } else {
                    row[c] as f64
                };
                if v > blp {
                    blp = v;
                    bk = c;
                }
            }
            if let Some(bph) = cand_id_to_tok.get(&(bk as i32)) {
                if blp >= -11.0 {
                    if cluster.is_empty() || fi - cluster.last().unwrap().0 <= 2 {
                        cluster.push((fi, blp, bph.clone()));
                    } else {
                        break;
                    }
                } else if !cluster.is_empty() && fi - cluster.last().unwrap().0 > 2 {
                    break;
                }
            } else if !cluster.is_empty() && fi - cluster.last().unwrap().0 > 2 {
                break;
            }
        }
        if cluster.is_empty() {
            continue;
        }
        let mut best_idx = 0usize;
        for j in 1..cluster.len() {
            if cluster[j].1 > cluster[best_idx].1 {
                best_idx = j;
            }
        }
        let (best_fi, best_lp, ref best_bph) = cluster[best_idx];
        let new_t = r3(best_fi as f64 * FRAME_STEP - lookahead_s);
        if new_t < 0.0 || new_t >= old_start {
            continue;
        }
        if let Some(ps) = prv_start {
            if new_t <= ps + 0.02 {
                continue;
            }
        }

        let new_tok = json!({
            "phoneme": best_bph,
            "start": new_t,
            "end": r3(old_start),
            "confidence": round_dec((-20.0f64).max(best_lp).exp(), 2),
            "is_recovered": true,
            "start_frame": ri(new_t / FRAME_STEP),
            "end_frame": ri(old_start / FRAME_STEP),
            "peak_frame": best_fi,
            "peak_timestamp": new_t,
        });
        {
            let w = wget_mut(segments, r);
            if let Some(arr) = w.get_mut("phonemes").and_then(|v| v.as_array_mut()) {
                arr.insert(0, new_tok);
            }
            w["start"] = json!(new_t);
        }
        match r.sub {
            Some(s) => {
                if r.w == 0 {
                    segments[r.seg]["sub_segments"][s]["start_time"] = json!(new_t);
                    if s == 0 {
                        segments[r.seg]["start_time"] = json!(new_t);
                    }
                }
            }
            None => {
                if r.w == 0 {
                    segments[r.seg]["start_time"] = json!(new_t);
                }
            }
        }
        if let Some(pr) = prv_ref {
            let (pw_s, pw_e) = {
                let pw = wget(segments, pr);
                (fnum(pw, "start"), fnum(pw, "end"))
            };
            if (pw_e - old_start).abs() <= 0.005 && new_t > pw_s {
                {
                    let pw = wget_mut(segments, pr);
                    pw["end"] = json!(new_t);
                    if let Some(arr) = pw.get_mut("phonemes").and_then(|v| v.as_array_mut()) {
                        if let Some(last) = arr.last_mut() {
                            last["end"] = json!(new_t);
                            last["end_frame"] = json!(ri(new_t / FRAME_STEP));
                        }
                    }
                }
                update_word_right_boundary(segments, pr, new_t);
            }
        }
    }
}

fn split_cross_word_tajweed_merges(
    segments: &mut [Value],
    linear: &[WordRef],
    pre_refine_ends: &HashMap<WordRef, f64>,
) {
    for i in 1..linear.len() {
        let prev = linear[i - 1];
        let cur = linear[i];
        if !is_sequential_word_pair(segments, prev, cur, false) {
            continue;
        }
        let (pw_word, pw_end, cw_word, cw_start, c0_is_rec, c0_base, p_last_start, lph_str) = {
            let pw = wget(segments, prev);
            let cw = wget(segments, cur);
            let pphs = phs(pw);
            let cphs = phs(cw);
            if pphs.is_empty() || cphs.is_empty() {
                continue;
            }
            let c0 = &cphs[0];
            let p_last = &pphs[pphs.len() - 1];
            (
                sstr(pw, "word").to_string(),
                fnum(pw, "end"),
                sstr(cw, "word").to_string(),
                fnum(cw, "start"),
                c0.get("is_recovered").and_then(|v| v.as_bool()).unwrap_or(false),
                tph(c0).chars().next(),
                tstart(p_last, 0.0),
                tph(p_last).to_string(),
            )
        };
        if (cw_start - pw_end).abs() > 0.005 || c0_is_rec {
            continue;
        }
        let (_, lch, target_base) = match super::phonetics::detect_cross_word_sakin_merge(&pw_word, &cw_word) {
            Some(m) => m,
            None => continue,
        };
        let lph_base = match lph_str.chars().next() {
            Some(c) => c,
            None => continue,
        };
        let is_bare_coda = lph_str.chars().all(|c| c == lph_base);
        if c0_base != Some(target_base) || (is_bare_coda && (lph_base == lch || lph_base == target_base)) {
            continue;
        }
        let t_pre = match pre_refine_ends.get(&prev) {
            Some(&t) => t,
            None => continue,
        };
        let t_pre_r = r3(t_pre);
        let pw_e_r = r3(pw_end);
        let p_s_r = r3(p_last_start);
        if !(p_last_start + 1e-4 < t_pre && t_pre < pw_end - 1e-4 && p_s_r < t_pre_r && t_pre_r < pw_e_r) {
            continue;
        }
        let pw = wget_mut(segments, prev);
        if let Some(arr) = pw.get_mut("phonemes").and_then(|v| v.as_array_mut()) {
            if let Some(last) = arr.last_mut() {
                last["end"] = json!(t_pre_r);
                if let Some(pk) = last.get("peak_timestamp").and_then(|v| v.as_f64()) {
                    if pk > t_pre {
                        last["peak_timestamp"] = json!(t_pre_r);
                    }
                }
            }
            arr.push(json!({
                "phoneme": target_base.to_string(),
                "start": t_pre_r,
                "end": pw_e_r,
                "is_recovered": true,
            }));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn close_intra_word_gaps(
    segments: &mut [Value],
    linear: &[WordRef],
    audio: &[f32],
    lp: &[f32],
    vocab: usize,
    token2id: &HashMap<String, i32>,
    blank_id: i32,
    lookahead_frames: f64,
) {
    if linear.is_empty() {
        return;
    }
    let rms10 = if !audio.is_empty() {
        crate::aligner::ctc_aligner::frame_rms_db(audio, 0.010, 16000.0)
    } else {
        Vec::new()
    };
    let n10 = rms10.len();
    let floor_db = if n10 > 0 {
        let valid: Vec<f32> = rms10.iter().copied().filter(|&v| v > -70.0).collect();
        if valid.len() > 50 {
            pct(&valid, 5.0)
        } else {
            pct(&rms10, 5.0)
        }
    } else {
        -55.0
    };
    let la_s = lookahead_frames * FRAME_STEP;
    let has_lp = !lp.is_empty() && vocab > 0 && !token2id.is_empty();
    let lp_frames = if vocab > 0 { lp.len() / vocab } else { 0 };

    let pct_win = |t0: f64, t1: f64, q: f64, default: f64| -> f64 {
        if n10 == 0 {
            return default;
        }
        let a = 0i64.max((n10 as i64 - 1).min(ri(t0 / 0.010))) as usize;
        let b = n10.min((a + 1).max(ri(t1 / 0.010).max(0) as usize));
        if b > a { pct(&rms10[a..b], q) } else { default }
    };
    let min_win = |t0: f64, t1: f64, default: f64| -> f64 {
        if n10 == 0 {
            return default;
        }
        let a = 0i64.max((n10 as i64 - 1).min(ri(t0 / 0.010))) as usize;
        let b = n10.min((a + 1).max(ri(t1 / 0.010).max(0) as usize));
        if b > a { minv(&rms10[a..b]) as f64 } else { default }
    };
    let blank_split_before = |p0_tok: &str, s0: f64, e0: f64, min_tail_s: f64| -> Option<f64> {
        if !has_lp || (e0 - s0) < 0.200 {
            return None;
        }
        let id0 = *token2id.get(p0_tok)?;
        let f0 = 1i64.max(ri((s0 + la_s) / FRAME_STEP) + 2) as usize;
        let f1 = (lp_frames as i64 - 1).max(0).min(ri((e0 + la_s) / FRAME_STEP).max(0)) as usize;
        if f1 < f0 || f1 >= lp_frames {
            return None;
        }
        let mut sf = f1;
        while sf > f0
            && (lp[sf * vocab + blank_id as usize] as f64) >= -0.5
            && (lp[sf * vocab + id0 as usize] as f64) < -6.0
        {
            sf -= 1;
        }
        if !(f0 <= sf && sf < f1) {
            return None;
        }
        let cand = r3(sf as f64 * FRAME_STEP - la_s);
        if s0 + 0.040 <= cand && cand <= e0 - min_tail_s {
            Some(cand)
        } else {
            None
        }
    };

    for idx in 0..linear.len() {
        let r = linear[idx];
        let nw_start = if idx + 1 < linear.len() {
            Some(fnum(wget(segments, linear[idx + 1]), "start"))
        } else {
            None
        };
        let (pw_start, pw_end, nphs) = {
            let pw = wget(segments, r);
            (fnum(pw, "start"), fnum(pw, "end"), phs(pw).len())
        };
        if nphs < 2 {
            continue;
        }
        let nw_gap = nw_start.map(|s| s - pw_end).unwrap_or(999.0);
        let mut i = 0usize;
        loop {
            let cur_len = phs(wget(segments, r)).len();
            if i + 1 >= cur_len {
                break;
            }
            let (p0_tok, s0, e0, p1_tok, s1, e1) = {
                let arr = phs(wget(segments, r));
                (
                    tph(&arr[i]).to_string(),
                    tstart(&arr[i], pw_start),
                    tend(&arr[i], pw_end),
                    tph(&arr[i + 1]).to_string(),
                    tstart(&arr[i + 1], pw_end),
                    tend(&arr[i + 1], pw_end),
                )
            };
            let gap_s = s1 - e0;
            if gap_s <= 0.005 {
                i += 1;
                continue;
            }
            let p1_chars: Vec<char> = p1_tok.chars().collect();
            let is_sustained_p1 = MADD_VOWEL_TOKENS.contains(&p1_tok.as_str())
                || (p1_chars.len() >= 2 && p1_chars[0] == p1_chars[1]);
            let tail_rem = cur_len - (i + 1);

            if n10 > 0 && i >= 1 && (e0 - pw_start) >= 0.200 {
                let left85 = pct_win(pw_start, e0, 85.0, -20.0);
                let gap_min = min_win(e0, s1, -55.0);
                let tail_hi = if nw_start.is_some() && nw_gap <= 0.020 && (pw_end - s1) >= 0.080 {
                    pw_end - 0.040
                } else {
                    pw_end
                };
                let tail75 = pct_win(s1, (s1 + 0.015).max(tail_hi), 75.0, -55.0);
                let is_quiet_tail = gap_s >= 0.120 && tail75 <= left85 - 7.5 && gap_min <= left85 - 11.0;
                let is_madd_dip_tail = tail_rem == 1
                    && MADD_VOWEL_TOKENS.contains(&p1_tok.as_str())
                    && nw_gap >= 0.120
                    && gap_s >= 0.035
                    && tail75 <= left85 - 9.0
                    && gap_min <= floor_db + 1.0;
                let is_paused_end_tail = gap_s >= 0.120
                    && gap_min <= floor_db + 1.0
                    && ((tail_rem == 1 && nw_gap <= 0.020 && (e1 - s1) <= 0.160)
                        || (gap_s >= 0.250 && i >= 2 && (e0 - pw_start) >= 0.400));
                if is_quiet_tail || is_madd_dip_tail || is_paused_end_tail {
                    let pre_end = r3(e0);
                    let split_t = if is_sustained_p1 {
                        blank_split_before(&p0_tok, s0, pre_end, 0.040)
                    } else {
                        None
                    }
                    .unwrap_or_else(|| r3((s0 + 0.030).max(pre_end - 0.080f64.min(0.4 * (e0 - s0)))));
                    {
                        let pw = wget_mut(segments, r);
                        if let Some(arr) = pw.get_mut("phonemes").and_then(|v| v.as_array_mut()) {
                            arr[i]["end"] = json!(split_t);
                            if let Some(pk) = arr[i].get("peak_timestamp").and_then(|v| v.as_f64()) {
                                if pk > split_t {
                                    arr[i]["peak_timestamp"] = json!(split_t);
                                }
                            }
                            let mut p1_val = arr[i + 1].clone();
                            p1_val["start"] = json!(split_t);
                            p1_val["end"] = json!(pre_end);
                            arr.truncate(i + 1);
                            arr.push(p1_val);
                        }
                        pw["end"] = json!(pre_end);
                    }
                    update_word_right_boundary(segments, r, pre_end);
                    break;
                }
            }

            let split_t = if is_sustained_p1 {
                blank_split_before(&p0_tok, s0, r3(e0), 0.020)
            } else {
                None
            };
            let pw = wget_mut(segments, r);
            if let Some(arr) = pw.get_mut("phonemes").and_then(|v| v.as_array_mut()) {
                if let Some(st) = split_t {
                    arr[i]["end"] = json!(st);
                    if let Some(pk) = arr[i].get("peak_timestamp").and_then(|v| v.as_f64()) {
                        if pk > st {
                            arr[i]["peak_timestamp"] = json!(st);
                        }
                    }
                    arr[i + 1]["start"] = json!(st);
                } else {
                    arr[i + 1]["start"] = json!(r3(e0));
                }
            }
            i += 1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn finalize_segment_boundaries(
    segments: &mut Vec<Value>,
    aligned_phonemes: &[Tok],
    audio: &[f32],
    held_starts: &HeldMap,
    held_ends: &HeldMap,
    lp: &[f32],
    vocab: usize,
    token2id: &HashMap<String, i32>,
    blank_id: i32,
    lookahead_frames: f64,
) {
    let linear = collect_linear_words(segments);
    let pre_refine_ends = snapshot_trailing_phoneme_ends(segments, &linear);
    refine_wasl_geminate_boundaries(segments, audio, held_starts, held_ends);
    let linear = collect_linear_words(segments);
    reclaim_trailing_unconsumed_madd(segments, &linear, aligned_phonemes, lp, vocab, blank_id, lookahead_frames);
    let linear = collect_linear_words(segments);
    recover_missing_leading_phonemes_from_logprobs(segments, &linear, lp, vocab, token2id, blank_id, lookahead_frames);
    let linear = collect_linear_words(segments);
    split_cross_word_tajweed_merges(segments, &linear, &pre_refine_ends);
    let linear = collect_linear_words(segments);
    close_intra_word_gaps(segments, &linear, audio, lp, vocab, token2id, blank_id, lookahead_frames);
}
