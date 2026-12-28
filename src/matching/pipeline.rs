//! `QuranMatcher.match_segments` (mirrors matching/matcher.py).

use std::collections::HashMap;
use serde_json::{json, Value};

use super::detector::{DetTok, SurahDetectionResult, SurahDetector};
use super::matcher::{
    align_and_package_ayahs, extract_opening_preamble, finalize_segment_boundaries, HeldMap,
    MatchConfig, Tok,
};
use super::phonetics::normalize_phoneme_query;
use super::reference::SurahReferenceData;

fn has_basmalah(intro: Option<&Value>) -> bool {
    let intro = match intro { Some(v) => v, None => return false };
    intro
        .get("words")
        .and_then(|w| w.as_array())
        .map(|arr| {
            arr.iter().any(|w| {
                w.get("location")
                    .and_then(|l| l.as_str())
                    .map(|s| s.starts_with("1:1:"))
                    .unwrap_or(false)
            })
        })
        .unwrap_or(false)
}

#[allow(clippy::too_many_arguments)]
fn align_surah_section(
    tokens: &[Tok],
    surah: i32,
    start_ayah: i32,
    end_ayah: Option<i32>,
    verses: &serde_json::Map<String, Value>,
    det: &SurahDetector,
    ref1: &SurahReferenceData,
    cfg: &MatchConfig,
) -> Vec<Value> {
    let (intro, remaining) = extract_opening_preamble(tokens, surah, start_ayah, ref1, cfg);
    let refd = SurahReferenceData::new(surah, verses);
    let mut effective_start_ayah = start_ayah;

    if has_basmalah(intro.as_ref()) {
        effective_start_ayah = 1;
    } else if remaining.len() < tokens.len() && remaining.len() >= 10 {
        // Re-probe post-preamble head when a non-Basmalah preamble shifted the first probe.
        let probe_q: String = remaining.iter().take(35).map(|t| t.phoneme.clone()).collect();
        let norm_q = normalize_phoneme_query(&probe_q);
        if norm_q.chars().count() >= 10 {
            let res = det.ps.search(&probe_q, Some(0.25));
            let q_len = norm_q.chars().count().min(64).max(1) as f64;
            for r in res {
                if r.surah_number == surah && (r.distance as f64 / q_len) <= 0.25 {
                    effective_start_ayah = r.ayah_number;
                    break;
                }
            }
        }
    }

    let start_word_idx = *refd.ayah_start_word_index.get(&effective_start_ayah).unwrap_or(&0);
    let mut segs = align_and_package_ayahs(&remaining, &refd, start_word_idx, end_ayah, cfg);
    if let Some(iv) = intro {
        if !segs.is_empty() {
            segs[0]["intro"] = iv;
        }
    }
    segs
}

#[allow(clippy::too_many_arguments)]
pub fn match_segments(
    aligned: &[Tok],
    audio: &[f32],
    held_starts: &HeldMap,
    held_ends: &HeldMap,
    verses: &serde_json::Map<String, Value>,
    det: &SurahDetector,
    ref1: &SurahReferenceData,
    cfg: &MatchConfig,
    target_surah: Option<i32>,
    start_ayah: Option<i32>,
) -> (Vec<Value>, Vec<Value>) {
    let empty_tok2id: HashMap<String, i32> = HashMap::new();
    match_segments_full(
        aligned,
        audio,
        held_starts,
        held_ends,
        verses,
        det,
        ref1,
        cfg,
        target_surah,
        start_ayah,
        &[],
        0,
        &empty_tok2id,
        crate::config::BLANK_ID as i32,
        6.375,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn match_segments_full(
    aligned: &[Tok],
    audio: &[f32],
    held_starts: &HeldMap,
    held_ends: &HeldMap,
    verses: &serde_json::Map<String, Value>,
    det: &SurahDetector,
    ref1: &SurahReferenceData,
    cfg: &MatchConfig,
    target_surah: Option<i32>,
    start_ayah: Option<i32>,
    logprobs: &[f32],
    vocab: usize,
    token2id: &HashMap<String, i32>,
    blank_id: i32,
    lookahead_frames: f64,
) -> (Vec<Value>, Vec<Value>) {
    if aligned.is_empty() || verses.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let dtoks: Vec<DetTok> = aligned
        .iter()
        .map(|t| DetTok {
            phoneme: t.phoneme.clone(),
            start: t.start,
            end: t.end,
        })
        .collect();

    let mut sections: Vec<SurahDetectionResult> = match target_surah {
        Some(ts) => vec![SurahDetectionResult {
            surah: ts,
            start_ayah: start_ayah.unwrap_or(1),
            end_ayah: None,
            start_time: 0.0,
            end_time: 0.0,
            confidence: 1.0,
            token_start_idx: 0,
            token_end_idx: aligned.len() as i32,
        }],
        None => det.detect_multi_surah(&dtoks, 24, 16),
    };
    if sections.is_empty() {
        sections.push(SurahDetectionResult {
            surah: 1,
            start_ayah: 1,
            end_ayah: None,
            start_time: 0.0,
            end_time: 0.0,
            confidence: 0.0,
            token_start_idx: 0,
            token_end_idx: aligned.len() as i32,
        });
    }

    let sections_doc: Vec<Value> = sections
        .iter()
        .map(|r| {
            json!({
                "surah": r.surah, "start_ayah": r.start_ayah, "end_ayah": r.end_ayah,
                "start_time": r.start_time, "end_time": r.end_time,
                "confidence": r.confidence,
                "token_start_idx": r.token_start_idx, "token_end_idx": r.token_end_idx,
            })
        })
        .collect();

    if sections.len() == 1 {
        let sec = &sections[0];
        let mut end_ayah: Option<i32> = None;
        if let Some(e) = sec.end_ayah {
            if e > sec.start_ayah {
                end_ayah = Some(e);
            }
        }
        let mut segs = align_surah_section(
            aligned,
            sec.surah,
            sec.start_ayah,
            end_ayah,
            verses,
            det,
            ref1,
            cfg,
        );
        finalize_segment_boundaries(
            &mut segs,
            aligned,
            audio,
            held_starts,
            held_ends,
            logprobs,
            vocab,
            token2id,
            blank_id,
            lookahead_frames,
        );
        return (segs, sections_doc);
    }

    let mut all: Vec<Value> = Vec::new();
    let mut global_idx = 1i64;
    for sec in &sections {
        let a = (sec.token_start_idx.max(0) as usize).min(aligned.len());
        let b = (sec.token_end_idx.max(0) as usize).min(aligned.len());
        if b <= a {
            continue;
        }
        let sec_tokens = &aligned[a..b];
        let mut end_ayah: Option<i32> = None;
        if let Some(e) = sec.end_ayah {
            if e > sec.start_ayah {
                end_ayah = Some(e);
            }
        }
        let segs = align_surah_section(
            sec_tokens,
            sec.surah,
            sec.start_ayah,
            end_ayah,
            verses,
            det,
            ref1,
            cfg,
        );
        for mut s in segs {
            s["segment_number"] = json!(global_idx);
            global_idx += 1;
            all.push(s);
        }
    }
    finalize_segment_boundaries(
        &mut all,
        aligned,
        audio,
        held_starts,
        held_ends,
        logprobs,
        vocab,
        token2id,
        blank_id,
        lookahead_frames,
    );
    (all, sections_doc)
}
