//! WebAssembly C-ABI surface for in-browser Quran Recite To Text - Rust alignment.
//!
//! The JS host (a Web Worker running `onnxruntime-web`) executes the two ONNX
//! models (`silero_vad_half.onnx` and `zipformer_p_arabic_v3.int8.onnx`), while
//! this module runs the exact Rust signal-processing, VAD post-processing,
//! Kaldi fbank, greedy CTC decode, timeline assembly, speech recovery, banded
//! Viterbi alignment, multi-surah matching, qiraat mapping, and JSON formatting.

use std::cell::RefCell;
use std::collections::HashMap;
use std::slice;

use serde_json::{json, Map, Value};

use crate::config::{self, Assembly};
use crate::matching;
use crate::np;
use crate::pipeline::{self, Reference, DEFAULT_BLANK_PENALTY};
use crate::transcriber::{self, decode_greedy_logprobs, parse_tokens_str, GapScan, SegResult, NUM_BINS};
use crate::vad;

struct ActiveJob {
    audio: Vec<f32>,
    dur: f64,
    features: vad::Features,
    vad_res: Option<vad::VadResult>,
    fbank: Vec<f32>,
    seg_results: Vec<SegResult>,
    asm: Option<Assembly>,
    gaps: GapScan,
}

struct WasmEngine {
    reference: Reference,
    id2token: Vec<String>,
    token2id: HashMap<String, i32>,
    surah_info_json: Option<String>,
    mapping_json: Option<String>,
    job: Option<ActiveJob>,
}

thread_local! {
    static ENGINE: RefCell<Option<WasmEngine>> = const { RefCell::new(None) };
    static LAST_OUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static LAST_ERR: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn set_out(bytes: Vec<u8>) {
    LAST_OUT.with(|o| *o.borrow_mut() = bytes);
}

fn set_out_json(v: &Value) -> i32 {
    match serde_json::to_vec(v) {
        Ok(b) => {
            set_out(b);
            0
        }
        Err(e) => set_err(format!("json encode: {e}")),
    }
}

fn set_err(msg: String) -> i32 {
    LAST_ERR.with(|e| *e.borrow_mut() = msg.into_bytes());
    1
}

fn clear_buffers() {
    LAST_OUT.with(|o| o.borrow_mut().clear());
    LAST_ERR.with(|e| e.borrow_mut().clear());
}

unsafe fn bytes_from_raw<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if len == 0 || ptr.is_null() {
        &[]
    } else {
        slice::from_raw_parts(ptr, len)
    }
}

unsafe fn f32_from_raw<'a>(ptr: *const f32, len: usize) -> &'a [f32] {
    if len == 0 || ptr.is_null() {
        &[]
    } else {
        slice::from_raw_parts(ptr, len)
    }
}

unsafe fn str_from_raw(ptr: *const u8, len: usize) -> Result<String, String> {
    let b = bytes_from_raw(ptr, len);
    std::str::from_utf8(b)
        .map(|s| s.to_string())
        .map_err(|e| format!("invalid utf8: {e}"))
}

fn normalize_words(words: &[Value], duration: f64) -> Vec<Value> {
    if words.is_empty() {
        return Vec::new();
    }
    let mut starts: Vec<f64> = Vec::with_capacity(words.len());
    let mut prev = 0.0f64;
    for (i, w) in words.iter().enumerate() {
        let raw = if i == 0 {
            0.0
        } else {
            w.get("start").and_then(|v| v.as_f64()).unwrap_or(0.0)
        };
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

fn f32_slice_to_bytes(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 4);
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[no_mangle]
pub extern "C" fn qrtt_alloc(size: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(size.max(1));
    let ptr = v.as_mut_ptr();
    std::mem::forget(v);
    ptr
}

#[no_mangle]
pub extern "C" fn qrtt_dealloc(ptr: *mut u8, size: usize) {
    if !ptr.is_null() {
        unsafe {
            let _ = Vec::from_raw_parts(ptr, 0, size.max(1));
        }
    }
}

#[no_mangle]
pub extern "C" fn qrtt_result_ptr() -> *const u8 {
    LAST_OUT.with(|o| o.borrow().as_ptr())
}

#[no_mangle]
pub extern "C" fn qrtt_result_len() -> usize {
    LAST_OUT.with(|o| o.borrow().len())
}

#[no_mangle]
pub extern "C" fn qrtt_error_ptr() -> *const u8 {
    LAST_ERR.with(|e| e.borrow().as_ptr())
}

#[no_mangle]
pub extern "C" fn qrtt_error_len() -> usize {
    LAST_ERR.with(|e| e.borrow().len())
}

#[no_mangle]
pub extern "C" fn qrtt_init(
    verses_ptr: *const u8,
    verses_len: usize,
    ref_norm_ptr: *const u8,
    ref_norm_len: usize,
    npy_ptr: *const u8,
    npy_len: usize,
    tokens_ptr: *const u8,
    tokens_len: usize,
    surah_info_ptr: *const u8,
    surah_info_len: usize,
) -> i32 {
    clear_buffers();
    let res = (|| -> Result<WasmEngine, String> {
        let verses_txt = unsafe { str_from_raw(verses_ptr, verses_len)? };
        let ref_norm_txt = unsafe { str_from_raw(ref_norm_ptr, ref_norm_len)? };
        let npy_bytes = unsafe { bytes_from_raw(npy_ptr, npy_len) };
        let tokens_txt = unsafe { str_from_raw(tokens_ptr, tokens_len)? };
        let surah_info_json = if surah_info_len > 0 && !surah_info_ptr.is_null() {
            Some(unsafe { str_from_raw(surah_info_ptr, surah_info_len)? })
        } else {
            None
        };

        let reference = Reference::new(&verses_txt, &ref_norm_txt, npy_bytes)?;
        let id2token = parse_tokens_str(&tokens_txt);
        let token2id = transcriber::token_to_id(&id2token);

        Ok(WasmEngine {
            reference,
            id2token,
            token2id,
            surah_info_json,
            mapping_json: None,
            job: None,
        })
    })();

    match res {
        Ok(eng) => {
            ENGINE.with(|slot| *slot.borrow_mut() = Some(eng));
            set_out_json(&json!({ "ok": true }))
        }
        Err(e) => set_err(e),
    }
}

/// Writes the mapping file name a qiraat needs (`mappings/<name>.json`, "hafs" for none).
#[no_mangle]
pub extern "C" fn qrtt_mapping_name(qiraat_ptr: *const u8, qiraat_len: usize) -> i32 {
    clear_buffers();
    match unsafe { str_from_raw(qiraat_ptr, qiraat_len) } {
        Ok(q) => {
            set_out(matching::qiraat::QiraatMapper::mapping_prefix(&q).as_bytes().to_vec());
            0
        }
        Err(e) => set_err(e),
    }
}

#[no_mangle]
pub extern "C" fn qrtt_set_mapping(mapping_ptr: *const u8, mapping_len: usize) -> i32 {
    clear_buffers();
    let txt = if mapping_len > 0 && !mapping_ptr.is_null() {
        match unsafe { str_from_raw(mapping_ptr, mapping_len) } {
            Ok(s) => Some(s),
            Err(e) => return set_err(e),
        }
    } else {
        None
    };
    ENGINE.with(|slot| {
        if let Some(eng) = slot.borrow_mut().as_mut() {
            eng.mapping_json = txt;
            0
        } else {
            set_err("engine not initialized".to_string())
        }
    })
}

#[no_mangle]
pub extern "C" fn qrtt_begin_audio(audio_ptr: *const f32, audio_len: usize) -> i32 {
    clear_buffers();
    let audio = unsafe { f32_from_raw(audio_ptr, audio_len) }.to_vec();
    let dur = audio.len() as f64 / vad::SR as f64;
    let features = vad::features(&audio);
    let n_win = features.num_windows();
    let split_points = features.split_points.clone();

    let err = ENGINE.with(|slot| {
        let mut borrow = slot.borrow_mut();
        let Some(eng) = borrow.as_mut() else {
            return Some("engine not initialized".to_string());
        };
        eng.job = Some(ActiveJob {
            audio,
            dur,
            features,
            vad_res: None,
            fbank: Vec::new(),
            seg_results: Vec::new(),
            asm: None,
            gaps: GapScan::default(),
        });
        None
    });
    if let Some(e) = err {
        return set_err(e);
    }
    set_out_json(&json!({
        "n_win": n_win,
        "duration": dur,
        "split_points": split_points,
    }))
}

#[no_mangle]
pub extern "C" fn qrtt_vad_finish(probs_ptr: *const f32, probs_len: usize) -> i32 {
    clear_buffers();
    let probs = unsafe { f32_from_raw(probs_ptr, probs_len) };

    let out = ENGINE.with(|slot| -> Result<Value, String> {
        let mut borrow = slot.borrow_mut();
        let eng = borrow.as_mut().ok_or("engine not initialized")?;
        let job = eng.job.as_mut().ok_or("no active audio job")?;
        let vad_res = vad::segment(&job.audio, &job.features, probs)?;
        let fb = transcriber::compute(&job.audio);
        let total_fb = fb.len() / NUM_BINS;

        let mut segs_json = Vec::with_capacity(vad_res.segments.len());
        for seg in &vad_res.segments {
            let (s_fb, e_fb) = pipeline::segment_frames(&fb, seg);
            segs_json.push(json!({
                "segment_id": seg.segment_id,
                "padded_start": seg.padded_start,
                "padded_end": seg.padded_end,
                "s_fb": s_fb,
                "e_fb": e_fb,
                "n_fb": e_fb - s_fb,
            }));
        }
        let n_segs = vad_res.segments.len();
        let pauses_count = vad_res.pauses.len();
        job.seg_results = vec![SegResult::default(); n_segs];
        job.fbank = fb;
        job.vad_res = Some(vad_res);

        Ok(json!({
            "segments": segs_json,
            "pauses_count": pauses_count,
            "fbank_total_frames": total_fb,
        }))
    });

    match out {
        Ok(v) => set_out_json(&v),
        Err(e) => set_err(e),
    }
}

#[no_mangle]
pub extern "C" fn qrtt_get_segment_fbank(seg_idx: usize) -> i32 {
    clear_buffers();
    let res = ENGINE.with(|slot| -> Result<Vec<u8>, String> {
        let borrow = slot.borrow();
        let eng = borrow.as_ref().ok_or("engine not initialized")?;
        let job = eng.job.as_ref().ok_or("no active audio job")?;
        let vad_res = job.vad_res.as_ref().ok_or("vad not finished")?;
        let seg = vad_res.segments.get(seg_idx).ok_or("invalid segment index")?;
        Ok(f32_slice_to_bytes(pipeline::segment_features(&job.fbank, seg)))
    });
    match res {
        Ok(b) => {
            set_out(b);
            0
        }
        Err(e) => set_err(e),
    }
}

#[no_mangle]
pub extern "C" fn qrtt_submit_segment_logprobs(
    seg_idx: usize,
    lp_ptr: *const f32,
    lp_len: usize,
    vocab: usize,
) -> i32 {
    clear_buffers();
    let lp = unsafe { f32_from_raw(lp_ptr, lp_len) }.to_vec();
    let res = ENGINE.with(|slot| -> Result<(), String> {
        let mut borrow = slot.borrow_mut();
        let eng = borrow.as_mut().ok_or("engine not initialized")?;
        let job = eng.job.as_mut().ok_or("no active audio job")?;
        if seg_idx >= job.seg_results.len() {
            return Err("invalid segment index".to_string());
        }
        job.seg_results[seg_idx] = decode_greedy_logprobs(lp, vocab, &eng.id2token);
        Ok(())
    });
    match res {
        Ok(()) => 0,
        Err(e) => set_err(e),
    }
}

#[no_mangle]
pub extern "C" fn qrtt_prepare_recovery() -> i32 {
    clear_buffers();
    let out = ENGINE.with(|slot| -> Result<Value, String> {
        let mut borrow = slot.borrow_mut();
        let eng = borrow.as_mut().ok_or("engine not initialized")?;
        let job = eng.job.as_mut().ok_or("no active audio job")?;
        let vad_res = job.vad_res.as_ref().ok_or("vad not finished")?;
        let asm = config::assemble(job.dur, &vad_res.segments, &job.seg_results);
        let gaps = transcriber::scan_gaps(&job.audio, job.dur, &asm.phonemes);
        let gaps_json: Vec<Value> = gaps
            .gaps
            .iter()
            .enumerate()
            .map(|(idx, g)| {
                json!({
                    "idx": idx,
                    "g_s": g.start,
                    "g_e": g.end,
                    "p_start": g.padded_start,
                    "p_end": g.padded_end,
                    "n_frames": g.feats.len() / NUM_BINS,
                })
            })
            .collect();
        job.asm = Some(asm);
        job.gaps = gaps;
        Ok(json!({ "gaps": gaps_json }))
    });

    match out {
        Ok(v) => set_out_json(&v),
        Err(e) => set_err(e),
    }
}

#[no_mangle]
pub extern "C" fn qrtt_get_gap_fbank(gap_idx: usize) -> i32 {
    clear_buffers();
    let res = ENGINE.with(|slot| -> Result<Vec<u8>, String> {
        let borrow = slot.borrow();
        let eng = borrow.as_ref().ok_or("engine not initialized")?;
        let job = eng.job.as_ref().ok_or("no active audio job")?;
        let gap = job.gaps.gaps.get(gap_idx).ok_or("invalid gap index")?;
        Ok(f32_slice_to_bytes(&gap.feats))
    });
    match res {
        Ok(b) => {
            set_out(b);
            0
        }
        Err(e) => set_err(e),
    }
}

#[no_mangle]
pub extern "C" fn qrtt_submit_gap_logprobs(
    gap_idx: usize,
    lp_ptr: *const f32,
    lp_len: usize,
    vocab: usize,
) -> i32 {
    clear_buffers();
    let lp = unsafe { f32_from_raw(lp_ptr, lp_len) }.to_vec();
    let res = ENGINE.with(|slot| -> Result<(), String> {
        let mut borrow = slot.borrow_mut();
        let eng = borrow.as_mut().ok_or("engine not initialized")?;
        let job = eng.job.as_mut().ok_or("no active audio job")?;
        let gap = job.gaps.gaps.get_mut(gap_idx).ok_or("invalid gap index")?;
        gap.result = Some(decode_greedy_logprobs(lp, vocab, &eng.id2token));
        Ok(())
    });
    match res {
        Ok(()) => 0,
        Err(e) => set_err(e),
    }
}

#[no_mangle]
pub extern "C" fn qrtt_finalize(
    qiraat_ptr: *const u8,
    qiraat_len: usize,
    blank_penalty: f32,
) -> i32 {
    clear_buffers();
    let qiraat = match unsafe { str_from_raw(qiraat_ptr, qiraat_len) } {
        Ok(s) => if s.trim().is_empty() { "hafs".to_string() } else { s },
        Err(e) => return set_err(e),
    };

    let out = ENGINE.with(|slot| -> Result<Value, String> {
        let mut borrow = slot.borrow_mut();
        let eng = borrow.as_mut().ok_or("engine not initialized")?;
        let job = eng.job.as_mut().ok_or("no active audio job")?;
        let vad_res = job.vad_res.as_ref().ok_or("vad not finished")?;
        let asm = job.asm.as_mut().ok_or("recovery not prepared")?;

        transcriber::apply_gaps(&job.gaps, asm);
        let bp = if blank_penalty > 0.0 { blank_penalty } else { DEFAULT_BLANK_PENALTY };
        let tokens = pipeline::align(asm, &eng.token2id, &job.audio, &vad_res.pauses, job.dur, bp);
        let segs = pipeline::match_words(&tokens, &job.audio, &asm.logprobs, asm.vocab, &eng.token2id, &eng.reference);
        let mut segs = if matching::qiraat::QiraatMapper::mapping_prefix(&qiraat) != "hafs"
            && eng.mapping_json.is_some()
        {
            matching::qiraat::apply_from_str(
                &segs,
                &qiraat,
                eng.mapping_json.as_deref(),
                eng.surah_info_json.as_deref(),
            )?
        } else {
            segs
        };
        crate::dephonemizer::populate_letter_timings(&mut segs, &eng.reference.verses);

        // QuranCaption timeline with overlap clamp and re-index.
        let mut timeline = match crate::qurancaption::qurancaption_segments(&segs, 0.0) {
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

        // Group by surah.
        let mut order: Vec<i64> = Vec::new();
        let mut by_surah: HashMap<i64, Vec<Value>> = HashMap::new();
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

        let total = if surahs.is_empty() { 1 } else { surahs.len() };
        Ok(json!({
            "total_surahs": total,
            "surahs": surahs,
            "segments": Value::Array(timeline),
        }))
    });

    match out {
        Ok(v) => set_out_json(&v),
        Err(e) => set_err(e),
    }
}

#[no_mangle]
pub extern "C" fn qrtt_clear_audio() {
    ENGINE.with(|slot| {
        if let Some(eng) = slot.borrow_mut().as_mut() {
            eng.job = None;
        }
    });
    clear_buffers();
}
