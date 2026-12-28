//! WebAssembly C-ABI surface for in-browser Quran Recite2Text alignment.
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

use crate::aligner::ctc_aligner;
use crate::config::{self, Assembly, GlobalPhoneme, BLANK_ID, FRAME_STEP};
use crate::matching;
use crate::models;
use crate::np;
use crate::transcriber::{
    self, decode_greedy_logprobs, parse_tokens_str, SegResult, DEDUP_WINDOW_S,
    ENERGY_THRESHOLD_DB, MIN_HOLE_DURATION_S, MIN_PHONEMES_IN_GAP, NUM_BINS,
    PAD_POST_S, PAD_PRE_S, PEAK_EDGE_TOLERANCE_S,
};
use crate::vad;

const SR_F: f64 = 16000.0;

struct RecoveryGap {
    prev_i: Option<usize>,
    next_i: Option<usize>,
    g_s: f64,
    g_e: f64,
    p_start: f64,
    p_end: f64,
    fbank: Vec<f32>,
    n_frames: usize,
    result: Option<SegResult>,
}

struct ActiveJob {
    audio: Vec<f32>,
    dur: f64,
    vad_res: Option<vad::VadResult>,
    fbank: Vec<f32>,
    seg_results: Vec<Option<SegResult>>,
    asm: Option<Assembly>,
    gaps: Vec<RecoveryGap>,
}

struct WasmEngine {
    verses: Map<String, Value>,
    det: matching::detector::SurahDetector,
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

        let verses = matching::reference::load_verses_from_str(&verses_txt)?;
        let mut ps = matching::detector::PhoneticSearch::new();
        ps.load_from_bytes(&ref_norm_txt, npy_bytes)
            .map_err(|e| format!("phonetic index: {e}"))?;
        let det = matching::detector::SurahDetector::new(ps);
        let id2token = parse_tokens_str(&tokens_txt);
        let mut token2id = HashMap::new();
        for (i, t) in id2token.iter().enumerate() {
            token2id.entry(t.clone()).or_insert(i as i32);
        }

        Ok(WasmEngine {
            verses,
            det,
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
    let p = vad::Params::default();
    let n_win = (audio.len() + vad::WINDOW - 1) / vad::WINDOW;
    let (_, _, _, split_points, _, _) = vad::compute_energy_and_splits(&audio, &p);

    let err = ENGINE.with(|slot| {
        let mut borrow = slot.borrow_mut();
        let Some(eng) = borrow.as_mut() else {
            return Some("engine not initialized".to_string());
        };
        eng.job = Some(ActiveJob {
            audio,
            dur,
            vad_res: None,
            fbank: Vec::new(),
            seg_results: Vec::new(),
            asm: None,
            gaps: Vec::new(),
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
    let p = vad::Params::default();

    let out = ENGINE.with(|slot| -> Result<Value, String> {
        let mut borrow = slot.borrow_mut();
        let eng = borrow.as_mut().ok_or("engine not initialized")?;
        let job = eng.job.as_mut().ok_or("no active audio job")?;
        let vad_res = vad::detect_with_probs(&job.audio, &p, probs)?;
        let fb = transcriber::compute(&job.audio);
        let total_fb = fb.len() / NUM_BINS;

        let mut segs_json = Vec::with_capacity(vad_res.segments.len());
        for seg in &vad_res.segments {
            let s_fb = ((seg.padded_start * 100.0).round().max(0.0)) as usize;
            let e_fb = (((seg.padded_end * 100.0).round()) as usize).min(total_fb);
            segs_json.push(json!({
                "segment_id": seg.segment_id,
                "padded_start": seg.padded_start,
                "padded_end": seg.padded_end,
                "s_fb": s_fb,
                "e_fb": e_fb,
                "n_fb": e_fb.saturating_sub(s_fb),
            }));
        }
        let n_segs = vad_res.segments.len();
        let pauses_count = vad_res.pauses.len();
        job.seg_results = vec![None; n_segs];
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
        let total_fb = job.fbank.len() / NUM_BINS;
        let s_fb = ((seg.padded_start * 100.0).round().max(0.0)) as usize;
        let e_fb = (((seg.padded_end * 100.0).round()) as usize).min(total_fb);
        if e_fb <= s_fb {
            return Ok(Vec::new());
        }
        Ok(f32_slice_to_bytes(&job.fbank[s_fb * NUM_BINS..e_fb * NUM_BINS]))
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
        let id2token = eng.id2token.clone();
        let job = eng.job.as_mut().ok_or("no active audio job")?;
        if seg_idx >= job.seg_results.len() {
            return Err("invalid segment index".to_string());
        }
        job.seg_results[seg_idx] = Some(decode_greedy_logprobs(lp, vocab, &id2token));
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
        let seg_results: Vec<SegResult> = job
            .seg_results
            .iter()
            .map(|o| {
                o.clone().unwrap_or(SegResult {
                    tokens: vec![],
                    phonemes: vec![],
                    logprobs: vec![],
                    vocab: 0,
                })
            })
            .collect();
        let asm = config::assemble(job.dur, &vad_res.segments, &seg_results);

        let min_hole = MIN_HOLE_DURATION_S;
        let mut raw_gaps: Vec<(Option<usize>, Option<usize>, f64, f64)> = Vec::new();
        if asm.phonemes.is_empty() {
            if job.dur >= min_hole {
                raw_gaps.push((None, None, 0.0, job.dur));
            }
        } else {
            let n = asm.phonemes.len();
            if asm.phonemes[0].start >= min_hole {
                raw_gaps.push((None, Some(0), 0.0, asm.phonemes[0].start));
            }
            for i in 0..n.saturating_sub(1) {
                if asm.phonemes[i + 1].start - asm.phonemes[i].end >= min_hole {
                    raw_gaps.push((Some(i), Some(i + 1), asm.phonemes[i].end, asm.phonemes[i + 1].start));
                }
            }
            if job.dur - asm.phonemes[n - 1].end >= min_hole {
                raw_gaps.push((Some(n - 1), None, asm.phonemes[n - 1].end, job.dur));
            }
        }

        let mut gaps: Vec<RecoveryGap> = Vec::new();
        let mut gaps_json: Vec<Value> = Vec::new();
        for (prev_i, next_i, g_s, g_e) in raw_gaps {
            let i0 = transcriber::idx(g_s * SR_F);
            let i1 = transcriber::idx(g_e * SR_F).min(job.audio.len());
            if i0 >= i1 {
                continue;
            }
            let edb = transcriber::slice_energy_db(&job.audio[i0..i1]);
            if edb < ENERGY_THRESHOLD_DB {
                continue;
            }
            let p_start = (g_s - PAD_PRE_S).max(0.0);
            let p_end = (g_e + PAD_POST_S).min(job.dur);
            let s0 = transcriber::idx(p_start * SR_F).min(job.audio.len());
            let s1 = transcriber::idx(p_end * SR_F).min(job.audio.len());
            if s0 >= s1 {
                continue;
            }
            let feats = transcriber::compute(&job.audio[s0..s1]);
            if feats.is_empty() {
                continue;
            }
            let n_frames = feats.len() / NUM_BINS;
            let idx = gaps.len();
            gaps_json.push(json!({
                "idx": idx,
                "g_s": g_s,
                "g_e": g_e,
                "p_start": p_start,
                "p_end": p_end,
                "n_frames": n_frames,
            }));
            gaps.push(RecoveryGap {
                prev_i,
                next_i,
                g_s,
                g_e,
                p_start,
                p_end,
                fbank: feats,
                n_frames,
                result: None,
            });
        }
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
        let gap = job.gaps.get(gap_idx).ok_or("invalid gap index")?;
        let _ = gap.n_frames;
        Ok(f32_slice_to_bytes(&gap.fbank))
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
        let id2token = eng.id2token.clone();
        let job = eng.job.as_mut().ok_or("no active audio job")?;
        let gap = job.gaps.get_mut(gap_idx).ok_or("invalid gap index")?;
        gap.result = Some(decode_greedy_logprobs(lp, vocab, &id2token));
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

        // Apply speech recovery results (exact parity with transcriber::recover).
        let mut inserted: Vec<GlobalPhoneme> = Vec::new();
        for gap in job.gaps.iter() {
            let Some(r) = gap.result.as_ref() else { continue };
            if r.phonemes.is_empty() {
                continue;
            }
            let frames = if r.vocab == 0 { 0 } else { r.logprobs.len() / r.vocab };
            let prev_tok = gap.prev_i.map(|i| asm.phonemes[i].clone());
            let next_tok = gap.next_i.map(|i| asm.phonemes[i].clone());
            let p_start = gap.p_start;
            let mut slice_tokens: Vec<GlobalPhoneme> = Vec::new();
            for sp in r.phonemes.iter() {
                let r_start = np::round_dec(p_start + sp.start, 3);
                let r_end = np::round_dec(p_start + sp.end, 3);
                let pk_local = np::round_dec(sp.peak_frame as f64 * FRAME_STEP, 4);
                let pk_base = if pk_local != 0.0 { pk_local } else { (sp.start + sp.end) / 2.0 };
                let r_pk = np::round_dec(p_start + pk_base, 3);
                if (gap.g_s - PEAK_EDGE_TOLERANCE_S) <= r_pk && r_pk <= (gap.g_e + PEAK_EDGE_TOLERANCE_S) {
                    slice_tokens.push(GlobalPhoneme {
                        phoneme: sp.phoneme.clone(),
                        start: r_start,
                        end: r_end,
                        start_frame: transcriber::idx(r_start / FRAME_STEP),
                        end_frame: transcriber::idx(r_end / FRAME_STEP),
                        peak_frame: transcriber::idx(r_pk / FRAME_STEP),
                        peak_timestamp: r_pk,
                        confidence: sp.confidence,
                        is_recovered: true,
                    });
                }
            }
            if slice_tokens.is_empty() {
                continue;
            }
            if let Some(p) = &prev_tok {
                if slice_tokens[0].phoneme == p.phoneme
                    && (slice_tokens[0].start - p.start).abs() < DEDUP_WINDOW_S
                {
                    slice_tokens.remove(0);
                }
            }
            if let Some(nx) = &next_tok {
                if let Some(last) = slice_tokens.last() {
                    if last.phoneme == nx.phoneme && (last.end - nx.end).abs() < DEDUP_WINDOW_S {
                        slice_tokens.pop();
                    }
                }
            }
            if slice_tokens.len() < MIN_PHONEMES_IN_GAP {
                continue;
            }
            let mut prev_end_time = prev_tok.as_ref().map(|p| p.end).unwrap_or(0.0);
            let n_sl = slice_tokens.len();
            let mut clamped: Vec<GlobalPhoneme> = Vec::with_capacity(n_sl);
            for (k, mut tok) in slice_tokens.into_iter().enumerate() {
                let mut c_start = tok.start.max(prev_end_time);
                let mut c_end = c_start.max(tok.end);
                if let Some(nx) = &next_tok {
                    if k == n_sl - 1 {
                        c_end = prev_end_time.max(c_end.min(nx.start));
                        c_start = c_start.min(c_end);
                    }
                }
                tok.start = np::round_dec(c_start, 3);
                tok.end = np::round_dec(c_end, 3);
                prev_end_time = tok.end;
                clamped.push(tok);
            }
            inserted.extend(clamped);

            if asm.vocab > 0 && frames > 0 {
                let s_frame = transcriber::idx(gap.g_s / FRAME_STEP);
                let e_frame = transcriber::idx(gap.g_e / FRAME_STEP).min(asm.logprobs.len() / asm.vocab);
                let local_s = transcriber::idx((gap.g_s - p_start) / FRAME_STEP);
                let local_e = local_s + (e_frame.saturating_sub(s_frame));
                if local_e <= frames && e_frame > s_frame {
                    let dst = &mut asm.logprobs[s_frame * asm.vocab..e_frame * asm.vocab];
                    let src = &r.logprobs[local_s * asm.vocab..local_e * asm.vocab];
                    dst.copy_from_slice(src);
                }
            }
        }
        asm.phonemes.extend(inserted);
        asm.phonemes.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap_or(std::cmp::Ordering::Equal));

        // CTC Viterbi forced alignment.
        let b_id: i32 = BLANK_ID as i32;
        let token_ids: Vec<i32> = asm
            .phonemes
            .iter()
            .map(|p| *eng.token2id.get(&p.phoneme).unwrap_or(&b_id))
            .collect();
        let peaks: Vec<i32> = asm.phonemes.iter().map(|p| p.peak_frame as i32).collect();
        let bp = if blank_penalty > 0.0 { blank_penalty } else { 4.0 };
        let core = ctc_aligner::align_core(
            &asm.logprobs,
            asm.vocab,
            asm.total_frames,
            &token_ids,
            b_id,
            bp,
            &peaks,
        );
        let pauses: Vec<(f64, f64)> = vad_res.pauses.iter().map(|q| (q.start, q.end)).collect();
        let names: Vec<String> = asm.phonemes.iter().map(|p| p.phoneme.clone()).collect();
        let mut pl = ctc_aligner::run_pipeline(
            &core.raw_starts,
            &core.raw_ends,
            &core.peak_frames,
            &core.peak_conf,
            &names,
            &job.audio,
            &pauses,
            asm.total_frames,
            &asm.logprobs,
            asm.vocab,
            &token_ids,
            &eng.token2id,
            b_id,
            6.375,
            0.04,
            job.dur,
        );
        for (k, t) in pl.tokens.iter_mut().enumerate() {
            if let Some(p) = asm.phonemes.get(k) {
                t["raw_start"] = json!(np::round_dec(p.start, 3));
                t["raw_end"] = json!(np::round_dec(p.end, 3));
                t["is_recovered"] = json!(p.is_recovered);
            }
        }

        // Word matching & multi-surah detection.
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
        let ref1 = matching::reference::SurahReferenceData::new(1, &eng.verses);
        let cfg = matching::matcher::MatchConfig::default();
        let (segs, _sections) = matching::pipeline::match_segments_full(
            &mtoks,
            &job.audio,
            &held_starts,
            &held_ends,
            &eng.verses,
            &eng.det,
            &ref1,
            &cfg,
            None,
            None,
            &asm.logprobs,
            asm.vocab,
            &eng.token2id,
            b_id,
            6.375,
        );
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
        crate::dephonemizer::populate_letter_timings(&mut segs, &eng.verses);

        // QuranCaption timeline with worker.rs overlap clamp and re-index.
        let mut timeline = match models::qurancaption_segments(&segs, 0.0) {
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

        // Group surahs exactly like worker.rs.
        let mut order: Vec<i64> = Vec::new();
        let mut by_surah: HashMap<i64, Vec<Value>> = HashMap::new();
        for seg in segs.iter() {
            let s_num = seg.get("surah_number").and_then(|v| v.as_i64()).unwrap_or(1);
            let mut d = match models::segment_dict(seg) {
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
