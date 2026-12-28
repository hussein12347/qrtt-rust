//! WebAssembly for browsers. The JavaScript side (bindings/web/qrtt-web/index.js) runs the two
//! neural models and calls these functions in order; everything else happens here.
//!
//! Bytes and samples come in as (pointer, length) from `qrtt_alloc`. A call returns 0 and leaves its
//! result in the output buffer, or 1 and an error text.

use crate::align::align;
use crate::audio::{spectrum::fbank, vad, Signal, SAMPLE_RATE};
use crate::export::{self, captions::captions};
use crate::letters::time_letters;
use crate::listen::ctc::{self, Heard};
use crate::listen::recovery::{self, Gap};
use crate::matching::{qiraat, Matcher};
use crate::model::{Ayah, LogProbs, Timeline, Tokens};
use serde_json::{json, Value};
use std::cell::RefCell;
use std::slice::from_raw_parts;

struct Engine {
    matcher: Matcher,
    names: Vec<String>,
    tokens: Tokens,
    surah_info: String,
}

/// The recording being worked on.
#[derive(Default)]
struct Job {
    audio: Vec<f32>,
    features: Option<vad::Features>,
    segments: Vec<vad::Segment>,
    pauses: Vec<vad::Pause>,
    fbank: Vec<f32>,
    heard: Vec<Heard>,
    /// Set for the second pass, over the gaps.
    timeline: Option<Timeline>,
    scanned: usize,
    gaps: Vec<Gap>,
}

thread_local! {
    static ENGINE: RefCell<Option<Engine>> = const { RefCell::new(None) };
    static JOB: RefCell<Job> = RefCell::default();
    static OUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn reply(result: Result<Vec<u8>, String>) -> i32 {
    let failed = result.is_err();
    OUT.set(result.unwrap_or_else(String::into_bytes));
    failed as i32
}

fn with_job(work: impl FnOnce(&Engine, &mut Job) -> Result<Vec<u8>, String>) -> i32 {
    reply(ENGINE.with_borrow(|engine| {
        let engine = engine.as_ref().ok_or("engine not initialized")?;
        JOB.with_borrow_mut(|job| work(engine, job))
    }))
}

fn bytes(doc: Value) -> Result<Vec<u8>, String> {
    Ok(doc.to_string().into_bytes())
}

unsafe fn text(ptr: *const u8, len: usize) -> Result<&'static str, String> {
    std::str::from_utf8(from_raw_parts(ptr, len)).map_err(|e| e.to_string())
}

#[no_mangle]
pub extern "C" fn qrtt_alloc(size: usize) -> *mut u8 {
    // Whole 8-byte words, so that samples are aligned too.
    Box::leak(vec![0u64; size.div_ceil(8)].into_boxed_slice()).as_mut_ptr().cast()
}

/// # Safety
/// `ptr` comes from `qrtt_alloc(size)`.
#[no_mangle]
pub unsafe extern "C" fn qrtt_dealloc(ptr: *mut u8, size: usize) {
    drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr.cast::<u64>(), size.div_ceil(8))));
}

#[no_mangle]
pub extern "C" fn qrtt_result_ptr() -> *const u8 {
    OUT.with_borrow(|out| out.as_ptr())
}

#[no_mangle]
pub extern "C" fn qrtt_result_len() -> usize {
    OUT.with_borrow(|out| out.len())
}

/// Takes `ordered_quran_phonemes.json`, `ref_norm_ph.txt`, `ph_index.npy`, `tokens.txt` and
/// `surah_info.json`.
///
/// # Safety
/// Each pointer and length describe memory from `qrtt_alloc`; this holds for all functions here.
#[no_mangle]
pub unsafe extern "C" fn qrtt_init(
    verses: *const u8,
    verses_len: usize,
    ref_norm: *const u8,
    ref_norm_len: usize,
    index: *const u8,
    index_len: usize,
    tokens: *const u8,
    tokens_len: usize,
    surah_info: *const u8,
    surah_info_len: usize,
) -> i32 {
    let load = || {
        let names = ctc::parse_tokens(text(tokens, tokens_len)?);
        let index = from_raw_parts(index, index_len);
        let matcher = Matcher::new(text(verses, verses_len)?, text(ref_norm, ref_norm_len)?, index)?;
        let surah_info = text(surah_info, surah_info_len)?.to_string();
        ENGINE.set(Some(Engine { matcher, tokens: ctc::token_ids(&names), names, surah_info }));
        Ok(Vec::new())
    };
    reply(load())
}

/// The name of the file in `mappings/` a qiraa needs; empty for the numbering of Hafs.
#[no_mangle]
pub unsafe extern "C" fn qrtt_mapping(qiraat: *const u8, len: usize) -> i32 {
    reply(text(qiraat, len).map(|name| qiraat::mapping(name).unwrap_or_default().into()))
}

/// Starts a recording. Returns where the VAD model's streams begin and end, in windows.
#[no_mangle]
pub unsafe extern "C" fn qrtt_begin(samples: *const f32, len: usize) -> i32 {
    let audio = from_raw_parts(samples, len).to_vec();
    with_job(|_, job| {
        let features = vad::features(&audio);
        let splits = json!(features.splits);
        *job = Job { audio, features: Some(features), ..Default::default() };
        bytes(splits)
    })
}

/// Takes the speech probabilities. Returns how many pieces of speech there are to transcribe.
#[no_mangle]
pub unsafe extern "C" fn qrtt_speech(probs: *const f32, len: usize) -> i32 {
    let probs = from_raw_parts(probs, len);
    with_job(|_, job| {
        let features = job.features.take().ok_or("no recording")?;
        (job.segments, job.pauses) = vad::segment(&job.audio, &features, probs)?;
        job.fbank = fbank(&job.audio);
        job.heard = vec![Heard::default(); job.segments.len()];
        bytes(json!(job.segments.len()))
    })
}

/// Begins the second pass. Returns how many gaps there are to transcribe.
#[no_mangle]
pub extern "C" fn qrtt_recover() -> i32 {
    with_job(|_, job| {
        let duration = job.audio.len() as f64 / SAMPLE_RATE;
        let timeline = ctc::assemble(duration, &job.segments, &job.heard);
        (job.scanned, job.gaps) = recovery::find_gaps(&job.audio, duration, &timeline.phonemes);
        job.timeline = Some(timeline);
        bytes(json!(job.gaps.len()))
    })
}

/// The features of one piece of speech, or of one gap in the second pass.
#[no_mangle]
pub extern "C" fn qrtt_features(i: usize) -> i32 {
    with_job(|_, job| {
        let feats = match job.timeline {
            None => job.segments.get(i).map(|segment| segment.frames(&job.fbank)),
            Some(_) => job.gaps.get(i).map(|gap| &gap.feats[..]),
        };
        Ok(feats.ok_or("no such piece")?.iter().flat_map(|v| v.to_le_bytes()).collect())
    })
}

/// Takes the CTC model's output for those features.
#[no_mangle]
pub unsafe extern "C" fn qrtt_heard(i: usize, logprobs: *const f32, len: usize, vocab: usize) -> i32 {
    let data = from_raw_parts(logprobs, len).to_vec();
    with_job(|engine, job| {
        let heard = ctc::decode(LogProbs { data, vocab }, &engine.names);
        let place = match job.timeline {
            None => job.heard.get_mut(i),
            Some(_) => job.gaps.get_mut(i).map(|gap| &mut gap.heard),
        };
        *place.ok_or("no such piece")? = heard;
        Ok(Vec::new())
    })
}

fn result(ayahs: &[Ayah]) -> Value {
    // One entry per surah, however often the recitation returns to it.
    let mut numbers: Vec<i64> = Vec::new();
    ayahs.iter().for_each(|a| {
        if !numbers.contains(&a.surah_number) {
            numbers.push(a.surah_number)
        }
    });
    let surah = |&number: &i64| {
        let own: Vec<Ayah> = ayahs.iter().filter(|a| a.surah_number == number).cloned().collect();
        let mut doc = export::output(&own)["surahs"][0].take();
        doc["surah_number"] = json!(number);
        for ayah in doc["ayahs"].as_array_mut().into_iter().flatten() {
            (ayah["surah"], ayah["surah_number"]) = (json!(number), json!(number));
        }
        if let Some(intro) = own.iter().chain(&ayahs[..1]).find_map(|a| a.intro.as_ref()) {
            doc["intro"] = json!(intro);
        }
        doc
    };
    let surahs: Vec<Value> = numbers.iter().map(surah).collect();
    json!({"total_surahs": surahs.len().max(1), "surahs": surahs, "segments": captions(ayahs)})
}

/// Aligns and matches what was heard. Takes the name and the contents of the mapping file, both
/// empty for Hafs. Returns the result and ends the recording.
#[no_mangle]
pub unsafe extern "C" fn qrtt_finish(
    name: *const u8,
    name_len: usize,
    mapping: *const u8,
    mapping_len: usize,
    blank_penalty: f32,
) -> i32 {
    let (name, mapping) = (text(name, name_len), text(mapping, mapping_len));
    with_job(|engine, job| {
        let Job { audio, pauses, scanned, gaps, timeline, .. } = std::mem::take(job);
        let mut timeline = timeline.ok_or("the second pass has not begun")?;
        recovery::merge(scanned, &gaps, &mut timeline);
        let signal = Signal::new(&audio);
        let aligned = align(&timeline, &engine.tokens, &signal, &pauses, blank_penalty);
        let mut ayahs = engine.matcher.match_ayahs(&aligned, &timeline.logprobs, &engine.tokens, &signal);
        if !name.as_ref()?.is_empty() {
            ayahs = qiraat::Numbering::new(name?, mapping?, &engine.surah_info)?.apply(ayahs);
        }
        time_letters(&mut ayahs, &engine.matcher.verses);
        bytes(result(&ayahs))
    })
}

/// Forgets the recording.
#[no_mangle]
pub extern "C" fn qrtt_clear() {
    JOB.take();
    OUT.take();
}
