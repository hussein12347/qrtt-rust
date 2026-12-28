//! C ABI, the one surface every non-Rust host uses (Flutter, Kotlin, Swift, C/C++,
//! Windows apps). The CLI and this API run the same `pipeline` code.
//!
//! Contract:
//!   - every function that returns `char*` returns a heap JSON string the caller
//!     must release with `qrtt_string_free`; NULL means allocation failure.
//!   - results are `{"ok":true,"artifacts":{...}}` or `{"ok":false,"error":"..."}`.
//!   - `artifacts` holds the same documents the CLI writes as files, keyed by
//!     file name.
//!   - the engine handle is not thread safe: one handle per thread, or serialise calls.
//!   - audio given to `qrtt_run_pcm` must be mono f32 at 16 kHz, which is what the
//!     pipeline works in. Resample on the host side (AVAudioConverter, MediaCodec,
//!     WebAudio) before calling; that keeps the Rust side free of platform decoders.

use std::ffi::{c_char, CStr, CString};

use crate::audio;
use crate::pipeline::{Config, Engine};

pub const QRTT_ABI_VERSION: u32 = 1;

/// The models are loaded on the first run and kept for the following ones.
pub struct QrttEngine {
    cfg: Config,
    loaded: Option<Engine>,
}

fn cstr(p: *const c_char) -> Option<String> {
    if p.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(p) }.to_str().ok().map(|s| s.to_string())
}

fn to_c(s: String) -> *mut c_char {
    match CString::new(s) {
        Ok(c) => c.into_raw(),
        Err(_) => std::ptr::null_mut(),
    }
}

fn error_json(msg: &str) -> *mut c_char {
    to_c(serde_json::json!({ "ok": false, "error": msg }).to_string())
}

fn run(e: &mut QrttEngine, audio: &[f32]) -> Result<String, String> {
    if e.loaded.is_none() {
        e.loaded = Some(Engine::load(e.cfg.clone())?);
    }
    let engine = e.loaded.as_mut().ok_or("engine not loaded")?;
    let artifacts: serde_json::Map<_, _> = engine.run(audio, &mut |_| ())?.into_iter().collect();
    Ok(serde_json::json!({ "ok": true, "artifacts": artifacts }).to_string())
}

/// Runs `f` and hands its result to the host. A panic becomes an error reply: letting it
/// cross the C boundary would abort the host app.
fn reply(f: impl FnOnce() -> Result<String, String>) -> *mut c_char {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(Ok(s)) => to_c(s),
        Ok(Err(e)) => error_json(&e),
        Err(_) => error_json("internal error"),
    }
}

/// Creates an engine. `threads` <= 0 leaves the ONNX thread count at its default.
#[no_mangle]
pub extern "C" fn qrtt_engine_new(
    data_dir: *const c_char,
    qiraat: *const c_char,
    blank_penalty: f32,
    threads: i32,
) -> *mut QrttEngine {
    let Some(dir) = cstr(data_dir) else {
        return std::ptr::null_mut();
    };
    let q = cstr(qiraat).unwrap_or_else(|| String::from("hafs"));
    let mut cfg = Config::new(&dir);
    cfg.qiraat = q;
    if blank_penalty > 0.0 {
        cfg.blank_penalty = blank_penalty;
    }
    if threads > 0 {
        cfg.threads = threads as usize;
    }
    Box::into_raw(Box::new(QrttEngine { cfg, loaded: None }))
}

/// Releases an engine. Safe on NULL.
#[no_mangle]
pub extern "C" fn qrtt_engine_free(e: *mut QrttEngine) {
    if !e.is_null() {
        unsafe { drop(Box::from_raw(e)) };
    }
}

/// Overrides a single setting. Keys: model, zip_model, tokens, qiraat, letters ("0"/"1"),
/// blank_penalty, threads. Returns 0 on success, -1 on a bad key or value.
#[no_mangle]
pub extern "C" fn qrtt_engine_set(e: *mut QrttEngine, key: *const c_char, value: *const c_char) -> i32 {
    if e.is_null() {
        return -1;
    }
    let (Some(k), Some(v)) = (cstr(key), cstr(value)) else {
        return -1;
    };
    let e = unsafe { &mut *e };
    if e.cfg.set(&k, &v).is_err() {
        return -1;
    }
    match (k.as_str(), &mut e.loaded) {
        // These don't affect the loaded models.
        ("qiraat" | "letters" | "blank_penalty", Some(engine)) => engine.cfg = e.cfg.clone(),
        _ => e.loaded = None,
    }
    0
}

/// Transcribes an audio file (mp3, wav, flac and ogg; other containers need ffmpeg on PATH).
#[no_mangle]
pub extern "C" fn qrtt_run_file(e: *mut QrttEngine, audio_path: *const c_char) -> *mut c_char {
    if e.is_null() {
        return error_json("null engine");
    }
    let Some(path) = cstr(audio_path) else {
        return error_json("null audio path");
    };
    let e = unsafe { &mut *e };
    reply(|| run(e, &audio::load_audio_file(&path)?))
}

/// Transcribes mono f32 samples at 16 kHz.
#[no_mangle]
pub extern "C" fn qrtt_run_pcm(
    e: *mut QrttEngine,
    samples: *const f32,
    n: usize,
    sample_rate: u32,
) -> *mut c_char {
    if e.is_null() {
        return error_json("null engine");
    }
    if sample_rate != 16000 {
        return error_json("sample_rate must be 16000; resample on the host side");
    }
    if samples.is_null() || n == 0 {
        return error_json("empty audio");
    }
    let audio = unsafe { std::slice::from_raw_parts(samples, n) };
    let e = unsafe { &mut *e };
    reply(|| run(e, audio))
}

/// Frees a string returned by this module.
#[no_mangle]
pub extern "C" fn qrtt_string_free(s: *mut c_char) {
    if !s.is_null() {
        unsafe { drop(CString::from_raw(s)) };
    }
}

/// ABI version, so hosts can refuse a mismatched library.
#[no_mangle]
pub extern "C" fn qrtt_abi_version() -> u32 {
    QRTT_ABI_VERSION
}

/// Engine version string, static storage, do not free.
#[no_mangle]
pub extern "C" fn qrtt_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}
