//! C ABI, the one surface every non-Rust host uses (Flutter, Kotlin, Swift, C/C++, Windows apps).
//!
//!   - Functions that return `char*` return a JSON string to release with `qrtt_string_free`:
//!     `{"ok":true,"artifacts":{...}}` or `{"ok":false,"error":"..."}`. `artifacts` holds the
//!     documents the CLI writes as files, by file name.
//!   - An engine is not thread safe: one per thread, or one call at a time.
//!   - `qrtt_run_pcm` takes mono f32 samples at 16 kHz; the host decodes and resamples.

use crate::audio;
use crate::pipeline::{Config, Engine};
use serde_json::{json, Map};
use std::ffi::{c_char, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr::null_mut;

/// The models are loaded on the first run and kept for the following ones.
pub struct QrttEngine {
    config: Config,
    loaded: Option<Engine>,
}

impl QrttEngine {
    fn run(&mut self, audio: &[f32]) -> Result<String, String> {
        if self.loaded.is_none() {
            self.loaded = Some(Engine::load(self.config.clone())?);
        }
        let documents = self.loaded.as_mut().unwrap().run(audio, &mut |_| ())?;
        let artifacts: Map<_, _> = documents.into_iter().collect();
        Ok(json!({"ok": true, "artifacts": artifacts}).to_string())
    }
}

fn string(p: *const c_char) -> Option<String> {
    let text = (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) })?;
    text.to_str().ok().map(String::from)
}

/// Runs the engine and hands the reply to the host. A panic becomes an error too: letting it cross
/// the C boundary would abort the host app.
fn reply(engine: *mut QrttEngine, work: impl FnOnce(&mut QrttEngine) -> Result<String, String>) -> *mut c_char {
    let result = catch_unwind(AssertUnwindSafe(|| work(unsafe { engine.as_mut() }.ok_or("null engine")?)));
    let text = result
        .unwrap_or_else(|_| Err("internal error".into()))
        .unwrap_or_else(|error| json!({"ok": false, "error": error}).to_string());
    CString::new(text).map_or(null_mut(), CString::into_raw)
}

/// Creates an engine. `threads` and `blank_penalty` keep their defaults when they are 0.
#[no_mangle]
pub extern "C" fn qrtt_engine_new(
    data_dir: *const c_char,
    qiraat: *const c_char,
    blank_penalty: f32,
    threads: i32,
) -> *mut QrttEngine {
    let Some(data_dir) = string(data_dir) else { return null_mut() };
    let mut config = Config::new(&data_dir);
    config.qiraat = string(qiraat).unwrap_or(config.qiraat);
    if blank_penalty > 0.0 {
        config.blank_penalty = blank_penalty;
    }
    if threads > 0 {
        config.threads = threads as usize;
    }
    Box::into_raw(Box::new(QrttEngine { config, loaded: None }))
}

/// Releases an engine. Safe on NULL.
#[no_mangle]
pub extern "C" fn qrtt_engine_free(engine: *mut QrttEngine) {
    if !engine.is_null() {
        drop(unsafe { Box::from_raw(engine) });
    }
}

/// Changes one setting: model, zip_model, tokens, qiraat, letters ("0"/"1"), blank_penalty or
/// threads. Returns 0, or -1 for a bad key or value.
#[no_mangle]
pub extern "C" fn qrtt_engine_set(engine: *mut QrttEngine, key: *const c_char, value: *const c_char) -> i32 {
    let (Some(engine), Some(key), Some(value)) = (unsafe { engine.as_mut() }, string(key), string(value)) else {
        return -1;
    };
    if engine.config.set(&key, &value).is_err() {
        return -1;
    }
    match (key.as_str(), &mut engine.loaded) {
        // These don't affect the loaded models.
        ("qiraat" | "letters" | "blank_penalty", Some(loaded)) => loaded.config = engine.config.clone(),
        _ => engine.loaded = None,
    }
    0
}

/// Transcribes an audio file (mp3, wav, flac and ogg; other containers need ffmpeg on PATH).
#[no_mangle]
pub extern "C" fn qrtt_run_file(engine: *mut QrttEngine, audio_path: *const c_char) -> *mut c_char {
    reply(engine, |engine| engine.run(&audio::load_audio_file(&string(audio_path).ok_or("null audio path")?)?))
}

/// Transcribes mono f32 samples at 16 kHz.
#[no_mangle]
pub extern "C" fn qrtt_run_pcm(
    engine: *mut QrttEngine,
    samples: *const f32,
    n: usize,
    sample_rate: u32,
) -> *mut c_char {
    reply(engine, |engine| {
        if sample_rate != 16000 {
            return Err("sample_rate must be 16000; resample on the host side".into());
        }
        if samples.is_null() || n == 0 {
            return Err("empty audio".into());
        }
        engine.run(unsafe { std::slice::from_raw_parts(samples, n) })
    })
}

/// Frees a string returned by this module.
#[no_mangle]
pub extern "C" fn qrtt_string_free(s: *mut c_char) {
    if !s.is_null() {
        drop(unsafe { CString::from_raw(s) });
    }
}

/// ABI version, so hosts can refuse a mismatched library.
#[no_mangle]
pub extern "C" fn qrtt_abi_version() -> u32 {
    1
}

/// Engine version string, static storage, do not free.
#[no_mangle]
pub extern "C" fn qrtt_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}
