//! C ABI, the one surface every non-Rust host uses (Flutter, Kotlin, Swift, C/C++,
//! Windows apps). The CLI and this API run the same `pipeline` code.
//!
//! Contract:
//!   - every function that returns `char*` returns a heap JSON string the caller
//!     must release with `qrtt_string_free`; NULL means allocation failure.
//!   - results are `{"ok":true,"artifacts":{...}}` or `{"ok":false,"error":"..."}`.
//!   - `artifacts` holds the same five documents the CLI writes as files, keyed by
//!     file name.
//!   - the engine handle is not thread safe: one handle per thread, or serialise calls.
//!   - audio given to `qrtt_run_pcm` must be mono f32 at 16 kHz, which is what the
//!     pipeline works in. Resample on the host side (AVAudioConverter, MediaCodec,
//!     WebAudio) before calling; that keeps the Rust side free of platform decoders.

use std::ffi::{c_char, CStr, CString};

use crate::pipeline::{self, Config};

pub const QRTT_ABI_VERSION: u32 = 1;

pub struct QrttEngine {
    cfg: Config,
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

fn artifacts_json(audio: &[f32], cfg: &Config) -> String {
    match pipeline::run_audio(audio, cfg) {
        Ok(arts) => {
            let mut m = serde_json::Map::new();
            for (name, doc) in arts {
                m.insert(name, doc);
            }
            serde_json::json!({ "ok": true, "artifacts": m }).to_string()
        }
        Err(e) => serde_json::json!({ "ok": false, "error": e }).to_string(),
    }
}

fn base_config(data_dir: &str, qiraat: &str, blank_penalty: f32) -> Config {
    Config {
        audio_path: String::new(),
        pcm_in: String::new(),
        data_dir: data_dir.to_string(),
        export_dir: String::new(),
        model: format!("{data_dir}/onnx/silero_vad_half.onnx"),
        zip_model: format!("{data_dir}/onnx/zipformer_p_arabic_v3.int8.onnx"),
        tokens_path: format!("{data_dir}/onnx/tokens.txt"),
        decoder: String::from("miniaudio"),
        blank_penalty: if blank_penalty > 0.0 { blank_penalty } else { 4.0 },
        qiraat: qiraat.to_string(),
        progress: false,
        enable_letters: true,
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
    if threads > 0 {
        std::env::set_var("ONNX_NUM_THREADS", threads.to_string());
    }
    Box::into_raw(Box::new(QrttEngine {
        cfg: base_config(&dir, &q, blank_penalty),
    }))
}

/// Releases an engine. Safe on NULL.
#[no_mangle]
pub extern "C" fn qrtt_engine_free(e: *mut QrttEngine) {
    if !e.is_null() {
        unsafe { drop(Box::from_raw(e)) };
    }
}

/// Overrides a single setting. Keys: model, zip_model, tokens, decoder, qiraat,
/// progress ("0"/"1"), blank_penalty. Returns 0 on success, -1 on a bad key.
#[no_mangle]
pub extern "C" fn qrtt_engine_set(e: *mut QrttEngine, key: *const c_char, value: *const c_char) -> i32 {
    if e.is_null() {
        return -1;
    }
    let (Some(k), Some(v)) = (cstr(key), cstr(value)) else {
        return -1;
    };
    let cfg = unsafe { &mut (*e).cfg };
    match k.as_str() {
        "model" => cfg.model = v,
        "zip_model" => cfg.zip_model = v,
        "tokens" => cfg.tokens_path = v,
        "decoder" => cfg.decoder = v,
        "qiraat" => cfg.qiraat = v,
        "progress" => cfg.progress = v == "1" || v.eq_ignore_ascii_case("true"),
        "letters" => cfg.enable_letters = v == "1" || v.eq_ignore_ascii_case("true"),
        "blank_penalty" => match v.parse::<f32>() {
            Ok(x) => cfg.blank_penalty = x,
            Err(_) => return -1,
        },
        _ => return -1,
    }
    0
}

/// Transcribes an audio file (native builds only: decoding uses miniaudio or ffmpeg).
#[no_mangle]
pub extern "C" fn qrtt_run_file(e: *const QrttEngine, audio_path: *const c_char) -> *mut c_char {
    if e.is_null() {
        return error_json("null engine");
    }
    let Some(path) = cstr(audio_path) else {
        return error_json("null audio path");
    };
    let cfg = unsafe { &(*e).cfg };
    match pipeline::load_audio(&Config {
        audio_path: path,
        pcm_in: String::new(),
        ..clone_cfg(cfg)
    }) {
        Ok(audio) => to_c(artifacts_json(&audio, cfg)),
        Err(err) => error_json(&err),
    }
}

/// Transcribes mono f32 samples at 16 kHz.
#[no_mangle]
pub extern "C" fn qrtt_run_pcm(
    e: *const QrttEngine,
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
    let cfg = unsafe { &(*e).cfg };
    to_c(artifacts_json(audio, cfg))
}

fn clone_cfg(c: &Config) -> Config {
    Config {
        audio_path: c.audio_path.clone(),
        pcm_in: c.pcm_in.clone(),
        data_dir: c.data_dir.clone(),
        export_dir: c.export_dir.clone(),
        model: c.model.clone(),
        zip_model: c.zip_model.clone(),
        tokens_path: c.tokens_path.clone(),
        decoder: c.decoder.clone(),
        blank_penalty: c.blank_penalty,
        qiraat: c.qiraat.clone(),
        progress: c.progress,
        enable_letters: c.enable_letters,
    }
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
    static V: &[u8] = b"0.1.0\0";
    V.as_ptr() as *const c_char
}
