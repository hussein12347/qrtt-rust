//! Audio loading: miniaudio (bit-identical to Python's miniaudio) then ffmpeg fallback.

use std::ffi::{c_char, c_int, c_void, CString};
use std::io::Read;
use std::process::{Command, Stdio};

extern "C" {
    fn qrtt_decode_file(path: *const c_char, out_frames: *mut u64, out_ptr: *mut *mut c_void) -> c_int;
    fn qrtt_decode_memory(
        data: *const c_void,
        len: u64,
        out_frames: *mut u64,
        out_ptr: *mut *mut c_void,
    ) -> c_int;
    fn qrtt_free(p: *mut c_void);
}

pub const SAMPLE_RATE: usize = 16000;

fn miniaudio_decode(path: &str) -> Result<Vec<f32>, String> {
    let c = CString::new(path).map_err(|e| e.to_string())?;
    let mut frames: u64 = 0;
    let mut ptr: *mut c_void = std::ptr::null_mut();
    let rc = unsafe { qrtt_decode_file(c.as_ptr(), &mut frames, &mut ptr) };
    if rc != 0 || ptr.is_null() {
        unsafe { qrtt_free(ptr) };
        return Err(format!("miniaudio decode failed (rc={})", rc));
    }
    let out = unsafe { std::slice::from_raw_parts(ptr as *const f32, frames as usize) }.to_vec();
    unsafe { qrtt_free(ptr) };
    Ok(out)
}

fn miniaudio_decode_bytes(data: &[u8]) -> Result<Vec<f32>, String> {
    let mut frames: u64 = 0;
    let mut ptr: *mut c_void = std::ptr::null_mut();
    let rc = unsafe {
        qrtt_decode_memory(data.as_ptr() as *const c_void, data.len() as u64, &mut frames, &mut ptr)
    };
    if rc != 0 || ptr.is_null() {
        unsafe { qrtt_free(ptr) };
        return Err(format!("miniaudio decode (memory) failed (rc={})", rc));
    }
    let out = unsafe { std::slice::from_raw_parts(ptr as *const f32, frames as usize) }.to_vec();
    unsafe { qrtt_free(ptr) };
    Ok(out)
}

fn ffmpeg_pipe_inner(input: &str, stdin_data: Option<&[u8]>) -> Result<Vec<f32>, String> {
    use std::io::Write;
    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-v", "quiet", "-nostdin", "-threads", "2", "-y", "-i", input, "-vn", "-sn", "-dn", "-f",
        "f32le", "-ac", "1", "-ar", "16000", "-",
    ])
    .stdout(Stdio::piped())
    .stderr(Stdio::null());
    if stdin_data.is_some() {
        cmd.stdin(Stdio::piped());
    }
    let mut child = cmd.spawn().map_err(|e| format!("ffmpeg spawn failed: {e}"))?;
    if let Some(data) = stdin_data {
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(data);
        }
    }
    let mut raw = Vec::new();
    child
        .stdout
        .as_mut()
        .ok_or("no stdout")?
        .read_to_end(&mut raw)
        .map_err(|e| e.to_string())?;
    let status = child.wait().map_err(|e| e.to_string())?;
    if !status.success() || raw.is_empty() {
        return Err("ffmpeg pipe produced empty output".into());
    }
    Ok(raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

fn ffmpeg_pipe(path: &str) -> Result<Vec<f32>, String> {
    ffmpeg_pipe_inner(path, None)
}

pub fn normalize_peaks(mut audio: Vec<f32>, clip_peaks: bool) -> Vec<f32> {
    if clip_peaks && !audio.is_empty() {
        let mut peak = 0.0f32;
        for &v in &audio {
            let a = v.abs();
            if a > peak {
                peak = a;
            }
        }
        if peak > 1.0 {
            for v in audio.iter_mut() {
                *v /= peak;
            }
        }
    }
    audio
}

#[repr(C, align(8))]
struct CfgBuf([u8; 1024]);

/// Decode through the *same* compiled miniaudio C library the Python wheel uses
/// (pip package `miniaudio`, module `_miniaudio.abi3.so`, which exports the C API).
#[cfg(unix)]
fn wheel_miniaudio_decode(path: &str, so_path: &str) -> Result<Vec<f32>, String> {
    use libloading::{Library, Symbol};
    // The wheel imports a few CPython symbols it never calls on the decode path. Load a
    // tiny stub library (libpystub.so, next to the wheel .so) first so dlopen can resolve them.
    if let Some(dir) = std::path::Path::new(so_path).parent() {
        let stub = dir.join("libpystub.so");
        if stub.exists() {
            use libloading::os::unix::{Library as ULib, RTLD_GLOBAL, RTLD_NOW};
            if let Ok(l) = unsafe { ULib::open(Some(&stub), RTLD_NOW | RTLD_GLOBAL) } {
                std::mem::forget(l);
            }
        }
    }
    let lib = unsafe { Library::new(so_path) }.map_err(|e| format!("dlopen {so_path}: {e}"))?;
    unsafe {
        let cfg_init: Symbol<unsafe extern "C" fn(u32, u32, u32) -> CfgBuf> = lib
            .get(b"ma_decoder_config_init")
            .map_err(|e| format!("sym ma_decoder_config_init: {e}"))?;
        let decode: Symbol<unsafe extern "C" fn(*const c_char, *const CfgBuf, *mut u64, *mut *mut c_void) -> c_int> =
            lib.get(b"ma_decode_file").map_err(|e| format!("sym ma_decode_file: {e}"))?;
        let free: Symbol<unsafe extern "C" fn(*mut c_void, *mut c_void)> =
            lib.get(b"ma_free").map_err(|e| format!("sym ma_free: {e}"))?;
        let cfg = cfg_init(5, 1, 16000); // ma_format_f32 = 5, mono, 16 kHz
        let c = CString::new(path).map_err(|e| e.to_string())?;
        let mut frames: u64 = 0;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let rc = decode(c.as_ptr(), &cfg, &mut frames, &mut ptr);
        if rc != 0 || ptr.is_null() {
            return Err(format!("wheel miniaudio decode failed rc={rc}"));
        }
        let out = std::slice::from_raw_parts(ptr as *const f32, frames as usize).to_vec();
        free(ptr, std::ptr::null_mut());
        drop(free); drop(decode); drop(cfg_init);
        std::mem::forget(lib);
        Ok(out)
    }
}

pub fn load_audio_file_with(path: &str, clip_peaks: bool, decoder: &str) -> Result<Vec<f32>, String> {
    if !std::path::Path::new(path).exists() {
        return Err(format!("Audio file not found: {path}"));
    }
    let audio = match decoder {
        "ffmpeg" => ffmpeg_pipe(path)?,
        #[cfg(unix)]
        "wheel" => {
            let so = std::env::var("QC_MINIAUDIO_SO").map_err(|_| "QC_MINIAUDIO_SO not set".to_string())?;
            wheel_miniaudio_decode(path, &so)?
        }
        #[cfg(not(unix))]
        "wheel" => return Err("the wheel decoder needs a unix loader; use miniaudio".into()),
        _ => {
            // Prefer the exact miniaudio build the Python app decodes with (bit-identical PCM),
            // when its .so is provided via QC_MINIAUDIO_SO or next to the executable.
            #[cfg(unix)]
            {
                let wheel = wheel_so_path().and_then(|so| wheel_miniaudio_decode(path, &so).ok());
                match wheel {
                    Some(v) if !v.is_empty() => v,
                    _ => match miniaudio_decode(path) {
                        Ok(v) if !v.is_empty() => v,
                        _ => ffmpeg_pipe(path)?,
                    },
                }
            }
            #[cfg(not(unix))]
            {
                match miniaudio_decode(path) {
                    Ok(v) if !v.is_empty() => v,
                    _ => ffmpeg_pipe(path)?,
                }
            }
        }
    };
    Ok(normalize_peaks(audio, clip_peaks))
}

#[cfg(unix)]
fn wheel_so_path() -> Option<String> {
    if let Ok(p) = std::env::var("QC_MINIAUDIO_SO") {
        if std::path::Path::new(&p).exists() {
            return Some(p);
        }
    }
    let exe = std::env::current_exe().ok()?;
    let cand = exe.parent()?.join("_miniaudio.abi3.so");
    if cand.exists() { Some(cand.to_string_lossy().into_owned()) } else { None }
}

/// Decodes audio held in memory (the HTTP server path). Same decoder and peak
/// normalisation as a file on disk, so the result matches `load_audio_file`.
pub fn decode_bytes(data: &[u8]) -> Result<Vec<f32>, String> {
    let audio = match miniaudio_decode_bytes(data) {
        Ok(v) if !v.is_empty() => v,
        _ => ffmpeg_pipe_inner("pipe:0", Some(data))
            .map_err(|_| "could not decode the audio body".to_string())?,
    };
    Ok(normalize_peaks(audio, true))
}

pub fn load_audio_file(path: &str, clip_peaks: bool) -> Result<Vec<f32>, String> {
    if !std::path::Path::new(path).exists() {
        return Err(format!("Audio file not found: {path}"));
    }
    let audio = match miniaudio_decode(path) {
        Ok(v) if !v.is_empty() => v,
        _ => ffmpeg_pipe(path)?,
    };
    Ok(normalize_peaks(audio, clip_peaks))
}
