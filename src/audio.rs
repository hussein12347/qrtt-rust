//! Audio decoding to 16 kHz mono f32 (mirrors src/audio.py): the bundled miniaudio first,
//! then an `ffmpeg` found on PATH for containers miniaudio does not read.

use std::ffi::{c_char, c_int, c_void, CString};
use std::process::{Command, Stdio};

extern "C" {
    fn qrtt_decode_file(path: *const c_char, out_frames: *mut u64, out_ptr: *mut *mut c_void) -> c_int;
    fn qrtt_free(p: *mut c_void);
}

fn miniaudio_decode(path: &str) -> Result<Vec<f32>, String> {
    let c = CString::new(path).map_err(|e| e.to_string())?;
    let mut frames: u64 = 0;
    let mut ptr: *mut c_void = std::ptr::null_mut();
    let rc = unsafe { qrtt_decode_file(c.as_ptr(), &mut frames, &mut ptr) };
    if rc != 0 || ptr.is_null() {
        return Err(format!("miniaudio decode failed (rc={rc})"));
    }
    let out = unsafe { std::slice::from_raw_parts(ptr as *const f32, frames as usize) }.to_vec();
    unsafe { qrtt_free(ptr) };
    Ok(out)
}

fn ffmpeg_decode(path: &str) -> Result<Vec<f32>, String> {
    let out = Command::new("ffmpeg")
        .args(["-v", "quiet", "-nostdin", "-threads", "2", "-y", "-i", path])
        .args(["-vn", "-sn", "-dn", "-f", "f32le", "-ac", "1", "-ar", "16000", "-"])
        .stderr(Stdio::null())
        .output()
        .map_err(|e| format!("ffmpeg: {e}"))?;
    if !out.status.success() || out.stdout.is_empty() {
        return Err("ffmpeg produced no audio".into());
    }
    Ok(pcm_from_le_bytes(&out.stdout))
}

/// Raw little-endian f32 samples.
pub fn pcm_from_le_bytes(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

/// Scales the signal down when its peak exceeds 1.0.
pub fn normalize_peaks(audio: &mut [f32]) {
    let peak = audio.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    if peak > 1.0 {
        for v in audio.iter_mut() {
            *v /= peak;
        }
    }
}

pub fn load_audio_file(path: &str) -> Result<Vec<f32>, String> {
    if !std::path::Path::new(path).exists() {
        return Err(format!("Audio file not found: {path}"));
    }
    let mut audio = match miniaudio_decode(path) {
        Ok(v) if !v.is_empty() => v,
        _ => ffmpeg_decode(path).map_err(|e| format!("Failed to decode audio file: {path} ({e})"))?,
    };
    normalize_peaks(&mut audio);
    Ok(audio)
}
