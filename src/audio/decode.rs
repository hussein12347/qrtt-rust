//! Audio files to 16 kHz mono (src/audio.py): the bundled miniaudio first, then an `ffmpeg` on PATH.

use std::ffi::{c_char, c_int, CString};
use std::process::Command;

extern "C" {
    fn qrtt_decode_file(path: *const c_char, frames: *mut u64, samples: *mut *mut f32) -> c_int;
    fn qrtt_free(samples: *mut f32);
}

fn miniaudio(path: &str) -> Option<Vec<f32>> {
    let path = CString::new(path).ok()?;
    let (mut frames, mut samples) = (0, std::ptr::null_mut());
    unsafe {
        if qrtt_decode_file(path.as_ptr(), &mut frames, &mut samples) != 0 || samples.is_null() {
            return None;
        }
        let out = std::slice::from_raw_parts(samples, frames as usize).to_vec();
        qrtt_free(samples);
        Some(out).filter(|v| !v.is_empty())
    }
}

fn ffmpeg(path: &str) -> Result<Vec<f32>, String> {
    let out = Command::new("ffmpeg")
        .args(["-v", "quiet", "-nostdin", "-threads", "2", "-y", "-i", path])
        .args(["-vn", "-sn", "-dn", "-f", "f32le", "-ac", "1", "-ar", "16000", "-"])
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

/// Decodes a file, scaled down when its peak exceeds 1.
pub fn load_audio_file(path: &str) -> Result<Vec<f32>, String> {
    if !std::path::Path::new(path).exists() {
        return Err(format!("Audio file not found: {path}"));
    }
    let mut audio = match miniaudio(path) {
        Some(audio) => audio,
        None => ffmpeg(path).map_err(|e| format!("Failed to decode audio file: {path} ({e})"))?,
    };
    let peak = audio.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    if peak > 1.0 {
        audio.iter_mut().for_each(|v| *v /= peak);
    }
    Ok(audio)
}
