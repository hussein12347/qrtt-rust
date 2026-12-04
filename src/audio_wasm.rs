//! WebAssembly stand-in for `audio`.
//!
//! A browser cannot use miniaudio or spawn ffmpeg, so the wasm build has no audio
//! decoding. Hosts decode with WebAudio and call `qrtt_run_pcm`.

pub const SAMPLE_RATE: usize = 16000;

pub fn normalize_peaks(audio: Vec<f32>, _clip_peaks: bool) -> Vec<f32> {
    audio
}

pub fn load_audio_file_with(_path: &str, _clip_peaks: bool, _decoder: &str) -> Result<Vec<f32>, String> {
    Err("this build has no audio decoder; decode on the host and use qrtt_run_pcm".into())
}

pub fn load_audio_file(path: &str, clip_peaks: bool) -> Result<Vec<f32>, String> {
    load_audio_file_with(path, clip_peaks, "miniaudio")
}
