//! Sound in, features out: decoding, spectra and speech detection.

#[cfg(feature = "native")]
mod decode;
pub mod spectrum;
pub mod vad;

#[cfg(feature = "native")]
pub use decode::{load_audio_file, pcm_from_le_bytes};

/// Everything after decoding works on mono samples at this rate.
pub const SAMPLE_RATE: f64 = 16000.0;

/// A recording with its loudness (dB) in steps of 40 ms and 10 ms.
pub struct Signal<'a> {
    pub samples: &'a [f32],
    pub rms40: Vec<f32>,
    pub rms10: Vec<f32>,
}

impl<'a> Signal<'a> {
    pub fn new(samples: &'a [f32]) -> Self {
        Self { samples, rms40: spectrum::loudness(samples, 640), rms10: spectrum::loudness(samples, 160) }
    }
}
