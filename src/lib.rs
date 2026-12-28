//! Quran Recite To Text - Rust: word, phoneme and letter timings for a recitation.
//!
//! audio -> speech segments -> phonemes -> CTC alignment -> mushaf words -> letters -> JSON

pub mod align;
pub mod audio;
pub mod export;
pub mod host;
pub mod letters;
pub mod listen;
pub mod matching;
pub mod math;
pub mod model;
#[cfg(feature = "native")]
pub mod pipeline;
mod refine;
