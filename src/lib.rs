//! Quran Recite To Text - Rust: word, phoneme and letter timings for a recitation.
//!
//! audio -> speech segments -> phonemes -> CTC alignment -> mushaf words -> letters -> JSON

pub mod align;
pub mod audio;
pub mod listen;
pub mod math;
pub mod model;
