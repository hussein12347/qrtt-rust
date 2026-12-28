//! Quran Recite To Text - Rust: word, phoneme and letter timings for a recitation.
//!
//! The CLI (`src/main.rs`), the C ABI (`src/ffi.rs`) and the browser build (`src/wasm.rs`)
//! are thin wrappers over `pipeline`.

pub mod aligner;
#[cfg(feature = "native")]
pub mod audio;
pub mod config;
pub mod dephonemizer;
#[cfg(feature = "native")]
pub mod export;
#[cfg(feature = "native")]
pub mod ffi;
pub mod matching;
#[cfg(feature = "native")]
pub mod minimal_export;
pub mod models;
pub mod np;
pub mod pipeline;
pub mod quran_phonetizer;
mod quran_phonetizer_rules;
#[cfg(feature = "wasm")]
mod qurancaption;
#[cfg(feature = "native")]
mod state_specs;
mod tables;
pub mod transcriber;
pub mod vad;
#[cfg(feature = "wasm")]
pub mod wasm;
