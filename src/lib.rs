//! Library surface of the Quran Recite2Text Rust engine.
//!
//! The CLI (`src/run.rs`) and the C ABI (`src/ffi.rs`) are both thin wrappers over
//! `pipeline`, so every embedder runs exactly the code the CLI runs.

pub mod aligner;
#[cfg(not(target_arch = "wasm32"))]
pub mod audio;
#[cfg(target_arch = "wasm32")]
pub mod audio_wasm;
pub mod config;
pub mod dephonemizer;
pub mod matching;
pub mod minimal_export;
pub mod models;
pub mod np;
#[cfg(feature = "native")]
pub mod pipeline;
pub mod quran_phonetizer;
pub mod quran_phonetizer_rules;
pub mod state_specs;
pub mod tables;
pub mod transcriber;
pub mod vad;
#[cfg(feature = "native")]
pub mod worker;

#[cfg(feature = "native")]
pub mod ffi;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
pub mod serve;

#[cfg(feature = "wasm")]
pub mod wasm;
