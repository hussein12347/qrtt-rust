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
pub mod matching;
pub mod models;
pub mod np;
pub mod pipeline;
pub mod state_specs;
pub mod tables;
pub mod transcriber;
pub mod vad;
pub mod worker;

pub mod ffi;
#[cfg(not(target_arch = "wasm32"))]
pub mod serve;
