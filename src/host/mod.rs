//! The ways in from other languages: a C library, and WebAssembly for browsers.

#[cfg(feature = "native")]
pub mod ffi;
#[cfg(feature = "wasm")]
pub mod wasm;
