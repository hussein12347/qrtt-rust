//! Hearing the phonemes: the two neural models, CTC decoding and the timeline they fill.

pub mod ctc;
#[cfg(feature = "native")]
pub mod models;
pub mod recovery;
