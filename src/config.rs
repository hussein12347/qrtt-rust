//! Global assembly of the per-segment CTC output into one timeline.
//!
//! Mirrors transcribe_audio in src/transcriber.py: a global log-probability matrix
//! (pauses are pure CTC blank), the per-segment copy with its frame bounds, and the
//! mapping of each segment's phonemes onto the global timeline.

use crate::transcriber::SegResult;
use crate::np;
use crate::vad::Segment;

pub const FRAME_STEP: f64 = 0.04;
pub const BLANK_ID: usize = 250;
pub const EDGE_TOLERANCE_S: f64 = 0.40;
const BLANK_FILL: f32 = -50.0;

#[derive(Clone)]
pub struct GlobalPhoneme {
    pub phoneme: String,
    pub start: f64,
    pub end: f64,
    pub start_frame: usize,
    pub end_frame: usize,
    pub peak_frame: usize,
    pub peak_timestamp: f64,
    pub confidence: f64,
    pub is_recovered: bool,
}

pub struct Assembly {
    pub total_frames: usize,
    pub vocab: usize,
    pub logprobs: Vec<f32>,
    pub phonemes: Vec<GlobalPhoneme>,
}

pub fn assemble(audio_duration: f64, segments: &[Segment], results: &[SegResult]) -> Assembly {
    let total_frames = (audio_duration / FRAME_STEP).ceil() as usize;
    let vocab = results.iter().map(|r| r.vocab).max().unwrap_or(0);
    let mut logprobs = vec![BLANK_FILL; total_frames * vocab];
    if vocab > BLANK_ID {
        for f in 0..total_frames {
            logprobs[f * vocab + BLANK_ID] = 0.0;
        }
    }
    let mut phonemes: Vec<GlobalPhoneme> = Vec::new();
    let n = segments.len();
    for s_idx in 0..n {
        let seg = &segments[s_idx];
        let r = &results[s_idx];
        let seg_frames = if r.vocab == 0 { 0 } else { r.logprobs.len() / r.vocab };
        if seg_frames == 0 {
            continue;
        }
        let start_frame = np::round_dec(seg.padded_start / FRAME_STEP, 0).max(0.0) as usize;
        let mut end_frame = (start_frame + seg_frames).min(total_frames);
        if s_idx + 1 < n {
            let next_start = np::round_dec(segments[s_idx + 1].padded_start / FRAME_STEP, 0).max(0.0) as usize;
            end_frame = end_frame.min(next_start);
        }
        if end_frame > start_frame {
            let frames_to_copy = end_frame - start_frame;
            let src = &r.logprobs[..frames_to_copy * vocab];
            logprobs[start_frame * vocab..end_frame * vocab].copy_from_slice(src);
        }
        let seg_duration = seg.padded_end - seg.padded_start;
        for p in &r.phonemes {
            if p.start > seg_duration + EDGE_TOLERANCE_S {
                continue;
            }
            let g_start = np::round_dec(seg.padded_start + p.start, 3);
            let g_end = np::round_dec(audio_duration, 3).min(np::round_dec(seg.padded_start + p.end, 3));
            let peak_ts = np::round_dec(p.peak_frame as f64 * FRAME_STEP, 4);
            let mut g_pk = if peak_ts != 0.0 {
                np::round_dec(seg.padded_start + peak_ts, 3)
            } else {
                np::round_dec((g_start + g_end) / 2.0, 3)
            };
            g_pk = np::round_dec(audio_duration, 3).min(g_pk);
            phonemes.push(GlobalPhoneme {
                phoneme: p.phoneme.clone(),
                start: g_start,
                end: g_end,
                start_frame: start_frame + p.start_frame,
                end_frame: start_frame + p.end_frame,
                peak_frame: start_frame + p.peak_frame,
                peak_timestamp: g_pk,
                confidence: p.confidence,
                is_recovered: false,
            });
        }
    }
    phonemes.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap_or(std::cmp::Ordering::Equal));
    Assembly { total_frames, vocab, logprobs, phonemes }
}

pub fn fnv1a(bytes: &[u8]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}
