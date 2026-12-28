//! When exactly each phoneme sounds: CTC forced alignment, then borders placed by ear
//! (src/aligner/ctc_aligner.py).

mod held;
mod onset;
mod silence;
pub mod spectral;
mod trellis;

use crate::audio::{vad::Pause, Signal};
use crate::math::{nearest, r3, round};
use crate::model::{Phoneme, Timeline, Tokens, BLANK, FRAME, LOOKAHEAD};

pub const DEFAULT_BLANK_PENALTY: f32 = 4.0;
/// The encoder's look-ahead in whole frames.
const SHIFT: i64 = 6;

/// First and last (exclusive) frame of each phoneme, -1 for one the trellis passed over.
struct Spans {
    starts: Vec<i64>,
    ends: Vec<i64>,
}

fn seconds(frame: i64) -> f64 {
    ((frame as f64 - LOOKAHEAD) * FRAME).max(0.0)
}

/// Start and end times without overlaps, onsets after a pause moved to where the sound begins.
fn times(spans: &Spans, signal: &Signal, phonemes: &[Phoneme]) -> (Vec<f64>, Vec<f64>) {
    let mut s: Vec<f64> = spans.starts.iter().map(|&f| seconds(f)).collect();
    let mut e: Vec<f64> = spans.ends.iter().zip(&s).map(|(&f, &s)| seconds(f).max(s)).collect();
    onset::pull_back_10ms(&mut s, &e, signal, phonemes);
    for k in 1..s.len() {
        s[k] = s[k].max(e[k - 1]);
        e[k] = e[k].max(s[k]);
    }
    for k in (1..s.len()).rev() {
        e[k - 1] = e[k - 1].min(s[k]);
        s[k - 1] = s[k - 1].min(e[k - 1]);
    }
    (s, e)
}

/// Aligns the phonemes of the timeline with the recording.
pub fn align(
    timeline: &Timeline,
    tokens: &Tokens,
    signal: &Signal,
    pauses: &[Pause],
    blank_penalty: f32,
) -> Vec<Phoneme> {
    let Timeline { phonemes, logprobs } = timeline;
    if phonemes.is_empty() {
        return Vec::new();
    }
    let ids: Vec<usize> = phonemes.iter().map(|p| *tokens.get(&p.phoneme).unwrap_or(&BLANK)).collect();
    let trellis::Path { mut spans, peaks } = trellis::search(logprobs, &ids, phonemes, blank_penalty);
    silence::trim(&mut spans, logprobs.frames(), signal, pauses);
    let (mut base_s, base_e) = times(&spans, signal, phonemes);
    let before = spans.starts.clone();
    held::split_held_sounds(&mut spans, logprobs, &ids, tokens, signal);
    let (mut s, e) = times(&spans, signal, phonemes);
    for k in 0..s.len() {
        let previous = if k == 0 { 0.0 } else { e[k - 1] };
        let fits = previous - 1e-4 <= base_s[k] && base_s[k] <= e[k] + 1e-4;
        if spans.starts[k] == before[k] && (s[k] - base_s[k]).abs() > 1e-4 && fits {
            s[k] = e[k].min(previous.max(base_s[k]));
        }
    }
    onset::pull_back_fricatives(&mut s, &mut base_s, &e, logprobs, phonemes, tokens);

    let duration = signal.samples.len() as f64 / crate::audio::SAMPLE_RATE;
    let finish = |(k, p): (usize, &Phoneme)| {
        let start = duration.min(s[k].max(0.0));
        let end = duration.min(start.max(e[k]));
        let base_start = duration.min(base_s[k].max(0.0));
        let base_end = duration.min(base_start.max(base_e[k]));
        let (peak, confidence) = peaks[k];
        Phoneme {
            phoneme: p.phoneme.clone(),
            start: r3(start),
            end: r3(end),
            confidence: round(confidence as f64, 2),
            is_recovered: p.is_recovered,
            start_frame: nearest(start / FRAME),
            end_frame: nearest(end / FRAME),
            peak_frame: peak,
            peak_timestamp: r3(duration.min(start.max(end.min(seconds(peak))))),
            raw_start: Some(p.start),
            raw_end: Some(p.end),
            baseline_start: ((base_start - start).abs() > 1e-4).then(|| r3(base_start)),
            baseline_end: ((base_end - end).abs() > 1e-4).then(|| r3(base_end)),
        }
    };
    phonemes.iter().enumerate().map(finish).collect()
}
