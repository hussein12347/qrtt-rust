//! Viterbi search for the phoneme sequence through the CTC log-probabilities, with blanks in between.

use super::Spans;
use crate::model::{LogProbs, Phoneme, BLANK};

const NEVER: f32 = -1e30;
const REACHED: f32 = -1e29;
/// Long recordings only search this many states around the peaks the decoder heard.
const BAND: usize = 512;

pub struct Path {
    pub spans: Spans,
    /// The loudest frame of each phoneme and how far it stands above the runner-up.
    pub peaks: Vec<(i64, f32)>,
}

/// First state of the search band at each frame: `np.interp` through the decoder's peaks.
fn band_starts(phonemes: &[Phoneme], frames: usize, states: usize) -> Vec<usize> {
    if states <= BAND {
        return vec![0; frames];
    }
    let mut points: Vec<(f64, f64)> = Vec::new();
    for (k, p) in phonemes.iter().enumerate() {
        if points.last().map_or(true, |last| p.peak_frame as f64 > last.0) {
            points.push((p.peak_frame as f64, (2 * k + 1) as f64));
        }
    }
    if points.len() < 2 {
        points = vec![(0.0, 0.0), (frames as f64 - 1.0, states as f64 - 1.0)];
    }
    let mut i = 0;
    let guide = (0..frames).map(|t| {
        let t = t as f64;
        while i + 1 < points.len() && points[i + 1].0 <= t {
            i += 1;
        }
        match (points[i], points.get(i + 1)) {
            (a, Some(b)) if t > a.0 => (b.1 - a.1) / (b.0 - a.0) * (t - a.0) + a.1,
            (a, _) => a.1,
        }
    });
    guide.map(|state| (state as usize).saturating_sub(BAND / 2).min(states - BAND)).collect()
}

pub fn search(lp: &LogProbs, ids: &[usize], phonemes: &[Phoneme], blank_penalty: f32) -> Path {
    let (frames, count) = (lp.frames(), 2 * ids.len() + 1);
    // Blanks at the even states, phonemes at the odd ones.
    let states: Vec<usize> = (0..count).map(|s| if s % 2 == 1 { ids[s / 2] } else { BLANK }).collect();
    let width = count.min(BAND);
    let bases = band_starts(phonemes, frames, count);
    let mut steps = vec![0u8; frames * width];
    let (mut prev, mut curr) = (vec![NEVER; count], vec![NEVER; count]);
    prev[0] = lp.row(0)[states[0]];
    prev[1] = lp.row(0)[states[1]];
    for t in 1..frames {
        let (base, row) = (bases[t], lp.row(t));
        curr[base.saturating_sub(2)..count.min(base + width + 2)].fill(NEVER);
        let from = base.max((count + 2 * t).saturating_sub(2 * frames + 2));
        for s in from..count.min(base + width).min(2 * t + 2) {
            let (mut best, mut step) = (prev[s], 0);
            if s >= 1 && prev[s - 1] > best {
                (best, step) = (prev[s - 1], 1);
            }
            // The blank between two different phonemes may be skipped.
            if s >= 2 && states[s] != states[s - 2] && prev[s - 2] > best {
                (best, step) = (prev[s - 2], 2);
            }
            steps[t * width + s - base] = step;
            if best > REACHED {
                // Summed in float64 and rounded once on store, as numba types this expression.
                let penalty = if states[s] == BLANK { blank_penalty as f64 } else { 0.0 };
                curr[s] = (best as f64 + (row[states[s]] as f64 - penalty)) as f32;
            }
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    let mut state = if prev[count - 2] > prev[count - 1] { count - 2 } else { count - 1 };
    if prev[state] <= REACHED {
        let better = |best: usize, s: usize| if prev[s] > prev[best] { s } else { best };
        state = (0..count).rev().fold(count - 1, better);
    }
    let mut spans = Spans { starts: vec![-1; ids.len()], ends: vec![-1; ids.len()] };
    for t in (0..frames).rev() {
        if state % 2 == 1 {
            spans.starts[state / 2] = t as i64;
            spans.ends[state / 2] = spans.ends[state / 2].max(t as i64 + 1);
        }
        let step = match state.checked_sub(bases[t]) {
            Some(s) if s < width => steps[t * width + s] as usize,
            Some(_) => 1,
            None => 0,
        };
        state = state.saturating_sub(step);
    }

    let peak = |(k, &id): (usize, &usize)| {
        let (start, end) = (spans.starts[k], spans.ends[k]);
        if start < 0 {
            return (-1, 0.5);
        }
        let louder = |best: usize, f: usize| if lp.at(f, id) > lp.at(best, id) { f } else { best };
        let frame = (start as usize..end as usize).fold(start as usize, louder);
        let others = lp.row(frame).iter().enumerate().filter(|(c, _)| *c != id);
        let runner_up = others.map(|(_, &v)| v).fold(NEVER, f32::max);
        (frame as i64, (lp.at(frame, id) - runner_up as f64).max(0.1) as f32)
    };
    let peaks = ids.iter().enumerate().map(peak).collect();
    Path { spans, peaks }
}
