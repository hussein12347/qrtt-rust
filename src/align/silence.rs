//! Blank frames after a phoneme belong to it while it still sounds, and to nobody once it is silent
//! (`_apply_acoustic_held_blank_refinement`).

use super::{Spans, SHIFT};
use crate::audio::{vad::Pause, Signal};
use crate::math::{max, min, nearest, percentile};
use crate::model::FRAME;

/// The level the recording falls to when nobody recites.
pub fn noise_floor(rms: &[f32], percentile: fn(&[f32], f64) -> f64) -> f64 {
    let audible: Vec<f32> = rms.iter().copied().filter(|v| *v > -65.0).collect();
    match (audible.len(), rms.len()) {
        (51.., _) => percentile(&audible, 2.0),
        (_, 1..) => percentile(rms, 5.0),
        _ => -55.0,
    }
}

/// The last quiet run of at least `shortest` frames, or 2 inside a detected pause.
fn last_valley(quiet: &[bool], shortest: usize, offset: usize, paused: &[bool]) -> Option<(usize, usize)> {
    let mut end = offset;
    let runs = quiet.chunk_by(|a, b| a == b).map(|run| {
        let start = end;
        end += run.len();
        (run[0], start, end)
    });
    let deep = |a: usize, b: usize| b - a >= shortest || b - a >= 2 && paused[a..b].contains(&true);
    runs.filter(|&(quiet, a, b)| quiet && deep(a, b)).last().map(|(_, a, b)| (a, b))
}

/// Ends each phoneme where its sound stops and starts the next one where the sound resumes.
pub fn trim(spans: &mut Spans, frames: usize, signal: &Signal, pauses: &[Pause]) {
    let Spans { starts, ends } = spans;
    let (n, rms, count) = (starts.len(), &signal.rms40, signal.rms40.len());
    let floor = noise_floor(rms, percentile);
    let db = |i: usize| rms[i] as f64;
    let peak = |a: usize, b: usize| max(&rms[a..b]) as f64;
    let frame = |f: i64| (f - SHIFT).max(0) as usize;
    let mut paused = vec![false; count];
    for p in pauses {
        let (a, b) = (nearest(p.start / FRAME) as usize, (nearest(p.end / FRAME) as usize).min(count));
        paused[a.min(b)..b].fill(true);
    }

    for k in 0..n - 1 {
        let limit = starts[k + 1].min(frames as i64);
        if ends[k] < 0 || limit <= ends[k] {
            continue;
        }
        let (a, b) = (frame(ends[k]), frame(limit).min(count));
        let end = std::mem::replace(&mut ends[k], limit);
        if b < a + 3 {
            continue;
        }
        let left = frame(starts[k]);
        let right = frame(starts[k + 1]).min(count - 1);
        let right_end = frame(ends[k + 1] + 2).max(right + 3).min(count);
        let (left_db, right_db) = (peak(left, a + 1), peak(right, right_end));
        let relative = left_db.min(right_db) - 11.0;
        let mut cut = relative.min(floor + 6.0);
        let mut quiet: Vec<bool> = (a..b).map(|i| paused[i] || db(i) <= cut).collect();
        let mut valley = last_valley(&quiet, 3, a, &paused);
        let deep = valley.is_none();
        if deep && b - a >= 4 {
            cut = relative;
            quiet = (a..b).map(|i| db(i) <= cut).collect();
            valley = last_valley(&quiet, 4, a, &paused)
                .filter(|&(from, to)| left_db.min(right_db) - min(&rms[from..to]) as f64 >= 12.0);
        }
        let Some((from, to)) = valley else { continue };
        let lowest = min(&rms[from..to]) as f64;
        let near_left = left.max(from.saturating_sub(12));
        let before = if from > near_left { peak(near_left, from) } else { left_db };
        let near_right = (to + 12).max(right_end).min(count);
        let after = if near_right > to { peak(to, near_right) } else { right_db };
        if !deep && lowest > floor + 4.0 && before.min(after) - lowest < 5.5 {
            continue; // a dip, not a silence
        }
        ends[k] = end.max(from as i64 + 1 + SHIFT).min(limit);
        let loud = (cut + 5.0).max(right_db - 8.0);
        let resumes = |i: &usize| !quiet[i - a] && db(*i) >= loud && (i + 1 >= b || db(i + 1) >= cut + 2.0);
        if let Some(resume) = (to..b).find(resumes) {
            if b - resume >= 3 && resume as i64 + SHIFT > ends[k] {
                starts[k + 1] = resume as i64 + SHIFT;
            }
        }
    }

    // The last phoneme lasts until its sound dies away.
    let last = frame(ends[n - 1]);
    if ends[n - 1] < 0 || last >= count {
        return;
    }
    let recent = last.min(frame(starts[n.saturating_sub(5)]));
    let speech = percentile(&rms[recent..=last], 75.0);
    let tail = if count - last >= 8 { percentile(&rms[last..], 5.0) } else { floor };
    let stop = (speech - 8.0).min((floor.min(tail) + 6.0).max(speech - 12.0));
    let mut voiced = last;
    for f in last..count {
        if db(f) >= stop {
            voiced = f + 1;
        } else if f + 1 - voiced >= 4 {
            break;
        }
    }
    if voiced > last {
        ends[n - 1] = ends[n - 1].max((voiced as i64 + SHIFT).min(frames as i64));
    }
}
