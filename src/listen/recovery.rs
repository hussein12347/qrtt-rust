//! A second pass over long stretches of audible speech the first one left empty (SpeechRecoveryEngine).

use super::ctc::Heard;
use crate::audio::{spectrum::fbank, vad::level, SAMPLE_RATE};
use crate::math::{nearest, r3, round};
use crate::model::{Phoneme, Timeline, FRAME};
use serde_json::{json, Value};

const MIN_HOLE_S: f64 = 1.40;
const MIN_LEVEL_DB: f64 = -55.0;
const SAME_SOUND_S: f64 = 0.20;

/// A hole in the timeline that contains sound, with the features to transcribe it.
pub struct Gap {
    prev: Option<Phoneme>,
    next: Option<Phoneme>,
    start: f64,
    end: f64,
    padded: (f64, f64),
    level: f64,
    pub feats: Vec<f32>,
    /// Filled in by the caller before `merge`.
    pub heard: Heard,
}

/// The audible holes, and how many there are with the silent ones.
pub fn find_gaps(audio: &[f32], duration: f64, phonemes: &[Phoneme]) -> (usize, Vec<Gap>) {
    let sample = |t: f64| (nearest(t * SAMPLE_RATE).max(0) as usize).min(audio.len());
    let (mut scanned, mut gaps) = (0, Vec::new());
    for i in 0..=phonemes.len() {
        let (prev, next) = (i.checked_sub(1).map(|p| &phonemes[p]), phonemes.get(i));
        let (start, end) = (prev.map_or(0.0, |p| p.end), next.map_or(duration, |p| p.start));
        if end - start < MIN_HOLE_S {
            continue;
        }
        scanned += 1;
        let hole = &audio[sample(start)..sample(end).max(sample(start))];
        let padded = ((start - 0.16).max(0.0), (end + 0.24).min(duration));
        if !hole.is_empty() && level(hole) as f64 >= MIN_LEVEL_DB {
            let feats = fbank(&audio[sample(padded.0)..sample(padded.1)]);
            let (prev, next, level) = (prev.cloned(), next.cloned(), level(hole) as f64);
            gaps.push(Gap { prev, next, start, end, padded, level, feats, heard: Heard::default() });
        }
    }
    (scanned, gaps)
}

/// The phonemes of a transcribed gap that lie in the hole and don't repeat its neighbours.
fn recovered(gap: &Gap) -> Vec<Phoneme> {
    let offset = gap.padded.0;
    let frame = |t: f64| nearest(t / FRAME);
    let place = |p: &Phoneme| {
        let peak = r3(offset + if p.peak_frame > 0 { p.peak_timestamp } else { (p.start + p.end) / 2.0 });
        let (start, end) = (r3(offset + p.start), r3(offset + p.end));
        Phoneme {
            start,
            end,
            start_frame: frame(start),
            end_frame: frame(end),
            peak_frame: frame(peak),
            peak_timestamp: peak,
            is_recovered: true,
            ..p.clone()
        }
    };
    let inside = |p: &Phoneme| gap.start - 0.08 <= p.peak_timestamp && p.peak_timestamp <= gap.end + 0.08;
    let mut found: Vec<Phoneme> = gap.heard.phonemes.iter().map(place).filter(inside).collect();
    if let (Some(first), Some(prev)) = (found.first(), &gap.prev) {
        if first.phoneme == prev.phoneme && (first.start - prev.start).abs() < SAME_SOUND_S {
            found.remove(0);
        }
    }
    if let (Some(last), Some(next)) = (found.last(), &gap.next) {
        if last.phoneme == next.phoneme && (last.end - next.end).abs() < SAME_SOUND_S {
            found.pop();
        }
    }
    // In order, without overlaps.
    let mut earliest = gap.prev.as_ref().map_or(0.0, |p| p.end);
    let count = found.len();
    for (k, p) in found.iter_mut().enumerate() {
        let mut start = p.start.max(earliest);
        let mut end = start.max(p.end);
        if let Some(next) = gap.next.as_ref().filter(|_| k + 1 == count) {
            end = earliest.max(end.min(next.start));
            start = start.min(end);
        }
        (p.start, p.end) = (r3(start), r3(end));
        earliest = p.end;
    }
    found
}

/// Adds the transcribed gaps to the timeline. Returns `recovered_speech.json`.
pub fn merge(scanned: usize, gaps: &[Gap], timeline: &mut Timeline) -> Value {
    let (mut events, mut count) = (Vec::new(), 0);
    for gap in gaps {
        let found = recovered(gap);
        if found.len() < 2 {
            continue;
        }
        let sound = |p: &Phoneme| {
            json!({"phoneme": p.phoneme, "start": p.start, "end": p.end, "duration": r3(p.end - p.start),
                   "confidence": round(p.confidence, 2)})
        };
        events.push(json!({
            "event_id": events.len() + 1,
            "gap_start": r3(gap.start),
            "gap_end": r3(gap.end),
            "gap_duration": r3(gap.end - gap.start),
            "padded_start": r3(gap.padded.0),
            "padded_end": r3(gap.padded.1),
            "energy_db": round(gap.level, 1),
            "recovered_text": found.iter().map(|p| p.phoneme.as_str()).collect::<String>(),
            "phoneme_count": found.len(),
            "recovered_phonemes": found.iter().map(sound).collect::<Vec<_>>(),
        }));
        count += found.len();
        timeline.phonemes.extend(found);

        let (global, local) = (&mut timeline.logprobs, &gap.heard.logprobs);
        let frame = |t: f64| nearest(t / FRAME) as usize;
        let (from, to) = (frame(gap.start), frame(gap.end).min(global.frames()));
        let at = frame(gap.start - gap.padded.0);
        if to > from && at + to - from <= local.frames() {
            let vocab = global.vocab;
            let source = &local.data[at * vocab..(at + to - from) * vocab];
            global.data[from * vocab..to * vocab].copy_from_slice(source);
        }
    }
    timeline.phonemes.sort_by(|a, b| a.start.total_cmp(&b.start));
    json!({
        "recovery_summary": {
            "scanned_gaps_count": scanned,
            "speech_holes_detected": events.len(),
            "recovered_events_count": events.len(),
            "recovered_phonemes_count": count,
            "energy_threshold_db": MIN_LEVEL_DB,
            "min_hole_duration_s": MIN_HOLE_S,
        },
        "recovery_events": events,
    })
}
