//! Moves the border between two words to where the sound changes (`_refine_wasl_geminate_boundaries`).

use super::dips::{self, pause_between, VOICELESS};
use super::joins::{classify, crosses_ayah, ends_in_nasal, is_doubled, is_idgham, peak_before, Join};
use super::{follows, set_border, Spot};
use crate::align::spectral::{idgham_release, wasl_boundary};
use crate::audio::Signal;
use crate::math::{min, nearest, r3};
use crate::model::{Phoneme, Sound, Word, FRAME};
use std::collections::HashMap;

/// Undoes at the edges of words what the aligner did to sounds held inside them. Returns the starts
/// it moved within words: word, phoneme, time.
pub fn restore_held(spots: &mut [Spot], aligned: &[Phoneme]) -> Vec<(usize, usize, f64)> {
    let times = |time: fn(&Phoneme) -> Option<f64>| -> HashMap<(i64, &str), f64> {
        aligned.iter().filter_map(|p| Some(((p.peak_frame, p.phoneme.as_str()), time(p)?))).collect()
    };
    let (starts, ends) = (times(|p| p.baseline_start), times(|p| p.baseline_end));
    let find = |map: &HashMap<(i64, &str), f64>, p: &Sound| map.get(&(p.peak_frame?, p.phoneme.as_str())).copied();
    for i in 0..spots.len() {
        let Some(t) = find(&starts, spots[i].word.first()).map(r3) else { continue };
        let touches = |p: &Spot| (spots[i].word.start - p.word.end).abs() <= 0.002 && p.word.start < t;
        if t < spots[i].word.end && i > 0 && touches(&spots[i - 1]) {
            set_border(spots, i, t);
        } else if spots[i].word.start < t && t < spots[i].word.end {
            let Spot { word, pass, shown_start, .. } = &mut spots[i];
            (word.start, word.phonemes[0].start) = (t, t);
            if pass.is_none() {
                *shown_start = t;
            }
        }
    }
    for i in 0..spots.len() {
        let next_start = spots.get(i + 1).map_or(f64::INFINITY, |s| s.word.start);
        let word = &mut spots[i].word;
        if let Some(t) = find(&ends, word.last()).map(r3).filter(|&t| word.end < t && t <= next_start + 0.002) {
            word.end = t;
            word.phonemes.last_mut().unwrap().end = t;
        }
    }
    let mut moved = Vec::new();
    for (i, Spot { word, .. }) in spots.iter_mut().enumerate() {
        let (start, end, sounds) = (word.start, word.end, &mut word.phonemes);
        for j in 1..sounds.len() {
            let Some(t) = find(&starts, &sounds[j]) else { continue };
            let limit = sounds.get(j + 1).map_or(end, |p| p.end);
            let t = r3(end.min(limit.min(start.max(sounds[j - 1].start.max(t)))));
            if (t - sounds[j].start).abs() > 1e-4 {
                moved.push((i, j, sounds[j].start));
                (sounds[j].start, sounds[j - 1].end) = (t, t);
            }
        }
    }
    moved
}

/// Puts back the starts that `restore_held` moved within words.
pub fn restore_within_words(spots: &mut [Spot], moved: &[(usize, usize, f64)]) {
    for &(i, j, t) in moved {
        let word = &mut spots[i].word;
        let from = word.start.max(word.phonemes[j - 1].start);
        let to = word.end.min(word.phonemes[j].end);
        if from <= to {
            let t = r3(to.min(from.max(t)));
            (word.phonemes[j - 1].end, word.phonemes[j].start) = (t, t);
        }
    }
}

/// The border of two words that run into each other.
fn joined(signal: &Signal, a: &Word, b: &Word, join: Join) -> Option<f64> {
    let peak = peak_before(a, join);
    let paused = match join {
        Join::Direct => false,
        Join::WawMim => pause_between(signal, peak, b.start, false),
        Join::DroppedLam => b.start - peak < 0.20 || pause_between(signal, peak, b.start, true),
    };
    let border = if paused {
        None
    } else if join == Join::DroppedLam && ends_in_nasal(a) {
        Some(r3((nearest(peak / FRAME) + 1) as f64 * FRAME))
    } else {
        wasl_boundary(signal.samples, peak, b.start)
    };
    border.filter(|&t| t < b.start)
}

/// The border inside a consonant held over two words.
fn idgham(signal: &Signal, a: &Word, b: &Word) -> Option<f64> {
    let (held, peak) = (b.first(), a.last().peak());
    let c = held.phoneme.chars().next()?;
    let (nasal, length) = (matches!(c, 'م' | 'ن'), held.end - held.start);
    let apart =
        (nasal || matches!(c, 'و' | 'ي')) && b.start - peak >= 0.30 && pause_between(signal, peak, b.start, false);
    if apart || pause_between(signal, held.start, held.end.min(held.start + 0.16), false) {
        return None;
    }
    let horizon = if matches!(c, 'و' | 'ي' | 'ع') && length >= 0.20 { 0.20 } else { 0.16 };
    let border = idgham_release(signal.samples, held.start, held.end, horizon, nasal);
    let border = border.filter(|&t| a.start < t && t < held.end)?;
    // At least 30 ms of the consonant stay in the second word.
    Some(if length >= 0.060 && border > held.end - 0.030 { r3(held.end - 0.030) } else { border })
}

/// The border after a hidden nun or mim: where the nasal is released.
fn hidden_nasal(signal: &Signal, a: &Word, b: &Word) -> Option<f64> {
    let n = a.phonemes.len();
    let anchor = if n >= 2 { a.phonemes[n - 2].peak() } else { a.start };
    if pause_between(signal, anchor, b.start, false) {
        return None;
    }
    let from = (a.last().start + 0.020).max(a.end - 0.020);
    dips::release(&signal.rms10, from, (b.end - 0.040).min(a.end + 0.160))
}

/// Closes a short gap between two words.
fn across_gap(signal: &Signal, a: &Word, b: &Word, join: Option<Join>) -> Option<f64> {
    let gap = b.start - a.end;
    if join == Some(Join::Direct) && gap <= 0.24 {
        let voiceless = b.first().phoneme.starts_with(|c| VOICELESS.contains(c));
        let find = || dips::closure_before_gap(&signal.rms10, a, peak_before(a, Join::Direct), b.start);
        return if voiceless { find() } else { None };
    }
    let plosive = ["ق", "ت", "ط", "ك", "د", "ب", "ج"].contains(&a.last().phoneme.as_str());
    if gap > 0.14 || crosses_ayah(a, b) || !plosive {
        return None;
    }
    let from = nearest(a.end / FRAME).max(0) as usize;
    let to = (nearest(b.start / FRAME) as usize + 1).min(signal.rms40.len());
    let voiced = from < to && min(&signal.rms40[from..to]) as f64 > signal.floor + 4.0;
    voiced.then_some(b.start)
}

fn move_border(spots: &mut [Spot], i: usize, found: Option<f64>) {
    let (a, b) = (&spots[i - 1].word, &spots[i].word);
    if let Some(t) = found.filter(|&t| a.start < t && (t < b.end || t == b.start && b.start > a.end)) {
        set_border(spots, i, t);
    }
}

/// Places every border between two consecutive words.
pub fn place(spots: &mut [Spot], signal: &Signal) {
    for i in 1..spots.len() {
        if !follows(&spots[i - 1], &spots[i]) {
            continue;
        }
        let (a, b) = (&spots[i - 1].word, &spots[i].word);
        let (last, first) = (a.last().phoneme.as_str(), b.first().phoneme.as_str());
        let (gap, join, new_ayah) = (b.start - a.end, classify(a, b), crosses_ayah(a, b));
        let releases = if last == "۾۾۾" { "ب" } else { "دطجذزظ" };
        let hidden = matches!(last, "۾۾۾" | "ںںں") && first.starts_with(|c| releases.contains(c));
        let found = match join {
            _ if gap < -0.02 => None,
            _ if gap > 0.02 => across_gap(signal, a, b, join),
            Some(join) => joined(signal, a, b, join),
            None if !new_ayah && is_idgham(a, b) => idgham(signal, a, b),
            None if hidden => hidden_nasal(signal, a, b),
            None if new_ayah || is_doubled(first) => None,
            None => {
                let found = dips::onset(signal, a, b);
                move_border(spots, i, found);
                dips::late_onset(signal, &spots[i - 1].word, &spots[i].word)
            }
        };
        move_border(spots, i, found);
    }
}
