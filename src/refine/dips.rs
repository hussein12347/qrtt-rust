//! Finds the short dips in loudness that separate two sounds, on curves with a value every 10 ms.

use crate::audio::{spectrum::band_energy, Signal};
use crate::math::{argmax, argmin, max, mean, min, nearest, percentile, r3};
use crate::model::{Word, FRAME};
use std::ops::Range;

/// The mel bands of the voice.
const VOICE: Range<usize> = 4..14;
const FRICATIVES: &str = "فشصسثحخ";
/// Consonants that are a dip themselves.
const STOPS: &str = "تكقطدبجفسشخحذزثصضظ";

fn at(seconds: f64) -> usize {
    nearest(seconds / 0.010).max(0) as usize
}

fn time(i: usize) -> f64 {
    r3(i as f64 * 0.010)
}

/// How far the values around `lowest` stay at or below `limit`, inside `within`.
fn dip(values: &[f32], lowest: usize, limit: f64, within: Range<usize>) -> (usize, usize) {
    let low = |i: &usize| values[*i] as f64 <= limit;
    let enter = (within.start..lowest).rev().take_while(low).last().unwrap_or(lowest);
    let exit = (lowest + 1..within.end).take_while(low).last().unwrap_or(lowest);
    (enter, exit)
}

fn lowest(values: &[f32], within: Range<usize>) -> (usize, f64) {
    let i = within.start + argmin(&values[within]);
    (i, values[i] as f64)
}

fn loudest(values: &[f32]) -> f64 {
    if values.is_empty() {
        -99.0
    } else {
        max(values) as f64
    }
}

pub fn ends_in(text: &str, set: &str) -> bool {
    text.chars().next_back().is_some_and(|c| set.contains(c))
}

/// Whether 120 ms of near silence separate a peak from the next word.
pub fn pause_between(signal: &Signal, peak: f64, next_start: f64, near_peak: bool) -> bool {
    let rms = &signal.rms40;
    let from = (nearest(peak / FRAME) + 1).max(0) as usize;
    let to = ((next_start / FRAME + 1e-6) as usize).min(rms.len());
    if to < from + 4 {
        return false;
    }
    let part = &rms[from..if near_peak { to.min(from + 10) } else { to }];
    let top = argmax(&part[..=4.min(part.len() - 3)]);
    let quiet = (part[top] as f64 - 10.5).max(signal.floor + 5.0);
    part[top + 1..].windows(3).any(|w| w.iter().all(|&v| v as f64 <= quiet))
}

/// The sharpest rise of loudness: where a held nasal is released.
pub fn release(rms: &[f32], from: f64, to: f64) -> Option<f64> {
    let (from, to) = (at(from), at(to).min(rms.len()));
    if to < from + 4 {
        return None;
    }
    let part = &rms[from..to];
    let rise = |j: usize| mean(&part[j + 1..part.len().min(j + 4)]) as f64 - min(&part[j.saturating_sub(3)..=j]) as f64;
    let best = (2..part.len() - 2).map(|j| (j, rise(j))).reduce(|a, b| if b.1 > a.1 { b } else { a })?;
    (best.1 >= 2.5).then(|| time(from + best.0 - 1))
}

/// Where the closure before the consonant `next` begins, at most 110 ms before `start`.
pub fn closure(rms: &[f32], word: &Word, start: f64, drop: f64, next: char) -> Option<f64> {
    let last = word.last();
    let sound = last.phoneme.as_str();
    let sounded = ["ا", "اا", "ۦ", "ۦۦ", "ۥ", "ۥۥ", "ںںں", "۾۾۾"].contains(&sound);
    let peak = last.peak();
    if ends_in(sound, STOPS)
        || ends_in(&word.expected, STOPS) && !sounded
        || peak >= start - 0.060
        || start - peak >= 0.500
    {
        return None;
    }
    let from = at((word.start + 0.040).max(peak + 0.020).max(start - 0.110));
    let to = at(start).min(rms.len());
    let fricative = FRICATIVES.contains(next);
    let after = to..rms.len().min(to + if fricative { 10 } else { 8 });
    if to < from + 3 || after.is_empty() {
        return None;
    }
    let before = at(last.start);
    let left = percentile(&rms[before..from.max(before + 1)], 85.0);
    let level = left.min(percentile(&rms[after], 85.0));
    let from_nasal = matches!(sound, "ںںں" | "۾۾۾") && fricative;
    let find = |first: usize, alone: bool| {
        let (low, depth) = lowest(rms, first..to);
        let (enter, exit) = dip(rms, low, left - (drop - 2.0).max(4.0), from..to);
        if depth > level - drop || alone && loudest(&rms[exit + 1..to]) >= left - 2.0 {
            return None;
        }
        let target = if from_nasal { low } else { enter };
        (to >= target + 3).then(|| time(target))
    };
    let near = from.max(to.saturating_sub(6));
    find(near, false).or_else(|| if from_nasal || from == near { None } else { find(from, true) })
}

/// The closure of a ba that may lie up to 80 ms after `next` starts.
pub fn ba_closure(rms: &[f32], word: &Word, next: &Word) -> Option<f64> {
    if let Some(t) = closure(rms, word, next.start, 5.5, 'ب').filter(|&t| word.start < t && t < next.end) {
        return Some(t);
    }
    let (from, start) = (at(next.start - 0.050), at(next.start).min(rms.len()));
    let within = (start + 1).min(rms.len())..at((next.end - 0.030).min(next.start + 0.080)).min(rms.len());
    if start <= from + 1 || within.end < within.start + 3 {
        return None;
    }
    let left = percentile(&rms[from..start], 85.0);
    let (low, depth) = lowest(rms, within.clone());
    let (enter, exit) = dip(rms, low, left - 2.5, within);
    (depth <= left - 4.0 && exit > enter).then(|| time(enter))
}

/// Where the word before a short gap really ended: the last closure before the next one starts.
pub fn closure_before_gap(rms: &[f32], word: &Word, peak: f64, next_start: f64) -> Option<f64> {
    let (from, to, before) = (at(peak + 0.020), at(next_start).min(rms.len()), at(word.last().start));
    let after = to..rms.len().min(to + 10);
    if to < from + 3 || after.is_empty() {
        return None;
    }
    let left = percentile(&rms[before..to.min(at(word.end - 0.020)).max(before + 1)], 85.0);
    let (low, depth) = lowest(rms, from..to);
    let (enter, _) = dip(rms, low, left - 4.0, from..to);
    (depth <= left.min(percentile(&rms[after], 85.0)) - 6.0 && to >= enter + 3).then(|| time(enter))
}

/// The lowest voice energy just after `next` starts.
pub fn glide(audio: &[f32], next: &Word, reach: f64, depth: f64) -> Option<f64> {
    let (first, band) = band_energy(audio, next.start, (next.end - 0.020).min(next.start + reach), VOICE)?;
    let low = argmin(&band);
    let deepest = (band[0] - band[low]).max(max(&band[low..]) - band[low]);
    (band.len() >= 3 && low > 0 && deepest as f64 >= depth).then(|| time(first + low))
}

/// Where the voice weakens into a sonorant that starts `next`.
pub fn sonorant(audio: &[f32], word: &Word, next: &Word) -> Option<f64> {
    let (last, start) = (word.last(), next.start);
    let (peak, consonant) = (last.peak(), ends_in(&last.phoneme, "منل"));
    let from = if consonant {
        (word.start + 0.030).max(start - 0.140)
    } else {
        (word.start + 0.040).max(peak + 0.020).max(start - 0.130)
    };
    if !consonant && start - peak < 0.06 || from + 0.050 >= start {
        return None;
    }
    let (first, mel) = band_energy(audio, from, next.end.min(start + 0.060), VOICE)?;
    let to = nearest(start / 0.010).max(0) as usize;
    let to = to.checked_sub(first).filter(|&to| to >= 4 && to + 2 < mel.len() && mel.len() >= 8)?;
    let left = percentile(&mel[..(to - 4).max(2)], 80.0);
    let (low, depth) = lowest(&mel, 2..to);
    let (enter, exit) = dip(&mel, low, left - 0.75, 1..to);
    let deep = left - depth >= 0.90 && percentile(&mel[to..], 80.0) - depth >= 0.55;
    let lasts = to >= enter + 3 && (to - exit <= 5 || loudest(&mel[exit + 1..to]) < left - 0.35);
    let t = time(first + enter);
    (deep && lasts && word.start < t && t < start && t - peak >= 0.085).then_some(t)
}

/// Where the sound of `word` ends if that is after `next` starts: `drop` below its level on the
/// loudness curve, or on the voice energy with `voice`.
pub fn dip_after(signal: &Signal, word: &Word, next: &Word, voice: bool, drop: f64, reach: f64) -> Option<f64> {
    let to = (next.end - 0.020).min(next.start + reach);
    if to - next.start < 0.040 {
        return None;
    }
    let from = word.start.max(next.start - 0.060);
    let (first, curve) = if voice {
        band_energy(signal.samples, from, to + 0.060, VOICE)?
    } else {
        let range = at(from)..at(to + 0.060).min(signal.rms10.len());
        (range.start, signal.rms10.get(range)?.to_vec())
    };
    let (flat, step, q) = if voice { (0.35, 0.70, 80.0) } else { (2.5, (drop - 2.0).max(3.5), 85.0) };
    let start = at(next.start).checked_sub(first).filter(|&s| s >= 3 && curve.len() >= 10)?;
    let to = at(to).saturating_sub(first).min(curve.len() - 3);
    if to < start + 3 {
        return None;
    }
    let left = percentile(&curve[..start], q);
    let (low, depth) = lowest(&curve, start + 1..to);
    let after = &curve[low..if voice { curve.len() } else { curve.len().min(low + 8) }];
    let (enter, _) = dip(&curve, low, left - step, start..to);
    let deep = curve[start] as f64 >= left - flat && left.min(percentile(after, 85.0)) - depth >= drop;
    (deep && enter > start + 1).then(|| time(first + enter))
}

/// The dip that suits the last sound of `word` and the first of `next`.
pub fn onset(signal: &Signal, word: &Word, next: &Word) -> Option<f64> {
    let (last, first) = (word.last().phoneme.as_str(), next.first().phoneme.as_str());
    let (rms, audio, c) = (&signal.rms10, signal.samples, first.chars().next()?);
    let vowel = ends_in_vowel(last);
    match c {
        'ء' if first != "ءِ" && ends_in(last, STOPS) => None,
        'ج' => closure(rms, word, next.start, 4.0, c),
        'ء' if first != "ءِ" => closure(rms, word, next.start, 5.5, c),
        'ظ' => closure(rms, word, next.start, 5.5, c),
        'ء' | 'م' | 'ض' => closure(rms, word, next.start, 4.5, c),
        c if VOICELESS.contains(c) => closure(rms, word, next.start, 4.5, c),
        'ب' => ba_closure(rms, word, next),
        'و' => glide(audio, next, if vowel { 0.065 } else { 0.050 }, 0.12),
        'ل' | 'ن' | 'ع' | 'ي' | 'ه' | 'ر' | 'ذ' | 'ز' if vowel || ends_in(last, "منل") => {
            if ends_in(&word.expected, STOPS) {
                None
            } else {
                sonorant(audio, word, next)
            }
        }
        'د' if vowel => dip_after(signal, word, next, false, 6.0, 0.140),
        _ => None,
    }
}

/// A second look, after `onset` moved the border or not.
pub fn late_onset(signal: &Signal, word: &Word, next: &Word) -> Option<f64> {
    let last = word.last().phoneme.as_str();
    match next.first().phoneme.chars().next()? {
        _ if last == "ںںں" => dip_after(signal, word, next, false, 8.0, 0.120),
        'ه' if ends_in_vowel(last) => glide(signal.samples, next, 0.075, 0.25),
        'ل' | 'ن' | 'ي' if ends_in_vowel(last) => dip_after(signal, word, next, true, 0.95, 0.110),
        _ => None,
    }
}

pub const VOICELESS: &str = "صخثكشفقسطتح";

fn ends_in_vowel(phoneme: &str) -> bool {
    ends_in(phoneme, "اويۦۥ\u{64e}\u{64f}\u{650}")
}
