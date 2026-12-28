//! Repairs the phonemes of words once their borders are placed.

use super::joins::{is_doubled, is_madd, is_vowel};
use super::{follows, set_end, Spot};
use crate::matching::phonetics::{sakin_merge, SILENT};
use crate::math::{min, nearest, percentile, r3, round};
use crate::model::{LogProbs, Phoneme, Sound, Tokens, BLANK, FRAME, LOOKAHEAD_S};
use std::collections::{HashMap, HashSet};

/// The frame that describes a moment, and the reverse.
fn frame(seconds: f64) -> i64 {
    nearest((seconds + LOOKAHEAD_S) / FRAME)
}

fn seconds(frame: usize) -> f64 {
    r3(frame as f64 * FRAME - LOOKAHEAD_S)
}

fn at(seconds: f64) -> i64 {
    nearest(seconds / 0.010)
}

/// Nearly the lowest loudness of the recording, without digital silence.
fn quietest(rms: &[f32], silence: f32, q: f64) -> f64 {
    let sound: Vec<f32> = rms.iter().copied().filter(|&v| v > silence).collect();
    if sound.len() > 50 {
        percentile(&sound, q)
    } else {
        percentile(rms, 5.0)
    }
}

/// The distance to the next word.
fn gap_after(spots: &[Spot], i: usize) -> f64 {
    spots.get(i + 1).map_or(999.0, |next| next.word.start - spots[i].word.end)
}

/// Ends the words before a pause where their sound does.
pub fn trim_before_pauses(spots: &mut [Spot], rms: &[f32]) {
    let n = rms.len() as i64;
    let quiet = quietest(rms, -65.0, 2.0);
    let part = |a: i64, b: i64| &rms[a.max(0) as usize..b.max(0) as usize];
    for i in 0..spots.len() {
        if gap_after(spots, i) <= 0.040 {
            continue;
        }
        let next_start = spots.get(i + 1).map(|s| s.word.start);
        let word = &mut spots[i].word;
        let (start, end, last) = (word.start, word.end, word.last());
        let (from, to) = match next_start {
            None => (at(end + 0.040), at(end + 0.600)),
            Some(next) => (at(end + 0.020), at(next - 0.010)),
        };
        let (from, to) = (from.min(n - 2), to.min(n));
        let silence = match next_start {
            None if to - from < 6 => quiet,
            Some(_) if to - from < 3 => continue,
            _ => percentile(part(from, to), 25.0),
        };
        let last_start = start.max(last.start);
        let from = at(start.max(last_start.min(end - 0.120))).max(0);
        let to = at(end).max(from + 2).min(n);
        if to <= from {
            continue;
        }
        let level = percentile(part(from, to), 85.0);
        if level - silence < 9.0 {
            continue;
        }
        let (limit, earliest, keep, least) = if is_madd(&last.phoneme) {
            ((level - 6.0).min(silence + 8.5), at(last_start + 0.040).max(at(end - 0.700)), 0.020, 0.030)
        } else {
            ((level - 8.0).min(silence + 5.0), at(last.peak() + 0.040).max(at(end - 0.900)), 0.060, 0.100)
        };
        let to = at(end).min(n);
        let (mut cut, mut bumped) = (to, false);
        while cut > earliest.max(0) {
            let v = rms[cut as usize - 1] as f64;
            if v > limit && (bumped || v > limit + 1.5) {
                break;
            }
            bumped = v > limit;
            cut -= 1;
        }
        let t = end.min(r3(cut as f64 * 0.010 + keep));
        if cut < to && (to - cut) as f64 * 0.010 >= least && start < t && t < end {
            set_end(word, t);
        }
    }
}

/// Gives a word its final long vowel back when the matching left it out.
pub fn add_final_madd(spots: &mut [Spot], aligned: &[Phoneme], logprobs: &LogProbs) {
    let ms = |t: f64| (r3(t) * 1000.0).round() as i64;
    let used: HashSet<i64> = spots.iter().flat_map(|s| &s.word.phonemes).map(|p| ms(p.start)).collect();
    let by_start: HashMap<i64, &Phoneme> = aligned.iter().rev().map(|p| (ms(p.start), p)).collect();
    for i in 0..spots.len() {
        let next_start = spots.get(i + 1).map_or(f64::INFINITY, |s| s.word.start);
        let word = &spots[i].word;
        let madd = ['ا', 'ۥ', 'ۦ'].into_iter().find(|&c| word.expected.ends_with(&String::from_iter([c, c])));
        let Some(madd) = madd.filter(|&c| gap_after(spots, i) >= 0.250 && !word.last().phoneme.starts_with(c)) else {
            continue;
        };
        let start = r3(word.end);
        let near = [0.0, 5.0, -5.0, 10.0, -10.0, 15.0, -15.0].map(|d| ms(start + d / 1000.0));
        let unused = |t: &i64| by_start.get(t).filter(|p| p.phoneme.starts_with(madd) && !used.contains(t));
        let Some(&vowel) = near.iter().find_map(unused) else { continue };
        let latest = vowel.end.min(next_start);
        // It ends where the next sound begins.
        let from = (frame(start) + 1).max(0) as usize;
        let to = (logprobs.frames() as i64).min(frame(latest) + 1).max(0) as usize;
        let sounds = (from..to).find(|&f| logprobs.top(f).1 >= -2.5);
        let end = sounds.map_or(r3(latest), |f| r3(latest).min(seconds(f)));
        if end > start + 0.020 {
            let word = &mut spots[i].word;
            word.phonemes.push(Sound { start, end, ..vowel.into() });
            word.end = end;
        }
    }
}

/// Finds the first phoneme of a word in the log-probabilities when it was not heard.
pub fn add_first_phoneme(spots: &mut [Spot], logprobs: &LogProbs, tokens: &Tokens) {
    for i in 0..spots.len() {
        let word = &spots[i].word;
        let expected: Vec<char> = word.expected.chars().filter(|&c| !SILENT.contains(c)).collect();
        let (Some(&first), Some(heard)) = (expected.first(), word.first().phoneme.chars().next()) else { continue };
        let missed =
            heard != first && !(first == 'و' && heard == 'ۥ') && expected[1..].iter().take(2).any(|&c| c == heard);
        if !missed || word.word.starts_with('ٱ') {
            continue;
        }
        let voweled = expected.get(1).filter(|&&c| is_vowel(c)).map(|&c| String::from_iter([first, c]));
        let names = [voweled.unwrap_or(first.into()), first.into()];
        let name_of = |id: usize| names.iter().find(|&name| id != BLANK && tokens.get(name) == Some(&id));

        let start = word.start;
        let previous = i.checked_sub(1).map(|p| &spots[p].word);
        let peak = previous.map_or(start - 2.5, |p| p.last().peak());
        let (from, to) = ((peak + 0.08).max(start - 3.0).max(0.0), start - 0.04);
        let index = |t: f64| ((t + LOOKAHEAD_S) / FRAME).max(0.0) as usize;
        if to <= from {
            continue;
        }
        let mut found: Vec<(usize, f64, &String)> = Vec::new();
        for f in index(from)..index(to).min(logprobs.frames()) {
            if found.last().is_some_and(|last| f - last.0 > 2) {
                break;
            }
            let (id, logprob) = logprobs.top(f);
            if let Some(name) = name_of(id).filter(|_| logprob >= -11.0) {
                found.push((f, logprob, name));
            }
        }
        let Some((peak, logprob, name)) = found.into_iter().reduce(|a, b| if b.1 > a.1 { b } else { a }) else {
            continue;
        };
        let t = seconds(peak);
        if t < 0.0 || t >= start || previous.is_some_and(|p| t <= p.start + 0.02) {
            continue;
        }
        let sound = Sound {
            phoneme: name.clone(),
            start: t,
            end: r3(start),
            confidence: Some(round(logprob.max(-20.0).exp(), 2)),
            is_recovered: true,
            start_frame: Some(nearest(t / FRAME)),
            end_frame: Some(nearest(start / FRAME)),
            peak_frame: Some(peak as i64),
            peak_timestamp: Some(t),
        };
        spots[i].word.phonemes.insert(0, sound);
        (spots[i].word.start, spots[i].shown_start) = (t, t);
        if i > 0 && (spots[i - 1].word.end - start).abs() <= 0.005 && t > spots[i - 1].word.start {
            let word = &mut spots[i - 1].word;
            word.end = t;
            let last = word.phonemes.last_mut().unwrap();
            (last.end, last.end_frame) = (t, Some(nearest(t / FRAME)));
        }
    }
}

/// Ends a sound at `t`, with its peak.
fn cut(sound: &mut Sound, t: f64) {
    sound.end = t;
    sound.peak_timestamp = sound.peak_timestamp.map(|peak| peak.min(t));
}

/// Shows a final consonant that merged into the next word as what it sounds like. `ends` are the ends
/// of the words before their borders were placed.
pub fn split_merged(spots: &mut [Spot], ends: &[f64]) {
    for i in 1..spots.len() {
        let (a, b) = (&spots[i - 1].word, &spots[i].word);
        let Some((_, letter, sound)) = sakin_merge(&a.word, &b.word) else { continue };
        let (last, first) = (a.last(), b.first());
        let own = last.phoneme.chars().next().unwrap_or(sound);
        let bare = last.phoneme.chars().all(|c| c == own) && (own == letter || own == sound);
        let touches = (b.start - a.end).abs() <= 0.005 && !first.is_recovered && first.phoneme.starts_with(sound);
        let (end, t) = (r3(a.end), ends[i - 1]);
        let inside = last.start + 1e-4 < t && t < a.end - 1e-4 && r3(last.start) < r3(t) && r3(t) < end;
        if follows(&spots[i - 1], &spots[i]) && touches && !bare && inside {
            let sounds = &mut spots[i - 1].word.phonemes;
            cut(sounds.last_mut().unwrap(), r3(t));
            sounds.push(Sound { phoneme: sound.into(), start: r3(t), end, is_recovered: true, ..Default::default() });
        }
    }
}

/// Joins the phonemes of a word that have a gap between them, and drops what follows a real pause.
pub fn close_gaps(spots: &mut [Spot], logprobs: &LogProbs, tokens: &Tokens, rms: &[f32]) {
    let quiet = quietest(rms, -70.0, 5.0) + 1.0;
    let part = |from: f64, to: f64| {
        let from = at(from).min(rms.len() as i64 - 1).max(0) as usize;
        &rms[from..rms.len().min((from + 1).max(at(to).max(0) as usize))]
    };
    // Where the blanks before the end of a sound begin.
    let blank_start = |sound: &Sound, end: f64, rest: f64| {
        let id = *tokens.get(&sound.phoneme)?;
        let from = (frame(sound.start) + 2).max(1);
        let to = frame(end).min(logprobs.frames() as i64 - 1);
        if end - sound.start < 0.200 || to < from {
            return None;
        }
        let blank = |f: &i64| logprobs.at(*f as usize, BLANK) >= -0.5 && logprobs.at(*f as usize, id) < -6.0;
        let first = to - (from + 1..=to).rev().take_while(blank).count() as i64;
        let t = seconds(first as usize);
        (first < to && sound.start + 0.040 <= t && t <= end - rest).then_some(t)
    };
    for i in 0..spots.len() {
        let after = gap_after(spots, i);
        let word = &mut spots[i].word;
        let (start, end) = (word.start, word.end);
        for j in 1..word.phonemes.len() {
            let (a, b) = (word.phonemes[j - 1].clone(), word.phonemes[j].clone());
            let gap = b.start - a.end;
            if gap <= 0.005 {
                continue;
            }
            let (long, held) = (is_madd(&b.phoneme), is_doubled(&b.phoneme));
            let split = |rest: f64| if held { blank_start(&a, r3(a.end), rest) } else { None };
            if j >= 2 && a.end - start >= 0.200 {
                let level = percentile(part(start, a.end), 85.0);
                let dip = min(part(a.end, b.start)) as f64;
                let to = if after <= 0.020 && end - b.start >= 0.080 { end - 0.040 } else { end };
                let rest = percentile(part(b.start, to.max(b.start + 0.015)), 75.0);
                let last = j + 1 == word.phonemes.len();
                let fades = gap >= 0.120 && rest <= level - 7.5 && dip <= level - 11.0;
                let echo = last && long && after >= 0.120 && gap >= 0.035 && rest <= level - 9.0 && dip <= quiet;
                let short = last && after <= 0.020 && b.end - b.start <= 0.160;
                let paused =
                    gap >= 0.120 && dip <= quiet && (short || gap >= 0.250 && j >= 3 && a.end - start >= 0.400);
                if fades || echo || paused {
                    let end = r3(a.end);
                    let t = split(0.040);
                    let t = t.unwrap_or_else(|| r3((a.start + 0.030).max(end - 0.080f64.min(0.4 * (a.end - a.start)))));
                    cut(&mut word.phonemes[j - 1], t);
                    (word.phonemes[j].start, word.phonemes[j].end) = (t, end);
                    word.phonemes.truncate(j + 1);
                    word.end = end;
                    break;
                }
            }
            if let Some(t) = split(0.020) {
                cut(&mut word.phonemes[j - 1], t);
                word.phonemes[j].start = t;
            } else {
                word.phonemes[j].start = r3(a.end);
            }
        }
    }
}
