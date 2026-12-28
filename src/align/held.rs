//! The CTC model names a sound once and stays blank while it is held. This finds the frame inside the
//! blank where a held sound (madd, ghunnah, shaddah) starts (`_apply_logprob_held_blank_refinement`).

use super::Spans;
use crate::audio::Signal;
use crate::math::{mean, median, min, nearest, percentile};
use crate::model::{LogProbs, Tokens, BLANK, FRAME, LOOKAHEAD};
use std::collections::HashMap;

/// How one token behaves when held.
struct Kind<'a> {
    name: &'a str,
    /// The tokens for the same sound at other lengths.
    family: Vec<usize>,
    sustained: bool,
    /// The short vowel a madd letter lengthens.
    madd: Option<char>,
    plosive: bool,
}

fn madd_vowel(token: &str) -> Option<(char, char)> {
    let mut letters = token.chars().filter(|c| *c != 'ۜ');
    let first = letters.next()?;
    let vowel = match first {
        'ا' => '\u{64e}',
        'ۥ' => '\u{64f}',
        'ۦ' => '\u{650}',
        _ => return None,
    };
    letters.all(|c| c == first).then_some((first, vowel))
}

fn kind<'a>(name: &'a str, id: usize, tokens: &Tokens) -> Kind<'a> {
    let madd = madd_vowel(name);
    let mut letters = name.chars();
    let first = letters.next().unwrap_or(' ');
    let doubled = letters.next() == Some(first);
    let sustained = madd.is_some() || doubled || name.contains(['ں', '۾']);
    let family = match madd {
        Some(m) => tokens.iter().filter(|(t, _)| madd_vowel(t) == Some(m)).map(|(_, &id)| id).collect(),
        None if doubled => {
            let longer = [2, 3].map(|n| tokens.get(&String::from(first).repeat(n)).copied());
            longer.into_iter().flatten().chain([id]).collect()
        }
        None => vec![id],
    };
    let plosive = madd.is_none() && sustained && "قتطكدبج".contains(first);
    Kind { name, family, sustained, madd: madd.map(|m| m.1), plosive }
}

/// Offset at which the mouth closes for a doubled plosive: a quiet stretch right before the release.
fn closure(rms10: &[f32], start: usize, span: usize, speech: f64) -> Option<usize> {
    let count = rms10.len() as i64;
    let base = nearest((start as f64 - LOOKAHEAD) * FRAME / 0.010);
    if span < 7 || base + 4 * span as i64 <= 0 || base >= count {
        return None;
    }
    let level = |t: i64| {
        let from = (base + 4 * t).clamp(0, count - 1);
        let to = (base + 4 * t + 4).max(0).min(count).max(from + 1);
        mean(&rms10[from as usize..to as usize]) as f64
    };
    let levels: Vec<f64> = (0..span as i64).map(level).collect();
    let loudest = levels[..span - 3].iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let end = if levels[span - 1] <= loudest - 5.0 { span } else { span - 1 };
    let from = (2..end).rev().find(|&t| levels[t] > loudest - 6.5).map_or(2, |t| t + 1);
    let lowest = levels[from..end].iter().copied().fold(f64::INFINITY, f64::min);
    let closed = loudest >= speech - 8.0 && end >= from + 3 && lowest <= loudest - 9.0 && lowest >= speech - 22.0;
    closed.then_some(from)
}

/// Whether the held stretch is really a silence.
fn is_pause(rms: &[f32], from: usize, to: usize, speech: f64, sustained: bool) -> bool {
    let count = rms.len() as i64;
    if count == 0 {
        return false;
    }
    let from = (from as i64 - super::SHIFT).clamp(0, count - 1);
    let rms = &rms[from as usize..(to as i64 - super::SHIFT).max(from + 1).min(count) as usize];
    let below = |rms: &[f32], limit: f64| rms.iter().filter(|&&v| (v as f64) < limit).count();
    if rms.len() < 5 {
        return false;
    }
    let inner = if rms.len() >= 6 { &rms[1..rms.len() - 1] } else { rms };
    let silent = below(rms, speech - 14.0) >= 5 && (min(rms) as f64) < speech - 14.0 - 4.0;
    silent || !sustained && ((median(inner) as f64) < speech - 9.0 || below(inner, speech - 12.0) >= 4)
}

/// Offset in `start..start + span` where phoneme `b` takes over from `a`.
fn split(
    lp: &LogProbs,
    a: (usize, &Kind),
    b: (usize, &Kind),
    start: usize,
    span: usize,
    moved: bool,
    closure: Option<usize>,
) -> Option<usize> {
    let ((id0, a), (id1, b)) = (a, b);
    let shortest = if moved { 1 } else { 2 };
    let or_self = |family: Vec<usize>, id| if family.is_empty() { vec![id] } else { family };
    let family1 = or_self(b.family.iter().copied().filter(|&id| id != id0).collect(), id1);
    let family0 = or_self(a.family.iter().copied().filter(|id| !family1.contains(id)).collect(), id0);
    let frames = start..start + span;
    let best = |family: &[usize]| -> Vec<f64> {
        frames.clone().map(|f| family.iter().map(|&id| lp.at(f, id)).fold(f64::NEG_INFINITY, f64::max)).collect()
    };
    let (lp0, lp1, own) = (best(&family0), best(&family1), best(&[id0]));
    let top: Vec<(usize, f64)> = frames.clone().map(|f| lp.top(f)).collect();
    let margin: Vec<f64> = own.iter().zip(&top).map(|(own, top)| own - top.1).collect();

    // A short vowel is not held: a madd of the same vowel starts soon after it.
    if b.madd.is_some_and(|vowel| a.name.contains(vowel)) && (!a.sustained || a.plosive) && span >= 7 {
        let heard = |t: &usize| own[*t] >= -6.0 || lp.at(start + t, BLANK) < -0.5;
        let after = (shortest..span).rev().find(heard).map_or(0, |t| t + 1);
        if after < span - 3 {
            let earliest = if !moved && span >= 8 { shortest + 1 } else { shortest };
            let offset = earliest.max(after).min(span - 4);
            return Some(closure.map_or(offset, |c| c.min(offset)));
        }
    }

    // The cheapest place to change over from the first family to the second.
    let gains: Vec<f64> = lp1.iter().zip(&lp0).map(|(b, a)| b - a).collect();
    let sums = |from: usize| -> Vec<f64> {
        let mut sum = 0.0;
        std::iter::once(0.0)
            .chain(gains[from..].iter().map(|g| {
                sum += g;
                sum
            }))
            .collect()
    };
    let lowest =
        |sums: &[f64], from: usize, to: usize| (from..to).fold(from, |m, i| if sums[i] < sums[m] { i } else { m });
    let total = sums(0);
    let mut offset = lowest(&total, shortest, span + 1);
    let mut gain = total[span] - total[offset];
    // Move past the last frame where the first phoneme is still heard.
    let faint = if b.sustained && a.madd.is_none() { -8.0 } else { -12.0 };
    let still = |t: &usize| margin[*t] >= -0.25 && (own[*t] >= faint || a.madd.is_some() && own[*t] > lp1[*t] + 0.5);
    if let Some(last) = (offset..span - 1).rev().find(still) {
        let rest = sums(last + 1);
        let best = lowest(&rest, 0, rest.len() - 1);
        offset = last + 1 + best;
        gain = rest[rest.len() - 1] - rest[best];
    }
    let held = span - offset;
    let steady = a.madd.is_some()
        && b.name.chars().count() == 1
        && held >= 5
        && top[offset..].iter().filter(|top| top.0 == id1).count() + 1 >= held
        && gain / held as f64 >= 1.5;
    let needed = if b.sustained {
        3
    } else if steady {
        5
    } else {
        8
    };
    let change = (held >= needed && gain > 0.0).then_some(offset);

    // Or where another sound takes over before the second phoneme is named.
    let mut exit = None;
    if b.sustained && change.map_or(true, |c| span - c <= 4 && c > shortest + 2) {
        let from = (shortest..span).rev().find(|&t| margin[t] >= -0.35 || own[t] > -12.0).map_or(shortest, |t| t + 1);
        let average = margin[from..].iter().sum::<f64>() / (span - from) as f64;
        exit = (span - from >= 3 && average <= -1.2).then_some(from);
    }
    [change, exit, closure].into_iter().flatten().filter(|c| (shortest..span).contains(c)).min()
}

pub fn split_held_sounds(spans: &mut Spans, lp: &LogProbs, ids: &[usize], tokens: &Tokens, signal: &Signal) {
    let Spans { starts, ends } = spans;
    let names: HashMap<usize, &str> = tokens.iter().map(|(name, &id)| (id, name.as_str())).collect();
    let kinds: HashMap<usize, Kind> =
        ids.iter().filter(|&&id| id != BLANK).map(|id| (*id, kind(names[id], *id, tokens))).collect();
    let speech = if signal.rms40.is_empty() { -20.0 } else { percentile(&signal.rms40, 85.0) };
    let heard = starts.clone();
    for k in 0..ids.len() - 1 {
        let (start, next) = (heard[k], heard[k + 1]);
        let limit = next.min(lp.frames() as i64);
        if start < 0 || ends[k] < 0 || limit - start < 5 || ids[k] == ids[k + 1] {
            continue;
        }
        let (Some(a), Some(b)) = (kinds.get(&ids[k]), kinds.get(&ids[k + 1])) else { continue };
        let span = (limit - start) as usize;
        let closed = if b.plosive { closure(&signal.rms10, start as usize, span, speech) } else { None };
        let border = if ends[k] == limit {
            split(lp, (ids[k], a), (ids[k + 1], b), start as usize, span, starts[k] < start, closed)
                .map(|offset| start + offset as i64)
                .filter(|&f| !is_pause(&signal.rms40, f as usize, limit as usize, speech, b.sustained))
        } else {
            // The silence pass cut here; a brief closure before a plosive is no silence.
            let brief = (1..=4).contains(&(limit - ends[k]));
            closed.map(|offset| start + offset as i64).filter(|&f| brief && f <= ends[k])
        };
        if let Some(border) = border {
            ends[k] = border;
            starts[k + 1] = border;
        }
    }
}
