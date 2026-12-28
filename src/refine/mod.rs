//! Places the borders between words by ear and repairs their phonemes (the refinement half of
//! src/matching/matcher.py).

mod borders;
mod dips;
mod joins;
mod repairs;

use crate::audio::Signal;
use crate::model::{Ayah, LogProbs, Phoneme, Tokens, Word};

/// A recited word and the ayah and pass it belongs to.
struct Spot {
    word: Word,
    ayah: usize,
    pass: Option<usize>,
    /// The start its ayah shows, if it is the first word.
    shown_start: f64,
}

/// Whether `b` is the next word of the mushaf, recited right after `a`.
fn follows(a: &Spot, b: &Spot) -> bool {
    let (Some(p), Some(q)) = (a.word.place(), b.word.place()) else { return false };
    let same_pass = a.pass == b.pass && (a.pass.is_none() || a.ayah == b.ayah);
    p.0 == q.0 && (p.1 == q.1 && q.2 == p.2 + 1 && same_pass || q.1 == p.1 + 1 && q.2 == 1 && a.ayah != b.ayah)
}

fn set_end(word: &mut Word, t: f64) {
    for p in &mut word.phonemes {
        (p.start, p.end) = (p.start.min(t), p.end.min(t));
    }
    word.phonemes.last_mut().unwrap().end = t;
    word.end = t;
}

/// Ends word `i - 1` and starts word `i` at `t`.
fn set_border(spots: &mut [Spot], i: usize, t: f64) {
    set_end(&mut spots[i - 1].word, t);
    let Spot { word, shown_start, .. } = &mut spots[i];
    for p in &mut word.phonemes {
        (p.start, p.end) = (p.start.max(t), p.end.max(t));
    }
    word.phonemes[0].start = t;
    word.phonemes[0].peak_timestamp = Some(word.phonemes[0].peak().max(t));
    (word.start, *shown_start) = (t, t);
}

pub fn refine(ayahs: &mut [Ayah], aligned: &[Phoneme], logprobs: &LogProbs, tokens: &Tokens, signal: &Signal) {
    let mut spots = Vec::new();
    for (i, ayah) in ayahs.iter_mut().enumerate() {
        let spot = |word: Word, pass| Spot { shown_start: word.start, word, ayah: i, pass };
        for (n, pass) in ayah.sub_segments.iter_mut().enumerate() {
            spots.extend(std::mem::take(&mut pass.words).into_iter().map(|w| spot(w, Some(n))));
        }
        if ayah.sub_segments.is_empty() {
            spots.extend(std::mem::take(&mut ayah.words).into_iter().map(|w| spot(w, None)));
        }
    }
    let ends: Vec<f64> = spots.iter().map(|s| s.word.last().end).collect();
    let moved = borders::restore_held(&mut spots, aligned);
    borders::place(&mut spots, signal);
    repairs::trim_before_pauses(&mut spots, &signal.rms10);
    borders::restore_within_words(&mut spots, &moved);
    repairs::add_final_madd(&mut spots, aligned, logprobs);
    repairs::add_first_phoneme(&mut spots, logprobs, tokens);
    repairs::split_merged(&mut spots, &ends);
    repairs::close_gaps(&mut spots, logprobs, tokens, &signal.rms10);

    for ayah in ayahs.iter_mut() {
        ayah.start_time = f64::NAN;
    }
    for Spot { word, ayah, pass, shown_start } in spots {
        let ayah = &mut ayahs[ayah];
        if ayah.start_time.is_nan() {
            ayah.start_time = shown_start;
        }
        ayah.end_time = word.end;
        let words = match pass.map(|n| &mut ayah.sub_segments[n]) {
            Some(pass) => {
                if pass.words.is_empty() {
                    pass.start_time = word.start;
                }
                pass.end_time = word.end;
                &mut pass.words
            }
            None => &mut ayah.words,
        };
        words.push(word);
    }
}
