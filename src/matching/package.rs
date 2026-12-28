//! Groups recited phonemes into words and ayahs, repeats included (`_align_and_package_ayahs` in
//! src/matching/matcher.py).

use super::reference::{RefWord, Surah};
use super::search::owners;
use super::viterbi;
use crate::math::round;
use crate::model::{recited_text, Ayah, Pass, Phoneme, Word};
use std::collections::{BTreeMap, HashSet};

/// The reference searched: some words before the expected one, and as many after it as the phonemes
/// could fill, with room for skipped words.
const WORDS_BEFORE: usize = 2;
const EXTRA_WORDS: usize = 150;
const WORDS_AFTER_END: usize = 30;
const LETTERS_PER_WORD: usize = 4;

fn word(reference: &RefWord, tokens: &[Phoneme], score: f64) -> Word {
    Word {
        word: reference.text.clone(),
        location: reference.location.clone(),
        expected: reference.phonemes.clone(),
        start: tokens[0].start,
        end: tokens[tokens.len() - 1].end,
        score,
        phonemes: tokens.iter().map(Into::into).collect(),
        ..Default::default()
    }
}

/// The tokens of each recited word, once for every time it was recited.
fn word_passes<'a>(
    tokens: &'a [Phoneme],
    surah: &Surah,
    letters: std::ops::Range<usize>,
) -> BTreeMap<usize, Vec<&'a [Phoneme]>> {
    let recited: Vec<char> = tokens.iter().flat_map(|t| t.phoneme.chars()).collect();
    let mut owner = owners(tokens.iter().map(|t| t.phoneme.as_str()));
    owner.push(tokens.len());
    let word_of = &surah.word_of[letters.clone()];
    let path = viterbi::align(&recited, &surah.letters[letters], word_of);
    let word_at = |j: &Option<usize>| j.map(|j| word_of[j]);

    let mut passes: BTreeMap<usize, Vec<&[Phoneme]>> = BTreeMap::new();
    let (mut end, mut taken) = (0, None);
    for run in path.chunk_by(|a, b| word_at(a) == word_at(b) && a <= b) {
        let start = end;
        end += run.len();
        let Some(w) = word_at(&run[0]) else { continue };
        let (mut from, mut to) = (owner[start], owner[end]);
        if taken.take() == Some(from) && from < to {
            from += 1;
        }
        // A consonant with its vowel, split between two words, belongs to the word that ends with it.
        if end < path.len() && owner[end] == owner[end - 1] {
            let mut sound = tokens[to].phoneme.chars();
            if let (Some(c), Some('\u{64e}'..='\u{650}'), None) = (sound.next(), sound.next(), sound.next()) {
                let next_has_it = word_at(&path[end]).is_some_and(|w| surah.words[w].phonemes.starts_with(c));
                if surah.words[w].phonemes.ends_with(c) && !next_has_it {
                    taken = Some(to);
                    to += 1;
                }
            }
        }
        let length = surah.starts[w + 1] - surah.starts[w];
        let covered = run.chunk_by(|a, b| a == b).count();
        if to > from && (length <= 2 || covered >= 2 && covered as f64 / length as f64 >= 0.35) {
            passes.entry(w).or_default().push(&tokens[from..to]);
        }
    }
    passes
}

/// Matches phonemes with a surah from about `first_word` on.
pub fn package(tokens: &[Phoneme], surah: &Surah, first_word: usize, last_ayah: Option<i64>) -> Vec<Ayah> {
    let recited: usize = tokens.iter().map(|t| t.phoneme.chars().count()).sum();
    let mut last_word = first_word + recited.div_ceil(LETTERS_PER_WORD) + EXTRA_WORDS;
    if let Some(words) = last_ayah.and_then(|ayah| surah.ayahs.get(&ayah)) {
        last_word = last_word.max(words.end + WORDS_AFTER_END);
    }
    let from = surah.starts[first_word.saturating_sub(WORDS_BEFORE)];
    let to = surah.starts[last_word.min(surah.words.len())];
    if tokens.is_empty() || to <= from {
        return Vec::new();
    }
    let passes = word_passes(tokens, surah, from..to);
    let build = |w: usize, tokens: &[Phoneme]| {
        let last = passes[&w][passes[&w].len() - 1];
        let confidence = last.iter().map(|t| t.confidence).sum::<f64>() / last.len() as f64;
        word(&surah.words[w], tokens, round(confidence.min(1.0), 2))
    };

    let mut ayahs = Vec::new();
    for (&ayah, range) in &surah.ayahs {
        let said = || passes.range(range.clone());
        // Of each word the last time it was recited before the next word.
        let (mut words, mut next_start) = (Vec::new(), f64::INFINITY);
        for (&w, times) in said().rev() {
            let chosen = times.iter().rev().find(|t| t[t.len() - 1].end <= next_start).unwrap_or(&times[0]);
            next_start = chosen[0].start;
            words.push(build(w, chosen));
        }
        words.reverse();
        if words.is_empty() {
            continue;
        }
        let mut sub_segments: Vec<Pass> = Vec::new();
        if said().any(|(_, times)| times.len() > 1) {
            let mut all: Vec<_> = said().flat_map(|(&w, times)| times.iter().map(move |t| (w, *t))).collect();
            all.sort_by(|a, b| a.1[0].start.total_cmp(&b.1[0].start));
            let mut seen = HashSet::new();
            for pass in all.chunk_by(|a, b| a.0 < b.0) {
                let again = |&(w, tokens): &(usize, _)| Word { is_repetition: !seen.insert(w), ..build(w, tokens) };
                let words: Vec<Word> = pass.iter().map(again).collect();
                let (first, last) = (&words[0], &words[words.len() - 1]);
                sub_segments.push(Pass {
                    sub_segment_number: sub_segments.len() + 1,
                    start_time: first.start,
                    end_time: last.end,
                    text: recited_text(&words),
                    words_range: format!("{}-{}", first.location, last.location),
                    is_repetition: words.iter().any(|w| w.is_repetition),
                    words,
                });
            }
        }
        let repeated = || sub_segments.iter().filter(|s| s.is_repetition);
        let (first, last) = (sub_segments.first(), sub_segments.last());
        ayahs.push(Ayah {
            surah_number: surah.number,
            ayah,
            start_time: first.map_or(words[0].start, |s| s.start_time),
            end_time: last.map_or(words[words.len() - 1].end, |s| s.end_time),
            matched_ref: format!("{0}:{ayah}:1-{0}:{ayah}:{1}", surah.number, range.len()),
            repeated_ranges: repeated().map(|s| s.words_range.clone()).collect(),
            repeated_text: repeated().map(|s| s.text.clone()).collect(),
            words,
            sub_segments,
            ..Default::default()
        });
    }
    ayahs
}
