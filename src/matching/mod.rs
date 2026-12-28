//! Finds the recited words in the mushaf (src/matching/matcher.py).

mod detector;
mod package;
pub mod phonetics;
mod preamble;
pub mod qiraat;
pub mod reference;
mod search;
pub mod viterbi;

use crate::audio::Signal;
use crate::model::{Ayah, LogProbs, Phoneme, Tokens};
use crate::refine;
use detector::{Detector, Section};
use reference::{Formulas, Surah, Verses};

pub struct Matcher {
    pub verses: Verses,
    detector: Detector,
}

impl Matcher {
    /// From the contents of `ordered_quran_phonemes.json`, `ref_norm_ph.txt` and `ph_index.npy`.
    pub fn new(verses: &str, text: &str, index: &[u8]) -> Result<Self, String> {
        let verses = reference::parse_verses(verses)?;
        let formulas = Formulas::new(&verses).ok_or("the verses have no 1:1")?;
        Ok(Self { detector: Detector { index: search::Index::new(text, index)?, formulas }, verses })
    }

    fn section(&self, tokens: &[Phoneme], section: &Section) -> Vec<Ayah> {
        let Section { surah, mut first_ayah, last_ayah, .. } = *section;
        let (intro, rest) = preamble::split(tokens, surah, first_ayah, &self.detector.formulas);
        if intro.as_ref().is_some_and(|i| i.words.iter().any(|w| w.location.starts_with("1:1:"))) {
            first_ayah = 1;
        } else if rest.len() < tokens.len() && rest.len() >= 10 {
            // The first ayah was recognized with the preamble in front of it: look again without it.
            let query = phonetics::normalize(&search::joined(&rest[..rest.len().min(35)]));
            let length = query.chars().count().min(64);
            let places = if length >= 10 { self.detector.index.search(&query, 0.25) } else { Vec::new() };
            let near = |p: &&search::Place| p.surah == surah && p.edits as f64 / length as f64 <= 0.25;
            first_ayah = places.iter().find(near).map_or(first_ayah, |p| p.ayah);
        }
        let reference = Surah::from_mushaf(surah, &self.verses);
        let first_word = reference.ayahs.get(&first_ayah).map_or(0, |words| words.start);
        let mut ayahs = package::package(rest, &reference, first_word, last_ayah.filter(|&a| a > section.first_ayah));
        if let Some(first) = ayahs.first_mut() {
            first.intro = intro;
        }
        ayahs
    }

    /// The ayahs of a recording from its aligned phonemes.
    pub fn match_ayahs(&self, aligned: &[Phoneme], logprobs: &LogProbs, tokens: &Tokens, signal: &Signal) -> Vec<Ayah> {
        if aligned.is_empty() {
            return Vec::new();
        }
        let sections = self.detector.sections(aligned);
        let filled = sections.iter().filter(|s| !s.tokens.is_empty());
        let mut ayahs: Vec<Ayah> = filled.flat_map(|s| self.section(&aligned[s.tokens.clone()], s)).collect();
        ayahs.iter_mut().enumerate().for_each(|(i, ayah)| ayah.segment_number = i + 1);
        refine::refine(&mut ayahs, aligned, logprobs, tokens, signal);
        ayahs
    }
}
