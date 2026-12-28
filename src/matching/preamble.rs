//! What is recited before the first ayah: takbir, tasmi', isti'adhah, basmalah
//! (`_extract_opening_preamble` in src/matching/matcher.py).

use super::package::package;
use super::reference::{resembles_prayer, Formula, Formulas};
use super::search::{find, joined, owners};
use crate::model::{recited_text, Intro, Phoneme, Word};

#[derive(Default)]
struct Opening {
    times: Vec<(f64, f64)>,
    texts: Vec<String>,
    words: Vec<Word>,
}

impl Opening {
    /// Moves the formula, if the tokens start with it, from the tokens to the opening.
    fn take(&mut self, formula: &Formula, tokens: &mut &[Phoneme]) -> bool {
        let head = &tokens[..tokens.len().min(formula.surah.letters.len() + 30)];
        let text: Vec<char> = joined(head).chars().collect();
        let Some(m) = find(&formula.phonemes, &text, formula.edits).first().copied().filter(|m| m.start <= 14) else {
            return false;
        };
        let owner = owners(head.iter().map(|t| t.phoneme.as_str()));
        let (matched, rest) = tokens.split_at(owner[m.end - 1] + 1);
        let matched = &matched[owner[m.start]..];
        *tokens = rest;
        self.times.push((matched[0].start, matched[matched.len() - 1].end));
        if let Some(ayah) = package(matched, &formula.surah, 0, None).into_iter().next() {
            if ayah.sub_segments.is_empty() {
                self.texts.push(recited_text(&ayah.words));
                self.words.extend(ayah.words);
            }
            for pass in ayah.sub_segments {
                self.texts.push(pass.text);
                self.words.extend(pass.words);
            }
        }
        true
    }
}

/// Splits what comes before the first ayah from the tokens.
pub fn split<'a>(
    mut tokens: &'a [Phoneme],
    surah: i64,
    ayah: i64,
    formulas: &Formulas,
) -> (Option<Intro>, &'a [Phoneme]) {
    let mut opening = Opening::default();
    if !resembles_prayer(surah, ayah) {
        for _ in 0..6 {
            if !opening.take(&formulas.takbeer, &mut tokens) && !opening.take(&formulas.tasmee, &mut tokens) {
                break;
            }
        }
    }
    opening.take(&formulas.istiadha, &mut tokens);
    if surah != 1 && surah != 9 {
        opening.take(&formulas.basmalah, &mut tokens);
    }
    let intro = Intro {
        start: opening.times.iter().fold(f64::INFINITY, |t, x| t.min(x.0)),
        end: opening.times.iter().fold(f64::NEG_INFINITY, |t, x| t.max(x.1)),
        transcribed_text: Some(opening.texts.join(" ")),
        words: opening.words,
    };
    ((!opening.texts.is_empty()).then_some(intro), tokens)
}
