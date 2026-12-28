//! How two words run into each other, from their spelling and sounds.

use crate::model::Word;

const WASL: char = 'ٱ';

pub fn is_vowel(c: char) -> bool {
    ('\u{64e}'..='\u{650}').contains(&c)
}

fn is_tanween(c: char) -> bool {
    ('\u{64b}'..='\u{64d}').contains(&c)
}

/// The letters without their marks.
fn bare(word: &str) -> Vec<char> {
    let is_mark =
        |c| matches!(c, '\u{64b}'..='\u{657}' | '\u{670}' | '\u{6df}' | '\u{6e1}' | '\u{6e2}' | '\u{6ed}' | 'ۥ' | 'ۦ');
    word.chars().filter(|&c| !is_mark(c)).collect()
}

fn ends_in_tanween(word: &str) -> bool {
    word.chars().rev().take(4).any(is_tanween)
}

/// The last letter, if it has no vowel.
fn sakin_end(word: &str) -> Option<char> {
    let last = *bare(word).last()?;
    let mut marks = word.chars().rev().take_while(|&c| c != last);
    (!marks.any(|c| is_vowel(c) || is_tanween(c))).then_some(last)
}

/// Two or four of the same long vowel.
pub fn is_madd(phoneme: &str) -> bool {
    ["اا", "ۦۦ", "ۥۥ"].iter().any(|m| phoneme == *m || phoneme.strip_prefix(m) == Some(*m))
}

pub fn is_doubled(phoneme: &str) -> bool {
    let mut chars = phoneme.chars();
    let first = chars.next();
    first.is_some() && first == chars.next()
}

/// A held consonant: doubled, or nasalized.
fn is_held(phoneme: &str) -> bool {
    let first = phoneme.chars().next().unwrap_or('<');
    let vowel = "اويۥۦـ".contains(first) && phoneme.chars().all(|c| c == first);
    let held = is_doubled(phoneme) || phoneme.chars().count() >= 2 && phoneme.contains(['ں', '۾']);
    held && first != '<' && !vowel
}

/// The letter a word starts with, after a silent alif.
fn first_letter(letters: &[char]) -> Option<char> {
    letters.iter().copied().take(2).find(|&c| c != WASL)
}

#[derive(Clone, Copy, PartialEq)]
pub enum Join {
    /// The first consonant of the next word is held from this word's last vowel or consonant.
    Direct,
    /// Tanween merges into the waw or mim that starts the next ayah.
    WawMim,
    /// The lam that starts the next ayah is dropped.
    DroppedLam,
}

/// Whether two words are the end of an ayah and the start of another.
pub fn crosses_ayah(a: &Word, b: &Word) -> bool {
    matches!((a.place(), b.place()), (Some(p), Some(q)) if q.2 == 1 && (p.0, p.1) != (q.0, q.1))
}

pub fn classify(a: &Word, b: &Word) -> Option<Join> {
    let sound = b.first().phoneme.as_str();
    let (left, right) = (bare(&a.word), bare(&b.word));
    if !is_held(sound) || left.is_empty() || right.is_empty() {
        return None;
    }
    let (sakin, tanween, first) = (sakin_end(&a.word), ends_in_tanween(&a.word), first_letter(&right));
    let nun = tanween || sakin == Some('ن');
    let alif = right.len() >= 2 && right[0] == 'ا' && !b.expected.starts_with('ء');
    let direct = if b.word.starts_with(WASL) || alif {
        !nun
    } else {
        let liquid = |c| matches!(c, Some('ل' | 'ر'));
        let merges = nun || sakin == Some('ل') && first == Some('ر');
        sakin != first && liquid(sound.chars().next()) && liquid(first) && merges
    };
    if direct {
        return Some(Join::Direct);
    }
    if !crosses_ayah(a, b) || !tanween {
        return None;
    }
    let sounded = sound.chars().next();
    if matches!(first, Some('و' | 'م'))
        && sounded == first
        && !a.expected.ends_with("وو")
        && !a.expected.ends_with("مم")
    {
        return Some(Join::WawMim);
    }
    let after_lam = b.expected.strip_prefix('ل')?.trim_start_matches(is_vowel);
    (right[0] == 'ل' && sounded != Some('ل') && after_lam.chars().next() == sounded).then_some(Join::DroppedLam)
}

/// When the last sound before the join peaks.
pub fn peak_before(a: &Word, join: Join) -> f64 {
    let n = a.phonemes.len();
    let silent_alif = join != Join::Direct && n >= 2 && bare(&a.word).ends_with(&['ا']);
    let last = a.last();
    if silent_alif && matches!(last.phoneme.as_str(), "ا" | "اا") {
        a.phonemes[n - 2].peak()
    } else {
        last.peak()
    }
}

/// Whether the dropped lam follows a nasal that ends with the word.
pub fn ends_in_nasal(a: &Word) -> bool {
    !bare(&a.word).ends_with(&['ا']) && matches!(a.last().phoneme.as_str(), "م" | "ن")
}

/// A final consonant held into the same first consonant of the next word (idgham).
pub fn is_idgham(a: &Word, b: &Word) -> bool {
    let is_mark = |c: &char| matches!(c, '\u{64b}'..='\u{65f}' | '\u{670}' | '\u{640}' | '\u{6d6}'..='\u{6ed}');
    let Some(next) = b.word.chars().find(|c| !is_mark(c)).filter(|&c| c != WASL) else { return false };
    if !is_doubled(&b.first().phoneme) {
        return false;
    }
    let nasal = matches!(next, 'و' | 'ي' | 'م' | 'ن');
    if ends_in_tanween(&a.word) {
        return nasal;
    }
    let Some(last) = a.word.chars().rev().find(|c| !is_mark(c)) else { return false };
    let marks = || a.word.chars().rev().take_while(is_mark);
    let vowel = marks().any(|c| is_vowel(c) || is_tanween(c) || c == '\u{670}');
    let sakin = !vowel || marks().any(|c| matches!(c, '\u{652}' | '\u{6e1}'));
    sakin && (last == 'ن' && nasal || last == next && !matches!(last, 'ا' | 'ى' | 'و' | 'ي' | 'ل'))
}
