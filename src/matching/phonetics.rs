//! How alike two phonemes are, and which sounds merge between words (src/matching/phonetics.py).

/// Cost of taking one phoneme for a similar one.
const ALIKE: f64 = 0.25;
const HARAKAT: &str = "\u{64e}\u{64f}\u{650}";
const TANWEEN: &str = "\u{64b}\u{64c}\u{64d}";
const SUKOON: &str = "\u{652}\u{6e1}";
const HAMZA: &str = "ءآأإٲ";
/// Marks that carry no sound of their own.
pub const SILENT: &str = "چ\u{6dc}\u{619}\u{6ea}ـ";
const CONSONANTS: &str = "بتثجحخدذرزسشصضطظعغفقكلمنهوي";

/// Keeps the letters the phonetic index is made of, without repeats.
pub fn normalize(phonemes: &str) -> String {
    let mut out: Vec<char> = phonemes.chars().filter(|&c| CONSONANTS.contains(c) || "ءاۥۦ۾ںـٲ".contains(c)).collect();
    out.dedup();
    out.into_iter().collect()
}

pub fn substitution(a: char, b: char) -> f64 {
    let either = |x: &str, y: &str| x.contains(a) && y.contains(b) || x.contains(b) && y.contains(a);
    match (a.min(b), a.max(b)) {
        (a, b) if a == b => 0.0,
        ('م', '۾') | ('ن', 'ں') | ('و', 'ۥ') | ('ي', 'ۦ') | ('ة', 'ه') => 0.0,
        _ if either(HAMZA, HAMZA) || either(SUKOON, HARAKAT) || either(TANWEEN, "ن") => 0.0,
        ('ا', '\u{64e}') | ('و', '\u{64f}') | ('\u{64f}', 'ۥ') | ('ي', '\u{650}') | ('\u{650}', 'ۦ') => ALIKE,
        ('ت', 'ط') | ('ج', 'ز') | ('خ', 'غ') | ('د', 'ض') | ('ذ', 'ز' | 'ظ') | ('س', 'ص') => ALIKE,
        ('ق', 'ك') | ('ء', 'ل') => ALIKE,
        _ => 1.0,
    }
}

/// Cost of each recited phoneme the reference doesn't have.
pub fn insertions(recited: &[char]) -> Vec<f64> {
    let repeats = |i: usize, c: char| i > 0 && recited[i - 1] == c && "اويۥۦ".contains(c);
    let cost = |(i, &c): (usize, &char)| match c {
        c if SILENT.contains(c) => 0.0,
        c if repeats(i, c) => ALIKE,
        _ => 0.75,
    };
    recited.iter().enumerate().map(cost).collect()
}

/// Cost of each reference phoneme that was not recited.
pub fn deletions(reference: &[char]) -> Vec<f64> {
    let cost = |(i, &c): (usize, &char)| match c {
        c if SILENT.contains(c) => 0.0,
        c if HAMZA.contains(c) || i > 0 && reference[i - 1] == c => ALIKE,
        _ => 1.0,
    };
    reference.iter().enumerate().map(cost).collect()
}

fn is_letter(c: char) -> bool {
    ('\u{621}'..='\u{64a}').contains(&c)
}

/// What a final sakin consonant becomes before the next word's first letter.
fn merged(last: char, next: char) -> Option<char> {
    let merges = last == next && CONSONANTS.contains(last)
        || matches!((last, next), ('ن', 'م' | 'و' | 'ي' | 'ر' | 'ل') | ('د' | 'ط' | 'ذ', 'ت') | ('ت', 'د' | 'ط'))
        || matches!((last, next), ('ب', 'م') | ('ل', 'ر') | ('ذ', 'ظ') | ('ث', 'ذ') | ('ق', 'ك'));
    merges.then_some(next)
}

/// Finds a sakin consonant that merges into the next word: its position, itself and what it sounds as.
pub fn sakin_merge(word: &str, next: &str) -> Option<(usize, char, char)> {
    let chars: Vec<char> = word.chars().collect();
    let at = chars.iter().rposition(|&c| is_letter(c))?;
    let (last, marks) = (chars[at], &chars[at + 1..]);
    if marks.iter().any(|&m| HARAKAT.contains(m) || TANWEEN.contains(m) || "\u{670}ۥۦ".contains(m)) {
        return None;
    }
    // A madd letter is not a consonant.
    if !marks.iter().any(|&m| SUKOON.contains(m)) {
        let mut before = chars[..at].iter().rev().take_while(|&&c| !is_letter(c));
        let has_letter = chars[..at].iter().any(|&c| is_letter(c));
        let vowel = match last {
            'و' => '\u{64f}',
            'ي' => '\u{650}',
            _ => ' ',
        };
        if has_letter && before.any(|&m| m == vowel) {
            return None;
        }
    }
    let first = next.chars().find(|&c| is_letter(c) || c == 'ٱ')?;
    Some((at, last, merged(last, first)?))
}
