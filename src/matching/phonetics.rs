//! Fixed Arabic/Tajweed phonetic constants and cost rules (mirrors matching/phonetics.py).

pub const ZERO_COST_MARKERS: [i32; 5] = [0x0686, 0x06DC, 0x0619, 0x06EA, 0x0640];
pub const HAMZA_VARIANTS: [i32; 5] = [0x0621, 0x0622, 0x0623, 0x0625, 0x0672];
pub const MADD_VOWEL_CODES: [i32; 5] = [0x0627, 0x0648, 0x064A, 0x06E5, 0x06E6];
pub const HARAKAT: [i32; 3] = [0x064E, 0x064F, 0x0650];
pub const SUKOON: [i32; 2] = [0x0652, 0x06E1];
pub const TANWEEN: [i32; 3] = [0x064B, 0x064C, 0x064D];

pub const ISTIAADHA_PH: &str = "ءَعُۥۥذُبِللَااهِمِنَششَيطَاانِررَجِۦۦۦۦم";
pub const BASMALAH_PH: &str = "بِسمِللَااهِررَحمَاانِررَحِۦۦۦۦم";
pub const TAKBEER_PH: &str = "ءَللَااهُءَكڇبَر";
pub const TASMEE_PH: &str = "سَمِعَللَااهُلِمَںںںحَمِدَه";

pub const PRAYER_EXCLUDED_VERSES: [(i32, i32); 25] = [
    (2, 253),
    (3, 181),
    (4, 153),
    (6, 19),
    (6, 78),
    (7, 28),
    (9, 3),
    (9, 72),
    (10, 61),
    (12, 31),
    (16, 41),
    (17, 21),
    (18, 69),
    (21, 103),
    (29, 45),
    (30, 11),
    (32, 21),
    (34, 3),
    (36, 47),
    (39, 26),
    (40, 10),
    (40, 57),
    (43, 48),
    (58, 1),
    (88, 24),
];

/// Characters kept by `normalize_phoneme_query` (CORE_CHARS_SET in the Python source).
pub fn is_core_char(c: char) -> bool {
    matches!(
        c,
        'ء' | 'ب' | 'ت' | 'ث' | 'ج' | 'ح' | 'خ' | 'د' | 'ذ' | 'ر' | 'ز' | 'س' | 'ش' | 'ص' | 'ض'
            | 'ط' | 'ظ' | 'ع' | 'غ' | 'ف' | 'ق' | 'ك' | 'ل' | 'م' | 'ن' | 'ه' | 'و' | 'ي' | 'ا'
            | 'ۥ' | 'ۦ' | '۾' | 'ں' | 'ـ' | 'ٲ'
    )
}

pub fn normalize_phoneme_query(query: &str) -> String {
    let mut parts = String::new();
    let mut prev: Option<char> = None;
    for c in query.chars() {
        if is_core_char(c) {
            if prev != Some(c) {
                parts.push(c);
                prev = Some(c);
            }
        }
    }
    parts
}

#[inline]
fn in_set(a: i32, set: &[i32]) -> bool {
    set.contains(&a)
}

/// Exact substitution cost (mirrors `_sub_cost_fast`).
pub fn sub_cost(a: i32, b: i32, confusion_cost: f64) -> f64 {
    if a == b {
        return 0.0;
    }
    let (mn, mx) = if a < b { (a, b) } else { (b, a) };

    if in_set(a, &HAMZA_VARIANTS) && in_set(b, &HAMZA_VARIANTS) {
        return 0.0;
    }

    if (mn == 0x0645 && mx == 0x06FE)
        || (mn == 0x0646 && mx == 0x06BA)
        || (mn == 0x0648 && mx == 0x06E5)
        || (mn == 0x064A && mx == 0x06E6)
        || (mn == 0x0629 && mx == 0x0647)
        || (mn == 0x062A && mx == 0x0629)
    {
        return 0.0;
    }

    if (in_set(a, &SUKOON) && in_set(b, &HARAKAT)) || (in_set(b, &SUKOON) && in_set(a, &HARAKAT)) {
        return 0.0;
    }

    if (in_set(a, &TANWEEN) && b == 0x0646) || (in_set(b, &TANWEEN) && a == 0x0646) {
        return 0.0;
    }

    if (mn == 0x0627 && mx == 0x064E)
        || (mn == 0x0648 && mx == 0x064F)
        || (mn == 0x064F && mx == 0x06E5)
        || (mn == 0x064A && mx == 0x0650)
        || (mn == 0x0650 && mx == 0x06E6)
        || (mn == 0x062A && mx == 0x0637)
        || (mn == 0x062C && mx == 0x0632)
        || (mn == 0x062E && mx == 0x063A)
        || (mn == 0x062F && mx == 0x0636)
        || (mn == 0x0630 && (mx == 0x0632 || mx == 0x0638))
        || (mn == 0x0633 && mx == 0x0635)
        || (mn == 0x0642 && mx == 0x0643)
        || (mn == 0x0621 && mx == 0x0644)
    {
        return confusion_cost;
    }

    1.0
}

/// Insertion cost per ASR phoneme (mirrors `_compute_insertion_costs_fast`).
pub fn insertion_costs(p_codes: &[i32], standard_cost: f64, confusion_cost: f64) -> Vec<f64> {
    let mut costs = vec![standard_cost; p_codes.len()];
    for i in 0..p_codes.len() {
        let code = p_codes[i];
        if in_set(code, &ZERO_COST_MARKERS) {
            costs[i] = 0.0;
        } else if i > 0 && code == p_codes[i - 1] && in_set(code, &MADD_VOWEL_CODES) {
            costs[i] = confusion_cost;
        }
    }
    costs
}

/// Deletion cost per reference phoneme (mirrors `_compute_deletion_costs_fast`).
pub fn deletion_costs(r_codes: &[i32], standard_cost: f64, confusion_cost: f64) -> Vec<f64> {
    let mut costs = vec![standard_cost; r_codes.len()];
    for j in 0..r_codes.len() {
        let code = r_codes[j];
        if in_set(code, &ZERO_COST_MARKERS) {
            costs[j] = 0.0;
        } else if in_set(code, &HAMZA_VARIANTS) {
            costs[j] = confusion_cost;
        } else if j > 0 && code == r_codes[j - 1] {
            costs[j] = confusion_cost;
        }
    }
    costs
}

/// Cross-word Form A sakin-consonant Idgham merges: `(prev_last, next_first) -> surface_base`.
/// Mirrors `TAJWEED_CROSS_WORD_MERGE_TARGETS` and `detect_cross_word_sakin_merge` in `matching/phonetics.py`.
pub fn tajweed_cross_word_merge_target(lch: char, rch: char) -> Option<char> {
    if lch == rch {
        // "بتثجحخدذرزسشصضطظعغفقكلمنهوي" (all Arabic consonants excluding alef matres)
        if matches!(
            lch,
            'ب' | 'ت' | 'ث' | 'ج' | 'ح' | 'خ' | 'د' | 'ذ' | 'ر' | 'ز' | 'س' | 'ش' | 'ص' | 'ض'
                | 'ط' | 'ظ' | 'ع' | 'غ' | 'ف' | 'ق' | 'ك' | 'ل' | 'م' | 'ن' | 'ه' | 'و' | 'ي'
        ) {
            return Some(lch);
        }
    }
    match (lch, rch) {
        ('\u{0646}', '\u{0645}') => Some('\u{0645}'), // ن + م -> م
        ('\u{0646}', '\u{0648}') => Some('\u{0648}'), // ن + و -> و
        ('\u{0646}', '\u{064A}') => Some('\u{064A}'), // ن + ي -> ي
        ('\u{0646}', '\u{0631}') => Some('\u{0631}'), // ن + ر -> ر
        ('\u{0646}', '\u{0644}') => Some('\u{0644}'), // ن + ل -> ل
        ('\u{062F}', '\u{062A}') => Some('\u{062A}'), // د + ت -> ت
        ('\u{062A}', '\u{062F}') => Some('\u{062F}'), // ت + د -> د
        ('\u{062A}', '\u{0637}') => Some('\u{0637}'), // ت + ط -> ط
        ('\u{0637}', '\u{062A}') => Some('\u{062A}'), // ط + ت -> ت
        ('\u{0628}', '\u{0645}') => Some('\u{0645}'), // ب + م -> م
        ('\u{0644}', '\u{0631}') => Some('\u{0631}'), // ل + ر -> ر
        ('\u{0630}', '\u{0638}') => Some('\u{0638}'), // ذ + ظ -> ظ
        ('\u{0630}', '\u{062A}') => Some('\u{062A}'), // ذ + ت -> ت
        ('\u{062B}', '\u{0630}') => Some('\u{0630}'), // ث + ذ -> ذ
        ('\u{0642}', '\u{0643}') => Some('\u{0643}'), // ق + ك -> ك
        _ => None,
    }
}

fn is_disallowed_sakin_tail_mark(c: char) -> bool {
    matches!(
        c,
        '\u{064E}' | '\u{064F}' | '\u{0650}' | '\u{064B}' | '\u{064C}' | '\u{064D}' | '\u{0670}' | '\u{06E5}' | '\u{06E6}'
    )
}

fn is_explicit_sukun_mark(c: char) -> bool {
    matches!(c, '\u{0652}' | '\u{06E1}')
}

/// Returns `Some((prev_last_letter_char_idx, prev_last_base, target_surface_base))`.
pub fn detect_cross_word_sakin_merge(
    prev_word_uthmani: &str,
    next_word_uthmani: &str,
) -> Option<(usize, char, char)> {
    if prev_word_uthmani.is_empty() || next_word_uthmani.is_empty() {
        return None;
    }
    let prev_chars: Vec<char> = prev_word_uthmani.chars().collect();
    let mut last_idx: Option<usize> = None;
    let mut prev_base_idx: Option<usize> = None;
    for (idx, &ch) in prev_chars.iter().enumerate() {
        let cp = ch as u32;
        if (0x0621..=0x064A).contains(&cp) {
            prev_base_idx = last_idx;
            last_idx = Some(idx);
        }
    }
    let last_idx = last_idx?;
    let lch = prev_chars[last_idx];
    let tail_marks = &prev_chars[last_idx + 1..];
    if tail_marks.iter().any(|&m| is_disallowed_sakin_tail_mark(m)) {
        return None;
    }
    if (lch == '\u{0648}' || lch == '\u{064A}') && !tail_marks.iter().any(|&m| is_explicit_sukun_mark(m)) {
        let prev_marks: &[char] = match prev_base_idx {
            Some(pb) => &prev_chars[pb + 1..last_idx],
            None => &[],
        };
        if (lch == '\u{0648}' && prev_marks.contains(&'\u{064F}'))
            || (lch == '\u{064A}' && prev_marks.contains(&'\u{0650}'))
        {
            return None;
        }
    }
    let mut rch: Option<char> = None;
    for ch in next_word_uthmani.chars() {
        let cp = ch as u32;
        if (0x0621..=0x064A).contains(&cp) || ch == '\u{0671}' {
            rch = Some(ch);
            break;
        }
    }
    let rch = rch?;
    let target_base = tajweed_cross_word_merge_target(lch, rch)?;
    Some((last_idx, lch, target_base))
}
