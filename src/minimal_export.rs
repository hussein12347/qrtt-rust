//! Minimal production timing export (10 ms integer-tick arrays).
//!
//! Exact port of `src/minimal_export.py`.

use std::collections::{BTreeMap, HashMap};
use serde_json::{json, Map, Value};

pub const TICKS_PER_SECOND: f64 = 100.0;

pub fn is_standalone_small_letter(ch: char) -> bool {
    matches!(
        ch,
        '\u{0670}' // ٰ  Superscript Alef (Dagger Alef)
            | '\u{06E5}' // ۥ  Small Waw
            | '\u{06E6}' // ۦ  Small Yeh
            | '\u{06E7}' // ۧ  Small High Yeh
            | '\u{06E8}' // ۨ  Small High Noon
            | '\u{0654}' // ٔ  Hamza Above (on tatweel)
    )
}

/// True for Unicode category `Lo` (Other_Letter) covering Arabic/Quranic scripts.
pub fn is_unicode_lo(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x0620..=0x063F
            | 0x0641..=0x064A
            | 0x066E..=0x066F
            | 0x0671..=0x06D3
            | 0x06D5
            | 0x06EE..=0x06EF
            | 0x06FA..=0x06FC
            | 0x06FF
            | 0x0750..=0x077F
            | 0x08A0..=0x08B4
            | 0x08B6..=0x08BD
            | 0xFB50..=0xFBB1
            | 0xFBD3..=0xFD3D
            | 0xFD50..=0xFD8F
            | 0xFD92..=0xFDC7
            | 0xFDF0..=0xFDFB
            | 0xFE70..=0xFE74
            | 0xFE76..=0xFEFC
    )
}

pub fn is_letter_char(ch: char) -> bool {
    is_unicode_lo(ch) || is_standalone_small_letter(ch)
}

pub fn letter_offsets(word: &str, is_qpc: bool) -> Vec<usize> {
    let chars: Vec<char> = word.chars().collect();
    let n = chars.len();
    let mut out = Vec::new();
    for i in 0..n {
        let ch = chars[i];
        if !is_letter_char(ch) {
            continue;
        }
        if is_qpc && ch == '\u{0654}' && i > 0 && chars[i - 1] == '\u{064a}' {
            continue;
        }
        out.push(i);
        if is_qpc && ch == '\u{0623}' && i + 1 < n && chars[i + 1] == '\u{0653}' {
            out.push(i);
        }
        if is_qpc && word == "لِيَسُـُٔواْ" && ch == 'س' {
            out.push(i);
        }
    }
    out
}

const INTRO_PHRASE_1: [&str; 5] = ["أَعُوذُ", "بِٱللَّهِ", "مِنَ", "ٱلشَّيْطَـٰنِ", "ٱلرَّجِيمِ"];
const INTRO_PHRASE_2: [&str; 2] = ["اللَّهُ", "أَكْبَرُ"];
const INTRO_PHRASE_3: [&str; 4] = ["سَمِعَ", "اللَّهُ", "لِمَنْ", "حَمِدَهُ"];
const INTRO_PHRASE_4: [&str; 4] = ["بِسْمِ", "ٱللَّهِ", "ٱلرَّحْمَـٰنِ", "ٱلرَّحِيمِ"];

fn intro_phrase(id: i64) -> &'static [&'static str] {
    match id {
        1 => &INTRO_PHRASE_1,
        2 => &INTRO_PHRASE_2,
        3 => &INTRO_PHRASE_3,
        4 => &INTRO_PHRASE_4,
        _ => &[],
    }
}

fn unique_intro_words() -> HashMap<&'static str, (i64, usize)> {
    let mut counts: HashMap<&'static str, usize> = HashMap::new();
    for pid in 1..=4 {
        for &w in intro_phrase(pid) {
            *counts.entry(w).or_insert(0) += 1;
        }
    }
    let mut out = HashMap::new();
    for pid in 1..=4 {
        for (i, &w) in intro_phrase(pid).iter().enumerate() {
            if counts.get(w).copied().unwrap_or(0) == 1 {
                out.insert(w, (pid, i + 1));
            }
        }
    }
    out
}

fn finite_non_negative(v: Option<&Value>, label: &str) -> Result<f64, String> {
    let val = v.ok_or_else(|| format!("{label}: timing must be a finite non-negative number."))?;
    if val.is_boolean() {
        return Err(format!("{label}: timing must be a finite non-negative number."));
    }
    let num = val
        .as_f64()
        .ok_or_else(|| format!("{label}: timing must be a finite non-negative number."))?;
    if !num.is_finite() || num < 0.0 {
        return Err(format!("{label}: timing must be a finite non-negative number."));
    }
    Ok(num)
}

fn ticks(seconds: f64) -> i64 {
    (seconds * TICKS_PER_SECOND + 0.5).floor() as i64
}

fn parse_location(loc: &str) -> Option<(i64, i64, usize)> {
    let s = loc.trim();
    let mut parts = s.split(':');
    let a = parts.next()?;
    let b = parts.next()?;
    let c = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    if a.is_empty() || b.is_empty() || c.is_empty() {
        return None;
    }
    if !a.bytes().all(|x| x.is_ascii_digit())
        || !b.bytes().all(|x| x.is_ascii_digit())
        || !c.bytes().all(|x| x.is_ascii_digit())
    {
        return None;
    }
    Some((a.parse().ok()?, b.parse().ok()?, c.parse().ok()?))
}

fn timing_text_words(verses: &Map<String, Value>) -> HashMap<String, Vec<String>> {
    let mut map = HashMap::new();
    for (k, v) in verses {
        if let Some(txt) = v.get("aya_text").and_then(|x| x.as_str()) {
            let trimmed = txt.trim();
            if !trimmed.is_empty() {
                map.insert(
                    k.clone(),
                    trimmed.split_whitespace().map(|s| s.to_string()).collect(),
                );
            }
        }
    }
    map
}

fn ordered_surahs(output: &Value) -> Result<Vec<(i64, Vec<&Value>)>, String> {
    let blocks = output
        .get("surahs")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "Minimal timings export requires at least one surah.".to_string())?;
    if blocks.is_empty() {
        return Err("Minimal timings export requires at least one surah.".to_string());
    }
    let mut grouped: BTreeMap<i64, Vec<&Value>> = BTreeMap::new();
    for block in blocks {
        let surah = block
            .get("surah")
            .and_then(|v| v.as_i64())
            .ok_or_else(|| "Minimal export encountered an invalid surah entry.".to_string())?;
        if !(1..=114).contains(&surah) {
            return Err(format!("Surah {surah} is not a number between 1 and 114."));
        }
        let ayahs = block
            .get("ayahs")
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("Surah {surah} has no ayahs; nothing can be exported for it."))?;
        if ayahs.is_empty() {
            return Err(format!("Surah {surah} has no ayahs; nothing can be exported for it."));
        }
        grouped.entry(surah).or_default().push(block);
    }
    Ok(grouped.into_iter().collect())
}

fn encode_letters(
    word: &Value,
    word_start_tick: i64,
    word_text: &str,
    label: &str,
) -> Result<Vec<i64>, String> {
    let source = match word.get("letters") {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(v) => v,
    };
    let raw = source
        .as_array()
        .ok_or_else(|| format!("{label}: letters must be an array of [charIndex, start, end] tuples."))?;
    if raw.is_empty() {
        return Ok(Vec::new());
    }

    let mut tuples: Vec<&Vec<Value>> = Vec::with_capacity(raw.len());
    for entry in raw {
        let arr = entry
            .as_array()
            .ok_or_else(|| format!("{label}: letter entry must be [charIndex, start, end]."))?;
        if arr.len() < 3 {
            return Err(format!("{label}: letter entry must be [charIndex, start, end]."));
        }
        tuples.push(arr);
    }
    tuples.sort_by_key(|entry| match entry[0].as_i64() {
        Some(i) if !entry[0].is_boolean() && entry[0].is_i64() => (0i8, i),
        _ => (-1i8, 0i64),
    });

    let word_len = word_text.chars().count();
    let offsets = letter_offsets(word_text, false);
    let mut char_to_ord: HashMap<usize, usize> = HashMap::new();
    for (oi, &ci) in offsets.iter().enumerate() {
        char_to_ord.insert(ci, oi);
    }

    let mut by_ord: HashMap<usize, Vec<(i64, i64)>> = HashMap::new();
    let mut first_anchor: Option<(i64, i64)> = None;
    let mut previous_char: i64 = -1;

    for (index, entry) in tuples.iter().enumerate() {
        if entry[0].is_boolean() {
            return Err(format!("{label}: letter charIndex is not an integer."));
        }
        let char_index = entry[0]
            .as_i64()
            .ok_or_else(|| format!("{label}: letter charIndex is outside the word text."))?;
        if char_index < 0 || char_index as usize >= word_len {
            return Err(format!("{label}: letter charIndex {char_index} is outside the word text."));
        }
        if index > 0 && char_index < previous_char {
            return Err(format!("{label}: letters must be ordered by charIndex."));
        }
        let letter_index = *char_to_ord.get(&(char_index as usize)).ok_or_else(|| {
            format!("{label}: letter charIndex {char_index} is not a timable letter offset.")
        })?;

        let start = finite_non_negative(Some(&entry[1]), &format!("{label} letter start"))?;
        let end = finite_non_negative(Some(&entry[2]), &format!("{label} letter end"))?;
        if end < start {
            return Err(format!("{label}: letter end must not be before its start."));
        }
        let start_tick = ticks(start);
        let end_tick = ticks(end);
        let duration = 1.max(end_tick - start_tick);
        if first_anchor.is_none() {
            first_anchor = Some((start_tick, duration));
        }
        by_ord.entry(letter_index).or_default().push((start_tick, duration));
        previous_char = char_index;
    }

    let first_anchor = first_anchor.unwrap();
    let mut filled: Vec<(usize, i64, i64)> = Vec::new();
    let mut last_anchor: Option<(i64, i64)> = None;
    for ord_idx in 0..offsets.len() {
        if let Some(entries) = by_ord.get(&ord_idx) {
            for &(st_tick, dur) in entries {
                filled.push((ord_idx, st_tick, dur));
                last_anchor = Some((st_tick, dur));
            }
        } else {
            let (st_tick, dur) = last_anchor.unwrap_or(first_anchor);
            filled.push((ord_idx, st_tick, dur));
        }
    }

    let mut out = Vec::with_capacity(filled.len() * 3);
    let mut previous_letter = 0i64;
    let mut previous_end = 0i64;
    for (idx, (letter_index, start_tick, duration)) in filled.into_iter().enumerate() {
        let li = letter_index as i64;
        let letter_delta = if idx == 0 { li } else { li - previous_letter };
        let gap = if idx == 0 {
            start_tick - word_start_tick
        } else {
            start_tick - previous_end
        };
        out.push(letter_delta);
        out.push(gap);
        out.push(duration);
        previous_letter = li;
        previous_end = start_tick + duration;
    }
    Ok(out)
}

fn encode_word_tuple(
    word: &Value,
    base_start_tick: i64,
    expected_text: &str,
    position: usize,
    label: &str,
) -> Result<Value, String> {
    let actual_text = word.get("word").and_then(|v| v.as_str()).unwrap_or("");
    if actual_text != expected_text {
        return Err(format!(
            "{label}: word text \"{actual_text}\" does not match timing text \"{expected_text}\"."
        ));
    }
    let start = finite_non_negative(word.get("start"), &format!("{label} start"))?;
    let end = finite_non_negative(word.get("end"), &format!("{label} end"))?;
    if end <= start {
        return Err(format!("{label}: word end must be after its start."));
    }
    let start_tick = ticks(start);
    let end_tick = ticks(end);
    let letters = encode_letters(word, start_tick, expected_text, label)?;
    let mut encoded = vec![
        json!(position),
        json!(start_tick - base_start_tick),
        json!(1.max(end_tick - start_tick)),
    ];
    if !letters.is_empty() {
        encoded.push(json!(letters));
    }
    Ok(Value::Array(encoded))
}

fn word_index(
    word: &Value,
    surah: i64,
    ayah: i64,
    fallback: usize,
    label: &str,
) -> Result<usize, String> {
    let loc = match word.get("location").and_then(|v| v.as_str()) {
        Some(s) if !s.trim().is_empty() => s.trim(),
        _ => return Ok(fallback),
    };
    let (ls, la, pos) = parse_location(loc)
        .ok_or_else(|| format!("{label}: location \"{loc}\" must be surah:ayah:word."))?;
    if ls != surah || la != ayah {
        return Err(format!("{label}: location \"{loc}\" does not belong to surah {surah} ayah {ayah}."));
    }
    if pos < 1 {
        return Err(format!("{label}: location \"{loc}\" has no valid word index."));
    }
    Ok(pos)
}

fn encode_ayah(
    surah: i64,
    ayah: &Value,
    timing_text: &HashMap<String, Vec<String>>,
) -> Result<Value, String> {
    let ayah_number = ayah
        .get("ayah")
        .and_then(|v| v.as_i64())
        .ok_or_else(|| format!("Surah {surah}: cannot export an ayah without a valid ayah number."))?;
    if ayah_number < 1 {
        return Err(format!("Surah {surah}: cannot export an ayah without a valid ayah number."));
    }
    let mut words: Vec<&Value> = Vec::new();
    if let Some(segments) = ayah.get("segments").and_then(|v| v.as_array()) {
        for segment in segments {
            if let Some(sw) = segment.get("words").and_then(|v| v.as_array()) {
                words.extend(sw.iter());
            }
        }
    }
    if words.is_empty() {
        return Err(format!("Surah {surah} ayah {ayah_number}: cannot export an ayah without words."));
    }
    let key = format!("{surah}:{ayah_number}");
    let text_words = timing_text
        .get(&key)
        .ok_or_else(|| format!("No exact timing text is bundled for {key}."))?;
    let start_tick = ticks(finite_non_negative(
        ayah.get("start"),
        &format!("Surah {surah} ayah {ayah_number} start"),
    )?);

    let mut encoded = Vec::with_capacity(words.len());
    for (index, word) in words.iter().enumerate() {
        let position = word_index(
            word,
            surah,
            ayah_number,
            index + 1,
            &format!("Surah {surah} ayah {ayah_number} word #{}", index + 1),
        )?;
        if position > text_words.len() {
            return Err(format!(
                "Surah {surah} ayah {ayah_number}: word index {position} is outside the exact timing text."
            ));
        }
        encoded.push(encode_word_tuple(
            word,
            start_tick,
            &text_words[position - 1],
            position,
            &format!("Surah {surah} ayah {ayah_number} word {position}"),
        )?);
    }
    Ok(json!([ayah_number, start_tick, encoded]))
}

fn intro_sort_start(word: &Value) -> f64 {
    match word.get("start") {
        Some(v) if !v.is_boolean() => {
            let f = v.as_f64().unwrap_or(0.0);
            if f.is_finite() { f } else { 0.0 }
        }
        _ => 0.0,
    }
}

fn match_intro_phrase(words: &[&Value], start: usize) -> Option<(i64, usize)> {
    for pid in 1..=4 {
        let phrase = intro_phrase(pid);
        if start + phrase.len() > words.len() {
            continue;
        }
        if (0..phrase.len()).all(|off| words[start + off].get("word").and_then(|v| v.as_str()) == Some(phrase[off])) {
            return Some((pid, phrase.len()));
        }
    }
    None
}

fn intro_word_ref(word: &Value, unique_map: &HashMap<&'static str, (i64, usize)>) -> Option<(i64, usize)> {
    let text = word.get("word").and_then(|v| v.as_str());
    if let Some(loc) = word.get("location").and_then(|v| v.as_str()) {
        if let Some((ls, la, lw)) = parse_location(loc) {
            let pid = match (ls, la) {
                (0, 1) => Some(1),
                (0, 2) => Some(2),
                (0, 3) => Some(3),
                (1, 1) => Some(4),
                _ => None,
            };
            if let Some(pid) = pid {
                let phrase = intro_phrase(pid);
                if lw >= 1 && lw <= phrase.len() && text == Some(phrase[lw - 1]) {
                    return Some((pid, lw));
                }
                return None;
            }
        }
    }
    if let Some(t) = text {
        return unique_map.get(t).copied();
    }
    None
}

fn encode_single_intro(
    surah: i64,
    intro: &Value,
    unique_map: &HashMap<&'static str, (i64, usize)>,
) -> Result<Vec<Value>, String> {
    let raw_words = intro
        .get("words")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("Surah {surah} intro: an intro exists but has no word timings."))?;
    if raw_words.is_empty() {
        return Err(format!("Surah {surah} intro: an intro exists but has no word timings."));
    }
    let mut words: Vec<&Value> = raw_words.iter().collect();
    words.sort_by(|a, b| {
        intro_sort_start(a)
            .partial_cmp(&intro_sort_start(b))
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut runs = Vec::new();
    let mut index = 0usize;
    while index < words.len() {
        let (phrase_id, run_words, positions): (i64, Vec<&Value>, Vec<usize>) =
            if let Some((pid, len)) = match_intro_phrase(&words, index) {
                let rw = words[index..index + len].to_vec();
                let pos = (1..=len).collect();
                index += len;
                (pid, rw, pos)
            } else {
                let (pid, mut prev_pos) = intro_word_ref(words[index], unique_map).ok_or_else(|| {
                    format!("Surah {surah} intro: unsupported intro phrase word.")
                })?;
                let mut rw = vec![words[index]];
                let mut pos = vec![prev_pos];
                index += 1;
                while index < words.len() {
                    if match_intro_phrase(&words, index).is_some() {
                        break;
                    }
                    let next_ref = match intro_word_ref(words[index], unique_map) {
                        Some(r) => r,
                        None => break,
                    };
                    if next_ref.0 != pid || next_ref.1 <= prev_pos {
                        break;
                    }
                    rw.push(words[index]);
                    pos.push(next_ref.1);
                    prev_pos = next_ref.1;
                    index += 1;
                }
                (pid, rw, pos)
            };

        let phrase = intro_phrase(phrase_id);
        let start_tick = ticks(finite_non_negative(
            run_words[0].get("start"),
            &format!("Surah {surah} intro start"),
        )?);
        let mut encoded = Vec::with_capacity(run_words.len());
        for (word, pos) in run_words.into_iter().zip(positions.into_iter()) {
            encoded.push(encode_word_tuple(
                word,
                start_tick,
                phrase[pos - 1],
                pos,
                &format!("Surah {surah} intro phrase {phrase_id} word {pos}"),
            )?);
        }
        runs.push(json!([surah, phrase_id, start_tick, encoded]));
    }
    Ok(runs)
}

fn encode_intro_runs(
    block: &Value,
    unique_map: &HashMap<&'static str, (i64, usize)>,
) -> Result<Vec<Value>, String> {
    let surah = block.get("surah").and_then(|v| v.as_i64()).unwrap_or(0);
    let entries: Vec<&Value> = if let Some(raw_intros) = block.get("intros") {
        if raw_intros.is_null() {
            return Ok(Vec::new());
        }
        let arr = raw_intros
            .as_array()
            .ok_or_else(|| format!("Surah {surah} intros: invalid."))?;
        if arr.is_empty() {
            return Err(format!("Surah {surah} intros: empty."));
        }
        arr.iter().collect()
    } else if let Some(intro) = block.get("intro") {
        if intro.is_null() {
            return Ok(Vec::new());
        }
        if let Some(arr) = intro.as_array() {
            if arr.is_empty() {
                return Err(format!("Surah {surah} intro: empty."));
            }
            arr.iter().collect()
        } else {
            vec![intro]
        }
    } else {
        return Ok(Vec::new());
    };

    let mut runs = Vec::new();
    for entry in entries {
        runs.extend(encode_single_intro(surah, entry, unique_map)?);
    }
    Ok(runs)
}

pub fn encode_minimal_timings(
    output: &Value,
    verses: &Map<String, Value>,
) -> Result<Value, String> {
    let grouped_blocks = ordered_surahs(output)?;
    let timing_text = timing_text_words(verses);
    let unique_map = unique_intro_words();

    let mut intros: Vec<Value> = Vec::new();
    let mut surahs: Vec<Value> = Vec::new();
    for (surah, group) in grouped_blocks {
        let mut encoded_ayahs: Vec<Value> = Vec::new();
        for block in group {
            intros.extend(encode_intro_runs(block, &unique_map)?);
            if let Some(ayahs) = block.get("ayahs").and_then(|v| v.as_array()) {
                for ayah in ayahs {
                    encoded_ayahs.push(encode_ayah(surah, ayah, &timing_text)?);
                }
            }
        }
        surahs.push(json!({
            "s": surah,
            "a": encoded_ayahs,
        }));
    }

    let mut doc = Map::new();
    doc.insert("surahs".into(), Value::Array(surahs));
    if !intros.is_empty() {
        doc.insert("intros".into(), Value::Array(intros));
    }
    Ok(Value::Object(doc))
}
