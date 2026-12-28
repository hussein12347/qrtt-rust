//! Phase 7: Uthmani Letter Timing via Quranic Dephonemization.
//!
//! Exact pure-Rust port of `src/dephonemizer.py`. Projects aligned phoneme timings
//! (`w.phonemes`) onto exact 0-based Unicode scalar character indices in `w.word`.

use std::collections::{BTreeMap, HashMap, HashSet};
use serde_json::{json, Map, Value};

use crate::matching::phonetics::{detect_cross_word_sakin_merge, sub_cost};
use crate::np::round_dec;
use crate::quran_phonetizer::{chunck_phonemes, quran_phonetizer, MappingPos};
use crate::quran_phonetizer_rules::RESIDUALS;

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

const DAGGER_ALEF: char = '\u{0670}';
const FATHATAN: char = '\u{064B}';
const MADD_ALIF: char = '\u{0627}';
const HAMZAT_WASL: char = '\u{0671}';
const HAMZA: char = '\u{0621}';

fn is_dagger_chair(ch: char) -> bool {
    matches!(ch, '\u{0649}' | '\u{0648}')
}
fn is_alewad_trailer(ch: char) -> bool {
    matches!(ch, '\u{0627}' | '\u{0649}')
}
fn is_vowel_glide(ch: char) -> bool {
    matches!(ch, '\u{0627}' | '\u{0648}' | '\u{064A}' | '\u{0649}' | '\u{06E5}' | '\u{06E6}')
}
fn is_nasal(ch: char) -> bool {
    matches!(ch, '\u{0645}' | '\u{0646}' | '\u{06BA}' | '\u{06FE}')
}
fn is_liquid(ch: char) -> bool {
    matches!(ch, '\u{0644}' | '\u{0646}' | '\u{0631}')
}

/// Exact match for Python's `unicodedata.category(ch) == "Mn"` for Arabic/Quranic marks.
fn is_unicode_mn(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06DC
            | 0x06DF..=0x06E4
            | 0x06E7..=0x06E8
            | 0x06EA..=0x06ED
    )
}

#[derive(Clone, Debug)]
struct PhonemeSlot {
    chunk: String,
    letter_idx: usize,
}

fn word_text(w: &Value) -> &str {
    w.get("word").and_then(|v| v.as_str()).unwrap_or("")
}

fn word_loc(w: &Value) -> &str {
    w.get("location").and_then(|v| v.as_str()).unwrap_or("")
}

fn word_phonemes(w: &Value) -> &[Value] {
    w.get("phonemes")
        .and_then(|v| v.as_array())
        .map(|a| a.as_slice())
        .unwrap_or(&[])
}

fn next_mushaf_word(loc: &str, verses: &Map<String, Value>) -> Option<String> {
    let parts: Vec<&str> = loc.split(':').collect();
    if parts.len() != 3 {
        return None;
    }
    let sura: i32 = parts[0].parse().ok()?;
    let aya: i32 = parts[1].parse().ok()?;
    let widx: usize = parts[2].parse().ok()?;
    if !(1..=114).contains(&sura) || aya < 1 {
        return None;
    }
    let key = format!("{sura}:{aya}");
    let v_text = verses
        .get(&key)
        .and_then(|v| v.get("aya_text"))
        .and_then(|v| v.as_str())?;
    let words: Vec<&str> = v_text.split_whitespace().collect();
    if widx < words.len() {
        return Some(words[widx].to_string());
    }
    let next_key = format!("{sura}:{}", aya + 1);
    let n_text = verses
        .get(&next_key)
        .and_then(|v| v.get("aya_text"))
        .and_then(|v| v.as_str())?;
    n_text.split_whitespace().next().map(|s| s.to_string())
}

fn extract_word_slots(
    word_txt: &str,
    word_offset: usize,
    ph_chars: &[char],
    uth_to_ph: &[MappingPos],
) -> Vec<PhonemeSlot> {
    let wchars: Vec<char> = word_txt.chars().collect();
    let wlen = wchars.len();
    if wlen == 0 {
        return Vec::new();
    }

    let mut slots: Vec<PhonemeSlot> = Vec::new();
    let mut active_letter_idx: Option<usize> = None;

    let mut silent_alewad_seat: Option<usize> = None;
    for idx in (0..wlen).rev() {
        let ch = wchars[idx];
        if is_alewad_trailer(ch) {
            let mp = uth_to_ph[word_offset + idx];
            if mp.deleted || mp.start == mp.end {
                silent_alewad_seat = Some(idx);
            }
            break;
        }
        if !is_unicode_mn(ch) {
            break;
        }
    }

    for i in 0..wlen {
        let ch = wchars[i];
        let mp = uth_to_ph[word_offset + i];
        let (ph_s, ph_e) = mp.pos();
        if mp.deleted || ph_e <= ph_s || ph_e > ph_chars.len() {
            continue;
        }

        let mut seg_slice: &[char] = &ph_chars[ph_s..ph_e];
        let mut lead_len = 0usize;
        while lead_len < seg_slice.len() && RESIDUALS.contains(seg_slice[lead_len]) {
            lead_len += 1;
        }
        if lead_len > 0 {
            if let Some(last) = slots.last_mut() {
                for &c in &seg_slice[..lead_len] {
                    last.chunk.push(c);
                }
            }
            seg_slice = &seg_slice[lead_len..];
        }
        let seg_ph: String = seg_slice.iter().collect();
        if seg_ph.trim().is_empty() {
            continue;
        }

        let mut chunks = chunck_phonemes(&seg_ph);
        if chunks.is_empty() {
            let stripped = seg_ph.trim();
            if stripped.is_empty() {
                continue;
            }
            chunks = chunck_phonemes(stripped);
            if chunks.is_empty() {
                chunks.push(stripped.to_string());
            }
        }

        if is_unicode_lo(ch) {
            active_letter_idx = Some(i);
            for ck in chunks {
                slots.push(PhonemeSlot { chunk: ck, letter_idx: i });
            }
        } else if is_standalone_small_letter(ch) {
            let target = if ch == DAGGER_ALEF
                && i > 0
                && is_dagger_chair(wchars[i - 1])
                && (uth_to_ph[word_offset + i - 1].deleted
                    || uth_to_ph[word_offset + i - 1].start == uth_to_ph[word_offset + i - 1].end)
            {
                i - 1
            } else {
                i
            };
            active_letter_idx = Some(target);
            for ck in chunks {
                slots.push(PhonemeSlot { chunk: ck, letter_idx: target });
            }
        } else {
            let host = active_letter_idx.unwrap_or(0);
            let last_is_madd_alif = chunks
                .last()
                .map(|c| !c.is_empty() && c.chars().all(|x| x == MADD_ALIF))
                .unwrap_or(false);
            if ch == FATHATAN
                && silent_alewad_seat.map(|s| s > i).unwrap_or(false)
                && !chunks.is_empty()
                && last_is_madd_alif
            {
                let seat = silent_alewad_seat.unwrap();
                let split = chunks.len() - 1;
                for ck in &chunks[..split] {
                    slots.push(PhonemeSlot { chunk: ck.clone(), letter_idx: host });
                }
                slots.push(PhonemeSlot {
                    chunk: chunks[split].clone(),
                    letter_idx: seat,
                });
                active_letter_idx = Some(seat);
            } else {
                for ck in chunks {
                    slots.push(PhonemeSlot { chunk: ck, letter_idx: host });
                }
            }
        }
    }

    slots
}

fn phonetize_words(words_text: &[&str], sura_idx: i32) -> (Vec<char>, Vec<MappingPos>, Vec<(usize, usize)>) {
    let joined = words_text.join(" ");
    let (ph_str, uth_to_ph) = quran_phonetizer(&joined, sura_idx);
    let mut spans = Vec::with_capacity(words_text.len());
    let mut pos = 0usize;
    for w in words_text {
        let len = w.chars().count();
        spans.push((pos, pos + len));
        pos += len + 1;
    }
    (ph_str.chars().collect(), uth_to_ph, spans)
}

fn resolve_next_word_text(
    word_idx: usize,
    words_text: &[&str],
    next_clause_word: Option<&str>,
    loc: &str,
    verses: &Map<String, Value>,
) -> Option<String> {
    if word_idx + 1 < words_text.len() {
        return Some(words_text[word_idx + 1].to_string());
    }
    if let Some(nw) = next_clause_word {
        return Some(nw.to_string());
    }
    next_mushaf_word(loc, verses)
}

fn resolve_trailing_assim_context(
    word_txt: &str,
    next_word_txt: Option<&str>,
) -> Option<(usize, (char, char))> {
    let (letter_idx, lch, target_base) = detect_cross_word_sakin_merge(word_txt, next_word_txt?)?;
    if lch == target_base {
        return None;
    }
    Some((letter_idx, (lch, target_base)))
}

fn pair_cost(ref_chunk: &str, pred_ph: &str, trailing_assim: Option<(char, char)>) -> f64 {
    if ref_chunk == pred_ph {
        return 0.0;
    }
    let rb = ref_chunk.chars().next().unwrap_or('\0');
    let pb = pred_ph.chars().next().unwrap_or('\0');
    if rb == pb {
        return 0.01;
    }
    if trailing_assim == Some((rb, pb)) {
        return 0.05;
    }
    let rc = rb as i32;
    let pc = pb as i32;
    let mut base_cost = if rc < 2048 && pc < 2048 {
        sub_cost(rc, pc, 0.25)
    } else {
        1.0
    };
    if base_cost >= 1.0
        && ((is_vowel_glide(rb) && is_vowel_glide(pb))
            || (is_nasal(rb) && is_nasal(pb))
            || (is_liquid(rb) && is_liquid(pb)))
    {
        base_cost = 0.25;
    }
    base_cost + 0.05
}

fn align_slots_to_tokens(
    slots: &[PhonemeSlot],
    tokens: &[Value],
    trailing_assim_ctx: Option<(usize, (char, char))>,
) -> (f64, Vec<(usize, usize)>) {
    let n = slots.len();
    let m = tokens.len();
    if n == 0 || m == 0 {
        return ((n + m) as f64, Vec::new());
    }
    let ins_cost = 1.0f64;
    let del_cost = 1.0f64;

    let stride = m + 1;
    let mut dp = vec![0.0f64; (n + 1) * stride];
    let mut back = vec![0u8; (n + 1) * stride];

    for i in 1..=n {
        dp[i * stride] = dp[(i - 1) * stride] + del_cost;
        back[i * stride] = 2;
    }
    for j in 1..=m {
        dp[j] = dp[j - 1] + ins_cost;
        back[j] = 3;
    }

    for i in 1..=n {
        let slot_i = &slots[i - 1];
        let row_assim = trailing_assim_ctx.and_then(|(li, pair)| {
            if slot_i.letter_idx == li { Some(pair) } else { None }
        });
        for j in 1..=m {
            let pred_ph = tokens[j - 1].get("phoneme").and_then(|v| v.as_str()).unwrap_or("");
            let sub_val = dp[(i - 1) * stride + (j - 1)]
                + if !pred_ph.is_empty() {
                    pair_cost(&slot_i.chunk, pred_ph, row_assim)
                } else {
                    1.2
                };
            let del_val = dp[(i - 1) * stride + j] + del_cost;
            let ins_val = dp[i * stride + (j - 1)] + ins_cost;
            if sub_val <= del_val && sub_val <= ins_val {
                dp[i * stride + j] = sub_val;
                back[i * stride + j] = 1;
            } else if del_val <= ins_val {
                dp[i * stride + j] = del_val;
                back[i * stride + j] = 2;
            } else {
                dp[i * stride + j] = ins_val;
                back[i * stride + j] = 3;
            }
        }
    }

    let mut pairs = Vec::new();
    let (mut i, mut j) = (n, m);
    while i > 0 || j > 0 {
        match back[i * stride + j] {
            1 => {
                pairs.push((i - 1, j - 1));
                i -= 1;
                j -= 1;
            }
            2 => i -= 1,
            _ => j -= 1,
        }
    }
    pairs.reverse();
    (dp[n * stride + m], pairs)
}

fn resolve_token_assignments(
    word_txt: &str,
    slots: &[PhonemeSlot],
    tokens: &[Value],
    pairs: &[(usize, usize)],
) -> BTreeMap<usize, Vec<usize>> {
    let mut tok_to_letter: HashMap<usize, usize> = HashMap::new();
    for &(s_i, t_i) in pairs {
        tok_to_letter.insert(t_i, slots[s_i].letter_idx);
    }

    let m = tokens.len();
    for t_i in 0..m {
        if tok_to_letter.contains_key(&t_i) {
            continue;
        }
        let cur_ph = tokens[t_i].get("phoneme").and_then(|v| v.as_str()).unwrap_or("");
        let Some(c0) = cur_ph.chars().next() else { continue };
        if t_i > 0 {
            if let Some(&prev_li) = tok_to_letter.get(&(t_i - 1)) {
                let prev_c = tokens[t_i - 1]
                    .get("phoneme")
                    .and_then(|v| v.as_str())
                    .and_then(|s| s.chars().next());
                if prev_c == Some(c0) {
                    tok_to_letter.insert(t_i, prev_li);
                    continue;
                }
            }
        }
        if t_i + 1 < m {
            if let Some(&next_li) = tok_to_letter.get(&(t_i + 1)) {
                let next_c = tokens[t_i + 1]
                    .get("phoneme")
                    .and_then(|v| v.as_str())
                    .and_then(|s| s.chars().next());
                if next_c == Some(c0) {
                    tok_to_letter.insert(t_i, next_li);
                }
            }
        }
    }

    let wchars: Vec<char> = word_txt.chars().collect();
    let mut used_letters: HashSet<usize> = tok_to_letter.values().copied().collect();
    for t_i in 0..m {
        if tok_to_letter.contains_key(&t_i) {
            continue;
        }
        let cur_ph = tokens[t_i].get("phoneme").and_then(|v| v.as_str()).unwrap_or("");
        if cur_ph.chars().next() != Some(HAMZA) {
            continue;
        }
        let left_li: isize = (0..t_i)
            .rev()
            .find_map(|k| tok_to_letter.get(&k).copied())
            .map(|x| x as isize)
            .unwrap_or(-1);
        let right_li: usize = ((t_i + 1)..m)
            .find_map(|k| tok_to_letter.get(&k).copied())
            .unwrap_or(wchars.len());
        let start_li = (left_li + 1) as usize;
        for li in start_li..right_li {
            if wchars[li] == HAMZAT_WASL && !used_letters.contains(&li) {
                tok_to_letter.insert(t_i, li);
                used_letters.insert(li);
                break;
            }
        }
    }

    let mut letter_to_toks: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (t_i, li) in tok_to_letter {
        letter_to_toks.entry(li).or_default().push(t_i);
    }
    for toks in letter_to_toks.values_mut() {
        toks.sort_unstable();
    }
    letter_to_toks
}

fn letters_from_assignment(letter_to_toks: &BTreeMap<usize, Vec<usize>>, tokens: &[Value]) -> Value {
    let mut out = Vec::new();
    for (&idx, toks) in letter_to_toks {
        let mut min_s = f64::INFINITY;
        let mut max_e = f64::NEG_INFINITY;
        let mut any = false;
        for &t_i in toks {
            let tok = &tokens[t_i];
            if let (Some(ts), Some(te)) = (
                tok.get("start").and_then(|v| v.as_f64()),
                tok.get("end").and_then(|v| v.as_f64()),
            ) {
                any = true;
                if ts < min_s { min_s = ts; }
                if te > max_e { max_e = te; }
            }
        }
        if any {
            out.push(json!([idx, round_dec(min_s, 3), round_dec(max_e, 3)]));
        }
    }
    Value::Array(out)
}

#[allow(clippy::too_many_arguments)]
fn pick_best_slots_and_align(
    primary_slots: Vec<PhonemeSlot>,
    word_idx: usize,
    words_text: &[&str],
    sura_idx: i32,
    loc: &str,
    tokens: &[Value],
    next_clause_word: Option<&str>,
    verses: &Map<String, Value>,
) -> (Vec<PhonemeSlot>, Vec<(usize, usize)>) {
    let nxt_w = resolve_next_word_text(word_idx, words_text, next_clause_word, loc, verses);
    let cur_w = words_text[word_idx];
    let trailing_assim_ctx = resolve_trailing_assim_context(cur_w, nxt_w.as_deref());

    let (mut best_cost, mut best_pairs) =
        align_slots_to_tokens(&primary_slots, tokens, trailing_assim_ctx);
    if best_cost <= 0.05 && best_pairs.len() == primary_slots.len() {
        return (primary_slots, best_pairs);
    }

    let mut best_slots = primary_slots;
    let prev_w = if word_idx > 0 { Some(words_text[word_idx - 1]) } else { None };

    let mut candidates: Vec<(Vec<&str>, usize)> = Vec::new();
    if word_idx + 1 < words_text.len() {
        match prev_w {
            Some(pw) => candidates.push((vec![pw, cur_w], 1)),
            None => candidates.push((vec![cur_w], 0)),
        }
    }
    if let Some(ref nw) = nxt_w {
        if word_idx + 1 == words_text.len() {
            match prev_w {
                Some(pw) => candidates.push((vec![pw, cur_w, nw.as_str()], 1)),
                None => candidates.push((vec![cur_w, nw.as_str()], 0)),
            }
        }
    }
    if prev_w.is_some() {
        candidates.push((vec![cur_w], 0));
    }

    for (cand_words, target_pos) in candidates {
        let (ph_chars, uth_to_ph, spans) = phonetize_words(&cand_words, sura_idx);
        let cand_slots = extract_word_slots(cand_words[target_pos], spans[target_pos].0, &ph_chars, &uth_to_ph);
        let (cost, pairs) = align_slots_to_tokens(&cand_slots, tokens, trailing_assim_ctx);
        if cost + 1e-6 < best_cost {
            best_cost = cost;
            best_slots = cand_slots;
            best_pairs = pairs;
            if best_cost <= 0.05 && best_pairs.len() == best_slots.len() {
                break;
            }
        }
    }

    (best_slots, best_pairs)
}

pub fn annotate_word_clause(
    words: &mut [Value],
    sura_idx: i32,
    next_clause_word: Option<&str>,
    verses: &Map<String, Value>,
) {
    if words.is_empty() {
        return;
    }
    let words_owned: Vec<String> = words.iter().map(|w| word_text(w).to_string()).collect();
    let words_text: Vec<&str> = words_owned.iter().map(|s| s.as_str()).collect();
    let (ph_chars, uth_to_ph, spans) = phonetize_words(&words_text, sura_idx);

    for (idx, w) in words.iter_mut().enumerate() {
        let tokens = word_phonemes(w).to_vec();
        if tokens.is_empty() {
            w["letters"] = json!([]);
            continue;
        }
        let w_txt = words_text[idx];
        let loc = word_loc(w).to_string();
        let primary_slots = extract_word_slots(w_txt, spans[idx].0, &ph_chars, &uth_to_ph);
        let (best_slots, pairs) = pick_best_slots_and_align(
            primary_slots,
            idx,
            &words_text,
            sura_idx,
            &loc,
            &tokens,
            next_clause_word,
            verses,
        );
        let letter_to_toks = resolve_token_assignments(w_txt, &best_slots, &tokens, &pairs);
        w["letters"] = letters_from_assignment(&letter_to_toks, &tokens);
    }
}

fn intro_groups(intro_words: &[Value]) -> Vec<(i32, Vec<usize>)> {
    let mut groups: Vec<(i32, Vec<usize>)> = Vec::new();
    let mut cur_kind: Option<&'static str> = None;
    let mut cur_sura = 0i32;
    let mut cur_list: Vec<usize> = Vec::new();

    for (idx, w) in intro_words.iter().enumerate() {
        let loc = word_loc(w);
        let (kind, sura) = if loc.starts_with("0:1:") {
            ("istiadha", 0)
        } else if loc.starts_with("0:2:") {
            ("takbeer", 0)
        } else if loc.starts_with("0:3:") {
            ("tasmee", 0)
        } else {
            ("basmala", 1)
        };
        if Some(kind) != cur_kind {
            if !cur_list.is_empty() {
                groups.push((cur_sura, cur_list));
            }
            cur_kind = Some(kind);
            cur_sura = sura;
            cur_list = vec![idx];
        } else {
            cur_list.push(idx);
        }
    }
    if !cur_list.is_empty() {
        groups.push((cur_sura, cur_list));
    }
    groups
}

/// Phase 7 enrichment: populates `word["letters"]` for every segment, sub-segment, and intro.
pub fn populate_letter_timings(segments: &mut [Value], verses: &Map<String, Value>) {
    if segments.is_empty() {
        return;
    }

    // Annotate intros first (Isti'adha / Takbeer / Tasmee / Basmala)
    for seg_idx in 0..segments.len() {
        let next_seg_first_word = segments[seg_idx]
            .get("words")
            .and_then(|v| v.as_array())
            .and_then(|a| a.first())
            .map(|w| word_text(w).to_string());
        if let Some(intro_words) = segments[seg_idx]
            .get_mut("intro")
            .and_then(|v| v.as_object_mut())
            .and_then(|o| o.get_mut("words"))
            .and_then(|v| v.as_array_mut())
        {
            if !intro_words.is_empty() {
                let groups = intro_groups(intro_words);
                for g_i in 0..groups.len() {
                    let (g_sura, ref idxs) = groups[g_i];
                    let nxt_w: Option<String> = if g_i + 1 < groups.len() {
                        Some(word_text(&intro_words[groups[g_i + 1].1[0]]).to_string())
                    } else {
                        next_seg_first_word.clone()
                    };
                    let mut sub_slice: Vec<Value> = idxs.iter().map(|&i| intro_words[i].clone()).collect();
                    annotate_word_clause(&mut sub_slice, g_sura, nxt_w.as_deref(), verses);
                    for (local_i, &orig_i) in idxs.iter().enumerate() {
                        intro_words[orig_i] = sub_slice[local_i].clone();
                    }
                }
            }
        }
    }

    // Annotate chronological recitation segments (and any distinct sub-segments)
    for seg_idx in 0..segments.len() {
        let sura = segments[seg_idx]
            .get("surah_number")
            .and_then(|v| v.as_i64())
            .unwrap_or(0) as i32;
        let nxt_seg_word: Option<String> = if seg_idx + 1 < segments.len() {
            segments[seg_idx + 1]
                .get("words")
                .and_then(|v| v.as_array())
                .and_then(|a| a.first())
                .map(|w| word_text(w).to_string())
        } else {
            None
        };

        if let Some(words) = segments[seg_idx].get_mut("words").and_then(|v| v.as_array_mut()) {
            annotate_word_clause(words, sura, nxt_seg_word.as_deref(), verses);
        }
        if let Some(subs) = segments[seg_idx].get_mut("sub_segments").and_then(|v| v.as_array_mut()) {
            for sub in subs.iter_mut() {
                if let Some(sw) = sub.get_mut("words").and_then(|v| v.as_array_mut()) {
                    annotate_word_clause(sw, sura, nxt_seg_word.as_deref(), verses);
                }
            }
        }
    }
}
