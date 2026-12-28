//! When each letter of a word is recited (src/dephonemizer.py): the word's text is phonetized, the
//! phonemes that were heard are lined up with it, and each letter takes the time of its phonemes.

pub mod phonetizer;

use crate::matching::phonetics::{sakin_merge, substitution};
use crate::matching::reference::Verses;
use crate::math::r3;
use crate::model::{Ayah, Sound, Word};
use phonetizer::{phonetize, sounds, RESIDUALS};
use std::collections::BTreeMap;

/// A sound the text expects, and the letter that makes it.
type Slot = (String, usize);
/// A letter that is recited as another one because of the next word.
type Merge = Option<(usize, char, char)>;

/// Letters that can carry a time: full letters and the small ones written above the line.
pub fn is_letter(c: char) -> bool {
    matches!(c, '\u{620}'..='\u{63f}' | '\u{641}'..='\u{64a}' | '\u{654}' | '\u{670}'..='\u{6d3}' | '\u{6e5}'..='\u{6e8}')
}

fn is_mark(c: char) -> bool {
    matches!(c, '\u{64b}'..='\u{65f}' | '\u{670}' | '\u{6d6}'..='\u{6dc}' | '\u{6df}'..='\u{6e4}' | '\u{6e7}'..='\u{6ed}')
}

fn first(sound: &str) -> Option<char> {
    sound.chars().next()
}

/// The sounds of one word of the context, given the phonemes of all of it.
fn slots(context: &[&str], word: usize, (phonemes, spans): &(String, Vec<(usize, usize)>)) -> Vec<Slot> {
    let offset: usize = context[..word].iter().map(|w| w.chars().count() + 1).sum();
    let letters: Vec<char> = context[word].chars().collect();
    let silent = |i: usize| spans[offset + i].0 >= spans[offset + i].1;
    // The alif that is written after tanween and sounds only when the reciter stops.
    let last = letters.iter().rposition(|&c| !is_mark(c));
    let seat = last.filter(|&i| matches!(letters[i], 'ا' | 'ى') && silent(i));

    let (mut slots, mut host) = (Vec::<Slot>::new(), 0);
    for (i, &c) in letters.iter().enumerate().filter(|l| !silent(l.0)) {
        let made = &phonemes[spans[offset + i].0..spans[offset + i].1];
        let rest = made.trim_start_matches(|c| RESIDUALS.contains(c));
        if let Some(slot) = slots.last_mut() {
            slot.0 += &made[..made.len() - rest.len()];
        }
        if rest.trim().is_empty() {
            continue;
        }
        let mut sounds = sounds(rest);
        if sounds.is_empty() {
            sounds.push(rest.trim().into());
        }
        if is_letter(c) {
            let on_chair = c == '\u{670}' && i > 0 && matches!(letters[i - 1], 'ى' | 'و') && silent(i - 1);
            host = i - on_chair as usize;
        }
        let to_seat = seat.filter(|&s| c == '\u{64b}' && s > i && sounds.last().unwrap().chars().all(|c| c == 'ا'));
        slots.extend(sounds.into_iter().map(|sound| (sound, host)));
        if let Some(seat) = to_seat {
            host = seat;
            slots.last_mut().unwrap().1 = seat;
        }
    }
    slots
}

fn cost(slot: &Slot, heard: &str, merge: Merge) -> f64 {
    let (a, b) = (first(&slot.0).unwrap_or('\0'), first(heard).unwrap_or('\0'));
    if slot.0 == heard {
        0.0
    } else if a == b {
        0.01
    } else if merge == Some((slot.1, a, b)) {
        0.05
    } else {
        let alike = ["اويىۥۦ", "منں۾", "لنر"].iter().any(|class| class.contains(a) && class.contains(b));
        let cost = substitution(a, b);
        0.05 + if cost >= 1.0 && alike { 0.25 } else { cost }
    }
}

/// Lines the slots up with what was heard: the cost, and the `(slot, heard)` pairs.
fn align(slots: &[Slot], heard: &[Sound], merge: Merge) -> (f64, Vec<(usize, usize)>) {
    let (n, m) = (slots.len(), heard.len());
    let mut costs: Vec<Vec<f64>> = (0..=n).map(|i| (0..=m).map(|j| (i + j) as f64).collect()).collect();
    for i in 1..=n {
        for j in 1..=m {
            let pair = costs[i - 1][j - 1] + cost(&slots[i - 1], &heard[j - 1].phoneme, merge);
            costs[i][j] = pair.min(costs[i - 1][j] + 1.0).min(costs[i][j - 1] + 1.0);
        }
    }
    let (mut pairs, mut i, mut j) = (Vec::new(), n, m);
    while i > 0 && j > 0 {
        if costs[i][j] == costs[i - 1][j - 1] + cost(&slots[i - 1], &heard[j - 1].phoneme, merge) {
            (i, j) = (i - 1, j - 1);
            pairs.push((i, j));
        } else if costs[i][j] == costs[i - 1][j] + 1.0 {
            i -= 1;
        } else {
            j -= 1;
        }
    }
    (costs[n][m], pairs)
}

/// The letter of each heard phoneme. One without a slot joins a neighbour with the same sound; a
/// hamza can also belong to a silent alif the reciter started from.
fn owners(word: &str, slots: &[Slot], heard: &[Sound], pairs: &[(usize, usize)]) -> Vec<Option<usize>> {
    let mut owner = vec![None; heard.len()];
    pairs.iter().for_each(|&(slot, i)| owner[i] = Some(slots[slot].1));
    for i in 0..heard.len() {
        let same = |k: usize| heard.get(k).is_some_and(|p| first(&p.phoneme) == first(&heard[i].phoneme));
        let near = [i.wrapping_sub(1), i + 1].into_iter().filter(|&k| same(k)).find_map(|k| owner[k]);
        owner[i] = owner[i].or(near);
    }
    for i in 0..heard.len() {
        if owner[i].is_none() && first(&heard[i].phoneme) == Some('ء') {
            let from = owner[..i].iter().rev().find_map(|o| *o).map_or(0, |o| o + 1);
            let to = owner[i..].iter().find_map(|o| *o).unwrap_or(usize::MAX);
            let mut letters = word.chars().enumerate().take(to).skip(from);
            owner[i] = letters.find(|&(k, c)| c == 'ٱ' && !owner.contains(&Some(k))).map(|l| l.0);
        }
    }
    owner
}

/// The word that follows in the mushaf.
fn next_in_mushaf<'a>(word: &Word, verses: &'a Verses) -> Option<&'a str> {
    let (surah, ayah, number) = word.place()?;
    let following = verses.get(&(surah, ayah))?.text.split_whitespace().nth(number as usize);
    following.or_else(|| verses.get(&(surah, ayah + 1))?.text.split_whitespace().next())
}

/// Times the letters of words recited in one breath; `next` is the word recited after them.
fn annotate(words: &mut [Word], surah: i64, next: Option<&str>, verses: &Verses) {
    let texts: Vec<String> = words.iter().map(|w| w.word.clone()).collect();
    let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
    let all = phonetize(&texts.join(" "), surah);
    for (i, word) in words.iter_mut().enumerate() {
        let is_last = i + 1 == texts.len();
        let next = if is_last { next.or_else(|| next_in_mushaf(word, verses)) } else { Some(texts[i + 1]) };
        let merge = next.and_then(|next| sakin_merge(texts[i], next)).filter(|m| m.1 != m.2);
        let try_with = |context: &[&str], at: usize, phonemes: &_| {
            let slots = slots(context, at, phonemes);
            let (cost, pairs) = align(&slots, &word.phonemes, merge);
            (cost, pairs, slots)
        };
        let fits = |best: &(f64, Vec<_>, Vec<Slot>)| best.0 <= 0.05 && best.1.len() == best.2.len();
        let mut best = try_with(&texts, i, &all);
        // The reciter may have stopped after the word, gone on, or started with it.
        let before = i.min(1);
        let mut around = texts[i - before..=i].to_vec();
        around.extend(next.filter(|_| is_last));
        let mut others = vec![];
        if next.is_some() {
            others.push((around, before));
        }
        if i > 0 {
            others.push((vec![texts[i]], 0));
        }
        for (context, at) in others {
            if fits(&best) {
                break;
            }
            let other = try_with(&context, at, &phonetize(&context.join(" "), surah));
            if other.0 + 1e-6 < best.0 {
                best = other;
            }
        }
        let mut times = BTreeMap::new();
        for (owner, sound) in owners(texts[i], &best.2, &word.phonemes, &best.1).iter().zip(&word.phonemes) {
            if let Some(letter) = owner {
                let time = times.entry(*letter).or_insert((f64::INFINITY, f64::NEG_INFINITY));
                *time = (sound.start.min(time.0), sound.end.max(time.1));
            }
        }
        word.letters = Some(times.into_iter().map(|(letter, (start, end))| (letter, r3(start), r3(end))).collect());
    }
}

/// Fills in `letters` for every word.
pub fn time_letters(ayahs: &mut [Ayah], verses: &Verses) {
    for i in 0..ayahs.len() {
        let (done, rest) = ayahs.split_at_mut(i + 1);
        let ayah = &mut done[i];
        // Each formula before the ayah is recited on its own; the basmala is phonetized as 1:1.
        let formula = |w: &Word| w.place().filter(|p| p.0 == 0 && (1..=3).contains(&p.1)).map(|p| p.1);
        let mut intro = ayah.intro.as_mut().map_or(&mut [][..], |intro| &mut intro.words[..]);
        while let Some(kind) = intro.first().map(formula) {
            let len = intro.iter().take_while(|w| formula(w) == kind).count();
            let (group, after) = intro.split_at_mut(len);
            let next = after.first().or(ayah.words.first()).map(|w| w.word.as_str());
            annotate(group, kind.is_none() as i64, next, verses);
            intro = after;
        }
        let next = rest.first().and_then(|a| a.words.first()).map(|w| w.word.as_str());
        let passes = ayah.sub_segments.iter_mut().map(|pass| &mut pass.words);
        std::iter::once(&mut ayah.words).chain(passes).for_each(|w| annotate(w, ayah.surah_number, next, verses));
    }
}
