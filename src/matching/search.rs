//! Finds recited phonemes anywhere in the Quran, allowing for mistakes (`SurahSearch` in
//! src/matching/detector.py, Myers' bit-parallel search in src/matching/kernels.py).

use super::phonetics::normalize;
use crate::model::Phoneme;

#[derive(Clone, Copy)]
pub struct Match {
    pub start: usize,
    pub end: usize,
    pub edits: usize,
}

/// Edit distances between a pattern of at most 64 letters and the text read so far, from any start.
struct Myers {
    masks: [u64; 2048],
    all: u64,
    plus: u64,
    minus: u64,
    edits: usize,
}

impl Myers {
    fn new(pattern: impl ExactSizeIterator<Item = char>) -> Self {
        let edits = pattern.len();
        let mut masks = [0; 2048];
        pattern.enumerate().for_each(|(i, c)| masks[c as usize] |= 1 << i);
        let all = u64::MAX >> (64 - edits);
        Self { masks, all, plus: all, minus: 0, edits }
    }

    fn next(&mut self, c: char) -> usize {
        let eq = self.masks.get(c as usize).copied().unwrap_or(0);
        let same = ((eq & self.plus).wrapping_add(self.plus) ^ self.plus) | eq | self.minus;
        let up = self.minus | (!(self.plus | same) & self.all);
        let down = self.plus & same;
        let last = self.all ^ (self.all >> 1);
        self.edits = self.edits + (up & last != 0) as usize - (down & last != 0) as usize;
        let (up, down) = (up << 1 & self.all, down << 1 & self.all);
        self.plus = down | (!(same | up) & self.all);
        self.minus = up & same;
        self.edits
    }
}

/// Every place where the text is within `edits` of the pattern, the best of those that overlap.
pub fn find(pattern: &str, text: &[char], edits: usize) -> Vec<Match> {
    let pattern: Vec<char> = pattern.chars().take(64).collect();
    if pattern.is_empty() {
        return Vec::new();
    }
    let mut forward = Myers::new(pattern.iter().copied());
    let mut found: Vec<Match> = Vec::new();
    for (i, &c) in text.iter().enumerate() {
        let hit = Match { start: (i + 1).saturating_sub(pattern.len()), end: i + 1, edits: forward.next(c) };
        if hit.edits <= edits {
            match found.last_mut() {
                Some(last) if hit.start < last.end => {
                    if hit.edits < last.edits {
                        *last = hit;
                    }
                }
                _ => found.push(hit),
            }
        }
    }
    // Backwards from the end of each match, to where it starts.
    for m in &mut found {
        let mut backward = Myers::new(pattern.iter().rev().copied());
        let (mut best, mut length) = (m.edits, pattern.len());
        for (k, &c) in text[..m.end].iter().rev().take(pattern.len() + m.edits + 4).enumerate() {
            let edits = backward.next(c);
            if edits <= best {
                (best, length) = (edits, k + 1);
            }
        }
        m.start = m.end - length;
    }
    found
}

pub fn joined(tokens: &[Phoneme]) -> String {
    tokens.iter().map(|t| t.phoneme.as_str()).collect()
}

/// The index of the token each character comes from.
pub fn owners<'a>(tokens: impl Iterator<Item = &'a str>) -> Vec<usize> {
    tokens.enumerate().flat_map(|(i, t)| t.chars().map(move |_| i)).collect()
}

/// A place in the mushaf that sounds like the query.
#[derive(Clone, Copy)]
pub struct Place {
    pub surah: i64,
    pub ayah: i64,
    pub end_ayah: i64,
    pub edits: usize,
}

/// The normalized phonemes of the whole Quran with the surah and ayah of each.
pub struct Index {
    text: Vec<char>,
    places: Vec<(i64, i64)>,
}

impl Index {
    /// From `ref_norm_ph.txt` and `ph_index.npy` (rows of little-endian u16: surah, ayah, ...).
    pub fn new(text: &str, npy: &[u8]) -> Result<Self, String> {
        let text: Vec<char> = text.trim().chars().collect();
        let header = 10 + npy.get(8..10).map_or(0, |b| u16::from_le_bytes([b[0], b[1]]) as usize);
        let rows = npy.get(header..).unwrap_or_default();
        let width = rows.len() / text.len().max(1);
        if !npy.starts_with(b"\x93NUMPY\x01") || width < 4 || rows.len() % text.len() != 0 {
            return Err("ph_index.npy does not match ref_norm_ph.txt".into());
        }
        let number = |row: &[u8], i: usize| u16::from_le_bytes([row[i], row[i + 1]]) as i64;
        let places = rows.chunks_exact(width).map(|row| (number(row, 0), number(row, 2))).collect();
        Ok(Self { text, places })
    }

    /// The first `length` letters of an ayah and what follows it in the surah.
    pub fn opening(&self, surah: i64, ayah: i64, length: usize) -> String {
        let start = self.places.iter().position(|p| *p == (surah, ayah)).unwrap_or(self.places.len());
        let letters = self.text[start..].iter().zip(&self.places[start..]).take(length);
        letters.take_while(|(_, place)| place.0 == surah).map(|(c, _)| c).collect()
    }

    /// The places that sound like the query, best first. `ratio` is the share of letters that may differ.
    pub fn search(&self, query: &str, ratio: f64) -> Vec<Place> {
        let edits = (query.chars().count().min(64) as f64 * ratio) as usize;
        let place = |m: &Match| {
            let (from, to) = (self.places[m.start], self.places[m.end - 1]);
            let middle = self.places[(m.start + m.end) / 2];
            // Across two surahs, the one that has the middle.
            let (surah, ayah, end_ayah) = match from.0 {
                surah if surah == to.0 => (surah, from.1, to.1),
                surah if surah == middle.0 => (surah, from.1, middle.1),
                _ => (to.0, 1, to.1),
            };
            Place { surah, ayah, end_ayah, edits: m.edits }
        };
        let mut places: Vec<Place> = find(query, &self.text, edits).iter().map(place).collect();
        places.sort_by_key(|p| p.edits);
        places
    }

    /// Searches for some recited tokens. Returns the length of the query with the places, unless the
    /// query is shorter than `shortest` letters.
    pub fn probe(&self, tokens: &[Phoneme], shortest: usize) -> Option<(usize, Vec<Place>)> {
        let query = normalize(&joined(tokens));
        let length = query.chars().count().min(64);
        let ratio = match length {
            0..=15 => 0.15,
            16..=27 => 0.20,
            _ => 0.25,
        };
        (length >= shortest).then(|| (length, self.search(&query, ratio)))
    }
}
