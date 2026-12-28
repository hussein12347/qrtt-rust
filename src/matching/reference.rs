//! The text the recitation is matched with (src/matching/reference.py).

use super::search::{self, Match};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::ops::Range;

#[derive(Default, Deserialize)]
pub struct Verse {
    #[serde(rename = "aya_text")]
    pub text: String,
    #[serde(rename = "aya_phonemes_list")]
    pub phonemes: Vec<String>,
}

/// Every ayah by surah and number.
pub type Verses = BTreeMap<(i64, i64), Verse>;

/// Reads `ordered_quran_phonemes.json`.
pub fn parse_verses(json: &str) -> Result<Verses, String> {
    let verses: BTreeMap<String, Verse> = serde_json::from_str(json).map_err(|e| format!("verses json: {e}"))?;
    let key = |k: &str| k.split_once(':').and_then(|(s, a)| Some((s.parse().ok()?, a.parse().ok()?)));
    Ok(verses.into_iter().filter_map(|(k, v)| Some((key(&k)?, v))).collect())
}

pub struct RefWord {
    pub text: String,
    pub phonemes: String,
    pub location: String,
}

/// The words of a surah, or of a formula recited outside the mushaf (surah 0).
#[derive(Default)]
pub struct Surah {
    pub number: i64,
    pub words: Vec<RefWord>,
    /// The words of each ayah.
    pub ayahs: BTreeMap<i64, Range<usize>>,
    pub letters: Vec<char>,
    /// The word of each letter.
    pub word_of: Vec<usize>,
    /// The first letter of each word, then the end.
    pub starts: Vec<usize>,
}

impl Surah {
    fn new<'a>(number: i64, verses: impl Iterator<Item = (i64, &'a Verse)>) -> Self {
        let mut surah = Surah { number, starts: vec![0], ..Default::default() };
        for (ayah, verse) in verses {
            let (first, mut texts) = (surah.words.len(), verse.text.split_whitespace());
            for (i, phonemes) in verse.phonemes.iter().enumerate() {
                let (text, location) = (texts.next().unwrap_or(phonemes).into(), format!("{number}:{ayah}:{}", i + 1));
                surah.letters.extend(phonemes.chars());
                surah.word_of.resize(surah.letters.len(), surah.words.len());
                surah.starts.push(surah.letters.len());
                surah.words.push(RefWord { text, phonemes: phonemes.clone(), location });
            }
            surah.ayahs.insert(ayah, first..surah.words.len());
        }
        surah
    }

    pub fn from_mushaf(number: i64, verses: &Verses) -> Self {
        Self::new(number, verses.range((number, 0)..(number + 1, 0)).map(|(place, verse)| (place.1, verse)))
    }
}

/// Words recited before an ayah.
pub struct Formula {
    pub surah: Surah,
    pub phonemes: String,
    /// How many letters may differ.
    pub edits: usize,
}

impl Formula {
    fn new(surah: i64, ayah: i64, verse: &Verse, edits: usize) -> Self {
        let phonemes = verse.phonemes.concat();
        Self { surah: Surah::new(surah, std::iter::once((ayah, verse))), phonemes, edits }
    }

    /// The formulas that are not in the mushaf are numbered as ayahs of surah 0.
    fn outside(ayah: i64, text: &str, phonemes: &str, edits: usize) -> Self {
        let phonemes = phonemes.split(' ').map(String::from).collect();
        Self::new(0, ayah, &Verse { text: text.into(), phonemes }, edits)
    }

    pub fn find(&self, text: &[char]) -> Option<Match> {
        let long_enough = text.len() + 6 >= self.surah.letters.len();
        long_enough.then(|| search::find(&self.phonemes, text, self.edits).first().copied()).flatten()
    }
}

pub struct Formulas {
    pub istiadha: Formula,
    pub takbeer: Formula,
    pub tasmee: Formula,
    pub basmalah: Formula,
}

impl Formulas {
    pub fn new(verses: &Verses) -> Option<Self> {
        Some(Self {
            istiadha: Formula::outside(1, "أَعُوذُ بِٱللَّهِ مِنَ ٱلشَّيْطَـٰنِ ٱلرَّجِيمِ", "ءَعُۥۥذُ بِللَااهِ مِنَ ششَيطَاانِ ررَجِۦۦۦۦم", 11),
            takbeer: Formula::outside(2, "اللَّهُ أَكْبَرُ", "ءَللَااهُ ءَكڇبَر", 3),
            tasmee: Formula::outside(3, "سَمِعَ اللَّهُ لِمَنْ حَمِدَهُ", "سَمِعَ للَااهُ لِمَںںں حَمِدَه", 5),
            basmalah: Formula::new(1, 1, verses.get(&(1, 1))?, 8),
        })
    }
}

/// These ayahs hold words close to the takbir or tasmi', so neither is looked for next to them.
pub fn resembles_prayer(surah: i64, ayah: i64) -> bool {
    const AYAHS: [(i64, i64); 25] = [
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
    AYAHS.contains(&(surah, ayah))
}
