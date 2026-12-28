//! Renumbers the ayahs for qiraat that divide them differently from Hafs (src/matching/qiraat_mapper.py).

use crate::model::{Ayah, Word};
use serde::{de::DeserializeOwned, Deserialize};
use std::collections::{BTreeMap, HashMap};

const HAFS: &str = "hafs";

/// The mapping file of each rawi. Part of a name finds the first one it contains.
const MAPPINGS: [(&str, &str); 12] = [
    (HAFS, "hafs shubah shuba asim hamza khalaf khallad kisai abu_al_harith duri_kisai ishaq idris khalaf_al_ashir"),
    ("warsh-to-hafs", "warsh"),
    ("qaloon-to-hafs", "qaloon qalun"),
    ("warsh-to-hafs", "nafi"),
    ("madani-first-to-hafs", "ibn_wardan wardan ibn_jammaz jammaz abu_jafar"),
    ("bazzi-to-hafs", "bazzi"),
    ("qunbul-to-hafs", "qunbul"),
    ("bazzi-to-hafs", "ibn_kathir"),
    ("duri-to-hafs", "duri duri_abu_amr"),
    ("susi-to-hafs", "susi"),
    ("duri-to-hafs", "abu_amr ruways rawh yaqub"),
    ("dimashqi-to-hafs", "hisham ibn_dhakwan dhakwan ibn_amir"),
];

const ARABIC: [(&str, &str); 23] = [
    ("حفص", "hafs"),
    ("عاصم", "hafs"),
    ("شعبة", "shubah"),
    ("ورش", "warsh"),
    ("نافع", "warsh"),
    ("قالون", "qaloon"),
    ("قالون عن نافع", "qaloon"),
    ("الدوري", "duri"),
    ("أبو عمرو", "duri"),
    ("السوسي", "susi"),
    ("البزي", "bazzi"),
    ("ابن كثير", "bazzi"),
    ("قنبل", "qunbul"),
    ("قنبل عن ابن كثير", "qunbul"),
    ("هشام", "hisham"),
    ("ابن عامر", "hisham"),
    ("ابن ذكوان", "ibn_dhakwan"),
    ("ابن وردان", "ibn_wardan"),
    ("أبو جعفر", "ibn_wardan"),
    ("ابن جماز", "ibn_jammaz"),
    ("رويس", "ruways"),
    ("يعقوب", "ruways"),
    ("روح", "rawh"),
];

/// The rawi a name in Arabic or English means; Hafs if it is not known.
pub fn rawi(name: &str) -> &'static str {
    let name = name.trim();
    let alias = ARABIC.iter().find(|a| a.0 == name).or_else(|| ARABIC.iter().find(|a| name.contains(a.0)));
    let clean = name.to_lowercase().replace(['-', ' '], "_").replace('\'', "");
    let mut names = MAPPINGS.iter().flat_map(|m| m.1.split(' '));
    let known = names.clone().find(|n| *n == clean).or_else(|| names.find(|n| clean.contains(n)));
    alias.map(|a| a.1).or(known).unwrap_or(HAFS)
}

/// The file in `mappings/` a qiraa needs, if it is not numbered like Hafs.
pub fn mapping(name: &str) -> Option<&'static str> {
    let rawi = rawi(name);
    MAPPINGS.iter().find(|m| m.1.split(' ').any(|n| n == rawi)).map(|m| m.0).filter(|&file| file != HAFS)
}

#[derive(Deserialize)]
struct Mapping {
    surahs: BTreeMap<i64, Ayahs>,
}

#[derive(Deserialize)]
struct Ayahs {
    ayahs: BTreeMap<i64, Source>,
}

/// The ayahs in Hafs that one ayah of the qiraa covers.
#[derive(Deserialize)]
struct Source {
    hafs_ayahs: Option<Vec<i64>>,
    hafs_ayah: Option<i64>,
}

#[derive(Deserialize)]
struct Info {
    verses: Vec<Length>,
}

#[derive(Deserialize)]
struct Length {
    verse: i64,
    num_words: i64,
}

fn parse<T: DeserializeOwned>(json: &str, what: &str) -> Result<T, String> {
    serde_json::from_str(json).map_err(|e| format!("{what}: {e}"))
}

fn range(words: &[Word], surah: i64, ayah: i64) -> String {
    format!("{surah}:{ayah}:{}-{surah}:{ayah}:{}", words[0].number(), words[words.len() - 1].number())
}

/// Numbers the words of an ayah of Al-Fatihah from one.
fn renumber(words: &mut [Word], ayah: i64) -> String {
    words.iter_mut().enumerate().for_each(|(i, word)| word.location = format!("1:{ayah}:{}", i + 1));
    range(words, 1, ayah)
}

/// Gives an ayah another number; its words are counted after the `offset` words before it.
fn renamed(mut a: Ayah, to: i64, offset: i64) -> Ayah {
    let surah = a.surah_number;
    let moved = |word: &Word| format!("{surah}:{to}:{}", word.number() + offset);
    a.ayah = to;
    a.words.iter_mut().for_each(|word| word.location = moved(word));
    a.matched_ref = range(&a.words, surah, to);
    for pass in a.sub_segments.iter_mut().filter(|p| !p.words.is_empty()) {
        for word in pass.words.iter_mut().filter(|w| w.place().is_some_and(|p| p.1 != to)) {
            word.location = moved(word);
        }
        pass.words_range = range(&pass.words, surah, to);
    }
    a
}

/// An ayah that keeps its words but becomes another ayah of Al-Fatihah.
fn whole(mut a: Ayah, to: i64) -> Ayah {
    a.ayah = to;
    a.matched_ref = renumber(&mut a.words, to);
    a.sub_segments.iter_mut().for_each(|pass| pass.words_range = range(&pass.words, 1, to));
    a
}

/// The words of the last ayah of Al-Fatihah that belong to one of the two it is divided into.
fn half(mut a: Ayah, to: i64, keep: impl Fn(&Word) -> bool) -> Option<Ayah> {
    a.words.retain(&keep);
    (a.start_time, a.end_time) = (a.words.first()?.start, a.words.last()?.end);
    a.ayah = to;
    a.matched_ref = renumber(&mut a.words, to);
    for pass in &mut a.sub_segments {
        pass.words.retain(&keep);
        if !pass.words.is_empty() {
            pass.words_range = renumber(&mut pass.words, to);
        }
    }
    Some(a)
}

/// Al-Fatihah without the basmalah as an ayah, and with the last ayah in two.
fn fatihah(a: Ayah) -> Vec<Ayah> {
    let second = |word: &Word| word.number() > 4;
    match a.ayah {
        1 => vec![whole(a, 0)],
        2..=6 => vec![renamed(a.clone(), a.ayah - 1, 0)],
        7 if a.words.len() <= 4 => vec![renamed(a, 6, 0)],
        7 if a.words.iter().all(second) => vec![whole(a, 7)],
        7 => half(a.clone(), 6, |w| !second(w)).into_iter().chain(half(a, 7, second)).collect(),
        _ => vec![a],
    }
}

/// How one qiraa numbers the ayahs of Hafs.
pub struct Numbering {
    divides_fatihah: bool,
    /// The ayah and the words before it in that ayah, for each ayah of Hafs.
    places: HashMap<(i64, i64), (i64, i64)>,
}

impl Numbering {
    /// Takes the name `mapping` returned, that file and `surah_info.json`.
    pub fn new(file: &str, mapping: &str, surah_info: &str) -> Result<Self, String> {
        let mapping: Mapping = parse(mapping, file)?;
        let info: BTreeMap<i64, Info> = parse(surah_info, "surah_info.json")?;
        let mut places = HashMap::new();
        for (surah, ayahs) in &mapping.surahs {
            let lengths: HashMap<i64, i64> =
                info.get(surah).iter().flat_map(|i| &i.verses).map(|v| (v.verse, v.num_words)).collect();
            for (&to, source) in &ayahs.ayahs {
                let mut offset = 0;
                let one = || source.hafs_ayah.into_iter().collect();
                for from in source.hafs_ayahs.clone().unwrap_or_else(one) {
                    places.entry((*surah, from)).or_insert((to, offset));
                    offset += lengths.get(&from).unwrap_or(&0);
                }
            }
        }
        let divides_fatihah = ["warsh", "qaloon", "madani", "duri", "susi"].iter().any(|name| file.starts_with(name));
        Ok(Self { divides_fatihah, places })
    }

    pub fn apply(&self, ayahs: Vec<Ayah>) -> Vec<Ayah> {
        let place = |a: Ayah| match self.places.get(&(a.surah_number, a.ayah)) {
            _ if a.surah_number == 1 && self.divides_fatihah => fatihah(a),
            Some(&(to, offset)) => vec![renamed(a, to, offset)],
            None => vec![renamed(a.clone(), a.ayah, 0)],
        };
        let mut out: Vec<Ayah> = Vec::new();
        for a in ayahs.into_iter().flat_map(place) {
            match out.last_mut() {
                Some(last) if (last.surah_number, last.ayah) == (a.surah_number, a.ayah) => {
                    last.end_time = last.end_time.max(a.end_time);
                    last.words.extend(a.words);
                    last.sub_segments.extend(a.sub_segments);
                    last.matched_ref = range(&last.words, a.surah_number, a.ayah);
                }
                _ => out.push(a),
            }
        }
        out.iter_mut().enumerate().for_each(|(i, a)| a.segment_number = i + 1);
        out
    }
}
