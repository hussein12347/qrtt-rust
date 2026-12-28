//! Indexed Quran reference data (mirrors matching/reference.py).

use std::collections::HashMap;
use std::fs;

#[derive(Clone, Debug)]
pub struct RefWord {
    pub global_index: usize,
    pub surah: i32,
    pub ayah: i32,
    pub word_in_ayah: usize,
    pub uthmani: String,
    pub phoneme: String,
    pub location: String,
}

pub struct SurahReferenceData {
    pub surah: i32,
    pub words: Vec<RefWord>,
    pub ayah_to_words: HashMap<i32, Vec<usize>>,
    pub ayah_start_word_index: HashMap<i32, usize>,
    pub num_words: usize,
    pub word_boundaries: Vec<usize>,
    pub full_phonemes: String,
    pub flat_phone_to_word: Vec<i32>,
}

fn is_digits(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_digit())
}

impl SurahReferenceData {
    pub fn new(surah: i32, verses: &serde_json::Map<String, serde_json::Value>) -> Self {
        let prefix = format!("{surah}:");
        let mut ayah_numbers: Vec<i32> = Vec::new();
        for k in verses.keys() {
            if let Some(suffix) = k.strip_prefix(&prefix) {
                if is_digits(suffix) {
                    ayah_numbers.push(suffix.parse::<i32>().unwrap());
                }
            }
        }
        ayah_numbers.sort();

        let mut words: Vec<RefWord> = Vec::new();
        let mut ayah_to_words: HashMap<i32, Vec<usize>> = HashMap::new();
        let mut ayah_start_word_index: HashMap<i32, usize> = HashMap::new();

        for a in ayah_numbers {
            let key = format!("{surah}:{a}");
            let v_data = match verses.get(&key) {
                Some(v) => v,
                None => continue,
            };
            let ayah_text = v_data
                .get("aya_text")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            let ph_words: Vec<String> = v_data
                .get("aya_phonemes_list")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .map(|x| match x.as_str() {
                            Some(s) => s.to_string(),
                            None => x.to_string().trim_matches('"').to_string(),
                        })
                        .collect()
                })
                .unwrap_or_default();
            let text_words: Vec<&str> = ayah_text.split_whitespace().collect();

            if !ph_words.is_empty() {
                ayah_start_word_index.insert(a, words.len());
                for (i, ph_w) in ph_words.iter().enumerate() {
                    let txt = if i < text_words.len() {
                        text_words[i].to_string()
                    } else {
                        ph_w.clone()
                    };
                    let w = RefWord {
                        global_index: words.len(),
                        surah,
                        ayah: a,
                        word_in_ayah: i + 1,
                        uthmani: txt,
                        phoneme: ph_w.clone(),
                        location: format!("{surah}:{a}:{}", i + 1),
                    };
                    ayah_to_words.entry(a).or_default().push(words.len());
                    words.push(w);
                }
            }
        }

        let num_words = words.len();
        let mut word_boundaries = Vec::with_capacity(num_words + 1);
        word_boundaries.push(0usize);
        for w in &words {
            let prev = *word_boundaries.last().unwrap();
            word_boundaries.push(prev + w.phoneme.chars().count());
        }
        let full_phonemes: String = words.iter().map(|w| w.phoneme.as_str()).collect();
        let total = full_phonemes.chars().count();
        let mut flat_phone_to_word = vec![0i32; total];
        for (w_idx, _w) in words.iter().enumerate() {
            let s = word_boundaries[w_idx];
            let e = word_boundaries[w_idx + 1];
            for slot in flat_phone_to_word.iter_mut().take(e).skip(s) {
                *slot = w_idx as i32;
            }
        }

        SurahReferenceData {
            surah,
            words,
            ayah_to_words,
            ayah_start_word_index,
            num_words,
            word_boundaries,
            full_phonemes,
            flat_phone_to_word,
        }
    }
}

pub fn load_verses_from_str(txt: &str) -> Result<serde_json::Map<String, serde_json::Value>, String> {
    let v: serde_json::Value = serde_json::from_str(txt).map_err(|e| format!("verses json: {e}"))?;
    Ok(match v.get("verses") {
        Some(serde_json::Value::Object(m)) => m.clone(),
        _ => v.as_object().cloned().unwrap_or_default(),
    })
}

pub fn load_verses(path: &str) -> serde_json::Map<String, serde_json::Value> {
    let txt = fs::read_to_string(path).unwrap();
    load_verses_from_str(&txt).unwrap()
}
