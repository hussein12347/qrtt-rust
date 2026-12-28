//! Everything recited as captions in time order, for video and web players.

use crate::math::{r3, round};
use crate::model::{Ayah, Sound, Word};
use serde::Serialize;

#[derive(Serialize)]
struct CaptionWord<'a> {
    word: &'a str,
    location: &'a str,
    /// Counted from the start of the caption.
    start: f64,
    end: f64,
    phonemes: &'a [Sound],
    #[serde(skip_serializing_if = "Option::is_none")]
    score: Option<f64>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    is_repetition: bool,
}

#[derive(Serialize)]
pub struct Caption<'a> {
    segment: usize,
    time_from: f64,
    time_to: f64,
    ref_from: &'a str,
    ref_to: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    special_type: Option<&'a str>,
    matched_text: String,
    confidence: f64,
    error: Option<String>,
    has_missing_words: bool,
    potentially_undersegmented: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    is_repetition: bool,
    words: Vec<CaptionWord<'a>>,
}

/// One caption; `special` names a formula recited outside the ayahs.
fn caption<'a>(words: &'a [Word], special: Option<&'a str>, is_repetition: bool) -> Caption<'a> {
    let (first, last) = (&words[0], &words[words.len() - 1]);
    let length = r3(last.end - first.start).max(0.0);
    let word = |w: &'a Word| CaptionWord {
        word: &w.word,
        location: &w.location,
        start: r3(w.start - first.start).max(0.0),
        end: r3(w.end - first.start).max(0.0).min(length),
        phonemes: &w.phonemes,
        score: special.is_none().then(|| round(w.score, 2)),
        is_repetition: special.is_none() && w.is_repetition,
    };
    let score = r3(words.iter().map(|w| w.score).sum::<f64>() / words.len() as f64);
    Caption {
        segment: 0,
        time_from: first.start,
        time_to: last.end,
        ref_from: special.unwrap_or(&first.location),
        ref_to: special.unwrap_or(&last.location),
        special_type: special,
        matched_text: words.iter().map(|w| w.word.as_str()).collect::<Vec<_>>().join(" "),
        confidence: if special.is_some() { 1.0 } else { score },
        error: None,
        has_missing_words: false,
        potentially_undersegmented: false,
        is_repetition,
        words: words.iter().map(word).collect(),
    }
}

fn formula(word: &Word) -> &'static str {
    match word.place() {
        Some((0, 1, _)) => "Isti'adha",
        Some((0, 2, _)) => "Takbeer",
        Some((0, 3, _)) => "Tasmee",
        _ => "Basmala",
    }
}

pub fn captions(ayahs: &[Ayah]) -> Vec<Caption<'_>> {
    let mut captions = Vec::new();
    for intro in ayahs.iter().filter_map(|a| a.intro.as_ref()) {
        let formulas = intro.words.chunk_by(|a, b| formula(a) == formula(b));
        captions.extend(formulas.map(|words| caption(words, Some(formula(&words[0])), false)));
    }
    for ayah in ayahs {
        if ayah.sub_segments.is_empty() {
            captions.push(caption(&ayah.words, None, false));
        }
        let passes = ayah.sub_segments.iter().filter(|p| !p.words.is_empty());
        captions.extend(passes.map(|p| caption(&p.words, None, p.is_repetition)));
    }
    captions.retain(|c| c.time_to > c.time_from);
    captions.sort_by(|a, b| a.time_from.total_cmp(&b.time_from));

    for i in 0..captions.len() {
        let next = captions.get(i + 1).map(|c| c.time_from);
        let caption = &mut captions[i];
        caption.segment = i + 1;
        if let Some(next) = next.filter(|&next| next < caption.time_to) {
            // Cut where the next one starts, with the words back to back.
            caption.time_to = next;
            let mut end = r3(next - caption.time_from).max(0.0);
            let mut from: f64 = 0.0;
            for word in &mut caption.words {
                from = from.max(word.start.min(end));
                word.start = from;
            }
            for word in caption.words.iter_mut().rev() {
                word.end = end;
                end = word.start;
            }
        }
    }
    captions
}
