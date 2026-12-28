//! The data that moves through the pipeline (src/models.py). The serialized names are Python's.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Length of one CTC frame in seconds.
pub const FRAME: f64 = 0.04;
/// How far the encoder looks ahead, in frames and in seconds.
pub const LOOKAHEAD: f64 = 6.375;
pub const LOOKAHEAD_S: f64 = LOOKAHEAD * FRAME;
pub const BLANK: usize = 250;

pub type Tokens = HashMap<String, usize>;

/// The CTC model's log-probabilities, one row per frame.
#[derive(Clone, Default)]
pub struct LogProbs {
    pub data: Vec<f32>,
    pub vocab: usize,
}

impl LogProbs {
    pub fn frames(&self) -> usize {
        self.data.len().checked_div(self.vocab).unwrap_or(0)
    }

    pub fn row(&self, frame: usize) -> &[f32] {
        &self.data[frame * self.vocab..(frame + 1) * self.vocab]
    }

    pub fn at(&self, frame: usize, token: usize) -> f64 {
        self.data[frame * self.vocab + token] as f64
    }

    /// The most likely token other than blank, and its log-probability.
    pub fn top(&self, frame: usize) -> (usize, f64) {
        let mut best = (0, f64::NEG_INFINITY);
        for (token, &v) in self.row(frame).iter().enumerate() {
            if token != BLANK && v as f64 > best.1 {
                best = (token, v as f64);
            }
        }
        best
    }
}

/// One recited sound on the timeline of the recording.
#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Phoneme {
    pub phoneme: String,
    pub start: f64,
    pub end: f64,
    pub confidence: f64,
    pub is_recovered: bool,
    pub start_frame: i64,
    pub end_frame: i64,
    pub peak_frame: i64,
    pub peak_timestamp: f64,
    pub raw_start: Option<f64>,
    pub raw_end: Option<f64>,
    pub baseline_start: Option<f64>,
    pub baseline_end: Option<f64>,
}

/// The phonemes heard so far and the log-probabilities they came from.
pub struct Timeline {
    pub phonemes: Vec<Phoneme>,
    pub logprobs: LogProbs,
}

fn is_false(b: &bool) -> bool {
    !b
}

/// A phoneme inside a matched word, as `output.json` shows it.
#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Sound {
    pub phoneme: String,
    pub start: f64,
    pub end: f64,
    #[serde(skip_serializing_if = "is_false")]
    pub is_recovered: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_timestamp: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_frame: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_frame: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_frame: Option<i64>,
}

impl Sound {
    pub fn peak(&self) -> f64 {
        self.peak_timestamp.unwrap_or(self.end)
    }
}

impl From<&Phoneme> for Sound {
    fn from(p: &Phoneme) -> Self {
        Sound {
            phoneme: p.phoneme.clone(),
            start: p.start,
            end: p.end,
            is_recovered: p.is_recovered,
            peak_timestamp: Some(p.peak_timestamp),
            peak_frame: Some(p.peak_frame),
            ..Default::default()
        }
    }
}

#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Word {
    pub word: String,
    /// `surah:ayah:word`
    pub location: String,
    /// The phonemes the mushaf expects.
    #[serde(rename = "ref")]
    pub expected: String,
    pub start: f64,
    pub end: f64,
    pub score: f64,
    pub phonemes: Vec<Sound>,
    /// `(character index, start, end)`; `None` when letter timings are off.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub letters: Option<Vec<(usize, f64, f64)>>,
    #[serde(skip_serializing_if = "is_false")]
    pub is_repetition: bool,
}

impl Word {
    /// The recited phonemes as one string.
    pub fn recited(&self) -> String {
        self.phonemes.iter().map(|p| p.phoneme.as_str()).collect()
    }

    pub fn first(&self) -> &Sound {
        &self.phonemes[0]
    }

    pub fn last(&self) -> &Sound {
        &self.phonemes[self.phonemes.len() - 1]
    }

    /// `(surah, ayah, word)` of the location.
    pub fn place(&self) -> Option<(i64, i64, i64)> {
        let mut parts = self.location.split(':').map(|p| p.parse().ok());
        let place = (parts.next()??, parts.next()??, parts.next()??);
        parts.next().is_none().then_some(place)
    }

    /// The last part of the location.
    pub fn number(&self) -> i64 {
        self.place().map_or(1, |p| p.2)
    }
}

/// The phonemes of the words, one group per word.
pub fn recited_text(words: &[Word]) -> String {
    words.iter().map(Word::recited).filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" ")
}

/// One pass over an ayah: the reciter may go back and repeat part of it.
#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Pass {
    pub sub_segment_number: usize,
    pub start_time: f64,
    pub end_time: f64,
    pub text: String,
    pub words_range: String,
    pub is_repetition: bool,
    pub words: Vec<Word>,
}

/// What is recited before the first ayah: isti'adhah, basmalah, takbir.
#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Intro {
    pub start: f64,
    pub end: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transcribed_text: Option<String>,
    pub words: Vec<Word>,
}

#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Ayah {
    pub segment_number: usize,
    pub surah_number: i64,
    pub ayah: i64,
    pub start_time: f64,
    pub end_time: f64,
    pub matched_ref: String,
    pub words: Vec<Word>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub repeated_ranges: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub repeated_text: Vec<String>,
    /// Empty unless something was repeated.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub sub_segments: Vec<Pass>,
    pub intro: Option<Intro>,
}
