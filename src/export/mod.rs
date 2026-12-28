//! The JSON documents of a run (`PipelineResult.export_json`).

pub mod captions;
pub mod minimal;

use crate::audio::vad::Pause;
use crate::math::{r3, round};
use crate::model::{recited_text, Ayah, Intro, Pass, Phoneme, Word};
use serde_json::{json, Value};
use std::fs;

/// File names and their contents.
pub type Documents = Vec<(String, Value)>;

const MINIMAL: &str = "output_min.json";

fn joined(phonemes: &[Phoneme]) -> String {
    phonemes.iter().map(|p| p.phoneme.as_str()).collect()
}

/// `raw_transcription.json`
pub fn raw(duration: f64, phonemes: &[Phoneme], pauses: &[Pause]) -> Value {
    let token = |(i, p): (usize, &Phoneme)| {
        json!({
            "index": i + 1,
            "phoneme": p.phoneme,
            "start": r3(p.start),
            "end": r3(p.end),
            "duration": r3(p.end - p.start),
            "confidence": round(p.confidence, 2),
            "start_frame": p.start_frame,
            "end_frame": p.end_frame,
            "peak_frame": p.peak_frame,
            "peak_timestamp": r3(p.peak_timestamp),
        })
    };
    json!({
        "audio_duration_seconds": r3(duration),
        "total_tokens": phonemes.len(),
        "raw_text": joined(phonemes),
        "pause_intervals": pauses,
        "pause_timestamps": pauses.iter().map(|p| p.cut_point).collect::<Vec<_>>(),
        "phoneme_tokens": phonemes.iter().enumerate().map(token).collect::<Vec<_>>(),
    })
}

/// `ctc_aligned_phonemes.json`
pub fn aligned(duration: f64, phonemes: &[Phoneme]) -> Value {
    let token = |(i, p): (usize, &Phoneme)| {
        json!({
            "index": i + 1,
            "phoneme": p.phoneme,
            "start_seconds": r3(p.start),
            "end_seconds": r3(p.end),
            "duration_seconds": r3(p.end - p.start),
            "confidence": p.confidence,
            "is_recovered": p.is_recovered,
            "start_frame": p.start_frame,
            "end_frame": p.end_frame,
            "raw_start": p.raw_start,
            "raw_end": p.raw_end,
            "held_ms": p.raw_end.map(|end| round((p.end - end).max(0.0) * 1000.0, 1)),
        })
    };
    json!({
        "audio_duration_seconds": r3(duration),
        "total_phonemes": phonemes.len(),
        "raw_text": joined(phonemes),
        "aligned_phonemes": phonemes.iter().enumerate().map(token).collect::<Vec<_>>(),
    })
}

fn segment(number: usize, (start, end): (f64, f64), text: &str, words: &[Word]) -> Value {
    json!({"segment": number, "start": r3(start), "end": r3(end), "transcribed_text": text, "words": words})
}

fn ayah(a: &Ayah) -> Value {
    let pass = |pass: &Pass| {
        let mut doc = segment(pass.sub_segment_number, (pass.start_time, pass.end_time), &pass.text, &pass.words);
        doc["words_range"] = json!(pass.words_range);
        if pass.is_repetition {
            doc["is_repetition"] = json!(true);
        }
        doc
    };
    let mut segments: Vec<Value> = a.sub_segments.iter().map(pass).collect();
    if segments.is_empty() {
        segments.push(segment(1, (a.start_time, a.end_time), &recited_text(&a.words), &a.words));
    }
    let (start, end) = (r3(a.start_time), r3(a.end_time));
    let mut doc =
        json!({"ayah": a.ayah, "start": start, "end": end, "matched_ref": a.matched_ref, "segments": segments});
    if !a.repeated_ranges.is_empty() {
        doc["repeated_ranges"] = json!(a.repeated_ranges);
    }
    if !a.repeated_text.is_empty() {
        doc["repeated_text"] = json!(a.repeated_text);
    }
    doc
}

/// `output.json`: the ayahs, in blocks of one surah.
pub fn output(ayahs: &[Ayah]) -> Value {
    let block = |ayahs: &[Ayah]| {
        let mut doc = json!({"surah": ayahs[0].surah_number, "ayahs": ayahs.iter().map(ayah).collect::<Vec<_>>()});
        let intros: Vec<&Intro> = ayahs.iter().filter_map(|a| a.intro.as_ref()).collect();
        if let [intro] = intros[..] {
            doc["intro"] = json!(intro);
        } else if !intros.is_empty() {
            let mut words: Vec<Word> = intros.iter().flat_map(|i| i.words.clone()).collect();
            words.sort_by(|a, b| a.start.total_cmp(&b.start));
            let start = intros.iter().map(|i| i.start).fold(f64::INFINITY, f64::min);
            let end = intros.iter().map(|i| i.end).fold(0.0, f64::max);
            doc["intro"] = json!(Intro { start, end, transcribed_text: None, words });
        }
        doc
    };
    let surahs: Vec<Value> = ayahs.chunk_by(|a, b| a.surah_number == b.surah_number).map(block).collect();
    json!({"total_surahs": surahs.len(), "surahs": surahs})
}

/// `output.json` and, for Hafs, `output_min.json`.
pub fn outputs(ayahs: &[Ayah], qiraat: &str) -> Documents {
    let mut documents = vec![("output.json".to_string(), output(ayahs))];
    if qiraat.trim().is_empty() || qiraat.trim().eq_ignore_ascii_case("hafs") {
        match minimal::encode(ayahs) {
            Ok(doc) => documents.push((MINIMAL.into(), doc)),
            Err(e) => eprintln!("warning: no {MINIMAL}: {e}"),
        }
    }
    documents
}

/// Writes the documents into a folder. An `output_min.json` of an earlier run does not stay.
pub fn write_all(dir: &str, documents: &Documents) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("{dir}: {e}"))?;
    let _ = fs::remove_file(format!("{dir}/{MINIMAL}"));
    for (name, doc) in documents {
        let text = if name == MINIMAL { doc.to_string() } else { format!("{doc:#}") };
        fs::write(format!("{dir}/{name}"), text).map_err(|e| format!("{dir}/{name}: {e}"))?;
    }
    Ok(())
}
