//! Runs one phase of the pipeline on saved inputs, for compare.py.

use qrtt_vad::align::{self, DEFAULT_BLANK_PENALTY};
use qrtt_vad::audio::{self, spectrum, vad};
use qrtt_vad::listen::{ctc, models, recovery};
use qrtt_vad::matching::Matcher;
use qrtt_vad::model::{Ayah, LogProbs, Phoneme, Timeline, Tokens};
use qrtt_vad::{export, letters};
use serde::{de::DeserializeOwned, Serialize};
use serde_json::{json, Value};
use std::fs;

fn floats(path: &str) -> Vec<f32> {
    audio::pcm_from_le_bytes(&fs::read(path).unwrap())
}

fn save_floats(path: &str, data: &[f32]) {
    fs::write(path, data.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
}

/// Python writes empty lists as null.
fn drop_nulls(value: &mut Value) {
    match value {
        Value::Array(items) => items.iter_mut().for_each(drop_nulls),
        Value::Object(fields) => {
            fields.retain(|_, v| !v.is_null());
            fields.values_mut().for_each(drop_nulls);
        }
        _ => {}
    }
}

fn load<T: DeserializeOwned>(path: &str) -> T {
    let mut doc = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    drop_nulls(&mut doc);
    serde_json::from_value(doc).unwrap()
}

fn save(path: &str, doc: &impl Serialize) {
    fs::write(path, serde_json::to_string_pretty(doc).unwrap()).unwrap();
}

fn tokens(path: &str) -> Tokens {
    ctc::token_ids(&ctc::parse_tokens(&fs::read_to_string(path).unwrap()))
}

fn matcher(data: &str) -> Matcher {
    let text = |name: &str| fs::read_to_string(format!("{data}/{name}")).unwrap();
    let index = fs::read(format!("{data}/ph_index.npy")).unwrap();
    Matcher::new(&text("ordered_quran_phonemes.json"), &text("ref_norm_ph.txt"), &index).unwrap()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args[..] {
        ["phase1", file, out] => save_floats(out, &audio::load_audio_file(file).unwrap()),
        ["phase2", pcm, model, out] => {
            let pcm = floats(pcm);
            let f = vad::features(&pcm);
            let probs = models::Silero::new(model, 1).unwrap().speech_probs(&f).unwrap();
            let (segments, pauses) = vad::segment(&pcm, &f, &probs).unwrap();
            save(out, &json!({"segments": segments, "pauses": pauses}));
        }
        ["fbank", pcm, out] => save_floats(out, &spectrum::fbank(&floats(pcm))),
        ["phase3", pcm, segments, model, tokens, out, out_logprobs] => {
            let (pcm, segments) = (floats(pcm), load::<Vec<vad::Segment>>(segments));
            let duration = pcm.len() as f64 / audio::SAMPLE_RATE;
            let names = ctc::parse_tokens(&fs::read_to_string(tokens).unwrap());
            let mut model = models::Zipformer::new(model, 1).unwrap();
            let mut hear = |feats: &[f32]| ctc::decode(model.run(feats).unwrap(), &names);
            let fbank = spectrum::fbank(&pcm);
            let heard: Vec<_> = segments.iter().map(|s| hear(s.frames(&fbank))).collect();
            let mut timeline = ctc::assemble(duration, &segments, &heard);
            let raw = timeline.phonemes.clone();
            let (scanned, mut gaps) = recovery::find_gaps(&pcm, duration, &raw);
            gaps.iter_mut().for_each(|gap| gap.heard = hear(&gap.feats));
            recovery::merge(scanned, &gaps, &mut timeline);
            save_floats(out_logprobs, &timeline.logprobs.data);
            save(out, &json!({"raw_phonemes": raw, "recovered_phonemes": timeline.phonemes}));
        }
        ["phase4", pcm, pauses, phonemes, logprobs, vocab, names, out] => {
            let pcm = floats(pcm);
            let logprobs = LogProbs { data: floats(logprobs), vocab: vocab.parse().unwrap() };
            let timeline = Timeline { phonemes: load(phonemes), logprobs };
            let (signal, pauses) = (audio::Signal::new(&pcm), load::<Vec<vad::Pause>>(pauses));
            save(out, &align::align(&timeline, &tokens(names), &signal, &pauses, DEFAULT_BLANK_PENALTY));
        }
        ["phase5", pcm, aligned, logprobs, vocab, data, names, out] => {
            let pcm = floats(pcm);
            let logprobs = LogProbs { data: floats(logprobs), vocab: vocab.parse().unwrap() };
            let aligned: Vec<Phoneme> = load(aligned);
            save(out, &matcher(data).match_ayahs(&aligned, &logprobs, &tokens(names), &audio::Signal::new(&pcm)));
        }
        ["phase6", ayahs, out] => export::write_all(out, &export::outputs(&load::<Vec<Ayah>>(ayahs), "hafs")).unwrap(),
        ["phase7", ayahs, data, out] => {
            let mut ayahs: Vec<Ayah> = load(ayahs);
            letters::time_letters(&mut ayahs, &matcher(data).verses);
            save(out, &ayahs);
        }
        _ => panic!("unknown phase or wrong arguments: {args:?}"),
    }
}
