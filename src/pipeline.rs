//! Pipeline orchestration (mirrors src/__init__.py).
//!
//! audio -> VAD -> fbank -> streaming CTC -> timeline -> speech recovery -> CTC alignment
//! -> word matching -> qiraat mapping -> letter timings -> JSON artifacts.
//!
//! The stage functions at the top are shared by every front end (CLI, C ABI, wasm and the
//! phase tester). `Engine` adds the native ONNX Runtime sessions on top of them.

use std::collections::HashMap;

use serde_json::{json, Map, Value};

use crate::aligner::ctc_aligner;
use crate::config::{Assembly, BLANK_ID, FRAME_STEP, LOOKAHEAD_FRAMES};
use crate::matching;
use crate::matching::detector::{PhoneticSearch, SurahDetector};
use crate::matching::matcher::{HeldMap, MatchConfig, Tok};
use crate::matching::reference::{load_verses_from_str, SurahReferenceData};
use crate::np;
use crate::transcriber::NUM_BINS;
use crate::vad::{Pause, Segment};

pub const DEFAULT_BLANK_PENALTY: f32 = 4.0;

/// The Quran text and phoneme index the matcher works against.
pub struct Reference {
    pub verses: Map<String, Value>,
    detector: SurahDetector,
    al_fatihah: SurahReferenceData,
}

impl Reference {
    pub fn new(verses_json: &str, ref_norm: &str, ph_index_npy: &[u8]) -> Result<Self, String> {
        let verses = load_verses_from_str(verses_json)?;
        let mut search = PhoneticSearch::new();
        search
            .load_from_bytes(ref_norm, ph_index_npy)
            .map_err(|e| format!("phonetic index: {e}"))?;
        let al_fatihah = SurahReferenceData::new(1, &verses);
        Ok(Self { verses, detector: SurahDetector::new(search), al_fatihah })
    }

    pub fn load(data_dir: &str) -> Result<Self, String> {
        let read = |name: &str| {
            let path = format!("{data_dir}/{name}");
            std::fs::read(&path).map_err(|e| format!("{path}: {e}"))
        };
        let text = |name: &str| String::from_utf8(read(name)?).map_err(|e| format!("{name}: {e}"));
        Self::new(&text("ordered_quran_phonemes.json")?, &text("ref_norm_ph.txt")?, &read("ph_index.npy")?)
    }
}

/// The fbank frames of one VAD segment.
pub fn segment_features<'a>(fbank: &'a [f32], seg: &Segment) -> &'a [f32] {
    let (start, end) = segment_frames(fbank, seg);
    &fbank[start * NUM_BINS..end * NUM_BINS]
}

/// Frame range of one VAD segment, `round()` being Python's (ties to even).
pub fn segment_frames(fbank: &[f32], seg: &Segment) -> (usize, usize) {
    let total = fbank.len() / NUM_BINS;
    let frame = |t: f64| ((t * 100.0).round_ties_even().max(0.0) as usize).min(total);
    let start = frame(seg.padded_start);
    (start, frame(seg.padded_end).max(start))
}

/// CTC forced alignment of the (recovered) phoneme timeline.
pub fn align(
    asm: &Assembly,
    token2id: &HashMap<String, i32>,
    audio: &[f32],
    pauses: &[Pause],
    duration: f64,
    blank_penalty: f32,
) -> Vec<Value> {
    let blank = BLANK_ID as i32;
    let names: Vec<String> = asm.phonemes.iter().map(|p| p.phoneme.clone()).collect();
    let token_ids: Vec<i32> = names.iter().map(|n| *token2id.get(n).unwrap_or(&blank)).collect();
    let peaks: Vec<i32> = asm.phonemes.iter().map(|p| p.peak_frame as i32).collect();
    let pauses: Vec<(f64, f64)> = pauses.iter().map(|p| (p.start, p.end)).collect();
    let core = ctc_aligner::align_core(
        &asm.logprobs,
        asm.vocab,
        asm.total_frames,
        &token_ids,
        blank,
        blank_penalty,
        &peaks,
    );
    let mut tokens = ctc_aligner::run_pipeline(
        &core.raw_starts,
        &core.raw_ends,
        &core.peak_frames,
        &core.peak_conf,
        &names,
        audio,
        &pauses,
        asm.total_frames,
        &asm.logprobs,
        asm.vocab,
        &token_ids,
        token2id,
        blank,
        LOOKAHEAD_FRAMES,
        FRAME_STEP,
        duration,
    );
    for (t, p) in tokens.iter_mut().zip(&asm.phonemes) {
        t["raw_start"] = json!(np::round_dec(p.start, 3));
        t["raw_end"] = json!(np::round_dec(p.end, 3));
        t["is_recovered"] = json!(p.is_recovered);
    }
    tokens
}

/// Matches the aligned phonemes against the mushaf: surah detection, ayahs, words.
pub fn match_words(
    tokens: &[Value],
    audio: &[f32],
    logprobs: &[f32],
    vocab: usize,
    token2id: &HashMap<String, i32>,
    reference: &Reference,
) -> Vec<Value> {
    let mut held_starts = HeldMap::new();
    let mut held_ends = HeldMap::new();
    let mut toks: Vec<Tok> = Vec::with_capacity(tokens.len());
    for t in tokens {
        let peak_frame = t["peak_frame"].as_i64();
        let phoneme = t["phoneme"].as_str().unwrap_or_default().to_string();
        if let Some(b) = t["baseline_start"].as_f64() {
            held_starts.insert((peak_frame, phoneme.clone()), b);
        }
        if let Some(b) = t["baseline_end"].as_f64() {
            held_ends.insert((peak_frame, phoneme.clone()), b);
        }
        toks.push(Tok {
            phoneme,
            start: t["start"].as_f64().unwrap_or(0.0),
            end: t["end"].as_f64().unwrap_or(0.0),
            confidence: t["confidence"].as_f64().unwrap_or(0.0),
            peak_frame,
            peak_timestamp: t["peak_timestamp"].as_f64(),
            raw_start: t["raw_start"].as_f64(),
            raw_end: t["raw_end"].as_f64(),
            is_recovered: t["is_recovered"].as_bool().unwrap_or(false),
        });
    }
    matching::pipeline::match_segments(
        &toks,
        audio,
        &held_starts,
        &held_ends,
        &reference.verses,
        &reference.detector,
        &reference.al_fatihah,
        &MatchConfig::default(),
        logprobs,
        vocab,
        token2id,
        BLANK_ID as i32,
        LOOKAHEAD_FRAMES,
    )
}

#[cfg(feature = "native")]
pub use native::*;

#[cfg(feature = "native")]
mod native {
    use super::*;
    use crate::{config, dephonemizer, export, transcriber, vad};
    use std::time::Instant;

    #[derive(Clone)]
    pub struct Config {
        pub data_dir: String,
        pub vad_model: String,
        pub ctc_model: String,
        pub tokens: String,
        pub blank_penalty: f32,
        pub qiraat: String,
        pub letters: bool,
        /// ONNX Runtime threads for the CTC model.
        pub threads: usize,
    }

    impl Config {
        /// The standard layout: everything under one data folder.
        pub fn new(data_dir: &str) -> Self {
            Self {
                data_dir: data_dir.to_string(),
                vad_model: format!("{data_dir}/onnx/silero_vad_half.onnx"),
                ctc_model: format!("{data_dir}/onnx/zipformer_p_arabic_v3.int8.onnx"),
                tokens: format!("{data_dir}/onnx/tokens.txt"),
                blank_penalty: DEFAULT_BLANK_PENALTY,
                qiraat: String::from("hafs"),
                letters: true,
                threads: 2,
            }
        }

        /// Changes one setting by name, as the CLI flags and `qrtt_engine_set` do.
        pub fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
            let bad = || format!("bad value for {key}: {value}");
            match key {
                "model" => self.vad_model = value.to_string(),
                "zip_model" => self.ctc_model = value.to_string(),
                "tokens" => self.tokens = value.to_string(),
                "qiraat" => self.qiraat = value.to_string(),
                "letters" => self.letters = value == "1" || value.eq_ignore_ascii_case("true"),
                "blank_penalty" => self.blank_penalty = value.parse().map_err(|_| bad())?,
                "threads" => self.threads = value.parse().ok().filter(|&n| n > 0).ok_or_else(bad)?,
                _ => return Err(format!("unknown setting: {key}")),
            }
            Ok(())
        }
    }

    /// The ORT environment is process-wide and can only be created once.
    pub fn ort_env() -> Result<&'static ort::environment::Environment, String> {
        static ENV: std::sync::OnceLock<ort::environment::Environment> = std::sync::OnceLock::new();
        if let Some(e) = ENV.get() {
            return Ok(e);
        }
        let e = ort::environment::init().build().map_err(|x| format!("ort env: {x}"))?;
        Ok(ENV.get_or_init(|| e))
    }

    /// Loaded models and reference data. Create once, run on as many recordings as needed.
    pub struct Engine {
        pub cfg: Config,
        silero: vad::Silero,
        ctc: transcriber::Ctc,
        token2id: HashMap<String, i32>,
        reference: Reference,
    }

    impl Engine {
        pub fn load(cfg: Config) -> Result<Self, String> {
            let env = ort_env()?;
            let vad_threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(4);
            let silero = vad::Silero::new(&cfg.vad_model, vad_threads, env).map_err(|e| format!("vad model: {e}"))?;
            let ctc = transcriber::Ctc::new(&cfg.ctc_model, &cfg.tokens, cfg.threads.max(1), env)
                .map_err(|e| format!("ctc model: {e}"))?;
            let token2id = transcriber::token_to_id(&ctc.id2token);
            let reference = Reference::load(&cfg.data_dir)?;
            Ok(Self { cfg, silero, ctc, token2id, reference })
        }

        /// Runs the pipeline on 16 kHz mono f32 samples and returns the artifacts as
        /// `(file name, document)` pairs. `progress` receives the same JSON events that
        /// `run.py --progress` prints.
        pub fn run(
            &mut self,
            audio: &[f32],
            progress: &mut dyn FnMut(Value),
        ) -> Result<Vec<(String, Value)>, String> {
            let dur = audio.len() as f64 / vad::SR as f64;
            let secs = |t: Instant, nd: usize| np::round_dec(t.elapsed().as_secs_f64(), nd);

            let t = Instant::now();
            let features = vad::features(audio);
            let probs = vad::speech_probs(&features, &mut self.silero).map_err(|e| format!("vad: {e}"))?;
            let speech = vad::segment(audio, &features, &probs)?;
            drop(features);
            progress(json!({"stage": "vad", "elapsed": secs(t, 2)}));

            let fbank = transcriber::compute(audio);
            let t = Instant::now();
            let mut last = t;
            let mut results = Vec::with_capacity(speech.segments.len());
            for (i, seg) in speech.segments.iter().enumerate() {
                let r = self.ctc.transcribe(segment_features(&fbank, seg)).map_err(|e| format!("ctc: {e}"))?;
                results.push(r);
                let done = i + 1 == speech.segments.len();
                if done || last.elapsed().as_secs_f64() >= 0.25 {
                    last = Instant::now();
                    let elapsed = t.elapsed().as_secs_f64().max(0.001);
                    progress(json!({
                        "stage": "transcribing",
                        "percent": np::round_dec((i + 1) as f64 / speech.segments.len() as f64 * 100.0, 1),
                        "elapsed": np::round_dec(elapsed, 1),
                        "speed_x": np::round_dec(seg.padded_end / elapsed, 1),
                    }));
                }
            }
            drop(fbank);
            let mut asm = config::assemble(dur, &speech.segments, &results);
            drop(results);
            let raw_phonemes = asm.phonemes.clone();

            let t = Instant::now();
            let recovery = recover(audio, dur, &mut asm, &mut self.ctc)?;
            let recovery_s = t.elapsed().as_secs_f64();

            progress(json!({"stage": "aligning", "percent": 0.0, "message": "Aligning word timings (CTC)..."}));
            let t = Instant::now();
            let tokens = align(&asm, &self.token2id, audio, &speech.pauses, dur, self.cfg.blank_penalty);
            progress(json!({"stage": "aligning", "percent": 100.0, "elapsed": secs(t, 2)}));

            progress(json!({"stage": "matching", "percent": 0.0, "message": "Matching verses"}));
            let t = Instant::now();
            let segs = match_words(&tokens, audio, &asm.logprobs, asm.vocab, &self.token2id, &self.reference);
            progress(json!({"stage": "matching", "percent": 100.0, "elapsed": secs(t, 2)}));

            let mut segs = matching::qiraat::apply(&segs, &self.cfg.qiraat, &self.cfg.data_dir)
                .map_err(|e| format!("qiraat: {e}"))?;
            if self.cfg.letters {
                dephonemizer::populate_letter_timings(&mut segs, &self.reference.verses);
            }
            export::build_all(
                dur,
                &raw_phonemes,
                &speech.pauses,
                &recovery,
                recovery_s,
                &tokens,
                &segs,
                &self.cfg.qiraat,
                &self.reference.verses,
            )
        }
    }

    /// Second transcription pass over untranscribed stretches of speech.
    pub fn recover(
        audio: &[f32],
        dur: f64,
        asm: &mut Assembly,
        ctc: &mut transcriber::Ctc,
    ) -> Result<transcriber::RecoveryOut, String> {
        let mut scan = transcriber::scan_gaps(audio, dur, &asm.phonemes);
        for gap in &mut scan.gaps {
            gap.result = Some(ctc.transcribe(&gap.feats).map_err(|e| format!("recovery: {e}"))?);
        }
        Ok(transcriber::apply_gaps(&scan, asm))
    }
}
