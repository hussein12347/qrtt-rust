//! The whole pipeline on ONNX Runtime (src/__init__.py): samples in, JSON documents out.

use crate::align::{align, DEFAULT_BLANK_PENALTY};
use crate::audio::{spectrum::fbank, vad, Signal, SAMPLE_RATE};
use crate::export::{self, Documents};
use crate::letters::time_letters;
use crate::listen::{ctc, models, recovery};
use crate::matching::{qiraat, Matcher};
use crate::math::{r3, round};
use crate::model::Tokens;
use serde_json::{json, Value};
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
            data_dir: data_dir.into(),
            vad_model: format!("{data_dir}/onnx/silero_vad_half.onnx"),
            ctc_model: format!("{data_dir}/onnx/zipformer_p_arabic_v3.int8.onnx"),
            tokens: format!("{data_dir}/onnx/tokens.txt"),
            blank_penalty: DEFAULT_BLANK_PENALTY,
            qiraat: "hafs".into(),
            letters: true,
            threads: 2,
        }
    }

    /// Changes one setting by name, as the CLI flags and `qrtt_engine_set` do.
    pub fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        let bad = || format!("bad value for {key}: {value}");
        match key {
            "model" => self.vad_model = value.into(),
            "zip_model" => self.ctc_model = value.into(),
            "tokens" => self.tokens = value.into(),
            "qiraat" => self.qiraat = value.into(),
            "letters" => self.letters = value == "1" || value.eq_ignore_ascii_case("true"),
            "blank_penalty" => self.blank_penalty = value.parse().map_err(|_| bad())?,
            "threads" => self.threads = value.parse().ok().filter(|&n| n > 0).ok_or_else(bad)?,
            _ => return Err(format!("unknown setting: {key}")),
        }
        Ok(())
    }
}

fn text(path: &str) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))
}

/// Loaded models and reference data. Create once, run on as many recordings as needed.
pub struct Engine {
    pub config: Config,
    silero: models::Silero,
    zipformer: models::Zipformer,
    names: Vec<String>,
    tokens: Tokens,
    matcher: Matcher,
}

impl Engine {
    pub fn load(config: Config) -> Result<Self, String> {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(4);
        let names = ctc::parse_tokens(&text(&config.tokens)?);
        let file = |name: &str| format!("{}/{name}", config.data_dir);
        let index = std::fs::read(file("ph_index.npy")).map_err(|e| format!("{}: {e}", file("ph_index.npy")))?;
        let verses = text(&file("ordered_quran_phonemes.json"))?;
        Ok(Self {
            silero: models::Silero::new(&config.vad_model, threads)?,
            zipformer: models::Zipformer::new(&config.ctc_model, config.threads.max(1))?,
            tokens: ctc::token_ids(&names),
            matcher: Matcher::new(&verses, &text(&file("ref_norm_ph.txt"))?, &index)?,
            names,
            config,
        })
    }

    /// Runs the pipeline on 16 kHz mono samples. `progress` receives the JSON events that
    /// `run.py --progress` prints.
    pub fn run(&mut self, audio: &[f32], progress: &mut dyn FnMut(Value)) -> Result<Documents, String> {
        let duration = audio.len() as f64 / SAMPLE_RATE;
        let numbering = match qiraat::mapping(&self.config.qiraat) {
            Some(file) => {
                let read = |name: &str| text(&format!("{}/{name}.json", self.config.data_dir));
                Some(qiraat::Numbering::new(file, &read(&format!("mappings/{file}"))?, &read("surah_info")?)?)
            }
            None => None,
        };

        let clock = Instant::now();
        let features = vad::features(audio);
        let probs = self.silero.speech_probs(&features).map_err(|e| format!("vad: {e}"))?;
        let (segments, pauses) = vad::segment(audio, &features, &probs)?;
        drop(features);
        progress(json!({"stage": "vad", "elapsed": round(clock.elapsed().as_secs_f64(), 2)}));

        let (zipformer, names) = (&mut self.zipformer, &self.names);
        let mut hear =
            |feats: &[f32]| zipformer.run(feats).map(|l| ctc::decode(l, names)).map_err(|e| format!("ctc: {e}"));
        let fbank = fbank(audio);
        let clock = Instant::now();
        let (mut shown, mut heard) = (0.0, Vec::new());
        for (i, segment) in segments.iter().enumerate() {
            heard.push(hear(segment.frames(&fbank))?);
            let elapsed = clock.elapsed().as_secs_f64().max(0.001);
            if i + 1 == segments.len() || elapsed - shown >= 0.25 {
                shown = elapsed;
                progress(json!({
                    "stage": "transcribing",
                    "percent": round((i + 1) as f64 / segments.len() as f64 * 100.0, 1),
                    "elapsed": round(elapsed, 1),
                    "speed_x": round(segment.end / elapsed, 1),
                }));
            }
        }
        drop(fbank);
        let mut timeline = ctc::assemble(duration, &segments, &heard);
        drop(heard);
        let raw = export::raw(duration, &timeline.phonemes, &pauses);

        let clock = Instant::now();
        let (scanned, mut gaps) = recovery::find_gaps(audio, duration, &timeline.phonemes);
        for gap in &mut gaps {
            gap.heard = hear(&gap.feats)?;
        }
        let mut recovered = recovery::merge(scanned, &gaps, &mut timeline);
        recovered["audio_duration_seconds"] = json!(r3(duration));
        recovered["recovery_summary"]["recovery_time_seconds"] = json!(r3(clock.elapsed().as_secs_f64()));

        let mut timed = |stage: &str, message: &str, work: &mut dyn FnMut()| {
            progress(json!({"stage": stage, "percent": 0.0, "message": message}));
            let clock = Instant::now();
            work();
            progress(json!({"stage": stage, "percent": 100.0, "elapsed": round(clock.elapsed().as_secs_f64(), 2)}));
        };
        let signal = Signal::new(audio);
        let (mut aligned, mut ayahs) = (Vec::new(), Vec::new());
        timed("aligning", "Aligning word timings (CTC)...", &mut || {
            aligned = align(&timeline, &self.tokens, &signal, &pauses, self.config.blank_penalty);
        });
        timed("matching", "Matching verses", &mut || {
            ayahs = self.matcher.match_ayahs(&aligned, &timeline.logprobs, &self.tokens, &signal);
        });

        if let Some(numbering) = numbering {
            ayahs = numbering.apply(ayahs);
        }
        if self.config.letters {
            time_letters(&mut ayahs, &self.matcher.verses);
        }
        let mut documents = vec![
            ("raw_transcription.json".into(), raw),
            ("recovered_speech.json".into(), recovered),
            ("ctc_aligned_phonemes.json".into(), export::aligned(duration, &aligned)),
        ];
        documents.extend(export::outputs(&ayahs, &self.config.qiraat));
        Ok(documents)
    }
}
