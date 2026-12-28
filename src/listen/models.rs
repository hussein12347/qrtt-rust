//! The ONNX Runtime sessions: Silero (speech probability) and the streaming Zipformer CTC model.

use crate::audio::spectrum::FBANK_BANDS;
use crate::audio::vad::{Features, WINDOW};
use crate::model::LogProbs;
use ort::environment::Environment;
use ort::session::{builder::GraphOptimizationLevel, Session, SessionInputValue};
use ort::value::{DynValue, Tensor, TensorElementType, ValueType};
use std::fmt::Display;
use std::sync::OnceLock;

fn text(e: impl Display) -> String {
    e.to_string()
}

fn open(path: &str, threads: usize) -> Result<Session, String> {
    // The environment is process-wide and can only be created once.
    static ENV: OnceLock<Result<Environment, String>> = OnceLock::new();
    let env = ENV.get_or_init(|| ort::environment::init().build().map_err(text)).as_ref()?;
    let builder = Session::builder(env).map_err(text)?;
    let builder = builder.with_optimization_level(GraphOptimizationLevel::Level3).map_err(text)?;
    let builder = builder.with_intra_threads(threads).map_err(text)?;
    builder.with_inter_threads(1).map_err(text)?.commit_from_file(path).map_err(|e| format!("{path}: {e}"))
}

fn tensor(shape: Vec<usize>, data: Vec<f32>) -> Result<DynValue, String> {
    Ok(Tensor::from_array((shape, data)).map_err(text)?.into_dyn())
}

fn floats(value: &DynValue) -> Result<&[f32], String> {
    Ok(value.try_extract_tensor::<f32>().map_err(text)?.1)
}

pub struct Silero(Session);

impl Silero {
    pub fn new(path: &str, threads: usize) -> Result<Self, String> {
        open(path, threads).map(Self)
    }

    /// Speech probability of every window. The streams of a long recording run as one batch.
    pub fn speech_probs(&mut self, f: &Features) -> Result<Vec<f32>, String> {
        const CONTEXT: usize = 64;
        const ROW: usize = WINDOW + CONTEXT;
        let streams: Vec<&[f32]> = f.splits.windows(2).map(|s| &f.windows[s[0] * WINDOW..s[1] * WINDOW]).collect();
        let n = streams.len();
        let mut input = vec![0f32; n * ROW];
        let mut state = tensor(vec![2, n, 128], vec![0.0; 2 * n * 128])?;
        let mut probs = vec![Vec::new(); n];
        for step in 0..streams.iter().map(|s| s.len() / WINDOW).max().unwrap_or(0) {
            for (row, stream) in input.chunks_exact_mut(ROW).zip(&streams) {
                row.copy_within(WINDOW.., 0);
                match stream.chunks_exact(WINDOW).nth(step) {
                    Some(window) => row[CONTEXT..].copy_from_slice(window),
                    None => row[CONTEXT..].fill(0.0),
                }
            }
            let feeds = vec![("input", tensor(vec![n, ROW], input.clone())?), ("state", state)];
            let mut out = self.0.run(feeds).map_err(text)?.into_iter().map(|(_, value)| value);
            let speech = out.next().ok_or("no speech output")?;
            state = out.next().ok_or("no state output")?;
            for ((probs, stream), &p) in probs.iter_mut().zip(&streams).zip(floats(&speech)?) {
                if step < stream.len() / WINDOW {
                    probs.push(p);
                }
            }
        }
        Ok(probs.concat())
    }
}

pub struct Zipformer(Session);

impl Zipformer {
    pub fn new(path: &str, threads: usize) -> Result<Self, String> {
        open(path, threads).map(Self)
    }

    /// A zero for every streaming state, in the order of the model's inputs.
    fn zeros(&self) -> Result<Vec<DynValue>, String> {
        let zero = |dtype: &ValueType| {
            let ValueType::Tensor { ty, shape, .. } = dtype else { return Err("the model takes a non-tensor".into()) };
            let shape: Vec<usize> = shape.iter().map(|&d| d.max(1) as usize).collect();
            let size = shape.iter().product();
            match ty {
                TensorElementType::Int64 => Ok(Tensor::from_array((shape, vec![0i64; size])).map_err(text)?.into_dyn()),
                _ => tensor(shape, vec![0.0; size]),
            }
        };
        self.0.inputs().iter().skip(1).map(|input| zero(input.dtype())).collect()
    }

    /// Log-probabilities for the fbank frames of one stretch of speech.
    pub fn run(&mut self, feats: &[f32]) -> Result<LogProbs, String> {
        // The model reads 61 frames and moves on by 48; silence flushes the last ones out.
        let (read, step, flush) = (61, 48, 36);
        let mut out = LogProbs::default();
        if feats.is_empty() {
            return Ok(out);
        }
        let names: Vec<String> = self.0.inputs().iter().map(|input| input.name().to_string()).collect();
        let mut states = self.zeros()?;
        let chunks = (feats.len() / FBANK_BANDS + flush).div_ceil(step);
        for chunk in 0..chunks {
            let from = (chunk * step * FBANK_BANDS).min(feats.len());
            let mut x = feats[from..feats.len().min(from + read * FBANK_BANDS)].to_vec();
            x.resize(read * FBANK_BANDS, 0.0);
            let values = std::iter::once(tensor(vec![1, read, FBANK_BANDS], x)?).chain(states);
            let feeds: Vec<(&str, SessionInputValue)> =
                names.iter().map(String::as_str).zip(values.map(Into::into)).collect();
            let mut values = self.0.run(feeds).map_err(text)?.into_iter().map(|(_, value)| value);
            let logprobs = values.next().ok_or("no output")?;
            let (shape, data) = logprobs.try_extract_tensor::<f32>().map_err(text)?;
            out.vocab = shape.last().map_or(0, |&d| d as usize);
            out.data.extend_from_slice(data);
            states = values.collect();
        }
        Ok(out)
    }
}
