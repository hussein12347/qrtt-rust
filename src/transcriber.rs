//! Feature extraction, streaming CTC inference and speech recovery,
//! ported from src/transcriber.py (_numpy_kaldi_fbank, ZipformerONNX, SpeechRecoveryEngine).

use std::collections::HashMap;

use crate::np::mean_f32;
use crate::tables::{MEL_BANKS_T, POVEY_WINDOW};
#[cfg(feature = "native")]
use crate::state_specs::STATE_SPECS;
#[cfg(feature = "native")]
use ort::session::builder::GraphOptimizationLevel;
#[cfg(feature = "native")]
use ort::session::{Session, SessionInputValue};
#[cfg(feature = "native")]
use ort::value::Tensor;
use crate::config::{Assembly, GlobalPhoneme, BLANK_ID, FRAME_STEP};
use crate::np;

// ---------------------------------------------------------------- _numpy_kaldi_fbank
#[cfg(not(target_arch = "wasm32"))]
extern "C" {
    fn qrtt_rfft_f64(inp: *const f64, n: u64, out_re: *mut f64, out_im: *mut f64) -> i32;
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn rfft_f64(inp: &[f64], re: &mut [f64], im: &mut [f64]) {
    unsafe {
        qrtt_rfft_f64(inp.as_ptr(), inp.len() as u64, re.as_mut_ptr(), im.as_mut_ptr());
    }
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn rfft_f64(inp: &[f64], re: &mut [f64], im: &mut [f64]) {
    use rustfft::num_complex::Complex;
    use rustfft::FftPlanner;
    thread_local! {
        // The planner caches its plans; a new one per frame would redo the planning.
        static PLANNER: std::cell::RefCell<FftPlanner<f64>> = std::cell::RefCell::new(FftPlanner::new());
    }
    let n = inp.len();
    let fft = PLANNER.with(|p| p.borrow_mut().plan_fft_forward(n));
    let mut buf: Vec<Complex<f64>> = inp.iter().map(|&v| Complex::new(v, 0.0)).collect();
    fft.process(&mut buf);
    let bins = n / 2 + 1;
    for i in 0..bins {
        re[i] = buf[i].re;
        im[i] = buf[i].im;
    }
}

pub const FRAME_LEN: usize = 400;
pub const FRAME_SHIFT: usize = 160;
pub const N_FFT: usize = 512;
pub const NUM_BINS: usize = 80;
const PREEMPH: f32 = 0.97;

fn reflect_index(i: isize, n: isize) -> usize {
    let period = 2 * (n - 1);
    let mut k = i.rem_euclid(period);
    if k >= n {
        k = period - k;
    }
    k as usize
}

pub fn reflect_pad(w: &[f32], before: usize, after: usize) -> Vec<f32> {
    let n = w.len() as isize;
    let mut out = Vec::with_capacity(before + w.len() + after);
    for i in 0..before {
        out.push(w[reflect_index(i as isize - before as isize, n)]);
    }
    out.extend_from_slice(w);
    for i in 0..after {
        out.push(w[reflect_index(n + i as isize, n)]);
    }
    out
}

/// numpy's float32 log, ported from numpy 2.2.6
/// (numpy/_core/src/umath/loops_exponent_log.dispatch.c.src, coefficients in
/// numpy/_core/src/umath/npy_simd_data.h). numpy does not call libm logf, so the
/// port has to reproduce this polynomial to stay bit-identical.
pub fn npy_logf(xin: f32) -> f32 {
    const P0: f32 = 0.000000000000000000000e+00;
    const P1: f32 = 9.999999999999998702752e-01;
    const P2: f32 = 2.112677543073053063722e+00;
    const P3: f32 = 1.480000633576506585156e+00;
    const P4: f32 = 3.808837741388407920751e-01;
    const P5: f32 = 2.589979117907922693523e-02;
    const Q0: f32 = 1.000000000000000000000e+00;
    const Q1: f32 = 2.612677543073109236779e+00;
    const Q2: f32 = 2.453006071784736363091e+00;
    const Q3: f32 = 9.864942958519418960339e-01;
    const Q4: f32 = 1.546476374983906719538e-01;
    const Q5: f32 = 5.875095403124574342950e-03;
    const LOGE2: f32 = 0.693147180559945309417232121458176568;
    const SQRT1_2: f32 = 0.70710678118654752440;
    let mut x = xin;
    let mut b = x.to_bits();
    let mut e = ((b >> 23) & 0xff) as i32 - 126;
    let mut m = f32::from_bits((b & 0x7f_ffff) | (126u32 << 23));
    if !(x >= f32::MIN_POSITIVE) {
        x *= 1.2676506002282294e30;
        b = x.to_bits();
        e = ((b >> 23) & 0xff) as i32 - 126 - 100;
        m = f32::from_bits((b & 0x7f_ffff) | (126u32 << 23));
    }
    x = m;
    if x <= SQRT1_2 {
        x += x;
        e -= 1;
    }
    x -= 1.0;
    let mut num = P5.mul_add(x, P4);
    num = num.mul_add(x, P3);
    num = num.mul_add(x, P2);
    num = num.mul_add(x, P1);
    num = num.mul_add(x, P0);
    let mut den = Q5.mul_add(x, Q4);
    den = den.mul_add(x, Q3);
    den = den.mul_add(x, Q2);
    den = den.mul_add(x, Q1);
    den = den.mul_add(x, Q0);
    let poly = num / den;
    (e as f32).mul_add(LOGE2, poly)
}

pub fn compute(wave: &[f32]) -> Vec<f32> {
    let n = wave.len();
    let num_frames = (n + FRAME_SHIFT / 2) / FRAME_SHIFT;
    if num_frames == 0 {
        return Vec::new();
    }
    let half_diff = (FRAME_LEN - FRAME_SHIFT) / 2;
    let padded = reflect_pad(wave, half_diff, FRAME_LEN);
    let mut re = vec![0f64; N_FFT / 2 + 1];
    let mut im = vec![0f64; N_FFT / 2 + 1];
    let mut fft_in = vec![0f64; N_FFT];
    let mut frame = vec![0f32; FRAME_LEN];
    let mut out = vec![0f32; num_frames * NUM_BINS];
    let mut power = vec![0f32; N_FFT / 2];
    let mut mel = vec![0f32; NUM_BINS];
    let eps = f32::EPSILON;

    for f in 0..num_frames {
        let base = f * FRAME_SHIFT;
        frame.copy_from_slice(&padded[base..base + FRAME_LEN]);
        let m = mean_f32(&frame);
        for v in frame.iter_mut() {
            *v -= m;
        }
        for k in (1..FRAME_LEN).rev() {
            frame[k] -= PREEMPH * frame[k - 1];
        }
        frame[0] -= PREEMPH * frame[0];
        for k in 0..FRAME_LEN {
            frame[k] *= POVEY_WINDOW[k];
        }
        for k in 0..FRAME_LEN {
            fft_in[k] = frame[k] as f64;
        }
        for k in FRAME_LEN..N_FFT {
            fft_in[k] = 0.0;
        }
        rfft_f64(&fft_in, &mut re, &mut im);
        for i in 0..N_FFT / 2 {
            let rf = re[i] as f32;
            let imf = im[i] as f32;
            power[i] = rf * rf + imf * imf;
        }
        for b in 0..NUM_BINS {
            let mut acc = 0f32;
            for i in 0..N_FFT / 2 {
                // numpy's np.dot runs an sgemm kernel with fused multiply-adds; the
                // non-fused sum differs in the last bits on ~24% of the products.
                acc = power[i].mul_add(MEL_BANKS_T[i * NUM_BINS + b], acc);
            }
            mel[b] = acc;
        }
        for b in 0..NUM_BINS {
            let v = mel[b].max(eps);
            out[f * NUM_BINS + b] = npy_logf(v);
        }
    }
    out
}

// ---------------------------------------------------------------- ZipformerONNX
#[cfg(feature = "native")]
const CHUNK_LEN: usize = 48;
#[cfg(feature = "native")]
const T_LEN: usize = 61;
#[cfg(feature = "native")]
const FLUSH_PAD_FRAMES: usize = 36;

#[derive(Clone)]
pub struct Phoneme {
    pub phoneme: String,
    pub start: f64,
    pub end: f64,
    pub confidence: f64,
    pub start_frame: usize,
    pub end_frame: usize,
    pub peak_frame: usize,
}

#[derive(Clone, Default)]
pub struct SegResult {
    pub phonemes: Vec<Phoneme>,
    pub logprobs: Vec<f32>,
    pub vocab: usize,
}

pub fn parse_tokens_str(txt: &str) -> Vec<String> {
    let mut id2token: Vec<String> = Vec::new();
    for line in txt.lines() {
        if line.trim().is_empty() {
            continue;
        }
        if let Some((tok, idx)) = line.rsplit_once(' ') {
            if let Ok(i) = idx.trim().parse::<usize>() {
                if i >= id2token.len() {
                    id2token.resize(i + 1, "<blank>".to_string());
                }
                id2token[i] = tok.to_string();
            }
        }
    }
    id2token
}

pub fn token_to_id(id2token: &[String]) -> HashMap<String, i32> {
    id2token.iter().enumerate().map(|(i, t)| (t.clone(), i as i32)).collect()
}

pub fn decode_greedy_logprobs(logprobs: Vec<f32>, vocab: usize, id2token: &[String]) -> SegResult {
    if vocab == 0 || logprobs.is_empty() {
        return SegResult::default();
    }
    let frames = logprobs.len() / vocab;
    let mut tokens = Vec::with_capacity(frames);
    for f in 0..frames {
        let row = &logprobs[f * vocab..(f + 1) * vocab];
        let mut best = 0usize;
        for (i, v) in row.iter().enumerate() {
            if *v > row[best] {
                best = i;
            }
        }
        tokens.push(best);
    }
    let mut phonemes: Vec<Phoneme> = Vec::new();
    let mut prev: i64 = -1;
    let mut run: Vec<usize> = Vec::new();
    let mut cur_tok: i64 = -1;
    let flush = |run: &mut Vec<usize>, cur_tok: i64, phonemes: &mut Vec<Phoneme>, logprobs: &[f32], vocab: usize, id2token: &[String]| {
        if run.is_empty() || cur_tok == BLANK_ID as i64 || cur_tok == -1 {
            return;
        }
        let start_f = run[0];
        let end_f = run[run.len() - 1] + 1;
        let tok_str = id2token.get(cur_tok as usize).cloned().unwrap_or_default();
        if !tok_str.is_empty() && tok_str != "<blank>" {
            let mut pk_rel = 0usize;
            for (i, &fr) in run.iter().enumerate() {
                if logprobs[fr * vocab + cur_tok as usize] > logprobs[run[pk_rel] * vocab + cur_tok as usize] {
                    pk_rel = i;
                }
            }
            let pk_frame = run[pk_rel];
            let row = &logprobs[pk_frame * vocab..(pk_frame + 1) * vocab];
            let maxl = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row.iter().map(|v| (v - maxl).exp()).collect();
            let sum: f32 = crate::np::pairwise_sum(&exps);
            let probs: Vec<f32> = exps.iter().map(|v| v / sum).collect();
            let mut sorted = probs.clone();
            sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
            let margin = if sorted.len() > 1 { (sorted[0] - sorted[1]) as f64 } else { 1.0 };
            phonemes.push(Phoneme {
                phoneme: tok_str,
                start: round4(start_f as f64 * 0.040),
                end: round4(end_f as f64 * 0.040),
                confidence: round4(margin),
                start_frame: start_f,
                end_frame: end_f,
                peak_frame: pk_frame,
            });
        }
    };
    for (f_idx, &idx) in tokens.iter().enumerate() {
        let idx_i = idx as i64;
        if idx_i == prev {
            if idx_i != BLANK_ID as i64 {
                run.push(f_idx);
            }
            continue;
        }
        flush(&mut run, cur_tok, &mut phonemes, &logprobs, vocab, id2token);
        run = if idx_i == BLANK_ID as i64 { vec![] } else { vec![f_idx] };
        cur_tok = idx_i;
        prev = idx_i;
    }
    flush(&mut run, cur_tok, &mut phonemes, &logprobs, vocab, id2token);
    SegResult { phonemes, logprobs, vocab }
}

#[cfg(feature = "native")]
pub struct Ctc {
    session: Session,
    states: Vec<Vec<f32>>,
    int_states: Vec<Vec<i64>>,
    pub id2token: Vec<String>,
}

fn round4(x: f64) -> f64 {
    crate::np::round_dec(x, 4)
}

#[cfg(feature = "native")]
impl Ctc {
    pub fn new(model: &str, tokens: &str, threads: usize, env: &ort::environment::Environment) -> Result<Self, String> {
        let session = Session::builder(env)
            .map_err(|e| e.to_string())?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| e.to_string())?
            .with_intra_threads(threads)
            .map_err(|e| e.to_string())?
            .with_inter_threads(1)
            .map_err(|e| e.to_string())?
            .with_parallel_execution(false)
            .map_err(|e| e.to_string())?
            .commit_from_file(model)
            .map_err(|e| format!("load model: {e}"))?;
        let txt = std::fs::read_to_string(tokens).map_err(|e| format!("tokens: {e}"))?;
        let id2token = parse_tokens_str(&txt);
        let states = STATE_SPECS
            .iter()
            .map(|s| vec![0f32; s.shape.iter().map(|&d| d as usize).product::<usize>()])
            .collect();
        let int_states = STATE_SPECS
            .iter()
            .map(|s| vec![0i64; s.shape.iter().map(|&d| d as usize).product::<usize>()])
            .collect();
        Ok(Self { session, states, int_states, id2token })
    }

    fn reset(&mut self) {
        for s in self.states.iter_mut() {
            s.fill(0.0);
        }
        for s in self.int_states.iter_mut() {
            s.fill(0);
        }
    }

    
    /// feats: row-major (frames, 80)
    pub fn transcribe(&mut self, feats: &[f32]) -> Result<SegResult, String> {
        let n_feats = feats.len() / NUM_BINS;
        if n_feats == 0 {
            return Ok(SegResult::default());
        }
        let num_chunks = (n_feats + FLUSH_PAD_FRAMES + CHUNK_LEN - 1) / CHUNK_LEN;
        let required_len = T_LEN.max((num_chunks - 1) * CHUNK_LEN + T_LEN);
        let mut padded = vec![0f32; required_len * NUM_BINS];
        padded[..feats.len()].copy_from_slice(feats);
        self.reset();
        let mut logprobs: Vec<f32> = Vec::new();
        let mut vocab = 0usize;
        let mut pos = 0usize;
        while pos + T_LEN <= required_len {
            let mut feeds: Vec<(String, SessionInputValue)> = Vec::with_capacity(STATE_SPECS.len() + 1);
            let x = Tensor::from_array((
                [1i64, T_LEN as i64, NUM_BINS as i64],
                padded[pos * NUM_BINS..(pos + T_LEN) * NUM_BINS].to_vec(),
            ))
            .map_err(|e| format!("x: {e}"))?;
            feeds.push(("x".to_string(), x.into()));
            for (k, spec) in STATE_SPECS.iter().enumerate() {
                if spec.int64 {
                    let t = Tensor::from_array((spec.shape.to_vec(), self.int_states[k].clone()))
                        .map_err(|e| format!("state {}: {e}", spec.name))?;
                    feeds.push((spec.name.to_string(), t.into()));
                } else {
                    let t = Tensor::from_array((spec.shape.to_vec(), self.states[k].clone()))
                        .map_err(|e| format!("state {}: {e}", spec.name))?;
                    feeds.push((spec.name.to_string(), t.into()));
                }
            }
            let outs = self.session.run(feeds).map_err(|e| format!("run: {e}"))?;
            let (shape, data) = outs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("logprobs: {e}"))?;
            let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
            let v = *dims.last().unwrap();
            vocab = v;
            logprobs.extend_from_slice(&data[..dims.iter().product::<usize>()]);
            for k in 0..STATE_SPECS.len() {
                if STATE_SPECS[k].int64 {
                    let n = self.int_states[k].len();
                    let (_, si) = outs[k + 1]
                        .try_extract_tensor::<i64>()
                        .map_err(|e| format!("state out {}: {e}", STATE_SPECS[k].name))?;
                    self.int_states[k][..n].copy_from_slice(&si[..n]);
                } else {
                    let n = self.states[k].len();
                    let (_, sd) = outs[k + 1]
                        .try_extract_tensor::<f32>()
                        .map_err(|e| format!("state out {}: {e}", STATE_SPECS[k].name))?;
                    self.states[k][..n].copy_from_slice(&sd[..n]);
                }
            }
            pos += CHUNK_LEN;
        }
        Ok(decode_greedy_logprobs(logprobs, vocab, &self.id2token))
    }
}

// ---------------------------------------------------------------- SpeechRecoveryEngine
pub const MIN_HOLE_DURATION_S: f64 = 1.40;
pub const PAD_PRE_S: f64 = 0.16;
pub const PAD_POST_S: f64 = 0.24;
pub const MIN_PHONEMES_IN_GAP: usize = 2;
pub const ENERGY_THRESHOLD_DB: f64 = -55.0;
pub const DEDUP_WINDOW_S: f64 = 0.20;
pub const PEAK_EDGE_TOLERANCE_S: f64 = 0.08;
const SR_F: f64 = 16000.0;

pub struct RecoveryEvent {
    pub event_id: usize,
    pub gap_start: f64,
    pub gap_end: f64,
    pub gap_duration: f64,
    pub padded_start: f64,
    pub padded_end: f64,
    pub energy_db: f64,
    pub recovered_text: String,
    pub phonemes: Vec<GlobalPhoneme>,
}

pub struct RecoveryOut {
    pub events: Vec<RecoveryEvent>,
    pub scanned_gaps: usize,
    pub recovered_phonemes: usize,
}

/// Python's `int(round(x))` for a non-negative time in seconds.
pub(crate) fn idx(x: f64) -> usize {
    let r = np::round_dec(x, 0);
    if r <= 0.0 {
        0
    } else {
        r as usize
    }
}

/// Energy of a PCM slice in dBFS, matching the NumPy expression
/// `20 * log10(max(sqrt(mean(x**2) + 1e-12), 1e-5))`.
pub(crate) fn slice_energy_db(x: &[f32]) -> f64 {
    let mut sq: Vec<f32> = Vec::with_capacity(x.len());
    for &v in x {
        sq.push(v * v);
    }
    let mean = np::mean_f32(&sq);
    let rms = (mean + 1e-12f32).sqrt();
    // numpy keeps float32 here, so the logarithm is a float32 one.
    (20.0f32 * rms.max(1e-5).log10()) as f64
}

/// An untranscribed stretch of audible speech, with the features to transcribe it.
pub struct Gap {
    prev: Option<usize>,
    next: Option<usize>,
    pub start: f64,
    pub end: f64,
    pub padded_start: f64,
    pub padded_end: f64,
    energy_db: f64,
    pub feats: Vec<f32>,
    /// Filled in by the caller before `apply_gaps`.
    pub result: Option<SegResult>,
}

#[derive(Default)]
pub struct GapScan {
    /// Every hole that is long enough, silent ones included.
    pub scanned: usize,
    pub gaps: Vec<Gap>,
}

/// Finds the holes in the phoneme timeline that contain audible speech.
pub fn scan_gaps(audio: &[f32], audio_duration: f64, phonemes: &[GlobalPhoneme]) -> GapScan {
    let mut holes: Vec<(Option<usize>, Option<usize>, f64, f64)> = Vec::new();
    if let (Some(first), Some(last)) = (phonemes.first(), phonemes.last()) {
        if first.start >= MIN_HOLE_DURATION_S {
            holes.push((None, Some(0), 0.0, first.start));
        }
        for (i, w) in phonemes.windows(2).enumerate() {
            if w[1].start - w[0].end >= MIN_HOLE_DURATION_S {
                holes.push((Some(i), Some(i + 1), w[0].end, w[1].start));
            }
        }
        if audio_duration - last.end >= MIN_HOLE_DURATION_S {
            holes.push((Some(phonemes.len() - 1), None, last.end, audio_duration));
        }
    } else if audio_duration >= MIN_HOLE_DURATION_S {
        holes.push((None, None, 0.0, audio_duration));
    }

    let sample = |t: f64| idx(t * SR_F).min(audio.len());
    let scanned = holes.len();
    let mut gaps = Vec::new();
    for (prev, next, start, end) in holes {
        let (i0, i1) = (sample(start), sample(end));
        if i0 >= i1 {
            continue;
        }
        let energy_db = slice_energy_db(&audio[i0..i1]);
        if energy_db < ENERGY_THRESHOLD_DB {
            continue;
        }
        let padded_start = (start - PAD_PRE_S).max(0.0);
        let padded_end = (end + PAD_POST_S).min(audio_duration);
        let (s0, s1) = (sample(padded_start), sample(padded_end));
        if s0 >= s1 {
            continue;
        }
        let feats = compute(&audio[s0..s1]);
        if !feats.is_empty() {
            gaps.push(Gap { prev, next, start, end, padded_start, padded_end, energy_db, feats, result: None });
        }
    }
    GapScan { scanned, gaps }
}

/// Merges the transcribed gaps into the timeline and the global log-probabilities.
pub fn apply_gaps(scan: &GapScan, asm: &mut Assembly) -> RecoveryOut {
    let mut events: Vec<RecoveryEvent> = Vec::new();
    let mut inserted: Vec<GlobalPhoneme> = Vec::new();
    let vocab = asm.vocab;

    for gap in &scan.gaps {
        let Some(r) = gap.result.as_ref().filter(|r| !r.phonemes.is_empty()) else { continue };
        let prev_tok = gap.prev.map(|i| &asm.phonemes[i]);
        let next_tok = gap.next.map(|i| &asm.phonemes[i]);
        let (g_s, g_e, p_start) = (gap.start, gap.end, gap.padded_start);

        let mut slice_tokens: Vec<GlobalPhoneme> = Vec::new();
        for sp in &r.phonemes {
            let r_start = np::round_dec(p_start + sp.start, 3);
            let r_end = np::round_dec(p_start + sp.end, 3);
            let pk_local = np::round_dec(sp.peak_frame as f64 * FRAME_STEP, 4);
            let pk_base = if pk_local != 0.0 { pk_local } else { (sp.start + sp.end) / 2.0 };
            let r_pk = np::round_dec(p_start + pk_base, 3);
            if (g_s - PEAK_EDGE_TOLERANCE_S) <= r_pk && r_pk <= (g_e + PEAK_EDGE_TOLERANCE_S) {
                slice_tokens.push(GlobalPhoneme {
                    phoneme: sp.phoneme.clone(),
                    start: r_start,
                    end: r_end,
                    start_frame: idx(r_start / FRAME_STEP),
                    end_frame: idx(r_end / FRAME_STEP),
                    peak_frame: idx(r_pk / FRAME_STEP),
                    peak_timestamp: r_pk,
                    confidence: sp.confidence,
                    is_recovered: true,
                });
            }
        }
        if let (Some(first), Some(p)) = (slice_tokens.first(), prev_tok) {
            if first.phoneme == p.phoneme && (first.start - p.start).abs() < DEDUP_WINDOW_S {
                slice_tokens.remove(0);
            }
        }
        if let (Some(last), Some(nx)) = (slice_tokens.last(), next_tok) {
            if last.phoneme == nx.phoneme && (last.end - nx.end).abs() < DEDUP_WINDOW_S {
                slice_tokens.pop();
            }
        }
        if slice_tokens.len() < MIN_PHONEMES_IN_GAP {
            continue;
        }

        let mut prev_end_time = prev_tok.map(|p| p.end).unwrap_or(0.0);
        let last_k = slice_tokens.len() - 1;
        for (k, tok) in slice_tokens.iter_mut().enumerate() {
            let mut c_start = tok.start.max(prev_end_time);
            let mut c_end = c_start.max(tok.end);
            if let Some(nx) = next_tok.filter(|_| k == last_k) {
                c_end = prev_end_time.max(c_end.min(nx.start));
                c_start = c_start.min(c_end);
            }
            tok.start = np::round_dec(c_start, 3);
            tok.end = np::round_dec(c_end, 3);
            prev_end_time = tok.end;
        }

        events.push(RecoveryEvent {
            event_id: events.len() + 1,
            gap_start: g_s,
            gap_end: g_e,
            gap_duration: g_e - g_s,
            padded_start: p_start,
            padded_end: gap.padded_end,
            energy_db: gap.energy_db,
            recovered_text: slice_tokens.iter().map(|p| p.phoneme.as_str()).collect(),
            phonemes: slice_tokens.clone(),
        });
        inserted.extend(slice_tokens);

        if vocab > 0 && r.vocab == vocab {
            let s_frame = idx(g_s / FRAME_STEP);
            let e_frame = idx(g_e / FRAME_STEP).min(asm.logprobs.len() / vocab);
            let local_s = idx((g_s - p_start) / FRAME_STEP);
            let local_e = local_s + e_frame.saturating_sub(s_frame);
            if local_e <= r.logprobs.len() / vocab && e_frame > s_frame {
                asm.logprobs[s_frame * vocab..e_frame * vocab]
                    .copy_from_slice(&r.logprobs[local_s * vocab..local_e * vocab]);
            }
        }
    }

    let recovered_phonemes = inserted.len();
    asm.phonemes.extend(inserted);
    asm.phonemes.sort_by(|a, b| a.start.total_cmp(&b.start));

    RecoveryOut { events, scanned_gaps: scan.scanned, recovered_phonemes }
}
