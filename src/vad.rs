//! Voice activity detection, ported from src/vad.py (Silero session + pause detection).

#[cfg(feature = "native")]
use ort::session::builder::GraphOptimizationLevel;
#[cfg(feature = "native")]
use ort::session::Session;
#[cfg(feature = "native")]
use ort::value::Tensor;
use crate::np::{mean_bool, mean_f32, percentile_linear, round_dec};
use rustfft::num_complex::Complex;
use rustfft::FftPlanner;

pub const WINDOW: usize = 512;
pub const CONTEXT: usize = 64;

#[cfg(feature = "native")]
pub struct Silero {
    session: Session,
    pub has_sr: bool,
}

#[cfg(feature = "native")]
impl Silero {
    pub fn new(path: &str, intra_threads: usize, env: &ort::environment::Environment) -> Result<Self, String> {
        let session = Session::builder(env)
            .map_err(|e| format!("builder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| format!("opt level: {e}"))?
            .with_intra_threads(intra_threads)
            .map_err(|e| format!("intra: {e}"))?
            .with_inter_threads(1)
            .map_err(|e| format!("inter: {e}"))?
            .with_parallel_execution(false)
            .map_err(|e| format!("exec mode: {e}"))?
            .commit_from_file(path)
            .map_err(|e| format!("load {path}: {e}"))?;
        let has_sr = session.inputs().iter().any(|i| i.name() == "sr");
        Ok(Self { session, has_sr })
    }

    fn step(
        &mut self,
        x_buf: &[f32],
        streams: usize,
        state: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let x = Tensor::from_array(([streams, WINDOW + CONTEXT], x_buf.to_vec()))
            .map_err(|e| format!("x tensor: {e}"))?;
        let st = Tensor::from_array(([2usize, streams, 128usize], state.to_vec()))
            .map_err(|e| format!("state tensor: {e}"))?;
        let outs = if self.has_sr {
            let sr = Tensor::from_array((Vec::<usize>::new(), vec![16000i64]))
                .map_err(|e| format!("sr tensor: {e}"))?;
            self.session
                .run(ort::inputs!["input" => x, "state" => st, "sr" => sr])
                .map_err(|e| format!("run: {e}"))?
        } else {
            self.session
                .run(ort::inputs!["input" => x, "state" => st])
                .map_err(|e| format!("run: {e}"))?
        };
        let (_, p) = outs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("probs: {e}"))?;
        let probs: Vec<f32> = p.iter().take(streams).copied().collect();
        let (_, s) = outs[1]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("state out: {e}"))?;
        Ok((probs, s.to_vec()))
    }

    pub fn run_single(&mut self, windows: &[f32]) -> Result<Vec<f32>, String> {
        let n = windows.len() / WINDOW;
        let mut x_buf = vec![0f32; WINDOW + CONTEXT];
        let mut state = vec![0f32; 2 * 128];
        let mut probs = Vec::with_capacity(n);
        for i in 0..n {
            x_buf[CONTEXT..].copy_from_slice(&windows[i * WINDOW..(i + 1) * WINDOW]);
            let (p, s) = self.step(&x_buf, 1, &state)?;
            probs.push(p[0]);
            state = s;
            let (head, tail) = x_buf.split_at_mut(WINDOW);
            head[..CONTEXT].copy_from_slice(tail);
        }
        Ok(probs)
    }

    pub fn run_batched(&mut self, windows: &[f32], split_points: &[usize]) -> Result<Vec<f32>, String> {
        let streams = split_points.len() - 1;
        let chunks: Vec<(usize, usize)> = (0..streams)
            .map(|b| (split_points[b], split_points[b + 1]))
            .collect();
        let max_c = chunks.iter().map(|(a, b)| b - a).max().unwrap_or(0);
        let mut batched = vec![0f32; streams * max_c * WINDOW];
        for (b, &(a, e)) in chunks.iter().enumerate() {
            let len = e - a;
            batched[b * max_c * WINDOW..b * max_c * WINDOW + len * WINDOW]
                .copy_from_slice(&windows[a * WINDOW..e * WINDOW]);
        }
        let mut x_buf = vec![0f32; streams * (WINDOW + CONTEXT)];
        let mut state = vec![0f32; 2 * streams * 128];
        let mut raw = vec![0f32; streams * max_c];
        for step in 0..max_c {
            for b in 0..streams {
                let dst = b * (WINDOW + CONTEXT) + CONTEXT;
                let src = b * max_c * WINDOW + step * WINDOW;
                x_buf[dst..dst + WINDOW].copy_from_slice(&batched[src..src + WINDOW]);
            }
            let (p, s) = self.step(&x_buf, streams, &state)?;
            for b in 0..streams {
                raw[b * max_c + step] = p[b];
            }
            state = s;
            for b in 0..streams {
                let base = b * (WINDOW + CONTEXT);
                let (head, tail) = x_buf[base..base + WINDOW + CONTEXT].split_at_mut(WINDOW);
                head[..CONTEXT].copy_from_slice(tail);
            }
        }
        let mut out = Vec::new();
        for (b, &(a, e)) in chunks.iter().enumerate() {
            let len = e - a;
            out.extend_from_slice(&raw[b * max_c..b * max_c + len]);
        }
        Ok(out)
    }
}

pub const SR: usize = 16000;
pub const FRAME_STEP: f64 = 0.040;

#[derive(Clone)]
pub struct Params {
    pub silero_threshold: f32,
    pub madd_periodicity_th: f32,
    pub madd_min_energy_db: f64,
    pub min_pause_s: f64,
    pub min_sakt_s: f64,
    pub closure_max_s: f64,
    pub hangover_s: f64,
    pub max_pad_s: f64,
    pub preroll_s: f64,
    pub adaptive: bool,
    pub clip_audio_peaks: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            silero_threshold: 0.45,
            madd_periodicity_th: 0.45,
            madd_min_energy_db: -38.0,
            min_pause_s: 0.20,
            min_sakt_s: 0.16,
            closure_max_s: 0.14,
            hangover_s: 0.08,
            max_pad_s: 0.25,
            preroll_s: 0.20,
            adaptive: true,
            clip_audio_peaks: true,
        }
    }
}

pub struct Segment {
    pub segment_id: usize,
    pub raw_start: f64,
    pub raw_end: f64,
    pub padded_start: f64,
    pub padded_end: f64,
    pub start_sample: usize,
    pub end_sample: usize,
}

pub struct Pause {
    pub start: f64,
    pub end: f64,
    pub duration: f64,
    pub pause_type: String,
    pub min_energy_db: Option<f64>,
    pub cut_point: Option<f64>,
}

pub struct DebugArrays {
    pub num_windows: usize,
    pub energy_db: Vec<f32>,
    pub lowband_db: Vec<f32>,
    pub flatness: Vec<f32>,
    pub pitch_ac: Vec<f32>,
    pub probs: Vec<f32>,
    pub speech_frame: Vec<bool>,
    pub smoothed: Vec<bool>,
    pub raw_intervals: Vec<(f64, f64)>,
}

pub struct VadResult {
    pub segments: Vec<Segment>,
    pub pauses: Vec<Pause>,
    pub cut_points: Vec<f64>,
    pub noise_floor: f64,
    pub silence_threshold: f64,
    pub debug: DebugArrays,
}

/// Precompute silence-valley split points matching `detect` (empty/single if `n_win <= 3000`).
pub fn compute_energy_and_splits(audio: &[f32], p: &Params) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<usize>, f64, f64) {
    let total = audio.len();
    let n_win = (total + WINDOW - 1) / WINDOW;
    let mut windows = vec![0f32; n_win * WINDOW];
    if total > 0 {
        windows[..total].copy_from_slice(audio);
    }

    let mut planner = FftPlanner::<f32>::new();
    let fft512 = planner.plan_fft_forward(WINDOW);
    let mut sq = vec![0f32; WINDOW];
    let mut energy_db = Vec::with_capacity(n_win);
    let mut lowband_db = Vec::with_capacity(n_win);
    let mut flatness = Vec::with_capacity(n_win);
    let mut buf = vec![Complex::new(0f32, 0f32); WINDOW];
    let mut mags = vec![0f32; WINDOW / 2 + 1];
    let freq_bin_hz = SR as f64 / WINDOW as f64;
    let lo_bin = ((100.0 / freq_bin_hz) as usize).max(1);
    let hi_bin = ((500.0 / freq_bin_hz) as usize + 1).min(mags.len());

    for i in 0..n_win {
        let row = &windows[i * WINDOW..(i + 1) * WINDOW];
        for k in 0..WINDOW {
            sq[k] = row[k] * row[k];
        }
        let m = mean_f32(&sq) + 1e-12f32;
        energy_db.push(20.0f32 * m.sqrt().max(1e-5f32).log10());

        for k in 0..WINDOW {
            buf[k] = Complex::new(row[k], 0.0);
        }
        fft512.process(&mut buf);
        for k in 0..mags.len() {
            mags[k] = (buf[k].re * buf[k].re + buf[k].im * buf[k].im).sqrt();
        }
        let lb = &mags[lo_bin..hi_bin];
        let lsq: Vec<f32> = lb.iter().map(|v| v * v).collect();
        let lmean = mean_f32(&lsq) + 1e-12f32;
        lowband_db.push(20.0f32 * lmean.sqrt().max(1e-5f32).log10());

        let mag = &mags[1..];
        let log_mag: Vec<f32> = mag.iter().map(|v| (*v + 1e-12f32).ln()).collect();
        let geo = mean_f32(&log_mag).exp();
        let arith = mean_f32(mag) + 1e-12f32;
        flatness.push(geo / arith);
    }

    let (thr, noise_floor) = if p.adaptive && !energy_db.is_empty() {
        let p05 = percentile_linear(&mut energy_db.clone(), 5.0) as f64;
        let p85 = percentile_linear(&mut energy_db.clone(), 85.0) as f64;
        ((p05 + 4.0).min(p85 - 8.0), p05)
    } else {
        (-42.0, -42.0)
    };
    let _ = p.madd_min_energy_db;

    let mut split_points = vec![0usize];
    if n_win > 3000 {
        let target = 4000usize;
        let mut cur = target;
        while cur < n_win.saturating_sub(500) {
            let w_start = cur.saturating_sub(400);
            let w_end = (cur + 400).min(n_win);
            let slice = &energy_db[w_start..w_end];
            let mut best = 0usize;
            for (k, v) in slice.iter().enumerate() {
                if *v < slice[best] {
                    best = k;
                }
            }
            let split = w_start + best;
            split_points.push(split);
            cur = split + target;
        }
    }
    split_points.push(n_win);

    (energy_db, lowband_db, flatness, split_points, thr, noise_floor)
}

#[cfg(feature = "native")]
pub fn detect(audio: &[f32], p: &Params, silero: &mut Silero) -> Result<VadResult, String> {
    let total = audio.len();
    if total == 0 {
        return detect_with_probs(audio, p, &[]);
    }
    let n_win = (total + WINDOW - 1) / WINDOW;
    let mut windows = vec![0f32; n_win * WINDOW];
    windows[..total].copy_from_slice(audio);
    let (energy_db, lowband_db, flatness, split_points, thr, noise_floor) =
        compute_energy_and_splits(audio, p);

    let probs = if n_win > 3000 {
        silero.run_batched(&windows, &split_points)?
    } else {
        silero.run_single(&windows)?
    };
    detect_from_features(audio, &windows, p, probs, energy_db, lowband_db, flatness, thr, noise_floor)
}

/// Runs the full VAD post-processing pipeline from externally computed Silero probs (WASM host).
pub fn detect_with_probs(audio: &[f32], p: &Params, probs: &[f32]) -> Result<VadResult, String> {
    let total = audio.len();
    if total == 0 {
        return Ok(VadResult {
            segments: vec![],
            pauses: vec![],
            cut_points: vec![],
            noise_floor: -42.0,
            silence_threshold: -42.0,
            debug: DebugArrays {
                num_windows: 0,
                energy_db: vec![],
                lowband_db: vec![],
                flatness: vec![],
                pitch_ac: vec![],
                probs: vec![],
                speech_frame: vec![],
                smoothed: vec![],
                raw_intervals: vec![],
            },
        });
    }
    let n_win = (total + WINDOW - 1) / WINDOW;
    let mut windows = vec![0f32; n_win * WINDOW];
    windows[..total].copy_from_slice(audio);
    let (energy_db, lowband_db, flatness, _split_points, thr, noise_floor) =
        compute_energy_and_splits(audio, p);
    detect_from_features(audio, &windows, p, probs.to_vec(), energy_db, lowband_db, flatness, thr, noise_floor)
}

#[allow(clippy::too_many_arguments)]
fn detect_from_features(
    audio: &[f32],
    windows: &[f32],
    p: &Params,
    probs: Vec<f32>,
    energy_db: Vec<f32>,
    lowband_db: Vec<f32>,
    flatness: Vec<f32>,
    thr: f64,
    noise_floor: f64,
) -> Result<VadResult, String> {
    let total = audio.len();
    let dur = total as f64 / SR as f64;
    let n_win = (total + WINDOW - 1) / WINDOW;
    let mut planner = FftPlanner::<f32>::new();
    if probs.len() != n_win {
        return Err(format!("prob count {} != windows {}", probs.len(), n_win));
    }

    // ── 4. Tajweed guardian: pitch autocorrelation ───────────────────────
    let lag_min = (SR / 500).max(1);
    let lag_max = (WINDOW - 1).min(SR / 70);
    let mut pitch_ac = vec![0f32; n_win];
    let thr32 = thr as f32;
    let cand: Vec<usize> = (0..n_win)
        .filter(|&i| energy_db[i] > thr32 && probs[i] < p.silero_threshold)
        .collect();
    if !cand.is_empty() && lag_max > lag_min {
        let n2 = WINDOW * 2;
        let fwd = planner.plan_fft_forward(n2);
        let inv = planner.plan_fft_inverse(n2);
        let mut cb = vec![Complex::new(0f32, 0f32); n2];
        let mut power = vec![0f32; n2 / 2 + 1];
        for &i in &cand {
            let row = &windows[i * WINDOW..(i + 1) * WINDOW];
            for k in 0..WINDOW {
                cb[k] = Complex::new(row[k], 0.0);
            }
            for k in WINDOW..n2 {
                cb[k] = Complex::new(0.0, 0.0);
            }
            fwd.process(&mut cb);
            for k in 0..power.len() {
                power[k] = cb[k].re * cb[k].re + cb[k].im * cb[k].im;
            }
            // rebuild Hermitian full spectrum and inverse transform
            cb[0] = Complex::new(power[0], 0.0);
            for k in 1..power.len() - 1 {
                cb[k] = Complex::new(power[k], 0.0);
                cb[n2 - k] = Complex::new(power[k], 0.0);
            }
            cb[power.len() - 1] = Complex::new(power[power.len() - 1], 0.0);
            inv.process(&mut cb);
            let r0 = cb[0].re / n2 as f32 + 1e-12f32;
            let mut best = f32::NEG_INFINITY;
            for lag in lag_min..lag_max {
                let v = (cb[lag].re / n2 as f32) / r0;
                if v > best {
                    best = v;
                }
            }
            pitch_ac[i] = best;
        }
    }

    // ── 5. Frame decisions + hangover ────────────────────────────────────
    let madd_th = p.madd_periodicity_th;
    let mut speech_frame = vec![false; n_win];
    let mut is_deep = vec![false; n_win];
    let deep_floor = (-36.0f64).min(thr - 6.0) as f32;
    let ghunnah_e = (thr + 5.0) as f32;
    for i in 0..n_win {
        let is_madd = energy_db[i] > thr32 && pitch_ac[i] >= madd_th;
        let is_ghunnah = energy_db[i] > thr32 && lowband_db[i] > ghunnah_e && pitch_ac[i] >= 0.35f32;
        is_deep[i] = energy_db[i] <= deep_floor;
        speech_frame[i] = probs[i] >= p.silero_threshold || is_madd || is_ghunnah;
    }

    let frame_dur = WINDOW as f64 / SR as f64;
    let hangover_frames = ((p.hangover_s / frame_dur) as usize).max(1);
    let mut smoothed = speech_frame.clone();
    let mut sil_run = 0usize;
    for i in 0..n_win {
        if speech_frame[i] {
            sil_run = 0;
        } else if sil_run < hangover_frames && i > 0 && smoothed[i - 1] && !is_deep[i] {
            smoothed[i] = true;
            sil_run += 1;
        } else {
            sil_run += 1;
        }
    }

    // ── 6. Raw speech intervals ──────────────────────────────────────────
    let mut raw_intervals: Vec<(f64, f64)> = Vec::new();
    let mut seg_start: Option<usize> = None;
    for i in 0..n_win {
        if smoothed[i] && seg_start.is_none() {
            seg_start = Some(i);
        } else if !smoothed[i] {
            if let Some(s) = seg_start {
                let s_sec = (s * WINDOW) as f64 / SR as f64;
                let e_sec = (i * WINDOW) as f64 / SR as f64;
                if e_sec > s_sec {
                    raw_intervals.push((s_sec, e_sec));
                }
                seg_start = None;
            }
        }
    }
    if let Some(s) = seg_start {
        raw_intervals.push(((s * WINDOW) as f64 / SR as f64, dur));
    }

    if raw_intervals.is_empty() {
        return Ok(VadResult {
            segments: vec![Segment {
                segment_id: 1,
                raw_start: 0.0,
                raw_end: dur,
                padded_start: 0.0,
                padded_end: dur,
                start_sample: 0,
                end_sample: total,
            }],
            pauses: vec![],
            cut_points: vec![],
            noise_floor,
            silence_threshold: thr,
            debug: DebugArrays {
                num_windows: n_win,
                energy_db,
                lowband_db,
                flatness,
                pitch_ac,
                probs,
                speech_frame,
                smoothed,
                raw_intervals,
            },
        });
    }

    // ── 7. Closure bridging + acoustic gap validation ────────────────────
    let mut validated: Vec<(f64, f64)> = vec![raw_intervals[0]];
    for j in 1..raw_intervals.len() {
        let (prev_s, prev_e) = *validated.last().unwrap();
        let (cur_s, cur_e) = raw_intervals[j];
        let gap = cur_s - prev_e;
        if gap <= p.closure_max_s {
            *validated.last_mut().unwrap() = (prev_s, cur_e);
            continue;
        }
        let g_start = ((prev_e * SR as f64) as usize) / WINDOW;
        let g_end = (((cur_s * SR as f64) as usize) / WINDOW).min(n_win);
        let gap_frames = g_end as i64 - g_start as i64;
        if gap_frames <= 0 {
            *validated.last_mut().unwrap() = (prev_s, cur_e);
            continue;
        }
        let ge = &energy_db[g_start..g_end];
        let gp = &pitch_ac[g_start..g_end];
        let gf = &flatness[g_start..g_end];
        let min_e = ge.iter().cloned().fold(f32::INFINITY, f32::min) as f64;
        let mean_e = mean_f32(ge) as f64;
        let voiced: Vec<bool> = gp.iter().map(|v| *v >= madd_th).collect();
        let voiced_ratio = mean_bool(&voiced);
        let avg_flat = mean_f32(gf) as f64;
        let has_madd = voiced_ratio > 0.25 && mean_e > thr;
        let is_tonal = avg_flat < 0.25 && mean_e > thr;
        let no_drop = gap < 0.25 && min_e > thr + 6.0;
        if has_madd || is_tonal || no_drop {
            *validated.last_mut().unwrap() = (prev_s, cur_e);
        } else {
            validated.push((cur_s, cur_e));
        }
    }

    // ── 8. Pauses + model segments ───────────────────────────────────────
    package(&validated, &energy_db, WINDOW, dur, total, 0.15, p, thr, noise_floor, DebugArrays {
        num_windows: n_win,
        energy_db: energy_db.clone(),
        lowband_db,
        flatness,
        pitch_ac,
        probs,
        speech_frame,
        smoothed,
        raw_intervals,
    })
}

#[allow(clippy::too_many_arguments)]
fn package(
    bridged: &[(f64, f64)],
    energy: &[f32],
    step_samples: usize,
    dur: f64,
    total: usize,
    margin_ratio: f64,
    p: &Params,
    thr: f64,
    noise_floor: f64,
    debug: DebugArrays,
) -> Result<VadResult, String> {
    let mut pauses: Vec<Pause> = Vec::new();
    let mut cut_points: Vec<f64> = Vec::new();
    let mut merged: Vec<(f64, f64)> = Vec::new();

    for &(s, e) in bridged {
        if merged.is_empty() {
            merged.push((s, e));
            continue;
        }
        let (prev_s, prev_e) = *merged.last().unwrap();
        let gap = s - prev_e;
        if gap >= p.min_sakt_s {
            let p_type = if gap >= p.min_pause_s { "waqf" } else { "sakt" };
            let s_idx = (((prev_e * SR as f64) as usize) / step_samples).max(0);
            let e_idx = (((s * SR as f64) as usize) / step_samples).min(energy.len());
            let mut cut_point = round_dec((prev_e + s) / 2.0, 3);
            let mut min_e_val: Option<f64> = None;
            if e_idx > s_idx && !energy.is_empty() {
                let margin_frames = ((margin_ratio * (e_idx - s_idx) as f64) as usize).max(1);
                let scan_s = (e_idx - 1).min(s_idx + margin_frames);
                let scan_e = (e_idx - margin_frames).max(scan_s + 1);
                let valley = &energy[scan_s..scan_e];
                if !valley.is_empty() {
                    let mut off = 0usize;
                    for (k, v) in valley.iter().enumerate() {
                        if *v < valley[off] {
                            off = k;
                        }
                    }
                    min_e_val = Some(valley[off] as f64);
                    cut_point = round_dec(((scan_s + off) * step_samples) as f64 / SR as f64, 3);
                }
            }
            let interval = Pause {
                start: round_dec(prev_e, 3),
                end: round_dec(s, 3),
                duration: round_dec(gap, 3),
                pause_type: p_type.to_string(),
                min_energy_db: min_e_val,
                cut_point: Some(cut_point),
            };
            cut_points.push(round_dec(cut_point, 3));
            pauses.push(interval);
        }
        if gap < p.min_pause_s {
            *merged.last_mut().unwrap() = (prev_s, e);
        } else {
            merged.push((s, e));
        }
    }

    let enc_samples = (FRAME_STEP * SR as f64).round() as usize;
    let n_merged = merged.len();
    let mut segments = Vec::with_capacity(n_merged);
    for i in 0..n_merged {
        let (rs, re) = merged[i];
        let gb = if i > 0 { rs - merged[i - 1].1 } else { 10.0 };
        let ga = if i < n_merged - 1 { merged[i + 1].0 - re } else { 10.0 };
        let ps = 0.0f64.max(rs - p.max_pad_s.min(0.0f64.max(gb / 2.0)));
        let pe = dur.min(re + p.max_pad_s.min(0.0f64.max(ga / 2.0)));
        let s_samp = (((ps * SR as f64) / enc_samples as f64).floor() as usize) * enc_samples;
        let e_samp = total.min(
            (((pe * SR as f64) / enc_samples as f64).ceil() as usize) * enc_samples,
        );
        segments.push(Segment {
            segment_id: i + 1,
            raw_start: round_dec(rs, 3),
            raw_end: round_dec(re, 3),
            padded_start: round_dec(s_samp as f64 / SR as f64, 4),
            padded_end: round_dec(e_samp as f64 / SR as f64, 4),
            start_sample: s_samp,
            end_sample: e_samp,
        });
    }

    Ok(VadResult {
        segments,
        pauses,
        cut_points,
        noise_floor,
        silence_threshold: thr,
        debug,
    })
}
