//! Speech and pauses from the recording's acoustics and Silero's speech probabilities (src/vad.py).

use super::{spectrum::FBANK_BANDS, SAMPLE_RATE};
use crate::math::{argmin, mean, min, nearest, percentile, power, r3, round};
use rustfft::{num_complex::Complex, FftPlanner};
use serde::{Deserialize, Serialize};

/// Samples per analysis window.
pub const WINDOW: usize = 512;
const SPEECH: f32 = 0.45;
const VOICED: f32 = 0.45;
const MIN_PAUSE_S: f64 = 0.20;
const MIN_SAKT_S: f64 = 0.16;
const MAX_CLOSURE_S: f64 = 0.14;
const HANGOVER: usize = 2;

/// Speech to transcribe, padded and aligned to the encoder's 40 ms frames.
#[derive(Default, Serialize, Deserialize)]
pub struct Segment {
    pub start: f64,
    pub end: f64,
}

impl Segment {
    /// The part of the recording's fbank this segment covers.
    pub fn frames<'a>(&self, fbank: &'a [f32]) -> &'a [f32] {
        let frame = |t: f64| (nearest(t * 100.0) as usize * FBANK_BANDS).min(fbank.len());
        &fbank[frame(self.start)..frame(self.end).max(frame(self.start))]
    }
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Pause {
    pub start: f64,
    pub end: f64,
    pub duration: f64,
    #[serde(rename = "type")]
    pub kind: String,
    /// The quietest moment, where the audio can be cut.
    pub cut_point: f64,
    pub min_energy_db: f64,
}

/// What each window sounds like, measured before Silero runs.
pub struct Features {
    pub windows: Vec<f32>,
    /// Where long audio is split into parallel streams: the first window of each, then the end.
    pub splits: Vec<usize>,
    energy: Vec<f32>,
    lowband: Vec<f32>,
    flatness: Vec<f32>,
    threshold: f64,
}

/// Level in dBFS.
pub fn level(x: &[f32]) -> f32 {
    20.0 * (power(x) + 1e-12).sqrt().max(1e-5).log10()
}

fn complex(row: &[f32], size: usize) -> Vec<Complex<f32>> {
    row.iter().copied().chain(std::iter::repeat(0.0)).take(size).map(|v| Complex::new(v, 0.0)).collect()
}

pub fn features(audio: &[f32]) -> Features {
    let mut windows = audio.to_vec();
    windows.resize(audio.len().div_ceil(WINDOW) * WINDOW, 0.0);
    let fft = FftPlanner::new().plan_fft_forward(WINDOW);
    let (mut energy, mut lowband, mut flatness) = (Vec::new(), Vec::new(), Vec::new());
    for row in windows.chunks_exact(WINDOW) {
        let mut spectrum = complex(row, WINDOW);
        fft.process(&mut spectrum);
        let magnitude: Vec<f32> = spectrum[..=WINDOW / 2].iter().map(|c| c.norm_sqr().sqrt()).collect();
        let log: Vec<f32> = magnitude[1..].iter().map(|v| (v + 1e-12).ln()).collect();
        energy.push(level(row));
        lowband.push(level(&magnitude[3..17])); // 100 to 500 Hz
        flatness.push(mean(&log).exp() / (mean(&magnitude[1..]) + 1e-12));
    }

    let count = energy.len();
    let threshold =
        if count == 0 { -42.0 } else { (percentile(&energy, 5.0) + 4.0).min(percentile(&energy, 85.0) - 8.0) };
    let mut splits = vec![0];
    let mut target = 4000;
    while count > 3000 && target < count - 500 {
        let from = target - 400;
        let split = from + argmin(&energy[from..(target + 400).min(count)]);
        splits.push(split);
        target = split + 4000;
    }
    splits.push(count);
    Features { windows, splits, energy, lowband, flatness, threshold }
}

/// Strongest autocorrelation at a pitch between 70 and 500 Hz: how voiced each quiet window sounds.
fn pitch(f: &Features, probs: &[f32]) -> Vec<f32> {
    const N: usize = 2 * WINDOW;
    let mut planner = FftPlanner::new();
    let (forward, inverse) = (planner.plan_fft_forward(N), planner.plan_fft_inverse(N));
    let voicing = |(i, row): (usize, &[f32])| {
        if f.energy[i] <= f.threshold as f32 || probs[i] >= SPEECH {
            return 0.0;
        }
        let mut buf = complex(row, N);
        forward.process(&mut buf);
        for k in 0..=WINDOW {
            buf[k] = Complex::new(buf[k].norm_sqr(), 0.0);
            buf[(N - k) % N] = buf[k];
        }
        inverse.process(&mut buf);
        let ac: Vec<f32> = buf.iter().map(|c| c.re / N as f32).collect();
        ac[32..228].iter().map(|v| v / (ac[0] + 1e-12)).fold(f32::NEG_INFINITY, f32::max)
    };
    f.windows.chunks_exact(WINDOW).enumerate().map(voicing).collect()
}

/// The first window at or before a time.
fn window_at(seconds: f64) -> usize {
    (seconds * SAMPLE_RATE) as usize / WINDOW
}

fn window_time(window: usize) -> f64 {
    (window * WINDOW) as f64 / SAMPLE_RATE
}

/// Splits the recording into speech segments and the pauses between them.
pub fn segment(audio: &[f32], f: &Features, probs: &[f32]) -> Result<(Vec<Segment>, Vec<Pause>), String> {
    let (count, duration) = (f.energy.len(), audio.len() as f64 / SAMPLE_RATE);
    if probs.len() != count {
        return Err(format!("prob count {} != windows {count}", probs.len()));
    }
    if count == 0 {
        return Ok(Default::default());
    }
    let (pitch, threshold) = (pitch(f, probs), f.threshold);

    // A held vowel or a nasal is speech even where Silero hears none.
    let (loud, nasal, deep) = (threshold as f32, (threshold + 5.0) as f32, (threshold - 6.0).min(-36.0) as f32);
    let (mut silent, mut opened) = (0, None);
    let mut speech: Vec<(f64, f64)> = Vec::new();
    for i in 0..count {
        let held = pitch[i] >= VOICED || (f.lowband[i] > nasal && pitch[i] >= 0.35);
        let mut on = probs[i] >= SPEECH || (f.energy[i] > loud && held);
        silent = if on { 0 } else { silent + 1 };
        on |= silent <= HANGOVER && opened.is_some() && f.energy[i] > deep;
        match opened {
            None if on => opened = Some(i),
            Some(start) if !on => {
                speech.push((window_time(start), window_time(i)));
                opened = None;
            }
            _ => {}
        }
    }
    speech.extend(opened.map(|start| (window_time(start), duration)));
    if speech.is_empty() {
        return Ok((vec![Segment { start: 0.0, end: duration }], Vec::new()));
    }

    // Bridge plosive closures and the gaps that still sound voiced.
    let mut bridged: Vec<(f64, f64)> = Vec::new();
    for (start, end) in speech {
        if let Some(last) = bridged.last_mut() {
            let (gap, a, b) = (start - last.1, window_at(last.1), window_at(start).min(count));
            let voiced = || {
                let (quietest, average) = (min(&f.energy[a..b]) as f64, mean(&f.energy[a..b]) as f64);
                let ratio = pitch[a..b].iter().filter(|v| **v >= VOICED).count() as f64 / (b - a) as f64;
                let tonal = (mean(&f.flatness[a..b]) as f64) < 0.25;
                average > threshold && (ratio > 0.25 || tonal) || gap < 0.25 && quietest > threshold + 6.0
            };
            if gap <= MAX_CLOSURE_S || b <= a || voiced() {
                last.1 = end;
                continue;
            }
        }
        bridged.push((start, end));
    }

    let mut pauses = Vec::new();
    let mut merged: Vec<(f64, f64)> = Vec::new();
    for (start, end) in bridged {
        let Some(last) = merged.last_mut() else {
            merged.push((start, end));
            continue;
        };
        let gap = start - last.1;
        if gap >= MIN_SAKT_S {
            let (a, b) = (window_at(last.1), window_at(start).min(count));
            let margin = ((0.15 * (b - a) as f64) as usize).max(1);
            let from = (b - 1).min(a + margin);
            let lowest = from + argmin(&f.energy[from..(b - margin).max(from + 1)]);
            pauses.push(Pause {
                start: r3(last.1),
                end: r3(start),
                duration: r3(gap),
                kind: (if gap >= MIN_PAUSE_S { "waqf" } else { "sakt" }).into(),
                cut_point: r3(window_time(lowest)),
                min_energy_db: round(f.energy[lowest] as f64, 1),
            });
        }
        if gap < MIN_PAUSE_S {
            last.1 = end;
        } else {
            merged.push((start, end));
        }
    }

    // Pad into half of each neighbouring gap, at most 250 ms, out to whole encoder frames.
    let pad = |gap: f64| (gap / 2.0).clamp(0.0, 0.25);
    let frames = |t: f64| t * SAMPLE_RATE / 640.0;
    let segments = merged.iter().enumerate().map(|(i, &(start, end))| {
        let before = if i > 0 { start - merged[i - 1].1 } else { 10.0 };
        let after = merged.get(i + 1).map_or(10.0, |next| next.0 - end);
        let first = frames((start - pad(before)).max(0.0)).floor() * 640.0;
        let last = (frames((end + pad(after)).min(duration)).ceil() * 640.0).min(audio.len() as f64);
        Segment { start: round(first / SAMPLE_RATE, 4), end: round(last / SAMPLE_RATE, 4) }
    });
    Ok((segments.collect(), pauses))
}
