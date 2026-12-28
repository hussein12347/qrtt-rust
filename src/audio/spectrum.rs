//! Spectral features: the CTC model's 80-band fbank (src/transcriber.py `_numpy_kaldi_fbank`) and the
//! 23-band log-mel and loudness curves the aligner places its borders with (src/aligner/ctc_aligner.py).

use super::SAMPLE_RATE;
use crate::math::{mean, nearest, power};
use std::sync::OnceLock;

const N_FFT: usize = 512;
const BINS: usize = N_FFT / 2 + 1;
/// 25 ms windows, 10 ms apart.
const WINDOW: usize = 400;
const HOP: usize = 160;
pub const FBANK_BANDS: usize = 80;
pub const MEL_BANDS: usize = 23;

/// Real FFT of a frame padded to 512 samples, as (re, im) rounded to float32.
#[cfg(not(target_arch = "wasm32"))]
fn rfft(frame: impl Iterator<Item = f32>) -> [(f32, f32); BINS] {
    extern "C" {
        fn qrtt_rfft_f64(input: *const f64, n: u64, re: *mut f64, im: *mut f64) -> i32;
    }
    let (mut input, mut re, mut im) = ([0f64; N_FFT], [0f64; BINS], [0f64; BINS]);
    input.iter_mut().zip(frame).for_each(|(x, v)| *x = v as f64);
    unsafe { qrtt_rfft_f64(input.as_ptr(), N_FFT as u64, re.as_mut_ptr(), im.as_mut_ptr()) };
    std::array::from_fn(|i| (re[i] as f32, im[i] as f32))
}

#[cfg(target_arch = "wasm32")]
fn rfft(frame: impl Iterator<Item = f32>) -> [(f32, f32); BINS] {
    use rustfft::{num_complex::Complex, Fft, FftPlanner};
    static FFT: OnceLock<std::sync::Arc<dyn Fft<f64>>> = OnceLock::new();
    let mut buf = [Complex::new(0f64, 0.0); N_FFT];
    buf.iter_mut().zip(frame).for_each(|(x, v)| x.re = v as f64);
    FFT.get_or_init(|| FftPlanner::new().plan_fft_forward(N_FFT)).process(&mut buf);
    std::array::from_fn(|i| (buf[i].re as f32, buf[i].im as f32))
}

/// numpy's float32 logarithm (loops_exponent_log.dispatch.c.src), which is not libm's.
pub fn log(x: f32) -> f32 {
    const P: [f32; 6] = [2.589_979_2e-2, 3.808_837_7e-1, 1.480_000_6, 2.112_677_6, 1.0, 0.0];
    const Q: [f32; 6] = [5.875_095_4e-3, 1.546_476_4e-1, 9.864_943e-1, 2.453_006, 2.612_677_6, 1.0];
    let (x, scale) = if x >= f32::MIN_POSITIVE { (x, 126) } else { (x * 1.267_650_6e30, 226) };
    let bits = x.to_bits();
    let mut e = ((bits >> 23) & 0xff) as i32 - scale;
    let mut m = f32::from_bits((bits & 0x7f_ffff) | (126 << 23));
    if m <= std::f32::consts::FRAC_1_SQRT_2 {
        m += m;
        e -= 1;
    }
    m -= 1.0;
    let poly = |c: [f32; 6]| c[1..].iter().fold(c[0], |acc, &k| acc.mul_add(m, k));
    (e as f32).mul_add(std::f32::consts::LN_2, poly(P) / poly(Q))
}

/// The log energy of each filter band. numpy's dot product uses fused multiply-adds.
fn log_bands<const N: usize>(spectrum: &[f32], floor: f32, weight: impl Fn(usize, usize) -> f32) -> [f32; N] {
    std::array::from_fn(|band| {
        log(spectrum.iter().enumerate().fold(0f32, |acc, (i, p)| p.mul_add(weight(band, i), acc)).max(floor))
    })
}

/// The CTC model's input: 80 log-mel bands every 10 ms.
pub fn fbank(wave: &[f32]) -> Vec<f32> {
    // The Povey window, then the mel weights of each FFT bin.
    static TABLES: OnceLock<Vec<f32>> = OnceLock::new();
    let (window, mel) = TABLES
        .get_or_init(|| {
            let raw = include_bytes!("fbank.f32").chunks_exact(4);
            raw.map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
        })
        .split_at(WINDOW);
    let n = wave.len() as i64;
    let sample = |i: i64| {
        let k = i.rem_euclid((2 * (n - 1)).max(1));
        wave[(if k >= n { 2 * (n - 1) - k } else { k }) as usize]
    };
    let mut out = Vec::new();
    for f in 0..(wave.len() + HOP / 2) / HOP {
        let start = (f * HOP) as i64 - ((WINDOW - HOP) / 2) as i64;
        let mut frame: Vec<f32> = (start..start + WINDOW as i64).map(sample).collect();
        let dc = mean(&frame);
        frame.iter_mut().for_each(|v| *v -= dc);
        for k in (0..WINDOW).rev() {
            frame[k] = (frame[k] - 0.97 * frame[k.saturating_sub(1)]) * window[k];
        }
        let spectrum = rfft(frame.into_iter()).map(|(re, im)| re * re + im * im);
        out.extend(log_bands::<FBANK_BANDS>(&spectrum[..BINS - 1], f32::EPSILON, |band, i| {
            mel[i * FBANK_BANDS + band]
        }));
    }
    out
}

/// Loudness in dBFS of every full block of `step` samples.
pub fn loudness(audio: &[f32], step: usize) -> Vec<f32> {
    audio.chunks_exact(step).map(|x| 20.0 * (log((power(x) + 1e-12).sqrt() + 1e-12) * 0.434_294_5)).collect()
}

/// The aligner's Hann window and 23 triangular mel filters.
fn mel_tables() -> &'static (Vec<f32>, Vec<[f32; BINS]>) {
    static TABLES: OnceLock<(Vec<f32>, Vec<[f32; BINS]>)> = OnceLock::new();
    TABLES.get_or_init(|| {
        let turn = 2.0 * std::f64::consts::PI;
        let hann = (0..WINDOW).map(|n| (0.5 - 0.5 * (turn * n as f64 / (WINDOW as f64 - 1.0)).cos()) as f32);
        let mel = |hz: f64| 2595.0 * (1.0 + hz / 700.0).log10();
        let (lo, hi) = (mel(20.0), mel(7600.0));
        let bin = |i: usize| {
            let m = if i == 24 { hi } else { i as f64 * ((hi - lo) / 24.0) + lo };
            ((N_FFT as f64 + 1.0) * (700.0 * (10f64.powf(m / 2595.0) - 1.0)) / SAMPLE_RATE).floor() as i64
        };
        let filter = |m: usize| {
            let (a, b, c) = (bin(m), bin(m + 1), bin(m + 2));
            std::array::from_fn(|k| match k as i64 {
                k if (a..b).contains(&k) => ((k - a) as f64 / (b - a) as f64) as f32,
                k if (b..c).contains(&k) => ((c - k) as f64 / (c - b) as f64) as f32,
                _ => 0.0,
            })
        };
        (hann.collect(), (0..MEL_BANDS).map(filter).collect())
    })
}

/// 23 log-mel bands of `count` windows, 10 ms apart.
fn log_mel(audio: &[f32], start: usize, count: usize) -> Vec<[f32; MEL_BANDS]> {
    let (hann, filters) = mel_tables();
    let frame = |t: usize| {
        let samples = &audio[start + t * HOP..][..WINDOW];
        // numpy's complex64 abs, then squared.
        let spectrum = rfft(samples.iter().zip(hann).map(|(x, w)| x * w)).map(|(re, im)| {
            let (big, small) = (re.abs().max(im.abs()), re.abs().min(im.abs()));
            let ratio = small / big;
            let abs = if big == 0.0 { 0.0 } else { big * ratio.mul_add(ratio, 1.0).sqrt() };
            abs * abs
        });
        log_bands(&spectrum, 1e-10, |band, i| filters[band][i])
    };
    (0..count).map(frame).collect()
}

/// Mean log-mel energy of some bands every 10 ms from `start_s` to `end_s`, with its first 10 ms index.
pub fn band_energy(
    audio: &[f32],
    start_s: f64,
    end_s: f64,
    bands: std::ops::Range<usize>,
) -> Option<(usize, Vec<f32>)> {
    let first = nearest(start_s / 0.010).max(0) as usize;
    let count = nearest(((end_s - start_s) / 0.010).max(1.0)) as usize;
    if first * HOP + (count - 1) * HOP + WINDOW > audio.len() {
        return None;
    }
    let mel = log_mel(audio, first * HOP, count);
    Some((first, mel.iter().map(|row| mean(&row[bands.clone()])).collect()))
}

/// Log-mel averaged over each 40 ms frame of `f0..f1`; at least two frames.
pub fn log_mel_40ms(audio: &[f32], f0: usize, f1: usize) -> Option<Vec<[f32; MEL_BANDS]>> {
    const STEP: usize = 4 * HOP;
    // The last of the four windows of a frame reaches past it.
    const TAIL: usize = 3 * HOP + WINDOW;
    let f1 = f1.min(audio.len().saturating_sub(TAIL - STEP) / STEP);
    if f1 < f0 + 2 {
        return None;
    }
    let mel = log_mel(audio, f0 * STEP, (f1 - f0) * 4);
    let average =
        |rows: &[[f32; MEL_BANDS]]| std::array::from_fn(|m| (rows[0][m] + rows[1][m] + rows[2][m] + rows[3][m]) / 4.0);
    Some(mel.chunks_exact(4).map(average).collect())
}
