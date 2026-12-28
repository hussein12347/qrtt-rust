//! Borders where the spectrum changes most (`find_wasl_spectral_boundary`, `find_idgham_release_boundary`).

use crate::audio::spectrum::{log_mel_40ms, MEL_BANDS};
use crate::math::{argmax, mean, min, nearest, pairwise_sum, r3};
use crate::model::FRAME;

type Row = [f32; MEL_BANDS];

/// The vowel energy of a frame: its middle bands.
fn voice(row: &Row) -> f32 {
    mean(&row[3..18])
}

/// The split into two parts that each differ least from their own mean.
fn change_point(rows: &[Row]) -> usize {
    let mut sums = vec![([0f32; MEL_BANDS], 0f64)];
    for row in rows {
        let (sum, squares) = sums[sums.len() - 1];
        let square = pairwise_sum(&row.map(|v| v * v)) as f64;
        sums.push((std::array::from_fn(|c| sum[c] + row[c]), squares + square));
    }
    let norm = |v: &Row| v.iter().fold(0f32, |s, x| s + x * x) as f64;
    let (total, squares) = sums[rows.len()];
    let error = |t: usize| {
        let (left, left_squares) = &sums[t];
        let right: Row = std::array::from_fn(|c| total[c] - left[c]);
        (left_squares - norm(left) / t as f64)
            + ((squares - left_squares) - norm(&right) / (rows.len() - t) as f64)
    };
    (1..rows.len()).map(|t| (t, error(t))).fold((1, f64::INFINITY), |a, b| if b.1 < a.1 { b } else { a }).0
}

/// Where the next word starts after a phoneme that runs into it.
pub fn wasl_boundary(audio: &[f32], peak: f64, next_start: f64) -> Option<f64> {
    let first = (nearest(peak / FRAME) + 1).max(0);
    let last = (next_start / FRAME + 1e-6).floor() as i64;
    if last - first < 3 {
        return None;
    }
    let rows = log_mel_40ms(audio, first as usize, last as usize).filter(|rows| rows.len() >= 3)?;
    let voices: Vec<f32> = rows.iter().map(voice).collect();
    // Skip a vowel that swells and fades before the change.
    let (mut from, reach) = (0, 5.min(rows.len() - 3));
    let peak = if reach >= 2 { argmax(&voices[..reach]) } else { 0 };
    if peak > 0 && voices[peak] - voices[0] > 0.6 {
        let after = min(&voices[peak + 1..rows.len().min(peak + 5)]);
        if min(&voices[..peak]) >= voices[0] - 0.15 && voices[peak] - after > 0.4 {
            from = peak;
        }
    }
    let to = if rows.len() - from < 3 { rows.len() } else { rows.len().min(from + 9) };
    Some(r3((first as usize + from + change_point(&rows[from..to])) as f64 * FRAME))
}

/// Where a merged consonant (idgham) is released into the vowel.
pub fn idgham_release(audio: &[f32], start: f64, end: f64, horizon: f64, nasal: bool) -> Option<f64> {
    let first = nearest(start / FRAME).max(0) as usize;
    let last = nearest(end.min(start + horizon) / FRAME).max(0) as usize;
    let rows = log_mel_40ms(audio, first, last)?;
    let voices: Vec<f32> = rows.iter().map(voice).collect();
    let (peak, end) = (argmax(&voices), rows.len() - 1);
    let falls = peak >= 1 && peak < end && voices[peak] - voices[end] >= 1.2;
    let rows = if falls { &rows[..2.max(peak + 1)] } else { &rows[..] };
    let split = change_point(rows);
    if nasal {
        let middle = |rows: &[Row]| mean(&rows.iter().flat_map(|r| &r[3..18]).copied().collect::<Vec<_>>());
        let rise = (middle(&rows[split..]) - middle(&rows[..split])) as f64;
        if peak == 0 && (voices[0] - voices[end]) as f64 >= 0.60 && rise <= -0.45 {
            return None;
        }
        let before = if first >= 2 { log_mel_40ms(audio, first - 2, first + 1) } else { None };
        let rising = |b: &Vec<Row>| b.len() >= 3 && (voice(&b[2]) - voice(&b[0])) as f64 >= 0.60;
        if rise <= 0.30 && before.as_ref().is_some_and(rising) {
            return None;
        }
    }
    Some(r3((first + split) as f64 * FRAME + 0.020))
}
