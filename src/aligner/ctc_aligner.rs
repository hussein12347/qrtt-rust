//! CTC Viterbi forced alignment, the raw trellis stage.
//!
//! Mirrors src/aligner/ctc_aligner.py: adaptive banding (peak guided), the forward
//! trellis, then backtracking with per-phoneme boundary and peak extraction.

pub const BAND_LIMIT: usize = 512;
const NEG: f32 = -1e30;
const NEG_LIMIT: f32 = -1e29;

pub struct CoreOut {
    pub l: usize,
    pub band_width: usize,
    pub s_base: Vec<i32>,
    pub raw_starts: Vec<i32>,
    pub raw_ends: Vec<i32>,
    pub peak_frames: Vec<i32>,
    pub peak_conf: Vec<f32>,
}

/// numpy.linspace(start, stop, num) cast to int32.
fn linspace_i32(start: f64, stop: f64, num: usize) -> Vec<i32> {
    let mut out = Vec::with_capacity(num);
    if num == 0 {
        return out;
    }
    if num == 1 {
        out.push(start as i32);
        return out;
    }
    let step = (stop - start) / (num as f64 - 1.0);
    for i in 0..num {
        let v = (i as f64) * step + start;
        out.push(v as i32);
    }
    let last = out.len() - 1;
    out[last] = stop as i32;
    out
}

/// numpy.interp for a strictly increasing xp.
fn interp(x: &[f64], xp: &[f64], fp: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(x.len());
    let m = xp.len();
    if m == 0 {
        return vec![0.0; x.len()];
    }
    if m == 1 {
        return vec![fp[0]; x.len()];
    }
    let slopes: Vec<f64> = (1..m).map(|i| (fp[i] - fp[i - 1]) / (xp[i] - xp[i - 1])).collect();
    for &v in x {
        if v < xp[0] {
            out.push(fp[0]);
            continue;
        }
        if v > xp[m - 1] {
            out.push(fp[m - 1]);
            continue;
        }
        // largest i with xp[i] <= v
        let mut lo = 0usize;
        let mut hi = m - 1;
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if xp[mid] <= v {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        if v == xp[lo] {
            out.push(fp[lo]);
        } else {
            out.push(fp[lo] + slopes[lo] * (v - xp[lo]));
        }
    }
    out
}

pub fn align_core(
    lp: &[f32],
    vocab: usize,
    total_frames: usize,
    token_ids: &[i32],
    b_id: i32,
    blank_penalty: f32,
    peaks: &[i32],
) -> CoreOut {
    let n = token_ids.len();
    let l = 2 * n + 1;
    let mut s_array = vec![b_id; l];
    for (k, &t) in token_ids.iter().enumerate() {
        s_array[2 * k + 1] = t;
    }
    let mut skip_mask = vec![0u8; l];
    if n > 1 {
        for i in 1..n {
            if token_ids[i] != token_ids[i - 1] {
                skip_mask[2 * i + 1] = 1;
            }
        }
    }

    let (band_width, s_base): (usize, Vec<i32>) = if l > BAND_LIMIT {
        let bw = BAND_LIMIT;
        let mut pk_frames: Vec<f64> = Vec::new();
        let mut pk_states: Vec<f64> = Vec::new();
        let mut last_pk: i32 = -1;
        for k in 0..n {
            let pk = peaks[k];
            if pk > last_pk {
                pk_frames.push(pk as f64);
                pk_states.push((2 * k + 1) as f64);
                last_pk = pk;
            }
        }
        let guide: Vec<i32> = if pk_frames.len() < 2 {
            linspace_i32(0.0, (l - 1) as f64, total_frames)
        } else {
            let x: Vec<f64> = (0..total_frames).map(|i| i as f64).collect();
            interp(&x, &pk_frames, &pk_states).iter().map(|&v| v as i32).collect()
        };
        let hi = if l > bw { (l - bw) as i32 } else { 0 };
        let base: Vec<i32> = guide
            .iter()
            .map(|&g| {
                let v = g - (bw / 2) as i32;
                v.max(0).min(hi)
            })
            .collect();
        (bw, base)
    } else {
        (l, vec![0; total_frames])
    };

    let mut backtrack = vec![0u8; total_frames * band_width];
    let mut v_prev = vec![NEG; l];
    let mut v_curr = vec![NEG; l];
    v_prev[0] = lp[s_array[0] as usize];
    if l > 1 {
        v_prev[1] = lp[s_array[1] as usize];
    }
    for t in 1..total_frames {
        let base = s_base[t] as usize;
        let reach_min = (l as isize - 2 * (total_frames as isize - t as isize) - 2).max(0) as usize;
        let reach_max = l.min(2 * t + 2);
        let s_start = base.max(reach_min);
        let s_end = l.min(base + band_width).min(reach_max);
        let clear_lo = base.saturating_sub(2);
        let clear_hi = l.min(base + band_width + 2);
        for v in v_curr[clear_lo..clear_hi].iter_mut() {
            *v = NEG;
        }
        for s in s_start..s_end {
            let c0 = v_prev[s];
            let c1 = if s > 0 { v_prev[s - 1] } else { NEG };
            let c2 = if skip_mask[s] == 1 && s >= 2 { v_prev[s - 2] } else { NEG };
            let mut max_v = c0;
            let mut best: u8 = 0;
            if c1 > max_v {
                max_v = c1;
                best = 1;
            }
            if c2 > max_v {
                max_v = c2;
                best = 2;
            }
            backtrack[t * band_width + (s - base)] = best;
            if max_v > NEG_LIMIT {
                let tok = s_array[s];
                let mut emit = lp[t * vocab + tok as usize];
                if tok == b_id {
                    emit -= blank_penalty;
                }
                v_curr[s] = max_v + emit;
            }
        }
        std::mem::swap(&mut v_prev, &mut v_curr);
    }

    // backtrack
    let mut curr_s = l - 1;
    if l > 1 && v_prev[l - 2] > v_prev[l - 1] {
        curr_s = l - 2;
    }
    if v_prev[curr_s] <= NEG_LIMIT {
        let mut best = NEG;
        for s in (0..l).rev() {
            if v_prev[s] > best {
                best = v_prev[s];
                curr_s = s;
            }
        }
    }
    let mut state_path = vec![0i32; total_frames];
    for t in (0..total_frames).rev() {
        state_path[t] = curr_s as i32;
        if t > 0 {
            let base = s_base[t] as usize;
            let step: i32 = if curr_s >= base && curr_s < base + band_width {
                backtrack[t * band_width + (curr_s - base)] as i32
            } else if curr_s > base + band_width - 1 {
                1
            } else {
                0
            };
            curr_s = (curr_s as i32 - step).max(0) as usize;
        }
    }

    let mut raw_starts = vec![-1i32; n];
    let mut raw_ends = vec![-1i32; n];
    for t in 0..total_frames {
        let s = state_path[t];
        if s % 2 == 1 {
            let k = (s / 2) as usize;
            if k < n {
                if raw_starts[k] == -1 {
                    raw_starts[k] = t as i32;
                }
                raw_ends[k] = t as i32 + 1;
            }
        }
    }

    let mut peak_frames = vec![0i32; n];
    let mut peak_conf = vec![0f32; n];
    for k in 0..n {
        let s_f = raw_starts[k];
        let e_f = raw_ends[k];
        let tok = token_ids[k] as usize;
        if s_f != -1 {
            let mut best_f = s_f as usize;
            let mut max_lp = NEG;
            for f in s_f as usize..e_f as usize {
                if state_path[f] == (2 * k + 1) as i32 {
                    let v = lp[f * vocab + tok];
                    if v > max_lp {
                        max_lp = v;
                        best_f = f;
                    }
                }
            }
            peak_frames[k] = best_f as i32;
            let mut runner = NEG;
            for c in 0..vocab {
                if c != tok {
                    let v = lp[best_f * vocab + c];
                    if v > runner {
                        runner = v;
                    }
                }
            }
            let diff = max_lp - runner;
            peak_conf[k] = if diff > 0.1 { diff } else { 0.1 };
        } else {
            peak_frames[k] = -1;
            peak_conf[k] = 0.5;
        }
    }

    CoreOut { l, band_width, s_base, raw_starts, raw_ends, peak_frames, peak_conf }
}

// ---------------------------------------------------------------------------
// Acoustic helpers used by the boundary refinement passes.
// ---------------------------------------------------------------------------

use crate::transcriber::{npy_logf, rfft_f64};
use crate::np;

const SR_F: f64 = 16000.0;

/// numpy.hanning(m) as float32.
pub fn hanning(m: usize) -> Vec<f32> {
    (0..m)
        .map(|n| {
            let v = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / (m as f64 - 1.0)).cos();
            v as f32
        })
        .collect()
}

/// The 23-bin triangular log-mel filterbank the aligner builds (23 x 257).
pub fn mel_filterbank_23(n_fft: usize, sr: f64) -> Vec<f32> {
    let hz2mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
    let mel2hz = |m: f64| 700.0 * (10f64.powf(m / 2595.0) - 1.0);
    let a = hz2mel(20.0);
    let b = hz2mel(7600.0);
    let step = (b - a) / 24.0;
    let mut bins: Vec<i64> = Vec::with_capacity(25);
    for i in 0..25 {
        let m = if i == 24 { b } else { i as f64 * step + a };
        bins.push(((n_fft as f64 + 1.0) * mel2hz(m) / sr).floor() as i64);
    }
    let nb = n_fft / 2 + 1;
    let mut fb = vec![0f32; 23 * nb];
    for m in 1..24 {
        let (f0, f1, f2) = (bins[m - 1], bins[m], bins[m + 1]);
        for k in f0..f1 {
            let v = (k - f0) as f64 / 1i64.max(f1 - f0) as f64;
            fb[(m - 1) * nb + k as usize] = v as f32;
        }
        for k in f1..f2 {
            let v = (f2 - k) as f64 / 1i64.max(f2 - f1) as f64;
            fb[(m - 1) * nb + k as usize] = v as f32;
        }
    }
    fb
}

fn log10_f32(x: f32) -> f32 {
    npy_logf(x) * 0.4342944819032518f32
}

/// Frame-aligned RMS energy in dBFS (numpy float32 arithmetic throughout).
pub fn frame_rms_db(audio: &[f32], frame_step_s: f64, sr: f64) -> Vec<f32> {
    let step = (frame_step_s * sr).round() as usize;
    if step == 0 {
        return Vec::new();
    }
    let nf = audio.len() / step;
    let mut out = Vec::with_capacity(nf);
    let mut sq = vec![0f32; step];
    for i in 0..nf {
        let x = &audio[i * step..(i + 1) * step];
        for (d, s) in sq.iter_mut().zip(x.iter()) {
            *d = *s * *s;
        }
        let m = np::mean_f32(&sq);
        let v = (m + 1e-12f32).sqrt() + 1e-12f32;
        out.push(20.0f32 * log10_f32(v));
    }
    out
}

/// |X|^2 the way numpy computes np.abs(z)**2 for a complex64 spectrum.
fn power_from_rfft(frame: &[f32], n_fft: usize, re: &mut [f64], im: &mut [f64], fft_in: &mut [f64], out: &mut [f32]) {
    for (i, v) in frame.iter().enumerate() {
        fft_in[i] = *v as f64;
    }
    for v in fft_in.iter_mut().skip(frame.len()) {
        *v = 0.0;
    }
    rfft_f64(&fft_in[..n_fft], re, im);
    for i in 0..out.len() {
        let rf = re[i] as f32;
        let imf = im[i] as f32;
        // numpy complex64 np.abs (AVX512/AVX2 loop): max * sqrt(fma(min/max, min/max, 1)); verified bit-identical.
        let (ax, ay) = (rf.abs(), imf.abs());
        let (mx, mn) = (ax.max(ay), ax.min(ay));
        let mag = if mx == 0.0 { 0.0f32 } else { let rt = mn / mx; mx * rt.mul_add(rt, 1.0f32).sqrt() };
        out[i] = mag * mag;
    }
}

/// Mean 10 ms log-mel energy over `band_lo..band_hi` for the window [start_s, end_s].
pub fn mel_band(
    audio: &[f32],
    start_s: f64,
    end_s: f64,
    band_lo: usize,
    band_hi: usize,
) -> (usize, Option<Vec<f32>>) {
    let hop = (0.010 * SR_F).round() as usize;
    let win = (0.025 * SR_F).round() as usize;
    let i0 = ((start_s / 0.010).round_ties_even() as i64).max(0) as usize;
    let s0 = i0 * hop;
    let n_f = (1.0f64.max((end_s - start_s) / 0.010).round_ties_even()) as usize;
    let s1 = s0 + (n_f - 1) * hop + win;
    if s1 > audio.len() || s1 - s0 < win {
        return (i0, None);
    }
    let fb = mel_filterbank_23(512, SR_F);
    let hann = hanning(win);
    let nb = 512 / 2 + 1;
    let mut re = vec![0f64; nb];
    let mut im = vec![0f64; nb];
    let mut fft_in = vec![0f64; 512];
    let mut spec = vec![0f32; nb];
    let mut frame = vec![0f32; win];
    let mut out = Vec::with_capacity(n_f);
    for t in 0..n_f {
        let base = s0 + t * hop;
        for k in 0..win {
            frame[k] = audio[base + k] * hann[k];
        }
        power_from_rfft(&frame, 512, &mut re, &mut im, &mut fft_in, &mut spec);
        let mut row: Vec<f32> = Vec::with_capacity(band_hi - band_lo);
        for m in band_lo..band_hi {
            let mut mel = 0f32;
            for k in 0..nb {
                mel = spec[k].mul_add(fb[m * nb + k], mel);
            }
            row.push(npy_logf(mel.max(1e-10f32)));
        }
        out.push(np::mean_f32(&row));
    }
    (i0, Some(out))
}

/// 40 ms averaged 23-band log-mel for the frame range [f0, f1).
pub fn extract_40ms_logmel(audio: &[f32], f0: usize, f1: usize, frame_step: f64) -> Option<Vec<f32>> {
    if audio.is_empty() || f1.saturating_sub(f0) < 2 {
        return None;
    }
    let step = (frame_step * SR_F).round() as usize;
    let hop = (step / 4).max(1);
    let win = (0.025 * SR_F).round() as usize;
    let tail_pad = 3 * hop + win;
    let max_frames = if audio.len() > tail_pad - step { (audio.len() - (tail_pad - step)) / step } else { 0 };
    let f0 = f0;
    let f1 = f1.min(max_frames);
    if f1.saturating_sub(f0) < 2 {
        return None;
    }
    let s0 = f0 * step;
    let s1 = (f1 - 1) * step + tail_pad;
    if s1 > audio.len() || s1 - s0 < win {
        return None;
    }
    let nf40 = (1 + (s1 - s0 - win) / hop) / 4;
    if nf40 < 2 {
        return None;
    }
    let fb = mel_filterbank_23(512, SR_F);
    let hann = hanning(win);
    let nb = 512 / 2 + 1;
    let mut re = vec![0f64; nb];
    let mut im = vec![0f64; nb];
    let mut fft_in = vec![0f64; 512];
    let mut spec = vec![0f32; nb];
    let mut frame = vec![0f32; win];
    let mut mel10 = vec![0f32; nf40 * 4 * 23];
    for t in 0..nf40 * 4 {
        let base = s0 + t * hop;
        for k in 0..win {
            frame[k] = audio[base + k] * hann[k];
        }
        power_from_rfft(&frame, 512, &mut re, &mut im, &mut fft_in, &mut spec);
        for m in 0..23 {
            let mut mel = 0f32;
            for k in 0..nb {
                mel = spec[k].mul_add(fb[m * nb + k], mel);
            }
            mel10[(t * 23) + m] = npy_logf(mel.max(1e-10f32));
        }
    }
    let mut out = Vec::with_capacity(nf40 * 23);
    for f in 0..nf40 {
        for m in 0..23 {
            let mut s = mel10[(f * 4) * 23 + m];
            for j in 1..4 {
                s += mel10[(f * 4 + j) * 23 + m];
            }
            out.push(s / 4.0f32);
        }
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// Held-blank attribution, acoustic pass (mirrors _apply_acoustic_held_blank_refinement).
// ---------------------------------------------------------------------------

fn find_valleys(mask: &[bool], min_run: usize, pause_mask: &[bool], pa: usize, pb: usize) -> Vec<(usize, usize)> {
    let mut found: Vec<(usize, usize)> = Vec::new();
    let mut r_start: i64 = -1;
    for j in 0..mask.len() {
        if mask[j] {
            if r_start == -1 {
                r_start = j as i64;
            }
        } else if r_start != -1 {
            let rlen = j - r_start as usize;
            let has_pause = pause_mask[pa + r_start as usize..pa + j].iter().any(|&b| b);
            if rlen >= min_run || (rlen >= 2 && has_pause) {
                found.push((pa + r_start as usize, pa + j));
            }
            r_start = -1;
        }
    }
    if r_start != -1 {
        let rlen = mask.len() - r_start as usize;
        let has_pause = pause_mask[pa + r_start as usize..pb].iter().any(|&b| b);
        if rlen >= min_run || (rlen >= 2 && has_pause) {
            found.push((pa + r_start as usize, pb));
        }
    }
    found
}

fn max_of(a: &[f32], default: f32) -> f32 {
    if a.is_empty() {
        default
    } else {
        a.iter().cloned().fold(f32::NEG_INFINITY, f32::max)
    }
}

fn min_of(a: &[f32]) -> f32 {
    a.iter().cloned().fold(f32::INFINITY, f32::min)
}

pub fn apply_acoustic_held_blank(
    raw_starts: &mut [i32],
    raw_ends: &mut [i32],
    total_frames: usize,
    lookahead: f64,
    frame_step: f64,
    audio: &[f32],
    pauses: &[(f64, f64)],
) {
    let n = raw_starts.len();
    if n == 0 {
        return;
    }
    let rms = if !audio.is_empty() { frame_rms_db(audio, frame_step, SR_F) } else { Vec::new() };
    let n_rms = rms.len();
    let la_i = lookahead.round() as i64;
    let mut valid: Vec<f32> = rms.iter().cloned().filter(|&v| v > -65.0).collect();
    let global_p01 = if valid.len() > 50 {
        np::percentile_linear(&mut valid, 2.0) as f64
    } else if n_rms > 0 {
        let mut all = rms.clone();
        np::percentile_linear(&mut all, 5.0) as f64
    } else {
        -55.0
    };

    let mut pause_mask = vec![false; n_rms];
    if n_rms > 0 {
        for &(ps, pe) in pauses {
            let pf0 = ((ps / frame_step).round() as i64).max(0) as usize;
            let pf1 = ((pe / frame_step).round() as i64).max(0) as usize;
            let pf1 = pf1.min(n_rms);
            if pf1 > pf0 {
                for v in pause_mask[pf0..pf1].iter_mut() {
                    *v = true;
                }
            }
        }
    }

    for k in 0..n.saturating_sub(1) {
        if raw_ends[k] < 0 || raw_starts[k + 1] < 0 {
            continue;
        }
        let limit = (raw_starts[k + 1] as usize).min(total_frames);
        if limit as i32 <= raw_ends[k] {
            continue;
        }
        if n_rms > 0 {
            let pa = (raw_ends[k] as i64 - la_i).max(0) as usize;
            let pb = ((limit as i64 - la_i).max(0) as usize).min(n_rms);
            if pb >= pa + 3 {
                let l0 = (raw_starts[k] as i64 - la_i).max(0) as usize;
                let l1 = n_rms.min(((pa + 1) as i64).max(l0 as i64 + 1) as usize);
                let r0 = (n_rms as i64 - 1).min((raw_starts[k + 1] as i64 - la_i).max(0)) as usize;
                let r1 = n_rms.min(((r0 + 3) as i64).max((raw_ends[k + 1] as i64 - la_i + 2).min(n_rms as i64)) as usize);
                // Python's -20.0 fallback is only for an EMPTY slice (np.max over the slice otherwise),
                // and every threshold compare widens float32 values to float64. Keep both.
                let left_db = if l1 > l0 { max_of(&rms[l0..l1], f32::NEG_INFINITY) as f64 } else { -20.0 };
                let right_db = if r1 > r0 { max_of(&rms[r0..r1], f32::NEG_INFINITY) as f64 } else { -20.0 };
                let mut quiet_cut = (left_db - 11.0).min(right_db - 11.0).min(global_p01 + 6.0);
                let mut is_sil: Vec<bool> = (pa..pb)
                    .map(|i| pause_mask[i] || (rms[i] as f64) <= quiet_cut)
                    .collect();
                let mut valleys = find_valleys(&is_sil, 3, &pause_mask, pa, pb);
                let mut deep_fallback = false;
                if valleys.is_empty() && pb - pa >= 4 {
                    let rel_cut = (left_db - 11.0).min(right_db - 11.0);
                    let rel_sil: Vec<bool> = (pa..pb).map(|i| (rms[i] as f64) <= rel_cut).collect();
                    let rel_valleys = find_valleys(&rel_sil, 4, &pause_mask, pa, pb);
                    if let Some(&(vs, ve)) = rel_valleys.last() {
                        if left_db.min(right_db) - min_of(&rms[vs..ve]) as f64 >= 12.0 {
                            valleys = rel_valleys;
                            is_sil = rel_sil;
                            quiet_cut = rel_cut;
                            deep_fallback = true;
                        }
                    }
                }
                if let Some(&(v_start, v_end)) = valleys.last() {
                    let v_min_db = min_of(&rms[v_start..v_end]) as f64;
                    let loc_l0 = l0.max(v_start.saturating_sub(12));
                    let loc_left_db = if v_start > loc_l0 { max_of(&rms[loc_l0..v_start], f32::NEG_INFINITY) as f64 } else { left_db };
                    let loc_r1 = n_rms.min((v_end + 12).max(r1));
                    let loc_right_db = if loc_r1 > v_end { max_of(&rms[v_end..loc_r1], f32::NEG_INFINITY) as f64 } else { right_db };
                    if !deep_fallback
                        && v_min_db > global_p01 + 4.0
                        && (loc_left_db.min(loc_right_db) - v_min_db) < 5.5
                    {
                        raw_ends[k] = limit as i32;
                        continue;
                    }
                    let stop_pcm = v_end.min(v_start + 1);
                    raw_ends[k] = ((raw_ends[k] as i64).max(stop_pcm as i64 + la_i)).min(limit as i64) as i32;

                    let quiet = quiet_cut;
                    let resume_cut = (quiet + 5.0).max(right_db - 8.0);
                    let mut rec_start: i64 = -1;
                    for j in (v_end - pa)..(pb - pa) {
                        if !is_sil[j] && (rms[pa + j] as f64) >= resume_cut {
                            if pa + j + 1 >= pb || (rms[pa + j + 1] as f64) >= quiet + 2.0 {
                                rec_start = (pa + j) as i64;
                                break;
                            }
                        }
                    }
                    if rec_start != -1
                        && (pb as i64 - rec_start) >= 3
                        && rec_start + la_i > raw_ends[k] as i64
                    {
                        raw_starts[k + 1] = (rec_start + la_i) as i32;
                    }
                    continue;
                }
            }
        }
        raw_ends[k] = limit as i32;
    }

    if n_rms > 0 && raw_ends[n - 1] >= 0 {
        let pa = ((raw_ends[n - 1] as f64 - lookahead).round() as i64).max(0) as usize;
        if pa < n_rms {
            let w_start = pa.min(((raw_starts[n.saturating_sub(5)] as f64 - lookahead).round() as i64).max(0) as usize);
            let hi = (w_start + 1).max(pa + 1).min(n_rms);
            let mut seg: Vec<f32> = rms[w_start..hi].to_vec();
            let local_speech_db = np::percentile_linear(&mut seg, 75.0) as f64;
            let tail_seg = &rms[pa..];
            let tail_min_db = if tail_seg.len() >= 8 {
                let mut t = tail_seg.to_vec();
                np::percentile_linear(&mut t, 5.0) as f64
            } else {
                global_p01
            };
            let quiet_floor = global_p01.min(tail_min_db);
            let stop_db = (local_speech_db - 8.0).min((quiet_floor + 6.0).max(local_speech_db - 12.0));
            let mut last_voiced = pa;
            let mut miss = 0;
            for f in pa..n_rms {
                if rms[f] as f64 >= stop_db {
                    last_voiced = f + 1;
                    miss = 0;
                } else {
                    miss += 1;
                    if miss >= 4 {
                        break;
                    }
                }
            }
            if last_voiced > pa {
                let ext_end = total_frames.min((last_voiced as f64 + lookahead).round() as usize);
                if ext_end as i32 > raw_ends[n - 1] {
                    raw_ends[n - 1] = ext_end as i32;
                }
            }
        }
    }
}
const PLOSIVE_CONSONANTS: [char; 7] = ['ق', 'ت', 'ط', 'ك', 'د', 'ب', 'ج'];
const MADD_BASE_VOWELS: [(char, char); 3] = [
    ('ا', '\u{064e}'),
    ('ۥ', '\u{064f}'),
    ('ۦ', '\u{0650}'),
];

use std::collections::{HashMap, HashSet};

pub struct HeldTables {
    pub families: HashMap<i32, Vec<i32>>,
    pub sustained: HashSet<i32>,
    pub madd_vowel: HashMap<i32, char>,
    pub plosive_geminate_ids: HashSet<i32>,
}

fn madd_base_vowel(ch: char) -> Option<char> {
    for &(b, v) in &MADD_BASE_VOWELS {
        if b == ch {
            return Some(v);
        }
    }
    None
}

pub fn build_held_family_tables(token2id: &HashMap<String, i32>) -> HeldTables {
    let mut families: HashMap<i32, Vec<i32>> = HashMap::new();
    let mut sustained: HashSet<i32> = HashSet::new();
    let mut madd_vowel: HashMap<i32, char> = HashMap::new();
    let mut plosive_geminate_ids: HashSet<i32> = HashSet::new();
    let mut madd_groups: HashMap<char, Vec<i32>> = HashMap::new();
    for &(base, _) in &MADD_BASE_VOWELS {
        madd_groups.insert(base, Vec::new());
    }

    for (tok, &tid) in token2id.iter() {
        if tok.is_empty() || tok.starts_with('<') {
            continue;
        }
        let stripped: Vec<char> = tok.chars().filter(|&c| c != 'ۜ').collect();
        if !stripped.is_empty() {
            if let Some(vowel) = madd_base_vowel(stripped[0]) {
                if stripped.iter().all(|&c| c == stripped[0]) {
                    let base = stripped[0];
                    madd_groups.entry(base).or_default().push(tid);
                    sustained.insert(tid);
                    madd_vowel.insert(tid, vowel);
                    continue;
                }
            }
        }
        let chars: Vec<char> = tok.chars().collect();
        let is_gem = chars.len() >= 2 && chars[0] == chars[1];
        if is_gem || tok.contains('ں') || tok.contains('۾') {
            sustained.insert(tid);
            if PLOSIVE_CONSONANTS.contains(&chars[0]) {
                plosive_geminate_ids.insert(tid);
            }
        }
    }

    for grp in madd_groups.values() {
        if grp.len() > 1 {
            for &tid in grp {
                families.insert(tid, grp.clone());
            }
        }
    }

    for (tok, &tid) in token2id.iter() {
        if tok.is_empty() || tok.starts_with('<') || families.contains_key(&tid) {
            continue;
        }
        let chars: Vec<char> = tok.chars().collect();
        if chars.len() >= 2 && chars[0] == chars[1] {
            let base = chars[0];
            let mut grp = vec![tid];
            for extra in [format!("{base}{base}"), format!("{base}{base}{base}")] {
                if let Some(&eid) = token2id.get(&extra) {
                    if !grp.contains(&eid) {
                        grp.push(eid);
                    }
                }
            }
            if grp.len() > 1 {
                families.insert(tid, grp);
            }
        }
    }

    HeldTables {
        families,
        sustained,
        madd_vowel,
        plosive_geminate_ids,
    }
}

fn find_plosive_closure_offset(
    rms10: &[f32],
    rs0: usize,
    span: usize,
    min_k_frames: usize,
    lookahead: f64,
    frame_step: f64,
    speech_p85: f64,
) -> Option<usize> {
    let n10 = rms10.len();
    if span < 7 || n10 == 0 {
        return None;
    }
    let base_idx = ri(((rs0 as f64 - lookahead) * frame_step) / 0.010);
    let step10 = 1i64.max(ri(frame_step / 0.010));
    if base_idx + (span as i64) * step10 <= 0 || base_idx >= n10 as i64 {
        return None;
    }
    let mut f_rms: Vec<f64> = Vec::with_capacity(span);
    for t in 0..span {
        let i0 = 0i64.max((n10 as i64 - 1).min(base_idx + (t as i64) * step10)) as usize;
        let i1 = (i0 + 1).max(n10.min((base_idx + ((t + 1) as i64) * step10).max(0) as usize));
        f_rms.push(np::mean_f32(&rms10[i0..i1]) as f64);
    }
    let early_len = 2.max(span.saturating_sub(3));
    let mut peak_early = f64::NEG_INFINITY;
    for &v in &f_rms[..early_len] {
        if v > peak_early {
            peak_early = v;
        }
    }
    if peak_early < speech_p85 - 8.0 {
        return None;
    }
    let end_chk = if f_rms[span - 1] <= peak_early - 5.0 {
        span - 1
    } else {
        span - 2
    };
    let mut t_c = end_chk as i64;
    let lo_bound = min_k_frames.max(2) as i64;
    while t_c >= lo_bound && f_rms[t_c as usize] <= peak_early - 6.5 {
        t_c -= 1;
    }
    let c_start = (t_c + 1) as usize;
    if c_start > end_chk || (span - c_start) < 3 || (end_chk - c_start + 1) < 3 {
        return None;
    }
    let mut min_val = f64::INFINITY;
    for &v in &f_rms[c_start..=end_chk] {
        if v < min_val {
            min_val = v;
        }
    }
    if min_val <= peak_early - 9.0 && min_val >= speech_p85 - 22.0 {
        return Some(c_start);
    }
    None
}

fn median_f64(v: &[f32]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = s.len();
    if n == 0 {
        return f64::NAN;
    }
    if n % 2 == 1 {
        s[n / 2] as f64
    } else {
        (s[n / 2 - 1] as f64 + s[n / 2] as f64) * 0.5
    }
}

fn median_f32(v: &[f32]) -> f32 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = s.len();
    if n == 0 {
        return f32::NAN;
    }
    if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) * 0.5
    }
}

fn is_pause_gap_between(
    rms_db: &[f32],
    speech_p85: f64,
    split_f: i32,
    limit: i32,
    lookahead: f64,
    is_sustained: bool,
) -> bool {
    let n_rms = rms_db.len();
    if n_rms == 0 {
        return false;
    }
    let a0 = ((split_f as f64 - lookahead).round() as i64).max(0).min(n_rms as i64 - 1) as usize;
    let a1 = ((limit as f64 - lookahead).round() as i64).max(a0 as i64 + 1).min(n_rms as i64) as usize;
    let sub = &rms_db[a0..a1];
    if sub.len() < 5 {
        return false;
    }
    // numpy compares a float32 array against a float64 scalar: values widen exactly,
    // the threshold is NOT rounded to float32 first.
    let pause_thresh = speech_p85 - 14.0;
    let below = sub.iter().filter(|&&v| (v as f64) < pause_thresh).count();
    if below >= 5 && (min_of(sub) as f64) < pause_thresh - 4.0 {
        return true;
    }
    if !is_sustained {
        let interior: &[f32] = if sub.len() >= 6 { &sub[1..sub.len() - 1] } else { sub };
        if median_f64(interior) < speech_p85 - 9.0
            || interior.iter().filter(|&&v| (v as f64) < speech_p85 - 12.0).count() >= 4
        {
            return true;
        }
    }
    false
}

pub struct HeldSplitInput<'a> {
    pub lp: &'a [f32],
    pub vocab: usize,
    pub rs0: usize,
    pub limit: usize,
    pub rs_k: i32,
    pub id0: i32,
    pub id1: i32,
    pub tok0: &'a str,
    pub tok1: &'a str,
    pub blank_id: i32,
    pub tables: &'a HeldTables,
    pub rms10: &'a [f32],
    pub speech_p85: f64,
    pub lookahead: f64,
    pub frame_step: f64,
}

pub fn find_logprob_held_split(inp: &HeldSplitInput) -> Option<usize> {
    let span = inp.limit - inp.rs0;
    let min_k_frames: usize = if inp.rs_k < inp.rs0 as i32 { 1 } else { 2 };
    if min_k_frames >= span {
        return None;
    }

    let is_sust1 = inp.tables.sustained.contains(&inp.id1);
    let is_madd0 = inp.tables.madd_vowel.contains_key(&inp.id0);

    // Never allow g0 to contain id1 or its equivalents (e.g., ممممِ -> ۾۾۾).
    let raw_g0: Vec<i32> = inp
        .tables
        .families
        .get(&inp.id0)
        .cloned()
        .unwrap_or_else(|| vec![inp.id0]);
    let raw_g1: Vec<i32> = inp
        .tables
        .families
        .get(&inp.id1)
        .cloned()
        .unwrap_or_else(|| vec![inp.id1]);
    let g1: Vec<i32> = {
        let v: Vec<i32> = raw_g1.into_iter().filter(|&x| x != inp.id0).collect();
        if v.is_empty() { vec![inp.id1] } else { v }
    };
    let g0: Vec<i32> = {
        let v: Vec<i32> = raw_g0.into_iter().filter(|x| !g1.contains(x)).collect();
        if v.is_empty() { vec![inp.id0] } else { v }
    };

    let mut lp0: Vec<f64> = Vec::with_capacity(span);
    let mut lp1: Vec<f64> = Vec::with_capacity(span);
    let mut raw_lp0: Vec<f64> = Vec::with_capacity(span);
    let mut margin0: Vec<f64> = Vec::with_capacity(span);
    let mut top_nb_ids: Vec<i32> = Vec::with_capacity(span);

    for t in 0..span {
        let row = &inp.lp[(inp.rs0 + t) * inp.vocab..(inp.rs0 + t + 1) * inp.vocab];
        let a = g0.iter().map(|&i| row[i as usize]).fold(f32::NEG_INFINITY, f32::max) as f64;
        let b = g1.iter().map(|&i| row[i as usize]).fold(f32::NEG_INFINITY, f32::max) as f64;
        lp0.push(a);
        lp1.push(b);

        let r0 = row[inp.id0 as usize] as f64;
        raw_lp0.push(r0);

        let mut max_nb = -1e9f64;
        let mut best_c = 0i32;
        for c in 0..inp.vocab {
            let v = if c as i32 == inp.blank_id { -1e9f64 } else { row[c] as f64 };
            if v > max_nb {
                max_nb = v;
                best_c = c as i32;
            }
        }
        top_nb_ids.push(best_c);
        margin0.push(r0 - max_nb);
    }

    let closure_off: Option<usize> = if inp.tables.plosive_geminate_ids.contains(&inp.id1) {
        find_plosive_closure_offset(
            inp.rms10,
            inp.rs0,
            span,
            min_k_frames,
            inp.lookahead,
            inp.frame_step,
            inp.speech_p85,
        )
    } else {
        None
    };

    // Short non-sustained CV (or post-release plosive geminate) transitioning into any pure Madd
    // of its own vowel cannot hold for >=280ms without a pause.
    if let Some(&req_vowel) = inp.tables.madd_vowel.get(&inp.id1) {
        let is_non_sust_or_plos = !inp.tables.sustained.contains(&inp.id0)
            || inp.tables.plosive_geminate_ids.contains(&inp.id0);
        if is_non_sust_or_plos && inp.tok0.contains(req_vowel) && span >= 7 {
            let mut last_strong: i64 = -1;
            for t in min_k_frames..span {
                let blank_lp = inp.lp[(inp.rs0 + t) * inp.vocab + inp.blank_id as usize] as f64;
                if raw_lp0[t] >= -6.0 || blank_lp < -0.5 {
                    last_strong = t as i64;
                }
            }
            let bonus = if inp.rs_k == inp.rs0 as i32 && span >= 8 { 1usize } else { 0usize };
            let mut cv_off = (min_k_frames + bonus).max((last_strong + 1).max(0) as usize);
            cv_off = cv_off.min(span - 4);
            if last_strong < (span as i64 - 4) && (span - cv_off) >= 4 {
                if let Some(co) = closure_off {
                    if co < cv_off {
                        return Some(inp.rs0 + co);
                    }
                }
                return Some(inp.rs0 + cv_off);
            }
        }
    }

    let mut diff: Vec<f64> = Vec::with_capacity(span);
    let mut pref: Vec<f64> = Vec::with_capacity(span);
    let mut run = 0f64;
    for t in 0..span {
        let d = lp1[t] - lp0[t];
        diff.push(d);
        run += d;
        pref.push(run);
    }

    let mut best_off = min_k_frames;
    let mut best = f64::INFINITY;
    for j in (min_k_frames - 1)..span {
        if pref[j] < best {
            best = pref[j];
            best_off = min_k_frames + (j - (min_k_frames - 1));
        }
    }
    let mut held_len = span - best_off;
    let mut gain = pref[span - 1] - pref[best_off - 1];

    // Re-anchor past the last genuine dominance pulse of token k.
    let anchor_lp_thr = if is_sust1 && !is_madd0 { -8.0 } else { -12.0 };
    let mut last_id0_dom: i64 = -1;
    for t in best_off..span.saturating_sub(1) {
        if margin0[t] >= -0.25 && (raw_lp0[t] >= anchor_lp_thr || (is_madd0 && raw_lp0[t] > lp1[t] + 0.5)) {
            last_id0_dom = t as i64;
        }
    }
    if last_id0_dom >= best_off as i64 {
        let anchor = min_k_frames.max((last_id0_dom + 1) as usize);
        if anchor < span {
            let mut sp = vec![0.0f64; span - anchor + 1];
            let mut srun = 0.0f64;
            for (i, &d) in diff[anchor..].iter().enumerate() {
                srun += d;
                sp[i + 1] = srun;
            }
            let mut bi = 0usize;
            for i in 1..(sp.len() - 1) {
                if sp[i] < sp[bi] {
                    bi = i;
                }
            }
            best_off = anchor + bi;
            held_len = span - best_off;
            gain = sp[sp.len() - 1] - sp[bi];
        } else {
            gain = 0.0;
        }
    }

    let is_post_madd_continuant = is_madd0
        && !is_sust1
        && inp.tok1.chars().count() == 1
        && held_len >= 5
        && top_nb_ids[best_off..].iter().filter(|&&id| id == inp.id1).count() >= held_len - 1
        && (gain / held_len as f64) >= 1.5;

    let min_sustained_held = 3usize;
    let min_other_held = 8usize;
    let req_held = if is_sust1 {
        min_sustained_held
    } else if is_post_madd_continuant {
        5
    } else {
        min_other_held
    };
    let dp_off: Option<usize> = if held_len >= req_held && gain > 0.0 {
        Some(best_off)
    } else {
        None
    };

    // General non-blank exit for sustained tokens when an intermediate anticipated consonant
    // dominates the blank plateau before id1 spikes.
    let mut exit_off: Option<usize> = None;
    if is_sust1 && (dp_off.is_none() || ((span - dp_off.unwrap()) <= 4 && dp_off.unwrap() > min_k_frames + 2)) {
        let mut t = span as i64 - 1;
        while t >= min_k_frames as i64 {
            if margin0[t as usize] >= -0.35 || raw_lp0[t as usize] > -12.0 {
                break;
            }
            t -= 1;
        }
        let cand = (t + 1) as usize;
        if (span - cand) >= min_sustained_held && (dp_off.is_none() || cand < dp_off.unwrap()) {
            let sum_m: f64 = margin0[cand..].iter().sum();
            let mean_m = sum_m / (span - cand) as f64;
            if mean_m <= -1.2 {
                exit_off = Some(cand);
            }
        }
    }

    let mut best_cand: Option<usize> = None;
    for cand in [dp_off, exit_off, closure_off] {
        if let Some(x) = cand {
            if x >= min_k_frames && x < span {
                best_cand = Some(match best_cand {
                    None => x,
                    Some(prev) => prev.min(x),
                });
            }
        }
    }
    best_cand.map(|x| inp.rs0 + x)
}

pub fn apply_logprob_held_blank(
    raw_starts: &mut [i32],
    raw_ends: &mut [i32],
    lp: &[f32],
    vocab: usize,
    total_frames: usize,
    token_ids: &[i32],
    phonemes: &[String],
    token2id: &HashMap<String, i32>,
    blank_id: i32,
    audio: &[f32],
    lookahead: f64,
    frame_step: f64,
) {
    let n = raw_starts.len();
    if n < 2 || lp.is_empty() {
        return;
    }
    let tables = build_held_family_tables(token2id);
    let (rms_db, rms10, speech_p85) = if !audio.is_empty() {
        let r = frame_rms_db(audio, frame_step, SR_F);
        let r10 = frame_rms_db(audio, 0.010, SR_F);
        let mut c = r.clone();
        let p = if r.is_empty() { -20.0 } else { np::percentile_linear(&mut c, 85.0) as f64 };
        (r, r10, p)
    } else {
        (Vec::new(), Vec::new(), -20.0)
    };
    let orig_starts = raw_starts.to_vec();
    for k in 0..n - 1 {
        let rs0 = orig_starts[k];
        let rs1 = orig_starts[k + 1];
        if rs0 < 0 || raw_ends[k] < 0 || rs1 <= rs0 {
            continue;
        }
        let limit = (rs1 as usize).min(total_frames);
        let span = limit.saturating_sub(rs0 as usize);
        if span < 5 {
            continue;
        }
        let id0 = token_ids[k];
        let id1 = token_ids[k + 1];
        if id0 == id1 || id0 == blank_id || id1 == blank_id {
            continue;
        }
        if raw_ends[k] as usize != limit {
            // Acoustic refinement trimmed at a pause valley; only recover brief plosive stop
            // closures (e.g. قّ after Madd) falsely flagged by VAD near release.
            if tables.plosive_geminate_ids.contains(&id1)
                && (limit as i32 - raw_ends[k]) > 0
                && (limit as i32 - raw_ends[k]) <= 4
                && span >= 7
            {
                let min_k = if raw_starts[k] < rs0 { 1 } else { 2 };
                if let Some(c_off) = find_plosive_closure_offset(
                    &rms10,
                    rs0 as usize,
                    span,
                    min_k,
                    lookahead,
                    frame_step,
                    speech_p85,
                ) {
                    if (rs0 as usize + c_off) <= raw_ends[k] as usize {
                        raw_ends[k] = (rs0 as usize + c_off) as i32;
                        raw_starts[k + 1] = (rs0 as usize + c_off) as i32;
                    }
                }
            }
            continue;
        }
        let split = find_logprob_held_split(&HeldSplitInput {
            lp,
            vocab,
            rs0: rs0 as usize,
            limit,
            rs_k: raw_starts[k],
            id0,
            id1,
            tok0: phonemes[k].as_str(),
            tok1: phonemes[k + 1].as_str(),
            blank_id,
            tables: &tables,
            rms10: &rms10,
            speech_p85,
            lookahead,
            frame_step,
        });
        let split_f = match split {
            Some(v) if (rs0 as usize) < v && v < limit => v,
            _ => continue,
        };
        let gap = is_pause_gap_between(&rms_db, speech_p85, split_f as i32, limit as i32, lookahead, tables.sustained.contains(&id1));
        if gap {
            continue;
        }
        raw_ends[k] = split_f as i32;
        raw_starts[k + 1] = split_f as i32;
    }
}

const POST_PAUSE_FRICATIVE_CONSONANTS: [char; 7] = ['ف', 'ث', 'خ', 'ح', 'ش', 'ص', 'س'];
const POST_PAUSE_FRICATIVE_VOWELS: [char; 3] = ['\u{064e}', '\u{064f}', '\u{0650}'];

#[allow(clippy::too_many_arguments)]
pub fn apply_post_pause_fricative_logprob_pullback(
    s_secs: &mut [f64],
    base_s_secs: &mut [f64],
    e_secs: &[f64],
    lp: &[f32],
    phonemes: &[String],
    token2id: &HashMap<String, i32>,
    blank_id: i32,
    vocab: usize,
    total_frames: usize,
    lookahead: f64,
    frame_step: f64,
) {
    if lp.is_empty() || vocab == 0 || token2id.is_empty() || phonemes.len() != s_secs.len() {
        return;
    }
    let use_slice = blank_id == (vocab as i32) - 1;
    let lookahead_s = lookahead * frame_step;
    let n = phonemes.len();

    let top_nb = |fi: usize| -> (i32, f64) {
        let row = &lp[fi * vocab..(fi + 1) * vocab];
        let limit = if use_slice { blank_id as usize } else { vocab };
        let mut bk = 0usize;
        let mut best = f64::NEG_INFINITY;
        for c in 0..limit {
            let v = if !use_slice && c as i32 == blank_id {
                -1e9f64
            } else {
                row[c] as f64
            };
            if v > best {
                best = v;
                bk = c;
            }
        }
        (bk as i32, best)
    };

    for k in 0..n {
        let ph_chars: Vec<char> = phonemes[k].chars().collect();
        if ph_chars.len() != 2
            || !POST_PAUSE_FRICATIVE_CONSONANTS.contains(&ph_chars[0])
            || !POST_PAUSE_FRICATIVE_VOWELS.contains(&ph_chars[1])
        {
            continue;
        }
        let prev_e = if k == 0 { 0.0 } else { e_secs[k - 1] };
        let cur_s = s_secs[k];
        if k > 0 && cur_s - prev_e < 0.16 {
            continue;
        }
        let base_s_key = ph_chars[0].to_string();
        let base_id = match token2id.get(&base_s_key) {
            Some(&id) if id != blank_id => id,
            _ => continue,
        };
        let ph_id = token2id.get(&phonemes[k]).copied();
        let f_ws = ri((cur_s + lookahead_s) / frame_step);

        let mut df = 1i64;
        if f_ws - 1 >= 0 && (f_ws - 1) < total_frames as i64 {
            if let Some(pid) = ph_id {
                let (bk1, blp1) = top_nb((f_ws - 1) as usize);
                if bk1 == pid && blp1 >= -12.0 {
                    df = 2;
                }
            }
        }

        let mut earliest: Option<i64> = None;
        let mut count = 0usize;
        for step in df..8 {
            let fi = f_ws - step;
            if fi < 0 || fi >= total_frames as i64 {
                break;
            }
            let (bk, blp) = top_nb(fi as usize);
            if bk == base_id && blp >= -14.5 {
                earliest = Some(fi);
                count += 1;
            } else {
                break;
            }
        }

        if count >= 2 {
            if let Some(ei) = earliest {
                let new_s = np::round_dec(ei as f64 * frame_step - lookahead_s, 3);
                if (k == 0 || new_s > prev_e + 0.020) && new_s >= 0.0 && new_s < cur_s {
                    s_secs[k] = new_s;
                    if new_s < base_s_secs[k] {
                        base_s_secs[k] = new_s;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Final time finalisation + post-pause 10 ms onset pullback
// (mirrors _finalize_aligned_times / _apply_post_pause_10ms_onset_pullback).
// ---------------------------------------------------------------------------

fn pct_f64(vals: &[f32], q: f64) -> f64 {
    let n = vals.len();
    if n == 0 {
        return f64::NAN;
    }
    let mut v: Vec<f64> = vals.iter().map(|&x| x as f64).collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if n == 1 {
        return v[0];
    }
    let idx = q / 100.0 * (n as f64 - 1.0);
    let lo = idx.floor();
    let hi = (lo + 1.0).min((n - 1) as f64);
    let frac = idx - lo;
    let a = v[lo as usize];
    let b = v[hi as usize];
    a + (b - a) * frac
}

fn pct_range(vals: &[f32], a: usize, b: usize, q: f64) -> f64 {
    let a = a.min(vals.len());
    let b = b.min(vals.len());
    if b <= a {
        return f64::NAN;
    }
    pct_f64(&vals[a..b], q)
}

fn ri(x: f64) -> i64 {
    x.round_ties_even() as i64
}

const POST_PAUSE_FRICATIVES: [char; 6] = ['\u{641}', '\u{633}', '\u{634}', '\u{635}', '\u{62b}', '\u{62d}'];

pub fn apply_post_pause_10ms_onset_pullback(s: &mut [f64], e: &[f64], audio: &[f32], phonemes: &[String]) {
    let rms10 = frame_rms_db(audio, 0.010, SR_F);
    let n10 = rms10.len();
    if n10 == 0 || s.is_empty() {
        return;
    }
    let valid: Vec<f32> = rms10.iter().copied().filter(|&v| v > -65.0).collect();
    let p01_10 = if valid.len() > 50 { pct_f64(&valid, 2.0) } else { pct_f64(&rms10, 5.0) };

    for k in 0..s.len() {
        let ps = s[k];
        let pe = e[k];
        let prev_e = if k == 0 { 0.0 } else { e[k - 1] };
        let gap_prev = if k == 0 { ps } else { ps - prev_e };
        if gap_prev <= 0.040 {
            continue;
        }
        let look_back = (gap_prev - 0.020).min(0.140);
        if look_back < 0.040 {
            continue;
        }
        let sil_a = ri((ps - (gap_prev - 0.010).min(0.240)) / 0.010).max(0) as usize;
        let sil_b = ri((ps - look_back) / 0.010).max(sil_a as i64 + 2) as usize;
        let sil_db = {
            let v = pct_range(&rms10, sil_a, sil_b, 50.0);
            if v.is_nan() { p01_10 } else { v }
        };
        let cw_a = ri(ps / 0.010).max(0) as usize;
        let cw_b = (ri(pe.min(ps + 0.250) / 0.010).max(0) as usize).min(n10);
        if cw_b <= cw_a {
            continue;
        }
        let speech_db = pct_range(&rms10, cw_a, cw_b, 75.0);
        let mut pulled = false;
        if speech_db - sil_db >= 6.0 {
            let onset_cut = (sil_db + 4.0).max((speech_db - 10.0).min(sil_db + 7.0));
            let s_a = ri((ps - look_back) / 0.010).max(0) as usize;
            let s_b = (ri(ps / 0.010).max(0) as usize).min(n10 - 1);
            let mut j = s_a;
            while j < s_b {
                if rms10[j] as f64 >= onset_cut && rms10[j + 1] as f64 >= onset_cut {
                    s[k] = np::round_dec(j as f64 * 0.010, 3);
                    pulled = true;
                    break;
                }
                j += 1;
            }
        }

        let ps_cur = s[k];
        let gap_cur = if k == 0 { ps_cur } else { ps_cur - prev_e };
        if gap_cur >= 0.080 {
            let lb_hi = (gap_cur - 0.020).min(0.180);
            let win_s = (ps_cur - (gap_cur - 0.010).min(0.280)).max(0.0);
            let win_e = pe.min(ps_cur + 0.080);
            let (i0, mel_hi) = mel_band(audio, win_s, win_e, 12, 23);
            if let Some(m) = mel_hi {
                if m.len() >= 10 {
                    let sil_k_end = (ri((ps_cur - lb_hi) / 0.010) - i0 as i64).max(3);
                    let ps_k = (ri(ps_cur / 0.010) - i0 as i64).min(m.len() as i64 - 1);
                    if sil_k_end < ps_k - 2 {
                        let ske = sil_k_end.max(0) as usize;
                        let hi_sil = pct_range(&m, 0, ske, 50.0);
                        let sp_from = (ske as i64).max(ps_k - 4).max(0) as usize;
                        let hi_sp = pct_range(&m, sp_from, m.len(), 80.0);
                        if hi_sp - hi_sil >= 2.0 {
                            let hi_cut = hi_sil + (1.0f64).max((2.0f64).min(0.25 * (hi_sp - hi_sil)));
                            let mut cur = ps_k;
                            while cur > sil_k_end && (m[cur as usize - 1] as f64) >= hi_cut {
                                cur -= 1;
                            }
                            if cur < ps_k && (ps_k - cur) >= 2 {
                                let cand = np::round_dec((i0 as i64 + cur) as f64 * 0.010, 3);
                                if (k == 0 || cand > prev_e + 0.020) && cand < ps_cur {
                                    s[k] = cand;
                                    pulled = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        if !pulled && k < phonemes.len() {
            let first = phonemes[k].chars().next();
            if let Some(c) = first {
                if POST_PAUSE_FRICATIVES.contains(&c) {
                    let win_s = (ps - (gap_prev - 0.010).min(0.220)).max(0.0);
                    let win_e = pe.min(ps + 0.080);
                    let (i0, mel_hi) = mel_band(audio, win_s, win_e, 14, 23);
                    if let Some(m) = mel_hi {
                        if m.len() >= 10 {
                            let sil_k_end = (ri((ps - look_back) / 0.010) - i0 as i64).max(3);
                            let ps_k = (ri(ps / 0.010) - i0 as i64).min(m.len() as i64 - 1);
                            if sil_k_end < ps_k - 2 {
                                let ske = sil_k_end.max(0) as usize;
                                let hi_sil = pct_range(&m, 0, ske, 50.0);
                                let sp_from = (ske as i64).max(ps_k - 4).max(0) as usize;
                                let hi_sp = pct_range(&m, sp_from, m.len(), 80.0);
                                if hi_sp - hi_sil >= 2.0 {
                                    let hi_cut = hi_sil + (1.4f64).max((2.4f64).min(0.45 * (hi_sp - hi_sil)));
                                    let mut cur = ps_k;
                                    while cur > sil_k_end && (m[cur as usize - 1] as f64) >= hi_cut {
                                        cur -= 1;
                                    }
                                    if cur < ps_k && (ps_k - cur) >= 3 {
                                        let cand = np::round_dec((i0 as i64 + cur) as f64 * 0.010, 3);
                                        if (k == 0 || cand > prev_e + 0.020) && cand < ps - 0.020 {
                                            s[k] = cand;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

pub fn finalize_aligned_times(
    raw_starts: &[i32],
    raw_ends: &[i32],
    lookahead: f64,
    frame_step: f64,
    held_attr: bool,
    audio: &[f32],
    phonemes: &[String],
) -> (Vec<f64>, Vec<f64>) {
    let n = raw_starts.len();
    let mut s: Vec<f64> = raw_starts
        .iter()
        .map(|&r| ((r as f64 - lookahead) * frame_step).max(0.0))
        .collect();
    let mut e: Vec<f64> = raw_ends
        .iter()
        .zip(s.iter())
        .map(|(&r, &sv)| ((r as f64 - lookahead) * frame_step).max(sv))
        .collect();
    if held_attr && n > 0 {
        apply_post_pause_10ms_onset_pullback(&mut s, &e, audio, phonemes);
    }
    for k in 1..n {
        if s[k] < e[k - 1] {
            s[k] = e[k - 1];
        }
        if e[k] < s[k] {
            e[k] = s[k];
        }
    }
    for k in (0..n.saturating_sub(1)).rev() {
        if e[k] > s[k + 1] {
            e[k] = s[k + 1];
        }
        if s[k] > e[k] {
            s[k] = e[k].max(0.0);
        }
    }
    (s, e)
}

pub struct PipelineOut {
    pub acoustic_starts: Vec<i32>,
    pub acoustic_ends: Vec<i32>,
    pub logprob_starts: Vec<i32>,
    pub logprob_ends: Vec<i32>,
    pub fin1_s: Vec<f64>,
    pub fin1_e: Vec<f64>,
    pub fin2_s: Vec<f64>,
    pub fin2_e: Vec<f64>,
    pub tokens: Vec<serde_json::Value>,
}

#[allow(clippy::too_many_arguments)]
pub fn run_pipeline(
    raw_starts: &[i32],
    raw_ends: &[i32],
    peak_frames: &[i32],
    peak_conf: &[f32],
    names: &[String],
    audio: &[f32],
    pauses: &[(f64, f64)],
    total_frames: usize,
    logprobs: &[f32],
    vocab: usize,
    token_ids: &[i32],
    token2id: &HashMap<String, i32>,
    blank_id: i32,
    lookahead: f64,
    frame_step: f64,
    duration: f64,
) -> PipelineOut {
    let mut rs = raw_starts.to_vec();
    let mut re_ = raw_ends.to_vec();
    apply_acoustic_held_blank(&mut rs, &mut re_, total_frames, lookahead, frame_step, audio, pauses);
    let acoustic_starts = rs.clone();
    let acoustic_ends = re_.clone();
    let (mut base_s, base_e) = finalize_aligned_times(&rs, &re_, lookahead, frame_step, true, audio, names);
    let rs_pre = rs.clone();
    apply_logprob_held_blank(
        &mut rs,
        &mut re_,
        logprobs,
        vocab,
        total_frames,
        token_ids,
        names,
        token2id,
        blank_id,
        audio,
        lookahead,
        frame_step,
    );
    let logprob_starts = rs.clone();
    let logprob_ends = re_.clone();
    let (mut s_secs, e_secs) = finalize_aligned_times(&rs, &re_, lookahead, frame_step, true, audio, names);
    let fin2_s = s_secs.clone();
    let fin2_e = e_secs.clone();
    for k in 0..s_secs.len() {
        if rs[k] == rs_pre[k] && (s_secs[k] - base_s[k]).abs() > 1e-4 {
            let prev_e = if k == 0 { 0.0 } else { e_secs[k - 1] };
            if prev_e - 1e-4 <= base_s[k] && base_s[k] <= e_secs[k] + 1e-4 {
                s_secs[k] = e_secs[k].min(prev_e.max(base_s[k]));
            }
        }
    }
    apply_post_pause_fricative_logprob_pullback(
        &mut s_secs,
        &mut base_s,
        &e_secs,
        logprobs,
        names,
        token2id,
        blank_id,
        vocab,
        total_frames,
        lookahead,
        frame_step,
    );
    let pk_secs: Vec<f64> = peak_frames
        .iter()
        .map(|&f| ((f as f64 - lookahead) * frame_step).max(0.0))
        .collect();
    let mut tokens = Vec::with_capacity(s_secs.len());
    for k in 0..s_secs.len() {
        let s_final = duration.min(s_secs[k].max(0.0));
        let e_final = duration.min(s_final.max(e_secs[k]));
        let bs_final = duration.min(base_s[k].max(0.0));
        let be_final = duration.min(bs_final.max(base_e[k]));
        let pk_final = duration.min(s_final.max(e_final.min(pk_secs[k])));
        let bstart = if (bs_final - s_final).abs() > 1e-4 {
            serde_json::json!(np::round_dec(bs_final, 3))
        } else {
            serde_json::Value::Null
        };
        let bend = if (be_final - e_final).abs() > 1e-4 {
            serde_json::json!(np::round_dec(be_final, 3))
        } else {
            serde_json::Value::Null
        };
        tokens.push(serde_json::json!({
            "phoneme": names[k],
            "start": np::round_dec(s_final, 3),
            "end": np::round_dec(e_final, 3),
            "start_frame": (s_final / frame_step).round_ties_even() as i64,
            "end_frame": (e_final / frame_step).round_ties_even() as i64,
            "peak_frame": peak_frames[k],
            "peak_timestamp": np::round_dec(pk_final, 3),
            "confidence": np::round_dec(peak_conf[k] as f64, 2),
            "baseline_start": bstart,
            "baseline_end": bend,
        }));
    }
    PipelineOut {
        acoustic_starts,
        acoustic_ends,
        logprob_starts,
        logprob_ends,
        fin1_s: base_s,
        fin1_e: base_e,
        fin2_s,
        fin2_e,
        tokens,
    }
}

// ---------------------------------------------------------------------------
// Spectral change-point boundaries (mirrors find_wasl_spectral_boundary and
// find_idgham_release_boundary in aligner/ctc_aligner.py).
// ---------------------------------------------------------------------------

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0f32;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

/// Optimal 1..n-1 split index minimising 2-segment piecewise-constant SSE.
fn solve_2seg_sse(sub: &[f32], ncols: usize) -> usize {
    let t_len = sub.len() / ncols;
    let mut csum = vec![0f32; (t_len + 1) * ncols];
    for t in 0..t_len {
        for c in 0..ncols {
            csum[(t + 1) * ncols + c] = csum[t * ncols + c] + sub[t * ncols + c];
        }
    }
    let mut csq = vec![0f64; t_len + 1];
    for t in 0..t_len {
        let row = &sub[t * ncols..(t + 1) * ncols];
        let mut sq = vec![0f32; ncols];
        for c in 0..ncols {
            sq[c] = row[c] * row[c];
        }
        csq[t + 1] = csq[t] + crate::np::pairwise_sum(&sq) as f64;
    }

    let mut best_t = 1usize;
    let mut best_sse = f64::INFINITY;
    let total_vec = &csum[t_len * ncols..(t_len + 1) * ncols];
    let total_sq = csq[t_len];
    for t in 1..t_len {
        let s_left = &csum[t * ncols..(t + 1) * ncols];
        let mut s_right = vec![0f32; ncols];
        for c in 0..ncols {
            s_right[c] = total_vec[c] - s_left[c];
        }
        let sse1 = csq[t] - dot_f32(s_left, s_left) as f64 / t as f64;
        let sse2 = (total_sq - csq[t]) - dot_f32(&s_right, &s_right) as f64 / (t_len - t) as f64;
        let sse = sse1 + sse2;
        if sse < best_sse {
            best_sse = sse;
            best_t = t;
        }
    }
    best_t
}

fn row_mean(feats: &[f32], nf: usize, lo_b: usize, hi_b: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(nf);
    for f in 0..nf {
        out.push(crate::np::mean_f32(&feats[f * 23 + lo_b..f * 23 + hi_b]));
    }
    out
}

pub fn find_wasl_spectral_boundary(
    audio: &[f32],
    peak_time_s: f64,
    curr_start_s: f64,
    frame_step: f64,
) -> Option<f64> {
    let f0 = 0.max((peak_time_s / frame_step).round_ties_even() as i64 + 1) as usize;
    let f1 = (curr_start_s / frame_step + 1e-6).floor() as i64;
    if f1 - (f0 as i64) < 3 {
        return None;
    }
    let feats = extract_40ms_logmel(audio, f0, f1.max(0) as usize, frame_step)?;
    let nf40 = feats.len() / 23;
    if nf40 < 3 {
        return None;
    }

    let mut lo = 0usize;
    let search_k = 5.min(nf40.saturating_sub(3));
    if search_k >= 2 {
        let v_score = row_mean(&feats, nf40, 3, 18);
        let mut k_peak = 0usize;
        let mut best = v_score[0];
        for k in 1..search_k {
            if v_score[k] > best {
                best = v_score[k];
                k_peak = k;
            }
        }
        if k_peak > 0 && v_score[k_peak] - v_score[0] > 0.6 {
            let pre_min = v_score[..k_peak].iter().cloned().fold(f32::INFINITY, f32::min);
            let post_hi = nf40.min(k_peak + 5);
            let post_min = v_score[k_peak + 1..post_hi]
                .iter()
                .cloned()
                .fold(f32::INFINITY, f32::min);
            if pre_min >= v_score[0] - 0.15 && v_score[k_peak] - post_min > 0.4 {
                lo = k_peak;
            }
        }
    }

    let mut hi = nf40.min(lo + 9);
    if hi.saturating_sub(lo) < 3 {
        hi = nf40;
    }
    let sub = &feats[lo * 23..hi * 23];
    let best_t = solve_2seg_sse(sub, 23);
    Some(crate::np::round_dec((f0 + lo + best_t) as f64 * frame_step, 3))
}

pub fn find_idgham_release_boundary(
    audio: &[f32],
    c0_start_s: f64,
    c0_end_s: f64,
    max_horizon_s: f64,
    frame_step: f64,
    is_nasal: bool,
) -> Option<f64> {
    let hi_t = c0_end_s.min(c0_start_s + max_horizon_s);
    let f0 = 0.max((c0_start_s / frame_step).round_ties_even() as i64) as usize;
    let f1 = 0.max((hi_t / frame_step).round_ties_even() as i64) as usize;
    let feats = extract_40ms_logmel(audio, f0, f1, frame_step)?;
    let nf = feats.len() / 23;
    if nf < 2 {
        return None;
    }

    let vs = row_mean(&feats, nf, 3, 18);
    let mut hi_f = nf;
    let mut kp = 0usize;
    for k in 1..nf {
        if vs[k] > vs[kp] {
            kp = k;
        }
    }
    if kp >= 1 && kp < nf - 1 && (vs[kp] - vs[nf - 1]) >= 1.2 {
        hi_f = 2.max(kp + 1);
    }
    let sub = &feats[..hi_f * 23];
    let best_t = solve_2seg_sse(sub, 23);

    if is_nasal {
        let left = &sub[..best_t * 23];
        let right = &sub[best_t * 23..];
        let mut lv: Vec<f32> = Vec::with_capacity(left.len() / 23 * 15);
        for f in 0..left.len() / 23 {
            for c in 3..18 {
                lv.push(left[f * 23 + c]);
            }
        }
        let mut rv: Vec<f32> = Vec::with_capacity(right.len() / 23 * 15);
        for f in 0..right.len() / 23 {
            for c in 3..18 {
                rv.push(right[f * 23 + c]);
            }
        }
        let vd_mid = crate::np::mean_f32(&rv) - crate::np::mean_f32(&lv);
        if kp == 0 && (vs[0] - vs[nf - 1]) >= 0.60 && vd_mid <= -0.45 {
            return None;
        }
        if f0 >= 2 {
            if let Some(fpre) = extract_40ms_logmel(audio, f0 - 2, f0 + 1, frame_step) {
                let npf = fpre.len() / 23;
                if npf >= 3 {
                    let pre_rise = crate::np::mean_f32(&fpre[2 * 23 + 3..2 * 23 + 18])
                        - crate::np::mean_f32(&fpre[3..18]);
                    if pre_rise >= 0.60 && vd_mid <= 0.30 {
                        return None;
                    }
                }
            }
        }
    }

    Some(crate::np::round_dec((f0 + best_t) as f64 * frame_step + 0.020, 3))
}
