//! Onsets after a pause, moved back to where the sound really begins
//! (`_apply_post_pause_10ms_onset_pullback`, `_apply_post_pause_fricative_logprob_pullback`).

use super::silence::noise_floor;
use crate::audio::{spectrum::band_energy, Signal};
use crate::math::{nearest, percentile_f64, r3};
use crate::model::{LogProbs, Phoneme, Tokens, BLANK, FRAME, LOOKAHEAD_S};
use std::ops::Range;

/// The percentile of a part of the values, NaN when the part is empty.
fn percentile_of(values: &[f32], range: Range<i64>, q: f64) -> f64 {
    let end = range.end.clamp(0, values.len() as i64) as usize;
    percentile_f64(&values[(range.start.max(0) as usize).min(end)..end], q)
}

fn index10(t: f64) -> i64 {
    nearest(t / 0.010)
}

/// How to look for the breathy start of a sound in the high mel bands.
struct Breath {
    bands: Range<usize>,
    window: f64,
    reach: f64,
    /// The rise that counts as sound: a share of the whole rise within these limits.
    share: f64,
    limits: (f64, f64),
    shortest: i64,
}

const ANY: Breath = Breath { bands: 12..23, window: 0.280, reach: 0.180, share: 0.25, limits: (1.0, 2.0), shortest: 2 };
const FRICATIVE: Breath =
    Breath { bands: 14..23, window: 0.220, reach: 0.140, share: 0.45, limits: (1.4, 2.4), shortest: 3 };

impl Breath {
    fn onset(&self, audio: &[f32], start: f64, end: f64, gap: f64) -> Option<f64> {
        let from = (start - (gap - 0.010).min(self.window)).max(0.0);
        let (first, energy) = band_energy(audio, from, end.min(start + 0.080), self.bands.clone())?;
        let first = first as i64;
        let quiet = (index10(start - (gap - 0.020).min(self.reach)) - first).max(3);
        let now = (index10(start) - first).min(energy.len() as i64 - 1);
        if energy.len() < 10 || quiet >= now - 2 {
            return None;
        }
        let silence = percentile_of(&energy, 0..quiet, 50.0);
        let rise = percentile_of(&energy, quiet.max(now - 4)..energy.len() as i64, 80.0) - silence;
        let cut = silence + self.limits.0.max(self.limits.1.min(self.share * rise));
        let mut at = now;
        while at > quiet && energy[at as usize - 1] as f64 >= cut {
            at -= 1;
        }
        (rise >= 2.0 && now - at >= self.shortest).then(|| r3((first + at) as f64 * 0.010))
    }
}

pub fn pull_back_10ms(s: &mut [f64], e: &[f64], signal: &Signal, phonemes: &[Phoneme]) {
    let rms = &signal.rms10;
    if rms.is_empty() {
        return;
    }
    let floor = noise_floor(rms, percentile_f64);
    for k in 0..s.len() {
        let (start, previous) = (s[k], if k == 0 { 0.0 } else { e[k - 1] });
        let gap = start - previous;
        let back = (gap - 0.020).min(0.140);
        let speech = percentile_of(rms, index10(start)..index10(e[k].min(start + 0.250)), 75.0);
        if gap <= 0.040 || back < 0.040 || speech.is_nan() {
            continue;
        }
        let from = index10(start - back);
        let quiet_from = index10(start - (gap - 0.010).min(0.240)).max(0);
        let silence = percentile_of(rms, quiet_from..from.max(quiet_from + 2), 50.0);
        let silence = if silence.is_nan() { floor } else { silence };
        let mut moved = false;
        if speech - silence >= 6.0 {
            let cut = (silence + 4.0).max((speech - 10.0).min(silence + 7.0));
            let loud = |j: i64| rms[j as usize] as f64 >= cut;
            if let Some(j) = (from.max(0)..index10(start).min(rms.len() as i64 - 1)).find(|&j| loud(j) && loud(j + 1)) {
                s[k] = r3(j as f64 * 0.010);
                moved = true;
            }
        }
        let free = |onset: &f64| k == 0 || *onset > previous + 0.020;
        let now = s[k];
        if now - previous >= 0.080 {
            if let Some(onset) = ANY.onset(signal.samples, now, e[k], now - previous).filter(free) {
                if onset < now {
                    s[k] = onset;
                    moved = true;
                }
            }
        }
        if !moved && phonemes[k].phoneme.starts_with(['ف', 'س', 'ش', 'ص', 'ث', 'ح']) {
            if let Some(onset) = FRICATIVE.onset(signal.samples, start, e[k], gap).filter(free) {
                if onset < start - 0.020 {
                    s[k] = onset;
                }
            }
        }
    }
}

/// A fricative after a pause starts where the model first hears its bare consonant.
pub fn pull_back_fricatives(
    s: &mut [f64],
    base: &mut [f64],
    e: &[f64],
    lp: &LogProbs,
    phonemes: &[Phoneme],
    tokens: &Tokens,
) {
    for (k, p) in phonemes.iter().enumerate() {
        let letters: Vec<char> = p.phoneme.chars().collect();
        let [consonant, '\u{64e}' | '\u{64f}' | '\u{650}'] = letters[..] else { continue };
        let previous = if k == 0 { 0.0 } else { e[k - 1] };
        if !"فثخحشصس".contains(consonant) || k > 0 && s[k] - previous < 0.16 {
            continue;
        }
        let Some(&bare) = tokens.get(&consonant.to_string()).filter(|&&id| id != BLANK) else { continue };
        let frame = nearest((s[k] + LOOKAHEAD_S) / FRAME);
        let hears = |f: i64, id: usize, least: f64| {
            (0..lp.frames() as i64).contains(&f) && {
                let top = lp.top(f as usize);
                top.0 == id && top.1 >= least
            }
        };
        let own = tokens.get(&p.phoneme).is_some_and(|&id| hears(frame - 1, id, -12.0));
        let last = frame - if own { 2 } else { 1 };
        let count = (frame - 7..=last).rev().take_while(|&f| hears(f, bare, -14.5)).count() as i64;
        let onset = r3((last + 1 - count) as f64 * FRAME - LOOKAHEAD_S);
        if count >= 2 && (k == 0 || onset > previous + 0.020) && onset >= 0.0 && onset < s[k] {
            s[k] = onset;
            base[k] = base[k].min(onset);
        }
    }
}
