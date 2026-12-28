//! From log-probabilities to phonemes on one global timeline (`_decode_ctc`, `transcribe_audio`).

use crate::audio::vad::Segment;
use crate::math::{argmax, max, nearest, pairwise_sum, r3, round};
use crate::model::{LogProbs, Phoneme, Timeline, Tokens, BLANK, FRAME};

/// The phonemes of one stretch of speech, timed from its start.
#[derive(Clone, Default)]
pub struct Heard {
    pub phonemes: Vec<Phoneme>,
    pub logprobs: LogProbs,
}

/// `tokens.txt`: one `token id` per line.
pub fn parse_tokens(txt: &str) -> Vec<String> {
    let mut names = Vec::new();
    for (token, id) in txt.lines().filter_map(|line| line.rsplit_once(' ')) {
        if let Ok(id) = id.trim().parse::<usize>() {
            names.resize(names.len().max(id + 1), "<blank>".to_string());
            names[id] = token.to_string();
        }
    }
    names
}

pub fn token_ids(names: &[String]) -> Tokens {
    names.iter().enumerate().map(|(id, name)| (name.clone(), id)).collect()
}

/// Greedy decoding: every run of one token becomes a phoneme.
pub fn decode(logprobs: LogProbs, names: &[String]) -> Heard {
    let best: Vec<usize> = (0..logprobs.frames()).map(|f| argmax(logprobs.row(f))).collect();
    let mut phonemes = Vec::new();
    let mut start = 0;
    for run in best.chunk_by(|a, b| a == b) {
        let (token, end) = (run[0], start + run.len());
        if let Some(name) = names.get(token).filter(|n| token != BLANK && !n.is_empty() && *n != "<blank>") {
            let peak =
                (start..end).fold(start, |p, f| if logprobs.at(f, token) > logprobs.at(p, token) { f } else { p });
            // Confidence: how far the best probability is above the second best.
            let row = logprobs.row(peak);
            let top = max(row);
            let mut odds: Vec<f32> = row.iter().map(|v| (v - top).exp()).collect();
            let sum = pairwise_sum(&odds);
            odds.sort_by(|a, b| b.total_cmp(a));
            phonemes.push(Phoneme {
                phoneme: name.clone(),
                start: round(start as f64 * FRAME, 4),
                end: round(end as f64 * FRAME, 4),
                confidence: round((odds[0] / sum - odds[1] / sum) as f64, 4),
                start_frame: start as i64,
                end_frame: end as i64,
                peak_frame: peak as i64,
                peak_timestamp: round(peak as f64 * FRAME, 4),
                ..Default::default()
            });
        }
        start = end;
    }
    Heard { phonemes, logprobs }
}

/// Places the segments on the timeline of the recording. What lies between them is pure blank.
pub fn assemble(duration: f64, segments: &[Segment], heard: &[Heard]) -> Timeline {
    let frames = (duration / FRAME).ceil() as usize;
    let vocab = heard.iter().map(|h| h.logprobs.vocab).max().unwrap_or(0);
    let mut data = vec![-50f32; frames * vocab];
    data.iter_mut().skip(BLANK).step_by(vocab.max(1)).for_each(|v| *v = 0.0);
    let mut phonemes = Vec::new();
    for (i, (segment, h)) in segments.iter().zip(heard).enumerate() {
        let start = nearest(segment.start / FRAME) as usize;
        let next = segments.get(i + 1).map_or(frames, |s| nearest(s.start / FRAME) as usize);
        let end = (start + h.logprobs.frames()).min(frames).min(next);
        if end > start {
            data[start * vocab..end * vocab].copy_from_slice(&h.logprobs.data[..(end - start) * vocab]);
        }
        for p in h.phonemes.iter().filter(|p| p.start <= segment.end - segment.start + 0.40) {
            let (from, to) = (r3(segment.start + p.start), r3(duration).min(r3(segment.start + p.end)));
            let peak = if p.peak_frame > 0 { segment.start + p.peak_timestamp } else { (from + to) / 2.0 };
            phonemes.push(Phoneme {
                start: from,
                end: to,
                start_frame: start as i64 + p.start_frame,
                end_frame: start as i64 + p.end_frame,
                peak_frame: start as i64 + p.peak_frame,
                peak_timestamp: r3(duration).min(r3(peak)),
                ..p.clone()
            });
        }
    }
    phonemes.sort_by(|a, b| a.start.total_cmp(&b.start));
    Timeline { phonemes, logprobs: LogProbs { data, vocab } }
}
