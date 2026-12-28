//! JumpDTW: matches the recited phonemes with the mushaf's, letting the reciter go back to the start
//! of any word (`_global_viterbi_fast` in src/matching/kernels.py).

use super::phonetics::{deletions, insertions, substitution};
use std::collections::HashMap;

const NEVER: f64 = 1e9;
const JUMP: f64 = 0.80;
const JUMP_PER_WORD: f64 = 0.05;
const TAKE: u8 = 1;
const INSERT: u8 = 2;
const DELETE: u8 = 3;
const BACK: u8 = 4;

/// The reference position of each recited phoneme; `word_of` numbers the word of each reference phoneme.
///
/// The jump costs use fused multiply-adds because numba compiles the Python kernel that way
/// (`fastmath=True`). The rounding decides between equally good paths, so a separate multiply and add
/// would sometimes give a repeated word different phonemes than Python does.
pub fn align(recited: &[char], reference: &[char], word_of: &[usize]) -> Vec<Option<usize>> {
    let n = reference.len();
    let (width, first_word) = (n + 1, word_of[0]);
    let words = word_of[n - 1] - first_word + 1;
    let edge = |j: usize| j == 0 || j == n || word_of[j] != word_of[j - 1];
    let edges: Vec<usize> = (0..=n).rev().filter(|&j| edge(j)).collect();
    let deletion = deletions(reference);
    let mut prev = vec![0.0];
    deletion.iter().for_each(|d| prev.push(prev[prev.len() - 1] + d));
    let mut curr = vec![0.0; width];
    let mut steps = vec![0u8; (recited.len() + 1) * width];
    // Where each jump to the start of a word came from.
    let mut sources = vec![0u32; (recited.len() + 1) * words];
    let mut costs: HashMap<char, Vec<f64>> = HashMap::new();

    for (i, (&phoneme, insertion)) in recited.iter().zip(insertions(recited)).enumerate() {
        let cost =
            costs.entry(phoneme).or_insert_with(|| reference.iter().map(|&r| substitution(phoneme, r)).collect());
        let steps = &mut steps[(i + 1) * width..(i + 2) * width];
        curr[0] = prev[0] + insertion;
        steps[0] = INSERT;
        for j in 1..=n {
            let (mut best, mut step) = (prev[j - 1] + cost[j - 1], TAKE);
            if prev[j] + insertion < best {
                (best, step) = (prev[j] + insertion, INSERT);
            }
            if curr[j - 1] + deletion[j - 1] < best {
                (best, step) = (curr[j - 1] + deletion[j - 1], DELETE);
            }
            (curr[j], steps[j]) = (best, step);
        }
        // From the last word to the first: the cheapest word end after each word start.
        let (mut cheapest, mut from, mut jumped) = (NEVER, 0, false);
        for &j in &edges {
            let arrived = curr[j];
            if j < n && cheapest < NEVER {
                let cost = (-JUMP_PER_WORD).mul_add(word_of[j] as f64, cheapest + JUMP);
                if cost < arrived {
                    (curr[j], steps[j], jumped) = (cost, BACK, true);
                    sources[(i + 1) * words + word_of[j] - first_word] = from as u32;
                }
            }
            if j > 0 {
                let cost = JUMP_PER_WORD.mul_add(word_of[j - 1] as f64, arrived);
                if cost < cheapest {
                    (cheapest, from) = (cost, j);
                }
            }
        }
        for j in 1..=n {
            if jumped && curr[j - 1] + deletion[j - 1] < curr[j] {
                (curr[j], steps[j]) = (curr[j - 1] + deletion[j - 1], DELETE);
            }
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    let ends = edges.iter().rev().filter(|&&j| j > 0);
    let mut j = *ends.reduce(|best, j| if prev[*j] < prev[*best] { j } else { best }).unwrap();
    let mut out = vec![None; recited.len()];
    let mut i = recited.len();
    while i > 0 {
        match steps[i * width + j] {
            BACK => j = sources[i * words + word_of[j] - first_word] as usize,
            DELETE => j -= 1,
            step => {
                out[i - 1] = j.checked_sub(1);
                i -= 1;
                j -= (step == TAKE) as usize;
            }
        }
    }
    out
}
