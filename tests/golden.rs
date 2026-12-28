//! Checks the numeric building blocks against values produced by the Python pipeline's own
//! numpy and numba code (`tests/parity/make_golden.py`). Needs no models.

use qrtt_vad::matching::{kernels::global_viterbi, phonetics, qiraat::normalize_qiraat_name};
use qrtt_vad::np;
use serde_json::Value;

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn golden() -> Value {
    let path = std::env::var("QRTT_GOLDEN").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden.json").into());
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn numpy_statistics() {
    for (seed, want) in golden()["numpy"].as_array().unwrap().iter().enumerate() {
        let mut g = Lcg(seed as u64);
        let n = 1 + g.below(200);
        let a: Vec<f32> = (0..n).map(|_| g.next() as f32 * -3e-8f32).collect();
        let mut got: Vec<u32> = [1.0, 5.0, 25.0, 50.0, 75.0, 80.0, 85.0]
            .iter()
            .map(|&q| np::percentile_linear(&mut a.clone(), q).to_bits())
            .collect();
        got.push(np::median(&a).to_bits());
        got.push(np::mean_f32(&a).to_bits());
        let want: Vec<u32> = want.as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        assert_eq!(got, want, "array {seed} of {n} values");
    }
}

#[test]
fn repeated_words_with_equally_good_paths() {
    const LETTERS: [i32; 4] = [0x643, 0x64E, 0x628, 0x627];
    for case in golden()["viterbi"].as_array().unwrap() {
        let seed = case[0].as_u64().unwrap();
        let mut g = Lcg(seed);
        let count = 20 + g.below(40);
        let words: Vec<Vec<i32>> = (0..count)
            .map(|_| {
                let len = 2 + g.below(3);
                (0..len).map(|_| LETTERS[g.below(4)]).collect()
            })
            .collect();
        let mut said = Vec::new();
        for _ in 0..6 {
            let a = g.below(count);
            let b = a + 1 + g.below((count - a).min(12));
            for w in &words[a..b] {
                said.extend(w);
                if g.below(4) == 0 {
                    said.push(LETTERS[g.below(4)]);
                }
            }
        }
        let r: Vec<i32> = words.concat();
        let own: Vec<i32> = words.iter().enumerate().flat_map(|(i, w)| vec![i as i32; w.len()]).collect();
        let n = r.len();
        let edge = |j: usize| j > 0 && j < n && own[j] != own[j - 1];
        let starts: Vec<bool> = (0..=n).map(|j| j == 0 || edge(j)).collect();
        let ends: Vec<bool> = (0..=n).map(|j| j == n || edge(j)).collect();
        let out = global_viterbi(
            &said, &r, &own, &starts, &ends,
            &phonetics::deletion_costs(&r, 1.0, 0.25),
            &phonetics::insertion_costs(&said, 0.75, 0.25),
            0.8, 0.05, 0.25,
        );
        let want: Vec<i32> = case[1].as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as i32).collect();
        assert_eq!(out.char_j_map, want, "alignment {seed}");
    }
}

#[test]
fn qiraat_names() {
    for case in golden()["qiraat"].as_array().unwrap() {
        let name = case[0].as_str().unwrap();
        assert_eq!(normalize_qiraat_name(name), case[1].as_str().unwrap(), "{name}");
    }
}
