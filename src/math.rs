//! NumPy and Python arithmetic, bit for bit: the results are compared with the Python pipeline exactly.

/// NumPy's pairwise float32 summation.
pub fn pairwise_sum(a: &[f32]) -> f32 {
    let n = a.len();
    if n < 8 {
        return a.iter().fold(0.0, |sum, v| sum + v);
    }
    if n > 128 {
        let (left, right) = a.split_at(n / 2 - (n / 2) % 8);
        return pairwise_sum(left) + pairwise_sum(right);
    }
    let mut blocks = a.chunks_exact(8);
    let mut r = [0f32; 8];
    r.copy_from_slice(blocks.next().unwrap());
    for block in &mut blocks {
        r.iter_mut().zip(block).for_each(|(r, v)| *r += v);
    }
    let sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    blocks.remainder().iter().fold(sum, |sum, v| sum + v)
}

pub fn mean(a: &[f32]) -> f32 {
    pairwise_sum(a) / a.len() as f32
}

/// The mean of the squares.
pub fn power(a: &[f32]) -> f32 {
    mean(&a.iter().map(|v| v * v).collect::<Vec<_>>())
}

fn sorted(values: &[f32]) -> Vec<f32> {
    let mut v = values.to_vec();
    v.sort_by(f32::total_cmp);
    v
}

/// `np.percentile` of a float32 array: numpy 2 interpolates in float32, from the nearer neighbour.
pub fn percentile(values: &[f32], q: f64) -> f64 {
    let v = sorted(values);
    let idx = q / 100.0 * (v.len() - 1) as f64;
    let (a, b) = (v[idx as usize], v[(idx as usize + 1).min(v.len() - 1)]);
    let t = idx.fract();
    (if t >= 0.5 { b - (b - a) * (1.0 - t) as f32 } else { a + (b - a) * t as f32 }) as f64
}

/// The percentile numba computes: float64 throughout, NaN for no values.
pub fn percentile_f64(values: &[f32], q: f64) -> f64 {
    let v = sorted(values);
    if v.is_empty() {
        return f64::NAN;
    }
    let idx = q / 100.0 * (v.len() - 1) as f64;
    let (a, b) = (v[idx as usize] as f64, v[(idx as usize + 1).min(v.len() - 1)] as f64);
    a + (b - a) * idx.fract()
}

/// `np.median`: the middle pair is averaged in float32.
pub fn median(values: &[f32]) -> f32 {
    let (v, n) = (sorted(values), values.len());
    match n {
        0 => f32::NAN,
        _ if n % 2 == 1 => v[n / 2],
        _ => (v[n / 2 - 1] + v[n / 2]) / 2.0,
    }
}

pub fn max(a: &[f32]) -> f32 {
    a.iter().copied().fold(f32::NEG_INFINITY, f32::max)
}

pub fn min(a: &[f32]) -> f32 {
    a.iter().copied().fold(f32::INFINITY, f32::min)
}

/// Index of the first largest value.
pub fn argmax(a: &[f32]) -> usize {
    (1..a.len()).fold(0, |best, i| if a[i] > a[best] { i } else { best })
}

/// Index of the first smallest value.
pub fn argmin(a: &[f32]) -> usize {
    (1..a.len()).fold(0, |best, i| if a[i] < a[best] { i } else { best })
}

/// Python's `round(x, digits)`: rounds the exact binary value, ties to even.
pub fn round(x: f64, digits: usize) -> f64 {
    if x.is_finite() {
        format!("{x:.digits$}").parse().unwrap()
    } else {
        x
    }
}

/// Rounds a time to milliseconds.
pub fn r3(x: f64) -> f64 {
    round(x, 3)
}

/// Python's `int(round(x))`.
pub fn nearest(x: f64) -> i64 {
    x.round_ties_even() as i64
}
