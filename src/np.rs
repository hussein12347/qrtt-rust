//! Bit-exact re-implementations of the NumPy primitives the Python VAD relies on.

/// NumPy's pairwise summation (loops.c.src) for float32 add.reduce.
pub fn pairwise_sum(a: &[f32]) -> f32 {
    let n = a.len();
    if n == 0 {
        return 0.0;
    }
    if n < 8 {
        let mut res = 0.0f32;
        for &v in a {
            res += v;
        }
        return res;
    }
    if n <= 128 {
        let mut r = [0f32; 8];
        for i in 0..8 {
            r[i] = a[i];
        }
        let mut i = 8usize;
        while i < n - (n % 8) {
            for k in 0..8 {
                r[k] += a[i + k];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        return res;
    }
    let mut n2 = n / 2;
    n2 -= n2 % 8;
    pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
}

#[inline]
pub fn mean_f32(a: &[f32]) -> f32 {
    pairwise_sum(a) / a.len() as f32
}

/// np.mean of a boolean mask -> float64.
#[inline]
pub fn mean_bool(a: &[bool]) -> f64 {
    let c = a.iter().filter(|&&x| x).count();
    c as f64 / a.len() as f64
}

/// `np.percentile(values, q)` for a float32 array and a scalar `q`. Like numpy 2.x, the
/// interpolation runs in float32 and measures from the nearer neighbour. Sorts `values`.
pub fn percentile_linear(values: &mut [f32], q: f64) -> f32 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let last = values.len() - 1;
    let idx = q / 100.0 * last as f64;
    let lo = idx.floor() as usize;
    let (a, b) = (values[lo], values[(lo + 1).min(last)]);
    let t = idx - lo as f64;
    if t >= 0.5 {
        b - (b - a) * (1.0 - t) as f32
    } else {
        a + (b - a) * t as f32
    }
}

/// `np.median` of a float32 array: the middle pair is averaged in float32.
pub fn median(values: &[f32]) -> f32 {
    let mut s = values.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = s.len();
    if n == 0 {
        f32::NAN
    } else if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    }
}

/// Python's round(x, ndigits): round the exact binary value, ties to even, via decimal formatting.
pub fn round_dec(x: f64, nd: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{:.*}", nd, x).parse::<f64>().unwrap()
}
