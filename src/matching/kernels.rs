//! JumpDTW wraparound DP and Myers bit-parallel search (mirrors matching/kernels.py).

use super::phonetics::sub_cost;

pub struct ViterbiOut {
    pub char_word_map: Vec<i32>,
    pub char_j_map: Vec<i32>,
}

const INF: f64 = 1e9;

/// The wrap costs use fused multiply-adds because numba compiles the Python kernel that way
/// (`fastmath=True`). The rounding decides between equally good paths, so a separate multiply
/// and add would sometimes give a repeated word different phonemes than Python does.
#[allow(clippy::too_many_arguments)]
pub fn global_viterbi(
    p_codes: &[i32],
    r_codes: &[i32],
    r_phone_to_word: &[i32],
    word_starts_mask: &[bool],
    word_ends_mask: &[bool],
    del_costs: &[f64],
    ins_costs: &[f64],
    wrap_penalty: f64,
    wrap_span_weight: f64,
    confusion_cost: f64,
) -> ViterbiOut {
    let m = p_codes.len();
    let n = r_codes.len();

    let mut dp_prev = vec![INF; n + 1];
    let mut dp_curr = vec![INF; n + 1];
    dp_prev[0] = 0.0;
    for j in 1..=n {
        dp_prev[j] = dp_prev[j - 1] + del_costs[j - 1];
    }

    let mut backtrack_op = vec![0u8; (m + 1) * (n + 1)];
    let mut wrap_from_j = vec![0u16; (m + 1) * (n + 1)];

    let mut min_c_after = vec![0f64; n + 2];
    let mut best_j_after = vec![0i32; n + 2];

    for i in 1..=m {
        let p_code = p_codes[i - 1];
        let ins_c = ins_costs[i - 1];
        dp_curr[0] = dp_prev[0] + ins_c;
        backtrack_op[i * (n + 1)] = 2;

        for j in 1..=n {
            let asr_ins_opt = dp_prev[j] + ins_c;
            let ref_del_opt = dp_curr[j - 1] + del_costs[j - 1];
            let sub_opt = dp_prev[j - 1] + sub_cost(p_code, r_codes[j - 1], confusion_cost);

            let mut best = sub_opt;
            let mut choice = 1u8;
            if asr_ins_opt < best {
                best = asr_ins_opt;
                choice = 2;
            }
            if ref_del_opt < best {
                best = ref_del_opt;
                choice = 3;
            }

            dp_curr[j] = best;
            backtrack_op[i * (n + 1) + j] = choice;
        }

        let mut current_min_c = INF;
        let mut current_best_j: i32 = -1;
        min_c_after[n + 1] = INF;
        best_j_after[n + 1] = -1;

        let mut j = n as i64;
        while j >= 0 {
            let ju = j as usize;
            if word_ends_mask[ju] && dp_curr[ju] < INF {
                let w_end = r_phone_to_word[ju - 1] as f64;
                let c = wrap_span_weight.mul_add(w_end, dp_curr[ju]);
                if c < current_min_c {
                    current_min_c = c;
                    current_best_j = ju as i32;
                }
            }
            min_c_after[ju] = current_min_c;
            best_j_after[ju] = current_best_j;
            j -= 1;
        }

        let mut has_wrap = false;
        for j_start in 0..=n {
            if word_starts_mask[j_start] {
                let c_after = min_c_after[j_start + 1];
                if c_after < INF {
                    let w_start = if j_start < n {
                        r_phone_to_word[j_start]
                    } else {
                        r_phone_to_word[n - 1] + 1
                    };
                    let new_cost = (-wrap_span_weight).mul_add(w_start as f64, c_after + wrap_penalty);
                    if new_cost < dp_curr[j_start] {
                        dp_curr[j_start] = new_cost;
                        backtrack_op[i * (n + 1) + j_start] = 4;
                        wrap_from_j[i * (n + 1) + j_start] =
                            best_j_after[j_start + 1] as u16;
                        has_wrap = true;
                    }
                }
            }
        }

        if has_wrap {
            for j in 1..=n {
                let ref_del_opt = dp_curr[j - 1] + del_costs[j - 1];
                if ref_del_opt < dp_curr[j] {
                    dp_curr[j] = ref_del_opt;
                    backtrack_op[i * (n + 1) + j] = 3;
                }
            }
        }

        dp_prev.copy_from_slice(&dp_curr);
    }

    let mut best_score = INF;
    let mut best_j: i32 = -1;
    for j in 1..=n {
        if word_ends_mask[j] && dp_curr[j] < best_score {
            best_score = dp_curr[j];
            best_j = j as i32;
        }
    }

    let mut char_word_map = vec![-1i32; m];
    let mut char_j_map = vec![-1i32; m];
    let mut ci = m as i64;
    let mut cj = best_j as i64;

    while ci > 0 {
        let idx = (ci as usize) * (n + 1) + (cj as usize);
        let op = backtrack_op[idx];
        match op {
            1 => {
                let w = r_phone_to_word[(cj - 1) as usize];
                char_word_map[(ci - 1) as usize] = w;
                char_j_map[(ci - 1) as usize] = (cj - 1) as i32;
                ci -= 1;
                cj -= 1;
            }
            2 => {
                let w = if cj > 0 { r_phone_to_word[(cj - 1) as usize] } else { -1 };
                char_word_map[(ci - 1) as usize] = w;
                char_j_map[(ci - 1) as usize] = if cj > 0 { (cj - 1) as i32 } else { -1 };
                ci -= 1;
            }
            3 => {
                cj -= 1;
            }
            4 => {
                cj = wrap_from_j[idx] as i64;
            }
            _ => {
                if cj > 0 {
                    cj -= 1;
                } else {
                    ci -= 1;
                }
            }
        }
    }

    ViterbiOut {
        char_word_map,
        char_j_map,
    }
}

/// Gene Myers' 64-bit bit-parallel substring search.
pub fn bit_parallel_search(
    query_codes: &[i32],
    text_codes: &[i32],
    max_dist: i32,
) -> (Vec<usize>, Vec<usize>, Vec<i32>) {
    let n = query_codes.len();
    let m = text_codes.len();
    let mut char_mask = vec![0u64; 2048];
    for i in 0..n {
        let c = query_codes[i];
        if c >= 0 && c < 2048 {
            char_mask[c as usize] |= 1u64 << i;
        }
    }
    let full_mask: u64 = if n >= 64 { u64::MAX } else { (1u64 << n) - 1 };
    let top_mask: u64 = 1u64 << (n - 1);
    let mut vp = full_mask;
    let mut vn = 0u64;
    let mut curr_dist = n as i32;

    let mut starts = Vec::new();
    let mut ends = Vec::new();
    let mut dists = Vec::new();

    for j in 0..m {
        let code = text_codes[j];
        let pm = if code >= 0 && code < 2048 { char_mask[code as usize] } else { 0 };
        let x = pm | vn;
        let d0 = (((pm & vp).wrapping_add(vp)) ^ vp) | x;
        let hn = vp & d0;
        let hp = vn | (!(vp | d0) & full_mask);

        if (hp & top_mask) != 0 {
            curr_dist += 1;
        }
        if (hn & top_mask) != 0 {
            curr_dist -= 1;
        }

        let hp = (hp << 1) & full_mask;
        let hn = (hn << 1) & full_mask;
        vp = (hn | (!(d0 | hp) & full_mask)) & full_mask;
        vn = hp & d0;

        if curr_dist <= max_dist {
            let match_end = j + 1;
            starts.push(match_end.saturating_sub(n));
            ends.push(match_end);
            dists.push(curr_dist);
        }
    }
    (starts, ends, dists)
}

pub fn refine_match_start(q_codes: &[i32], t_codes: &[i32], end_idx: usize, max_d: i32) -> usize {
    let n = q_codes.len();
    let win_len = end_idx.min(n + max_d as usize + 4);
    let mut char_mask = vec![0u64; 2048];
    for i in 0..n {
        let c = q_codes[n - 1 - i];
        if c >= 0 && c < 2048 {
            char_mask[c as usize] |= 1u64 << i;
        }
    }
    let full_mask: u64 = if n >= 64 { u64::MAX } else { (1u64 << n) - 1 };
    let top_mask: u64 = 1u64 << (n - 1);
    let mut vp = full_mask;
    let mut vn = 0u64;
    let mut curr_dist = n as i32;
    let mut best_dist = 999i32;
    let mut best_len = n;

    for k in 0..win_len {
        let code = t_codes[end_idx - 1 - k];
        let pm = if code >= 0 && code < 2048 { char_mask[code as usize] } else { 0 };
        let x = pm | vn;
        let d0 = (((pm & vp).wrapping_add(vp)) ^ vp) | x;
        let hn = vp & d0;
        let hp = vn | (!(vp | d0) & full_mask);

        if (hp & top_mask) != 0 {
            curr_dist += 1;
        }
        if (hn & top_mask) != 0 {
            curr_dist -= 1;
        }

        let hp = (hp << 1) & full_mask;
        let hn = (hn << 1) & full_mask;
        vp = (hn | (!(d0 | hp) & full_mask)) & full_mask;
        vn = hp & d0;

        if curr_dist <= max_d && curr_dist <= best_dist {
            best_dist = curr_dist;
            best_len = k + 1;
        }
    }
    end_idx - best_len
}
