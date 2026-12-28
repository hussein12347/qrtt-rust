//! Global surah discovery: normalized phonetic index search (mirrors matching/detector.py part 1).

use std::collections::HashMap;
use std::fs;

use super::kernels::{bit_parallel_search, refine_match_start};
use super::phonetics::normalize_phoneme_query;

#[derive(Clone, Copy, Debug)]
pub struct FuzzyMatch {
    pub start: usize,
    pub end: usize,
    pub dist: i32,
}

pub fn filter_overlapping(matches: &mut Vec<FuzzyMatch>) -> Vec<FuzzyMatch> {
    if matches.is_empty() {
        return Vec::new();
    }
    matches.sort_by(|a, b| {
        (a.start, a.end, a.dist).cmp(&(b.start, b.end, b.dist))
    });
    let mut filtered: Vec<FuzzyMatch> = vec![matches[0]];
    for nxt in matches.iter().skip(1) {
        let cur = *filtered.last().unwrap();
        if nxt.start < cur.end {
            let cur_span = cur.end - cur.start;
            let nxt_span = nxt.end - nxt.start;
            if nxt.dist < cur.dist || (nxt.dist == cur.dist && nxt_span < cur_span) {
                *filtered.last_mut().unwrap() = *nxt;
            }
        } else {
            filtered.push(*nxt);
        }
    }
    filtered
}

/// `find_near_matches` over already-encoded code arrays.
pub fn find_near_matches_codes(query: &[i32], text: &[i32], max_dist: i32) -> Vec<FuzzyMatch> {
    if query.is_empty() || text.is_empty() || max_dist < 0 {
        return Vec::new();
    }
    let q = &query[..query.len().min(64)];
    let (starts, ends, dists) = bit_parallel_search(q, text, max_dist);
    let mut raw: Vec<FuzzyMatch> = starts
        .iter()
        .zip(ends.iter())
        .zip(dists.iter())
        .map(|((s, e), d)| FuzzyMatch { start: *s, end: *e, dist: *d })
        .collect();
    let filtered = filter_overlapping(&mut raw);
    filtered
        .iter()
        .map(|m| FuzzyMatch {
            start: refine_match_start(q, text, m.end, m.dist),
            end: m.end,
            dist: m.dist,
        })
        .collect()
}

pub fn str_to_codes(s: &str) -> Vec<i32> {
    s.chars().map(|c| c as i32).collect()
}

pub fn find_near_matches(query: &str, text: &[i32], max_dist: i32) -> Vec<FuzzyMatch> {
    if query.is_empty() || text.is_empty() || max_dist < 0 {
        return Vec::new();
    }
    let q: Vec<i32> = query.chars().take(64).map(|c| c as i32).collect();
    find_near_matches_codes(&q, text, max_dist)
}

/// Reads a C-order 2-D `<u2` .npy buffer (shape, rows, cols).
pub fn read_npy_u16_bytes(bytes: &[u8]) -> Result<(Vec<u16>, usize, usize), String> {
    if !bytes.starts_with(b"\x93NUMPY") {
        return Err("not a .npy file".to_string());
    }
    let major = bytes[6];
    let (header_len, header_start) = if major == 1 {
        let hl = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        (hl, 10usize)
    } else {
        let hl = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        (hl, 12usize)
    };
    let header = String::from_utf8_lossy(&bytes[header_start..header_start + header_len]).to_string();
    if !header.contains("<u2") {
        return Err(format!("unexpected dtype: {header}"));
    }
    let shape_at = header.find("'shape': (").ok_or_else(|| "missing shape in npy header".to_string())?;
    let rest = &header[shape_at + 10..];
    let close = rest.find(')').ok_or_else(|| "malformed shape in npy header".to_string())?;
    let dims: Vec<usize> = rest[..close]
        .split(',')
        .map(|t| t.trim())
        .filter(|t| !t.is_empty())
        .map(|t| t.parse::<usize>().unwrap())
        .collect();
    let (rows, cols) = if dims.len() == 2 { (dims[0], dims[1]) } else { (dims[0], 1) };
    let data_start = header_start + header_len;
    let count = rows * cols;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let o = data_start + i * 2;
        out.push(u16::from_le_bytes([bytes[o], bytes[o + 1]]));
    }
    Ok((out, rows, cols))
}

/// Reads a C-order 2-D `<u2` .npy file (shape, rows, cols).
pub fn read_npy_u16(path: &str) -> std::io::Result<(Vec<u16>, usize, usize)> {
    let bytes = fs::read(path)?;
    read_npy_u16_bytes(&bytes).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
}

pub struct PhoneticSearch {
    pub ref_ph_norm: String,
    pub ref_codes: Vec<i32>,
    pub index_array: Vec<(u16, u16)>,
    pub ayah_starts: HashMap<(u16, u16), usize>,
    pub is_loaded: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct SurahSearchResult {
    pub surah_number: i32,
    pub ayah_number: i32,
    pub distance: i32,
    pub end_ayah_number: i32,
}

impl Default for PhoneticSearch {
    fn default() -> Self {
        Self::new()
    }
}

impl PhoneticSearch {
    pub fn new() -> Self {
        Self {
            ref_ph_norm: String::new(),
            ref_codes: Vec::new(),
            index_array: Vec::new(),
            ayah_starts: HashMap::new(),
            is_loaded: false,
        }
    }

    pub fn load_from_bytes(&mut self, ref_txt: &str, npy_bytes: &[u8]) -> Result<(), String> {
        if self.is_loaded {
            return Ok(());
        }
        self.ref_ph_norm = ref_txt.trim().to_string();
        self.ref_codes = str_to_codes(&self.ref_ph_norm);
        let (flat, rows, cols) = read_npy_u16_bytes(npy_bytes)?;
        self.index_array = (0..rows)
            .map(|r| (flat[r * cols], flat[r * cols + 1]))
            .collect();
        for (idx, &(s, a)) in self.index_array.iter().enumerate() {
            let prev_diff = idx > 0 && self.index_array[idx - 1] != (s, a);
            if idx == 0 || prev_diff {
                self.ayah_starts.entry((s, a)).or_insert(idx);
            }
        }
        self.is_loaded = true;
        Ok(())
    }

    pub fn load(&mut self, ref_path: &str, npy_path: &str) -> std::io::Result<()> {
        if self.is_loaded {
            return Ok(());
        }
        let raw = fs::read_to_string(ref_path)?;
        let bytes = fs::read(npy_path)?;
        self.load_from_bytes(&raw, &bytes)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    }

    pub fn get_ayah_norm_prefix(&self, surah: i32, ayah: i32, max_chars: usize) -> String {
        if !self.is_loaded {
            return String::new();
        }
        let key = (surah as u16, ayah as u16);
        let start = match self.ayah_starts.get(&key) {
            Some(&v) => v,
            None => return String::new(),
        };
        let chars: Vec<char> = self.ref_ph_norm.chars().collect();
        let mut end = (start + max_chars).min(chars.len());
        while end > start && self.index_array[end - 1].0 != surah as u16 {
            end -= 1;
        }
        chars[start..end].iter().collect()
    }

    pub fn search(&self, query: &str, error_ratio: Option<f64>) -> Vec<SurahSearchResult> {
        if !self.is_loaded {
            return Vec::new();
        }
        let norm_query = normalize_phoneme_query(query);
        if norm_query.is_empty() {
            return Vec::new();
        }
        let ratio = error_ratio.unwrap_or(0.20);
        let max_edits = ((norm_query.chars().count().min(64) as f64) * ratio) as i32;
        let outs = find_near_matches(&norm_query, &self.ref_codes, max_edits);

        let mut results = Vec::new();
        for out in &outs {
            let s_row = self.index_array[out.start];
            let e_row = self.index_array[out.end.max(1) - 1];
            if s_row.0 == e_row.0 {
                results.push(SurahSearchResult {
                    surah_number: s_row.0 as i32,
                    ayah_number: s_row.1 as i32,
                    distance: out.dist,
                    end_ayah_number: e_row.1 as i32,
                });
            } else {
                let mid_idx = (out.start + out.end) / 2;
                let mid_row = self.index_array[mid_idx];
                if mid_row.0 == s_row.0 {
                    results.push(SurahSearchResult {
                        surah_number: s_row.0 as i32,
                        ayah_number: s_row.1 as i32,
                        distance: out.dist,
                        end_ayah_number: mid_row.1 as i32,
                    });
                } else {
                    results.push(SurahSearchResult {
                        surah_number: e_row.0 as i32,
                        ayah_number: 1,
                        distance: out.dist,
                        end_ayah_number: e_row.1 as i32,
                    });
                }
            }
        }
        results.sort_by_key(|r| r.distance);
        results
    }
}

// ---------------------------------------------------------------------------
// Surah discovery and timeline detection (mirrors the rest of detector.py)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct DetTok {
    pub phoneme: String,
    pub start: f64,
    pub end: f64,
}

#[derive(Clone, Debug)]
pub struct SurahDetectionResult {
    pub surah: i32,
    pub start_ayah: i32,
    pub end_ayah: Option<i32>,
    pub start_time: f64,
    pub end_time: f64,
    pub confidence: f64,
    pub token_start_idx: i32,
    pub token_end_idx: i32,
}

pub fn adaptive_error_ratio(q_len: usize) -> f64 {
    if q_len < 16 {
        0.15
    } else if q_len < 28 {
        0.20
    } else {
        0.25
    }
}

fn str_codes(s: &str) -> Vec<i32> {
    s.chars().map(|c| c as i32).collect()
}

fn find_near_matches_l(query: &str, text: &str, max_l_dist: i32) -> Vec<FuzzyMatch> {
    let codes = str_codes(text);
    find_near_matches(query, &codes, max_l_dist)
}

fn join_phonemes(toks: &[DetTok]) -> String {
    toks.iter().map(|t| t.phoneme.as_str()).collect()
}

fn is_prayer_excluded(surah: i32, ayah: i32) -> bool {
    super::phonetics::PRAYER_EXCLUDED_VERSES
        .iter()
        .any(|&(s, a)| s == surah && a == ayah)
}

type Hit = (i32, i32, i32, f64); // (offset, surah, ayah, norm_dist)

fn merge_same_surah_clusters(cluster_list: Vec<Vec<Hit>>) -> Vec<Vec<Hit>> {
    let mut merged: Vec<Vec<Hit>> = Vec::new();
    for c in cluster_list {
        if merged.is_empty() {
            merged.push(c);
        } else if c[0].1 == merged.last().unwrap()[0].1 {
            merged.last_mut().unwrap().extend(c);
        } else {
            merged.push(c);
        }
    }
    merged
}

fn suppress_sandwich_clusters(
    cluster_list: Vec<Vec<Hit>>,
    inter_basmalah_hits: &[Hit],
) -> Vec<Vec<Hit>> {
    if cluster_list.len() < 3 {
        return cluster_list;
    }
    let mut current = cluster_list;
    loop {
        if current.len() < 3 {
            break;
        }
        let mut modified = false;
        let mut new_clusters: Vec<Vec<Hit>> = Vec::new();
        let mut i = 0usize;
        while i < current.len() {
            if i > 0 && i < current.len() - 1 {
                let prev_s = current[i - 1][0].1;
                let next_s = current[i + 1][0].1;
                let curr_s = current[i][0].1;
                if prev_s == next_s && curr_s != prev_s {
                    let b_ayahs: Vec<i32> =
                        current[i].iter().filter(|h| h.1 == curr_s).map(|h| h.2).collect();
                    let ayah_span = if b_ayahs.is_empty() {
                        1
                    } else {
                        b_ayahs.iter().max().unwrap() - b_ayahs.iter().min().unwrap() + 1
                    };
                    let c_start = current[i][0].0;
                    let prev_end = current[i - 1].last().unwrap().0;
                    let has_bas = inter_basmalah_hits
                        .iter()
                        .any(|b| prev_end <= b.0 && b.0 <= c_start + 16);
                    let prev_ayahs: Vec<i32> = current[i - 1]
                        .iter()
                        .filter(|h| h.1 == prev_s)
                        .map(|h| h.2)
                        .collect();
                    let next_ayahs: Vec<i32> = current[i + 1]
                        .iter()
                        .filter(|h| h.1 == next_s)
                        .map(|h| h.2)
                        .collect();
                    let sequential_resume = !prev_ayahs.is_empty()
                        && !next_ayahs.is_empty()
                        && {
                            let d = next_ayahs.iter().min().unwrap()
                                - prev_ayahs.iter().max().unwrap();
                            d > 0 && d <= ayah_span + 2
                        };
                    if !has_bas && (ayah_span <= 2 || current[i].len() <= 3 || sequential_resume) {
                        let nxt = current[i + 1].clone();
                        new_clusters.last_mut().unwrap().extend(nxt);
                        i += 2;
                        modified = true;
                        continue;
                    }
                }
            }
            new_clusters.push(current[i].clone());
            i += 1;
        }
        current = merge_same_surah_clusters(new_clusters);
        if !modified {
            break;
        }
    }
    current
}

fn filter_spurious_edge_clusters(
    cluster_list: Vec<Vec<Hit>>,
    inter_basmalah_hits: &[Hit],
) -> Vec<Vec<Hit>> {
    if cluster_list.len() <= 1 {
        return cluster_list;
    }
    let total = cluster_list.len();
    let mut filtered: Vec<Vec<Hit>> = Vec::new();
    for c in &cluster_list {
        let s = c[0].1;
        let ayahs: Vec<i32> = c.iter().filter(|h| h.1 == s).map(|h| h.2).collect();
        let ayah_span = if ayahs.is_empty() {
            1
        } else {
            ayahs.iter().max().unwrap() - ayahs.iter().min().unwrap() + 1
        };
        let c_start = c[0].0;
        let has_bas = inter_basmalah_hits
            .iter()
            .any(|b| (b.0 - c_start).abs() <= 24);
        if ayah_span == 1 && c.len() <= 2 && !has_bas && total > 1 {
            continue;
        }
        filtered.push(c.clone());
    }
    if filtered.is_empty() {
        cluster_list
    } else {
        filtered
    }
}

fn split_intra_surah_resets(
    cluster_list: Vec<Vec<Hit>>,
    aligned: &[DetTok],
    inter_basmalah_hits: &[Hit],
    sample_length: usize,
) -> Vec<Vec<Hit>> {
    if cluster_list.is_empty() {
        return cluster_list;
    }
    let total_toks = aligned.len();
    let mut result: Vec<Vec<Hit>> = Vec::new();
    for c in cluster_list {
        if c.len() < 2 {
            result.push(c);
            continue;
        }
        let mut cur = c.clone();
        while cur.len() >= 2 {
            let surah = cur[0].1;
            let mut split_idx: Option<usize> = None;

            for b in inter_basmalah_hits {
                let b_off = b.0;
                if cur[0].0 < b_off && b_off < cur.last().unwrap().0 {
                    if let Some(k) = cur.iter().position(|h| h.0 >= b_off) {
                        if k > 0 && k < cur.len() {
                            let prev_ay = cur[k - 1].2;
                            let next_ay = cur[k].2;
                            let is_naml_internal =
                                surah == 27 && prev_ay <= 31 && next_ay >= 29 && next_ay >= prev_ay;
                            if !is_naml_internal {
                                split_idx = Some(k);
                                break;
                            }
                        }
                    }
                }
            }

            if split_idx.is_none() {
                for k in 1..cur.len() {
                    let ay_prev = cur[k - 1].2;
                    let ay_curr = cur[k].2;
                    if ay_curr <= 3 && (ay_prev - ay_curr) >= 5 {
                        let rem = cur.len() - k;
                        let look = &cur[k..k + rem.min(3)];
                        if rem >= 2 && look.iter().all(|h| h.2 < ay_prev - 2) {
                            split_idx = Some(k);
                            break;
                        }
                    }
                }
            }

            if split_idx.is_none() {
                for k in 1..cur.len() {
                    let (off_prev, _, ay_prev, _) = cur[k - 1];
                    let (off_curr, _, ay_curr, _) = cur[k];
                    if off_curr - off_prev < 20 {
                        continue;
                    }
                    let lo_ay = 1.max(ay_prev.min(ay_curr) - 1);
                    let hi_ay = ay_prev.max(ay_curr) + 1;
                    let hi_bound = (hi_ay + 1).min(lo_ay + 10);
                    let excluded = (lo_ay..hi_bound).any(|a| is_prayer_excluded(surah, a));
                    if excluded {
                        continue;
                    }
                    let g_end = total_toks.min(off_curr as usize + sample_length);
                    let g_toks = &aligned[off_prev as usize..g_end];
                    let g_str = join_phonemes(g_toks);
                    let mut found_prayer = false;
                    let tak = super::phonetics::TAKBEER_PH;
                    let tas = super::phonetics::TASMEE_PH;
                    let ist = super::phonetics::ISTIAADHA_PH;
                    if g_str.chars().count() + 4 >= tak.chars().count()
                        && !find_near_matches_l(tak, &g_str, 3).is_empty()
                    {
                        found_prayer = true;
                    } else if g_str.chars().count() + 6 >= tas.chars().count()
                        && !find_near_matches_l(tas, &g_str, 5).is_empty()
                    {
                        found_prayer = true;
                    } else if surah != 16 && g_str.chars().count() + 6 >= ist.chars().count() {
                        let max_d_ist = 3.max((ist.chars().count() as f64 * 0.28) as i32);
                        if !find_near_matches_l(ist, &g_str, max_d_ist).is_empty() {
                            found_prayer = true;
                        }
                    }
                    if found_prayer {
                        split_idx = Some(k);
                        break;
                    }
                }
            }

            let k = match split_idx {
                Some(k) => k,
                None => break,
            };
            result.push(cur[..k].to_vec());
            cur = cur[k..].to_vec();
        }
        if !cur.is_empty() {
            result.push(cur);
        }
    }
    result
}

pub struct SurahDetector {
    pub ps: PhoneticSearch,
}

impl SurahDetector {
    pub fn new(ps: PhoneticSearch) -> Self {
        Self { ps }
    }

    fn search(&self, q: &str, ratio: f64) -> Vec<SurahSearchResult> {
        self.ps.search(q, Some(ratio))
    }

    pub fn detect_single_surah(&self, aligned: &[DetTok], sample_length: usize) -> SurahDetectionResult {
        if aligned.is_empty() {
            return SurahDetectionResult {
                surah: 1,
                start_ayah: 1,
                end_ayah: Some(1),
                start_time: 0.0,
                end_time: 0.0,
                confidence: 1.0,
                token_start_idx: 0,
                token_end_idx: -1,
            };
        }
        let total_toks = aligned.len();
        let mut probe_offsets: Vec<usize> = [0usize, 8, 16, 24, 32, 48, 64, 80, 100, 120, 150, 180]
            .iter()
            .copied()
            .filter(|&off| off + 15 <= total_toks)
            .collect();
        if probe_offsets.is_empty() && total_toks >= 6 {
            probe_offsets = vec![0];
        }

        let mut surah_order: Vec<i32> = Vec::new();
        let mut surah_scores: HashMap<i32, f64> = HashMap::new();
        let mut surah_counts: HashMap<i32, i32> = HashMap::new();
        let mut surah_candidates: HashMap<i32, Vec<(i32, f64, i32, i32)>> = HashMap::new();

        fn probe_slice(
            det: &SurahDetector,
            aligned: &[DetTok],
            offset: usize,
            total_toks: usize,
            surah_order: &mut Vec<i32>,
            surah_scores: &mut HashMap<i32, f64>,
            surah_counts: &mut HashMap<i32, i32>,
            surah_candidates: &mut HashMap<i32, Vec<(i32, f64, i32, i32)>>,
        ) {
            for &slen in &[16usize, 28usize] {
                let end = (offset + slen).min(total_toks);
                let toks = &aligned[offset..end];
                let q = join_phonemes(toks);
                let norm_q = normalize_phoneme_query(&q);
                let q_len = norm_q.chars().count().min(64);
                if q_len >= 6 {
                    let ratio = adaptive_error_ratio(q_len);
                    let res = det.search(&q, ratio);
                    if !res.is_empty() {
                        let best_d = res[0].distance;
                        for b in res.iter() {
                            if b.distance > best_d + 1 {
                                break;
                            }
                            let norm_dist = b.distance as f64 / 1f64.max(q_len as f64);
                            let mut w = 0.01f64.max(1.0 - norm_dist);
                            if b.distance > best_d {
                                w *= 0.6;
                            }
                            if !surah_scores.contains_key(&b.surah_number) {
                                surah_order.push(b.surah_number);
                            }
                            *surah_scores.entry(b.surah_number).or_insert(0.0) += w;
                            *surah_counts.entry(b.surah_number).or_insert(0) += 1;
                            surah_candidates.entry(b.surah_number).or_default().push((
                                b.distance,
                                norm_dist,
                                b.ayah_number,
                                offset as i32,
                            ));
                        }
                    }
                }
            }
                }

        for &off in &probe_offsets {
            probe_slice(
                self,
                aligned,
                off,
                total_toks,
                &mut surah_order,
                &mut surah_scores,
                &mut surah_counts,
                &mut surah_candidates,
            );
        }

        let mut best_norm_pre = 1.0f64;
        for list in surah_candidates.values() {
            for c in list {
                if c.1 < best_norm_pre {
                    best_norm_pre = c.1;
                }
            }
        }
        if (surah_candidates.is_empty() || best_norm_pre > 0.35) && total_toks > 180 {
            let mut offset = 210usize;
            while offset < total_toks.saturating_sub(sample_length) {
                probe_slice(
                    self,
                    aligned,
                    offset,
                    total_toks,
                    &mut surah_order,
                    &mut surah_scores,
                    &mut surah_counts,
                    &mut surah_candidates,
                );
                let mut curr_best = 1.0f64;
                for list in surah_candidates.values() {
                    for c in list {
                        if c.1 < curr_best {
                            curr_best = c.1;
                        }
                    }
                }
                if curr_best <= 0.20 {
                    break;
                }
                offset += 45;
            }
        }

        if !surah_candidates.is_empty() {
            let non_1: Vec<i32> = surah_order.iter().copied().filter(|&s| s != 1).collect();
            let count_1 = *surah_counts.get(&1).unwrap_or(&0);
            let all_fatiha_1 = surah_candidates
                .get(&1)
                .map(|v| v.iter().all(|c| c.2 == 1))
                .unwrap_or(true);
            let pick_best = |keys: &[i32]| -> i32 {
                let mut best = keys[0];
                let mut best_key = (
                    *surah_counts.get(&keys[0]).unwrap_or(&0),
                    *surah_scores.get(&keys[0]).unwrap_or(&0.0),
                );
                for &s in keys.iter().skip(1) {
                    let k = (
                        *surah_counts.get(&s).unwrap_or(&0),
                        *surah_scores.get(&s).unwrap_or(&0.0),
                    );
                    if k > best_key {
                        best = s;
                        best_key = k;
                    }
                }
                best
            };
            let best_surah = if !non_1.is_empty() && count_1 <= 2 && all_fatiha_1 {
                pick_best(&non_1)
            } else {
                pick_best(&surah_order)
            };

            let mut best_list = surah_candidates.get(&best_surah).cloned().unwrap_or_default();
            best_list.sort_by(|a, b| {
                (a.0, a.1).partial_cmp(&(b.0, b.1)).unwrap_or(std::cmp::Ordering::Equal)
            });
            let best_norm = best_list[0].1;
            let best_offset = best_list[0].3;

            let min_dist = best_list[0].0;
            let reliable: Vec<(i32, f64, i32, i32)> =
                best_list.iter().copied().filter(|c| c.0 <= min_dist + 2).collect();
            let earliest_off = reliable.iter().map(|c| c.3).min().unwrap();
            let mut opening: Vec<(i32, f64, i32, i32)> = reliable
                .iter()
                .copied()
                .filter(|c| c.3 <= earliest_off + 32)
                .collect();
            opening.sort_by(|a, b| {
                (a.0, a.1, a.2, a.3)
                    .partial_cmp(&(b.0, b.1, b.2, b.3))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let start_ayah = opening[0].2;

            let mut confirmed_end_ayah: Option<i32> = None;
            if total_toks > sample_length {
                let sl = sample_length as i64;
                let tail_offsets: Vec<i64> = vec![
                    total_toks as i64 - sl,
                    total_toks as i64 - sl - 15,
                    total_toks as i64 - sl - 35,
                    total_toks as i64 - sl - 60,
                    total_toks as i64 - sl - 90,
                    total_toks as i64 - sl - 120,
                ];
                for end_offset in tail_offsets {
                    if end_offset > best_offset as i64 && end_offset >= 0 {
                        let eo = end_offset as usize;
                        let end = (eo + sample_length).min(total_toks);
                        let toks = &aligned[eo..end];
                        let q = join_phonemes(toks);
                        let norm_q = normalize_phoneme_query(&q);
                        let q_len = norm_q.chars().count().min(64);
                        if norm_q.chars().count() >= 6 {
                            let ratio = adaptive_error_ratio(q_len);
                            let res = self.search(&q, ratio);
                            for r in res.iter() {
                                if r.surah_number == best_surah && r.ayah_number >= start_ayah {
                                    let target_ay = r.end_ayah_number;
                                    confirmed_end_ayah =
                                        Some((confirmed_end_ayah.unwrap_or(start_ayah)).max(target_ay));
                                    break;
                                }
                            }
                            if confirmed_end_ayah.is_some() {
                                break;
                            }
                        }
                    }
                }
            }

            return SurahDetectionResult {
                surah: best_surah,
                start_ayah,
                end_ayah: confirmed_end_ayah,
                start_time: aligned[0].start,
                end_time: aligned[total_toks - 1].end,
                confidence: 0.5f64.max(1.0 - best_norm),
                token_start_idx: 0,
                token_end_idx: -1,
            };
        }

        SurahDetectionResult {
            surah: 1,
            start_ayah: 1,
            end_ayah: None,
            start_time: aligned[0].start,
            end_time: aligned[total_toks - 1].end,
            confidence: 0.5,
            token_start_idx: 0,
            token_end_idx: -1,
        }
    }

}

impl SurahDetector {
    pub fn detect_multi_surah(
        &self,
        aligned: &[DetTok],
        sample_length: usize,
        step: usize,
    ) -> Vec<SurahDetectionResult> {
        if aligned.is_empty() {
            return vec![SurahDetectionResult {
                surah: 1,
                start_ayah: 1,
                end_ayah: Some(1),
                start_time: 0.0,
                end_time: 0.0,
                confidence: 1.0,
                token_start_idx: 0,
                token_end_idx: 0,
            }];
        }
        let total_toks = aligned.len();
        if total_toks < 60 {
            let mut single = self.detect_single_surah(aligned, 35);
            single.token_start_idx = 0;
            single.token_end_idx = total_toks as i32;
            return vec![single];
        }

        let effective_step = if step == 16 { 16 } else if step == 0 { 16 } else { step };
        let mut probe_hits: Vec<Hit> = Vec::new();
        let mut active_surah: Option<i32> = None;
        let mut active_ayah: Option<i32> = None;

        let mut offset = 0usize;
        let limit = total_toks.saturating_sub(12).max(1);
        while offset < limit {
            let end = (offset + sample_length).min(total_toks);
            let toks = &aligned[offset..end];
            let q = join_phonemes(toks);
            let norm_q = normalize_phoneme_query(&q);
            let q_len = norm_q.chars().count().min(64);
            if q_len < 10 {
                offset += effective_step;
                continue;
            }
            let ratio = adaptive_error_ratio(q_len);
            let res = self.search(&q, ratio);
            if !res.is_empty() {
                let top = res[0];
                let mut chosen = top;
                if let Some(act) = active_surah {
                    for cand in res.iter() {
                        if cand.surah_number == act {
                            let cont = cand.distance == top.distance
                                || (cand.distance <= top.distance + 1
                                    && active_ayah.is_some()
                                    && {
                                        let d = cand.ayah_number - active_ayah.unwrap();
                                        d >= 0 && d <= 4
                                    });
                            if cont {
                                chosen = *cand;
                                break;
                            }
                        }
                    }
                }
                let norm_d = chosen.distance as f64 / 1f64.max(q_len as f64);
                if norm_d <= 0.22 {
                    probe_hits.push((offset as i32, chosen.surah_number, chosen.ayah_number, norm_d));
                    active_surah = Some(chosen.surah_number);
                    active_ayah = Some(chosen.ayah_number);
                }
            }
            offset += effective_step;
        }

        if probe_hits.is_empty() {
            let mut single = self.detect_single_surah(aligned, 35);
            single.token_start_idx = 0;
            single.token_end_idx = total_toks as i32;
            return vec![single];
        }

        let mut inter_basmalah_hits: Vec<Hit> = Vec::new();
        let mut filtered_hits: Vec<Hit> = Vec::new();
        for &h in &probe_hits {
            if h.1 == 1 && h.2 == 1 {
                let is_local_fatiha = probe_hits
                    .iter()
                    .any(|o| o.1 == 1 && o.2 >= 2 && h.0 < o.0 && o.0 <= h.0 + 64);
                if !is_local_fatiha {
                    inter_basmalah_hits.push(h);
                } else {
                    filtered_hits.push(h);
                }
            } else {
                filtered_hits.push(h);
            }
        }

        if filtered_hits.is_empty() {
            let mut single = self.detect_single_surah(aligned, 35);
            single.token_start_idx = 0;
            single.token_end_idx = total_toks as i32;
            return vec![single];
        }

        let mut clusters: Vec<Vec<Hit>> = Vec::new();
        for &h in &filtered_hits {
            if clusters.is_empty() {
                clusters.push(vec![h]);
            } else if h.1 == clusters.last().unwrap()[0].1 {
                clusters.last_mut().unwrap().push(h);
            } else {
                clusters.push(vec![h]);
            }
        }

        let valid: Vec<Vec<Hit>> = clusters.into_iter().filter(|c| c.len() >= 2).collect();
        let mut clusters = merge_same_surah_clusters(valid);

        if clusters.len() > 1 {
            clusters = clusters
                .into_iter()
                .filter(|c| {
                    let s = c[0].1;
                    c.iter().filter(|h| h.1 == s).count() >= 2
                })
                .collect();
        }

        clusters = suppress_sandwich_clusters(clusters, &inter_basmalah_hits);
        clusters = filter_spurious_edge_clusters(clusters, &inter_basmalah_hits);
        clusters = merge_same_surah_clusters(clusters);
        clusters = split_intra_surah_resets(clusters, aligned, &inter_basmalah_hits, sample_length);

        if clusters.len() <= 1 {
            let mut single = self.detect_single_surah(aligned, 35);
            single.token_start_idx = 0;
            single.token_end_idx = total_toks as i32;
            return vec![single];
        }

        let mut results: Vec<SurahDetectionResult> = Vec::new();
        let num_clusters = clusters.len();
        let mut prev_end: i32 = 0;

        for (i, cluster) in clusters.iter().enumerate() {
            let surah = cluster[0].1;
            let surah_hits: Vec<Hit> = cluster.iter().copied().filter(|c| c.1 == surah).collect();
            let ayahs: Vec<i32> = if surah_hits.is_empty() {
                cluster.iter().map(|c| c.2).collect()
            } else {
                surah_hits.iter().map(|c| c.2).collect()
            };
            let s_ayah = *ayahs.iter().min().unwrap();
            let e_ayah = *ayahs.iter().max().unwrap();

            let tok_start: i32 = if i == 0 { 0 } else { prev_end };
            let tok_end: i32;

            if i + 1 < num_clusters {
                let next_surah = clusters[i + 1][0].1;
                let next_hits: Vec<Hit> = clusters[i + 1]
                    .iter()
                    .copied()
                    .filter(|c| c.1 == next_surah)
                    .collect();
                let off_last = if surah_hits.is_empty() {
                    cluster.last().unwrap().0
                } else {
                    surah_hits.last().unwrap().0
                };
                let off_next = if next_hits.is_empty() {
                    clusters[i + 1][0].0
                } else {
                    next_hits[0].0
                };

                let gap_tok_start = 0.max(off_last) as usize;
                let gap_tok_end = total_toks.min(off_next as usize + sample_length);
                let gap_tokens = &aligned[gap_tok_start..gap_tok_end];
                let gap_str = join_phonemes(gap_tokens);

                let mut preamble_candidates: Vec<i32> = Vec::new();
                let tak = super::phonetics::TAKBEER_PH;
                let tas = super::phonetics::TASMEE_PH;
                let ist = super::phonetics::ISTIAADHA_PH;
                let bas = super::phonetics::BASMALAH_PH;

                let excluded_pair = is_prayer_excluded(surah, e_ayah)
                    || is_prayer_excluded(next_surah, 1);

                let find_offset_in_gap = |m: &FuzzyMatch| -> Option<i32> {
                    let mut consumed = 0usize;
                    for (g_i, tok) in gap_tokens.iter().enumerate() {
                        consumed += tok.phoneme.chars().count();
                        if consumed > m.start {
                            return Some(gap_tok_start as i32 + g_i as i32);
                        }
                    }
                    None
                };

                if !excluded_pair && gap_str.chars().count() + 4 >= tak.chars().count() {
                    let ms = find_near_matches_l(tak, &gap_str, 3);
                    if let Some(m0) = ms.first() {
                        if let Some(v) = find_offset_in_gap(m0) {
                            preamble_candidates.push(v);
                        }
                    }
                }
                if !excluded_pair && gap_str.chars().count() + 6 >= tas.chars().count() {
                    let ms = find_near_matches_l(tas, &gap_str, 5);
                    if let Some(m0) = ms.first() {
                        if let Some(v) = find_offset_in_gap(m0) {
                            preamble_candidates.push(v);
                        }
                    }
                }
                if gap_str.chars().count() + 6 >= ist.chars().count() {
                    let max_d_ist = 3.max((ist.chars().count() as f64 * 0.28) as i32);
                    let ms = find_near_matches_l(ist, &gap_str, max_d_ist);
                    if let Some(m0) = ms.first() {
                        if let Some(v) = find_offset_in_gap(m0) {
                            preamble_candidates.push(v);
                        }
                    }
                }
                let gap_bas_probes: Vec<Hit> = inter_basmalah_hits
                    .iter()
                    .copied()
                    .filter(|h| gap_tok_start as i32 <= h.0 && h.0 <= off_next)
                    .collect();
                let mut bas_found = false;
                if gap_str.chars().count() + 6 >= bas.chars().count() {
                    let max_d_bas = 3.max((bas.chars().count() as f64 * 0.28) as i32);
                    let ms = find_near_matches_l(bas, &gap_str, max_d_bas);
                    if let Some(m0) = ms.first() {
                        if let Some(v) = find_offset_in_gap(m0) {
                            preamble_candidates.push(v);
                            bas_found = true;
                        }
                    }
                }
                if !bas_found && !gap_bas_probes.is_empty() {
                    preamble_candidates.push(gap_bas_probes[0].0);
                }

                let preamble_tok_idx = preamble_candidates.iter().copied().min();

                if let Some(p) = preamble_tok_idx {
                    if p > off_last {
                        tok_end = p;
                    } else {
                        tok_end = self.refine_boundary(
                            aligned,
                            next_surah,
                            &next_hits,
                            &clusters[i + 1],
                            off_last,
                            off_next,
                            gap_tok_start,
                            gap_tok_end,
                            sample_length,
                        );
                    }
                } else {
                    tok_end = self.refine_boundary(
                        aligned,
                        next_surah,
                        &next_hits,
                        &clusters[i + 1],
                        off_last,
                        off_next,
                        gap_tok_start,
                        gap_tok_end,
                        sample_length,
                    );
                }
            } else {
                tok_end = total_toks as i32;
            }

            prev_end = tok_end;

            let mut confirmed_end: Option<i32> = if e_ayah > s_ayah { Some(e_ayah) } else { None };
            if i == num_clusters - 1 && (tok_end - tok_start) as usize > sample_length {
                let sl = sample_length as i64;
                let tail_offsets: Vec<i64> = vec![
                    tok_end as i64 - sl,
                    tok_end as i64 - sl - 15,
                    tok_end as i64 - sl - 35,
                    tok_end as i64 - sl - 60,
                ];
                for end_offset in tail_offsets {
                    if end_offset >= tok_start as i64 {
                        let eo = end_offset as usize;
                        let end = (eo + sample_length).min(total_toks);
                        let toks = &aligned[eo..end];
                        let q = join_phonemes(toks);
                        let norm_q = normalize_phoneme_query(&q);
                        let q_l = norm_q.chars().count().min(64);
                        if norm_q.chars().count() >= 6 {
                            let res = self.search(&q, adaptive_error_ratio(q_l));
                            for r in res.iter() {
                                if r.surah_number == surah && r.ayah_number >= s_ayah {
                                    let target_ay = r.end_ayah_number;
                                    confirmed_end =
                                        Some(confirmed_end.unwrap_or(s_ayah).max(target_ay));
                                    break;
                                }
                            }
                            if confirmed_end.is_some() {
                                break;
                            }
                        }
                    }
                }
            }

            let norm_vals: Vec<f64> = if surah_hits.is_empty() {
                cluster.iter().map(|c| c.3).collect()
            } else {
                surah_hits.iter().map(|c| c.3).collect()
            };
            let avg_norm = norm_vals.iter().sum::<f64>() / norm_vals.len() as f64;
            results.push(SurahDetectionResult {
                surah,
                start_ayah: s_ayah,
                end_ayah: confirmed_end,
                start_time: aligned[tok_start as usize].start,
                end_time: aligned[(tok_end - 1).min(total_toks as i32 - 1) as usize].end,
                confidence: crate::np::round_dec(0.5f64.max(1.0 - avg_norm), 2),
                token_start_idx: tok_start,
                token_end_idx: tok_end,
            });
        }

        results
    }

    #[allow(clippy::too_many_arguments)]
    fn refine_boundary(
        &self,
        aligned: &[DetTok],
        next_surah: i32,
        next_hits: &[Hit],
        next_cluster: &[Hit],
        off_last: i32,
        off_next: i32,
        gap_tok_start: usize,
        _gap_tok_end: usize,
        sample_length: usize,
    ) -> i32 {
        let total_toks = aligned.len();
        let next_s_ayah = if next_hits.is_empty() {
            next_cluster[0].2
        } else {
            next_hits.iter().map(|c| c.2).min().unwrap()
        };
        let target_prefix = self.ps.get_ayah_norm_prefix(next_surah, next_s_ayah, 20);
        let mut tok_end: Option<i32> = None;
        if target_prefix.chars().count() >= 10 {
            let pfx_end = total_toks.min(off_next as usize + sample_length.max(48));
            let pfx_tokens = &aligned[gap_tok_start..pfx_end];
            let tok_norm_lens: Vec<usize> = pfx_tokens
                .iter()
                .map(|t| normalize_phoneme_query(&t.phoneme).chars().count())
                .collect();
            let norm_gap: String = pfx_tokens
                .iter()
                .map(|t| normalize_phoneme_query(&t.phoneme))
                .collect();
            let max_d_pfx = 2.max((target_prefix.chars().count() as f64 * 0.25) as i32);
            let ms = find_near_matches_l(&target_prefix, &norm_gap, max_d_pfx);
            if let Some(m0) = ms.first() {
                let mut consumed = 0usize;
                for (g_i, &n_len) in tok_norm_lens.iter().enumerate() {
                    consumed += n_len;
                    if consumed > m0.start && n_len > 0 {
                        let cand_end = gap_tok_start as i32 + g_i as i32;
                        if off_last < cand_end && cand_end < pfx_end as i32 {
                            tok_end = Some(cand_end);
                        }
                        break;
                    }
                }
            }
        }
        match tok_end {
            Some(v) => v,
            None => {
                let mid = (off_last + sample_length as i32 + off_next) / 2;
                (off_last + 1).max(mid.min(off_next))
            }
        }
    }
}
