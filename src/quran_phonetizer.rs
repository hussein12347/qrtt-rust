//! Pure-Rust port of `quran_transcript.phonetics` (`quran_phonetizer` & `chunck_phonemes`)
//! for `default_moshaf`. Mirrors `conv_base_operation.py` + `operations.py` with exact
//! Unicode scalar character indices.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::OnceLock;
use regex::Regex;

use crate::quran_phonetizer_rules as rules;
use rules::{MapTagSpec, RepPart, RuleMode, RuleSpec, TagType, TajCond};

#[derive(Clone, Copy, Debug)]
pub struct MappingPos {
    pub start: usize,
    pub end: usize,
    pub deleted: bool,
}

impl MappingPos {
    #[inline]
    pub fn pos(&self) -> (usize, usize) {
        (self.start, self.end)
    }
}

#[derive(Clone, Copy, Debug)]
struct TajPart {
    id: u64,
    is_pivot_start: bool,
    taj_type: i32,
}

struct TajParts {
    old_map: BTreeMap<usize, Vec<TajPart>>,
    new_map: BTreeMap<usize, Vec<TajPart>>,
}

impl TajParts {
    fn new() -> Self {
        Self {
            old_map: BTreeMap::new(),
            new_map: BTreeMap::new(),
        }
    }

    fn insert(&mut self, idx: usize, part: TajPart) {
        self.new_map.entry(idx).or_default().push(part);
    }

    fn get_tajweed_types(&self, old_ph_start: usize, new_ph_start: usize) -> Vec<i32> {
        let mut out = Vec::new();
        if let Some(parts) = self.old_map.get(&old_ph_start) {
            for p in parts {
                if p.is_pivot_start {
                    out.push(p.taj_type);
                }
            }
        }
        if let Some(parts) = self.new_map.get(&new_ph_start) {
            for p in parts {
                if p.is_pivot_start {
                    out.push(p.taj_type);
                }
            }
        }
        out
    }

    fn shift(&mut self, old_start: usize, old_end: usize, shift_val: isize) {
        if shift_val == 0 || self.old_map.is_empty() {
            return;
        }
        let keys: Vec<usize> = self.old_map.range(old_start..old_end).map(|(&k, _)| k).collect();
        for k in keys {
            if let Some(parts) = self.old_map.remove(&k) {
                let dst = (k as isize + shift_val) as usize;
                self.new_map.entry(dst).or_default().extend(parts);
            }
        }
    }

    fn delete_shift(&mut self, old_start: usize, old_end: usize, new_idx: usize) {
        if old_end == new_idx + 1 || self.old_map.is_empty() {
            return;
        }
        let keys: Vec<usize> = self.old_map.range(old_start..old_end).map(|(&k, _)| k).collect();
        for k in keys {
            if let Some(parts) = self.old_map.remove(&k) {
                self.new_map.entry(new_idx).or_default().extend(parts);
            }
        }
    }

    fn finalize(&mut self) {
        if self.new_map.is_empty() {
            return;
        }
        let new_map = std::mem::take(&mut self.new_map);
        for (idx, mut parts) in new_map {
            match self.old_map.get_mut(&idx) {
                Some(existing) => {
                    parts.extend(existing.drain(..));
                    *existing = parts;
                }
                None => {
                    self.old_map.insert(idx, parts);
                }
            }
        }
    }
}

pub struct PhonetizerMappings {
    pub uth_to_ph: Vec<MappingPos>,
    prev_pos: Option<(usize, usize)>,
    uth_cursor: Option<usize>,
    taj_parts: TajParts,
    taj_to_id: HashMap<&'static str, u64>,
    taj_to_first_to_watch: HashMap<&'static str, bool>, // true = TAJ, false = DEP
    next_id: u64,
}

impl PhonetizerMappings {
    pub fn init(char_len: usize) -> Self {
        let mut uth_to_ph = Vec::with_capacity(char_len);
        for i in 0..char_len {
            uth_to_ph.push(MappingPos {
                start: i,
                end: i + 1,
                deleted: false,
            });
        }
        Self {
            uth_to_ph,
            prev_pos: None,
            uth_cursor: None,
            taj_parts: TajParts::new(),
            taj_to_id: HashMap::new(),
            taj_to_first_to_watch: HashMap::new(),
            next_id: 1,
        }
    }

    fn reset(&mut self) {
        self.uth_cursor = None;
        self.prev_pos = None;
        self.taj_to_id.clear();
        self.taj_to_first_to_watch.clear();
    }

    fn init_uth_start(&mut self, ph_pos_idx: usize) {
        if self.uth_cursor.is_some() {
            return;
        }
        for (i, mp) in self.uth_to_ph.iter().enumerate() {
            if ph_pos_idx >= mp.start && ph_pos_idx < mp.end {
                self.uth_cursor = Some(i);
                self.prev_pos = Some((mp.start, mp.end));
                return;
            }
        }
        // Fallback safety for empty/edge spans
        if !self.uth_to_ph.is_empty() {
            let last = self.uth_to_ph.len() - 1;
            self.uth_cursor = Some(last);
            self.prev_pos = Some(self.uth_to_ph[last].pos());
        }
    }

    #[inline]
    fn is_uth_start_altered(&self) -> bool {
        let c = self.uth_cursor.unwrap();
        Some(self.uth_to_ph[c].pos()) != self.prev_pos
    }

    fn find_uth_idx(&mut self, curr_ph_pos_idx: usize) -> usize {
        self.init_uth_start(curr_ph_pos_idx);
        let cur = self.uth_cursor.unwrap();
        let altered = self.is_uth_start_altered();
        let prev = self.prev_pos.unwrap();
        for i in cur..self.uth_to_ph.len() {
            let (s, e) = if i == cur && altered { prev } else { self.uth_to_ph[i].pos() };
            if curr_ph_pos_idx >= s && curr_ph_pos_idx < e {
                return i;
            }
        }
        self.uth_to_ph.len().saturating_sub(1)
    }

    fn find_uth_idx_or_deleted_start(&mut self, curr_ph_pos_idx: usize, include_end: bool) -> usize {
        self.init_uth_start(curr_ph_pos_idx);
        let cur = self.uth_cursor.unwrap();
        let altered = self.is_uth_start_altered();
        let prev = self.prev_pos.unwrap();
        for i in cur..self.uth_to_ph.len() {
            let (s, e) = if i == cur && altered { prev } else { self.uth_to_ph[i].pos() };
            if (e > curr_ph_pos_idx && curr_ph_pos_idx >= s)
                || (curr_ph_pos_idx == s && s == e)
                || (include_end && curr_ph_pos_idx == e)
            {
                return i;
            }
        }
        self.uth_to_ph.len().saturating_sub(1)
    }

    fn find_uth_idx_or_deleted_end_linear(&mut self, curr_ph_pos_idx: usize, start_idx: usize) -> (usize, usize) {
        self.init_uth_start(curr_ph_pos_idx);
        let cur = self.uth_cursor.unwrap();
        let altered = self.is_uth_start_altered();
        let prev = self.prev_pos.unwrap();
        let mut found: Option<usize> = None;
        let mut last = start_idx;
        for i in start_idx..self.uth_to_ph.len() {
            let (s, e) = if i == cur && altered { prev } else { self.uth_to_ph[i].pos() };
            if (e >= curr_ph_pos_idx && curr_ph_pos_idx > s) || (curr_ph_pos_idx == s && s == e) {
                if found.is_none() {
                    found = Some(i);
                }
                last = i;
            } else if found.is_some() {
                break;
            }
        }
        match found {
            Some(f) => (f, last),
            None => (start_idx, start_idx),
        }
    }

    fn range_add(&mut self, start: usize, end: usize, delta: isize) {
        if start >= end || delta == 0 {
            return;
        }
        for mp in &mut self.uth_to_ph[start..end] {
            mp.start = (mp.start as isize + delta) as usize;
            mp.end = (mp.end as isize + delta) as usize;
        }
    }

    fn update_ph_one_to_many(&mut self, curr_ph_start: usize, new_ph_start: usize, n: usize) -> (usize, usize) {
        self.taj_parts.shift(curr_ph_start, curr_ph_start + 1, new_ph_start as isize - curr_ph_start as isize);
        let uth_idx = self.find_uth_idx(curr_ph_start);
        let cur = self.uth_cursor.unwrap();
        let (start, old_span) = if uth_idx == cur {
            let s = self.uth_to_ph[uth_idx].start;
            let span = self.uth_to_ph[uth_idx].end - s;
            (s, span)
        } else if uth_idx > cur {
            let prev_pos = self.uth_to_ph[uth_idx].pos();
            self.uth_cursor = Some(uth_idx);
            self.prev_pos = Some(prev_pos);
            let s = self.uth_to_ph[uth_idx - 1].end;
            let span = prev_pos.1 - prev_pos.0;
            (s, span)
        } else {
            panic!("UnCaptured case for `update_ph_one_to_many`");
        };
        self.uth_to_ph[uth_idx].start = start;
        self.uth_to_ph[uth_idx].end = start + old_span + n - 1;
        // Shifting rest of items (as a delete might occur after the one to many)
        if self.uth_cursor.unwrap() < self.uth_to_ph.len() - 1 {
            self.shift(curr_ph_start + 1, new_ph_start + n, 0);
        }
        (uth_idx, uth_idx + 1)
    }

    fn shift(&mut self, curr_ph_start: usize, new_ph_start: usize, n: usize) -> (usize, usize) {
        let shift_val = new_ph_start as isize - curr_ph_start as isize;
        self.taj_parts.shift(curr_ph_start, curr_ph_start + n, shift_val);
        let curr_end = curr_ph_start + n;
        let found_uth_start = self.find_uth_idx_or_deleted_start(curr_ph_start, n == 0);
        let cur = self.uth_cursor.unwrap();
        let prev = self.prev_pos.unwrap();
        let (found_uth_end, uth_end) = if found_uth_start == cur && prev.0 <= curr_end && curr_end < prev.1 {
            (cur, cur)
        } else {
            self.find_uth_idx_or_deleted_end_linear(curr_end, found_uth_start)
        };
        let uth_start = if found_uth_start == cur { found_uth_start + 1 } else { found_uth_start };
        let prev_pos = self.uth_to_ph[uth_end].pos();
        if uth_start <= uth_end {
            self.range_add(uth_start, uth_end + 1, shift_val);
        }
        if uth_end != cur {
            self.uth_cursor = Some(uth_end);
            self.prev_pos = Some(prev_pos);
        }
        if n == 0 && found_uth_start == 0 {
            (0, 0)
        } else {
            (found_uth_start, found_uth_end + 1)
        }
    }

    fn delete_shift(&mut self, curr_ph_start: usize, new_ph_start: usize, n: usize) -> (usize, usize) {
        self.taj_parts.delete_shift(curr_ph_start, curr_ph_start + n, new_ph_start);
        let uth_start = self.find_uth_idx_or_deleted_start(curr_ph_start, false);
        let (found_uth_end, uth_end) = self.find_uth_idx_or_deleted_end_linear(curr_ph_start + n, uth_start);
        let shift_val = new_ph_start as isize - curr_ph_start as isize;
        let prev_pos = self.uth_to_ph[uth_end].pos();
        let cur = self.uth_cursor.unwrap();
        for uth_idx in uth_start..=uth_end {
            let (mut s, mut e) = self.uth_to_ph[uth_idx].pos();
            if uth_idx != cur {
                s = (s as isize + shift_val) as usize;
                e = (e as isize + shift_val) as usize;
            }
            s = s.min(new_ph_start);
            e = new_ph_start.max(e.saturating_sub(n));
            self.uth_to_ph[uth_idx].start = s;
            self.uth_to_ph[uth_idx].end = e;
            if s == e {
                self.uth_to_ph[uth_idx].deleted = true;
            }
        }
        if uth_end != cur {
            self.uth_cursor = Some(uth_end);
            self.prev_pos = Some(prev_pos);
        }
        (uth_start, found_uth_end + 1)
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_tajweed_rule_part(
        &mut self,
        old_ph_start: usize,
        new_ph_start: usize,
        new_ph_end: usize,
        parsed_taj_tag: &'static str,
        dep_idx: i32,
        taj_rule: Option<i32>,
        cond: TajCond,
    ) {
        let Some(taj_type) = taj_rule else { return };
        let first_is_taj = *self
            .taj_to_first_to_watch
            .entry(parsed_taj_tag)
            .or_insert(dep_idx == -1);
        if (dep_idx == 0 && !first_is_taj) || (dep_idx == -1 && first_is_taj) {
            let id = self.next_id;
            self.next_id += 1;
            self.taj_to_id.insert(parsed_taj_tag, id);
        }
        let ok = match cond {
            TajCond::None => true,
            TajCond::NotIdghamGhonnaOrMeem => {
                let ts = self.taj_parts.get_tajweed_types(old_ph_start, new_ph_start);
                !ts.contains(&rules::IDGHAM_GONNAH_NOON) && !ts.contains(&rules::IDGHAM_MEEM)
            }
            TajCond::NotIdghamKamel => {
                let ts = self.taj_parts.get_tajweed_types(old_ph_start, new_ph_start);
                !ts.contains(&rules::IDGHAM_KAMEL)
            }
        };
        if ok {
            let id = *self.taj_to_id.get(parsed_taj_tag).unwrap_or(&0);
            self.taj_parts.insert(
                new_ph_start,
                TajPart {
                    id,
                    is_pivot_start: dep_idx == -1,
                    taj_type,
                },
            );
            self.taj_parts.insert(
                new_ph_end,
                TajPart {
                    id,
                    is_pivot_start: false,
                    taj_type,
                },
            );
        }
    }

    fn finalize(&mut self, curr_len: usize, new_len: usize) {
        self.taj_parts
            .shift(curr_len, curr_len + 1, new_len as isize - curr_len as isize);
        self.taj_parts.finalize();
    }
}

struct CompiledTag {
    spec: &'static MapTagSpec,
    re: Regex,
}

struct CompiledRule {
    spec: &'static RuleSpec,
    full_re: Regex,
    tags: Vec<CompiledTag>,
}

fn compile_rule(spec: &'static RuleSpec) -> CompiledRule {
    let full_re = Regex::new(spec.full_pat)
        .unwrap_or_else(|e| panic!("bad full_pat {}: {e}", spec.full_pat));
    let tags = spec
        .tags
        .iter()
        .map(|ts| CompiledTag {
            spec: ts,
            re: Regex::new(ts.pat).unwrap_or_else(|e| panic!("bad tag pat {}: {e}", ts.pat)),
        })
        .collect();
    CompiledRule { spec, full_re, tags }
}

fn expand_rep(parts: &[RepPart], caps: &regex::Captures) -> String {
    let mut out = String::new();
    for p in parts {
        match *p {
            RepPart::Str(s) => out.push_str(s),
            RepPart::Id(i) => {
                if let Some(m) = caps.get(i) {
                    out.push_str(m.as_str());
                }
            }
            RepPart::Name(n) => {
                if let Some(m) = caps.name(n) {
                    out.push_str(m.as_str());
                }
            }
        }
    }
    out
}

fn char_to_byte_table(s: &str) -> Vec<usize> {
    let mut v: Vec<usize> = s.char_indices().map(|(b, _)| b).collect();
    v.push(s.len());
    v
}

fn byte_to_char(c2b: &[usize], byte_idx: usize) -> usize {
    c2b.binary_search(&byte_idx).unwrap_or_else(|i| i)
}

fn apply_sub(rule: &CompiledRule, text: &str, mappings: &mut PhonetizerMappings) -> String {
    let c2b = char_to_byte_table(text);
    let mut out = String::with_capacity(text.len());
    let mut in_pos_c = 0usize;
    let mut in_pos_b = 0usize;
    let mut out_pos_c = 0usize;
    mappings.reset();

    for caps in rule.full_re.captures_iter(text) {
        let m = caps.get(0).unwrap();
        let m_start_b = m.start();
        let m_end_b = m.end();
        let m_start_c = byte_to_char(&c2b, m_start_b);
        let m_end_c = byte_to_char(&c2b, m_end_b);

        out.push_str(&text[in_pos_b..m_start_b]);
        let keep_num = m_start_c - in_pos_c;
        let (mut uth_start, mut uth_end) = mappings.shift(in_pos_c, out_pos_c, keep_num);

        in_pos_c = m_start_c;
        in_pos_b = m_start_b;
        out_pos_c += keep_num;

        for tag in &rule.tags {
            let tm = tag.re.find_at(text, in_pos_b).expect("tag match expected");
            debug_assert_eq!(tm.start(), in_pos_b, "tag {:?} didn't match at cursor in {:?}", tag.spec.pat, rule.spec.full_pat);
            let tag_pat_text = tm.as_str();
            let tag_pat_len_c = tag_pat_text.chars().count();
            let mut tag_rep_text = String::new();

            if !tag.spec.tag.is_empty() && !tag.spec.rep_parts.is_empty() {
                tag_rep_text = expand_rep(tag.spec.rep_parts, &caps);
                let tag_rep_len_c = tag_rep_text.chars().count();
                let min_both = tag_pat_len_c.min(tag_rep_len_c);
                if tag_pat_len_c == tag_rep_len_c {
                    let u = mappings.shift(in_pos_c, out_pos_c, tag_pat_len_c);
                    uth_start = u.0;
                    uth_end = u.1;
                } else if tag_pat_len_c == 1 && tag_rep_len_c > 1 {
                    let u = mappings.update_ph_one_to_many(in_pos_c, out_pos_c, tag_rep_len_c);
                    uth_start = u.0;
                    uth_end = u.1;
                } else {
                    let p_pref: String = tag_pat_text.chars().take(min_both).collect();
                    let r_pref: String = tag_rep_text.chars().take(min_both).collect();
                    if p_pref == r_pref {
                        if tag_rep_len_c > tag_pat_len_c {
                            let u1 = mappings.shift(in_pos_c, out_pos_c, min_both - 1);
                            let u2 = mappings.update_ph_one_to_many(
                                in_pos_c + min_both - 1,
                                out_pos_c + min_both - 1,
                                tag_rep_len_c - min_both + 1,
                            );
                            uth_start = u1.0;
                            uth_end = u2.1;
                        } else {
                            let u1 = mappings.shift(in_pos_c, out_pos_c, min_both);
                            let u2 = mappings.delete_shift(
                                in_pos_c + min_both,
                                out_pos_c + min_both,
                                tag_pat_len_c - tag_rep_len_c,
                            );
                            uth_start = u1.0;
                            uth_end = u2.1;
                        }
                    } else {
                        panic!("Unsupported cardinality mapping: {tag_pat_text:?} -> {tag_rep_text:?}");
                    }
                }
            } else if tag.spec.rep_parts.is_empty() && tag_pat_len_c == 0 {
                uth_start = uth_end;
            } else if tag.spec.rep_parts.is_empty() && tag_pat_len_c > 0 {
                let u = mappings.delete_shift(in_pos_c, out_pos_c, tag_pat_len_c);
                uth_start = u.0;
                uth_end = u.1;
            }

            let rep_len_c = tag_rep_text.chars().count();
            if matches!(tag.spec.tag_tp, TagType::Tajweed | TagType::TajweedDep) {
                mappings.insert_tajweed_rule_part(
                    in_pos_c,
                    out_pos_c,
                    out_pos_c + rep_len_c,
                    tag.spec.taj_tag,
                    tag.spec.dep_idx,
                    rule.spec.taj_rule,
                    rule.spec.cond,
                );
            }
            let _ = (uth_start, uth_end);

            in_pos_c += tag_pat_len_c;
            in_pos_b += tag_pat_text.len();
            out_pos_c += rep_len_c;
            out.push_str(&tag_rep_text);
        }

        in_pos_c = m_end_c;
        in_pos_b = m_end_b;
    }

    let text_len_c = c2b.len() - 1;
    out.push_str(&text[in_pos_b..]);
    if in_pos_c < text_len_c && in_pos_c != out_pos_c {
        mappings.shift(in_pos_c, out_pos_c, text_len_c - in_pos_c);
    }
    mappings.finalize(text_len_c, out.chars().count());
    out
}

fn apply_ins_taj(rule: &CompiledRule, text: &str, mappings: &mut PhonetizerMappings) {
    let c2b = char_to_byte_table(text);
    let mut pos_c = 0usize;
    mappings.reset();

    for m in rule.full_re.find_iter(text) {
        let m_start_b = m.start();
        let m_start_c = byte_to_char(&c2b, m_start_b);
        let keep_num = m_start_c - pos_c;
        mappings.shift(pos_c, pos_c, keep_num);
        pos_c = m_start_c;
        let mut pos_b = m_start_b;

        for tag in &rule.tags {
            let tm = tag.re.find_at(text, pos_b).expect("ins_taj tag match expected");
            debug_assert_eq!(tm.start(), pos_b);
            let tag_pat_text = tm.as_str();
            let tag_pat_len_c = tag_pat_text.chars().count();
            if tag_pat_len_c > 0 {
                mappings.shift(pos_c, pos_c, tag_pat_len_c);
            }
            if matches!(tag.spec.tag_tp, TagType::Tajweed | TagType::TajweedDep) {
                mappings.insert_tajweed_rule_part(
                    pos_c,
                    pos_c,
                    pos_c + tag_pat_len_c,
                    tag.spec.taj_tag,
                    tag.spec.dep_idx,
                    rule.spec.taj_rule,
                    rule.spec.cond,
                );
            }
            pos_c += tag_pat_len_c;
            pos_b += tag_pat_text.len();
        }
    }
    let text_len_c = c2b.len() - 1;
    mappings.finalize(text_len_c, text_len_c);
}

fn apply_rule(rule: &CompiledRule, text: String, mappings: &mut PhonetizerMappings, sura_idx: i32) -> String {
    if rule.spec.sura_idx != 0 && rule.spec.sura_idx != sura_idx {
        return text;
    }
    match rule.spec.mode {
        RuleMode::Sub => apply_sub(rule, &text, mappings),
        RuleMode::InsTaj => {
            apply_ins_taj(rule, &text, mappings);
            text
        }
    }
}

struct Phonetizer {
    single_space: Vec<CompiledRule>,
    before: Vec<CompiledRule>,
    after: Vec<CompiledRule>,
    bwhw_nouns: HashSet<&'static str>,
    bwhw_verbs: HashSet<&'static str>,
    bwhw_damma_aarida: HashSet<&'static str>,
    bwhw_third_haraka_re: Regex,
    bwhw_asmaa: CompiledRule,
    bwhw_with_all: CompiledRule,
    bwhw_verb_kasra: CompiledRule,
    bwhw_verb_dama: CompiledRule,
    bwhw_two_hamza_kasra: CompiledRule,
    bwhw_two_hamza_dama: CompiledRule,
    chunk_re: Regex,
}

fn phonetizer() -> &'static Phonetizer {
    static INST: OnceLock<Phonetizer> = OnceLock::new();
    INST.get_or_init(|| Phonetizer {
        single_space: rules::SINGLE_SPACE_RULES.iter().map(compile_rule).collect(),
        before: rules::RULES_BEFORE_BWHW.iter().map(compile_rule).collect(),
        after: rules::RULES_AFTER_BWHW.iter().map(compile_rule).collect(),
        bwhw_nouns: rules::BWHW_NOUNS.iter().copied().collect(),
        bwhw_verbs: rules::BWHW_VERBS.iter().copied().collect(),
        bwhw_damma_aarida: rules::BWHW_DAMMA_AARIDA.iter().copied().collect(),
        bwhw_third_haraka_re: Regex::new(rules::BWHW_THIRD_HARAKA_RE).unwrap(),
        bwhw_asmaa: compile_rule(&rules::BWHW_ASMAA_RULE),
        bwhw_with_all: compile_rule(&rules::BWHW_WITH_ALL_RULE),
        bwhw_verb_kasra: compile_rule(&rules::BWHW_VERB_KASRA_RULE),
        bwhw_verb_dama: compile_rule(&rules::BWHW_VERB_DAMA_RULE),
        bwhw_two_hamza_kasra: compile_rule(&rules::BWHW_TWO_HAMZA_KASRA_RULE),
        bwhw_two_hamza_dama: compile_rule(&rules::BWHW_TWO_HAMZA_DAMA_RULE),
        chunk_re: Regex::new(rules::CHUNK_PHONEMES_RE).unwrap(),
    })
}

pub fn quran_phonetizer(uthmani_text: &str, sura_idx: i32) -> (String, Vec<MappingPos>) {
    let ph = phonetizer();
    let mut text = uthmani_text.to_string();
    let mut mappings = PhonetizerMappings::init(text.chars().count());

    for r in &ph.single_space {
        text = apply_rule(r, text, &mut mappings, sura_idx);
    }
    for r in &ph.before {
        text = apply_rule(r, text, &mut mappings, sura_idx);
    }

    // BeginWithHamzatWasl
    if text.starts_with('\u{0671}') {
        let first_word = text.split(' ').next().unwrap_or("");
        if ph.bwhw_nouns.contains(first_word) {
            text = apply_sub(&ph.bwhw_asmaa, &text, &mut mappings);
        } else if ph.bwhw_verbs.contains(first_word) {
            let is_dama = if ph.bwhw_damma_aarida.contains(first_word) {
                false
            } else if let Some(caps) = ph.bwhw_third_haraka_re.captures(first_word) {
                caps.get(1).map(|m| m.as_str()) == Some("\u{064F}")
            } else {
                false
            };
            if is_dama {
                text = apply_sub(&ph.bwhw_verb_dama, &text, &mut mappings);
                text = apply_sub(&ph.bwhw_two_hamza_dama, &text, &mut mappings);
            } else {
                text = apply_sub(&ph.bwhw_verb_kasra, &text, &mut mappings);
                text = apply_sub(&ph.bwhw_two_hamza_kasra, &text, &mut mappings);
            }
        } else {
            text = apply_sub(&ph.bwhw_with_all, &text, &mut mappings);
        }
    }

    for r in &ph.after {
        text = apply_rule(r, text, &mut mappings, sura_idx);
    }

    (text, mappings.uth_to_ph)
}

pub fn chunck_phonemes(phonetic_script: &str) -> Vec<String> {
    phonetizer()
        .chunk_re
        .find_iter(phonetic_script)
        .map(|m| m.as_str().to_string())
        .collect()
}
