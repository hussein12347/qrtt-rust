//! Which surahs and ayahs a recording holds, and where one surah ends and the next begins
//! (`SurahDetector` in src/matching/detector.py).

use super::phonetics::normalize;
use super::reference::{resembles_prayer, Formulas};
use super::search::{find, joined, owners, Index, Place};
use crate::model::Phoneme;
use std::ops::Range;

/// Tokens per probe, and between probes, when looking for changes of surah.
const PROBE: usize = 24;
const STEP: usize = 16;
/// Tokens per probe at the end of a recording that holds one surah.
const TAIL: usize = 35;

pub struct Section {
    pub surah: i64,
    pub first_ayah: i64,
    pub last_ayah: Option<i64>,
    pub tokens: Range<usize>,
}

/// An ayah recognized at a token.
#[derive(Clone, Copy)]
struct Hit {
    at: usize,
    surah: i64,
    ayah: i64,
}

/// Consecutive hits in one surah.
type Cluster = Vec<Hit>;

fn ayahs(cluster: &[Hit]) -> (i64, i64) {
    let ayahs = || cluster.iter().map(|h| h.ayah);
    (ayahs().min().unwrap(), ayahs().max().unwrap())
}

fn letters(tokens: &[Phoneme]) -> Vec<char> {
    joined(tokens).chars().collect()
}

fn merge_neighbours(clusters: Vec<Cluster>) -> Vec<Cluster> {
    let mut merged: Vec<Cluster> = Vec::new();
    for cluster in clusters {
        match merged.last_mut() {
            Some(last) if last[0].surah == cluster[0].surah => last.extend(cluster),
            _ => merged.push(cluster),
        }
    }
    merged
}

/// Drops a surah heard briefly in the middle of another one.
fn drop_sandwiched(mut clusters: Vec<Cluster>, basmalahs: &[Hit]) -> Vec<Cluster> {
    loop {
        let (mut kept, mut i): (Vec<Cluster>, usize) = (Vec::new(), 0);
        while i < clusters.len() {
            let current = &clusters[i];
            if i > 0 && i + 1 < clusters.len() {
                let (before, after) = (&clusters[i - 1], &clusters[i + 1]);
                let (first, last) = ayahs(current);
                let resumes = (1..=last - first + 3).contains(&(ayahs(after).0 - ayahs(before).1));
                let opened = before[before.len() - 1].at..=current[0].at + STEP;
                let brief = last - first < 2 || current.len() <= 3 || resumes;
                let inside = before[0].surah == after[0].surah && current[0].surah != before[0].surah;
                if inside && brief && !basmalahs.iter().any(|b| opened.contains(&b.at)) {
                    kept.last_mut().unwrap().extend(after);
                    i += 2;
                    continue;
                }
            }
            kept.push(current.clone());
            i += 1;
        }
        let done = kept.len() == clusters.len();
        clusters = merge_neighbours(kept);
        if done {
            return clusters;
        }
    }
}

/// Drops a surah heard in one ayah only, unless a basmalah is near.
fn drop_doubtful(clusters: Vec<Cluster>, basmalahs: &[Hit]) -> Vec<Cluster> {
    let doubtful = |c: &Cluster| {
        let (first, last) = ayahs(c);
        first == last && c.len() <= 2 && !basmalahs.iter().any(|b| b.at.abs_diff(c[0].at) <= PROBE)
    };
    if clusters.iter().all(doubtful) {
        return clusters;
    }
    clusters.into_iter().filter(|c| !doubtful(c)).collect()
}

pub struct Detector {
    pub index: Index,
    pub formulas: Formulas,
}

impl Detector {
    /// Looks near the end for the last ayah of the section.
    fn find_last_ayah(
        &self,
        tokens: &[Phoneme],
        section: &mut Section,
        length: usize,
        starts: impl Iterator<Item = usize>,
    ) {
        for at in starts {
            let end = tokens.len().min(at + length);
            let Some((_, places)) = self.index.probe(&tokens[at..end], 6) else { continue };
            if let Some(p) = places.iter().find(|p| p.surah == section.surah && p.ayah >= section.first_ayah) {
                section.last_ayah = Some(section.last_ayah.unwrap_or(section.first_ayah).max(p.end_ayah));
            }
            if section.last_ayah.is_some() {
                return;
            }
        }
    }

    /// The most likely surah of a recording that holds only one.
    fn single(&self, tokens: &[Phoneme]) -> Section {
        struct Candidate {
            edits: usize,
            share: f64,
            ayah: i64,
            at: usize,
        }
        // Candidates and total weight by surah, in the order they were found.
        let mut found: Vec<(i64, f64, Vec<Candidate>)> = Vec::new();
        let mut probe = |at: usize| {
            for length in [16, 28] {
                let Some((length, places)) = self.index.probe(&tokens[at..tokens.len().min(at + length)], 6) else {
                    continue;
                };
                for p in places.iter().take_while(|p| p.edits <= places[0].edits + 1) {
                    let share = p.edits as f64 / length as f64;
                    let weight = (1.0 - share).max(0.01) * if p.edits > places[0].edits { 0.6 } else { 1.0 };
                    let i = found.iter().position(|f| f.0 == p.surah).unwrap_or_else(|| {
                        found.push((p.surah, 0.0, Vec::new()));
                        found.len() - 1
                    });
                    found[i].1 += weight;
                    found[i].2.push(Candidate { edits: p.edits, share, ayah: p.ayah, at });
                }
            }
            found.iter().flat_map(|f| &f.2).fold(1.0, |best: f64, c| best.min(c.share))
        };
        let offsets = [0, 8, 16, 24, 32, 48, 64, 80, 100, 120, 150, 180];
        let mut best = 1.0;
        for at in offsets.into_iter().filter(|at| at + 15 <= tokens.len() || *at == 0 && tokens.len() >= 6) {
            best = probe(at);
        }
        if best == 1.0 {
            (210..tokens.len().saturating_sub(TAIL)).step_by(45).find(|&at| probe(at) <= 0.20);
        }

        let mut section = Section { surah: 1, first_ayah: 1, last_ayah: None, tokens: 0..tokens.len() };
        // A few hits in 1:1 alone are a basmalah before another surah.
        let basmalah = |f: &(i64, f64, Vec<Candidate>)| f.0 == 1 && f.2.len() <= 2 && f.2.iter().all(|c| c.ayah == 1);
        if found.len() > 1 {
            found.retain(|f| !basmalah(f));
        }
        let rank = |f: &(i64, f64, Vec<Candidate>)| (f.2.len(), f.1);
        let Some((surah, _, candidates)) = found.iter().reduce(|a, b| if rank(b) > rank(a) { b } else { a }) else {
            return section;
        };
        let order = |a: &&Candidate, b: &&Candidate| a.edits.cmp(&b.edits).then(a.share.total_cmp(&b.share));
        let best = candidates.iter().min_by(order).unwrap();
        let reliable = || candidates.iter().filter(|c| c.edits <= best.edits + 2);
        let earliest = reliable().map(|c| c.at).min().unwrap();
        let opening = reliable().filter(|c| c.at <= earliest + 32);
        section.surah = *surah;
        section.first_ayah = opening.min_by(|a, b| order(a, b).then(a.ayah.cmp(&b.ayah))).unwrap().ayah;
        let starts = [0, 15, 35, 60, 90, 120].into_iter().filter_map(|back| tokens.len().checked_sub(TAIL + back));
        self.find_last_ayah(tokens, &mut section, TAIL, starts.filter(|&at| at > best.at));
        section
    }

    /// Recognizes ayahs all along the recording.
    fn hits(&self, tokens: &[Phoneme]) -> Vec<Hit> {
        let mut hits: Vec<Hit> = Vec::new();
        for at in (0..tokens.len().saturating_sub(12).max(1)).step_by(STEP) {
            let Some((length, places)) = self.index.probe(&tokens[at..tokens.len().min(at + PROBE)], 10) else {
                continue;
            };
            let Some(top) = places.first() else { continue };
            // Stay in the same surah when it matches about as well.
            let stays = |p: &&Place| {
                hits.last().is_some_and(|last| {
                    let near = p.edits <= top.edits + 1 && (0..=4).contains(&(p.ayah - last.ayah));
                    p.surah == last.surah && (p.edits == top.edits || near)
                })
            };
            let chosen = places.iter().find(stays).unwrap_or(top);
            if chosen.edits as f64 / length as f64 <= 0.22 {
                hits.push(Hit { at, surah: chosen.surah, ayah: chosen.ayah });
            }
        }
        hits
    }

    /// Splits a surah that was recited again from its beginning, or in another prayer.
    fn split_restarts(&self, clusters: Vec<Cluster>, tokens: &[Phoneme], basmalahs: &[Hit]) -> Vec<Cluster> {
        let restart = |c: &[Hit]| -> Option<usize> {
            let surah = c[0].surah;
            // 27:30 holds a basmalah of its own.
            let own = |k: usize| surah == 27 && c[k - 1].ayah <= 31 && c[k].ayah >= 29.max(c[k - 1].ayah);
            let within = basmalahs.iter().filter(|b| c[0].at < b.at && b.at < c[c.len() - 1].at);
            let at_basmalah = within.map(|b| c.iter().position(|h| h.at >= b.at).unwrap()).find(|&k| !own(k));
            let falls_back = |&k: &usize| {
                let (before, now) = (c[k - 1].ayah, c[k].ayah);
                let next = &c[k..c.len().min(k + 3)];
                now <= 3 && before - now >= 5 && next.len() >= 2 && next.iter().all(|h| h.ayah < before - 2)
            };
            let prayed_between = |&k: &usize| {
                let (a, b) = (c[k - 1], c[k]);
                let first = (a.ayah.min(b.ayah) - 1).max(1);
                let mut near = first..(a.ayah.max(b.ayah) + 2).min(first + 10);
                if b.at - a.at < 20 || near.any(|ayah| resembles_prayer(surah, ayah)) {
                    return false;
                }
                let text = letters(&tokens[a.at..tokens.len().min(b.at + PROBE)]);
                let Formulas { takbeer, tasmee, istiadha, .. } = &self.formulas;
                let heard = takbeer.find(&text).or_else(|| tasmee.find(&text));
                heard.is_some() || surah != 16 && istiadha.find(&text).is_some()
            };
            at_basmalah.or_else(|| (1..c.len()).find(falls_back)).or_else(|| (1..c.len()).find(prayed_between))
        };
        let mut split = Vec::new();
        for mut cluster in clusters {
            while let Some(k) = restart(&cluster) {
                let rest = cluster.split_off(k);
                split.push(std::mem::replace(&mut cluster, rest));
            }
            split.push(cluster);
        }
        split
    }

    /// The first token of the section that `next` starts, somewhere after the token `last`.
    fn border(&self, tokens: &[Phoneme], last: Hit, next: &[Hit], basmalahs: &[Hit]) -> usize {
        let (from, next_at) = (last.at, next[0].at);
        let gap = &tokens[from..tokens.len().min(next_at + PROBE)];
        let (text, owner) = (letters(gap), owners(gap.iter().map(|t| t.phoneme.as_str())));
        let Formulas { takbeer, tasmee, istiadha, basmalah } = &self.formulas;
        let prayer = !resembles_prayer(last.surah, last.ayah) && !resembles_prayer(next[0].surah, 1);
        let formulas = [(takbeer, prayer), (tasmee, prayer), (istiadha, true), (basmalah, true)];
        let heard = formulas.map(|(f, wanted)| f.find(&text).filter(|_| wanted).map(|m| from + owner[m.start]));
        let probed = || basmalahs.iter().map(|b| b.at).find(|at| (from..=next_at).contains(at));
        let opening = heard[..3].iter().copied().chain([heard[3].or_else(probed)]).flatten().min();
        if let Some(at) = opening.filter(|&at| at > from) {
            return at;
        }
        // Otherwise where the next section's first ayah sounds, or halfway.
        let opening: String = self.index.opening(next[0].surah, ayahs(next).0, 20);
        let length = opening.chars().count();
        let gap = &tokens[from..tokens.len().min(next_at + 48)];
        let sounds: Vec<String> = gap.iter().map(|t| normalize(&t.phoneme)).collect();
        let text: Vec<char> = sounds.concat().chars().collect();
        let place = if length >= 10 { find(&opening, &text, 2.max(length / 4)).first().copied() } else { None };
        let at = place.map(|m| owners(sounds.iter().map(String::as_str))[m.start]).filter(|&at| at > 0);
        at.map_or_else(|| (from + 1).max(((from + PROBE + next_at) / 2).min(next_at)), |at| from + at)
    }

    /// The surahs of a recording in the order they were recited.
    pub fn sections(&self, tokens: &[Phoneme]) -> Vec<Section> {
        let hits = if tokens.len() < 60 { Vec::new() } else { self.hits(tokens) };
        // 1:1 without the rest of Al-Fatihah is the basmalah of another surah.
        let fatiha = |h: &Hit| hits.iter().any(|o| o.surah == 1 && o.ayah >= 2 && h.at < o.at && o.at <= h.at + 64);
        let is_basmalah = |h: &Hit| h.surah == 1 && h.ayah == 1 && !fatiha(h);
        let (basmalahs, hits): (Vec<Hit>, Vec<Hit>) = hits.iter().partition(|h| is_basmalah(h));
        let mut clusters = merge_neighbours(hits.into_iter().map(|h| vec![h]).collect());
        clusters.retain(|c| c.len() >= 2);
        clusters = drop_sandwiched(merge_neighbours(clusters), &basmalahs);
        clusters = merge_neighbours(drop_doubtful(clusters, &basmalahs));
        clusters = self.split_restarts(clusters, tokens, &basmalahs);
        if clusters.len() <= 1 {
            return vec![self.single(tokens)];
        }
        let mut sections: Vec<Section> = Vec::new();
        for (i, cluster) in clusters.iter().enumerate() {
            let (first, last) = ayahs(cluster);
            let start = sections.last().map_or(0, |s| s.tokens.end);
            let end = clusters.get(i + 1).map_or(tokens.len(), |next| {
                self.border(tokens, Hit { ayah: last, ..cluster[cluster.len() - 1] }, next, &basmalahs)
            });
            let last_ayah = (last > first).then_some(last);
            sections.push(Section { surah: cluster[0].surah, first_ayah: first, last_ayah, tokens: start..end });
        }
        let last = sections.last_mut().unwrap();
        if tokens.len() > last.tokens.start + PROBE {
            let from = last.tokens.start;
            let starts = [0, 15, 35, 60].into_iter().filter_map(|back| tokens.len().checked_sub(PROBE + back));
            self.find_last_ayah(tokens, last, PROBE, starts.filter(|&at| at >= from));
        }
        sections
    }
}
