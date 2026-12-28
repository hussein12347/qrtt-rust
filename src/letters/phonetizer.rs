//! From Uthmani text to the phonemes it is recited with, keeping track of which letter makes which
//! phoneme (`quran_transcript.phonetics` with the default moshaf).

use regex::Regex;
use std::sync::OnceLock;

/// One rewriting step. A line of rules.txt is a list of `pattern→replacement` parts that match one
/// after the other: `=` keeps the matched text, `$1` and `$2` are groups of the pattern. `30:` limits the
/// rule to that surah.
struct Rule {
    surah: Option<i64>,
    regex: Regex,
    /// Group and replacement of each part.
    parts: Vec<(usize, String)>,
}

impl Rule {
    fn new(line: &str) -> Self {
        let (surah, line) = line.split_once(':').filter(|l| l.0.parse::<i64>().is_ok()).unwrap_or(("", line));
        let (mut pattern, mut parts, mut group) = (String::new(), Vec::new(), 1);
        for part in line.split('\t') {
            let (find, replacement) = part.split_once('→').unwrap();
            let name = |n: usize| format!("${{{}}}", group + n);
            parts.push((group, replacement.replace('=', &name(0)).replace("$1", &name(1)).replace("$2", &name(2))));
            pattern += &format!("({find})");
            group += Regex::new(find).unwrap().captures_len();
        }
        Self { surah: surah.parse().ok(), regex: Regex::new(&pattern).unwrap(), parts }
    }

    /// Rewrites the text and moves the spans, which are byte ranges of it.
    fn apply(&self, text: &mut String, spans: &mut [(usize, usize)], surah: i64) {
        if self.surah.is_some_and(|s| s != surah) || !self.regex.is_match(text) {
            return;
        }
        let (mut out, mut moved, mut from) = (String::new(), vec![0; text.len() + 1], 0);
        let mut keep = |out: &mut String, moved: &mut [usize], to: usize, next: usize| {
            (from..to).for_each(|i| moved[i] = out.len() + i - from);
            out.push_str(&text[from..to]);
            from = next;
        };
        for found in self.regex.captures_iter(text) {
            let all = found.get(0).unwrap();
            keep(&mut out, &mut moved, all.start(), all.end());
            for (group, replacement) in &self.parts {
                let (old, mut new) = (found.get(*group).unwrap(), String::new());
                found.expand(replacement, &mut new);
                // Letter by letter; the last new letters or the last old ones share one place.
                for (n, (i, _)) in old.as_str().char_indices().enumerate() {
                    moved[old.start() + i] = out.len() + new.char_indices().nth(n).map_or(new.len(), |c| c.0);
                }
                out += &new;
            }
        }
        keep(&mut out, &mut moved, text.len(), 0);
        moved[text.len()] = out.len();
        spans.iter_mut().for_each(|span| *span = (moved[span.0], moved[span.1]));
        *text = out;
    }
}

struct Phonetizer {
    before: Vec<Rule>,
    /// How words that start with a silent alif begin when recitation starts with them: the opening,
    /// the words, and the rules that apply. The last one holds for all other words.
    openings: Vec<(Vec<&'static str>, Vec<Rule>)>,
    after: Vec<Rule>,
}

/// The phonemes of a text, and the byte range of the phonemes that each of its characters makes.
pub fn phonetize(text: &str, surah: i64) -> (String, Vec<(usize, usize)>) {
    static RULES: OnceLock<Phonetizer> = OnceLock::new();
    let rules = RULES.get_or_init(|| {
        let sections: Vec<&str> = include_str!("rules.txt").trim_end().split("\n\n").collect();
        let rules = |section: &str| section.lines().map(Rule::new).collect();
        let opening = |(line, long): (&'static str, &str)| {
            let mut words = line.split(' ');
            let start = Rule::new(&format!("^ٱ→{}", words.next().unwrap()));
            let hamza = Rule::new(&format!("^ء.→=\t[ءأإؤئ\u{654}]→{long}\t\u{652}→"));
            (words.collect(), vec![start, hamza])
        };
        let mut openings: Vec<_> = sections[1].lines().zip(["و", "ي"]).map(opening).collect();
        openings.push((Vec::new(), vec![Rule::new("^ٱ→ء\u{64e}")]));
        Phonetizer { before: rules(sections[0]), openings, after: rules(sections[2]) }
    });
    let mut spans: Vec<_> = text.char_indices().map(|(i, c)| (i, i + c.len_utf8())).collect();
    let mut text = text.to_string();
    rules.before.iter().for_each(|rule| rule.apply(&mut text, &mut spans, surah));
    if text.starts_with('ٱ') {
        let first = text.split(' ').next().unwrap();
        let opening = rules.openings.iter().find(|(words, _)| words.is_empty() || words.contains(&first)).unwrap();
        opening.1.iter().for_each(|rule| rule.apply(&mut text, &mut spans, surah));
    }
    rules.after.iter().for_each(|rule| rule.apply(&mut text, &mut spans, surah));
    (text, spans)
}

/// Marks that go with the phoneme before them.
pub const RESIDUALS: &str = "\u{64e}\u{64f}\u{650}ڇ\u{6ea}\u{6dc}\u{619}";

/// Splits phonemes into single sounds: a letter, repeated if it is held, and its mark.
pub fn sounds(phonemes: &str) -> Vec<String> {
    const LETTERS: &str = "ءبتثجحخدذرزسشصضطظعغفقكلمنهوياۥۦ۾ںـٲ";
    let mut sounds: Vec<String> = Vec::new();
    let mut last = None;
    for c in phonemes.chars() {
        if LETTERS.contains(c) && last != Some(c) {
            sounds.push(c.into());
        } else if LETTERS.contains(c) || RESIDUALS.contains(c) && last.is_some_and(|l| LETTERS.contains(l)) {
            sounds.last_mut().unwrap().push(c);
        }
        last = Some(c);
    }
    sounds
}
