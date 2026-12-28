//! `output_min.json`: the same timings as small arrays of 10 ms ticks (src/minimal_export.py).

use crate::letters::is_letter;
use crate::math::r3;
use crate::model::{Ayah, Word};
use serde_json::{json, Value};

fn ticks(seconds: f64) -> i64 {
    (seconds * 100.0 + 0.5).floor() as i64
}

/// Three numbers per letter: how far the letter moves on, the gap before it and its length. A letter
/// that makes no sound of its own takes the time of the one before it.
fn letters(word: &Word) -> Result<Vec<i64>, String> {
    let times = word.letters.as_deref().unwrap_or_default();
    let span = |t: &(usize, f64, f64)| (ticks(t.1), (ticks(t.2) - ticks(t.1)).max(1));
    let Some(mut last) = times.first().map(span) else { return Ok(Vec::new()) };
    let (mut out, mut end, mut timed) = (Vec::new(), ticks(word.start), 0);
    for (n, (i, _)) in word.word.chars().enumerate().filter(|c| is_letter(c.1)).enumerate() {
        if let Some(time) = times.iter().find(|t| t.0 == i) {
            last = span(time);
            timed += 1;
        }
        out.extend([(n > 0) as i64, last.0 - end, last.1]);
        end = last.0 + last.1;
    }
    if timed < times.len() {
        return Err(format!("{}: a timed character is not a letter", word.location));
    }
    Ok(out)
}

/// `[number, start, length, letters]`, the start counted from `base`.
fn words<'a>(words: impl IntoIterator<Item = &'a Word>, base: i64) -> Result<Vec<Value>, String> {
    let encode = |word: &Word| {
        if word.end <= word.start {
            return Err(format!("{}: the word has no length", word.location));
        }
        let (start, letters) = (ticks(word.start), letters(word)?);
        let mut doc = vec![json!(word.number()), json!(start - base), json!((ticks(word.end) - start).max(1))];
        if !letters.is_empty() {
            doc.push(json!(letters));
        }
        Ok(json!(doc))
    };
    words.into_iter().map(encode).collect()
}

/// Which formula an intro word belongs to: isti'adhah 1, takbir 2, tasmi' 3, basmalah 4.
fn formula(word: &Word) -> i64 {
    word.place().map_or(4, |p| if p.0 == 0 { p.1 } else { 4 })
}

pub fn encode(ayahs: &[Ayah]) -> Result<Value, String> {
    let mut blocks: Vec<&[Ayah]> = ayahs.chunk_by(|a, b| a.surah_number == b.surah_number).collect();
    blocks.sort_by_key(|block| block[0].surah_number);
    if blocks.is_empty() {
        return Err("nothing was matched".into());
    }
    let (mut intros, mut surahs) = (Vec::new(), Vec::new());
    for surah in blocks.chunk_by(|a, b| a[0].surah_number == b[0].surah_number) {
        let number = surah[0][0].surah_number;
        for block in surah {
            let mut heard: Vec<&Word> = block.iter().flat_map(|a| &a.intro).flat_map(|i| &i.words).collect();
            heard.sort_by(|a, b| a.start.total_cmp(&b.start));
            for run in heard.chunk_by(|a, b| formula(a) == formula(b) && a.number() < b.number()) {
                let start = ticks(run[0].start);
                intros.push(json!([number, formula(run[0]), start, words(run.iter().copied(), start)?]));
            }
        }
        let ayah = |a: &Ayah| {
            let start = ticks(r3(a.start_time));
            let words = match &a.sub_segments[..] {
                [] => words(&a.words, start)?,
                passes => words(passes.iter().flat_map(|p| &p.words), start)?,
            };
            Ok(json!([a.ayah, start, words]))
        };
        let encoded = surah.iter().copied().flatten().map(ayah).collect::<Result<Vec<_>, String>>()?;
        surahs.push(json!({"s": number, "a": encoded}));
    }
    let mut doc = json!({"surahs": surahs});
    if !intros.is_empty() {
        doc["intros"] = json!(intros);
    }
    Ok(doc)
}
