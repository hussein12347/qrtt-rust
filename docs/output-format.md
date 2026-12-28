# Output format

A run returns several JSON documents. Most apps need only the first.

| Document | Content |
| --- | --- |
| `output.json` | surahs, ayahs, words, letters and their times |
| `output_min.json` | the same times in compact form, without text; Hafs only |
| `ctc_aligned_phonemes.json` | every phoneme with its start and end |
| `raw_transcription.json` | what the model heard before aligning, and the pauses |
| `recovered_speech.json` | what the second listening pass found |

The command line writes them as files. The C library returns them together:

```json
{ "ok": true, "artifacts": { "output.json": { }, "ctc_aligned_phonemes.json": { } } }
{ "ok": false, "error": "..." }
```

The web package returns the content of `output.json` directly, with `segments`, a flat list in time
order, added next to `surahs`.

## output.json

```json
{
  "total_surahs": 1,
  "surahs": [{
    "surah": 114,
    "intro": { "start": 0.26, "end": 3.465, "words": [] },
    "ayahs": [{
      "ayah": 1,
      "start": 3.585,
      "end": 7.785,
      "matched_ref": "114:1:1-114:1:4",
      "segments": [{
        "segment": 1,
        "start": 3.585,
        "end": 7.785,
        "transcribed_text": "قُل ءَعُۥۥذُ بِرَببِ ننننَااااس",
        "words": [{
          "word": "قُلْ",
          "location": "114:1:1",
          "start": 3.585,
          "end": 3.905,
          "score": 1.0,
          "letters": [[0, 3.585, 3.785], [2, 3.785, 3.905]],
          "ref": "قُل",
          "phonemes": [{ "phoneme": "قُ", "start": 3.585, "end": 3.785 }]
        }]
      }]
    }]
  }]
}
```

All times are seconds from the start of the audio.

| Field | Meaning |
| --- | --- |
| `location` | `surah:ayah:word`, counted from 1. Use it as the key to your own mushaf text. |
| `score` | how well the sounds match the word, 0 to 1 |
| `letters` | `[index, start, end]`: `index` is the position of the letter in `word`, in Unicode code points from 0. Silent letters are left out. |
| `ref`, `phonemes` | the expected sounds of the word, and the ones heard |
| `intro` | isti'adhah and basmalah before the first ayah, when recited. Basmalah words are located at `1:1:x`, isti'adhah at `0:1:x`. |
| `segments` | one per pass over the ayah. A second pass has `"is_repetition": true`. |
| `words_range` | the words of a pass, present when there is more than one |
| `repeated_ranges` | on the ayah: the ranges that were recited again |

A word recited twice is in the output twice, once per segment. To highlight during playback, search all
words for the one whose `start <= t < end`; do not assume locations only go up.

JavaScript, Dart and Java count string positions in UTF-16 units. For the Arabic text used here
these are equal to code points.

## output_min.json

```json
{
  "surahs": [{ "s": 114, "a": [[1, 359, [[1, 0, 32, [0, 0, 20, 1, 0, 12]]]]] }],
  "intros": []
}
```

Times are whole hundredths of a second.

| Array | Fields |
| --- | --- |
| ayah | number, start, words |
| word | number, start relative to the ayah, duration, letters |
| letters | repeated groups of three: steps to the next letter, gap before it, duration |
| intro | surah, phrase, start, words |

The gap is negative when two letters share a sound. The letter list may be missing.
