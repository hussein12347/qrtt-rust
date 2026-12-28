# How the aligner works

The aligner answers one question: when was each word recited? You give it audio and nothing else. It
finds the surah by itself, follows the reciter when they repeat or skip, and returns times for ayahs,
words, letters and the sounds inside them.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/stages-dark.png">
  <img src="images/stages-light.png" alt="One ayah, 114:1, shown as audio, speech, heard phonemes, aligned phonemes, words and letters on one time line">
</picture>

*Real output for An-Nas 114:1. Time runs from right to left, like the text.*

## The stages

**1. Audio.** The file is decoded to 16 kHz mono samples. Everything after this works on samples, so
an app that already has them can start here.

**2. Speech and pauses.** A small neural network (Silero VAD) scores every 32 ms for speech. Together
with the loudness it finds the breaths and stops, and cuts the recitation into segments at them. The
pauses are kept: they later decide where a word before a stop ends.

**3. Listening.** A second network, the CTC model, listens to each segment and writes the phonemes it
hears. Quranic phonemes, not letters: a madd is written as long as it is recited, and idgham and
ghunnah appear as they sound. This stage knows nothing about the mushaf, so mistakes and repetitions
come through as they are.

A stretch of at least 1.4 seconds that is audible but has no phonemes is listened to a second time.
What this finds is marked as recovered.

**4. Aligning.** The model reports each phoneme as one short moment, not as a span (compare "Heard"
and "Aligned" above). The aligner goes back to the model's probabilities, one set every 40 ms, and
finds the most likely path through all of them. Then it uses the audio itself to place the borders:
how long a madd is held, where a stop consonant closes, where sound returns after a pause.

**5. Matching.** The phonemes are searched for in the whole Quran to find the surah, then compared with
its text word by word. The basmalah, isti'adhah and takbir are recognised and kept apart from the
ayahs. A border between two words is adjusted once more now that both words are known.

Going back is normal in recitation, so the match may jump back at a word border when that explains the
audio better:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/repeat-dark.png">
  <img src="images/repeat-light.png" alt="Ayah 18:39 recited in two passes: words 1 to 8, then again from word 5 to word 19">
</picture>

*Al-Kahf 18:39. The reciter stops after word 8, then resumes from word 5. Each pass becomes its own
segment, and both keep their times.*

**6. Letters.** The recited sounds are laid over the written letters of each word. A letter that is
written but not pronounced, like the alif and lam in <span dir="rtl">ٱلنَّاسِ</span> above, gets no time.

**7. Export.** The result is written as JSON: see [Output format](output-format.md).

## Qiraat

Words are always matched against the Hafs text. Choosing another qiraah converts the result to that
reading's ayah count: ayahs are renumbered, split or merged, and the times stay.

| Setting | Counting |
| --- | --- |
| `hafs`, `shubah`, `hamza`, `khalaf`, `khallad`, `kisai`, `khalaf_al_ashir` | Kufi, unchanged |
| `warsh`, `qaloon` | second Madani |
| `abu_jafar`, `ibn_wardan`, `ibn_jammaz` | first Madani |
| `bazzi`, `qunbul` | Makki |
| `duri`, `susi`, `yaqub` | Basri |
| `hisham`, `ibn_dhakwan` | Dimashqi |

Arabic names work too, for example <span dir="rtl">ورش عن نافع</span>. An unknown name is treated as Hafs.

## Limits

- Times come in steps of a few milliseconds, but the model listens in steps of 40 ms. Treat a border
  as good to a few hundredths of a second, not to the millisecond.
- It aligns recitation. It does not judge tajweed or correct mistakes.
- Talking, other Arabic text and strong echo can produce false matches.
