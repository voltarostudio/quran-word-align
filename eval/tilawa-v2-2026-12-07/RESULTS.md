# Tilawa v2 vs Midad's follower, on the same clips (2026-12-07)

Asked by Basel: is Midad's «تابع تلاوتي» as good as Tilawa v2 (tilawa.dev, `@tilawa/core` 2.1, models-v2)?

## What was compared

- **Midad:** quran-asr-tiny, transcribing the last 6 s every 0.6 s from 1.5 s on, as `RecitationFollower`
  does, fed to Midad's own `RecitationTracker.swift` (copied unchanged, built with `midad/main.swift`).
  Not included: the aligner's `SkippedWords` pass and `QuranLocator`.
- **Tilawa v2 Lite** (25 MB, what it gives phones) and **Full** (68 MB), via `@tilawa/core` on Node. Each
  utterance is a declared one-ayah passage (`startMemorization`), followed by a second of quiet. A word counts
  as flagged when its mistake ends `confirmed`.
- **Clips:** Iqra'Eval, measuring only (CC BY-NC; never trained on). They hold 2,873 utterances placed in the
  Quran with a match of 0.9 or more:
  - QuranMB.v2: 1,592 utterances, deliberate mistakes.
  - Extra IS26: 1,281 utterances, real mistakes.

  The readers are ordinary learners, not professional reciters.
- **Ground truth:** the experts' phonemes (reference against annotation), mapped to words on hard
  consonants. A word is a **letter** mistake when a consonant changed in it; otherwise it is **haraka-only**.
  A final vowel dropped on the last word is a stop, not a mistake.
- **Planted memorization slips:** one middle word cut out of each utterance whose letters the experts found
  right (931 clips). The cut runs from the word's first heard frame to the next word's first frame
  (quran-word-align's aligner).

Scripts: `prep.py`, `planted.py`, `run-tilawa.mjs`, `midad/main.swift`, `score.py`. The audio is not kept here.

## 1. A word left out (memorization), 931 planted clips

| engine | omitted word flagged | other words flagged per clip |
|---|---|---|
| Midad | 69% (644) | 1.03 |
| Tilawa v2 Lite | 73% (675) | 0.06 |
| Tilawa v2 Full | 73% (684) | 0.06 |

Counting Tilawa's suspicions too: 78–80%, with 0.18–0.26 other flags.

## 2. The experts' mistakes (mostly pronunciation: one letter or haraka)

| set | engine | letter mistakes flagged | haraka-only flagged | false flags per utterance | clean utterances flagged |
|---|---|---|---|---|---|
| QuranMB.v2 | Midad | 36% | 26% | 0.51 | 60% (66/110) |
| QuranMB.v2 | Tilawa Lite | 2% | 1% | 0.03 | 1% (1/110) |
| QuranMB.v2 | Tilawa Full | 3% | 1% | 0.04 | 1% (1/110) |
| Extra IS26 | Midad | 37% | 21% | 0.69 | 61% (217/357) |
| Extra IS26 | Tilawa Lite | 1% | 3% | 0.03 | 2% (6/357) |
| Extra IS26 | Tilawa Full | 1% | 4% | 0.04 | 3% (11/357) |

- **Tilawa is built not to flag these.** It reports pronunciation classes as `unsupported` and only judges
  memorization: a wrong, missed or added word, or a skipped passage.
- **Midad flags more of them, but not usefully.** It marks any word not heard letter for letter, so it also
  marks 60% of clean utterances.

## Reading

- **For following memorization, Tilawa v2 is better.** It catches slightly more left-out words (73% vs 69%)
  with about 17 times fewer false flags (0.06 vs 1.03 per clip).
- **Lite and Full are equal here,** so Lite is the one for phones.
- **Not measured:**
  - noise;
  - long continuous sessions;
  - self-corrections (none in these clips; Tilawa's `resolved` events here are withdrawn suspicions);
  - added words (Iqra'Eval has almost none);
  - Midad's `SkippedWords` pass.
- **Possible overlap:** Tilawa trained on `sobolev210/quran-recitation-errors` and on learner recordings
  whose speakers we cannot check against Iqra'Eval's.

## 3. Midad's follower with job 4's ear in place of quran-asr-tiny (`job4.py`)

| | omitted word flagged (931 planted) | other flags per planted clip | clean utterances flagged (467) | flags per clean utterance |
|---|---|---|---|---|
| Midad + quran-asr-tiny | 69% | 1.03 | 61% | 1.12 |
| Midad + job 4 | **41%** | 1.08 | 61% | 1.75 |
| Tilawa v2 Lite | 73% | 0.06 | 1% | 0.01 |

- **Job 4 fills in words that are not there.** It heard every ayah hundreds of times in training, so where a
  word was cut out it often writes it anyway, and the tracker takes it as said. This is the memorization
  risk, now measured.
- **It also flags more on ordinary readers** (1.75 against 1.12 per clean utterance), as job 4's own
  Iqra'Eval check showed.
- Tilawa trained against the first with **scrambled words**: 20% of training clips had their words in
  random order. Job 5 needs the same, and must pass this planted-omission test before it ships.

## 4. Job 5's ear (2026-12-11, `job5.py`)

Trained with scrambled words (35% of timed clips) and deleted words (10%). Same clips, same follower.

| | omitted word flagged (931 planted) | other flags per planted clip | clean utterances flagged (467) | flags per clean utterance |
|---|---|---|---|---|
| Midad + quran-asr-tiny | 69% (644) | 1.03 | 61% | 1.12 |
| Midad + job 4 | 41% (386) | 1.08 | 61% | 1.75 |
| **Midad + job 5** | **81% (754)** | **0.86** | **51%** | **0.86** |
| Tilawa v2 Lite | 73% (675) | 0.06 | 1% | 0.01 |

- **Job 5 passes:** it catches more left-out words than tiny and Tilawa, and flags clean readers less than tiny.
- **Tilawa still flags far less** on clean readers (0.01 against 0.86). That gap is in Midad's tracker, which
  marks any word not heard letter for letter, more than in the ear.

## 5. How close a word must be heard to count as said (2026-12-11, `threshold/`)

Midad's tracker marks a word unless it was heard letter for letter at least once. Here a word counts as
said when its letters (without alif and hamza) are this close to the text (1 = the same, 0.5 = half differ):

| ear | threshold | omitted word flagged (931) | flags per clean utterance (467) | clean utterances flagged | experts' letter mistakes flagged |
|---|---|---|---|---|---|
| tiny | 1 (today) | 69% | 1.12 | 61% | 36% |
| tiny | 0.6 | 66% | 0.21 | 16% | 7% |
| quran-ear | 1 | 81% | 0.86 | 51% | 36% |
| quran-ear | 0.75 | 80% | 0.36 | 26% | 14% |
| **quran-ear** | **0.6** | **79%** | **0.12** | **10%** | 3% |
| quran-ear | 0.5 | 78% | 0.06 | 5% | 2% |
| Tilawa v2 Lite | – | 73% | 0.01 | 1% | 1–2% |

- With quran-ear and 0.6, the follower catches more left-out words than Tilawa, with a tenth of today's false flags.
- What it gives up: the experts' letter mistakes, which are mostly pronunciation (one letter said as another).
  Tilawa does not flag those either; they are al-Mu'allim's.
- Not measured: a word replaced by a similar word (يعلمون for تعلمون), which a looser threshold lets pass.
- Folding sound-alike letters (ض د ظ ذ ز, ص س ث, ط ت, ق ك, ح ه ع, غ خ) before comparing changed little.

## 6. Tilawa v3 (`@tilawa/core` 2.4.0, 2026-12-13, `v3/`)

Same clips and scoring as §1–2 (the audio rebuilt by `v3/regen.py`; `v3/score_v3.py` gives the v2 rows back exactly).
Memorization defaults; Pronunciation Mode on in the last row. The v2 and v3 memorization runs sent Tilawa's
anonymous usage counts (sessions, lengths, versions; never audio or words); the Pronunciation Mode run had
`TILAWA_TELEMETRY=0`.

| engine | omitted word flagged (931) | other flags / planted clip | clean flagged (467) | flags / clean | letter mistakes | haraka-only | false / marked utt |
|---|---|---|---|---|---|---|---|
| v2 Lite | 73% | 0.06 | 1% | 0.01 | 2% | 2% | 0.03 |
| v2 Full | 73% | 0.06 | 3% | 0.03 | 2% | 2% | 0.04 |
| v3 Lite | 70% | 0.06 | 1% | 0.01 | 2% | 2% | 0.04 |
| v3 Full | 71% | 0.06 | 2% | 0.02 | 3% | 1% | 0.04 |
| v3 Lite + Pronunciation Mode | – | – | 16% | 0.18 | 7% | 6% | 0.12 |
| Midad + quran-ear at 0.6 (§5) | 79% | – | 10% | 0.12 | 3% | – | – |

- **v3 is not better than v2 on our clips:** 70–71% of left-out words against 73%. Counting suspicions:
  76% (v2 Lite 78%). Tilawa's own figure for v3 (81–83%, no false flags on 225 clean clips) is on its own
  held-out learner set.
- **Pronunciation Mode catches little of what the experts marked** (7% of letter mistakes) and flags 16% of clean
  utterances, mostly ghunna (275), short vowels (99) and shadda (81). Part of that may be real tajweed slips the
  experts' phonemes do not mark (ghunna length is not in them), so "false" overstates it for those classes.
- **Midad with quran-ear still catches the most left-out words** (79%), at 0.12 flags per clean utterance against
  Tilawa's 0.01.
- Yazin (2026-12-11, on X): v3's model writes the expected final vowel in 96% of 281 swapped-vowel clips, a habit
  from the teacher it was distilled from; v4 is training to fix it. Our quran-ear may share the habit; the
  similar-word swap test is still unmeasured.

## 7. A word said as a similar word (2026-12-13, `swap/`)

- **Clips:** Ibrahim al-Asiri (Hafs, a whole recitation kept out of quran-ear's training), surahs 12, 16, 17, 18,
  20 and 26 from mp3quran (sha256 as in dataset v3.8). 800 target words, each the middle of a 7-word window of
  one ayah, in three versions:
  - **swap:** the word's audio replaced by another word of his whose letters differ by one
    (لعلكم → لجعلكم، عليك → عليه، قال → قبل), 821 clips;
  - **control:** replaced by another reading of the very same word, to see what the splice alone costs, 472 clips;
  - **clean:** untouched, 821 clips.
- Word text and timings from dataset v3.8; the swapped word is never typed. Tilawa: telemetry off, ayahs whose
  word count differs from ours skipped.

| engine | swapped word flagged | same word re-spliced flagged | untouched word flagged | other flags / clean window |
|---|---|---|---|---|
| Midad + quran-ear at 1 | 78% | 1% | 0% | 0.11 |
| Midad + quran-ear at 0.75 | 37% | 1% | 0% | 0.04 |
| **Midad + quran-ear at 0.6 (shipped)** | **11%** | 0% | 0% | 0.01 |
| Midad + quran-ear at 0.5 | 2% | 0% | 0% | 0.01 |
| Tilawa v3 Lite | 2% | 0% | 0% | 0.00 |
| Tilawa v3 Lite, with suspicions | 13% | 0% | 0% | 0.05 |

- **quran-ear hears the other word.** At 1 the tracker flags 78% of swaps, so the ear does not write the
  expected word over what was said (Yazin's v3 problem) in most cases.
- **The 0.6 threshold throws it away.** A word one letter off is about 0.75–0.85 similar, so at 0.6 it counts
  as said: 11% flagged. 0.6 was chosen for learners' bent letters (§5), and it costs this.
- **Tilawa v3 misses swaps too** (2%; 13% with suspicions).
- **Next to try:** keep 0.6 for heard letters that form no word, but flag a word whose heard letters are
  exactly another word of the Quran. Measure it on these clips and on §5's clean learner clips.
- Limits: one professional reciter in a studio, and spliced words; learners' swaps may sound different.

## 8. Flag a word heard as another word of the Quran (2026-12-13, `other-word/`)

The rule: a hearing at or above 0.6 counts as said, unless its letters are exactly another word of the Quran
(any word of 3 letters or more in the Hafs text, from dataset v3.8's `hafs-words.json`). Variants:
- **endings soft:** a difference only at the end (a letter dropped, added or changed) is not another word,
  since learners change endings at a stop;
- **heard N times:** another word blocks the word only when heard so at least N times (each window hears a
  word several times over).

Experiment build: `other-word/RecitationTracker.experiment.swift` (env switches), diff in `tracker.diff`.

| rule (0.6) | swapped word flagged (§7) | re-spliced flagged | flags / clean reciter window | omitted flagged (learners) | clean learner utt flagged | flags / clean learner utt | letter mistakes | haraka-only | false / marked utt |
|---|---|---|---|---|---|---|---|---|---|
| shipped | 11% | 0% | 0.01 | 79% | 10% | 0.12 | 3% | 5% | 0.04 |
| other-word | 53% | 1% | 0.04 | 79% | 23% | 0.30 | 10% | 10% | 0.17 |
| endings soft | 45% | 1% | 0.03 | 79% | 16% | 0.21 | 7% | 8% | 0.12 |
| endings soft, heard twice | 44% | 0% | 0.03 | 79% | 15% | 0.19 | 7% | 8% | 0.11 |
| **endings soft, heard 3 times** | **44%** | 0% | 0.03 | 79% | **14%** | 0.17 | 5% | 7% | 0.09 |
| (also tried) opening و/ف soft too | 39% | 1% | 0.03 | 79% | 15% | 0.18 | 7% | 8% | 0.09 |

- **The best trade: endings soft, heard 3 times.** Swaps caught go from 11% to 44% while clean learner
  utterances flagged go from 10% to 14%; left-out words are unchanged (79%).
- **The plain rule's false flags were mostly endings:** علموا heard as علم، أبلغ as أبلغه، عليهما as عليه.
  Skipping words cut at the window's edge changed nothing; they are not cuts.
- Not in Midad. Midad would need the Quran's word skeletons as a set (from its own bundled text).

## 9. Tilawa v5 (core 2.5.0, 2026-12-17, `v5/`)

v5 adds a 2.2 MB word verifier (`tilawa-v5-word-microscope-int8@1`) to Pronunciation Mode. Telemetry off in every
run. Lite unless named.

**Iqra'Eval utterances** (same 2,873 as §6; experts' phoneme marks):

| engine | clean flagged | flags / clean | letter mistakes | haraka-only | false / marked utt |
|---|---|---|---|---|---|
| v3 + Pronunciation (2.4) | 16% (76/467) | 0.18 | 7% (153/2233) | 6% (46/760) | 0.12 |
| v5 + Pronunciation (2.5) | 67% (313/467) | 1.34 | 25% (556/2233) | 32% (243/760) | 0.51 |

Flags on clean utterances, v5: ghunna 306, tafkheem 149, missing shadda 79, short vowel 77, qalqalah 63.

**Basel's 40 planted mistakes** (laptop mic, each ayah read correctly and with one mistake):

| engine | correct takes with a note | mistakes caught | madd | ghunna | qalqalah | letter | skip | repeat |
|---|---|---|---|---|---|---|---|---|
| v3 + Pronunciation (2.4) | 1/40 | 2/40 | 0/8 | 0/8 | 0/8 | 1/10 | 1/3 | 0/3 |
| v5 Lite + Pronunciation | 25/40 | 8/40 | 1/8 | 1/8 | 2/8 | 3/10 | 1/3 | 0/3 |
| v5 Full + Pronunciation | 26/40 | 9/40 | 1/8 | 1/8 | 2/8 | 3/10 | 2/3 | 0/3 |
| al-Mu'allim (2026-12-01) | 32/40 | 30/40 | | | | | | |

False notes on Basel's correct takes, v5 Lite: qalqalah 11, shadda 6, ghunna 6, tafkheem 5, short vowel 3.

- **v5 hears more and is far louder.** It catches 3–5 times what v3 did, but flags two thirds of clean learner
  utterances and 25 of Basel's 40 correct takes. Tilawa's "1 false alarm per 100" is per class on studio and phone
  benchmarks where the audio is untouched and the expected text is changed; on real learners' and Basel's mic it does
  not hold. Its own real-mistake test is 15 clips.
- **What to learn from it, for our own model:**
  - **Two models.** The tracker knows the ayah and hears what it expects (v3 wrote the expected final vowel in 96% of
    swapped-vowel clips). The verifier gets only a crop of one word (with its neighbours, per-crop normalised) and a
    CTC forced alignment to the expected phonemes, then compares them with the confusable alternatives. quran-ear may
    share the tracker's habit; a small context-free word checker is the fix to try.
  - **Negatives for free.** Keep the audio, change the phonemes the checker expects. Our 139 timed recitations give
    word crops for every word of the mushaf; this needs no edited audio.
  - **Thresholds per class,** and set on real phone learners, not on studio reciters.
  - **Madd against the reciter's own pace** (onset to next onset, in units of his median madd tabii).
  - **Its weak spots are ours to win:** letters (58.8% on their phone set) and qalqalah (61.4%), and qalqalah is
    v5's largest source of false notes on Basel's takes.

### 9.1 Readers other than Basel (2026-12-17)

Basel asked for a test that does not lean on his own reading. Two sets, Lite, telemetry off:

- **QDAT** ([obadx/qdat](https://huggingface.co/datasets/obadx/qdat), MIT, for measuring only): 1,505 recordings of
  al-Ma'idah 109 by 161 readers, each marked right or wrong by experts for three rules: the ghunna of the doubled
  noon (word 12), ikhfa (word 13) and madd munfasil (words 6, 8, 11). Labels: 1 = right.
- **Ibrahim al-Asiri** (a professional; never in quran-ear's training): 200 whole ayahs, 2,687 words, from surahs 12, 16,
  17, 18, 20, 26 (seed 20261217). Every note is false.

| | ghunna of «نّ»: flagged when wrong / when right | ikhfa: wrong / right | munfasil: wrong / right | QDAT all-right clips with a note | al-Asiri: ayahs with a note | notes / 1000 words |
|---|---|---|---|---|---|---|
| v3 (2.4) | 1% / 0% | 0% / 0% | 0% / 0% | 3% | 15% | 12.7 |
| v5 (2.5) | 31% / 11% | 18% / 0.2% | 1% / 1% | 22% | 52% | 64.0 |

- **Ikhfa is v5's real skill:** 18% of wrong ikhfa caught with 2 false notes in 804 right ones.
- **The doubled-noon ghunna** is caught 31% of the time, but 11% of the right ones are flagged too.
- **Madd munfasil** is not judged by design (optional lengths pass), so 1% says nothing.
- **On a professional reciter** v5 notes 64 per 1,000 words (ghunna 71, shadda 41, tafkheem 20, qalqalah 14 in all),
  five times v3, against Tilawa's own 10-13 on its 32 held-out studio reciters.
- Together with §9: v5 hears real tajweed slips that v3 did not, on learners and on Basel, but its false notes
  follow every voice that is not in its tuning set. A threshold per class, tuned on many readers, is what is missing.

### 9.2 Our own checks on the same sets (2026-12-17)

Our word-length check (compare.py, thresholds fixed on Basel's 40 pairs on 2026-11-29) against the dataset's 91 Hafs
murattal reciters, with words timed by quran-word-align. Al-Mu'allim's numbers on al-Asiri come from job 1 (299 other
ayahs, PyTorch float32, what Midad would show).

| | QDAT: ghunna of «إنّك» caught / false | ikhfa | QDAT all-right clips flagged | al-Asiri: false notes / 1000 words |
|---|---|---|---|---|
| Tilawa v3 | 1% / 0% | 0% / 0% | 3% | 12.7 |
| Tilawa v5 | 31% / 11% | 18% / 0.2% | 22% | 64 |
| our length check | 15% / 30% | 0% / 0% | 93% (not counting "left out") | 37 |
| al-Mu'allim (job 1) | not run | not run | not run | 102 |

- **Our aligner barely hears QDAT:** median word confidence 0.17, against 0.91 on al-Asiri. These are learners on
  phones, and every model of ours was trained on studio professionals. Timings that unsure make the length check
  useless there: it is no better than chance on the ghunna (AUC 0.46) and weak on ikhfa (AUC 0.60, the wrong ones a
  little shorter).
- **On a professional** it gives 37 false notes per 1,000 words: fewer than v5 and al-Mu'allim, three times v3.
- **The lesson that matters most:** before any tajweed rule, our listening model must hear learners' phone audio as
  well as it hears studios. QDAT stays a test set; the training audio for that has to come from elsewhere.

### 9.3 Correction (2026-12-18): Tilawa trained on QDAT

`@tilawa/core` 2.5's model manifest (`dist/models-v3.json`, `trainingSources`) lists `obadx/qdat` among the v3
listener's training sets, with everyayah, tlog, muaalem-annotated-v3, sobolev210/quran-recitation-errors and others.
So §9.1's QDAT numbers are measured on audio Tilawa's listener has heard: they are an upper bound for Tilawa, not a
fair test. Al-Asiri (§9.1, §9.2) is unaffected. A fair learner test needs readers no model here was trained on.
Licences, for a fork: code MIT; v2/v3 listener weights CC BY 4.0 (NOTICE.md); the package ships int8 ONNX only.
