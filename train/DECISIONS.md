# Our own listening model: decisions

What the model is, what it learns from, and how we know it is good enough. Written before any code, on
2026-11-30. Basel decided on 2026-11-30 to build our own model, so that nothing we ship depends on
quran-asr-tiny's training data (part of it, Iqra_train, is CC BY-NC).

## 1. The model

- **Trained from scratch.** No weights from quran-asr-tiny or any other model. Only the code is reused: Abdou's
  training code (MIT, copied in `upstream/` with its licence), a Conformer with a CTC head.
- **Same size and interface as quran-asr-tiny:** about 16M parameters (the `full` config: 6 layers,
  d_model 320), int8 ONNX for sherpa-onnx, the same 29 letters plus a word separator. It drops into
  quran-word-align (`MODEL_URL`) and Midad without changing either.
- **Seven riwayat from the start:** Hafs, Shu'bah, Warsh, Qalun, al-Bazzi, al-Susi, al-Duri. quran-asr-tiny
  was trained on Hafs and Warsh only.

## 2. What it learns from

| Source | Hours | Licence | Use |
|---|---|---|---|
| mp3quran.net recitations, cut per ayah from our dataset's timings | ~2,000 of 3,806 | The site says its rights are open to everyone, even for commercial use. We asked them in writing (2026-11-30), and they allowed training our model on the site's recordings in writing (2026-12-02), and on 2026-12-11 for training "and anything useful, without limits, with no need to name the source" (we credit them anyway). | Training |
| MUSAN, DEMAND, RIRS_NOISES (noise and room echo) | – | CC BY 4.0, CC BY 4.0, Apache 2.0 | Mixed in while training |
| tarteel-ai/tlog (ordinary people on phones) | ~100 | CC BY 4.0 | **Allowed: Basel's go on 2026-12-07,** after job 4 showed false notes on ordinary readers. Its labels are checked before training |
| Mozilla Common Voice, Arabic (ordinary people, not Quran) | – | CC0 | **Allowed to try** (Basel, 2026-12-07: any source whose licence allows it). Only as a small share, for ordinary voices and phones; kept only if it does not raise the letter error on recitation. **Dropped (2026-12-08):** in a 15,000-step A/B it raised the test letter error in 6 of 7 riwayat (4.64% against 4.21% overall) |
| RetaSy/quranic_audio_dataset (crowdsourced, non-Arab readers, ~6,800 clips) | – | No licence stated | **Not until its authors allow it in writing** |
| everyayah.com recitations (one file per ayah, many reciters) | – | Basel allowed it on 2026-12-01; we credit everyayah.com as a source | **Allowed.** Most of its reciters are in mp3quran already, so it adds little for now; its reciters and their riwayat would add more |

**Never used:** Iqra'Eval (non-commercial), anything from Quran Lab (NPL forbids training on it, and even
measuring on it), QUA data, and the Iqra'Eval clips we measured with.

**Every source is credited.** Each one we train on is named, with its licence, in the model's card when it
ships, so anyone can check where the model's hearing came from.

- **Labels:** the King Fahd Complex text of each riwayah, the words in the order the reciter says them
  (a repeated word is in the label again), taken from our timings. Never typed by hand.
- **Where each ayah starts and ends** comes from our dataset, which our aligner made with quran-asr-tiny.
  Only those cut points come from that model, not its letters or its weights.
- **An ayah is kept only when it was timed well:** every word timed, median word confidence 0.6 or more,
  no word under 0.2.
- **Left out:**
  - surah files read by another reciter (`surah_own_voice` 0 in `openings.csv`), since their riwayah may
    differ (Tareq Da'wub's Qalun holds two Hafs surahs);
  - Marwan al-Akri's swapped files 106 to 108;
  - the noisy ar-Ra'd of Muhammad Khalil (read 229, surah 13).
- **Balance:** at most 10 hours from each Hafs recitation, about 1,000 hours in all, spread over the whole
  mushaf. Every other riwayah is used whole (about 1,000 hours), so the model hears them as much as Hafs.

## 3. Kept apart to measure it fairly

- **Whole recitations never heard in training:**
  - ibrahim-asiri (Hafs), kazabri (Warsh): the same as job 2, so the numbers compare;
  - dokali-alim (Qalun);
  - noreen-siddiq-duri (al-Duri).
- **The same 300 ayahs as job 1**, out of every recitation.
- **For the rare riwayat** (Shu'bah, al-Bazzi, al-Susi have one or two recitations each): surahs 1, 18, 36,
  55, 67 and 112 are kept out of training.
- **Basel's recordings and the students' clips** are only for measuring, never for training.

## 4. Good enough to ship

It replaces quran-asr-tiny only if all of these hold:

1. On the same held-out clips, letter error no higher than quran-asr-tiny's, riwayah by riwayah, and no
   worse in held-out noise (job 2's table). quran-asr-tiny on them (`baseline.py`, 2026-11-30):

   | riwayah | test (whole recitations) | measured (job 1's ayahs) |
   |---|---|---|
   | Hafs | 3.10% | 2.24% |
   | Warsh | 1.99% | 2.19% |
   | Qalun | 2.35% | 1.82% |
   | al-Duri | 2.20% | 1.87% |
   | Shu'bah | 1.49% | 1.41% |
   | al-Bazzi | 1.96% | 1.88% |
   | al-Susi | 1.60% | 1.24% |

   These flatter quran-asr-tiny: the clips are cut where it placed the ayahs. The comparison is fair only
   on Basel's gold ayahs and in noise, so those two decide when the letter errors are close.
2. With quran-word-align, the 40 gold ayahs' word starts against Basel's ear are as good (81% within
   50 ms).
3. Rebuilding the dataset with it does not lower confidence or the share of ayahs placed, on 20 reciters.
4. For the riwayat quran-asr-tiny never learned (Qalun, al-Duri, al-Susi, al-Bazzi, Shu'bah), letter error
   is lower than its error there. It reads them nearly as well as Hafs (table above), since the riwayat
   share most letters; the gain we expect is in the words where they differ.

## 5. Lessons from Tilawa v2 (yazinsai/tilawa, 2026-12-01)

Tilawa trained a small on-device Quran model the same month and wrote up what helped
([tilawa.dev/blog/tilawa-v2](https://tilawa.dev/blog/tilawa-v2)). Worth taking into job 4:

- **Silence around the clip.** People press record and wait. Clips cut tight (ours have 0.1 s either side)
  teach a model to hear a sound in the silence; padding with random silence cut their phone error from 7.4%
  to 4.2%. Job 4 pads 40% of training clips with 0 to 1.5 s of quiet each side (`ear_audio.py`); the noise and
  room are added after, so the pause carries them too.
- **Phone audio on purpose:** mic colouring, automatic gain, Opus/AAC/AMR codecs, clipping, echo, noise down
  to 0 dB, tempo 0.85 to 1.25. Their biggest single gain (28% fewer errors on long phone sessions). Job 2's
  code has the noise, echo, band limit, clipping and tempo; `ear_audio.py` adds microphone colour, automatic
  gain and Opus, AAC, MP3, AMR and 8 kHz phone-line codecs. Measured on 34 test clips with quran-asr-tiny
  (2026-12-01): letter error 1.89% clean; 2.18% padded, 1.89% coloured, 2.70% with automatic gain, 2.12%
  through a codec; 4.48% with job 2's steps alone, 8.20% with all of `ear.yaml`. Harder, still readable.
- **Not from nothing, when it can be clean:** starting from a model pretrained on ordinary Arabic speech beat
  starting from random weights (3.82% against 4.52%). We start from random weights so nothing depends on
  another model's data; an Arabic start whose data is licensed openly is the next step if ours falls short.
- **A teacher:** a large model (600M) trained first, then the small ones learned its full output. A bigger
  job; only if the small model alone does not reach section 4.

Not for us: their model reads Hafs only and in sounds (38 tokens), not letters; ours must keep the letters
interface quran-word-align and Midad use.

## 6. Where it runs

- **Mac:** builds the list of clips (`manifest.py`), and runs a ten-minute check that the whole path works.
- **Basel's PC (RTX 4070 Ti Super):** copies the audio from the Mac, cuts the clips, trains for about two
  days, measures and exports. It is job 4 in `gpu-pc-jobs.md`.
- **Name and publishing:** decided by Basel before release.

## 6. Job 5 must not fill in words (2026-12-07)

Measured in `eval/tilawa-v2-2026-12-07/` (section 3). In Midad's follower, job 4 caught 41% of words cut
out of Iqra'Eval utterances, against 69% for quran-asr-tiny and 73% for Tilawa v2. It writes the words it
learned even where they were not said. So job 5:
- **Scrambles words** in about 20% of training clips (the words' audio in random order, labels to match),
  as Tilawa did, so the model cannot lean on what comes next.
- **Deletes words** in 10% of the clips that have word times (one or two middle words, cut from the audio
  and the label), so the model learns that a word not said is not written.
- **Passes the planted-omission test** before it ships: no lower than quran-asr-tiny (69%), with no more
  false flags on clean utterances (1.12 per utterance).

The long run started on 2026-12-08 at 22:41 on the PC: from zero, reciters 75% and tlog 25%, without
Common Voice, with scrambling (35% of timed clips) and deletion on from step 3,000.

**Result (2026-12-11): passed.** Job 5 ran 198,695 steps (finished 2026-12-10 22:04). In Midad's follower it
caught 81% of the planted omissions (tiny 69%, Tilawa v2 73%, job 4 41%), with 0.86 false flags per clean
utterance (tiny 1.12) and 51% of clean utterances flagged (tiny 61%). On the PC's measures it beats tiny on
held-out reciters (1.37% against 2.34% letter error, every riwayah), in all 13 noise conditions, and on
Iqra'Eval false notes (1.69 against 1.91). Not published: Basel names it and decides when.

**Name (Basel, 2026-12-11): quran-ear.** It joins quran-word-align (the tool) and quran-word-timings (the data).
Not quran-asr-tiny-v2: it is our own model, trained from zero, not a new version of Abdou's. Next: try it in
Midad on Basel's phone before publishing or making it the default.
