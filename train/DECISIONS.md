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
| mp3quran.net recitations, cut per ayah from our dataset's timings | ~2,000 of 3,806 | The site says its rights are open to everyone, even for commercial use. We also asked them in writing (2026-11-30). | Training |
| MUSAN, DEMAND, RIRS_NOISES (noise and room echo) | – | CC BY 4.0, CC BY 4.0, Apache 2.0 | Mixed in while training |
| tarteel-ai/tlog (ordinary people on phones) | ~100 | CC BY 4.0 | **Later, with Basel's go** (a large download; its labels need checking) |

**Never used:** Iqra'Eval (non-commercial), anything from Quran Lab (NPL forbids training on it, and even
measuring on it), QUA data, everyayah.com (its terms for training are unclear), and the Iqra'Eval clips
we measured with.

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

## 5. Where it runs

- **Mac:** builds the list of clips (`manifest.py`), and runs a ten-minute check that the whole path works.
- **Basel's PC (RTX 4070 Ti Super):** copies the audio from the Mac, cuts the clips, trains for about two
  days, measures and exports. It is job 4 in `gpu-pc-jobs.md`.
- **Name and publishing:** decided by Basel before release.
