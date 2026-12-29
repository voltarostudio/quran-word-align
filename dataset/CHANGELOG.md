# Changelog

What changed in each version of the dataset. What the files hold, and the licence, are in the
[dataset card](README.md).

## v3.9 — Where a reciter goes back

- When a reciter went back over the end of one ayah into the next, the words of both ayahs could be timed at the same moment, and an ayah could last into the next one or beyond. 7,677 surahs held such places, 4,866 of them for a second or more. None is left.
- 289 surahs were timed again from the recording: those the timings alone could not settle, those where ayahs read a second time had been pressed into another ayah, and 17 where an ayah's first reading had been missed.
- 14 surahs that mp3quran replaced with new recordings are timed on the new files. `audio-sha256.csv` has their fingerprints.
- Known gap: some places where a reciter goes back are still unmarked. The words he repeats are then missing, or part of them is timed as the next ayah. Two are confirmed: Abdulmohsen Al-Qasim 33:30-32 and Muhammad Qeniwa (Qalun) 100:4-5.

## v3.8 — Marwan al-Akri complete

- Marwan al-Akri (Qalun): mp3quran put files 106, 107 and 108 in order, so all 114 surahs are timed now.
- Tareq Daawob (Qalun), al-Tur: the reciter goes back over ayat 3 to 5. Two of those words were given to the wrong ayah; they are fixed.
- Mustapha Gharbi (Warsh): `audio_folder` and the urls in `audio-sha256.csv` point to mp3quran's new address. The files are the same.
- Reciter ids no longer follow mp3quran's lists, which changed: every reciter keeps the id it had.

## v3.7 — Surahs read by another reciter

- mp3quran completes some recitations with a surah by another reciter, under the reciter's name. 12 such files were found by voice in 7 recitations, for example al-Minshawi in four surahs of Ahmad Talib bin Humaid's.
- `openings.csv`: new columns `surah_own_voice` (1, 0, or empty when it cannot be told) and `surah_read_like`, the reciter in this dataset whose voice a 0 is most like.
- Their words are still timed, on the audio as it is.

## v3.6 — Four more riwayat, 28 more recitations

- 139 recitations, up from 111.
- Four riwayat new to the dataset: Shu'bah (2 recitations), al-Bazzi (2), al-Susi (1) and al-Duri of Abu Amr (6). Each is timed on the King Fahd Complex's mushaf of that riwayah, and its words file is included (`shubah-words.json`, `bazzi-words.json`, `susi-words.json`, `duri-words.json`).
- More Warsh (13, up from 5) and Qalun (12, up from 3).
- 24 of the new recordings have no ayah timings at mp3quran. Their ayahs are found from the audio as for the others. In `quality.csv` their `agree_with_mp3quran_pct` is empty, and the card's table says "no ayah timings".
- Marwan al-Akri (Qalun): mp3quran's files 106, 107 and 108 hold surahs 107, 108 and 106. They are left out.

## v3.5 — A truer voice check

- A clip pasted across a reciter's files is judged as one, by all its copies, so that no single copy near the line decides it.
- In al-Fatiha, the reciter's voice is taken from ayah 2, since ayah 1, the basmala, may be part of the pasted clip.
- Checked by ear on 16 clips; all 16 agree.
- `openings.csv`, `basmala_words.csv`, `basmala.csv` and `istiadha.csv` follow from it.

## v3.4 — Where the reciter's voice begins

- `openings.csv`: new column `reciter_starts_ms`, where the reciter's own voice begins in each surah's file.
  - It is 0 when the file opens in the reciter's voice. Otherwise it is the end of the isti'adha or basmala said before it in another voice.
  - It is empty when this cannot be told.
- With it, an app that plays its own basmala can skip the file's.

## v3.3 — The isti'adha's voice

- `openings.csv`: new column `istiadha_own_voice`, whether each file's isti'adha is in the reciter's own voice.
- `istiadha.csv`: where a reciter's isti'adha was in another voice, one in their own voice is given instead. 71 reciters now have one, up from 55.

## v3.2 — The basmala's voice

- Many of mp3quran's files open with a short clip in another voice, the same clip in each of a reciter's files: 3,883 of 11,112 files.
- `openings.csv`: new column `basmala_own_voice`. `basmala_words.csv`: new column `own_voice`.
- `basmala.csv` and `istiadha.csv` give only clips in the reciter's own voice.

## v3.1 — The basmala's words

- New file `basmala_words.csv`: when each of the basmala's four words begins and ends, in 10,054 surah files.
- `openings.csv`: new column `istiadha_end_ms`.

## v3.0 — 111 recitations

- 111 recitations, up from 28: 103 Hafs, 5 Warsh, 3 Qalun, about 8.9 million words.
- New files:
  - `basmala.csv` and `istiadha.csv`: where each reciter's basmala and isti'adha are.
  - `openings.csv`: how each surah's file opens.

## v2.0 — Warsh and Qalun, ayahs found from the audio

- 28 recitations: 21 Hafs, 4 Warsh, 3 Qalun, about 2.2 million words.
- Each word has a confidence score.
- Ayahs are found from the audio, so they are right where mp3quran's ayah timings are off. `differs-from-mp3quran.csv` lists those ayahs.

## v1.0 — First release

- 21 Hafs recitations, about 1.7 million words.
