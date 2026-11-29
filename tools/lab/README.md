# The lab

A page on this computer for two things the models can't do alone:

- **Word boundaries checked by ear** (the gold set): 40 ayahs, 302 words, from 20 recitations spread
  across the dataset's confidence range, Warsh and Qalun included. Each word starts where the dataset
  put it, and is moved by hand where it is off. The result, `gold.json`, is what later models are
  measured against.
- **Deliberate mistakes**: 40 ayahs from al-Fatiha and juz' 30, each recorded twice, once as usual and
  once with one named mistake in one word: a ghunna dropped, a madd cut short, a qalqala left out, a
  letter said as another, a word skipped or said twice. These test al-Mu'allim on real errors in a
  voice that isn't a professional reciter's.

The Quran text is the dataset's own, from the King Fahd Complex's files; nothing is typed.

```bash
python tools/lab/make_sample.py DATASET ~/.cache/quran-word-align/audio ~/quran-word-align-v3/lab
python tools/lab/server.py ~/quran-word-align-v3/lab
```

Then open http://localhost:8766 in Safari or Chrome (the microphone needs a real browser).
Work is saved as it is done, in the lab folder: `gold.json` and `recordings/`.

## Al-Mu'allim's notes (third tab)

Basel hears each phoneme note al-Mu'allim made on his correct takes, and says whether he really made
the mistake or the model did. `make_review.py LAB_DIR basel-notes.csv` writes `review.json` from the
PC's job 1b results. His verdicts are saved in `verdicts.json`.

## Real students (fourth tab)

Clips of real students reciting one ayah, cut from recorded Quran classes that a teacher corrects:

    python tools/lab/make_students.py LAB_DIR HEARD_DIR AUDIO_DIR DATASET_DIR [COUNT]

The script takes the classes already read by the model (`beginners/hear.py`, then `sort.py`). It keeps
stretches by a student that cover one ayah whole, half of them right before the same ayah is recited
again, which is often a correction. It cuts each one to `LAB_DIR/students/NN.wav` and aligns it word by
word. Then it sets each word's share of the ayah against the dataset's Hafs murattal reciters:

- a madd or ghunna word much shorter than theirs is marked;
- so is any word much longer;
- so is a word the aligner barely finds.

These are the cuts from Basel's deliberate mistakes.

Basel hears each clip and marks each wrong word with its kind. The machine's marks show only after he
judges, so they don't lead him. What he heard goes to `LAB_DIR/students-heard.json`. The page names no
class or person.
