"""The clips our own listening model learns from and is measured on: one row per ayah of an mp3quran
recitation, cut where our dataset times it, labelled with the King Fahd Complex text of its riwayah.

    python train/manifest.py DATASET JOB1_CLIPS OUT.csv

DATASET: a published dataset folder (v3.7 or later: timings/, ayah-timings.csv, reciters.csv,
openings.csv). JOB1_CLIPS: job 1's clips.csv (the 300 ayahs al-Mu'allim was measured on). OUT.csv:
split, reciter, read_id, riwayah, surah, ayah, start_ms, end_ms, seconds, text.

The rules are in train/DECISIONS.md, section 2 and 3. `text` is letters only (upstream/quran_asr/text.py),
the words in the order the reciter says them.
"""
import csv
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "upstream"))
from quran_asr import text as T  # noqa: E402

import quran_word_align.align as qa  # noqa: E402

TEST_RECITERS = {"ibrahim-asiri", "kazabri", "dokali-alim", "noreen-siddiq-duri"}
RARE = {"shubah", "bazzi", "susi"}                 # one or two recitations each
RARE_TEST_SURAHS = {1, 18, 36, 55, 67, 112}
LEFT_OUT = {("marwan-akri-qalun", s) for s in (106, 107, 108)} | {("muhammad-khalil", 13)}
HAFS_HOURS = 10.0                                  # at most this much from each Hafs recitation
MEDIAN_CONFIDENCE, LEAST_CONFIDENCE = 0.6, 0.2
SEED = 1447


# The King Fahd Complex's Warsh, Qalun, al-Susi and al-Bazzi texts write an alif with a mark attached as one
# letter (U+0870 to U+0882, e.g. the hamzat al-wasl of ٱلذين). upstream's text.py does not know them and would
# drop the alif: "لذين" for "الذين".
ALEF_FORMS = {chr(c): "ا" for c in range(0x0870, 0x0883)}


def letters(word):
    return T.normalize_word("".join(ALEF_FORMS.get(c, c) for c in word))


def label(heard, words):
    """The ayah's letters in the order heard; None if a word number is not in the ayah."""
    by_number = dict(words)
    try:
        return " ".join(w for w in (letters(by_number[n]) for n, *_ in heard) if w)
    except KeyError:
        return None


def main():
    dataset, job1, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    reciters = {r["reciter"]: r for r in csv.DictReader(open(dataset / "reciters.csv", encoding="utf-8"))}
    other_voice = {(r["reciter"], int(r["surah"])) for r in csv.DictReader(open(dataset / "openings.csv", encoding="utf-8"))
                   if r.get("surah_own_voice") == "0"}
    measured = {(int(r["surah"]), int(r["ayah"])) for r in csv.DictReader(open(job1, encoding="utf-8"))}
    spans = defaultdict(dict)
    for r in csv.DictReader(open(dataset / "ayah-timings.csv", encoding="utf-8")):
        if r["start_ms"] and r["end_ms"]:
            spans[r["reciter"]][(int(r["surah"]), int(r["ayah"]))] = (int(r["start_ms"]), int(r["end_ms"]))
    texts = {}
    rows, dropped = [], defaultdict(int)
    for slug, rec in sorted(reciters.items()):
        riwayah = rec["riwayah"]
        words = texts.setdefault(riwayah, qa.mushaf_words(riwayah))
        for path in sorted((dataset / "timings" / slug).glob("*.json")):
            surah = int(path.stem)
            if (slug, surah) in LEFT_OUT or (slug, surah) in other_voice:
                dropped["file left out"] += 1
                continue
            for ayah_s, heard in json.loads(path.read_text()).items():
                ayah = int(ayah_s)
                span = spans[slug].get((surah, ayah))
                conf = [c for *_, c in heard if c is not None]
                if not span or not heard or any(s is None for _, s, *_ in heard):
                    dropped["not timed"] += 1
                    continue
                if not conf or statistics.median(conf) < MEDIAN_CONFIDENCE or min(conf) < LEAST_CONFIDENCE:
                    dropped["low confidence"] += 1
                    continue
                letters = label(heard, words.get((surah, ayah), []))
                if not letters:
                    dropped["no label"] += 1
                    continue
                if (surah, ayah) in measured:
                    split = "measured"            # job 1's ayahs: never trained on, kept for comparisons
                elif slug in TEST_RECITERS or (riwayah in RARE and surah in RARE_TEST_SURAHS):
                    split = "test"
                else:
                    split = "train"
                start, end = span
                rows.append({"split": split, "reciter": slug, "read_id": rec["read_id"], "riwayah": riwayah,
                             "surah": surah, "ayah": ayah, "start_ms": start, "end_ms": end,
                             "seconds": round((end - start) / 1000, 2), "text": letters})
    # At most HAFS_HOURS of each Hafs recitation in training, ayahs drawn evenly over the mushaf.
    rnd = random.Random(SEED)
    by_reciter = defaultdict(list)
    for r in rows:
        if r["split"] == "train" and r["riwayah"] == "hafs":
            by_reciter[r["reciter"]].append(r)
    for slug, rs in by_reciter.items():
        rnd.shuffle(rs)
        total = 0.0
        for r in rs:
            total += r["seconds"] / 3600
            if total > HAFS_HOURS:
                r["split"] = "unused"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    hours = defaultdict(float)
    for r in rows:
        hours[(r["split"], r["riwayah"])] += r["seconds"] / 3600
    for split in ("train", "test", "measured", "unused"):
        part = {k[1]: round(v) for k, v in sorted(hours.items()) if k[0] == split}
        print(f"{split}: {round(sum(part.values()))} h", part)
    print("dropped:", dict(dropped))


if __name__ == "__main__":
    main()
