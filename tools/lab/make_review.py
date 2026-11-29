"""The notes al-Mu'allim made on Basel's correct takes, for him to hear and judge (the lab's third tab).

    python tools/lab/make_review.py LAB_DIR NOTES_CSV

Reads NOTES_CSV (basel-notes.csv from the PC: the whole-ayah run, job 1b), keeps the phoneme notes Midad
would show on the correct takes, groups them by word, and writes LAB_DIR/review.json. Each item carries
the word's place in the take (recordings/word_spans.csv). The Quran text shown is the dataset's own
(sample.json), never al-Mu'allim's phonetic script.
"""

import csv
import json
import re
import sys
from pathlib import Path

# al-Mu'allim's phonetic letters, as the letters a reader knows
SPECIAL = {"۾": "م", "ں": "ن", "ۥ": "و", "ۦ": "ي", "ڇ": ""}
HARAKAT = re.compile("[ً-ْٰ]")
MADD = {"Normal Madd": "المدّ الطبيعي", "Aared Madd": "المدّ العارض", "Lazem Madd": "المدّ اللازم",
        "Mottasel Madd": "المدّ المتصل", "Monfasel Madd": "المدّ المنفصل"}


def plain(s: str) -> str:
    """'وووِ' → 'و', 'ںںں' → 'ن': the letter, without length or haraka."""
    s = HARAKAT.sub("", "".join(SPECIAL.get(c, c) for c in s))
    return re.sub(r"(.)\1+", r"\1", s)


def nasal(s: str) -> bool:
    return any(c in s for c in "۾ں") or bool(re.search(r"(ن|م)\1", s))


def say(n: dict) -> str:
    """One note in plain Arabic."""
    kind, what = n["error_type"], n["speech_error_type"]
    x, y = plain(n["expected_ph"]), plain(n["predicted_ph"])
    if n["rule"] == "Qalqalah":
        return f"لم يسمع القلقلة في «{x}»"
    if n["rule"] in MADD:
        return f"{MADD[n['rule']]}: سمع {n['predicted_len']} حركات بدل {n['expected_len']}"
    if nasal(n["expected_ph"]) and what in ("delete", "replace"):
        return f"لم يسمع الغنّة في «{x}»" + (f"، سمع «{y}»" if y and y != x else "")
    if kind == "tashkeel":
        return {"delete": f"لم يسمع حركة «{x}»", "insert": f"سمع حركة زائدة على «{y}»"}.get(what, f"سمع حركة غير حركة «{x}»")
    return {"delete": f"لم يسمع «{x}»", "insert": f"سمع «{y}» زائدة"}.get(what, f"سمع «{y}» بدل «{x}»")


def main():
    lab, notes = Path(sys.argv[1]), Path(sys.argv[2])
    items_by_id = {m["id"]: m for m in json.load(open(lab / "sample.json", encoding="utf-8"))["mistakes"]}
    spans = {(r["take"], int(r["word"])): (int(r["start_ms"]), int(r["end_ms"]))
             for r in csv.DictReader(open(lab / "recordings" / "word_spans.csv", encoding="utf-8"))}
    groups = {}
    for n in csv.DictReader(open(notes, encoding="utf-8")):
        if (n["take"] != "correct" or n["error_type"] == "sifa" or n["midad_accepts"]
                or not re.match(r"\d\d-", n["file"])):   # the allowed/ takes have no word spans
            continue
        key = (n["file"], int(n["word_no"]))
        g = groups.setdefault(key, {"file": n["file"], "item": int(n["file"][:2]), "word": key[1], "notes": []})
        g["notes"].append({"say": say(n), "raw": n["note"], "confidence": n["confidence"] or None})
    review = []
    for (file, word), g in sorted(groups.items()):
        m = items_by_id[g["item"]]
        start, end = spans[(file, word)]
        review.append({**g, "key": f"{file}:{word}", "words": m["words"], "surah": m["surah"], "ayah": m["ayah"],
                       "start_ms": start, "end_ms": end})
    (lab / "review.json").write_text(json.dumps(review, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{sum(len(g['notes']) for g in review)} notes on {len(review)} words")


if __name__ == "__main__":
    main()
