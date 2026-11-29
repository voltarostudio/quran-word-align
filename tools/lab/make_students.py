"""Real students reciting, from recorded Quran classes, for Basel to hear and mark (the lab's fourth tab).

    python tools/lab/make_students.py LAB_DIR HEARD_DIR AUDIO_DIR DATASET_DIR [COUNT]

HEARD_DIR holds the *.sorted.json files that beginners/hear.py and sort.py wrote for each class, AUDIO_DIR
the classes' audio, DATASET_DIR the published dataset (words.csv, hafs-words.json). Picks COUNT clips (30)
where a student recites one ayah whole, half of them right before the same ayah is recited again (often
the teacher correcting). Each clip is cut to LAB_DIR/students/NN.wav, aligned word by word, and set
against the dataset's Hafs murattal reciters: a madd or ghunna word much shorter than theirs, any word
much longer, or a word the aligner barely finds. Those marks are hidden on the page until Basel judges
the clip. Writes LAB_DIR/students.json. No class or person is named on the page.
"""
import csv
import json
import math
import random
import statistics as st
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import quran_word_align.align as qa
from make_sample import mistakes_in

CLASSES = ["GDuRpsURoEY", "JiYD2iszugM", "dTVVvur8KW0", "eaGKYrqNfPA"]   # adult students, heard well
SHORT, LONG, LOST = 1.0, 3.5, 0.3   # the cuts found on Basel's deliberate mistakes (compare/compare.py)
PAD = 0.4


def candidates(heard: Path):
    d = json.load(open(heard, encoding="utf-8"))
    st_ = d["stretches"]
    out = []
    for i, s in enumerate(st_):
        p = s["place"]
        if not (s["recites"] and (s["who"] or "").startswith("student") and p["from"] == p["to"]
                and p["score"] >= 0.85 and p["cover"] >= 0.85 and 2.5 <= s["end"] - s["start"] <= 25):
            continue
        again = any(t["recites"] and t["place"]["surah"] == p["surah"] and t["place"]["from"] <= p["from"] <= t["place"]["to"]
                    for t in st_[i + 1: i + 4] if t["start"] - s["end"] < 20)
        out.append({"video": d["file"].split(".")[0], "start": s["start"], "end": s["end"],
                    "surah": p["surah"], "ayah": p["from"], "again": again})
    return out


def masters(dataset: Path, keys):
    """(surah, ayah) → reciter → word → (ms, confidence), Hafs murattal only."""
    m = defaultdict(lambda: defaultdict(dict))
    with open(dataset / "words.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["riwayah"] != "hafs" or "mujawwad" in r["reciter"]:
                continue
            k = (int(r["surah"]), int(r["ayah"]))
            if k in keys and r["start_ms"]:
                m[k][r["reciter"]][int(r["word"])] = (int(r["end_ms"]) - int(r["start_ms"]), float(r["confidence"] or 0))
    return m


def shares(words):
    total = sum(d for d, _ in words.values())
    return {w: math.log(max(d, 40) / total) for w, (d, _) in words.items()}


def reference(per_reciter, n):
    per = defaultdict(list)
    for words in per_reciter.values():
        if len(words) == n and min(c for _, c in words.values()) >= 0.5:
            for w, s in shares(words).items():
                per[w].append(s)
    return {w: (st.mean(v), max(st.pstdev(v), 0.08)) for w, v in per.items() if len(v) >= 10}


def main():
    lab, heard, audio, dataset = map(Path, sys.argv[1:5])
    count = int(sys.argv[5]) if len(sys.argv) > 5 else 30
    rnd = random.Random(7)
    pick = []
    for c in CLASSES:
        cand = candidates(heard / f"{c}.sorted.json")
        again = [x for x in cand if x["again"]]; rest = [x for x in cand if not x["again"]]
        rnd.shuffle(again); rnd.shuffle(rest)
        share = count // len(CLASSES) + (1 if CLASSES.index(c) < count % len(CLASSES) else 0)
        take = again[: (share + 1) // 2]
        pick += take + rest[: share - len(take)]
    rnd.shuffle(pick)

    text = json.load(open(dataset / "hafs-words.json", encoding="utf-8"))
    keys = {(p["surah"], p["ayah"]) for p in pick}
    print("reading the masters' timings for", len(keys), "ayahs", flush=True)
    ref_all = masters(dataset, keys)
    model, words = qa.Model(), qa.mushaf_words("hafs")
    out_dir = lab / "students"
    out_dir.mkdir(exist_ok=True)
    items = []
    for n, p in enumerate(pick, 1):
        src = next(p_ for p_ in audio.glob(f"{p['video']}.*") if not p_.name.endswith(".json"))
        clip = out_dir / f"{n:02d}.wav"
        t0 = max(0.0, p["start"] - PAD)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t0:.2f}", "-t", f"{p['end'] + PAD - t0:.2f}", "-i", str(src),
                        "-ac", "1", "-ar", "16000", str(clip)], check=True)
        seconds = len(qa.decode(clip)) / qa.SAMPLE_RATE
        spans = qa.align_recording(p["surah"], clip, words, model, [(p["ayah"], 0.0, seconds)], margin=0.0).get(p["ayah"], [])
        ayah_text = [t for _, t in text[f"{p['surah']}:{p['ayah']}"]]
        ref = reference(ref_all[(p["surah"], p["ayah"])], len(ayah_text))
        flags = {}
        if len(spans) == len(ayah_text):
            got = {w: (e - s, c) for w, s, e, c in spans}
            for w, sh in shares(got).items():
                if got[w][1] < LOST:
                    flags[w] = "lost"
                elif w in ref:
                    z = (sh - ref[w][0]) / ref[w][1]
                    if z < -SHORT and any(k in ("madd", "ghunna") for k, _ in mistakes_in(ayah_text[w - 1])):
                        flags[w] = "short"
                    elif z > LONG:
                        flags[w] = "long"
        items.append({"id": n, "file": clip.name, "surah": p["surah"], "ayah": p["ayah"], "words": ayah_text,
                      "spans": [[w, s, e, round(c, 3)] for w, s, e, c in spans], "flags": flags,
                      "again": p["again"], "source": {"video": p["video"], "at": p["start"]}})
        print(f"{n:02d} {p['surah']}:{p['ayah']} {seconds:.1f}s flags={flags}", flush=True)
    (lab / "students.json").write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(items), "clips,", sum(bool(i["flags"]) for i in items), "with a mark")


if __name__ == "__main__":
    main()
