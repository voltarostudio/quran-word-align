"""How well quran-asr-tiny reads the clips kept apart for measuring (DECISIONS.md section 4), per riwayah:
the numbers our own model must beat.

    python train/baseline.py DATA [--per-reciter 150] [--workers 8]

DATA: what prepare_clips.py wrote (manifests/ear/test.jsonl and measured.jsonl). Up to PER_RECITER clips of
each reciter in each split, heard with quran-word-align's model (greedy CTC). Letter error and skeleton
error (no alif, waw, ya or hamza) against the label, by edit distance. Writes baseline.csv and prints a table.
"""
import argparse
import csv
import json
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from check_clips import SOFT, heard


def distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def score(e):
    h = heard(e["path"]).replace("▁", " ")
    ref = e["text"]
    sk = lambda s: "".join(c for c in s if c not in SOFT)
    nospace = lambda s: s.replace(" ", "")
    return e, distance(nospace(h), nospace(ref)), len(nospace(ref)), distance(sk(h), sk(ref)), len(sk(ref))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--per-reciter", type=int, default=150)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    mdir = Path(a.data) / "manifests" / "ear"
    rnd = random.Random(1447)
    jobs = []
    for split in ("test", "measured"):
        src = mdir / f"{split}.jsonl"
        by = defaultdict(list)
        for line in open(src, encoding="utf-8"):
            e = json.loads(line)
            e["split"] = split
            by[e["reciter"]].append(e)
        for es in by.values():
            rnd.shuffle(es)
            jobs += es[: a.per_reciter]
    totals = defaultdict(lambda: [0, 0, 0, 0, 0])
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for e, d, n, ds, ns in pool.map(score, jobs, chunksize=8):
            rows.append([e["split"], e["riwaya"], e["reciter"], e["sura"], e["aya"], d, n, ds, ns])
            for key in ((e["split"], e["riwaya"]), (e["split"], e["riwaya"], e["reciter"])):
                t = totals[key]
                t[0] += d; t[1] += n; t[2] += ds; t[3] += ns; t[4] += 1
    with open(Path(a.data) / "baseline.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["split", "riwayah", "reciter", "surah", "ayah", "letter_errors", "letters",
                                  "skeleton_errors", "skeleton_letters"], *rows])
    for key, (d, n, ds, ns, k) in sorted(totals.items()):
        print(" / ".join(key).ljust(48), f"{k:5d} clips  letters {100 * d / n:5.2f}%  skeleton {100 * ds / ns:5.2f}%")


if __name__ == "__main__":
    main()
