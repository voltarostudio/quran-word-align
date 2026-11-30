"""Keep only clips whose audio says their label: a few of our ayah ends run a second into the next ayah.

    python train/check_clips.py DATA [--workers 8]

DATA: what prepare_clips.py wrote. Each clip of manifests/ear/*.jsonl is heard with quran-word-align's
model (greedy CTC). Its letters are compared with the label on the hard consonants only (no alif, waw, ya,
hamza or spaces), since the riwayat differ mostly there and the model learned Hafs and Warsh. A clip is
kept when they match at least MATCH. Only to choose clips: nothing heard becomes a label.
Writes manifests/ear/<split>.jsonl in place (the old one kept as <split>.all.jsonl), and checked.csv.
"""
import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

MATCH = 0.9
SOFT = set("اويء ▁")
MODEL = None


def skeleton(s):
    return "".join(c for c in s if c not in SOFT)


def heard(path):
    global MODEL
    import quran_word_align.align as qa
    if MODEL is None:
        MODEL = qa.Model()
    a = MODEL.log_probs(qa.decode(Path(path))).argmax(1)
    return "".join(qa.VOCAB[i] for k, i in enumerate(a) if i and (k == 0 or i != a[k - 1]))


def check(e):
    try:
        h = heard(e["path"])
    except Exception:  # noqa: BLE001
        return e, None, ""
    return e, SequenceMatcher(None, skeleton(h), skeleton(e["text"]), autojunk=False).ratio(), h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    mdir = Path(a.data) / "manifests" / "ear"
    report = []
    for split in ("train", "valid", "test", "measured"):
        src = mdir / f"{split}.all.jsonl"
        if not src.exists():
            os.replace(mdir / f"{split}.jsonl", src)
        entries = [json.loads(line) for line in open(src, encoding="utf-8") if line.strip()]
        kept = []
        with ProcessPoolExecutor(a.workers) as pool:
            for k, (e, r, h) in enumerate(pool.map(check, entries, chunksize=16), 1):
                report.append([split, e["reciter"], e["sura"], e["aya"], "" if r is None else round(r, 3), h])
                if r is not None and r >= MATCH:
                    kept.append(e)
                if k % 20000 == 0:
                    print(f"  {split} {k}/{len(entries)}", flush=True)
        with open(mdir / f"{split}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for e in kept:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        print(f"{split}: kept {len(kept)} of {len(entries)} clips", flush=True)
    with open(Path(a.data) / "checked.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["split", "reciter", "surah", "ayah", "match", "heard"], *report])


if __name__ == "__main__":
    main()
