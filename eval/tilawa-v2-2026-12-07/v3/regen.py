"""Rebuild the eval audio (clips/, pclips/) for the items in items.jsonl and planted.jsonl, as prep.py and planted.py made it."""
import json, sys, tempfile
from pathlib import Path
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, "/Users/baseljabare/ Coding/quran-word-align/dataset")
import quran_word_align.align as qa
IQ = Path.home() / "quran-word-align-v3/iqraeval"
H = Path(__file__).parent
SR, F = qa.SAMPLE_RATE, qa.FRAME_SAMPLES
items = {(d["set"], d["id"]): d for d in map(json.loads, open(H / "items.jsonl"))}
planted = {(d["set"], d["id"]): d for d in map(json.loads, open(H / "planted.jsonl"))}
W = qa.mushaf_words("hafs"); model = qa.Model()
def rows():
    for r in pq.read_table(IQ / "quranmb-v2/test.parquet").to_pylist(): yield "QuranMB.v2", r["ID"], r["audio"]
    for r in pq.read_table(IQ / "gated/extra-is26/data/train-00000-of-00001.parquet").to_pylist():
        yield "Extra IS26", r["id"], r["audio"]
n = 0
with tempfile.TemporaryDirectory() as tmp:
    for set_, id_, audio in rows():
        it = items.get((set_, id_))
        if not it: continue
        src = Path(tmp) / ("a" + Path(audio.get("path") or "x.wav").suffix); src.write_bytes(audio["bytes"])
        wave = qa.decode(src).astype(np.float32)
        if not (H / it["clip"]).exists(): wave.tofile(H / it["clip"])
        p = planted.get((set_, id_))
        if p:
            nums = list(range(p["from"], p["to"] + 1))
            toks = [qa.letters(t) for k, t in W[(p["surah"], p["ayah"])] if k in nums]
            byword = {nums[h.word]: h for h in qa.align(model.log_probs(wave), toks)}
            w = p["omitted"]; a, b = byword[w].start * F, byword[w + 1].start * F
            np.concatenate([wave[:a], wave[b:]]).astype(np.float32).tofile(H / p["clip"])
        n += 1
print("done", n)
