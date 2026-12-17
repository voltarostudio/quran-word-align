"""Align every QDAT clip (al-Ma'idah 109) and al-Asiri's 200 clean ayahs with quran-word-align: word timings per clip."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/Users/baseljabare/ Coding/quran-word-align")
import quran_word_align.align as qa
V = Path.home() / "quran-word-align-v3"
model, words = qa.Model(), qa.mushaf_words("hafs")
def run(items, out):
    with open(out, "w") as o:
        for i, d in enumerate(items):
            wave = np.fromfile(d["clip"], dtype="<f4")
            rec = qa.Recording(model.log_probs(wave), qa.loudness(wave), wave, model)
            r = qa.align_ayahs(d["surah"], rec, [(d["ayah"], 0.0, rec.seconds)], words, margin=0.0)
            o.write(json.dumps({"id": d["id"], "surah": d["surah"], "ayah": d["ayah"], "words": r.get(d["ayah"], [])}) + "\n")
            if i % 200 == 0: print(out, i, flush=True)
for name, src in [("qdat", V / "tilawa-v5-eval/qdat-items.jsonl"), ("asiri", V / "asiri-ayahs/items.jsonl")]:
    run([json.loads(l) for l in open(src)], f"{name}-words.jsonl")
print("DONE")
