"""Whole ayahs of Ibrahim al-Asiri (Hafs; never in quran-ear's training): a professional reading, so every note is false.
200 ayahs of 6-40 words, picked at random (seed 20261217) from surahs 12, 16, 17, 18, 20, 26. Timings: dataset v3.8."""
import json, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/Users/baseljabare/ Coding/quran-word-align")
import quran_word_align.align as qa
H = Path(__file__).parent; (H / "clips").mkdir(exist_ok=True)
A = Path(str(Path.home() / "quran-word-align-v3/swap-test/audio"))
DS = Path.home() / "quran-word-align-v3/quran-word-timings-mp3quran-v3.8"
SR = qa.SAMPLE_RATE; pad = int(0.3 * SR)
cand = []
for s in [12, 16, 17, 18, 20, 26]:
    T = json.load(open(DS / "timings/ibrahim-asiri" / f"{s:03d}.json"))
    for a, ws in T.items():
        if 6 <= len(ws) <= 40 and min(w[3] for w in ws) >= 0.5: cand.append((s, int(a), ws[0][1], ws[-1][2], len(ws)))
random.seed(20261217); pick = sorted(random.sample(cand, 200))
audio = {}
with open(H / "items.jsonl", "w") as o:
    for s, a, st, en, n in pick:
        if s not in audio: audio[s] = qa.decode(A / f"{s:03d}.mp3").astype(np.float32)
        x = audio[s][max(0, int(st * SR / 1000) - pad): int(en * SR / 1000) + pad]
        p = H / "clips" / f"{s:03d}{a:03d}.f32"; x.astype("<f4").tofile(p)
        o.write(json.dumps({"set": "asiri", "id": f"{s}:{a}", "clip": str(p), "surah": s, "ayah": a, "words": n}) + "\n")
print(len(pick), sum(p[4] for p in pick), "words")
