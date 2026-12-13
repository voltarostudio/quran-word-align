"""Similar-word swap test. Ibrahim al-Asiri (Hafs, never in quran-ear's training), six surahs from mp3quran.
For each target word in a 7-word window of one ayah, its audio is replaced by the audio of another word from
his own recitation whose letters differ by one (swap), or by another reading of the very same word (control,
to see what the splice alone costs). Also the untouched window (clean). Word text and timings: dataset v3.8."""
import json, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/Users/baseljabare/ Coding/quran-word-align")
import quran_word_align.align as qa
H = Path(__file__).parent; (H / "clips").mkdir(exist_ok=True)
DS = Path.home() / "quran-word-align-v3/quran-word-timings-mp3quran-v3.8"
WORDS = json.load(open(DS / "hafs-words.json"))
SR = qa.SAMPLE_RATE
SURAHS = [12, 16, 17, 18, 20, 26]
skel = lambda t: "".join(qa.VOCAB[i] for i in qa.letters(t))
def lev1(a, b):
    if a == b or abs(len(a) - len(b)) > 1: return False
    if len(a) == len(b): return sum(x != y for x, y in zip(a, b)) == 1
    s, l = (a, b) if len(a) < len(b) else (b, a)
    return any(l[:i] + l[i + 1:] == s for i in range(len(l)))
audio, occ = {}, []   # occ: (surah, ayah, word, start, end, conf, text, skel)
for s in SURAHS:
    audio[s] = qa.decode(H / "audio" / f"{s:03d}.mp3").astype(np.float32)
    T = json.load(open(DS / "timings/ibrahim-asiri" / f"{s:03d}.json"))
    for a, ws in T.items():
        text = dict((k, t) for k, t in WORDS[f"{s}:{a}"])
        for k, st, en, c in ws:
            occ.append((s, int(a), k, st, en, c, text[k], skel(text[k])))
by = {(o[0], o[1], o[2]): o for o in occ}
good = [o for o in occ if o[5] >= 0.8 and len(o[7]) >= 3]
bysk = {}
for o in good: bysk.setdefault(o[7], []).append(o)
random.seed(11)
items = []
def cut(o): return audio[o[0]][o[3] * SR // 1000:o[4] * SR // 1000]
for t in good:
    s, a, k = t[:3]
    n = len(WORDS[f"{s}:{a}"]); w0, w1 = max(1, k - 3), min(n, k + 3)
    if k in (w0, w1) or w1 - w0 < 4: continue
    win = [by.get((s, a, j)) for j in range(w0, w1 + 1)]
    if any(o is None or o[5] < 0.5 for o in win): continue
    base = audio[s][win[0][3] * SR // 1000:win[-1][4] * SR // 1000]
    pre, post = audio[s][win[0][3] * SR // 1000:t[3] * SR // 1000], audio[s][t[4] * SR // 1000:win[-1][4] * SR // 1000]
    swaps = [o for sk, os in bysk.items() if lev1(sk, t[7]) for o in os if (o[0], o[1]) != (s, a)]
    same = [o for o in bysk[t[7]] if (o[0], o[1]) != (s, a) and o[6] == t[6]]
    if not swaps: continue
    d = random.choice(swaps)
    rows = [("swap", d, np.concatenate([pre, cut(d), post]))]
    if same: c = random.choice(same); rows.append(("control", c, np.concatenate([pre, cut(c), post])))
    rows.append(("clean", None, base))
    for kind, d, wave in rows:
        id_ = f"{kind}_{s}_{a}_{k}"
        wave.astype(np.float32).tofile(H / "clips" / f"{id_}.f32")
        items.append({"set": kind, "id": id_, "clip": f"clips/{id_}.f32", "surah": s, "ayah": a, "from": w0, "to": w1,
                      "marked": {}, "target": k, "said": d[6] if d else t[6], "said_at": list(d[:3]) if d else None})
with open(H / "items.jsonl", "w") as f:
    for it in items: f.write(json.dumps(it, ensure_ascii=False) + "\n")
from collections import Counter
print(Counter(i["set"] for i in items))
