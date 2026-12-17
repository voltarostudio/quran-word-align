"""Our word-length check (compare.py, thresholds fixed on Basel's 40 pairs on 2026-11-29: a madd/ghunna word short at
z<-1.0, any word long at z>3.5, left out at confidence<0.3) on QDAT and on al-Asiri's clean ayahs. Reference: the
dataset's Hafs murattal reciters (v3.8), al-Asiri left out. Also, per QDAT rule, how well the target word's length
alone separates the experts' wrong from right (AUC), and what it catches at Tilawa v5's false-alarm rate."""
import csv, json, math, statistics as st, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, "/Users/baseljabare/ Coding/quran-word-align/tools/lab")
from make_sample import mistakes_in
V = Path.home() / "quran-word-align-v3"; DS = V / "quran-word-timings-mp3quran-v3.8"
text = json.load(open(DS / "hafs-words.json", encoding="utf-8"))
hafs = [r["reciter"] for r in csv.DictReader(open(DS / "reciters.csv")) if r["riwayah"] == "hafs" and "mujawwad" not in r["reciter"] and r["reciter"] != "ibrahim-asiri"]
cache = {}
def timings(rec, s):
    if (rec, s) not in cache:
        p = DS / "timings" / rec / f"{s:03d}.json"; cache[rec, s] = json.load(open(p)) if p.exists() else {}
    return cache[rec, s]
shares = lambda ws: (lambda tot: {w: math.log(max(e - b, 40) / tot) for w, b, e, _ in ws})(sum(max(e - b, 40) for _, b, e, _ in ws))
refs = {}
def ref(s, a):
    if (s, a) not in refs:
        n = len(text[f"{s}:{a}"]); per = defaultdict(list)
        for r in hafs:
            ws = timings(r, s).get(str(a))
            if ws and len(ws) == n and min(w[3] for w in ws) >= 0.5:
                for w, v in shares(ws).items(): per[w].append(v)
        refs[s, a] = {w: (st.mean(v), max(st.pstdev(v), 0.08), len(v)) for w, v in per.items()}
    return refs[s, a]
long_word = lambda s, a, w: any(k in ("madd", "ghunna") for k, _ in mistakes_in(dict(text[f"{s}:{a}"])[w]))
def zs(d):
    R = ref(d["surah"], d["ayah"]); n = len(text[f"{d['surah']}:{d['ayah']}"])
    if len(d["words"]) != n: return None
    return {w: ((v - R[w][0]) / R[w][1], c) for (w, _, _, c), v in zip(d["words"], shares(d["words"]).values())}
def flags(d, z):
    out = {}
    for w, (zz, c) in z.items():
        if c < 0.3: out[w] = "left out"
        elif zz < -1.0 and long_word(d["surah"], d["ayah"], w): out[w] = "short"
        elif zz > 3.5: out[w] = "long"
    return out
pc = lambda a, b: f"{100*a/max(1,b):.1f}% ({a}/{b})"
def auc(bad, good): return sum((x < y) + 0.5 * (x == y) for x in bad for y in good) / max(1, len(bad) * len(good))
meta = {d["id"]: d for d in map(json.loads, open(V / "qdat/meta.jsonl"))}
Q = [json.loads(l) for l in open("qdat-words.jsonl")]
print("reference reciters for 5:109:", ref(5, 109)[12][2])
Z = {d["id"]: zs(d) for d in Q}; ok = [d for d in Q if Z[d["id"]]]
print(f"QDAT clips aligned with all 15 words: {len(ok)}/{len(Q)}")
RULES = [("the_tight_noon", "ghunna of «إنّك»", [12], 0.11), ("concealment", "ikhfa in «أنت»", [13], 0.0025), ("separate_tide", "madd munfasil", [6, 8, 11], 0.01)]
print("| rule | AUC of the word's length (1 = perfect, 0.5 = chance) | caught at Tilawa v5's false-alarm rate | our fixed rule: caught / false |\n|---|---|---|---|")
for key, label, ws, fa in RULES:
    sc = lambda d: min(Z[d["id"]][w][0] for w in ws)   # shorter = more suspect
    bad = [sc(d) for d in ok if meta[d["id"]][key] == 0]; good = sorted(sc(d) for d in ok if meta[d["id"]][key] == 1)
    cut = good[max(0, int(fa * len(good)) - 1)] if fa * len(good) >= 1 else good[0] - 1e-9
    caught = sum(x <= cut for x in bad) if fa * len(good) >= 1 else sum(x < good[0] for x in bad)
    fixed = lambda d: any(flags(d, Z[d["id"]]).get(w) == "short" for w in ws)
    fb = sum(fixed(d) for d in ok if meta[d["id"]][key] == 0); fg = sum(fixed(d) for d in ok if meta[d["id"]][key] == 1)
    print(f"| {label} | {auc(bad, good):.2f} | {pc(caught, len(bad))} at {100*fa:.2g}% | {pc(fb, len(bad))} / {pc(fg, len(good))} |")
good = [d for d in ok if all(meta[d["id"]][k] == 1 for k, *_ in RULES)]
F = [flags(d, Z[d["id"]]) for d in good]
print(f"all three right ({len(good)} clips): any flag {pc(sum(bool(f) for f in F), len(F))}; without 'left out' {pc(sum(any(v != 'left out' for v in f.values()) for f in F), len(F))}; flags per clip {sum(map(len, F))/len(F):.2f}")
A = [json.loads(l) for l in open("asiri-words.jsonl")]; A = [d for d in A if zs(d)]
F = [flags(d, zs(d)) for d in A]; nw = sum(len(d["words"]) for d in A)
kinds = defaultdict(int)
for f in F:
    for v in f.values(): kinds[v] += 1
print(f"al-Asiri: {len(A)} ayahs, {nw} words; ayahs with a flag {pc(sum(bool(f) for f in F), len(F))}; flags per 1000 words {1000*sum(map(len, F))/nw:.1f}; {dict(kinds)}")
