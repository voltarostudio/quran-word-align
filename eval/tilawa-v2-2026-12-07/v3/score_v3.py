"""Tilawa v2 vs v3 (lite, full) on the same Iqra'Eval clips: planted omissions, clean and marked utterances."""
import json, sys
from collections import defaultdict
from pathlib import Path
H = Path(__file__).parent
ref = json.load(open(H / "node_modules/@tilawa/core/assets/ref-v3.json"))
tw = {(a["s"], a["a"]): len(a["w"]) for a in ref["ayahs"]}
sys.path.insert(0, "/Users/baseljabare/ Coding/quran-word-align/dataset")
import quran_word_align.align as qa
W = qa.mushaf_words("hafs")
ok = lambda it: tw.get((it["surah"], it["ayah"])) == len(W[(it["surah"], it["ayah"])])
items = {(d["set"], d["id"]): d for d in map(json.loads, open(H / "items.jsonl"))}
planted = {(d["set"], d["id"]): d for d in map(json.loads, open(H / "planted.jsonl"))}
conf = lambda d: {e["w"]["word"] for e in d["final"] if e["state"] == "confirmed"}
def load(f):
    p = H / f
    return {(d["set"], d["id"]): conf(d) for d in map(json.loads, open(p))} if p.exists() else None
runs = [("v2 Lite", "ptilawa-lite.jsonl", "tilawa-lite.jsonl"), ("v2 Full", "ptilawa-full.jsonl", "tilawa-full.jsonl"),
        ("v3 Lite (2.4)", "out/ptilawa-lite.jsonl", "out/tilawa-lite.jsonl"), ("v3 Full (2.4)", "out/ptilawa-full.jsonl", "out/tilawa-full.jsonl")]
print("| engine | omitted word flagged | other flags / planted clip | clean flagged | flags / clean | letter mistakes | haraka-only | false / marked utt |")
print("|---|---|---|---|---|---|---|---|")
for name, pf, cf in runs:
    P, C = load(pf), load(cf)
    if P is None or C is None: continue
    s = defaultdict(int)
    for k, it in planted.items():
        if k not in P or not ok(it): continue
        fl = P[k] & set(range(it["from"], it["to"] + 1)); s["pn"] += 1
        s["hit"] += it["omitted"] in fl; s["pother"] += len(fl - {it["omitted"]})
    for k, it in items.items():
        if k not in C or not ok(it): continue
        fl = C[k] & set(range(it["from"], it["to"] + 1)); mk = {int(w): v for w, v in it["marked"].items()}
        if not mk: s["cn"] += 1; s["cflag"] += bool(fl); s["cfl"] += len(fl); continue
        s["mn"] += 1; s["mfalse"] += len(fl - set(mk))
        for w, v in mk.items(): s[v] += 1; s[v + "_hit"] += w in fl
    pc = lambda a, b: f"{100*a/max(1,b):.0f}%"
    print(f"| {name} | {pc(s['hit'],s['pn'])} ({s['hit']}/{s['pn']}) | {s['pother']/s['pn']:.2f} | {pc(s['cflag'],s['cn'])} ({s['cflag']}/{s['cn']}) | "
          f"{s['cfl']/s['cn']:.2f} | {pc(s['letter_hit'],s['letter'])} | {pc(s['haraka_hit'],s['haraka'])} | {s['mfalse']/s['mn']:.2f} |")
