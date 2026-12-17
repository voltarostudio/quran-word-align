"""Pronunciation Mode on Iqra'Eval utterances: v3 (core 2.4) vs v5 (core 2.5), same scoring as score_v3.py."""
import json, sys, collections
from pathlib import Path
H = Path(__file__).parent
ref = json.load(open(H / "node_modules/@tilawa/core/assets/ref-v3.json"))
tw = {(a["s"], a["a"]): len(a["w"]) for a in ref["ayahs"]}
sys.path.insert(0, "/Users/baseljabare/ Coding/quran-word-align")
import quran_word_align.align as qa
W = qa.mushaf_words("hafs")
ok = lambda it: tw.get((it["surah"], it["ayah"])) == len(W[(it["surah"], it["ayah"])])
items = {(d["set"], d["id"]): d for d in map(json.loads, open(H / "../tilawa-v3-eval/pron-items.jsonl"))}
def run(name, f):
    p = Path(f)
    if not p.exists(): return
    s = collections.Counter(); cls = collections.Counter()
    for d in map(json.loads, open(p)):
        it = items.get((d["set"], d["id"]))
        if not it or not ok(it): continue
        fl = {e["w"]["word"] for e in d["final"] if e["state"] == "confirmed"} & set(range(it["from"], it["to"] + 1))
        mk = {int(w): v for w, v in it["marked"].items()}
        if not mk:
            s["cn"] += 1; s["cflag"] += bool(fl); s["cfl"] += len(fl)
            for e in d["final"]:
                if e["state"] == "confirmed" and e["w"]["word"] in fl: cls[e["cls"]] += 1
            continue
        s["mn"] += 1; s["mfalse"] += len(fl - set(mk))
        for w, v in mk.items(): s[v] += 1; s[v + "_hit"] += w in fl
    pc = lambda a, b: f"{100*a/max(1,b):.0f}%"
    print(f"| {name} | {pc(s['cflag'],s['cn'])} ({s['cflag']}/{s['cn']}) | {s['cfl']/max(1,s['cn']):.2f} | {pc(s['letter_hit'],s['letter'])} ({s['letter_hit']}/{s['letter']}) | {pc(s['haraka_hit'],s['haraka'])} ({s['haraka_hit']}/{s['haraka']}) | {s['mfalse']/max(1,s['mn']):.2f} |")
    print("   flags on clean utterances by class:", dict(cls.most_common(8)))
print("| engine | clean flagged | flags / clean | letter mistakes | haraka-only | false / marked utt |\n|---|---|---|---|---|---|")
run("v3 Lite + Pronunciation (2.4)", H / "../tilawa-v3-eval/out/tilawa-pron-lite.jsonl")
run("v5 Lite + Pronunciation (2.5)", H / "out-tilawa-v5pron-lite.jsonl")
