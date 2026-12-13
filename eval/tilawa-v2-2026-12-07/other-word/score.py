"""The other-word rule (tracker2 with OTHER_VOCAB) against the shipped rule, at 0.6: swap clips (al-Asiri) and
Iqra'Eval learners (planted omissions, clean, marked)."""
import json, os, subprocess
from pathlib import Path
H = Path(__file__).parent; S = Path.home() / "quran-word-align-v3/swap-test"
def run(binary, src, env):
    out = subprocess.run([str(H / "exp" / binary)], stdin=open(src), capture_output=True, text=True, env={**os.environ, "CONFIRM_AT": "0.6", **env}).stdout
    return {(d["set"], d["id"]): {int(m["word"]) for m in d["mistakes"]} for d in map(json.loads, out.splitlines())}
P = {(d["set"], d["id"]): d for d in map(json.loads, open(H / "planted.jsonl"))}
I = {(d["set"], d["id"]): d for d in map(json.loads, open(H / "items.jsonl"))}
SW = {(d["set"], d["id"]): d for d in map(json.loads, open(S / "sample.jsonl"))}
rng = lambda it: set(range(it["from"], it["to"] + 1))
print("| rule (0.6) | swapped word flagged | re-spliced flagged | flags / clean reciter window | omitted flagged (learners) | clean learner utt flagged | flags / clean learner utt | letter mistakes | haraka-only | false / marked utt |")
print("|---|---|---|---|---|---|---|---|---|---|")
for name, b, env in [("shipped", "tracker", {}), ("endings soft", "tracker5", {"OTHER_VOCAB": str(H / "exp/vocab.txt"), "OTHER_END": "1"}), ("endings soft, heard twice", "tracker5", {**{"OTHER_VOCAB": str(H / "exp/vocab.txt"), "OTHER_END": "1"}, "OTHER_K": "2"}), ("endings soft, heard 3 times", "tracker5", {**{"OTHER_VOCAB": str(H / "exp/vocab.txt"), "OTHER_END": "1"}, "OTHER_K": "3"})]:
    sw = run(b, S / "ear.jsonl", env); r = {}
    for k in ["swap", "control", "clean"]:
        ks = [x for x in sw if x[0] == k]
        r[k] = sum(SW[x]["target"] in sw[x] & rng(SW[x]) for x in ks) / len(ks)
    cw = [x for x in sw if x[0] == "clean"]; cflags = sum(len(sw[x] & rng(SW[x])) for x in cw) / len(cw)
    p = run(b, H / "j5-planted.jsonl", env); om = sum(P[x]["omitted"] in p[x] & rng(P[x]) for x in p) / len(p)
    c = run(b, H / "j5-clean.jsonl", env); cf = sum(bool(c[x] & rng(I[x])) for x in c) / len(c); cfl = sum(len(c[x] & rng(I[x])) for x in c) / len(c)
    m = run(b, H / "j5-marked.jsonl", env); st = {"letter": [0, 0], "haraka": [0, 0]}; fa = 0
    for x, fl in m.items():
        it = I[x]; fl &= rng(it); mk = {int(w): v for w, v in it["marked"].items()}
        for w, v in mk.items(): st[v][0] += 1; st[v][1] += w in fl
        fa += len(fl - set(mk))
    print(f"| {name} | {100*r['swap']:.0f}% | {100*r['control']:.0f}% | {cflags:.2f} | {100*om:.0f}% | {100*cf:.0f}% | {cfl:.2f} | "
          f"{100*st['letter'][1]/st['letter'][0]:.0f}% | {100*st['haraka'][1]/st['haraka'][0]:.0f}% | {fa/len(m):.2f} |")
