"""QDAT (al-Ma'idah 109, experts' correct/wrong per rule) and al-Asiri's clean ayahs, Tilawa v3 vs v5 Pronunciation Mode."""
import json, collections
from pathlib import Path
H = Path(__file__).parent
meta = {d["id"]: d for d in map(json.loads, open(H / "../qdat/meta.jsonl"))}
RULES = [("the_tight_noon", "ghunna of the doubled noon", {12}), ("concealment", "ikhfa", {13}), ("separate_tide", "madd munfasil", {6, 8, 11})]
conf = lambda d: [e for e in d["final"] if e["state"] == "confirmed"]
pc = lambda a, b: f"{100*a/max(1,b):.0f}% ({a}/{b})"
for name in ["v3", "v5"]:
    f = H / f"{name}-tilawa-qdat-lite.jsonl"
    if not f.exists(): continue
    R = [json.loads(l) for l in open(f)]
    print(f"\n## {name} on QDAT ({len(R)} clips, {len({meta[d['id']]['original_id'].split('_')[0] for d in R})} readers)")
    print("| rule (word) | flagged when the experts say wrong | flagged when they say right |\n|---|---|---|")
    for key, label, ws in RULES:
        a = b = na = nb = 0; cls = collections.Counter()
        for d in R:
            v = meta[d["id"]][key]
            if v is None: continue
            hit = any(e["w"]["word"] in ws for e in conf(d))
            if v == 0: na += 1; a += hit; cls.update(e["cls"] for e in conf(d) if e["w"]["word"] in ws)
            else: nb += 1; b += hit
        print(f"| {label} ({','.join(map(str,sorted(ws)))}) | {pc(a,na)} | {pc(b,nb)} |   classes on wrong: {dict(cls.most_common(4))}")
    good = [d for d in R if all(meta[d['id']][k] == 1 for k, _, _ in RULES)]
    c = collections.Counter(e["cls"] for d in good for e in conf(d))
    print(f"all three right ({len(good)} clips): any note {pc(sum(bool(conf(d)) for d in good), len(good))}, notes per clip {sum(c.values())/max(1,len(good)):.2f}, {dict(c.most_common(6))}")
for name in ["v3", "v5"]:
    f = H / f"asiri-{name}-tilawa-qdat-lite.jsonl"
    if not f.exists(): continue
    R = [json.loads(l) for l in open(f)]; words = {d["id"]: d for d in map(json.loads, open(H / "../asiri-ayahs/items.jsonl"))}
    nw = sum(words[d["id"]]["words"] for d in R); c = collections.Counter(e["cls"] for d in R for e in conf(d))
    print(f"\n## {name} on al-Asiri's clean ayahs: {len(R)} ayahs, {nw} words; ayahs with a note {pc(sum(bool(conf(d)) for d in R), len(R))}; notes per 1000 words {1000*sum(c.values())/nw:.1f}; {dict(c.most_common(6))}")
