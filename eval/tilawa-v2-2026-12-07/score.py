"""Word-level scores: which marked words each engine flags, and how many words it flags that the experts did not mark."""
import json, sys
from collections import defaultdict
from pathlib import Path

H = Path(__file__).parent
ref = json.load(open(H / "node_modules/@tilawa/core/assets/ref-v3.json"))
tw = {(a["s"], a["a"]): len(a["w"]) for a in ref["ayahs"]}
sys.path.insert(0, "/Users/baseljabare/ Coding/quran-word-align/dataset")
import quran_word_align.align as qa  # noqa: E402
W = qa.mushaf_words("hafs")

items = {(d["set"], d["id"]): d for d in map(json.loads, open(H / "items.jsonl", encoding="utf-8"))}


def load(name, words_of):
    p = H / name
    return {(d["set"], d["id"]): words_of(d) for d in map(json.loads, open(p))} if p.exists() else None


systems = {
    "Midad (tiny + RecitationTracker)": load("midad.jsonl", lambda d: {int(m["word"]) for m in d["mistakes"]}),
    "Tilawa v2 Lite": load("tilawa-lite.jsonl", lambda d: {e["w"]["word"] for e in d["final"] if e["state"] == "confirmed"}),
    "Tilawa v2 Full": load("tilawa-full.jsonl", lambda d: {e["w"]["word"] for e in d["final"] if e["state"] == "confirmed"}),
}
resolved = {k: sum(1 for l in open(H / f) for e in json.loads(l)["events"] if e["state"] == "resolved")
            for k, f in [("Tilawa v2 Lite", "tilawa-lite.jsonl"), ("Tilawa v2 Full", "tilawa-full.jsonl")] if (H / f).exists()}

skipped_count = 0
lines = []
for set_ in ["QuranMB.v2", "Extra IS26"]:
    lines.append(f"\n## {set_}")
    lines.append("| engine | utterances | letter mistakes flagged | haraka-only flagged | false flags / utterance | clean utterances flagged |")
    lines.append("|---|---|---|---|---|---|")
    for name, res in systems.items():
        if res is None: continue
        s = defaultdict(int)
        for key, it in items.items():
            if it["set"] != set_ or key not in res: continue
            if tw.get((it["surah"], it["ayah"])) != len(W[(it["surah"], it["ayah"])]):
                skipped_count += 1; continue
            rng = set(range(it["from"], it["to"] + 1))
            mk = {int(w): k for w, k in it["marked"].items()}
            fl = res[key] & rng
            s["utt"] += 1
            for w, k in mk.items():
                s[k] += 1; s[k + "_hit"] += w in fl
            s["false"] += len(fl - set(mk))
            if not mk:
                s["clean"] += 1; s["clean_flag"] += bool(fl)
        pct = lambda a, b: f"{100 * a / max(1, b):.0f}% ({a}/{b})"
        lines.append(f"| {name} | {s['utt']} | {pct(s['letter_hit'], s['letter'])} | {pct(s['haraka_hit'], s['haraka'])} | "
                     f"{s['false'] / max(1, s['utt']):.2f} | {pct(s['clean_flag'], s['clean'])} |")
lines.append(f"\nTilawa notes taken back after a self-correction (state `resolved`): {resolved}")
print("\n".join(lines))
(H / "RESULTS.md").write_text("\n".join(lines) + "\n")
