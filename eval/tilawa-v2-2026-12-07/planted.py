"""Planted memorization slips: one middle word cut out of each Iqra'Eval utterance whose letters the experts found right.

The cut runs from the word's first heard frame to the next word's first frame (quran-word-align's aligner on
quran-asr-tiny), so the pause before the next word stays. Writes planted.jsonl (same fields as items.jsonl plus
`omitted`) and pclips/*.f32.
"""
import json, random, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/Users/baseljabare/ Coding/quran-word-align")
import quran_word_align.align as qa
sys.path.insert(0, str(Path.home() / "quran-word-align-v3/iqraeval"))
from letters import greedy  # noqa: E402

H = Path(__file__).parent
(H / "pclips").mkdir(exist_ok=True)
SR, F = qa.SAMPLE_RATE, qa.FRAME_SAMPLES
W = qa.mushaf_words("hafs")
model = qa.Model()
random.seed(7)
n = 0
with open(H / "planted.jsonl", "w", encoding="utf-8") as out:
    for line in open(H / "items.jsonl", encoding="utf-8"):
        it = json.loads(line)
        if "letter" in it["marked"].values() or it["to"] - it["from"] < 3: continue
        wave = np.fromfile(H / it["clip"], dtype=np.float32)
        nums = list(range(it["from"], it["to"] + 1))
        toks = [qa.letters(t) for k, t in W[(it["surah"], it["ayah"])] if k in nums]
        lp = model.log_probs(wave)
        heard = qa.align(lp, toks)
        byword = {nums[h.word]: h for h in heard}
        middle = [w for w in nums[1:-1] if w in byword and w + 1 in byword and byword[w].confidence > 0.5]
        if not middle: continue
        w = random.choice(middle)
        a, b = byword[w].start * F, byword[w + 1].start * F
        cut = np.concatenate([wave[:a], wave[b:]]).astype(np.float32)
        trans = []
        for e in list(range(int(1.5 * SR), len(cut), int(0.6 * SR))) + [len(cut)]:
            trans.append(greedy(model.log_probs(cut[max(0, e - 6 * SR):e])))
        clip = "p" + it["clip"]
        cut.tofile(H / clip)
        out.write(json.dumps({**it, "clip": clip, "omitted": w, "transcripts": trans}, ensure_ascii=False) + "\n")
        n += 1
print("planted", n)
