"""Midad's follower with job 5's ear in place of quran-asr-tiny: the same transcripts schedule, on the planted
omissions and on the clean utterances. Writes j5-planted.jsonl and j5-clean.jsonl (items with new transcripts)."""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/Users/baseljabare/ Coding/quran-word-align")
import quran_word_align.align as qa
qa.model_path = lambda: Path.home() / "quran-word-align-v3/from-pc/job5-ear/model.int8.onnx"
sys.path.insert(0, str(Path.home() / "quran-word-align-v3/iqraeval"))
from letters import greedy  # noqa: E402

H = Path(__file__).parent
SR = qa.SAMPLE_RATE
model = qa.Model()


def redo(src, dst, keep):
    with open(H / dst, "w", encoding="utf-8") as out:
        for line in open(H / src, encoding="utf-8"):
            it = json.loads(line)
            if not keep(it): continue
            wave = np.fromfile(H / it["clip"], dtype=np.float32)
            it["transcripts"] = [greedy(model.log_probs(wave[max(0, e - 6 * SR):e]))
                                 for e in list(range(int(1.5 * SR), len(wave), int(0.6 * SR))) + [len(wave)]]
            out.write(json.dumps(it, ensure_ascii=False) + "\n")


redo("planted.jsonl", "j5-planted.jsonl", lambda it: True)
redo("items.jsonl", "j5-clean.jsonl", lambda it: not it["marked"])
print("done")
