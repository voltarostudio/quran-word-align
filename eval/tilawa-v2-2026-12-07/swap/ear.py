"""quran-ear transcripts on Midad's schedule (last 6 s every 0.6 s from 1.5 s on), as job5m.py."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/Users/baseljabare/ Coding/quran-word-align")
import quran_word_align.align as qa
qa.model_path = lambda: Path.home() / "quran-word-align-v3/from-pc/job5-ear/model.int8.onnx"
sys.path.insert(0, str(Path.home() / "quran-word-align-v3/iqraeval"))
from letters import greedy
H = Path(__file__).parent; SR = qa.SAMPLE_RATE; model = qa.Model()
with open(H / "ear.jsonl", "w") as out:
    for line in open(H / "sample.jsonl"):
        it = json.loads(line); wave = np.fromfile(H / it["clip"], dtype=np.float32)
        it["transcripts"] = [greedy(model.log_probs(wave[max(0, e - 6 * SR):e]))
                             for e in list(range(int(1.5 * SR), len(wave), int(0.6 * SR))) + [len(wave)]]
        out.write(json.dumps(it, ensure_ascii=False) + "\n")
print("done")
