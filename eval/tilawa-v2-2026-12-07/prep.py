"""Prepare Iqra'Eval clips for a word-level head-to-head: Tilawa v2 vs Midad's follower (quran-asr-tiny + RecitationTracker).

Writes clips/<id>.f32 (16 kHz mono float32) and items.jsonl with, per utterance:
  place (surah, ayah, from/to word, qa numbering), the words the experts marked (letter-level or haraka-only),
  and Midad's transcripts (greedy tiny on the last 6 s, every 0.6 s from 1.5 s on, as RecitationFollower does).
"""
import csv, json, sys, tempfile
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, "/Users/baseljabare/ Coding/quran-word-align/dataset")
import quran_word_align.align as qa

IQ = Path.home() / "quran-word-align-v3/iqraeval"
OUT = Path(__file__).parent
(OUT / "clips").mkdir(exist_ok=True)
sys.path.insert(0, str(IQ))
from letters import PH, DROP, greedy  # noqa: E402

VOWELS = set("aiuAIU")
WORDS = qa.mushaf_words("hafs")
model = qa.Model()


def cons(tok):
    c = PH.get(tok[0]) if tok[0] not in VOWELS else None
    return c if c and tok.rstrip(tok[0]) == "" else None


def word_cons(text):
    return "".join(c for c in (qa.VOCAB[i] for i in qa.letters(text)) if c not in DROP)


def phoneme_words(ref, words):
    """Word index (0-based within `words`) of each reference phoneme, by aligning consonants."""
    wc = [word_cons(t) for t in words]
    flat, owner = "", []
    for k, s in enumerate(wc):
        flat += s; owner += [k] * len(s)
    rc = [(i, cons(t)) for i, t in enumerate(ref) if cons(t)]
    rs = "".join(c for _, c in rc)
    at = {}
    for a, b, n in SequenceMatcher(None, rs, flat, autojunk=False).get_matching_blocks():
        for d in range(n):
            at[rc[a + d][0]] = owner[b + d]
    out, cur = [], 0
    for i in range(len(ref)):
        if i in at: cur = at[i]
        out.append(cur)
    # phonemes before the first matched consonant belong to the first matched word
    first = next((out[i] for i in range(len(ref)) if i in at), 0)
    for i in range(len(ref)):
        if i in at: break
        out[i] = first
    return out


def marked(ref, mis, own):
    """Words the experts marked: word -> 'letter' if a consonant changed there, else 'haraka'."""
    res = {}
    for op, i1, i2, j1, j2 in SequenceMatcher(None, ref, mis, autojunk=False).get_opcodes():
        if op == "equal": continue
        a, b = ref[i1:i2], mis[j1:j2]
        # stopping on the last word (a final vowel dropped) is right in recitation
        if op == "delete" and i2 == len(ref) and all(t[0] in VOWELS for t in a): continue
        ws = {own[i] for i in range(i1, i2)} if i2 > i1 else {own[max(0, i1 - 1)]}
        kind = "letter" if any(cons(t) for t in a + b) else "haraka"
        for w in ws:
            if res.get(w) != "letter": res[w] = kind
    return res


def rows():
    gt = {r["ID"]: r for r in csv.DictReader(open(IQ / "gated/test-gt/labels_test.csv", encoding="utf-8"))}
    for r in pq.read_table(IQ / "quranmb-v2/test.parquet").to_pylist():
        g = gt[r["ID"]]
        yield "QuranMB.v2", r["ID"], r["audio"], g["Reference_phn"], g["Annotation_phn"]
    for r in pq.read_table(IQ / "gated/extra-is26/data/train-00000-of-00001.parquet").to_pylist():
        yield "Extra IS26", r["id"], r["audio"], r["phoneme_ref"], r["phoneme_mis"]


places = {(r["set"], r["id"]): r for r in csv.DictReader(open(IQ / "places.csv", encoding="utf-8"))}
SR = qa.SAMPLE_RATE
n_out = 0
with open(OUT / "items.jsonl", "w", encoding="utf-8") as f, tempfile.TemporaryDirectory() as tmp:
    for n, (set_, id_, audio, ref, mis) in enumerate(rows()):
        p = places.get((set_, id_))
        if not p or float(p["match"]) < 0.9: continue
        s, a, w0, w1 = int(p["surah"]), int(p["ayah"]), int(p["from_word"]), int(p["to_word"])
        src = Path(tmp) / ("a" + Path(audio.get("path") or "x.wav").suffix)
        src.write_bytes(audio["bytes"])
        wave = qa.decode(src).astype(np.float32)
        if len(wave) < SR // 2: continue
        words = [t for k, t in WORDS[(s, a)] if w0 <= k <= w1]
        R, M = ref.split(), mis.split()
        own = phoneme_words(R, words)
        mk = {str(w0 + w): k for w, k in marked(R, M, own).items()}
        trans = []
        t = int(1.5 * SR)
        ends = list(range(t, len(wave), int(0.6 * SR))) + [len(wave)]
        for e in ends:
            trans.append(greedy(model.log_probs(wave[max(0, e - 6 * SR):e])))
        safe = id_.replace("/", "_")
        wave.tofile(OUT / "clips" / f"{set_.split()[0]}_{safe}.f32")
        f.write(json.dumps({"set": set_, "id": id_, "clip": f"clips/{set_.split()[0]}_{safe}.f32", "surah": s, "ayah": a,
                            "from": w0, "to": w1, "marked": mk, "transcripts": trans,
                            "text": " ".join(t for _, t in WORDS[(s, a)])}, ensure_ascii=False) + "\n")
        n_out += 1
        if n % 300 == 0: print(n, flush=True)
print("items", n_out)
