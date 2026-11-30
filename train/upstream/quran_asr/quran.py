"""
The two texts used for labels and their word alignment.

everyayah.com numbers every recording by Hafs ayahs (SSSAAA.mp3), including the Warsh reciters.
Hafs recordings are labelled with the Hafs Uthmani text. For Warsh recordings the matching
stretch of the Warsh Uthmani text is cut out by aligning the two texts word by word (on a
consonant skeleton, so spelling and qira'at differences don't matter).
"""
import difflib
import json
import os
import urllib.request

from . import text

HAFS_URL = "https://cdn.jsdelivr.net/gh/fawazahmed0/quran-api@1/editions/ara-quranuthmanihaf.json"
BASMALA = "بسم الله الرحمن الرحيم"
ISTIADHA = "اعوذ بالله من الشيطان الرجيم"


def _skeleton(word):
    s = text.normalize_word(word)
    return s.replace("ا", "").replace("ء", "") or s


def load_hafs(data_dir):
    """{(sura, aya): words} of the Hafs Uthmani text (downloaded once)."""
    path = os.path.join(data_dir, "text", "hafs_uthmani.json")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        req = urllib.request.Request(HAFS_URL, headers={"User-Agent": "quran-asr-training"})
        with urllib.request.urlopen(req) as r, open(path, "wb") as f:
            f.write(r.read())
    data = json.load(open(path, encoding="utf-8"))["quran"]
    return {(v["chapter"], v["verse"]): v["text"].split() for v in data}


def ayah_counts(hafs):
    counts = {}
    for s, a in hafs:
        counts[s] = max(counts.get(s, 0), a)
    return counts


def load_warsh(path):
    """[(sura, aya, words)] from the app's Warsh text (assets/quran/ayas.txt)."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            sura, aya, _page, _juz, _hizb, words = line.rstrip("\n").split("|", 5)
            out.append((int(sura), int(aya), words.replace(" ", " ").split()))
    return out


def warsh_by_ayah(warsh):
    """{(sura, warsh_aya): Warsh text}, by the Warsh text's own ayah numbers."""
    return {(s, a): text.normalize(" ".join(w for w in ws if text.normalize_word(w))) for s, a, ws in warsh}


def warsh_for_hafs(hafs, warsh):
    """
    {(sura, hafs_aya): Warsh text} — the Warsh words recited in each Hafs-numbered recording.
    Each surah's Warsh words are split at the positions aligned with Hafs ayah starts, so the
    pieces cover the surah exactly once.
    """
    out = {}
    counts = ayah_counts(hafs)
    for sura in range(1, 115):
        w_words = [w for s, _a, ws in warsh if s == sura for w in ws if text.normalize_word(w)]
        h_words, h_starts = [], {}
        for aya in range(1, counts[sura] + 1):
            if sura != 1 or aya != 1:  # Hafs 1:1 is the basmala, not part of the Warsh text
                h_starts[aya] = len(h_words)
                h_words.extend(w for w in hafs[(sura, aya)] if text.normalize_word(w))
        ws = [_skeleton(w) for w in w_words]
        hs = [_skeleton(w) for w in h_words]
        # Map every Hafs word position to a Warsh word position.
        pos = [0] * (len(hs) + 1)
        sm = difflib.SequenceMatcher(None, hs, ws, autojunk=False)
        prev_h = prev_w = 0
        for blk in sm.get_matching_blocks():
            gap_h, gap_w = blk.a - prev_h, blk.b - prev_w
            for k in range(gap_h):
                pos[prev_h + k] = prev_w + (k * gap_w) // max(1, gap_h)
            for k in range(blk.size):
                pos[blk.a + k] = blk.b + k
            prev_h, prev_w = blk.a + blk.size, blk.b + blk.size
        pos[len(hs)] = len(ws)
        bounds = sorted(h_starts.items())
        for k, (aya, start) in enumerate(bounds):
            end = bounds[k + 1][1] if k + 1 < len(bounds) else len(hs)
            a, b = pos[start], pos[end] if end < len(hs) else len(ws)
            if k == 0:
                a = 0
            out[(sura, aya)] = text.normalize(" ".join(w_words[a:max(a, b)]))
    out[(1, 1)] = BASMALA
    return out


def hafs_label(hafs, sura, aya):
    return text.normalize(" ".join(hafs[(sura, aya)]))
