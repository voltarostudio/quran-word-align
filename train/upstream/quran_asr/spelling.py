"""
Uthmani -> standard (imla'i) spelling of the model's words, for scoring against references in
standard spelling (the Quran-Lab leaderboard): السموت -> السماوات, الكتب -> الكتاب, ءامنوا -> امنوا,
يايها -> يا ايها. The model writes the Uthmani rasm it was trained on; a word it gets wrong is
left as it is (exact lookup, no correction), so this changes spelling only, never what was heard.

The table is built once from two editions of the same text (Tanzil Uthmani and Tanzil simple via
fawazahmed0/quran-api), aligned ayah by ayah, and cached in data/text/spelling.json.
"""
import collections
import json
import os
import urllib.request

from . import quran, text

SIMPLE_URL = "https://cdn.jsdelivr.net/gh/fawazahmed0/quran-api@1/editions/ara-quransimple.json"


def _load_simple(data_dir):
    path = os.path.join(data_dir, "text", "quransimple.json")
    if not os.path.exists(path):
        req = urllib.request.Request(SIMPLE_URL, headers={"User-Agent": "quran-asr-training"})
        with urllib.request.urlopen(req) as r, open(path, "wb") as f:
            f.write(r.read())
    data = json.load(open(path, encoding="utf-8"))["quran"]
    out = {}
    for v in data:
        words = text.normalize(v["text"]).split()
        if v["verse"] == 1 and v["chapter"] not in (1, 9) and words[:4] == quran.BASMALA.split():
            words = words[4:]  # this edition starts each surah's first ayah with the basmala
        out[(v["chapter"], v["verse"])] = words
    return out


def _align(u, s):
    """Pairs (uthmani word, standard words) covering both ayahs: 1-1, 1-2 or 2-1 steps, cheapest by skeleton."""
    def cost(a, b):
        a, b = text.skeleton(a.replace(" ", "")), text.skeleton(b.replace(" ", ""))
        return text.edit_distance(a, b) / max(1, len(a), len(b))

    inf = float("inf")
    best = [[inf] * (len(s) + 1) for _ in range(len(u) + 1)]
    back = {}
    best[0][0] = 0.0
    for i in range(len(u) + 1):
        for j in range(len(s) + 1):
            if best[i][j] == inf:
                continue
            for di, dj in ((1, 1), (1, 2), (2, 1)):
                if i + di <= len(u) and j + dj <= len(s):
                    c = best[i][j] + cost(" ".join(u[i:i + di]), " ".join(s[j:j + dj])) + 0.3 * (di + dj > 2)
                    if c < best[i + di][j + dj]:
                        best[i + di][j + dj], back[(i + di, j + dj)] = c, (i, j)
    if best[len(u)][len(s)] == inf:
        return []
    pairs, ij = [], (len(u), len(s))
    while ij != (0, 0):
        i0, j0 = back[ij]
        pairs.append((" ".join(u[i0:ij[0]]), " ".join(s[j0:ij[1]])))
        ij = (i0, j0)
    return pairs[::-1]


def table(data_dir):
    """{uthmani word: standard spelling} (only the words whose spelling differs)."""
    path = os.path.join(data_dir, "text", "spelling.json")
    if os.path.exists(path):
        return json.load(open(path, encoding="utf-8"))
    hafs, simple = quran.load_hafs(data_dir), _load_simple(data_dir)
    seen = collections.defaultdict(collections.Counter)
    for key in hafs:
        u, s = quran.hafs_label(hafs, *key).split(), simple[key]
        for a, b in (zip(u, s) if len(u) == len(s) else _align(u, s)):
            if " " not in a:  # 2-1 steps (two Uthmani words, one standard) are left alone
                seen[a][b] += 1
    out = {a: c.most_common(1)[0][0] for a, c in seen.items() if c.most_common(1)[0][0] != a}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=0)
    return out


def to_standard(words, table):
    return " ".join(table.get(w, w) for w in words.split())
