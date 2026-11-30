"""
Labels are Arabic letters without harakat (a closed set of 29 letters plus a word separator).

Both the Hafs and the Warsh texts are Uthmani rasm, so the same word is spelled the same way in
both riwayat; harakat, Quranic marks, small letters, tatweel and ayah numbers are removed and
letter variants folded (alif forms -> ا, ى/ئ -> ي, ؤ -> و, ة -> ه).
"""

BLANK = "<blk>"
WORD = "▁"  # word separator token (sherpa-onnx shows it as a space)
LETTERS = "ءابتثجحخدذرزسشصضطظعغفقكلمنهوي"
VOCAB = [BLANK] + list(LETTERS) + [WORD]
TOKEN_ID = {t: i for i, t in enumerate(VOCAB)}

_FOLD = {
    "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ٲ": "ا", "ٳ": "ا",
    "ى": "ي", "ئ": "ي", "ے": "ي", "ی": "ي",
    "ؤ": "و",
    "ة": "ه",
    "ک": "ك",
}


def _is_mark(c):
    o = ord(c)
    return (0x064B <= o <= 0x065F or o == 0x0670 or 0x06D6 <= o <= 0x06ED or o in (0x0640, 0x200F, 0x06DE)
            or 0x0660 <= o <= 0x0669 or c.isdigit())


def normalize_word(word):
    out = []
    for c in word:
        if _is_mark(c):
            continue
        c = _FOLD.get(c, c)
        if c in TOKEN_ID and c != WORD:
            out.append(c)
    return "".join(out)


def normalize(text):
    """
    Letters-only form of a text: words of LETTERS separated by single spaces. A lone alif or ya
    is rejoined to the word before it: the Uthmani source text puts a space after an open tanween
    (U+08F0) in ~1700 ayahs ("هُدࣰ ى"), and no Quran word is a lone alif or ya.
    """
    out = []
    for w in text.replace(" ", " ").split():
        w = normalize_word(w)
        if w in ("ا", "ي") and out:  # a tanween alif/ya the source split off its word
            out[-1] += w
        elif w:
            out.append(w)
    return " ".join(out)


def encode(text):
    """Token ids for a normalized text."""
    return [TOKEN_ID[WORD] if c == " " else TOKEN_ID[c] for c in text]


def decode(ids):
    return "".join(" " if VOCAB[i] == WORD else VOCAB[i] for i in ids).strip()


def write_tokens(path):
    """tokens.txt in sherpa-onnx format ("<symbol> <id>" per line, blank first)."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for i, t in enumerate(VOCAB):
            f.write(f"{t} {i}\n")


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[-1]


def skeleton(text):
    """Without alif and hamza: what the app's tracker compares (spelling conventions differ there)."""
    return text.replace("ا", "").replace("ء", "")


def error_counts(hyp, ref):
    """(letter edits, ref letters, word edits, ref words, skeleton edits, ref skeleton letters)."""
    hc, rc = hyp.replace(" ", ""), ref.replace(" ", "")
    hw, rw = hyp.split(), ref.split()
    hs, rs = skeleton(hc), skeleton(rc)
    return edit_distance(hc, rc), len(rc), edit_distance(hw, rw), len(rw), edit_distance(hs, rs), len(rs)
