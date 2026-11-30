"""
Iqra'Eval (IqraEval/Iqra_train on Hugging Face): sentences read aloud by ordinary people.

The corpus mixes Quranic text with everyday Arabic and poetry. Only sentences whose letters follow
a run of the Quran's text are kept, and they are labelled with that Quran text in our spelling
(Uthmani rasm), so they agree with the rest of the training data: the readers' modern spelling
(السماوات, الصلاة) differs from the Uthmani rasm (السموت, الصلوه).
"""
import bisect

from . import text

REPO = "IqraEval/Iqra_train"
SHARDS = ([("train", f"data/train-{k:05d}-of-00029.parquet") for k in range(29)]
          + [("dev", "data/dev-00000-of-00001.parquet")])


def _skeleton(s):
    """Letters only, without alif and hamza: the spellings differ mostly in those."""
    return "".join(c for c in s if c not in " اء")


class QuranMatcher:
    """Finds where a sentence's text runs in the Quran (allowing a few spelling differences)."""

    def __init__(self, hafs):
        self.words = []  # (sura, aya, normalized word)
        chars, owner = [], []  # skeleton letters of the whole Quran and the word each belongs to
        for sura, aya in sorted(hafs):
            for w in hafs[(sura, aya)]:
                n = text.normalize_word(w)
                if not n:
                    continue
                for c in _skeleton(n):
                    chars.append(c)
                    owner.append(len(self.words))
                self.words.append((sura, aya, n))
        self.chars = "".join(chars)
        self.owner = owner
        # Where each ayah starts (word index), to report the first ayah of a match.
        self.starts = [i for i, w in enumerate(self.words) if i == 0 or w[:2] != self.words[i - 1][:2]]

    def match(self, sentence, min_words=3, min_letters=10):
        """(sura, aya, label) if the sentence is Quran text, else None."""
        norm = text.normalize(sentence)
        target = _skeleton(norm)
        if len(norm.split()) < min_words or len(target) < min_letters:
            return None
        n = len(target)
        allowed = 1 + n // 12
        best = None
        # Anchor on a few 8-letter pieces of the sentence, so one spelling difference can't hide it.
        for offset in sorted({0, n // 3, max(0, n - 8)}):
            piece = target[offset: offset + 8]
            start, seen = 0, 0
            while seen < 60:
                pos = self.chars.find(piece, start)
                if pos < 0:
                    break
                start, seen = pos + 1, seen + 1
                begin = max(0, pos - offset)
                for length in (n - 1, n, n + 1, n + 2):
                    d = text.edit_distance(target, self.chars[begin: begin + length])
                    if d <= allowed and (best is None or d < best[0]):
                        best = (d, begin, begin + length)
            if best and best[0] == 0:
                break
        if best is None:
            return None
        first, last = self.owner[best[1]], self.owner[best[2] - 1]
        words = self.words[first: last + 1]
        return words[0][0], words[0][1], " ".join(w[2] for w in words)
