"""The faults found on 2026-12-29 in published timings, made again on a good surah: each must be told."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "dataset"))
from check_surah import problems
from quran_word_align.align import mushaf_words


def surah(s=94):
    t, out = 0, {}
    for (n, a), ws in sorted(mushaf_words("hafs").items()):
        if n == s:
            out[str(a)] = [[w, (t := t + 500), t + 500, 0.9] for w, _ in ws]
    return out, t / 1000 + 1


def test_a_whole_surah_passes():
    d, sec = surah()
    assert problems(d, 94, "hafs", sec)[0] == []


def test_a_cut_recording_is_told():
    d, sec = surah()
    del d["8"]
    assert "94:8 lacks" in problems(d, 94, "hafs", sec)[0][0]


def test_a_tail_that_is_not_the_surah_is_told():
    d, sec = surah()
    d["8"] += [[w[0], w[1] + k * 5000, w[2] + k * 5000, 0.1] for k in range(1, 30) for w in d["8"]]
    assert any("repeats" in p for p in problems(d, 94, "hafs", sec + 200)[0])
    assert any("hardly heard" in p for p in problems(d, 94, "hafs", sec + 200)[0])


def test_times_past_the_recording_are_told():
    d, sec = surah()
    assert problems(d, 94, "hafs", sec / 2)[0]


def test_ayahs_read_again_pressed_into_one_are_told():
    d, sec = surah()
    t = d["8"][-1][2]
    d["8"] += [[w[0], t + (k * 3 + i) * 500, t + (k * 3 + i + 1) * 500, 0.2] for k in range(7) for i, w in enumerate(d["8"])]
    assert any("rejoin" in p for p in problems(d, 94, "hafs", sec + 60)[0])


def test_two_ayahs_at_one_moment_are_told_and_put_right():
    """The reciter reads 3, 4, then 3 and 4 again; 4's own window took the second 3 for more of itself."""
    from mend import choose, seconds
    d, _ = surah()
    good = {a: [list(w) for w in ws] for a, ws in d.items()}
    n3, n4 = len(d["3"]), len(d["4"])
    shift = (n3 + n4) * 500
    for a in "5678":
        for w in good[a]:
            w[1] += shift; w[2] += shift
    for a in "34":
        good[a] += [[k, s + shift, e + shift, c] for k, s, e, c in good[a]]
    bad = {a: [list(w) for w in ws] for a, ws in good.items()}
    t = good["4"][n4 - 1][2]
    bad["4"][n4:n4] = [[1, t, t + 700, 0.2], [2, t + 700, t + n3 * 500, 0.1]]
    assert seconds(bad) >= 1
    assert any("same moment" in p for p in problems(bad, 94, "hafs", 1000)[0])
    mended, lost = choose(bad)
    assert mended == good and lost == []
