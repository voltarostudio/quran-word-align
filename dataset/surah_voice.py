"""Whose voice reads each surah's file: mp3quran completes some recitations with a surah by another
reciter, where the reciter has no recording of it, under the reciter's name.

    python dataset/surah_voice.py PLACES.json ALIGNED AUDIO SPEAKER.onnx OUT.json

PLACES.json: what dataset/basmala.py wrote (each file's first word); ALIGNED, AUDIO and SPEAKER.onnx as
for dataset/voice.py. OUT.json: {read id: {surah: {"start", "middle", "like", "like_read"}}}, only for
files whose voice is unlike the reciter's at their start (START_UNLIKE).
- start: the voice of SURAH_SECONDS from the surah's first word, against the mean of the reciter's other
  files the same way;
- middle: the same for SURAH_SECONDS from the middle of the file (a file can open with another clip);
- like, like_read: the reciter whose voice the middle is most like, and how much.
dataset/build.py decides from these (own_voice()).
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from quran_word_align.align import SAMPLE_RATE, decode
from voice import SURAH_SECONDS, Voices, cut, surah_voice_from

START_UNLIKE = 0.40      # a file's start this unlike the reciter's other files is looked at again


def duration(mp3: Path) -> float:
    import subprocess
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(mp3)],
                         capture_output=True, text=True).stdout
    return float(out or 0)


def read_starts(job):
    """The voice at the start of each of a read's files, and, for files unlike the rest, in the middle."""
    read, places, aligned, audio, speaker = job
    voices, folder = Voices(speaker), audio / f"mp3quran-{read}"
    starts = {}
    for surah, row in places["openings"].items():
        mp3, first = folder / f"{int(surah):03d}.mp3", row.get("first_word_ms")
        if first is None or not mp3.exists():
            continue
        own = surah_voice_from(aligned / read / f"{int(surah):03d}.json", first)
        e = voices(cut(decode(mp3, own / 1000 + SURAH_SECONDS), own, own + SURAH_SECONDS * 1000))
        if e is not None:
            starts[surah] = e
    if len(starts) < 5:
        return read, None, {}
    total = np.sum(list(starts.values()), 0)
    looked = {}
    for s, e in starts.items():
        rest = (total - e) / np.linalg.norm(total - e)
        sim = float(e @ rest)
        if sim < START_UNLIKE:
            mp3 = folder / f"{int(s):03d}.mp3"
            half = duration(mp3) / 2
            wave = decode(mp3, half + SURAH_SECONDS)
            a = int(half * SAMPLE_RATE)
            looked[s] = {"start": round(sim, 3), "middle_voice": voices(wave[a:a + int(SURAH_SECONDS * SAMPLE_RATE)]),
                         "rest": rest}
    return read, total / np.linalg.norm(total), looked


def main() -> None:
    places_path, aligned, audio, speaker, out = sys.argv[1:6]
    places = json.loads(Path(places_path).read_text())
    aligned, audio = Path(aligned), Path(audio)
    jobs = [(r, places[r], aligned, audio, speaker) for r in places if (aligned / r).is_dir()]
    means, looked = {}, {}
    with Pool(6) as pool:
        for read, mean, files in pool.imap_unordered(read_starts, jobs):
            if mean is not None:
                means[read], looked[read] = mean, files
            print(read, len(files), "looked at again", flush=True)
    result = {}
    for read, files in looked.items():
        for s, f in files.items():
            e = f["middle_voice"]
            if e is None:
                continue
            others = sorted(((float(e @ m), k) for k, m in means.items() if k != read), reverse=True)
            result.setdefault(read, {})[s] = {"start": f["start"], "middle": round(float(e @ f["rest"]), 3),
                                              "like": round(others[0][0], 3), "like_read": others[0][1]}
    Path(out).write_text(json.dumps(result, indent=1))
    for read, files in sorted(result.items(), key=lambda kv: int(kv[0])):
        for s, f in files.items():
            print(read, s, f)


if __name__ == "__main__":
    main()
