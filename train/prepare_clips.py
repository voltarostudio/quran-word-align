"""Cut the clips in train/manifest.py's list from the mp3quran recordings, and write the training code's
manifests (upstream/quran_asr: one JSON line a clip).

    python train/prepare_clips.py MANIFEST.csv AUDIO OUT [--only N] [--workers 6]

MANIFEST.csv: what manifest.py wrote. AUDIO: a folder of mp3quran-<read id>/<surah>.mp3. OUT: clips/ (16 kHz
mono FLAC, <reciter>/<surah><ayah>.flac) and manifests/ear/{train,valid,test,measured}.jsonl + tokens.txt.
--only N: the first N surah files of each split, for a quick check. A clip already cut is not cut again.
"""
import argparse
import csv
import json
import os
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import soundfile as sf
import soxr

sys.path.insert(0, str(Path(__file__).parent / "upstream"))
from quran_asr import audio, text  # noqa: E402

PAD = 0.1                # seconds kept either side of the ayah: our ayah starts are where the voice begins
MIN_S, MAX_S = 0.8, 450.0
VALID_FRACTION = 0.005
SEED = 1447


def ffmpeg_cut(mp3, start, seconds):
    """The same cut through ffmpeg, for the few mp3s libsndfile cannot open or seek in."""
    import subprocess
    import numpy as np
    out = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{seconds:.3f}", "-i", mp3,
                          "-f", "f32le", "-ac", "1", "-ar", str(audio.SAMPLE_RATE), "-"], capture_output=True, check=True)
    return np.frombuffer(out.stdout, dtype=np.float32)


def cut_one(job):
    """Seek to each ayah of one surah file and write its clip; return (row, path, seconds) for each."""
    mp3, out_dir, rows = job
    os.makedirs(out_dir, exist_ok=True)
    todo = []
    for r in rows:
        p = os.path.join(out_dir, f"{int(r['surah']):03d}{int(r['ayah']):03d}.flac")
        start = max(0.0, int(r["start_ms"]) / 1000 - PAD)
        todo.append((r, p, start, int(r["end_ms"]) / 1000 + PAD - start))
    try:
        with audio.quiet_decoder(), sf.SoundFile(mp3) as f:
            sr = f.samplerate
            for r, p, start, seconds in todo:
                if os.path.exists(p):
                    continue
                f.seek(int(start * sr))
                wave = f.read(int(seconds * sr), dtype="float32", always_2d=True)
                if len(wave) == 0:
                    continue
                wave = audio.to_mono(wave)
                if sr != audio.SAMPLE_RATE:
                    wave = soxr.resample(wave, sr, audio.SAMPLE_RATE, quality="HQ")
                sf.write(p, wave, audio.SAMPLE_RATE)
    except Exception as err:  # noqa: BLE001 (libsndfile raises a bare internal error on some files)
        print(f"  {mp3}: {type(err).__name__}, cut with ffmpeg", flush=True)
        for r, p, start, seconds in todo:
            if not os.path.exists(p):
                wave = ffmpeg_cut(mp3, start, seconds)
                if len(wave):
                    sf.write(p, wave, audio.SAMPLE_RATE)
    return [(r, p, sf.info(p).duration) for r, p, *_ in todo if os.path.exists(p)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("audio")
    ap.add_argument("out")
    ap.add_argument("--only", type=int)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    by_file = defaultdict(list)
    for r in csv.DictReader(open(a.manifest, encoding="utf-8")):
        if r["split"] != "unused":
            by_file[(r["split"], r["reciter"], r["read_id"], int(r["surah"]))].append(r)
    keys = sorted(by_file)
    if a.only:
        per_split = defaultdict(int)
        keep = []
        for k in keys:
            if per_split[k[0]] < a.only:
                per_split[k[0]] += 1
                keep.append(k)
        keys = keep
    jobs, missing = [], 0
    for split, reciter, read_id, surah in keys:
        mp3 = os.path.join(a.audio, f"mp3quran-{read_id}", f"{surah:03d}.mp3")
        if not os.path.exists(mp3):
            missing += 1
            continue
        jobs.append((mp3, os.path.join(a.out, "clips", reciter), by_file[(split, reciter, read_id, surah)]))
    print(f"{len(jobs)} surah files to cut ({missing} missing from {a.audio})", flush=True)

    rnd = random.Random(SEED)
    out = defaultdict(list)
    dropped = 0
    with ProcessPoolExecutor(a.workers) as pool:
        for k, done in enumerate(pool.map(cut_one, jobs, chunksize=1), 1):
            for r, p, d in done:
                if not MIN_S <= d <= MAX_S:
                    dropped += 1
                    continue
                split = r["split"]
                if split == "train" and rnd.random() < VALID_FRACTION:
                    split = "valid"
                out[split].append({"path": os.path.abspath(p), "text": r["text"], "duration": round(d, 3),
                                   "riwaya": r["riwayah"], "reciter": r["reciter"], "source": "mp3quran",
                                   "sura": int(r["surah"]), "aya": int(r["ayah"])})
            if k % 200 == 0:
                print(f"  {k}/{len(jobs)} files", flush=True)
    mdir = os.path.join(a.out, "manifests", "ear")
    os.makedirs(mdir, exist_ok=True)
    for split in ("train", "valid", "test", "measured"):
        with open(os.path.join(mdir, f"{split}.jsonl"), "w", encoding="utf-8", newline="\n") as f:
            for e in out[split]:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        print(f"{split}: {len(out[split])} clips, {sum(e['duration'] for e in out[split]) / 3600:.1f} h")
    text.write_tokens(os.path.join(mdir, "tokens.txt"))
    print(f"dropped (under {MIN_S} s or over {MAX_S} s): {dropped}")


if __name__ == "__main__":
    main()
