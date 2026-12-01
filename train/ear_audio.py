"""Job 4's training audio: job 2's augmentation, plus silence around the clip and a phone's sound
(DECISIONS.md section 5). Goes into the code tree as quran_asr/ear_audio.py; data.py calls
ear_audio.augment in place of audio.augment (PC-JOB.md step 2).

    pad      0 to pad_seconds of quiet before and after, at random: people press record and wait, and a
             model trained on tight clips learns to hear a sound in the silence. Added before the noise
             and the room, so the pause carries the same room and noise as the voice.
    eq       a phone or laptop microphone's colour: two to four random boosts and cuts (±8 dB).
    agc      a phone's automatic gain: loud parts pulled down, pauses pulled up (the noise swells in
             them), with a quick attack and a slow release.
    codec    the clip through a lossy codec, as calls, voice notes and videos do: Opus, AAC, MP3, AMR or
             8 kHz G.711 (phone line), at low bit rates. Needs ffmpeg; a codec it lacks is skipped.

Each is applied with its own probability from the config's augment section; leave a key out to switch
that step off. Labels never change: only the sound does.
"""
import functools
import subprocess

import numpy as np
from scipy import signal

from . import audio

SR = audio.SAMPLE_RATE

# (name, ffmpeg arguments, container written, container read, bit rates in kb/s, sample rate it runs at)
CODECS = {
    "opus": (["-c:a", "libopus", "-application", "voip"], "ogg", "ogg", [8, 12, 16, 24, 32], 16000),
    "aac": (["-c:a", "aac"], "adts", "aac", [24, 32, 48, 64], 16000),
    "mp3": (["-c:a", "libmp3lame"], "mp3", "mp3", [24, 32, 48, 64], 16000),
    "amr": (["-c:a", "libopencore_amrnb"], "amr", "amr", [7.95, 10.2, 12.2], 8000),
    "g711": (["-c:a", "pcm_mulaw"], "wav", "wav", [None], 8000),
}


@functools.lru_cache(maxsize=None)
def _encoders():
    try:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    except OSError:
        return frozenset()
    return frozenset(line.split()[1] for line in out.splitlines() if line.startswith(" A"))


def available_codecs(wanted):
    have = _encoders()
    return [c for c in wanted if CODECS[c][0][1] in have]


def pad_silence(wave, seconds, rng):
    """Quiet before and after, each side 0..seconds, with a faint hiss so it is never digital zero."""
    before, after = (int(rng.uniform(0, seconds) * SR) for _ in range(2))
    level = np.sqrt(np.mean(wave ** 2) + 1e-12) * 10 ** (rng.uniform(-70, -45) / 20)
    hiss = lambda n: (rng.standard_normal(n) * level).astype(np.float32)
    return np.concatenate([hiss(before), wave, hiss(after)])


def mic_colour(wave, rng):
    """Two to four peaking filters, 150 Hz to 6 kHz, ±8 dB: the uneven response of a small microphone."""
    for _ in range(int(rng.integers(2, 5))):
        f0 = float(np.exp(rng.uniform(np.log(150), np.log(6000))))
        gain = rng.uniform(-8, 8)
        q = rng.uniform(0.7, 3.0)
        a = 10 ** (gain / 40)
        w = 2 * np.pi * f0 / SR
        alpha = np.sin(w) / (2 * q)
        b = [1 + alpha * a, -2 * np.cos(w), 1 - alpha * a]
        den = [1 + alpha / a, -2 * np.cos(w), 1 - alpha / a]
        wave = signal.lfilter(b, den, wave)
    return wave.astype(np.float32)


def auto_gain(wave, rng):
    """A phone's automatic gain control: follow the level (fast attack, slow release) and push it toward
    a target, so speech is evened out and the noise in pauses rises, up to max_boost."""
    attack = np.exp(-1 / (rng.uniform(0.005, 0.02) * SR))
    release = np.exp(-1 / (rng.uniform(0.2, 1.0) * SR))
    max_boost = 10 ** (rng.uniform(10, 30) / 20)
    # The envelope on 10 ms blocks (cheap), then spread back over the samples.
    hop = SR // 100
    n = len(wave) // hop + 1
    blocks = np.sqrt(np.add.reduceat(np.pad(wave, (0, n * hop - len(wave))) ** 2, np.arange(0, n * hop, hop)) / hop)
    env = np.empty(n, np.float32)
    level = blocks[: max(1, n // 10)].mean() + 1e-6
    a_block, r_block = attack ** hop, release ** hop
    for k, x in enumerate(blocks):
        c = a_block if x > level else r_block
        level = c * level + (1 - c) * x
        env[k] = level
    target = np.sqrt(np.mean(wave ** 2)) + 1e-6
    gain = np.minimum(target / (env + 1e-6), max_boost)
    gain = np.interp(np.arange(len(wave)) / hop, np.arange(n), gain).astype(np.float32)
    out = wave * gain
    peak = np.max(np.abs(out)) + 1e-9
    return (out / peak * min(peak, 0.95) if peak > 0.95 else out).astype(np.float32)


def through_codec(wave, name, rng):
    args, fmt, demux, rates, sr = CODECS[name]
    rate = rates[int(rng.integers(len(rates)))]
    pcm = np.clip(wave, -1, 1)
    enc = ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-",
           "-ar", str(sr), *args, *(["-b:a", f"{rate}k"] if rate else []), "-f", fmt, "-"]
    coded = subprocess.run(enc, input=pcm.astype(np.float32).tobytes(), capture_output=True, check=True).stdout
    dec = ["ffmpeg", "-v", "error", "-f", demux, "-i", "-", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-"]
    out = np.frombuffer(subprocess.run(dec, input=coded, capture_output=True, check=True).stdout, np.float32)
    # AAC and MP3 put about 65 ms of priming silence first: find it (up to 200 ms) and drop it, so the
    # end of the last word is not cut off. Then keep the length.
    n = min(len(wave), 4 * SR)
    if n > SR // 5:
        cc = signal.correlate(out[: n + SR // 5], wave[:n], mode="valid", method="fft")
        out = out[int(np.argmax(cc)):]
    return np.pad(out, (0, max(0, len(wave) - len(out))))[: len(wave)].astype(np.float32)


def augment(wave, aug, rng):
    """pad -> job 2's room, band limit, noise and gain -> mic colour -> automatic gain -> codec."""
    if rng.random() < getattr(aug, "pad_prob", 0.0):
        wave = pad_silence(wave, getattr(aug, "pad_seconds", 1.5), rng)
    wave = audio.augment(wave, aug, rng)
    if rng.random() < getattr(aug, "eq_prob", 0.0):
        wave = mic_colour(wave, rng)
    if rng.random() < getattr(aug, "agc_prob", 0.0):
        wave = auto_gain(wave, rng)
    codecs = available_codecs(tuple(getattr(aug, "codecs", ())))
    if codecs and rng.random() < getattr(aug, "codec_prob", 0.0):
        try:
            wave = through_codec(wave, codecs[int(rng.integers(len(codecs)))], rng)
        except (subprocess.CalledProcessError, OSError) as err:
            # A codec failing on one clip leaves that clip uncoded rather than stopping training; say so.
            print(f"  codec failed, clip left uncoded: {err}", flush=True)
    peak = np.max(np.abs(wave)) + 1e-9
    return (wave / peak if peak > 1.0 else wave).astype(np.float32)
