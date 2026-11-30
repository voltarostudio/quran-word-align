"""Audio loading and augmentation that makes studio recitations sound like a phone in a room."""
import contextlib
import math
import os
import sys
import threading

import numpy as np
import soundfile as sf
import soxr
from scipy import signal

SAMPLE_RATE = 16000

_quiet_lock = threading.Lock()
_quiet_depth = 0
_saved_stderr = None


@contextlib.contextmanager
def quiet_decoder():
    """Hides the MP3 decoder's C-level chatter, which goes straight to the process's stderr: many
    everyayah files start with an empty ID3 tag ("ID3v2: unrealistic small tag lengh 0") and a few
    damaged ones print resync notes. Harmless, but thousands of lines would bury the progress."""
    global _quiet_depth, _saved_stderr
    with _quiet_lock:
        if _quiet_depth == 0:
            try:
                sys.stderr.flush()
                devnull = os.open(os.devnull, os.O_WRONLY)
                _saved_stderr = os.dup(2)
                os.dup2(devnull, 2)
                os.close(devnull)
            except OSError:
                _saved_stderr = None  # no console stderr (e.g. pythonw): nothing to hide
        _quiet_depth += 1
    try:
        yield
    finally:
        with _quiet_lock:
            _quiet_depth -= 1
            if _quiet_depth == 0 and _saved_stderr is not None:
                os.dup2(_saved_stderr, 2)
                os.close(_saved_stderr)
                _saved_stderr = None


def decoded_seconds(path):
    """The true length, by decoding the whole file. MP3 headers can't be trusted: some everyayah
    folders (variable bitrate without a length header) claim twice their real duration, and a few
    files are cut short and fail partway (that raises here)."""
    with quiet_decoder(), sf.SoundFile(path) as f:
        frames = 0
        while True:  # not f.blocks(): it trusts the header's length and pads past the real end
            n = len(f.read(1 << 16, dtype="int16"))
            if not n:
                return frames / f.samplerate
            frames += n


def to_mono(wave):
    """[samples, channels] -> mono. Some everyayah files (most of Al-Juhaynee's) have one channel
    phase-inverted: averaging the two cancels the voice and leaves noise, so such channels are
    subtracted instead."""
    if wave.shape[1] == 1:
        return wave[:, 0]
    left, right = wave[:, 0], wave[:, 1]
    if float(np.dot(left, right)) < 0:
        return (left - right) / 2
    return wave.mean(axis=1)


def load(path, speed=1.0, max_seconds=None):
    """Mono float32 at 16 kHz; speed != 1 changes tempo and pitch together (speed perturbation).
    max_seconds decodes only the beginning of the file."""
    with quiet_decoder(), sf.SoundFile(path) as f:
        sr = f.samplerate
        wave = f.read(-1 if max_seconds is None else int(max_seconds * sr), dtype="float32", always_2d=True)
    wave = to_mono(wave)
    target = SAMPLE_RATE / speed
    if abs(sr - target) > 1e-3:
        wave = soxr.resample(wave, sr, target, quality="HQ")
    return np.ascontiguousarray(wave, dtype=np.float32)


_NOISE_LEN = 1 << 18  # ~16 s, looped: noise cost no longer grows with the clip


def _colored_noise(n, rng):
    """White, pink or brown noise (room hum, fans, street)."""
    kind = rng.choice(["white", "pink", "brown"])
    white = rng.standard_normal(_NOISE_LEN).astype(np.float32)
    if kind == "white":
        base = white
    else:
        spectrum = np.fft.rfft(white)
        f = np.arange(len(spectrum), dtype=np.float32)
        f[0] = 1.0
        spectrum /= np.sqrt(f) if kind == "pink" else f
        base = np.fft.irfft(spectrum, _NOISE_LEN).astype(np.float32)
    start = int(rng.integers(0, _NOISE_LEN))
    return np.resize(np.roll(base, -start), n)


def _room_impulse(rt60, rng):
    """Synthetic room response: direct sound plus exponentially decaying diffuse tail."""
    length = int(SAMPLE_RATE * min(1.2, rt60 * 1.2))
    t = np.arange(length) / SAMPLE_RATE
    tail = rng.standard_normal(length).astype(np.float32) * np.exp(-6.9 * t / rt60).astype(np.float32)
    tail[: int(0.003 * SAMPLE_RATE)] = 0
    ir = tail * 0.25
    ir[0] = 1.0
    return ir / np.sqrt(np.sum(ir ** 2))


def _lowpass(wave, cutoff, rng):
    """Phone-like band limit (Butterworth), sometimes also cutting the low end like small mics."""
    wave = signal.sosfilt(signal.butter(8, cutoff, "low", fs=SAMPLE_RATE, output="sos"), wave)
    if rng.random() < 0.5:
        wave = signal.sosfilt(signal.butter(2, rng.uniform(80, 250), "high", fs=SAMPLE_RATE, output="sos"), wave)
    return wave.astype(np.float32)


def augment(wave, aug, rng):
    """Applies the configured random degradations; returns float32 in [-1, 1]."""
    if rng.random() < aug.reverb_prob:
        ir = _room_impulse(rng.uniform(*aug.reverb_rt60), rng)
        wave = signal.oaconvolve(wave, ir)[: len(wave)].astype(np.float32)  # overlap-add: fast for long clips
    if rng.random() < aug.lowpass_prob:
        wave = _lowpass(wave, rng.uniform(*aug.lowpass_hz), rng)
    if rng.random() < aug.noise_prob:
        noise = _colored_noise(len(wave), rng)
        snr = rng.uniform(*aug.noise_snr_db)
        p_signal = np.mean(wave ** 2) + 1e-9
        p_noise = np.mean(noise ** 2) + 1e-9
        wave = wave + noise * math.sqrt(p_signal / (p_noise * 10 ** (snr / 10)))
    gain = 10 ** (rng.uniform(*aug.gain_db) / 20)
    wave = wave * gain
    peak = np.max(np.abs(wave)) + 1e-9
    if peak > 1.0:  # clip a little sometimes (cheap phone AGC), otherwise just normalize
        wave = np.clip(wave, -1, 1) if rng.random() < 0.3 else wave / peak
    return wave.astype(np.float32)


def time_stretch(wave, rate):
    """
    Faster (rate > 1) or slower recitation at the same pitch (WSOLA). The audio is cut into 40 ms
    windows that are overlap-added at a new spacing; each window is shifted by up to ±10 ms so it
    lines up with the previous one, which keeps voiced sounds smooth instead of warbling.
    """
    n, hop_out, tol = 640, 320, 160  # 40 ms windows, 20 ms output hop, ±10 ms search (16 kHz)
    if abs(rate - 1.0) < 0.02 or len(wave) < 4 * n:
        return wave
    hop_in = hop_out * rate
    frames = int((len(wave) - n) / hop_in) + 1
    padded = np.pad(wave, (tol, n + 2 * tol)).astype(np.float32)
    window = np.hanning(n).astype(np.float32)
    out = np.zeros(frames * hop_out + n, np.float32)
    weight = np.zeros_like(out)
    prev = None
    for k in range(frames):
        target = int(k * hop_in) + tol
        if prev is None:
            pos = target
        else:
            # Where the previous window would naturally continue, matched within ±tol of the target
            # (on every 4th sample: 16x cheaper and still 0.25 ms precise).
            ref = padded[prev + hop_out: prev + hop_out + n: 4]
            seg = padded[target - tol: target + tol + n: 4]
            pos = target - tol + 4 * int(np.argmax(np.correlate(seg, ref, mode="valid")))
        out[k * hop_out: k * hop_out + n] += padded[pos: pos + n] * window
        weight[k * hop_out: k * hop_out + n] += window
        prev = pos
    return (out / np.maximum(weight, 1e-3))[: int(len(wave) / rate)]


def pick_tempo(aug, rng, duration, letters):
    """A pitch-preserving tempo for this clip (1.0 = unchanged): log-uniform in tempo_range, capped
    so the result stays under max_letters_per_second (the model reads at most ~19 letters/s)."""
    if rng.random() >= getattr(aug, "tempo_prob", 0.0):
        return 1.0
    low, high = aug.tempo_range
    rate = math.exp(rng.uniform(math.log(low), math.log(high)))
    cap = getattr(aug, "max_letters_per_second", 12.0) * duration / max(1, letters)
    return min(rate, max(1.0, cap))


def rng_for(seed):
    return np.random.default_rng(seed)


def pick_speed(aug, rng):
    return rng.choice(aug.speeds) if rng.random() < aug.speed_prob else 1.0

