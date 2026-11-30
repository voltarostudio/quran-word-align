"""
80-bin log-mel filterbank, bit-for-bit the Kaldi recipe that sherpa-onnx computes on the phone
for Zipformer-CTC models (kaldi-native-fbank defaults): 25 ms povey window, 10 ms shift,
DC removal, pre-emphasis 0.97, 512-point FFT power spectrum, mel bins from 20 Hz to 7600 Hz,
log floored at float epsilon, no dither, snip_edges = false (edges reflected), samples in [-1, 1].

Do not change this: the phone computes exactly these features. tests/test_features.py checks it
against torchaudio's Kaldi-compliance implementation.
"""
import math

import torch

from .audio import SAMPLE_RATE  # noqa: F401 (16 kHz, also used by evaluate/export)
NUM_BINS = 80
_SHIFT = 160
_LENGTH = 400
_FFT = 512
_EPS = torch.finfo(torch.float32).eps


def _mel(f):
    return 1127.0 * math.log(1.0 + f / 700.0)


def _mel_banks(low=20.0, high=SAMPLE_RATE / 2 - 400.0):
    bins = _FFT // 2
    width = SAMPLE_RATE / _FFT
    mel_low, mel_high = _mel(low), _mel(high)
    delta = (mel_high - mel_low) / (NUM_BINS + 1)
    banks = torch.zeros(NUM_BINS, bins, dtype=torch.float64)
    for b in range(NUM_BINS):
        left, center, right = mel_low + b * delta, mel_low + (b + 1) * delta, mel_low + (b + 2) * delta
        for i in range(bins):
            m = _mel(width * i)
            if left < m < right:
                banks[b, i] = (m - left) / (center - left) if m <= center else (right - m) / (right - center)
    return banks.float()


_BANKS = _mel_banks()
_WINDOW = torch.pow(0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(_LENGTH, dtype=torch.float64) / (_LENGTH - 1)), 0.85).float()


def num_frames(num_samples):
    return (num_samples + _SHIFT // 2) // _SHIFT


def fbank(wave: torch.Tensor) -> torch.Tensor:
    """wave: 1-D float tensor at 16 kHz in [-1, 1]. Returns [frames, 80]."""
    n = wave.numel()
    t = num_frames(n)
    idx = (torch.arange(t, device=wave.device)[:, None] * _SHIFT + _SHIFT // 2 - _LENGTH // 2
           + torch.arange(_LENGTH, device=wave.device)[None, :])
    # Reflect samples outside the signal, as Kaldi does when snip_edges is false.
    idx = torch.where(idx < 0, -idx - 1, idx)
    idx = torch.where(idx >= n, 2 * n - 1 - idx, idx).clamp(0, n - 1)
    frames = wave[idx].to(torch.float32)
    frames = frames - frames.mean(dim=1, keepdim=True)
    frames = torch.cat([frames[:, :1] * (1 - 0.97), frames[:, 1:] - 0.97 * frames[:, :-1]], dim=1)
    frames = frames * _WINDOW.to(wave.device)
    spectrum = torch.fft.rfft(frames, n=_FFT)
    power = spectrum.real.square() + spectrum.imag.square()
    mel = power[:, : _FFT // 2] @ _BANKS.to(wave.device).T
    return torch.log(torch.clamp(mel, min=_EPS))
