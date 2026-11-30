"""Manifest reading, duration-bucketed batching and the training/evaluation dataset."""
import json
import os
import random

import torch
from torch.utils.data import Dataset, Sampler

from . import audio, features, text


def read_manifest(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class RecitationDataset(Dataset):
    """Returns (features [T, 80], token ids) for a manifest entry; augments when training."""

    def __init__(self, entries, augment_cfg=None, spec_cfg=None, seed=0):
        self.entries = entries
        self.augment_cfg = augment_cfg
        self.spec_cfg = spec_cfg
        self.seed = seed
        self.epoch = 0
        self.augment_on = True  # off for the first steps of training (see train.py)

    def __len__(self):
        return len(self.entries)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __getitem__(self, i):
        # A recording that can't be decoded (prepare.py normally drops them) is reported and
        # replaced by the next one, rather than stopping the whole run.
        for j in range(i, i + 8):
            j %= len(self.entries)
            try:
                return self._item(j)
            except Exception as err:  # noqa: BLE001 (soundfile raises several kinds)
                print(f"  skipping unreadable recording {self.entries[j]['path']}: {type(err).__name__}", flush=True)
        return self._item(i)  # eight failures in a row: let the error stop the run

    def _item(self, i):
        e = self.entries[i]
        if self.augment_cfg is not None and self.augment_on:
            rng = audio.rng_for((self.seed, self.epoch, i))
            speed = audio.pick_speed(self.augment_cfg, rng)
            wave = audio.load(e["path"], speed=speed)
            # Faster/slower recitation at the same pitch, e.g. a quick review (hadr) or a slow tartil.
            letters = len(e["text"].replace(" ", ""))
            wave = audio.time_stretch(wave, audio.pick_tempo(self.augment_cfg, rng, e["duration"] / speed, letters))
            wave = audio.augment(wave, self.augment_cfg, rng)
        else:
            rng = None
            wave = audio.load(e["path"])
        feats = features.fbank(torch.from_numpy(wave))
        if self.spec_cfg is not None and rng is not None:
            feats = spec_augment(feats, self.spec_cfg, rng)
        return feats, torch.tensor(text.encode(e["text"]), dtype=torch.long), i


def spec_augment(feats, cfg, rng):
    """Frequency and time masks, filled with the utterance mean."""
    feats = feats.clone()
    t, f = feats.shape
    fill = feats.mean()
    for _ in range(cfg.freq_masks):
        w = int(rng.integers(0, cfg.freq_mask_max + 1))
        s = int(rng.integers(0, max(1, f - w)))
        feats[:, s:s + w] = fill
    # Each time mask covers at most time_mask_ratio of the clip (and time_mask_max frames); long
    # clips get proportionally more masks (time_masks per 15 seconds).
    max_w = max(1, min(cfg.time_mask_max, int(t * cfg.time_mask_ratio)))
    for _ in range(cfg.time_masks * max(1, t // 1500)):
        w = int(rng.integers(0, max_w + 1))
        s = int(rng.integers(0, max(1, t - w)))
        feats[s:s + w, :] = fill
    return feats


def collate(batch):
    feats, tokens, idx = zip(*batch)
    lens = torch.tensor([f.shape[0] for f in feats], dtype=torch.long)
    x = torch.zeros(len(feats), int(lens.max()), feats[0].shape[1])
    for k, f in enumerate(feats):
        x[k, : f.shape[0]] = f
    token_lens = torch.tensor([len(t) for t in tokens], dtype=torch.long)
    return x, lens, torch.cat(tokens), token_lens, list(idx)


class DurationBatchSampler(Sampler):
    """
    Groups clips of similar length so batches waste little padding; each batch holds at most
    `max_seconds` of audio. Warsh clips are drawn `warsh_weight` times as often per epoch.
    """

    def __init__(self, entries, max_seconds, warsh_weight=1.0, shuffle=True, seed=0, source_weights=None):
        self.source_weights = source_weights or {}
        self.entries = entries
        self.max_seconds = max_seconds
        self.warsh_weight = warsh_weight
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self._batches = self._make_batches()

    def set_epoch(self, epoch):
        self.epoch = epoch
        self._batches = self._make_batches()

    def _make_batches(self):
        rnd = random.Random(self.seed + self.epoch)
        indices = []
        for i, e in enumerate(self.entries):
            weight = self.warsh_weight if e["riwaya"] == "warsh" else 1.0
            weight *= self.source_weights.get(e.get("source"), 1.0)
            copies = int(weight) + (1 if rnd.random() < weight - int(weight) else 0)
            indices.extend([i] * copies)
        if self.shuffle:
            rnd.shuffle(indices)
        # Sort within large shuffled pools so lengths are similar inside a batch.
        pool = 2000
        batches = []
        for start in range(0, len(indices), pool):
            chunk = sorted(indices[start:start + pool], key=lambda i: self.entries[i]["duration"])
            batch, longest = [], 0.0
            for i in chunk:
                d = self.entries[i]["duration"]
                if batch and max(longest, d) * (len(batch) + 1) > self.max_seconds:
                    batches.append(batch)
                    batch, longest = [], 0.0
                batch.append(i)
                longest = max(longest, d)
            if batch:
                batches.append(batch)
        if self.shuffle:
            rnd.shuffle(batches)
        return batches

    def __iter__(self):
        return iter(self._batches)

    def __len__(self):
        return len(self._batches)


def hours(entries):
    return sum(e["duration"] for e in entries) / 3600


def summarize(entries):
    by = {}
    for e in entries:
        key = (e["riwaya"], e["reciter"])
        by[key] = by.get(key, 0.0) + e["duration"]
    return {f"{r}/{n}": round(s / 3600, 2) for (r, n), s in sorted(by.items())}


def exists(path):
    return os.path.exists(path) and os.path.getsize(path) > 0

