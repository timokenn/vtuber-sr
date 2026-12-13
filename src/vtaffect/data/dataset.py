"""PyTorch dataset over a unified manifest CSV."""
from __future__ import annotations

import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from vtaffect.audio import load_audio, peak_normalize


def read_manifest(path: str, split: str | None = None, labels: list[str] | None = None) -> pd.DataFrame:
    df = pd.read_csv(path)
    if split:
        df = df[df["split"] == split]
    if labels:
        df = df[df["label"].isin(labels)]
    return df.reset_index(drop=True)


class AudioClipDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        labels: list[str],
        sr: int = 16000,
        max_seconds: float = 4.0,
        min_seconds: float = 1.0,
        train: bool = False,
        augment: dict | None = None,
        noise_bank: list[np.ndarray] | None = None,
    ):
        self.df = df.reset_index(drop=True)
        self.label2id = {l: i for i, l in enumerate(labels)}
        self.sr, self.train = sr, train
        self.max_len, self.min_len = int(max_seconds * sr), int(min_seconds * sr)
        self.augment = augment or {}
        self.noise_bank = noise_bank or []

        # Pre-load dan resample seluruh audio ke System RAM sekali saja di awal
        self._cache: list[np.ndarray] = []
        for _, r in tqdm(
            self.df.iterrows(),
            total=len(self.df),
            desc=f"Caching {'train' if train else 'eval'} audio",
            leave=False,
        ):
            offset = float(r.offset) if not pd.isna(r.offset) else 0.0
            wav = load_audio(r.path, self.sr, offset=offset)
            self._cache.append(wav.astype(np.float32))

    def __len__(self) -> int:
        return len(self.df)

    def _get_cropped(self, idx: int) -> np.ndarray:
        wav = self._cache[idx]
        if len(wav) > self.max_len:  # random crop in training, centre crop otherwise
            start = random.randint(0, len(wav) - self.max_len) if self.train else (len(wav) - self.max_len) // 2
            wav = wav[start : start + self.max_len]
        if len(wav) < self.min_len:
            wav = np.pad(wav, (0, self.min_len - len(wav)))
        return peak_normalize(wav)

    def _augment(self, wav: np.ndarray) -> np.ndarray:
        a = self.augment
        if a.get("gain_db"):
            wav = wav * 10 ** (random.uniform(-a["gain_db"], a["gain_db"]) / 20)
        if random.random() < a.get("noise_prob", 0.0):
            lo, hi = a.get("snr_db", [10, 30])
            snr = random.uniform(lo, hi)
            if self.noise_bank:
                noise = random.choice(self.noise_bank)
                noise = np.resize(noise, wav.shape)
            else:
                noise = np.random.randn(*wav.shape).astype(np.float32)
            p_sig = np.mean(wav**2) + 1e-10
            p_noise = np.mean(noise**2) + 1e-10
            wav = wav + noise * np.sqrt(p_sig / (p_noise * 10 ** (snr / 10)))
        return np.clip(wav, -1.0, 1.0).astype(np.float32)

    def __getitem__(self, idx: int):
        r = self.df.iloc[idx]
        wav = self._get_cropped(idx)
        if self.train:
            wav = self._augment(wav)
        return torch.from_numpy(wav), self.label2id[r.label]


def collate_pad(batch):
    wavs, ys = zip(*batch)
    lengths = torch.tensor([len(w) for w in wavs])
    x = torch.zeros(len(wavs), int(lengths.max()))
    for i, w in enumerate(wavs):
        x[i, : len(w)] = w
    mask = (torch.arange(x.shape[1])[None, :] < lengths[:, None]).long()
    return x, mask, torch.tensor(ys)


def class_weights(df: pd.DataFrame, labels: list[str]) -> torch.Tensor:
    counts = df["label"].value_counts().reindex(labels).fillna(0).to_numpy(dtype=np.float64)
    w = counts.sum() / np.maximum(counts, 1) / len(labels)
    w[counts == 0] = 0.0
    return torch.tensor(w, dtype=torch.float32)