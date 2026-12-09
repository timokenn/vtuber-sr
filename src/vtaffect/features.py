"""Hand-crafted acoustic features (librosa) for the classical baseline."""
from __future__ import annotations

import numpy as np


def mfcc_stats(wav: np.ndarray, sr: int = 16000, n_mfcc: int = 40, n_mels: int = 64) -> np.ndarray:
    """Utterance-level vector: mean/std of MFCC+delta+delta2, log-mel, and a few prosodic cues."""
    import librosa

    mfcc = librosa.feature.mfcc(y=wav, sr=sr, n_mfcc=n_mfcc, n_fft=512, hop_length=160)
    d1 = librosa.feature.delta(mfcc)
    d2 = librosa.feature.delta(mfcc, order=2)
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=wav, sr=sr, n_fft=512, hop_length=160, n_mels=n_mels))
    rms = librosa.feature.rms(y=wav, frame_length=512, hop_length=160)
    zcr = librosa.feature.zero_crossing_rate(wav, frame_length=512, hop_length=160)
    centroid = librosa.feature.spectral_centroid(y=wav, sr=sr, n_fft=512, hop_length=160)
    blocks = [mfcc, d1, d2, mel, rms, zcr, centroid]
    feats = [np.concatenate([b.mean(axis=1), b.std(axis=1)]) for b in blocks]
    return np.concatenate(feats).astype(np.float32)


def log_mel(wav: np.ndarray, sr: int = 16000, n_mels: int = 64) -> np.ndarray:
    """(n_mels, frames) log-mel spectrogram, e.g. for a small CNN."""
    import librosa
    mel = librosa.feature.melspectrogram(y=wav, sr=sr, n_fft=400, hop_length=160, n_mels=n_mels)
    return librosa.power_to_db(mel).astype(np.float32)
