"""Audio loading helpers (mono, float32, target sample rate)."""
from __future__ import annotations

import numpy as np


def load_audio(path: str, sr: int = 16000, offset: float = 0.0, duration: float | None = None) -> np.ndarray:
    """Load ``path`` as mono float32 at ``sr``. Uses soundfile, falls back to librosa (mp3 etc.)."""
    try:
        import soundfile as sf
        info = sf.info(path)
        start = int(offset * info.samplerate)
        frames = -1 if not duration else int(duration * info.samplerate)
        wav, file_sr = sf.read(path, start=start, frames=frames, dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)
    except Exception:  # noqa: BLE001
        import librosa
        wav, file_sr = librosa.load(path, sr=None, mono=True, offset=offset, duration=duration)
        wav = wav.astype(np.float32)
    if file_sr != sr:
        wav = resample(wav, file_sr, sr)
    return wav


def resample(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return wav
    import torch
    import torchaudio.functional as AF
    return AF.resample(torch.from_numpy(wav), orig_sr, target_sr).numpy()


def rms_dbfs(wav: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(wav), dtype=np.float64)) + 1e-12)
    return 20.0 * np.log10(rms)


def peak_normalize(wav: np.ndarray, peak: float = 0.95) -> np.ndarray:
    m = float(np.max(np.abs(wav))) if wav.size else 0.0
    return wav if m < 1e-6 else (wav / m * peak).astype(np.float32)
