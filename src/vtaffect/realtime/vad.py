"""Voice activity detection on 512-sample (32 ms @16 kHz) chunks + a speech segmenter state machine."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from vtaffect.audio import rms_dbfs


class SileroVAD:
    """Silero VAD (pip install silero-vad). Requires exactly 512-sample chunks at 16 kHz."""

    def __init__(self, sr: int = 16000):
        import torch
        self.torch = torch
        try:
            from silero_vad import load_silero_vad
            self.model = load_silero_vad(onnx=False)
        except ImportError:
            self.model, _ = torch.hub.load("snakers4/silero-vad", "silero_vad", trust_repo=True)
        self.sr = sr

    def __call__(self, chunk: np.ndarray) -> float:
        with self.torch.no_grad():
            return float(self.model(self.torch.from_numpy(chunk.astype(np.float32)), self.sr).item())

    def reset(self) -> None:
        self.model.reset_states()


class WebRTCVAD:
    """WebRTC VAD (pip install webrtcvad-wheels). Uses 30 ms frames inside each chunk."""

    def __init__(self, sr: int = 16000, aggressiveness: int = 2):
        import webrtcvad
        self.vad, self.sr = webrtcvad.Vad(aggressiveness), sr
        self.frame = int(sr * 0.03)

    def __call__(self, chunk: np.ndarray) -> float:
        pcm = (np.clip(chunk[: self.frame], -1, 1) * 32767).astype(np.int16).tobytes()
        return 1.0 if self.vad.is_speech(pcm, self.sr) else 0.0

    def reset(self) -> None:
        pass


class EnergyVAD:
    """Fallback with no dependencies: speech if chunk RMS above a dBFS threshold."""

    def __init__(self, threshold_dbfs: float = -40.0, **_):
        self.threshold = threshold_dbfs

    def __call__(self, chunk: np.ndarray) -> float:
        return 1.0 if rms_dbfs(chunk) > self.threshold else 0.0

    def reset(self) -> None:
        pass


def build_vad(kind: str, sr: int = 16000):
    if kind == "silero":
        return SileroVAD(sr)
    if kind == "webrtc":
        return WebRTCVAD(sr)
    if kind == "energy":
        return EnergyVAD()
    raise ValueError(f"unknown VAD {kind!r}")


@dataclass
class SegmentEvent:
    kind: str                 # "start" | "end"
    audio: np.ndarray | None  # full segment for "end"


@dataclass
class SpeechSegmenter:
    """Hysteresis segmenter: needs min_speech_ms above threshold to start, min_silence_ms below to end."""

    chunk_ms: float
    threshold: float = 0.5
    min_speech_ms: float = 250
    min_silence_ms: float = 300
    speech_pad_ms: float = 100
    max_segment_s: float = 8.0
    in_speech: bool = False
    _above: float = 0.0
    _below: float = 0.0
    _buf: list = field(default_factory=list)
    _pre: list = field(default_factory=list)

    def __call__(self, chunk: np.ndarray, prob: float) -> SegmentEvent | None:
        pad_chunks = max(1, int(self.speech_pad_ms / self.chunk_ms))
        if not self.in_speech:
            self._pre = (self._pre + [chunk])[-(pad_chunks + int(self.min_speech_ms / self.chunk_ms) + 1):]
            self._above = self._above + self.chunk_ms if prob >= self.threshold else 0.0
            if self._above >= self.min_speech_ms:
                self.in_speech, self._below = True, 0.0
                self._buf, self._pre = list(self._pre), []
                return SegmentEvent("start", None)
            return None
        self._buf.append(chunk)
        self._below = self._below + self.chunk_ms if prob < self.threshold else 0.0
        too_long = len(self._buf) * self.chunk_ms / 1000 >= self.max_segment_s
        if self._below >= self.min_silence_ms or too_long:
            audio = np.concatenate(self._buf)
            self.in_speech, self._above, self._buf = False, 0.0, []
            return SegmentEvent("end", audio)
        return None

    @property
    def current_audio(self) -> np.ndarray:
        return np.concatenate(self._buf) if self._buf else np.zeros(0, dtype=np.float32)
