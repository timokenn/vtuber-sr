"""Audio sources yielding fixed-size float32 chunks with capture timestamps (time.perf_counter)."""
from __future__ import annotations

import queue
import time
from dataclasses import dataclass

import numpy as np

from vtaffect.audio import load_audio


@dataclass
class Chunk:
    samples: np.ndarray
    t_capture: float  # perf_counter() estimate of when the LAST sample hit the ADC


class MicrophoneSource:
    """sounddevice input stream. The callback only copies data, all work happens elsewhere."""

    def __init__(self, sr: int = 16000, chunk: int = 512, device=None, latency: str = "low"):
        import sounddevice as sd
        self.sd, self.sr, self.chunk = sd, sr, chunk
        self.q: queue.Queue[Chunk] = queue.Queue(maxsize=1000)
        self.stream = sd.InputStream(samplerate=sr, channels=1, dtype="float32", blocksize=chunk,
                                     device=device, latency=latency, callback=self._cb)
        self.input_latency_s = 0.0
        self.dropped = 0

    def _cb(self, indata, frames, time_info, status):  # noqa: ARG002 (sounddevice signature)
        try:
            # inputBufferAdcTime and currentTime share the stream clock; their difference is the
            # age of the first sample. Add one chunk duration to get the age of the last sample.
            age = max(0.0, time_info.currentTime - time_info.inputBufferAdcTime - frames / self.sr) \
                if time_info.inputBufferAdcTime else self.input_latency_s
        except AttributeError:
            age = self.input_latency_s
        try:
            self.q.put_nowait(Chunk(indata[:, 0].copy(), time.perf_counter() - age))
        except queue.Full:
            self.dropped += 1

    def __enter__(self):
        self.stream.start()
        self.input_latency_s = float(self.stream.latency)
        return self

    def __exit__(self, *exc):
        self.stream.stop()
        self.stream.close()

    def read(self, timeout: float = 1.0) -> Chunk | None:
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None


class FileSource:
    """Replays a file in (optionally) real time. Used for reproducible tests and latency benchmarks."""

    def __init__(self, path: str, sr: int = 16000, chunk: int = 512, realtime: bool = True, loop: bool = False):
        self.wav = load_audio(path, sr)
        self.sr, self.chunk, self.realtime, self.loop = sr, chunk, realtime, loop
        self.pos, self.t0, self.input_latency_s, self.dropped = 0, None, 0.0, 0

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        pass

    def read(self, timeout: float = 1.0) -> Chunk | None:  # noqa: ARG002
        if self.pos + self.chunk > len(self.wav):
            if not self.loop:
                return None
            self.pos, self.t0 = 0, time.perf_counter()
        seg = self.wav[self.pos:self.pos + self.chunk]
        self.pos += self.chunk
        due = self.t0 + self.pos / self.sr
        if self.realtime:
            delay = due - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
        return Chunk(seg, due if self.realtime else time.perf_counter())


def list_devices() -> str:
    import sounddevice as sd
    return str(sd.query_devices())
