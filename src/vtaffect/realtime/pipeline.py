"""Real-time pipeline: audio chunks -> VAD -> (emotion | nonverbal) inference -> smoothing -> avatar.

Threading model
  * audio source thread: blocks on the mic/file and forwards chunks to the asyncio loop
  * asyncio loop: VAD, buffering, decisions, avatar I/O (pyvts is asyncio based)
  * one single-thread executor per model: if a model is still busy, the new window is skipped
    (we never queue stale audio, which would make latency grow without bound)
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from vtaffect.audio import rms_dbfs
from vtaffect.latency import LatencyLogger
from vtaffect.realtime.smoothing import EmotionSmoother, NonverbalTrigger
from vtaffect.realtime.vad import SpeechSegmenter

log = logging.getLogger(__name__)


@dataclass
class Stats:
    chunks: int = 0
    emotion_runs: int = 0
    emotion_skipped: int = 0
    nonverbal_runs: int = 0
    nonverbal_skipped: int = 0
    emotion_changes: int = 0
    nonverbal_triggers: int = 0


class _Worker:
    def __init__(self, name: str, engine):
        self.name, self.engine = name, engine
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=name)
        self.busy = False


class RealtimePipeline:
    def __init__(self, rt_cfg, emotion_engine, nonverbal_engine, vad, avatar, sr: int = 16000):
        self.cfg, self.sr, self.avatar, self.vad = rt_cfg, sr, avatar, vad
        self.chunk = int(rt_cfg.chunk_samples)
        self.chunk_ms = self.chunk / sr * 1000
        self.seg = SpeechSegmenter(self.chunk_ms, rt_cfg.vad_threshold, rt_cfg.min_speech_ms,
                                   rt_cfg.min_silence_ms, rt_cfg.speech_pad_ms, rt_cfg.max_segment_s)
        self.workers = {}
        if emotion_engine is not None:
            self.workers["emotion"] = _Worker("emotion", emotion_engine)
            sm = rt_cfg.smoothing
            self.smoother = EmotionSmoother(list(emotion_engine.labels), sm.ema_alpha, sm.min_confidence,
                                            sm.switch_margin, sm.min_hold_s, sm.idle_to_neutral_s)
        if nonverbal_engine is not None:
            self.workers["nonverbal"] = _Worker("nonverbal", nonverbal_engine)
            self.trigger = NonverbalTrigger(rt_cfg.nonverbal_threshold, rt_cfg.nonverbal_cooldown_s)
        self.ring = deque(maxlen=max(1, int(rt_cfg.nonverbal_window_s * sr / self.chunk)))
        self.emo_hop = max(1, int(rt_cfg.emotion_hop_s * sr / self.chunk))
        self.nv_hop = max(1, int(rt_cfg.nonverbal_hop_s * sr / self.chunk))
        self.emo_window = int(rt_cfg.emotion_window_s * sr)
        self.lat = LatencyLogger(rt_cfg.get("latency_log"))
        self.avatar_lock = asyncio.Lock()
        self.stats = Stats()
        self._chunks_in_speech = 0
        self._tasks: set[asyncio.Task] = set()
        self.on_event = None  # optional callback(dict) for UIs

    # ------------------------------------------------------------ inference dispatch
    def _dispatch(self, kind: str, wav: np.ndarray, t_capture: float, final: bool = False) -> None:
        w = self.workers.get(kind)
        if w is None:
            return
        if w.busy and not final:
            setattr(self.stats, f"{kind}_skipped", getattr(self.stats, f"{kind}_skipped") + 1)
            return
        w.busy = True
        t_dispatch = time.perf_counter()
        loop = asyncio.get_running_loop()
        fut = loop.run_in_executor(w.pool, w.engine.predict, wav)
        task = asyncio.ensure_future(self._handle(kind, fut, wav, t_capture, t_dispatch))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _handle(self, kind, fut, wav, t_capture, t_dispatch) -> None:
        try:
            probs = await fut
        except Exception:  # noqa: BLE001
            log.exception("%s inference failed", kind)
            return
        finally:
            self.workers[kind].busy = False
        t_infer_end = time.perf_counter()
        setattr(self.stats, f"{kind}_runs", getattr(self.stats, f"{kind}_runs") + 1)
        now = time.perf_counter()
        if kind == "emotion":
            new = self.smoother.update(probs, now)
            decision = (new, self.smoother.confidence) if new else None
        else:
            decision = self.trigger.update(probs, now)
        if self.on_event:
            self.on_event({"kind": kind, "probs": probs, "decision": decision, "infer_ms": (t_infer_end - t_dispatch) * 1000})
        if not decision:
            return
        label, conf = decision
        t_decision = time.perf_counter()
        async with self.avatar_lock:
            if kind == "emotion":
                t_ack = await self.avatar.set_emotion(label, conf)
                self.stats.emotion_changes += 1
            else:
                t_ack = await self.avatar.trigger_nonverbal(label, conf)
                self.stats.nonverbal_triggers += 1
        row = self.lat.log(kind, label, conf, len(wav) / self.sr, t_capture, t_dispatch, t_infer_end, t_decision, t_ack)
        log.info("%-9s %-9s p=%.2f  e2e=%6.1f ms (queue %.1f, infer %.1f, avatar %.1f)", kind, label, conf,
                 row["e2e_ms"], row["queue_ms"], row["infer_ms"], row["avatar_ms"])

    # ------------------------------------------------------------ per chunk
    def process_chunk(self, samples: np.ndarray, t_capture: float) -> None:
        self.stats.chunks += 1
        self.ring.append(samples)
        prob = self.vad(samples)
        event = self.seg(samples, prob)

        if "emotion" in self.workers:
            if event and event.kind == "start":
                self._chunks_in_speech = 0
            if self.seg.in_speech:
                self._chunks_in_speech += 1
                if self._chunks_in_speech % self.emo_hop == 0:
                    buf = self.seg.current_audio[-self.emo_window:]
                    if len(buf) >= self.sr * 0.5:
                        self._dispatch("emotion", buf, t_capture)
            if event and event.kind == "end" and len(event.audio) >= self.sr * 0.5:
                self._dispatch("emotion", event.audio[-int(self.cfg.max_segment_s * self.sr):], t_capture, final=True)

        if "nonverbal" in self.workers and self.stats.chunks % self.nv_hop == 0 \
                and len(self.ring) == self.ring.maxlen:
            window = np.concatenate(self.ring)
            if rms_dbfs(window) > self.cfg.energy_gate_dbfs:
                self._dispatch("nonverbal", window, t_capture)

    # ------------------------------------------------------------ main loop
    async def _keepalive(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            await asyncio.sleep(0.5)
            now = time.perf_counter()
            async with self.avatar_lock:
                if "emotion" in self.workers and not self.seg.in_speech:
                    new = self.smoother.tick(now)
                    if new:
                        await self.avatar.set_emotion(new, 0.0)
                        log.info("idle -> %s", new)
                await self.avatar.keepalive()

    async def run(self, source, max_seconds: float | None = None) -> Stats:
        for w in self.workers.values():
            log.info("warming up %s engine", w.name)
            await asyncio.get_running_loop().run_in_executor(w.pool, w.engine.warmup, 1.0)
        await self.avatar.connect()
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        stop = asyncio.Event()

        def reader():
            with source:
                t_end = time.perf_counter() + max_seconds if max_seconds else None
                while not stop.is_set():
                    c = source.read(timeout=0.5)
                    if c is None and not hasattr(source, "stream"):
                        break  # file finished
                    if c is not None:
                        loop.call_soon_threadsafe(q.put_nowait, c)
                    if t_end and time.perf_counter() > t_end:
                        break
            loop.call_soon_threadsafe(q.put_nowait, None)

        th = threading.Thread(target=reader, name="audio-reader", daemon=True)
        th.start()
        ka = asyncio.ensure_future(self._keepalive(stop))
        try:
            while True:
                c = await q.get()
                if c is None:
                    break
                self.process_chunk(c.samples, c.t_capture)
            if self.seg.in_speech:  # flush last utterance
                self._dispatch("emotion", self.seg.current_audio, time.perf_counter(), final=True)
            if self._tasks:
                await asyncio.gather(*list(self._tasks), return_exceptions=True)
        finally:
            stop.set()
            ka.cancel()
            await self.avatar.close()
            self.lat.close()
            for w in self.workers.values():
                w.pool.shutdown(wait=False)
        log.info("stats: %s (audio chunks dropped by source: %s)", self.stats, getattr(source, "dropped", 0))
        return self.stats
