"""VMC protocol (OSC over UDP) backend for VSeeFace / Warudo with VRM models.

VSeeFace: General settings -> OSC/VMC receiver -> enable, port 39539. Enable the blendshapes you send.
Blendshape names: VRM 0.x uses Joy/Angry/Sorrow/Fun/Surprised; VRM 1.0 uses happy/angry/sad/relaxed/surprised.
"""
from __future__ import annotations

import time


class VMCAvatar:
    def __init__(self, cfg):
        from pythonosc.udp_client import SimpleUDPClient
        self.client = SimpleUDPClient(cfg.host, int(cfg.port))
        self.emotion_map = dict(cfg.emotion_to_blendshape or {})
        self.nonverbal_map = dict(cfg.nonverbal_to_blendshape or {})
        self.pulse_s = float(cfg.get("nonverbal_pulse_s", 1.2))
        self.all_shapes = sorted(set(self.emotion_map.values()) | set(self.nonverbal_map.values()))
        self.emotion_values: dict[str, float] = {s: 0.0 for s in self.all_shapes}
        self.pulse: tuple[str, float] | None = None  # (shape, until)

    async def connect(self) -> None:
        self._send()

    def _send(self) -> None:
        values = dict(self.emotion_values)
        if self.pulse and time.perf_counter() < self.pulse[1]:
            values = {s: 0.0 for s in values}
            values[self.pulse[0]] = 1.0
        for shape, v in values.items():
            self.client.send_message("/VMC/Ext/Blend/Val", [shape, float(v)])
        self.client.send_message("/VMC/Ext/Blend/Apply", [])

    async def set_emotion(self, label: str, confidence: float) -> float:  # noqa: ARG002
        shape = self.emotion_map.get(label)
        self.emotion_values = {s: 0.0 for s in self.all_shapes}
        if shape and shape.lower() != "neutral":
            self.emotion_values[shape] = 1.0
        self._send()
        return time.perf_counter()  # UDP: no ack, this is the send time

    async def trigger_nonverbal(self, label: str, confidence: float) -> float:  # noqa: ARG002
        shape = self.nonverbal_map.get(label)
        if shape:
            self.pulse = (shape, time.perf_counter() + self.pulse_s)
            self._send()
        return time.perf_counter()

    async def keepalive(self) -> None:
        self._send()

    async def close(self) -> None:
        self.emotion_values = {s: 0.0 for s in self.all_shapes}
        self.pulse = None
        self._send()
