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
        self.all_shapes = sorted(set(self.emotion_map.values()))
        self.emotion_values: dict[str, float] = {s: 0.0 for s in self.all_shapes}

    async def connect(self) -> None:
        self._send()

    def _send(self) -> None:
        for shape, v in self.emotion_values.items():
            self.client.send_message("/VMC/Ext/Blend/Val", [shape, float(v)])
        self.client.send_message("/VMC/Ext/Blend/Apply", [])

    async def set_emotion(self, label: str, confidence: float) -> float:  # noqa: ARG002
        shape = self.emotion_map.get(label)
        self.emotion_values = {s: 0.0 for s in self.all_shapes}
        if shape and shape.lower() != "neutral":
            self.emotion_values[shape] = 1.0
        self._send()
        return time.perf_counter()  # UDP: no ack, this is the send time

    async def keepalive(self) -> None:
        self._send()

    async def close(self) -> None:
        self.emotion_values = {s: 0.0 for s in self.all_shapes}
        self._send()
