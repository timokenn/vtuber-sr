"""Avatar backend interface. All methods are async and return the perf_counter time of the ack."""
from __future__ import annotations

import logging
import time

log = logging.getLogger(__name__)


class AvatarBackend:
    async def connect(self) -> None:
        pass

    async def set_emotion(self, label: str, confidence: float) -> float:
        raise NotImplementedError

    async def trigger_nonverbal(self, label: str, confidence: float) -> float:
        raise NotImplementedError

    async def keepalive(self) -> None:
        """Called ~every 0.5 s (VTube Studio drops injected parameters after 1 s without data)."""

    async def close(self) -> None:
        pass


class MockAvatar(AvatarBackend):
    """Prints decisions. Use it to develop the pipeline without VTube Studio running."""

    async def set_emotion(self, label: str, confidence: float) -> float:
        log.info("[avatar] emotion -> %-9s (%.2f)", label, confidence)
        return time.perf_counter()

    async def trigger_nonverbal(self, label: str, confidence: float) -> float:
        log.info("[avatar] nonverbal -> %-9s (%.2f)", label, confidence)
        return time.perf_counter()


def build_avatar(cfg) -> AvatarBackend:
    kind = cfg.backend
    if kind == "mock":
        return MockAvatar()
    if kind == "vts":
        from vtaffect.avatar.vts import VTubeStudioAvatar
        return VTubeStudioAvatar(cfg.vts)
    if kind == "vmc":
        from vtaffect.avatar.vmc import VMCAvatar
        return VMCAvatar(cfg.vmc)
    raise ValueError(f"unknown avatar backend {kind!r}")
