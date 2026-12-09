"""Turn noisy per-window predictions into stable avatar decisions."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class EmotionSmoother:
    """EMA over probabilities + hysteresis (confidence, margin, minimum hold time)."""

    labels: list[str]
    ema_alpha: float = 0.6
    min_confidence: float = 0.45
    switch_margin: float = 0.10
    min_hold_s: float = 0.8
    idle_to_neutral_s: float = 3.0
    neutral: str = "neutral"
    current: str = "neutral"
    _ema: dict = field(default_factory=dict)
    _since: float = 0.0
    _last_update: float = 0.0

    def update(self, probs: dict[str, float], now: float) -> str | None:
        """Feed new probabilities. Returns the new label if the displayed emotion should change."""
        a = self.ema_alpha
        self._ema = {k: a * v + (1 - a) * self._ema.get(k, v) for k, v in probs.items()}
        self._last_update = now
        top = max(self._ema, key=self._ema.get)
        if top == self.current:
            return None
        p_top, p_cur = self._ema[top], self._ema.get(self.current, 0.0)
        if (p_top >= self.min_confidence and p_top - p_cur >= self.switch_margin
                and now - self._since >= self.min_hold_s):
            return self._switch(top, now)
        return None

    def tick(self, now: float) -> str | None:
        """Call periodically: falls back to neutral after a period without speech."""
        if (self.current != self.neutral and self._last_update
                and now - self._last_update >= self.idle_to_neutral_s):
            self._ema = {}
            return self._switch(self.neutral, now)
        return None

    def _switch(self, label: str, now: float) -> str:
        self.current, self._since = label, now
        return label

    @property
    def confidence(self) -> float:
        return self._ema.get(self.current, 0.0)


@dataclass
class NonverbalTrigger:
    """Fires a one-shot event when a nonverbal class is confidently detected (with cooldown)."""

    threshold: float = 0.6
    cooldown_s: float = 1.5
    ignore: tuple[str, ...] = ("speech", "other")
    _last: dict = field(default_factory=dict)

    def update(self, probs: dict[str, float], now: float) -> tuple[str, float] | None:
        cands = {k: v for k, v in probs.items() if k not in self.ignore}
        if not cands:
            return None
        label = max(cands, key=cands.get)
        p = cands[label]
        # Must also beat "speech": prevents firing on loud talking.
        if p < self.threshold or p < probs.get("speech", 0.0):
            return None
        if now - self._last.get(label, -1e9) < self.cooldown_s:
            return None
        self._last[label] = now
        return label, p
