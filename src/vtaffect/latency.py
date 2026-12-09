"""Per-event latency logging (CSV) and summary statistics.

Stages (all from time.perf_counter, milliseconds relative to t_capture):
  t_capture   last audio sample of the analysed window reached the ADC (estimated)
  t_dispatch  window handed to the inference worker
  t_infer_end model output available
  t_decision  smoothing/trigger logic decided to change the avatar
  t_ack       avatar backend acknowledged the command (VTube Studio API response)

Usage:
    python -m vtaffect.latency logs/latency.csv
"""
from __future__ import annotations

import csv
import sys
import threading
from pathlib import Path

FIELDS = ["event", "label", "confidence", "window_s", "t_capture", "t_dispatch", "t_infer_end",
          "t_decision", "t_ack", "queue_ms", "infer_ms", "avatar_ms", "e2e_ms"]


class LatencyLogger:
    def __init__(self, path: str | None):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self._f = None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._f = open(self.path, "w", newline="", encoding="utf-8")
            self._w = csv.DictWriter(self._f, fieldnames=FIELDS)
            self._w.writeheader()

    def log(self, event: str, label: str, confidence: float, window_s: float, t_capture: float,
            t_dispatch: float, t_infer_end: float, t_decision: float, t_ack: float) -> dict:
        row = {
            "event": event, "label": label, "confidence": round(confidence, 4), "window_s": round(window_s, 3),
            "t_capture": t_capture, "t_dispatch": t_dispatch, "t_infer_end": t_infer_end,
            "t_decision": t_decision, "t_ack": t_ack,
            "queue_ms": round((t_dispatch - t_capture) * 1000, 2),
            "infer_ms": round((t_infer_end - t_dispatch) * 1000, 2),
            "avatar_ms": round((t_ack - t_decision) * 1000, 2),
            "e2e_ms": round((t_ack - t_capture) * 1000, 2),
        }
        if self._f:
            with self._lock:
                self._w.writerow(row)
                self._f.flush()
        return row

    def close(self) -> None:
        if self._f:
            self._f.close()


def summarize(path: str) -> str:
    import pandas as pd
    df = pd.read_csv(path)
    if df.empty:
        return "no events logged"
    cols = ["queue_ms", "infer_ms", "avatar_ms", "e2e_ms"]
    lines = []
    for event, g in df.groupby("event"):
        stats = g[cols].describe(percentiles=[0.5, 0.9, 0.95, 0.99]).T[["count", "mean", "50%", "90%", "95%", "99%", "max"]]
        lines.append(f"== {event} (n={len(g)}) ==\n{stats.round(1).to_string()}")
    return "\n\n".join(lines)


if __name__ == "__main__":
    print(summarize(sys.argv[1] if len(sys.argv) > 1 else "logs/latency.csv"))
