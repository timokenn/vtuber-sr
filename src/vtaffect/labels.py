"""Mapping from corpus-specific labels to the unified label set in the config."""
from __future__ import annotations

# ---------------------------------------------------------------- emotion corpora
# Target set: neutral, happy, sad, angry, surprise.
RAVDESS_EMOTION = {
    "01": "neutral", "02": "neutral",  # calm -> neutral
    "03": "happy", "04": "sad", "05": "angry", "08": "surprise",
    # 06 (fear) and 07 (disgust) are outside the 5-class task and are dropped.
}
CREMAD_EMOTION = {
    "NEU": "neutral", "HAP": "happy", "SAD": "sad", "ANG": "angry",
    # FEA and DIS are dropped.
}
TESS_EMOTION = {
    "neutral": "neutral", "happy": "happy", "sad": "sad", "angry": "angry",
    "ps": "surprise", "pleasant_surprise": "surprise", "pleasant_surprised": "surprise",
    "surprised": "surprise",
    # fear and disgust are dropped.
}
ESD_EMOTION = {
    "angry": "angry", "anger": "angry",
    "happy": "happy", "happiness": "happy",
    "neutral": "neutral",
    "sad": "sad", "sadness": "sad",
    "surprise": "surprise",
}


def map_label(mapping: dict[str, str], raw: str, allowed: list[str], fallback: str | None = None) -> str | None:
    """Map a raw label to a unified label; return ``fallback`` if unmapped or not in ``allowed``."""
    unified = mapping.get(raw, mapping.get(raw.lower()))
    if unified is None or unified not in allowed:
        return fallback if (fallback is None or fallback in allowed) else None
    return unified
