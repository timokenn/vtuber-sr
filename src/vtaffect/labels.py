"""Mapping from corpus-specific labels to the unified label sets in the config."""
from __future__ import annotations

# ---------------------------------------------------------------- emotion corpora
RAVDESS_EMOTION = {
    "01": "neutral", "02": "neutral",  # calm -> neutral
    "03": "happy", "04": "sad", "05": "angry",
    "06": "fear", "07": "disgust", "08": "surprise",
}
CREMAD_EMOTION = {
    "NEU": "neutral", "HAP": "happy", "SAD": "sad",
    "ANG": "angry", "FEA": "fear", "DIS": "disgust",
}
TESS_EMOTION = {
    "neutral": "neutral", "happy": "happy", "sad": "sad", "angry": "angry",
    "fear": "fear", "disgust": "disgust", "ps": "surprise",
    "pleasant_surprise": "surprise", "pleasant_surprised": "surprise", "surprised": "surprise",
}
# Common IEMOCAP practice: merge "exc" (excited) into happy; drop xxx/oth/fru by default.
IEMOCAP_EMOTION = {
    "neu": "neutral", "hap": "happy", "exc": "happy", "sad": "sad",
    "ang": "angry", "fea": "fear", "dis": "disgust", "sur": "surprise",
}

# ---------------------------------------------------------------- nonverbal corpora
VOCALSOUND = {
    "laughter": "laughter", "sigh": "sigh", "cough": "cough",
    "throatclearing": "throat_clear", "sneeze": "sneeze", "sniff": "sniff",
}
NONSPEECH7K = {
    "breath": "breath", "cough": "cough", "crying": "cry", "cry": "cry",
    "hiccup": "other", "laugh": "laughter", "laughter": "laughter",
    "screaming": "scream", "scream": "scream", "sneeze": "sneeze",
}
ESC50 = {
    "laughing": "laughter", "coughing": "cough", "sneezing": "sneeze",
    "breathing": "breath", "clapping": "clap", "crying_baby": "cry",
    # every other ESC-50 category becomes "other" (background / negatives)
}
# Folder names for a hand-collected AudioSet subset (folder-per-class).
AUDIOSET_FOLDERS = {
    "laughter": "laughter", "laugh": "laughter", "giggle": "laughter", "chuckle": "laughter",
    "whistling": "whistle", "whistle": "whistle",
    "humming": "hum", "hum": "hum",
    "clapping": "clap", "clap": "clap", "applause": "clap",
    "sigh": "sigh", "cough": "cough", "sneeze": "sneeze", "screaming": "scream",
    "crying": "cry", "breathing": "breath", "speech": "speech",
}

# AudioSet ontology display names (as used by AST / PANNs / YAMNet) -> unified nonverbal label.
# Used for zero-shot nonverbal detection without training.
AUDIOSET_ONTOLOGY = {
    "Speech": "speech", "Male speech, man speaking": "speech",
    "Female speech, woman speaking": "speech", "Conversation": "speech",
    "Narration, monologue": "speech",
    "Laughter": "laughter", "Giggle": "laughter", "Snicker": "laughter",
    "Belly laugh": "laughter", "Chuckle, chortle": "laughter", "Baby laughter": "laughter",
    "Sigh": "sigh", "Cough": "cough", "Sneeze": "sneeze", "Throat clearing": "throat_clear",
    "Sniff": "sniff", "Crying, sobbing": "cry", "Whimper": "cry", "Wail, moan": "cry",
    "Screaming": "scream", "Shout": "scream", "Yell": "scream",
    "Breathing": "breath", "Gasp": "breath", "Pant": "breath", "Wheeze": "breath",
    "Whistling": "whistle", "Humming": "hum",
    "Clapping": "clap", "Applause": "clap", "Hands": "clap", "Finger snapping": "clap",
}


def map_label(mapping: dict[str, str], raw: str, allowed: list[str], fallback: str | None = None) -> str | None:
    """Map a raw label to a unified label; return ``fallback`` if unmapped or not in ``allowed``."""
    unified = mapping.get(raw, mapping.get(raw.lower()))
    if unified is None or unified not in allowed:
        return fallback if (fallback is None or fallback in allowed) else None
    return unified
