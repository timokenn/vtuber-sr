"""Create tiny synthetic corpora with the real file-naming conventions (for smoke-testing only).

Usage:  python scripts/make_fake_corpora.py data/fake
Then:   --set data.corpora.ravdess=data/fake/RAVDESS ... (see README "Smoke test")
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/fake")
rng = np.random.default_rng(0)
SR = 16000


def tone(freq: float, seconds: float = 1.5, sr: int = SR) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (0.3 * np.sin(2 * np.pi * freq * t) + 0.02 * rng.standard_normal(len(t))).astype(np.float32)


def w(path: Path, wav, sr=SR):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, wav, sr)


# RAVDESS: 03-01-EE-01-01-RR-AA.wav, 48 kHz in the real corpus
for actor in range(1, 9):
    for e in range(1, 9):
        for rep in (1, 2):
            w(root / f"RAVDESS/Actor_{actor:02d}/03-01-{e:02d}-01-01-{rep:02d}-{actor:02d}.wav",
              tone(150 + 60 * e, sr=48000), 48000)
# CREMA-D: 1001_DFA_ANG_XX.wav
for spk in range(1001, 1011):
    for i, e in enumerate(["NEU", "HAP", "SAD", "ANG", "FEA", "DIS"]):
        w(root / f"CREMA-D/AudioWAV/{spk}_DFA_{e}_XX.wav", tone(150 + 60 * (i + 1)))
# TESS: OAF_back_angry.wav
for spk in ("OAF", "YAF"):
    for i, e in enumerate(["neutral", "happy", "sad", "angry", "fear", "disgust", "ps"]):
        w(root / f"TESS/{spk}_{e}/{spk}_back_{e}.wav", tone(150 + 60 * (i + 1)))
# VocalSound: f0003_0_cough.wav
for spk in range(10):
    for i, l in enumerate(["laughter", "sigh", "cough", "throatclearing", "sneeze", "sniff"]):
        w(root / f"VocalSound/audio_16k/f{spk:04d}_0_{l}.wav", tone(900 + 150 * i, 1.0))
# ESC-50: meta/esc50.csv + audio/
rows = []
for fold in range(1, 6):
    for i, cat in enumerate(["laughing", "clapping", "dog", "rain"]):
        fn = f"{fold}-{100 + i}-A-{i}.wav"
        w(root / f"ESC-50/audio/{fn}", tone(2000 + 200 * i, 1.0))
        rows.append({"filename": fn, "fold": fold, "target": i, "category": cat, "esc10": False,
                     "src_file": 100 * fold + i, "take": "A"})
(root / "ESC-50/meta").mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(root / "ESC-50/meta/esc50.csv", index=False)
# A 20 s "stream" mixing speech-like tones, silence and bursts, for the realtime replay test
stream = np.concatenate([tone(300, 3), np.zeros(SR), tone(1000, 1), np.zeros(SR), tone(500, 4),
                         np.zeros(2 * SR), tone(2000, 1), np.zeros(SR), tone(350, 5), np.zeros(SR)])
w(root / "stream.wav", stream)
print("fake corpora written to", root)
