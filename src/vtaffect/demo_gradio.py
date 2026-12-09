"""Quick Gradio demo: record or upload audio, see emotion and nonverbal probabilities.

Usage:
    python -m vtaffect.demo_gradio [--set realtime.engines.emotion.type=dummy] [--share]
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from vtaffect.audio import peak_normalize, resample
from vtaffect.config import add_config_args, load_config
from vtaffect.realtime.engines import build_engine


def main() -> None:
    import gradio as gr

    ap = add_config_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    emo = build_engine(cfg.realtime.engines.emotion, list(cfg.labels.emotion))
    nv = build_engine(cfg.realtime.engines.nonverbal, list(cfg.labels.nonverbal))

    def analyse(audio):
        if audio is None:
            return {}, {}, ""
        sr, wav = audio
        wav = wav.astype(np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if np.abs(wav).max() > 1.5:          # int16 from the browser
            wav = wav / 32768.0
        wav = peak_normalize(resample(wav, sr, 16000))
        t0 = time.perf_counter()
        pe = emo.predict(wav[-16000 * 8:])
        t1 = time.perf_counter()
        pn = nv.predict(wav[-16000 * 2:])
        t2 = time.perf_counter()
        return pe, pn, f"emotion {1000 * (t1 - t0):.0f} ms, nonverbal {1000 * (t2 - t1):.0f} ms"

    gr.Interface(
        fn=analyse,
        inputs=gr.Audio(sources=["microphone", "upload"], type="numpy"),
        outputs=[gr.Label(num_top_classes=7, label="Emotion"),
                 gr.Label(num_top_classes=5, label="Nonverbal"),
                 gr.Textbox(label="Inference time")],
        title="VTuber Affect demo",
    ).launch(share=args.share)


if __name__ == "__main__":
    main()
