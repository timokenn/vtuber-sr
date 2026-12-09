"""Run the real-time system.

Examples:
    python -m vtaffect.realtime.run --list-devices
    python -m vtaffect.realtime.run                                  # mic, config defaults
    python -m vtaffect.realtime.run --set avatar.backend=vts         # drive VTube Studio
    python -m vtaffect.realtime.run --file sample.wav --seconds 30   # replay a file in real time
    python -m vtaffect.realtime.run --set realtime.engines.emotion.type=dummy  # no model needed
"""
from __future__ import annotations

import argparse
import asyncio
import logging

from vtaffect.avatar import build_avatar
from vtaffect.config import add_config_args, load_config
from vtaffect.latency import summarize
from vtaffect.realtime.audio_stream import FileSource, MicrophoneSource, list_devices
from vtaffect.realtime.engines import build_engine
from vtaffect.realtime.pipeline import RealtimePipeline
from vtaffect.realtime.vad import build_vad


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = add_config_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--device", default=None, help="sounddevice input device index or name")
    ap.add_argument("--file", default=None, help="replay a file instead of the microphone")
    ap.add_argument("--fast", action="store_true", help="with --file: do not wait in real time")
    ap.add_argument("--seconds", type=float, default=None, help="stop after N seconds")
    ap.add_argument("--no-emotion", action="store_true")
    ap.add_argument("--no-nonverbal", action="store_true")
    args = ap.parse_args()
    if args.list_devices:
        print(list_devices())
        return

    cfg = load_config(args.config, args.overrides)
    rt, sr = cfg.realtime, cfg.sample_rate
    emo = None if args.no_emotion else build_engine(rt.engines.emotion, list(cfg.labels.emotion))
    nv = None if args.no_nonverbal else build_engine(rt.engines.nonverbal, list(cfg.labels.nonverbal))
    vad = build_vad(rt.vad, sr)
    avatar = build_avatar(cfg.avatar)
    device = int(args.device) if args.device and args.device.isdigit() else args.device
    source = (FileSource(args.file, sr, rt.chunk_samples, realtime=not args.fast) if args.file
              else MicrophoneSource(sr, rt.chunk_samples, device=device))
    pipe = RealtimePipeline(rt, emo, nv, vad, avatar, sr)
    try:
        asyncio.run(pipe.run(source, max_seconds=args.seconds))
    except KeyboardInterrupt:
        pass
    if rt.get("latency_log"):
        print(summarize(rt.latency_log))


if __name__ == "__main__":
    main()
