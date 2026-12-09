"""Evaluate a saved run on a manifest split (default: test).

Usage:
    python -m vtaffect.evaluate --run runs/emotion_wavlm-base-plus_... [--split test] [--manifest path.csv]
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from vtaffect.data.dataset import AudioClipDataset, collate_pad, read_manifest
from vtaffect.models.ssl_classifier import SSLClassifier
from vtaffect.train import evaluate_split


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--manifest", default=None, help="defaults to the manifest the run was trained on")
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    task = cfg["train"]["task"]
    manifest = args.manifest or str(Path(cfg["data"]["manifests_dir"]) / f"{task}.csv")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, labels = SSLClassifier.load(run)
    model.to(device)
    df = read_manifest(manifest, args.split, labels)
    ds = AudioClipDataset(df, labels, cfg["sample_rate"], args.max_seconds or cfg["train"]["max_seconds"],
                          cfg["train"]["min_seconds"])
    loader = DataLoader(ds, batch_size=args.batch_size, collate_fn=collate_pad)
    tag = args.split if not args.manifest else f"{args.split}_{Path(args.manifest).stem}"
    evaluate_split(model, labels, loader, df, device, run, tag)


if __name__ == "__main__":
    main()
