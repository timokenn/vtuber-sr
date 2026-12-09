"""Fine-tune an SSL backbone for emotion or nonverbal classification.

Usage:
    python -m vtaffect.train --set train.task=emotion
    python -m vtaffect.train --set train.task=nonverbal --set train.max_seconds=2.0 \
        --set train.backbone=facebook/hubert-base-ls960
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from vtaffect.config import add_config_args, load_config, seed_everything
from vtaffect.data.dataset import AudioClipDataset, class_weights, collate_pad, read_manifest
from vtaffect.metrics import compute_metrics, save_confusion_matrix, save_metrics, summary_line
from vtaffect.models.ssl_classifier import SSLClassifier

log = logging.getLogger(__name__)


class ExperimentLogger:
    def __init__(self, backend: str, project: str, run_name: str, config: dict, out_dir: Path):
        self.backend, self._w, self._tb = backend, None, None
        if backend == "wandb":
            import wandb
            self._w = wandb.init(project=project, name=run_name, config=config)
        elif backend == "tensorboard":
            from torch.utils.tensorboard import SummaryWriter
            self._tb = SummaryWriter(str(out_dir / "tb"))

    def log(self, metrics: dict, step: int) -> None:
        flat = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
        if self._w:
            self._w.log(flat, step=step)
        if self._tb:
            for k, v in flat.items():
                self._tb.add_scalar(k, v, step)

    def finish(self) -> None:
        if self._w:
            self._w.finish()
        if self._tb:
            self._tb.close()


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    ys, preds, probs = [], [], []
    for x, mask, y in loader:
        logits = model(x.to(device), mask.to(device))
        p = torch.softmax(logits.float(), dim=-1).cpu()
        ys.append(y)
        preds.append(p.argmax(-1))
        probs.append(p)
    return torch.cat(ys).numpy(), torch.cat(preds).numpy(), torch.cat(probs).numpy()


def train(cfg) -> Path:
    tc = cfg.train
    task = tc.task
    labels = list(cfg.labels[task])
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = Path(cfg.data.manifests_dir) / f"{task}.csv"

    dfs = {s: read_manifest(str(manifest), s, labels) for s in ("train", "val", "test")}
    present = [l for l in labels if (dfs["train"]["label"] == l).any()]
    if present != labels:
        log.warning("Labels without training data are removed: %s", sorted(set(labels) - set(present)))
        labels = present
        dfs = {s: d[d["label"].isin(labels)].reset_index(drop=True) for s, d in dfs.items()}
    log.info("task=%s labels=%s sizes=%s", task, labels, {s: len(d) for s, d in dfs.items()})

    common = dict(labels=labels, sr=cfg.sample_rate, max_seconds=tc.max_seconds, min_seconds=tc.min_seconds)
    ds_train = AudioClipDataset(dfs["train"], train=True, augment=dict(tc.augment), **common)
    loaders = {
        "train": DataLoader(ds_train, batch_size=tc.batch_size, shuffle=True, num_workers=tc.num_workers,
                            collate_fn=collate_pad, drop_last=len(ds_train) > tc.batch_size,
                            pin_memory=device.type == "cuda"),
    }
    for s in ("val", "test"):
        if len(dfs[s]):
            loaders[s] = DataLoader(AudioClipDataset(dfs[s], **common), batch_size=tc.batch_size,
                                    num_workers=tc.num_workers, collate_fn=collate_pad)

    model = SSLClassifier(tc.backbone, len(labels), tc.head_hidden, tc.dropout,
                          pretrained=not tc.get("init_random_backbone", False)).to(device)
    model.freeze_feature_encoder()

    weight = class_weights(dfs["train"], labels).to(device) if tc.class_weighting else None
    criterion = torch.nn.CrossEntropyLoss(weight=weight)
    optim = torch.optim.AdamW([
        {"params": model.head_parameters(), "lr": tc.lr_head},
        {"params": [p for p in model.backbone_parameters()], "lr": tc.lr_backbone},
    ], weight_decay=tc.weight_decay)
    steps = math.ceil(len(loaders["train"]) / tc.grad_accum) * tc.epochs
    sched = get_linear_schedule_with_warmup(optim, int(tc.warmup_ratio * steps), steps)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    run_name = f"{task}_{tc.backbone.split('/')[-1]}_{time.strftime('%Y%m%d-%H%M%S')}"
    out_dir = Path(tc.output_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")
    xlog = ExperimentLogger(cfg.logging.backend, cfg.logging.project, run_name, dict(cfg), out_dir)

    best, best_epoch, step = -1.0, -1, 0
    for epoch in range(tc.epochs):
        model.set_backbone_trainable(epoch >= tc.freeze_backbone_epochs)
        model.train()
        t0, running = time.time(), 0.0
        optim.zero_grad(set_to_none=True)
        for i, (x, mask, y) in enumerate(loaders["train"]):
            x, mask, y = x.to(device), mask.to(device), y.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = criterion(model(x, mask).float(), y) / tc.grad_accum
            scaler.scale(loss).backward()
            if (i + 1) % tc.grad_accum == 0 or i + 1 == len(loaders["train"]):
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optim)
                scaler.update()
                optim.zero_grad(set_to_none=True)
                sched.step()
                step += 1
            running += loss.item() * tc.grad_accum
        train_loss = running / max(1, len(loaders["train"]))
        msg = {"epoch": epoch, "train_loss": train_loss, "epoch_time_s": time.time() - t0}
        if "val" in loaders:
            yt, yp, _ = predict(model, loaders["val"], device)
            m = compute_metrics(yt, yp, labels)
            msg.update({f"val_{k}": m[k] for k in ("accuracy", "macro_f1", "uar")})
            score = m[tc.select_metric]
        else:
            score = -train_loss
        log.info("epoch %d %s", epoch, {k: round(v, 4) if isinstance(v, float) else v for k, v in msg.items()})
        xlog.log(msg, step)
        if score > best:
            best, best_epoch = score, epoch
            model.save(out_dir, labels, extra={"task": task, "sample_rate": cfg.sample_rate,
                                                "best_epoch": epoch, f"val_{tc.select_metric}": score})

    log.info("best epoch %d (%s=%.4f); checkpoint in %s", best_epoch, tc.select_metric, best, out_dir)
    if "test" in loaders:
        model, labels = SSLClassifier.load(out_dir)
        model.to(device)
        evaluate_split(model, labels, loaders["test"], dfs["test"], device, out_dir, "test", xlog, step)
    xlog.finish()
    return out_dir


def evaluate_split(model, labels, loader, df, device, out_dir: Path, name: str, xlog=None, step=0) -> dict:
    yt, yp, probs = predict(model, loader, device)
    m = compute_metrics(yt, yp, labels)
    # Per-corpus breakdown (important: cross-corpus behaviour differs a lot).
    m["per_corpus"] = {}
    for corpus in sorted(df["corpus"].unique()):
        idx = np.where(df["corpus"].to_numpy() == corpus)[0]
        sub = compute_metrics(yt[idx], yp[idx], labels)
        m["per_corpus"][corpus] = {k: sub[k] for k in ("accuracy", "macro_f1", "uar")} | {"n": int(len(idx))}
    save_metrics(m, out_dir / f"metrics_{name}.json")
    save_confusion_matrix(m["confusion_matrix"], labels, out_dir / f"confusion_{name}.png", title=f"{name} ({summary_line(m)})")
    log.info("%s: %s", name, summary_line(m))
    for c, v in m["per_corpus"].items():
        log.info("  %-12s n=%-5d acc=%.4f macro_f1=%.4f uar=%.4f", c, v["n"], v["accuracy"], v["macro_f1"], v["uar"])
    if xlog:
        xlog.log({f"{name}_{k}": m[k] for k in ("accuracy", "macro_f1", "uar")}, step)
    return m


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = add_config_args(argparse.ArgumentParser(description=__doc__)).parse_args()
    train(load_config(args.config, args.overrides))


if __name__ == "__main__":
    main()
