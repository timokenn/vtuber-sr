"""Classical baseline: MFCC/log-mel statistics + scikit-learn (SVM-RBF and logistic regression).

Usage:
    python -m vtaffect.train_baseline --set train.task=emotion
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from vtaffect.audio import load_audio, peak_normalize
from vtaffect.config import add_config_args, load_config, seed_everything
from vtaffect.data.dataset import read_manifest
from vtaffect.features import mfcc_stats
from vtaffect.metrics import compute_metrics, save_confusion_matrix, save_metrics, summary_line

log = logging.getLogger(__name__)


def _feat(path: str, offset: float, sr: int, max_s: float) -> np.ndarray:
    wav = load_audio(path, sr, offset=offset or 0.0, duration=max_s)
    if len(wav) < sr // 2:
        wav = np.pad(wav, (0, sr // 2 - len(wav)))
    return mfcc_stats(peak_normalize(wav), sr)


def featurize(df, sr: int, max_s: float, n_jobs: int = -1) -> np.ndarray:
    offsets = df["offset"].fillna(0.0).tolist()
    return np.stack(Parallel(n_jobs=n_jobs)(delayed(_feat)(p, o, sr, max_s) for p, o in zip(df["path"], offsets)))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = add_config_args(argparse.ArgumentParser(description=__doc__)).parse_args()
    cfg = load_config(args.config, args.overrides)
    seed_everything(cfg.seed)
    task = cfg.train.task
    labels = list(cfg.labels[task])
    manifest = Path(cfg.data.manifests_dir) / f"{task}.csv"
    dfs = {s: read_manifest(str(manifest), s, labels) for s in ("train", "test")}
    labels = [l for l in labels if (dfs["train"]["label"] == l).any()]
    l2i = {l: i for i, l in enumerate(labels)}
    dfs = {s: d[d["label"].isin(labels)].reset_index(drop=True) for s, d in dfs.items()}

    t0 = time.time()
    X = {s: featurize(d, cfg.sample_rate, cfg.train.max_seconds) for s, d in dfs.items()}
    y = {s: d["label"].map(l2i).to_numpy() for s, d in dfs.items()}
    log.info("features %s in %.1fs", {s: x.shape for s, x in X.items()}, time.time() - t0)

    out_dir = Path(cfg.train.output_dir) / f"{task}_baseline_{time.strftime('%Y%m%d-%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    models = {
        "svm_rbf": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", class_weight="balanced")),
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
    }
    summary = {}
    for name, clf in models.items():
        clf.fit(X["train"], y["train"])
        m = compute_metrics(y["test"], clf.predict(X["test"]), labels)
        summary[name] = {k: m[k] for k in ("accuracy", "macro_f1", "uar")}
        save_metrics(m, out_dir / f"metrics_test_{name}.json")
        save_confusion_matrix(m["confusion_matrix"], labels, out_dir / f"confusion_test_{name}.png",
                              title=f"{name} ({summary_line(m)})")
        joblib.dump({"model": clf, "labels": labels}, out_dir / f"{name}.joblib")
        log.info("%s test: %s", name, summary_line(m))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("saved to %s", out_dir)


if __name__ == "__main__":
    main()
