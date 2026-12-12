"""Scan the raw corpora and write a unified emotion manifest CSV with speaker-independent splits.

Output columns: path, label, corpus, speaker, split, offset, duration
``offset``/``duration`` are seconds (duration may be empty when unknown).

Usage:
    python -m vtaffect.data.manifests --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import csv
import logging
import random
import re
from pathlib import Path

import pandas as pd

from vtaffect import labels as L
from vtaffect.config import add_config_args, load_config

log = logging.getLogger(__name__)
AUDIO_EXT = {".wav", ".flac", ".mp3", ".ogg"}


def _audio_files(root: Path):
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in AUDIO_EXT)


def _row(path, label, corpus, speaker, split=None, offset=0.0, duration=None):
    return {"path": str(path), "label": label, "corpus": corpus, "speaker": str(speaker),
            "split": split, "offset": offset, "duration": duration}


# ------------------------------------------------------------------ emotion corpora
def scan_ravdess(root: Path, allowed: list[str], include_song: bool = False) -> list[dict]:
    rows = []
    for p in _audio_files(root):
        parts = p.stem.split("-")
        if len(parts) != 7:
            continue
        modality, channel, emo, _intensity, _stmt, _rep, actor = parts
        if modality != "03":            # 03 = audio-only
            continue
        if channel == "02" and not include_song:
            continue
        label = L.map_label(L.RAVDESS_EMOTION, emo, allowed)
        if label:
            rows.append(_row(p, label, "ravdess", f"ravdess_{actor}"))
    return rows


def scan_cremad(root: Path, allowed: list[str]) -> list[dict]:
    rows = []
    for p in _audio_files(root):
        parts = p.stem.split("_")
        if len(parts) < 3:
            continue
        label = L.map_label(L.CREMAD_EMOTION, parts[2], allowed)
        if label:
            rows.append(_row(p, label, "cremad", f"cremad_{parts[0]}"))
    return rows


def scan_tess(root: Path, allowed: list[str]) -> list[dict]:
    rows = []
    for p in _audio_files(root):
        stem = p.stem.lower()
        speaker = stem.split("_")[0].upper()            # OAF / YAF
        raw = stem.split("_", 2)[-1] if stem.count("_") >= 2 else stem.split("_")[-1]
        label = L.map_label(L.TESS_EMOTION, raw, allowed)
        if label is None:                                # fall back to folder name e.g. YAF_pleasant_surprised
            folder = p.parent.name.lower().split("_", 1)[-1]
            label = L.map_label(L.TESS_EMOTION, folder, allowed)
        if label:
            rows.append(_row(p, label, "tess", f"tess_{speaker}"))
    return rows


def scan_esd(root: Path, allowed: list[str], english_only: bool = True) -> list[dict]:
    """ESD layout: <speaker 0001-0020>/<Emotion>/<speaker>_<utterance>.wav.

    The emotion and the speaker id are read from any path component or filename token,
    so the extra ``train``/``test`` folders and the flat transcript folders both work.
    """
    rows = []
    for p in _audio_files(root):
        tokens = [t for part in p.relative_to(root).parts for t in re.split(r"[_\-\s.]+", part.lower())]
        raw = next((t for t in tokens if t in L.ESD_EMOTION), None)
        if raw is None:
            continue
        speaker = next((t for t in tokens if re.fullmatch(r"\d{4}", t)), p.stem)
        if english_only and speaker.isdigit() and not 11 <= int(speaker) <= 20:
            continue
        label = L.map_label(L.ESD_EMOTION, raw, allowed)
        if label:
            rows.append(_row(p, label, "esd", f"esd_{speaker}"))
    return rows


# ------------------------------------------------------------------ splitting
def assign_group_splits(rows: list[dict], val_ratio: float, test_ratio: float, seed: int,
                        train_only_corpora: tuple[str, ...] = ()) -> None:
    """Fill missing ``split`` per corpus so that no speaker appears in two splits."""
    by_corpus: dict[str, list[dict]] = {}
    for r in rows:
        by_corpus.setdefault(r["corpus"], []).append(r)
    for corpus, items in by_corpus.items():
        pending = [r for r in items if not r["split"]]
        if not pending:
            continue
        if corpus in train_only_corpora:
            for r in pending:
                r["split"] = "train"
            continue
        has_test = any(r["split"] == "test" for r in items)
        groups = sorted({r["speaker"] for r in pending})
        random.Random(f"{seed}-{corpus}").shuffle(groups)
        n = len(groups)
        n_test = 0 if has_test else max(1, round(n * test_ratio)) if n >= 3 else 0
        n_val = max(1, round(n * val_ratio)) if n - n_test >= 2 else 0
        split_of = {}
        for i, g in enumerate(groups):
            split_of[g] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
        for r in pending:
            r["split"] = split_of[r["speaker"]]


def _fill_durations(rows: list[dict]) -> None:
    try:
        import soundfile as sf
    except ImportError:
        return
    for r in rows:
        if r["duration"] is None:
            try:
                r["duration"] = round(sf.info(r["path"]).duration, 3)
            except Exception:  # noqa: BLE001  (mp3 etc.)
                r["duration"] = ""


def write_manifest(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "corpus", "speaker", "split", "offset", "duration"])
        w.writeheader()
        w.writerows(rows)


def build_manifests(cfg) -> dict[str, Path]:
    dc = cfg.data
    corpora = dc.corpora
    allowed = list(cfg.labels.emotion)

    def _maybe(name, fn, *args):
        root = corpora.get(name)
        if not root:
            return []
        root = Path(root)
        if not root.exists():
            log.warning("[%s] path %s does not exist, skipped", name, root)
            return []
        rows = fn(root, *args)
        log.info("[%s] %d clips", name, len(rows))
        return rows

    emo = (_maybe("ravdess", scan_ravdess, allowed, dc.get("ravdess_include_song", False))
           + _maybe("cremad", scan_cremad, allowed)
           + _maybe("tess", scan_tess, allowed)
           + _maybe("esd", scan_esd, allowed, dc.get("esd_english_only", True)))
    # TESS has only 2 speakers: keep it in train so test scores stay speaker independent.
    assign_group_splits(emo, dc.val_ratio, dc.test_ratio, cfg.seed, train_only_corpora=("tess",))

    if not emo:
        log.warning("No emotion clips found; check data.corpora paths")
        return {}
    _fill_durations(emo)
    path = Path(dc.manifests_dir) / "emotion.csv"
    write_manifest(emo, path)
    df = pd.DataFrame(emo)
    log.info("emotion manifest -> %s\n%s", path, pd.crosstab(df["label"], df["split"]).to_string())
    return {"emotion": path}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = add_config_args(argparse.ArgumentParser(description=__doc__)).parse_args()
    build_manifests(load_config(args.config, args.overrides))


if __name__ == "__main__":
    main()
