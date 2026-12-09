"""Scan raw corpora and write unified CSV manifests with speaker-independent splits.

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


_IEMOCAP_LINE = re.compile(r"^\[(\d+\.\d+)\s*-\s*(\d+\.\d+)\]\s+(\S+)\s+(\S+)\s+")


def scan_iemocap(root: Path, allowed: list[str]) -> list[dict]:
    rows = []
    for txt in sorted(root.glob("Session*/dialog/EmoEvaluation/*.txt")):
        session = txt.parents[2].name                     # Session1
        for line in txt.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = _IEMOCAP_LINE.match(line)
            if not m:
                continue
            utt, raw = m.group(3), m.group(4)
            label = L.map_label(L.IEMOCAP_EMOTION, raw, allowed)
            if not label:
                continue
            dialog = utt.rsplit("_", 1)[0]
            wav = root / session / "sentences" / "wav" / dialog / f"{utt}.wav"
            if not wav.exists():
                continue
            speaker = f"iemocap_{utt[:5]}{utt.rsplit('_', 1)[1][0]}"   # e.g. Ses01M
            rows.append(_row(wav, label, "iemocap", speaker, split=_iemocap_split(session)))
    return rows


def _iemocap_split(session: str) -> str:
    # Session-based split (speaker independent): 1-3 train, 4 val, 5 test.
    # For leave-one-session-out CV, rewrite this column per fold.
    return {"Session4": "val", "Session5": "test"}.get(session, "train")


# ------------------------------------------------------------------ nonverbal corpora
def scan_vocalsound(root: Path, allowed: list[str]) -> list[dict]:
    rows = []
    for p in _audio_files(root):
        parts = p.stem.split("_")
        if len(parts) < 2:
            continue
        label = L.map_label(L.VOCALSOUND, parts[-1], allowed, fallback="other")
        if label:
            rows.append(_row(p, label, "vocalsound", f"vocalsound_{parts[0]}"))
    return rows


def scan_nonspeech7k(root: Path, allowed: list[str]) -> list[dict]:
    """Reads the metadata CSVs if present, otherwise infers label from folder/filename."""
    by_name: dict[str, str] = {}
    for csv_path in root.rglob("*.csv"):
        try:
            df = pd.read_csv(csv_path)
        except Exception:  # noqa: BLE001
            continue
        fcol = next((c for c in df.columns if "file" in c.lower() or "name" in c.lower()), None)
        ccol = next((c for c in df.columns if "class" in c.lower() or "label" in c.lower()), None)
        if fcol and ccol and fcol != ccol:
            for f, c in zip(df[fcol].astype(str), df[ccol].astype(str)):
                by_name[Path(f).name] = c.strip().lower()
    rows = []
    for p in _audio_files(root):
        raw = by_name.get(p.name)
        if raw is None:
            tokens = [p.parent.name.lower()] + re.split(r"[_\-\s\d]+", p.stem.lower())
            raw = next((t for t in tokens if t in L.NONSPEECH7K), None)
        if raw is None:
            continue
        label = L.map_label(L.NONSPEECH7K, raw, allowed, fallback="other")
        split = "test" if "test" in {q.lower() for q in p.parts} else None
        if label:
            # No speaker IDs are published; use the file as the group.
            rows.append(_row(p, label, "nonspeech7k", f"ns7k_{p.stem}", split=split))
    return rows


def scan_esc50(root: Path, allowed: list[str]) -> list[dict]:
    meta = root / "meta" / "esc50.csv"
    if not meta.exists():
        log.warning("ESC-50 meta not found at %s", meta)
        return []
    df = pd.read_csv(meta)
    rows = []
    for r in df.itertuples():
        label = L.map_label(L.ESC50, r.category, allowed, fallback="other")
        if not label:
            continue
        split = {4: "val", 5: "test"}.get(int(r.fold), "train")
        rows.append(_row(root / "audio" / r.filename, label, "esc50", f"esc50_{r.src_file}", split=split))
    return rows


def scan_audioset(root: Path, allowed: list[str]) -> list[dict]:
    """Folder-per-class layout: <root>/<class>/<clip>.wav (clip names = YouTube IDs)."""
    rows = []
    for p in _audio_files(root):
        label = L.map_label(L.AUDIOSET_FOLDERS, p.parent.name, allowed, fallback="other")
        if label:
            rows.append(_row(p, label, "audioset", f"audioset_{p.stem.split('_')[0]}"))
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
    emo_labels, nv_labels = list(cfg.labels.emotion), list(cfg.labels.nonverbal)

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

    emo = (_maybe("ravdess", scan_ravdess, emo_labels, dc.get("ravdess_include_song", False))
           + _maybe("cremad", scan_cremad, emo_labels)
           + _maybe("tess", scan_tess, emo_labels)
           + _maybe("iemocap", scan_iemocap, emo_labels))
    # TESS has only 2 speakers: keep it in train so test scores stay speaker independent.
    assign_group_splits(emo, dc.val_ratio, dc.test_ratio, cfg.seed, train_only_corpora=("tess",))

    nv = (_maybe("vocalsound", scan_vocalsound, nv_labels)
          + _maybe("nonspeech7k", scan_nonspeech7k, nv_labels)
          + _maybe("esc50", scan_esc50, nv_labels)
          + _maybe("audioset", scan_audioset, nv_labels))
    assign_group_splits(nv, dc.val_ratio, dc.test_ratio, cfg.seed)

    # Add normal speech as a negative "speech" class for the nonverbal detector,
    # reusing the emotion split assignment so no speaker leaks across splits.
    if "speech" in nv_labels and emo:
        k = min(int(dc.get("nonverbal_speech_samples", 3000)), len(emo))
        sample = random.Random(cfg.seed).sample(emo, k)
        nv += [{**r, "label": "speech"} for r in sample]

    out_dir = Path(dc.manifests_dir)
    paths = {}
    for task, rows in (("emotion", emo), ("nonverbal", nv)):
        if not rows:
            log.warning("No %s clips found; check data.corpora paths", task)
            continue
        _fill_durations(rows)
        paths[task] = out_dir / f"{task}.csv"
        write_manifest(rows, paths[task])
        df = pd.DataFrame(rows)
        log.info("%s manifest -> %s\n%s", task, paths[task],
                 pd.crosstab(df["label"], df["split"]).to_string())
    return paths


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = add_config_args(argparse.ArgumentParser(description=__doc__)).parse_args()
    build_manifests(load_config(args.config, args.overrides))


if __name__ == "__main__":
    main()
