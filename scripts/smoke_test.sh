#!/usr/bin/env bash
# End-to-end smoke test on synthetic data with a tiny random backbone (CPU, ~1-2 min, no downloads).
# Checks that manifests -> baseline -> training -> ONNX export -> real-time replay all run.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=${PY:-python}

$PY scripts/make_fake_corpora.py data/fake

COMMON=(
  --set data.manifests_dir=data/fake_manifests
  --set data.corpora.ravdess=data/fake/RAVDESS
  --set data.corpora.cremad=data/fake/CREMA-D
  --set data.corpora.tess=data/fake/TESS
  --set data.corpora.iemocap=null
  --set data.corpora.vocalsound=data/fake/VocalSound
  --set data.corpora.nonspeech7k=null
  --set data.corpora.esc50=data/fake/ESC-50
  --set data.corpora.audioset=null
  --set data.nonverbal_speech_samples=60
  --set train.output_dir=runs/smoke
  --set train.num_workers=0
)
TRAIN=(--set train.backbone=tiny-random --set train.init_random_backbone=true
       --set train.epochs=2 --set train.batch_size=8 --set train.max_seconds=1.5)

$PY -m vtaffect.data.manifests "${COMMON[@]}"
$PY -m vtaffect.train_baseline "${COMMON[@]}" --set train.task=emotion
$PY -m vtaffect.train "${COMMON[@]}" "${TRAIN[@]}" --set train.task=emotion
$PY -m vtaffect.train "${COMMON[@]}" "${TRAIN[@]}" --set train.task=nonverbal

EMO_RUN=$(ls -d runs/smoke/emotion_tiny-random_* | tail -1)
NV_RUN=$(ls -d runs/smoke/nonverbal_tiny-random_* | tail -1)
$PY -m vtaffect.evaluate --run "$EMO_RUN"
$PY -m vtaffect.export_onnx --run "$EMO_RUN" --out runs/smoke/emotion/model.onnx
$PY -m vtaffect.export_onnx --run "$NV_RUN" --out runs/smoke/nonverbal/model.onnx

$PY -m vtaffect.realtime.run --file data/fake/stream.wav \
  --set realtime.vad=energy --set avatar.backend=mock \
  --set realtime.latency_log=logs/smoke_latency.csv \
  --set "realtime.engines.emotion={type: onnx, path: runs/smoke/emotion/model.onnx}" \
  --set "realtime.engines.nonverbal={type: onnx, path: runs/smoke/nonverbal/model.onnx}" \
  --set realtime.smoothing.min_confidence=0.0 --set realtime.nonverbal_threshold=0.0
echo "SMOKE TEST OK"
