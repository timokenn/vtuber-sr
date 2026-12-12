# VTuber Affect

Pengenalan emosi ucapan (netral, senang, sedih, marah, terkejut) secara real-time untuk menggerakkan ekspresi avatar VTuber (VTube Studio / VSeeFace / Warudo).

```
mic ──► chunk 32 ms ──► VAD ──► buffer ucapan ──► model emosi (ONNX) ──► EMA + histeresis ──► ekspresi (exp3.json)
                                                                                              └──► log latensi per tahap (CSV)
```

## Struktur

```
configs/default.yaml            semua pengaturan (dataset, training, real-time, avatar)
src/vtaffect/
  labels.py                     pemetaan label tiap korpus -> 5 label emosi
  data/manifests.py             scan RAVDESS, CREMA-D, TESS (+ ESD opsional) -> CSV split independen-pembicara
  data/dataset.py               Dataset PyTorch + augmentasi (gain, noise SNR)
  features.py                   MFCC/log-mel (librosa) untuk baseline
  train_baseline.py             baseline SVM / logistic regression (scikit-learn)
  models/ssl_classifier.py      wav2vec 2.0 / HuBERT / WavLM + weighted-layer pooling + head
  train.py, evaluate.py         fine-tuning, metrik (accuracy, macro-F1, UAR, confusion matrix, per korpus)
  export_onnx.py                ekspor ke ONNX (+ kuantisasi int8 opsional) dan verifikasi vs PyTorch
  realtime/                     audio_stream (sounddevice), vad (Silero/WebRTC/energi), engines
                                (ONNX/Torch/emotion2vec/dummy), smoothing, pipeline, run
  avatar/                       mock, vts (pyvts, VTube Studio), vmc (VSeeFace/Warudo), vts_inspect
  latency.py                    log + ringkasan latensi p50/p90/p95/p99
  demo_gradio.py                demo cepat di browser
scripts/smoke_test.sh           uji end-to-end pakai data sintetis (tanpa unduh dataset)
```

## Dataset

Tiga korpus terbuka, total 117 pembicara. Semua bisa diunduh tanpa formulir.

| Korpus | Folder | Isi | 5 kelas | Sumber |
|---|---|---|---|---|
| RAVDESS | `data/raw/RAVDESS` | 24 pembicara, 1440 klip ucapan | ya | Kaggle `uwrfkaggler/ravdess-emotional-speech-audio` atau Zenodo |
| CREMA-D | `data/raw/CREMA-D` | 91 pembicara, 7442 klip | tanpa `surprise` | Kaggle `ejlok1/cremad` atau GitHub |
| TESS | `data/raw/TESS` | 2 pembicara, 2800 klip | ya | Kaggle `ejlok1/toronto-emotional-speech-set-tess` |

RAVDESS punya 8 emosi; `fear` dan `disgust` dibuang, `calm` dipetakan ke `neutral`.
CREMA-D tidak punya `surprise`; kelas itu datang dari RAVDESS dan TESS.
TESS hanya punya 2 pembicara, jadi seluruhnya masuk `train`.

ESD 5 kelas yang seimbang butuh formulir riset. Kalau nanti dapat akses, isi `data.corpora.esd`
(lihat `TRAINING.md`).

## Instalasi

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121   # sesuaikan CUDA
pip install -r requirements.txt
pip install -e .
```

## Alur kerja

```bash
# 0. Uji semua komponen dengan data sintetis (~1 menit, CPU)
bash scripts/smoke_test.sh

# 1. Letakkan dataset di data/raw/ (lihat path di configs/default.yaml), lalu buat manifest
python -m vtaffect.data.manifests

# 2. Baseline klasik
python -m vtaffect.train_baseline --set train.task=emotion

# 3. Fine-tune model SSL (Colab/Kaggle GPU)
python -m vtaffect.train --set train.task=emotion --set train.backbone=microsoft/wavlm-base-plus --set logging.backend=wandb

# 4. Ekspor ke ONNX
python -m vtaffect.export_onnx --run runs/emotion_wavlm-base-plus_<timestamp> --out runs/emotion/model.onnx --quantize

# 5. Real-time (avatar mock dulu, lalu VTube Studio)
python -m vtaffect.realtime.run --list-devices
python -m vtaffect.realtime.run --device 1
python -m vtaffect.avatar.vts_inspect            # lihat nama ekspresi model Live2D
python -m vtaffect.realtime.run --set avatar.backend=vts

# 6. Ringkasan latensi
python -m vtaffect.latency logs/latency.csv

# Demo cepat
python -m vtaffect.demo_gradio
```

Tanpa model terlatih, emosi bisa memakai `--set "realtime.engines.emotion={type: emotion2vec}"`
(perlu `pip install funasr modelscope`) atau `type: dummy`.

## Catatan desain

- **Lima kelas.** `neutral`, `happy`, `sad`, `angry`, `surprise`. Label lain dibuang di `labels.py`.
- **Split independen-pembicara.** RAVDESS dan CREMA-D dibagi per pembicara (grup pembicara diacak dengan seed),
  jadi tidak ada pembicara yang muncul di dua split. TESS hanya 2 pembicara, jadi selalu `train`.
- **Metrik utama UAR** (unweighted average recall), standar di paper SER, plus accuracy, macro-F1,
  confusion matrix, dan rincian per korpus.
- **Latensi.** `e2e_ms` = waktu sampel terakhir masuk ADC (estimasi dari sounddevice) sampai VTube Studio
  membalas request. Waktu render avatar tidak termasuk.
- **Worker model** membuang jendela baru bila model masih sibuk, jadi latensi tidak menumpuk.
- VTube Studio mereset parameter injeksi bila tidak ada data >1 detik; pipeline mengirim keepalive tiap 0,5 detik.
