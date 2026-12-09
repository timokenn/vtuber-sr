# VTuber Affect

Pengenalan emosi ucapan + deteksi suara non-verbal (tawa, batuk, bersin, desah, tepuk tangan, siul, dll.) secara real-time untuk menggerakkan ekspresi avatar VTuber (VTube Studio / VSeeFace / Warudo).

```
mic ──► chunk 32 ms ──► VAD ──► buffer ucapan ──► model emosi (ONNX) ──► EMA + histeresis ──► ekspresi (exp3.json)
              │                                                                                    │
              └──► jendela geser 1 s ──► model non-verbal ──► ambang + cooldown ──► hotkey animasi ─┘
                                                                         └──► log latensi per tahap (CSV)
```

## Struktur

```
configs/default.yaml            semua pengaturan (dataset, training, real-time, avatar)
src/vtaffect/
  labels.py                     pemetaan label tiap korpus -> label terpadu
  data/manifests.py             scan RAVDESS, CREMA-D, TESS, IEMOCAP, VocalSound, Nonspeech7k, ESC-50, AudioSet -> CSV
  data/dataset.py               Dataset PyTorch + augmentasi (gain, noise SNR)
  features.py                   MFCC/log-mel (librosa) untuk baseline
  train_baseline.py             baseline SVM / logistic regression (scikit-learn)
  models/ssl_classifier.py      wav2vec 2.0 / HuBERT / WavLM + weighted-layer pooling + head
  train.py, evaluate.py         fine-tuning, metrik (accuracy, macro-F1, UAR, confusion matrix, per korpus)
  export_onnx.py                ekspor ke ONNX (+ kuantisasi int8 opsional) dan verifikasi vs PyTorch
  realtime/                     audio_stream (sounddevice), vad (Silero/WebRTC/energi), engines
                                (ONNX/Torch/AST/emotion2vec/dummy), smoothing, pipeline, run
  avatar/                       mock, vts (pyvts, VTube Studio), vmc (VSeeFace/Warudo), vts_inspect
  latency.py                    log + ringkasan latensi p50/p90/p95/p99
  demo_gradio.py                demo cepat di browser
scripts/smoke_test.sh           uji end-to-end pakai data sintetis (tanpa unduh dataset)
```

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
python -m vtaffect.train --set train.task=nonverbal --set train.max_seconds=2.0

# 4. Ekspor ke ONNX
python -m vtaffect.export_onnx --run runs/emotion_wavlm-base-plus_<timestamp> --out runs/emotion/model.onnx --quantize

# 5. Real-time (avatar mock dulu, lalu VTube Studio)
python -m vtaffect.realtime.run --list-devices
python -m vtaffect.realtime.run --device 1
python -m vtaffect.avatar.vts_inspect            # lihat nama hotkey/ekspresi model Live2D
python -m vtaffect.realtime.run --set avatar.backend=vts

# 6. Ringkasan latensi
python -m vtaffect.latency logs/latency.csv

# Demo cepat
python -m vtaffect.demo_gradio
```

Tanpa model terlatih: deteksi non-verbal default memakai AST (AudioSet) secara zero-shot, dan emosi bisa memakai
`--set "realtime.engines.emotion={type: emotion2vec}"` (perlu `pip install funasr modelscope`) atau `type: dummy`.

## Catatan desain

- **Split independen-pembicara.** RAVDESS/CREMA-D/VocalSound dibagi per pembicara, IEMOCAP per sesi (1-3 train, 4 val, 5 test), ESC-50 per fold (4 val, 5 test). TESS hanya punya 2 pembicara, jadi dipakai untuk train saja.
- **Kelas `speech` di tugas non-verbal.** Ucapan biasa dari korpus emosi dimasukkan sebagai kelas negatif agar detektor tidak terpicu saat orang bicara normal.
- **Metrik utama UAR** (unweighted average recall), standar di paper SER, plus accuracy, macro-F1, confusion matrix, dan rincian per korpus.
- **Latensi.** `e2e_ms` = waktu sampel terakhir masuk ADC (estimasi dari sounddevice) sampai VTube Studio membalas request. Waktu render avatar tidak termasuk; ukur dengan uji tepuk di OBS (lihat to-do).
- **Worker per model** membuang jendela baru bila model masih sibuk, jadi latensi tidak menumpuk.
- VTube Studio mereset parameter injeksi bila tidak ada data >1 detik; pipeline mengirim keepalive tiap 0,5 detik.
