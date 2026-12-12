# Training Guide

This guide takes you from raw datasets to an ONNX model that the real-time pipeline can use.
The task is 5-class speech emotion recognition: **neutral, happy, sad, angry, surprise**.

Fine-tuning needs a GPU. Google Colab (T4) or Kaggle (T4/P100) is enough. Training on a CPU is 20-50x slower and not practical.

**Overview**

1. Get the code onto the GPU machine
2. Install dependencies
3. Download datasets into `data/raw/`
4. Build the manifest
5. Run the baseline
6. Fine-tune the emotion model
7. Check results
8. Export to ONNX and copy to your streaming PC

---

## 1. Get the code onto the GPU machine

Pick one:

- **GitHub (recommended):** push this repo, then `git clone` it in the notebook.
- **Google Drive:** upload the project folder to Drive, mount Drive in Colab, and `cd` into it.

## 2. Install dependencies

In Colab, select **Runtime → Change runtime type → T4 GPU** first.

Colab and Kaggle already ship PyTorch with CUDA. Do not reinstall `torch` or `torchaudio`.

```bash
!git clone https://github.com/<you>/vtuber-affect.git
%cd vtuber-affect
!pip install -q -e . transformers librosa soundfile scikit-learn pandas pyyaml matplotlib \
    onnx onnxruntime onnxscript wandb
```

Optional: mount Google Drive so checkpoints survive disconnects.

```python
from google.colab import drive
drive.mount('/content/drive')
```

Confirm the notebook can see the GPU:

```python
import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))
```

## 3. Download datasets

The project uses three open English corpora. No form and no email are needed.

| Corpus | Folder | Contents | 5 classes | Source |
|---|---|---|---|---|
| RAVDESS | `data/raw/RAVDESS` | 24 speakers, 1440 speech clips | yes | Kaggle `uwrfkaggler/ravdess-emotional-speech-audio` or Zenodo |
| CREMA-D | `data/raw/CREMA-D` | 91 speakers, 7442 clips | no `surprise` | Kaggle `ejlok1/cremad` or GitHub |
| TESS | `data/raw/TESS` | 2 speakers, 2800 clips | yes | Kaggle `ejlok1/toronto-emotional-speech-set-tess` |

Total: 11,682 clips from 117 speakers. RAVDESS has 8 emotions; `fear` and `disgust` are dropped, and `calm` is mapped to `neutral`. CREMA-D has no `surprise`, so surprise comes from RAVDESS and TESS.

The scanners search subfolders recursively, so the extra nesting inside zip files does not matter.
If a corpus folder is missing, it is skipped with a warning.

```bash
!mkdir -p data/raw
!kaggle datasets download -d uwrfkaggler/ravdess-emotional-speech-audio -p data/raw/RAVDESS --unzip
!kaggle datasets download -d ejlok1/cremad -p data/raw/CREMA-D --unzip
!kaggle datasets download -d ejlok1/toronto-emotional-speech-set-tess -p data/raw/TESS --unzip
!find data/raw -name "*.wav" | wc -l     # expect about 11,600
```

All three are free for research. CREMA-D is ODbL. Read each license before commercial use.

If your data is stored somewhere else, override the path:

```bash
--set data.corpora.cremad=/content/drive/MyDrive/datasets/CREMA-D
```

### Optional: ESD

ESD is the best balanced 5-class corpus (17,500 English clips, 3,500 per emotion), but it needs a signed research form and an email to the authors. If you get access later, unpack it and set the path:

```bash
!unzip -q esd.zip -d data/raw/ESD
!ls data/raw/ESD        # expect speaker folders 0001-0020
python -m vtaffect.data.manifests --set data.corpora.esd=data/raw/ESD
```

### Datasets that were considered and dropped

| Dataset | Why it is not used |
|---|---|
| ESD | Best 5-class set, but a signed form and an email are needed. Optional, see above |
| IEMOCAP | Large, needs a signed research release, and `surprise` is very rare |
| SAVEE | 4 male speakers, 480 clips, and the download needs a registration |
| EMO-DB | German, 10 speakers, 535 clips, no `surprise` |
| ShEMO | Persian, 87 speakers, 3000 clips. Good speaker count, wrong language |
| CaFE | French (Canadian), 12 speakers, 936 clips |
| nEMO | Polish, 9 actors, 4481 clips |
| SUBESCO | Bengali, 34 speakers, 7000 clips |
| EMNS | English, Apache 2.0, 1205 clips with `surprise`. Add it if you convert the Parquet files |
| Basis Global Emotions | 10,420 speakers, but access is reviewed by a person, and the download is 168 GB |
| VocalSound, Nonspeech7k, ESC-50, AudioSet | Non-speech sounds. These belong to the cancelled nonverbal branch |

## 4. Build the manifest

```bash
!python -m vtaffect.data.manifests
```

This writes `data/manifests/emotion.csv` and prints a label × split table.
Check that all 5 classes have clips in `train`, `val` and `test`.

How the splits work: each corpus is split by speaker. The speaker list is shuffled with `seed`,
so no speaker appears in two splits. TESS has only 2 speakers, so all of it goes to `train`.
Surprise appears in the test split only through RAVDESS, so expect a wide error bar on that class.

## 5. Baseline (MFCC + SVM)

This step runs on the CPU. Feature extraction takes about 30 min on Colab's 2 vCPUs.

```bash
!python -m vtaffect.train_baseline --set train.task=emotion
```

## 6. Fine-tune

### Sanity run first (~10 min)

```bash
!python -m vtaffect.train --set train.task=emotion --set train.epochs=1 --set train.num_workers=2
```

### Emotion model (~1-1.7 h on a T4)

```bash
!python -m vtaffect.train --set train.task=emotion \
    --set train.backbone=microsoft/wavlm-base-plus \
    --set train.num_workers=2 \
    --set train.output_dir=/content/drive/MyDrive/vtaffect_runs \
    --set logging.backend=wandb
```

### Useful options

| Option | Default | Notes |
|---|---|---|
| `train.backbone` | `microsoft/wavlm-base-plus` | Also try `facebook/hubert-base-ls960`, `facebook/wav2vec2-base` |
| `train.epochs` | `10` | | 
| `train.batch_size` / `train.grad_accum` | `16` / `1` | On CUDA out-of-memory, use `8` / `2` |
| `train.freeze_backbone_epochs` | `1` | Epochs that train only the head |
| `train.lr_backbone` / `train.lr_head` | `3e-5` / `1e-3` | |
| `train.max_seconds` | `4.0` | |
| `train.select_metric` | `uar` | `uar`, `macro_f1` or `accuracy` |
| `train.num_workers` | `4` | Use `2` on Colab |
| `logging.backend` | `none` | `wandb` or `tensorboard` |

Run `wandb login` once before using `logging.backend=wandb`.

### Estimated time (T4, fp16)

| Run | Time |
|---|---|
| Emotion, 10 epochs | ~1-1.7 h |
| 3 backbones | ~3-5 h |
| Large backbones (e.g. WavLM-large) | ~3× slower |

These are estimates. After epoch 1, check `epoch_time_s` in the log and multiply by the number of epochs.

## 7. Check results

Each run writes `<output_dir>/emotion_<backbone>_<timestamp>/`, which contains:

| File | Contents |
|---|---|
| `metrics_test.json` | accuracy, macro-F1, UAR, per-class report, per-corpus breakdown |
| `confusion_test.png` | normalized confusion matrix |
| `model.pt`, `labels.json`, `model_meta.json`, `backbone_config/` | best checkpoint (by validation `select_metric`) |
| `config.json` | full config used for the run |

To re-evaluate a run, or to test it on a different manifest:

```bash
!python -m vtaffect.evaluate --run <run_dir>
!python -m vtaffect.evaluate --run <run_dir> --manifest data/manifests/other.csv
```

UAR (unweighted average recall) is the standard headline metric in speech emotion recognition papers. Report it along with accuracy and macro-F1.
Look at `per_corpus` in `metrics_test.json`: a large gap between RAVDESS and ESD means the model learned the corpus, not the emotion.

## 8. Export to ONNX

```bash
!python -m vtaffect.export_onnx --run <emotion_run_dir> --out runs/emotion/model.onnx --quantize
```

The export checks the ONNX output against PyTorch and prints the CPU inference time.
`--quantize` also writes `model.int8.onnx`, which is smaller and faster on a CPU. Check its accuracy before you use it.

Copy `runs/emotion/` (with `model.onnx` and `labels.json`) to the same path on the PC that runs the avatar, then start the pipeline:

```bash
python -m vtaffect.realtime.run
```

---

## Platform notes

**Colab**
- Free sessions can disconnect after a few hours.
- Set `train.output_dir` to a Drive folder. Each epoch that improves on validation saves a checkpoint.

**Kaggle**
- You get about 30 GPU hours per week, with a 12 h limit per session.
- Add datasets with **Add Input** and point the paths at them, e.g. `--set data.corpora.esd=/kaggle/input/esd`.
- `/kaggle/input` is read-only. Write outputs to `/kaggle/working`:
  `--set data.manifests_dir=/kaggle/working/manifests --set train.output_dir=/kaggle/working/runs`

## Troubleshooting

| Problem | Fix |
|---|---|
| `CUDA out of memory` | `--set train.batch_size=8 --set train.grad_accum=2`, or lower `train.max_seconds` |
| GPU usage is low and epochs are slow | Data loading is the bottleneck. Set `train.num_workers` to the CPU count, or convert all audio to 16 kHz WAV before training |
| `No emotion clips found` | Check the `data.corpora.*` paths, and check the warnings printed by the manifest step |
| `Labels without training data are removed` | A class has no training clips. Check that both corpora were scanned, and that the split kept every class |
| A corpus shows 0 clips | The file naming doesn't match the scanner. Check the matching `scan_*` function in `src/vtaffect/data/manifests.py` |
| ESD scan finds only some speakers | `data.esd_english_only` keeps speakers 0011-0020. Set it to `false` to use the Mandarin speakers too |
| `surprise` scores are low | Only RAVDESS and TESS have `surprise`. The test split has few of those clips. Check the confusion matrix, then add ESD if you get access |

## Smoke test (no datasets needed)

Run this to check that the whole pipeline works, using synthetic audio and a tiny random model (~1 min on a CPU):

```bash
bash scripts/smoke_test.sh
```
