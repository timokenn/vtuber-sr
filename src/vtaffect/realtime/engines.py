"""Inference engines with a common interface: ``predict(wav: np.ndarray) -> dict[label, prob]``."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from vtaffect.labels import AUDIOSET_ONTOLOGY

log = logging.getLogger(__name__)


class Engine:
    labels: list[str]

    def predict(self, wav: np.ndarray) -> dict[str, float]:
        raise NotImplementedError

    def warmup(self, seconds: float = 1.0) -> None:
        self.predict(np.zeros(int(16000 * seconds), dtype=np.float32))


class OnnxEngine(Engine):
    """ONNX model exported by vtaffect.export_onnx (input 'waveform' (1, T) -> 'probs')."""

    def __init__(self, path: str, labels_from: str | None = None, threads: int = 2):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        avail = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        self.sess = ort.InferenceSession(path, so, providers=providers)
        labels_path = Path(labels_from) if labels_from else Path(path).with_name("labels.json")
        self.labels = json.loads(labels_path.read_text(encoding="utf-8"))
        log.info("ONNX engine %s providers=%s labels=%s", path, self.sess.get_providers(), self.labels)

    def predict(self, wav: np.ndarray) -> dict[str, float]:
        probs = self.sess.run(None, {"waveform": wav.astype(np.float32)[None, :]})[0][0]
        return dict(zip(self.labels, probs.tolist()))


class TorchEngine(Engine):
    """Directly use a training run directory (slower than ONNX on CPU, handy for debugging)."""

    def __init__(self, path: str, **_):
        import torch
        from vtaffect.models.ssl_classifier import SSLClassifier
        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.labels = SSLClassifier.load(path)
        self.model.to(self.device)

    def predict(self, wav: np.ndarray) -> dict[str, float]:
        with self.torch.no_grad():
            x = self.torch.from_numpy(wav.astype(np.float32))[None].to(self.device)
            p = self.torch.softmax(self.model(x), dim=-1)[0].cpu().numpy()
        return dict(zip(self.labels, p.tolist()))


class ASTEngine(Engine):
    """Zero-shot nonverbal detection with the AudioSet-finetuned Audio Spectrogram Transformer.

    AudioSet is multi-label (sigmoid). Ontology classes are max-pooled into unified labels.
    """

    def __init__(self, model: str = "MIT/ast-finetuned-audioset-10-10-0.4593", max_length: int = 128, **_):
        import torch
        from transformers import ASTFeatureExtractor, ASTForAudioClassification
        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # max_length=128 frames (~1.28 s) instead of 1024 makes inference ~6x cheaper for short windows.
        self.fe = ASTFeatureExtractor.from_pretrained(model, max_length=max_length)
        self.model = ASTForAudioClassification.from_pretrained(model).to(self.device).eval()
        id2label = self.model.config.id2label
        self.groups: dict[str, list[int]] = {}
        for i, name in id2label.items():
            if name in AUDIOSET_ONTOLOGY:
                self.groups.setdefault(AUDIOSET_ONTOLOGY[name], []).append(int(i))
        self.labels = sorted(self.groups) + ["other"]

    def predict(self, wav: np.ndarray) -> dict[str, float]:
        feats = self.fe(wav, sampling_rate=16000, return_tensors="pt")
        with self.torch.no_grad():
            logits = self.model(**{k: v.to(self.device) for k, v in feats.items()}).logits[0]
        p = self.torch.sigmoid(logits).cpu().numpy()
        out = {lab: float(p[idx].max()) for lab, idx in self.groups.items()}
        out["other"] = float(max(0.0, 1.0 - max(out.values())))
        return out


class Emotion2VecEngine(Engine):
    """emotion2vec+ via FunASR (pip install funasr modelscope). Zero-shot, 9 classes."""

    MAP = {"angry": "angry", "disgusted": "disgust", "fearful": "fear", "happy": "happy",
           "neutral": "neutral", "sad": "sad", "surprised": "surprise", "other": "other", "<unk>": "other"}

    def __init__(self, model: str = "iic/emotion2vec_plus_base", **_):
        from funasr import AutoModel
        self.model = AutoModel(model=model, disable_update=True)
        self.labels = sorted(set(self.MAP.values()))

    def predict(self, wav: np.ndarray) -> dict[str, float]:
        res = self.model.generate(wav.astype(np.float32), granularity="utterance", extract_embedding=False)[0]
        out = {l: 0.0 for l in self.labels}
        for raw, score in zip(res["labels"], res["scores"]):
            key = self.MAP.get(str(raw).split("/")[-1].strip(), "other")
            out[key] += float(score)
        return out


class DummyEngine(Engine):
    """Random-but-stable predictions; lets you test the avatar pipeline without any model."""

    def __init__(self, labels: list[str], seed: int = 0, **_):
        self.labels = list(labels)
        self.rng = np.random.default_rng(seed)

    def predict(self, wav: np.ndarray) -> dict[str, float]:
        logits = self.rng.normal(size=len(self.labels)) * 2.0
        p = np.exp(logits) / np.exp(logits).sum()
        return dict(zip(self.labels, p.tolist()))


def build_engine(spec: dict, default_labels: list[str]) -> Engine:
    spec = dict(spec)
    kind = spec.pop("type")
    if kind == "onnx":
        return OnnxEngine(**spec)
    if kind == "torch":
        return TorchEngine(**spec)
    if kind == "ast":
        return ASTEngine(**spec)
    if kind == "emotion2vec":
        return Emotion2VecEngine(**spec)
    if kind == "dummy":
        return DummyEngine(spec.pop("labels", default_labels), **spec)
    raise ValueError(f"unknown engine type {kind!r}")
