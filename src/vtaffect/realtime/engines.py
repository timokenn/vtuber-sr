"""Inference engines with a common interface: ``predict(wav: np.ndarray) -> dict[label, prob]``."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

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


class Emotion2VecEngine(Engine):
    """emotion2vec+ via FunASR (pip install funasr modelscope). Zero-shot, mapped to the 5 classes."""

    MAP = {"angry": "angry", "happy": "happy", "neutral": "neutral",
           "sad": "sad", "surprised": "surprise", "other": "other", "<unk>": "other"}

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
    if kind == "emotion2vec":
        return Emotion2VecEngine(**spec)
    if kind == "dummy":
        return DummyEngine(spec.pop("labels", default_labels), **spec)
    raise ValueError(f"unknown engine type {kind!r}")
