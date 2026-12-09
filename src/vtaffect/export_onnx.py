"""Export a trained run to ONNX (raw 16 kHz waveform in, class probabilities out) and verify it.

Usage:
    python -m vtaffect.export_onnx --run runs/emotion_... [--out runs/emotion/model.onnx] [--quantize]
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from vtaffect.models.ssl_classifier import SSLClassifier


class _ProbWrapper(torch.nn.Module):
    def __init__(self, model: SSLClassifier):
        super().__init__()
        self.model = model

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.model(waveform), dim=-1)


def export(run_dir: str, out_path: str | None = None, seconds: float = 2.0, opset: int = 17,
           quantize: bool = False) -> Path:
    run = Path(run_dir)
    model, labels = SSLClassifier.load(run)
    wrapper = _ProbWrapper(model).eval()
    out = Path(out_path) if out_path else run / "model.onnx"
    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, int(16000 * seconds)) * 0.1
    kwargs = dict(input_names=["waveform"], output_names=["probs"],
                  dynamic_axes={"waveform": {0: "batch", 1: "samples"}, "probs": {0: "batch"}},
                  opset_version=opset, do_constant_folding=True)
    try:
        torch.onnx.export(wrapper, (dummy,), str(out), dynamo=False, **kwargs)
    except TypeError:  # older torch without the dynamo kwarg
        torch.onnx.export(wrapper, (dummy,), str(out), **kwargs)
    # Keep labels next to the ONNX file so the realtime engine can find them.
    if (run / "labels.json").resolve() != (out.parent / "labels.json").resolve():
        shutil.copy(run / "labels.json", out.parent / "labels.json")

    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        q = out.with_name(out.stem + ".int8.onnx")
        quantize_dynamic(str(out), str(q), weight_type=QuantType.QInt8)
        print(f"int8 model: {q}")

    verify(wrapper, out, labels)
    return out


def verify(wrapper, onnx_path: Path, labels) -> None:
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    for seconds in (1.0, 2.0, 3.3):
        x = (np.random.randn(1, int(16000 * seconds)) * 0.1).astype(np.float32)
        with torch.no_grad():
            ref = wrapper(torch.from_numpy(x)).numpy()
        t0 = time.perf_counter()
        got = sess.run(None, {"waveform": x})[0]
        dt = (time.perf_counter() - t0) * 1000
        print(f"{seconds:.1f}s input: max|torch-onnx|={np.abs(ref - got).max():.2e}  onnx cpu {dt:.1f} ms")
    print(f"exported {onnx_path} labels={labels}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--quantize", action="store_true", help="also write a dynamic int8 model")
    a = ap.parse_args()
    export(a.run, a.out, opset=a.opset, quantize=a.quantize)


if __name__ == "__main__":
    main()
