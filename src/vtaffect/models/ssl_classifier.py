"""Self-supervised speech backbone (wav2vec 2.0 / HuBERT / WavLM) + light classification head.

* learnable weighted sum over all transformer layers (SUPERB style)
* masked mean pooling over time
* waveform normalisation done inside forward(), so the exported ONNX graph takes raw audio
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel


def _tiny_config():
    """Very small randomly initialised WavLM config, for offline smoke tests only."""
    from transformers import WavLMConfig
    return WavLMConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=2, intermediate_size=128,
                       conv_dim=(32, 32, 32), conv_stride=(5, 4, 4), conv_kernel=(10, 4, 4),
                       num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=4, num_buckets=32,
                       max_bucket_distance=100)


class SSLClassifier(nn.Module):
    def __init__(self, backbone: str, num_labels: int, head_hidden: int = 256, dropout: float = 0.2,
                 normalize_input: bool | None = None, pretrained: bool = True, hf_config=None):
        super().__init__()
        if backbone == "tiny-random":
            hf_config, pretrained = _tiny_config(), False
        if pretrained:
            self.backbone = AutoModel.from_pretrained(backbone)
        else:
            self.backbone = AutoModel.from_config(hf_config or AutoConfig.from_pretrained(backbone))
        cfg = self.backbone.config
        self.backbone.config.output_hidden_states = True
        # LayerDrop skips whole layers in train mode, which changes the number of hidden states
        # and breaks the layer-weighted sum. Disable it (standard for downstream fine-tuning).
        if hasattr(cfg, "layerdrop"):
            cfg.layerdrop = 0.0
        # Models with group-norm feature extractors (wav2vec2-base, wavlm-base(+)) were trained
        # without attention masks; HF recommends zero padding only for them.
        self.use_backbone_mask = getattr(cfg, "feat_extract_norm", "layer") == "layer"
        if normalize_input is None:
            normalize_input = True if backbone == "tiny-random" else self._default_normalize(backbone)
        self.normalize_input = normalize_input
        # Count hidden states with a probe pass (differs between transformers versions/models).
        self.backbone.eval()
        with torch.no_grad():
            probe = self.backbone(torch.zeros(1, 16000), output_hidden_states=True)
        n_layers = len(probe.hidden_states)
        self.layer_weights = nn.Parameter(torch.zeros(n_layers))
        self.head = nn.Sequential(
            nn.LayerNorm(cfg.hidden_size),
            nn.Dropout(dropout),
            nn.Linear(cfg.hidden_size, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, num_labels),
        )
        self.meta = {"backbone": backbone, "num_labels": num_labels, "head_hidden": head_hidden,
                     "dropout": dropout, "normalize_input": normalize_input}

    @staticmethod
    def _default_normalize(backbone: str) -> bool:
        try:
            from transformers import AutoFeatureExtractor
            return bool(getattr(AutoFeatureExtractor.from_pretrained(backbone), "do_normalize", True))
        except Exception:  # noqa: BLE001
            return True

    # ---------------------------------------------------------------- freezing
    def freeze_feature_encoder(self) -> None:
        fe = getattr(self.backbone, "feature_extractor", None)
        if fe is not None:
            for p in fe.parameters():
                p.requires_grad = False

    def set_backbone_trainable(self, trainable: bool) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = trainable
        if trainable:
            self.freeze_feature_encoder()  # CNN encoder stays frozen (standard practice)

    def backbone_parameters(self):
        return [p for p in self.backbone.parameters()]

    def head_parameters(self):
        return [self.layer_weights] + list(self.head.parameters())

    # ---------------------------------------------------------------- forward
    def _normalize(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if mask is None:
            mean = x.mean(dim=1, keepdim=True)
            var = x.var(dim=1, keepdim=True, unbiased=False)
            return (x - mean) / torch.sqrt(var + 1e-7)
        m = mask.to(x.dtype)
        n = m.sum(dim=1, keepdim=True).clamp(min=1)
        mean = (x * m).sum(dim=1, keepdim=True) / n
        var = (((x - mean) * m) ** 2).sum(dim=1, keepdim=True) / n
        return (x - mean) / torch.sqrt(var + 1e-7) * m

    def forward(self, input_values: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self._normalize(input_values, attention_mask) if self.normalize_input else input_values
        out = self.backbone(x, attention_mask=attention_mask if self.use_backbone_mask else None,
                            output_hidden_states=True)
        hidden = torch.stack(out.hidden_states, dim=0)                  # (L, B, T, H)
        w = torch.softmax(self.layer_weights, dim=0)[:, None, None, None]
        h = (w * hidden).sum(dim=0)                                     # (B, T, H)
        if attention_mask is not None:
            lengths = self.backbone._get_feat_extract_output_lengths(attention_mask.sum(dim=1))
            frame_mask = (torch.arange(h.shape[1], device=h.device)[None, :] < lengths[:, None]).to(h.dtype)
            pooled = (h * frame_mask[..., None]).sum(dim=1) / frame_mask.sum(dim=1, keepdim=True).clamp(min=1)
        else:
            pooled = h.mean(dim=1)
        return self.head(pooled)

    # ---------------------------------------------------------------- persistence
    def save(self, out_dir: str | Path, labels: list[str], extra: dict | None = None) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), out / "model.pt")
        self.backbone.config.output_hidden_states = False
        self.backbone.config.save_pretrained(out / "backbone_config")
        self.backbone.config.output_hidden_states = True
        (out / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
        (out / "model_meta.json").write_text(json.dumps({**self.meta, **(extra or {})}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, run_dir: str | Path, map_location="cpu") -> tuple["SSLClassifier", list[str]]:
        run = Path(run_dir)
        meta = json.loads((run / "model_meta.json").read_text(encoding="utf-8"))
        labels = json.loads((run / "labels.json").read_text(encoding="utf-8"))
        hf_config = AutoConfig.from_pretrained(run / "backbone_config")
        model = cls(meta["backbone"] if meta["backbone"] != "tiny-random" else "custom",
                    meta["num_labels"], meta["head_hidden"], meta["dropout"],
                    normalize_input=meta["normalize_input"], pretrained=False, hf_config=hf_config)
        model.load_state_dict(torch.load(run / "model.pt", map_location=map_location))
        model.eval()
        return model, labels
