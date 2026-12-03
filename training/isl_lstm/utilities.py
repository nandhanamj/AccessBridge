"""Small, training-loop-independent helpers for the ISL LSTM baseline."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping

import torch
from torch import Tensor, nn

from preprocessing.features.sequence_loader import VideoSequence
from .model import LSTMConfig, LSTMSequenceClassifier, build_model, config_dict


def select_device(prefer_cuda: bool = False) -> torch.device:
    return torch.device("cuda" if prefer_cuda and torch.cuda.is_available() else "cpu")


def build_label_mapping(training_sequences: Iterable[VideoSequence]) -> dict[str, int]:
    """Build deterministic indices from one caller-supplied training partition only."""
    labels = [sequence.sentence_label_exact for sequence in training_sequences]
    if not labels or any(not isinstance(label, str) or not label.strip() for label in labels):
        raise ValueError("training_sequences must contain non-empty labels")
    return {label: index for index, label in enumerate(sorted(set(labels)))}


def cross_entropy_loss(logits: Tensor, targets: Tensor) -> Tensor:
    if logits.ndim != 2:
        raise ValueError("logits must have shape (batch, classes)")
    if targets.ndim != 1 or targets.shape[0] != logits.shape[0]:
        raise ValueError("targets must have shape (batch,)")
    return nn.functional.cross_entropy(logits, targets.long())


@torch.inference_mode()
def predict_indices(model: nn.Module, features: Tensor, lengths=None, *, valid_mask=None) -> Tensor:
    model.eval()
    return model(features, lengths, valid_mask=valid_mask).argmax(dim=1)


def decode_predictions(indices: Iterable[int], label_to_index: Mapping[str, int]) -> list[str]:
    index_to_label = {index: label for label, index in label_to_index.items()}
    if len(index_to_label) != len(label_to_index):
        raise ValueError("label_to_index values must be unique")
    try:
        return [index_to_label[int(index)] for index in indices]
    except KeyError as exc:
        raise ValueError(f"Unknown predicted class index: {exc.args[0]}") from exc


def save_checkpoint(
    path: str | Path,
    model: LSTMSequenceClassifier,
    label_to_index: Mapping[str, int],
    *,
    extra: Mapping[str, object] | None = None,
) -> None:
    labels = dict(label_to_index)
    if len(labels) != model.config.num_classes:
        raise ValueError(
            "label_to_index must contain exactly "
            f"model.config.num_classes ({model.config.num_classes}) entries; got {len(labels)}"
        )
    if sorted(labels.values()) != list(range(len(labels))):
        raise ValueError("label_to_index must use contiguous indices starting at zero")
    payload = {
        "format_version": 1,
        "model_config": config_dict(model.config),
        "model_state_dict": model.state_dict(),
        "label_to_index": labels,
        "extra": dict(extra or {}),
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, target)


def load_checkpoint(path: str | Path, *, map_location: str | torch.device = "cpu"):
    # weights_only=False is required because metadata contains ordinary Python dicts;
    # only load checkpoints from trusted local sources.
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    if not isinstance(payload, dict) or payload.get("format_version") != 1:
        raise ValueError("Unsupported or invalid checkpoint format")
    model = build_model(LSTMConfig(**payload["model_config"]))
    model.load_state_dict(payload["model_state_dict"])
    model.to(map_location)
    return model, dict(payload["label_to_index"]), dict(payload.get("extra", {}))
