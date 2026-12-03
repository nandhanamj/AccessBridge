"""Padding-aware LSTM classifier for complete ISL video sequences."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence


@dataclass(frozen=True)
class LSTMConfig:
    input_dim: int = 185
    hidden_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.2
    num_classes: int = 98

    def __post_init__(self) -> None:
        for name in ("input_dim", "hidden_dim", "num_layers", "num_classes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


class LSTMSequenceClassifier(nn.Module):
    """Classify (B,T,F) sequences, pooling the final valid LSTM state."""

    def __init__(self, config: LSTMConfig):
        super().__init__()
        self.config = config
        self.lstm = nn.LSTM(
            input_size=config.input_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(config.hidden_dim, config.num_classes)

    def forward(
        self,
        features: Tensor,
        lengths: Tensor | Sequence[int] | None = None,
        *,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        if not isinstance(features, Tensor) or features.ndim != 3:
            raise ValueError("features must have shape (batch, time, input_dim)")
        batch, time, width = features.shape
        if batch < 1 or time < 1:
            raise ValueError("batch and time dimensions must be non-zero")
        if width != self.config.input_dim:
            raise ValueError(f"Expected input dimension {self.config.input_dim}, got {width}")
        if not features.is_floating_point():
            raise ValueError("features must have a floating-point dtype")
        if not torch.isfinite(features).all():
            raise ValueError("features must contain only finite values")

        def integer_lengths(value, *, device=None) -> Tensor:
            try:
                result = torch.as_tensor(value, device=device)
            except (TypeError, ValueError, RuntimeError) as exc:
                raise ValueError("lengths must be a one-dimensional integer sequence or tensor") from exc
            if result.dtype not in {
                torch.uint8,
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
            }:
                raise ValueError("lengths must use an integer dtype; floating-point lengths are invalid")
            return result.to(dtype=torch.long)

        if valid_mask is not None:
            if not isinstance(valid_mask, Tensor) or valid_mask.shape != (batch, time):
                raise ValueError("valid_mask must have shape (batch, time)")
            if valid_mask.dtype != torch.bool:
                raise ValueError("valid_mask must have boolean dtype")
            mask_lengths = valid_mask.sum(dim=1)
            expected = torch.arange(time, device=valid_mask.device).unsqueeze(0) < mask_lengths.unsqueeze(1)
            if (mask_lengths < 1).any() or not torch.equal(valid_mask, expected):
                raise ValueError("valid_mask must mark a non-empty valid prefix per sequence")
            if lengths is not None:
                supplied = integer_lengths(lengths, device=mask_lengths.device)
                if supplied.shape != (batch,) or not torch.equal(supplied, mask_lengths):
                    raise ValueError("lengths and valid_mask disagree")
            lengths = mask_lengths
        if lengths is None:
            lengths = torch.full((batch,), time, dtype=torch.long)
        else:
            lengths = integer_lengths(lengths)
            if lengths.shape != (batch,):
                raise ValueError("lengths must have shape (batch,)")
        lengths_cpu = lengths.detach().to(device="cpu", dtype=torch.long)
        if (lengths_cpu < 1).any() or (lengths_cpu > time).any():
            raise ValueError("each sequence length must be between 1 and the padded time dimension")

        packed = pack_padded_sequence(features, lengths_cpu, batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        representation = hidden[-1]
        return self.classifier(self.dropout(representation))


def build_model(config: LSTMConfig | None = None) -> LSTMSequenceClassifier:
    return LSTMSequenceClassifier(config or LSTMConfig())


def config_dict(config: LSTMConfig) -> dict[str, int | float]:
    return asdict(config)
