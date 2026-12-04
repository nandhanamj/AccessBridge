"""Experimental inference helpers for ISL motion LSTM checkpoints."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from .utilities import load_checkpoint


FEATURE_DIMENSION = 356
COORDINATE_DIMENSION = 168
CLASS_COUNT_LIMIT = 39
POSE_VISIBILITY_THRESHOLD = 0.5
EXPERIMENTAL_CHECKPOINT_ACKNOWLEDGEMENT = (
    "I acknowledge this is an experimental outer-fold checkpoint, "
    "not a final production model"
)


@dataclass(frozen=True)
class LivePrediction:
    """Decoded prediction and its per-class probabilities."""

    gloss: str
    confidence: float
    class_index: int
    probabilities: np.ndarray


def _normalization_arrays(
    normalization: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if normalization.get("feature_dimension") != FEATURE_DIMENSION:
        raise ValueError("Checkpoint normalization must declare feature_dimension 356")
    if normalization.get("method") != "image_relative_and_valid_motion_per_channel_mean_std":
        raise ValueError("Checkpoint normalization method is not the expected motion method")

    arrays: dict[str, np.ndarray] = {}
    for key in ("mean", "scale", "motion_mean", "motion_scale"):
        try:
            array = np.asarray(normalization[key], dtype=np.float64)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid or missing normalization array: {key}") from exc
        if array.shape != (COORDINATE_DIMENSION,):
            raise ValueError(f"Normalization array {key} must have shape (168,)")
        if not np.isfinite(array).all():
            raise ValueError(f"Normalization array {key} must contain finite values")
        if key.endswith("scale") and np.any(array <= 0):
            raise ValueError(f"Normalization array {key} must contain positive scales")
        arrays[key] = array

    for key in ("observed_count", "motion_observed_count"):
        try:
            counts = np.asarray(normalization[key])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid or missing normalization array: {key}") from exc
        if counts.shape != (COORDINATE_DIMENSION,):
            raise ValueError(f"Normalization array {key} must have shape (168,)")
        if not np.issubdtype(counts.dtype, np.integer) or np.any(counts < 0):
            raise ValueError(f"Normalization array {key} must contain non-negative integers")

    return (
        arrays["mean"],
        arrays["scale"],
        arrays["motion_mean"],
        arrays["motion_scale"],
    )


def _derive_motion_valid_mask(
    features: np.ndarray,
    *,
    previous_frame: np.ndarray | None = None,
) -> np.ndarray:
    """Recover training's per-coordinate mask for a complete sequence.

    The first row must be a sequence boundary: the offline representation
    defines its motion values and flags as zero. A rolling window can provide
    its immediately preceding feature frame to validate first-row motion.
    """
    frame_count = features.shape[0]
    motion_mask = np.zeros((frame_count, COORDINATE_DIMENSION), dtype=np.bool_)
    if previous_frame is None and np.any(features[0, 185:356] != 0.0):
        raise ValueError(
            "Without previous_frame, the first row must begin at a sequence boundary "
            "with zero motion channels"
        )

    first_index = 0 if previous_frame is not None else 1
    for frame_index in range(first_index, frame_count):
        previous = (
            previous_frame
            if frame_index == 0
            else features[frame_index - 1]
        )
        current = features[frame_index]

        if current[353] == 1.0:
            if previous[182] != 1.0 or current[182] != 1.0:
                raise ValueError("Pose-motion flag disagrees with pose-presence channels")
            valid_landmarks = (
                (previous[168:182] >= POSE_VISIBILITY_THRESHOLD)
                & (current[168:182] >= POSE_VISIBILITY_THRESHOLD)
            )
            if not valid_landmarks.any():
                raise ValueError("Pose-motion flag disagrees with pose visibility")
            motion_mask[frame_index, :42] = np.repeat(valid_landmarks, 3)

        if current[354] == 1.0:
            if previous[183] != 1.0 or current[183] != 1.0:
                raise ValueError("Left-motion flag disagrees with left-hand presence")
            motion_mask[frame_index, 42:105] = True

        if current[355] == 1.0:
            if previous[184] != 1.0 or current[184] != 1.0:
                raise ValueError("Right-motion flag disagrees with right-hand presence")
            motion_mask[frame_index, 105:168] = True

    return motion_mask


def normalize_motion_sequence(
    features: np.ndarray,
    normalization: Mapping[str, Any],
    *,
    motion_valid_mask: np.ndarray | None = None,
    previous_frame: np.ndarray | None = None,
    previous_sample_index: int | None = None,
    first_sample_index: int | None = None,
) -> np.ndarray:
    """Apply one fold checkpoint's training-fitted normalization to `(T,356)`.

    `motion_valid_mask` is optional for complete sequences beginning at their
    first frame. For a rolling window with valid motion in its first row, pass
    the immediately preceding `(356,)` feature vector as `previous_frame`,
    along with its sample index and the first row's sample index. The caller
    must preserve consecutive sample indices; this function validates their
    relationship but cannot verify them against a camera or timestamp source.
    """
    if not isinstance(features, np.ndarray):
        raise TypeError("features must be a NumPy array")
    if features.ndim != 2 or features.shape[1] != FEATURE_DIMENSION:
        raise ValueError("features must have shape (T, 356)")
    if not 1 <= features.shape[0] <= CLASS_COUNT_LIMIT:
        raise ValueError("sequence length must be between 1 and 39")
    if features.dtype != np.float32:
        raise TypeError("features must have dtype numpy.float32")
    if not np.isfinite(features).all():
        raise ValueError("features must contain only finite values")

    mean, scale, motion_mean, motion_scale = _normalization_arrays(normalization)
    if not np.isin(features[:, 182:185], (0.0, 1.0)).all():
        raise ValueError("Presence channels 182:185 must be binary")
    if not np.isin(features[:, 353:356], (0.0, 1.0)).all():
        raise ValueError("Motion validity flags 353:356 must be binary")

    if previous_frame is not None:
        if previous_sample_index is None or first_sample_index is None:
            raise ValueError(
                "previous_frame requires previous_sample_index and first_sample_index"
            )
        for name, value in (
            ("previous_sample_index", previous_sample_index),
            ("first_sample_index", first_sample_index),
        ):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative integer")
        if first_sample_index != previous_sample_index + 1:
            raise ValueError(
                "previous_sample_index must be immediately before first_sample_index"
            )
        if not isinstance(previous_frame, np.ndarray):
            raise TypeError("previous_frame must be a NumPy array")
        if previous_frame.shape != (FEATURE_DIMENSION,):
            raise ValueError("previous_frame must have shape (356,)")
        if previous_frame.dtype != np.float32:
            raise TypeError("previous_frame must have dtype numpy.float32")
        if not np.isfinite(previous_frame).all():
            raise ValueError("previous_frame must contain only finite values")
        if not np.isin(previous_frame[182:185], (0.0, 1.0)).all():
            raise ValueError("previous_frame presence channels 182:185 must be binary")
        if not np.isin(previous_frame[353:356], (0.0, 1.0)).all():
            raise ValueError("previous_frame motion validity flags 353:356 must be binary")
    elif previous_sample_index is not None or first_sample_index is not None:
        raise ValueError("sample continuity indices require previous_frame")

    if motion_valid_mask is None:
        valid_motion = _derive_motion_valid_mask(
            features,
            previous_frame=previous_frame,
        )
    else:
        if not isinstance(motion_valid_mask, np.ndarray):
            raise TypeError("motion_valid_mask must be a NumPy array")
        if motion_valid_mask.shape != (features.shape[0], COORDINATE_DIMENSION):
            raise ValueError("motion_valid_mask must have shape (T, 168)")
        if motion_valid_mask.dtype != np.bool_:
            raise TypeError("motion_valid_mask must have boolean dtype")
        valid_motion = motion_valid_mask
        derived_motion = _derive_motion_valid_mask(
            features,
            previous_frame=previous_frame,
        )
        if not np.array_equal(valid_motion, derived_motion):
            raise ValueError(
                "motion_valid_mask disagrees with adjacent presence, visibility, or flags"
            )

    expected_flags = np.stack(
        (
            valid_motion[:, :42].any(axis=1),
            valid_motion[:, 42:105].any(axis=1),
            valid_motion[:, 105:168].any(axis=1),
        ),
        axis=1,
    )
    if not np.array_equal(features[:, 353:356], expected_flags.astype(np.float32)):
        raise ValueError("Motion validity flags disagree with motion_valid_mask")

    raw_motion = features[:, 185:353]
    if np.any(raw_motion[~valid_motion] != 0.0):
        raise ValueError("Invalid motion coordinates must remain exactly zero")

    result = features.copy()
    for start, stop, presence_channel in (
        (0, 42, 182),
        (42, 105, 183),
        (105, 168, 184),
    ):
        observed_rows = features[:, presence_channel] == 1.0
        if observed_rows.any():
            values = features[observed_rows, start:stop].astype(np.float64, copy=False)
            normalized = (values - mean[start:stop]) / scale[start:stop]
            result[observed_rows, start:stop] = normalized.astype(np.float32)

    normalized_motion = result[:, 185:353]
    for channel in range(COORDINATE_DIMENSION):
        observed_rows = valid_motion[:, channel]
        if observed_rows.any():
            values = features[observed_rows, 185 + channel].astype(np.float64, copy=False)
            normalized = (values - motion_mean[channel]) / motion_scale[channel]
            normalized_motion[observed_rows, channel] = normalized.astype(np.float32)

    if not np.isfinite(result).all():
        raise ValueError("Normalized features contain non-finite values")
    return result


class LiveISLMotionInference:
    """Run experimental inference with one explicitly selected outer-fold checkpoint."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        acknowledge_experimental_checkpoint: bool = False,
        device: str | torch.device = "cpu",
    ) -> None:
        if not isinstance(checkpoint_path, (str, Path)) or not str(checkpoint_path).strip():
            raise ValueError("An explicit checkpoint_path is required")
        if acknowledge_experimental_checkpoint is not True:
            raise ValueError(
                f"Set acknowledge_experimental_checkpoint=True to confirm: "
                f"{EXPERIMENTAL_CHECKPOINT_ACKNOWLEDGEMENT}"
            )

        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device)
        self.model, label_to_index, extra = load_checkpoint(
            self.checkpoint_path,
            map_location=self.device,
        )
        self.label_to_index = dict(label_to_index)
        if not self.label_to_index or sorted(self.label_to_index.values()) != list(
            range(len(self.label_to_index))
        ):
            raise ValueError("Checkpoint label mapping must use contiguous indices from zero")
        self.index_to_label = {index: label for label, index in self.label_to_index.items()}

        config = getattr(self.model, "config", None)
        if config is not None and (
            getattr(config, "input_dim", None) != FEATURE_DIMENSION
            or getattr(config, "num_classes", None) != len(self.label_to_index)
        ):
            raise ValueError("Checkpoint model dimensions disagree with feature or label schema")

        if not isinstance(extra, Mapping):
            raise ValueError("Checkpoint extra metadata must be a mapping")
        outer_fold = extra.get("outer_fold")
        if isinstance(outer_fold, bool) or not isinstance(outer_fold, int) or outer_fold not in range(1, 6):
            raise ValueError("Checkpoint metadata must identify an outer fold in 1..5")
        normalization = extra.get("normalization")
        if not isinstance(normalization, Mapping):
            raise ValueError("Checkpoint is missing fold-specific normalization metadata")
        _normalization_arrays(normalization)
        self.normalization = dict(normalization)
        self.outer_fold = outer_fold
        self.model.eval()

    def predict(
        self,
        features: np.ndarray,
        *,
        motion_valid_mask: np.ndarray | None = None,
        previous_frame: np.ndarray | None = None,
        previous_sample_index: int | None = None,
        first_sample_index: int | None = None,
    ) -> LivePrediction:
        """Normalize and classify a single variable-length live sequence."""
        normalized = normalize_motion_sequence(
            features,
            self.normalization,
            motion_valid_mask=motion_valid_mask,
            previous_frame=previous_frame,
            previous_sample_index=previous_sample_index,
            first_sample_index=first_sample_index,
        )
        input_tensor = torch.from_numpy(normalized).unsqueeze(0).to(
            device=self.device,
            dtype=torch.float32,
        )
        lengths = torch.tensor([normalized.shape[0]], dtype=torch.long)

        self.model.eval()
        with torch.inference_mode():
            logits = self.model(input_tensor, lengths)
            if not isinstance(logits, Tensor) or logits.shape != (
                1,
                len(self.label_to_index),
            ):
                raise ValueError("Model must return logits with shape (1, num_classes)")
            if not torch.isfinite(logits).all():
                raise ValueError("Model returned non-finite logits")
            probabilities_tensor = torch.softmax(logits, dim=1)
            confidence_tensor, index_tensor = probabilities_tensor.max(dim=1)

        class_index = int(index_tensor[0].item())
        try:
            gloss = self.index_to_label[class_index]
        except KeyError as exc:
            raise ValueError(f"Model predicted unknown class index {class_index}") from exc
        probabilities = probabilities_tensor[0].detach().cpu().numpy().astype(np.float32)
        return LivePrediction(
            gloss=gloss,
            confidence=float(confidence_tensor[0].item()),
            class_index=class_index,
            probabilities=probabilities,
        )
