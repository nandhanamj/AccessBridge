"""Framework-independent batching for complete variable-length video samples.

Callers must supply sequences from exactly one already-created partition per
call. This utility never reads a manifest, assigns folds, splits frames, or
creates windows.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .sequence_loader import VideoSequence


BASELINE_FEATURE_DIMENSION = 185
MOTION_FEATURE_DIMENSION = 356
MOTION_COORDINATE_DIMENSION = 168
FEATURE_DIMENSION = BASELINE_FEATURE_DIMENSION
Partition = Literal["train", "validation", "test"]


class SequenceBatchError(ValueError):
    """Raised when a sequence collection cannot be batched safely."""


@dataclass(frozen=True)
class PaddedSequenceBatch:
    """Right-padded samples from one caller-declared partition."""

    features: np.ndarray  # (B, Tmax, F); source floating dtype is preserved.
    lengths: np.ndarray  # (B,), int64 true frame counts.
    valid_mask: np.ndarray  # (B, Tmax), bool; True means a real frame.
    video_ids: np.ndarray  # (B,), exact IDs.
    labels: np.ndarray  # (B,), exact sentence strings.
    partition: Partition
    motion_valid_mask: np.ndarray | None = None  # (B, Tmax, 168); distinct from time padding.


def _validate_partition_name(partition: str) -> Partition:
    if partition not in ("train", "validation", "test"):
        raise SequenceBatchError("partition must be 'train', 'validation', or 'test'")
    return partition  # type: ignore[return-value]


def _validate_sequences(sequences: Iterable[VideoSequence]) -> list[VideoSequence]:
    items = list(sequences)
    if not items:
        raise SequenceBatchError("Cannot batch an empty sequence collection")

    seen: set[str] = set()
    dtype: np.dtype | None = None
    feature_dimension: int | None = None
    for index, sample in enumerate(items):
        if not isinstance(sample, VideoSequence):
            raise SequenceBatchError(
                f"Sequence at position {index} is not a VideoSequence: {type(sample).__name__}"
            )
        if not isinstance(sample.video_id, str) or not sample.video_id.strip():
            raise SequenceBatchError(f"Invalid video_id at position {index}: {sample.video_id!r}")
        if sample.video_id in seen:
            raise SequenceBatchError(f"Duplicate video_id in partition: {sample.video_id}")
        seen.add(sample.video_id)
        if not isinstance(sample.sentence_label_exact, str) or not sample.sentence_label_exact.strip():
            raise SequenceBatchError(
                f"Invalid exact sentence label for {sample.video_id}: {sample.sentence_label_exact!r}"
            )
        if not isinstance(sample.features, np.ndarray):
            raise SequenceBatchError(f"Features for {sample.video_id} are not a NumPy array")
        if sample.features.ndim != 2 or sample.features.shape[1] not in (
            BASELINE_FEATURE_DIMENSION,
            MOTION_FEATURE_DIMENSION,
        ):
            raise SequenceBatchError(
                f"Invalid feature shape for {sample.video_id}: {sample.features.shape}; "
                f"expected (T, {BASELINE_FEATURE_DIMENSION}) or "
                f"(T, {MOTION_FEATURE_DIMENSION})"
            )
        current_dimension = int(sample.features.shape[1])
        if feature_dimension is None:
            feature_dimension = current_dimension
        elif current_dimension != feature_dimension:
            raise SequenceBatchError("Inconsistent feature dimensions in partition")
        if current_dimension == MOTION_FEATURE_DIMENSION:
            mask = sample.motion_valid_mask
            if (
                not isinstance(mask, np.ndarray)
                or mask.shape != (sample.features.shape[0], MOTION_COORDINATE_DIMENSION)
                or mask.dtype != np.bool_
            ):
                raise SequenceBatchError(
                    f"Motion sample {sample.video_id} requires a boolean "
                    "(T, 168) motion_valid_mask"
                )
        elif sample.motion_valid_mask is not None:
            raise SequenceBatchError("Baseline samples cannot provide a motion_valid_mask")
        if sample.features.shape[0] == 0:
            raise SequenceBatchError(f"Zero-length sequence for {sample.video_id}")
        if not np.issubdtype(sample.features.dtype, np.floating):
            raise SequenceBatchError(
                f"Features for {sample.video_id} must have a floating dtype; got {sample.features.dtype}"
            )
        if dtype is None:
            dtype = sample.features.dtype
        elif sample.features.dtype != dtype:
            raise SequenceBatchError(
                f"Inconsistent feature dtypes in partition: {dtype} and "
                f"{sample.features.dtype} for {sample.video_id}"
            )
        if not np.isfinite(sample.features).all():
            bad_count = int(sample.features.size - np.isfinite(sample.features).sum())
            raise SequenceBatchError(
                f"Non-finite feature values for {sample.video_id}: {bad_count}"
            )
    return items


def collate_sequences(
    sequences: Iterable[VideoSequence], *, partition: Partition
) -> PaddedSequenceBatch:
    """Pad complete videos in one caller-supplied partition to its local Tmax.

    Padding is on the right and uses zeros. ``valid_mask`` is derived only from
    each sample's true length; it is not derived from pose visibility or hand
    presence channels. A real frame with no detected hands remains valid.
    """
    partition = _validate_partition_name(partition)
    items = _validate_sequences(sequences)
    batch_size = len(items)
    lengths = np.asarray([item.features.shape[0] for item in items], dtype=np.int64)
    max_length = int(lengths.max())
    dtype = items[0].features.dtype
    feature_dimension = int(items[0].features.shape[1])

    padded = np.zeros((batch_size, max_length, feature_dimension), dtype=dtype)
    valid_mask = np.zeros((batch_size, max_length), dtype=np.bool_)
    motion_valid_mask = (
        np.zeros(
            (batch_size, max_length, MOTION_COORDINATE_DIMENSION),
            dtype=np.bool_,
        )
        if feature_dimension == MOTION_FEATURE_DIMENSION
        else None
    )
    for row, item in enumerate(items):
        length = int(lengths[row])
        padded[row, :length, :] = item.features
        valid_mask[row, :length] = True
        if motion_valid_mask is not None:
            assert item.motion_valid_mask is not None
            motion_valid_mask[row, :length, :] = item.motion_valid_mask

    return PaddedSequenceBatch(
        features=padded,
        lengths=lengths,
        valid_mask=valid_mask,
        video_ids=np.asarray([item.video_id for item in items], dtype=str),
        labels=np.asarray([item.sentence_label_exact for item in items], dtype=str),
        partition=partition,
        motion_valid_mask=motion_valid_mask,
    )


def iter_padded_batches(
    sequences: Iterable[VideoSequence],
    batch_size: int,
    *,
    partition: Partition,
    shuffle: bool = False,
    seed: int | None = None,
) -> Iterator[PaddedSequenceBatch]:
    """Divide one existing partition into complete-video padded batches.

    Shuffling is opt-in, training-only, and uses a local NumPy generator. A
    seed is mandatory when shuffling. Validation and test preserve caller order
    by default and reject ``shuffle=True``.
    """
    partition = _validate_partition_name(partition)
    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
        raise SequenceBatchError(f"batch_size must be a positive integer; got {batch_size!r}")
    items = _validate_sequences(sequences)
    if shuffle and partition != "train":
        raise SequenceBatchError("Shuffling is allowed only for the training partition")
    if shuffle and (isinstance(seed, bool) or not isinstance(seed, (int, np.integer))):
        raise SequenceBatchError("Training shuffle requires an explicit integer seed")

    order = np.arange(len(items))
    if shuffle:
        try:
            order = np.random.default_rng(int(seed)).permutation(order)
        except (TypeError, ValueError) as exc:
            raise SequenceBatchError(f"Invalid shuffle seed: {seed!r}") from exc

    ordered = [items[int(index)] for index in order]

    def generate() -> Iterator[PaddedSequenceBatch]:
        for start in range(0, len(ordered), int(batch_size)):
            chunk = ordered[start : start + int(batch_size)]
            yield collate_sequences(chunk, partition=partition)

    return generate()
