"""Strictly-causal dual-ConvNeXt OR fusion for a nonpromotable diagnostic."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Mapping

import numpy as np


def _readonly(value: np.ndarray) -> np.ndarray:
    value.flags.writeable = False
    return value


@dataclass(frozen=True)
class DualCheckpointORConfigV10:
    baseline_threshold: float = 0.48
    duration_threshold: float = 0.72

    def __post_init__(self) -> None:
        values = (float(self.baseline_threshold), float(self.duration_threshold))
        if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in values):
            raise ValueError("dual-ConvNeXt thresholds must be finite probabilities")


@dataclass(frozen=True)
class DualCheckpointORResultV10:
    row_indices: np.ndarray
    decisions: np.ndarray
    audit: Mapping[str, object]


def fuse_dual_checkpoint_or_v10(
    baseline_row_indices: np.ndarray,
    baseline_probabilities: np.ndarray,
    duration_row_indices: np.ndarray,
    duration_probabilities: np.ndarray,
    *,
    config: DualCheckpointORConfigV10 = DualCheckpointORConfigV10(),
) -> DualCheckpointORResultV10:
    """Fuse aligned endpoint decisions without reading adjacent time points."""

    baseline_rows = np.asarray(baseline_row_indices)
    duration_rows = np.asarray(duration_row_indices)
    baseline = np.asarray(baseline_probabilities)
    duration = np.asarray(duration_probabilities)
    if (
        baseline_rows.ndim != 1
        or duration_rows.ndim != 1
        or baseline.shape != baseline_rows.shape
        or duration.shape != duration_rows.shape
        or baseline_rows.size == 0
        or not np.issubdtype(baseline_rows.dtype, np.integer)
        or not np.issubdtype(duration_rows.dtype, np.integer)
        or not np.array_equal(baseline_rows, duration_rows)
        or np.any(np.diff(baseline_rows.astype(np.int64, copy=False)) <= 0)
    ):
        raise ValueError("dual-ConvNeXt axes must be identical ordered vectors")
    if (
        not np.isfinite(baseline).all()
        or not np.isfinite(duration).all()
        or np.any((baseline < 0) | (baseline > 1))
        or np.any((duration < 0) | (duration > 1))
    ):
        raise ValueError("dual-ConvNeXt probabilities must be finite in [0, 1]")
    baseline_positive = baseline >= config.baseline_threshold
    duration_positive = duration >= config.duration_threshold
    decisions = np.asarray(baseline_positive | duration_positive, dtype=np.uint8)
    audit = {
        "schema_version": "convnext1d_dual_checkpoint_or_audit_v10",
        "rows": int(decisions.size),
        "baseline_threshold": float(config.baseline_threshold),
        "duration_threshold": float(config.duration_threshold),
        "baseline_positive_rows": int(np.count_nonzero(baseline_positive)),
        "duration_positive_rows": int(np.count_nonzero(duration_positive)),
        "overlap_positive_rows": int(np.count_nonzero(baseline_positive & duration_positive)),
        "union_positive_rows": int(np.count_nonzero(decisions)),
        "row_sha256": hashlib.sha256(
            baseline_rows.astype("<i8", copy=False).tobytes(order="C")
        ).hexdigest(),
        "decision_sha256": hashlib.sha256(decisions.tobytes(order="C")).hexdigest(),
        "operator": "pointwise_boolean_or_at_same_causal_endpoint",
        "future_dependency_samples": 0,
        "backfill_used": False,
        "thresholds_selected_posthoc_on_fold3": True,
        "promotable": False,
    }
    return DualCheckpointORResultV10(
        row_indices=_readonly(baseline_rows.astype(np.int64, copy=True)),
        decisions=_readonly(decisions),
        audit=audit,
    )


__all__ = [
    "DualCheckpointORConfigV10",
    "DualCheckpointORResultV10",
    "fuse_dual_checkpoint_or_v10",
]
