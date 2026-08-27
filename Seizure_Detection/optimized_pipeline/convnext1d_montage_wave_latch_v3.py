"""Strict-causal consecutive-confirmation latch for candidate episodes."""

from __future__ import annotations

import math

import numpy as np

from .convnext1d_montage_wave_episode_v2 import _validated_vectors


def causal_consecutive_confirm_latch_v3(
    scores: np.ndarray,
    candidate_decisions: np.ndarray,
    record_codes: np.ndarray,
    *,
    threshold: float,
    consecutive_required: int,
) -> np.ndarray:
    """Trigger after K current/history positives and hold to candidate end."""

    values, candidate, records = _validated_vectors(
        scores, candidate_decisions, record_codes
    )
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("latch threshold must be a finite probability")
    if (
        isinstance(consecutive_required, bool)
        or not isinstance(consecutive_required, int)
        or consecutive_required < 1
    ):
        raise ValueError("consecutive_required must be a positive integer")
    output = np.zeros(values.size, dtype=np.uint8)
    previous_record: int | None = None
    streak = 0
    active = False
    for index in range(values.size):
        record = int(records[index])
        if record != previous_record or not candidate[index]:
            streak = 0
            active = False
        if candidate[index]:
            if not active:
                streak = streak + 1 if values[index] >= threshold else 0
                active = streak >= consecutive_required
            if active:
                output[index] = 1
        previous_record = record
    output.flags.writeable = False
    return output


__all__ = ["causal_consecutive_confirm_latch_v3"]
