from __future__ import annotations

import numpy as np
import pytest

from Seizure_Detection.optimized_pipeline.convnext1d_montage_wave_latch_v3 import (
    causal_consecutive_confirm_latch_v3,
)


def test_latch_requires_consecutive_confirmation_then_holds_to_candidate_end():
    scores = np.asarray([0.8, 0.2, 0.8, 0.9, 0.1, 0.0, 0.9, 0.9], dtype=np.float32)
    candidate = np.asarray([1, 1, 1, 1, 1, 0, 1, 1], dtype=np.uint8)
    records = np.zeros(8, dtype=np.int32)
    decisions = causal_consecutive_confirm_latch_v3(
        scores,
        candidate,
        records,
        threshold=0.5,
        consecutive_required=2,
    )
    np.testing.assert_array_equal(
        decisions, np.asarray([0, 0, 0, 1, 1, 0, 0, 1], dtype=np.uint8)
    )
    assert not np.any((decisions == 1) & (candidate == 0))


def test_latch_is_strictly_causal_and_does_not_backfill_trigger_history():
    scores = np.asarray([0.6, 0.6, 0.1, 0.1], dtype=np.float32)
    candidate = np.ones(4, dtype=np.uint8)
    records = np.zeros(4, dtype=np.int32)
    baseline = causal_consecutive_confirm_latch_v3(
        scores, candidate, records, threshold=0.5, consecutive_required=2
    )
    np.testing.assert_array_equal(baseline, np.asarray([0, 1, 1, 1], dtype=np.uint8))
    changed_scores = scores.copy()
    changed_scores[-1] = 0.99
    changed = causal_consecutive_confirm_latch_v3(
        changed_scores, candidate, records, threshold=0.5, consecutive_required=2
    )
    np.testing.assert_array_equal(baseline[:3], changed[:3])


def test_latch_resets_streak_and_state_at_record_boundary():
    decisions = causal_consecutive_confirm_latch_v3(
        np.full(4, 0.9, dtype=np.float32),
        np.ones(4, dtype=np.uint8),
        np.asarray([0, 0, 1, 1], dtype=np.int32),
        threshold=0.5,
        consecutive_required=2,
    )
    np.testing.assert_array_equal(decisions, np.asarray([0, 1, 0, 1], dtype=np.uint8))


@pytest.mark.parametrize("required", [0, 1.5, True])
def test_latch_rejects_invalid_consecutive_requirement(required):
    with pytest.raises(ValueError, match="consecutive"):
        causal_consecutive_confirm_latch_v3(
            np.asarray([0.5], dtype=np.float32),
            np.asarray([1], dtype=np.uint8),
            np.asarray([0], dtype=np.int32),
            threshold=0.5,
            consecutive_required=required,
        )
