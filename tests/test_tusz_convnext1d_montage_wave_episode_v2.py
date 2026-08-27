from __future__ import annotations

import numpy as np
import pytest

from Seizure_Detection.optimized_pipeline.convnext1d_montage_wave_episode_v2 import (
    causal_candidate_episode_max_v2,
    count_positive_runs_v2,
)


def test_episode_max_is_causal_confirmation_only_and_resets_on_gaps_and_records():
    scores = np.asarray([0.2, 0.8, 0.3, 0.0, 0.7, 0.4, 0.9], dtype=np.float32)
    candidates = np.asarray([1, 1, 1, 0, 1, 1, 1], dtype=np.uint8)
    records = np.asarray([0, 0, 0, 0, 0, 1, 1], dtype=np.int32)
    result = causal_candidate_episode_max_v2(scores, candidates, records)
    np.testing.assert_array_equal(
        result,
        np.asarray([0.2, 0.8, 0.8, 0.0, 0.7, 0.4, 0.9], dtype=np.float32),
    )
    assert result.flags.writeable is False
    assert not np.any((result > 0.0) & (candidates == 0))


def test_future_score_perturbation_cannot_change_past_episode_outputs():
    scores = np.asarray([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    candidate = np.ones(4, dtype=np.uint8)
    records = np.zeros(4, dtype=np.int32)
    baseline = causal_candidate_episode_max_v2(scores, candidate, records)
    changed_scores = scores.copy()
    changed_scores[3] = 0.99
    changed = causal_candidate_episode_max_v2(changed_scores, candidate, records)
    np.testing.assert_array_equal(baseline[:3], changed[:3])
    assert changed[3] == pytest.approx(0.99)


def test_episode_max_reduces_or_preserves_positive_run_fragmentation():
    scores = np.asarray([0.9, 0.1, 0.9, 0.0, 0.8, 0.2], dtype=np.float32)
    candidates = np.asarray([1, 1, 1, 0, 1, 1], dtype=np.uint8)
    records = np.zeros(6, dtype=np.int32)
    raw_decisions = scores >= 0.5
    held = causal_candidate_episode_max_v2(scores, candidates, records) >= 0.5
    assert count_positive_runs_v2(raw_decisions, records) == 3
    assert count_positive_runs_v2(held, records) == 2
    assert np.all(held <= candidates.astype(bool))


def test_episode_contract_rejects_record_reentry_and_nonfinite_scores():
    with pytest.raises(ValueError, match="contiguous"):
        causal_candidate_episode_max_v2(
            np.asarray([0.2, 0.3, 0.4], dtype=np.float32),
            np.ones(3, dtype=np.uint8),
            np.asarray([0, 1, 0], dtype=np.int32),
        )
    with pytest.raises(ValueError, match="finite"):
        causal_candidate_episode_max_v2(
            np.asarray([0.2, np.nan], dtype=np.float32),
            np.ones(2, dtype=np.uint8),
            np.zeros(2, dtype=np.int32),
        )
