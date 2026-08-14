import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Seizure_Detection"))
from optimized_pipeline.enhanced_features import augment_ceribell_features
from optimized_pipeline.cascade import _confirmation_training_indices


def test_temporal_spatial_features_have_expected_shape_and_are_causal():
    base = np.zeros((8, 80), dtype=np.float32)
    base[0, 0] = 10.0
    patients = np.array(["p"] * 8)
    records = np.array(["r"] * 8)
    starts = np.arange(8, dtype=float)
    result = augment_ceribell_features(base, patients, records, starts)
    assert result.shape == (8, 460)
    assert np.isfinite(result).all()
    changed = base.copy()
    changed[-1, 0] = 999.0
    changed_result = augment_ceribell_features(changed, patients, records, starts)
    np.testing.assert_array_equal(result[:7], changed_result[:7])


def test_temporal_features_reset_at_record_boundary():
    base = np.ones((4, 80), dtype=np.float32)
    base[2:] *= 10
    patients = np.array(["p"] * 4)
    records = np.array(["r1", "r1", "r2", "r2"])
    starts = np.arange(4, dtype=float)
    result = augment_ceribell_features(base, patients, records, starts)
    # 2-second mean block starts at column 80.
    assert result[2, 80] == 10.0


def test_confirmation_sampling_preserves_positives_and_is_deterministic():
    labels = np.array([0] * 100 + [1] * 4, dtype=np.int8)
    indices = np.arange(labels.size)
    selected = _confirmation_training_indices(
        indices, labels, np.ones(labels.size, dtype=bool), random_state=42, max_samples=20
    )
    assert set(np.flatnonzero(labels == 1)).issubset(set(selected))
    assert selected.size <= 20
    np.testing.assert_array_equal(
        selected,
        _confirmation_training_indices(
            indices, labels, np.ones(labels.size, dtype=bool), random_state=42, max_samples=20
        ),
    )
