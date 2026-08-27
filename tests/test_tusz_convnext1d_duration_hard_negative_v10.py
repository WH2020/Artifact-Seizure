"""TDD contracts for fold-isolated duration hard-negative fine-tuning v10."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Seizure_Detection.optimized_pipeline.convnext1d_duration_hard_negative_v10 import (  # noqa: E402
    DurationHardNegativeConfigV10,
    build_duration_hard_negative_plan_v10,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end import (  # noqa: E402
    TrainingSamplePlan,
)
from Seizure_Detection import (  # noqa: E402
    train_tusz_convnext1d_duration_hard_negative_fold3_v10 as runner,
)


class _GuardedLabels:
    def __init__(self, values, allowed):
        self.values = np.asarray(values, dtype=np.int8)
        self.allowed = set(int(value) for value in allowed)
        self.ndim = self.values.ndim
        self.size = self.values.size
        self.accessed: list[int] = []

    def __getitem__(self, item):
        rows = np.arange(self.size, dtype=np.int64)[item]
        selected = np.asarray(rows, dtype=np.int64).reshape(-1)
        if any(int(row) not in self.allowed for row in selected):
            raise AssertionError("v10 indexed a sealed label row")
        self.accessed.extend(int(row) for row in selected)
        return self.values[item]


def _fixture():
    labels = np.asarray(
        [0, 0, 0, 1, 1, 0, 0, 0, 0, 0]
        + [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        + [1, 1, 1, 1, 1, 1],
        dtype=np.int8,
    )
    patient = np.asarray([1] * 10 + [2] * 10 + [0] * 6, dtype=np.int64)
    record = np.asarray([10] * 10 + [20] * 10 + [99] * 6, dtype=np.int64)
    outer = np.asarray([2] * labels.size, dtype=np.int8)
    train_rows = np.arange(20, dtype=np.int64)
    scores = np.asarray(
        [0.95, 0.80, 0.70, 0.2, 0.2, 0.99, 0.98, 0.85, 0.75, 0.65]
        + [0.97, 0.96, 0.94, 0.93, 0.92, 0.91, 0.90, 0.89, 0.88, 0.87],
        dtype=np.float32,
    )
    base = TrainingSamplePlan(
        row_indices=np.asarray([3, 4, 0, 2, 7, 10, 12, 14, 16, 18], dtype=np.int64),
        sample_weights=np.asarray([1.5, 1.5, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.float32),
        provenance=("duration_base",),
    )
    return labels, patient, record, outer, train_rows, scores, base


def test_v10_hard_negative_plan_is_fold_isolated_deterministic_and_capped():
    labels, patient, record, outer, train_rows, scores, base = _fixture()
    guarded = _GuardedLabels(labels, set(train_rows.tolist()))
    config = DurationHardNegativeConfigV10(
        hard_negative_fraction=0.5,
        max_hard_negative_per_record=2,
        max_hard_negative_per_patient=2,
        min_hard_negative_spacing_seconds=0,
        pre_event_guard_seconds=1,
        post_event_guard_seconds=1,
        hard_negative_weight=1.5,
    )
    first = build_duration_hard_negative_plan_v10(
        guarded,
        patient,
        record,
        outer,
        base_plan=base,
        teacher_row_indices=train_rows,
        teacher_probabilities=scores,
        train_patient_codes={1, 2},
        held_patient_codes={0},
        config=config,
    )
    second = build_duration_hard_negative_plan_v10(
        _GuardedLabels(labels, set(train_rows.tolist())),
        patient,
        record,
        outer,
        base_plan=base,
        teacher_row_indices=train_rows,
        teacher_probabilities=scores,
        train_patient_codes={1, 2},
        held_patient_codes={0},
        config=config,
    )
    assert set(guarded.accessed) <= set(train_rows.tolist())
    np.testing.assert_array_equal(first.plan.row_indices, second.plan.row_indices)
    np.testing.assert_array_equal(first.hard_negative_rows, second.hard_negative_rows)
    assert first.audit["sealed_label_rows_accessed"] == 0
    assert first.audit["max_selected_per_record"] <= 2
    assert first.audit["max_selected_per_patient"] <= 2
    assert not np.any(np.isin(patient[first.plan.row_indices], [0]))
    assert np.all(first.plan.sample_weights[-first.hard_negative_rows.size :] == 1.5)


def test_v10_guard_excludes_preictal_and_postictal_negatives():
    labels, patient, record, outer, train_rows, scores, base = _fixture()
    result = build_duration_hard_negative_plan_v10(
        _GuardedLabels(labels, set(train_rows.tolist())),
        patient,
        record,
        outer,
        base_plan=base,
        teacher_row_indices=train_rows,
        teacher_probabilities=scores,
        train_patient_codes={1, 2},
        held_patient_codes={0},
        config=DurationHardNegativeConfigV10(
            hard_negative_fraction=0.25,
            max_hard_negative_per_record=4,
            max_hard_negative_per_patient=4,
            min_hard_negative_spacing_seconds=0,
            pre_event_guard_seconds=2,
            post_event_guard_seconds=2,
        ),
    )
    assert not set(result.hard_negative_rows.tolist()) & {1, 2, 5, 6}
    assert result.audit["guard_excluded_negative_rows"] == 4


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hard_negative_fraction": 0.0},
        {"max_hard_negative_per_record": 0},
        {"max_hard_negative_per_patient": 0},
        {"hard_negative_weight": 0.5},
    ],
)
def test_v10_config_rejects_invalid_limits(kwargs):
    with pytest.raises(ValueError):
        DurationHardNegativeConfigV10(**kwargs)


def test_v10_runner_contract_keeps_fold0_sealed_and_uses_low_memory_settings():
    contract = runner.build_dry_run_contract()
    assert contract["source_split"] == "train"
    assert contract["teacher_scan_inner_folds"] == [1, 2]
    assert contract["validation_inner_fold"] == 3
    assert contract["sealed_inner_fold"] == 0
    assert contract["fold0_labels_waveforms_probabilities_accessed"] is False
    assert contract["fixed_threshold_from_v9"] == pytest.approx(0.4666666666666667)
    assert contract["batch_size"] == 4
    assert contract["dense_scoring_chunk_seconds"] == 120
    assert contract["candidate_gate_used"] is False
    assert contract["xgboost_accessed"] is False
    assert contract["tcn_accessed"] is False
    assert contract["transformer_accessed"] is False
    assert contract["require_guard_present"] is False
    assert contract["promotable"] is False
