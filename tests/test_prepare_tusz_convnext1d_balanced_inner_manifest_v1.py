"""TDD contracts for the independent balanced ConvNeXt inner manifest."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Seizure_Detection import (  # noqa: E402
    prepare_tusz_convnext1d_balanced_inner_manifest_v1 as runner,
)
from Seizure_Detection.optimized_pipeline.convnext1d_balanced_inner_oof_v1 import (  # noqa: E402
    PatientBalanceStatsV1,
    assign_balanced_inner_folds_v1,
    build_restricted_event_balanced_sample_plan_v1,
    build_balanced_outer_manifest_v1,
)


def _stats(count: int = 40) -> list[PatientBalanceStatsV1]:
    result = []
    for index in range(count):
        positive = (index % 11 + 1) * 20 if index % 3 else 0
        result.append(
            PatientBalanceStatsV1(
                patient_id=f"p{index:03d}",
                rows=500 + (index * 137) % 1700,
                positive_rows=positive,
                positive_runs=(index % 7 + 1) if positive else 0,
                records=1 + index % 9,
            )
        )
    return result


def test_balanced_assignment_is_deterministic_order_invariant_and_exact():
    stats = _stats()
    first, first_audit = assign_balanced_inner_folds_v1(
        stats, folds=4, seed=43
    )
    second, second_audit = assign_balanced_inner_folds_v1(
        list(reversed(stats)), folds=4, seed=43
    )
    assert first == second
    assert first_audit == second_audit
    assert set(first) == {row.patient_id for row in stats}
    assert set(first.values()) == {0, 1, 2, 3}
    assert [list(first.values()).count(fold) for fold in range(4)] == [10] * 4
    assert first_audit["patient_count_exact"] is True
    assert first_audit["patient_overlap_pairs"] == 0
    assert first_audit["positive_patient_folds"] == 4


def test_balanced_assignment_rejects_invalid_or_duplicate_patient_stats():
    stats = _stats()
    with pytest.raises(ValueError, match="divisible"):
        assign_balanced_inner_folds_v1(stats[:-1], folds=4, seed=43)
    with pytest.raises(ValueError, match="duplicate"):
        assign_balanced_inner_folds_v1(stats + [stats[0]], folds=4, seed=43)
    bad = list(stats)
    bad[0] = PatientBalanceStatsV1(
        patient_id="p000", rows=10, positive_rows=11, positive_runs=1, records=1
    )
    with pytest.raises(ValueError, match="invalid"):
        assign_balanced_inner_folds_v1(bad, folds=4, seed=43)


def test_balanced_manifest_changes_only_requested_inner_descriptor():
    stats = _stats()
    assignment, _audit = assign_balanced_inner_folds_v1(
        stats, folds=4, seed=43
    )
    source = {
        "inner_folds_count": 4,
        "outer_folds_count": 5,
        "outer_assignment": {row.patient_id: 0 for row in stats} | {"held": 2},
        "outer_folds": [
            {"fold": fold, "sentinel": f"keep-{fold}"} for fold in range(5)
        ],
    }
    source["outer_folds"][2] = {
        "fold": 2,
        "held_out_patients": ["held"],
        "held_out_totals": {"patients": 1},
        "inner_assignment": {row.patient_id: index % 4 for index, row in enumerate(stats)},
        "inner_folds": [],
        "training_patients": sorted(row.patient_id for row in stats),
    }
    built = build_balanced_outer_manifest_v1(
        source,
        assignment=assignment,
        patient_stats={row.patient_id: row for row in stats},
        outer_fold=2,
        seed=43,
    )
    assert built is not source
    assert built["outer_folds"][0] == source["outer_folds"][0]
    assert built["outer_folds"][1] == source["outer_folds"][1]
    assert built["outer_folds"][3] == source["outer_folds"][3]
    assert built["outer_folds"][4] == source["outer_folds"][4]
    entry = built["outer_folds"][2]
    assert entry["held_out_patients"] == ["held"]
    assert entry["training_patients"] == source["outer_folds"][2]["training_patients"]
    assert entry["inner_assignment"] == assignment
    assert [len(row["held_out_patients"]) for row in entry["inner_folds"]] == [10] * 4
    assert all(len(row["training_patients"]) == 30 for row in entry["inner_folds"])
    assert built["convnext_balanced_inner_assignment"]["outer_fold"] == 2
    assert built["convnext_balanced_inner_assignment"]["seed"] == 43


def test_preparer_dry_contract_is_independent_train_only_and_no_outer_truth():
    contract = runner.build_dry_run_contract()
    assert contract["scope"] == "train_only_outer2_balanced_inner_manifest_v1"
    assert contract["source_split"] == "train"
    assert contract["outer_fold"] == 2
    assert contract["inner_folds"] == 4
    assert contract["seed"] == 43
    assert contract["expected_training_patients"] == 560
    assert contract["expected_patients_per_fold"] == 140
    assert contract["source_manifest_sha256"] == runner.SOURCE_MANIFEST_SHA256
    assert contract["timeline_labels_used"] is True
    assert contract["event_truth_used"] is False
    assert contract["outer_held_labels_used"] is False
    assert contract["outer_held_truth_used"] is False
    assert contract["xgboost_accessed"] is False
    assert contract["tcn_accessed"] is False
    assert contract["dev_eval_accessed"] is False
    assert contract["shared_manifest_modified"] is False


def test_restricted_sampler_never_indexes_outer_held_labels():
    class GuardedLabels:
        ndim = 1
        size = 8
        shape = (8,)

        def __init__(self):
            self.values = np.asarray([0, 1, 1, 0, 1, 1, 0, 0], dtype=np.int8)
            self.accessed: list[list[int]] = []

        def __getitem__(self, key):
            indices = np.arange(self.size)[key]
            values = np.atleast_1d(indices).astype(int)
            if np.any(values >= 4):
                raise AssertionError("outer-held label was indexed")
            self.accessed.append(values.tolist())
            return self.values[key]

    labels = GuardedLabels()
    config = SimpleNamespace(
        seed=43,
        positive_samples_per_run=3,
        max_negative_per_record=24,
        background_negative_per_record=1,
        negative_to_positive_ratio=2.0,
        short_event_weight=2.0,
        medium_event_weight=1.5,
    )
    plan = build_restricted_event_balanced_sample_plan_v1(
        labels,
        np.asarray([1] * 4 + [2] * 4, dtype=np.uint16),
        np.asarray([10] * 4 + [20] * 4, dtype=np.uint16),
        np.asarray([0] * 4 + [2] * 4, dtype=np.int8),
        train_patient_codes={1},
        held_patient_codes={2},
        config=config,
    )
    assert plan.row_indices.size > 0
    assert np.all(plan.row_indices < 4)
    assert labels.accessed
    assert all(max(indices) < 4 for indices in labels.accessed)
    assert "outer_held_labels_not_indexed" in plan.provenance
