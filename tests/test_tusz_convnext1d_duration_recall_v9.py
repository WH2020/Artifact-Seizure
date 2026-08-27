"""TDD contracts for the train-only ConvNeXt duration-recall ablation v9."""

from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Seizure_Detection.optimized_pipeline.convnext1d_duration_recall_sampling_v9 import (  # noqa: E402
    DurationRecallSamplingConfigV9,
    build_duration_recall_sample_plan_v9,
    derive_duration_recall_route_v9,
)
from Seizure_Detection import (  # noqa: E402
    train_tusz_convnext1d_duration_recall_fold3_ablation_v9 as runner,
)


class _GuardedLabels:
    def __init__(self, values: np.ndarray, allowed_rows: set[int]):
        self._values = np.asarray(values, dtype=np.int8)
        self._allowed = set(int(value) for value in allowed_rows)
        self.ndim = self._values.ndim
        self.size = self._values.size
        self.accessed: list[int] = []

    def __getitem__(self, item):
        rows = np.arange(self.size, dtype=np.int64)[item]
        selected = np.asarray(rows, dtype=np.int64).reshape(-1)
        if any(int(row) not in self._allowed for row in selected):
            raise AssertionError("duration sampler indexed a sealed label row")
        self.accessed.extend(int(row) for row in selected)
        return self._values[item]


def _sampling_fixture():
    lengths = (8, 20, 45, 75)
    labels: list[int] = []
    patients: list[int] = []
    records: list[int] = []
    for record, length in enumerate(lengths):
        local = [0, 0, *([1] * length), 0, 0]
        labels.extend(local)
        patients.extend([1] * len(local))
        records.extend([record] * len(local))
    sealed_start = len(labels)
    labels.extend([1] * 80)
    patients.extend([0] * 80)
    records.extend([99] * 80)
    arrays = (
        np.asarray(labels, dtype=np.int8),
        np.asarray(patients, dtype=np.int64),
        np.asarray(records, dtype=np.int64),
        np.full(len(labels), 2, dtype=np.int8),
    )
    return arrays, set(range(sealed_start)), lengths


def test_duration_sampler_increases_coverage_and_weight_after_ten_seconds():
    arrays, allowed_rows, _lengths = _sampling_fixture()
    labels = _GuardedLabels(arrays[0], allowed_rows)
    config = DurationRecallSamplingConfigV9(
        anchors_le_10=3,
        anchors_10_30=6,
        anchors_30_60=9,
        anchors_gt_60=12,
        weight_le_10=1.0,
        weight_10_30=1.25,
        weight_30_60=1.5,
        weight_gt_60=1.75,
        negative_to_positive_ratio=0.0,
        background_negative_per_record=0,
    )
    plan = build_duration_recall_sample_plan_v9(
        labels,
        arrays[1],
        arrays[2],
        arrays[3],
        train_patient_codes={1},
        held_patient_codes={0},
        config=config,
    )

    assert labels.accessed
    assert set(labels.accessed) <= allowed_rows
    assert plan.audit["positive_runs_by_stratum"] == {
        "le_10": 1,
        "10_30": 1,
        "30_60": 1,
        "gt_60": 1,
    }
    assert plan.audit["positive_samples_by_stratum"] == {
        "le_10": 3,
        "10_30": 6,
        "30_60": 9,
        "gt_60": 12,
    }
    np.testing.assert_array_equal(
        np.unique(plan.sample_weights, return_counts=True)[1],
        np.asarray([3, 6, 9, 12]),
    )
    assert plan.audit["longer_than_10_positive_samples"] == 27
    assert plan.audit["sealed_label_rows_accessed"] == 0


def test_duration_sampler_is_deterministic_and_record_bounded():
    arrays, allowed_rows, _lengths = _sampling_fixture()
    first = build_duration_recall_sample_plan_v9(
        _GuardedLabels(arrays[0], allowed_rows),
        arrays[1],
        arrays[2],
        arrays[3],
        train_patient_codes={1},
        held_patient_codes={0},
    )
    second = build_duration_recall_sample_plan_v9(
        _GuardedLabels(arrays[0], allowed_rows),
        arrays[1],
        arrays[2],
        arrays[3],
        train_patient_codes={1},
        held_patient_codes={0},
    )
    np.testing.assert_array_equal(first.row_indices, second.row_indices)
    np.testing.assert_array_equal(first.sample_weights, second.sample_weights)
    assert first.audit == second.audit
    assert not first.row_indices.flags.writeable
    assert not first.sample_weights.flags.writeable


@pytest.mark.parametrize(
    "kwargs",
    [
        {"anchors_10_30": 0},
        {"anchors_30_60": 5, "anchors_10_30": 6},
        {"weight_gt_60": 0.5},
        {"max_negative_per_record": 0},
    ],
)
def test_duration_sampling_config_rejects_invalid_resource_or_monotonicity(kwargs):
    with pytest.raises(ValueError):
        DurationRecallSamplingConfigV9(**kwargs)


def test_duration_route_uses_only_folds_one_and_two_and_seals_fold_zero():
    assignment = {"p0": 0, "p1": 1, "p2": 2, "p3": 3}
    route = derive_duration_recall_route_v9(
        inner_assignment=assignment,
        outer_training=set(assignment),
        outer_held={"outer"},
        patient_codes={"p0": 0, "p1": 1, "p2": 2, "p3": 3, "outer": 9},
        record_codes={
            "p0": (10,),
            "p1": (11,),
            "p2": (12,),
            "p3": (13,),
            "outer": (99,),
        },
    )
    assert route.train_patients == ("p1", "p2")
    assert route.validation_patients == ("p3",)
    assert route.sealed_fold0_patients == ("p0",)
    assert route.train_codes == frozenset({1, 2})
    assert route.validation_codes == frozenset({3})
    assert route.sealed_fold0_codes == frozenset({0})
    assert not (
        route.train_codes
        & (route.validation_codes | route.sealed_fold0_codes | route.outer_held_codes)
    )
    assert route.to_artifact()["fold0_labels_waveforms_probabilities_accessed"] is False


def test_runner_contract_freezes_baseline_threshold_and_excludes_other_models():
    contract = runner.build_dry_run_contract()
    assert contract["source_split"] == "train"
    assert contract["training_inner_folds"] == [1, 2]
    assert contract["validation_inner_fold"] == 3
    assert contract["sealed_inner_fold"] == 0
    assert contract["fold0_labels_waveforms_probabilities_accessed"] is False
    assert contract["threshold_policy"] == "freeze_on_baseline_then_apply_unchanged_to_duration_model"
    assert contract["primary_metric"] == "event_sensitivity_duration_gt_10_seconds"
    assert contract["candidate_gate_used"] is False
    assert contract["xgboost_accessed"] is False
    assert contract["tcn_accessed"] is False
    assert contract["transformer_accessed"] is False
    assert contract["require_guard_present"] is False
    assert contract["promotable"] is False
    assert contract["hard_rss_delta_limit_bytes_exclusive"] == 512 * 1024 * 1024


def test_fold3_truth_loader_skips_sealed_numeric_fields(tmp_path):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=runner.TRAIN_EVENT_COLUMNS)
    writer.writeheader()
    writer.writerow(
        {
            "split": "train",
            "patient_token": "sealed",
            "patient_id": "sealed-p0",
            "record_id": "sealed-record",
            "event_ordinal": "not-parsed",
            "start_seconds": "not-parsed",
            "stop_seconds": "not-parsed",
            "duration_seconds": "not-parsed",
            "record_coverage": "not-parsed",
            "event_class": "not-parsed",
        }
    )
    writer.writerow(
        {
            "split": "train",
            "patient_token": "fold3",
            "patient_id": "fold3-patient",
            "record_id": "fold3-record",
            "event_ordinal": "1",
            "start_seconds": "12.5",
            "stop_seconds": "32.5",
            "duration_seconds": "20",
            "record_coverage": "0.2",
            "event_class": "regular",
        }
    )
    path = tmp_path / "events.csv"
    path.write_text(stream.getvalue(), encoding="utf-8", newline="")
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    events, audit = runner._load_fold3_truth(
        path,
        expected_sha256=expected,
        validation_patients={"fold3-patient"},
        validation_records=[
            {
                "patient_id": "fold3-patient",
                "record_id": "fold3-record",
                "record_code": 13,
                "duration_seconds": 100.0,
            }
        ],
    )
    assert events == [runner.Interval("13", 12.5, 32.5)]
    assert audit["non_fold3_rows_numeric_fields_parsed"] == 0
    assert audit["fold0_event_intervals_used"] == 0
