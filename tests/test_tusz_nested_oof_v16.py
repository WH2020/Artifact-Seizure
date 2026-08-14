import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Seizure_Detection"))

from optimized_pipeline.contracts import WindowBatch
from optimized_pipeline.nested_oof_v16 import (
    ModelFactories,
    NestedV16Config,
    cross_fitted_platt,
)
import optimized_pipeline.nested_oof_v16 as nested_oof_v16
from optimized_pipeline.nested_validation import build_nested_fold_manifest
from optimized_pipeline.postprocessing import Interval
from train_tusz_sequential_confirmation import SOURCE_FEATURE_SCHEMA_ID


def synthetic_window_batch(patient_count=6, rows_per_patient=2):
    patients = np.repeat(
        [f"p{value}" for value in range(patient_count)], rows_per_patient
    )
    records = np.repeat(
        [f"r{value}" for value in range(patient_count)], rows_per_patient
    )
    starts = np.tile(np.arange(rows_per_patient, dtype=float), patient_count)
    labels = (np.arange(patients.size) % 2).astype(np.int8)
    return WindowBatch(
        features=np.zeros((patients.size, 80), dtype=np.float32),
        labels=labels,
        patient_ids=patients,
        record_ids=records,
        starts_seconds=starts,
        window_seconds=1.0,
        feature_schema_id=SOURCE_FEATURE_SCHEMA_ID,
    )


def synthetic_patient_statistics(patient_count=6):
    return {
        f"p{value}": {
            "tier30": patient_count - value,
            "tier10": patient_count + value,
            "seconds": 100.0 + value,
            "records": 1,
        }
        for value in range(patient_count)
    }


def synthetic_outer_timeline(patient_count=6, rows_per_patient=400):
    batch = synthetic_window_batch(patient_count, rows_per_patient)
    events = [
        Interval(f"r{value}", 10.0, 200.0)
        for value in range(patient_count)
        if value % 2 == 0
    ]
    durations = {f"r{value}": float(rows_per_patient) for value in range(patient_count)}
    statistics = {
        f"p{value}": {
            "tier30": int(value % 2 == 0),
            "tier10": int(value % 2 == 0),
            "seconds": float(rows_per_patient),
            "records": 1,
        }
        for value in range(patient_count)
    }
    return batch, events, durations, build_nested_fold_manifest(
        statistics, outer_folds=3, inner_folds=2
    )


class RecordingCalibrator:
    def fit(self, probability, labels):
        self.value = float(np.mean(labels))
        return self

    def transform(self, probability):
        return np.full(np.asarray(probability).shape, self.value, dtype=np.float32)

    def to_dict(self):
        return {"constant": self.value}


class ConstantProbabilityModel:
    def __init__(self, value):
        self.value = float(value)

    def predict(self, features):
        return np.full(features.shape[0], self.value, dtype=np.float32)

    def predict_proba(self, features):
        positive = np.full(features.shape[0], self.value, dtype=np.float32)
        return np.column_stack((1.0 - positive, positive))


def recording_model_factories():
    calls = []

    def fit_v11_oof(batch, labels, fold_ids, config):
        calls.append(
            {
                "operation": "fit_v11_oof",
                "patients": sorted(set(batch.patient_ids)),
            }
        )
        probability = (np.arange(batch.size, dtype=np.float32) + 1.0) / (
            batch.size + 1.0
        )
        audit = [
            {
                "fold": int(fold),
                "training_patients": sorted(
                    set(batch.patient_ids[fold_ids != fold])
                ),
                "scored_patients": sorted(set(batch.patient_ids[fold_ids == fold])),
            }
            for fold in sorted(np.unique(fold_ids))
        ]
        return probability, audit

    def fit_v11_final(batch, labels, config):
        calls.append(
            {
                "operation": "fit_v11_final",
                "patients": sorted(set(batch.patient_ids)),
            }
        )
        return ConstantProbabilityModel(0.5)

    def score_v11(model, batch, config):
        calls.append(
            {
                "operation": "score_v11",
                "patients": sorted(set(batch.patient_ids)),
            }
        )
        return np.full(batch.size, model.value, dtype=np.float32)

    factories = ModelFactories(
        fit_v11_oof=fit_v11_oof,
        fit_v11_final=fit_v11_final,
        score_v11=score_v11,
        make_calibrator=RecordingCalibrator,
        fit_continuous=lambda features, target, patient_ids, config: (
            ConstantProbabilityModel(0.1)
        ),
        fit_tier=lambda features, target, patient_ids, sampler_candidate, config: {
            name: ConstantProbabilityModel(value)
            for name, value in (("tier10", 0.7), ("tier30", 0.5), ("tier90", 0.2))
        },
    )
    object.__setattr__(factories, "calls", calls)
    return factories


def test_cross_fitted_platt_never_fits_on_scored_fold():
    calibrated, audit = cross_fitted_platt(
        raw_probability=np.array([0.1, 0.2, 0.8, 0.9]),
        labels=np.array([0, 0, 1, 1]),
        fold_ids=np.array([0, 0, 1, 1]),
        calibrator_factory=RecordingCalibrator,
    )

    assert audit[0]["fit_indices"] == [2, 3]
    assert audit[0]["scored_indices"] == [0, 1]
    assert audit[1]["fit_indices"] == [0, 1]
    assert audit[1]["scored_indices"] == [2, 3]
    assert np.array_equal(calibrated, np.array([1.0, 1.0, 0.0, 0.0]))
    assert np.isfinite(calibrated).all()
    assert np.all((calibrated >= 0.0) & (calibrated <= 1.0))


def test_cross_fitted_platt_excludes_ignored_labels_but_scores_their_rows():
    calibrated, audit = cross_fitted_platt(
        raw_probability=np.array([0.1, 0.2, 0.8, 0.3, 0.4, 0.9]),
        labels=np.array([0, -1, 1, 0, -1, 1]),
        fold_ids=np.array([0, 0, 0, 1, 1, 1]),
        calibrator_factory=RecordingCalibrator,
    )

    assert audit[0]["fit_indices"] == [3, 5]
    assert audit[0]["scored_indices"] == [0, 1, 2]
    assert audit[0]["fit_label_counts"] == {"0": 1, "1": 1, "ignored": 0}
    assert np.array_equal(calibrated, np.full(6, 0.5, dtype=np.float32))


def test_outer_upstream_excludes_held_patients_from_every_fit():
    batch = synthetic_window_batch(patient_count=6, rows_per_patient=2)
    manifest = build_nested_fold_manifest(
        synthetic_patient_statistics(patient_count=6), outer_folds=3, inner_folds=2
    )
    factories = recording_model_factories()

    result = nested_oof_v16.build_outer_upstream(
        batch=batch,
        labels=batch.labels.astype(np.int8),
        manifest=manifest,
        outer_fold=0,
        config=NestedV16Config(outer_folds=3, inner_folds=2, n_estimators=1),
        factories=factories,
    )

    held = set(result.outer_held_patients)
    for component in result.fit_audits:
        assert not held & set(component["training_patients"])
        if component["component"] == "v11_inner_oof":
            fit_indices = np.asarray(component["fit_source_indices"])
            scored_indices = np.asarray(component["scored_source_indices"])
            assert not set(fit_indices) & set(scored_indices)
            assert component["training_patients"] == sorted(
                set(batch.patient_ids[fit_indices])
            )
            assert component["scored_patients"] == sorted(
                set(batch.patient_ids[scored_indices])
            )
            assert component["fit_label_counts"] == {
                "0": int(np.sum(batch.labels[fit_indices] == 0)),
                "1": int(np.sum(batch.labels[fit_indices] == 1)),
                "ignored": int(np.sum(batch.labels[fit_indices] < 0)),
            }
            assert component["scored_label_counts"] == {
                "0": int(np.sum(batch.labels[scored_indices] == 0)),
                "1": int(np.sum(batch.labels[scored_indices] == 1)),
                "ignored": int(np.sum(batch.labels[scored_indices] < 0)),
            }
    assert set(result.outer_scored_patients) == held
    assert np.isfinite(result.inner_oof_raw_probability).all()
    assert np.isfinite(result.inner_oof_calibrated_probability).all()
    assert np.isfinite(result.outer_raw_probability).all()
    assert np.isfinite(result.outer_calibrated_probability).all()
    assert all(
        not held & set(call["patients"])
        for call in factories.calls
        if call["operation"].startswith("fit_")
    )
    assert [
        call["patients"]
        for call in factories.calls
        if call["operation"] == "score_v11"
    ] == [sorted(held)]


def test_nested_upstream_preserves_row_identity_and_scores_once():
    combined = nested_oof_v16.combine_outer_identity(
        [np.array([0, 3]), np.array([1, 4]), np.array([2, 5])], total_rows=6
    )

    assert np.array_equal(combined["source_indices"], np.arange(6))
    assert np.array_equal(combined["score_count"], np.ones(6, dtype=np.int8))
    assert np.array_equal(combined["outer_fold"], np.array([0, 1, 2, 0, 1, 2]))


def test_outer_upstream_rejects_manifest_patient_mismatch():
    batch = synthetic_window_batch(patient_count=7, rows_per_patient=2)
    manifest = build_nested_fold_manifest(
        synthetic_patient_statistics(patient_count=6), outer_folds=3, inner_folds=2
    )

    with pytest.raises(ValueError, match="fold manifest"):
        nested_oof_v16.build_outer_upstream(
            batch=batch,
            labels=batch.labels.astype(np.int8),
            manifest=manifest,
            outer_fold=0,
            config=NestedV16Config(outer_folds=3, inner_folds=2, n_estimators=1),
            factories=recording_model_factories(),
        )


def test_combined_outer_results_restore_source_order_independent_of_fold_order():
    batch = synthetic_window_batch(patient_count=6, rows_per_patient=2)
    manifest = build_nested_fold_manifest(
        synthetic_patient_statistics(patient_count=6), outer_folds=3, inner_folds=2
    )
    config = NestedV16Config(outer_folds=3, inner_folds=2, n_estimators=1)
    results = [
        nested_oof_v16.build_outer_upstream(
            batch,
            batch.labels,
            manifest,
            outer_fold,
            config,
            recording_model_factories(),
        )
        for outer_fold in range(3)
    ]

    combined = nested_oof_v16.combine_outer_upstream_results(
        list(reversed(results)), total_rows=batch.size
    )

    assert np.array_equal(combined["source_indices"], np.arange(batch.size))
    assert np.array_equal(combined["score_count"], np.ones(batch.size, dtype=np.int8))
    assert np.array_equal(
        combined["outer_fold"],
        np.asarray([manifest["outer_assignment"][patient] for patient in batch.patient_ids]),
    )
    assert np.array_equal(
        combined["outer_raw_probability"], np.full(batch.size, 0.5)
    )
    assert np.array_equal(
        combined["outer_calibrated_probability"], np.full(batch.size, 0.5)
    )


def test_cross_fitted_platt_rejects_noncontiguous_or_patient_overlapping_folds():
    with pytest.raises(ValueError, match="contiguous"):
        cross_fitted_platt(
            np.array([0.1, 0.9]),
            np.array([0, 1]),
            np.array([0, 2]),
            RecordingCalibrator,
        )
    with pytest.raises(ValueError, match="patient overlap"):
        cross_fitted_platt(
            np.array([0.1, 0.2, 0.8, 0.9]),
            np.array([0, 0, 1, 1]),
            np.array([0, 1, 0, 1]),
            RecordingCalibrator,
            patient_ids=np.array(["p0", "p0", "p1", "p1"]),
        )


def test_identity_combine_rejects_missing_or_duplicate_outer_scores():
    with pytest.raises(ValueError, match="exactly once"):
        nested_oof_v16.combine_outer_identity(
            [np.array([0, 1]), np.array([1, 2])], total_rows=4
        )


def test_outer_upstream_rejects_nonfinite_held_probability():
    batch = synthetic_window_batch(patient_count=6, rows_per_patient=2)
    manifest = build_nested_fold_manifest(
        synthetic_patient_statistics(patient_count=6), outer_folds=3, inner_folds=2
    )
    factories = recording_model_factories()
    factories = replace(
        factories,
        score_v11=lambda model, held_batch, config: np.full(
            held_batch.size, np.nan, dtype=np.float32
        ),
    )

    with pytest.raises(ValueError, match=r"outer-held.*finite.*\[0, 1\]"):
        nested_oof_v16.build_outer_upstream(
            batch,
            batch.labels,
            manifest,
            0,
            NestedV16Config(outer_folds=3, inner_folds=2, n_estimators=1),
            factories,
        )


def test_v11_adapters_delegate_to_existing_full_timeline_primitives(monkeypatch):
    import train_tusz_oof_hard_negatives as v11

    batch = synthetic_window_batch(patient_count=2, rows_per_patient=2)
    labels = batch.labels
    fold_ids = np.array([0, 0, 1, 1])
    config = NestedV16Config(
        outer_folds=2, inner_folds=2, n_estimators=7, inference_chunk_rows=13
    )
    calls = []
    model = ConstantProbabilityModel(0.4)
    history = object()

    def fake_oof(received_batch, received_labels, received_fold_ids, **kwargs):
        calls.append(("oof", received_batch, received_labels, received_fold_ids, kwargs))
        return np.full(received_batch.size, 0.4), [{"fold": 0}, {"fold": 1}]

    def fake_final(received_batch, received_labels, **kwargs):
        calls.append(("final", received_batch, received_labels, kwargs))
        return model, np.array([0]), np.array([1.0]), {"rows": 1}

    def fake_selection(
        received_labels,
        patient_ids,
        allowed_patients,
        hard_negative_indices,
        hard_negative_weight,
        positive_weight_multiplier,
        maximum_rows_per_patient,
        minimum_positive_rows_per_patient,
        random_state,
    ):
        selected = np.flatnonzero(
            np.isin(patient_ids, sorted(allowed_patients))
            & (np.asarray(received_labels) >= 0)
        )
        calls.append(("selection", selected.copy(), random_state))
        return selected, np.ones(selected.size), {"rows": int(selected.size)}

    def fake_history(received_batch):
        calls.append(("history", received_batch))
        return history

    def fake_score(received_model, received_batch, indices, received_history, chunk_rows):
        calls.append(
            (
                "score",
                received_model,
                received_batch,
                indices,
                received_history,
                chunk_rows,
            )
        )
        return np.full(indices.size, 0.4)

    monkeypatch.setattr(v11, "fit_patient_oof_probabilities", fake_oof)
    monkeypatch.setattr(v11, "_fit_full_model", fake_final)
    monkeypatch.setattr(v11, "_selection_with_hard_negatives", fake_selection)
    monkeypatch.setattr(v11, "prepare_causal_history", fake_history)
    monkeypatch.setattr(v11, "score_timeline_indices", fake_score)

    oof, _ = nested_oof_v16.fit_v11_oof_adapter(batch, labels, fold_ids, config)
    fitted = nested_oof_v16.fit_v11_final_adapter(batch, labels, config)
    scored = nested_oof_v16.score_v11_adapter(fitted, batch, config)

    assert np.array_equal(oof, np.full(batch.size, 0.4))
    assert fitted.model is model
    assert np.array_equal(fitted.fit_indices, np.array([0]))
    assert np.array_equal(scored, np.full(batch.size, 0.4))
    assert [row["fit_indices"] for row in _] == [[2, 3], [0, 1]]
    oof_call = next(call for call in calls if call[0] == "oof")
    final_call = next(call for call in calls if call[0] == "final")
    score_call = next(call for call in calls if call[0] == "score")
    assert oof_call[4]["n_estimators"] == 7
    assert oof_call[4]["inference_chunk_rows"] == 13
    assert final_call[3]["hard_negative_indices"] == ()
    assert score_call[1] is model
    assert np.array_equal(score_call[3], np.arange(batch.size))
    assert score_call[4] is history
    assert score_call[5] == 13


def test_outer_calibrator_audit_records_only_rows_used_to_fit():
    batch = synthetic_window_batch(patient_count=6, rows_per_patient=2)
    labels = batch.labels.copy()
    labels[2:4] = -1
    manifest = build_nested_fold_manifest(
        synthetic_patient_statistics(patient_count=6), outer_folds=3, inner_folds=2
    )
    result = nested_oof_v16.build_outer_upstream(
        batch,
        labels,
        manifest,
        0,
        NestedV16Config(outer_folds=3, inner_folds=2, n_estimators=1),
        recording_model_factories(),
    )
    final_audit = next(
        audit
        for audit in result.fit_audits
        if audit["component"] == "platt_outer_final"
    )

    assert 2 not in final_audit["fit_source_indices"]
    assert final_audit["fit_source_indices"] == final_audit[
        "calibration_fit_source_indices"
    ]
    assert "p1" not in final_audit["training_patients"]
    assert "p1" in final_audit["candidate_training_patients"]


def test_combined_outer_results_reject_patient_scored_in_two_outer_folds():
    batch = synthetic_window_batch(patient_count=6, rows_per_patient=2)
    manifest = build_nested_fold_manifest(
        synthetic_patient_statistics(patient_count=6), outer_folds=3, inner_folds=2
    )
    config = NestedV16Config(outer_folds=3, inner_folds=2, n_estimators=1)
    results = [
        nested_oof_v16.build_outer_upstream(
            batch,
            batch.labels,
            manifest,
            outer_fold,
            config,
            recording_model_factories(),
        )
        for outer_fold in range(3)
    ]
    overlapping_patient = results[0].outer_held_patients[0]
    results[1] = replace(
        results[1],
        outer_held_patients=[overlapping_patient],
        outer_scored_patients=[overlapping_patient],
    )

    with pytest.raises(ValueError, match="held patient overlap"):
        nested_oof_v16.combine_outer_upstream_results(results, batch.size)


def test_platt_factory_returns_the_existing_calibrator():
    from optimized_pipeline.calibration import PlattCalibrator

    assert isinstance(nested_oof_v16.make_platt_calibrator(), PlattCalibrator)


def test_outer_upstream_rejects_inner_record_overlap_before_v11_fit():
    original = synthetic_window_batch(patient_count=6, rows_per_patient=2)
    manifest = build_nested_fold_manifest(
        synthetic_patient_statistics(patient_count=6), outer_folds=3, inner_folds=2
    )
    inner_assignment = manifest["outer_folds"][0]["inner_assignment"]
    first = next(patient for patient, fold in inner_assignment.items() if fold == 0)
    second = next(patient for patient, fold in inner_assignment.items() if fold == 1)
    records = original.record_ids.copy()
    records[np.isin(original.patient_ids, [first, second])] = "shared-inner-record"
    batch = WindowBatch(
        features=original.features,
        labels=original.labels,
        patient_ids=original.patient_ids,
        record_ids=records,
        starts_seconds=original.starts_seconds,
        window_seconds=original.window_seconds,
        feature_schema_id=original.feature_schema_id,
    )
    factories = recording_model_factories()

    with pytest.raises(ValueError, match=r"outer-0.*inner-[01].*record overlap"):
        nested_oof_v16.build_outer_upstream(
            batch,
            batch.labels,
            manifest,
            0,
            NestedV16Config(outer_folds=3, inner_folds=2, n_estimators=1),
            factories,
        )
    assert factories.calls == []


def test_default_oof_adapter_audit_maps_real_500_row_cap_to_source_indices(
    monkeypatch,
):
    import train_tusz_oof_hard_negatives as v11

    row_counts = {"p0": 2, "p1": 600, "p2": 2, "p3": 2, "p4": 2, "p5": 2}
    patients = np.concatenate(
        [np.repeat(patient, rows) for patient, rows in row_counts.items()]
    )
    records = np.concatenate(
        [np.repeat(f"r{patient[1:]}", rows) for patient, rows in row_counts.items()]
    )
    starts = np.concatenate(
        [np.arange(rows, dtype=float) for rows in row_counts.values()]
    )
    labels = np.concatenate(
        [(np.arange(rows) % 2).astype(np.int8) for rows in row_counts.values()]
    )
    batch = WindowBatch(
        features=np.zeros((patients.size, 80), dtype=np.float32),
        labels=labels,
        patient_ids=patients,
        record_ids=records,
        starts_seconds=starts,
        window_seconds=1.0,
        feature_schema_id=SOURCE_FEATURE_SCHEMA_ID,
    )
    manifest = build_nested_fold_manifest(
        synthetic_patient_statistics(patient_count=6), outer_folds=3, inner_folds=2
    )

    def fake_oof(received_batch, received_labels, fold_ids, **kwargs):
        probability = np.full(received_batch.size, 0.5, dtype=np.float32)
        audit = [
            {
                "fold": int(fold),
                "training_patients": sorted(
                    set(received_batch.patient_ids[fold_ids != fold])
                ),
                "scored_patients": sorted(
                    set(received_batch.patient_ids[fold_ids == fold])
                ),
            }
            for fold in sorted(np.unique(fold_ids))
        ]
        return probability, audit

    def fake_final(received_batch, received_labels, **kwargs):
        selected, weights, sampling = v11._selection_with_hard_negatives(
            received_labels,
            received_batch.patient_ids,
            set(received_batch.patient_ids),
            kwargs["hard_negative_indices"],
            kwargs["hard_negative_weight"],
            kwargs["positive_weight_multiplier"],
            kwargs["maximum_rows_per_patient"],
            kwargs["minimum_positive_rows_per_patient"],
            kwargs["random_state"],
        )
        return ConstantProbabilityModel(0.5), selected, weights, sampling

    monkeypatch.setattr(v11, "fit_patient_oof_probabilities", fake_oof)
    monkeypatch.setattr(v11, "_fit_full_model", fake_final)
    factories = replace(
        recording_model_factories(),
        fit_v11_oof=nested_oof_v16.fit_v11_oof_adapter,
        fit_v11_final=nested_oof_v16.fit_v11_final_adapter,
        score_v11=lambda model, held_batch, config: np.full(
            held_batch.size, 0.5, dtype=np.float32
        ),
    )
    result = nested_oof_v16.build_outer_upstream(
        batch,
        labels,
        manifest,
        0,
        NestedV16Config(outer_folds=3, inner_folds=2, n_estimators=1),
        factories,
    )

    p1_source = set(np.flatnonzero(batch.patient_ids == "p1"))
    audits_with_p1 = [
        audit
        for audit in result.fit_audits
        if audit["component"] == "v11_inner_oof"
        and "p1" in audit["training_patients"]
    ]
    assert len(audits_with_p1) == 1
    selected_p1 = [
        index
        for index in audits_with_p1[0]["fit_source_indices"]
        if index in p1_source
    ]
    assert len(selected_p1) == 500
    assert len(set(selected_p1)) == 500
    assert set(selected_p1) <= p1_source
    assert sum(audits_with_p1[0]["fit_label_counts"].values()) == len(
        audits_with_p1[0]["fit_source_indices"]
    )
    final_audit = next(
        audit
        for audit in result.fit_audits
        if audit["component"] == "v11_outer_final"
    )
    final_selected_p1 = [
        index for index in final_audit["fit_source_indices"] if index in p1_source
    ]
    assert len(final_selected_p1) == 500
    assert final_audit["provenance"] == "v11_full_model_selected_indices"


def test_inner_v11_metadata_excludes_ignored_only_patient_from_actual_fit():
    batch = synthetic_window_batch(patient_count=6, rows_per_patient=2)
    labels = batch.labels.copy()
    labels[2:4] = -1
    manifest = build_nested_fold_manifest(
        synthetic_patient_statistics(patient_count=6), outer_folds=3, inner_folds=2
    )
    base = recording_model_factories()

    def fit_v11_oof(received_batch, received_labels, fold_ids, config):
        probability = np.full(received_batch.size, 0.5, dtype=np.float32)
        audit = []
        for fold in sorted(np.unique(fold_ids)):
            fit_indices = np.flatnonzero(
                (fold_ids != fold) & (np.asarray(received_labels) >= 0)
            )
            scored_indices = np.flatnonzero(fold_ids == fold)
            audit.append(
                {
                    "fold": int(fold),
                    "fit_indices": fit_indices.tolist(),
                    "scored_indices": scored_indices.tolist(),
                    "training_patients": sorted(
                        set(received_batch.patient_ids[fit_indices])
                    ),
                    "scored_patients": sorted(
                        set(received_batch.patient_ids[scored_indices])
                    ),
                }
            )
        return probability, audit

    result = nested_oof_v16.build_outer_upstream(
        batch,
        labels,
        manifest,
        0,
        NestedV16Config(outer_folds=3, inner_folds=2, n_estimators=1),
        replace(base, fit_v11_oof=fit_v11_oof),
    )

    inner_audits = [
        audit
        for audit in result.fit_audits
        if audit["component"] == "v11_inner_oof"
    ]
    assert all("p1" not in audit["training_patients"] for audit in inner_audits)
    assert all(
        all(labels[index] >= 0 for index in audit["fit_source_indices"])
        for audit in inner_audits
    )


@pytest.mark.parametrize("bad_fit_indices", ([0, 0], [999]))
def test_outer_upstream_rejects_invalid_inner_v11_fit_metadata(bad_fit_indices):
    batch = synthetic_window_batch(patient_count=6, rows_per_patient=2)
    manifest = build_nested_fold_manifest(
        synthetic_patient_statistics(patient_count=6), outer_folds=3, inner_folds=2
    )
    base = recording_model_factories()

    def fit_v11_oof(received_batch, labels, fold_ids, config):
        probability, audit = base.fit_v11_oof(
            received_batch, labels, fold_ids, config
        )
        audit[0]["fit_indices"] = list(bad_fit_indices)
        audit[0]["scored_indices"] = np.flatnonzero(fold_ids == 0).tolist()
        return probability, audit

    with pytest.raises(ValueError, match=r"v11 OOF.*fit indices"):
        nested_oof_v16.build_outer_upstream(
            batch,
            batch.labels,
            manifest,
            0,
            NestedV16Config(outer_folds=3, inner_folds=2, n_estimators=1),
            replace(base, fit_v11_oof=fit_v11_oof),
        )


def test_run_outer_fold_selects_only_on_inner_and_scores_outer_once():
    batch, events, durations, manifest = synthetic_outer_timeline()
    result = nested_oof_v16.run_outer_fold(
        batch=batch,
        events=events,
        durations=durations,
        manifest=manifest,
        outer_fold=0,
        config=NestedV16Config(outer_folds=3, inner_folds=2, n_estimators=1),
        factories=recording_model_factories(),
    )

    assert result.selection_source == "outer_train_inner_oof_only"
    assert not set(result.outer_held_patients) & set(result.selection_patients)
    assert np.all(result.outer_score_count == 1)
    assert result.outer_score_count.size == result.outer_source_indices.size
    assert result.continuous_prediction.shape == result.outer_source_indices.shape
    assert np.all(result.tier10_probability >= result.tier30_probability)
    assert np.all(result.tier30_probability >= result.tier90_probability)
    assert all(not hasattr(value, "predict") for value in vars(result).values())


def test_run_outer_fold_rejects_nonfrozen_notification_state_before_fit():
    batch, events, durations, manifest = synthetic_outer_timeline()
    factories = recording_model_factories()

    with pytest.raises(ValueError, match="frozen notification state"):
        nested_oof_v16.run_outer_fold(
            batch,
            events,
            durations,
            manifest,
            0,
            NestedV16Config(
                outer_folds=3,
                inner_folds=2,
                n_estimators=1,
                reset_ratio=0.7,
            ),
            factories,
        )
    assert factories.calls == []


def test_episode_candidate_changes_only_tier30_model_sampling():
    patients = np.repeat(["p0", "p1", "p2", "p3"], 2)
    records = np.repeat(["r0", "r1", "r2", "r3"], 2)
    folds = np.repeat([0, 1, 0, 1], 2)
    target = np.tile(np.array([0.0, 0.4]), 4)
    base = recording_model_factories()
    calls = []

    def fit_tier(features, target, patient_ids, sampler_candidate, config):
        calls.append(sampler_candidate)
        values = (
            {"tier10": 0.9, "tier30": 0.2, "tier90": 0.7}
            if sampler_candidate == "baseline_sampler"
            else {"tier10": 0.1, "tier30": 0.8, "tier90": 0.1}
        )
        return {
            name: ConstantProbabilityModel(value) for name, value in values.items()
        }

    factories = replace(base, fit_tier=fit_tier)
    baseline_raw, _ = nested_oof_v16.fit_candidate_tier_probabilities(
        features=np.zeros((8, 13), dtype=np.float32),
        target_burden=target,
        patient_ids=patients,
        fold_ids=folds,
        sampler_candidate="baseline_sampler",
        baseline_probability=np.full(8, 0.5),
        timeline={
            "record_ids": records,
            "starts_seconds": np.tile(np.arange(2, dtype=float), 4),
            "tier30_crossings": {},
        },
        config=NestedV16Config(outer_folds=2, inner_folds=2, n_estimators=1),
        factories=factories,
    )
    episode_raw, audits = nested_oof_v16.fit_candidate_tier_probabilities(
        features=np.zeros((8, 13), dtype=np.float32),
        target_burden=target,
        patient_ids=patients,
        fold_ids=folds,
        sampler_candidate="episode_hard_negative_sampler",
        baseline_probability=np.full(8, 0.5),
        timeline={
            "record_ids": records,
            "starts_seconds": np.tile(np.arange(2, dtype=float), 4),
            "tier30_crossings": {},
            "hard_negative_indices": np.arange(8),
        },
        config=NestedV16Config(outer_folds=2, inner_folds=2, n_estimators=1),
        factories=factories,
    )
    raw = nested_oof_v16._compose_episode_tier_probabilities(
        baseline_raw, episode_raw
    )

    assert np.array_equal(raw[:, 0], np.full(8, 0.9, dtype=np.float32))
    assert np.array_equal(raw[:, 1], np.full(8, 0.8, dtype=np.float32))
    assert np.array_equal(raw[:, 2], np.full(8, 0.7, dtype=np.float32))
    assert calls.count("baseline_sampler") == 2
    assert calls.count("episode_hard_negative_sampler") == 2
    assert all(audit["sampling"]["delegated_to_factory"] is False for audit in audits)


def test_baseline_factory_receives_each_complete_fold_once():
    rows_per_patient = 1200
    patients = np.repeat(["p0", "p1"], rows_per_patient)
    records = np.repeat(["r0", "r1"], rows_per_patient)
    starts = np.tile(np.arange(rows_per_patient, dtype=float), 2)
    target = np.tile(np.linspace(0.0, 1.0, rows_per_patient), 2)
    folds = np.repeat([0, 1], rows_per_patient)
    features = np.zeros((patients.size, 13), dtype=np.float32)
    features[:, 0] = np.arange(patients.size)
    calls = []

    def fit_tier(received_features, target, patient_ids, sampler_candidate, config):
        calls.append(
            {
                "indices": np.asarray(received_features[:, 0], dtype=np.int64),
                "sampler": sampler_candidate,
                "random_state": config.random_state,
            }
        )
        return {
            name: ConstantProbabilityModel(value)
            for name, value in (("tier10", 0.7), ("tier30", 0.5), ("tier90", 0.2))
        }

    base = recording_model_factories()
    _, audits = nested_oof_v16.fit_candidate_tier_probabilities(
        features=features,
        target_burden=target,
        patient_ids=patients,
        fold_ids=folds,
        sampler_candidate="baseline_sampler",
        baseline_probability=np.full(patients.size, 0.5),
        timeline={
            "record_ids": records,
            "starts_seconds": starts,
            "tier30_crossings": {},
        },
        config=NestedV16Config(outer_folds=2, inner_folds=2, n_estimators=1),
        factories=replace(base, fit_tier=fit_tier),
    )

    assert len(calls) == 2
    for fold, call in enumerate(calls):
        assert np.array_equal(call["indices"], np.flatnonzero(folds != fold))
        assert call["sampler"] == "baseline_sampler"
        assert call["random_state"] == 42 + fold
    assert all(
        audit["sampling"]["delegated_to_factory"] is True
        and audit["fit_indices"] == np.flatnonzero(folds != audit["fold"]).tolist()
        and "fit_indices_by_tier" not in audit
        for audit in audits
    )


def test_outer_fold_tier_factory_call_budget_without_episode_selection():
    batch, events, durations, manifest = synthetic_outer_timeline()
    base = recording_model_factories()
    calls = []

    def fit_tier(features, target, patient_ids, sampler_candidate, config):
        calls.append(sampler_candidate)
        return base.fit_tier(
            features, target, patient_ids, sampler_candidate, config
        )

    result = nested_oof_v16.run_outer_fold(
        batch,
        events,
        durations,
        manifest,
        0,
        NestedV16Config(outer_folds=3, inner_folds=2, n_estimators=1),
        replace(base, fit_tier=fit_tier),
    )

    assert result.tier30_selection is None
    assert calls.count("baseline_sampler") == 3
    assert calls.count("episode_hard_negative_sampler") == 2


def test_outer_target_mutation_cannot_change_selection_delta_or_fit_audit():
    batch, events, durations, manifest = synthetic_outer_timeline()
    held_records = {
        f"r{patient[1:]}"
        for patient in manifest["outer_folds"][0]["held_out_patients"]
    }
    mutated_events = [event for event in events if event.record_id not in held_records]
    config = NestedV16Config(outer_folds=3, inner_folds=2, n_estimators=1)

    original = nested_oof_v16.run_outer_fold(
        batch, events, durations, manifest, 0, config, recording_model_factories()
    )
    mutated = nested_oof_v16.run_outer_fold(
        batch,
        mutated_events,
        durations,
        manifest,
        0,
        config,
        recording_model_factories(),
    )

    assert original.continuous_selection == mutated.continuous_selection
    assert original.tier30_selection == mutated.tier30_selection
    assert original.fit_audits == mutated.fit_audits
    assert np.array_equal(original.continuous_prediction, mutated.continuous_prediction)
    assert original.per_patient_metrics != mutated.per_patient_metrics


def test_combined_result_rejects_unstable_inner_choices():
    combined = {
        "stable_selection": None,
        "continuous": {
            "mae": 0.03,
            "bias": 0.005,
            "bootstrap_bias_low": -0.01,
            "bootstrap_bias_high": 0.01,
        },
        "tier10": {"sensitivity": 0.30, "false_per_hour": 1.0},
        "tier30": {
            "sensitivity": 0.08,
            "false_per_hour": 0.60,
            "wilson_lower": 0.062,
            "poisson_upper": 0.64,
            "bootstrap_sensitivity_p10": 0.07,
            "bootstrap_false_p90": 0.64,
        },
        "folds": [{"tier30_reference": 2, "tier30_detected": 1}] * 5,
        "isolation_pass": True,
        "numeric_pass": True,
    }
    assert nested_oof_v16.nested_acceptance_checks(combined)["stable_selection"] is False


def test_nested_gate_uses_confidence_bounds_not_only_point_estimates():
    combined = {
        "stable_selection": {
            "continuous": {"name": "intercept_only"},
            "tier30": {
                "model_candidate": "episode_hard_negative_sampler",
                "threshold": 0.84,
                "window_seconds": 90,
                "k_seconds": 81,
            },
        },
        "continuous": {
            "mae": 0.03,
            "bias": 0.005,
            "bootstrap_bias_low": -0.01,
            "bootstrap_bias_high": 0.01,
        },
        "tier10": {"sensitivity": 0.30, "false_per_hour": 1.0},
        "tier30": {
            "sensitivity": 0.08,
            "false_per_hour": 0.60,
            "wilson_lower": 0.059,
            "poisson_upper": 0.64,
            "bootstrap_sensitivity_p10": 0.07,
            "bootstrap_false_p90": 0.64,
        },
        "folds": [{"tier30_reference": 2, "tier30_detected": 1}] * 5,
        "isolation_pass": True,
        "numeric_pass": True,
    }
    checks = nested_oof_v16.nested_acceptance_checks(combined)
    assert checks["tier30_wilson_lower_at_least_0_061"] is False
    assert checks["all"] is False


def test_nested_gate_fails_closed_on_out_of_range_metrics_and_choices():
    combined = {
        "stable_selection": {
            "continuous": {"name": "affine"},
            "tier30": {
                "model_candidate": "unregistered",
                "threshold": 0.84,
                "window_seconds": 90,
                "k_seconds": 81,
            },
        },
        "continuous": {
            "mae": -0.01,
            "bias": 0.0,
            "bootstrap_bias_low": -0.01,
            "bootstrap_bias_high": 0.01,
        },
        "tier10": {"sensitivity": 2.0, "false_per_hour": -1.0},
        "tier30": {
            "sensitivity": 2.0,
            "false_per_hour": -1.0,
            "wilson_lower": 2.0,
            "poisson_upper": -1.0,
            "bootstrap_sensitivity_p10": 2.0,
            "bootstrap_false_p90": -1.0,
        },
        "folds": [{"tier30_reference": 1, "tier30_detected": 1}] * 5,
        "isolation_pass": True,
        "numeric_pass": True,
    }

    checks = nested_oof_v16.nested_acceptance_checks(combined)
    assert checks["continuous_mae_at_most_0_060"] is False
    assert checks["tier10_sensitivity_at_least_0_25"] is False
    assert checks["tier10_false_per_hour_at_most_1_5"] is False
    assert checks["tier30_wilson_lower_at_least_0_061"] is False
    assert checks["tier30_poisson_upper_at_most_0_65"] is False
    assert checks["stable_selection"] is False


def synthetic_outer_fold_results():
    manifest = build_nested_fold_manifest(
        {
            f"p{patient}": {
                "tier30": 1,
                "tier10": 1,
                "seconds": 1.5,
                "records": 1,
            }
            for patient in range(10)
        },
        outer_folds=5,
        inner_folds=2,
    )
    results = []
    for fold in range(5):
        held = manifest["outer_folds"][fold]["held_out_patients"]
        training = manifest["outer_folds"][fold]["training_patients"]
        source_indices = np.array([int(patient[1:]) for patient in held])
        record_ids = np.array([f"r{patient[1:]}" for patient in held])
        stable_tier = {
            "model_candidate": "baseline_sampler",
            "threshold": 0.84,
            "window_seconds": 90,
            "ratio": 0.9,
            "k_seconds": 81,
        }
        results.append(
            nested_oof_v16.OuterFoldResult(
                outer_fold=fold,
                outer_source_indices=source_indices,
                outer_patient_ids=np.array(held),
                outer_record_ids=record_ids,
                outer_starts_seconds=np.zeros(2),
                continuous_prediction=np.full(2, 0.30),
                tier10_probability=np.full(2, 0.9),
                tier30_probability=np.full(2, 0.85),
                tier90_probability=np.full(2, 0.8),
                continuous_selection={
                    "name": "identity" if fold < 4 else "intercept_only",
                    "delta": 0.0,
                },
                tier30_selection=(
                    stable_tier
                    if fold < 4
                    else {**stable_tier, "model_candidate": "episode_hard_negative_sampler"}
                ),
                selection_source="outer_train_inner_oof_only",
                selection_patients=training,
                outer_held_patients=held,
                outer_score_count=np.ones(2, dtype=np.int8),
                per_patient_metrics=[
                    {
                        "patient_id": patient,
                        "reference": 1,
                        "detected": 1,
                        "false": 0,
                        "points": 1,
                        "high_points": 1,
                        "hours": 1.5 / 3600.0,
                        "error_sum": 0.0,
                        "absolute_error_sum": 0.0,
                        "high_error_sum": 0.0,
                        "tier10_reference": 1,
                        "tier10_detected": 1,
                        "tier10_false": 0,
                        "tier30_reference": 1,
                        "tier30_detected": 1,
                        "tier30_false": 0,
                        "tier90_reference": 0,
                        "tier90_detected": 0,
                        "tier90_false": 0,
                        "source_indices": [int(patient[1:])],
                        "record_ids": [f"r{patient[1:]}"],
                        "recording_seconds": 1.5,
                        "record_durations_seconds": {f"r{patient[1:]}": 1.5},
                    }
                    for patient in held
                ],
                fit_audits=[
                    {"training_patients": training},
                    {
                        "component": "outer_evaluation_duration_provenance",
                        "records": [
                            {
                                "record_id": f"r{patient[1:]}",
                                "patient_id": patient,
                                "duration_seconds": 1.5,
                                "source_indices": [int(patient[1:])],
                                "points": 1,
                            }
                            for patient in held
                        ],
                        "patients": [
                            {
                                "patient_id": patient,
                                "record_ids": [f"r{patient[1:]}"],
                                "seconds": 1.5,
                                "records": 1,
                                "source_indices": [int(patient[1:])],
                                "points": 1,
                            }
                            for patient in held
                        ],
                        "fold_totals": {
                            "seconds": 3.0,
                            "records": 2,
                            "patients": 2,
                            "points": 2,
                        },
                    },
                ],
            )
        )
    return results, manifest


def test_combine_outer_fold_results_uses_exact_four_of_five_and_source_order():
    results, manifest = synthetic_outer_fold_results()
    combined = nested_oof_v16.combine_outer_fold_results(
        list(reversed(results)), manifest
    )

    assert np.array_equal(combined["source_indices"], np.arange(10))
    assert np.array_equal(combined["score_count"], np.ones(10, dtype=np.int8))
    assert combined["stable_selection"] == {
        "continuous": {"name": "identity"},
        "tier30": {
            "model_candidate": "baseline_sampler",
            "threshold": 0.84,
            "window_seconds": 90,
            "k_seconds": 81,
        },
    }
    assert all(row["tier30_reference"] == 2 for row in combined["folds"])


def test_combine_outer_fold_results_rejects_row_patient_identity_mismatch():
    results, manifest = synthetic_outer_fold_results()
    patients = results[0].outer_patient_ids.copy()
    patients[0] = "wrong-patient"
    results[0] = replace(results[0], outer_patient_ids=patients)

    with pytest.raises(ValueError, match="row patients"):
        nested_oof_v16.combine_outer_fold_results(results, manifest)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda row: row.update(patient_id="ghost"), "metric patients"),
        (lambda row: row.update(points=2), "metric points"),
        (lambda row: row.update(source_indices=[999]), "metric source indices"),
        (lambda row: row.update(record_ids=["ghost-record"]), "metric records"),
        (lambda row: row.update(recording_seconds=2.0), "metric exposure"),
        (
            lambda row: row.update(
                record_durations_seconds={row["record_ids"][0]: 2.0}
            ),
            "metric exposure",
        ),
    ],
)
def test_combine_binds_patient_metrics_to_held_rows(mutation, message):
    results, manifest = synthetic_outer_fold_results()
    row = results[0].per_patient_metrics[0]
    mutation(row)

    with pytest.raises(ValueError, match=message):
        nested_oof_v16.combine_outer_fold_results(results, manifest)


def test_combine_rejects_synchronized_patient_duration_metric_tampering():
    results, manifest = synthetic_outer_fold_results()
    row = results[0].per_patient_metrics[0]
    record = row["record_ids"][0]
    row.update(
        hours=1.8 / 3600.0,
        recording_seconds=1.8,
        record_durations_seconds={record: 1.8},
    )

    with pytest.raises(ValueError, match="duration provenance"):
        nested_oof_v16.combine_outer_fold_results(results, manifest)


def test_combine_rejects_patient_exposure_transfer_with_unchanged_fold_total():
    results, manifest = synthetic_outer_fold_results()
    first, second = results[0].per_patient_metrics
    for row, seconds in ((first, 1.9), (second, 1.1)):
        record = row["record_ids"][0]
        row.update(
            hours=seconds / 3600.0,
            recording_seconds=seconds,
            record_durations_seconds={record: seconds},
        )

    with pytest.raises(ValueError, match="duration provenance"):
        nested_oof_v16.combine_outer_fold_results(results, manifest)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda results, manifest: results[0].fit_audits.pop(),
        lambda results, manifest: results[0].fit_audits.append(
            results[0].fit_audits[-1].copy()
        ),
        lambda results, manifest: results[0].fit_audits[-1]["records"][0].update(
            duration_seconds=1.9
        ),
        lambda results, manifest: manifest["outer_folds"][0][
            "held_out_totals"
        ].update(seconds=3.1),
        lambda results, manifest: manifest["outer_folds"][0][
            "held_out_totals"
        ].update(records=3),
    ],
)
def test_combine_requires_one_exact_duration_provenance_bound_to_manifest(
    mutation,
):
    results, manifest = synthetic_outer_fold_results()
    mutation(results, manifest)

    with pytest.raises(ValueError, match="duration provenance"):
        nested_oof_v16.combine_outer_fold_results(results, manifest)


def valid_acceptance_input():
    return {
        "stable_selection": {
            "continuous": {"name": "identity"},
            "tier30": {
                "model_candidate": "baseline_sampler",
                "threshold": 0.84,
                "window_seconds": 90,
                "k_seconds": 81,
            },
        },
        "continuous": {
            "mae": 0.03,
            "bias": 0.005,
            "bootstrap_bias_low": -0.01,
            "bootstrap_bias_high": 0.01,
        },
        "tier10": {"sensitivity": 0.30, "false_per_hour": 1.0},
        "tier30": {
            "sensitivity": 0.08,
            "false_per_hour": 0.60,
            "wilson_lower": 0.062,
            "poisson_upper": 0.64,
            "bootstrap_sensitivity_p10": 0.07,
            "bootstrap_false_p90": 0.64,
        },
        "folds": [{"tier30_reference": 2, "tier30_detected": 1}] * 5,
        "isolation_pass": True,
        "numeric_pass": True,
    }


@pytest.mark.parametrize(
    ("section", "field", "value", "gate"),
    [
        ("continuous", "bias", False, "continuous_absolute_bias_at_most_0_010"),
        ("tier10", "sensitivity", True, "tier10_sensitivity_at_least_0_25"),
        ("tier30", "sensitivity", "0.08", "tier30_sensitivity_at_least_0_061"),
        ("tier30", "false_per_hour", "0.60", "tier30_false_per_hour_at_most_0_65"),
    ],
)
def test_acceptance_rejects_coercible_non_numeric_values(section, field, value, gate):
    combined = valid_acceptance_input()
    combined[section][field] = value
    assert nested_oof_v16.nested_acceptance_checks(combined)[gate] is False


@pytest.mark.parametrize(
    "stable_selection",
    [
        {
            "continuous": {"name": "identity", "extra": 1},
            "tier30": {
                "model_candidate": "baseline_sampler",
                "threshold": 0.84,
                "window_seconds": 90,
                "k_seconds": 81,
            },
        },
        {
            "continuous": {"name": "identity"},
            "tier30": {
                "model_candidate": "baseline_sampler",
                "threshold": "0.84",
                "window_seconds": 90,
                "k_seconds": 81,
            },
        },
        {
            "continuous": {"name": "identity"},
            "tier30": {
                "model_candidate": "baseline_sampler",
                "threshold": 0.84,
                "window_seconds": 90.0,
                "k_seconds": 81,
            },
        },
        {
            "continuous": {"name": "identity"},
            "tier30": {
                "model_candidate": "baseline_sampler",
                "threshold": 0.84,
                "window_seconds": 90,
                "k_seconds": np.float64(81.0),
            },
        },
        {
            "continuous": {"name": "identity"},
            "tier30": {
                "model_candidate": "baseline_sampler",
                "threshold": 0.84,
                "window_seconds": 90,
            },
        },
        {
            "continuous": {"name": "identity"},
            "tier30": {
                "model_candidate": "baseline_sampler",
                "threshold": 0.84,
                "window_seconds": 90,
                "k_seconds": 81,
                "extra": 1,
            },
        },
    ],
)
def test_acceptance_requires_exact_stable_selection_schema(stable_selection):
    combined = valid_acceptance_input()
    combined["stable_selection"] = stable_selection
    assert nested_oof_v16.nested_acceptance_checks(combined)["stable_selection"] is False


def test_tier_grid_retains_all_27_diagnostics_when_tier10_has_no_feasible_point():
    rows = 120
    selected, candidates, bootstraps = nested_oof_v16._tier_candidate_selection(
        patients=np.repeat("p0", rows),
        records=np.repeat("r0", rows),
        starts=np.arange(rows, dtype=float),
        target=np.zeros(rows),
        ordered=np.zeros((rows, 3)),
        sampler_candidate="baseline_sampler",
        durations={"r0": float(rows)},
        config=NestedV16Config(),
    )

    assert selected is None
    assert len(candidates) == 27
    assert len(bootstraps) == 27
    assert all(row["tier10_pass"] is False for row in candidates.values())
    assert all(row["tier10_failure_reason"] for row in candidates.values())
