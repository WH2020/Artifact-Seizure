"""TDD contracts for the train-only cross-fitted calibration diagnostic."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Seizure_Detection import (  # noqa: E402
    calibrate_tusz_convnext1d_transformer_oof_v1 as runner,
)
from Seizure_Detection.optimized_pipeline.convnext1d_oof_calibration_v1 import (  # noqa: E402
    apply_platt_scaler_v1,
    build_crossfit_routes_v1,
    estimate_calibration_peak_bytes_v1,
    fit_platt_scaler_v1,
    load_selected_train_events_v1,
    probability_quantile_grid_v1,
    select_threshold_metric_v1,
    validate_crossfit_axes_v1,
    validate_fold_sequence_boundaries_v1,
)


def test_platt_fit_is_deterministic_monotone_and_improves_brier():
    raw_levels = np.linspace(0.04, 0.96, 24, dtype=np.float64)
    scores = np.repeat(raw_levels, 200)
    true_probability = 1.0 / (
        1.0
        + np.exp(
            -(1.7 * np.log(raw_levels / (1.0 - raw_levels)) - 0.9)
        )
    )
    labels = np.concatenate(
        [
            np.r_[
                np.ones(int(round(probability * 200)), dtype=np.int8),
                np.zeros(200 - int(round(probability * 200)), dtype=np.int8),
            ]
            for probability in true_probability
        ]
    )
    first = fit_platt_scaler_v1((scores,), (labels,), chunk_rows=257)
    second = fit_platt_scaler_v1((scores,), (labels,), chunk_rows=257)
    assert first == second
    assert first.slope > 0.0
    calibrated = apply_platt_scaler_v1(scores, first)
    assert calibrated.dtype == np.float32
    assert calibrated.flags.writeable is False
    assert np.all(np.diff(calibrated) >= 0.0)
    raw_brier = float(np.mean((scores - labels) ** 2))
    calibrated_brier = float(np.mean((calibrated - labels) ** 2))
    assert calibrated_brier < raw_brier


def test_calibration_is_row_local_and_future_perturbation_cannot_change_prefix():
    scores = np.linspace(0.05, 0.95, 40, dtype=np.float32)
    labels = (scores >= 0.55).astype(np.int8)
    scaler = fit_platt_scaler_v1((scores,), (labels,), chunk_rows=11)
    baseline = apply_platt_scaler_v1(scores, scaler)
    changed = scores.copy()
    changed[23:] = changed[23:][::-1]
    perturbed = apply_platt_scaler_v1(changed, scaler)
    np.testing.assert_array_equal(baseline[:23], perturbed[:23])


def test_crossfit_routes_cover_all_folds_and_never_train_on_target():
    routes = build_crossfit_routes_v1((0, 1, 2, 3))
    assert tuple(route.target_fold for route in routes) == (0, 1, 2, 3)
    for route in routes:
        assert route.target_fold not in route.source_folds
        assert set(route.source_folds) | {route.target_fold} == {0, 1, 2, 3}
        assert len(route.source_folds) == 3


def test_crossfit_axis_validation_enforces_union_patient_and_outer_isolation():
    patient_codes = np.asarray([10, 10, 20, 20, 30, 30, 40, 40, 99])
    outer_folds = np.asarray([0, 0, 1, 1, 3, 3, 4, 4, 2])
    rows = {
        0: np.asarray([0, 1], dtype=np.int64),
        1: np.asarray([2, 3], dtype=np.int64),
        2: np.asarray([4, 5], dtype=np.int64),
        3: np.asarray([6, 7], dtype=np.int64),
    }
    audit = validate_crossfit_axes_v1(
        rows,
        timeline_patient_codes=patient_codes,
        timeline_outer_folds=outer_folds,
        excluded_outer_fold=2,
    )
    assert audit["union_exact"] is True
    assert audit["patient_overlap_pairs"] == 0
    assert audit["excluded_outer_rows"] == 0

    overlapped = dict(rows)
    overlapped[1] = np.asarray([1, 2, 3], dtype=np.int64)
    with pytest.raises(ValueError, match="overlap"):
        validate_crossfit_axes_v1(
            overlapped,
            timeline_patient_codes=patient_codes,
            timeline_outer_folds=outer_folds,
            excluded_outer_fold=2,
        )

    leaked_patient_codes = patient_codes.copy()
    leaked_patient_codes[2] = 10
    with pytest.raises(ValueError, match="patient"):
        validate_crossfit_axes_v1(
            rows,
            timeline_patient_codes=leaked_patient_codes,
            timeline_outer_folds=outer_folds,
            excluded_outer_fold=2,
        )

    outer_leak = dict(rows)
    outer_leak[3] = np.asarray([6, 7, 8], dtype=np.int64)
    with pytest.raises(ValueError, match="excluded outer"):
        validate_crossfit_axes_v1(
            outer_leak,
            timeline_patient_codes=patient_codes,
            timeline_outer_folds=outer_folds,
            excluded_outer_fold=2,
        )

    incomplete = dict(rows)
    incomplete[3] = np.asarray([6], dtype=np.int64)
    with pytest.raises(ValueError, match="complete outer-training union"):
        validate_crossfit_axes_v1(
            incomplete,
            timeline_patient_codes=patient_codes,
            timeline_outer_folds=outer_folds,
            excluded_outer_fold=2,
        )


def test_sequence_boundary_validation_rejects_partial_or_mixed_records():
    record_codes = np.asarray([10, 10, 10, 20, 20, 30], dtype=np.int32)
    audit = validate_fold_sequence_boundaries_v1(
        np.asarray([0, 1, 2, 3, 4], dtype=np.int64),
        timeline_record_codes=record_codes,
    )
    assert audit["records"] == 2
    assert audit["complete_records"] is True
    with pytest.raises(ValueError, match="complete records"):
        validate_fold_sequence_boundaries_v1(
            np.asarray([0, 1, 3, 4], dtype=np.int64),
            timeline_record_codes=record_codes,
        )


def test_threshold_freeze_uses_joint_gate_then_controlled_fallback():
    rows = [
        {
            "threshold": 0.3,
            "event_sensitivity": 0.91,
            "false_alarms_per_hour": 45.0,
            "duty_cycle": 0.14,
        },
        {
            "threshold": 0.5,
            "event_sensitivity": 0.84,
            "false_alarms_per_hour": 25.0,
            "duty_cycle": 0.08,
        },
        {
            "threshold": 0.6,
            "event_sensitivity": 0.80,
            "false_alarms_per_hour": 20.0,
            "duty_cycle": 0.06,
        },
    ]
    selected = select_threshold_metric_v1(
        rows, minimum_event_sensitivity=0.8, maximum_duty_cycle=0.1
    )
    assert selected["threshold"] == pytest.approx(0.6)
    assert selected["joint_gate_passed"] is True
    assert selected["fallback_used"] is False

    fallback = select_threshold_metric_v1(
        [
            {**rows[1], "event_sensitivity": 0.74},
            {**rows[2], "event_sensitivity": 0.77},
        ],
        minimum_event_sensitivity=0.8,
        maximum_duty_cycle=0.1,
    )
    assert fallback["threshold"] == pytest.approx(0.6)
    assert fallback["joint_gate_passed"] is False
    assert fallback["fallback_used"] is True


def test_probability_quantile_grid_is_small_deterministic_and_bounded():
    scores = np.linspace(0.001, 0.999, 10_000, dtype=np.float32)
    first = probability_quantile_grid_v1(scores, quantile_points=21)
    second = probability_quantile_grid_v1(scores, quantile_points=21)
    assert first == second
    assert 3 <= len(first) <= 24
    assert tuple(sorted(set(first))) == first
    assert 0.0 < first[0] < first[-1] < 1.0


def test_selected_event_loader_does_not_parse_forbidden_interval_values(tmp_path):
    path = tmp_path / "events.csv"
    payload = (
        "split,patient_token,patient_id,record_id,event_ordinal,start_seconds,"
        "stop_seconds,duration_seconds,record_coverage,event_class\n"
        "train,aaaa,tusz::aaaa,allowed,1,1.0,4.0,3.0,0.3,regular\n"
        "train,bbbb,tusz::bbbb,forbidden,1,DO_NOT_PARSE,DO_NOT_PARSE,"
        "DO_NOT_PARSE,DO_NOT_PARSE,regular\n"
    ).encode("utf-8")
    path.write_bytes(payload)
    events, audit = load_selected_train_events_v1(
        path,
        expected_sha256=hashlib.sha256(payload).hexdigest(),
        selected_records={"allowed": ("tusz::aaaa", 10, 10.0)},
        known_record_patients={
            "allowed": "tusz::aaaa",
            "forbidden": "tusz::bbbb",
        },
    )
    assert len(events) == 1
    assert events[0].record_id == "10"
    assert audit["selected_rows"] == 1
    assert audit["skipped_rows"] == 1
    assert audit["skipped_interval_values_used"] is False


def test_calibration_memory_estimate_stays_below_preferred_gate():
    estimate = estimate_calibration_peak_bytes_v1(
        total_rows=3_112_801,
        largest_fold_rows=2_429_395,
        chunk_rows=131_072,
    )
    assert estimate["estimated_peak_bytes"] < 128 * 1024 * 1024
    assert estimate["copies_of_full_probability_matrix"] == 0


def test_dry_contract_is_train_only_posthoc_and_has_no_external_gate():
    contract = runner.build_dry_run_contract()
    assert contract["scope"] == "train_only_outer2_crossfit_calibration_diagnostic_v1"
    assert contract["source_split"] == "train"
    assert contract["outer_fold"] == 2
    assert contract["inner_folds"] == [0, 1, 2, 3]
    assert contract["training_performed"] is False
    assert contract["model_scoring_performed"] is False
    assert contract["probability_payloads_reused"] is True
    assert contract["target_fold_used_for_own_calibration"] is False
    assert contract["target_fold_used_for_own_threshold"] is False
    assert contract["candidate_gate_used"] is False
    assert contract["xgboost_accessed"] is False
    assert contract["tcn_accessed"] is False
    assert contract["outer_held_accessed"] is False
    assert contract["dev_eval_accessed"] is False
    assert contract["posthoc_diagnostic_only"] is True
    assert contract["promotable"] is False
    assert contract["heterogeneous_parent_training_protocols"] is True
    assert contract["pooled_auc_ap_full_sort_performed"] is False
    assert contract["exact_pooled_brier_computed"] is True
    assert contract["alarm_intervals_persisted"] is False
    assert contract["preferred_rss_delta_limit_bytes"] == 480 * 1024 * 1024
    assert contract["hard_rss_delta_limit_bytes"] == 512 * 1024 * 1024
    assert set(contract["input_manifest_sha256"]) == {"0", "1", "2", "3"}
