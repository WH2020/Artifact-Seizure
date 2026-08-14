import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.stats


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Seizure_Detection"))

from optimized_pipeline.nested_validation import (
    aggregate_patient_statistics,
    assert_patient_record_isolation,
    assert_training_audit,
    build_nested_fold_manifest,
    patient_cluster_bootstrap,
    poisson_rate_upper_bound,
    row_fold_ids,
    stable_choice,
    stratified_patient_assignment,
    wilson_lower_bound,
)


def test_stratified_assignment_uses_exact_lexicographic_balance():
    stats = {
        "p0": {"tier30": 8, "tier10": 12, "seconds": 100, "records": 1},
        "p1": {"tier30": 7, "tier10": 13, "seconds": 200, "records": 2},
        "p2": {"tier30": 2, "tier10": 9, "seconds": 300, "records": 3},
        "p3": {"tier30": 1, "tier10": 8, "seconds": 400, "records": 4},
    }
    assignment = stratified_patient_assignment(stats, folds=2)
    assert assignment == {"p0": 0, "p1": 1, "p2": 1, "p3": 0}
    assert assignment == stratified_patient_assignment(stats, folds=2)


def test_nested_manifest_never_places_outer_holdout_in_inner_manifest():
    stats = {
        f"p{value}": {
            "tier30": 6 - value,
            "tier10": 6 + value,
            "seconds": 100.0 + value,
            "records": 1,
        }
        for value in range(6)
    }
    manifest = build_nested_fold_manifest(stats, outer_folds=3, inner_folds=2)
    for outer in manifest["outer_folds"]:
        assert not set(outer["held_out_patients"]) & set(outer["inner_assignment"])


def test_nested_manifest_defaults_to_five_by_four_with_per_fold_totals():
    stats = {
        f"p{value}": {"tier30": 1, "tier10": 1, "seconds": 10.0, "records": 1}
        for value in range(10)
    }
    manifest = build_nested_fold_manifest(stats)
    assert manifest["outer_assignment"] == {
        "p0": 0,
        "p1": 1,
        "p2": 2,
        "p3": 3,
        "p4": 4,
        "p5": 0,
        "p6": 1,
        "p7": 2,
        "p8": 3,
        "p9": 4,
    }
    assert len(manifest["outer_folds"]) == 5
    for outer in manifest["outer_folds"]:
        assert outer["held_out_patients"] == sorted(outer["held_out_patients"])
        assert outer["held_out_totals"] == {
            "tier30": 2,
            "tier10": 2,
            "seconds": 20.0,
            "records": 2,
            "patients": 2,
        }
        assert len(outer["inner_folds"]) == 4
        assert all(
            inner["held_out_totals"]["patients"] == 2
            for inner in outer["inner_folds"]
        )


def test_fold_totals_reject_finite_inputs_whose_sum_overflows():
    stats = {
        f"p{value}": {
            "tier30": 0,
            "tier10": 0,
            "seconds": 1e308,
            "records": 1,
        }
        for value in range(3)
    }
    with pytest.raises(ValueError, match=r"outer.*fold 0.*seconds.*finite"):
        build_nested_fold_manifest(stats, outer_folds=2, inner_folds=2)


def test_row_fold_ids_maps_rows_and_rejects_an_unassigned_patient():
    assert row_fold_ids(
        np.asarray(["p1", "p0", "p1"]), {"p0": 0, "p1": 1}
    ).tolist() == [1, 0, 1]
    with pytest.raises(ValueError, match="missing patient"):
        row_fold_ids(np.asarray(["p0", "unknown"]), {"p0": 0})


def test_isolation_rejects_patient_or_record_overlap():
    with pytest.raises(ValueError, match="outer-0.*patient overlap"):
        assert_patient_record_isolation(
            train_patients={"a"},
            held_patients={"a"},
            train_records={"r1"},
            held_records={"r2"},
            context="outer-0",
        )
    with pytest.raises(ValueError, match="outer-0.*record overlap"):
        assert_patient_record_isolation(
            train_patients={"a"},
            held_patients={"b"},
            train_records={"r1"},
            held_records={"r1"},
            context="outer-0",
        )
    assert assert_patient_record_isolation(
        train_patients={"a"},
        held_patients={"b"},
        train_records={"r1"},
        held_records={"r2"},
        context="outer-0",
    )


@pytest.mark.parametrize("actual", [{"a"}, {"a", "b", "unexpected"}])
def test_training_audit_must_equal_declared_training_patients(actual):
    with pytest.raises(ValueError, match="v11.*audit patient set"):
        assert_training_audit(
            {"a", "b"}, actual, held_patients={"c"}, context="v11"
        )


def test_training_audit_rejects_held_out_patient_even_if_declared():
    with pytest.raises(ValueError, match="tier.*held-out patient overlap"):
        assert_training_audit(
            {"a", "b"}, {"a", "b"}, held_patients={"b"}, context="tier"
        )


@pytest.mark.parametrize(
    ("empty_field", "arguments"),
    [
        (
            "train_patients",
            ({}, {"b"}, {"r1"}, {"r2"}),
        ),
        (
            "held_patients",
            ({"a"}, {}, {"r1"}, {"r2"}),
        ),
        (
            "train_records",
            ({"a"}, {"b"}, {}, {"r2"}),
        ),
        (
            "held_records",
            ({"a"}, {"b"}, {"r1"}, {}),
        ),
    ],
)
def test_isolation_rejects_empty_provenance(empty_field, arguments):
    train_patients, held_patients, train_records, held_records = arguments
    with pytest.raises(ValueError, match=rf"outer-empty.*{empty_field}.*empty"):
        assert_patient_record_isolation(
            train_patients=set(train_patients),
            held_patients=set(held_patients),
            train_records=set(train_records),
            held_records=set(held_records),
            context="outer-empty",
        )


@pytest.mark.parametrize(
    ("empty_field", "expected", "actual", "held"),
    [
        ("expected_training_patients", set(), set(), {"held"}),
        ("actual_training_patients", {"train"}, set(), {"held"}),
        ("held_patients", {"train"}, {"train"}, set()),
    ],
)
def test_training_audit_rejects_empty_provenance(
    empty_field, expected, actual, held
):
    with pytest.raises(ValueError, match=rf"audit-empty.*{empty_field}.*empty"):
        assert_training_audit(expected, actual, held, context="audit-empty")


PATIENT_ROWS = [
    {
        "patient_id": "p0",
        "reference": 4,
        "detected": 1,
        "false": 2,
        "hours": 2.0,
        "error_sum": 0.2,
        "absolute_error_sum": 0.5,
        "points": 10,
        "high_error_sum": 0.1,
        "high_points": 2,
    },
    {
        "patient_id": "p1",
        "reference": 2,
        "detected": 1,
        "false": 0,
        "hours": 1.0,
        "error_sum": -0.1,
        "absolute_error_sum": 0.3,
        "points": 5,
        "high_error_sum": 0.2,
        "high_points": 1,
    },
]


def test_confidence_bounds_match_reference_formulas():
    assert wilson_lower_bound(28, 359) == pytest.approx(0.062, abs=0.002)
    expected = 0.5 * scipy.stats.chi2.ppf(0.90, 2 * (560 + 1)) / 910.6788888889
    assert poisson_rate_upper_bound(560, 910.6788888889) == pytest.approx(expected)
    assert wilson_lower_bound(0, 0) is None


def test_aggregate_patient_statistics_sums_then_derives_metrics():
    result = aggregate_patient_statistics(PATIENT_ROWS)
    assert result == {
        "reference": 6,
        "detected": 2,
        "false": 2,
        "hours": 3.0,
        "error_sum": pytest.approx(0.1),
        "absolute_error_sum": pytest.approx(0.8),
        "points": 15,
        "high_error_sum": pytest.approx(0.3),
        "high_points": 3,
        "sensitivity": pytest.approx(1.0 / 3.0),
        "false_per_hour": pytest.approx(2.0 / 3.0),
        "bias": pytest.approx(0.1 / 15.0),
        "mae": pytest.approx(0.8 / 15.0),
        "high_mae": pytest.approx(0.1),
    }


def test_cluster_bootstrap_is_seeded_and_resamples_complete_patients():
    first = patient_cluster_bootstrap(PATIENT_ROWS, samples=2000, random_state=42)
    second = patient_cluster_bootstrap(PATIENT_ROWS, samples=2000, random_state=42)
    assert first == second
    assert first["samples"] == 2000

    # PCG64 seed 0 draws indices [1, 1], so all metrics must come from two
    # complete copies of p1 rather than independently resampled components.
    one_draw = patient_cluster_bootstrap(PATIENT_ROWS, samples=1, random_state=0)
    assert one_draw["sensitivity"]["p10"] == pytest.approx(0.5)
    assert one_draw["false_per_hour"]["p90"] == pytest.approx(0.0)
    assert one_draw["bias"]["p05"] == pytest.approx(-0.02)


def test_stable_choice_requires_four_exact_matches():
    assert stable_choice([{"name": "a"}] * 3 + [{"name": "b"}] * 2) is None
    assert stable_choice([{"name": "a"}] * 4 + [{"name": "b"}]) == {"name": "a"}


def test_stable_choice_requires_exactly_five_outer_results():
    assert stable_choice([{"name": "a"}] * 4) is None
    assert stable_choice([{"name": "a"}] * 4 + [{"name": "b"}] * 2) is None


@pytest.mark.parametrize(
    "call",
    [
        lambda: wilson_lower_bound(2, 1),
        lambda: poisson_rate_upper_bound(1, 0.0),
        lambda: aggregate_patient_statistics(
            [{**PATIENT_ROWS[0], "error_sum": float("nan")}]
        ),
        lambda: patient_cluster_bootstrap(
            [PATIENT_ROWS[0], {**PATIENT_ROWS[1], "patient_id": "p0"}], samples=2
        ),
    ],
)
def test_statistical_gates_reject_invalid_or_nonfinite_inputs(call):
    with pytest.raises(ValueError):
        call()
