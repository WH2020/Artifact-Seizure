"""Frozen fresh-inner0 confirmation contract for the CNN + Transformer branch.

This is intentionally a non-promotable, train-only confirmation.  It fixes the
route and threshold before scoring and prevents selection, truth, or resource
shortcuts from silently reaching the outer fold.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Seizure_Detection.optimized_pipeline.convnext1d_transformer_fresh_confirmation_v1 import (  # noqa: E402
    FrozenFreshInnerRouteV1,
    derive_fresh_inner_partition_v1,
    evaluate_fresh_confirmation_gate_v1,
    validate_fresh_training_scoring_scope_v1,
    validate_frozen_inner1_route_v1,
)
from Seizure_Detection import (  # noqa: E402
    train_tusz_convnext1d_transformer_fresh_inner0_confirmation_v1 as runner,
)


FROZEN_THRESHOLD = 0.40237473249435424
HARD_RSS_BYTES = 512 * 1024 * 1024


def _route() -> FrozenFreshInnerRouteV1:
    return derive_fresh_inner_partition_v1(
        inner_assignment={"train-a": 1, "held-a": 0, "train-b": 2},
        outer_training={"train-a", "held-a", "train-b"},
        outer_held={"outer-x"},
        patient_codes={"train-a": 10, "held-a": 11, "train-b": 12, "outer-x": 99},
        record_codes={"train-a": (100, 101), "held-a": (110,), "train-b": (120,), "outer-x": (990,)},
        outer_fold=2,
        inner_fold=0,
        seed=43,
        threshold=FROZEN_THRESHOLD,
    )


def _passing_metrics() -> dict[str, float]:
    return {
        "event_sensitivity": 0.86124,
        "false_alarms_per_hour": 32.8292,
        "duty_cycle": 0.10,
    }


def _resource(delta: int = 480 * 1024 * 1024) -> dict[str, int]:
    return {"sampled_peak_rss_delta_bytes": delta}


def test_dry_run_contract_is_frozen_train_only_and_has_no_candidate_or_outer_path():
    first = runner.build_dry_run_contract()
    second = runner.build_dry_run_contract()

    assert first == second
    assert first["scope"] == "train_only_outer2_fresh_inner0_cnn_transformer_confirmation_v1"
    assert first["source_split"] == "train"
    assert first["outer_fold"] == 2
    assert first["inner_fold"] == 0
    assert first["seed"] == 43
    assert first["operator"] == "maximum"
    assert first["frozen_threshold"] == FROZEN_THRESHOLD
    assert first["threshold_count"] == 1
    assert first["threshold_search_used"] is False
    assert first["candidate_gate_used"] is False
    assert first["xgboost_accessed"] is False
    assert first["tcn_accessed"] is False
    assert first["outer_held_scoring_allowed"] is False
    assert first["outer_held_truth_allowed"] is False
    assert first["promotable"] is False
    assert first["hard_rss_delta_limit_bytes"] == HARD_RSS_BYTES
    assert first["truth_loaded_after_both_model_scores"] is True
    assert first["windows_signal_source_close_required"] is True
    assert (
        first["result_schema_version"]
        == "cnn_transformer_fresh_inner_confirmation_result_v1"
    )
    assert (
        first["comparison_schema_version"]
        == "causal_seizure_confirmation_comparison_v1"
    )


def test_route_derivation_has_exact_patient_and_record_isolation_and_is_deterministic():
    first = _route()
    second = _route()
    assert first == second
    assert first.outer_fold == 2
    assert first.inner_fold == 0
    assert first.seed == 43
    assert first.threshold == FROZEN_THRESHOLD
    assert first.inner_train_patients == ("train-a", "train-b")
    assert first.inner_held_patients == ("held-a",)
    assert first.inner_train_codes == frozenset({10, 12})
    assert first.inner_held_codes == frozenset({11})
    assert first.outer_held_codes == frozenset({99})
    assert first.inner_train_record_codes == frozenset({100, 101, 120})
    assert first.inner_held_record_codes == frozenset({110})
    assert first.outer_held_record_codes == frozenset({990})

    with pytest.raises(ValueError, match="outer-held"):
        derive_fresh_inner_partition_v1(
            inner_assignment={"train-a": 1, "outer-x": 0},
            outer_training={"train-a", "outer-x"},
            outer_held={"outer-x"},
            patient_codes={"train-a": 10, "outer-x": 99},
            record_codes={"train-a": (100,), "outer-x": (990,)},
            outer_fold=2,
            inner_fold=0,
            seed=43,
            threshold=FROZEN_THRESHOLD,
        )


def test_scope_allows_sampling_only_inner_train_and_scoring_exactly_inner_held_on_row_axis():
    route = _route()
    validate_fresh_training_scoring_scope_v1(
        route,
        source_split="train",
        sampled_patient_codes=[10, 12, 10],
        sampled_record_codes=[100, 120, 101],
        sampled_row_patient_codes=[10, 12, 10],
        sampled_row_record_codes=[100, 120, 101],
        scored_patient_codes=[11],
        scored_record_codes=[110],
        scored_row_patient_codes=[11, 11, 11],
        scored_row_record_codes=[110, 110, 110],
        outer_held_accessed=False,
        truth_loaded_after_both_model_scores=True,
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"sampled_patient_codes": [11]}, "inner-train"),
        ({"sampled_record_codes": [110]}, "inner-train"),
        ({"scored_patient_codes": [10]}, "exact inner-held"),
        ({"scored_record_codes": [100]}, "exact inner-held"),
        ({"scored_row_patient_codes": [11, 99]}, "outer-held row"),
        ({"scored_row_record_codes": [110, 990]}, "outer-held row"),
        ({"source_split": "dev"}, "TUSZ train"),
        ({"outer_held_accessed": True}, "outer-held"),
        ({"truth_loaded_after_both_model_scores": False}, "truth.*after"),
    ],
)
def test_scope_rejects_leakage_non_train_split_and_truth_timing(change, message):
    route = _route()
    kwargs = {
        "source_split": "train",
        "sampled_patient_codes": [10, 12],
        "sampled_record_codes": [100, 120],
        "sampled_row_patient_codes": [10, 12],
        "sampled_row_record_codes": [100, 120],
        "scored_patient_codes": [11],
        "scored_record_codes": [110],
        "scored_row_patient_codes": [11, 11],
        "scored_row_record_codes": [110, 110],
        "outer_held_accessed": False,
        "truth_loaded_after_both_model_scores": True,
    }
    kwargs.update(change)
    with pytest.raises(ValueError, match=message):
        validate_fresh_training_scoring_scope_v1(route, **kwargs)


def test_frozen_route_artifact_rejects_tampering_and_threshold_drift():
    route = _route()
    artifact = route.to_artifact()
    verified = validate_frozen_inner1_route_v1(
        artifact, expected_threshold=FROZEN_THRESHOLD
    )
    assert verified == route

    tampered = deepcopy(artifact)
    tampered["inner_held_codes"] = [12]
    with pytest.raises(ValueError, match="route.*drift|artifact"):
        validate_frozen_inner1_route_v1(tampered, expected_threshold=FROZEN_THRESHOLD)

    with pytest.raises(ValueError, match="threshold.*drift|frozen"):
        validate_frozen_inner1_route_v1(
            artifact, expected_threshold=FROZEN_THRESHOLD + 1e-12
        )


def _resign_route_artifact(artifact: dict[str, object]) -> dict[str, object]:
    payload = dict(artifact)
    payload.pop("route_sha256", None)
    raw = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    payload["route_sha256"] = hashlib.sha256(raw).hexdigest()
    return payload


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("outer_fold", 99, "outer.*2"),
        ("inner_fold", 3, "inner.*0"),
        ("seed", 999, "seed.*43"),
    ],
)
def test_frozen_route_authenticator_rejects_resigned_constant_drift(field, value, message):
    artifact = _route().to_artifact()
    artifact[field] = value
    artifact = _resign_route_artifact(artifact)
    with pytest.raises(ValueError, match=message):
        validate_frozen_inner1_route_v1(
            artifact, expected_threshold=FROZEN_THRESHOLD
        )


def test_frozen_route_authenticator_rejects_resigned_partition_overlap():
    artifact = _route().to_artifact()
    artifact["outer_held_codes"] = [11, 99]
    artifact = _resign_route_artifact(artifact)
    with pytest.raises(ValueError, match="partition|overlap|disjoint"):
        validate_frozen_inner1_route_v1(
            artifact, expected_threshold=FROZEN_THRESHOLD
        )


@pytest.mark.parametrize(
    ("metrics", "rss_delta", "expected"),
    [
        (_passing_metrics(), 480 * 1024 * 1024, True),
        ({**_passing_metrics(), "event_sensitivity": 0.86123}, 480 * 1024 * 1024, False),
        ({**_passing_metrics(), "false_alarms_per_hour": 32.82921}, 480 * 1024 * 1024, False),
        ({**_passing_metrics(), "duty_cycle": 0.100001}, 480 * 1024 * 1024, False),
        (_passing_metrics(), HARD_RSS_BYTES, False),
    ],
)
def test_fresh_confirmation_gate_requires_joint_metric_and_strict_resource_pass(metrics, rss_delta, expected):
    result = evaluate_fresh_confirmation_gate_v1(
        selected_metrics=metrics,
        resource=_resource(rss_delta),
        threshold=FROZEN_THRESHOLD,
        thresholds_evaluated=[FROZEN_THRESHOLD],
    )
    assert result["all_required_passed"] is expected
    assert result["threshold"] == FROZEN_THRESHOLD
    assert result["threshold_count"] == 1
    assert result["threshold_search_used"] is False
    assert result["decision"] == (
        "fresh_inner_confirmation_pass_nonpromotable"
        if expected
        else "controlled_stop_no_outer_access"
    )


def test_gate_rejects_threshold_search_drift_and_resource_over_limit():
    with pytest.raises(ValueError, match="exactly one.*threshold|threshold search"):
        evaluate_fresh_confirmation_gate_v1(
            selected_metrics=_passing_metrics(),
            resource=_resource(),
            threshold=FROZEN_THRESHOLD,
            thresholds_evaluated=[FROZEN_THRESHOLD - 0.01, FROZEN_THRESHOLD],
        )
    with pytest.raises(ValueError, match="frozen threshold|threshold drift"):
        evaluate_fresh_confirmation_gate_v1(
            selected_metrics=_passing_metrics(),
            resource=_resource(),
            threshold=0.4,
            thresholds_evaluated=[0.4],
        )
    result = evaluate_fresh_confirmation_gate_v1(
        selected_metrics=_passing_metrics(),
        resource=_resource(HARD_RSS_BYTES + 1),
        threshold=FROZEN_THRESHOLD,
        thresholds_evaluated=[FROZEN_THRESHOLD],
    )
    assert result["all_required_passed"] is False
    assert result["resource_hard_limit_passed"] is False
