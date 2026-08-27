from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace

import pytest

from Seizure_Detection import train_tusz_convnext1d_transformer_inner_ablation_v1 as runner


def _passing_metrics() -> dict[str, object]:
    return {
        "event": {
            "event_sensitivity": 0.87,
            "false_alarms_per_hour": 31.0,
            "alarm_duty_cycle": 0.09,
        },
        "window": {"sensitivity": 0.5},
        "duration_strata": {
            "le_10": {"event_sensitivity": 0.7},
            "10_30": {"event_sensitivity": 0.8},
            "30_60": {"event_sensitivity": 0.9},
            "gt_60": {"event_sensitivity": 1.0},
        },
        "per_patient": [],
    }


def _resource(delta: int = 400 * 1024 * 1024) -> dict[str, object]:
    return {"sampled_peak_rss_delta_bytes": delta}


def _partition_evidence() -> dict[str, object]:
    return {
        "inner_held_truth_filtered_before_evaluation": True,
        "outer_held_truth_used": False,
        "outer_held_waveforms_read": False,
        "outer_held_scores_computed": False,
    }


def test_dry_run_contract_is_deterministic_candidate_independent_and_bounded():
    first = runner.build_dry_run_contract()
    second = runner.build_dry_run_contract()

    assert first == second
    assert first["scope"] == "train_only_outer2_inner1_cnn_transformer_diagnostic_v2"
    assert first["source_split"] == "train"
    assert first["outer_fold"] == 2
    assert first["inner_fold"] == 1
    assert first["seed"] == 43
    assert first["epochs"] == 1
    assert first["batch_size"] == 8
    assert first["shuffle_buffer_rows"] == 128
    assert first["endpoint_batch_size"] == 10
    assert first["promotable"] is False
    assert first["outer_held_scoring_allowed"] is False
    assert first["candidate_gate_used"] is False
    assert first["xgboost_role"] == "baseline_only_not_model_input_or_gate"
    assert first["tcn_accessed"] is False
    assert first["scoring_source_read_mode"] == "exact_one_second_no_future_prefetch"
    assert first["physical_future_signal_reads_allowed"] is False
    assert first["preferred_rss_delta_limit_bytes"] == 480 * 1024 * 1024
    assert first["hard_rss_delta_limit_bytes"] == 512 * 1024 * 1024


def test_partition_contract_returns_only_inner_held_codes_and_rejects_outer_patients():
    partition = runner.derive_inner_partition(
        inner_assignment={"train-a": 0, "held-a": 1, "train-b": 2},
        outer_training={"train-a", "held-a", "train-b"},
        outer_held={"outer-x"},
        patient_codes={"train-a": 10, "held-a": 11, "train-b": 12, "outer-x": 99},
    )
    assert partition.inner_train_patients == ("train-a", "train-b")
    assert partition.inner_held_patients == ("held-a",)
    assert partition.inner_train_codes == frozenset({10, 12})
    assert partition.inner_held_codes == frozenset({11})
    assert partition.outer_held_codes == frozenset({99})

    with pytest.raises(ValueError, match="outer-held"):
        runner.derive_inner_partition(
            inner_assignment={"train-a": 0, "outer-x": 1},
            outer_training={"train-a", "outer-x"},
            outer_held={"outer-x"},
            patient_codes={"train-a": 10, "outer-x": 99},
        )

    with pytest.raises(ValueError, match="exactly cover outer-training"):
        runner.derive_inner_partition(
            inner_assignment={"train-a": 0},
            outer_training={"train-a", "held-a"},
            outer_held={"outer-x"},
            patient_codes={"train-a": 10, "held-a": 11, "outer-x": 99},
        )


def test_scoring_and_threshold_scope_accept_exact_inner_held_only():
    runner.validate_scoring_and_threshold_scope(
        source_split="train",
        scored_patient_codes={11},
        scored_row_patient_codes=[11, 11, 11],
        inner_held_codes={11},
        outer_held_codes={99},
        outer_held_accessed=False,
    )

    cases = [
        ({11, 99}, False, "outer-held"),
        ({11, 12}, False, "exact inner-held"),
        ({11}, True, "outer-held"),
    ]
    for scored, accessed, message in cases:
        with pytest.raises(ValueError, match=message):
            runner.validate_scoring_and_threshold_scope(
                source_split="train",
                scored_patient_codes=scored,
                scored_row_patient_codes=sorted(scored),
                inner_held_codes={11},
                outer_held_codes={99},
                outer_held_accessed=accessed,
            )

    with pytest.raises(ValueError, match="TUSZ train"):
        runner.validate_scoring_and_threshold_scope(
            source_split="dev",
            scored_patient_codes={11},
            scored_row_patient_codes=[11],
            inner_held_codes={11},
            outer_held_codes={99},
            outer_held_accessed=False,
        )

    with pytest.raises(ValueError, match="outer-held row"):
        runner.validate_scoring_and_threshold_scope(
            source_split="train",
            scored_patient_codes={11},
            scored_row_patient_codes=[11, 99],
            inner_held_codes={11},
            outer_held_codes={99},
            outer_held_accessed=False,
        )

    with pytest.raises(ValueError, match="inner-held rows"):
        runner.validate_scoring_and_threshold_scope(
            source_split="train",
            scored_patient_codes={11},
            scored_row_patient_codes=[11, 12],
            inner_held_codes={11},
            outer_held_codes={99},
            outer_held_accessed=False,
        )


@pytest.mark.parametrize(
    ("sensitivity", "false_alarms", "duty", "rss", "expected"),
    [
        (0.86124, 32.8292, 0.10, 480 * 1024 * 1024, True),
        (0.86123, 20.0, 0.05, 400 * 1024 * 1024, False),
        (0.90, 32.8293, 0.05, 400 * 1024 * 1024, False),
        (0.90, 20.0, 0.10001, 400 * 1024 * 1024, False),
        (0.90, 20.0, 0.05, 512 * 1024 * 1024, False),
    ],
)
def test_diagnostic_gate_requires_joint_metric_and_resource_feasibility(
    sensitivity, false_alarms, duty, rss, expected
):
    gate = runner.assess_diagnostic_gate(
        selected_metrics={
            "event_sensitivity": sensitivity,
            "false_alarms_per_hour": false_alarms,
            "duty_cycle": duty,
        },
        resource=_resource(rss),
    )
    assert gate["all_required_passed"] is expected
    assert gate["decision"] == (
        "eligible_for_independent_confirmation_inner"
        if expected
        else "controlled_stop_no_outer_access"
    )


def test_threshold_grid_selector_uses_a_joint_feasible_point_before_max_sensitivity():
    highest_sensitivity_but_false_alarm_failure = {
        "threshold": 0.40,
        "event_sensitivity": 0.90,
        "false_alarms_per_hour": 40.0,
        "duty_cycle": 0.05,
    }
    jointly_feasible = {
        "threshold": 0.50,
        "event_sensitivity": 0.87,
        "false_alarms_per_hour": 30.0,
        "duty_cycle": 0.05,
    }
    selected, diagnostics = runner.select_diagnostic_threshold_row(
        [highest_sensitivity_but_false_alarm_failure, jointly_feasible]
    )
    assert selected == jointly_feasible
    assert diagnostics["joint_feasible_points"] == 1
    assert diagnostics["selection_scope"] == "joint_metric_feasible"

    selected, diagnostics = runner.select_diagnostic_threshold_row(
        [highest_sensitivity_but_false_alarm_failure]
    )
    assert selected == highest_sensitivity_but_false_alarm_failure
    assert diagnostics["joint_feasible_points"] == 0
    assert diagnostics["selection_scope"] == "duty_feasible_diagnostic_fallback"


def test_inner_held_event_filter_and_partition_evidence_exclude_outer_truth():
    events = (
        SimpleNamespace(record_id="10"),
        SimpleNamespace(record_id="20"),
        SimpleNamespace(record_id="99"),
    )
    selected = runner.filter_inner_held_true_events(
        events,
        inner_held_record_ids={"20"},
        outer_held_record_ids={"99"},
    )
    assert tuple(event.record_id for event in selected) == ("20",)

    evidence = runner.build_partition_evidence(
        inner_train_patient_ids=("train-a", "train-b"),
        inner_held_patient_ids=("held-a",),
        outer_held_patient_ids=("outer-x",),
        inner_held_record_ids=("20",),
        outer_held_record_ids=("99",),
        sampled_rows=[1, 3, 7],
        scored_rows=[20, 21],
        scored_record_ids=("20",),
        scored_source_sha256="a" * 64,
        inner_held_true_events=selected,
    )
    assert evidence["inner_held_truth_filtered_before_evaluation"] is True
    assert evidence["outer_held_truth_used"] is False
    assert evidence["inner_held_patients"] == 1
    assert evidence["outer_held_patients"] == 1
    assert evidence["scored_source_sha256"] == "a" * 64
    assert all(value for key, value in evidence.items() if key.endswith("_sha256"))


def test_unified_result_schema_is_nonpromotable_and_keeps_xgb_tcn_out_of_inputs():
    metrics = _passing_metrics()
    gate = runner.assess_diagnostic_gate(
        selected_metrics={
            "event_sensitivity": 0.87,
            "false_alarms_per_hour": 31.0,
            "duty_cycle": 0.09,
        },
        resource=_resource(),
    )
    result = runner.make_unified_diagnostic_result(
        model_config={"history_seconds": 60, "d_model": 48},
        parameter_count=74_833,
        training={"future_samples_read": 0},
        threshold={
            "source_split": "train",
            "outer_fold": 2,
            "inner_folds": [0, 1, 2, 3],
            "value": 0.5,
        },
        alarm_config={"refractory_seconds": 30.0},
        model_metrics=metrics,
        threshold_grid=[],
        diagnostic_gate=gate,
        resource=_resource(),
        source={"source_split": "train"},
        partition_evidence=_partition_evidence(),
        diagnostic_reference={"model_family": "pure_causal_convnext1d_v2_same_inner"},
        phase_timing={"scoring_elapsed_seconds": 1.0},
        provenance={"drift_detected": False},
        elapsed_seconds=1.0,
    )

    assert result["schema_version"] == "unified_confirmation_result_v1"
    assert result["promotable"] is False
    assert result["outer_held_accessed"] is False
    assert result["candidate_policy"] == "none_full_timeline_dense_scan"
    assert result["candidate_gate_used"] is False
    assert result["xgboost_role"] == "baseline_only_not_model_input_or_gate"
    assert result["xgboost_scores_accessed"] is False
    assert result["tcn_comparison_status"] == "not_accessed_parallel_boundary"
    assert result["tcn_accessed"] is False
    assert result["model_metrics"] == metrics
    assert result["cnn_transformer_metrics"] == metrics
    assert result["decision"] == "controlled_stop_no_outer_access"
    assert result["diagnostic_gate"]["all_required_passed"] is True
    assert result["run_contract"] == runner.build_dry_run_contract()


def test_result_builder_rejects_outer_threshold_or_invalid_parameter_budget():
    gate = runner.assess_diagnostic_gate(
        selected_metrics={
            "event_sensitivity": 0.87,
            "false_alarms_per_hour": 31.0,
            "duty_cycle": 0.09,
        },
        resource=_resource(),
    )
    kwargs = {
        "model_config": {"history_seconds": 60},
        "parameter_count": 74_833,
        "training": {"future_samples_read": 0},
        "threshold": {"source_split": "train", "outer_fold": 2},
        "alarm_config": {},
        "model_metrics": _passing_metrics(),
        "threshold_grid": [],
        "diagnostic_gate": gate,
        "resource": _resource(),
        "source": {"source_split": "train"},
        "partition_evidence": _partition_evidence(),
        "diagnostic_reference": {
            "model_family": "pure_causal_convnext1d_v2_same_inner"
        },
        "phase_timing": {"scoring_elapsed_seconds": 1.0},
        "provenance": {"drift_detected": False},
        "elapsed_seconds": 1.0,
    }
    with pytest.raises(ValueError, match="inner-fold threshold"):
        runner.make_unified_diagnostic_result(
            **{**kwargs, "threshold": {"source_split": "outer-held"}}
        )
    with pytest.raises(ValueError, match="parameter budget"):
        runner.make_unified_diagnostic_result(
            **{**kwargs, "parameter_count": 120_001}
        )
