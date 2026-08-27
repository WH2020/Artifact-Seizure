from __future__ import annotations

import pytest

from Seizure_Detection.diagnose_tusz_convnext1d_false_alarm_phenotype_inner1_v1 import (
    build_run_contract_v1,
    select_minimum_fa_sensitivity_feasible_policy_v1,
    source_quality_gate_v1,
)


def _scan(reduction: float, fa_per_hour: float = 12.0):
    return {
        "selected": {
            "event_sensitivity": 0.81,
            "gt_10_event_sensitivity": 0.82,
            "false_alarm_reduction_fraction": reduction,
            "false_alarms_per_hour": fa_per_hour,
        }
    }


def test_run_contract_is_nonpromotable_and_consumes_no_new_axis():
    contract = build_run_contract_v1()
    assert contract["source_split"] == "train"
    assert contract["promotable"] is False
    assert contract["outer_held_accessed"] is False
    assert contract["new_held_axis_consumed"] is False
    assert contract["xgboost_accessed"] is False
    assert contract["tcn_accessed"] is False
    assert contract["transformer_accessed"] is False
    assert contract["source_quality_gate"]["minimum_false_alarm_reduction"] == 0.50


def test_policy_selection_minimizes_fa_after_both_sensitivity_constraints():
    rows = [
        {
            "config_id": "high-recall",
            "event_sensitivity": 0.85,
            "gt_10_event_sensitivity": 0.86,
            "false_alarms_per_hour": 30.0,
            "config": {"seizure_threshold": 0.55},
        },
        {
            "config_id": "best",
            "event_sensitivity": 0.80,
            "gt_10_event_sensitivity": 0.81,
            "false_alarms_per_hour": 26.0,
            "config": {"seizure_threshold": 0.575},
        },
        {
            "config_id": "too-low",
            "event_sensitivity": 0.79,
            "gt_10_event_sensitivity": 0.82,
            "false_alarms_per_hour": 5.0,
            "config": {"seizure_threshold": 0.8},
        },
    ]
    selected = select_minimum_fa_sensitivity_feasible_policy_v1(rows)
    assert selected["config_id"] == "best"


def test_source_quality_gate_requires_waveform_increment_and_false_alarm_reduction():
    passed = source_quality_gate_v1(
        context_scan=_scan(0.30),
        combined_scan=_scan(0.55),
        context_auc=0.74,
        combined_auc=0.79,
        patient_auc_median=0.70,
        patients_with_auc=10,
    )
    assert passed["passed"] is True
    assert passed["decision"] == "source_gate_pass_formal_quality_head_justified"

    weak_increment = source_quality_gate_v1(
        context_scan=_scan(0.30),
        combined_scan=_scan(0.55),
        context_auc=0.78,
        combined_auc=0.79,
        patient_auc_median=0.70,
        patients_with_auc=10,
    )
    assert weak_increment["passed"] is False
    assert weak_increment["checks"]["waveform_increment_passed"] is False

    weak_reduction = source_quality_gate_v1(
        context_scan=_scan(0.30),
        combined_scan=_scan(0.49),
        context_auc=0.74,
        combined_auc=0.79,
        patient_auc_median=0.70,
        patients_with_auc=10,
    )
    assert weak_reduction["passed"] is False
    assert weak_reduction["checks"]["false_alarm_reduction_passed"] is False


def test_source_quality_gate_rejects_missing_feasible_threshold():
    with pytest.raises(ValueError, match="feasible selected threshold"):
        source_quality_gate_v1(
            context_scan={"selected": None},
            combined_scan={"selected": None},
            context_auc=0.7,
            combined_auc=0.8,
            patient_auc_median=0.7,
            patients_with_auc=10,
        )
