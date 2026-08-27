"""Contracts for the corrected strict ConvNeXt product-gate audit v13."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Seizure_Detection import audit_tusz_convnext1d_strict_acceptance_v13 as audit  # noqa: E402


def test_v13_contract_restores_absolute_sensitivity_targets():
    contract = audit.build_dry_run_contract()
    assert contract["source_split"] == "train"
    assert contract["evaluation_source"] == "immutable_published_v12_result_only"
    assert contract["gate"] == {
        "overall_event_sensitivity_minimum": pytest.approx(0.80),
        "gt10_event_sensitivity_minimum": pytest.approx(0.80),
        "false_alarms_per_hour_maximum": pytest.approx(5.6),
        "alarm_duty_cycle_maximum": pytest.approx(0.10),
    }
    assert contract["v11_regression_gate_is_product_acceptance"] is False
    assert contract["threshold_retuning_permitted"] is False
    assert contract["outer_truth_source_reopened"] is False
    assert contract["fold0_accessed"] is False
    assert contract["xgboost_candidate_gate_used"] is False
    assert contract["tcn_accessed"] is False
    assert contract["transformer_accessed"] is False


def test_strict_gate_requires_all_four_conditions():
    passing = audit.evaluate_strict_gate(
        overall_sensitivity=0.80,
        gt10_sensitivity=0.80,
        false_alarms_per_hour=5.6,
        alarm_duty_cycle=0.10,
    )
    assert passing["passed"] is True
    failed = audit.evaluate_strict_gate(
        overall_sensitivity=0.79,
        gt10_sensitivity=0.81,
        false_alarms_per_hour=5.5,
        alarm_duty_cycle=0.09,
    )
    assert failed["passed"] is False
    assert failed["checks"]["overall_event_sensitivity"] is False


def test_current_v12_fails_both_sensitivity_gates_and_false_alarm_gate():
    result, manifest = audit.load_authenticated_v12()
    gate = audit.gate_published_v12(result)
    assert manifest["outer_truth_opened"] is True
    assert gate["checks"] == {
        "overall_event_sensitivity": False,
        "gt10_event_sensitivity": False,
        "false_alarms_per_hour": False,
        "alarm_duty_cycle": True,
    }
    assert gate["passed"] is False
    assert gate["observed"]["overall_event_sensitivity"] == pytest.approx(
        0.36245954692556637
    )
    assert gate["observed"]["gt10_event_sensitivity"] == pytest.approx(
        0.38380281690140844
    )


def test_v13_never_reclassifies_v12_as_promotable():
    result, _manifest = audit.load_authenticated_v12()
    payload = audit.build_audit_result(result)
    assert payload["decision"] == "controlled_reject_strict_product_gate_v13"
    assert payload["promotable"] is False
    assert payload["formal_acceptance"]["accepted"] is False
    assert payload["next_action"]["retraining_required"] is True
    assert payload["next_action"]["reuse_v12_outer_held_for_selection"] is False
    assert payload["next_action"]["threshold_only_optimization_recommended"] is False
