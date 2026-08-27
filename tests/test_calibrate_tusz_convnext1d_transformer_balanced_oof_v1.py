"""TDD contract for the homogeneous patient-balanced OOF calibrator."""

from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Seizure_Detection import (  # noqa: E402
    calibrate_tusz_convnext1d_transformer_balanced_oof_v1 as calibrator,
)


def test_balanced_calibration_contract_is_crossfit_train_only_and_candidate_free():
    contract = calibrator.build_dry_run_contract()
    assert contract["scope"] == "train_only_outer2_balanced_oof_crossfit_v1"
    assert contract["source_split"] == "train"
    assert contract["outer_fold"] == 2
    assert contract["inner_folds"] == [0, 1, 2, 3]
    assert contract["target_fold_used_for_own_calibration"] is False
    assert contract["target_fold_used_for_own_threshold"] is False
    assert contract["outer_final_operating_point_evaluated"] is False
    assert contract["candidate_gate_used"] is False
    assert contract["xgboost_accessed"] is False
    assert contract["tcn_accessed"] is False
    assert contract["outer_held_accessed"] is False
    assert contract["dev_eval_accessed"] is False
    assert contract["require_guard_present"] is False


def test_balanced_calibration_inputs_are_exact_homogeneous_published_folds():
    assert [spec.inner_fold for spec in calibrator.INPUT_SPECS] == [0, 1, 2, 3]
    assert [spec.directory_name for spec in calibrator.INPUT_SPECS] == [
        "inner0",
        "inner1",
        "inner2",
        "inner3",
    ]
    assert {spec.probability_filename for spec in calibrator.INPUT_SPECS} == {
        "fused_probabilities.f32.npy"
    }
    assert {spec.expected_manifest_schema for spec in calibrator.INPUT_SPECS} == {
        "convnext_transformer_balanced_oof_stage_artifact_v1"
    }
    assert {spec.expected_result_schema for spec in calibrator.INPUT_SPECS} == {
        "convnext_transformer_balanced_oof_stage_result_v1"
    }
    assert {spec.expected_scope for spec in calibrator.INPUT_SPECS} == {
        "train_only_outer2_balanced_inner_oof_stage_v1"
    }
    assert all(len(spec.expected_manifest_sha256) == 64 for spec in calibrator.INPUT_SPECS)


def test_balanced_model_only_decision_requires_all_predeclared_gates():
    passing = calibrator.decide_model_only_gate_v1(
        event_sensitivity=0.82,
        duty_cycle=0.08,
        all_source_threshold_gates_passed=True,
        resource_hard_passed=True,
        complete_crossfit_axis=True,
    )
    assert passing["passed"] is True
    assert passing["decision"] == "balanced_oof_model_only_gate_pass"
    assert passing["comparative_xgboost_gate_assessed"] is False

    failing = calibrator.decide_model_only_gate_v1(
        event_sensitivity=0.79,
        duty_cycle=0.08,
        all_source_threshold_gates_passed=True,
        resource_hard_passed=True,
        complete_crossfit_axis=True,
    )
    assert failing["passed"] is False
    assert failing["decision"] == "controlled_reject_balanced_oof_model_only_gate"
