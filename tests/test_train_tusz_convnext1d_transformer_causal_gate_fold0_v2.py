from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from Seizure_Detection.train_tusz_convnext1d_transformer_causal_gate_fold0_v2 import (
    StageAProxyGateV2,
    build_dry_run_contract,
    evaluate_stage_a_proxy_gate_v2,
    validate_gate_partition_v2,
)


def test_dry_run_contract_is_train_only_nonpromotable_and_has_no_require_guard():
    contract = build_dry_run_contract()
    assert contract["source_split"] == "train"
    assert contract["outer_fold"] == 2
    assert contract["target_inner_fold"] == 0
    assert contract["source_inner_folds"] == [1, 2, 3]
    assert contract["promotable"] is False
    assert contract["same_fold_posthoc_diagnostic"] is True
    assert contract["target_fold_used_for_fit"] is False
    assert contract["target_fold_used_for_threshold"] is False
    assert contract["outer_held_accessed"] is False
    assert contract["dev_eval_accessed"] is False
    assert contract["xgboost_accessed"] is False
    assert contract["tcn_accessed"] is False
    assert contract["waveforms_opened"] is False
    assert contract["require_guard_present"] is False
    assert contract["confirmation_only"] is True
    assert contract["candidate_can_create_new_alarms"] is False


def test_partition_requires_exact_source_folds_and_disjoint_patients():
    audit = validate_gate_partition_v2(
        target_fold=0,
        source_folds=(1, 2, 3),
        patient_codes_by_fold={0: {1, 2}, 1: {3}, 2: {4}, 3: {5}},
    )
    assert audit["patient_overlap_pairs"] == 0
    assert audit["target_source_patient_overlap"] == 0
    with pytest.raises(ValueError, match="exactly"):
        validate_gate_partition_v2(
            target_fold=0,
            source_folds=(1, 2),
            patient_codes_by_fold={0: {1}, 1: {2}, 2: {3}, 3: {4}},
        )
    with pytest.raises(ValueError, match="overlap"):
        validate_gate_partition_v2(
            target_fold=0,
            source_folds=(1, 2, 3),
            patient_codes_by_fold={0: {1}, 1: {1}, 2: {3}, 3: {4}},
        )


def test_stage_a_proxy_gate_passes_only_when_all_four_frozen_conditions_pass():
    gate = StageAProxyGateV2()
    passed = evaluate_stage_a_proxy_gate_v2(
        baseline_event_sensitivity=0.801,
        candidate_event_sensitivity=0.782,
        candidate_duty_cycle=0.099,
        baseline_transformer_only_negative_windows=1000,
        candidate_transformer_only_negative_windows=600,
        baseline_tcp_le_negative_fpr=0.50,
        candidate_tcp_le_negative_fpr=0.35,
        candidate_false_alarms_per_hour=35.0,
        gate=gate,
    )
    assert passed["passed"] is True
    assert passed["event_sensitivity_noninferior"] is True
    assert passed["transformer_only_reduction"] == pytest.approx(0.4)
    assert passed["tcp_le_fpr_reduction"] == pytest.approx(0.3)

    for override in (
        {"candidate_event_sensitivity": 0.7809},
        {"candidate_duty_cycle": 0.10001},
        {"candidate_transformer_only_negative_windows": 601},
        {"candidate_tcp_le_negative_fpr": 0.3501},
    ):
        arguments = {
            "baseline_event_sensitivity": 0.801,
            "candidate_event_sensitivity": 0.782,
            "candidate_duty_cycle": 0.099,
            "baseline_transformer_only_negative_windows": 1000,
            "candidate_transformer_only_negative_windows": 600,
            "baseline_tcp_le_negative_fpr": 0.50,
            "candidate_tcp_le_negative_fpr": 0.35,
            "candidate_false_alarms_per_hour": 35.0,
            "gate": gate,
        }
        arguments.update(override)
        assert evaluate_stage_a_proxy_gate_v2(**arguments)["passed"] is False


def test_dry_run_cli_emits_the_same_contract_without_creating_output(tmp_path: Path):
    output = tmp_path / "must-not-exist"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "Seizure_Detection.train_tusz_convnext1d_transformer_causal_gate_fold0_v2",
            "--dry-run-contract",
            "--output-dir",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(completed.stdout) == build_dry_run_contract()
    assert not output.exists()
