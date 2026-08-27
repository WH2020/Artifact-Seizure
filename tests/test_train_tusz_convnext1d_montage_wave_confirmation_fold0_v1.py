from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from Seizure_Detection.train_tusz_convnext1d_montage_wave_confirmation_fold0_v1 import (
    WaveStageAGateV1,
    build_dry_run_contract,
    build_wave_sample_config_v1,
    evaluate_wave_stage_a_gate_v1,
    validate_wave_partition_v1,
)


def test_dry_run_contract_freezes_transformer_and_uses_only_train_waveforms():
    contract = build_dry_run_contract()
    assert contract["source_split"] == "train"
    assert contract["outer_fold"] == 2
    assert contract["target_inner_fold"] == 0
    assert contract["source_inner_folds"] == [1, 2, 3]
    assert contract["candidate_source"] == "convnext1d_only"
    assert contract["confirmation_model"] == "montage_aware_linear_waveform_v1"
    assert contract["confirmation_only"] is True
    assert contract["candidate_can_create_new_alarms"] is False
    assert contract["target_fold_used_for_fit"] is False
    assert contract["target_fold_used_for_threshold"] is False
    assert contract["waveforms_opened"] is True
    assert contract["model_checkpoints_opened"] is False
    assert contract["transformer_accessed"] is False
    assert contract["transformer_probability_files_opened"] is False
    assert contract["xgboost_accessed"] is False
    assert contract["tcn_accessed"] is False
    assert contract["outer_held_accessed"] is False
    assert contract["dev_eval_accessed"] is False
    assert contract["same_fold_posthoc_diagnostic"] is True
    assert contract["promotable"] is False


def test_partition_requires_exact_source_folds_and_disjoint_patients():
    audit = validate_wave_partition_v1(
        target_fold=0,
        source_folds=(1, 2, 3),
        patient_codes_by_fold={0: {1, 2}, 1: {3}, 2: {4}, 3: {5}},
    )
    assert audit["patient_overlap_pairs"] == 0
    assert audit["target_source_patient_overlap"] == 0
    with pytest.raises(ValueError, match="exactly"):
        validate_wave_partition_v1(
            target_fold=0,
            source_folds=(1, 2),
            patient_codes_by_fold={0: {1}, 1: {2}, 2: {3}, 3: {4}},
        )


def test_wave_sample_budget_is_source_feasible_and_keeps_stratification_caps():
    config = build_wave_sample_config_v1()
    assert config.maximum_negative_rows == 50_000
    assert config.hard_fraction == pytest.approx(0.60)
    assert config.minimum_tcp_le_fraction == pytest.approx(0.22)
    assert config.maximum_negative_per_patient == 600
    assert config.maximum_negative_per_record == 100
    with pytest.raises(ValueError, match="overlap"):
        validate_wave_partition_v1(
            target_fold=0,
            source_folds=(1, 2, 3),
            patient_codes_by_fold={0: {1}, 1: {1}, 2: {3}, 3: {4}},
        )


def test_wave_stage_gate_passes_only_when_all_frozen_conditions_pass():
    gate = WaveStageAGateV1()
    passing = evaluate_wave_stage_a_gate_v1(
        baseline_event_sensitivity=0.812,
        candidate_event_sensitivity=0.792,
        baseline_false_alarms_per_hour=50.0,
        candidate_false_alarms_per_hour=40.0,
        candidate_duty_cycle=0.10,
        baseline_tcp_le_negative_fpr=0.50,
        candidate_tcp_le_negative_fpr=0.35,
        gate=gate,
    )
    assert passing["passed"] is True
    assert passing["event_sensitivity_noninferior"] is True
    assert passing["false_alarm_reduction"] == pytest.approx(0.20)
    assert passing["tcp_le_fpr_reduction"] == pytest.approx(0.30)

    for override in (
        {"candidate_event_sensitivity": 0.7919},
        {"candidate_false_alarms_per_hour": 40.01},
        {"candidate_false_alarms_per_hour": 51.0},
        {"candidate_duty_cycle": 0.10001},
        {"candidate_tcp_le_negative_fpr": 0.3501},
    ):
        arguments = {
            "baseline_event_sensitivity": 0.812,
            "candidate_event_sensitivity": 0.792,
            "baseline_false_alarms_per_hour": 50.0,
            "candidate_false_alarms_per_hour": 40.0,
            "candidate_duty_cycle": 0.10,
            "baseline_tcp_le_negative_fpr": 0.50,
            "candidate_tcp_le_negative_fpr": 0.35,
            "gate": gate,
        }
        arguments.update(override)
        assert evaluate_wave_stage_a_gate_v1(**arguments)["passed"] is False


def test_dry_run_cli_emits_contract_without_creating_output(tmp_path: Path):
    output = tmp_path / "must-not-exist"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "Seizure_Detection.train_tusz_convnext1d_montage_wave_confirmation_fold0_v1",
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
