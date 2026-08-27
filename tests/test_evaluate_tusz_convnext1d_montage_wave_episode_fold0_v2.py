from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from Seizure_Detection.evaluate_tusz_convnext1d_montage_wave_episode_fold0_v2 import (
    build_dry_run_contract,
)


def test_episode_v2_contract_is_source_frozen_train_only_and_nonpromotable():
    contract = build_dry_run_contract()
    assert contract["source_split"] == "train"
    assert contract["outer_fold"] == 2
    assert contract["target_inner_fold"] == 0
    assert contract["source_inner_folds"] == [1, 2, 3]
    assert contract["input_stage"] == "montage_wave_confirmation_v1"
    assert contract["method"] == "strict_causal_candidate_episode_running_max_v2"
    assert contract["target_fold_used_for_fit"] is False
    assert contract["target_fold_used_for_threshold"] is False
    assert contract["backfill_past_outputs"] is False
    assert contract["candidate_can_create_new_alarms"] is False
    assert contract["waveforms_opened"] is False
    assert contract["transformer_accessed"] is False
    assert contract["transformer_probability_files_opened"] is False
    assert contract["xgboost_accessed"] is False
    assert contract["tcn_accessed"] is False
    assert contract["outer_held_accessed"] is False
    assert contract["dev_eval_accessed"] is False
    assert contract["same_fold_posthoc_diagnostic"] is True
    assert contract["promotable"] is False


def test_episode_v2_dry_run_cli_does_not_create_output(tmp_path: Path):
    output = tmp_path / "must-not-exist"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "Seizure_Detection.evaluate_tusz_convnext1d_montage_wave_episode_fold0_v2",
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
