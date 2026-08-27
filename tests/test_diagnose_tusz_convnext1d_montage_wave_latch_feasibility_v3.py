from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from Seizure_Detection.diagnose_tusz_convnext1d_montage_wave_latch_feasibility_v3 import (
    build_dry_run_contract,
)


def test_latch_feasibility_contract_is_explicit_target_assisted_upper_bound():
    contract = build_dry_run_contract()
    assert contract["source_split"] == "train"
    assert contract["outer_fold"] == 2
    assert contract["target_inner_fold"] == 0
    assert contract["consecutive_grid"] == [2, 3, 4, 5]
    assert contract["threshold_grid_source"] == "v1_source_nested_oof_metric_grid"
    assert contract["target_metrics_used_for_ranking"] is True
    assert contract["upper_bound_only"] is True
    assert contract["deployment_selection_allowed"] is False
    assert contract["formal_nested_oof_authorized"] is False
    assert contract["waveforms_opened"] is False
    assert contract["transformer_accessed"] is False
    assert contract["outer_held_accessed"] is False
    assert contract["dev_eval_accessed"] is False
    assert contract["promotable"] is False


def test_latch_feasibility_dry_run_does_not_create_output(tmp_path: Path):
    output = tmp_path / "must-not-exist"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "Seizure_Detection.diagnose_tusz_convnext1d_montage_wave_latch_feasibility_v3",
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
