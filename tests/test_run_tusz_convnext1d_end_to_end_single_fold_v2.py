import importlib
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SEIZURE_DIR = ROOT / "Seizure_Detection"
if str(SEIZURE_DIR) not in sys.path:
    sys.path.insert(0, str(SEIZURE_DIR))


def _runner():
    return importlib.import_module("run_tusz_convnext1d_end_to_end_single_fold_v2")


def test_dependency_snapshot_detects_drift(tmp_path):
    runner = _runner()
    dependency = tmp_path / "dependency.py"
    dependency.write_text("VALUE = 1\n", encoding="utf-8")
    frozen = runner._snapshot_dependency_hashes({"dependency": dependency})
    runner._assert_dependency_hashes_unchanged(
        {"dependency": dependency}, frozen
    )

    dependency.write_text("VALUE = 2\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="dependency source drift"):
        runner._assert_dependency_hashes_unchanged(
            {"dependency": dependency}, frozen
        )


def test_v2_run_contract_is_full_plan_and_decision_end():
    runner = _runner()
    contract = runner.RUN_CONTRACT
    assert contract["candidate_gate_used"] is False
    assert contract["training_sample_plan"] == "full_timeline_plan_no_record_filter"
    assert contract["decision_time_semantics"] == "window_end_available_time_no_backfill"
    assert contract["xgboost_role"] == "posthoc_baseline_only"
    assert contract["epochs"] == 1
    assert contract["batch_size"] == 4


def test_resumed_resource_gate_keeps_prior_failed_peak():
    runner = _runner()
    prior = {
        "rss_start_bytes": 100,
        "rss_end_bytes": 200,
        "sampled_peak_rss_bytes": 700,
        "sampled_peak_rss_delta_bytes": 600,
        "max_sampled_peak_rss_delta_bytes": 512,
        "passed": False,
    }
    current = {
        "rss_start_bytes": 100,
        "rss_end_bytes": 150,
        "sampled_peak_rss_bytes": 300,
        "sampled_peak_rss_delta_bytes": 200,
        "max_sampled_peak_rss_delta_bytes": 512,
        "passed": True,
    }
    combined = runner._combine_resource_evidence(prior, current)
    assert combined["passed"] is False
    assert combined["sampled_peak_rss_delta_bytes"] == 600
    assert combined["prior_failed_run"]["passed"] is False
    assert combined["resume_run"]["passed"] is True
