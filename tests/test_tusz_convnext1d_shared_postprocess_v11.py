"""Contracts for the shared-postprocess dual ConvNeXt diagnostic v11."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Seizure_Detection import (  # noqa: E402
    evaluate_tusz_convnext1d_shared_postprocess_fold3_v11 as runner,
)


def test_v11_contract_uses_shared_causal_postprocess_and_is_nonpromotable():
    contract = runner.build_dry_run_contract()
    assert contract["source_split"] == "train"
    assert contract["thresholds"] == {
        "baseline_threshold": pytest.approx(0.465),
        "duration_threshold": pytest.approx(0.6675),
    }
    assert contract["postprocess"] == {
        "vote_window": 3,
        "votes_required": 2,
        "min_alarm_seconds": pytest.approx(2.0),
        "merge_gap_seconds": pytest.approx(5.0),
        "refractory_seconds": pytest.approx(30.0),
    }
    assert contract["future_dependency_samples"] == 0
    assert contract["parameter_count"] == 60866
    assert contract["fold0_accessed"] is False
    assert contract["dev_eval_accessed"] is False
    assert contract["xgboost_accessed"] is False
    assert contract["tcn_accessed"] is False
    assert contract["transformer_accessed"] is False
    assert contract["promotable"] is False


def test_v11_alarm_config_matches_the_shared_xgb_tcn_semantics():
    config = runner.shared_alarm_config_v11()
    assert config.vote_window == 3
    assert config.votes_required == 2
    assert config.min_alarm_seconds == pytest.approx(2.0)
    assert config.merge_gap_seconds == pytest.approx(5.0)
    assert config.refractory_seconds == pytest.approx(30.0)
    assert config.artifact_suppression == pytest.approx(0.0)
