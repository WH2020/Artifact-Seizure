"""Contracts for the strictly-causal dual-ConvNeXt OR diagnostic v10."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Seizure_Detection.optimized_pipeline.convnext1d_dual_checkpoint_or_v10 import (  # noqa: E402
    DualCheckpointORConfigV10,
    fuse_dual_checkpoint_or_v10,
)
from Seizure_Detection import (  # noqa: E402
    benchmark_tusz_convnext1d_dual_checkpoint_or_v10 as benchmark,
    evaluate_tusz_convnext1d_dual_checkpoint_or_fold3_v10 as runner,
)


def test_dual_or_shape_threshold_and_audit():
    rows = np.arange(5, dtype=np.int64)
    baseline = np.asarray([0.47, 0.48, 0.20, 0.10, 0.90], dtype=np.float32)
    duration = np.asarray([0.10, 0.10, 0.71, 0.72, 0.20], dtype=np.float32)
    result = fuse_dual_checkpoint_or_v10(rows, baseline, rows.copy(), duration)
    np.testing.assert_array_equal(result.row_indices, rows)
    np.testing.assert_array_equal(result.decisions, [0, 1, 0, 1, 1])
    assert result.audit["baseline_positive_rows"] == 2
    assert result.audit["duration_positive_rows"] == 1
    assert result.audit["union_positive_rows"] == 3
    assert result.audit["future_dependency_samples"] == 0
    assert not result.decisions.flags.writeable


def test_dual_or_future_perturbation_cannot_change_past():
    rows = np.arange(8, dtype=np.int64)
    baseline = np.linspace(0.1, 0.8, 8, dtype=np.float32)
    duration = np.linspace(0.8, 0.1, 8, dtype=np.float32)
    changed = duration.copy()
    changed[5:] = 1.0 - changed[5:]
    before = fuse_dual_checkpoint_or_v10(rows, baseline, rows, duration)
    after = fuse_dual_checkpoint_or_v10(rows, baseline, rows, changed)
    np.testing.assert_array_equal(before.decisions[:5], after.decisions[:5])


def test_dual_or_rejects_axis_or_probability_errors():
    rows = np.arange(3, dtype=np.int64)
    values = np.asarray([0.1, 0.2, 0.3], dtype=np.float32)
    with pytest.raises(ValueError, match="axes"):
        fuse_dual_checkpoint_or_v10(rows, values, rows[::-1], values)
    changed = values.copy()
    changed[1] = np.nan
    with pytest.raises(ValueError, match="probabilities"):
        fuse_dual_checkpoint_or_v10(rows, values, rows, changed)


def test_dual_or_config_and_runner_are_explicitly_posthoc_nonpromotable():
    config = DualCheckpointORConfigV10()
    assert config.baseline_threshold == pytest.approx(0.48)
    assert config.duration_threshold == pytest.approx(0.72)
    contract = runner.build_dry_run_contract()
    assert contract["selection_scope"] == "posthoc_fold3_complementarity_diagnostic"
    assert contract["promotable"] is False
    assert contract["strictly_causal"] is True
    assert contract["future_dependency_samples"] == 0
    assert contract["parameter_count"] == 60866
    assert contract["candidate_gate_used"] is False
    assert contract["xgboost_accessed"] is False
    assert contract["tcn_accessed"] is False
    assert contract["transformer_accessed"] is False
    assert contract["require_guard_present"] is False


def test_dual_or_resource_benchmark_contract_stays_fold3_only():
    contract = benchmark.build_dry_run_contract()
    assert contract["source_split"] == "train"
    assert contract["benchmark_scope"] == "single_fold3_patient_sequential_inference"
    assert contract["models"] == 2
    assert contract["parameter_count"] == 60866
    assert contract["fold0_accessed"] is False
    assert contract["dev_eval_accessed"] is False
    assert contract["xgboost_accessed"] is False
    assert contract["tcn_accessed"] is False
    assert contract["transformer_accessed"] is False
