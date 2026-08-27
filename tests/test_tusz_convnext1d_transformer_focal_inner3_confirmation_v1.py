"""TDD contracts for the untouched inner3 focal-loss confirmation."""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Seizure_Detection.optimized_pipeline.convnext1d_focal_training_v1 import (  # noqa: E402
    weighted_binary_focal_loss_with_logits_v1,
)
from Seizure_Detection.optimized_pipeline import (  # noqa: E402
    convnext1d_confirmation as packed_core,
)
from Seizure_Detection.optimized_pipeline import (  # noqa: E402
    convnext1d_end_to_end_run_support_v3 as source_loader,
)
from Seizure_Detection.optimized_pipeline.convnext1d_packed_builder_compat_v1 import (  # noqa: E402
    FROZEN_PACKED_BUILDER_CODE_SHA256,
    load_packed_signal_source_focal_compat_v1,
)
from Seizure_Detection.optimized_pipeline.convnext1d_transformer_focal_confirmation_v1 import (  # noqa: E402
    FROZEN_INNER_FOLD,
    FROZEN_OUTER_FOLD,
    FROZEN_SEED,
    FROZEN_THRESHOLD,
    derive_focal_inner3_route_v1,
    validate_focal_inner3_route_v1,
)
from Seizure_Detection.train_tusz_convnext1d_transformer_focal_inner3_confirmation_v1 import (  # noqa: E402
    EXPECTED_HELD_ROW_SHA256,
    EXPECTED_SAMPLE_ROW_SHA256,
    EXPECTED_SAMPLE_WEIGHT_SHA256,
    build_dry_run_contract,
    patched_focal_runner_v1,
)
from Seizure_Detection import (  # noqa: E402
    train_tusz_convnext1d_transformer_fresh_inner0_confirmation_v1 as fresh,
)


def test_gamma_zero_is_exact_weighted_bce_and_gamma_two_is_deterministic():
    logits = torch.tensor([8.0, 0.0, -1.0, -8.0], dtype=torch.float32)
    targets = torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float32)
    weights = torch.tensor([2.0, 1.5, 1.0, 1.0], dtype=torch.float32)
    expected = torch.sum(
        F.binary_cross_entropy_with_logits(logits, targets, reduction="none") * weights
    ) / torch.sum(weights)
    observed = weighted_binary_focal_loss_with_logits_v1(
        logits, targets, weights, gamma=0.0
    )
    torch.testing.assert_close(observed, expected, rtol=0, atol=0)
    first = weighted_binary_focal_loss_with_logits_v1(logits, targets, weights, gamma=2.0)
    second = weighted_binary_focal_loss_with_logits_v1(logits, targets, weights, gamma=2.0)
    torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_gamma_two_focuses_hard_examples_and_has_finite_gradient():
    logits = torch.tensor([8.0, 0.0], dtype=torch.float32, requires_grad=True)
    targets = torch.ones(2, dtype=torch.float32)
    weights = torch.ones(2, dtype=torch.float32)
    loss = weighted_binary_focal_loss_with_logits_v1(
        logits, targets, weights, gamma=2.0
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()
    assert abs(float(logits.grad[1])) > abs(float(logits.grad[0])) * 1000


@pytest.mark.parametrize(
    ("logits", "targets", "weights", "gamma"),
    [
        (torch.zeros(2), torch.zeros(1), torch.ones(2), 2.0),
        (torch.zeros(2), torch.zeros(2), torch.tensor([1.0, 0.0]), 2.0),
        (torch.zeros(2), torch.tensor([0.0, 2.0]), torch.ones(2), 2.0),
        (torch.zeros(2), torch.zeros(2), torch.ones(2), -1.0),
    ],
)
def test_focal_loss_rejects_invalid_inputs(logits, targets, weights, gamma):
    with pytest.raises(ValueError):
        weighted_binary_focal_loss_with_logits_v1(
            logits, targets, weights, gamma=gamma
        )


def _maps():
    outer_training = {f"train-{index}" for index in range(8)}
    outer_held = {"outer-0", "outer-1"}
    assignments = {f"train-{index}": index % 4 for index in range(8)}
    all_patients = sorted(outer_training | outer_held)
    patient_codes = {patient: index for index, patient in enumerate(all_patients)}
    record_codes = {patient: (index,) for index, patient in enumerate(all_patients)}
    return assignments, outer_training, outer_held, patient_codes, record_codes


def _route():
    assignments, outer_training, outer_held, patient_codes, record_codes = _maps()
    return derive_focal_inner3_route_v1(
        inner_assignment=assignments,
        outer_training=outer_training,
        outer_held=outer_held,
        patient_codes=patient_codes,
        record_codes=record_codes,
        outer_fold=2,
        inner_fold=3,
        seed=43,
        threshold=FROZEN_THRESHOLD,
    )


def _resign(artifact):
    payload = dict(artifact)
    payload.pop("route_sha256", None)
    artifact["route_sha256"] = hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def test_inner3_route_is_exact_disjoint_and_rejects_resigned_drift():
    route = _route()
    assert (route.outer_fold, route.inner_fold, route.seed) == (2, 3, 43)
    assert len(route.inner_train_patients) == 6
    assert len(route.inner_held_patients) == 2
    assert not route.inner_train_codes & route.inner_held_codes
    assert validate_focal_inner3_route_v1(
        route.to_artifact(), expected_threshold=FROZEN_THRESHOLD
    ) == route
    artifact = route.to_artifact()
    artifact["inner_fold"] = 2
    _resign(artifact)
    with pytest.raises(ValueError, match="inner"):
        validate_focal_inner3_route_v1(
            artifact, expected_threshold=FROZEN_THRESHOLD
        )


def test_dry_contract_freezes_focal_only_and_no_search_or_external_inputs():
    contract = build_dry_run_contract()
    assert (FROZEN_OUTER_FOLD, FROZEN_INNER_FOLD, FROZEN_SEED) == (2, 3, 43)
    assert contract["scope"] == "train_only_outer2_inner3_focal_confirmation_v1"
    assert contract["training_objective"] == "weighted_binary_focal_loss_with_logits_v1"
    assert contract["focal_gamma"] == 2.0
    assert contract["architecture_changed"] is False
    assert contract["fusion_changed"] is False
    assert contract["threshold_changed"] is False
    assert contract["inner_train_patients"] == 541
    assert contract["inner_held_patients"] == 19
    assert contract["inner_held_records"] == 426
    assert contract["inner_held_rows"] == 239779
    assert contract["sampled_rows"] == 12346
    assert contract["positive_rows"] == 3398
    assert contract["negative_rows"] == 8948
    assert contract["sample_row_sha256"] == EXPECTED_SAMPLE_ROW_SHA256
    assert contract["sample_weight_sha256"] == EXPECTED_SAMPLE_WEIGHT_SHA256
    assert contract["held_row_sha256"] == EXPECTED_HELD_ROW_SHA256
    assert contract["threshold_count"] == 1
    assert contract["threshold_search_used"] is False
    assert contract["candidate_gate_used"] is False
    assert contract["xgboost_accessed"] is False
    assert contract["tcn_accessed"] is False
    assert contract["outer_held_accessed"] is False
    assert contract["dev_eval_accessed"] is False
    assert contract["promotable"] is False


def test_focal_runner_patch_is_scoped_and_restores_bce_runner():
    old = {
        "inner_fold": fresh.INNER_FOLD,
        "train_convnext": fresh.train_model_from_sample_plan,
        "train_transformer": fresh.train_model_from_sample_plan_buffered_v3,
        "packed_loader": source_loader.load_packed_signal_source,
        "contract": copy.deepcopy(fresh._RUN_CONTRACT),
    }
    with patched_focal_runner_v1():
        assert fresh.INNER_FOLD == 3
        assert fresh._RUN_CONTRACT["focal_gamma"] == 2.0
        assert fresh.train_model_from_sample_plan is not old["train_convnext"]
        assert fresh.train_model_from_sample_plan_buffered_v3 is not old[
            "train_transformer"
        ]
        assert source_loader.load_packed_signal_source is not old["packed_loader"]
    assert fresh.INNER_FOLD == old["inner_fold"]
    assert fresh.train_model_from_sample_plan is old["train_convnext"]
    assert fresh.train_model_from_sample_plan_buffered_v3 is old["train_transformer"]
    assert source_loader.load_packed_signal_source is old["packed_loader"]
    assert fresh._RUN_CONTRACT == old["contract"]


def test_focal_packed_compat_is_explicit_and_forwards_only_frozen_builder_hashes(
    monkeypatch,
):
    assert "expected_builder_code_sha256" in inspect.signature(
        packed_core.load_packed_signal_source
    ).parameters
    captured = {}

    def fake_loader(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return "loaded"

    monkeypatch.setattr(packed_core, "load_packed_signal_source", fake_loader)
    result = load_packed_signal_source_focal_compat_v1(
        Path("manifest.json"),
        expected_manifest_sha256="0" * 64,
        record_identities=(),
        record_durations_seconds={},
        expected_record_indices=set(),
    )
    assert result == "loaded"
    assert captured["kwargs"]["expected_builder_code_sha256"] == dict(
        FROZEN_PACKED_BUILDER_CODE_SHA256
    )
