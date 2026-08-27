"""TDD contracts for the untouched inner2 expanded-training confirmation."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Seizure_Detection.optimized_pipeline.convnext1d_transformer_expanded_train_confirmation_v1 import (  # noqa: E402
    FROZEN_INNER_FOLD,
    FROZEN_OUTER_FOLD,
    FROZEN_SEED,
    FROZEN_THRESHOLD,
    derive_expanded_train_inner2_route_v1,
    validate_expanded_train_inner2_route_v1,
)
from Seizure_Detection.train_tusz_convnext1d_transformer_expanded_train_inner2_confirmation_v1 import (  # noqa: E402
    EXPECTED_HELD_ROW_SHA256,
    EXPECTED_SAMPLE_ROW_SHA256,
    EXPECTED_SAMPLE_WEIGHT_SHA256,
    build_dry_run_contract,
    patched_fresh_runner_v1,
)
from Seizure_Detection import (  # noqa: E402
    train_tusz_convnext1d_transformer_fresh_inner0_confirmation_v1 as fresh,
)


def _maps():
    outer_training = {f"train-{index}" for index in range(8)}
    outer_held = {"outer-0", "outer-1"}
    assignments = {f"train-{index}": index % 4 for index in range(8)}
    all_patients = sorted(outer_training | outer_held)
    patient_codes = {patient: index for index, patient in enumerate(all_patients)}
    record_codes = {
        patient: (2 * index, 2 * index + 1)
        for index, patient in enumerate(all_patients)
    }
    return assignments, outer_training, outer_held, patient_codes, record_codes


def _route():
    assignments, outer_training, outer_held, patient_codes, record_codes = _maps()
    return derive_expanded_train_inner2_route_v1(
        inner_assignment=assignments,
        outer_training=outer_training,
        outer_held=outer_held,
        patient_codes=patient_codes,
        record_codes=record_codes,
        outer_fold=2,
        inner_fold=2,
        seed=43,
        threshold=0.40237473249435424,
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


def test_route_is_frozen_to_outer2_inner2_seed43_and_exactly_disjoint():
    route = _route()
    assert (route.outer_fold, route.inner_fold, route.seed) == (2, 2, 43)
    assert route.threshold == FROZEN_THRESHOLD
    assert len(route.inner_train_patients) == 6
    assert len(route.inner_held_patients) == 2
    assert not (route.inner_train_codes & route.inner_held_codes)
    assert not (route.inner_train_codes & route.outer_held_codes)
    assert not (route.inner_held_codes & route.outer_held_codes)
    assert validate_expanded_train_inner2_route_v1(
        route.to_artifact(), expected_threshold=FROZEN_THRESHOLD
    ) == route


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("outer_fold", 1, "outer"),
        ("inner_fold", 0, "inner"),
        ("seed", 42, "seed"),
        ("threshold", 0.5, "threshold"),
    ],
)
def test_route_rejects_even_resigned_frozen_field_drift(field, value, message):
    artifact = _route().to_artifact()
    artifact[field] = value
    _resign(artifact)
    with pytest.raises(ValueError, match=message):
        validate_expanded_train_inner2_route_v1(
            artifact, expected_threshold=FROZEN_THRESHOLD
        )


def test_route_rejects_resigned_patient_or_record_overlap():
    artifact = _route().to_artifact()
    artifact["inner_held_codes"][0] = artifact["inner_train_codes"][0]
    artifact["inner_held_record_codes"][0] = artifact["inner_train_record_codes"][0]
    _resign(artifact)
    with pytest.raises(ValueError, match="disjoint|overlap"):
        validate_expanded_train_inner2_route_v1(
            artifact, expected_threshold=FROZEN_THRESHOLD
        )


def test_dry_contract_freezes_expanded_training_and_single_threshold():
    contract = build_dry_run_contract()
    assert FROZEN_OUTER_FOLD == 2
    assert FROZEN_INNER_FOLD == 2
    assert FROZEN_SEED == 43
    assert contract["scope"] == "train_only_outer2_inner2_expanded_train_confirmation_v1"
    assert contract["source_split"] == "train"
    assert contract["inner_train_patients"] == 541
    assert contract["inner_held_patients"] == 19
    assert contract["inner_held_records"] == 421
    assert contract["inner_held_rows"] == 268102
    assert contract["sampled_rows"] == 12183
    assert contract["positive_rows"] == 3505
    assert contract["negative_rows"] == 8678
    assert contract["sample_row_sha256"] == EXPECTED_SAMPLE_ROW_SHA256
    assert contract["sample_weight_sha256"] == EXPECTED_SAMPLE_WEIGHT_SHA256
    assert contract["held_row_sha256"] == EXPECTED_HELD_ROW_SHA256
    assert contract["threshold"] == FROZEN_THRESHOLD
    assert contract["threshold_count"] == 1
    assert contract["threshold_search_used"] is False
    assert contract["candidate_gate_used"] is False
    assert contract["xgboost_accessed"] is False
    assert contract["tcn_accessed"] is False
    assert contract["outer_held_accessed"] is False
    assert contract["dev_eval_accessed"] is False
    assert contract["promotable"] is False


def test_fresh_runner_patch_is_scoped_and_restores_old_inner0_contract():
    old = {
        "inner_fold": fresh.INNER_FOLD,
        "expected_rows": fresh.EXPECTED_INNER_HELD_ROWS,
        "contract": copy.deepcopy(fresh._RUN_CONTRACT),
        "derive": fresh.derive_fresh_inner_partition_v1,
        "validate": fresh.validate_frozen_inner1_route_v1,
        "axis_validator": fresh._validate_scored_axis,
    }
    with patched_fresh_runner_v1():
        assert fresh.INNER_FOLD == 2
        assert fresh.EXPECTED_INNER_HELD_ROWS == 268102
        assert fresh._RUN_CONTRACT["scope"] == (
            "train_only_outer2_inner2_expanded_train_confirmation_v1"
        )
        assert fresh.derive_fresh_inner_partition_v1 is derive_expanded_train_inner2_route_v1
        assert fresh.validate_frozen_inner1_route_v1 is validate_expanded_train_inner2_route_v1
        assert fresh._validate_scored_axis is not old["axis_validator"]
    assert fresh.INNER_FOLD == old["inner_fold"]
    assert fresh.EXPECTED_INNER_HELD_ROWS == old["expected_rows"]
    assert fresh._RUN_CONTRACT == old["contract"]
    assert fresh.derive_fresh_inner_partition_v1 is old["derive"]
    assert fresh.validate_frozen_inner1_route_v1 is old["validate"]
    assert fresh._validate_scored_axis is old["axis_validator"]
