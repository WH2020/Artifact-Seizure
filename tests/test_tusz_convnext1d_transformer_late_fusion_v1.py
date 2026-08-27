from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest


from Seizure_Detection.optimized_pipeline.convnext1d_transformer_late_fusion_v1 import (
    FIXED_FUSION_OPERATORS_V1,
    FusionGateV1,
    ProbabilityArtifactSpecV1,
    authenticate_probability_artifact_metadata_v1,
    fuse_probabilities_v1,
    load_probability_payload_v1,
    select_fixed_fusion_diagnostic_v1,
    validate_aligned_probability_axes_v1,
    validate_exact_inner_held_scope_v1,
)
from Seizure_Detection import (
    evaluate_tusz_convnext1d_transformer_late_fusion_inner_v1 as runner,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def _fake_artifact(tmp_path: Path) -> tuple[Path, ProbabilityArtifactSpecV1]:
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    rows = np.asarray([2, 3, 4], dtype="<i8")
    probabilities = np.asarray([0.1, 0.4, 0.9], dtype="<f4")
    np.save(artifact / "row_indices.i64.npy", rows, allow_pickle=False)
    np.save(
        artifact / "probabilities.f32.npy", probabilities, allow_pickle=False
    )
    result = {
        "schema_version": "fake_probability_result_v1",
        "scope": "train_only_outer2_inner1_fake",
        "decision": "controlled_stop_no_outer_access",
        "promotable": False,
        "candidate_gate_used": False,
        "xgboost_scores_accessed": False,
        "tcn_accessed": False,
        "outer_held_accessed": False,
        "run_contract": {
            "source_split": "train",
            "outer_fold": 2,
            "inner_fold": 1,
        },
        "training": {"future_samples_read": 0},
    }
    _write_json(artifact / "result.json", result)
    artifacts = {
        name: _sha256(artifact / name)
        for name in (
            "probabilities.f32.npy",
            "result.json",
            "row_indices.i64.npy",
        )
    }
    manifest = {
        "schema_version": "fake_probability_artifact_v1",
        "scope": result["scope"],
        "decision": result["decision"],
        "promotable": False,
        "result_sha256": artifacts["result.json"],
        "artifacts_sha256": artifacts,
    }
    _write_json(artifact / "manifest.json", manifest)
    spec = ProbabilityArtifactSpecV1(
        name="fake",
        directory=artifact,
        expected_manifest_sha256=_sha256(artifact / "manifest.json"),
        expected_manifest_schema="fake_probability_artifact_v1",
        expected_result_schema="fake_probability_result_v1",
        expected_scope="train_only_outer2_inner1_fake",
    )
    return artifact, spec


def _row(
    threshold: float,
    sensitivity: float,
    false_alarms_per_hour: float,
    duty_cycle: float,
) -> dict[str, float]:
    return {
        "threshold": threshold,
        "event_sensitivity": sensitivity,
        "false_alarms_per_hour": false_alarms_per_hour,
        "duty_cycle": duty_cycle,
    }


def test_operator_family_is_fixed_small_and_contains_no_fitted_parameter():
    assert tuple(spec.name for spec in FIXED_FUSION_OPERATORS_V1) == (
        "minimum",
        "arithmetic_mean",
        "maximum",
    )
    assert tuple(spec.order for spec in FIXED_FUSION_OPERATORS_V1) == (0, 1, 2)
    assert all(spec.requires_fit is False for spec in FIXED_FUSION_OPERATORS_V1)
    assert all(spec.uses_labels is False for spec in FIXED_FUSION_OPERATORS_V1)


def test_fusion_is_deterministic_finite_and_matches_fixed_formulas():
    convnext = np.asarray([0.1, 0.7, 0.4], dtype=np.float32)
    transformer = np.asarray([0.3, 0.2, 0.4], dtype=np.float32)
    expected = {
        "minimum": [0.1, 0.2, 0.4],
        "arithmetic_mean": [0.2, 0.45, 0.4],
        "maximum": [0.3, 0.7, 0.4],
    }
    for name, values in expected.items():
        first = fuse_probabilities_v1(name, convnext, transformer)
        second = fuse_probabilities_v1(name, convnext, transformer)
        assert first.dtype == np.float32
        assert first.flags.writeable is False
        np.testing.assert_allclose(first, values, rtol=0.0, atol=1e-7)
        np.testing.assert_array_equal(first, second)


def test_future_probability_perturbation_cannot_change_past_fusion_outputs():
    convnext = np.linspace(0.1, 0.9, 12, dtype=np.float32)
    transformer = np.linspace(0.9, 0.1, 12, dtype=np.float32)
    cutoff = 7
    for name in (spec.name for spec in FIXED_FUSION_OPERATORS_V1):
        baseline = fuse_probabilities_v1(name, convnext, transformer)
        changed_convnext = convnext.copy()
        changed_transformer = transformer.copy()
        changed_convnext[cutoff:] = 1.0 - changed_convnext[cutoff:]
        changed_transformer[cutoff:] = 1.0 - changed_transformer[cutoff:]
        perturbed = fuse_probabilities_v1(
            name, changed_convnext, changed_transformer
        )
        np.testing.assert_array_equal(baseline[:cutoff], perturbed[:cutoff])


def test_aligned_axis_validation_rejects_mismatch_duplicates_and_bad_probabilities():
    rows = np.asarray([1, 2, 3], dtype=np.int64)
    probabilities = np.asarray([0.1, 0.2, 0.3], dtype=np.float32)
    audit = validate_aligned_probability_axes_v1(
        rows, probabilities, rows.copy(), probabilities.copy()
    )
    assert audit["rows"] == 3
    assert audit["exact_row_axis_match"] is True
    with pytest.raises(ValueError, match="exactly match"):
        validate_aligned_probability_axes_v1(
            rows,
            probabilities,
            np.asarray([1, 2, 4], dtype=np.int64),
            probabilities,
        )
    with pytest.raises(ValueError, match="strictly increasing"):
        validate_aligned_probability_axes_v1(
            np.asarray([1, 1, 3], dtype=np.int64),
            probabilities,
            np.asarray([1, 1, 3], dtype=np.int64),
            probabilities,
        )
    with pytest.raises(ValueError, match="finite"):
        validate_aligned_probability_axes_v1(
            rows,
            np.asarray([0.1, np.nan, 0.3], dtype=np.float32),
            rows,
            probabilities,
        )
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        validate_aligned_probability_axes_v1(
            rows,
            np.asarray([0.1, 1.1, 0.3], dtype=np.float32),
            rows,
            probabilities,
        )


def test_exact_inner_held_scope_rejects_partial_and_outer_rows():
    timeline_patient_codes = np.asarray([1, 1, 2, 2, 9], dtype=np.uint16)
    valid = validate_exact_inner_held_scope_v1(
        np.asarray([2, 3], dtype=np.int64),
        timeline_patient_codes=timeline_patient_codes,
        inner_held_codes={2},
        outer_held_codes={9},
    )
    assert valid["inner_held_patients"] == 1
    assert valid["outer_held_rows"] == 0
    with pytest.raises(ValueError, match="exact inner-held row axis"):
        validate_exact_inner_held_scope_v1(
            np.asarray([2], dtype=np.int64),
            timeline_patient_codes=timeline_patient_codes,
            inner_held_codes={2},
            outer_held_codes={9},
        )
    with pytest.raises(ValueError, match="outer-held"):
        validate_exact_inner_held_scope_v1(
            np.asarray([2, 3, 4], dtype=np.int64),
            timeline_patient_codes=timeline_patient_codes,
            inner_held_codes={2},
            outer_held_codes={9},
        )


def test_joint_gate_selects_lowest_false_alarm_fixed_operator():
    gate = FusionGateV1()
    result = select_fixed_fusion_diagnostic_v1(
        operator_grids={
            "minimum": [_row(0.4, 0.87, 30.0, 0.09)],
            "arithmetic_mean": [_row(0.5, 0.90, 31.0, 0.08)],
            "maximum": [_row(0.6, 0.84, 29.0, 0.07)],
        },
        parent_grids={
            "convnext": [_row(0.4, 0.87, 48.0, 0.09)],
            "transformer": [_row(0.4, 0.87, 50.0, 0.09)],
        },
        gate=gate,
    )
    assert result["joint_gate_passed"] is True
    assert result["selected_operator"] == "minimum"
    assert result["selected_threshold"] == pytest.approx(0.4)
    assert result["decision"] == "controlled_stop_no_outer_access"
    assert result["promotable"] is False
    assert result["exploration_conclusion"] == (
        "joint_gate_passed_requires_fresh_predeclared_inner_confirmation"
    )


def test_frontier_improvement_without_joint_pass_remains_nonpromotable():
    result = select_fixed_fusion_diagnostic_v1(
        operator_grids={
            "minimum": [_row(0.4, 0.87, 44.0, 0.09)],
            "arithmetic_mean": [_row(0.5, 0.80, 31.0, 0.08)],
            "maximum": [_row(0.6, 0.83, 35.0, 0.07)],
        },
        parent_grids={
            "convnext": [
                _row(0.4, 0.87, 48.0, 0.09),
                _row(0.5, 0.78, 31.0, 0.07),
            ],
            "transformer": [
                _row(0.4, 0.87, 50.0, 0.09),
                _row(0.5, 0.75, 30.0, 0.07),
            ],
        },
        gate=FusionGateV1(),
    )
    assert result["joint_gate_passed"] is False
    assert result["pareto_improved"] is True
    assert result["predeclared_constrained_endpoint_improved"] is True
    assert result["improvement_definition"] == (
        "either_predeclared_constrained_endpoint_improves_not_full_pareto_dominance"
    )
    assert result["promotable"] is False
    assert result["exploration_conclusion"] == (
        "diagnostic_frontier_improved_requires_fresh_inner_confirmation"
    )


def test_no_frontier_improvement_is_a_controlled_reject():
    parents = {
        "convnext": [
            _row(0.4, 0.87, 45.0, 0.09),
            _row(0.5, 0.80, 30.0, 0.07),
        ],
        "transformer": [
            _row(0.4, 0.87, 50.0, 0.09),
            _row(0.5, 0.75, 31.0, 0.07),
        ],
    }
    result = select_fixed_fusion_diagnostic_v1(
        operator_grids={
            "minimum": [_row(0.4, 0.86, 44.0, 0.09)],
            "arithmetic_mean": [_row(0.5, 0.79, 31.0, 0.08)],
            "maximum": [_row(0.6, 0.75, 33.0, 0.07)],
        },
        parent_grids=parents,
        gate=FusionGateV1(),
    )
    assert result["joint_gate_passed"] is False
    assert result["pareto_improved"] is False
    assert result["predeclared_constrained_endpoint_improved"] is False
    assert result["decision"] == "controlled_stop_no_outer_access"
    assert result["exploration_conclusion"] == (
        "controlled_reject_no_pareto_improvement"
    )


def test_selector_rejects_adaptive_or_missing_operator_family():
    parents = {
        "convnext": [_row(0.4, 0.8, 40.0, 0.09)],
        "transformer": [_row(0.4, 0.8, 40.0, 0.09)],
    }
    with pytest.raises(ValueError, match="exact fixed fusion operator family"):
        select_fixed_fusion_diagnostic_v1(
            operator_grids={"minimum": [_row(0.4, 0.8, 40.0, 0.09)]},
            parent_grids=parents,
            gate=FusionGateV1(),
        )


def test_artifact_metadata_is_authenticated_before_payload_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    artifact, spec = _fake_artifact(tmp_path)
    monkeypatch.setattr(
        np,
        "load",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("metadata authentication must not load NPY payloads")
        ),
    )
    authenticated = authenticate_probability_artifact_metadata_v1(spec)
    assert authenticated.manifest_sha256 == spec.expected_manifest_sha256
    assert authenticated.row_indices_sha256 == _sha256(
        artifact / "row_indices.i64.npy"
    )
    assert authenticated.probabilities_sha256 == _sha256(
        artifact / "probabilities.f32.npy"
    )


def test_artifact_authentication_rejects_tamper_and_forbidden_dependencies(
    tmp_path: Path,
):
    artifact, spec = _fake_artifact(tmp_path)
    result_path = artifact / "result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    result["xgboost_scores_accessed"] = True
    _write_json(result_path, result)
    with pytest.raises(ValueError, match="artifact hash mismatch"):
        authenticate_probability_artifact_metadata_v1(spec)


def test_payload_loader_uses_read_only_memmaps_and_validates_dtype(tmp_path: Path):
    artifact, spec = _fake_artifact(tmp_path)
    authenticated = authenticate_probability_artifact_metadata_v1(spec)
    rows, probabilities = load_probability_payload_v1(authenticated)
    assert isinstance(rows, np.memmap)
    assert isinstance(probabilities, np.memmap)
    assert rows.dtype == np.dtype("<i8")
    assert probabilities.dtype == np.dtype("<f4")
    assert rows.flags.writeable is False
    assert probabilities.flags.writeable is False


def test_runner_contract_is_train_only_fixed_unfitted_and_resource_bounded():
    contract = runner.build_dry_run_contract()
    assert contract["source_split"] == "train"
    assert contract["outer_fold"] == 2
    assert contract["inner_fold"] == 1
    assert contract["operator_names"] == [
        "minimum",
        "arithmetic_mean",
        "maximum",
    ]
    assert contract["training_performed"] is False
    assert contract["operator_fitting_performed"] is False
    assert contract["held_probabilities_used_for_training"] is False
    assert contract["outer_held_waveforms_read"] is False
    assert contract["outer_held_scores_computed"] is False
    assert contract["outer_held_truth_used"] is False
    assert contract["candidate_gate_used"] is False
    assert contract["xgboost_scores_accessed"] is False
    assert contract["tcn_accessed"] is False
    assert contract["same_inner_repeated_tuning"] is True
    assert contract["promotable"] is False
    assert contract["hard_rss_delta_limit_bytes"] <= 256 * 1024 * 1024


def test_runner_authenticates_window_labels_only_after_probability_fusion():
    nontruth = runner._nontruth_source_paths()
    truth = runner._truth_source_paths()
    assert "timeline_labels.i8" not in nontruth
    assert truth["timeline_labels.i8"].name == "labels.i8"


def test_task_resource_passed_field_means_the_256mib_hard_gate():
    raw = {
        "passed": True,
        "max_sampled_peak_rss_delta_bytes": 512 * 1024 * 1024,
        "sampled_peak_rss_delta_bytes": 300 * 1024 * 1024,
    }
    evidence = runner._build_resource_evidence(raw, rows_count=100)
    assert evidence["monitor_512mib_passed"] is True
    assert evidence["hard_resource_passed"] is False
    assert evidence["passed"] is False


def test_runner_closes_probability_memmaps_explicitly_on_windows_safe_path(
    tmp_path: Path,
):
    path = tmp_path / "values.npy"
    np.save(path, np.asarray([1.0, 2.0], dtype=np.float32), allow_pickle=False)
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    mmap = values._mmap
    assert mmap.closed is False
    runner._close_memmaps_v1([values])
    assert mmap.closed is True
