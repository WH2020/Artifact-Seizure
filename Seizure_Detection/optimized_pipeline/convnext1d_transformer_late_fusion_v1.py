"""Fixed, unfitted late fusion for same-inner causal EEG diagnostics.

The module deliberately has no training API.  Every operator is row-local,
fixed before probability payloads are opened, and permanently diagnostic.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


OUTER_FOLD = 2
INNER_FOLD = 1


@dataclass(frozen=True)
class FusionOperatorSpecV1:
    """Immutable declaration of one label-free row-local fusion operator."""

    name: str
    order: int
    requires_fit: bool = False
    uses_labels: bool = False


FIXED_FUSION_OPERATORS_V1 = (
    FusionOperatorSpecV1(name="minimum", order=0),
    FusionOperatorSpecV1(name="arithmetic_mean", order=1),
    FusionOperatorSpecV1(name="maximum", order=2),
)
_OPERATOR_BY_NAME = {spec.name: spec for spec in FIXED_FUSION_OPERATORS_V1}


@dataclass(frozen=True)
class FusionGateV1:
    """Frozen same-inner diagnostic limits inherited from the v2 reference."""

    minimum_event_sensitivity: float = 0.86124
    maximum_false_alarms_per_hour: float = 32.8292
    maximum_duty_cycle: float = 0.10

    def __post_init__(self) -> None:
        values = np.asarray(
            [
                self.minimum_event_sensitivity,
                self.maximum_false_alarms_per_hour,
                self.maximum_duty_cycle,
            ],
            dtype=np.float64,
        )
        if (
            not np.isfinite(values).all()
            or not 0.0 <= self.minimum_event_sensitivity <= 1.0
            or self.maximum_false_alarms_per_hour < 0.0
            or not 0.0 <= self.maximum_duty_cycle <= 1.0
        ):
            raise ValueError("fusion gate is outside valid ranges")


@dataclass(frozen=True)
class ProbabilityArtifactSpecV1:
    """Pinned identity and schemas for one probability source artifact."""

    name: str
    directory: Path
    expected_manifest_sha256: str
    expected_manifest_schema: str
    expected_result_schema: str
    expected_scope: str


@dataclass(frozen=True)
class AuthenticatedProbabilityArtifactV1:
    """Metadata authentication result; NPY payloads are not opened yet."""

    name: str
    directory: Path
    manifest_sha256: str
    result_sha256: str
    row_indices_sha256: str
    probabilities_sha256: str
    manifest: Mapping[str, object]
    result: Mapping[str, object]


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_sha256(value: object, label: str) -> str:
    token = str(value).lower()
    if len(token) != 64 or any(char not in "0123456789abcdef" for char in token):
        raise ValueError(f"{label} is not a SHA-256 digest")
    return token


def _load_json_mapping(path: Path, label: str) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {label}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return value


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def authenticate_probability_artifact_metadata_v1(
    spec: ProbabilityArtifactSpecV1,
) -> AuthenticatedProbabilityArtifactV1:
    """Authenticate a complete artifact without semantically opening NPY files."""

    directory = Path(spec.directory).resolve()
    manifest_path = directory / "manifest.json"
    expected_manifest = _require_sha256(
        spec.expected_manifest_sha256, f"{spec.name} expected manifest SHA-256"
    )
    if not directory.is_dir() or not manifest_path.is_file():
        raise ValueError(f"{spec.name} artifact is incomplete")
    observed_manifest = _sha256(manifest_path)
    if observed_manifest != expected_manifest:
        raise ValueError(f"{spec.name} artifact hash mismatch: manifest.json")
    manifest = _load_json_mapping(manifest_path, f"{spec.name} manifest")
    if manifest.get("schema_version") != spec.expected_manifest_schema:
        raise ValueError(f"{spec.name} manifest schema mismatch")
    if manifest.get("scope") != spec.expected_scope:
        raise ValueError(f"{spec.name} manifest scope mismatch")
    if manifest.get("promotable") is not False:
        raise ValueError(f"{spec.name} source artifact must be nonpromotable")
    declared = _mapping(
        manifest.get("artifacts_sha256"), f"{spec.name} artifact hashes"
    )
    required = {
        "result.json",
        "row_indices.i64.npy",
        "probabilities.f32.npy",
    }
    if not required.issubset(set(str(key) for key in declared)):
        raise ValueError(f"{spec.name} artifact is missing required payload hashes")
    observed_hashes: dict[str, str] = {}
    for relative_name, raw_expected in sorted(declared.items()):
        relative = Path(str(relative_name))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"{spec.name} artifact contains an unsafe payload path")
        payload = directory / relative
        if not payload.is_file():
            raise ValueError(f"{spec.name} artifact is missing {relative.as_posix()}")
        expected = _require_sha256(
            raw_expected, f"{spec.name} {relative.as_posix()} SHA-256"
        )
        observed = _sha256(payload)
        if observed != expected:
            raise ValueError(
                f"{spec.name} artifact hash mismatch: {relative.as_posix()}"
            )
        observed_hashes[relative.as_posix()] = observed
    result_sha = observed_hashes["result.json"]
    if _require_sha256(
        manifest.get("result_sha256"), f"{spec.name} manifest result SHA-256"
    ) != result_sha:
        raise ValueError(f"{spec.name} manifest result hash mismatch")
    result = _load_json_mapping(directory / "result.json", f"{spec.name} result")
    if result.get("schema_version") != spec.expected_result_schema:
        raise ValueError(f"{spec.name} result schema mismatch")
    if result.get("scope") != spec.expected_scope:
        raise ValueError(f"{spec.name} result scope mismatch")
    if result.get("promotable") is not False:
        raise ValueError(f"{spec.name} result must be nonpromotable")
    required_false_flags = (
        "candidate_gate_used",
        "xgboost_scores_accessed",
        "tcn_accessed",
        "outer_held_accessed",
    )
    for flag in required_false_flags:
        if result.get(flag) is not False:
            raise ValueError(f"{spec.name} forbidden dependency/access flag: {flag}")
    contract = _mapping(result.get("run_contract"), f"{spec.name} run contract")
    source = result.get("source")
    source_split = result.get("source_split", contract.get("source_split"))
    if source_split is None and isinstance(source, Mapping):
        source_split = source.get("source_split")
    if source_split != "train":
        raise ValueError(f"{spec.name} source split must be TUSZ train")
    outer_fold = result.get("outer_fold", contract.get("outer_fold"))
    inner_fold = result.get("inner_fold", contract.get("inner_fold"))
    if int(outer_fold) != OUTER_FOLD or int(inner_fold) != INNER_FOLD:
        raise ValueError(f"{spec.name} must be the fixed outer2/inner1 artifact")
    training = _mapping(result.get("training"), f"{spec.name} training audit")
    if int(training.get("future_samples_read", -1)) != 0:
        raise ValueError(f"{spec.name} reports future signal reads")
    partition = result.get("partition_evidence")
    if isinstance(partition, Mapping):
        for flag in (
            "outer_held_truth_used",
            "outer_held_waveforms_read",
            "outer_held_scores_computed",
        ):
            if partition.get(flag) is not False:
                raise ValueError(f"{spec.name} partition evidence rejects {flag}")
    return AuthenticatedProbabilityArtifactV1(
        name=str(spec.name),
        directory=directory,
        manifest_sha256=observed_manifest,
        result_sha256=result_sha,
        row_indices_sha256=observed_hashes["row_indices.i64.npy"],
        probabilities_sha256=observed_hashes["probabilities.f32.npy"],
        manifest=manifest,
        result=result,
    )


def _validate_probability_vector(values: np.ndarray, label: str) -> None:
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"{label} must be a nonempty vector")
    if values.dtype != np.dtype("<f4"):
        raise ValueError(f"{label} must use float32")
    if not np.isfinite(values).all():
        raise ValueError(f"{label} probabilities must be finite")
    if np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError(f"{label} probabilities must be in [0, 1]")


def _validate_row_axis(rows: np.ndarray, label: str) -> None:
    if rows.ndim != 1 or rows.size == 0:
        raise ValueError(f"{label} rows must be a nonempty vector")
    if rows.dtype != np.dtype("<i8"):
        raise ValueError(f"{label} rows must use int64")
    if np.any(rows < 0) or np.any(rows[1:] <= rows[:-1]):
        raise ValueError(f"{label} rows must be nonnegative and strictly increasing")


def load_probability_payload_v1(
    artifact: AuthenticatedProbabilityArtifactV1,
) -> tuple[np.memmap, np.memmap]:
    """Open the two authenticated NPY payloads as read-only memory maps."""

    row_path = artifact.directory / "row_indices.i64.npy"
    probability_path = artifact.directory / "probabilities.f32.npy"
    if (
        _sha256(row_path) != artifact.row_indices_sha256
        or _sha256(probability_path) != artifact.probabilities_sha256
    ):
        raise ValueError(f"{artifact.name} artifact hash mismatch before payload load")
    rows = np.load(row_path, mmap_mode="r", allow_pickle=False)
    probabilities = np.load(probability_path, mmap_mode="r", allow_pickle=False)
    if not isinstance(rows, np.memmap) or not isinstance(probabilities, np.memmap):
        raise ValueError("probability payloads must be read-only memory maps")
    _validate_row_axis(rows, artifact.name)
    _validate_probability_vector(probabilities, artifact.name)
    if probabilities.shape != rows.shape:
        raise ValueError(f"{artifact.name} rows and probabilities are not aligned")
    if rows.flags.writeable or probabilities.flags.writeable:
        raise ValueError("probability payload memory maps must be read-only")
    return rows, probabilities


def validate_aligned_probability_axes_v1(
    convnext_rows: np.ndarray,
    convnext_probabilities: np.ndarray,
    transformer_rows: np.ndarray,
    transformer_probabilities: np.ndarray,
) -> dict[str, object]:
    """Require two complete, finite probability vectors on one exact row axis."""

    left_rows = np.asarray(convnext_rows)
    right_rows = np.asarray(transformer_rows)
    left_probabilities = np.asarray(convnext_probabilities)
    right_probabilities = np.asarray(transformer_probabilities)
    _validate_row_axis(left_rows, "ConvNeXt")
    _validate_row_axis(right_rows, "Transformer")
    _validate_probability_vector(left_probabilities, "ConvNeXt")
    _validate_probability_vector(right_probabilities, "Transformer")
    if left_probabilities.shape != left_rows.shape:
        raise ValueError("ConvNeXt rows and probabilities are not aligned")
    if right_probabilities.shape != right_rows.shape:
        raise ValueError("Transformer rows and probabilities are not aligned")
    if left_rows.shape != right_rows.shape or not np.array_equal(
        left_rows, right_rows
    ):
        raise ValueError("ConvNeXt and Transformer row axes must exactly match")
    rows_le = np.asarray(left_rows, dtype="<i8")
    return {
        "schema_version": "fixed_late_fusion_axis_audit_v1",
        "rows": int(rows_le.size),
        "exact_row_axis_match": True,
        "strictly_increasing": True,
        "row_axis_sha256": hashlib.sha256(
            rows_le.tobytes(order="C")
        ).hexdigest(),
        "convnext_probability_minimum": float(left_probabilities.min()),
        "convnext_probability_maximum": float(left_probabilities.max()),
        "transformer_probability_minimum": float(right_probabilities.min()),
        "transformer_probability_maximum": float(right_probabilities.max()),
    }


def validate_exact_inner_held_scope_v1(
    row_indices: np.ndarray,
    *,
    timeline_patient_codes: np.ndarray,
    inner_held_codes: set[int] | frozenset[int],
    outer_held_codes: set[int] | frozenset[int],
) -> dict[str, object]:
    """Reject partial inner-held axes and every outer-held timeline row."""

    rows = np.asarray(row_indices)
    patient_codes = np.asarray(timeline_patient_codes)
    _validate_row_axis(rows, "scored")
    inner = {int(value) for value in inner_held_codes}
    outer = {int(value) for value in outer_held_codes}
    if not inner or not outer or inner & outer:
        raise ValueError("inner-held and outer-held patient codes must be disjoint")
    if patient_codes.ndim != 1 or rows[-1] >= patient_codes.size:
        raise ValueError("row axis is outside the timeline")
    selected_codes = np.asarray(patient_codes[rows], dtype=np.int64)
    if any(int(value) in outer for value in np.unique(selected_codes)):
        raise ValueError("outer-held row entered late-fusion evaluation")
    expected = np.flatnonzero(np.isin(patient_codes, sorted(inner))).astype(
        np.int64, copy=False
    )
    if expected.size == 0 or not np.array_equal(rows, expected):
        raise ValueError("scored rows must equal the exact inner-held row axis")
    observed = {int(value) for value in np.unique(selected_codes)}
    if observed != inner:
        raise ValueError("scored rows must cover every inner-held patient")
    return {
        "schema_version": "fixed_late_fusion_partition_scope_v1",
        "rows": int(rows.size),
        "inner_held_patients": len(inner),
        "outer_held_rows": 0,
        "outer_held_scores_computed": False,
        "outer_held_truth_used": False,
    }


def fuse_probabilities_v1(
    operator_name: str,
    convnext_probabilities: np.ndarray,
    transformer_probabilities: np.ndarray,
) -> np.ndarray:
    """Apply one fixed row-local operator without labels, fitting, or history."""

    if operator_name not in _OPERATOR_BY_NAME:
        raise ValueError("unknown fixed fusion operator")
    left = np.asarray(convnext_probabilities)
    right = np.asarray(transformer_probabilities)
    _validate_probability_vector(left, "ConvNeXt")
    _validate_probability_vector(right, "Transformer")
    if left.shape != right.shape:
        raise ValueError("fusion probability axes must exactly match")
    if operator_name == "minimum":
        fused = np.minimum(left, right).astype(np.float32, copy=False)
    elif operator_name == "arithmetic_mean":
        fused = ((left.astype(np.float64) + right.astype(np.float64)) * 0.5).astype(
            np.float32
        )
    else:
        fused = np.maximum(left, right).astype(np.float32, copy=False)
    if np.shares_memory(fused, left) or np.shares_memory(fused, right):
        fused = np.array(fused, dtype=np.float32, copy=True)
    fused.setflags(write=False)
    return fused


def _normalize_grid(
    grid: Sequence[Mapping[str, object]], label: str
) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for raw in grid:
        try:
            row = {
                "threshold": float(raw["threshold"]),
                "event_sensitivity": float(raw["event_sensitivity"]),
                "false_alarms_per_hour": float(raw["false_alarms_per_hour"]),
                "duty_cycle": float(raw["duty_cycle"]),
            }
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{label} threshold grid row is incomplete") from error
        values = np.asarray(list(row.values()), dtype=np.float64)
        if (
            not np.isfinite(values).all()
            or not 0.0 <= row["threshold"] <= 1.0
            or not 0.0 <= row["event_sensitivity"] <= 1.0
            or row["false_alarms_per_hour"] < 0.0
            or not 0.0 <= row["duty_cycle"] <= 1.0
        ):
            raise ValueError(f"{label} threshold grid row is outside valid ranges")
        rows.append(row)
    if not rows:
        raise ValueError(f"{label} threshold grid must be nonempty")
    return rows


def _grid_summary(
    grid: Sequence[Mapping[str, object]], gate: FusionGateV1, label: str
) -> tuple[list[dict[str, float]], dict[str, object]]:
    normalized = _normalize_grid(grid, label)
    duty = [
        row for row in normalized if row["duty_cycle"] <= gate.maximum_duty_cycle
    ]
    if not duty:
        raise ValueError(f"{label} threshold grid has no duty-feasible point")
    sensitivity_feasible = [
        row
        for row in duty
        if row["event_sensitivity"] >= gate.minimum_event_sensitivity
    ]
    false_alarm_feasible = [
        row
        for row in duty
        if row["false_alarms_per_hour"]
        <= gate.maximum_false_alarms_per_hour
    ]
    joint = [
        row
        for row in sensitivity_feasible
        if row["false_alarms_per_hour"]
        <= gate.maximum_false_alarms_per_hour
    ]
    best_sensitivity = (
        min(
            sensitivity_feasible,
            key=lambda row: (
                row["false_alarms_per_hour"],
                -row["event_sensitivity"],
                row["duty_cycle"],
                -row["threshold"],
            ),
        )
        if sensitivity_feasible
        else None
    )
    best_false_alarm = (
        min(
            false_alarm_feasible,
            key=lambda row: (
                -row["event_sensitivity"],
                row["false_alarms_per_hour"],
                row["duty_cycle"],
                -row["threshold"],
            ),
        )
        if false_alarm_feasible
        else None
    )
    return normalized, {
        "grid_points": len(normalized),
        "duty_feasible_points": len(duty),
        "joint_feasible_points": len(joint),
        "minimum_false_alarms_per_hour_at_sensitivity_gate": (
            None if best_sensitivity is None else dict(best_sensitivity)
        ),
        "maximum_sensitivity_at_false_alarm_gate": (
            None if best_false_alarm is None else dict(best_false_alarm)
        ),
    }


def select_fixed_fusion_diagnostic_v1(
    *,
    operator_grids: Mapping[str, Sequence[Mapping[str, object]]],
    parent_grids: Mapping[str, Sequence[Mapping[str, object]]],
    gate: FusionGateV1,
) -> dict[str, object]:
    """Select a fixed diagnostic route; never authorize promotion or outer access."""

    expected_names = tuple(spec.name for spec in FIXED_FUSION_OPERATORS_V1)
    if set(operator_grids) != set(expected_names):
        raise ValueError("operator grids must contain the exact fixed fusion operator family")
    if not parent_grids:
        raise ValueError("parent threshold grids must be nonempty")
    operator_rows: dict[str, list[dict[str, float]]] = {}
    operator_summaries: dict[str, dict[str, object]] = {}
    for name in expected_names:
        rows, summary = _grid_summary(operator_grids[name], gate, name)
        operator_rows[name] = rows
        operator_summaries[name] = summary
    parent_summaries: dict[str, dict[str, object]] = {}
    for name, grid in sorted(parent_grids.items()):
        _rows, summary = _grid_summary(grid, gate, f"parent {name}")
        parent_summaries[str(name)] = summary

    order = {spec.name: spec.order for spec in FIXED_FUSION_OPERATORS_V1}
    joint_candidates: list[tuple[str, dict[str, float]]] = []
    duty_candidates: list[tuple[str, dict[str, float]]] = []
    sensitivity_candidates: list[tuple[str, dict[str, float]]] = []
    false_alarm_candidates: list[tuple[str, dict[str, float]]] = []
    for name in expected_names:
        for row in operator_rows[name]:
            if row["duty_cycle"] > gate.maximum_duty_cycle:
                continue
            pair = (name, row)
            duty_candidates.append(pair)
            if row["event_sensitivity"] >= gate.minimum_event_sensitivity:
                sensitivity_candidates.append(pair)
            if (
                row["false_alarms_per_hour"]
                <= gate.maximum_false_alarms_per_hour
            ):
                false_alarm_candidates.append(pair)
            if (
                row["event_sensitivity"] >= gate.minimum_event_sensitivity
                and row["false_alarms_per_hour"]
                <= gate.maximum_false_alarms_per_hour
            ):
                joint_candidates.append(pair)
    if not duty_candidates:
        raise ValueError("fixed fusion grids have no duty-feasible point")

    parent_sensitivity_rows = [
        summary["minimum_false_alarms_per_hour_at_sensitivity_gate"]
        for summary in parent_summaries.values()
        if summary["minimum_false_alarms_per_hour_at_sensitivity_gate"] is not None
    ]
    parent_false_alarm_rows = [
        summary["maximum_sensitivity_at_false_alarm_gate"]
        for summary in parent_summaries.values()
        if summary["maximum_sensitivity_at_false_alarm_gate"] is not None
    ]
    parent_min_fa_at_sensitivity = (
        min(float(row["false_alarms_per_hour"]) for row in parent_sensitivity_rows)
        if parent_sensitivity_rows
        else None
    )
    parent_max_sensitivity_at_fa = (
        max(float(row["event_sensitivity"]) for row in parent_false_alarm_rows)
        if parent_false_alarm_rows
        else None
    )
    best_sensitivity_pair = (
        min(
            sensitivity_candidates,
            key=lambda pair: (
                pair[1]["false_alarms_per_hour"],
                -pair[1]["event_sensitivity"],
                pair[1]["duty_cycle"],
                order[pair[0]],
                -pair[1]["threshold"],
            ),
        )
        if sensitivity_candidates
        else None
    )
    best_false_alarm_pair = (
        min(
            false_alarm_candidates,
            key=lambda pair: (
                -pair[1]["event_sensitivity"],
                pair[1]["false_alarms_per_hour"],
                pair[1]["duty_cycle"],
                order[pair[0]],
                -pair[1]["threshold"],
            ),
        )
        if false_alarm_candidates
        else None
    )
    epsilon = 1e-12
    fa_improved_at_sensitivity = bool(
        best_sensitivity_pair is not None
        and (
            parent_min_fa_at_sensitivity is None
            or best_sensitivity_pair[1]["false_alarms_per_hour"]
            < parent_min_fa_at_sensitivity - epsilon
        )
    )
    sensitivity_improved_at_fa = bool(
        best_false_alarm_pair is not None
        and (
            parent_max_sensitivity_at_fa is None
            or best_false_alarm_pair[1]["event_sensitivity"]
            > parent_max_sensitivity_at_fa + epsilon
        )
    )
    pareto_improved = fa_improved_at_sensitivity or sensitivity_improved_at_fa

    if joint_candidates:
        selected_name, selected_row = min(
            joint_candidates,
            key=lambda pair: (
                pair[1]["false_alarms_per_hour"],
                -pair[1]["event_sensitivity"],
                pair[1]["duty_cycle"],
                order[pair[0]],
                -pair[1]["threshold"],
            ),
        )
        conclusion = "joint_gate_passed_requires_fresh_predeclared_inner_confirmation"
        selection_scope = "joint_gate_feasible"
    elif fa_improved_at_sensitivity and best_sensitivity_pair is not None:
        selected_name, selected_row = best_sensitivity_pair
        conclusion = "diagnostic_frontier_improved_requires_fresh_inner_confirmation"
        selection_scope = "parent_frontier_improvement_at_sensitivity_gate"
    elif sensitivity_improved_at_fa and best_false_alarm_pair is not None:
        selected_name, selected_row = best_false_alarm_pair
        conclusion = "diagnostic_frontier_improved_requires_fresh_inner_confirmation"
        selection_scope = "parent_frontier_improvement_at_false_alarm_gate"
    else:
        selected_name, selected_row = min(
            duty_candidates,
            key=lambda pair: (
                -pair[1]["event_sensitivity"],
                pair[1]["false_alarms_per_hour"],
                pair[1]["duty_cycle"],
                order[pair[0]],
                -pair[1]["threshold"],
            ),
        )
        conclusion = "controlled_reject_no_pareto_improvement"
        selection_scope = "duty_feasible_diagnostic_fallback"

    return {
        "schema_version": "fixed_late_fusion_selection_v1",
        "decision": "controlled_stop_no_outer_access",
        "promotable": False,
        "same_inner_repeated_tuning": True,
        "joint_gate_passed": bool(joint_candidates),
        "joint_feasible_points": len(joint_candidates),
        "pareto_improved": pareto_improved,
        "predeclared_constrained_endpoint_improved": pareto_improved,
        "improvement_definition": (
            "either_predeclared_constrained_endpoint_improves_not_full_pareto_dominance"
        ),
        "fa_improved_at_sensitivity_gate": fa_improved_at_sensitivity,
        "sensitivity_improved_at_false_alarm_gate": sensitivity_improved_at_fa,
        "selection_scope": selection_scope,
        "selected_operator": selected_name,
        "selected_threshold": float(selected_row["threshold"]),
        "selected_metrics": dict(selected_row),
        "exploration_conclusion": conclusion,
        "operator_summaries": operator_summaries,
        "parent_summaries": parent_summaries,
        "parent_envelope": {
            "minimum_false_alarms_per_hour_at_sensitivity_gate": (
                parent_min_fa_at_sensitivity
            ),
            "maximum_sensitivity_at_false_alarm_gate": (
                parent_max_sensitivity_at_fa
            ),
        },
        "gate": {
            "minimum_event_sensitivity": gate.minimum_event_sensitivity,
            "maximum_false_alarms_per_hour": gate.maximum_false_alarms_per_hour,
            "maximum_duty_cycle": gate.maximum_duty_cycle,
        },
    }


__all__ = [
    "AuthenticatedProbabilityArtifactV1",
    "FIXED_FUSION_OPERATORS_V1",
    "FusionGateV1",
    "FusionOperatorSpecV1",
    "ProbabilityArtifactSpecV1",
    "authenticate_probability_artifact_metadata_v1",
    "fuse_probabilities_v1",
    "load_probability_payload_v1",
    "select_fixed_fusion_diagnostic_v1",
    "validate_aligned_probability_axes_v1",
    "validate_exact_inner_held_scope_v1",
]
