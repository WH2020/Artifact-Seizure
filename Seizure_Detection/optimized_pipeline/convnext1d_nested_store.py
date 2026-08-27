"""Outer-specific candidate-selection audit contract for ConvNeXt1D v3."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

SELECTION_DTYPES = {
    "evaluation_outer_fold_id": np.dtype("int8"),
    "upstream_stage": np.dtype("int8"),
    "upstream_inner_fold_id": np.dtype("int8"),
    "upstream_audit_index": np.dtype("int8"),
}
UPSTREAM_SCORE_DTYPES = {"upstream_score": np.dtype("float32")}
INNER_OOF, OUTER_FINAL = 0, 1


def _stream_sha256(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                return digest.hexdigest()
            digest.update(chunk)


def _safe_artifact_path(root: Path, relative: str) -> Path:
    value = Path(relative)
    if value.is_absolute() or ".." in value.parts:
        raise ValueError("stage artifact paths must be safe relative paths")
    resolved_root = root.resolve()
    resolved = (root / value).resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError as error:
        raise ValueError("stage artifact path escapes store root") from error
    if not resolved.is_file():
        raise ValueError("stage artifact file does not exist")
    return resolved


def _verified_file_sha256(
    path: Path, *, return_bytes: bool = False, chunk_bytes: int = 1024 * 1024,
) -> tuple[str, bytes | None]:
    stat_before = path.stat()
    digest = hashlib.sha256()
    collected = bytearray() if return_bytes else None
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
            if collected is not None:
                collected.extend(chunk)
    stat_after = path.stat()
    if (stat_before.st_size != stat_after.st_size
            or stat_before.st_mtime_ns != stat_after.st_mtime_ns):
        raise ValueError("stage artifact changed during hash validation")
    return digest.hexdigest(), None if collected is None else bytes(collected)


def _binary_label_counts(labels: np.ndarray) -> dict[str, int]:
    negative = positive = 0
    for start in range(0, int(labels.size), 65_536):
        chunk = labels[start:min(int(labels.size), start + 65_536)]
        negative += int(np.count_nonzero(chunk == 0))
        positive += int(np.count_nonzero(chunk == 1))
    return {"negative": negative, "positive": positive}


def _numeric_axis_sha256(
    named_arrays: Sequence[tuple[str, np.ndarray]],
    selected_records: np.ndarray | None = None,
    record_index: np.ndarray | None = None,
    chunk_rows: int = 65_536,
) -> str:
    """Hash numeric axes without materialising a full selected-axis copy."""

    if selected_records is None:
        selected_count = int(named_arrays[0][1].size) if named_arrays else 0
    else:
        if record_index is None:
            raise ValueError("record_index is required for a selected numeric axis")
        selected_count = 0
        for start in range(0, int(record_index.size), chunk_rows):
            indices = np.asarray(record_index[start:start + chunk_rows])
            selected_count += int(np.count_nonzero(selected_records[indices]))
    digest = hashlib.sha256()
    for name, values in named_arrays:
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(values.dtype.str.encode("ascii") + b"\0")
        digest.update(np.asarray((selected_count,), dtype=np.int64).tobytes())
        for start in range(0, int(values.size), chunk_rows):
            chunk = np.asarray(values[start:start + chunk_rows])
            if selected_records is not None:
                indices = np.asarray(record_index[start:start + chunk_rows])
                chunk = chunk[selected_records[indices]]
            digest.update(np.ascontiguousarray(chunk).tobytes())
    return digest.hexdigest()


def _rule_config_sha256(config: Mapping[str, object]) -> str:
    required = {"type", "threshold", "version"}
    if (set(config) != required or config["type"] != "score_gte"
            or isinstance(config["version"], bool) or int(config["version"]) != 1):
        raise ValueError("candidate rule config schema mismatch")
    threshold = float(config["threshold"])
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("candidate rule threshold must be finite and in [0, 1]")
    return hashlib.sha256(json.dumps(
        dict(config), sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()


def _selection_bitmap_axis_sha256(
    record_index: np.ndarray,
    issuance: np.ndarray,
    upstream_score: np.ndarray,
    selected_records: np.ndarray,
    threshold: float,
    chunk_rows: int = 65_536,
) -> str:
    selected_count = 0
    for start in range(0, int(record_index.size), chunk_rows):
        records = np.asarray(record_index[start:start + chunk_rows])
        selected_count += int(np.count_nonzero(selected_records[records]))
    digest = hashlib.sha256()
    sources = (
        ("record_index", record_index, None),
        ("issuance_seconds", issuance, None),
        ("selection_bitmap", upstream_score, threshold),
    )
    for name, values, bitmap_threshold in sources:
        dtype = np.dtype("uint8") if bitmap_threshold is not None else values.dtype
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(dtype.str.encode("ascii") + b"\0")
        digest.update(np.asarray((selected_count,), dtype=np.int64).tobytes())
        for start in range(0, int(values.size), chunk_rows):
            records = np.asarray(record_index[start:start + chunk_rows])
            selected = selected_records[records]
            chunk = np.asarray(values[start:start + chunk_rows])
            if bitmap_threshold is not None:
                chunk = (chunk >= bitmap_threshold).astype(np.uint8)
            digest.update(np.ascontiguousarray(chunk[selected]).tobytes())
    return digest.hexdigest()


def validate_selection_columns(
    store: object, outer_id: int, manifest_payload: Mapping[str, object],
    candidate: Mapping[str, np.ndarray], timeline: Mapping[str, np.ndarray],
    upstream_score: np.ndarray, audit: "NestedViewAudit",
    candidate_rule_config: Mapping[str, object],
) -> None:
    if set(candidate) != set(SELECTION_DTYPES) or set(timeline) != set(SELECTION_DTYPES):
        raise ValueError("v3 selection column schema mismatch")
    outer = next(row for row in manifest_payload["outer_folds"] if int(row["fold"]) == outer_id)
    inner_assignment = {str(k): int(v) for k, v in outer["inner_assignment"].items()}
    held = set(map(str, outer["held_out_patients"]))
    expected_stage = np.empty(len(store.record_identities), dtype=np.int8)
    expected_inner = np.empty(len(store.record_identities), dtype=np.int8)
    expected_token = np.empty(len(store.record_identities), dtype=np.int8)
    for record_index, (patient, _record) in enumerate(store.record_identities):
        if patient in held:
            expected_stage[record_index] = OUTER_FINAL
            expected_inner[record_index] = -1
            expected_token[record_index] = int(audit.outer_final_stage.audit_index)
        else:
            inner_id = inner_assignment.get(patient)
            if inner_id is None:
                raise ValueError("selection patient is outside outer fold universe")
            expected_stage[record_index] = INNER_OOF
            expected_inner[record_index] = inner_id
            expected_token[record_index] = inner_id
    for arrays, base_record_index in (
        (candidate, store.candidates.columns["record_index"]),
        (timeline, store.timeline.columns["record_index"]),
    ):
        length = base_record_index.size
        if any(a.dtype != SELECTION_DTYPES[name] or a.ndim != 1 or a.size != length
               for name, a in arrays.items()):
            raise ValueError("v3 selection dtype/length mismatch")
        for start in range(0, length, 65_536):
            stop = min(length, start + 65_536)
            records = np.asarray(base_record_index[start:stop])
            if not np.all(np.asarray(arrays["evaluation_outer_fold_id"][start:stop]) == outer_id):
                raise ValueError("selection evaluation outer fold mismatch")
            if (not np.array_equal(np.asarray(arrays["upstream_stage"][start:stop]),
                                   expected_stage[records])
                    or not np.array_equal(np.asarray(arrays["upstream_inner_fold_id"][start:stop]),
                                          expected_inner[records])
                    or not np.array_equal(np.asarray(arrays["upstream_audit_index"][start:stop]),
                                          expected_token[records])):
                raise ValueError("selection stage/inner/audit mismatch")
    mapped = store.candidates.columns["timeline_index"]
    for name in SELECTION_DTYPES:
        for start in range(0, mapped.size, 65_536):
            stop = min(mapped.size, start + 65_536)
            if not np.array_equal(candidate[name][start:stop], timeline[name][mapped[start:stop]]):
                raise ValueError("candidate/timeline selection metadata mismatch")
    if (upstream_score.dtype != np.dtype("float32") or upstream_score.ndim != 1
            or upstream_score.size != len(store.timeline)):
        raise ValueError("upstream score axis dtype/length mismatch")
    threshold = float(candidate_rule_config["threshold"])
    timeline_candidate_index = store.timeline.columns["candidate_index"]
    for start in range(0, int(upstream_score.size), 65_536):
        stop = min(int(upstream_score.size), start + 65_536)
        scores = np.asarray(upstream_score[start:stop])
        if not np.isfinite(scores).all():
            raise ValueError("upstream scores must be finite")
        recomputed = scores >= threshold
        membership = np.asarray(timeline_candidate_index[start:stop]) >= 0
        if not np.array_equal(recomputed, membership):
            raise ValueError("candidate membership disagrees with recomputed selection bitmap")

    timeline_record_index = store.timeline.columns["record_index"]
    issuance = store.timeline.columns["issuance_seconds"]
    labels = store.timeline.columns["label"]
    record_patients = np.asarray([patient for patient, _record in store.record_identities])
    rule_sha = _rule_config_sha256(candidate_rule_config)
    for stage in (*audit.inner_stages, audit.outer_final_stage):
        fit_records = np.isin(record_patients, np.asarray(stage.fit_patients))
        scored_records = np.isin(record_patients, np.asarray(stage.scored_patients))
        expected_fit_source = canonical_identity_sha256(tuple(
            f"{patient}\0{record}" for patient, record in store.record_identities
            if patient in set(stage.fit_patients)
        ))
        expected_scored_source = canonical_identity_sha256(tuple(
            f"{patient}\0{record}" for patient, record in store.record_identities
            if patient in set(stage.scored_patients)
        ))
        if (stage.fit_source_identity_sha256 != expected_fit_source
                or stage.scored_source_identity_sha256 != expected_scored_source):
            raise ValueError("stage fit/scored source identity mismatch")
        fit_label_sha = _numeric_axis_sha256([
            ("record_index", timeline_record_index), ("issuance_seconds", issuance),
            ("label", labels),
        ], fit_records, timeline_record_index)
        scored_label_sha = _numeric_axis_sha256([
            ("record_index", timeline_record_index), ("issuance_seconds", issuance),
            ("label", labels),
        ], scored_records, timeline_record_index)
        if stage.fit_label_sha256 != fit_label_sha or stage.scored_label_sha256 != scored_label_sha:
            raise ValueError("stage fit/scored label digest mismatch")

        def label_counts(selected_records: np.ndarray) -> dict[str, int]:
            negative = positive = rows = 0
            for start in range(0, int(labels.size), 65_536):
                record_chunk = np.asarray(timeline_record_index[start:start + 65_536])
                selected = selected_records[record_chunk]
                chunk = np.asarray(labels[start:start + 65_536])[selected]
                negative += int(np.count_nonzero(chunk == 0))
                positive += int(np.count_nonzero(chunk == 1))
                rows += int(chunk.size)
            return {"negative": negative, "positive": positive, "rows": rows}

        if (dict(stage.fit_label_counts) != label_counts(fit_records)
                or dict(stage.scored_label_counts) != label_counts(scored_records)):
            raise ValueError("stage fit/scored label counts mismatch")
        score_axis = _numeric_axis_sha256([
            ("record_index", timeline_record_index), ("issuance_seconds", issuance),
            ("upstream_score", upstream_score),
        ], scored_records, timeline_record_index)
        if stage.upstream_score_axis_sha256 != score_axis:
            raise ValueError("stage upstream score axis mismatch")
        if stage.candidate_rule_config_sha256 != rule_sha:
            raise ValueError("stage candidate rule config hash mismatch")
        bitmap_sha = _selection_bitmap_axis_sha256(
            timeline_record_index, issuance, upstream_score,
            scored_records, threshold,
        )
        if stage.selection_bitmap_sha256 != bitmap_sha:
            raise ValueError("stage selection bitmap hash mismatch")


def _sha(value: object, field: str) -> str:
    digest = str(value).lower()
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError(f"{field} must be a full SHA-256 digest")
    return digest


def canonical_identity_sha256(values: Sequence[str]) -> str:
    raw = json.dumps(sorted(str(v) for v in values), separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class StageAudit:
    stage: str
    fold: int
    audit_index: int
    model_artifact_path: str
    model_artifact_sha256: str
    training_audit_path: str
    training_audit_sha256: str
    model_config_sha256: str
    model_source_sha256: str
    fit_patients: tuple[str, ...]
    scored_patients: tuple[str, ...]
    fit_source_identity_sha256: str
    scored_source_identity_sha256: str
    fit_label_sha256: str
    scored_label_sha256: str
    fit_label_counts: Mapping[str, int]
    scored_label_counts: Mapping[str, int]
    upstream_score_axis_sha256: str
    candidate_rule_config_sha256: str
    selection_bitmap_sha256: str

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "StageAudit":
        required = {
            "stage", "fold", "audit_index", "model_artifact_path",
            "model_artifact_sha256", "training_audit_path", "training_audit_sha256",
            "model_config_sha256", "model_source_sha256",
            "fit_patients", "scored_patients", "fit_source_identity_sha256",
            "scored_source_identity_sha256", "fit_label_sha256", "scored_label_sha256",
            "fit_label_counts", "scored_label_counts", "upstream_score_axis_sha256",
            "candidate_rule_config_sha256", "selection_bitmap_sha256",
        }
        if set(value) != required:
            raise ValueError("stage audit schema mismatch")
        result = cls(
            stage=str(value["stage"]), fold=int(value["fold"]),
            audit_index=int(value["audit_index"]),
            model_artifact_path=str(value["model_artifact_path"]),
            model_artifact_sha256=str(value["model_artifact_sha256"]),
            training_audit_path=str(value["training_audit_path"]),
            training_audit_sha256=str(value["training_audit_sha256"]),
            model_config_sha256=str(value["model_config_sha256"]),
            model_source_sha256=str(value["model_source_sha256"]),
            fit_patients=tuple(map(str, value["fit_patients"])),
            scored_patients=tuple(map(str, value["scored_patients"])),
            fit_source_identity_sha256=str(value["fit_source_identity_sha256"]),
            scored_source_identity_sha256=str(value["scored_source_identity_sha256"]),
            fit_label_sha256=str(value["fit_label_sha256"]),
            scored_label_sha256=str(value["scored_label_sha256"]),
            fit_label_counts=dict(value["fit_label_counts"]),
            scored_label_counts=dict(value["scored_label_counts"]),
            upstream_score_axis_sha256=str(value["upstream_score_axis_sha256"]),
            candidate_rule_config_sha256=str(value["candidate_rule_config_sha256"]),
            selection_bitmap_sha256=str(value["selection_bitmap_sha256"]),
        )
        for field in (
            "model_artifact_sha256", "training_audit_sha256",
            "model_config_sha256", "model_source_sha256",
            "fit_source_identity_sha256",
            "scored_source_identity_sha256", "fit_label_sha256", "scored_label_sha256",
            "upstream_score_axis_sha256", "candidate_rule_config_sha256",
            "selection_bitmap_sha256",
        ):
            _sha(getattr(result, field), field)
        if not result.model_artifact_path or not result.training_audit_path:
            raise ValueError("stage artifact paths must be nonempty")
        for counts in (result.fit_label_counts, result.scored_label_counts):
            if set(counts) != {"negative", "positive", "rows"} or any(
                isinstance(value, bool) or int(value) < 0 for value in counts.values()
            ) or int(counts["rows"]) != int(counts["negative"]) + int(counts["positive"]):
                raise ValueError("stage label counts invalid")
        return result


@dataclass(frozen=True)
class NestedViewAudit:
    outer_fold_id: int
    source_split: str
    candidate_axis_sha256: str
    timeline_sha256: str
    training_universe_sha256: str
    inner_assignment_sha256: str
    inner_stages: tuple[StageAudit, ...]
    outer_final_stage: StageAudit

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "NestedViewAudit":
        required = {
            "outer_fold_id", "source_split", "candidate_axis_sha256",
            "timeline_sha256", "training_universe_sha256", "inner_assignment_sha256",
            "inner_stages", "outer_final_stage",
        }
        if set(value) != required:
            raise ValueError("outer view audit schema mismatch")
        result = cls(
            outer_fold_id=int(value["outer_fold_id"]), source_split=str(value["source_split"]),
            candidate_axis_sha256=str(value["candidate_axis_sha256"]),
            timeline_sha256=str(value["timeline_sha256"]),
            training_universe_sha256=str(value["training_universe_sha256"]),
            inner_assignment_sha256=str(value["inner_assignment_sha256"]),
            inner_stages=tuple(StageAudit.from_mapping(row) for row in value["inner_stages"]),
            outer_final_stage=StageAudit.from_mapping(value["outer_final_stage"]),
        )
        for field in (
            "candidate_axis_sha256", "timeline_sha256",
            "training_universe_sha256", "inner_assignment_sha256",
        ):
            _sha(getattr(result, field), field)
        return result


def _validate_stage(
    row: StageAudit, stage: str, expected_fold: int, expected_audit_index: int,
    fit: set[str], scored: set[str],
    records_by_patient: Mapping[str, Sequence[str]] | None,
) -> None:
    if (row.stage != stage or row.fold != expected_fold
            or row.audit_index != expected_audit_index):
        raise ValueError(f"{stage} audit schema/stage mismatch")
    actual_fit = set(row.fit_patients)
    actual_scored = set(row.scored_patients)
    if actual_fit != fit or actual_scored != scored or actual_fit & actual_scored:
        raise ValueError(f"{stage} fit/scored patient universe mismatch or leakage")
    if records_by_patient is not None:
        expected_fit_records = canonical_identity_sha256(tuple(
            f"{patient}\0{record}" for patient in fit
            for record in records_by_patient.get(patient, ())
        ))
        expected_scored_records = canonical_identity_sha256(tuple(
            f"{patient}\0{record}" for patient in scored
            for record in records_by_patient.get(patient, ())
        ))
        if (row.fit_source_identity_sha256 != expected_fit_records
                or row.scored_source_identity_sha256 != expected_scored_records):
            raise ValueError(f"{stage} fit/scored record universe mismatch")


def validate_nested_view_audit(
    audit: NestedViewAudit | Mapping[str, object],
    manifest_payload: Mapping[str, object],
    candidate_axis_sha256: str,
    timeline_sha256: str,
    records_by_patient: Mapping[str, Sequence[str]] | None = None,
    candidate_rule_config: Mapping[str, object] | None = None,
) -> NestedViewAudit:
    audit = audit if isinstance(audit, NestedViewAudit) else NestedViewAudit.from_mapping(audit)
    if audit.source_split != "train":
        raise ValueError("outer view audit must be train-only")
    outer = next((row for row in manifest_payload["outer_folds"]
                  if int(row["fold"]) == audit.outer_fold_id), None)
    if outer is None:
        raise ValueError("outer view does not map to manifest")
    training = set(map(str, outer["training_patients"]))
    held = set(map(str, outer["held_out_patients"]))
    if audit.training_universe_sha256 != canonical_identity_sha256(tuple(training)):
        raise ValueError("outer view training universe mismatch")
    if audit.candidate_axis_sha256 != _sha(candidate_axis_sha256, "candidate_axis_sha256"):
        raise ValueError("outer view candidate axis mismatch")
    if audit.timeline_sha256 != _sha(timeline_sha256, "timeline_sha256"):
        raise ValueError("outer view timeline mismatch")
    expected_assignment = hashlib.sha256(json.dumps(
        outer["inner_assignment"], sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()
    if audit.inner_assignment_sha256 != expected_assignment:
        raise ValueError("outer view inner assignment hash mismatch")
    if candidate_rule_config is not None:
        rule_sha = _rule_config_sha256(candidate_rule_config)
        for stage in (*audit.inner_stages, audit.outer_final_stage):
            if stage.candidate_rule_config_sha256 != rule_sha:
                raise ValueError("stage candidate rule config hash mismatch")
    if len(audit.inner_stages) != int(manifest_payload["inner_folds_count"]):
        raise ValueError("outer view inner audit grid incomplete")
    by_id = {row.fold: row for row in audit.inner_stages}
    for expected in outer["inner_folds"]:
        fold_id = int(expected["fold"])
        if fold_id not in by_id:
            raise ValueError("outer view inner assignment missing")
        _validate_stage(by_id[fold_id], "inner_oof", fold_id, fold_id,
                        set(map(str, expected["training_patients"])),
                        set(map(str, expected["held_out_patients"])),
                        records_by_patient)
    _validate_stage(audit.outer_final_stage, "outer_final", audit.outer_fold_id, 4,
                    training, held, records_by_patient)
    return audit


def _canonical_view_audit_sha256(audit: NestedViewAudit) -> str:
    return hashlib.sha256(json.dumps(
        asdict(audit), sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()


def _expected_training_audit_payload(stage: StageAudit) -> dict[str, object]:
    payload = asdict(stage)
    payload.pop("training_audit_path")
    payload.pop("training_audit_sha256")
    payload = {
        "schema_version": "convnext1d_stage_training_audit_v1",
        **payload,
    }
    return json.loads(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def _validate_stage_artifacts(
    root: Path,
    audits: Sequence[NestedViewAudit],
    expected: Mapping[str, object],
) -> dict[str, dict[str, str]]:
    required = {
        "outer_views", "outer_view_audit_sha256", "stage_artifact_sha256",
    }
    if not isinstance(expected, Mapping) or set(expected) != required:
        raise ValueError("independent expected provenance requires view audit and stage artifacts")
    expected_audits = expected["outer_view_audit_sha256"]
    expected_artifacts = expected["stage_artifact_sha256"]
    if not isinstance(expected_audits, Mapping) or set(expected_audits) != {
        str(audit.outer_fold_id) for audit in audits
    }:
        raise ValueError("independent expected view audit SHA grid incomplete")
    actual_artifacts: dict[str, dict[str, str]] = {}
    preflight_paths = []
    for audit in audits:
        for stage in (*audit.inner_stages, audit.outer_final_stage):
            preflight_paths.extend((
                os.path.normcase(str(_safe_artifact_path(root, stage.model_artifact_path))),
                os.path.normcase(str(_safe_artifact_path(root, stage.training_audit_path))),
            ))
    if len(preflight_paths) != len(set(preflight_paths)):
        raise ValueError("different stages cannot alias artifact paths")
    resolved_paths: list[str] = []
    for audit in audits:
        actual_audit_sha = _canonical_view_audit_sha256(audit)
        if str(expected_audits[str(audit.outer_fold_id)]).lower() != actual_audit_sha:
            raise ValueError("independent expected view audit SHA mismatch")
        for stage in (*audit.inner_stages, audit.outer_final_stage):
            key = f"{audit.outer_fold_id}:{stage.audit_index}"
            model_path = _safe_artifact_path(root, stage.model_artifact_path)
            training_path = _safe_artifact_path(root, stage.training_audit_path)
            resolved_paths.extend((
                os.path.normcase(str(model_path)), os.path.normcase(str(training_path)),
            ))
            model_sha, _ = _verified_file_sha256(model_path)
            if model_sha != stage.model_artifact_sha256:
                raise ValueError("model artifact SHA-256 mismatch")
            training_sha, training_raw = _verified_file_sha256(
                training_path, return_bytes=True
            )
            if training_sha != stage.training_audit_sha256:
                raise ValueError("training audit SHA-256 mismatch")
            try:
                parsed = json.loads(training_raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ValueError("training audit JSON is invalid") from error
            canonical = json.dumps(
                parsed, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
            if canonical != training_raw:
                raise ValueError("training audit JSON must use canonical encoding")
            if parsed != _expected_training_audit_payload(stage):
                raise ValueError("training audit content disagrees with StageAudit")
            actual_artifacts[key] = {
                "model_artifact_sha256": model_sha,
                "training_audit_sha256": training_sha,
            }
    if len(resolved_paths) != len(set(resolved_paths)):
        raise ValueError("different stages cannot alias artifact paths")
    if not isinstance(expected_artifacts, Mapping) or set(expected_artifacts) != set(actual_artifacts):
        raise ValueError("independent expected stage artifact grid incomplete")
    for key, actual in actual_artifacts.items():
        row = expected_artifacts[key]
        if not isinstance(row, Mapping) or dict(row) != actual:
            raise ValueError("independent expected stage artifact SHA mismatch")
    return actual_artifacts


def validate_nested_store_metadata(
    payload: Mapping[str, object], manifest_payload: Mapping[str, object],
    store_root: Path | None = None,
) -> tuple[NestedViewAudit, ...]:
    required = {
        "schema_version", "source_split", "manifest_sha256", "sample_rate_hz",
        "channels", "history_seconds", "local_seconds", "window_seconds",
        "records", "outer_views", "provenance",
    }
    if set(payload) != required or payload["schema_version"] != "convnext1d_candidate_store_v3":
        raise ValueError("nested candidate store v3 top-level schema mismatch")
    if payload["source_split"] != "train":
        raise ValueError("nested candidate store must be train-only")
    views = payload["outer_views"]
    if not isinstance(views, list) or len(views) != int(manifest_payload["outer_folds_count"]):
        raise ValueError("nested candidate store requires one view per outer fold")
    validated = []
    seen = set()
    records_by_patient: dict[str, list[str]] = {}
    for record in payload["records"]:
        records_by_patient.setdefault(str(record["patient_id"]), []).append(
            str(record["record_id"])
        )
    for view in views:
        if set(view) != {
            "outer_fold_id", "candidate_columns", "timeline_columns",
            "candidate_selection_columns", "timeline_selection_columns",
            "upstream_score_column", "candidate_rule_config", "provenance", "audit",
        }:
            raise ValueError("outer view schema mismatch")
        outer_id = int(view["outer_fold_id"])
        if outer_id in seen:
            raise ValueError("duplicate outer view")
        seen.add(outer_id)
        audit = NestedViewAudit.from_mapping(view["audit"])
        if audit.outer_fold_id != outer_id:
            raise ValueError("outer view/audit fold mismatch")
        validated.append(validate_nested_view_audit(
            audit, manifest_payload, audit.candidate_axis_sha256, audit.timeline_sha256,
            records_by_patient, view["candidate_rule_config"],
        ))
    all_paths: list[str] = []
    resolved_paths: list[str] = []
    selection_signatures: dict[str, list[str]] = {
        "candidate_selection_columns": [], "timeline_selection_columns": [],
    }
    for view in views:
        for group in ("candidate_columns", "timeline_columns", "candidate_selection_columns", "timeline_selection_columns"):
            group_rows = []
            for name, value in sorted(view[group].items()):
                normalized = str(Path(value)).replace("\\", "/")
                all_paths.append(normalized)
                if store_root is not None:
                    path = (store_root / Path(str(value))).resolve()
                    try:
                        path.relative_to(store_root.resolve())
                    except ValueError as error:
                        raise ValueError("outer view column paths escape store root") from error
                    if not path.is_file():
                        raise ValueError("outer view column path does not exist")
                    resolved_paths.append(os.path.normcase(str(path)))
                    if group in selection_signatures:
                        digest = _stream_sha256(path)
                        group_rows.append((name, digest, path.stat().st_size))
            if group in selection_signatures and store_root is not None:
                selection_signatures[group].append(hashlib.sha256(json.dumps(
                    group_rows, separators=(",", ":")
                ).encode()).hexdigest())
        score_path = (store_root / Path(str(view["upstream_score_column"]))).resolve() if store_root is not None else None
        all_paths.append(str(Path(str(view["upstream_score_column"]))).replace("\\", "/"))
        if score_path is not None:
            try:
                score_path.relative_to(store_root.resolve())
            except ValueError as error:
                raise ValueError("outer view score path escapes store root") from error
            if not score_path.is_file():
                raise ValueError("outer view upstream score path does not exist")
            resolved_paths.append(os.path.normcase(str(score_path)))
    if (len(all_paths) != len(set(all_paths))
            or resolved_paths and len(resolved_paths) != len(set(resolved_paths))):
        raise ValueError("outer views cannot reuse or alias column paths")
    candidate_axes = [row.candidate_axis_sha256 for row in validated]
    if len(candidate_axes) != len(set(candidate_axes)):
        raise ValueError("outer views cannot reuse candidate axis hashes")
    timeline_axes = [row.timeline_sha256 for row in validated]
    if len(timeline_axes) != len(set(timeline_axes)):
        raise ValueError("outer views cannot reuse timeline axis hashes")
    stage_audits = [
        stage for view_audit in validated
        for stage in (*view_audit.inner_stages, view_audit.outer_final_stage)
    ]
    model_artifacts = [stage.model_artifact_sha256 for stage in stage_audits]
    if len(model_artifacts) != len(set(model_artifacts)):
        raise ValueError("nested stages cannot reuse model artifact hashes")
    for group, signatures in selection_signatures.items():
        if signatures and len(signatures) != len(set(signatures)):
            raise ValueError(f"outer views cannot reuse {group.replace('_columns', '')} axis")
    if store_root is not None:
        record_has_candidate = np.zeros(len(payload["records"]), dtype=bool)
        for view in views:
            relative = view["candidate_columns"]["record_index"]
            path = (store_root / Path(str(relative))).resolve()
            axis = None
            try:
                axis = np.load(path, mmap_mode="r", allow_pickle=False)
                if axis.dtype != np.dtype("int32") or axis.ndim != 1:
                    raise ValueError("candidate record_index axis invalid")
                for start in range(0, int(axis.size), 65_536):
                    values = np.asarray(axis[start:start + 65_536])
                    if values.size:
                        if int(values.min()) < 0 or int(values.max()) >= len(record_has_candidate):
                            raise ValueError("candidate record_index outside record universe")
                        record_has_candidate[np.unique(values)] = True
            finally:
                mmap = getattr(axis, "_mmap", None)
                if mmap is not None and not mmap.closed:
                    mmap.close()
                axis = None
        for index, record in enumerate(payload["records"]):
            has_signal = record.get("signal_path") is not None
            if record_has_candidate[index] and not has_signal:
                raise ValueError("record with candidates in any outer view requires signal_path")
            if not record_has_candidate[index] and has_signal:
                raise ValueError("record with zero candidates in all outer views must use signal_path=null")
    if seen != set(range(int(manifest_payload["outer_folds_count"]))):
        raise ValueError("outer view grid incomplete")
    return tuple(sorted(validated, key=lambda row: row.outer_fold_id))


def load_packed_signal_backend(
    manifest_path: str | Path,
    *,
    expected_manifest_sha256: str,
    records: Sequence[Mapping[str, object]],
    candidate_record_indices: set[int],
    expected_patient_codes: Mapping[str, int] | None = None,
    max_open_mmaps: int = 32,
    scope_mode: str = "complete_official",
):
    """Bind a packed raw backend to one authenticated nested record universe.

    The candidate union is supplied as numeric record codes, so this adapter
    never materialises a full string axis.  The core loader performs all path,
    dtype, range, finite, fingerprint, TOCTOU, and mmap-lifecycle checks.
    """

    identities: list[tuple[str, str]] = []
    durations: dict[str, float] = {}
    seen_records: set[str] = set()
    for expected_code, row in enumerate(records):
        if not isinstance(row, Mapping):
            raise ValueError("packed nested record metadata row must be an object")
        code = row.get("record_code", expected_code)
        patient = str(row.get("patient_id", ""))
        record = str(row.get("record_id", ""))
        duration = float(row.get("duration_seconds", float("nan")))
        if (
            isinstance(code, bool) or not isinstance(code, int) or code != expected_code
            or not patient or not record or record in seen_records
            or not np.isfinite(duration) or duration <= 0
        ):
            raise ValueError("packed nested record identity/range is invalid")
        identities.append((patient, record))
        durations[record] = duration
        seen_records.add(record)
    expected = set(candidate_record_indices)
    if not expected or min(expected) < 0 or max(expected) >= len(identities):
        raise ValueError("packed nested candidate record union is invalid")
    from .convnext1d_confirmation import load_packed_signal_source
    return load_packed_signal_source(
        manifest_path,
        expected_manifest_sha256=expected_manifest_sha256,
        record_identities=identities,
        record_durations_seconds=durations,
        expected_record_indices=expected,
        expected_patient_codes=expected_patient_codes,
        max_open_mmaps=max_open_mmaps,
        scope_mode=scope_mode,
    )


@dataclass
class OuterView:
    outer_fold_id: int
    store: object
    audit: NestedViewAudit
    candidate_selection: Mapping[str, np.ndarray]
    timeline_selection: Mapping[str, np.ndarray]
    upstream_score: np.ndarray

    @property
    def open_mmap_count(self) -> int:
        arrays = (list(self.candidate_selection.values())
                  + list(self.timeline_selection.values()) + [self.upstream_score])
        return self.store.open_mmap_count + sum(
            getattr(array, "_mmap", None) is not None and not array._mmap.closed
            for array in arrays
        )

    def close(self) -> None:
        self.store.close()
        for array in (list(self.candidate_selection.values())
                      + list(self.timeline_selection.values()) + [self.upstream_score]):
            mmap = getattr(array, "_mmap", None)
            if mmap is not None and not mmap.closed:
                mmap.close()

    def __enter__(self) -> "OuterView":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class NestedCandidateStore:
    """Validated metadata with one lazily opened outer column/signal view."""

    def __init__(self, path: Path, payload: Mapping[str, object], manifest: object,
                 expected_provenance: Mapping[str, object]) -> None:
        self.path = path.resolve()
        self.payload = dict(payload)
        self.manifest = manifest
        self.audits = validate_nested_store_metadata(
            payload, manifest.payload, self.path.parent
        )
        self.actual_stage_artifact_sha256 = _validate_stage_artifacts(
            self.path.parent, self.audits, expected_provenance
        )
        expected_views = expected_provenance.get("outer_views")
        if not isinstance(expected_views, Mapping) or set(expected_views) != {
            str(index) for index in range(int(manifest.payload["outer_folds_count"]))
        }:
            raise ValueError("independent expected outer view provenance grid incomplete")
        self.expected_view_provenance = expected_views
        self.expected_outer_view_audit_sha256 = dict(
            expected_provenance["outer_view_audit_sha256"]
        )
        self._open_view: OuterView | None = None

    @classmethod
    def load(cls, path: str | Path, manifest: object,
             expected_provenance: Mapping[str, object]) -> "NestedCandidateStore":
        path = Path(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if str(payload.get("manifest_sha256", "")).lower() != manifest.sha256:
            raise ValueError("nested store manifest SHA-256 mismatch")
        return cls(path, payload, manifest, expected_provenance)

    def open_outer_view(self, outer_fold_id: int, max_open_mmaps: int = 2048) -> OuterView:
        # Base v2 always needs 12 column mmaps; reserve 8 selection and one
        # upstream-score mmap before opening any base handle.
        if isinstance(max_open_mmaps, bool) or int(max_open_mmaps) < 21:
            raise ValueError("v3 mmap budget must be at least 21 before base open")
        core_mmap_budget = int(max_open_mmaps) - 9
        if self._open_view is not None:
            if self._open_view.store.open_mmap_count == 0:
                # A caller may close only the base store.  The enclosing view
                # still owns the selection and upstream-score mmaps, so close
                # the complete view before releasing the reference.
                self._open_view.close()
                self._open_view = None
            else:
                raise RuntimeError("close current outer view before opening another")
        view = next((row for row in self.payload["outer_views"]
                     if int(row["outer_fold_id"]) == outer_fold_id), None)
        if view is None:
            raise ValueError("outer view missing")
        expected = self.expected_view_provenance.get(str(outer_fold_id))
        if expected is None:
            raise ValueError("independent outer view provenance missing")
        common = {key: self.payload[key] for key in (
            "source_split", "manifest_sha256", "sample_rate_hz", "channels",
            "history_seconds", "local_seconds", "window_seconds", "records",
        )}
        v2_payload = {
            "schema_version": "convnext1d_candidate_store_v2", **common,
            "candidate_columns": view["candidate_columns"],
            "timeline_columns": view["timeline_columns"],
            "provenance": view["provenance"],
        }
        from .convnext1d_confirmation import _load_candidate_store_v2_impl, _open_column_group
        opened = []
        try:
            store = _load_candidate_store_v2_impl(
                self.path, self.manifest, expected, opened, core_mmap_budget,
                payload_override=v2_payload,
                validate_global_xgb_assignment=False,
                allow_signal_without_candidates=True,
            )
        except Exception:
            for array in opened:
                mmap = getattr(array, "_mmap", None)
                if mmap is not None and not mmap.closed:
                    mmap.close()
            raise
        audit = next(row for row in self.audits if row.outer_fold_id == outer_fold_id)
        if (store.store_provenance.candidate_axis_sha256 != audit.candidate_axis_sha256
                or store.store_provenance.timeline_sha256 != audit.timeline_sha256):
            store.close()
            raise ValueError("loaded outer view disagrees with audited axis hashes")
        selection_opened = []
        try:
            candidate_selection, _candidate_files, _ = _open_column_group(
                self.path.parent, view["candidate_selection_columns"], SELECTION_DTYPES,
                selection_opened,
            )
            timeline_selection, _timeline_files, _ = _open_column_group(
                self.path.parent, view["timeline_selection_columns"], SELECTION_DTYPES,
                selection_opened,
            )
            score_columns, _score_files, _ = _open_column_group(
                self.path.parent,
                {"upstream_score": view["upstream_score_column"]},
                UPSTREAM_SCORE_DTYPES,
                selection_opened,
            )
            upstream_score = score_columns["upstream_score"]
            validate_selection_columns(
                store, outer_fold_id, self.manifest.payload,
                candidate_selection, timeline_selection, upstream_score, audit,
                view["candidate_rule_config"],
            )
            total_open = store.open_mmap_count + sum(
                getattr(array, "_mmap", None) is not None and not array._mmap.closed
                for array in selection_opened
            )
            if total_open > int(max_open_mmaps):
                raise ValueError("v3 total mmap budget exceeded after validated open")
        except Exception:
            store.close()
            for array in selection_opened:
                mmap = getattr(array, "_mmap", None)
                if mmap is not None and not mmap.closed:
                    mmap.close()
            raise
        self._open_view = OuterView(
            outer_fold_id, store, audit, candidate_selection, timeline_selection,
            upstream_score,
        )
        return self._open_view

    def close_outer_view(self) -> None:
        if self._open_view is not None:
            self._open_view.close()
            self._open_view = None

    def close(self) -> None:
        self.close_outer_view()


def benchmark_nested_selection_validation(
    nested: NestedCandidateStore,
    *,
    max_peak_rss_delta_bytes: int = 256 * 1024 * 1024,
    max_seconds: float = 30.0,
    max_open_mmaps: int = 2048,
) -> dict[str, object]:
    """Measure five-view mmap validation with 1 ms sampled peak RSS."""

    try:
        import psutil
        process = psutil.Process(os.getpid())
        before = int(process.memory_info().rss)
    except (ImportError, OSError):
        process, before = None, None
    peak = before
    stop = threading.Event()
    sampler = None
    if process is not None:
        def sample() -> None:
            nonlocal peak
            while not stop.wait(0.001):
                current = int(process.memory_info().rss)
                peak = current if peak is None else max(peak, current)
        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
    started = time.perf_counter()
    candidate_rows = []
    timeline_rows = []
    max_open = base_open = 0
    selection_open = score_open = 0
    try:
        for outer_id in range(int(nested.manifest.payload["outer_folds_count"])):
            with nested.open_outer_view(
                outer_id, max_open_mmaps=max_open_mmaps
            ) as view:
                candidate_rows.append(len(view.store.candidates))
                timeline_rows.append(len(view.store.timeline))
                base_open = max(base_open, int(view.store.open_mmap_count))
                selection_open = max(
                    selection_open,
                    sum(getattr(array, "_mmap", None) is not None
                        and not array._mmap.closed
                        for array in (*view.candidate_selection.values(),
                                      *view.timeline_selection.values())),
                )
                score_open = max(
                    score_open,
                    int(getattr(view.upstream_score, "_mmap", None) is not None
                        and not view.upstream_score._mmap.closed),
                )
                max_open = max(max_open, int(view.open_mmap_count))
            nested.close_outer_view()
    finally:
        nested.close()
        stop.set()
        if sampler is not None:
            sampler.join(timeout=1.0)
    elapsed = time.perf_counter() - started
    after = int(process.memory_info().rss) if process is not None else None
    if peak is not None and after is not None:
        peak = max(peak, after)
    peak_delta = None if before is None or peak is None else max(0, peak - before)
    uniform_candidate = candidate_rows[0] if len(set(candidate_rows)) == 1 else None
    uniform_timeline = timeline_rows[0] if len(set(timeline_rows)) == 1 else None
    passed = bool(
        peak_delta is not None and peak_delta <= max_peak_rss_delta_bytes
        and elapsed <= max_seconds and selection_open == 8 and score_open == 1
        and max_open == base_open + 9
    )
    return {
        "schema_version": "convnext1d_nested_selection_benchmark_v1",
        "views": len(candidate_rows),
        "candidate_rows_per_view": uniform_candidate,
        "timeline_rows_per_view": uniform_timeline,
        "total_candidate_rows": int(sum(candidate_rows)),
        "total_timeline_rows": int(sum(timeline_rows)),
        "seconds": elapsed,
        "sampled_peak_rss_delta_bytes": peak_delta,
        "rss_measurement_kind": "sampled_peak" if peak_delta is not None else "unavailable_fail_closed",
        "selection_open_mmaps": selection_open,
        "upstream_score_open_mmaps": score_open,
        "base_store_open_mmaps": base_open,
        "max_open_mmaps": max_open,
        "passed": passed,
    }


def run_nested_formal_oof(
    nested: NestedCandidateStore,
    config: object,
    resource_report_factory: object,
    fit_predict: object = None,
    output_dir: str | Path | None = None,
    max_open_mmaps: int = 2048,
) -> dict[str, object]:
    """Preflight all views, then open/score/release one view per outer fold."""
    from .convnext1d_confirmation import (
        _pooled_oof_metrics, _run_formal_nested_oof_impl,
        _stream_file_sha256, assert_execution_sources_unchanged,
        snapshot_execution_sources, _formal_execution_source_paths,
        preflight_formal_resource_gate,
    )
    target = None if output_dir is None else Path(output_dir)
    if target is not None and target.exists():
        raise FileExistsError("formal output target must not exist")
    run_id = uuid.uuid4().hex
    staging = None if target is None else target.parent / f"{target.name}.staging-{run_id}"
    if staging is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        if staging.exists():
            raise FileExistsError("unique formal staging path unexpectedly exists")
        staging.mkdir()
    execution_snapshot = snapshot_execution_sources(_formal_execution_source_paths())
    outer_results = []
    audit_hashes = {}
    metric_store = None
    resource_reports: dict[str, Mapping[str, object]] = {}
    core_resource_reports: dict[str, Mapping[str, object]] = {}
    plan_reports: dict[str, Mapping[str, object]] = {}
    view_provenance: dict[str, Mapping[str, object]] = {}
    protocol: Mapping[str, object] | None = None
    nested_selection_report: Mapping[str, object] | None = None
    try:
        failures = []
        # Resource and numeric planning gates are global: a failure in any later
        # view must occur before the first inner/final evaluator is called.
        for outer_id in range(int(nested.manifest.payload["outer_folds_count"])):
            try:
                with nested.open_outer_view(
                    outer_id, max_open_mmaps=max_open_mmaps
                ) as view:
                    report = (resource_report_factory(view)
                              if callable(resource_report_factory)
                              else resource_report_factory)
                    plan = preflight_formal_resource_gate(
                        view.store, nested.manifest, report
                    )
                    selection_mmaps = sum(
                        getattr(array, "_mmap", None) is not None and not array._mmap.closed
                        for array in (*view.candidate_selection.values(),
                                      *view.timeline_selection.values())
                    )
                    if selection_mmaps != 8:
                        raise RuntimeError("v3 resource gate requires exactly 8 selection mmaps")
                    limits = report.get("limits", {}) if isinstance(report, Mapping) else {}
                    max_mmaps = int(limits.get("max_open_mmaps", 2048)) if isinstance(limits, Mapping) else 2048
                    if view.open_mmap_count > max_mmaps:
                        raise RuntimeError("v3 total mmap resource gate failed")
                    core_resource_reports[str(outer_id)] = dict(report)
                    augmented = dict(report)
                    augmented.update({
                        "base_store_open_mmap_count": int(view.store.open_mmap_count),
                        "selection_open_mmap_count": int(selection_mmaps),
                        "upstream_score_open_mmap_count": 1,
                        "open_mmap_count": int(view.open_mmap_count),
                        "mmap_accounting": "base_store_plus_8_selection_plus_1_upstream_score",
                    })
                    resource_reports[str(outer_id)] = augmented
                    plan_reports[str(outer_id)] = dict(plan)
            except Exception as error:
                failures.append((outer_id, error))
            finally:
                nested.close_outer_view()
        if failures:
            details = "; ".join(
                f"outer {outer_id}: {type(error).__name__}: {error}"
                for outer_id, error in failures
            )
            raise RuntimeError(f"v3 resource gate failed before formal OOF: {details}")
        nested_seconds_limit = 30.0
        nested_rss_limit = 256 * 1024 * 1024
        for report in core_resource_reports.values():
            limits = report.get("limits", {}) if isinstance(report, Mapping) else {}
            if isinstance(limits, Mapping):
                nested_seconds_limit = min(
                    nested_seconds_limit,
                    float(limits.get("max_nested_selection_seconds", nested_seconds_limit)),
                )
                nested_rss_limit = min(
                    nested_rss_limit,
                    int(limits.get("max_nested_selection_peak_rss_delta_bytes", nested_rss_limit)),
                )
        nested_selection_report = benchmark_nested_selection_validation(
            nested,
            max_peak_rss_delta_bytes=nested_rss_limit,
            max_seconds=nested_seconds_limit,
            max_open_mmaps=max_open_mmaps,
        )
        if nested_selection_report.get("passed") is not True:
            raise RuntimeError(
                "nested selection resource gate failed before any evaluator"
            )
        for outer_id in range(int(nested.manifest.payload["outer_folds_count"])):
            with nested.open_outer_view(
                outer_id, max_open_mmaps=max_open_mmaps
            ) as view:
                metric_store = view.store
                result = _run_formal_nested_oof_impl(
                    store=view.store, manifest=nested.manifest, config=config,
                    resource_report=core_resource_reports[str(outer_id)], fit_predict=fit_predict,
                    outer_fold_ids=(outer_id,),
                    output_dir=staging,
                    prevalidated_formal_plan_report=plan_reports[str(outer_id)],
                )
                if len(result["outer_folds"]) != 1:
                    raise RuntimeError("outer view scored an unexpected fold count")
                row = result["outer_folds"][0]
                if protocol is None:
                    protocol = dict(result["protocol"])
                elif dict(result["protocol"]) != dict(protocol):
                    raise RuntimeError("outer views disagree on formal evaluation protocol")
                view_provenance[str(outer_id)] = asdict(view.store.store_provenance)
                row["outer_view_audit_sha256"] = hashlib.sha256(json.dumps(
                    asdict(view.audit), sort_keys=True, separators=(",", ":")
                ).encode()).hexdigest()
                audit_hashes[str(outer_id)] = row["outer_view_audit_sha256"]
                outer_results.append(row)
            nested.close_outer_view()
        assert_execution_sources_unchanged(execution_snapshot)
        result = {
            "schema_version": "formal_candidate_confirmation_oof_v3",
            "mode": "formal_nested_outer_views",
            "evidence_scope": "official_train_only_nested_oof_pending_independent_review",
            "manifest_sha256": nested.manifest.sha256,
            "protocol": protocol,
            "outer_view_candidate_store_provenance": view_provenance,
            "outer_folds": outer_results,
            "outer_view_audit_sha256": audit_hashes,
            "stage_artifact_sha256": dict(nested.actual_stage_artifact_sha256),
            "resource_reports": resource_reports,
            "formal_plan_resource_reports": plan_reports,
            "nested_selection_resource_report": dict(nested_selection_report),
            "execution_source_sha256_at_start": execution_snapshot,
            "pooled_oof": _pooled_oof_metrics(metric_store, outer_results, config),
            "acceptance": {"decision": "controlled_reject",
                           "reason": "pending reviewed real TUSZ train-only aggregation"},
        }
        if staging is not None and target is not None:
            result["publication"] = {
                "status": "published_atomically", "run_id": run_id,
                "target": str(target),
            }
            (staging / "formal_result.json").write_text(
                json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            files_sha256 = {
                path.relative_to(staging).as_posix(): _stream_file_sha256(path)[0]
                for path in sorted(staging.rglob("*")) if path.is_file()
            }
            run_manifest = {
                "schema_version": "formal_candidate_confirmation_run_manifest_v3",
                "run_id": run_id, "manifest_sha256": nested.manifest.sha256,
                "config": asdict(config),
                "files_sha256": files_sha256,
                "outer_view_audit_sha256": audit_hashes,
                "stage_artifact_sha256": dict(nested.actual_stage_artifact_sha256),
                "outer_view_candidate_store_provenance": view_provenance,
                "resource_reports": resource_reports,
                "formal_plan_resource_reports": plan_reports,
                "nested_selection_resource_report": dict(nested_selection_report),
                "execution_source_sha256_at_start": execution_snapshot,
                "runtime_versions": {
                    "python": platform.python_version(), "numpy": np.__version__,
                    "torch": torch.__version__,
                    "platform": platform.platform(),
                },
            }
            (staging / "run_manifest.json").write_text(
                json.dumps(run_manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            assert_execution_sources_unchanged(execution_snapshot)
            os.replace(staging, target)
        return result
    except Exception as error:
        if staging is not None and staging.exists():
            try:
                (staging / "FAILED.json").write_text(json.dumps({
                    "status": "FAILED", "run_id": run_id,
                    "error_type": type(error).__name__, "error": str(error),
                }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            except OSError:
                pass
        raise
    finally:
        nested.close()
