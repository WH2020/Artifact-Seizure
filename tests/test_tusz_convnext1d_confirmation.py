import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Seizure_Detection"))

from optimized_pipeline.convnext1d_confirmation import (
    FROZEN_FOLD_MANIFEST_SHA256,
    CandidateStore,
    AlarmConfig,
    FormalEvaluationConfig,
    SourceProvenance,
    assess_acceptance,
    assert_execution_sources_unchanged,
    CandidateSequenceDataset,
    PackedSignalSource,
    ConvNeXt1DConfirmation,
    ConvNeXt1DConfig,
    FrozenThreshold,
    ResourceLimits,
    benchmark_candidate_model,
    benchmark_columnar_candidate_store_load,
    benchmark_formal_plan,
    benchmark_training_step,
    build_nested_oof_folds,
    fold_indices_from_manifest,
    load_and_validate_fold_manifest,
    load_candidate_store,
    load_packed_signal_source,
    _authenticate_packed_resume_evidence,
    make_comparison_result,
    run_formal_nested_oof,
    sample_candidate_indices,
    snapshot_execution_sources,
    validate_train_only_source,
)
from train_tusz_convnext1d_confirmation import atomic_write_text
from optimized_pipeline.nested_validation import PATIENT_FOLD_ASSIGNMENT_RULE
from optimized_pipeline.convnext1d_nested_store import (
    NestedCandidateStore,
    StageAudit,
    NestedViewAudit,
    benchmark_nested_selection_validation,
    run_nested_formal_oof,
    validate_nested_store_metadata,
    validate_nested_view_audit,
    load_packed_signal_backend,
)
from train_tusz_convnext1d_confirmation import run_formal


def _write_tiny_manifest(path: Path, patients: list[str]) -> str:
    outer_assignment = {patient: index % 5 for index, patient in enumerate(patients)}
    outer_folds = []
    for outer_id in range(5):
        held = [patient for patient in patients if outer_assignment[patient] == outer_id]
        training = [patient for patient in patients if patient not in held]
        inner_assignment = {patient: index % 4 for index, patient in enumerate(training)}
        outer_folds.append({
            "fold": outer_id,
            "held_out_patients": held,
            "training_patients": training,
            "inner_assignment": inner_assignment,
            "inner_folds": [{
                "fold": inner_id,
                "held_out_patients": [p for p in training if inner_assignment[p] == inner_id],
                "training_patients": [p for p in training if inner_assignment[p] != inner_id],
            } for inner_id in range(4)],
        })
    payload = {
        "assignment_rule": PATIENT_FOLD_ASSIGNMENT_RULE,
        "inner_folds_count": 4,
        "outer_assignment": outer_assignment,
        "outer_folds": outer_folds,
        "outer_folds_count": 5,
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _canonical_hash(value) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _write_columns(root: Path, prefix: str, columns: dict[str, np.ndarray]):
    descriptors = {}
    files = []
    for name in sorted(columns):
        path = root / f"{prefix}_{name}.npy"
        np.save(path, columns[name], allow_pickle=False)
        raw = path.read_bytes()
        descriptors[name] = path.name
        files.append({
            "column": name, "path": path.name,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "size_bytes": len(raw), "dtype": columns[name].dtype.name,
            "shape": [int(columns[name].size)],
        })
    return descriptors, files


def _write_tiny_packed_signal_bundle(
    root: Path,
    arrays: list[np.ndarray],
    identities: list[tuple[str, str]],
    *,
    sample_rate_hz: int = 50,
) -> tuple[Path, str, list[dict[str, object]]]:
    packed = root / "packed"
    packed.mkdir()
    shard_path = packed / "signals-000.raw"
    offsets = []
    cursor = 0
    with shard_path.open("wb") as stream:
        for array in arrays:
            values = np.asarray(array, dtype="<f4", order="C")
            offsets.append(cursor)
            stream.write(values.tobytes(order="C"))
            cursor += values.nbytes
    patients = {patient: index for index, patient in enumerate(sorted({p for p, _ in identities}))}
    columns = {
        "patient_code": np.asarray([patients[p] for p, _ in identities], dtype="<u2"),
        "record_code": np.arange(len(arrays), dtype="<u2"),
        "shard_id": np.zeros(len(arrays), dtype="<u2"),
        "byte_offset": np.asarray(offsets, dtype="<u8"),
        "samples": np.asarray([array.shape[1] for array in arrays], dtype="<u4"),
        "lead_mask": np.ones((len(arrays), 8), dtype="u1"),
    }
    descriptors = {}
    for name, values in columns.items():
        path = packed / f"{name}.npy"
        np.save(path, values, allow_pickle=False)
        raw = path.read_bytes()
        descriptors[name] = {
            "path": path.name,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "size_bytes": len(raw),
            "dtype": values.dtype.str,
            "shape": list(values.shape),
        }
    records = [{
        "patient_id": patient,
        "record_id": record,
        "duration_seconds": array.shape[1] / sample_rate_hz,
        "lead_mask": [1] * 8,
    } for (patient, record), array in zip(identities, arrays)]
    shard_raw = shard_path.read_bytes()
    source_rows = [{
        "patient_code": int(columns["patient_code"][index]),
        "record_code": index,
        "patient_id": patient,
        "record_id": record,
        "edf_sha256": hashlib.sha256(record.encode()).hexdigest(),
        "samples": int(array.shape[1]),
        "lead_mask": [1] * 8,
        "shard_id": 0,
        "byte_offset": offsets[index],
    } for index, ((patient, record), array) in enumerate(zip(identities, arrays))]
    source_path = packed / "source_index.json"
    source_raw = json.dumps(source_rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    source_path.write_bytes(source_raw)
    artifacts = {row["path"]: row["sha256"] for row in descriptors.values()}
    artifacts[shard_path.name] = hashlib.sha256(shard_raw).hexdigest()
    artifacts[source_path.name] = hashlib.sha256(source_raw).hexdigest()
    manifest = {
        "schema_version": "packed_signal_shards_v1",
        "scope": "synthetic_packed_signals_test_fixture_v1",
        "promotable": False,
        "source_split": "train",
        "sample_rate_hz": sample_rate_hz,
        "channels": 8,
        "max_shard_bytes": 256 * 1024 * 1024,
        "record_count": len(arrays),
        "record_union_sha256": _canonical_hash([
            f"{patient}\0{record}" for patient, record in identities
        ]),
        "index_columns": descriptors,
        "shards": [{
            "shard_id": 0,
            "path": shard_path.name,
            "sha256": hashlib.sha256(shard_raw).hexdigest(),
            "size_bytes": len(shard_raw),
            "records": len(arrays),
        }],
        "source_index": {
            "path": source_path.name,
            "sha256": hashlib.sha256(source_raw).hexdigest(),
            "records": len(arrays),
        },
        "source_snapshot": {"fixture": "train_only", "source_split": "train"},
        "config": {
            "sample_rate_hz": sample_rate_hz,
            "channels": 8,
            "max_shard_bytes": 256 * 1024 * 1024,
            "max_sampled_peak_rss_delta_bytes": 512 * 1024 * 1024,
            "max_open_mmaps": 32,
            "min_free_margin_bytes": 0,
        },
        "artifacts_sha256": artifacts,
        "disk_preflight": {
            "estimated_signal_bytes": len(shard_raw),
            "required_free_bytes": len(shard_raw),
            "observed_free_bytes": len(shard_raw),
            "passed": True,
        },
        "resource": {
            "rss_start_bytes": 1,
            "rss_end_bytes": 1,
            "sampled_peak_rss_bytes": 1,
            "sampled_peak_rss_delta_bytes": 0,
            "rss_measurement": "psutil_sampled_process_rss_10ms",
            "max_sampled_peak_rss_delta_bytes": 512 * 1024 * 1024,
            "passed": True,
        },
        "elapsed_seconds": 0.0,
    }
    manifest_path = packed / "packed_signal_manifest.json"
    raw = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest_path.write_bytes(raw)
    return manifest_path, hashlib.sha256(raw).hexdigest(), records


def _refresh_column_provenance(store_path: Path, expected: dict[str, str]) -> None:
    metadata = json.loads(store_path.read_text(encoding="utf-8"))
    root = store_path.parent
    hashes = {}
    for group in ("candidate_columns", "timeline_columns"):
        files = []
        for name in sorted(metadata[group]):
            relative = metadata[group][name]
            path = root / relative
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            raw = path.read_bytes()
            files.append({
                "column": name, "path": relative.replace("\\", "/"),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "size_bytes": len(raw), "dtype": array.dtype.name,
                "shape": [int(array.size)],
            })
            array._mmap.close()
        hashes[group] = _canonical_hash({"files": files})
    expected["candidate_axis_sha256"] = hashes["candidate_columns"]
    expected["timeline_sha256"] = hashes["timeline_columns"]
    expected["model_input_contract_sha256"] = _canonical_hash({
        "sample_rate_hz": metadata["sample_rate_hz"],
        "channels": metadata["channels"],
        "history_seconds": metadata["history_seconds"],
        "local_seconds": metadata["local_seconds"],
        "window_seconds": metadata["window_seconds"],
        "candidate_axis_sha256": expected["candidate_axis_sha256"],
        "timeline_sha256": expected["timeline_sha256"],
        "records": sorted([{
            "patient_id": row["patient_id"], "record_id": row["record_id"],
            "lead_mask": row["lead_mask"],
            "signal_present": row["signal_path"] is not None,
        } for row in metadata["records"]], key=lambda row: (row["patient_id"], row["record_id"])),
    })
    metadata["provenance"] = dict(expected)
    store_path.write_text(json.dumps(metadata), encoding="utf-8")


def _write_tiny_store(
    root: Path, manifest_sha: str, zero_candidate_patient: str | None = None,
    record_duration_seconds: int = 100, candidates_per_record: int = 2,
    include_events: bool = True,
    sample_rate_hz: int = 1, add_short_records: bool = False,
    add_zero_candidate_negative_record: bool = True,
) -> tuple[Path, dict[str, str]]:
    records = []
    candidates = []
    timeline = []
    durations = [8.0, 20.0, 45.0, 70.0, 8.0, 20.0, 45.0, 70.0, 8.0, 20.0]
    for index, event_duration in enumerate(durations):
        patient = f"p{index}"
        record = f"r{index}"
        signal_path = root / f"{record}.npy"
        signal = np.full((8, record_duration_seconds * sample_rate_hz), index, dtype=np.float32)
        stored_signal_path = None
        if patient != zero_candidate_patient:
            np.save(signal_path, signal)
            stored_signal_path = signal_path.name
        records.append({
            "patient_id": patient,
            "record_id": record,
            "signal_path": stored_signal_path,
            "lead_mask": [1] * 8,
            "duration_seconds": float(record_duration_seconds),
            "events": ([{"start_seconds": 30.0, "end_seconds": 30.0 + event_duration}]
                       if include_events else []),
        })
        timeline_offset = len(timeline)
        for issuance in range(1, record_duration_seconds + 1):
            timeline.append({
                "patient_id": patient,
                "record_id": record,
                "issuance_seconds": float(issuance),
                "label": int(include_events and 30 <= issuance <= 30 + event_duration),
                "artifact_probability": 0.0,
                "candidate_index": None,
            })
        if patient != zero_candidate_patient:
            first_candidate = len(candidates)
            generated = [
                {"patient_id": patient, "record_id": record, "end_sample": 29 * sample_rate_hz,
                 "start_seconds": 28.0, "label": 0, "artifact_probability": 0.0,
                 "timeline_index": timeline_offset + 28,
                 "xgb_oof_outer_fold_id": index % 5},
                {"patient_id": patient, "record_id": record, "end_sample": 30 * sample_rate_hz,
                 "start_seconds": 29.0, "label": 1, "artifact_probability": 0.0,
                 "timeline_index": timeline_offset + 29,
                 "xgb_oof_outer_fold_id": index % 5},
            ] if candidates_per_record == 2 else [
                {"patient_id": patient, "record_id": record, "end_sample": issuance * sample_rate_hz,
                 "start_seconds": float(max(0, issuance - 1)),
                 "label": int(include_events and 30 <= issuance <= 30 + event_duration),
                 "artifact_probability": 0.0,
                 "timeline_index": timeline_offset + issuance - 1,
                 "xgb_oof_outer_fold_id": index % 5}
                for issuance in range(1, candidates_per_record + 1)
            ]
            candidates.extend(generated)
            for local, candidate in enumerate(generated):
                timeline[candidate["timeline_index"]]["candidate_index"] = first_candidate + local
    if zero_candidate_patient is not None and add_zero_candidate_negative_record:
        patient_index = int(zero_candidate_patient[1:])
        record = f"r{patient_index}_negative"
        records.append({
            "patient_id": zero_candidate_patient, "record_id": record,
            "signal_path": None, "lead_mask": [1] * 8,
            "duration_seconds": float(record_duration_seconds), "events": [],
        })
        for issuance in range(1, record_duration_seconds + 1):
            timeline.append({
                "patient_id": zero_candidate_patient, "record_id": record,
                "issuance_seconds": float(issuance), "label": 0,
                "artifact_probability": 0.0, "candidate_index": None,
            })
    if add_short_records:
        records.extend([
            {"patient_id": "p0", "record_id": "p0_short_positive", "signal_path": None,
             "lead_mask": [1] * 8, "duration_seconds": 0.5,
             "events": [{"start_seconds": 0.0, "end_seconds": 0.5}]},
            {"patient_id": "p0", "record_id": "p0_short_negative", "signal_path": None,
             "lead_mask": [1] * 8, "duration_seconds": 0.5, "events": []},
        ])
    record_universe = sorted([
        {"patient_id": row["patient_id"], "record_id": row["record_id"],
         "duration_seconds": row["duration_seconds"],
         "samples": int(round(row["duration_seconds"] * sample_rate_hz))}
        for row in records
    ], key=lambda row: (row["patient_id"], row["record_id"]))
    event_truth = sorted([
        {"record_id": row["record_id"], **event}
        for row in records for event in row["events"]
    ], key=lambda row: (row["record_id"], row["start_seconds"], row["end_seconds"]))
    record_index = {
        (row["patient_id"], row["record_id"]): index
        for index, row in enumerate(records)
    }
    candidate_columns, candidate_files = _write_columns(root, "candidate", {
        "record_index": np.asarray([
            record_index[(row["patient_id"], row["record_id"])] for row in candidates
        ], dtype=np.int32),
        "end_sample": np.asarray([row["end_sample"] for row in candidates], dtype=np.int64),
        "start_seconds": np.asarray([row["start_seconds"] for row in candidates], dtype=np.float64),
        "label": np.asarray([row["label"] for row in candidates], dtype=np.uint8),
        "artifact_probability": np.asarray([
            row["artifact_probability"] for row in candidates
        ], dtype=np.float32),
        "timeline_index": np.asarray([row["timeline_index"] for row in candidates], dtype=np.int64),
        "xgb_oof_outer_fold_id": np.asarray([
            row["xgb_oof_outer_fold_id"] for row in candidates
        ], dtype=np.int8),
    })
    timeline_columns, timeline_files = _write_columns(root, "timeline", {
        "record_index": np.asarray([
            record_index[(row["patient_id"], row["record_id"])] for row in timeline
        ], dtype=np.int32),
        "issuance_seconds": np.asarray([row["issuance_seconds"] for row in timeline], dtype=np.float64),
        "label": np.asarray([row["label"] for row in timeline], dtype=np.uint8),
        "artifact_probability": np.asarray([
            row["artifact_probability"] for row in timeline
        ], dtype=np.float32),
        "candidate_index": np.asarray([
            -1 if row["candidate_index"] is None else row["candidate_index"] for row in timeline
        ], dtype=np.int64),
    })
    candidate_axis_sha = _canonical_hash({"files": candidate_files})
    timeline_sha = _canonical_hash({"files": timeline_files})
    expected_provenance = {
        "dataset_id": "tiny_train_fixture_v1",
        "dataset_sha256": hashlib.sha256(b"tiny_train_fixture_v1").hexdigest(),
        "record_universe_sha256": _canonical_hash(record_universe),
        "event_truth_sha256": _canonical_hash(event_truth),
        "candidate_generator_id": "tiny_xgb_oof_fixture_v1",
        "candidate_generator_sha256": hashlib.sha256(b"tiny_xgb_oof_fixture_v1").hexdigest(),
    }
    signal_content = []
    for row in records:
        if row["signal_path"] is not None:
            signal_file = root / row["signal_path"]
            raw = signal_file.read_bytes()
            signal_content.append({
                "patient_id": row["patient_id"], "record_id": row["record_id"],
                "sha256": hashlib.sha256(raw).hexdigest(), "size_bytes": len(raw),
            })
    expected_provenance.update({
        "signal_content_sha256": _canonical_hash(sorted(
            signal_content, key=lambda row: (row["patient_id"], row["record_id"])
        )),
        "candidate_axis_sha256": candidate_axis_sha,
        "timeline_sha256": timeline_sha,
        "model_input_contract_sha256": _canonical_hash({
            "sample_rate_hz": sample_rate_hz,
            "channels": 8,
            "history_seconds": 30,
            "local_seconds": [2, 5],
            "window_seconds": 1.0,
            "candidate_axis_sha256": candidate_axis_sha,
            "timeline_sha256": timeline_sha,
            "records": sorted([
                {"patient_id": row["patient_id"], "record_id": row["record_id"],
                 "lead_mask": row["lead_mask"],
                 "signal_present": row["signal_path"] is not None}
                for row in records
            ], key=lambda row: (row["patient_id"], row["record_id"])),
        }),
    })
    metadata = {
        "schema_version": "convnext1d_candidate_store_v2",
        "source_split": "train",
        "manifest_sha256": manifest_sha,
        "sample_rate_hz": sample_rate_hz,
        "channels": 8,
        "history_seconds": 30,
        "local_seconds": [2, 5],
        "window_seconds": 1.0,
        "records": records,
        "candidate_columns": candidate_columns,
        "timeline_columns": timeline_columns,
        "provenance": expected_provenance,
    }
    path = root / "candidate_store.json"
    path.write_text(json.dumps(metadata), encoding="utf-8")
    return path, expected_provenance


def _column_axis_hash(root: Path, descriptors: dict[str, str]) -> str:
    files = []
    for name in sorted(descriptors):
        relative = descriptors[name].replace("\\", "/")
        path = root / relative
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        try:
            raw = path.read_bytes()
            files.append({
                "column": name, "path": relative,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "size_bytes": len(raw), "dtype": array.dtype.name,
                "shape": [int(array.size)],
            })
        finally:
            array._mmap.close()
    return _canonical_hash({"files": files})


def _numeric_axis_hash(named_arrays: list[tuple[str, np.ndarray]]) -> str:
    digest = hashlib.sha256()
    for name, values in named_arrays:
        array = np.ascontiguousarray(values)
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(array.dtype.str.encode("ascii") + b"\0")
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _write_tiny_nested_store(
    root: Path, manifest_path: Path, *, zero_candidate_patient: str | None = None,
    zero_candidate_by_view: dict[int, str] | None = None,
    record_duration_seconds: int = 100, candidates_per_record: int = 2,
) -> tuple[Path, Path, object]:
    patients = [f"p{i}" for i in range(10)]
    manifest_sha = _write_tiny_manifest(manifest_path, patients)
    manifest = load_and_validate_fold_manifest(manifest_path, manifest_sha)
    common_records = None
    outer_views = []
    expected_views = {}
    expected_audit_sha = {}
    expected_stage_artifacts = {}
    for outer_id in range(5):
        view_root = root / f"view_{outer_id}"
        view_root.mkdir()
        v2_path, base_provenance = _write_tiny_store(
            view_root, manifest_sha,
            zero_candidate_patient=(zero_candidate_by_view or {}).get(
                outer_id, zero_candidate_patient
            ),
            record_duration_seconds=record_duration_seconds,
            candidates_per_record=candidates_per_record,
            add_zero_candidate_negative_record=False,
        )
        metadata = json.loads(v2_path.read_text(encoding="utf-8"))
        xgb_axis_path = view_root / metadata["candidate_columns"]["xgb_oof_outer_fold_id"]
        xgb_axis = np.load(xgb_axis_path)
        xgb_axis[:] = outer_id
        np.save(xgb_axis_path, xgb_axis, allow_pickle=False)
        candidate_columns = {
            name: f"view_{outer_id}/{relative}"
            for name, relative in metadata["candidate_columns"].items()
        }
        timeline_columns = {
            name: f"view_{outer_id}/{relative}"
            for name, relative in metadata["timeline_columns"].items()
        }
        if common_records is None:
            common_records = metadata["records"]
            for record in common_records:
                if record["signal_path"] is not None:
                    record["signal_path"] = f"view_0/{record['signal_path']}"
        candidate_axis = _column_axis_hash(root, candidate_columns)
        timeline_axis = _column_axis_hash(root, timeline_columns)
        provenance = dict(base_provenance)
        provenance["candidate_axis_sha256"] = candidate_axis
        provenance["timeline_sha256"] = timeline_axis
        signal_content = []
        for row in common_records:
            if row["signal_path"] is not None:
                signal_file = root / row["signal_path"]
                raw = signal_file.read_bytes()
                signal_content.append({
                    "patient_id": row["patient_id"], "record_id": row["record_id"],
                    "sha256": hashlib.sha256(raw).hexdigest(), "size_bytes": len(raw),
                })
        provenance["signal_content_sha256"] = _canonical_hash(sorted(
            signal_content, key=lambda row: (row["patient_id"], row["record_id"])
        ))
        provenance["model_input_contract_sha256"] = _canonical_hash({
            "sample_rate_hz": metadata["sample_rate_hz"], "channels": metadata["channels"],
            "history_seconds": metadata["history_seconds"],
            "local_seconds": metadata["local_seconds"],
            "window_seconds": metadata["window_seconds"],
            "candidate_axis_sha256": candidate_axis, "timeline_sha256": timeline_axis,
            "records": sorted([{
                "patient_id": row["patient_id"], "record_id": row["record_id"],
                "lead_mask": row["lead_mask"], "signal_present": row["signal_path"] is not None,
            } for row in common_records], key=lambda row: (row["patient_id"], row["record_id"])),
        })
        outer = manifest.payload["outer_folds"][outer_id]
        record_by_patient = {
            patient: sorted(row["record_id"] for row in common_records
                            if row["patient_id"] == patient)
            for patient in patients
        }

        def record_hash(selected):
            return _canonical_hash(sorted(
                record for patient in selected for record in record_by_patient[patient]
            ))

        record_index = np.load(root / timeline_columns["record_index"])
        candidate_record_index = np.load(root / candidate_columns["record_index"])
        issuance = np.load(root / timeline_columns["issuance_seconds"])
        timeline_labels = np.load(root / timeline_columns["label"])
        timeline_candidate_index = np.load(root / timeline_columns["candidate_index"])
        patient_for_record = np.asarray([
            row["patient_id"] for row in common_records
        ])
        row_patients = patient_for_record[record_index]
        row_tokens = np.asarray([
            4 if patient in set(outer["held_out_patients"])
            else int(outer["inner_assignment"][patient])
            for patient in row_patients
        ], dtype=np.float32)
        upstream_score = (
            0.05 + 0.01 * outer_id + 0.005 * row_tokens
        ).astype(np.float32)
        selected = timeline_candidate_index >= 0
        upstream_score[selected] = (
            0.80 + 0.01 * outer_id + 0.005 * row_tokens[selected]
        ).astype(np.float32)
        upstream_descriptor, _ = _write_columns(
            view_root, "upstream", {"upstream_score": upstream_score}
        )
        upstream_score_column = f"view_{outer_id}/{upstream_descriptor['upstream_score']}"
        candidate_rule_config = {
            "type": "score_gte", "threshold": 0.5, "version": 1,
        }
        candidate_rule_hash = _canonical_hash(candidate_rule_config)
        inner_assignment = outer["inner_assignment"]
        held = set(outer["held_out_patients"])

        def selection_for(indices):
            patients_for_rows = [common_records[int(index)]["patient_id"] for index in indices]
            return {
                "evaluation_outer_fold_id": np.full(len(indices), outer_id, dtype=np.int8),
                "upstream_stage": np.asarray([
                    1 if patient in held else 0 for patient in patients_for_rows
                ], dtype=np.int8),
                "upstream_inner_fold_id": np.asarray([
                    -1 if patient in held else int(inner_assignment[patient])
                    for patient in patients_for_rows
                ], dtype=np.int8),
                "upstream_audit_index": np.asarray([
                    4 if patient in held else int(inner_assignment[patient])
                    for patient in patients_for_rows
                ], dtype=np.int8),
            }

        candidate_selection, _ = _write_columns(
            view_root, "candidate_selection", selection_for(candidate_record_index)
        )
        timeline_selection, _ = _write_columns(
            view_root, "timeline_selection", selection_for(record_index)
        )
        candidate_selection = {name: f"view_{outer_id}/{value}"
                               for name, value in candidate_selection.items()}
        timeline_selection = {name: f"view_{outer_id}/{value}"
                              for name, value in timeline_selection.items()}

        def stage_audit(stage: str, fold: int, fit_patients, scored_patients, token: int):
            fit_patients = list(fit_patients)
            scored_patients = list(scored_patients)
            fit_records = [f"{row['patient_id']}\0{row['record_id']}" for row in common_records
                           if row["patient_id"] in set(fit_patients)]
            scored_records = [f"{row['patient_id']}\0{row['record_id']}" for row in common_records
                              if row["patient_id"] in set(scored_patients)]
            fit_mask = np.isin(patient_for_record[record_index], fit_patients)
            scored_mask = np.isin(patient_for_record[record_index], scored_patients)
            bitmap = (upstream_score[scored_mask] >= candidate_rule_config["threshold"]).astype(np.uint8)

            def counts(mask):
                labels = timeline_labels[mask]
                return {"negative": int(np.count_nonzero(labels == 0)),
                        "positive": int(np.count_nonzero(labels == 1)),
                        "rows": int(labels.size)}

            artifact_directory = view_root / "stage_artifacts"
            artifact_directory.mkdir(exist_ok=True)
            stage_name = f"{stage}_{fold}_audit_{token}"
            model_path = artifact_directory / f"{stage_name}.model.bin"
            model_path.write_bytes(
                f"synthetic-model:{outer_id}:{stage}:{fold}:{token}".encode("utf-8")
            )
            model_relative = model_path.relative_to(root).as_posix()
            model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
            model_config_sha = hashlib.sha256(
                f"model-config:{outer_id}:{stage}:{fold}".encode()
            ).hexdigest()
            model_source_sha = hashlib.sha256(
                f"model-source:{outer_id}:{stage}:{fold}".encode()
            ).hexdigest()
            result = {
                "stage": stage, "fold": fold, "audit_index": token,
                "model_artifact_path": model_relative,
                "model_artifact_sha256": model_sha,
                "training_audit_path": "",
                "training_audit_sha256": "0" * 64,
                "model_config_sha256": model_config_sha,
                "model_source_sha256": model_source_sha,
                "fit_patients": fit_patients, "scored_patients": scored_patients,
                "fit_source_identity_sha256": _canonical_hash(sorted(fit_records)),
                "scored_source_identity_sha256": _canonical_hash(sorted(scored_records)),
                "fit_label_sha256": _numeric_axis_hash([
                    ("record_index", record_index[fit_mask]),
                    ("issuance_seconds", issuance[fit_mask]),
                    ("label", timeline_labels[fit_mask]),
                ]),
                "scored_label_sha256": _numeric_axis_hash([
                    ("record_index", record_index[scored_mask]),
                    ("issuance_seconds", issuance[scored_mask]),
                    ("label", timeline_labels[scored_mask]),
                ]),
                "fit_label_counts": counts(fit_mask),
                "scored_label_counts": counts(scored_mask),
                "upstream_score_axis_sha256": _numeric_axis_hash([
                    ("record_index", record_index[scored_mask]),
                    ("issuance_seconds", issuance[scored_mask]),
                    ("upstream_score", upstream_score[scored_mask]),
                ]),
                "candidate_rule_config_sha256": candidate_rule_hash,
                "selection_bitmap_sha256": _numeric_axis_hash([
                    ("record_index", record_index[scored_mask]),
                    ("issuance_seconds", issuance[scored_mask]),
                    ("selection_bitmap", bitmap),
                ]),
            }
            training_path = artifact_directory / f"{stage_name}.training_audit.json"
            result["training_audit_path"] = training_path.relative_to(root).as_posix()
            training_payload = {
                "schema_version": "convnext1d_stage_training_audit_v1",
                **{key: value for key, value in result.items()
                   if key not in {"training_audit_path", "training_audit_sha256"}},
            }
            training_raw = json.dumps(
                training_payload, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
            training_path.write_bytes(training_raw)
            result["training_audit_sha256"] = hashlib.sha256(training_raw).hexdigest()
            expected_stage_artifacts[f"{outer_id}:{token}"] = {
                "model_artifact_sha256": model_sha,
                "training_audit_sha256": result["training_audit_sha256"],
            }
            return result

        inner_stages = [stage_audit(
            "inner_oof", int(inner["fold"]), inner["training_patients"],
            inner["held_out_patients"], int(inner["fold"]),
        ) for inner in outer["inner_folds"]]
        audit = {
            "outer_fold_id": outer_id, "source_split": "train",
            "candidate_axis_sha256": candidate_axis, "timeline_sha256": timeline_axis,
            "training_universe_sha256": _canonical_hash(sorted(outer["training_patients"])),
            "inner_assignment_sha256": _canonical_hash(outer["inner_assignment"]),
            "inner_stages": inner_stages,
            "outer_final_stage": stage_audit(
                "outer_final", outer_id, outer["training_patients"],
                outer["held_out_patients"], 4,
            ),
        }
        outer_views.append({
            "outer_fold_id": outer_id, "candidate_columns": candidate_columns,
            "timeline_columns": timeline_columns,
            "candidate_selection_columns": candidate_selection,
            "timeline_selection_columns": timeline_selection,
            "upstream_score_column": upstream_score_column,
            "candidate_rule_config": candidate_rule_config,
            "provenance": provenance, "audit": audit,
        })
        expected_views[str(outer_id)] = provenance
        expected_audit_sha[str(outer_id)] = _canonical_hash(audit)
    payload = {
        "schema_version": "convnext1d_candidate_store_v3", "source_split": "train",
        "manifest_sha256": manifest_sha, "sample_rate_hz": 1, "channels": 8,
        "history_seconds": 30, "local_seconds": [2, 5], "window_seconds": 1.0,
        "records": common_records, "outer_views": outer_views,
        "provenance": {"fixture": "synthetic_nested_5x4"},
    }
    path = root / "candidate_store_v3.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    expected_path = root / "expected_v3.json"
    expected_path.write_text(json.dumps({
        "outer_views": expected_views,
        "outer_view_audit_sha256": expected_audit_sha,
        "stage_artifact_sha256": expected_stage_artifacts,
    }), encoding="utf-8")
    return path, expected_path, manifest


class ConvNeXt1DModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.config = ConvNeXt1DConfig(
            channels=8,
            sample_rate_hz=20,
            history_seconds=30,
            local_seconds=(2, 5),
            width=12,
            depths=(1, 1, 1),
            kernel_size=5,
            expansion=2,
            dropout=0.0,
        )

    def test_shape_and_probability_range(self):
        model = ConvNeXt1DConfirmation(self.config).eval()
        x = torch.randn(3, 8, 600)
        lead_mask = torch.ones(3, 8)
        valid_mask = torch.ones(3, 600)
        with torch.no_grad():
            sequence = model.forward_sequence(x, lead_mask, valid_mask)
            probability = model(x, lead_mask, valid_mask)
        self.assertEqual(sequence.shape, (3, 600))
        self.assertEqual(probability.shape, (3,))
        self.assertTrue(torch.all((probability >= 0) & (probability <= 1)))

    def test_future_perturbation_cannot_change_past_output(self):
        model = ConvNeXt1DConfirmation(self.config).eval()
        x = torch.randn(2, 8, 600)
        changed = x.clone()
        changed[:, :, 401:] += 1000.0 * torch.randn_like(changed[:, :, 401:])
        with torch.no_grad():
            first = model.forward_sequence(x)
            second = model.forward_sequence(changed)
        torch.testing.assert_close(first[:, :401], second[:, :401], rtol=0, atol=0)

    def test_missing_lead_mask_blocks_corrupt_channel(self):
        model = ConvNeXt1DConfirmation(self.config).eval()
        x = torch.randn(2, 8, 600)
        changed = x.clone()
        changed[:, 3, :] = 1e6
        lead_mask = torch.ones(2, 8)
        lead_mask[:, 3] = 0
        with torch.no_grad():
            first = model(x, lead_mask)
            second = model(changed, lead_mask)
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_masked_nonfinite_samples_are_zeroed_but_effective_nonfinite_is_rejected(self):
        model = ConvNeXt1DConfirmation(self.config).eval()
        baseline = torch.randn(1, 8, 600)
        lead_mask = torch.ones(1, 8)
        lead_mask[:, 3] = 0
        valid_mask = torch.ones(1, 600)
        valid_mask[:, :20] = 0
        masked = baseline.clone()
        masked[:, 3, :] = float("nan")
        masked[:, :, :20] = float("inf")
        zeroed = baseline.clone()
        zeroed[:, 3, :] = 0
        zeroed[:, :, :20] = 0
        with torch.no_grad():
            expected = model(zeroed, lead_mask, valid_mask)
            actual = model(masked, lead_mask, valid_mask)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        invalid = zeroed.clone()
        invalid[:, 0, 100] = float("nan")
        with self.assertRaisesRegex(ValueError, "effective signal"):
            model(invalid, lead_mask, valid_mask)

    def test_eval_is_deterministic(self):
        model = ConvNeXt1DConfirmation(self.config).eval()
        x = torch.randn(2, 8, 600)
        with torch.no_grad():
            first = model(x)
            second = model(x)
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_masks_must_be_finite_binary_and_nonempty_per_candidate(self):
        model = ConvNeXt1DConfirmation(self.config).eval()
        x = torch.randn(2, 8, 600)
        invalid_masks = [
            (torch.full((2, 8), float("nan")), torch.ones(2, 600)),
            (torch.full((2, 8), 0.5), torch.ones(2, 600)),
            (torch.zeros(2, 8), torch.ones(2, 600)),
            (torch.ones(2, 8), torch.zeros(2, 600)),
        ]
        for lead_mask, valid_mask in invalid_masks:
            with self.subTest(lead=lead_mask[0, 0].item(), valid=valid_mask[0, 0].item()):
                with self.assertRaises(ValueError):
                    model(x, lead_mask, valid_mask)

    def test_60_second_context_is_supported(self):
        config = ConvNeXt1DConfig(
            channels=8, sample_rate_hz=10, history_seconds=60,
            local_seconds=(2, 5), width=8, depths=(1,), kernel_size=5,
            expansion=2,
        )
        model = ConvNeXt1DConfirmation(config).eval()
        with torch.no_grad():
            output = model(torch.zeros(1, 8, 600))
        self.assertEqual(output.shape, (1,))


class CandidateSequenceTests(unittest.TestCase):
    def test_resume_evidence_accepts_only_exact_fast_checkpoint_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            packed = root / "packed"
            packed.mkdir()
            orphan = packed / "orphan_signals-001.raw"
            orphan.write_bytes(b"orphan")
            orphan_sha = hashlib.sha256(orphan.read_bytes()).hexdigest()
            shards = [
                {"shard_id": 0, "path": "packed/signals-000.raw", "sha256": "1" * 64, "size_bytes": 3200, "records": 2},
                {"shard_id": 1, "path": "packed/signals-001.raw", "sha256": "2" * 64, "size_bytes": 1600, "records": 1},
            ]
            evidence = {
                "schema_version": "packed_signal_resume_v1",
                "completed_closed_records": 2,
                "closed_shards": [dict(shards[0])],
                "orphan_path": "packed/orphan_signals-001.raw",
                "orphan_sha256": orphan_sha,
                "orphan_size_bytes": orphan.stat().st_size,
                "closed_signal_content_reverified": False,
                "reverification_method": "checkpoint_shard_sha256_plus_single_pass_edf_header_metadata_v1",
            }
            artifact = _authenticate_packed_resume_evidence(
                root, scope_mode="complete_official", snapshot={"resume": evidence},
                shards_raw=shards, record_count=3, resolved_paths=set(), tracked={},
            )
            self.assertEqual(artifact, {"packed/orphan_signals-001.raw": orphan_sha})
            for field, value in (
                ("closed_signal_content_reverified", True),
                ("reverification_method", "current_causal_edf_reader_sha256_per_record"),
            ):
                invalid = dict(evidence)
                invalid[field] = value
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "schema/scope"):
                    _authenticate_packed_resume_evidence(
                        root, scope_mode="complete_official", snapshot={"resume": invalid},
                        shards_raw=shards, record_count=3, resolved_paths=set(), tracked={},
                    )

    def test_resume_evidence_authenticates_closed_descriptors_and_orphan(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            packed = root / "packed"
            packed.mkdir()
            orphan = packed / "orphan_signals-001.raw"
            orphan.write_bytes(b"orphan-active-bytes!")
            orphan_sha = hashlib.sha256(orphan.read_bytes()).hexdigest()
            shards = [
                {
                    "shard_id": 0,
                    "path": "packed/signals-000.raw",
                    "sha256": "1" * 64,
                    "size_bytes": 3200,
                    "records": 2,
                },
                {
                    "shard_id": 1,
                    "path": "packed/signals-001.raw",
                    "sha256": "2" * 64,
                    "size_bytes": 1600,
                    "records": 1,
                },
            ]
            snapshot = {"resume": {
                "schema_version": "packed_signal_resume_v1",
                "completed_closed_records": 2,
                "closed_shards": [dict(shards[0])],
                "orphan_path": "packed/orphan_signals-001.raw",
                "orphan_sha256": orphan_sha,
                "orphan_size_bytes": orphan.stat().st_size,
                "closed_signal_content_reverified": True,
                "reverification_method": "current_causal_edf_reader_sha256_per_record",
            }}
            resolved = set()
            tracked = {}
            artifact = _authenticate_packed_resume_evidence(
                root,
                scope_mode="complete_official",
                snapshot=snapshot,
                shards_raw=shards,
                record_count=3,
                resolved_paths=resolved,
                tracked=tracked,
            )
            self.assertEqual(artifact, {"packed/orphan_signals-001.raw": orphan_sha})
            self.assertIn(orphan.resolve(), resolved)
            self.assertIn(orphan.resolve(), tracked)
            orphan.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "orphan fingerprint"):
                _authenticate_packed_resume_evidence(
                    root,
                    scope_mode="complete_official",
                    snapshot=snapshot,
                    shards_raw=shards,
                    record_count=3,
                    resolved_paths=set(),
                    tracked={},
                )

    def test_resume_evidence_allows_zero_closed_shards_and_rebuilds_from_record_zero(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            packed = root / "packed"
            packed.mkdir()
            orphan = packed / "orphan_signals-000.raw"
            orphan.write_bytes(b"")
            orphan_sha = hashlib.sha256(orphan.read_bytes()).hexdigest()
            shards = [{
                "shard_id": 0,
                "path": "packed/signals-000.raw",
                "sha256": "1" * 64,
                "size_bytes": 1600,
                "records": 1,
            }]
            snapshot = {"resume": {
                "schema_version": "packed_signal_resume_v1",
                "completed_closed_records": 0,
                "closed_shards": [],
                "orphan_path": "packed/orphan_signals-000.raw",
                "orphan_sha256": orphan_sha,
                "orphan_size_bytes": 0,
                "closed_signal_content_reverified": True,
                "reverification_method": "current_causal_edf_reader_sha256_per_record",
            }}
            artifact = _authenticate_packed_resume_evidence(
                root,
                scope_mode="complete_official",
                snapshot=snapshot,
                shards_raw=shards,
                record_count=1,
                resolved_paths=set(),
                tracked={},
            )
            self.assertEqual(artifact, {"packed/orphan_signals-000.raw": orphan_sha})

    def test_packed_signal_source_matches_arrays_boundaries_masks_and_closes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            arrays = [
                np.arange(8 * 250, dtype=np.float32).reshape(8, 250),
                np.arange(8 * 3050, dtype=np.float32).reshape(8, 3050) + 10000,
            ]
            identities = [("p0", "r0"), ("p1", "r1")]
            manifest, digest, records = _write_tiny_packed_signal_bundle(
                root, arrays, identities
            )
            source = load_packed_signal_source(
                manifest,
                expected_manifest_sha256=digest,
                record_identities=identities,
                record_durations_seconds={
                    row["record_id"]: row["duration_seconds"] for row in records
                },
                expected_record_indices={0, 1},
                max_open_mmaps=1,
                scope_mode="synthetic",
            )
            self.assertIsInstance(source, PackedSignalSource)
            view = source[("p0", "r0")]
            self.assertEqual(view.shape, (8, 250))
            self.assertFalse(view.flags.writeable)
            candidates = [
                {"patient_id": "p0", "record_id": "r0", "end_sample": 1, "label": 0},
                {"patient_id": "p0", "record_id": "r0", "end_sample": 100, "label": 1},
                {"patient_id": "p0", "record_id": "r0", "end_sample": 250, "label": 1},
                {"patient_id": "p1", "record_id": "r1", "end_sample": 3050, "label": 0},
            ]
            packed = CandidateSequenceDataset(source, candidates, 3000, channels=8)
            plain = CandidateSequenceDataset(
                dict(zip(identities, arrays)), candidates, 3000, channels=8
            )
            for index in range(len(candidates)):
                actual, expected = packed[index], plain[index]
                self.assertTrue(torch.equal(actual["signal"], expected["signal"]))
                self.assertTrue(torch.equal(actual["valid_mask"], expected["valid_mask"]))
                self.assertTrue(torch.equal(actual["lead_mask"], expected["lead_mask"]))
            self.assertLessEqual(source.open_mmap_count, 1)
            nested_source = load_packed_signal_backend(
                manifest,
                expected_manifest_sha256=digest,
                records=[{
                    "record_code": index,
                    "patient_id": patient,
                    "record_id": record,
                    "duration_seconds": arrays[index].shape[1] / 50,
                } for index, (patient, record) in enumerate(identities)],
                candidate_record_indices={0, 1},
                max_open_mmaps=1,
                scope_mode="synthetic",
            )
            nested_source.close()
            source.close()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                _ = source[("p0", "r0")]
            shard = manifest.parent / "signals-000.raw"
            renamed = shard.with_suffix(".renamed")
            shard.rename(renamed)
            renamed.unlink()

    def test_packed_signal_source_rejects_union_overlap_bounds_dtype_hash_and_limit(self):
        def fixture(root: Path):
            arrays = [
                np.zeros((8, 10), dtype=np.float32),
                np.ones((8, 12), dtype=np.float32),
            ]
            identities = [("p0", "r0"), ("p1", "r1")]
            manifest, digest, records = _write_tiny_packed_signal_bundle(
                root, arrays, identities
            )
            kwargs = {
                "expected_manifest_sha256": digest,
                "record_identities": identities,
                "record_durations_seconds": {
                    row["record_id"]: row["duration_seconds"] for row in records
                },
                "expected_record_indices": {0, 1},
                "max_open_mmaps": 1,
                "scope_mode": "synthetic",
            }
            return manifest, kwargs

        with tempfile.TemporaryDirectory() as temp:
            manifest, kwargs = fixture(Path(temp))
            with self.assertRaisesRegex(ValueError, "mmap"):
                load_packed_signal_source(manifest, **dict(kwargs, max_open_mmaps=0))
            with self.assertRaisesRegex(ValueError, "union"):
                load_packed_signal_source(
                    manifest, **dict(kwargs, expected_record_indices={0})
                )

        attacks = (
            ("byte_offset", np.asarray([0, 0], dtype="<u8"), "overlap"),
            ("byte_offset", np.asarray([0, 10_000], dtype="<u8"), "bounds"),
            ("byte_offset", np.asarray([0, 320], dtype="<i8"), "dtype"),
        )
        for column, values, message in attacks:
            with self.subTest(attack=message), tempfile.TemporaryDirectory() as temp:
                manifest, kwargs = fixture(Path(temp))
                payload = json.loads(manifest.read_text(encoding="utf-8"))
                path = manifest.parent / payload["index_columns"][column]["path"]
                np.save(path, values, allow_pickle=False)
                raw = path.read_bytes()
                payload["index_columns"][column].update({
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "size_bytes": len(raw), "dtype": values.dtype.str,
                    "shape": list(values.shape),
                })
                payload["artifacts_sha256"][payload["index_columns"][column]["path"]] = hashlib.sha256(raw).hexdigest()
                if values.dtype == np.dtype("<u8"):
                    source_path = manifest.parent / payload["source_index"]["path"]
                    source_rows = json.loads(source_path.read_text(encoding="utf-8"))
                    for index, value in enumerate(values):
                        source_rows[index]["byte_offset"] = int(value)
                    source_raw = json.dumps(
                        source_rows, sort_keys=True, separators=(",", ":")
                    ).encode("utf-8")
                    source_path.write_bytes(source_raw)
                    source_sha = hashlib.sha256(source_raw).hexdigest()
                    payload["source_index"]["sha256"] = source_sha
                    payload["artifacts_sha256"][payload["source_index"]["path"]] = source_sha
                manifest_raw = json.dumps(
                    payload, sort_keys=True, separators=(",", ":")
                ).encode("utf-8")
                manifest.write_bytes(manifest_raw)
                kwargs["expected_manifest_sha256"] = hashlib.sha256(manifest_raw).hexdigest()
                with self.assertRaisesRegex(ValueError, message):
                    load_packed_signal_source(manifest, **kwargs)

        with tempfile.TemporaryDirectory() as temp:
            manifest, kwargs = fixture(Path(temp))
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            shard = manifest.parent / payload["shards"][0]["path"]
            with shard.open("ab") as stream:
                stream.write(b"drift")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                load_packed_signal_source(manifest, **kwargs)

    def test_complete_official_packed_scope_rejects_self_consistent_partial_union(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            arrays = [
                np.zeros((8, 50), dtype=np.float32),
                np.ones((8, 100), dtype=np.float32),
            ]
            identities = [("p0", "r0"), ("p1", "r1")]
            manifest_path, _digest, records = _write_tiny_packed_signal_bundle(
                root, arrays, identities
            )
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            project_root = Path(__file__).resolve().parents[1]
            code_paths = {
                "preparer": project_root
                / "Seizure_Detection"
                / "prepare_tusz_convnext1d_nested_store.py",
                "core": project_root
                / "Seizure_Detection"
                / "optimized_pipeline"
                / "convnext1d_confirmation.py",
                "nested_loader": project_root
                / "Seizure_Detection"
                / "optimized_pipeline"
                / "convnext1d_nested_store.py",
            }
            payload["scope"] = "non_promotable_diagnostic_packed_signals_v1"
            payload["resource"]["rss_measurement"] = (
                "psutil_sampled_process_rss_10ms_official_parent_plus_two_phase"
            )
            payload["source_snapshot"] = {
                "candidate_plan_manifest_sha256": (
                    "dc99d3ae1fdf2c2955c2757f4b78f54cd30a2f5c37272fbbc5aa5ab96c2eb702"
                ),
                "columnar_schema_sha256": (
                    "5021493c578fdb702e81542be9002133de0a2ebfb4d347d7f11c82ced3fbdd81"
                ),
                "columnar_records_sha256": (
                    "7c23839eb5a4a8e544fb7b9c86837468e83233372c70918c7644d4580dc6eaf5"
                ),
                "columnar_patients_sha256": (
                    "2ca444390496af648629a1ece199d86448b7efe5ebf1ac5f3d9dca3655cb779e"
                ),
                "columnar_record_code_sha256": (
                    "03ef3c8bd63dbb2d194678e5b47d6001cae8c784349214c9dde4ba65ef1d391c"
                ),
                "record_union_count": 2,
                "smoke_prefix_records": None,
                "full_record_union_count": 2,
                "train_audit_sha256": (
                    "1e4a1062fc137953e8274cab6915eca7462db553b8945d58af943ca00a9aa1c8"
                ),
                "train_durations_sha256": (
                    "f41ea429ae61c01e499973fe7eada72af48c5e535fff50125f1701e87c89cc53"
                ),
                "edf_root": r"\\192.168.31.24\home\TUH_EEG\TUSZ\v2.0.6\edf",
                "source_split": "train",
                "code_sha256": {
                    name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for name, path in code_paths.items()
                },
            }
            raw = json.dumps(
                payload, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
            manifest_path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "complete official union provenance"):
                load_packed_signal_source(
                    manifest_path,
                    expected_manifest_sha256=hashlib.sha256(raw).hexdigest(),
                    record_identities=identities,
                    record_durations_seconds={
                        row["record_id"]: row["duration_seconds"] for row in records
                    },
                    expected_record_indices={0, 1},
                    max_open_mmaps=1,
                )

    def test_execution_source_snapshot_rejects_drift(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "source.py"
            path.write_text("before\n", encoding="utf-8")
            snapshot = snapshot_execution_sources([path])
            assert_execution_sources_unchanged(snapshot)
            path.write_text("after\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "source drift"):
                assert_execution_sources_unchanged(snapshot)

    def test_columnar_store_load_benchmark_reports_bounded_100k_timeline(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_path = root / "patient_fold_manifest.json"
            digest = _write_tiny_manifest(manifest_path, [f"p{i}" for i in range(10)])
            manifest = load_and_validate_fold_manifest(manifest_path, digest)
            store_path, expected = _write_tiny_store(
                root, digest, record_duration_seconds=10_000,
                candidates_per_record=5_000,
            )
            metadata = json.loads(store_path.read_text(encoding="utf-8"))
            self.assertNotIn("candidates", metadata)
            self.assertNotIn("timeline", metadata)
            report = benchmark_columnar_candidate_store_load(
                store_path, manifest, expected,
                max_load_rss_delta_bytes=128 * 1024 * 1024,
            )
            self.assertEqual(report["timeline_rows"], 100_000)
            self.assertEqual(report["candidate_rows"], 50_000)
            self.assertEqual(report["candidate_column_bytes"], 1_700_000)
            self.assertEqual(report["timeline_column_bytes"], 2_500_000)
            self.assertEqual(report["open_mmap_count"], 22)
            self.assertTrue(report["passed"], report)
            with load_candidate_store(store_path, manifest, expected) as store:
                plan = benchmark_formal_plan(store, manifest)
                self.assertTrue(plan["passed"], plan)
                self.assertEqual(plan["candidate_rows"], 50_000)
                self.assertEqual(plan["rss_measurement_kind"], "sampled_peak")
                rejected = benchmark_formal_plan(
                    store, manifest,
                    ResourceLimits(max_formal_plan_seconds=1e-12),
                )
                self.assertFalse(rejected["passed"])
            # The benchmark context must close column and signal handles on Windows.
            (root / metadata["timeline_columns"]["label"]).unlink()

    def test_timeline_includes_final_decision_window_and_short_record(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_path = root / "patient_fold_manifest.json"
            digest = _write_tiny_manifest(manifest_path, [f"p{i}" for i in range(10)])
            manifest = load_and_validate_fold_manifest(manifest_path, digest)
            store_path, expected = _write_tiny_store(root, digest)
            with load_candidate_store(store_path, manifest, expected) as store:
                final_slice = store.timeline.record_slices[0]
                self.assertEqual(
                    float(store.timeline.columns["issuance_seconds"][final_slice.stop - 1]),
                    100.0,
                )
            store_path, expected = _write_tiny_store(
                root, digest, candidates_per_record=100
            )
            with load_candidate_store(store_path, manifest, expected) as store:
                final = store.timeline.record_slices[3].stop - 1
                self.assertEqual(int(store.timeline.columns["label"][final]), 1)
                self.assertGreaterEqual(int(store.timeline.columns["candidate_index"][final]), 0)
            store_path, expected = _write_tiny_store(
                root, digest, record_duration_seconds=1,
                candidates_per_record=1, include_events=False,
            )
            with load_candidate_store(store_path, manifest, expected) as store:
                self.assertEqual(len(store.timeline), 10)
                self.assertTrue(all(
                    item.stop - item.start == 1 for item in store.timeline.record_slices
                ))

    def test_record_boundary_is_left_padded_without_cross_record_reads(self):
        recordings = {
            ("p1", "r1"): np.full((8, 20), 99.0, dtype=np.float32),
            ("p1", "r2"): np.arange(8 * 10, dtype=np.float32).reshape(8, 10),
        }
        candidates = [
            {"patient_id": "p1", "record_id": "r2", "end_sample": 4, "label": 1}
        ]
        dataset = CandidateSequenceDataset(
            recordings, candidates, history_samples=12, channels=8
        )
        item = dataset[0]
        self.assertEqual(tuple(item["signal"].shape), (8, 12))
        np.testing.assert_array_equal(item["signal"][:, :8].numpy(), 0.0)
        np.testing.assert_array_equal(
            item["signal"][:, 8:].numpy(), recordings[("p1", "r2")][:, :4]
        )
        np.testing.assert_array_equal(
            item["valid_mask"].numpy(), [0] * 8 + [1] * 4
        )
        self.assertFalse(np.any(item["signal"].numpy() == 99.0))

    def test_candidate_sampling_is_deterministic_and_record_bounded(self):
        labels = np.asarray([1, 0, 0, 0, 1, 0, 0, 0, 0])
        patients = np.asarray(["p1"] * 4 + ["p2"] * 5)
        records = np.asarray(["a"] * 4 + ["b"] * 5)
        a = sample_candidate_indices(
            labels, patients, records, max_negatives_per_positive=2,
            max_negatives_per_record=3, random_state=11,
        )
        b = sample_candidate_indices(
            labels, patients, records, max_negatives_per_positive=2,
            max_negatives_per_record=3, random_state=11,
        )
        np.testing.assert_array_equal(a, b)
        self.assertTrue(set(np.flatnonzero(labels == 1)).issubset(set(a)))
        for patient, record in (("p1", "a"), ("p2", "b")):
            chosen = a[(patients[a] == patient) & (records[a] == record)]
            self.assertLessEqual(int((labels[chosen] == 0).sum()), 2)

    def test_candidate_store_contract_uses_memmap_and_rejects_unsafe_or_nontrain_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_path = root / "patient_fold_manifest.json"
            digest = _write_tiny_manifest(manifest_path, [f"p{i}" for i in range(10)])
            manifest = load_and_validate_fold_manifest(manifest_path, digest)
            store_path, expected = _write_tiny_store(root, digest)
            store = load_candidate_store(store_path, manifest, expected)
            self.assertIsInstance(store, CandidateStore)
            self.assertEqual(len(store.candidates), 20)
            self.assertTrue(all(isinstance(value, np.memmap) for value in store.recordings.values()))
            item = store.dataset()[0]
            self.assertEqual(tuple(item["signal"].shape), (8, 30))
            self.assertEqual(item["record_id"], "r0")

            metadata = json.loads(store_path.read_text(encoding="utf-8"))
            metadata["source_split"] = "dev"
            store_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "train-only"):
                load_candidate_store(store_path, manifest, expected)
            metadata["source_split"] = "train"
            metadata["records"][0]["signal_path"] = "../escape.npy"
            store_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "path"):
                load_candidate_store(store_path, manifest, expected)
            store.close()

    def test_candidate_store_rejects_column_corruption_and_nonfinite_signal(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_path = root / "patient_fold_manifest.json"
            digest = _write_tiny_manifest(manifest_path, [f"p{i}" for i in range(10)])
            manifest = load_and_validate_fold_manifest(manifest_path, digest)
            store_path, expected = _write_tiny_store(root, digest)
            metadata = json.loads(store_path.read_text(encoding="utf-8"))
            end_path = root / metadata["candidate_columns"]["end_sample"]
            values = np.load(end_path)
            values[0] = 101
            np.save(end_path, values, allow_pickle=False)
            _refresh_column_provenance(store_path, expected)
            with self.assertRaisesRegex(ValueError, "end_sample"):
                load_candidate_store(store_path, manifest, expected)
            store_path, expected = _write_tiny_store(root, digest)
            signal = np.load(root / "r0.npy")
            signal[0, 0] = np.nan
            np.save(root / "r0.npy", signal)
            with self.assertRaisesRegex(ValueError, "signal content SHA-256|finite"):
                load_candidate_store(store_path, manifest, expected)

    def test_store_rejects_external_provenance_mismatch_wrong_xgb_fold_and_truncated_timeline(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_path = root / "patient_fold_manifest.json"
            digest = _write_tiny_manifest(manifest_path, [f"p{i}" for i in range(10)])
            manifest = load_and_validate_fold_manifest(manifest_path, digest)
            store_path, expected = _write_tiny_store(root, digest)
            mismatched = dict(expected)
            mismatched["dataset_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "external provenance"):
                load_candidate_store(store_path, manifest, mismatched)

            metadata = json.loads(store_path.read_text(encoding="utf-8"))
            fold_path = root / metadata["candidate_columns"]["xgb_oof_outer_fold_id"]
            folds = np.load(fold_path)
            folds[0] = 1
            np.save(fold_path, folds, allow_pickle=False)
            _refresh_column_provenance(store_path, expected)
            with self.assertRaisesRegex(ValueError, "outer fold"):
                load_candidate_store(store_path, manifest, expected)

            store_path, expected = _write_tiny_store(root, digest)
            metadata = json.loads(store_path.read_text(encoding="utf-8"))
            metadata["records"][0]["events"][0]["end_seconds"] += 1.0
            store_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "event truth SHA-256"):
                load_candidate_store(store_path, manifest, expected)

            store_path, expected = _write_tiny_store(root, digest)
            signal = np.load(root / "r0.npy")
            signal[0, 0] += 1.0
            np.save(root / "r0.npy", signal)
            with self.assertRaisesRegex(ValueError, "signal content SHA-256"):
                load_candidate_store(store_path, manifest, expected)

            store_path, expected = _write_tiny_store(root, digest)
            metadata = json.loads(store_path.read_text(encoding="utf-8"))
            artifact_path = root / metadata["candidate_columns"]["artifact_probability"]
            artifact = np.load(artifact_path)
            artifact[0] = 0.1
            np.save(artifact_path, artifact, allow_pickle=False)
            with self.assertRaisesRegex(ValueError, "candidate axis SHA-256"):
                load_candidate_store(store_path, manifest, expected)

            store_path, expected = _write_tiny_store(root, digest)
            metadata = json.loads(store_path.read_text(encoding="utf-8"))
            artifact_path = root / metadata["timeline_columns"]["artifact_probability"]
            artifact = np.load(artifact_path)
            artifact[0] = 0.1
            np.save(artifact_path, artifact, allow_pickle=False)
            with self.assertRaisesRegex(ValueError, "timeline SHA-256"):
                load_candidate_store(store_path, manifest, expected)

            store_path, expected = _write_tiny_store(root, digest)
            metadata = json.loads(store_path.read_text(encoding="utf-8"))
            metadata["records"][0]["lead_mask"][0] = 0
            store_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "model input contract SHA-256"):
                load_candidate_store(store_path, manifest, expected)

            store_path, expected = _write_tiny_store(root, digest)
            metadata = json.loads(store_path.read_text(encoding="utf-8"))
            metadata["history_seconds"] = 31
            store_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "model input contract SHA-256"):
                load_candidate_store(store_path, manifest, expected)

            store_path, expected = _write_tiny_store(root, digest)
            with self.assertRaisesRegex(ValueError, "mmap.*limit|limit.*mmap"):
                load_candidate_store(store_path, manifest, expected, max_open_mmaps=0)
            (root / "r0.npy").unlink()
            self.assertFalse((root / "r0.npy").exists())

            store_path, expected = _write_tiny_store(root, digest)
            metadata = json.loads(store_path.read_text(encoding="utf-8"))
            timeline_path = root / metadata["timeline_columns"]["issuance_seconds"]
            issuance = np.load(timeline_path)[:-1]
            np.save(timeline_path, issuance, allow_pickle=False)
            with self.assertRaisesRegex(ValueError, "timeline SHA-256|length"):
                load_candidate_store(store_path, manifest, expected)

            store_path, expected = _write_tiny_store(root, digest)
            metadata = json.loads(store_path.read_text(encoding="utf-8"))
            timeline_path = root / metadata["timeline_columns"]["issuance_seconds"]
            issuance = np.load(timeline_path)
            issuance[0] = 2.0
            np.save(timeline_path, issuance, allow_pickle=False)
            _refresh_column_provenance(store_path, expected)
            with self.assertRaisesRegex(ValueError, "first issuance|contiguous"):
                load_candidate_store(store_path, manifest, expected)

    def test_columnar_v2_rejects_v1_dtype_and_mapping_and_closes_on_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_path = root / "patient_fold_manifest.json"
            digest = _write_tiny_manifest(manifest_path, [f"p{i}" for i in range(10)])
            manifest = load_and_validate_fold_manifest(manifest_path, digest)
            store_path, expected = _write_tiny_store(root, digest)
            metadata = json.loads(store_path.read_text(encoding="utf-8"))
            metadata["schema_version"] = "convnext1d_candidate_store_v1"
            store_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "only columnar v2"):
                load_candidate_store(store_path, manifest, expected)

            store_path, expected = _write_tiny_store(root, digest)
            metadata = json.loads(store_path.read_text(encoding="utf-8"))
            label_path = root / metadata["candidate_columns"]["label"]
            np.save(label_path, np.load(label_path).astype(np.int16), allow_pickle=False)
            with self.assertRaisesRegex(ValueError, "dtype"):
                load_candidate_store(store_path, manifest, expected)
            # artifact_probability is opened earlier alphabetically; failure must close it.
            artifact_path = root / metadata["candidate_columns"]["artifact_probability"]
            artifact_path.unlink()

            store_path, expected = _write_tiny_store(root, digest)
            metadata = json.loads(store_path.read_text(encoding="utf-8"))
            mapping_path = root / metadata["timeline_columns"]["candidate_index"]
            mapping = np.load(mapping_path)
            mapping[28] = 1
            np.save(mapping_path, mapping, allow_pickle=False)
            _refresh_column_provenance(store_path, expected)
            with self.assertRaisesRegex(ValueError, "mapping|reciprocal"):
                load_candidate_store(store_path, manifest, expected)

    def test_signal_contract_rejects_alias_nonfloat32_and_fractional_sample_count(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_path = root / "patient_fold_manifest.json"
            digest = _write_tiny_manifest(manifest_path, [f"p{i}" for i in range(10)])
            manifest = load_and_validate_fold_manifest(manifest_path, digest)
            store_path, expected = _write_tiny_store(root, digest)
            metadata = json.loads(store_path.read_text(encoding="utf-8"))
            metadata["records"][1]["signal_path"] = metadata["records"][0]["signal_path"]
            store_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "shared|multiple records"):
                load_candidate_store(store_path, manifest, expected)

            store_path, expected = _write_tiny_store(root, digest)
            metadata = json.loads(store_path.read_text(encoding="utf-8"))
            signal_path = root / metadata["records"][0]["signal_path"]
            np.save(signal_path, np.load(signal_path).astype(np.float64), allow_pickle=False)
            signal_rows = []
            for row in metadata["records"]:
                if row["signal_path"] is not None:
                    raw = (root / row["signal_path"]).read_bytes()
                    signal_rows.append({
                        "patient_id": row["patient_id"], "record_id": row["record_id"],
                        "sha256": hashlib.sha256(raw).hexdigest(), "size_bytes": len(raw),
                    })
            expected["signal_content_sha256"] = _canonical_hash(sorted(
                signal_rows, key=lambda row: (row["patient_id"], row["record_id"])
            ))
            metadata["provenance"] = dict(expected)
            store_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "float32"):
                load_candidate_store(store_path, manifest, expected)

            store_path, expected = _write_tiny_store(root, digest)
            metadata = json.loads(store_path.read_text(encoding="utf-8"))
            metadata["records"][0]["duration_seconds"] = 99.5
            store_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "integer"):
                load_candidate_store(store_path, manifest, expected)

    def test_runner_summary_write_atomically_replaces_existing_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "summary.json"
            output.write_text("old", encoding="utf-8")
            atomic_write_text(output, '{"status":"complete"}\n')
            self.assertEqual(output.read_text(encoding="utf-8"), '{"status":"complete"}\n')
            self.assertEqual(
                [path for path in output.parent.iterdir() if path.name != output.name], []
            )

class ValidationContractTests(unittest.TestCase):
    def test_v3_outer_view_audit_rejects_fit_scored_and_inner_leakage(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store_path, _expected, manifest = _write_tiny_nested_store(
                root, root / "patient_fold_manifest.json"
            )
            store_payload = json.loads(store_path.read_text(encoding="utf-8"))
            raw = store_payload["outer_views"][0]["audit"]
            validated = validate_nested_view_audit(
                raw, manifest.payload, raw["candidate_axis_sha256"],
                raw["timeline_sha256"],
                candidate_rule_config=store_payload["outer_views"][0]["candidate_rule_config"],
            )
            self.assertIsInstance(validated, NestedViewAudit)
            leaked = json.loads(json.dumps(raw))
            leaked["outer_final_stage"]["fit_patients"].append(
                manifest.payload["outer_folds"][0]["held_out_patients"][0]
            )
            with self.assertRaisesRegex(ValueError, "leakage|universe"):
                validate_nested_view_audit(
                    leaked, manifest.payload, raw["candidate_axis_sha256"],
                    raw["timeline_sha256"],
                )
            wrong_inner = json.loads(json.dumps(raw))
            wrong_inner["inner_stages"][0]["scored_patients"] = (
                manifest.payload["outer_folds"][0]["held_out_patients"]
            )
            with self.assertRaisesRegex(ValueError, "leakage|universe"):
                validate_nested_view_audit(
                    wrong_inner, manifest.payload, raw["candidate_axis_sha256"],
                    raw["timeline_sha256"],
                )

    def test_duration_below_window_zero_timeline_records_remain_in_fold_and_pooled_metrics(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_path = root / "patient_fold_manifest.json"
            digest = _write_tiny_manifest(manifest_path, [f"p{i}" for i in range(10)])
            manifest = load_and_validate_fold_manifest(manifest_path, digest)
            store_path, expected = _write_tiny_store(
                root, digest, sample_rate_hz=2, add_short_records=True
            )
            with load_candidate_store(store_path, manifest, expected) as store:
                def predict(_train, held, _context):
                    return np.where(store.labels[np.asarray(held)] == 1, 0.9, 0.1)
                result = run_formal_nested_oof(
                    store=store, manifest=manifest,
                    config=FormalEvaluationConfig(
                        epochs=1, batch_size=2,
                        alarm_config=AlarmConfig(
                            vote_window=1, votes_required=1, min_alarm_seconds=0.0,
                            merge_gap_seconds=0.0, refractory_seconds=0.0,
                        ),
                    ),
                    resource_report={
                        "passed": True, "training_step_completed": True,
                        "rss_measurement_kind": "sampled_peak",
                        "open_mmap_count": store.open_mmap_count,
                    },
                    fit_predict=predict,
                )
            outer0 = next(row for row in result["outer_folds"] if row["outer_fold_id"] == 0)
            self.assertEqual(outer0["event_metrics"]["events"], 3)
            self.assertEqual(outer0["event_metrics"]["detected_events"], 2)
            self.assertAlmostEqual(outer0["event_metrics"]["event_sensitivity"], 2 / 3)
            self.assertGreater(outer0["event_metrics"]["nonseizure_hours"], 0.0)
            self.assertEqual(result["pooled_oof"]["event_metrics"]["events"], 11)
            self.assertEqual(result["pooled_oof"]["event_metrics"]["detected_events"], 10)

    def _official_evidence(self):
        manifest_path = (
            Path(__file__).resolve().parents[1]
            / "results/optimized/tusz_v2_0_6_nested_oof_calibrated_kofw_v16_seed42"
            / "patient_fold_manifest.json"
        )
        manifest = load_and_validate_fold_manifest(manifest_path)
        protocol = {
            "event_merge_semantics": "overlap_only",
            "alarm_config_id": "frozen_alarm_config_v1",
            "event_truth_id": "frozen_train_events_v1",
        }
        return {
            "evidence_scope": "official_train_only_nested_oof",
            "source_provenance": {
                "source_split": "train",
                "manifest_sha256": FROZEN_FOLD_MANIFEST_SHA256,
            },
            "validated_manifest": manifest,
            "expected_patient_ids": sorted(manifest.payload["outer_assignment"]),
            "outer_folds": [
                {
                    "outer_fold_id": int(outer["fold"]),
                    "inner_folds_completed": 4,
                    "held_out_patient_ids": list(outer["held_out_patients"]),
                    "threshold_frozen": True,
                    "threshold_manifest_sha256": FROZEN_FOLD_MANIFEST_SHA256,
                    "resource_passed": True,
                    "protocol": protocol,
                }
                for outer in manifest.payload["outer_folds"]
            ],
        }

    def test_acceptance_requires_official_nested_oof_and_enforces_targets(self):
        pending = assess_acceptance(
            baseline_event_sensitivity=0.9,
            baseline_false_alarms_per_hour=1.0,
            candidate_event_sensitivity=0.91,
            candidate_false_alarms_per_hour=0.7,
            evidence_bundle={"evidence_scope": "synthetic_only"},
        )
        self.assertEqual(pending["decision"], "controlled_reject")
        accepted = assess_acceptance(
            baseline_event_sensitivity=0.9,
            baseline_false_alarms_per_hour=1.0,
            candidate_event_sensitivity=0.9,
            candidate_false_alarms_per_hour=0.8,
            evidence_bundle=self._official_evidence(),
        )
        self.assertEqual(accepted["decision"], "controlled_reject")
        self.assertIn("acceptance is disabled", accepted["reason"])
        rejected = assess_acceptance(
            baseline_event_sensitivity=0.9,
            baseline_false_alarms_per_hour=1.0,
            candidate_event_sensitivity=0.89,
            candidate_false_alarms_per_hour=0.81,
            evidence_bundle=self._official_evidence(),
        )
        self.assertEqual(rejected["decision"], "controlled_reject")
        bypass = self._official_evidence()
        bypass["outer_folds"][2]["resource_passed"] = False
        rejected = assess_acceptance(
            baseline_event_sensitivity=0.9,
            baseline_false_alarms_per_hour=1.0,
            candidate_event_sensitivity=0.91,
            candidate_false_alarms_per_hour=0.7,
            evidence_bundle=bypass,
        )
        self.assertEqual(rejected["decision"], "controlled_reject")

    def test_validated_manifest_drives_formal_fold_indices_and_patient_universe(self):
        manifest_path = (
            Path(__file__).resolve().parents[1]
            / "results/optimized/tusz_v2_0_6_nested_oof_calibrated_kofw_v16_seed42"
            / "patient_fold_manifest.json"
        )
        manifest = load_and_validate_fold_manifest(manifest_path)
        with self.assertRaisesRegex(ValueError, "fingerprint|SHA-256"):
            load_and_validate_fold_manifest(manifest_path, "0" * 64)
        patients = np.asarray(sorted(manifest.payload["outer_assignment"]))
        records = np.asarray([f"record_{i}" for i in range(patients.size)])
        provenance = SourceProvenance(
            source_split="train", manifest_sha256=manifest.sha256
        )
        folds = fold_indices_from_manifest(manifest, patients, records, provenance)
        self.assertEqual(len(folds), 20)
        self.assertEqual(
            {(fold.outer_fold_id, fold.inner_fold_id) for fold in folds},
            {(outer, inner) for outer in range(5) for inner in range(4)},
        )
        with self.assertRaisesRegex(ValueError, "patient universe"):
            fold_indices_from_manifest(
                manifest, patients[:-1], records[:-1], provenance
            )
        mutated = load_and_validate_fold_manifest(manifest_path)
        mutated.payload["outer_folds_count"] = 4
        with self.assertRaisesRegex(ValueError, "modified after validation"):
            fold_indices_from_manifest(mutated, patients, records, provenance)

    def test_fold_manifest_rejects_missing_or_retired_assignment_rule(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "patient_fold_manifest.json"
            _write_tiny_manifest(path, [f"p{i}" for i in range(10)])
            payload = json.loads(path.read_text(encoding="utf-8"))
            for retired in (None, "current_fold_local_totals_lexicographic_v1"):
                candidate = dict(payload)
                if retired is None:
                    candidate.pop("assignment_rule")
                else:
                    candidate["assignment_rule"] = retired
                raw = json.dumps(candidate, sort_keys=True).encode("utf-8")
                path.write_bytes(raw)
                with self.assertRaisesRegex(ValueError, "schema|assignment rule"):
                    load_and_validate_fold_manifest(
                        path, hashlib.sha256(raw).hexdigest()
                    )

    def test_train_only_nested_folds_isolate_patients_and_records(self):
        patients = np.repeat([f"p{i}" for i in range(8)], 2)
        records = np.asarray([f"r{i}_{j}" for i in range(8) for j in range(2)])
        folds = build_nested_oof_folds(
            patients, records, source_split="train", outer_splits=4,
            inner_splits=3, random_state=3,
        )
        self.assertEqual(len(folds), 12)
        self.assertEqual(
            {(fold.outer_fold_id, fold.inner_fold_id) for fold in folds},
            {(outer, inner) for outer in range(4) for inner in range(3)},
        )
        for fold in folds:
            outer_train = set(patients[fold.outer_train])
            outer_test = set(patients[fold.outer_test])
            inner_train = set(patients[fold.inner_train])
            inner_validation = set(patients[fold.inner_validation])
            self.assertFalse(outer_train & outer_test)
            self.assertFalse(inner_train & inner_validation)
            self.assertTrue(inner_train | inner_validation <= outer_train)
            self.assertFalse(set(records[fold.outer_train]) & set(records[fold.outer_test]))
        with self.assertRaisesRegex(ValueError, "train-only"):
            validate_train_only_source("dev")

    def test_threshold_is_frozen_and_validation_provenance_is_retained(self):
        manifest_path = (
            Path(__file__).resolve().parents[1]
            / "results/optimized/tusz_v2_0_6_nested_oof_calibrated_kofw_v16_seed42"
            / "patient_fold_manifest.json"
        )
        manifest = load_and_validate_fold_manifest(manifest_path)
        outer = manifest.payload["outer_folds"][2]
        patients = np.asarray(outer["training_patients"])
        labels = np.arange(patients.size) % 2
        probabilities = np.linspace(0.01, 0.99, patients.size)
        inner_fold_ids = np.asarray(
            [outer["inner_assignment"][patient] for patient in patients]
        )
        threshold = FrozenThreshold.fit(
            probabilities=probabilities,
            labels=labels,
            validation_patient_ids=patients,
            inner_oof_patient_ids=patients,
            inner_fold_ids=inner_fold_ids,
            outer_train_patient_ids=patients,
            outer_fold_id=2,
            manifest_sha256=FROZEN_FOLD_MANIFEST_SHA256,
            validated_manifest=manifest,
            objective="youden",
        )
        self.assertGreaterEqual(threshold.value, 0.0)
        self.assertLessEqual(threshold.value, 1.0)
        self.assertEqual(len(threshold.inner_oof_patient_hashes), patients.size)
        with self.assertRaises(Exception):
            threshold.value = 0.1

    def test_unified_result_schema_has_required_event_and_duration_metrics(self):
        kwargs = dict(
            model_name="convnext1d_confirmation", fold_id=0,
            event_sensitivity=0.9, false_alarms_per_hour=0.2,
            duty_cycle=0.01, latency_seconds=3.0,
            window_metrics={"auroc": 0.8},
            patient_metrics=[{"patient_id": "p1", "event_sensitivity": 1.0}],
            duration_metrics={
                "le_10s": {"events": 2, "sensitivity": 0.5},
                "10_30s": {"events": 2, "sensitivity": 1.0},
                "30_60s": {"events": 1, "sensitivity": 1.0},
                "gt_60s": {"events": 1, "sensitivity": 1.0},
            },
            threshold=0.5,
            manifest_sha256=FROZEN_FOLD_MANIFEST_SHA256,
            event_merge_semantics="overlap_only",
            alarm_config={
                "seizure_threshold": 0.5,
                "artifact_suppression": 0.75,
                "seizure_override_threshold": 0.9,
                "vote_window": 3,
                "votes_required": 2,
                "min_alarm_seconds": 2.0,
                "merge_gap_seconds": 5.0,
                "refractory_seconds": 30.0,
            },
            resource_report={"passed": True, "parameters": 1000},
            acceptance={"decision": "controlled_reject", "reason": "test"},
        )
        result = make_comparison_result(**kwargs)
        self.assertEqual(result["schema_version"], "candidate_confirmation_comparison_v1")
        self.assertEqual(
            set(result["duration_strata"]), {"le_10s", "10_30s", "30_60s", "gt_60s"}
        )
        self.assertIn("false_alarms_per_hour", result["event_metrics"])
        self.assertIn("latency_seconds", result["event_metrics"])
        invalid_duration = dict(kwargs)
        invalid_duration["duration_metrics"] = {
            key: dict(value) for key, value in kwargs["duration_metrics"].items()
        }
        invalid_duration["duration_metrics"]["le_10s"]["events"] = -0.5
        with self.assertRaisesRegex(ValueError, "integer"):
            make_comparison_result(**invalid_duration)
        invalid_alarm = dict(kwargs)
        invalid_alarm["alarm_config"] = dict(kwargs["alarm_config"])
        invalid_alarm["alarm_config"]["seizure_threshold"] = 2.0
        with self.assertRaises(ValueError):
            make_comparison_result(**invalid_alarm)
        invalid_accept = dict(kwargs)
        invalid_accept["resource_report"] = {"passed": False}
        invalid_accept["acceptance"] = {"decision": "accept", "reason": "crafted"}
        with self.assertRaisesRegex(ValueError, "resource|formal evaluator"):
            make_comparison_result(**invalid_accept)

    def test_resource_gate_measures_parameters_activation_and_throughput(self):
        config = ConvNeXt1DConfig(
            channels=8, sample_rate_hz=10, history_seconds=30,
            local_seconds=(2, 5), width=8, depths=(1, 1),
            kernel_size=5, expansion=2,
        )
        model = ConvNeXt1DConfirmation(config).eval()
        report = benchmark_candidate_model(
            model, batch_size=2, iterations=2, warmup=1,
            limits=ResourceLimits(
                max_parameters=100_000,
                max_activation_tensor_volume_bytes=64 * 1024 * 1024,
                min_candidates_per_second=0.01,
            ),
        )
        self.assertTrue(report["passed"])
        self.assertLess(report["parameters"], 100_000)
        self.assertGreater(report["candidates_per_second"], 0)
        self.assertGreater(report["hook_tensor_volume_upper_bound_bytes"], 0)
        self.assertEqual(report["rss_measurement_kind"], "before_after_not_peak")
        failed = benchmark_candidate_model(
            model, batch_size=1, iterations=1, warmup=0,
            limits=ResourceLimits(
                max_parameters=1,
                max_activation_tensor_volume_bytes=64 * 1024 * 1024,
                min_candidates_per_second=0.0,
            ),
        )
        self.assertFalse(failed["passed"])

    def test_training_resource_gate_executes_real_dataloader_adamw_step(self):
        recordings = {("p0", "r0"): np.zeros((8, 40), dtype=np.float32)}
        candidates = [
            {"patient_id": "p0", "record_id": "r0", "end_sample": 30, "label": 0},
            {"patient_id": "p0", "record_id": "r0", "end_sample": 31, "label": 1},
        ]
        dataset = CandidateSequenceDataset(recordings, candidates, 30, channels=8)
        model = ConvNeXt1DConfirmation(ConvNeXt1DConfig(
            channels=8, sample_rate_hz=1, history_seconds=30, width=4,
            depths=(1,), kernel_size=3, expansion=2,
        ))
        report = benchmark_training_step(
            model, dataset, batch_size=2,
            limits=ResourceLimits(max_parameters=100_000,
                                  max_activation_tensor_volume_bytes=64 * 1024 * 1024,
                                  min_candidates_per_second=0.0),
        )
        self.assertTrue(report["passed"])
        self.assertTrue(report["training_step_completed"])
        self.assertEqual(report["optimizer"], "AdamW")
        self.assertEqual(report["data_access"], "DataLoader_candidate_slice")
        self.assertEqual(report["rss_measurement_kind"], "sampled_peak")
        self.assertEqual(report["open_mmap_count"], 0)

    def test_formal_5x4_orchestration_has_complete_inner_oof_and_scores_outer_once(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_path = root / "patient_fold_manifest.json"
            digest = _write_tiny_manifest(manifest_path, [f"p{i}" for i in range(10)])
            manifest = load_and_validate_fold_manifest(manifest_path, digest)
            store_path, expected = _write_tiny_store(root, digest)
            store = load_candidate_store(store_path, manifest, expected)
            calls = []

            def deterministic_fit_predict(train_indices, predict_indices, context):
                self.assertFalse(train_indices.flags.writeable)
                self.assertFalse(predict_indices.flags.writeable)
                calls.append((context["stage"], context["outer_fold_id"],
                              context.get("inner_fold_id"), tuple(predict_indices)))
                labels = store.labels[np.asarray(predict_indices)]
                return np.where(labels == 1, 0.9, 0.1)

            result = run_formal_nested_oof(
                store=store,
                manifest=manifest,
                config=FormalEvaluationConfig(epochs=1, batch_size=2, seed=7),
                resource_report={"passed": True, "training_step_completed": True,
                                 "rss_measurement_kind": "sampled_peak",
                                 "open_mmap_count": store.open_mmap_count},
                fit_predict=deterministic_fit_predict,
                output_dir=root / "formal_evidence",
            )
            self.assertEqual(len(result["outer_folds"]), 5)
            self.assertEqual(sum(row["inner_folds_completed"] for row in result["outer_folds"]), 20)
            self.assertTrue(all(row["inner_oof_rows"] == row["outer_train_rows"]
                                for row in result["outer_folds"]))
            held_calls = [call for call in calls if call[0] == "outer_held"]
            self.assertEqual(len(held_calls), 5)
            scored = [index for call in held_calls for index in call[3]]
            self.assertEqual(sorted(scored), list(range(len(store.candidates))))
            for row in result["outer_folds"]:
                self.assertFalse(set(row["threshold_patient_ids"]) & set(row["held_out_patient_ids"]))
                self.assertEqual(set(row["duration_strata"]),
                                 {"le_10s", "10_30s", "30_60s", "gt_60s"})
            self.assertEqual(result["acceptance"]["decision"], "controlled_reject")
            self.assertEqual(result["evidence_scope"], "synthetic_or_unreviewed_formal_oof")
            self.assertEqual(result["schema_version"], "formal_candidate_confirmation_oof_v2")
            self.assertEqual(result["pooled_oof"]["threshold_policy"], "per_outer_frozen")
            self.assertEqual(result["pooled_oof"]["event_metrics"]["events"], 10)
            for key in ("true_positives", "true_negatives", "false_positives", "false_negatives"):
                self.assertEqual(
                    result["pooled_oof"]["window_metrics"][key],
                    sum(row["window_metrics"][key] for row in result["outer_folds"]),
                )
            self.assertEqual(len(list((root / "formal_evidence").glob("*_predictions.npz"))), 5)
            self.assertEqual(len(list((root / "formal_evidence").glob("*_provenance.json"))), 5)
            run_manifest = json.loads(
                (root / "formal_evidence" / "run_manifest.json").read_text(encoding="utf-8")
            )
            self.assertIn("formal_result.json", run_manifest["files_sha256"])
            formal_result = json.loads(
                (root / "formal_evidence" / "formal_result.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                formal_result["outer_folds"],
                json.loads(json.dumps(result["outer_folds"])),
            )
            for relative, digest_value in run_manifest["files_sha256"].items():
                self.assertEqual(
                    hashlib.sha256((root / "formal_evidence" / relative).read_bytes()).hexdigest(),
                    digest_value,
                )
            store.close()

    def test_zero_candidate_patient_and_positive_negative_records_remain_in_outer_metrics(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_path = root / "patient_fold_manifest.json"
            digest = _write_tiny_manifest(manifest_path, [f"p{i}" for i in range(10)])
            manifest = load_and_validate_fold_manifest(manifest_path, digest)
            store_path, expected = _write_tiny_store(
                root, digest, zero_candidate_patient="p0"
            )
            store = load_candidate_store(store_path, manifest, expected)
            self.assertEqual(store.open_mmap_count, 12 + len(store.recordings))
            self.assertNotIn(("p0", "r0"), store.recordings)
            self.assertNotIn(("p0", "r0_negative"), store.recordings)

            def deterministic_fit_predict(_train, predict, _context):
                return np.where(store.labels[np.asarray(predict)] == 1, 0.9, 0.1)

            result = run_formal_nested_oof(
                store=store, manifest=manifest,
                config=FormalEvaluationConfig(
                    epochs=1, batch_size=2,
                    alarm_config=AlarmConfig(
                        vote_window=1, votes_required=1, min_alarm_seconds=0.0,
                        merge_gap_seconds=0.0, refractory_seconds=0.0,
                    ),
                ),
                resource_report={"passed": True, "training_step_completed": True,
                                 "rss_measurement_kind": "sampled_peak",
                                 "open_mmap_count": store.open_mmap_count},
                fit_predict=deterministic_fit_predict,
            )
            fold0 = result["outer_folds"][0]
            self.assertEqual(fold0["held_out_patient_ids"], ["p0", "p5"])
            self.assertEqual(fold0["outer_held_rows"], 2)
            self.assertEqual(fold0["event_metrics"]["events"], 2)
            self.assertEqual(fold0["event_metrics"]["detected_events"], 1)
            self.assertAlmostEqual(fold0["event_metrics"]["event_sensitivity"], 0.5)
            self.assertAlmostEqual(
                fold0["event_metrics"]["nonseizure_hours"], 272.0 / 3600.0
            )
            self.assertEqual(fold0["event_metrics"]["false_alarms_per_hour"], 0.0)
            self.assertEqual(fold0["event_metrics"]["alarm_duty_cycle"], 0.0)
            self.assertIn("p0", result["outer_folds"][1]["threshold_patient_ids"])
            store.close()

    def test_atomic_formal_publish_rejects_existing_target_and_failure_can_rerun(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_path = root / "patient_fold_manifest.json"
            digest = _write_tiny_manifest(manifest_path, [f"p{i}" for i in range(10)])
            manifest = load_and_validate_fold_manifest(manifest_path, digest)
            store_path, expected = _write_tiny_store(root, digest)
            store = load_candidate_store(store_path, manifest, expected)
            target = root / "atomic_result"
            target.mkdir()
            with self.assertRaisesRegex(FileExistsError, "must not exist"):
                run_formal_nested_oof(
                    store=store, manifest=manifest,
                    config=FormalEvaluationConfig(epochs=1, batch_size=2),
                    resource_report={"passed": True, "training_step_completed": True,
                                     "rss_measurement_kind": "sampled_peak",
                                     "open_mmap_count": store.open_mmap_count},
                    fit_predict=lambda *_args: np.empty(0), output_dir=target,
                )
            target.rmdir()

            def fail_once(_train, _predict, _context):
                raise RuntimeError("injected training failure")

            with self.assertRaisesRegex(RuntimeError, "injected"):
                run_formal_nested_oof(
                    store=store, manifest=manifest,
                    config=FormalEvaluationConfig(epochs=1, batch_size=2),
                    resource_report={"passed": True, "training_step_completed": True,
                                     "rss_measurement_kind": "sampled_peak",
                                     "open_mmap_count": store.open_mmap_count},
                    fit_predict=fail_once, output_dir=target,
                )
            self.assertFalse(target.exists())
            failed_staging = list(root.glob("atomic_result.staging-*"))
            self.assertTrue(any((path / "FAILED.json").exists() for path in failed_staging))

            def deterministic(_train, predict, _context):
                return np.where(store.labels[np.asarray(predict)] == 1, 0.9, 0.1)

            result = run_formal_nested_oof(
                store=store, manifest=manifest,
                config=FormalEvaluationConfig(epochs=1, batch_size=2),
                resource_report={"passed": True, "training_step_completed": True,
                                 "rss_measurement_kind": "sampled_peak",
                                 "open_mmap_count": store.open_mmap_count},
                fit_predict=deterministic, output_dir=target,
            )
            self.assertTrue(target.is_dir())
            self.assertTrue((target / "run_manifest.json").is_file())
            self.assertEqual(result["publication"]["status"], "published_atomically")
            store.close()

    def test_formal_evaluator_stops_before_folds_when_resource_gate_fails(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_path = root / "patient_fold_manifest.json"
            digest = _write_tiny_manifest(manifest_path, [f"p{i}" for i in range(10)])
            manifest = load_and_validate_fold_manifest(manifest_path, digest)
            store_path, expected = _write_tiny_store(root, digest)
            store = load_candidate_store(store_path, manifest, expected)
            calls = []
            with self.assertRaisesRegex(RuntimeError, "resource gate"):
                run_formal_nested_oof(
                    store=store, manifest=manifest,
                    config=FormalEvaluationConfig(epochs=1, batch_size=2),
                    resource_report={"passed": False, "training_step_completed": True},
                    fit_predict=lambda *args: calls.append(args),
                )
            self.assertEqual(calls, [])
            for report in (
                {"passed": True, "training_step_completed": True,
                 "rss_measurement_kind": "unavailable_fail_closed",
                 "open_mmap_count": store.open_mmap_count},
                {"passed": True, "training_step_completed": True,
                 "rss_measurement_kind": "sampled_peak",
                 "open_mmap_count": store.open_mmap_count + 1},
            ):
                with self.subTest(report=report):
                    with self.assertRaisesRegex(RuntimeError, "resource gate"):
                        run_formal_nested_oof(
                            store=store, manifest=manifest,
                            config=FormalEvaluationConfig(epochs=1, batch_size=2),
                            resource_report=report,
                            fit_predict=lambda *args: calls.append(args),
                        )
            self.assertEqual(calls, [])
            with self.assertRaisesRegex(RuntimeError, "planning resource gate"):
                run_formal_nested_oof(
                    store=store, manifest=manifest,
                    config=FormalEvaluationConfig(epochs=1, batch_size=2),
                    resource_report={
                        "passed": True, "training_step_completed": True,
                        "rss_measurement_kind": "sampled_peak",
                        "open_mmap_count": store.open_mmap_count,
                        "limits": {"max_formal_plan_seconds": 1e-12},
                    },
                    fit_predict=lambda *args: calls.append(args),
                )
            self.assertEqual(calls, [])
            store.close()

    def test_synthetic_formal_smoke_runs_real_fixed_epoch_backend(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_path = root / "patient_fold_manifest.json"
            digest = _write_tiny_manifest(manifest_path, [f"p{i}" for i in range(10)])
            manifest = load_and_validate_fold_manifest(manifest_path, digest)
            store_path, expected = _write_tiny_store(root, digest)
            store = load_candidate_store(store_path, manifest, expected)
            model_config = ConvNeXt1DConfig(
                channels=8, sample_rate_hz=1, history_seconds=30, width=2,
                depths=(1,), kernel_size=3, expansion=2,
            )
            resources = benchmark_training_step(
                ConvNeXt1DConfirmation(model_config), store.dataset(), batch_size=4,
                limits=ResourceLimits(max_parameters=10_000,
                                      max_activation_tensor_volume_bytes=8 * 1024 * 1024,
                                      min_candidates_per_second=0.0),
            )
            result = run_formal_nested_oof(
                store=store,
                manifest=manifest,
                config=FormalEvaluationConfig(
                    epochs=1, batch_size=8, seed=13, model_width=2,
                    model_depths=(1,), model_kernel_size=3, model_expansion=2,
                    alarm_config=AlarmConfig(vote_window=1, votes_required=1,
                                             min_alarm_seconds=0.0,
                                             merge_gap_seconds=0.0,
                                             refractory_seconds=0.0),
                ),
                resource_report=resources,
            )
            self.assertEqual(len(result["outer_folds"]), 5)
            self.assertTrue(resources["training_step_completed"])
            self.assertTrue(all(row["outer_held_rows"] == 4 for row in result["outer_folds"]))
            store.close()

    def test_v3_complete_5x4_opens_evaluates_and_closes_each_outer_view(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store_path, _expected_path, manifest = _write_tiny_nested_store(
                root, root / "patient_fold_manifest.json"
            )
            expected = json.loads(_expected_path.read_text(encoding="utf-8"))
            nested = NestedCandidateStore.load(store_path, manifest, expected)
            calls = []

            def evaluator(train, predict, context):
                calls.append((dict(context), tuple(np.asarray(train)), tuple(np.asarray(predict))))
                indices = np.asarray(predict)
                return np.where(indices % 2 == 1, 0.9, 0.1)

            def resources(view):
                return {
                    "passed": True, "training_step_completed": True,
                    "rss_measurement_kind": "sampled_peak",
                    "open_mmap_count": view.store.open_mmap_count,
                }

            target = root / "formal_v3"
            result = run_nested_formal_oof(
                nested, FormalEvaluationConfig(epochs=1, batch_size=2), resources,
                fit_predict=evaluator, output_dir=target,
            )
            self.assertEqual(result["schema_version"], "formal_candidate_confirmation_oof_v3")
            self.assertEqual(len(result["outer_folds"]), 5)
            self.assertEqual(len([row for row in calls if row[0]["stage"] == "inner_oof"]), 20)
            self.assertEqual(len([row for row in calls if row[0]["stage"] == "outer_held"]), 5)
            held_patients = [patient for row in result["outer_folds"]
                             for patient in row["held_out_patient_ids"]]
            self.assertEqual(sorted(held_patients), [f"p{i}" for i in range(10)])
            self.assertEqual(sum(row["outer_held_rows"] for row in result["outer_folds"]), 20)
            for row in result["outer_folds"]:
                self.assertFalse(set(row["threshold_patient_ids"]) & set(row["held_out_patient_ids"]))
            self.assertIsNone(nested._open_view)
            self.assertTrue((target / "formal_result.json").is_file())
            run_manifest = json.loads((target / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertIn("formal_result.json", run_manifest["files_sha256"])
            self.assertIn("torch", run_manifest["runtime_versions"])
            self.assertTrue(result["nested_selection_resource_report"]["passed"])
            self.assertEqual(
                run_manifest["nested_selection_resource_report"],
                result["nested_selection_resource_report"],
            )
            self.assertEqual(len(nested.audits), 5)
            self.assertTrue(all(
                len(audit.inner_stages) == 4
                and isinstance(audit.outer_final_stage, StageAudit)
                for audit in nested.audits
            ))

    def test_v3_artifact_files_and_independent_expected_binding_are_mandatory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store_path, expected_path, manifest = _write_tiny_nested_store(
                root, root / "patient_fold_manifest.json"
            )
            expected = json.loads(expected_path.read_text(encoding="utf-8"))
            NestedCandidateStore.load(store_path, manifest, expected).close()
            missing = json.loads(json.dumps(expected))
            missing.pop("outer_view_audit_sha256")
            with self.assertRaisesRegex(ValueError, "independent expected|audit SHA"):
                NestedCandidateStore.load(store_path, manifest, missing)

            payload = json.loads(store_path.read_text(encoding="utf-8"))
            stage = payload["outer_views"][0]["audit"]["inner_stages"][0]
            model_path = root / stage["model_artifact_path"]
            model_path.write_bytes(model_path.read_bytes() + b"tampered")
            with self.assertRaisesRegex(ValueError, "model artifact"):
                NestedCandidateStore.load(store_path, manifest, expected)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store_path, expected_path, manifest = _write_tiny_nested_store(
                root, root / "patient_fold_manifest.json"
            )
            expected = json.loads(expected_path.read_text(encoding="utf-8"))
            payload = json.loads(store_path.read_text(encoding="utf-8"))
            stage = payload["outer_views"][0]["audit"]["inner_stages"][0]
            training_path = root / stage["training_audit_path"]
            parsed = json.loads(training_path.read_text(encoding="utf-8"))
            noncanonical = json.dumps(parsed, indent=2).encode("utf-8")
            training_path.write_bytes(noncanonical)
            new_sha = hashlib.sha256(noncanonical).hexdigest()
            stage["training_audit_sha256"] = new_sha
            expected["stage_artifact_sha256"]["0:0"]["training_audit_sha256"] = new_sha
            expected["outer_view_audit_sha256"]["0"] = _canonical_hash(
                payload["outer_views"][0]["audit"]
            )
            store_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "canonical encoding"):
                NestedCandidateStore.load(store_path, manifest, expected)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store_path, expected_path, manifest = _write_tiny_nested_store(
                root, root / "patient_fold_manifest.json"
            )
            expected = json.loads(expected_path.read_text(encoding="utf-8"))
            payload = json.loads(store_path.read_text(encoding="utf-8"))
            stages = payload["outer_views"][0]["audit"]["inner_stages"]
            stages[1]["model_artifact_path"] = stages[0]["model_artifact_path"]
            store_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "artifact paths|alias"):
                NestedCandidateStore.load(store_path, manifest, expected)

    def test_v3_self_consistent_internal_relabel_still_requires_independent_expected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store_path, expected_path, manifest = _write_tiny_nested_store(
                root, root / "patient_fold_manifest.json"
            )
            expected = json.loads(expected_path.read_text(encoding="utf-8"))
            payload = json.loads(store_path.read_text(encoding="utf-8"))
            view = payload["outer_views"][1]
            source_score = root / payload["outer_views"][0]["upstream_score_column"]
            destination_score = root / view["upstream_score_column"]
            destination_score.write_bytes(source_score.read_bytes())
            for group in ("candidate_columns", "timeline_columns"):
                for name, source_relative in payload["outer_views"][0][group].items():
                    destination_relative = view[group][name]
                    (root / destination_relative).write_bytes(
                        (root / source_relative).read_bytes()
                    )
            # The producer rewrites its own audit declaration, but cannot rewrite
            # the independently supplied view/artifact bindings.
            view["audit"]["candidate_axis_sha256"] = "d" * 64
            view["audit"]["timeline_sha256"] = "e" * 64
            view["audit"]["inner_stages"][0]["upstream_score_axis_sha256"] = "f" * 64
            store_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "independent.*audit|audit SHA"):
                NestedCandidateStore.load(store_path, manifest, expected)

    def test_v3_mmap_budget_reserves_selection_and_score_before_base_open(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store_path, expected_path, manifest = _write_tiny_nested_store(
                root, root / "patient_fold_manifest.json"
            )
            expected = json.loads(expected_path.read_text(encoding="utf-8"))
            payload = json.loads(store_path.read_text(encoding="utf-8"))
            nested = NestedCandidateStore.load(store_path, manifest, expected)
            removable = root / payload["outer_views"][0]["candidate_columns"]["label"]
            with self.assertRaisesRegex(ValueError, "mmap budget|21"):
                nested.open_outer_view(0, max_open_mmaps=20)
            self.assertIsNone(nested._open_view)
            removable.unlink()
            self.assertFalse(removable.exists())

    def test_v3_nested_selection_benchmark_fails_before_any_evaluator(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store_path, expected_path, manifest = _write_tiny_nested_store(
                root, root / "patient_fold_manifest.json"
            )
            expected = json.loads(expected_path.read_text(encoding="utf-8"))
            nested = NestedCandidateStore.load(store_path, manifest, expected)
            evaluator_calls = []

            def resources(view):
                return {
                    "passed": True, "training_step_completed": True,
                    "rss_measurement_kind": "sampled_peak",
                    "open_mmap_count": view.store.open_mmap_count,
                    "limits": {"max_nested_selection_seconds": 0.0},
                }

            with self.assertRaisesRegex(RuntimeError, "nested selection resource gate"):
                run_nested_formal_oof(
                    nested, FormalEvaluationConfig(epochs=1), resources,
                    fit_predict=lambda *args: evaluator_calls.append(args),
                )
            self.assertEqual(evaluator_calls, [])

    def test_v3_recomputes_stage_score_axis_and_bitmap_instead_of_trusting_relabels(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store_path, expected_path, manifest = _write_tiny_nested_store(
                root, root / "patient_fold_manifest.json"
            )
            payload = json.loads(store_path.read_text(encoding="utf-8"))
            expected = json.loads(expected_path.read_text(encoding="utf-8"))
            source = root / payload["outer_views"][0]["upstream_score_column"]
            destination = root / payload["outer_views"][1]["upstream_score_column"]
            destination.write_bytes(source.read_bytes())
            nested = NestedCandidateStore.load(store_path, manifest, expected)
            with self.assertRaisesRegex(ValueError, "upstream score axis"):
                nested.open_outer_view(1)
            destination.unlink()

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store_path, expected_path, manifest = _write_tiny_nested_store(
                root, root / "patient_fold_manifest.json"
            )
            payload = json.loads(store_path.read_text(encoding="utf-8"))
            rule = {"type": "score_gte", "threshold": 0.95, "version": 1}
            payload["outer_views"][0]["candidate_rule_config"] = rule
            rule_hash = _canonical_hash(rule)
            for stage in (payload["outer_views"][0]["audit"]["inner_stages"]
                          + [payload["outer_views"][0]["audit"]["outer_final_stage"]]):
                stage["candidate_rule_config_sha256"] = rule_hash
            store_path.write_text(json.dumps(payload), encoding="utf-8")
            expected = json.loads(expected_path.read_text(encoding="utf-8"))
            with self.assertRaisesRegex(ValueError, "independent expected view audit"):
                NestedCandidateStore.load(store_path, manifest, expected)

    def test_v3_bundle_signal_presence_is_union_across_outer_views(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store_path, expected_path, manifest = _write_tiny_nested_store(
                root, root / "patient_fold_manifest.json",
                zero_candidate_by_view={1: "p0"},
            )
            payload = json.loads(store_path.read_text(encoding="utf-8"))
            p0 = next(row for row in payload["records"] if row["record_id"] == "r0")
            self.assertIsNotNone(p0["signal_path"])
            expected = json.loads(expected_path.read_text(encoding="utf-8"))
            nested = NestedCandidateStore.load(store_path, manifest, expected)
            with nested.open_outer_view(1) as view_without_p0_candidates:
                record_index = next(index for index, identity in enumerate(
                    view_without_p0_candidates.store.record_identities
                ) if identity == ("p0", "r0"))
                record_slice = view_without_p0_candidates.store.candidates.record_slices[record_index]
                self.assertEqual(record_slice.start, record_slice.stop)
            nested.close()

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store_path, expected_path, manifest = _write_tiny_nested_store(
                root, root / "patient_fold_manifest.json", zero_candidate_patient="p0"
            )
            payload = json.loads(store_path.read_text(encoding="utf-8"))
            p0 = next(row for row in payload["records"] if row["record_id"] == "r0")
            self.assertIsNone(p0["signal_path"])
            expected = json.loads(expected_path.read_text(encoding="utf-8"))
            NestedCandidateStore.load(store_path, manifest, expected).close()
            signal = root / "all_views_zero_p0.npy"
            np.save(signal, np.zeros((8, 100), dtype=np.float32))
            p0["signal_path"] = signal.name
            store_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "all outer views|signal_path=null"):
                NestedCandidateStore.load(store_path, manifest, expected)

    def test_v3_large_selection_validation_resource_benchmark(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store_path, expected_path, manifest = _write_tiny_nested_store(
                root, root / "patient_fold_manifest.json",
                record_duration_seconds=10_000, candidates_per_record=5_000,
            )
            expected = json.loads(expected_path.read_text(encoding="utf-8"))
            nested = NestedCandidateStore.load(store_path, manifest, expected)
            report = benchmark_nested_selection_validation(
                nested, max_peak_rss_delta_bytes=256 * 1024 * 1024,
                max_seconds=30.0,
            )
            self.assertTrue(report["passed"], report)
            self.assertEqual(report["candidate_rows_per_view"], 50_000)
            self.assertEqual(report["timeline_rows_per_view"], 100_000)
            self.assertEqual(report["views"], 5)
            self.assertEqual(report["selection_open_mmaps"], 8)
            self.assertEqual(report["upstream_score_open_mmaps"], 1)
            self.assertEqual(report["max_open_mmaps"], report["base_store_open_mmaps"] + 9)

    def test_v3_rejects_cross_view_path_and_each_axis_hash_reuse(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store_path, expected_path, manifest = _write_tiny_nested_store(
                root, root / "patient_fold_manifest.json"
            )
            expected = json.loads(expected_path.read_text(encoding="utf-8"))
            original = json.loads(store_path.read_text(encoding="utf-8"))
            for mutation, message in (
                ("path", "column paths"), ("candidate_axis", "candidate axis"),
                ("timeline_axis", "timeline axis"), ("selection_axis", "selection axis"),
            ):
                payload = json.loads(json.dumps(original))
                if mutation == "path":
                    reused = payload["outer_views"][0]["candidate_columns"]["label"]
                    payload["outer_views"][1]["candidate_columns"]["label"] = (
                        f"view_0/../{reused}"
                    )
                elif mutation == "candidate_axis":
                    payload["outer_views"][1]["audit"]["candidate_axis_sha256"] = (
                        payload["outer_views"][0]["audit"]["candidate_axis_sha256"]
                    )
                elif mutation == "timeline_axis":
                    payload["outer_views"][1]["audit"]["timeline_sha256"] = (
                        payload["outer_views"][0]["audit"]["timeline_sha256"]
                    )
                else:
                    for name, source in payload["outer_views"][0]["candidate_selection_columns"].items():
                        destination = payload["outer_views"][1]["candidate_selection_columns"][name]
                        (root / destination).write_bytes((root / source).read_bytes())
                store_path.write_text(json.dumps(payload), encoding="utf-8")
                with self.subTest(mutation=mutation):
                    with self.assertRaisesRegex(ValueError, message):
                        NestedCandidateStore.load(store_path, manifest, expected)
                if mutation == "selection_axis":
                    break

    def test_v3_rejects_wrong_selection_outer_stage_inner_and_token_with_zero_candidates(self):
        for field, value, message in (
            ("evaluation_outer_fold_id", 3, "outer fold"),
            ("upstream_stage", 0, "stage/inner/audit"),
            ("upstream_inner_fold_id", 3, "stage/inner/audit"),
            ("upstream_audit_index", 3, "stage/inner/audit"),
        ):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                store_path, expected_path, manifest = _write_tiny_nested_store(
                    root, root / "patient_fold_manifest.json", zero_candidate_patient="p0"
                )
                payload = json.loads(store_path.read_text(encoding="utf-8"))
                path = root / payload["outer_views"][0]["timeline_selection_columns"][field]
                values = np.load(path)
                values[0] = value
                np.save(path, values, allow_pickle=False)
                expected = json.loads(expected_path.read_text(encoding="utf-8"))
                nested = NestedCandidateStore.load(store_path, manifest, expected)
                with self.assertRaisesRegex(ValueError, message):
                    nested.open_outer_view(0)
                self.assertIsNone(nested._open_view)
                path.unlink()

    def test_v3_selection_mmaps_close_on_error_and_normal_close(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store_path, expected_path, manifest = _write_tiny_nested_store(
                root, root / "patient_fold_manifest.json"
            )
            expected = json.loads(expected_path.read_text(encoding="utf-8"))
            payload = json.loads(store_path.read_text(encoding="utf-8"))
            normal_path = root / payload["outer_views"][0]["candidate_selection_columns"]["upstream_stage"]
            nested = NestedCandidateStore.load(store_path, manifest, expected)
            view = nested.open_outer_view(0)
            self.assertGreater(view.open_mmap_count, view.store.open_mmap_count)
            nested.close_outer_view()
            normal_path.unlink()
            self.assertFalse(normal_path.exists())

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store_path, expected_path, manifest = _write_tiny_nested_store(
                root, root / "patient_fold_manifest.json"
            )
            expected = json.loads(expected_path.read_text(encoding="utf-8"))
            payload = json.loads(store_path.read_text(encoding="utf-8"))
            error_path = root / payload["outer_views"][0]["candidate_selection_columns"]["upstream_stage"]
            values = np.load(error_path)
            values[0] = 0
            np.save(error_path, values, allow_pickle=False)
            nested = NestedCandidateStore.load(store_path, manifest, expected)
            with self.assertRaises(ValueError):
                nested.open_outer_view(0)
            error_path.unlink()
            self.assertFalse(error_path.exists())

    def test_v3_reopen_after_partial_store_close_releases_selection_and_score_mmaps(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store_path, expected_path, manifest = _write_tiny_nested_store(
                root, root / "patient_fold_manifest.json"
            )
            expected = json.loads(expected_path.read_text(encoding="utf-8"))
            payload = json.loads(store_path.read_text(encoding="utf-8"))
            stale_selection = root / payload["outer_views"][0][
                "candidate_selection_columns"
            ]["upstream_stage"]
            stale_score = root / payload["outer_views"][0]["upstream_score_column"]
            nested = NestedCandidateStore.load(store_path, manifest, expected)
            first = nested.open_outer_view(0)
            first.store.close()
            self.assertEqual(first.store.open_mmap_count, 0)
            second = nested.open_outer_view(1)
            self.assertEqual(second.outer_fold_id, 1)
            nested.close_outer_view()
            stale_selection.unlink()
            stale_score.unlink()
            self.assertFalse(stale_selection.exists())
            self.assertFalse(stale_score.exists())

    def test_v3_resource_failure_preflights_all_views_before_any_evaluator(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store_path, expected_path, manifest = _write_tiny_nested_store(
                root, root / "patient_fold_manifest.json"
            )
            expected = json.loads(expected_path.read_text(encoding="utf-8"))
            nested = NestedCandidateStore.load(store_path, manifest, expected)
            evaluator_calls = []
            resource_calls = []

            def resources(view):
                resource_calls.append(view.outer_fold_id)
                return {
                    "passed": view.outer_fold_id != 3,
                    "training_step_completed": True,
                    "rss_measurement_kind": "sampled_peak",
                    "open_mmap_count": view.store.open_mmap_count,
                }

            with self.assertRaisesRegex(RuntimeError, "resource gate"):
                run_nested_formal_oof(
                    nested, FormalEvaluationConfig(epochs=1), resources,
                    fit_predict=lambda *args: evaluator_calls.append(args),
                )
            self.assertEqual(resource_calls, [0, 1, 2, 3, 4])
            self.assertEqual(evaluator_calls, [])

    def test_official_runner_rejects_v2_before_manifest_or_evaluator(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = root / "candidate_store.json"
            store.write_text(json.dumps({"schema_version": "convnext1d_candidate_store_v2"}),
                             encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "rejects global v2"):
                run_formal(
                    candidate_store=store, manifest_path=root / "does_not_exist.json",
                    expected_provenance_path=root / "does_not_exist_expected.json",
                    output_dir=root / "never_created", seed=1, epochs=1, batch_size=1,
                )
            self.assertFalse((root / "never_created").exists())


if __name__ == "__main__":
    unittest.main()
