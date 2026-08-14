"""Convert TUSZ v2.0.6 official splits into Ceribell8 WindowBatch files."""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import json
import math
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np

try:
    from .audit_tusz_integration import (
        OFFICIAL_SPLITS,
        SUPPORTED_MONTAGES,
        _read_csv_bi,
    )
    from .optimized_pipeline.contracts import WindowBatch
    from .optimized_pipeline.features import (
        CERIBELL_FEATURE_COUNT,
        CERIBELL_FEATURE_SCHEMA_ID,
        extract_ceribell_features,
    )
    from .prepare_tuep_optimized import (
        _atomic_copy,
        _close_memmap,
        _sha256,
        _sidecar_payload_sha256,
        window_seizure_labels,
    )
    from .prepare_tuar_optimized import (
        CERIBELL8_CHANNELS,
        TARGET_RATE_HZ,
        read_resampled_bipolar_signals,
    )
except ImportError:
    from audit_tusz_integration import OFFICIAL_SPLITS, SUPPORTED_MONTAGES, _read_csv_bi
    from optimized_pipeline.contracts import WindowBatch
    from optimized_pipeline.features import (
        CERIBELL_FEATURE_COUNT,
        CERIBELL_FEATURE_SCHEMA_ID,
        extract_ceribell_features,
    )
    from prepare_tuep_optimized import (
        _atomic_copy,
        _close_memmap,
        _sha256,
        _sidecar_payload_sha256,
        window_seizure_labels,
    )
    from prepare_tuar_optimized import (
        CERIBELL8_CHANNELS,
        TARGET_RATE_HZ,
        read_resampled_bipolar_signals,
    )


DEFAULT_DATA_ROOT = Path(r"Z:\TUH_EEG\TUSZ\v2.0.6\edf")
WINDOW_SECONDS = 1.0
STAGING_SCHEMA_ID = "tusz_v2.0.6_ceribell8_staging_v1"


class TUSZRecord(NamedTuple):
    split: str
    patient: str
    session: str
    montage: str
    edf_path: Path
    csv_bi_path: Path


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=OFFICIAL_SPLITS,
        default=list(OFFICIAL_SPLITS),
    )
    parser.add_argument("--limit-records-per-split", type=int)
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--staging-dir", type=Path)
    parser.add_argument("--resume-staging", action="store_true")
    return parser.parse_args()


def discover_records(data_root, split):
    """Strictly discover EDF/CSV_BI pairs in one official TUSZ split."""
    if split not in OFFICIAL_SPLITS:
        raise ValueError(f"unsupported TUSZ split: {split}")
    split_root = Path(data_root) / split
    if not split_root.is_dir():
        raise ValueError(f"missing TUSZ split directory: {split_root}")
    records = []
    anomalies = []
    for edf_path in sorted(split_root.rglob("*.edf")):
        relative = edf_path.relative_to(split_root)
        if len(relative.parts) != 4:
            anomalies.append(
                {"type": "unexpected_layout", "path": relative.as_posix()}
            )
            continue
        patient, session, montage, _filename = relative.parts
        if montage not in SUPPORTED_MONTAGES:
            anomalies.append(
                {"type": "unsupported_montage", "path": relative.as_posix()}
            )
            continue
        csv_bi_path = Path(str(edf_path.with_suffix("")) + ".csv_bi")
        if not csv_bi_path.is_file():
            anomalies.append(
                {"type": "missing_csv_bi", "path": relative.as_posix()}
            )
            continue
        records.append(
            TUSZRecord(split, patient, session, montage, edf_path, csv_bi_path)
        )
    paired_stems = {record.edf_path.with_suffix("") for record in records}
    for csv_path in sorted(split_root.rglob("*.csv_bi")):
        stem = Path(str(csv_path)[: -len(".csv_bi")])
        if stem not in paired_stems:
            anomalies.append(
                {
                    "type": "orphan_csv_bi",
                    "path": csv_path.relative_to(split_root).as_posix(),
                }
            )
    return tuple(records), anomalies


def _record_ids(record):
    patient_id = f"tusz::{record.patient}"
    record_id = f"{record.session}::{record.montage}::{record.edf_path.name}"
    return patient_id, record_id


def _staging_paths(staging_root, record, data_root):
    relative = record.edf_path.relative_to(data_root).as_posix()
    token = hashlib.sha256(relative.encode("utf-8")).hexdigest()[:16]
    stem = f"{record.edf_path.stem}.{token}"
    feature_path = Path(staging_root) / f"{stem}.features.f32"
    return feature_path, Path(str(feature_path) + ".json")


def _source_binding(record, data_root):
    stat = record.edf_path.stat()
    return {
        "edf_relative_path": record.edf_path.relative_to(data_root).as_posix(),
        "edf_size": stat.st_size,
        "edf_mtime_ns": stat.st_mtime_ns,
        "annotation_relative_path": record.csv_bi_path.relative_to(data_root).as_posix(),
        "annotation_sha256": _sha256(record.csv_bi_path),
    }


def _local_source_paths(staging_root, record, data_root):
    feature_path, _ = _staging_paths(staging_root, record, data_root)
    prefix = feature_path.name.removesuffix(".features.f32")
    return (
        Path(staging_root) / f"{prefix}.source.edf",
        Path(staging_root) / f"{prefix}.source.csv_bi",
    )


def _stage_record_sources(staging_root, record, data_root, include_edf=True):
    local_edf, local_csv_bi = _local_source_paths(staging_root, record, data_root)
    copied = []
    try:
        if include_edf:
            _atomic_copy(record.edf_path, local_edf)
            copied.append(local_edf)
        _atomic_copy(record.csv_bi_path, local_csv_bi)
        copied.append(local_csv_bi)
    except Exception:
        for path in copied + [local_edf, local_csv_bi]:
            path.unlink(missing_ok=True)
            Path(str(path) + ".partial").unlink(missing_ok=True)
        raise
    local_record = TUSZRecord(
        record.split,
        record.patient,
        record.session,
        record.montage,
        local_edf if include_edf else record.edf_path,
        local_csv_bi,
    )
    return local_record, tuple(copied)


def _remove_staged_sources(paths):
    for path in paths:
        Path(path).unlink(missing_ok=True)
        Path(str(path) + ".partial").unlink(missing_ok=True)


def _extract_record_features(record):
    signals, source_rate_hz, _source_samples, duration_seconds = (
        read_resampled_bipolar_signals(record.edf_path, montage="ceribell8")
    )
    complete_by_samples = signals.shape[0] // TARGET_RATE_HZ
    complete_by_duration = int(math.floor(duration_seconds / WINDOW_SECONDS + 1e-9))
    window_count = min(complete_by_samples, complete_by_duration)
    if window_count <= 0:
        raise ValueError(f"{record.edf_path} has no complete one-second windows")
    features = extract_ceribell_features(
        signals[: window_count * TARGET_RATE_HZ], TARGET_RATE_HZ, WINDOW_SECONDS
    ).astype(np.float32, copy=False)
    expected_shape = (window_count, CERIBELL_FEATURE_COUNT)
    if features.shape != expected_shape:
        raise ValueError(
            f"{record.edf_path} produced {features.shape}; expected {expected_shape}"
        )
    return features, float(source_rate_hz), float(duration_seconds)


def _write_staged_features(
    feature_path,
    sidecar_path,
    features,
    record,
    data_root,
    source_rate_hz,
    duration_seconds,
):
    feature_path, sidecar_path = Path(feature_path), Path(sidecar_path)
    partial = Path(str(feature_path) + ".partial")
    array = np.ascontiguousarray(features, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != CERIBELL_FEATURE_COUNT:
        raise ValueError(f"invalid staged feature shape: {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("staged features must be finite")
    with partial.open("wb") as handle:
        array.tofile(handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(partial, feature_path)
    payload = {
        "staging_schema_id": STAGING_SCHEMA_ID,
        "feature_schema_id": CERIBELL_FEATURE_SCHEMA_ID,
        "channel_order": list(CERIBELL8_CHANNELS),
        "dtype": "float32",
        "shape": list(array.shape),
        "feature_sha256": _sha256(feature_path),
        "source_sampling_rate_hz": source_rate_hz,
        "duration_seconds": duration_seconds,
        **_source_binding(record, data_root),
    }
    payload["sidecar_payload_sha256"] = _sidecar_payload_sha256(payload)
    partial_sidecar = Path(str(sidecar_path) + ".partial")
    partial_sidecar.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    os.replace(partial_sidecar, sidecar_path)
    return payload


def _load_valid_staging(feature_path, sidecar_path, record, data_root):
    feature_path, sidecar_path = Path(feature_path), Path(sidecar_path)
    if not feature_path.is_file() or not sidecar_path.is_file():
        return None
    try:
        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
        if payload.get("sidecar_payload_sha256") != _sidecar_payload_sha256(payload):
            return None
        expected = {
            "staging_schema_id": STAGING_SCHEMA_ID,
            "feature_schema_id": CERIBELL_FEATURE_SCHEMA_ID,
            "channel_order": list(CERIBELL8_CHANNELS),
            "dtype": "float32",
            **_source_binding(record, data_root),
        }
        if any(payload.get(key) != value for key, value in expected.items()):
            return None
        shape = tuple(int(value) for value in payload["shape"])
        if len(shape) != 2 or shape[1] != CERIBELL_FEATURE_COUNT or shape[0] <= 0:
            return None
        if feature_path.stat().st_size != int(np.prod(shape)) * 4:
            return None
        if payload.get("feature_sha256") != _sha256(feature_path):
            return None
        feature_map = np.memmap(feature_path, dtype=np.float32, mode="r", shape=shape)
        if not np.isfinite(feature_map).all():
            _close_memmap(feature_map)
            return None
        _close_memmap(feature_map)
        return payload
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None


def _window_annotations(record, edf_duration_seconds, window_count):
    annotation_duration, label_counts, events, anomalies = _read_csv_bi(
        record.csv_bi_path,
        short_event_seconds=10.0,
        near_full_coverage=0.99,
    )
    clipped_intervals = []
    clipped_to_edf = 0
    for event in events:
        start = max(0.0, float(event["start_seconds"]))
        stop = min(float(edf_duration_seconds), float(event["stop_seconds"]))
        if start != event["start_seconds"] or stop != event["stop_seconds"]:
            clipped_to_edf += 1
        if stop > start:
            clipped_intervals.append((start, stop))
    starts, labels, windowized_events = window_seizure_labels(
        window_count, clipped_intervals
    )
    return starts, labels, {
        "annotation_duration_seconds": annotation_duration,
        "edf_duration_seconds": edf_duration_seconds,
        "duration_difference_seconds": annotation_duration - edf_duration_seconds,
        "raw_label_counts": label_counts,
        "raw_seizure_rows": label_counts.get("seiz", 0),
        "valid_merged_events": len(events),
        "windowized_events": windowized_events,
        "events_clipped_to_edf": clipped_to_edf,
        "annotation_anomalies": anomalies,
    }


def _split_output_paths(output_dir, split):
    prefix = f"tusz_v2_0_6_{split}_ceribell8"
    output_dir = Path(output_dir)
    return {
        "windows": output_dir / f"{prefix}_windows.npz",
        "durations": output_dir / f"{prefix}_durations.json",
        "audit": output_dir / f"{prefix}_audit.json",
    }


def convert_split(
    data_root,
    output_dir,
    split,
    limit_records=None,
    progress_every=0,
    staging_dir=None,
    resume_staging=False,
):
    data_root = Path(data_root).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    records, discovery_anomalies = discover_records(data_root, split)
    discovered_records = len(records)
    if discovery_anomalies:
        raise ValueError(f"TUSZ {split} discovery anomalies: {discovery_anomalies[:3]}")
    if limit_records is not None:
        if limit_records <= 0:
            raise ValueError("limit-records-per-split must be positive")
        records = records[:limit_records]
    if not records:
        raise ValueError(f"no TUSZ records selected for split {split}")
    paths = _split_output_paths(output_dir, split)
    staging_root = (
        Path(staging_dir).resolve() / split
        if staging_dir
        else output_dir / ".tusz_staging" / split
    )
    staging_root.mkdir(parents=True, exist_ok=True)

    feature_paths = []
    sidecar_paths = []
    feature_shapes = []
    label_parts = []
    patient_parts = []
    record_parts = []
    start_parts = []
    durations = {}
    record_audits = []
    positive_patients = set()
    source_rate_counts = Counter()
    montage_counts = Counter()
    total_windows = 0

    for index, record in enumerate(records, start=1):
        feature_path, sidecar_path = _staging_paths(staging_root, record, data_root)
        sidecar = (
            _load_valid_staging(feature_path, sidecar_path, record, data_root)
            if resume_staging
            else None
        )
        resumed = sidecar is not None
        if resumed:
            source_rate_hz = float(sidecar["source_sampling_rate_hz"])
            duration_seconds = float(sidecar["duration_seconds"])
            feature_shape = tuple(int(value) for value in sidecar["shape"])
            local_record, local_sources = _stage_record_sources(
                staging_root, record, data_root, include_edf=False
            )
        else:
            local_record, local_sources = _stage_record_sources(
                staging_root, record, data_root, include_edf=True
            )
            try:
                features, source_rate_hz, duration_seconds = _extract_record_features(
                    local_record
                )
                sidecar = _write_staged_features(
                    feature_path,
                    sidecar_path,
                    features,
                    record,
                    data_root,
                    source_rate_hz,
                    duration_seconds,
                )
                feature_shape = features.shape
                del features
            except Exception:
                _remove_staged_sources(local_sources)
                raise
        try:
            starts, labels, annotation_audit = _window_annotations(
                local_record, duration_seconds, feature_shape[0]
            )
        finally:
            _remove_staged_sources(local_sources)
        patient_id, record_id = _record_ids(record)
        stream_id = f"{patient_id}::{record_id}"
        feature_paths.append(feature_path)
        sidecar_paths.append(sidecar_path)
        feature_shapes.append(feature_shape)
        label_parts.append(labels)
        patient_parts.append(np.full(feature_shape[0], patient_id))
        record_parts.append(np.full(feature_shape[0], record_id))
        start_parts.append(starts)
        durations[stream_id] = duration_seconds
        total_windows += feature_shape[0]
        source_rate_counts[str(source_rate_hz)] += 1
        montage_counts[record.montage] += 1
        if labels.any():
            positive_patients.add(patient_id)
        record_audits.append(
            {
                "split": split,
                "patient_id": patient_id,
                "record_id": record_id,
                "edf_relative_path": record.edf_path.relative_to(data_root).as_posix(),
                "source_montage": record.montage,
                "duration_seconds": duration_seconds,
                "source_sampling_rate_hz": source_rate_hz,
                "windows": int(feature_shape[0]),
                "positive_windows": int(labels.sum()),
                "staging_reused": resumed,
                "feature_sha256": sidecar["feature_sha256"],
                "annotation": annotation_audit,
            }
        )
        gc.collect()
        if progress_every and (index % progress_every == 0 or index == len(records)):
            print(
                f"{split}: processed {index}/{len(records)} records; windows={total_windows}",
                flush=True,
            )

    assembled_path = staging_root / "all_features.f32"
    assembled_partial = Path(str(assembled_path) + ".partial")
    assembled = np.memmap(
        assembled_partial,
        dtype=np.float32,
        mode="w+",
        shape=(total_windows, CERIBELL_FEATURE_COUNT),
    )
    cursor = 0
    for feature_path, shape in zip(feature_paths, feature_shapes):
        part = np.memmap(feature_path, dtype=np.float32, mode="r", shape=shape)
        assembled[cursor : cursor + shape[0]] = part
        cursor += shape[0]
        _close_memmap(part)
    assembled.flush()
    _close_memmap(assembled)
    os.replace(assembled_partial, assembled_path)
    assembled = np.memmap(
        assembled_path,
        dtype=np.float32,
        mode="r",
        shape=(total_windows, CERIBELL_FEATURE_COUNT),
    )
    batch = WindowBatch(
        features=assembled,
        labels=np.concatenate(label_parts),
        patient_ids=np.concatenate(patient_parts),
        record_ids=np.concatenate(record_parts),
        starts_seconds=np.concatenate(start_parts),
        window_seconds=WINDOW_SECONDS,
        feature_schema_id=CERIBELL_FEATURE_SCHEMA_ID,
    )
    batch.to_npz(paths["windows"])
    paths["durations"].write_text(
        json.dumps(durations, indent=2, sort_keys=True), encoding="utf-8"
    )
    audit = {
        "format_version": 1,
        "dataset": "TUSZ v2.0.6",
        "split": split,
        "data_root": str(data_root),
        "discovered_records": discovered_records,
        "selected_records": len(records),
        "limit_records": limit_records,
        "feature_schema_id": CERIBELL_FEATURE_SCHEMA_ID,
        "feature_dim": CERIBELL_FEATURE_COUNT,
        "channel_order": list(CERIBELL8_CHANNELS),
        "target_sampling_rate_hz": TARGET_RATE_HZ,
        "window_seconds": WINDOW_SECONDS,
        "retained_windows": int(batch.size),
        "positive_windows": int(batch.labels.sum()),
        "positive_patients": len(positive_patients),
        "positive_patient_ids": sorted(positive_patients),
        "raw_seizure_rows": sum(
            row["annotation"]["raw_seizure_rows"] for row in record_audits
        ),
        "valid_merged_events": sum(
            row["annotation"]["valid_merged_events"] for row in record_audits
        ),
        "windowized_events": sum(
            row["annotation"]["windowized_events"] for row in record_audits
        ),
        "invalid_annotation_rows": sum(
            len(row["annotation"]["annotation_anomalies"])
            for row in record_audits
        ),
        "montage_counts": dict(sorted(montage_counts.items())),
        "source_sampling_rate_counts": dict(sorted(source_rate_counts.items())),
        "discovery_anomalies": discovery_anomalies,
        "records": record_audits,
        "outputs": {key: str(value) for key, value in paths.items()},
    }
    paths["audit"].write_text(
        json.dumps(audit, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )

    del batch
    _close_memmap(assembled)
    del assembled
    gc.collect()
    for path in feature_paths + sidecar_paths:
        path.unlink(missing_ok=True)
        Path(str(path) + ".partial").unlink(missing_ok=True)
    assembled_path.unlink(missing_ok=True)
    assembled_partial.unlink(missing_ok=True)
    if staging_root.is_dir() and not any(staging_root.iterdir()):
        staging_root.rmdir()
    print(f"{split}: saved {total_windows} windows to {paths['windows']}")
    return audit


def main():
    args = _parse_args()
    for split in args.splits:
        convert_split(
            data_root=args.data_root,
            output_dir=args.output_dir,
            split=split,
            limit_records=args.limit_records_per_split,
            progress_every=args.progress_every,
            staging_dir=args.staging_dir,
            resume_staging=args.resume_staging,
        )


if __name__ == "__main__":
    main()
