"""Convert TUEP v3.1.0 EDF records into a Ceribell8 WindowBatch."""

import argparse
from collections import Counter
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time
from typing import NamedTuple

import numpy as np

try:
    from .optimized_pipeline.contracts import WindowBatch
    from .optimized_pipeline.features import (
        CERIBELL_FEATURE_COUNT,
        CERIBELL_FEATURE_SCHEMA_ID,
        extract_ceribell_features,
    )
    from .prepare_tuar_optimized import (
        CERIBELL8_CHANNELS,
        TARGET_RATE_HZ,
        read_resampled_bipolar_signals,
    )
except ImportError:
    from optimized_pipeline.contracts import WindowBatch
    from optimized_pipeline.features import (
        CERIBELL_FEATURE_COUNT,
        CERIBELL_FEATURE_SCHEMA_ID,
        extract_ceribell_features,
    )
    from prepare_tuar_optimized import (
        CERIBELL8_CHANNELS,
        TARGET_RATE_HZ,
        read_resampled_bipolar_signals,
    )


DEFAULT_DATA_ROOT = Path(r"Z:\TUH_EEG\TUEP\v3.1.0")
DIAGNOSIS_DIRS = ("00_epilepsy", "01_no_epilepsy")
MONTAGES = ("01_tcp_ar", "02_tcp_le", "03_tcp_ar_a")
WINDOW_SECONDS = 1.0
SEIZURE_MIN_OVERLAP_SECONDS = 0.5
STAGING_SCHEMA_ID = "tuep_v3.1.0_ceribell8_staging_v1"
HASH_BLOCK_BYTES = 4 * 1024 * 1024
SOURCE_COPY_BLOCK_BYTES = 16 * 1024 * 1024
SOURCE_COPY_ATTEMPTS = 3


class TUEPRecord(NamedTuple):
    diagnosis: str
    patient: str
    session: str
    montage: str
    edf_path: Path
    csv_path: Path
    csv_bi_path: Path


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--durations-output", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--limit-records", type=int)
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--staging-dir", type=Path)
    parser.add_argument("--resume-staging", action="store_true")
    return parser.parse_args()


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(HASH_BLOCK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path, payload):
    path = Path(path)
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    os.replace(partial, path)


def _sidecar_payload_sha256(payload):
    canonical = {
        key: value for key, value in payload.items() if key != "sidecar_payload_sha256"
    }
    encoded = json.dumps(
        canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _discovery_audit(data_root):
    data_root = Path(data_root)
    records = []
    missing_csv = []
    missing_csv_bi = []
    orphan_csv = []
    orphan_csv_bi = []
    montage_edf_counts = Counter()
    diagnosis_edf_counts = Counter()

    for diagnosis in DIAGNOSIS_DIRS:
        diagnosis_dir = data_root / diagnosis
        if not diagnosis_dir.is_dir():
            continue
        for patient_dir in sorted(path for path in diagnosis_dir.iterdir() if path.is_dir()):
            for session_dir in sorted(path for path in patient_dir.iterdir() if path.is_dir()):
                for montage in MONTAGES:
                    montage_dir = session_dir / montage
                    if not montage_dir.is_dir():
                        continue
                    edf_paths = sorted(montage_dir.glob("*.edf"))
                    edf_names = {path.stem for path in edf_paths}
                    csv_paths = sorted(montage_dir.glob("*.csv"))
                    csv_bi_paths = sorted(montage_dir.glob("*.csv_bi"))
                    orphan_csv.extend(
                        str(path.relative_to(data_root))
                        for path in csv_paths
                        if path.stem not in edf_names
                    )
                    orphan_csv_bi.extend(
                        str(path.relative_to(data_root))
                        for path in csv_bi_paths
                        if path.stem not in edf_names
                    )
                    for edf_path in edf_paths:
                        csv_path = edf_path.with_suffix(".csv")
                        csv_bi_path = edf_path.with_suffix(".csv_bi")
                        montage_edf_counts[montage] += 1
                        diagnosis_edf_counts[diagnosis] += 1
                        if not csv_path.is_file():
                            missing_csv.append(str(edf_path.relative_to(data_root)))
                        if not csv_bi_path.is_file():
                            missing_csv_bi.append(str(edf_path.relative_to(data_root)))
                        if csv_path.is_file() and csv_bi_path.is_file():
                            records.append(
                                TUEPRecord(
                                    diagnosis,
                                    patient_dir.name,
                                    session_dir.name,
                                    montage,
                                    edf_path,
                                    csv_path,
                                    csv_bi_path,
                                )
                            )
    pairing_anomalies = {
        "missing_csv": missing_csv,
        "missing_csv_bi": missing_csv_bi,
        "orphan_csv": orphan_csv,
        "orphan_csv_bi": orphan_csv_bi,
    }
    return tuple(records), {
        "paired_records": len(records),
        "diagnosis_edf_counts": dict(sorted(diagnosis_edf_counts.items())),
        "source_montage_counts": dict(sorted(montage_edf_counts.items())),
        "pairing_anomalies": pairing_anomalies,
        "pairing_anomaly_count": sum(len(items) for items in pairing_anomalies.values()),
    }


def discover_records(data_root):
    """Strictly discover paired EDF/CSV/CSV_BI records in the TUEP layout."""

    records, audit = _discovery_audit(data_root)
    if audit["pairing_anomaly_count"]:
        raise ValueError("TUEP discovery found unpaired EDF/CSV/CSV_BI files")
    return records


def read_binary_annotations(path, duration_seconds):
    """Read and clip strict TERM bckg/seiz annotations from a CSV_BI file."""

    duration_seconds = float(duration_seconds)
    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("EDF duration must be finite and positive")
    rows = []
    raw_label_counts = Counter()
    clipped_rows = 0
    dropped_rows = 0
    ignored_invalid_background_rows = 0
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(
            line for line in handle if not line.lstrip().startswith("#")
        )
        required = {"channel", "start_time", "stop_time", "label", "confidence"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path} is missing required annotation CSV fields")
        for row in reader:
            if not row:
                continue
            channel = str(row.get("channel", "")).strip()
            label = str(row.get("label", "")).strip()
            if channel != "TERM":
                raise ValueError(f"unexpected csv_bi channel {channel!r} in {path}")
            if label not in {"bckg", "seiz"}:
                raise ValueError(f"unexpected csv_bi label {label!r} in {path}")
            try:
                start = float(row["start_time"])
                stop = float(row["stop_time"])
                confidence = float(row["confidence"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"invalid annotation row in {path}: {row}") from error
            invalid_interval = (
                not all(math.isfinite(value) for value in (start, stop, confidence))
                or stop <= start
            )
            if invalid_interval and label == "bckg":
                raw_label_counts[label] += 1
                ignored_invalid_background_rows += 1
                continue
            if invalid_interval:
                raise ValueError(f"invalid annotation row in {path}: {row}")
            raw_label_counts[label] += 1
            clipped_start = max(0.0, start)
            clipped_stop = min(duration_seconds, stop)
            if clipped_start != start or clipped_stop != stop:
                clipped_rows += 1
            if clipped_stop <= clipped_start:
                dropped_rows += 1
                continue
            rows.append((clipped_start, clipped_stop, label))
    return tuple(rows), {
        "raw_annotation_rows": int(sum(raw_label_counts.values())),
        "raw_label_counts": dict(sorted(raw_label_counts.items())),
        "raw_seizure_events": int(raw_label_counts["seiz"]),
        "clipped_annotation_rows": clipped_rows,
        "dropped_outside_duration_rows": dropped_rows,
        "ignored_invalid_background_rows": ignored_invalid_background_rows,
    }


def merge_overlapping_events(intervals):
    """Merge true overlap while preserving merely adjacent events."""

    merged = []
    for start, stop in sorted((float(start), float(stop)) for start, stop in intervals):
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], stop))
        else:
            merged.append((start, stop))
    return tuple(merged)


def window_seizure_labels(window_count, intervals):
    starts = np.arange(window_count, dtype=float) * WINDOW_SECONDS
    ends = starts + WINDOW_SECONDS
    labels = np.zeros(window_count, dtype=np.int8)
    windowized_events = 0
    for start, stop in merge_overlapping_events(intervals):
        overlap = np.maximum(0.0, np.minimum(ends, stop) - np.maximum(starts, start))
        event_labels = overlap >= SEIZURE_MIN_OVERLAP_SECONDS
        labels[event_labels] = 1
        windowized_events += int(event_labels.any())
    return starts, labels, windowized_events


def _record_ids(record):
    patient_id = f"tuep::{record.patient}"
    record_id = f"{record.session}::{record.montage}::{record.edf_path.name}"
    return patient_id, record_id


def _staging_paths(staging_root, record, data_root):
    relative = record.edf_path.relative_to(data_root).as_posix()
    token = hashlib.sha256(relative.encode("utf-8")).hexdigest()[:16]
    stem = f"{record.edf_path.stem}.{token}"
    feature_path = Path(staging_root) / f"{stem}.features.f32"
    return feature_path, Path(str(feature_path) + ".json")


def _atomic_copy(source, destination, attempts=SOURCE_COPY_ATTEMPTS):
    """Copy one NAS file locally with size validation and bounded retries."""

    source, destination = Path(source), Path(destination)
    if attempts < 1:
        raise ValueError("attempts must be positive")
    expected_size = source.stat().st_size
    partial = Path(str(destination) + ".partial")
    last_error = None
    for attempt in range(attempts):
        try:
            partial.unlink(missing_ok=True)
            with source.open("rb") as source_handle, partial.open("wb") as target_handle:
                shutil.copyfileobj(
                    source_handle, target_handle, length=SOURCE_COPY_BLOCK_BYTES
                )
                target_handle.flush()
                os.fsync(target_handle.fileno())
            copied_size = partial.stat().st_size
            if copied_size != expected_size:
                raise OSError(
                    f"short source copy for {source}: expected {expected_size} bytes, "
                    f"copied {copied_size}"
                )
            os.replace(partial, destination)
            return destination
        except OSError as error:
            last_error = error
            partial.unlink(missing_ok=True)
            if attempt + 1 < attempts:
                time.sleep(min(2**attempt, 2))
    raise OSError(f"failed to stage source file after {attempts} attempts: {source}") from last_error


def _stage_record_sources(staging_root, record, data_root, include_edf=True):
    """Create a local record copy so EDF parsing never performs random NAS reads."""

    feature_path, _sidecar_path = _staging_paths(staging_root, record, data_root)
    prefix = feature_path.name.removesuffix(".features.f32")
    local_edf = Path(staging_root) / f"{prefix}.source.edf"
    local_csv = Path(staging_root) / f"{prefix}.source.csv"
    local_csv_bi = Path(staging_root) / f"{prefix}.source.csv_bi"
    copied_paths = []
    try:
        if include_edf:
            _atomic_copy(record.edf_path, local_edf)
            copied_paths.append(local_edf)
        _atomic_copy(record.csv_path, local_csv)
        copied_paths.append(local_csv)
        _atomic_copy(record.csv_bi_path, local_csv_bi)
        copied_paths.append(local_csv_bi)
    except Exception:
        for path in copied_paths + [local_edf, local_csv, local_csv_bi]:
            path.unlink(missing_ok=True)
            Path(str(path) + ".partial").unlink(missing_ok=True)
        raise
    local_record = TUEPRecord(
        record.diagnosis,
        record.patient,
        record.session,
        record.montage,
        local_edf if include_edf else record.edf_path,
        local_csv,
        local_csv_bi,
    )
    return local_record, tuple(copied_paths)


def _remove_staged_sources(paths):
    for path in paths:
        Path(path).unlink(missing_ok=True)
        Path(str(path) + ".partial").unlink(missing_ok=True)


def _source_binding(record, data_root):
    stat = record.edf_path.stat()
    return {
        "edf_relative_path": record.edf_path.relative_to(data_root).as_posix(),
        "edf_size": stat.st_size,
        "edf_mtime_ns": stat.st_mtime_ns,
        "annotation_relative_path": record.csv_bi_path.relative_to(data_root).as_posix(),
        "annotation_sha256": _sha256(record.csv_bi_path),
        "ordinary_annotation_relative_path": record.csv_path.relative_to(data_root).as_posix(),
        "ordinary_annotation_sha256": _sha256(record.csv_path),
    }


def _write_staged_features(
    feature_path, sidecar_path, features, record, data_root, source_rate_hz, duration_seconds
):
    feature_path = Path(feature_path)
    sidecar_path = Path(sidecar_path)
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
        "source_sampling_rate_hz": float(source_rate_hz),
        "duration_seconds": float(duration_seconds),
        **_source_binding(record, data_root),
    }
    payload["sidecar_payload_sha256"] = _sidecar_payload_sha256(payload)
    _atomic_json(sidecar_path, payload)
    return payload


def _load_valid_staging_features(feature_path, sidecar_path, record, data_root):
    feature_path, sidecar_path = Path(feature_path), Path(sidecar_path)
    if not feature_path.is_file() or not sidecar_path.is_file():
        return None
    try:
        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
        if payload.get("sidecar_payload_sha256") != _sidecar_payload_sha256(payload):
            return None
        binding = _source_binding(record, data_root)
        shape = tuple(int(value) for value in payload["shape"])
        expected = {
            "staging_schema_id": STAGING_SCHEMA_ID,
            "feature_schema_id": CERIBELL_FEATURE_SCHEMA_ID,
            "channel_order": list(CERIBELL8_CHANNELS),
            "dtype": "float32",
            **binding,
        }
        if any(payload.get(key) != value for key, value in expected.items()):
            return None
        if len(shape) != 2 or shape[1] != CERIBELL_FEATURE_COUNT or shape[0] <= 0:
            return None
        expected_bytes = int(np.prod(shape)) * np.dtype(np.float32).itemsize
        if feature_path.stat().st_size != expected_bytes:
            return None
        if payload.get("feature_sha256") != _sha256(feature_path):
            return None
        source_rate_hz = float(payload["source_sampling_rate_hz"])
        duration_seconds = float(payload["duration_seconds"])
        if not all(math.isfinite(value) and value > 0 for value in (source_rate_hz, duration_seconds)):
            return None
        feature_map = np.memmap(feature_path, dtype=np.float32, mode="r", shape=shape)
        if not np.isfinite(feature_map).all():
            _close_memmap(feature_map)
            return None
        return feature_map, source_rate_hz, duration_seconds, payload
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None


def _close_memmap(array):
    mmap = getattr(array, "_mmap", None)
    if mmap is not None:
        mmap.close()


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
    if features.shape != (window_count, CERIBELL_FEATURE_COUNT):
        raise ValueError(
            f"{record.edf_path} produced feature shape {features.shape}; "
            f"expected {(window_count, CERIBELL_FEATURE_COUNT)}"
        )
    return features, source_rate_hz, duration_seconds


def convert_tuep(
    data_root=DEFAULT_DATA_ROOT,
    output=None,
    durations_output=None,
    audit_output=None,
    limit_records=None,
    progress_every=0,
    staging_dir=None,
    resume_staging=False,
):
    if output is None or durations_output is None or audit_output is None:
        raise ValueError("output, durations_output, and audit_output are required")
    if limit_records is not None and limit_records <= 0:
        raise ValueError("limit_records must be positive")
    if progress_every < 0:
        raise ValueError("progress_every must be non-negative")
    data_root = Path(data_root).resolve()
    records, discovery_audit = _discovery_audit(data_root)
    if discovery_audit["pairing_anomaly_count"]:
        raise ValueError("TUEP discovery found unpaired EDF/CSV/CSV_BI files")
    discovered_record_count = len(records)
    if limit_records is not None:
        records = records[:limit_records]
    if not records:
        raise ValueError("no paired TUEP records were found")

    output = Path(output)
    durations_output = Path(durations_output)
    audit_output = Path(audit_output)
    for path in (output, durations_output, audit_output):
        path.parent.mkdir(parents=True, exist_ok=True)
    staging_root = Path(staging_dir) if staging_dir else output.parent / ".tuep_staging"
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
    source_rate_counts = Counter()
    diagnosis_record_counts = Counter()
    diagnosis_window_counts = Counter()
    diagnosis_patients = {diagnosis: set() for diagnosis in DIAGNOSIS_DIRS}
    positive_patients = set()

    for index, record in enumerate(records, start=1):
        feature_path, sidecar_path = _staging_paths(staging_root, record, data_root)
        resumed = False
        reusable = (
            _load_valid_staging_features(
                feature_path, sidecar_path, record, data_root
            )
            if resume_staging
            else None
        )
        if reusable is not None:
            features, source_rate_hz, duration_seconds, sidecar = reusable
            feature_shape = features.shape
            _close_memmap(features)
            del features
            resumed = True
            local_record, local_source_paths = _stage_record_sources(
                staging_root, record, data_root, include_edf=False
            )
        else:
            local_record, local_source_paths = _stage_record_sources(
                staging_root, record, data_root, include_edf=True
            )
            try:
                extracted, source_rate_hz, duration_seconds = _extract_record_features(
                    local_record
                )
                sidecar = _write_staged_features(
                    feature_path,
                    sidecar_path,
                    extracted,
                    record,
                    data_root,
                    source_rate_hz,
                    duration_seconds,
                )
                del extracted
                feature_shape = tuple(sidecar["shape"])
            except Exception:
                _remove_staged_sources(local_source_paths)
                raise
        try:
            annotations, annotation_audit = read_binary_annotations(
                local_record.csv_bi_path, duration_seconds
            )
        finally:
            _remove_staged_sources(local_source_paths)
        seizure_intervals = tuple(
            (start, stop) for start, stop, label in annotations if label == "seiz"
        )
        merged_intervals = merge_overlapping_events(seizure_intervals)
        starts, labels, windowized_events = window_seizure_labels(
            feature_shape[0], merged_intervals
        )
        patient_id, record_id = _record_ids(record)
        stream_id = f"{patient_id}::{record_id}"
        feature_paths.append(feature_path)
        sidecar_paths.append(sidecar_path)
        feature_shapes.append(feature_shape)
        label_parts.append(labels)
        patient_parts.append(np.full(feature_shape[0], patient_id))
        record_parts.append(np.full(feature_shape[0], record_id))
        start_parts.append(starts)
        durations[stream_id] = float(duration_seconds)
        source_rate_counts[str(float(source_rate_hz))] += 1
        diagnosis_record_counts[record.diagnosis] += 1
        diagnosis_window_counts[record.diagnosis] += int(feature_shape[0])
        diagnosis_patients[record.diagnosis].add(patient_id)
        if labels.any():
            positive_patients.add(patient_id)
        record_audits.append(
            {
                "diagnosis": record.diagnosis,
                "patient_id": patient_id,
                "session": record.session,
                "source_montage": record.montage,
                "record_id": record_id,
                "edf_relative_path": record.edf_path.relative_to(data_root).as_posix(),
                "duration_seconds": float(duration_seconds),
                "source_sampling_rate_hz": float(source_rate_hz),
                "windows": int(feature_shape[0]),
                "positive_windows": int(labels.sum()),
                "raw_seizure_events": annotation_audit["raw_seizure_events"],
                "merged_seizure_events": len(merged_intervals),
                "windowized_seizure_events": windowized_events,
                "annotation": annotation_audit,
                "staging_reused": resumed,
                "feature_sha256": sidecar["feature_sha256"],
            }
        )
        gc.collect()
        if progress_every and (index % progress_every == 0 or index == len(records)):
            print(
                f"processed {index}/{len(records)} records; "
                f"windows={sum(shape[0] for shape in feature_shapes)}",
                flush=True,
            )

    total_windows = sum(shape[0] for shape in feature_shapes)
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
    batch.to_npz(output)
    durations_output.write_text(
        json.dumps(durations, indent=2, sort_keys=True), encoding="utf-8"
    )
    audit_payload = {
        "data_root": str(data_root),
        "discovered_records": discovered_record_count,
        "selected_records": len(records),
        "limit_records": limit_records,
        "feature_schema_id": CERIBELL_FEATURE_SCHEMA_ID,
        "feature_dim": CERIBELL_FEATURE_COUNT,
        "channel_order": list(CERIBELL8_CHANNELS),
        "target_sampling_rate_hz": TARGET_RATE_HZ,
        "window_seconds": WINDOW_SECONDS,
        "seizure_min_overlap_seconds": SEIZURE_MIN_OVERLAP_SECONDS,
        "retained_windows": int(batch.size),
        "positive_windows": int(batch.labels.sum()),
        "raw_seizure_events": sum(item["raw_seizure_events"] for item in record_audits),
        "merged_seizure_events": sum(item["merged_seizure_events"] for item in record_audits),
        "windowized_seizure_events": sum(item["windowized_seizure_events"] for item in record_audits),
        "ignored_invalid_background_rows": sum(
            item["annotation"]["ignored_invalid_background_rows"]
            for item in record_audits
        ),
        "positive_patients": len(positive_patients),
        "positive_patient_ids": sorted(positive_patients),
        "diagnosis_record_counts": dict(sorted(diagnosis_record_counts.items())),
        "diagnosis_window_counts": dict(sorted(diagnosis_window_counts.items())),
        "diagnosis_patient_counts": {
            diagnosis: len(patients)
            for diagnosis, patients in diagnosis_patients.items()
            if patients
        },
        "source_montage_counts": dict(
            sorted(Counter(record.montage for record in records).items())
        ),
        "source_sampling_rate_counts": dict(sorted(source_rate_counts.items())),
        "pairing_anomalies": discovery_audit["pairing_anomalies"],
        "pairing_anomaly_count": discovery_audit["pairing_anomaly_count"],
        "records": record_audits,
    }
    audit_output.write_text(
        json.dumps(audit_payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    batch_size = batch.size
    del batch
    _close_memmap(assembled)
    del assembled
    gc.collect()
    for path in feature_paths + sidecar_paths:
        path.unlink(missing_ok=True)
        Path(str(path) + ".partial").unlink(missing_ok=True)
    assembled_path.unlink(missing_ok=True)
    assembled_partial.unlink(missing_ok=True)
    if not any(staging_root.iterdir()):
        staging_root.rmdir()
    print(f"saved {batch_size} windows to {output}")
    return WindowBatch.from_npz(output)


def main():
    args = _parse_args()
    convert_tuep(
        data_root=args.data_root,
        output=args.output,
        durations_output=args.durations_output,
        audit_output=args.audit_output,
        limit_records=args.limit_records,
        progress_every=args.progress_every,
        staging_dir=args.staging_dir,
        resume_staging=args.resume_staging,
    )


if __name__ == "__main__":
    main()
