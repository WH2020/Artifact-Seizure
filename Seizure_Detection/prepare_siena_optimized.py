"""Convert audited Siena Scalp EEG records into an optimized WindowBatch."""

import argparse
import gc
import importlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

try:
    from .optimized_pipeline.contracts import WindowBatch
    from .optimized_pipeline.features import FEATURE_SCHEMA_ID, extract_robust_features
except ImportError:
    from optimized_pipeline.contracts import WindowBatch
    from optimized_pipeline.features import FEATURE_SCHEMA_ID, extract_robust_features


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--siena-adapter-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--durations-output", required=True)
    parser.add_argument("--audit-output", required=True)
    parser.add_argument("--patients", nargs="*")
    parser.add_argument("--window-seconds", type=float, default=1.0)
    parser.add_argument("--verify-checksums", action="store_true")
    parser.add_argument("--staging-dir")
    return parser.parse_args()


def _load_siena_adapter(adapter_dir):
    adapter_dir = Path(adapter_dir).resolve()
    if not (adapter_dir / "siena_adapter.py").is_file():
        raise ValueError(f"missing siena_adapter.py in {adapter_dir}")
    sys.path.insert(0, str(adapter_dir))
    adapter = importlib.import_module("siena_adapter")
    if Path(adapter.__file__).resolve().parent != adapter_dir:
        raise RuntimeError("loaded Siena adapter from an unexpected directory")
    return adapter


def _window_labels(starts_seconds, intervals, window_seconds):
    starts = np.asarray(starts_seconds, dtype=float)
    ends = starts + window_seconds
    labels = np.zeros(starts.size, dtype=np.int8)
    for interval in intervals:
        overlap = np.maximum(
            0.0,
            np.minimum(ends, interval.end_seconds)
            - np.maximum(starts, interval.start_seconds),
        )
        labels[overlap >= 0.5 * window_seconds] = 1
    return labels


def _valid_segments(duration_seconds, excluded_intervals):
    duration = float(duration_seconds)
    cursor = 0.0
    segments = []
    for interval in excluded_intervals:
        if not 0.0 <= interval.start_seconds < interval.end_seconds <= duration:
            raise ValueError("excluded interval is outside the EDF duration")
        if interval.start_seconds < cursor:
            raise ValueError("excluded intervals overlap or are not sorted")
        if cursor < interval.start_seconds:
            segments.append((cursor, float(interval.start_seconds)))
        cursor = float(interval.end_seconds)
    if cursor < duration:
        segments.append((cursor, duration))
    return tuple(segments)


def convert_siena(
    data_root,
    adapter_dir,
    output,
    durations_output,
    audit_output,
    patients=None,
    window_seconds=1.0,
    verify_checksums=False,
    staging_dir=None,
):
    if window_seconds != 1.0:
        raise ValueError("the optimized Siena recipe currently requires 1-second windows")
    adapter = _load_siena_adapter(adapter_dir)
    data_root = Path(data_root).resolve()
    all_records = adapter.discover_siena_records(
        data_root, verify_checksums=verify_checksums
    )
    annotation_audit = adapter.parse_siena_annotations(data_root, all_records)
    scenario = annotation_audit.scenarios["primary_45"]
    selected_patients = set(patients or ())
    records = tuple(
        record
        for record in all_records
        if not selected_patients or record.patient_code in selected_patients
    )
    if not records:
        raise ValueError("no Siena records matched the requested patients")
    unknown = selected_patients - {record.patient_code for record in all_records}
    if unknown:
        raise ValueError("unknown Siena patients: " + ", ".join(sorted(unknown)))

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging_root = Path(staging_dir) if staging_dir else output.parent / ".siena_staging"
    staging_root.mkdir(parents=True, exist_ok=True)
    feature_parts = []
    label_parts = []
    patient_parts = []
    record_parts = []
    start_parts = []
    durations = {}
    record_audits = []

    for record in sorted(records, key=lambda value: value.edf_name):
        truth = scenario.truth_by_edf[record.edf_name]
        excluded = scenario.excluded_intervals_by_edf[record.edf_name]
        with tempfile.TemporaryDirectory(
            prefix=f"{record.patient_code}_{record.edf_basename}_",
            dir=staging_root,
        ) as temporary_directory:
            signals = None
            try:
                signals, signal_audit = adapter.load_siena_bipolar_signals(
                    record, staging_dir=Path(temporary_directory)
                )
                features = extract_robust_features(
                    signals, adapter.OUTPUT_SAMPLING_RATE, window_seconds
                ).astype(np.float32, copy=False)
            finally:
                if signals is not None and getattr(signals, "_mmap", None) is not None:
                    signals._mmap.close()
                del signals
                gc.collect()

        original_starts = np.arange(features.shape[0], dtype=float) * window_seconds
        original_labels = _window_labels(original_starts, truth, window_seconds)
        retained_windows = 0
        retained_positive_windows = 0
        for segment_index, (segment_start, segment_end) in enumerate(
            _valid_segments(record.duration_seconds, excluded)
        ):
            keep = (
                (original_starts >= segment_start)
                & (original_starts + window_seconds <= segment_end)
            )
            indices = np.flatnonzero(keep)
            if indices.size == 0:
                continue
            segment_origin = float(original_starts[indices[0]])
            patient_id = f"siena::{record.patient_code}"
            record_id = f"{record.edf_basename}#segment{segment_index:02d}"
            stream_id = f"{patient_id}::{record_id}"
            feature_parts.append(features[indices])
            label_parts.append(original_labels[indices])
            patient_parts.append(np.full(indices.size, patient_id))
            record_parts.append(np.full(indices.size, record_id))
            start_parts.append(original_starts[indices] - segment_origin)
            durations[stream_id] = float(segment_end - segment_origin)
            retained_windows += int(indices.size)
            retained_positive_windows += int(original_labels[indices].sum())

        record_audits.append(
            {
                "patient": record.patient_code,
                "edf_name": record.edf_basename,
                "duration_seconds": record.duration_seconds,
                "raw_windows": int(features.shape[0]),
                "retained_windows": retained_windows,
                "seizure_windows": retained_positive_windows,
                "truth_events": len(truth),
                "excluded_intervals": [
                    [interval.start_seconds, interval.end_seconds]
                    for interval in excluded
                ],
                "signal_status": signal_audit.status,
            }
        )
        print(
            f"processed {record.patient_code}/{record.edf_basename}: "
            f"windows={retained_windows}, seizure_windows={retained_positive_windows}, "
            f"events={len(truth)}"
        )

    batch = WindowBatch(
        features=np.concatenate(feature_parts),
        labels=np.concatenate(label_parts),
        patient_ids=np.concatenate(patient_parts),
        record_ids=np.concatenate(record_parts),
        starts_seconds=np.concatenate(start_parts),
        window_seconds=window_seconds,
        feature_schema_id=FEATURE_SCHEMA_ID,
    )
    batch.to_npz(output)
    durations_output = Path(durations_output)
    durations_output.parent.mkdir(parents=True, exist_ok=True)
    durations_output.write_text(
        json.dumps(durations, indent=2, sort_keys=True), encoding="utf-8"
    )
    audit_payload = {
        "adapter_file": str(Path(adapter.__file__).resolve()),
        "annotation_parser_version": annotation_audit.parser_version,
        "annotation_policy_version": annotation_audit.policy_version,
        "scenario": scenario.name,
        "raw_event_count": annotation_audit.raw_event_count,
        "scenario_event_count": scenario.event_count,
        "selected_patients": sorted({record.patient_code for record in records}),
        "selected_records": len(records),
        "retained_windows": batch.size,
        "retained_hours": float(sum(durations.values()) / 3600.0),
        "positive_windows": int(batch.labels.sum()),
        "verify_checksums": bool(verify_checksums),
        "records": record_audits,
    }
    audit_output = Path(audit_output)
    audit_output.parent.mkdir(parents=True, exist_ok=True)
    audit_output.write_text(
        json.dumps(audit_payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"saved {batch.size} windows to {output}")


def main():
    args = _parse_args()
    convert_siena(
        args.data_root,
        args.siena_adapter_dir,
        args.output,
        args.durations_output,
        args.audit_output,
        patients=args.patients,
        window_seconds=args.window_seconds,
        verify_checksums=args.verify_checksums,
        staging_dir=args.staging_dir,
    )


if __name__ == "__main__":
    main()
