"""Validate prepared TUSZ official-split feature archives end to end."""

import argparse
import csv
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path

import numpy as np


SPLITS = ("train", "dev", "eval")
PREFIX = "tusz_v2_0_6_{split}_ceribell8"
REQUIRED_KEYS = {
    "features",
    "labels",
    "patient_ids",
    "record_ids",
    "starts_seconds",
    "window_seconds",
    "feature_schema_id",
}


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", help="Defaults to INPUT_DIR/validation_manifest.json")
    parser.add_argument(
        "--events-csv",
        help="Exact event table produced by audit_tusz_integration.py",
    )
    parser.add_argument("--finite-chunk-rows", type=int, default=100_000)
    return parser.parse_args()


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _fingerprint(path):
    path = Path(path).resolve()
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _add_error(errors, condition, message):
    if not condition:
        errors.append(message)


def _load_event_counts(path):
    by_split = {split: {} for split in SPLITS}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"split", "record_id", "start_seconds", "stop_seconds"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"event CSV is missing required columns: {path}")
        for row in reader:
            split = str(row["split"]).strip()
            if split not in by_split:
                raise ValueError(f"unexpected event split: {split}")
            start = float(row["start_seconds"])
            stop = float(row["stop_seconds"])
            if not np.isfinite([start, stop]).all() or stop <= start:
                raise ValueError(f"invalid event row: {row}")
            record_id = str(row["record_id"])
            by_split[split][record_id] = by_split[split].get(record_id, 0) + 1
    return by_split


def _validate_split(input_dir, split, finite_chunk_rows, event_counts=None):
    prefix = PREFIX.format(split=split)
    paths = {
        "windows": input_dir / f"{prefix}_windows.npz",
        "durations": input_dir / f"{prefix}_durations.json",
        "audit": input_dir / f"{prefix}_audit.json",
    }
    errors = []
    for kind, path in paths.items():
        _add_error(errors, path.is_file(), f"missing {kind} file: {path}")
    if errors:
        return {"split": split, "passed": False, "errors": errors}, set()

    audit = json.loads(paths["audit"].read_text(encoding="utf-8"))
    durations = json.loads(paths["durations"].read_text(encoding="utf-8"))
    patients = set()
    computed_positive_patients = set()
    computed_positive_windows = 0
    computed_events = 0

    with np.load(paths["windows"], allow_pickle=False) as archive:
        keys = set(archive.files)
        _add_error(
            errors,
            REQUIRED_KEYS.issubset(keys),
            f"NPZ missing keys: {sorted(REQUIRED_KEYS - keys)}",
        )
        if errors:
            return {"split": split, "passed": False, "errors": errors}, set()

        features = archive["features"]
        labels = archive["labels"]
        patient_ids = archive["patient_ids"]
        record_ids = archive["record_ids"]
        starts = archive["starts_seconds"]
        window_seconds = float(archive["window_seconds"])
        schema_id = str(archive["feature_schema_id"])
        rows = int(features.shape[0]) if features.ndim == 2 else -1

        _add_error(errors, features.ndim == 2, f"features shape is {features.shape}")
        _add_error(
            errors,
            features.ndim == 2 and features.shape[1] == int(audit["feature_dim"]),
            f"feature dimension disagrees with audit: {features.shape}",
        )
        for name, values in (
            ("labels", labels),
            ("patient_ids", patient_ids),
            ("record_ids", record_ids),
            ("starts_seconds", starts),
        ):
            _add_error(
                errors,
                values.ndim == 1 and values.size == rows,
                f"{name} is not aligned to {rows} feature rows: {values.shape}",
            )
        _add_error(errors, np.isin(labels, [0, 1]).all(), "labels are not binary")
        _add_error(errors, np.isfinite(starts).all(), "starts_seconds contains non-finite values")
        _add_error(errors, window_seconds > 0, "window_seconds is not positive")
        _add_error(
            errors,
            schema_id == str(audit["feature_schema_id"]),
            "feature schema disagrees with audit",
        )
        _add_error(
            errors,
            rows == int(audit["retained_windows"]),
            f"window count {rows} disagrees with audit {audit['retained_windows']}",
        )

        for offset in range(0, max(rows, 0), finite_chunk_rows):
            if not np.isfinite(features[offset : offset + finite_chunk_rows]).all():
                errors.append(f"features contain non-finite values near row {offset}")
                break

        audit_records = audit["records"]
        cursor = 0
        observed_streams = set()
        for record_index, record in enumerate(audit_records):
            count = int(record["windows"])
            stop = cursor + count
            if stop > rows:
                errors.append(f"record {record_index} exceeds NPZ row count")
                break
            expected_patient = str(record["patient_id"])
            expected_record = str(record["record_id"])
            stream_id = f"{expected_patient}::{expected_record}"
            patients.add(expected_patient)
            observed_streams.add(stream_id)

            patient_slice = patient_ids[cursor:stop]
            record_slice = record_ids[cursor:stop]
            start_slice = starts[cursor:stop]
            label_slice = labels[cursor:stop]
            _add_error(
                errors,
                np.all(patient_slice == expected_patient),
                f"patient IDs misaligned for {stream_id}",
            )
            _add_error(
                errors,
                np.all(record_slice == expected_record),
                f"record IDs misaligned for {stream_id}",
            )
            expected_starts = np.arange(count, dtype=float) * window_seconds
            _add_error(
                errors,
                np.allclose(start_slice, expected_starts, rtol=0.0, atol=1e-6),
                f"window starts are not contiguous for {stream_id}",
            )
            positive_windows = int(np.sum(label_slice))
            _add_error(
                errors,
                positive_windows == int(record["positive_windows"]),
                f"positive-window count disagrees for {stream_id}",
            )
            if event_counts is not None:
                _add_error(
                    errors,
                    event_counts.get(expected_record, 0)
                    == int(record["annotation"]["windowized_events"]),
                    f"source-event count disagrees for {stream_id}",
                )
            duration = float(durations.get(stream_id, -1.0))
            _add_error(errors, duration > 0, f"missing/invalid duration for {stream_id}")
            _add_error(
                errors,
                count == 0 or float(start_slice[-1]) + window_seconds <= duration + 1e-6,
                f"last complete window exceeds duration for {stream_id}",
            )
            if positive_windows:
                computed_positive_patients.add(expected_patient)
                transitions = np.diff(
                    np.concatenate((np.asarray([0], dtype=np.int8), label_slice))
                )
                computed_events += int(np.sum(transitions == 1))
            computed_positive_windows += positive_windows
            cursor = stop

        _add_error(errors, cursor == rows, f"audit records cover {cursor} of {rows} rows")
        _add_error(
            errors,
            len(audit_records) == int(audit["selected_records"]),
            "selected record count disagrees with audit record list",
        )
        _add_error(
            errors,
            set(durations) == observed_streams,
            "duration keys do not exactly match audit streams",
        )
        _add_error(
            errors,
            computed_positive_windows == int(audit["positive_windows"]),
            "total positive-window count disagrees with audit",
        )
        if event_counts is not None:
            _add_error(
                errors,
                sum(event_counts.values()) == int(audit["windowized_events"]),
                "event CSV total disagrees with the audit",
            )
        _add_error(
            errors,
            computed_positive_patients == set(audit["positive_patient_ids"]),
            "positive-patient identities disagree with audit",
        )

        summary = {
            "split": split,
            "passed": not errors,
            "errors": errors,
            "windows": rows,
            "feature_dim": int(features.shape[1]) if features.ndim == 2 else None,
            "positive_windows": computed_positive_windows,
            "patients": len(patients),
            "positive_patients": len(computed_positive_patients),
            "records": len(audit_records),
            "source_events": int(audit["windowized_events"]),
            "label_contiguous_events": computed_events,
            "event_count_note": (
                "Separate source events can collapse into one contiguous segment after "
                "one-second windowization. Event evaluation must use the exact event CSV."
            ),
            "window_seconds": window_seconds,
            "feature_schema_id": schema_id,
        }

    del features, labels, patient_ids, record_ids, starts
    gc.collect()
    summary["files"] = {kind: _fingerprint(path) for kind, path in paths.items()}
    return summary, patients


def main():
    args = _parse_args()
    if args.finite_chunk_rows <= 0:
        raise ValueError("finite-chunk-rows must be positive")
    input_dir = Path(args.input_dir).resolve()
    output_path = (
        Path(args.output).resolve()
        if args.output
        else input_dir / "validation_manifest.json"
    )
    event_counts = _load_event_counts(args.events_csv) if args.events_csv else None

    split_results = {}
    split_patients = {}
    for split in SPLITS:
        print(f"validating {split}", flush=True)
        result, patients = _validate_split(
            input_dir,
            split,
            args.finite_chunk_rows,
            event_counts[split] if event_counts is not None else None,
        )
        split_results[split] = result
        split_patients[split] = patients

    overlaps = {}
    for left_index, left in enumerate(SPLITS):
        for right in SPLITS[left_index + 1 :]:
            overlaps[f"{left}__{right}"] = sorted(
                split_patients[left] & split_patients[right]
            )
    passed = all(result["passed"] for result in split_results.values()) and not any(
        overlaps.values()
    )
    report = {
        "format_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_dir": str(input_dir),
        "event_table": _fingerprint(args.events_csv) if args.events_csv else None,
        "passed": passed,
        "splits": split_results,
        "patient_overlaps": overlaps,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
