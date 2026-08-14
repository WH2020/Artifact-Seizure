"""Audit TUSZ v2.0.6 before integrating it into the seizure pipeline.

The audit is metadata-only: it reads directory names and CSV_BI annotations,
but it does not decode EDF samples or modify any source dataset.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import numpy as np


OFFICIAL_SPLITS = ("train", "dev", "eval")
SUPPORTED_MONTAGES = ("01_tcp_ar", "02_tcp_le", "03_tcp_ar_a", "04_tcp_le_a")


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tusz-root",
        type=Path,
        default=Path(r"Z:\TUH_EEG\TUSZ\v2.0.6\edf"),
    )
    parser.add_argument(
        "--tuep-root",
        type=Path,
        default=Path(r"Z:\TUH_EEG\TUEP\v3.1.0"),
    )
    parser.add_argument("--artifact-batch", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--short-event-seconds", type=float, default=10.0)
    parser.add_argument("--near-full-coverage", type=float, default=0.99)
    return parser.parse_args()


def _write_csv(path, rows, fieldnames):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _merge_intervals(intervals):
    merged = []
    for start, stop in sorted(intervals):
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], stop))
        else:
            merged.append((start, stop))
    return merged


def _read_csv_bi(path, short_event_seconds, near_full_coverage):
    duration = None
    data_lines = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped.startswith("# duration"):
                value = stripped.split("=", 1)[1].strip().split()[0]
                duration = float(value)
            elif stripped and not stripped.startswith("#"):
                data_lines.append(line)
    if duration is None or not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"missing or invalid duration in {path}")
    reader = csv.DictReader(data_lines)
    required = {"channel", "start_time", "stop_time", "label", "confidence"}
    if reader.fieldnames is None or not required.issubset(reader.fieldnames):
        raise ValueError(f"missing required CSV_BI fields in {path}")
    seizure_intervals = []
    label_counts = Counter()
    anomalies = []
    for row in reader:
        if str(row["channel"]).strip() != "TERM":
            anomalies.append({"type": "unexpected_annotation_channel", "row": dict(row)})
            continue
        label = str(row["label"]).strip()
        if label not in {"bckg", "seiz"}:
            anomalies.append({"type": "unexpected_annotation_label", "row": dict(row)})
            continue
        try:
            start = float(row["start_time"])
            stop = float(row["stop_time"])
            confidence = float(row["confidence"])
        except (TypeError, ValueError):
            anomalies.append({"type": "non_numeric_annotation_row", "row": dict(row)})
            continue
        if not all(math.isfinite(value) for value in (start, stop, confidence)):
            anomalies.append({"type": "non_finite_annotation_row", "row": dict(row)})
            continue
        label_counts[label] += 1
        if label == "seiz":
            clipped_start = max(0.0, start)
            clipped_stop = min(duration, stop)
            if clipped_stop <= clipped_start:
                anomalies.append({"type": "invalid_seizure_interval", "row": dict(row)})
                continue
            seizure_intervals.append((clipped_start, clipped_stop))
    events = []
    for start, stop in _merge_intervals(seizure_intervals):
        event_duration = stop - start
        coverage = event_duration / duration
        if coverage >= near_full_coverage and start <= 1.0 and duration - stop <= 1.0:
            event_class = "near_full_record"
        elif event_duration <= short_event_seconds + 1e-9:
            event_class = "short"
        else:
            event_class = "regular"
        events.append(
            {
                "start_seconds": start,
                "stop_seconds": stop,
                "duration_seconds": event_duration,
                "record_coverage": coverage,
                "event_class": event_class,
            }
        )
    return duration, dict(label_counts), events, anomalies


def _discover_tusz(tusz_root, short_event_seconds, near_full_coverage):
    tusz_root = Path(tusz_root)
    record_rows = []
    event_rows = []
    patient_sets = {}
    anomalies = []
    for split in OFFICIAL_SPLITS:
        split_root = tusz_root / split
        if not split_root.is_dir():
            raise ValueError(f"missing official TUSZ split: {split_root}")
        patient_sets[split] = {
            path.name for path in split_root.iterdir() if path.is_dir()
        }
        edf_paths = sorted(split_root.rglob("*.edf"))
        csv_paths = sorted(split_root.rglob("*.csv_bi"))
        edf_stems = {path.with_suffix("") for path in edf_paths}
        csv_stems = {Path(str(path)[: -len(".csv_bi")]) for path in csv_paths}
        for stem in sorted(edf_stems - csv_stems):
            anomalies.append({"split": split, "type": "missing_csv_bi", "path": str(stem)})
        for stem in sorted(csv_stems - edf_stems):
            anomalies.append({"split": split, "type": "orphan_csv_bi", "path": str(stem)})
        for edf_path in edf_paths:
            relative = edf_path.relative_to(split_root)
            if len(relative.parts) != 4:
                anomalies.append(
                    {"split": split, "type": "unexpected_layout", "path": relative.as_posix()}
                )
                continue
            patient, session, montage, filename = relative.parts
            if montage not in SUPPORTED_MONTAGES:
                anomalies.append(
                    {"split": split, "type": "unsupported_montage", "path": relative.as_posix()}
                )
                continue
            csv_path = Path(str(edf_path.with_suffix("")) + ".csv_bi")
            if not csv_path.is_file():
                continue
            try:
                duration, label_counts, events, annotation_anomalies = _read_csv_bi(
                    csv_path, short_event_seconds, near_full_coverage
                )
            except (OSError, ValueError, TypeError, KeyError) as error:
                anomalies.append(
                    {
                        "split": split,
                        "type": "annotation_parse_error",
                        "path": csv_path.relative_to(tusz_root).as_posix(),
                        "detail": str(error),
                    }
                )
                continue
            for anomaly in annotation_anomalies:
                anomalies.append(
                    {
                        "split": split,
                        "path": csv_path.relative_to(tusz_root).as_posix(),
                        **anomaly,
                    }
                )
            record_id = f"{session}::{montage}::{filename}"
            record_rows.append(
                {
                    "split": split,
                    "patient_token": patient,
                    "patient_id": f"tusz::{patient}",
                    "session": session,
                    "montage": montage,
                    "record_id": record_id,
                    "edf_relative_path": edf_path.relative_to(tusz_root).as_posix(),
                    "duration_seconds": duration,
                    "annotation_rows": sum(label_counts.values()),
                    "seizure_annotation_rows": label_counts.get("seiz", 0),
                    "event_count": len(events),
                    "short_event_count": sum(e["event_class"] == "short" for e in events),
                    "regular_event_count": sum(e["event_class"] == "regular" for e in events),
                    "near_full_event_count": sum(
                        e["event_class"] == "near_full_record" for e in events
                    ),
                    "annotation_anomaly_count": len(annotation_anomalies),
                }
            )
            for ordinal, event in enumerate(events, start=1):
                event_rows.append(
                    {
                        "split": split,
                        "patient_token": patient,
                        "patient_id": f"tusz::{patient}",
                        "record_id": record_id,
                        "event_ordinal": ordinal,
                        **event,
                    }
                )
    return patient_sets, record_rows, event_rows, anomalies


def _tuep_patients(tuep_root):
    patients = set()
    for diagnosis in ("00_epilepsy", "01_no_epilepsy"):
        directory = Path(tuep_root) / diagnosis
        if directory.is_dir():
            patients.update(path.name for path in directory.iterdir() if path.is_dir())
    return patients


def _artifact_patients(path):
    if path is None:
        return set()
    with np.load(path, allow_pickle=False) as data:
        values = np.asarray(data["patient_ids"]).astype(str)
    return {value.split("::", 1)[-1] for value in np.unique(values)}


def _overlap(left, right):
    return sorted(set(left).intersection(right))


def _split_summary(split, patients, record_rows, event_rows):
    records = [row for row in record_rows if row["split"] == split]
    events = [row for row in event_rows if row["split"] == split]
    return {
        "split": split,
        "patients": len(patients),
        "records": len(records),
        "duration_hours": sum(row["duration_seconds"] for row in records) / 3600.0,
        "seizure_records": sum(row["event_count"] > 0 for row in records),
        "events": len(events),
        "short_events": sum(row["event_class"] == "short" for row in events),
        "regular_events": sum(row["event_class"] == "regular" for row in events),
        "near_full_record_events": sum(
            row["event_class"] == "near_full_record" for row in events
        ),
        "montage_counts": dict(
            sorted(Counter(row["montage"] for row in records).items())
        ),
    }


def main():
    args = _parse_args()
    if args.short_event_seconds <= 0:
        raise ValueError("short-event-seconds must be positive")
    if not 0 < args.near_full_coverage <= 1:
        raise ValueError("near-full-coverage must be in (0, 1]")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    patient_sets, record_rows, event_rows, anomalies = _discover_tusz(
        args.tusz_root.resolve(),
        args.short_event_seconds,
        args.near_full_coverage,
    )
    tuep_patients = _tuep_patients(args.tuep_root.resolve())
    artifact_patients = _artifact_patients(
        args.artifact_batch.resolve() if args.artifact_batch else None
    )
    internal_overlaps = {
        "train_dev": _overlap(patient_sets["train"], patient_sets["dev"]),
        "train_eval": _overlap(patient_sets["train"], patient_sets["eval"]),
        "dev_eval": _overlap(patient_sets["dev"], patient_sets["eval"]),
    }
    tuep_overlaps = {
        split: _overlap(patient_sets[split], tuep_patients) for split in OFFICIAL_SPLITS
    }
    artifact_overlaps = {
        split: _overlap(patient_sets[split], artifact_patients)
        for split in OFFICIAL_SPLITS
    }
    split_summaries = [
        _split_summary(split, patient_sets[split], record_rows, event_rows)
        for split in OFFICIAL_SPLITS
    ]
    patient_rows = []
    for split in OFFICIAL_SPLITS:
        for patient in sorted(patient_sets[split]):
            patient_rows.append(
                {
                    "split": split,
                    "patient_token": patient,
                    "overlaps_tuep": patient in tuep_patients,
                    "overlaps_filtered_tuar_artifact": patient in artifact_patients,
                }
            )

    payload = {
        "format_version": 1,
        "audit_type": "tusz_v2.0.6_ceribell8_integration",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "tusz_root": str(args.tusz_root.resolve()),
        "tuep_root": str(args.tuep_root.resolve()),
        "artifact_batch": str(args.artifact_batch.resolve()) if args.artifact_batch else None,
        "supported_montages": list(SUPPORTED_MONTAGES),
        "thresholds": {
            "short_event_seconds": args.short_event_seconds,
            "near_full_coverage": args.near_full_coverage,
        },
        "split_summaries": split_summaries,
        "internal_patient_overlaps": internal_overlaps,
        "tuep_patient_overlaps": tuep_overlaps,
        "artifact_patient_overlaps": artifact_overlaps,
        "pairing_and_layout_anomalies": anomalies,
        "checks": {
            "official_splits_patient_disjoint": not any(internal_overlaps.values()),
            "eval_disjoint_from_tuep": not tuep_overlaps["eval"],
            "all_edf_csv_bi_paired_and_supported": not anomalies,
            "artifact_gate_independent_for_eval": not artifact_overlaps["eval"],
        },
        "fixed_experiment_roles": {
            "training": "TUSZ official train",
            "validation": "TUSZ official dev",
            "test": "TUSZ official eval; sealed until configuration is frozen",
            "tuep": (
                "auxiliary training or post-hoc diagnostic only after patient-token exclusion; "
                "the old TUEP test is not independent once TUSZ train is used"
            ),
            "tuar_artifact": (
                "retrain/exclude every patient overlapping TUSZ dev or eval before using the "
                "artifact gate in validation or test"
            ),
        },
    }

    _write_csv(output / "tusz_records.csv", record_rows, list(record_rows[0]))
    _write_csv(output / "tusz_events.csv", event_rows, list(event_rows[0]))
    _write_csv(output / "tusz_patients.csv", patient_rows, list(patient_rows[0]))
    (output / "tusz_integration_audit.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
