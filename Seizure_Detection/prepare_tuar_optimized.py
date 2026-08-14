"""Convert TUAR v3.0.1 EDF/CSV annotations into an optimized WindowBatch."""

import argparse
from collections import Counter
import csv
import json
import re
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

try:
    from .optimized_pipeline.contracts import WindowBatch
    from .optimized_pipeline.features import (
        CERIBELL_FEATURE_COUNT,
        CERIBELL_FEATURE_SCHEMA_ID,
        FEATURE_SCHEMA_ID,
        extract_ceribell_features,
        extract_robust_features,
    )
except ImportError:
    from optimized_pipeline.contracts import WindowBatch
    from optimized_pipeline.features import (
        CERIBELL_FEATURE_COUNT,
        CERIBELL_FEATURE_SCHEMA_ID,
        FEATURE_SCHEMA_ID,
        extract_ceribell_features,
        extract_robust_features,
    )


DEFAULT_DATA_ROOT = Path(r"E:\TUH_EEG\TUAR\v3.0.1")
MONTAGES = ("01_tcp_ar", "02_tcp_le", "03_tcp_ar_a")
TEMPORAL4_CHANNELS = ("F7-T7", "T7-P7", "F8-T8", "T8-P8")
TEMPORAL4_ELECTRODE_PAIRS = (
    ("F7", "T3"),
    ("T3", "T5"),
    ("F8", "T4"),
    ("T4", "T6"),
)
CERIBELL8_CHANNELS = (
    "FP1-F7",
    "F7-T7",
    "T7-P7",
    "P7-O1",
    "FP2-F8",
    "F8-T8",
    "T8-P8",
    "P8-O2",
)
CERIBELL8_SOURCE_CHANNELS = (
    "FP1-F7",
    "F7-T3",
    "T3-T5",
    "T5-O1",
    "FP2-F8",
    "F8-T4",
    "T4-T6",
    "T6-O2",
)
CERIBELL8_ELECTRODE_PAIRS = (
    ("FP1", "F7"),
    ("F7", "T3"),
    ("T3", "T5"),
    ("T5", "O1"),
    ("FP2", "F8"),
    ("F8", "T4"),
    ("T4", "T6"),
    ("T6", "O2"),
)
LEGACY_BIPOLAR_NAMES = {
    "F7-T3": "F7-T7",
    "T3-T5": "T7-P7",
    "T5-O1": "P7-O1",
    "F8-T4": "F8-T8",
    "T4-T6": "T8-P8",
    "T6-O2": "P8-O2",
}
TEMPORAL4_SOURCE_CHANNELS = tuple(
    source
    for source in CERIBELL8_SOURCE_CHANNELS
    if LEGACY_BIPOLAR_NAMES.get(source, source) in TEMPORAL4_CHANNELS
)
MONTAGE_CONFIGS = {
    "temporal4": {
        "channels": TEMPORAL4_CHANNELS,
        "source_channels": TEMPORAL4_SOURCE_CHANNELS,
        "electrode_pairs": TEMPORAL4_ELECTRODE_PAIRS,
        "feature_schema_id": FEATURE_SCHEMA_ID,
        "feature_dim": 40,
        "extractor": extract_robust_features,
    },
    "ceribell8": {
        "channels": CERIBELL8_CHANNELS,
        "source_channels": CERIBELL8_SOURCE_CHANNELS,
        "electrode_pairs": CERIBELL8_ELECTRODE_PAIRS,
        "feature_schema_id": CERIBELL_FEATURE_SCHEMA_ID,
        "feature_dim": CERIBELL_FEATURE_COUNT,
        "extractor": extract_ceribell_features,
    },
}
# Backward-compatible names used by existing callers and tests.
TARGET_CHANNELS = TEMPORAL4_CHANNELS
TARGET_ELECTRODE_PAIRS = TEMPORAL4_ELECTRODE_PAIRS
TARGET_RATE_HZ = 256
WINDOW_SECONDS = 1.0
SEIZURE_LABELS = frozenset(("bckg", "fnsz", "gnsz", "cpsz", "tcsz"))


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output", type=Path, required=True, help="WindowBatch NPZ output")
    parser.add_argument("--audit-output", type=Path, required=True, help="conversion audit JSON output")
    parser.add_argument("--limit-records", type=int, help="process at most this many records")
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument(
        "--montage",
        choices=tuple(MONTAGE_CONFIGS),
        default="temporal4",
        help="Output channel/feature configuration",
    )
    return parser.parse_args()


def _montage_config(montage):
    try:
        return MONTAGE_CONFIGS[montage]
    except KeyError as error:
        choices = ", ".join(MONTAGE_CONFIGS)
        raise ValueError(f"montage must be one of: {choices}") from error


def _normalize_label(label):
    value = str(label).upper().strip()
    value = value.removeprefix("EEG ").removesuffix("-REF").removesuffix("-LE")
    value = re.sub(r"\s*-\s*", "-", value)
    return LEGACY_BIPOLAR_NAMES.get(value, value)


def _scale_to_uv(dimension):
    scales = {"UV": 1.0, "µV": 1.0, "MV": 1000.0, "V": 1_000_000.0}
    key = str(dimension).strip().replace("μ", "µ").upper().replace("Μ", "µ")
    if key not in scales:
        raise ValueError(f"unsupported EDF physical dimension: {dimension!r}")
    return scales[key]


def discover_records(data_root):
    """Return EDF records with their required ordinary artifact annotation CSV."""

    data_root = Path(data_root)
    records = []
    for montage in MONTAGES:
        montage_dir = data_root / "edf" / montage
        if not montage_dir.is_dir():
            continue
        for edf_path in sorted(montage_dir.glob("*.edf")):
            annotation_path = edf_path.with_suffix(".csv")
            if annotation_path.is_file():
                records.append((montage, edf_path, annotation_path))
    return tuple(records)


def _discovery_audit(data_root):
    data_root = Path(data_root)
    edf_paths = []
    ordinary_csv_paths = []
    seizure_csv_paths = []
    montage_edf_counts = {}
    for montage in MONTAGES:
        montage_dir = data_root / "edf" / montage
        montage_edfs = sorted(montage_dir.glob("*.edf")) if montage_dir.is_dir() else []
        montage_csvs = sorted(montage_dir.glob("*.csv")) if montage_dir.is_dir() else []
        edf_paths.extend(montage_edfs)
        montage_edf_counts[montage] = len(montage_edfs)
        ordinary_csv_paths.extend(
            path for path in montage_csvs if not path.stem.endswith("_seiz")
        )
        seizure_csv_paths.extend(
            path for path in montage_csvs if path.stem.endswith("_seiz")
        )

    edf_set = {path.resolve() for path in edf_paths}
    ordinary_set = {path.resolve() for path in ordinary_csv_paths}
    missing_ordinary_csv = [
        str(path) for path in edf_paths if path.with_suffix(".csv").resolve() not in ordinary_set
    ]
    orphan_ordinary_csv = [
        str(path) for path in ordinary_csv_paths if path.with_suffix(".edf").resolve() not in edf_set
    ]
    orphan_seizure_csv = [
        str(path)
        for path in seizure_csv_paths
        if path.with_name(path.stem.removesuffix("_seiz") + ".edf").resolve() not in edf_set
    ]
    return {
        "edf_files": len(edf_paths),
        "ordinary_csv_files": len(ordinary_csv_paths),
        "seizure_csv_files": len(seizure_csv_paths),
        "montage_edf_counts": montage_edf_counts,
        "missing_ordinary_csv": missing_ordinary_csv,
        "orphan_ordinary_csv": orphan_ordinary_csv,
        "orphan_seizure_csv": orphan_seizure_csv,
    }


def _read_annotations(path):
    """Read NEDC CSV v1 annotations, ignoring its comment preamble."""

    rows = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        lines = (line for line in handle if not line.lstrip().startswith("#"))
        reader = csv.DictReader(lines)
        required_fields = {"channel", "start_time", "stop_time", "label", "confidence"}
        if reader.fieldnames is None or not required_fields.issubset(reader.fieldnames):
            raise ValueError(f"{path} is missing required annotation CSV fields")
        for row in reader:
            if not row:
                continue
            try:
                start = float(row["start_time"])
                stop = float(row["stop_time"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"invalid annotation row in {path}: {row}") from error
            label = str(row.get("label", "")).strip().lower()
            channel = _normalize_label(row.get("channel", ""))
            if start < 0 or stop <= start or not label:
                raise ValueError(f"invalid annotation interval in {path}: {row}")
            rows.append((channel, start, stop, label))
    return tuple(rows)


def _annotations_clipped_to_duration(path, duration_seconds, seizure_csv=False):
    """Return annotations clipped to the EDF's half-open time domain and audit data."""

    rows = _read_annotations(path)
    duration_seconds = float(duration_seconds)
    if duration_seconds <= 0:
        raise ValueError("EDF duration must be positive")
    clipped = []
    out_of_bounds_rows = 0
    maximum_overrun_seconds = 0.0
    for channel, start, stop, label in rows:
        if seizure_csv and label not in SEIZURE_LABELS:
            raise ValueError(f"unexpected seizure label {label!r} in {path}")
        if stop > duration_seconds:
            out_of_bounds_rows += 1
            maximum_overrun_seconds = max(maximum_overrun_seconds, stop - duration_seconds)
        start, stop = min(start, duration_seconds), min(stop, duration_seconds)
        if stop > start:
            clipped.append((channel, start, stop, label))
    return tuple(clipped), {
        "annotation_rows": len(rows),
        "out_of_bounds_rows": out_of_bounds_rows,
        "maximum_overrun_seconds": maximum_overrun_seconds,
    }


def _interval_overlap(starts, ends, interval_start, interval_stop):
    return np.maximum(0.0, np.minimum(ends, interval_stop) - np.maximum(starts, interval_start))


def window_artifact_labels(
    window_count,
    annotations,
    window_seconds=WINDOW_SECONDS,
    montage="temporal4",
):
    """Label a window if one target montage channel has >= 0.5 seconds artifact."""

    target_channels = _montage_config(montage)["channels"]
    starts = np.arange(window_count, dtype=float) * window_seconds
    ends = starts + window_seconds
    labels = np.zeros(window_count, dtype=np.int8)
    for channel in target_channels:
        intervals = sorted(
            (start, stop)
            for annotation_channel, start, stop, label in annotations
            if LEGACY_BIPOLAR_NAMES.get(annotation_channel, annotation_channel) == channel
            and label != "bckg"
        )
        merged = []
        for start, stop in intervals:
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], stop))
            else:
                merged.append((start, stop))
        coverage = sum(
            (_interval_overlap(starts, ends, start, stop) for start, stop in merged),
            start=np.zeros(window_count, dtype=float),
        )
        labels[coverage >= 0.5] = 1
    return labels


def seizure_overlap_mask(window_count, seizure_annotations, window_seconds=WINDOW_SECONDS):
    """Mask every full window touched by any non-background seizure annotation."""

    starts = np.arange(window_count, dtype=float) * window_seconds
    ends = starts + window_seconds
    excluded = np.zeros(window_count, dtype=bool)
    for _channel, start, stop, label in seizure_annotations:
        if label != "bckg":
            excluded |= _interval_overlap(starts, ends, start, stop) > 0.0
    return excluded


def _electrode_indices(reader, path, electrode_pairs=TARGET_ELECTRODE_PAIRS):
    labels = [_normalize_label(label) for label in reader.getSignalLabels()]
    indices = {}
    for left, right in electrode_pairs:
        for electrode in (left, right):
            if electrode not in indices:
                try:
                    indices[electrode] = labels.index(electrode)
                except ValueError as error:
                    raise ValueError(f"{path} is missing reference electrode {electrode}") from error
    rates = {float(reader.getSampleFrequency(index)) for index in indices.values()}
    if len(rates) != 1 or next(iter(rates)) <= 0:
        raise ValueError(f"{path} target electrodes must share one positive sampling rate")
    sample_counts = {int(reader.getNSamples()[index]) for index in indices.values()}
    if len(sample_counts) != 1:
        raise ValueError(f"{path} target electrodes have inconsistent sample counts")
    scales = {electrode: _scale_to_uv(reader.getPhysicalDimension(index)) for electrode, index in indices.items()}
    return indices, scales, next(iter(rates)), next(iter(sample_counts))


def read_resampled_bipolar_signals(path, montage="temporal4"):
    """Read EDF references, form the selected bipolars, and resample to 256 Hz."""

    try:
        import pyedflib
    except ImportError as error:
        raise RuntimeError("pyedflib is required to convert TUAR EDF files") from error

    electrode_pairs = _montage_config(montage)["electrode_pairs"]
    reader = pyedflib.EdfReader(str(path))
    try:
        indices, scales, source_rate_hz, source_samples = _electrode_indices(
            reader, path, electrode_pairs
        )
        electrodes = {
            name: np.asarray(reader.readSignal(index), dtype=np.float64) * scales[name]
            for name, index in indices.items()
        }
        bipolar = np.column_stack(
            [electrodes[left] - electrodes[right] for left, right in electrode_pairs]
        )
        duration_seconds = float(reader.getFileDuration())
    finally:
        reader.close()
    ratio = Fraction(TARGET_RATE_HZ / source_rate_hz).limit_denominator()
    resampled = resample_poly(bipolar, ratio.numerator, ratio.denominator, axis=0, padtype="line")
    return resampled, source_rate_hz, source_samples, duration_seconds


def _patient_id(edf_path):
    # TUAR record basenames encode the anonymized patient token before `_s###`.
    return f"tuar::{edf_path.stem.split('_s', 1)[0]}"


def convert_tuar(
    data_root=DEFAULT_DATA_ROOT,
    output=None,
    audit_output=None,
    limit_records=None,
    progress_every=0,
    montage="temporal4",
):
    """Convert all annotated TUAR records, returning the saved ``WindowBatch``."""

    if output is None or audit_output is None:
        raise ValueError("output and audit_output are required")
    if limit_records is not None and limit_records <= 0:
        raise ValueError("limit_records must be positive")
    if progress_every < 0:
        raise ValueError("progress_every must be non-negative")
    montage_config = _montage_config(montage)
    discovery_audit = _discovery_audit(data_root)
    pairing_errors = sum(
        len(discovery_audit[name])
        for name in (
            "missing_ordinary_csv",
            "orphan_ordinary_csv",
            "orphan_seizure_csv",
        )
    )
    if pairing_errors:
        raise ValueError("TUAR EDF/CSV discovery found unpaired files")
    records = discover_records(data_root)
    discovered_record_count = len(records)
    if limit_records is not None:
        records = records[:limit_records]
    if not records:
        raise ValueError("no EDF records with ordinary CSV annotations were found")

    feature_parts, label_parts, patient_parts, record_parts, start_parts = [], [], [], [], []
    record_audits = []
    for record_index, (source_montage, edf_path, artifact_csv) in enumerate(
        records, start=1
    ):
        signals, source_rate_hz, source_samples, duration_seconds = (
            read_resampled_bipolar_signals(edf_path, montage=montage)
        )
        window_count = signals.shape[0] // TARGET_RATE_HZ
        features = montage_config["extractor"](
            signals[: window_count * TARGET_RATE_HZ], TARGET_RATE_HZ
        ).astype(np.float32, copy=False)
        if features.shape[1] != montage_config["feature_dim"]:
            raise ValueError(
                f"{edf_path} produced {features.shape[1]} features; "
                f"expected {montage_config['feature_dim']} for {montage}"
            )
        artifact_annotations, artifact_annotation_audit = _annotations_clipped_to_duration(
            artifact_csv, duration_seconds
        )
        seizure_csv = edf_path.with_name(f"{edf_path.stem}_seiz.csv")
        if seizure_csv.is_file():
            seizure_annotations, seizure_annotation_audit = _annotations_clipped_to_duration(
                seizure_csv, duration_seconds, seizure_csv=True
            )
        else:
            seizure_annotations = ()
            seizure_annotation_audit = {
                "annotation_rows": 0,
                "out_of_bounds_rows": 0,
                "maximum_overrun_seconds": 0.0,
            }
        labels = window_artifact_labels(
            window_count, artifact_annotations, montage=montage
        )
        seizure_excluded = seizure_overlap_mask(window_count, seizure_annotations)
        retained = ~seizure_excluded
        patient_id = _patient_id(edf_path)
        record_id = f"{source_montage}::{edf_path.name}"
        starts = np.arange(window_count, dtype=float)
        feature_parts.append(features[retained])
        label_parts.append(labels[retained])
        patient_parts.append(np.full(retained.sum(), patient_id))
        record_parts.append(np.full(retained.sum(), record_id))
        start_parts.append(starts[retained])
        artifact_label_counts = Counter(label for _channel, _start, _stop, label in artifact_annotations)
        seizure_label_counts = Counter(label for _channel, _start, _stop, label in seizure_annotations)
        record_audits.append({
            "montage": source_montage, "edf": str(edf_path), "artifact_csv": str(artifact_csv),
            "seizure_csv": str(seizure_csv) if seizure_csv.is_file() else None,
            "patient_id": patient_id, "record_id": record_id,
            "source_sampling_rate_hz": source_rate_hz, "source_samples": source_samples,
            "edf_duration_seconds": duration_seconds, "resampled_samples": int(signals.shape[0]),
            "complete_windows": int(window_count), "excluded_seizure_windows": int(seizure_excluded.sum()),
            "artifact_positive_windows_excluded_by_seizure": int(labels[seizure_excluded].sum()),
            "retained_windows": int(retained.sum()), "positive_artifact_windows": int(labels[retained].sum()),
            "artifact_annotation_rows": artifact_annotation_audit["annotation_rows"],
            "artifact_annotation_out_of_bounds_rows": artifact_annotation_audit["out_of_bounds_rows"],
            "artifact_annotation_maximum_overrun_seconds": artifact_annotation_audit["maximum_overrun_seconds"],
            "seizure_annotation_rows": seizure_annotation_audit["annotation_rows"],
            "seizure_annotation_out_of_bounds_rows": seizure_annotation_audit["out_of_bounds_rows"],
            "seizure_annotation_maximum_overrun_seconds": seizure_annotation_audit["maximum_overrun_seconds"],
            "artifact_label_counts": dict(sorted(artifact_label_counts.items())),
            "seizure_label_counts": dict(sorted(seizure_label_counts.items())),
        })
        if progress_every and (
            record_index % progress_every == 0 or record_index == len(records)
        ):
            print(
                f"processed {record_index}/{len(records)} records; "
                f"retained windows={sum(part.shape[0] for part in label_parts)}",
                flush=True,
            )

    if not any(part.shape[0] for part in feature_parts):
        raise ValueError("all discovered windows overlap non-background seizure annotations")
    batch = WindowBatch(
        np.concatenate(feature_parts),
        np.concatenate(label_parts),
        np.concatenate(patient_parts),
        np.concatenate(record_parts),
        np.concatenate(start_parts),
        WINDOW_SECONDS,
        montage_config["feature_schema_id"],
    )
    output, audit_output = Path(output), Path(audit_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    audit_output.parent.mkdir(parents=True, exist_ok=True)
    batch.to_npz(output)
    artifact_label_counts = Counter()
    seizure_label_counts = Counter()
    for record in record_audits:
        artifact_label_counts.update(record["artifact_label_counts"])
        seizure_label_counts.update(record["seizure_label_counts"])
    source_rate_counts = Counter(
        str(record["source_sampling_rate_hz"]) for record in record_audits
    )
    selected_montage_counts = Counter(record["montage"] for record in record_audits)
    positive_windows = int(batch.labels.sum())
    audit_payload = {
        "data_root": str(Path(data_root).resolve()),
        "montage": montage,
        "channel_order": list(montage_config["channels"]),
        "reference_electrode_pairs": [
            list(pair) for pair in montage_config["electrode_pairs"]
        ],
        "channel_mapping": dict(
            zip(
                montage_config["source_channels"],
                montage_config["channels"],
            )
        ),
        "feature_dim": montage_config["feature_dim"],
        "target_sampling_rate_hz": TARGET_RATE_HZ,
        "window_seconds": WINDOW_SECONDS,
        "artifact_overlap_threshold_seconds": 0.5,
        "seizure_exclusion_policy": "exclude any window overlapping a non-bckg seizure interval",
        "feature_schema_id": montage_config["feature_schema_id"],
        "discovery": discovery_audit,
        "discovered_records": discovered_record_count,
        "selected_records": len(records),
        "limit_records": limit_records,
        "patients": len({record["patient_id"] for record in record_audits}),
        "selected_montage_counts": dict(sorted(selected_montage_counts.items())),
        "source_sampling_rate_hz_distribution": dict(sorted(source_rate_counts.items())),
        "complete_windows_before_seizure_exclusion": sum(
            record["complete_windows"] for record in record_audits
        ),
        "excluded_seizure_windows": sum(
            record["excluded_seizure_windows"] for record in record_audits
        ),
        "artifact_positive_windows_excluded_by_seizure": sum(
            record["artifact_positive_windows_excluded_by_seizure"]
            for record in record_audits
        ),
        "retained_windows": batch.size,
        "positive_artifact_windows": positive_windows,
        "negative_artifact_windows": int(batch.size - positive_windows),
        "artifact_positive_fraction": float(positive_windows / batch.size),
        "edf_duration_seconds": float(
            sum(record["edf_duration_seconds"] for record in record_audits)
        ),
        "artifact_annotation_rows": sum(
            record["artifact_annotation_rows"] for record in record_audits
        ),
        "artifact_annotation_out_of_bounds_rows": sum(
            record["artifact_annotation_out_of_bounds_rows"] for record in record_audits
        ),
        "artifact_annotation_maximum_overrun_seconds": max(
            record["artifact_annotation_maximum_overrun_seconds"]
            for record in record_audits
        ),
        "artifact_label_counts": dict(sorted(artifact_label_counts.items())),
        "seizure_annotation_rows": sum(
            record["seizure_annotation_rows"] for record in record_audits
        ),
        "seizure_label_counts": dict(sorted(seizure_label_counts.items())),
        "records": record_audits,
    }
    audit_output.write_text(
        json.dumps(audit_payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    return batch


def main():
    args = _parse_args()
    batch = convert_tuar(
        args.data_root,
        args.output,
        args.audit_output,
        args.limit_records,
        args.progress_every,
        args.montage,
    )
    print(f"saved {batch.size} windows to {args.output}")


if __name__ == "__main__":
    main()
