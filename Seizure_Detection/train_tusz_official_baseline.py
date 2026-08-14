"""Train an 80-feature seizure baseline on the official TUSZ partitions."""

import argparse
from bisect import bisect_left
import csv
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np

try:
    from .optimized_pipeline.calibration import PlattCalibrator
    from .optimized_pipeline.contracts import WindowBatch
    from .optimized_pipeline.metrics import (
        event_metrics,
        labels_to_intervals,
        probability_metrics,
        window_metrics,
    )
    from .optimized_pipeline.modeling import (
        ArtifactAwareDetector,
        create_xgboost_classifier,
    )
    from .optimized_pipeline.postprocessing import Interval, build_alarm_intervals
    from .optimized_pipeline.selection import select_seizure_only_alarm_config
except ImportError:
    from optimized_pipeline.calibration import PlattCalibrator
    from optimized_pipeline.contracts import WindowBatch
    from optimized_pipeline.metrics import (
        event_metrics,
        labels_to_intervals,
        probability_metrics,
        window_metrics,
    )
    from optimized_pipeline.modeling import (
        ArtifactAwareDetector,
        create_xgboost_classifier,
    )
    from optimized_pipeline.postprocessing import Interval, build_alarm_intervals
    from optimized_pipeline.selection import select_seizure_only_alarm_config


def _parse_args():
    parser = argparse.ArgumentParser()
    for split in ("train", "dev", "eval"):
        parser.add_argument(f"--{split}-data", required=True)
        parser.add_argument(f"--{split}-durations", required=True)
    parser.add_argument(
        "--events-csv",
        required=True,
        help="Exact TUSZ event table produced by audit_tusz_integration.py",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--minimum-event-sensitivity", type=float, default=0.8)
    parser.add_argument("--maximum-alarm-duty-cycle", type=float, default=0.1)
    parser.add_argument("--early-detection-tolerance-seconds", type=float, default=30.0)
    parser.add_argument("--positive-class-weight", type=float)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--n-jobs", type=int, default=-1)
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


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _load_durations(path):
    values = json.loads(Path(path).read_text(encoding="utf-8"))
    durations = {str(key): float(value) for key, value in values.items()}
    if not durations or any(value <= 0 for value in durations.values()):
        raise ValueError(f"invalid record durations: {path}")
    return durations


def _load_event_table(path, split):
    rows = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "split",
            "patient_id",
            "record_id",
            "start_seconds",
            "stop_seconds",
        }
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"event CSV is missing required columns: {path}")
        for row in reader:
            if str(row["split"]).strip() != split:
                continue
            start = float(row["start_seconds"])
            stop = float(row["stop_seconds"])
            if not np.isfinite([start, stop]).all() or stop <= start:
                raise ValueError(f"invalid event interval in {path}: {row}")
            rows.append(
                {
                    "patient_id": str(row["patient_id"]),
                    "record_id": str(row["record_id"]),
                    "interval": Interval(str(row["record_id"]), start, stop),
                }
            )
    return rows


def _batch_identity(batch, source_durations):
    if batch.size == 0:
        raise ValueError("window batch must not be empty")
    boundaries = np.flatnonzero(
        (batch.patient_ids[1:] != batch.patient_ids[:-1])
        | (batch.record_ids[1:] != batch.record_ids[:-1])
    ) + 1
    groups = np.split(np.arange(batch.size), boundaries)
    patients = set()
    records = set()
    record_durations = {}
    expected_duration_keys = set()
    for indices in groups:
        patient_id = str(batch.patient_ids[indices[0]])
        record_id = str(batch.record_ids[indices[0]])
        if record_id in records:
            raise ValueError(f"record ID is not globally unique and contiguous: {record_id}")
        records.add(record_id)
        patients.add(patient_id)
        source_key = f"{patient_id}::{record_id}"
        if source_key not in source_durations:
            raise ValueError(f"missing duration for {source_key}")
        expected_duration_keys.add(source_key)
        record_durations[record_id] = source_durations[source_key]
    unexpected = set(source_durations) - expected_duration_keys
    if unexpected:
        raise ValueError(
            "duration map contains streams absent from the batch: "
            + ", ".join(sorted(unexpected)[:5])
        )
    return patients, records, record_durations


def _load_training_arrays(path, source_durations):
    """Load train features without retaining per-window identity strings."""

    with np.load(path, allow_pickle=False) as archive:
        labels = archive["labels"]
        patient_ids = archive["patient_ids"]
        record_ids = archive["record_ids"]
        if labels.ndim != 1 or patient_ids.shape != labels.shape or record_ids.shape != labels.shape:
            raise ValueError("training labels and identity arrays are not aligned")
        if not np.isin(labels, [0, 1]).all() or np.unique(labels).size != 2:
            raise ValueError("training labels must contain both binary classes")

        boundaries = np.flatnonzero(
            (patient_ids[1:] != patient_ids[:-1])
            | (record_ids[1:] != record_ids[:-1])
        ) + 1
        group_starts = np.concatenate((np.asarray([0]), boundaries))
        group_patients = [str(value) for value in patient_ids[group_starts]]
        group_records = [str(value) for value in record_ids[group_starts]]
        patients = set(group_patients)
        records = set(group_records)
        if len(records) != len(group_records):
            raise ValueError("training record IDs are not globally unique and contiguous")
        expected_duration_keys = {
            f"{patient_id}::{record_id}"
            for patient_id, record_id in zip(group_patients, group_records)
        }
        if set(source_durations) != expected_duration_keys:
            raise ValueError("training duration keys do not exactly match NPZ streams")
        record_durations = {
            record_id: source_durations[f"{patient_id}::{record_id}"]
            for patient_id, record_id in zip(group_patients, group_records)
        }
        schema_id = str(archive["feature_schema_id"])
        window_seconds = float(archive["window_seconds"])
        del patient_ids, record_ids, boundaries, group_starts
        gc.collect()

        features = archive["features"]
        if features.ndim != 2 or features.shape[0] != labels.size:
            raise ValueError("training features and labels are not aligned")
        for offset in range(0, features.shape[0], 100_000):
            if not np.isfinite(features[offset : offset + 100_000]).all():
                raise ValueError(f"training features are non-finite near row {offset}")
    return (
        features,
        labels,
        schema_id,
        window_seconds,
        patients,
        records,
        record_durations,
    )


def _validate_event_rows(rows, patients, records, record_durations, split):
    if not rows:
        raise ValueError(f"{split} event table must not be empty")
    for row in rows:
        event = row["interval"]
        if row["patient_id"] not in patients or row["record_id"] not in records:
            raise ValueError(f"{split} event is absent from its NPZ: {row}")
        if event.start_seconds < 0 or event.end_seconds > record_durations[event.record_id]:
            raise ValueError(f"{split} event exceeds record duration: {event}")


def _predict_positive(model, features):
    probabilities = np.asarray(model.predict_proba(features), dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] != 2:
        raise ValueError("predict_proba must return shape (windows, 2)")
    return probabilities[:, 1].copy()


def _evaluate(
    batch,
    probability,
    record_durations,
    alarm_config,
    tolerance_seconds,
    true_events=None,
):
    artifact_probability = np.zeros(batch.size, dtype=float)
    alarms = build_alarm_intervals(
        probability,
        artifact_probability,
        batch.record_ids,
        batch.starts_seconds,
        batch.window_seconds,
        alarm_config,
    )
    events = (
        labels_to_intervals(
            batch.labels,
            batch.record_ids,
            batch.starts_seconds,
            batch.window_seconds,
        )
        if true_events is None
        else sorted(true_events)
    )
    event_result = event_metrics(events, alarms, record_durations, tolerance_seconds)
    predictions = probability >= alarm_config.seizure_threshold
    return (
        events,
        alarms,
        event_result,
        window_metrics(batch.labels, predictions),
        probability_metrics(
            batch.labels,
            probability,
            threshold=alarm_config.seizure_threshold,
        ),
    )


def _event_diagnostics(events, alarms, tolerance_seconds, patient_by_record):
    alarms = sorted(alarms)
    indices_by_record = {}
    starts_by_record = {}
    for index, alarm in enumerate(alarms):
        indices_by_record.setdefault(alarm.record_id, []).append(index)
        starts_by_record.setdefault(alarm.record_id, []).append(alarm.start_seconds)
    unmatched = set(range(len(alarms)))
    rows = []
    for event_index, event in enumerate(sorted(events), start=1):
        record_indices = indices_by_record.get(event.record_id, ())
        record_starts = starts_by_record.get(event.record_id, ())
        position = bisect_left(
            record_starts, event.start_seconds - tolerance_seconds
        )
        match = None
        while position < len(record_indices):
            alarm_index = record_indices[position]
            if alarms[alarm_index].start_seconds >= event.end_seconds:
                break
            if alarm_index in unmatched:
                match = alarm_index
                break
            position += 1
        detected = match is not None
        if detected:
            unmatched.remove(match)
        duration = event.end_seconds - event.start_seconds
        rows.append(
            {
                "event_index": event_index,
                "patient_id": patient_by_record[event.record_id],
                "record_id": event.record_id,
                "start_seconds": event.start_seconds,
                "end_seconds": event.end_seconds,
                "duration_seconds": duration,
                "duration_bin": _duration_bin(duration),
                "detected": detected,
                "matched_alarm_start_seconds": (
                    alarms[match].start_seconds if detected else None
                ),
                "detection_latency_seconds": (
                    alarms[match].start_seconds - event.start_seconds
                    if detected
                    else None
                ),
            }
        )
    return rows


def _duration_bin(duration_seconds):
    if duration_seconds <= 10.0:
        return "le_10_seconds"
    if duration_seconds <= 30.0:
        return "gt_10_le_30_seconds"
    if duration_seconds <= 60.0:
        return "gt_30_le_60_seconds"
    return "gt_60_seconds"


def _duration_metrics(event_rows):
    result = {}
    for name in (
        "le_10_seconds",
        "gt_10_le_30_seconds",
        "gt_30_le_60_seconds",
        "gt_60_seconds",
    ):
        rows = [row for row in event_rows if row["duration_bin"] == name]
        detected = [row for row in rows if row["detected"]]
        latencies = [row["detection_latency_seconds"] for row in detected]
        result[name] = {
            "events": len(rows),
            "detected_events": len(detected),
            "missed_events": len(rows) - len(detected),
            "event_sensitivity": len(detected) / len(rows) if rows else None,
            "median_detection_latency_seconds": (
                float(np.median(latencies)) if latencies else None
            ),
        }
    return result


def _per_patient_metrics(
    batch,
    probability,
    record_durations,
    alarm_config,
    tolerance_seconds,
    true_events,
    patient_by_record,
):
    result = {}
    for patient_id in sorted(set(batch.patient_ids)):
        indices = np.flatnonzero(batch.patient_ids == patient_id)
        patient_records = set(batch.record_ids[indices])
        patient_durations = {
            record_id: record_durations[record_id] for record_id in patient_records
        }
        artifact_probability = np.zeros(indices.size, dtype=float)
        alarms = build_alarm_intervals(
            probability[indices],
            artifact_probability,
            batch.record_ids[indices],
            batch.starts_seconds[indices],
            batch.window_seconds,
            alarm_config,
        )
        events = [
            event
            for event in true_events
            if patient_by_record[event.record_id] == str(patient_id)
        ]
        result[str(patient_id)] = {
            "event": event_metrics(
                events, alarms, patient_durations, tolerance_seconds
            ).to_dict(),
            "window": window_metrics(
                batch.labels[indices],
                probability[indices] >= alarm_config.seizure_threshold,
            ).to_dict(),
        }
    return result


def _macro_metrics(per_patient):
    positive_patient_sensitivity = [
        values["event"]["event_sensitivity"]
        for values in per_patient.values()
        if values["event"]["events"] > 0
    ]
    false_alarm_rates = [
        values["event"]["false_alarms_per_hour"]
        for values in per_patient.values()
    ]
    return {
        "event_sensitivity_positive_patients": (
            float(np.mean(positive_patient_sensitivity))
            if positive_patient_sensitivity
            else None
        ),
        "false_alarms_per_hour_all_patients": (
            float(np.mean(false_alarm_rates)) if false_alarm_rates else None
        ),
        "positive_patient_count": len(positive_patient_sensitivity),
        "patient_count": len(false_alarm_rates),
    }


def _save_predictions(path, batch, probability):
    np.savez_compressed(
        path,
        seizure_probability=np.asarray(probability, dtype=np.float32),
        labels=batch.labels,
        patient_ids=batch.patient_ids,
        record_ids=batch.record_ids,
        starts_seconds=batch.starts_seconds,
        window_seconds=np.asarray(batch.window_seconds),
        feature_schema_id=np.asarray(batch.feature_schema_id),
    )


def _log(message, started_at):
    elapsed = time.monotonic() - started_at
    print(f"[{elapsed:9.1f}s] {message}", flush=True)


def main():
    args = _parse_args()
    started_at = time.monotonic()
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    data_paths = {
        split: Path(getattr(args, f"{split}_data")).resolve()
        for split in ("train", "dev", "eval")
    }
    duration_paths = {
        split: Path(getattr(args, f"{split}_durations")).resolve()
        for split in ("train", "dev", "eval")
    }
    durations = {
        split: _load_durations(path) for split, path in duration_paths.items()
    }
    event_rows_by_split = {
        split: _load_event_table(args.events_csv, split)
        for split in ("train", "dev", "eval")
    }

    _log("loading official TUSZ train split", started_at)
    (
        train_features,
        train_labels,
        feature_schema_id,
        window_seconds,
        train_patients,
        train_records,
        train_record_durations,
    ) = _load_training_arrays(data_paths["train"], durations["train"])
    _validate_event_rows(
        event_rows_by_split["train"],
        train_patients,
        train_records,
        train_record_durations,
        "train",
    )
    training_summary = {
        "windows": int(train_labels.size),
        "positive_windows": int(train_labels.sum()),
        "patients": len(train_patients),
        "records": len(train_records),
        "events": len(event_rows_by_split["train"]),
    }
    model_parameters = {
        "n_estimators": args.n_estimators,
        "n_jobs": args.n_jobs,
        "tree_method": "hist",
    }
    if args.positive_class_weight is not None:
        model_parameters["scale_pos_weight"] = args.positive_class_weight
    model = create_xgboost_classifier(
        train_labels,
        random_state=args.random_state,
        **model_parameters,
    )
    _log("fitting seizure XGBoost on TUSZ train only", started_at)
    model.fit(train_features, train_labels)
    del train_features, train_labels
    gc.collect()

    _log("loading TUSZ dev for Platt calibration and operating-point selection", started_at)
    dev = WindowBatch.from_npz(data_paths["dev"])
    dev_patients, dev_records, dev_record_durations = _batch_identity(
        dev, durations["dev"]
    )
    if dev.feature_schema_id != feature_schema_id or dev.window_seconds != window_seconds:
        raise ValueError("train/dev feature schemas or window durations differ")
    overlap = train_patients & dev_patients
    if overlap:
        raise ValueError(f"train/dev patients overlap: {sorted(overlap)[:5]}")
    dev_events = [row["interval"] for row in event_rows_by_split["dev"]]
    _validate_event_rows(
        event_rows_by_split["dev"],
        dev_patients,
        dev_records,
        dev_record_durations,
        "dev",
    )
    dev_raw_probability = _predict_positive(model, dev.features)
    calibrator = PlattCalibrator().fit(dev_raw_probability, dev.labels)
    dev_probability = calibrator.transform(dev_raw_probability)
    del dev_raw_probability
    gc.collect()
    _log("selecting the frozen alarm configuration on TUSZ dev", started_at)
    alarm_config, dev_event_metrics = select_seizure_only_alarm_config(
        dev.labels,
        dev_probability,
        dev.record_ids,
        dev.starts_seconds,
        dev.window_seconds,
        dev_record_durations,
        minimum_event_sensitivity=args.minimum_event_sensitivity,
        maximum_alarm_duty_cycle=args.maximum_alarm_duty_cycle,
        early_detection_tolerance_seconds=args.early_detection_tolerance_seconds,
        true_events=dev_events,
    )
    detector = ArtifactAwareDetector(
        seizure_model=model,
        artifact_model=None,
        feature_schema_id=feature_schema_id,
        seizure_calibrator=calibrator,
        artifact_calibrator=PlattCalibrator(),
        alarm_config=alarm_config,
    )
    detector.save(output)
    _save_predictions(output / "dev_predictions.npz", dev, dev_probability)
    dev_probability_metrics = probability_metrics(
        dev.labels,
        dev_probability,
        threshold=alarm_config.seizure_threshold,
    )
    development_summary = {
        "windows": dev.size,
        "positive_windows": int(dev.labels.sum()),
        "patients": len(dev_patients),
        "records": len(dev_records),
        "events": len(dev_events),
    }
    del dev, dev_probability
    gc.collect()

    _log("loading TUSZ eval after all model and alarm settings are frozen", started_at)
    evaluation = WindowBatch.from_npz(data_paths["eval"])
    eval_patients, eval_records, eval_record_durations = _batch_identity(
        evaluation, durations["eval"]
    )
    if (
        evaluation.feature_schema_id != feature_schema_id
        or evaluation.window_seconds != window_seconds
    ):
        raise ValueError("train/eval feature schemas or window durations differ")
    if train_patients & eval_patients or dev_patients & eval_patients:
        raise ValueError("official TUSZ split patients overlap")
    eval_events = [row["interval"] for row in event_rows_by_split["eval"]]
    _validate_event_rows(
        event_rows_by_split["eval"],
        eval_patients,
        eval_records,
        eval_record_durations,
        "eval",
    )
    evaluation_summary = {
        "windows": evaluation.size,
        "positive_windows": int(evaluation.labels.sum()),
        "patients": len(eval_patients),
        "records": len(eval_records),
        "events": len(eval_events),
    }
    eval_probability = calibrator.transform(
        _predict_positive(model, evaluation.features)
    )
    _log("evaluating the frozen detector once on TUSZ eval", started_at)
    events, alarms, eval_event, eval_window, eval_probability_metrics = _evaluate(
        evaluation,
        eval_probability,
        eval_record_durations,
        alarm_config,
        args.early_detection_tolerance_seconds,
        true_events=eval_events,
    )
    patient_by_record = {}
    for patient_id, record_id in zip(evaluation.patient_ids, evaluation.record_ids):
        patient_by_record.setdefault(str(record_id), str(patient_id))
    event_rows = _event_diagnostics(
        events,
        alarms,
        args.early_detection_tolerance_seconds,
        patient_by_record,
    )
    per_patient = _per_patient_metrics(
        evaluation,
        eval_probability,
        eval_record_durations,
        alarm_config,
        args.early_detection_tolerance_seconds,
        eval_events,
        patient_by_record,
    )
    _save_predictions(output / "eval_predictions.npz", evaluation, eval_probability)
    (output / "eval_event_diagnostics.json").write_text(
        json.dumps(_json_safe(event_rows), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )

    metrics = {
        "experiment": {
            "dataset": "TUSZ v2.0.6",
            "feature_schema_id": feature_schema_id,
            "window_seconds": window_seconds,
            "random_state": args.random_state,
            "split_policy": {
                "fit": "official train only",
                "calibration_and_alarm_selection": "official dev only",
                "final_evaluation": "official eval, accessed after configuration freeze",
            },
            "early_detection_tolerance_seconds": args.early_detection_tolerance_seconds,
            "minimum_dev_event_sensitivity": args.minimum_event_sensitivity,
            "maximum_dev_alarm_duty_cycle": args.maximum_alarm_duty_cycle,
            "model_parameters": model.get_params(),
            "artifact_model": None,
            "event_annotation_source": str(Path(args.events_csv).resolve()),
        },
        "data": {
            "train": training_summary,
            "dev": development_summary,
            "eval": evaluation_summary,
        },
        "alarm_config": alarm_config.__dict__,
        "dev": {
            "event": dev_event_metrics.to_dict(),
            "probability": dev_probability_metrics.to_dict(),
        },
        "eval": {
            "event": eval_event.to_dict(),
            "window": eval_window.to_dict(),
            "probability": eval_probability_metrics.to_dict(),
            "duration_strata": _duration_metrics(event_rows),
            "patient_macro": _macro_metrics(per_patient),
            "per_patient": per_patient,
        },
    }
    metrics_path = output / "metrics.json"
    metrics_path.write_text(
        json.dumps(_json_safe(metrics), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    del evaluation, eval_probability
    gc.collect()

    _log("fingerprinting inputs and final artifacts", started_at)
    source_root = Path(__file__).resolve().parent
    source_files = [Path(__file__).resolve()]
    source_files.extend(sorted((source_root / "optimized_pipeline").glob("*.py")))
    artifact_paths = [
        output / "detector.json",
        output / "seizure_model.ubj",
        output / "dev_predictions.npz",
        output / "eval_predictions.npz",
        output / "eval_event_diagnostics.json",
        metrics_path,
    ]
    import xgboost

    manifest = {
        "format_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.monotonic() - started_at,
        "command": [sys.executable, *sys.argv],
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "xgboost": xgboost.__version__,
        },
        "inputs": {
            split: {
                "windows": _fingerprint(data_paths[split]),
                "durations": _fingerprint(duration_paths[split]),
            }
            for split in ("train", "dev", "eval")
        },
        "event_table": _fingerprint(args.events_csv),
        "source_files": {
            str(path.relative_to(source_root.parent)): _fingerprint(path)
            for path in source_files
        },
        "artifacts": {
            path.name: _fingerprint(path) for path in artifact_paths
        },
    }
    (output / "run_manifest.json").write_text(
        json.dumps(_json_safe(manifest), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    _log("TUSZ official-split baseline complete", started_at)
    print(
        json.dumps(
            _json_safe(
                {
                    "alarm_config": alarm_config.__dict__,
                    "dev_event": dev_event_metrics.to_dict(),
                    "eval_event": eval_event.to_dict(),
                    "eval_duration_strata": _duration_metrics(event_rows),
                    "output_dir": str(output),
                }
            ),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
