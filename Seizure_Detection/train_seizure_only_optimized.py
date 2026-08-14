"""Train and evaluate the optimized seizure-only baseline."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np

try:
    from .optimized_pipeline.contracts import WindowBatch
    from .optimized_pipeline.metrics import event_metrics, labels_to_intervals, window_metrics
    from .optimized_pipeline.postprocessing import build_alarm_intervals
    from .optimized_pipeline.train import train_seizure_only_detector
except ImportError:
    from optimized_pipeline.contracts import WindowBatch
    from optimized_pipeline.metrics import event_metrics, labels_to_intervals, window_metrics
    from optimized_pipeline.postprocessing import build_alarm_intervals
    from optimized_pipeline.train import train_seizure_only_detector


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seizure-data", required=True)
    parser.add_argument("--record-durations", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split-unit", choices=("patient", "record"), default="patient")
    parser.add_argument("--minimum-event-sensitivity", type=float, default=0.8)
    parser.add_argument("--maximum-alarm-duty-cycle", type=float, default=0.1)
    parser.add_argument("--early-detection-tolerance-seconds", type=float, default=30.0)
    parser.add_argument(
        "--positive-class-weight",
        type=float,
        help="Override XGBoost scale_pos_weight; default is negative/positive ratio",
    )
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def _file_fingerprint(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def main():
    args = _parse_args()
    batch = WindowBatch.from_npz(args.seizure_data)
    durations = json.loads(Path(args.record_durations).read_text(encoding="utf-8"))
    result = train_seizure_only_detector(
        batch,
        durations,
        split_unit=args.split_unit,
        random_state=args.random_state,
        minimum_event_sensitivity=args.minimum_event_sensitivity,
        maximum_alarm_duty_cycle=args.maximum_alarm_duty_cycle,
        early_detection_tolerance_seconds=args.early_detection_tolerance_seconds,
        seizure_model_parameters=(
            {"scale_pos_weight": args.positive_class_weight}
            if args.positive_class_weight is not None
            else None
        ),
    )
    output = Path(args.output_dir)
    result.detector.save(output)
    np.savez_compressed(
        output / "seizure_split_indices.npz",
        train=result.split_indices.train,
        validation=result.split_indices.validation,
        test=result.split_indices.test,
    )
    split_patients = {
        name: sorted(np.unique(batch.patient_ids[getattr(result.split_indices, name)]).tolist())
        for name in ("train", "validation", "test")
    }
    test = batch.subset(result.split_indices.test)
    per_patient = {}
    for patient_id in split_patients["test"]:
        patient = test.subset(np.flatnonzero(test.patient_ids == patient_id))
        stream_ids = [
            f"{patient_value}::{record_id}"
            for patient_value, record_id in zip(patient.patient_ids, patient.record_ids)
        ]
        patient_durations = {
            stream_id: float(durations[stream_id]) for stream_id in set(stream_ids)
        }
        seizure_probability, artifact_probability = result.detector.predict_probabilities(
            patient.features, patient.feature_schema_id
        )
        alarms = build_alarm_intervals(
            seizure_probability,
            artifact_probability,
            stream_ids,
            patient.starts_seconds,
            patient.window_seconds,
            result.detector.alarm_config,
        )
        events = labels_to_intervals(
            patient.labels, stream_ids, patient.starts_seconds, patient.window_seconds
        )
        predictions = (
            seizure_probability >= result.detector.alarm_config.seizure_threshold
        ).astype(int)
        per_patient[patient_id] = {
            "event": event_metrics(
                events,
                alarms,
                patient_durations,
                args.early_detection_tolerance_seconds,
            ).to_dict(),
            "window": window_metrics(patient.labels, predictions).to_dict(),
        }

    metrics = {
        "experiment": {
            "random_state": args.random_state,
            "split_unit": args.split_unit,
            "test_group_policy": "sorted group IDs plus fixed random seed; labels excluded",
            "train_validation_policy": "label-aware balance within development groups only",
            "event_matching_policy": "alarm onset from tolerance before onset through event end",
            "early_detection_tolerance_seconds": args.early_detection_tolerance_seconds,
            "minimum_event_sensitivity": args.minimum_event_sensitivity,
            "maximum_alarm_duty_cycle": args.maximum_alarm_duty_cycle,
            "positive_class_weight": result.detector.seizure_model.get_params()[
                "scale_pos_weight"
            ],
        },
        "validation_event": result.validation_event_metrics.to_dict(),
        "test_event": result.test_event_metrics.to_dict(),
        "test_window": result.test_window_metrics.to_dict(),
        "test_per_patient": per_patient,
        "split_patients": split_patients,
        "alarm_config": result.detector.alarm_config.__dict__,
    }
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    import xgboost

    source_root = Path(__file__).resolve().parent
    source_files = [Path(__file__).resolve()]
    source_files.extend(sorted((source_root / "optimized_pipeline").glob("*.py")))
    artifact_files = [
        output / "detector.json",
        output / "metrics.json",
        output / "seizure_model.ubj",
        output / "seizure_split_indices.npz",
    ]
    manifest = {
        "format_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv],
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "xgboost": xgboost.__version__,
        },
        "inputs": {
            "seizure_data": _file_fingerprint(args.seizure_data),
            "record_durations": _file_fingerprint(args.record_durations),
        },
        "source_files": {
            str(path.relative_to(source_root.parent)): _file_fingerprint(path)
            for path in source_files
        },
        "artifacts": {
            path.name: _file_fingerprint(path) for path in artifact_files
        },
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
