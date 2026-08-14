"""Train, freeze, and test the optimized artifact-aware seizure detector."""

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
    from .optimized_pipeline.postprocessing import (
        artifact_adjusted_probability,
        build_alarm_intervals,
    )
    from .optimized_pipeline.train import train_integrated_detector
except ImportError:
    from optimized_pipeline.contracts import WindowBatch
    from optimized_pipeline.metrics import event_metrics, labels_to_intervals, window_metrics
    from optimized_pipeline.postprocessing import (
        artifact_adjusted_probability,
        build_alarm_intervals,
    )
    from optimized_pipeline.train import train_integrated_detector


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seizure-data", required=True, help="Seizure WindowBatch NPZ")
    parser.add_argument("--artifact-data", required=True, help="Artifact WindowBatch NPZ")
    parser.add_argument(
        "--record-durations",
        required=True,
        help="JSON mapping globally unique seizure stream IDs to seconds",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split-unit", choices=("patient", "record"), default="patient")
    parser.add_argument("--minimum-event-sensitivity", type=float, default=0.8)
    parser.add_argument("--maximum-alarm-duty-cycle", type=float, default=0.1)
    parser.add_argument("--early-detection-tolerance-seconds", type=float, default=30.0)
    parser.add_argument(
        "--positive-class-weight",
        type=float,
        help="Override seizure XGBoost scale_pos_weight",
    )
    parser.add_argument(
        "--artifact-positive-class-weight",
        type=float,
        help="Override artifact XGBoost scale_pos_weight",
    )
    parser.add_argument("--seizure-audit", help="Optional seizure conversion audit JSON")
    parser.add_argument("--artifact-audit", help="Optional artifact conversion audit JSON")
    parser.add_argument(
        "--baseline-metrics",
        help="Optional seizure-only metrics JSON for a same-holdout comparison",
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


def _stream_ids(batch):
    return [
        f"{patient_id}::{record_id}"
        for patient_id, record_id in zip(batch.patient_ids, batch.record_ids)
    ]


def _split_patients(batch, split):
    return {
        name: sorted(np.unique(batch.patient_ids[getattr(split, name)]).tolist())
        for name in ("train", "validation", "test")
    }


def _evaluate_patient(detector, patient, durations, config, tolerance_seconds):
    stream_ids = _stream_ids(patient)
    patient_durations = {
        stream_id: float(durations[stream_id]) for stream_id in set(stream_ids)
    }
    seizure_probability, artifact_probability = detector.predict_probabilities(
        patient.features, patient.feature_schema_id
    )
    alarms = build_alarm_intervals(
        seizure_probability,
        artifact_probability,
        stream_ids,
        patient.starts_seconds,
        patient.window_seconds,
        config,
    )
    events = labels_to_intervals(
        patient.labels,
        stream_ids,
        patient.starts_seconds,
        patient.window_seconds,
    )
    adjusted_probability = artifact_adjusted_probability(
        seizure_probability,
        artifact_probability,
        artifact_suppression=config.artifact_suppression,
        seizure_override_threshold=config.seizure_override_threshold,
    )
    predictions = (adjusted_probability >= config.seizure_threshold).astype(int)
    return {
        "event": event_metrics(
            events,
            alarms,
            patient_durations,
            tolerance_seconds,
        ).to_dict(),
        "window": window_metrics(patient.labels, predictions).to_dict(),
    }


def _metric_deltas(current, baseline, fields):
    return {field: float(current[field] - baseline[field]) for field in fields}


def _baseline_comparison(path, seizure_test_patients, gated, ungated):
    if path is None:
        return None
    baseline = json.loads(Path(path).read_text(encoding="utf-8"))
    baseline_patients = sorted(baseline["split_patients"]["test"])
    if baseline_patients != sorted(seizure_test_patients):
        raise ValueError(
            "baseline test patients do not match the integrated seizure test split"
        )

    event_fields = (
        "event_sensitivity",
        "detected_events",
        "missed_events",
        "false_alarms",
        "false_alarms_per_hour",
        "alarm_duty_cycle",
        "median_detection_latency_seconds",
    )
    window_fields = ("sensitivity", "specificity", "precision", "f1")
    return {
        "baseline_metrics": _file_fingerprint(path),
        "test_patients_match": True,
        "baseline_test_event": baseline["test_event"],
        "baseline_test_window": baseline["test_window"],
        "gated_minus_baseline": {
            "event": _metric_deltas(gated["event"], baseline["test_event"], event_fields),
            "window": _metric_deltas(
                gated["window"], baseline["test_window"], window_fields
            ),
        },
        "ungated_minus_baseline": {
            "event": _metric_deltas(
                ungated["event"], baseline["test_event"], event_fields
            ),
            "window": _metric_deltas(
                ungated["window"], baseline["test_window"], window_fields
            ),
        },
    }


def main():
    args = _parse_args()
    seizure_batch = WindowBatch.from_npz(args.seizure_data)
    artifact_batch = WindowBatch.from_npz(args.artifact_data)
    record_durations = json.loads(
        Path(args.record_durations).read_text(encoding="utf-8")
    )
    result = train_integrated_detector(
        seizure_batch,
        artifact_batch,
        record_durations,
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
        artifact_model_parameters=(
            {"scale_pos_weight": args.artifact_positive_class_weight}
            if args.artifact_positive_class_weight is not None
            else None
        ),
        progress_callback=lambda message: print(message, flush=True),
    )

    output = Path(args.output_dir)
    result.detector.save(output)
    for source, split in result.split_indices.items():
        np.savez_compressed(
            output / f"{source}_split_indices.npz",
            train=split.train,
            validation=split.validation,
            test=split.test,
        )

    split_patients = {
        "seizure": _split_patients(seizure_batch, result.split_indices["seizure"]),
        "artifact": _split_patients(artifact_batch, result.split_indices["artifact"]),
    }
    seizure_test = seizure_batch.subset(result.split_indices["seizure"].test)
    per_patient = {}
    for patient_id in split_patients["seizure"]["test"]:
        patient = seizure_test.subset(
            np.flatnonzero(seizure_test.patient_ids == patient_id)
        )
        per_patient[patient_id] = {
            "gated": _evaluate_patient(
                result.detector,
                patient,
                record_durations,
                result.detector.alarm_config,
                args.early_detection_tolerance_seconds,
            ),
            "ungated": _evaluate_patient(
                result.detector,
                patient,
                record_durations,
                result.ungated_alarm_config,
                args.early_detection_tolerance_seconds,
            ),
        }

    gated_test = {
        "event": result.test_event_metrics.to_dict(),
        "window": result.test_window_metrics.to_dict(),
    }
    ungated_test = {
        "event": result.test_ungated_event_metrics.to_dict(),
        "window": result.test_ungated_window_metrics.to_dict(),
    }
    metrics = {
        "experiment": {
            "random_state": args.random_state,
            "split_unit": args.split_unit,
            "test_group_policy": "sorted group IDs plus fixed random seed; labels excluded",
            "train_validation_policy": "label-aware balance within development groups only",
            "selection_policy": "gated and ungated alarm settings selected on CHB-MIT validation only",
            "event_matching_policy": "alarm onset from tolerance before onset through event end",
            "early_detection_tolerance_seconds": args.early_detection_tolerance_seconds,
            "minimum_event_sensitivity": args.minimum_event_sensitivity,
            "maximum_alarm_duty_cycle": args.maximum_alarm_duty_cycle,
            "seizure_positive_class_weight": result.detector.seizure_model.get_params()[
                "scale_pos_weight"
            ],
            "artifact_positive_class_weight": result.detector.artifact_model.get_params()[
                "scale_pos_weight"
            ],
            "target_domain_artifact_truth_available": False,
            "interpretation": (
                "TUAR test measures source-domain artifact discrimination; CHB-MIT "
                "gated versus ungated measures alarm impact without artifact ground truth"
            ),
        },
        "dataset_counts": {
            "seizure": {
                "windows": seizure_batch.size,
                "positive_windows": int(seizure_batch.labels.sum()),
                "patients": int(np.unique(seizure_batch.patient_ids).size),
                "records": int(np.unique(seizure_batch.record_ids).size),
            },
            "artifact": {
                "windows": artifact_batch.size,
                "positive_windows": int(artifact_batch.labels.sum()),
                "patients": int(np.unique(artifact_batch.patient_ids).size),
                "records": int(np.unique(artifact_batch.record_ids).size),
            },
        },
        "validation": {
            "gated_event": result.validation_event_metrics.to_dict(),
            "ungated_event": result.validation_ungated_event_metrics.to_dict(),
            "artifact_probability": result.artifact_validation_probability_metrics.to_dict(),
        },
        "test": {
            "gated": gated_test,
            "ungated": ungated_test,
            "artifact_probability": result.artifact_test_probability_metrics.to_dict(),
        },
        "test_per_patient": per_patient,
        "split_patients": split_patients,
        "alarm_config": {
            "gated": result.detector.alarm_config.__dict__,
            "ungated": result.ungated_alarm_config.__dict__,
        },
    }
    comparison = _baseline_comparison(
        args.baseline_metrics,
        split_patients["seizure"]["test"],
        gated_test,
        ungated_test,
    )
    if comparison is not None:
        metrics["seizure_only_baseline_comparison"] = comparison

    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8"
    )

    import scipy
    import sklearn
    import xgboost

    source_root = Path(__file__).resolve().parent
    source_files = [Path(__file__).resolve()]
    source_files.extend(sorted((source_root / "optimized_pipeline").glob("*.py")))
    for optional_source in (
        source_root / "prepare_tuar_optimized.py",
        source_root / "prepare_chbmit_optimized.py",
    ):
        if optional_source.exists():
            source_files.append(optional_source.resolve())

    input_paths = {
        "seizure_data": args.seizure_data,
        "artifact_data": args.artifact_data,
        "record_durations": args.record_durations,
    }
    for name, path in (
        ("seizure_audit", args.seizure_audit),
        ("artifact_audit", args.artifact_audit),
        ("baseline_metrics", args.baseline_metrics),
    ):
        if path is not None:
            input_paths[name] = path

    artifact_files = [
        output / "artifact_model.ubj",
        output / "artifact_split_indices.npz",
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
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
        "inputs": {
            name: _file_fingerprint(path) for name, path in input_paths.items()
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
