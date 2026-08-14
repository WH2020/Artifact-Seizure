"""Run a paired, post-hoc artifact-suppression ablation on a saved detector."""

import argparse
from dataclasses import replace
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
    from .optimized_pipeline.modeling import ArtifactAwareDetector
    from .optimized_pipeline.postprocessing import (
        AlarmConfig,
        artifact_adjusted_probability,
        build_alarm_intervals,
    )
except ImportError:
    from optimized_pipeline.contracts import WindowBatch
    from optimized_pipeline.metrics import event_metrics, labels_to_intervals, window_metrics
    from optimized_pipeline.modeling import ArtifactAwareDetector
    from optimized_pipeline.postprocessing import (
        AlarmConfig,
        artifact_adjusted_probability,
        build_alarm_intervals,
    )


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seizure-data", required=True)
    parser.add_argument("--record-durations", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--split-indices", required=True)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest-output", required=True)
    parser.add_argument("--early-detection-tolerance-seconds", type=float, default=30.0)
    parser.add_argument("--minimum-event-sensitivity", type=float, default=0.8)
    parser.add_argument("--maximum-alarm-duty-cycle", type=float, default=0.1)
    parser.add_argument(
        "--suppressions",
        type=float,
        nargs="+",
        default=(0.0, 0.5, 0.75, 1.0),
    )
    return parser.parse_args()


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _fingerprint(path):
    path = Path(path).resolve()
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _strict_json_value(value):
    if isinstance(value, dict):
        return {key: _strict_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strict_json_value(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def _stream_ids(batch):
    return [
        f"{patient_id}::{record_id}"
        for patient_id, record_id in zip(batch.patient_ids, batch.record_ids)
    ]


def _score_summary(probabilities):
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.size == 0:
        return {"windows": 0}
    quantiles = np.quantile(probabilities, (0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99))
    return {
        "windows": int(probabilities.size),
        "mean": float(np.mean(probabilities)),
        "quantiles": {
            name: float(value)
            for name, value in zip(
                ("p10", "p25", "p50", "p75", "p90", "p95", "p99"),
                quantiles,
            )
        },
        "fraction_at_least_0_5": float(np.mean(probabilities >= 0.5)),
        "fraction_at_least_0_75": float(np.mean(probabilities >= 0.75)),
        "fraction_at_least_0_9": float(np.mean(probabilities >= 0.9)),
    }


def _evaluate(batch, durations, seizure_probability, artifact_probability, config, tolerance):
    stream_ids = _stream_ids(batch)
    subset_durations = {
        stream_id: float(durations[stream_id]) for stream_id in set(stream_ids)
    }
    alarms = build_alarm_intervals(
        seizure_probability,
        artifact_probability,
        stream_ids,
        batch.starts_seconds,
        batch.window_seconds,
        config,
    )
    events = labels_to_intervals(
        batch.labels, stream_ids, batch.starts_seconds, batch.window_seconds
    )
    adjusted = artifact_adjusted_probability(
        seizure_probability,
        artifact_probability,
        config.artifact_suppression,
        config.seizure_override_threshold,
    )
    predictions = adjusted >= config.seizure_threshold
    return {
        "event": event_metrics(events, alarms, subset_durations, tolerance).to_dict(),
        "threshold_window": window_metrics(batch.labels, predictions).to_dict(),
    }


def _eligible(result, minimum_sensitivity, maximum_duty_cycle):
    event = result["event"]
    return (
        event["event_sensitivity"] >= minimum_sensitivity
        and event["alarm_duty_cycle"] <= maximum_duty_cycle
    )


def main():
    args = _parse_args()
    if any(not 0.0 <= value <= 1.0 for value in args.suppressions):
        raise ValueError("all suppressions must be in [0, 1]")
    if len(set(args.suppressions)) != len(args.suppressions):
        raise ValueError("suppressions must be unique")

    input_paths = {
        "seizure_data": Path(args.seizure_data),
        "record_durations": Path(args.record_durations),
        "detector_metadata": Path(args.model_dir) / "detector.json",
        "seizure_model": Path(args.model_dir) / "seizure_model.ubj",
        "artifact_model": Path(args.model_dir) / "artifact_model.ubj",
        "split_indices": Path(args.split_indices),
        "metrics": Path(args.metrics),
        "source": Path(__file__).resolve(),
    }
    fingerprints_before = {
        name: _fingerprint(path) for name, path in input_paths.items()
    }

    batch = WindowBatch.from_npz(args.seizure_data)
    durations = json.loads(Path(args.record_durations).read_text(encoding="utf-8"))
    detector = ArtifactAwareDetector.load(args.model_dir)
    run_metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    with np.load(args.split_indices, allow_pickle=False) as split:
        validation = batch.subset(split["validation"])
        test = batch.subset(split["test"])

    base_config = AlarmConfig(**run_metrics["alarm_config"]["ungated"])
    if base_config.artifact_suppression != 0.0:
        raise ValueError("the comparison configuration must be ungated")
    validation_seizure, validation_artifact = detector.predict_probabilities(
        validation.features, validation.feature_schema_id
    )
    test_seizure, test_artifact = detector.predict_probabilities(
        test.features, test.feature_schema_id
    )

    validation_results = {}
    test_results = {}
    for suppression in args.suppressions:
        key = format(suppression, ".12g")
        config = replace(base_config, artifact_suppression=suppression)
        validation_results[key] = _evaluate(
            validation,
            durations,
            validation_seizure,
            validation_artifact,
            config,
            args.early_detection_tolerance_seconds,
        )
        test_results[key] = _evaluate(
            test,
            durations,
            test_seizure,
            test_artifact,
            config,
            args.early_detection_tolerance_seconds,
        )

    eligible_nonzero = [
        key
        for key, result in validation_results.items()
        if float(key) > 0.0
        and _eligible(
            result,
            args.minimum_event_sensitivity,
            args.maximum_alarm_duty_cycle,
        )
    ]
    selected_nonzero = min(
        eligible_nonzero,
        key=lambda key: (
            validation_results[key]["event"]["false_alarms_per_hour"],
            validation_results[key]["event"]["alarm_duty_cycle"],
            -validation_results[key]["event"]["event_sensitivity"],
            float(key),
        ),
        default=None,
    )

    validation_threshold_positive = validation_seizure >= base_config.seizure_threshold
    test_threshold_positive = test_seizure >= base_config.seizure_threshold
    payload = {
        "analysis_type": "post-hoc paired suppression ablation; not confirmatory testing",
        "fixed_alarm_config_except_artifact_suppression": base_config.__dict__,
        "selection_constraints": {
            "minimum_event_sensitivity": args.minimum_event_sensitivity,
            "maximum_alarm_duty_cycle": args.maximum_alarm_duty_cycle,
            "early_detection_tolerance_seconds": args.early_detection_tolerance_seconds,
            "evaluated_suppressions": list(args.suppressions),
            "selected_nonzero_suppression_on_validation": (
                float(selected_nonzero) if selected_nonzero is not None else None
            ),
        },
        "validation": validation_results,
        "test": test_results,
        "artifact_probability_diagnostics": {
            "validation": {
                "true_seizure_windows": _score_summary(
                    validation_artifact[validation.labels == 1]
                ),
                "nonseizure_threshold_positive_windows": _score_summary(
                    validation_artifact[
                        (validation.labels == 0) & validation_threshold_positive
                    ]
                ),
                "seizure_threshold_positive_windows": _score_summary(
                    validation_artifact[
                        (validation.labels == 1) & validation_threshold_positive
                    ]
                ),
            },
            "test": {
                "true_seizure_windows": _score_summary(test_artifact[test.labels == 1]),
                "nonseizure_threshold_positive_windows": _score_summary(
                    test_artifact[(test.labels == 0) & test_threshold_positive]
                ),
                "seizure_threshold_positive_windows": _score_summary(
                    test_artifact[(test.labels == 1) & test_threshold_positive]
                ),
            },
        },
        "input_fingerprints": fingerprints_before,
    }
    payload = _strict_json_value(payload)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )

    fingerprints_after = {
        name: _fingerprint(path) for name, path in input_paths.items()
    }
    if fingerprints_after != fingerprints_before:
        raise RuntimeError("an ablation input changed while it was being evaluated")
    import xgboost

    manifest = {
        "format_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv],
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "xgboost": xgboost.__version__,
        },
        "parameters": {
            "early_detection_tolerance_seconds": args.early_detection_tolerance_seconds,
            "minimum_event_sensitivity": args.minimum_event_sensitivity,
            "maximum_alarm_duty_cycle": args.maximum_alarm_duty_cycle,
            "suppressions": list(args.suppressions),
        },
        "inputs": fingerprints_before,
        "artifact": _fingerprint(output),
    }
    Path(args.manifest_output).write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps({
        "selected_nonzero_suppression_on_validation": payload["selection_constraints"][
            "selected_nonzero_suppression_on_validation"
        ],
        "validation": payload["validation"],
        "test": payload["test"],
        "artifact_probability_diagnostics": payload["artifact_probability_diagnostics"],
    }, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
