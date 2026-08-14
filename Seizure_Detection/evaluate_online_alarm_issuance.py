"""Re-evaluate saved detector alarms at their strict online issuance time.

This tool intentionally supports only the current final alarm configuration:
``min_alarm_seconds == 1`` and ``merge_gap_seconds == 0``.  It is not a
general online state-machine evaluator.  Configurations which require future
confirmation or future merging are rejected instead of being misreported as
strictly online.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np

try:
    from .optimized_pipeline.contracts import WindowBatch
    from .optimized_pipeline.metrics import event_metrics, labels_to_intervals
    from .optimized_pipeline.modeling import ArtifactAwareDetector
    from .optimized_pipeline.postprocessing import Interval, build_alarm_intervals
except ImportError:
    from optimized_pipeline.contracts import WindowBatch
    from optimized_pipeline.metrics import event_metrics, labels_to_intervals
    from optimized_pipeline.modeling import ArtifactAwareDetector
    from optimized_pipeline.postprocessing import Interval, build_alarm_intervals


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seizure-data", required=True, help="Seizure WindowBatch NPZ")
    parser.add_argument("--record-durations", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--split-indices", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest-output", required=True)
    parser.add_argument("--early-detection-tolerance-seconds", type=float, default=30.0)
    return parser.parse_args()


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _fingerprint(path):
    path = Path(path).resolve()
    return {"path": str(path), "size_bytes": path.stat().st_size, "sha256": _sha256(path)}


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
    return [f"{patient_id}::{record_id}" for patient_id, record_id in zip(batch.patient_ids, batch.record_ids)]


def _validate_supported_config(config, window_seconds):
    """Reject settings whose final interval needs later observations to emit."""

    if (
        window_seconds != 1.0
        or config.min_alarm_seconds != window_seconds
        or config.merge_gap_seconds != 0.0
    ):
        raise ValueError(
            "strict issuance correction supports only one-second windows with "
            "min_alarm_seconds equal to one window and merge_gap_seconds=0; "
            "other configurations need a dedicated online state-machine evaluation"
        )


def correct_alarm_issuance_times(alarms, record_durations_seconds, window_seconds):
    """Shift finalized alarms to feature availability, crop, and drop empty intervals."""

    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")
    durations = {str(record_id): float(duration) for record_id, duration in record_durations_seconds.items()}
    if any(duration <= 0 for duration in durations.values()):
        raise ValueError("record durations must be positive")

    corrected = []
    for alarm in alarms:
        if alarm.record_id not in durations:
            raise ValueError(f"missing duration for record {alarm.record_id}")
        # The feature vector for [start, start + window_seconds) is unavailable
        # until the window end.  Shift the finalized interval by one full window.
        start = max(0.0, alarm.start_seconds + window_seconds)
        end = min(durations[alarm.record_id], alarm.end_seconds + window_seconds)
        if end > start:
            corrected.append(Interval(alarm.record_id, start, end))
    return sorted(corrected)


def _evaluate_split(detector, batch, durations, tolerance_seconds):
    stream_ids = _stream_ids(batch)
    subset_durations = {stream_id: float(durations[stream_id]) for stream_id in set(stream_ids)}
    seizure_probability, artifact_probability = detector.predict_probabilities(
        batch.features, batch.feature_schema_id
    )
    finalized_alarms = build_alarm_intervals(
        seizure_probability,
        artifact_probability,
        stream_ids,
        batch.starts_seconds,
        batch.window_seconds,
        detector.alarm_config,
    )
    issued_alarms = correct_alarm_issuance_times(
        finalized_alarms, subset_durations, batch.window_seconds
    )
    events = labels_to_intervals(batch.labels, stream_ids, batch.starts_seconds, batch.window_seconds)
    return {
        "event": event_metrics(events, issued_alarms, subset_durations, tolerance_seconds).to_dict(),
        "alarms_before_issuance_correction": len(finalized_alarms),
        "alarms_after_issuance_correction": len(issued_alarms),
        "alarms_dropped_after_record_end": len(finalized_alarms) - len(issued_alarms),
        "boundary_issuances_without_observable_duration": len(finalized_alarms) - len(issued_alarms),
        "boundary_issuance_policy": (
            "Reported separately and excluded from interval false-alarm and duty-cycle metrics "
            "because no positive observation duration remains after record end."
        ),
    }


def main():
    args = _parse_args()
    if args.early_detection_tolerance_seconds < 0:
        raise ValueError("early_detection_tolerance_seconds must be non-negative")

    model_dir = Path(args.model_dir)
    metadata = json.loads((model_dir / "detector.json").read_text(encoding="utf-8"))
    input_paths = {
        "seizure_data": Path(args.seizure_data),
        "record_durations": Path(args.record_durations),
        "split_indices": Path(args.split_indices),
        "detector_metadata": model_dir / "detector.json",
        "seizure_model": model_dir / "seizure_model.ubj",
        "source": Path(__file__).resolve(),
        "contracts_source": Path(__file__).resolve().parent / "optimized_pipeline" / "contracts.py",
        "metrics_source": Path(__file__).resolve().parent / "optimized_pipeline" / "metrics.py",
        "modeling_source": Path(__file__).resolve().parent / "optimized_pipeline" / "modeling.py",
        "postprocessing_source": Path(__file__).resolve().parent / "optimized_pipeline" / "postprocessing.py",
    }
    if metadata.get("artifact_model_available"):
        input_paths["artifact_model"] = model_dir / "artifact_model.ubj"
    fingerprints_before = {name: _fingerprint(path) for name, path in input_paths.items()}

    batch = WindowBatch.from_npz(args.seizure_data)
    durations = json.loads(Path(args.record_durations).read_text(encoding="utf-8"))
    detector = ArtifactAwareDetector.load(model_dir)
    _validate_supported_config(detector.alarm_config, batch.window_seconds)
    with np.load(args.split_indices, allow_pickle=False) as split:
        required = {"validation", "test"}
        if not required.issubset(split.files):
            raise ValueError("split indices must contain validation and test arrays")
        validation = batch.subset(split["validation"])
        test = batch.subset(split["test"])

    payload = _strict_json_value({
        "analysis_type": "strict online final-alarm issuance-time correction",
        "scope": (
            "Applies only to the saved final configuration min_alarm_seconds=1 "
            "and merge_gap_seconds=0; not a general future-confirmation state machine."
        ),
        "issuance_time_rule": "Each finalized alarm interval is shifted by window_seconds, then cropped to its record duration and empty intervals are dropped.",
        "alarm_config": detector.alarm_config.__dict__,
        "window_seconds": batch.window_seconds,
        "early_detection_tolerance_seconds": args.early_detection_tolerance_seconds,
        "validation": _evaluate_split(detector, validation, durations, args.early_detection_tolerance_seconds),
        "test": _evaluate_split(detector, test, durations, args.early_detection_tolerance_seconds),
        "input_fingerprints": fingerprints_before,
    })
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")

    fingerprints_after = {name: _fingerprint(path) for name, path in input_paths.items()}
    if fingerprints_after != fingerprints_before:
        raise RuntimeError("an evaluation input changed while it was being evaluated")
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
        "working_directory": os.getcwd(),
        "parameters": {
            "early_detection_tolerance_seconds": args.early_detection_tolerance_seconds,
            "issuance_shift_seconds": batch.window_seconds,
            "supported_min_alarm_seconds": 1.0,
            "supported_merge_gap_seconds": 0.0,
        },
        "inputs": fingerprints_before,
        "artifact": _fingerprint(output),
    }
    manifest_output = Path(args.manifest_output)
    manifest_output.parent.mkdir(parents=True, exist_ok=True)
    manifest_output.write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    print(json.dumps({"validation": payload["validation"], "test": payload["test"]}, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
