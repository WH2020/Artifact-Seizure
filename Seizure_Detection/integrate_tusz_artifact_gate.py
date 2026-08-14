"""Attach a patient-disjoint TUAR artifact gate to the frozen TUSZ baseline."""

import argparse
from dataclasses import replace
from datetime import datetime, timezone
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
    from .optimized_pipeline.metrics import event_metrics, window_metrics
    from .optimized_pipeline.modeling import ArtifactAwareDetector, _positive_probability
    from .optimized_pipeline.postprocessing import (
        artifact_adjusted_probability,
        build_alarm_intervals,
    )
    from .train_tusz_official_baseline import (
        _batch_identity,
        _duration_metrics,
        _event_diagnostics,
        _json_safe,
        _load_durations,
        _load_event_table,
    )
except ImportError:
    from optimized_pipeline.calibration import PlattCalibrator
    from optimized_pipeline.contracts import WindowBatch
    from optimized_pipeline.metrics import event_metrics, window_metrics
    from optimized_pipeline.modeling import ArtifactAwareDetector, _positive_probability
    from optimized_pipeline.postprocessing import (
        artifact_adjusted_probability,
        build_alarm_intervals,
    )
    from train_tusz_official_baseline import (
        _batch_identity,
        _duration_metrics,
        _event_diagnostics,
        _json_safe,
        _load_durations,
        _load_event_table,
    )


DEFAULT_SUPPRESSIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
DEFAULT_OVERRIDE_THRESHOLDS = (0.5, 0.75, 0.9, 1.0)


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev-data", required=True)
    parser.add_argument("--dev-durations", required=True)
    parser.add_argument("--eval-data", required=True)
    parser.add_argument("--eval-durations", required=True)
    parser.add_argument("--events-csv", required=True)
    parser.add_argument("--baseline-dir", required=True)
    parser.add_argument("--artifact-model-dir", required=True)
    parser.add_argument("--artifact-audit", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--minimum-dev-event-sensitivity", type=float, default=0.8)
    parser.add_argument("--maximum-dev-alarm-duty-cycle", type=float, default=0.1)
    parser.add_argument("--early-detection-tolerance-seconds", type=float, default=30.0)
    parser.add_argument("--chunk-rows", type=int, default=100_000)
    parser.add_argument(
        "--suppressions",
        type=float,
        nargs="+",
        default=DEFAULT_SUPPRESSIONS,
    )
    parser.add_argument(
        "--override-thresholds",
        type=float,
        nargs="+",
        default=DEFAULT_OVERRIDE_THRESHOLDS,
    )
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


def _score_summary(probabilities):
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.size == 0:
        return {"windows": 0}
    quantiles = np.quantile(probabilities, (0.1, 0.5, 0.9, 0.95, 0.99))
    return {
        "windows": int(probabilities.size),
        "mean": float(np.mean(probabilities)),
        "quantiles": {
            name: float(value)
            for name, value in zip(("p10", "p50", "p90", "p95", "p99"), quantiles)
        },
        "fraction_at_least_0_5": float(np.mean(probabilities >= 0.5)),
        "fraction_at_least_0_75": float(np.mean(probabilities >= 0.75)),
        "fraction_at_least_0_9": float(np.mean(probabilities >= 0.9)),
    }


def _patient_by_record(batch):
    boundaries = np.flatnonzero(
        (batch.patient_ids[1:] != batch.patient_ids[:-1])
        | (batch.record_ids[1:] != batch.record_ids[:-1])
    ) + 1
    starts = np.concatenate((np.asarray([0]), boundaries))
    return {
        str(batch.record_ids[index]): str(batch.patient_ids[index]) for index in starts
    }


def _score_models(
    baseline_detector,
    artifact_model,
    artifact_calibrator,
    batch,
    chunk_rows,
):
    seizure_parts = []
    artifact_parts = []
    for start in range(0, batch.size, chunk_rows):
        features = batch.features[start : start + chunk_rows]
        raw_seizure = _positive_probability(
            baseline_detector.seizure_model, features
        )
        raw_artifact = _positive_probability(artifact_model, features)
        seizure_parts.append(
            baseline_detector.seizure_calibrator.transform(raw_seizure)
        )
        artifact_parts.append(artifact_calibrator.transform(raw_artifact))
    return np.concatenate(seizure_parts), np.concatenate(artifact_parts)


def _evaluate(
    batch,
    record_durations,
    events,
    seizure_probability,
    artifact_probability,
    config,
    tolerance_seconds,
):
    alarms = build_alarm_intervals(
        seizure_probability,
        artifact_probability,
        batch.record_ids,
        batch.starts_seconds,
        batch.window_seconds,
        config,
    )
    adjusted = artifact_adjusted_probability(
        seizure_probability,
        artifact_probability,
        config.artifact_suppression,
        config.seizure_override_threshold,
    )
    return {
        "event": event_metrics(
            events, alarms, record_durations, tolerance_seconds
        ).to_dict(),
        "window": window_metrics(batch.labels, adjusted >= config.seizure_threshold).to_dict(),
        "alarms": len(alarms),
        "gate_suppression_fraction": float(
            np.mean(
                (seizure_probability >= config.seizure_threshold)
                & (adjusted < config.seizure_threshold)
            )
        ),
    }, alarms


def _candidate_configs(base_config, suppressions, override_thresholds):
    for suppression in suppressions:
        overrides = (
            (base_config.seizure_override_threshold,)
            if suppression == 0.0
            else override_thresholds
        )
        for override in overrides:
            yield replace(
                base_config,
                artifact_suppression=suppression,
                seizure_override_threshold=override,
            )


def select_gate_config(
    batch,
    record_durations,
    events,
    seizure_probability,
    artifact_probability,
    base_config,
    tolerance_seconds,
    minimum_event_sensitivity,
    maximum_alarm_duty_cycle,
    suppressions=DEFAULT_SUPPRESSIONS,
    override_thresholds=DEFAULT_OVERRIDE_THRESHOLDS,
):
    candidates = []
    for config in _candidate_configs(
        base_config, suppressions, override_thresholds
    ):
        result, _ = _evaluate(
            batch,
            record_durations,
            events,
            seizure_probability,
            artifact_probability,
            config,
            tolerance_seconds,
        )
        event = result["event"]
        candidates.append(
            {
                "config": config,
                "result": result,
                "eligible": (
                    event["event_sensitivity"] >= minimum_event_sensitivity
                    and event["alarm_duty_cycle"] <= maximum_alarm_duty_cycle
                ),
            }
        )
    eligible = [candidate for candidate in candidates if candidate["eligible"]]
    if not eligible:
        raise ValueError("no artifact-gate candidate satisfies the dev constraints")
    selected = min(
        eligible,
        key=lambda candidate: (
            candidate["result"]["event"]["false_alarms_per_hour"],
            candidate["result"]["event"]["alarm_duty_cycle"],
            -candidate["result"]["event"]["event_sensitivity"],
            candidate["config"].artifact_suppression,
            candidate["config"].seizure_override_threshold,
        ),
    )
    return selected, candidates


def _per_patient(
    batch,
    record_durations,
    events,
    patient_by_record,
    seizure_probability,
    artifact_probability,
    config,
    tolerance_seconds,
):
    result = {}
    for patient_id in sorted(set(batch.patient_ids)):
        indices = np.flatnonzero(batch.patient_ids == patient_id)
        records = set(batch.record_ids[indices])
        patient_events = [
            event
            for event in events
            if patient_by_record[event.record_id] == str(patient_id)
        ]
        patient_result, _ = _evaluate(
            batch.subset(indices),
            {record_id: record_durations[record_id] for record_id in records},
            patient_events,
            seizure_probability[indices],
            artifact_probability[indices],
            config,
            tolerance_seconds,
        )
        result[str(patient_id)] = patient_result
    return result


def _delta(selected, ungated):
    selected_event = selected["event"]
    ungated_event = ungated["event"]
    return {
        "detected_events": selected_event["detected_events"]
        - ungated_event["detected_events"],
        "event_sensitivity": selected_event["event_sensitivity"]
        - ungated_event["event_sensitivity"],
        "false_alarms": selected_event["false_alarms"]
        - ungated_event["false_alarms"],
        "false_alarms_per_hour": selected_event["false_alarms_per_hour"]
        - ungated_event["false_alarms_per_hour"],
        "alarm_duty_cycle": selected_event["alarm_duty_cycle"]
        - ungated_event["alarm_duty_cycle"],
    }


def _save_probabilities(path, batch, seizure_probability, artifact_probability):
    np.savez_compressed(
        path,
        seizure_probability=np.asarray(seizure_probability, dtype=np.float32),
        artifact_probability=np.asarray(artifact_probability, dtype=np.float32),
        labels=batch.labels,
        patient_ids=batch.patient_ids,
        record_ids=batch.record_ids,
        starts_seconds=batch.starts_seconds,
        window_seconds=np.asarray(batch.window_seconds),
        feature_schema_id=np.asarray(batch.feature_schema_id),
    )


def _log(message, started_at):
    print(f"[{time.monotonic() - started_at:8.1f}s] {message}", flush=True)


def main():
    args = _parse_args()
    if args.chunk_rows <= 0:
        raise ValueError("chunk-rows must be positive")
    if any(not 0.0 <= value <= 1.0 for value in args.suppressions):
        raise ValueError("suppressions must be in [0, 1]")
    if any(not 0.0 <= value <= 1.0 for value in args.override_thresholds):
        raise ValueError("override thresholds must be in [0, 1]")
    started_at = time.monotonic()
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    baseline_dir = Path(args.baseline_dir).resolve()
    artifact_model_dir = Path(args.artifact_model_dir).resolve()
    baseline_detector = ArtifactAwareDetector.load(baseline_dir)
    if baseline_detector.artifact_model is not None:
        raise ValueError("baseline detector must be seizure-only")
    baseline_metrics = json.loads(
        (baseline_dir / "metrics.json").read_text(encoding="utf-8")
    )
    artifact_metadata = json.loads(
        (artifact_model_dir / "artifact_training.json").read_text(encoding="utf-8")
    )
    artifact_audit = json.loads(Path(args.artifact_audit).read_text(encoding="utf-8"))
    if artifact_audit["remaining_overlap_tokens"]:
        raise ValueError("artifact audit still contains excluded patient tokens")

    from xgboost import XGBClassifier

    artifact_model = XGBClassifier()
    artifact_model.load_model(artifact_model_dir / "artifact_model.ubj")
    artifact_calibrator = PlattCalibrator(**artifact_metadata["calibrator"])
    if artifact_metadata["feature_schema_id"] != baseline_detector.feature_schema_id:
        raise ValueError("artifact and seizure feature schemas differ")
    artifact_patient_tokens = {
        str(patient_id).split("::", 1)[-1]
        for split in artifact_metadata["split_patients"].values()
        for patient_id in split
    }

    _log("loading and scoring TUSZ dev", started_at)
    dev = WindowBatch.from_npz(args.dev_data)
    dev_patients, _, dev_record_durations = _batch_identity(
        dev, _load_durations(args.dev_durations)
    )
    dev_tokens = {patient.split("::", 1)[-1] for patient in dev_patients}
    if artifact_patient_tokens & dev_tokens:
        raise ValueError("artifact training patients overlap TUSZ dev")
    dev_events = [row["interval"] for row in _load_event_table(args.events_csv, "dev")]
    dev_seizure, dev_artifact = _score_models(
        baseline_detector, artifact_model, artifact_calibrator, dev, args.chunk_rows
    )
    _log("selecting artifact-gate parameters on TUSZ dev only", started_at)
    selected, candidates = select_gate_config(
        dev,
        dev_record_durations,
        dev_events,
        dev_seizure,
        dev_artifact,
        baseline_detector.alarm_config,
        args.early_detection_tolerance_seconds,
        args.minimum_dev_event_sensitivity,
        args.maximum_dev_alarm_duty_cycle,
        tuple(args.suppressions),
        tuple(args.override_thresholds),
    )
    selected_config = selected["config"]
    ungated_config = replace(
        baseline_detector.alarm_config, artifact_suppression=0.0
    )
    dev_selected, dev_selected_alarms = _evaluate(
        dev,
        dev_record_durations,
        dev_events,
        dev_seizure,
        dev_artifact,
        selected_config,
        args.early_detection_tolerance_seconds,
    )
    dev_ungated, _ = _evaluate(
        dev,
        dev_record_durations,
        dev_events,
        dev_seizure,
        np.zeros(dev.size),
        ungated_config,
        args.early_detection_tolerance_seconds,
    )
    _save_probabilities(
        output / "dev_probabilities.npz", dev, dev_seizure, dev_artifact
    )
    dev_diagnostics = {
        "true_seizure_windows": _score_summary(dev_artifact[dev.labels == 1]),
        "nonseizure_seizure_threshold_positive_windows": _score_summary(
            dev_artifact[
                (dev.labels == 0)
                & (dev_seizure >= baseline_detector.alarm_config.seizure_threshold)
            ]
        ),
    }

    baseline_detector.artifact_model = artifact_model
    baseline_detector.artifact_calibrator = artifact_calibrator
    baseline_detector.alarm_config = selected_config
    baseline_detector.save(output)
    frozen_at_utc = datetime.now(timezone.utc).isoformat()
    del dev

    _log("loading TUSZ eval after gate configuration freeze", started_at)
    evaluation = WindowBatch.from_npz(args.eval_data)
    eval_patients, _, eval_record_durations = _batch_identity(
        evaluation, _load_durations(args.eval_durations)
    )
    eval_tokens = {patient.split("::", 1)[-1] for patient in eval_patients}
    if artifact_patient_tokens & eval_tokens:
        raise ValueError("artifact training patients overlap TUSZ eval")
    eval_events = [row["interval"] for row in _load_event_table(args.events_csv, "eval")]
    eval_seizure, eval_artifact = _score_models(
        baseline_detector, artifact_model, artifact_calibrator, evaluation, args.chunk_rows
    )
    _log("evaluating frozen gated and ungated comparators on TUSZ eval", started_at)
    eval_selected, eval_selected_alarms = _evaluate(
        evaluation,
        eval_record_durations,
        eval_events,
        eval_seizure,
        eval_artifact,
        selected_config,
        args.early_detection_tolerance_seconds,
    )
    eval_ungated, eval_ungated_alarms = _evaluate(
        evaluation,
        eval_record_durations,
        eval_events,
        eval_seizure,
        np.zeros(evaluation.size),
        ungated_config,
        args.early_detection_tolerance_seconds,
    )
    patient_by_record = _patient_by_record(evaluation)
    gated_event_rows = _event_diagnostics(
        eval_events,
        eval_selected_alarms,
        args.early_detection_tolerance_seconds,
        patient_by_record,
    )
    ungated_event_rows = _event_diagnostics(
        eval_events,
        eval_ungated_alarms,
        args.early_detection_tolerance_seconds,
        patient_by_record,
    )
    event_rows = []
    for gated, ungated in zip(gated_event_rows, ungated_event_rows):
        row = dict(gated)
        row["ungated_detected"] = ungated["detected"]
        row["ungated_detection_latency_seconds"] = ungated[
            "detection_latency_seconds"
        ]
        row["gate_changed_detection"] = gated["detected"] != ungated["detected"]
        event_rows.append(row)
    per_patient = _per_patient(
        evaluation,
        eval_record_durations,
        eval_events,
        patient_by_record,
        eval_seizure,
        eval_artifact,
        selected_config,
        args.early_detection_tolerance_seconds,
    )
    _save_probabilities(
        output / "eval_probabilities.npz",
        evaluation,
        eval_seizure,
        eval_artifact,
    )
    (output / "eval_event_diagnostics.json").write_text(
        json.dumps(_json_safe(event_rows), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    eval_probability_diagnostics = {
        "true_seizure_windows": _score_summary(eval_artifact[evaluation.labels == 1]),
        "nonseizure_seizure_threshold_positive_windows": _score_summary(
            eval_artifact[
                (evaluation.labels == 0)
                & (eval_seizure >= baseline_detector.alarm_config.seizure_threshold)
            ]
        ),
    }

    metrics = {
        "experiment": {
            "name": "TUSZ official-split 80-D seizure baseline plus filtered TUAR artifact gate",
            "status": "post-baseline comparative benchmark; eval was previously viewed for the ungated baseline",
            "selection_policy": "artifact gate selected on TUSZ dev only; eval loaded after gate freeze",
            "frozen_at_utc": frozen_at_utc,
            "feature_schema_id": baseline_detector.feature_schema_id,
            "early_detection_tolerance_seconds": args.early_detection_tolerance_seconds,
            "minimum_dev_event_sensitivity": args.minimum_dev_event_sensitivity,
            "maximum_dev_alarm_duty_cycle": args.maximum_dev_alarm_duty_cycle,
            "excluded_artifact_patient_tokens": artifact_audit[
                "excluded_overlap_patients"
            ],
            "dev_artifact_patient_overlap": [],
            "eval_artifact_patient_overlap": [],
        },
        "baseline_alarm_config": ungated_config.__dict__,
        "selected_alarm_config": selected_config.__dict__,
        "gate_active": selected_config.artifact_suppression > 0.0,
        "dev": {
            "selected": dev_selected,
            "ungated": dev_ungated,
            "delta_selected_minus_ungated": _delta(dev_selected, dev_ungated),
            "artifact_probability_diagnostics": dev_diagnostics,
            "candidate_grid": [
                {
                    "config": candidate["config"].__dict__,
                    "eligible": candidate["eligible"],
                    "result": candidate["result"],
                }
                for candidate in candidates
            ],
        },
        "eval": {
            "selected": eval_selected,
            "ungated": eval_ungated,
            "delta_selected_minus_ungated": _delta(eval_selected, eval_ungated),
            "selected_duration_strata": _duration_metrics(event_rows),
            "ungated_duration_strata": _duration_metrics(ungated_event_rows),
            "artifact_probability_diagnostics": eval_probability_diagnostics,
            "per_patient": per_patient,
        },
        "artifact_model_metrics": {
            "validation": artifact_metadata["validation_metrics"],
            "test": artifact_metadata["test_metrics"],
        },
        "baseline_recorded_eval_event": baseline_metrics["eval"]["event"],
    }
    metrics_path = output / "metrics.json"
    metrics_path.write_text(
        json.dumps(_json_safe(metrics), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )

    _log("fingerprinting inputs and artifacts", started_at)
    input_paths = {
        "dev_data": Path(args.dev_data),
        "dev_durations": Path(args.dev_durations),
        "eval_data": Path(args.eval_data),
        "eval_durations": Path(args.eval_durations),
        "events_csv": Path(args.events_csv),
        "baseline_detector": baseline_dir / "detector.json",
        "baseline_seizure_model": baseline_dir / "seizure_model.ubj",
        "baseline_metrics": baseline_dir / "metrics.json",
        "artifact_model": artifact_model_dir / "artifact_model.ubj",
        "artifact_training": artifact_model_dir / "artifact_training.json",
        "artifact_audit": Path(args.artifact_audit),
    }
    artifact_paths = [
        output / "detector.json",
        output / "seizure_model.ubj",
        output / "artifact_model.ubj",
        output / "dev_probabilities.npz",
        output / "eval_probabilities.npz",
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
        "inputs": {name: _fingerprint(path) for name, path in input_paths.items()},
        "artifacts": {path.name: _fingerprint(path) for path in artifact_paths},
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    _log("artifact-gate integration complete", started_at)
    print(
        json.dumps(
            _json_safe(
                {
                    "selected_alarm_config": selected_config.__dict__,
                    "dev": metrics["dev"],
                    "eval": {
                        "selected": eval_selected,
                        "ungated": eval_ungated,
                        "delta_selected_minus_ungated": metrics["eval"][
                            "delta_selected_minus_ungated"
                        ],
                        "selected_duration_strata": metrics["eval"][
                            "selected_duration_strata"
                        ],
                    },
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
