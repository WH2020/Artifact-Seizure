"""Train a train-only direct 300-second seizure-burden regression head.

The v7 event detector, gate80 branch, and v11 classifier remain unchanged.
This experiment learns the continuous trailing seizure occupancy directly
from causal history of the frozen classifier probability.  It has no eval
arguments and opens dev only after the train-side protocol is frozen.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np

try:
    from .optimized_pipeline.burden import (
        BurdenConfig,
        BurdenPoint,
        build_burden_notifications,
        notification_reference_metrics,
    )
    from .optimized_pipeline.calibration import PlattCalibrator
    from .optimized_pipeline.contracts import WindowBatch
    from .train_tusz_burden_head import (
        BURDEN_HEAD_SCHEMA_ID,
        _duration_identity,
        _fingerprint,
        _json_safe,
        _save_npz,
        sample_patient_occupancy_rows,
        score_full_timeline,
    )
    from .train_tusz_official_baseline import (
        _batch_identity,
        _load_durations,
        _load_event_table,
        _validate_event_rows,
    )
    from .train_tusz_sequential_confirmation import (
        FEATURE_SCHEMA_ID,
        _long_events,
        assert_disjoint_split_patients,
        merge_event_rows,
    )
except ImportError:
    from optimized_pipeline.burden import (
        BurdenConfig,
        BurdenPoint,
        build_burden_notifications,
        notification_reference_metrics,
    )
    from optimized_pipeline.calibration import PlattCalibrator
    from optimized_pipeline.contracts import WindowBatch
    from train_tusz_burden_head import (
        BURDEN_HEAD_SCHEMA_ID,
        _duration_identity,
        _fingerprint,
        _json_safe,
        _save_npz,
        sample_patient_occupancy_rows,
        score_full_timeline,
    )
    from train_tusz_official_baseline import (
        _batch_identity,
        _load_durations,
        _load_event_table,
        _validate_event_rows,
    )
    from train_tusz_sequential_confirmation import (
        FEATURE_SCHEMA_ID,
        _long_events,
        assert_disjoint_split_patients,
        merge_event_rows,
    )


BURDEN_WINDOW_SECONDS = 300
HISTORY_WINDOWS_SECONDS = (2, 5, 10, 30, 60, 300)
SHORT_EVENT_MAX_SECONDS = 10.0
BURDEN_LEVELS = (0.1, 0.3, 0.9)
SOURCE_DEPENDENCIES = (
    "optimized_pipeline/burden.py",
    "optimized_pipeline/calibration.py",
    "optimized_pipeline/contracts.py",
    "optimized_pipeline/modeling.py",
    "train_tusz_burden_head.py",
    "train_tusz_official_baseline.py",
    "train_tusz_sequential_confirmation.py",
)


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v11-dir", required=True)
    parser.add_argument("--train-oof", required=True)
    parser.add_argument("--train-durations", required=True)
    parser.add_argument("--train-events-csv", required=True)
    parser.add_argument("--dev-data", required=True)
    parser.add_argument("--dev-durations", required=True)
    parser.add_argument("--dev-events-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--maximum-rows-per-patient", type=int, default=500)
    parser.add_argument("--minimum-positive-rows-per-patient", type=int, default=100)
    parser.add_argument("--inference-chunk-rows", type=int, default=25000)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=3)
    return parser.parse_args()


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validated_split_event_file(path, expected_split):
    path = Path(path).resolve()
    observed = set()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        import csv

        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "split" not in reader.fieldnames:
            raise ValueError("event CSV does not contain a split column")
        for row in reader:
            observed.add(str(row["split"]).strip())
    if observed != {expected_split}:
        raise ValueError(
            f"{expected_split} event CSV must contain only {expected_split!r}; "
            f"observed {sorted(observed)}"
        )
    return path


def _source_dependency_fingerprints():
    root = Path(__file__).resolve().parent
    return {relative: _fingerprint(root / relative) for relative in SOURCE_DEPENDENCIES}


def _freeze_token(values):
    return hashlib.sha256(
        json.dumps(_json_safe(values), sort_keys=True).encode("utf-8")
    ).hexdigest()


def verify_frozen_fingerprints(frozen_protocol):
    """Re-read every train-side file bound into the pre-dev freeze token."""

    frozen_values = dict(frozen_protocol)
    expected_token = frozen_values.pop("freeze_token")
    if _freeze_token(frozen_values) != expected_token:
        raise ValueError("direct burden freeze token does not match its payload")
    expected_items = [frozen_protocol["source"]]
    expected_items.extend(frozen_protocol["train_input_fingerprints"].values())
    expected_items.extend(frozen_protocol["source_dependencies"].values())
    expected_items.extend(frozen_protocol["frozen_artifacts"].values())
    for expected in expected_items:
        actual = _fingerprint(expected["path"])
        if actual["sha256"] != expected["sha256"]:
            raise ValueError(f"frozen fingerprint changed: {expected['path']}")
    return True


def _validated_train_oof(path):
    with np.load(path, allow_pickle=False) as data:
        required = {
            "patient_ids",
            "record_ids",
            "starts_seconds",
            "selected_oof_probability",
            "target_labels",
            "split",
            "source_feature_schema_id",
        }
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"v11 OOF artifact is missing fields: {sorted(missing)}")
        if str(data["split"]) != "train":
            raise ValueError("direct burden regression requires train OOF data")
        if str(data["source_feature_schema_id"]) != FEATURE_SCHEMA_ID:
            raise ValueError("v11 source feature schema is incompatible")
        return {
            name: np.asarray(data[name]).copy()
            for name in required
            if name != "split"
        }


def causal_probability_history_features(
    patient_ids, record_ids, starts_seconds, probabilities
):
    """Build record/gap-local causal rolling statistics without future data."""

    patient_ids = np.asarray(patient_ids).astype(str)
    record_ids = np.asarray(record_ids).astype(str)
    starts = np.asarray(starts_seconds, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    if not (
        patient_ids.shape
        == record_ids.shape
        == starts.shape
        == probabilities.shape
    ):
        raise ValueError("probability history arrays are not aligned")
    if probabilities.ndim != 1 or not np.isfinite(probabilities).all():
        raise ValueError("probabilities must be finite one-dimensional values")
    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("probabilities must be in [0, 1]")

    output = np.empty(
        (probabilities.size, 1 + 2 * len(HISTORY_WINDOWS_SECONDS)),
        dtype=np.float32,
    )
    output[:, 0] = probabilities
    boundaries = np.ones(probabilities.size, dtype=bool)
    if probabilities.size > 1:
        boundaries[1:] = (
            (patient_ids[1:] != patient_ids[:-1])
            | (record_ids[1:] != record_ids[:-1])
            | (~np.isclose(np.diff(starts), 1.0, rtol=0.0, atol=1e-6))
        )
    segment_starts = np.flatnonzero(boundaries)
    segment_ends = np.concatenate((segment_starts[1:], [probabilities.size]))
    for first, last in zip(segment_starts, segment_ends):
        values = probabilities[first:last]
        cumulative = np.concatenate(([0.0], np.cumsum(values)))
        squared = np.concatenate(([0.0], np.cumsum(values * values)))
        positions = np.arange(1, values.size + 1)
        for index, window in enumerate(HISTORY_WINDOWS_SECONDS):
            lower = np.maximum(0, positions - window)
            count = positions - lower
            total = cumulative[positions] - cumulative[lower]
            square_total = squared[positions] - squared[lower]
            mean = total / count
            variance = np.maximum(square_total / count - mean * mean, 0.0)
            output[first:last, 1 + 2 * index] = mean.astype(np.float32)
            output[first:last, 2 + 2 * index] = np.sqrt(variance).astype(np.float32)
    if not np.isfinite(output).all():
        raise ValueError("causal burden features are non-finite")
    return output


def trailing_burden_target(
    patient_ids, record_ids, starts_seconds, record_durations, merged_events
):
    """Compute fixed-denominator ground-truth occupancy on the causal timeline."""

    patient_ids = np.asarray(patient_ids).astype(str)
    record_ids = np.asarray(record_ids).astype(str)
    starts = np.asarray(starts_seconds, dtype=float)
    target = np.zeros(starts.size, dtype=np.float32)
    intervals_by_record = {}
    for interval in _long_events(merged_events, SHORT_EVENT_MAX_SECONDS):
        intervals_by_record.setdefault(str(interval.record_id), []).append(interval)
    boundaries = np.flatnonzero(
        (record_ids[1:] != record_ids[:-1])
        | (patient_ids[1:] != patient_ids[:-1])
    ) + 1
    groups = np.split(np.arange(starts.size), boundaries)
    seen = set()
    for indices in groups:
        record_id = str(record_ids[indices[0]])
        patient_id = str(patient_ids[indices[0]])
        if record_id in seen:
            raise ValueError(f"record is not contiguous: {record_id}")
        seen.add(record_id)
        duration = float(record_durations[record_id])
        expected = np.arange(int(np.floor(duration + 1e-9)), dtype=float)
        if indices.size != expected.size or not np.allclose(
            starts[indices], expected, atol=1e-6, rtol=0.0
        ):
            raise ValueError(f"timeline is incomplete for {patient_id}::{record_id}")
        occupancy = np.zeros(indices.size, dtype=float)
        for interval in intervals_by_record.get(record_id, ()):
            first = max(int(np.floor(interval.start_seconds)), 0)
            last = min(int(np.ceil(interval.end_seconds)), indices.size)
            for step in range(first, last):
                occupancy[step] = max(
                    occupancy[step],
                    max(
                        0.0,
                        min(step + 1.0, interval.end_seconds)
                        - max(float(step), interval.start_seconds),
                    ),
                )
        cumulative = np.concatenate(([0.0], np.cumsum(occupancy)))
        positions = np.arange(1, indices.size + 1)
        lower = np.maximum(0, positions - BURDEN_WINDOW_SECONDS)
        target[indices] = (
            (cumulative[positions] - cumulative[lower]) / BURDEN_WINDOW_SECONDS
        ).astype(np.float32)
    if set(record_durations) != seen:
        raise ValueError("timeline does not cover every duration record")
    return target


def _points(record_ids, starts_seconds, burden, config):
    record_ids = np.asarray(record_ids).astype(str)
    starts = np.asarray(starts_seconds, dtype=float)
    burden = np.asarray(burden, dtype=float)
    if not (record_ids.shape == starts.shape == burden.shape):
        raise ValueError("burden point arrays are not aligned")
    return [
        BurdenPoint(
            record_id=str(record_ids[index]),
            epoch_start_seconds=float(starts[index]),
            available_at_seconds=float(starts[index] + config.step_seconds),
            evidence_seconds=0.0,
            epoch_positive=False,
            burden_fraction=float(np.clip(burden[index], 0.0, 1.0)),
            history_seconds=float(
                min(starts[index] + config.step_seconds, config.burden_window_seconds)
            ),
            notification_eligible=(
                starts[index] + config.step_seconds + 1e-9
                >= config.minimum_history_seconds
            ),
        )
        for index in range(burden.size)
    ]


def burden_acceptance_checks(metrics):
    accuracy = metrics["burden_accuracy"]
    tier10 = metrics["tiers"]["burden_10pct"]
    tier30 = metrics["tiers"]["burden_30pct"]
    return {
        "burden_mae_at_most_0_060": accuracy["mae"] <= 0.060,
        "absolute_burden_bias_at_most_0_015": abs(accuracy["bias"]) <= 0.015,
        "burden_10pct_sensitivity_at_least_0_25": tier10["reference_sensitivity"] >= 0.25,
        "burden_10pct_error_rate_at_most_1_5_per_hour": tier10["error_escalations_per_hour"] <= 1.5,
        "burden_30pct_sensitivity_at_least_0_061": tier30["reference_sensitivity"] >= 0.061,
        "burden_30pct_error_rate_at_most_0_65_per_hour": tier30["error_escalations_per_hour"] <= 0.65,
    }


def evaluate_direct_burden(
    patient_ids,
    record_ids,
    starts_seconds,
    predicted_burden,
    target_burden,
    record_durations,
    config,
):
    predicted_burden = np.asarray(predicted_burden, dtype=float)
    target_burden = np.asarray(target_burden, dtype=float)
    if predicted_burden.shape != target_burden.shape:
        raise ValueError("predicted and target burden arrays are not aligned")
    error = predicted_burden - target_burden
    patient_ids = np.asarray(patient_ids).astype(str)
    per_patient = {}
    for patient in np.unique(patient_ids):
        mask = patient_ids == patient
        per_patient[str(patient)] = {
            "points": int(np.sum(mask)),
            "burden_accuracy": {
                "mae": float(np.mean(np.abs(error[mask]))),
                "rmse": float(np.sqrt(np.mean(np.square(error[mask])))),
                "bias": float(np.mean(error[mask])),
            },
        }
    recording_hours = sum(record_durations.values()) / 3600.0
    predicted_points = _points(record_ids, starts_seconds, predicted_burden, config)
    target_points = _points(record_ids, starts_seconds, target_burden, config)
    tiers = {}
    for level in BURDEN_LEVELS:
        tier_name = f"burden_{int(level * 100)}pct"
        tier_config = config.with_notification_threshold(level)
        predicted = build_burden_notifications(predicted_points, tier_config, tier_name)
        reference = build_burden_notifications(target_points, tier_config, f"truth_{tier_name}")
        crossing = notification_reference_metrics(reference, predicted, 10.0)
        tiers[tier_name] = {
            "truth_crossings": len(reference),
            "predicted_crossings": len(predicted),
            "reference_sensitivity": crossing["reference_sensitivity"],
            "error_escalations_per_hour": (
                crossing["false_predicted_notifications"] / recording_hours
            ),
            "median_crossing_latency_seconds": crossing["median_crossing_latency_seconds"],
        }
    return {
        "recording_hours": recording_hours,
        "burden_accuracy": {
            "points": int(error.size),
            "mae": float(np.mean(np.abs(error))),
            "rmse": float(np.sqrt(np.mean(np.square(error)))),
            "bias": float(np.mean(error)),
        },
        "tiers": tiers,
        "per_patient": per_patient,
    }


def predict_direct_burden(model, features):
    """Run the regression head and enforce its public [0, 1] contract."""

    features = np.asarray(features)
    predicted = np.asarray(model.predict(features), dtype=float)
    if predicted.ndim != 1 or predicted.size != features.shape[0]:
        raise ValueError("direct burden prediction shape is invalid")
    if not np.isfinite(predicted).all():
        raise ValueError("direct burden predictions are non-finite")
    return np.clip(predicted, 0.0, 1.0).astype(np.float32)


def _load_classifier(v11_dir):
    try:
        from xgboost import XGBClassifier
    except ImportError as error:
        raise RuntimeError("XGBoost is required") from error
    frozen = json.loads((Path(v11_dir) / "frozen_protocol.json").read_text(encoding="utf-8"))
    model = XGBClassifier()
    model.load_model(Path(v11_dir) / "burden_model.ubj")
    if _fingerprint(Path(v11_dir) / "burden_model.ubj")["sha256"] != frozen["model_sha256"]:
        raise ValueError("v11 classifier fingerprint does not match frozen protocol")
    calibrator = PlattCalibrator(**frozen["calibrator"])
    return model, calibrator, frozen


def _evaluate_dev_once(
    args,
    train_patients,
    classifier,
    classifier_calibrator,
    burden_model,
    config,
):
    dev_data_path = Path(args.dev_data).resolve()
    dev_durations_path = Path(args.dev_durations).resolve()
    dev_data = WindowBatch.from_npz(dev_data_path)
    dev_durations, _ = _duration_identity(dev_durations_path)
    dev_patients, dev_records, verified = _batch_identity(
        dev_data, _load_durations(dev_durations_path)
    )
    if verified != dev_durations:
        raise ValueError("dev durations are inconsistent")
    assert_disjoint_split_patients({"train": train_patients, "dev": dev_patients})
    dev_events_path = _validated_split_event_file(args.dev_events_csv, "dev")
    dev_events = merge_event_rows(_load_event_table(dev_events_path, "dev"))
    _validate_event_rows(
        dev_events, dev_patients, dev_records, dev_durations, "dev"
    )
    dev_raw = score_full_timeline(
        classifier, dev_data, args.inference_chunk_rows
    )
    dev_probability = classifier_calibrator.transform(dev_raw)
    dev_features = causal_probability_history_features(
        dev_data.patient_ids,
        dev_data.record_ids,
        dev_data.starts_seconds,
        dev_probability,
    )
    dev_burden = predict_direct_burden(burden_model, dev_features)
    dev_target = trailing_burden_target(
        dev_data.patient_ids,
        dev_data.record_ids,
        dev_data.starts_seconds,
        dev_durations,
        dev_events,
    )
    dev_metrics = evaluate_direct_burden(
        dev_data.patient_ids,
        dev_data.record_ids,
        dev_data.starts_seconds,
        dev_burden,
        dev_target,
        dev_durations,
        config,
    )
    return {
        "data": dev_data,
        "durations": dev_durations,
        "events_path": dev_events_path,
        "probability": dev_probability,
        "burden": dev_burden,
        "target": dev_target,
        "metrics": dev_metrics,
    }


def _write_rejection_manifest(
    output,
    reason,
    args,
    frozen_protocol,
    started,
    dev_loaded,
):
    import xgboost

    input_paths = {
        "train_oof": Path(args.train_oof).resolve(),
        "train_durations": Path(args.train_durations).resolve(),
        "train_events": Path(args.train_events_csv).resolve(),
        "dev_data": Path(args.dev_data).resolve(),
        "dev_durations": Path(args.dev_durations).resolve(),
        "dev_events": Path(args.dev_events_csv).resolve(),
        "v11_model": Path(args.v11_dir).resolve() / "burden_model.ubj",
        "v11_frozen_protocol": (
            Path(args.v11_dir).resolve() / "frozen_protocol.json"
        ),
    }
    artifacts = {}
    for path in Path(output).iterdir():
        if path.is_file() and path.name != "run_manifest.json":
            artifacts[path.name] = _fingerprint(path)
    manifest = {
        "format_version": 1,
        "status": "rejected; eval not loaded",
        "reason": str(reason),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.monotonic() - started,
        "command": [sys.executable, *sys.argv],
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "xgboost": xgboost.__version__,
        },
        "inputs": {
            name: _fingerprint(path)
            for name, path in input_paths.items()
            if path.exists()
        },
        "source": _fingerprint(Path(__file__)),
        "source_dependencies": _source_dependency_fingerprints(),
        "artifacts": artifacts,
        "frozen_protocol": frozen_protocol,
        "data_access_audit": {
            "dev_loaded_after_freeze": bool(dev_loaded),
            "eval_npz_loaded": False,
            "eval_events_loaded": False,
            "historical_eval_metrics_read": False,
        },
    }
    (Path(output) / "run_manifest.json").write_text(
        json.dumps(
            _json_safe(manifest), indent=2, sort_keys=True, allow_nan=False
        ),
        encoding="utf-8",
    )
    return manifest


def _fit_regressor(features, target, weights, args):
    try:
        from xgboost import XGBRegressor
    except ImportError as error:
        raise RuntimeError("XGBoost is required") from error
    model = XGBRegressor(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=0.05,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        eval_metric="rmse",
        random_state=args.random_state,
        n_jobs=-1,
    )
    model.fit(features, target, sample_weight=weights)
    return model


def main():
    args = _parse_args()
    if args.maximum_rows_per_patient < 2 or args.minimum_positive_rows_per_patient < 1:
        raise ValueError("patient sampling limits are invalid")
    if args.n_estimators < 1 or args.max_depth < 1 or args.inference_chunk_rows < 1:
        raise ValueError("model and inference parameters must be positive")
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    train_oof_path = Path(args.train_oof).resolve()
    train_durations_path = Path(args.train_durations).resolve()
    train_events_path = _validated_split_event_file(args.train_events_csv, "train")
    train_oof = _validated_train_oof(train_oof_path)
    train_durations, train_record_patients = _duration_identity(train_durations_path)
    train_events = merge_event_rows(_load_event_table(train_events_path, "train"))
    train_patients = set(train_oof["patient_ids"])
    train_records = set(train_oof["record_ids"])
    _validate_event_rows(train_events, train_patients, train_records, train_durations, "train")
    calibrator_source = json.loads(
        (Path(args.v11_dir).resolve() / "frozen_protocol.json").read_text(encoding="utf-8")
    )["calibrator"]
    train_probability = PlattCalibrator(**calibrator_source).transform(
        train_oof["selected_oof_probability"]
    )
    train_target = trailing_burden_target(
        train_oof["patient_ids"],
        train_oof["record_ids"],
        train_oof["starts_seconds"],
        train_durations,
        train_events,
    )
    train_features = causal_probability_history_features(
        train_oof["patient_ids"],
        train_oof["record_ids"],
        train_oof["starts_seconds"],
        train_probability,
    )
    sampling_labels = (train_target > 0).astype(np.int8)
    sampled, weights, sampling = sample_patient_occupancy_rows(
        sampling_labels,
        train_oof["patient_ids"],
        args.maximum_rows_per_patient,
        args.minimum_positive_rows_per_patient,
        args.random_state,
    )
    model = _fit_regressor(
        train_features[sampled], train_target[sampled], weights, args
    )
    model_path = output / "direct_burden_regressor.ubj"
    model.save_model(model_path)
    train_samples_path = output / "train_regression_samples.npz"
    _save_npz(
        train_samples_path,
        {
            "source_indices": sampled,
            "patient_ids": train_oof["patient_ids"][sampled],
            "record_ids": train_oof["record_ids"][sampled],
            "starts_seconds": train_oof["starts_seconds"][sampled],
            "target_burden": train_target[sampled],
            "sample_weight": weights,
            "feature_schema_id": np.asarray("causal_probability_history_burden_v1"),
            "split": np.asarray("train"),
        },
    )
    config = BurdenConfig(
        epoch_seconds=1.0,
        minimum_evidence_seconds=1.0,
        burden_window_seconds=300.0,
        minimum_history_seconds=60.0,
        notification_threshold=0.1,
        reset_threshold=0.08,
        notification_cooldown_seconds=300.0,
        step_seconds=1.0,
    )
    frozen_values = {
        "frozen_from_split": "train_oof_only",
        "feature_schema_id": "causal_probability_history_burden_v1",
        "source_feature_schema_id": FEATURE_SCHEMA_ID,
        "feature_dimension": int(train_features.shape[1]),
        "history_windows_seconds": HISTORY_WINDOWS_SECONDS,
        "burden_window_seconds": BURDEN_WINDOW_SECONDS,
        "short_event_policy": "events <=10 seconds excluded from target occupancy",
        "calibrator": calibrator_source,
        "burden_config": asdict(config),
        "training_config": {
            "random_state": args.random_state,
            "n_estimators": args.n_estimators,
            "max_depth": args.max_depth,
            "maximum_rows_per_patient": args.maximum_rows_per_patient,
            "minimum_positive_rows_per_patient": args.minimum_positive_rows_per_patient,
        },
        "sampling": sampling,
        "model_sha256": _fingerprint(model_path)["sha256"],
        "train_input_fingerprints": {
            "train_oof": _fingerprint(train_oof_path),
            "train_durations": _fingerprint(train_durations_path),
            "train_events": _fingerprint(train_events_path),
            "v11_dir_model": _fingerprint(Path(args.v11_dir).resolve() / "burden_model.ubj"),
            "v11_frozen_protocol": _fingerprint(Path(args.v11_dir).resolve() / "frozen_protocol.json"),
        },
        "source": _fingerprint(Path(__file__)),
        "source_dependencies": _source_dependency_fingerprints(),
        "frozen_artifacts": {
            "direct_burden_regressor.ubj": _fingerprint(model_path),
            "train_regression_samples.npz": _fingerprint(train_samples_path),
        },
        "selection_source": "train OOF only; no dev tuning",
        "eval_policy": "unsupported and never accessed",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    frozen_protocol = {**frozen_values, "freeze_token": _freeze_token(frozen_values)}
    freeze_path = output / "frozen_protocol.json"
    freeze_path.write_text(
        json.dumps(_json_safe(frozen_protocol), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    verify_frozen_fingerprints(frozen_protocol)

    dev_loaded = False
    try:
        classifier, classifier_calibrator, _ = _load_classifier(args.v11_dir)
        dev_loaded = True
        dev_result = _evaluate_dev_once(
            args,
            train_patients,
            classifier,
            classifier_calibrator,
            model,
            config,
        )
        verify_frozen_fingerprints(frozen_protocol)
    except Exception as error:
        _write_rejection_manifest(
            output,
            error,
            args,
            frozen_protocol,
            started,
            dev_loaded,
        )
        raise

    dev_data = dev_result["data"]
    dev_durations = dev_result["durations"]
    dev_events_path = dev_result["events_path"]
    dev_probability = dev_result["probability"]
    dev_burden = dev_result["burden"]
    dev_target = dev_result["target"]
    dev_metrics = dev_result["metrics"]
    checks = burden_acceptance_checks(dev_metrics)
    accepted = all(checks.values())
    metrics = {
        "format_version": 1,
        "status": "accepted" if accepted else "rejected_on_one_shot_dev; eval not loaded",
        "accepted": accepted,
        "detector_type": "direct causal probability-history 300-second burden regressor",
        "architecture": {
            "event_output": "unchanged v7 sequential confirmation460",
            "burden_output": "continuous direct trailing 300-second occupancy regression",
            "gate80_runtime_dependency": False,
            "eval_loaded": False,
        },
        "sampling": sampling,
        "dev": dev_metrics,
        "dev_acceptance_checks": checks,
        "data_access_audit": {
            "train_oof_used_for_fit": True,
            "dev_loaded_once_after_freeze": True,
            "dev_used_for_tuning": False,
            "eval_npz_loaded": False,
            "eval_events_loaded": False,
            "historical_eval_metrics_read": False,
        },
    }
    metrics_path = output / "metrics.json"
    metrics_path.write_text(
        json.dumps(_json_safe(metrics), indent=2, sort_keys=True), encoding="utf-8"
    )
    dev_prediction_path = output / "dev_burden_predictions.npz"
    _save_npz(
        dev_prediction_path,
        {
            "patient_ids": dev_data.patient_ids,
            "record_ids": dev_data.record_ids,
            "starts_seconds": dev_data.starts_seconds,
            "target_burden": dev_target,
            "predicted_burden": dev_burden,
            "base_probability": dev_probability.astype(np.float32),
            "split": np.asarray("dev"),
            "freeze_token": np.asarray(frozen_protocol["freeze_token"]),
        },
    )
    import xgboost

    artifacts = [model_path, train_samples_path, freeze_path, metrics_path, dev_prediction_path]
    manifest = {
        "format_version": 1,
        "status": "accepted; eval unsupported and not loaded" if accepted else "rejected; eval not loaded",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.monotonic() - started,
        "command": [sys.executable, *sys.argv],
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "xgboost": xgboost.__version__,
        },
        "inputs": {
            "train_oof": _fingerprint(train_oof_path),
            "train_durations": _fingerprint(train_durations_path),
            "train_events": _fingerprint(train_events_path),
            "dev_data": _fingerprint(Path(args.dev_data).resolve()),
            "dev_durations": _fingerprint(Path(args.dev_durations).resolve()),
            "dev_events": _fingerprint(dev_events_path),
            "v11_model": _fingerprint(Path(args.v11_dir).resolve() / "burden_model.ubj"),
            "v11_frozen_protocol": _fingerprint(Path(args.v11_dir).resolve() / "frozen_protocol.json"),
        },
        "source": _fingerprint(Path(__file__)),
        "source_dependencies": _source_dependency_fingerprints(),
        "artifacts": {path.name: _fingerprint(path) for path in artifacts},
        "data_access_audit": metrics["data_access_audit"],
    }
    (output / "run_manifest.json").write_text(
        json.dumps(_json_safe(manifest), indent=2, sort_keys=True), encoding="utf-8"
    )
    if not accepted:
        raise RuntimeError("direct burden regressor failed one-shot dev acceptance")


if __name__ == "__main__":
    main()
