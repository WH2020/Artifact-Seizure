"""Add causal persistence to the frozen v13 burden-tier experiment.

The working point is selected only from ordered v13 train OOF probabilities.
Dev is opened once after the complete protocol and final tier models are
frozen. TUSZ eval is deliberately unsupported.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np

try:
    from .optimized_pipeline.burden import Notification, notification_reference_metrics
    from .optimized_pipeline.contracts import WindowBatch
    from . import train_tusz_tiered_burden_heads as heads
except ImportError:
    from optimized_pipeline.burden import Notification, notification_reference_metrics
    from optimized_pipeline.contracts import WindowBatch
    import train_tusz_tiered_burden_heads as heads


TIER_LEVELS = heads.TIER_LEVELS
TIER_NAMES = heads.TIER_NAMES
RESET_RATIO = heads.RESET_RATIO
COOLDOWN_SECONDS = heads.COOLDOWN_SECONDS
MINIMUM_HISTORY_SECONDS = heads.MINIMUM_HISTORY_SECONDS
MATCH_TOLERANCE_SECONDS = heads.MATCH_TOLERANCE_SECONDS
FALSE_ESCALATION_CEILINGS = heads.FALSE_ESCALATION_CEILINGS
MINIMUM_TIER_SENSITIVITY = heads.MINIMUM_TIER_SENSITIVITY
PERSISTENCE_SCHEMA = "ordered_probability_tier_persistence_v1"
SOURCE_DEPENDENCIES = tuple(dict.fromkeys(
    tuple(heads.SOURCE_DEPENDENCIES)
    + ("train_tusz_tiered_burden_heads.py",)
))
_TRAIN_STAGE_CONTEXT = None


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v11-dir", required=True)
    parser.add_argument("--v12-dir", required=True)
    parser.add_argument("--v13-dir", required=True)
    parser.add_argument("--train-oof", required=True)
    parser.add_argument("--train-durations", required=True)
    parser.add_argument("--train-events-csv", required=True)
    parser.add_argument("--dev-data", required=True)
    parser.add_argument("--dev-durations", required=True)
    parser.add_argument("--dev-events-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--maximum-rows-per-patient", type=int, default=1000)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--inference-chunk-rows", type=int, default=25000)
    return parser.parse_args()


def _sha256_json(value):
    return hashlib.sha256(
        json.dumps(heads._json_safe(value), sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _freeze_token(values):
    return _sha256_json(values)


def _source_dependency_fingerprints():
    root = Path(__file__).resolve().parent
    return {relative: heads._fingerprint(root / relative) for relative in SOURCE_DEPENDENCIES}


def verify_frozen_fingerprints(protocol):
    values = dict(protocol)
    expected_token = values.pop("freeze_token")
    if _freeze_token(values) != expected_token:
        raise ValueError("v14 freeze token does not match its payload")
    groups = (
        {"source": protocol["source"]},
        protocol["train_input_fingerprints"],
        protocol["source_dependencies"],
        protocol["frozen_artifacts"],
    )
    for group in groups:
        for expected in group.values():
            actual = heads._fingerprint(expected["path"])
            if actual["sha256"] != expected["sha256"]:
                raise ValueError(f"frozen fingerprint changed: {expected['path']}")
    if protocol["configuration_sha256"] != _sha256_json(protocol["configuration"]):
        raise ValueError("v14 frozen configuration fingerprint changed")
    return True


def _validated_vectors(patient_ids, record_ids, starts_seconds, probability):
    patients = np.asarray(patient_ids).astype(str)
    records = np.asarray(record_ids).astype(str)
    starts = np.asarray(starts_seconds, dtype=float)
    values = np.asarray(probability, dtype=float)
    if not (patients.shape == records.shape == starts.shape == values.shape):
        raise ValueError("notification inputs are not aligned")
    if values.ndim != 1 or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("notification probabilities must be a finite [0, 1] vector")
    if not np.isfinite(starts).all():
        raise ValueError("notification times must be finite")
    return patients, records, starts, values


def build_persistent_probability_notifications(
    patient_ids,
    record_ids,
    starts_seconds,
    probability,
    threshold,
    level,
    persistence_seconds,
    reset_ratio=RESET_RATIO,
    cooldown_seconds=COOLDOWN_SECONDS,
    minimum_history_seconds=MINIMUM_HISTORY_SECONDS,
):
    """Emit a notification after a causal consecutive-probability run."""
    persistence = int(persistence_seconds)
    if persistence != persistence_seconds or persistence < 1:
        raise ValueError("persistence_seconds must be a positive integer")
    return _build_persistent_probability_notifications_many(
        patient_ids, record_ids, starts_seconds, probability,
        [(float(threshold), persistence)], level, reset_ratio,
        cooldown_seconds, minimum_history_seconds,
    )[(float(threshold), persistence)]


def _build_persistent_probability_notifications_many(
    patient_ids,
    record_ids,
    starts_seconds,
    probability,
    configurations,
    level,
    reset_ratio=RESET_RATIO,
    cooldown_seconds=COOLDOWN_SECONDS,
    minimum_history_seconds=MINIMUM_HISTORY_SECONDS,
):
    """Evaluate several threshold/persistence pairs in one causal pass."""

    patients, records, starts, values = _validated_vectors(
        patient_ids, record_ids, starts_seconds, probability
    )
    configs = sorted(set((float(threshold), int(persistence)) for threshold, persistence in configurations))
    if not configs:
        raise ValueError("at least one persistent working point is required")
    thresholds = np.asarray([item[0] for item in configs], dtype=float)
    persistence = np.asarray([item[1] for item in configs], dtype=np.int64)
    if np.any((thresholds <= 0) | (thresholds > 1)) or np.any(persistence < 1):
        raise ValueError("persistent working points are invalid")
    if not 0 <= reset_ratio < 1 or cooldown_seconds < 0 or minimum_history_seconds < 0:
        raise ValueError("notification state-machine configuration is invalid")

    # Grouping makes every state reset explicit. Within a group NumPy finds
    # the first sample of each threshold run; only those sparse candidates
    # need sequential hysteresis/cooldown checks.
    boundaries = np.flatnonzero(
        (patients[1:] != patients[:-1])
        | (records[1:] != records[:-1])
        | (~np.isclose(np.diff(starts), 1.0, atol=1e-6, rtol=0.0))
    ) + 1
    groups = np.split(np.arange(values.size), boundaries)
    output = {config: [] for config in configs}
    for threshold, persist in configs:
        reset_threshold = threshold * float(reset_ratio)
        for indices in groups:
            if indices.size == 0:
                continue
            local_values = values[indices]
            above = local_values >= threshold
            run_starts = np.flatnonzero(above & np.r_[True, ~above[:-1]])
            run_ends = np.flatnonzero(above & np.r_[~above[1:], True])
            if run_starts.size == 0:
                continue

            reset_count = np.cumsum(local_values < reset_threshold)
            armed = True
            fired_reset_count = 0
            last_notification = -np.inf
            segment_start = float(starts[indices[0]])
            minimum_history_index = max(
                0, int(np.ceil(minimum_history_seconds - 1.0 - 1e-9))
            )
            available_times = starts[indices] + 1.0
            for run_start, run_end in zip(run_starts, run_ends):
                run_start = int(run_start)
                run_end = int(run_end)
                if reset_count[run_start] > fired_reset_count:
                    armed = True
                if not armed:
                    continue
                cooldown_time = last_notification + cooldown_seconds
                cooldown_index = int(np.searchsorted(
                    available_times, cooldown_time - 1e-9, side="left"
                ))
                candidate = max(
                    run_start + persist - 1,
                    minimum_history_index,
                    cooldown_index,
                )
                if candidate > run_end:
                    continue
                available_at = float(starts[indices[candidate]]) + 1.0
                history = float(starts[indices[candidate]]) - segment_start + 1.0
                if (
                    history + 1e-9 >= minimum_history_seconds
                    and armed
                    and available_at - last_notification + 1e-9 >= cooldown_seconds
                ):
                    output[(threshold, persist)].append(
                        Notification(
                            str(records[indices[candidate]]), available_at,
                            str(level), float(local_values[candidate]),
                        )
                    )
                    armed = False
                    fired_reset_count = int(reset_count[candidate])
                    last_notification = available_at
    return {config: sorted(items) for config, items in output.items()}


def persistent_threshold_metric_table(
    patient_ids,
    record_ids,
    starts_seconds,
    probabilities,
    target_burden,
    level,
    configurations,
    recording_hours,
):
    if recording_hours <= 0:
        raise ValueError("recording hours must be positive")
    reference = build_persistent_probability_notifications(
        patient_ids, record_ids, starts_seconds, target_burden, level,
        f"truth_{level:.2f}", persistence_seconds=1,
    )
    predicted = _build_persistent_probability_notifications_many(
        patient_ids, record_ids, starts_seconds, probabilities, configurations, f"head_{level:.2f}"
    )
    table = []
    for threshold, persistence in sorted(predicted):
        metric = notification_reference_metrics(
            reference, predicted[(threshold, persistence)], MATCH_TOLERANCE_SECONDS
        )
        table.append({
            "threshold": float(threshold),
            "persistence_seconds": int(persistence),
            **metric,
            "false_escalations_per_hour": metric["false_predicted_notifications"] / recording_hours,
        })
    return table


def select_persistent_joint_working_point(
    metric_tables,
    ceilings=FALSE_ESCALATION_CEILINGS,
    minimum_sensitivity=MINIMUM_TIER_SENSITIVITY,
):
    """Select an ordered, train-OOF-safe tier configuration."""

    if set(metric_tables) != set(TIER_NAMES):
        raise ValueError("metric tables must cover tier10, tier30, and tier90")
    feasible = []
    for row10 in metric_tables["tier10"]:
        if (row10["reference_sensitivity"] or 0.0) + 1e-12 < minimum_sensitivity["tier10"]:
            continue
        if row10["false_escalations_per_hour"] > ceilings["tier10"] + 1e-12:
            continue
        for row30 in metric_tables["tier30"]:
            if (row30["reference_sensitivity"] or 0.0) + 1e-12 < minimum_sensitivity["tier30"]:
                continue
            if row30["false_escalations_per_hour"] > ceilings["tier30"] + 1e-12:
                continue
            if row10["threshold"] > row30["threshold"] + 1e-12:
                continue
            for row90 in metric_tables["tier90"]:
                if row30["threshold"] <= row90["threshold"] + 1e-12:
                    feasible.append((row10, row30, row90))
    if not feasible:
        return None

    def sensitivity(row):
        return float(row["reference_sensitivity"] or 0.0)

    def rank(rows):
        s10, s30, s90 = (sensitivity(row) for row in rows)
        false_rate = rows[0]["false_escalations_per_hour"] + rows[1]["false_escalations_per_hour"]
        return (
            min(s10, s30), s10 + s30, s90, -false_rate,
            -rows[1]["persistence_seconds"], -sum(row["threshold"] for row in rows),
        )

    chosen = max(feasible, key=rank)
    return {
        "selection_objective": (
            "meet tier10/tier30 OOF gates; maximize minimum and summed sensitivity, "
            "then tier90 sensitivity and lower false rate"
        ),
        "minimum_sensitivity": dict(minimum_sensitivity),
        "false_escalation_ceilings_per_hour": dict(ceilings),
        "feasible_combinations": len(feasible),
        "threshold_order_constraint": "t10 <= t30 <= t90",
        "probability_order_constraint": "p10 >= p30 >= p90",
        "tiers": {name: dict(row) for name, row in zip(TIER_NAMES, chosen)},
    }


def _default_configurations():
    return {
        "tier10": [(float(value), 1) for value in np.arange(0.05, 1.01, 0.05)],
        "tier30": [
            (float(threshold), persistence)
            for threshold in np.arange(0.80, 0.851, 0.01)
            for persistence in range(45, 91, 5)
        ],
        "tier90": [(float(value), 1) for value in np.arange(0.85, 1.01, 0.05)],
    }


def _configuration(args):
    configs = _default_configurations()
    return {
        "schema": PERSISTENCE_SCHEMA,
        "tier_input_feature_schema": heads.TIER_INPUT_SCHEMA,
        "continuous_v12_feature_schema": heads.FEATURE_SCHEMA,
        "feature_dimension": 13,
        "tier_levels": TIER_LEVELS,
        "candidate_configurations": {
            name: [
                {"threshold": threshold, "persistence_seconds": persistence}
                for threshold, persistence in values
            ]
            for name, values in configs.items()
        },
        "false_escalation_ceilings_per_hour": FALSE_ESCALATION_CEILINGS,
        "minimum_tier_sensitivity": MINIMUM_TIER_SENSITIVITY,
        "reset_ratio": RESET_RATIO,
        "cooldown_seconds": COOLDOWN_SECONDS,
        "minimum_history_seconds": MINIMUM_HISTORY_SECONDS,
        "match_tolerance_seconds": MATCH_TOLERANCE_SECONDS,
        "random_state": args.random_state,
        "maximum_rows_per_patient": args.maximum_rows_per_patient,
        "n_estimators": args.n_estimators,
        "max_depth": args.max_depth,
        "inference_chunk_rows": args.inference_chunk_rows,
    }


def _load_v13_oof(v13_root):
    root = Path(v13_root).resolve()
    protocol_path = root / "frozen_protocol.json"
    oof_path = root / "train_oof_tier_probabilities.npz"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    expected = protocol["frozen_artifacts"][oof_path.name]["sha256"]
    if heads._fingerprint(oof_path)["sha256"] != expected:
        raise ValueError("v13 OOF fingerprint does not match its frozen protocol")
    with np.load(oof_path, allow_pickle=False) as data:
        required = {
            "patient_ids", "record_ids", "starts_seconds", "oof_fold", "target_burden",
            "tier10_probability", "tier30_probability", "tier90_probability", "split",
            "tier_schema_id", "feature_schema_id",
        }
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"v13 OOF artifact is missing fields: {sorted(missing)}")
        if str(data["split"]) != "train_oof":
            raise ValueError("v14 requires v13 train OOF probabilities")
        values = {name: np.asarray(data[name]).copy() for name in required if name != "split"}
    rows = values["starts_seconds"].size
    aligned = (
        "patient_ids", "record_ids", "starts_seconds", "oof_fold", "target_burden",
        "tier10_probability", "tier30_probability", "tier90_probability",
    )
    if any(np.asarray(values[name]).shape != (rows,) for name in aligned):
        raise ValueError("v13 OOF arrays are not aligned vectors")
    ordered = np.column_stack([values[f"{name}_probability"] for name in TIER_NAMES])
    if not np.isfinite(ordered).all() or np.any((ordered < 0) | (ordered > 1)):
        raise ValueError("v13 ordered OOF probabilities are invalid")
    if np.any(ordered[:, 0] + 1e-7 < ordered[:, 1]) or np.any(ordered[:, 1] + 1e-7 < ordered[:, 2]):
        raise ValueError("v13 OOF probabilities violate p10 >= p30 >= p90")
    return protocol, protocol_path, oof_path, values, ordered.astype(np.float32)


def _validate_v13_lineage(v13_protocol, v13_oof, train_oof_path, v11_root, v12_root):
    expected_train = v13_protocol["train_input_fingerprints"]["train_oof"]["sha256"]
    if heads._fingerprint(train_oof_path)["sha256"] != expected_train:
        raise ValueError("v13 lineage does not match the selected v11 train OOF")
    checks = (
        ("v11_model", v11_root / "burden_model.ubj"),
        ("v11_frozen_protocol", v11_root / "frozen_protocol.json"),
        ("v12_regressor", v12_root / "direct_burden_regressor.ubj"),
        ("v12_frozen_protocol", v12_root / "frozen_protocol.json"),
    )
    for name, path in checks:
        expected = v13_protocol["train_input_fingerprints"][name]["sha256"]
        if heads._fingerprint(path)["sha256"] != expected:
            raise ValueError(f"v13 lineage mismatch: {name}")
    return True


def _persistent_tier_metrics(patient_ids, record_ids, starts, ordered, target, selection, durations):
    hours = sum(float(value) for value in durations.values()) / 3600.0
    output = {}
    for index, (name, level) in enumerate(zip(TIER_NAMES, TIER_LEVELS)):
        selected = selection["tiers"][name]
        output[name] = persistent_threshold_metric_table(
            patient_ids, record_ids, starts, ordered[:, index], target, level,
            [(selected["threshold"], selected["persistence_seconds"])], hours,
        )[0]
    return output


def _write_manifest(output, status, args, started, protocol, dev_loaded, reason=None):
    output = Path(output)
    artifacts = {
        path.name: heads._fingerprint(path)
        for path in output.iterdir()
        if path.is_file() and path.name != "run_manifest.json"
    }
    inputs = dict(protocol.get("train_input_fingerprints", {}))
    if dev_loaded:
        for name, value in (
            ("dev_data", args.dev_data),
            ("dev_durations", args.dev_durations),
            ("dev_events", args.dev_events_csv),
        ):
            path = Path(value).resolve()
            if path.is_file():
                inputs[name] = heads._fingerprint(path)
    manifest = {
        "format_version": 1,
        "status": status,
        "reason": reason,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.monotonic() - started,
        "command": [sys.executable, *sys.argv],
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "inputs": inputs,
        "source": heads._fingerprint(Path(__file__)),
        "artifacts": artifacts,
        "frozen_protocol": protocol,
        "data_access_audit": {
            "train_oof_used_for_selection": True,
            "dev_loaded_once_after_freeze": bool(dev_loaded),
            "dev_role": "iterative development benchmark; earlier dev results informed v14 design",
            "dev_used_for_tuning_in_this_run": False,
            "eval_cli_supported": False,
            "eval_npz_loaded": False,
            "eval_events_loaded": False,
            "historical_eval_metrics_read": False,
        },
    }
    (output / "run_manifest.json").write_text(
        json.dumps(heads._json_safe(manifest), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    return manifest


def _write_train_stage_rejection_manifest(output, args, started, reason):
    candidates = {
        "train_oof": Path(args.train_oof).resolve(),
        "train_durations": Path(args.train_durations).resolve(),
        "train_events": Path(args.train_events_csv).resolve(),
        "v11_frozen_protocol": Path(args.v11_dir).resolve() / "frozen_protocol.json",
        "v12_frozen_protocol": Path(args.v12_dir).resolve() / "frozen_protocol.json",
        "v13_frozen_protocol": Path(args.v13_dir).resolve() / "frozen_protocol.json",
        "v13_train_oof": Path(args.v13_dir).resolve() / "train_oof_tier_probabilities.npz",
    }
    available = {name: heads._fingerprint(path) for name, path in candidates.items() if path.is_file()}
    protocol = {
        "status": "not_frozen_train_stage_failure",
        "reason": str(reason),
        "train_input_fingerprints": available,
        "dev_policy": "not loaded because training did not reach protocol freeze",
        "eval_policy": "unsupported and never accessed",
    }
    return _write_manifest(
        output, "rejected_during_train_stage; dev and eval not loaded", args, started,
        protocol, False, str(reason),
    )


def _run():
    global _TRAIN_STAGE_CONTEXT
    args = _parse_args()
    if min(args.maximum_rows_per_patient, args.n_estimators, args.max_depth, args.inference_chunk_rows) < 1:
        raise ValueError("training and inference settings must be positive")
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    _TRAIN_STAGE_CONTEXT = (output, args, started)
    config = _configuration(args)
    configurations = _default_configurations()

    # Train-only stage. No dev path is touched before the frozen protocol exists.
    v11_root = Path(args.v11_dir).resolve()
    v12_root = Path(args.v12_dir).resolve()
    v13_root = Path(args.v13_dir).resolve()
    train_oof_path = Path(args.train_oof).resolve()
    train_durations_path = Path(args.train_durations).resolve()
    train_events_path = heads._validated_split_event_file(args.train_events_csv, "train")
    v13_protocol, v13_protocol_path, v13_oof_path, v13_oof, ordered_oof = _load_v13_oof(v13_root)
    _validate_v13_lineage(v13_protocol, v13_oof, train_oof_path, v11_root, v12_root)

    train_durations, _ = heads._duration_identity(train_durations_path)
    train_events = heads.merge_event_rows(heads._load_event_table(train_events_path, "train"))
    train_patients = set(v13_oof["patient_ids"].astype(str))
    train_records = set(v13_oof["record_ids"].astype(str))
    heads._validate_event_rows(train_events, train_patients, train_records, train_durations, "train")
    recording_hours = sum(train_durations.values()) / 3600.0
    tables = {
        name: persistent_threshold_metric_table(
            v13_oof["patient_ids"], v13_oof["record_ids"], v13_oof["starts_seconds"],
            ordered_oof[:, index], v13_oof["target_burden"], level,
            configurations[name], recording_hours,
        )
        for index, (name, level) in enumerate(zip(TIER_NAMES, TIER_LEVELS))
    }
    selection = select_persistent_joint_working_point(tables)
    selection_path = output / "train_oof_persistence_selection.json"
    selection_path.write_text(
        json.dumps(heads._json_safe({
            "status": "selected" if selection else "rejected_on_train_oof",
            "selection": selection,
            "metric_tables": tables,
            "source_v13_freeze_token": v13_protocol["freeze_token"],
        }), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    oof_copy_path = output / "train_oof_persistent_tier_probabilities.npz"
    heads._save_npz(oof_copy_path, {
        "patient_ids": v13_oof["patient_ids"],
        "record_ids": v13_oof["record_ids"],
        "starts_seconds": v13_oof["starts_seconds"],
        "oof_fold": v13_oof["oof_fold"],
        "target_burden": v13_oof["target_burden"],
        "tier10_probability": ordered_oof[:, 0],
        "tier30_probability": ordered_oof[:, 1],
        "tier90_probability": ordered_oof[:, 2],
        "schema_id": np.asarray(PERSISTENCE_SCHEMA),
        "split": np.asarray("train_oof"),
    })

    common_inputs = {
        "train_oof": heads._fingerprint(train_oof_path),
        "train_durations": heads._fingerprint(train_durations_path),
        "train_events": heads._fingerprint(train_events_path),
        "v11_model": heads._fingerprint(v11_root / "burden_model.ubj"),
        "v11_frozen_protocol": heads._fingerprint(v11_root / "frozen_protocol.json"),
        "v12_regressor": heads._fingerprint(v12_root / "direct_burden_regressor.ubj"),
        "v12_frozen_protocol": heads._fingerprint(v12_root / "frozen_protocol.json"),
        "v13_frozen_protocol": heads._fingerprint(v13_protocol_path),
        "v13_train_oof": heads._fingerprint(v13_oof_path),
    }
    source = heads._fingerprint(Path(__file__))
    dependencies = _source_dependency_fingerprints()
    if selection is None:
        frozen_values = {
            "status": "rejected_on_train_oof",
            "reason": "no persistent ordered tier configuration satisfies train OOF gates",
            "configuration": config,
            "configuration_sha256": _sha256_json(config),
            "selection": None,
            "train_input_fingerprints": common_inputs,
            "source": source,
            "source_dependencies": dependencies,
            "frozen_artifacts": {
                selection_path.name: heads._fingerprint(selection_path),
                oof_copy_path.name: heads._fingerprint(oof_copy_path),
            },
            "dev_policy": "must not load dev after train OOF rejection",
            "eval_policy": "unsupported and never accessed",
            "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        protocol = {**frozen_values, "freeze_token": _freeze_token(frozen_values)}
        (output / "frozen_protocol.json").write_text(
            json.dumps(heads._json_safe(protocol), indent=2, sort_keys=True), encoding="utf-8"
        )
        verify_frozen_fingerprints(protocol)
        _TRAIN_STAGE_CONTEXT = None
        _write_manifest(
            output, "rejected_on_train_oof; dev and eval not loaded", args, started,
            protocol, False, frozen_values["reason"],
        )
        raise RuntimeError(frozen_values["reason"])

    train_oof = heads._validated_train_oof(train_oof_path)
    for key in ("patient_ids", "record_ids", "starts_seconds", "oof_fold"):
        if not np.array_equal(np.asarray(train_oof[key]), np.asarray(v13_oof[key])):
            raise ValueError(f"v11/v13 train OOF row identity mismatch: {key}")
    train_features = heads.causal_probability_history_features(
        train_oof["patient_ids"], train_oof["record_ids"], train_oof["starts_seconds"],
        train_oof["selected_oof_probability"],
    )
    recomputed_target = heads.trailing_burden_target(
        train_oof["patient_ids"], train_oof["record_ids"], train_oof["starts_seconds"],
        train_durations, train_events,
    )
    if not np.allclose(recomputed_target, v13_oof["target_burden"], atol=1e-7, rtol=0.0):
        raise ValueError("v13 target burden does not match the selected train data")
    final_models, final_training_audit = heads._fit_final_heads(
        train_features, recomputed_target, train_oof["patient_ids"], args
    )
    model_paths = {}
    for name, model in final_models.items():
        path = output / f"{name}_classifier.ubj"
        model.save_model(path)
        model_paths[name] = path

    frozen_values = {
        "status": "frozen_before_dev",
        "architecture": {
            "continuous_burden": "unchanged v12 direct regressor",
            "tier_alerts": "v13 three independent XGBClassifier heads plus causal persistence",
            "fusion": "none into continuous burden",
            "tier_oof_scope": (
                "v13 tier-head OOF is patient-disjoint at the tier layer; upstream v11 OOF "
                "was not nested inside that outer fold"
            ),
        },
        "configuration": config,
        "configuration_sha256": _sha256_json(config),
        "selection": selection,
        "final_training_audit": final_training_audit,
        "train_input_fingerprints": common_inputs,
        "source": source,
        "source_dependencies": dependencies,
        "frozen_artifacts": {
            selection_path.name: heads._fingerprint(selection_path),
            oof_copy_path.name: heads._fingerprint(oof_copy_path),
            **{path.name: heads._fingerprint(path) for path in model_paths.values()},
        },
        "selection_source": "v13 ordered train OOF probabilities only",
        "known_oof_limitation": (
            "upstream v11 probabilities were patient-OOF but not regenerated with nested outer-fold exclusion"
        ),
        "dev_policy": "one-shot iterative development benchmark after freeze; not validation or evaluation",
        "eval_policy": "unsupported and never accessed",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    protocol = {**frozen_values, "freeze_token": _freeze_token(frozen_values)}
    freeze_path = output / "frozen_protocol.json"
    freeze_path.write_text(
        json.dumps(heads._json_safe(protocol), indent=2, sort_keys=True), encoding="utf-8"
    )
    verify_frozen_fingerprints(protocol)
    _TRAIN_STAGE_CONTEXT = None

    dev_loaded = False
    accepted = False
    try:
        v11_model, v11_calibrator = heads._load_v11_classifier(v11_root)
        v12_model = heads._load_v12_regressor(v12_root)
        tier_models = heads._load_tier_models(output)
        verify_frozen_fingerprints(protocol)

        dev_loaded = True
        dev_data_path = Path(args.dev_data).resolve()
        dev_durations_path = Path(args.dev_durations).resolve()
        dev_data = WindowBatch.from_npz(dev_data_path)
        dev_durations, _ = heads._duration_identity(dev_durations_path)
        dev_patients, dev_records, verified_durations = heads._batch_identity(
            dev_data, heads._load_durations(dev_durations_path)
        )
        if verified_durations != dev_durations:
            raise ValueError("dev durations are inconsistent")
        heads.assert_disjoint_split_patients({"train": train_patients, "dev": dev_patients})
        dev_events_path = heads._validated_split_event_file(args.dev_events_csv, "dev")
        dev_events = heads.merge_event_rows(heads._load_event_table(dev_events_path, "dev"))
        heads._validate_event_rows(dev_events, dev_patients, dev_records, dev_durations, "dev")

        dev_raw_base = heads.score_full_timeline(v11_model, dev_data, args.inference_chunk_rows)
        dev_calibrated = v11_calibrator.transform(dev_raw_base)
        dev_tier_features = heads.causal_probability_history_features(
            dev_data.patient_ids, dev_data.record_ids, dev_data.starts_seconds, dev_raw_base
        )
        dev_continuous_features = heads.causal_probability_history_features(
            dev_data.patient_ids, dev_data.record_ids, dev_data.starts_seconds, dev_calibrated
        )
        dev_continuous = heads.predict_direct_burden(v12_model, dev_continuous_features)
        dev_target = heads.trailing_burden_target(
            dev_data.patient_ids, dev_data.record_ids, dev_data.starts_seconds,
            dev_durations, dev_events,
        )
        dev_raw_tiers = np.column_stack([
            heads._positive_probability(tier_models[name], dev_tier_features) for name in TIER_NAMES
        ])
        dev_ordered, dev_ordinal_audit = heads.enforce_ordinal_probabilities(dev_raw_tiers)
        dev_metrics = {
            "benchmark_role": "iterative development benchmark; previous dev results informed v14 design",
            "used_for_model_or_threshold_selection": False,
            "continuous_burden": heads._continuous_metrics(dev_continuous, dev_target),
            "tiers": _persistent_tier_metrics(
                dev_data.patient_ids, dev_data.record_ids, dev_data.starts_seconds,
                dev_ordered, dev_target, selection, dev_durations,
            ),
            "ordinal_projection": dev_ordinal_audit,
        }
        checks = heads.benchmark_acceptance_checks(dev_metrics)
        accepted = all(checks.values())
        prediction_path = output / "dev_tiered_burden_persistence_predictions.npz"
        heads._save_npz(prediction_path, {
            "patient_ids": dev_data.patient_ids,
            "record_ids": dev_data.record_ids,
            "starts_seconds": dev_data.starts_seconds,
            "target_burden": dev_target,
            "continuous_burden_v12": dev_continuous,
            "raw_v11_probability": dev_raw_base.astype(np.float32),
            "calibrated_v11_probability_for_v12": dev_calibrated.astype(np.float32),
            "raw_tier10_probability": dev_raw_tiers[:, 0],
            "raw_tier30_probability": dev_raw_tiers[:, 1],
            "raw_tier90_probability": dev_raw_tiers[:, 2],
            "tier10_probability": dev_ordered[:, 0],
            "tier30_probability": dev_ordered[:, 1],
            "tier90_probability": dev_ordered[:, 2],
            "tier10_threshold": np.asarray(selection["tiers"]["tier10"]["threshold"]),
            "tier30_threshold": np.asarray(selection["tiers"]["tier30"]["threshold"]),
            "tier90_threshold": np.asarray(selection["tiers"]["tier90"]["threshold"]),
            "tier10_persistence_seconds": np.asarray(selection["tiers"]["tier10"]["persistence_seconds"]),
            "tier30_persistence_seconds": np.asarray(selection["tiers"]["tier30"]["persistence_seconds"]),
            "tier90_persistence_seconds": np.asarray(selection["tiers"]["tier90"]["persistence_seconds"]),
            "split": np.asarray("dev_iterative_development_benchmark"),
            "freeze_token": np.asarray(protocol["freeze_token"]),
        })
        (output / "metrics.json").write_text(
            json.dumps(heads._json_safe({
                "format_version": 1,
                "status": (
                    "accepted_on_iterative_development_benchmark"
                    if accepted else "rejected_on_iterative_development_benchmark"
                ),
                "accepted": accepted,
                "train_oof_selection": selection,
                "dev": dev_metrics,
                "dev_acceptance_checks": checks,
                "continuous_display_contract": "v12 regressor only; no tier hard fusion",
                "eval_loaded": False,
            }), indent=2, sort_keys=True, allow_nan=False),
            encoding="utf-8",
        )
        verify_frozen_fingerprints(protocol)
    except Exception as error:
        _write_manifest(
            output, "rejected_after_freeze; eval not loaded", args, started,
            protocol, dev_loaded, str(error),
        )
        raise

    terminal_status = (
        "accepted_on_iterative_development_benchmark; eval not loaded"
        if accepted else "rejected_on_iterative_development_benchmark; eval not loaded"
    )
    _write_manifest(output, terminal_status, args, started, protocol, True)
    if not accepted:
        raise RuntimeError("persistent tier heads failed iterative dev acceptance")


def main():
    global _TRAIN_STAGE_CONTEXT
    try:
        return _run()
    except Exception as error:
        context = _TRAIN_STAGE_CONTEXT
        _TRAIN_STAGE_CONTEXT = None
        if context is not None:
            output, args, started = context
            if not (output / "run_manifest.json").exists():
                _write_train_stage_rejection_manifest(output, args, started, error)
        raise


if __name__ == "__main__":
    main()
