"""Train independent train-only burden-tier heads on v11 probability history.

The v12 regressor remains the sole source of displayed continuous burden.  The
three classifiers in this experiment drive only 10%, 30%, and 90% escalation
notifications.  All model and working-point choices use patient-level train
OOF predictions; dev is opened once, after the complete protocol is frozen,
and is explicitly an iterative development benchmark because v12 dev results
informed this design.  Evaluation data is unsupported and never accessed.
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
    from .optimized_pipeline.calibration import PlattCalibrator
    from .optimized_pipeline.contracts import WindowBatch
    from .train_tusz_burden_head import (
        BURDEN_HEAD_SCHEMA_ID,
        _duration_identity,
        _fingerprint,
        _json_safe,
        _save_npz,
        score_full_timeline,
    )
    from .train_tusz_direct_burden_regression import (
        causal_probability_history_features,
        predict_direct_burden,
        trailing_burden_target,
        _validated_split_event_file,
    )
    from .train_tusz_official_baseline import (
        _batch_identity,
        _load_durations,
        _load_event_table,
        _validate_event_rows,
    )
    from .train_tusz_sequential_confirmation import (
        FEATURE_SCHEMA_ID,
        assert_disjoint_split_patients,
        merge_event_rows,
    )
except ImportError:
    from optimized_pipeline.burden import Notification, notification_reference_metrics
    from optimized_pipeline.calibration import PlattCalibrator
    from optimized_pipeline.contracts import WindowBatch
    from train_tusz_burden_head import (
        BURDEN_HEAD_SCHEMA_ID,
        _duration_identity,
        _fingerprint,
        _json_safe,
        _save_npz,
        score_full_timeline,
    )
    from train_tusz_direct_burden_regression import (
        causal_probability_history_features,
        predict_direct_burden,
        trailing_burden_target,
        _validated_split_event_file,
    )
    from train_tusz_official_baseline import (
        _batch_identity,
        _load_durations,
        _load_event_table,
        _validate_event_rows,
    )
    from train_tusz_sequential_confirmation import (
        FEATURE_SCHEMA_ID,
        assert_disjoint_split_patients,
        merge_event_rows,
    )


TIER_LEVELS = (0.10, 0.30, 0.90)
TIER_NAMES = ("tier10", "tier30", "tier90")
OOF_FOLDS = 5
FEATURE_SCHEMA = "causal_probability_history_burden_v1"
TIER_INPUT_SCHEMA = "causal_v11_raw_probability_history_13_v1"
TIER_SCHEMA = "independent_probability_history_burden_tiers_v1"
RESET_RATIO = 0.8
COOLDOWN_SECONDS = 300.0
MINIMUM_HISTORY_SECONDS = 60.0
MATCH_TOLERANCE_SECONDS = 10.0
FALSE_ESCALATION_CEILINGS = {"tier10": 1.5, "tier30": 0.65}
MINIMUM_TIER_SENSITIVITY = {"tier10": 0.25, "tier30": 0.061}
SOURCE_DEPENDENCIES = (
    "optimized_pipeline/burden.py",
    "optimized_pipeline/calibration.py",
    "optimized_pipeline/contracts.py",
    "train_tusz_burden_head.py",
    "train_tusz_direct_burden_regression.py",
    "train_tusz_official_baseline.py",
    "train_tusz_sequential_confirmation.py",
)
_TRAIN_STAGE_CONTEXT = None


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v11-dir", required=True)
    parser.add_argument("--v12-dir", required=True)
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
    parser.add_argument(
        "--probability-thresholds",
        type=float,
        nargs="+",
        default=tuple(np.arange(0.05, 1.01, 0.05)),
    )
    return parser.parse_args()


def _sha256_json(value):
    return hashlib.sha256(
        json.dumps(_json_safe(value), sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _freeze_token(values):
    return _sha256_json(values)


def _source_dependency_fingerprints():
    root = Path(__file__).resolve().parent
    return {relative: _fingerprint(root / relative) for relative in SOURCE_DEPENDENCIES}


def verify_frozen_fingerprints(protocol):
    """Verify the token and every path fingerprint bound before dev access."""

    values = dict(protocol)
    expected_token = values.pop("freeze_token")
    if _freeze_token(values) != expected_token:
        raise ValueError("tier protocol freeze token does not match its payload")
    groups = (
        {"source": protocol["source"]},
        protocol["train_input_fingerprints"],
        protocol["source_dependencies"],
        protocol["frozen_artifacts"],
    )
    for group in groups:
        for expected in group.values():
            actual = _fingerprint(expected["path"])
            if actual["sha256"] != expected["sha256"]:
                raise ValueError(f"frozen fingerprint changed: {expected['path']}")
    if protocol["configuration_sha256"] != _sha256_json(protocol["configuration"]):
        raise ValueError("frozen configuration fingerprint changed")
    return True


def _validated_train_oof(path):
    with np.load(path, allow_pickle=False) as data:
        required = {
            "patient_ids",
            "record_ids",
            "starts_seconds",
            "selected_oof_probability",
            "target_labels",
            "oof_fold",
            "feature_schema_id",
            "split",
            "source_feature_schema_id",
        }
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"v11 OOF artifact is missing fields: {sorted(missing)}")
        if str(data["split"]) != "train":
            raise ValueError("tier heads require train OOF data")
        if str(data["source_feature_schema_id"]) != FEATURE_SCHEMA_ID:
            raise ValueError("v11 source feature schema is incompatible")
        if str(data["feature_schema_id"]) != BURDEN_HEAD_SCHEMA_ID:
            raise ValueError("v11 burden-head feature schema is incompatible")
        output = {name: np.asarray(data[name]).copy() for name in required if name != "split"}
    scalar_keys = {"source_feature_schema_id", "feature_schema_id"}
    shapes = {np.asarray(value).shape for key, value in output.items() if key not in scalar_keys}
    if len(shapes) != 1:
        raise ValueError("v11 OOF arrays are not aligned")
    validate_patient_folds(output["patient_ids"], output["oof_fold"])
    return output


def validate_upstream_contracts(v11_root, v12_root, train_oof_path, v11_frozen, v12_frozen):
    """Bind v11 OOF/classifier and v12 regressor to their frozen lineage."""

    v11_root = Path(v11_root)
    v12_root = Path(v12_root)
    checks = (
        (v11_root / "burden_model.ubj", v11_frozen["model_sha256"], "v11 model"),
        (v12_root / "direct_burden_regressor.ubj", v12_frozen["model_sha256"], "v12 model"),
        (
            Path(train_oof_path),
            v11_frozen["frozen_artifacts"]["train_oof_hard_negatives.npz"]["sha256"],
            "v11 train OOF",
        ),
    )
    for path, expected, name in checks:
        if _fingerprint(path)["sha256"] != expected:
            raise ValueError(f"{name} fingerprint does not match its frozen protocol")
    if v12_frozen["feature_schema_id"] != FEATURE_SCHEMA or int(v12_frozen["feature_dimension"]) != 13:
        raise ValueError("v12 regressor feature contract is incompatible")
    v12_oof = v12_frozen["train_input_fingerprints"]["train_oof"]["sha256"]
    if v12_oof != checks[2][1]:
        raise ValueError("v12 regressor was not trained from the selected v11 OOF artifact")
    for name, current_path in (
        ("v11_dir_model", v11_root / "burden_model.ubj"),
        ("v11_frozen_protocol", v11_root / "frozen_protocol.json"),
    ):
        if v12_frozen["train_input_fingerprints"][name]["sha256"] != _fingerprint(current_path)["sha256"]:
            raise ValueError(f"v12 regressor upstream {name} does not match the selected v11 run")
    return True


def validate_patient_folds(patient_ids, fold_ids, folds=OOF_FOLDS):
    patient_ids = np.asarray(patient_ids).astype(str)
    fold_ids = np.asarray(fold_ids)
    if patient_ids.ndim != 1 or patient_ids.shape != fold_ids.shape:
        raise ValueError("patient ids and OOF folds must be aligned vectors")
    if set(int(value) for value in np.unique(fold_ids)) != set(range(folds)):
        raise ValueError(f"OOF artifact must contain exactly folds 0 through {folds - 1}")
    for patient in np.unique(patient_ids):
        assigned = np.unique(fold_ids[patient_ids == patient])
        if assigned.size != 1:
            raise ValueError(f"patient spans multiple OOF folds: {patient}")
    return True


def balanced_class_weight(labels):
    """Return XGBoost's positive class multiplier and its auditable counts."""

    labels = np.asarray(labels)
    if labels.ndim != 1 or not np.isin(labels, [0, 1]).all():
        raise ValueError("tier labels must be a binary vector")
    positives = int(np.sum(labels == 1))
    negatives = int(np.sum(labels == 0))
    if not positives or not negatives:
        raise ValueError("each tier training partition must contain both classes")
    return float(negatives / positives), {"positive_rows": positives, "negative_rows": negatives}


def sample_patient_rows(labels, patient_ids, maximum_rows_per_patient, random_state):
    """Bound cost and approximately preserve each patient's class prevalence."""

    labels = np.asarray(labels)
    patient_ids = np.asarray(patient_ids).astype(str)
    if labels.shape != patient_ids.shape or maximum_rows_per_patient < 2:
        raise ValueError("invalid patient sampling inputs")
    rng = np.random.default_rng(random_state)
    selected = []
    order = np.argsort(patient_ids, kind="stable")
    boundaries = np.flatnonzero(
        patient_ids[order][1:] != patient_ids[order][:-1]
    ) + 1
    for rows in np.split(order, boundaries):
        if rows.size <= maximum_rows_per_patient:
            selected.append(rows)
            continue
        positive = rows[labels[rows] == 1]
        negative = rows[labels[rows] == 0]
        positive_count = int(round(maximum_rows_per_patient * positive.size / rows.size))
        if positive.size:
            positive_count = max(1, positive_count)
        if negative.size:
            positive_count = min(positive_count, maximum_rows_per_patient - 1)
        positive_count = min(positive_count, positive.size)
        negative_count = min(maximum_rows_per_patient - positive_count, negative.size)
        remaining = maximum_rows_per_patient - positive_count - negative_count
        if remaining:
            positive_count += min(positive.size - positive_count, remaining)
            remaining = maximum_rows_per_patient - positive_count - negative_count
            negative_count += min(negative.size - negative_count, remaining)
        chosen = np.concatenate((
            rng.choice(positive, positive_count, replace=False) if positive_count else np.empty(0, dtype=int),
            rng.choice(negative, negative_count, replace=False) if negative_count else np.empty(0, dtype=int),
        ))
        selected.append(np.sort(chosen))
    return np.sort(np.concatenate(selected)).astype(np.int64)


def _create_classifier(labels, random_state, n_estimators, max_depth, scale_pos_weight):
    try:
        from xgboost import XGBClassifier
    except ImportError as error:
        raise RuntimeError("XGBoost is required") from error
    return XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=0.05,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
        n_jobs=-1,
    )


def _positive_probability(model, features):
    predicted = np.asarray(model.predict_proba(features), dtype=float)
    if predicted.shape != (features.shape[0], 2) or not np.isfinite(predicted).all():
        raise ValueError("tier classifier returned invalid probabilities")
    return np.clip(predicted[:, 1], 0.0, 1.0).astype(np.float32)


def fit_patient_oof_tier_probabilities(
    features,
    target_burden,
    patient_ids,
    fold_ids,
    maximum_rows_per_patient=1000,
    n_estimators=300,
    max_depth=3,
    random_state=42,
    model_factory=None,
):
    """Fit 15 independent models and score each row only with its held-out fold."""

    features = np.asarray(features)
    target_burden = np.asarray(target_burden, dtype=float)
    patient_ids = np.asarray(patient_ids).astype(str)
    fold_ids = np.asarray(fold_ids)
    if features.ndim != 2 or features.shape[1] != 13:
        raise ValueError("tier features must have shape (rows, 13)")
    if features.shape[0] != target_burden.size or patient_ids.shape != target_burden.shape:
        raise ValueError("tier OOF inputs are not aligned")
    validate_patient_folds(patient_ids, fold_ids)
    factory = model_factory or _create_classifier
    raw = np.full((target_burden.size, len(TIER_LEVELS)), np.nan, dtype=np.float32)
    audits = []
    all_patients = set(patient_ids)
    for tier_index, (tier_name, level) in enumerate(zip(TIER_NAMES, TIER_LEVELS)):
        labels = (target_burden + 1e-9 >= level).astype(np.int8)
        for fold in range(OOF_FOLDS):
            held_out = fold_ids == fold
            held_patients = set(patient_ids[held_out])
            training_mask = fold_ids != fold
            training_patients = all_patients - held_patients
            selected_local = sample_patient_rows(
                labels[training_mask], patient_ids[training_mask], maximum_rows_per_patient,
                random_state + 100 * tier_index + fold,
            )
            training_indices = np.flatnonzero(training_mask)[selected_local]
            class_weight, counts = balanced_class_weight(labels[training_indices])
            model = factory(
                labels[training_indices], random_state + 100 * tier_index + fold,
                n_estimators, max_depth, class_weight,
            )
            model.fit(features[training_indices], labels[training_indices])
            held_indices = np.flatnonzero(held_out)
            raw[held_indices, tier_index] = _positive_probability(model, features[held_indices])
            audits.append({
                "tier": tier_name,
                "fold": fold,
                "training_patients": sorted(training_patients),
                "scored_patients": sorted(held_patients),
                "training_rows": int(training_indices.size),
                "scored_rows": int(held_indices.size),
                "scale_pos_weight": class_weight,
                **counts,
            })
    if not np.isfinite(raw).all():
        raise AssertionError("every train row must receive three finite OOF probabilities")
    for audit in audits:
        if set(audit["training_patients"]) & set(audit["scored_patients"]):
            raise AssertionError("OOF patient leakage detected")
    return raw, audits


def enforce_ordinal_probabilities(probabilities):
    """L2-project rows onto p10 >= p30 >= p90 using three-point PAVA."""

    raw = np.asarray(probabilities, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != 3 or not np.isfinite(raw).all():
        raise ValueError("ordinal probabilities must have shape (rows, 3) and be finite")
    if np.any((raw < 0) | (raw > 1)):
        raise ValueError("ordinal probabilities must be in [0, 1]")
    output = raw.copy()
    a, b, c = raw[:, 0], raw[:, 1], raw[:, 2]
    ab = a < b
    ab_mean = (a + b) / 2.0
    ab_only = ab & (ab_mean >= c)
    output[ab_only, 0] = ab_mean[ab_only]
    output[ab_only, 1] = ab_mean[ab_only]
    abc_from_ab = ab & ~ab_only
    all_mean = (a + b + c) / 3.0
    output[abc_from_ab] = all_mean[abc_from_ab, None]
    bc = ~ab & (b < c)
    bc_mean = (b + c) / 2.0
    bc_only = bc & (a >= bc_mean)
    output[bc_only, 1] = bc_mean[bc_only]
    output[bc_only, 2] = bc_mean[bc_only]
    abc_from_bc = bc & ~bc_only
    output[abc_from_bc] = all_mean[abc_from_bc, None]
    if np.any(output[:, 0] + 1e-12 < output[:, 1]) or np.any(output[:, 1] + 1e-12 < output[:, 2]):
        raise AssertionError("ordinal probability projection failed")
    audit = {
        "rows": int(raw.shape[0]),
        "raw_violation_rows": int(np.sum((a < b) | (b < c))),
        "projected_rows": int(np.sum(np.any(np.abs(output - raw) > 1e-12, axis=1))),
        "maximum_absolute_adjustment": float(np.max(np.abs(output - raw), initial=0.0)),
        "constraint": "p90 <= p30 <= p10",
        "method": "row-wise L2 isotonic projection (PAVA)",
    }
    return output.astype(np.float32), audit


def ordered_tier_output(probabilities):
    ordered, audit = enforce_ordinal_probabilities(probabilities)
    return {
        "tier10_probability": ordered[:, 0],
        "tier30_probability": ordered[:, 1],
        "tier90_probability": ordered[:, 2],
    }, audit


def build_probability_notifications(
    patient_ids,
    record_ids,
    starts_seconds,
    probability,
    threshold,
    level,
    reset_ratio=RESET_RATIO,
    cooldown_seconds=COOLDOWN_SECONDS,
    minimum_history_seconds=MINIMUM_HISTORY_SECONDS,
):
    """Emit causal record-local alerts with 0.8 hysteresis and 300 s cooldown."""

    patient_ids = np.asarray(patient_ids).astype(str)
    record_ids = np.asarray(record_ids).astype(str)
    starts = np.asarray(starts_seconds, dtype=float)
    probability = np.asarray(probability, dtype=float)
    if not (patient_ids.shape == record_ids.shape == starts.shape == probability.shape):
        raise ValueError("notification inputs are not aligned")
    if probability.ndim != 1 or not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("notification probabilities must be a finite [0, 1] vector")
    if not 0 < threshold <= 1 or not 0 <= reset_ratio < 1 or cooldown_seconds < 0:
        raise ValueError("notification state-machine configuration is invalid")
    output = []
    previous_key = None
    previous_start = None
    armed = True
    last_notification = -np.inf
    segment_start = 0.0
    reset_threshold = threshold * reset_ratio
    for patient, record, start, value in zip(patient_ids, record_ids, starts, probability):
        key = (patient, record)
        discontinuity = key != previous_key or previous_start is None or not np.isclose(start - previous_start, 1.0, atol=1e-6, rtol=0.0)
        if discontinuity:
            armed = True
            last_notification = -np.inf
            segment_start = float(start)
        history = float(start) - segment_start + 1.0
        available_at = float(start) + 1.0
        if value < reset_threshold:
            armed = True
        elif (
            history + 1e-9 >= minimum_history_seconds
            and value >= threshold
            and armed
            and available_at - last_notification + 1e-9 >= cooldown_seconds
        ):
            output.append(Notification(str(record), available_at, str(level), float(value)))
            armed = False
            last_notification = available_at
        previous_key = key
        previous_start = float(start)
    return sorted(output)


def _build_probability_notifications_many(
    patient_ids,
    record_ids,
    starts_seconds,
    probability,
    thresholds,
    level,
    reset_ratio=RESET_RATIO,
    cooldown_seconds=COOLDOWN_SECONDS,
    minimum_history_seconds=MINIMUM_HISTORY_SECONDS,
):
    """Evaluate all working points in one causal full-timeline pass."""

    patient_ids = np.asarray(patient_ids).astype(str)
    record_ids = np.asarray(record_ids).astype(str)
    starts = np.asarray(starts_seconds, dtype=float)
    probability = np.asarray(probability, dtype=float)
    thresholds = np.asarray(sorted(set(float(value) for value in thresholds)), dtype=float)
    if not (patient_ids.shape == record_ids.shape == starts.shape == probability.shape):
        raise ValueError("notification inputs are not aligned")
    if probability.ndim != 1 or not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("notification probabilities must be a finite [0, 1] vector")
    if thresholds.size == 0 or np.any((thresholds <= 0) | (thresholds > 1)):
        raise ValueError("notification thresholds must be in (0, 1]")
    if not 0 <= reset_ratio < 1 or cooldown_seconds < 0:
        raise ValueError("notification state-machine configuration is invalid")
    output = [[] for _ in thresholds]
    armed = np.ones(thresholds.size, dtype=bool)
    last_notification = np.full(thresholds.size, -np.inf)
    previous_key = None
    previous_start = None
    segment_start = 0.0
    reset_thresholds = thresholds * reset_ratio
    for patient, record, start, value in zip(patient_ids, record_ids, starts, probability):
        key = (patient, record)
        discontinuity = key != previous_key or previous_start is None or not np.isclose(
            start - previous_start, 1.0, atol=1e-6, rtol=0.0
        )
        if discontinuity:
            armed[:] = True
            last_notification[:] = -np.inf
            segment_start = float(start)
        armed[value < reset_thresholds] = True
        history = float(start) - segment_start + 1.0
        available_at = float(start) + 1.0
        if history + 1e-9 >= minimum_history_seconds:
            firing = np.flatnonzero(
                (value >= thresholds)
                & armed
                & (available_at - last_notification + 1e-9 >= cooldown_seconds)
            )
            for index in firing:
                output[int(index)].append(
                    Notification(str(record), available_at, str(level), float(value))
                )
            armed[firing] = False
            last_notification[firing] = available_at
        previous_key = key
        previous_start = float(start)
    return {float(threshold): sorted(items) for threshold, items in zip(thresholds, output)}


def threshold_metric_table(
    patient_ids,
    record_ids,
    starts_seconds,
    probabilities,
    target_burden,
    level,
    thresholds,
    recording_hours,
):
    if recording_hours <= 0:
        raise ValueError("recording hours must be positive")
    reference = build_probability_notifications(
        patient_ids, record_ids, starts_seconds, target_burden, level, f"truth_{level:.2f}"
    )
    predicted_by_threshold = _build_probability_notifications_many(
        patient_ids, record_ids, starts_seconds, probabilities, thresholds, f"head_{level:.2f}"
    )
    table = []
    for threshold in sorted(set(float(value) for value in thresholds)):
        predicted = predicted_by_threshold[threshold]
        metric = notification_reference_metrics(reference, predicted, MATCH_TOLERANCE_SECONDS)
        table.append({
            "threshold": threshold,
            **metric,
            "false_escalations_per_hour": metric["false_predicted_notifications"] / recording_hours,
        })
    return table


def select_joint_thresholds(
    metric_tables,
    ceilings=FALSE_ESCALATION_CEILINGS,
    minimum_sensitivity=MINIMUM_TIER_SENSITIVITY,
):
    """Jointly select ordered thresholds without consulting dev."""

    if set(metric_tables) != set(TIER_NAMES):
        raise ValueError("metric tables must cover tier10, tier30, and tier90")
    feasible = []
    for row10 in metric_tables["tier10"]:
        if row10["false_escalations_per_hour"] > ceilings["tier10"] + 1e-12:
            continue
        if (row10["reference_sensitivity"] or 0.0) + 1e-12 < minimum_sensitivity["tier10"]:
            continue
        for row30 in metric_tables["tier30"]:
            if row30["false_escalations_per_hour"] > ceilings["tier30"] + 1e-12:
                continue
            if (row30["reference_sensitivity"] or 0.0) + 1e-12 < minimum_sensitivity["tier30"]:
                continue
            if row10["threshold"] > row30["threshold"] + 1e-12:
                continue
            for row90 in metric_tables["tier90"]:
                if row30["threshold"] <= row90["threshold"] + 1e-12:
                    feasible.append((row10, row30, row90))
    if not feasible:
        return None

    def sensitivity(row):
        value = row["reference_sensitivity"]
        return 0.0 if value is None else float(value)

    def rank(rows):
        s10, s30, s90 = (sensitivity(row) for row in rows)
        error = rows[0]["false_escalations_per_hour"] + rows[1]["false_escalations_per_hour"]
        return (min(s10, s30), s10 + s30, s90, -error, -sum(row["threshold"] for row in rows))

    chosen = max(feasible, key=rank)
    return {
        "selection_objective": (
            "meet tier10/tier30 sensitivity and false-escalation gates, then "
            "maximize min(sensitivity10,sensitivity30), sum, and diagnostic sensitivity90"
        ),
        "minimum_sensitivity": minimum_sensitivity,
        "feasible_combinations": len(feasible),
        "threshold_order_constraint": "t10 <= t30 <= t90",
        "probability_order_constraint": "p10 >= p30 >= p90",
        "tiers": {name: dict(row) for name, row in zip(TIER_NAMES, chosen)},
    }


def _fit_final_heads(features, target_burden, patient_ids, args):
    models = {}
    audit = {}
    for tier_index, (name, level) in enumerate(zip(TIER_NAMES, TIER_LEVELS)):
        labels = (target_burden + 1e-9 >= level).astype(np.int8)
        selected = sample_patient_rows(
            labels, patient_ids, args.maximum_rows_per_patient, args.random_state + 1000 + tier_index
        )
        weight, counts = balanced_class_weight(labels[selected])
        model = _create_classifier(
            labels[selected], args.random_state + 1000 + tier_index,
            args.n_estimators, args.max_depth, weight,
        )
        model.fit(features[selected], labels[selected])
        models[name] = model
        audit[name] = {"training_rows": int(selected.size), "scale_pos_weight": weight, **counts}
    return models, audit


def _load_v11_classifier(v11_dir):
    try:
        from xgboost import XGBClassifier
    except ImportError as error:
        raise RuntimeError("XGBoost is required") from error
    root = Path(v11_dir).resolve()
    frozen = json.loads((root / "frozen_protocol.json").read_text(encoding="utf-8"))
    model_path = root / "burden_model.ubj"
    if _fingerprint(model_path)["sha256"] != frozen["model_sha256"]:
        raise ValueError("v11 classifier fingerprint does not match its frozen protocol")
    model = XGBClassifier()
    model.load_model(model_path)
    return model, PlattCalibrator(**frozen["calibrator"])


def _load_v12_regressor(v12_dir):
    try:
        from xgboost import XGBRegressor
    except ImportError as error:
        raise RuntimeError("XGBoost is required") from error
    root = Path(v12_dir).resolve()
    frozen = json.loads((root / "frozen_protocol.json").read_text(encoding="utf-8"))
    if frozen["feature_schema_id"] != FEATURE_SCHEMA or int(frozen["feature_dimension"]) != 13:
        raise ValueError("v12 regressor feature contract is incompatible")
    model_path = root / "direct_burden_regressor.ubj"
    if _fingerprint(model_path)["sha256"] != frozen["model_sha256"]:
        raise ValueError("v12 regressor fingerprint does not match its frozen protocol")
    model = XGBRegressor()
    model.load_model(model_path)
    return model


def _load_tier_models(output):
    try:
        from xgboost import XGBClassifier
    except ImportError as error:
        raise RuntimeError("XGBoost is required") from error
    models = {}
    for name in TIER_NAMES:
        model = XGBClassifier()
        model.load_model(Path(output) / f"{name}_classifier.ubj")
        models[name] = model
    return models


def _continuous_metrics(predicted, target):
    error = np.asarray(predicted, dtype=float) - np.asarray(target, dtype=float)
    return {
        "points": int(error.size),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "bias": float(np.mean(error)),
        "source": "unchanged v12 direct continuous regressor; tier heads are not fused",
    }


def _tier_metrics(patient_ids, record_ids, starts, ordered, target, thresholds, durations):
    hours = sum(float(value) for value in durations.values()) / 3600.0
    output = {}
    for index, (name, level) in enumerate(zip(TIER_NAMES, TIER_LEVELS)):
        table = threshold_metric_table(
            patient_ids, record_ids, starts, ordered[:, index], target, level,
            [thresholds[name]], hours,
        )
        output[name] = table[0]
    return output


def benchmark_acceptance_checks(dev_metrics):
    continuous = dev_metrics["continuous_burden"]
    tier10 = dev_metrics["tiers"]["tier10"]
    tier30 = dev_metrics["tiers"]["tier30"]
    return {
        "continuous_mae_at_most_0_060": continuous["mae"] <= 0.060,
        "absolute_continuous_bias_at_most_0_015": abs(continuous["bias"]) <= 0.015,
        "tier10_sensitivity_at_least_0_25": (
            (tier10["reference_sensitivity"] or 0.0) >= 0.25
        ),
        "tier10_error_rate_at_most_1_5_per_hour": (
            tier10["false_escalations_per_hour"] <= 1.5
        ),
        "tier30_sensitivity_at_least_0_061": (
            (tier30["reference_sensitivity"] or 0.0) >= 0.061
        ),
        "tier30_error_rate_at_most_0_65_per_hour": (
            tier30["false_escalations_per_hour"] <= 0.65
        ),
    }


def _write_manifest(output, status, args, started, frozen_protocol, dev_loaded, reason=None):
    output = Path(output)
    artifacts = {
        path.name: _fingerprint(path)
        for path in output.iterdir()
        if path.is_file() and path.name != "run_manifest.json"
    }
    inputs = dict(frozen_protocol["train_input_fingerprints"])
    if dev_loaded:
        for name, value in (
            ("dev_data", args.dev_data),
            ("dev_durations", args.dev_durations),
            ("dev_events", args.dev_events_csv),
        ):
            path = Path(value).resolve()
            if path.is_file():
                inputs[name] = _fingerprint(path)
    manifest = {
        "format_version": 1,
        "status": status,
        "reason": reason,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.monotonic() - started,
        "command": [sys.executable, *sys.argv],
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "inputs": inputs,
        "source": _fingerprint(Path(__file__)),
        "artifacts": artifacts,
        "frozen_protocol": frozen_protocol,
        "data_access_audit": {
            "train_oof_used_for_fit_and_selection": True,
            "dev_loaded_once_after_freeze": bool(dev_loaded),
            "dev_role": "iterative development benchmark; v12 dev informed design",
            "dev_used_for_tuning_in_this_run": False,
            "eval_cli_supported": False,
            "eval_npz_loaded": False,
            "eval_events_loaded": False,
            "historical_eval_metrics_read": False,
        },
    }
    (output / "run_manifest.json").write_text(
        json.dumps(_json_safe(manifest), indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
    )
    return manifest


def _write_train_stage_rejection_manifest(output, args, started, reason):
    """Write a terminal audit without inspecting any dev or eval path."""

    candidate_paths = {
        "train_oof": Path(args.train_oof).resolve(),
        "train_durations": Path(args.train_durations).resolve(),
        "train_events": Path(args.train_events_csv).resolve(),
        "v11_model": Path(args.v11_dir).resolve() / "burden_model.ubj",
        "v11_frozen_protocol": Path(args.v11_dir).resolve() / "frozen_protocol.json",
        "v12_regressor": Path(args.v12_dir).resolve() / "direct_burden_regressor.ubj",
        "v12_frozen_protocol": Path(args.v12_dir).resolve() / "frozen_protocol.json",
    }
    available = {
        name: _fingerprint(path) for name, path in candidate_paths.items() if path.is_file()
    }
    audit_protocol = {
        "status": "not_frozen_train_stage_failure",
        "reason": str(reason),
        "train_input_fingerprints": available,
        "dev_policy": "not loaded because training did not reach protocol freeze",
        "eval_policy": "unsupported and never accessed",
    }
    return _write_manifest(
        output,
        "rejected_during_train_stage; dev and eval not loaded",
        args,
        started,
        audit_protocol,
        False,
        str(reason),
    )


def _configuration(args):
    thresholds = sorted(set(float(value) for value in args.probability_thresholds))
    if not thresholds or thresholds[0] <= 0 or thresholds[-1] > 1:
        raise ValueError("probability thresholds must be unique values in (0, 1]")
    return {
        "schema": TIER_SCHEMA,
        "tier_input_feature_schema": TIER_INPUT_SCHEMA,
        "continuous_v12_feature_schema": FEATURE_SCHEMA,
        "feature_dimension": 13,
        "tier_levels": TIER_LEVELS,
        "folds": OOF_FOLDS,
        "threshold_candidates": thresholds,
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

    # Train-only phase. Dev paths are intentionally not touched above or below this line.
    train_oof_path = Path(args.train_oof).resolve()
    train_durations_path = Path(args.train_durations).resolve()
    train_events_path = _validated_split_event_file(args.train_events_csv, "train")
    train_oof = _validated_train_oof(train_oof_path)
    train_durations, _ = _duration_identity(train_durations_path)
    train_events = merge_event_rows(_load_event_table(train_events_path, "train"))
    train_patients = set(train_oof["patient_ids"].astype(str))
    train_records = set(train_oof["record_ids"].astype(str))
    _validate_event_rows(train_events, train_patients, train_records, train_durations, "train")
    v11_root = Path(args.v11_dir).resolve()
    v12_root = Path(args.v12_dir).resolve()
    v11_frozen_path = v11_root / "frozen_protocol.json"
    v12_frozen_path = v12_root / "frozen_protocol.json"
    v11_frozen = json.loads(v11_frozen_path.read_text(encoding="utf-8"))
    v12_frozen = json.loads(v12_frozen_path.read_text(encoding="utf-8"))
    validate_upstream_contracts(
        v11_root, v12_root, train_oof_path, v11_frozen, v12_frozen
    )
    # The global v11 calibrator saw all train labels, so tier heads consume raw
    # v11 OOF probabilities. Tier-head folds are patient-disjoint, although the
    # upstream v11 folds are not nested inside these outer folds.
    train_probability = train_oof["selected_oof_probability"]
    train_features = causal_probability_history_features(
        train_oof["patient_ids"], train_oof["record_ids"],
        train_oof["starts_seconds"], train_probability,
    )
    train_target = trailing_burden_target(
        train_oof["patient_ids"], train_oof["record_ids"],
        train_oof["starts_seconds"], train_durations, train_events,
    )
    raw_oof, fold_audit = fit_patient_oof_tier_probabilities(
        train_features, train_target, train_oof["patient_ids"], train_oof["oof_fold"],
        args.maximum_rows_per_patient, args.n_estimators, args.max_depth, args.random_state,
    )
    ordered_oof, ordinal_oof_audit = enforce_ordinal_probabilities(raw_oof)
    recording_hours = sum(train_durations.values()) / 3600.0
    tables = {
        name: threshold_metric_table(
            train_oof["patient_ids"], train_oof["record_ids"], train_oof["starts_seconds"],
            ordered_oof[:, index], train_target, level, config["threshold_candidates"], recording_hours,
        )
        for index, (name, level) in enumerate(zip(TIER_NAMES, TIER_LEVELS))
    }
    selection = select_joint_thresholds(tables)
    oof_path = output / "train_oof_tier_probabilities.npz"
    _save_npz(oof_path, {
        "patient_ids": train_oof["patient_ids"],
        "record_ids": train_oof["record_ids"],
        "starts_seconds": train_oof["starts_seconds"],
        "oof_fold": train_oof["oof_fold"],
        "target_burden": train_target,
        "tier10_target": (train_target + 1e-9 >= 0.10).astype(np.int8),
        "tier30_target": (train_target + 1e-9 >= 0.30).astype(np.int8),
        "tier90_target": (train_target + 1e-9 >= 0.90).astype(np.int8),
        "raw_tier10_probability": raw_oof[:, 0],
        "raw_tier30_probability": raw_oof[:, 1],
        "raw_tier90_probability": raw_oof[:, 2],
        "tier10_probability": ordered_oof[:, 0],
        "tier30_probability": ordered_oof[:, 1],
        "tier90_probability": ordered_oof[:, 2],
        "feature_schema_id": np.asarray(TIER_INPUT_SCHEMA),
        "tier_schema_id": np.asarray(TIER_SCHEMA),
        "split": np.asarray("train_oof"),
    })
    selection_path = output / "train_oof_threshold_selection.json"
    selection_payload = {
        "status": "selected" if selection is not None else "rejected_on_train_oof",
        "selection": selection,
        "metric_tables": tables,
        "ordinal_projection": ordinal_oof_audit,
        "fold_audit": fold_audit,
    }
    selection_path.write_text(
        json.dumps(_json_safe(selection_payload), indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
    )

    common_inputs = {
        "train_oof": _fingerprint(train_oof_path),
        "train_durations": _fingerprint(train_durations_path),
        "train_events": _fingerprint(train_events_path),
        "v11_model": _fingerprint(v11_root / "burden_model.ubj"),
        "v11_frozen_protocol": _fingerprint(v11_frozen_path),
        "v12_regressor": _fingerprint(v12_root / "direct_burden_regressor.ubj"),
        "v12_frozen_protocol": _fingerprint(v12_frozen_path),
    }
    source = _fingerprint(Path(__file__))
    dependencies = _source_dependency_fingerprints()
    if selection is None:
        frozen_values = {
            "status": "rejected_on_train_oof",
            "reason": "no jointly feasible ordered thresholds satisfy train OOF ceilings",
            "configuration": config,
            "configuration_sha256": _sha256_json(config),
            "selection": None,
            "train_input_fingerprints": common_inputs,
            "source": source,
            "source_dependencies": dependencies,
            "frozen_artifacts": {
                oof_path.name: _fingerprint(oof_path),
                selection_path.name: _fingerprint(selection_path),
            },
            "dev_policy": "must not load dev after train OOF rejection",
            "eval_policy": "unsupported and never accessed",
            "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        protocol = {**frozen_values, "freeze_token": _freeze_token(frozen_values)}
        (output / "frozen_protocol.json").write_text(
            json.dumps(_json_safe(protocol), indent=2, sort_keys=True), encoding="utf-8"
        )
        verify_frozen_fingerprints(protocol)
        _write_manifest(
            output, "rejected_on_train_oof; dev and eval not loaded", args, started,
            protocol, False, frozen_values["reason"],
        )
        raise RuntimeError(frozen_values["reason"])

    final_models, final_training_audit = _fit_final_heads(
        train_features, train_target, train_oof["patient_ids"], args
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
            "tier_alerts": "three independently trained XGBClassifier heads",
            "tier_input": "raw cross-fitted v11 probability history; no global train-label calibrator",
            "fusion": "none into continuous burden",
            "tier_oof_scope": (
                "tier-head fit excludes held-out patients; upstream v11 OOF folds "
                "are cross-fitted but not nested inside tier folds"
            ),
        },
        "configuration": config,
        "configuration_sha256": _sha256_json(config),
        "selection": selection,
        "ordinal_oof_audit": ordinal_oof_audit,
        "final_training_audit": final_training_audit,
        "train_input_fingerprints": common_inputs,
        "source": source,
        "source_dependencies": dependencies,
        "frozen_artifacts": {
            oof_path.name: _fingerprint(oof_path),
            selection_path.name: _fingerprint(selection_path),
            **{path.name: _fingerprint(path) for path in model_paths.values()},
        },
        "selection_source": "train OOF only; v12 dev informed architecture but not this run's fit or thresholds",
        "known_oof_limitation": (
            "upstream v11 probabilities are patient-OOF per row but were not "
            "regenerated with a nested outer-fold exclusion"
        ),
        "dev_policy": "one-shot iterative development benchmark after freeze; not validation or evaluation",
        "eval_policy": "unsupported and never accessed",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    protocol = {**frozen_values, "freeze_token": _freeze_token(frozen_values)}
    freeze_path = output / "frozen_protocol.json"
    freeze_path.write_text(json.dumps(_json_safe(protocol), indent=2, sort_keys=True), encoding="utf-8")
    verify_frozen_fingerprints(protocol)
    _TRAIN_STAGE_CONTEXT = None

    # Post-freeze phase: load frozen models, then open dev exactly once.
    dev_loaded = False
    benchmark_accepted = False
    try:
        v11_model, v11_calibrator = _load_v11_classifier(v11_root)
        v12_model = _load_v12_regressor(v12_root)
        tier_models = _load_tier_models(output)
        verify_frozen_fingerprints(protocol)
        dev_loaded = True
        dev_data_path = Path(args.dev_data).resolve()
        dev_durations_path = Path(args.dev_durations).resolve()
        dev_data = WindowBatch.from_npz(dev_data_path)
        dev_durations, _ = _duration_identity(dev_durations_path)
        dev_patients, dev_records, verified_durations = _batch_identity(
            dev_data, _load_durations(dev_durations_path)
        )
        if verified_durations != dev_durations:
            raise ValueError("dev durations are inconsistent")
        assert_disjoint_split_patients({"train": train_patients, "dev": dev_patients})
        dev_events_path = _validated_split_event_file(args.dev_events_csv, "dev")
        dev_events = merge_event_rows(_load_event_table(dev_events_path, "dev"))
        _validate_event_rows(dev_events, dev_patients, dev_records, dev_durations, "dev")
        dev_raw_base = score_full_timeline(v11_model, dev_data, args.inference_chunk_rows)
        dev_calibrated_probability = v11_calibrator.transform(dev_raw_base)
        dev_tier_features = causal_probability_history_features(
            dev_data.patient_ids, dev_data.record_ids, dev_data.starts_seconds, dev_raw_base
        )
        dev_continuous_features = causal_probability_history_features(
            dev_data.patient_ids, dev_data.record_ids, dev_data.starts_seconds, dev_calibrated_probability
        )
        dev_continuous = predict_direct_burden(v12_model, dev_continuous_features)
        dev_target = trailing_burden_target(
            dev_data.patient_ids, dev_data.record_ids, dev_data.starts_seconds,
            dev_durations, dev_events,
        )
        dev_raw_tiers = np.column_stack([
            _positive_probability(tier_models[name], dev_tier_features) for name in TIER_NAMES
        ])
        dev_ordered, dev_ordinal_audit = enforce_ordinal_probabilities(dev_raw_tiers)
        selected_thresholds = {
            name: float(selection["tiers"][name]["threshold"]) for name in TIER_NAMES
        }
        dev_metrics = {
            "benchmark_role": "iterative development benchmark; v12 dev informed design",
            "used_for_model_or_threshold_selection": False,
            "continuous_burden": _continuous_metrics(dev_continuous, dev_target),
            "tiers": _tier_metrics(
                dev_data.patient_ids, dev_data.record_ids, dev_data.starts_seconds,
                dev_ordered, dev_target, selected_thresholds, dev_durations,
            ),
            "ordinal_projection": dev_ordinal_audit,
        }
        acceptance_checks = benchmark_acceptance_checks(dev_metrics)
        benchmark_accepted = all(acceptance_checks.values())
        prediction_path = output / "dev_tiered_burden_predictions.npz"
        _save_npz(prediction_path, {
            "patient_ids": dev_data.patient_ids,
            "record_ids": dev_data.record_ids,
            "starts_seconds": dev_data.starts_seconds,
            "target_burden": dev_target,
            "continuous_burden_v12": dev_continuous,
            "raw_v11_probability": dev_raw_base.astype(np.float32),
            "calibrated_v11_probability_for_v12": dev_calibrated_probability.astype(np.float32),
            "raw_tier10_probability": dev_raw_tiers[:, 0],
            "raw_tier30_probability": dev_raw_tiers[:, 1],
            "raw_tier90_probability": dev_raw_tiers[:, 2],
            "tier10_probability": dev_ordered[:, 0],
            "tier30_probability": dev_ordered[:, 1],
            "tier90_probability": dev_ordered[:, 2],
            "tier10_threshold": np.asarray(selected_thresholds["tier10"]),
            "tier30_threshold": np.asarray(selected_thresholds["tier30"]),
            "tier90_threshold": np.asarray(selected_thresholds["tier90"]),
            "split": np.asarray("dev_iterative_development_benchmark"),
            "freeze_token": np.asarray(protocol["freeze_token"]),
        })
        metrics_path = output / "metrics.json"
        metrics_path.write_text(
            json.dumps(_json_safe({
                "format_version": 1,
                "status": (
                    "accepted_on_iterative_development_benchmark"
                    if benchmark_accepted
                    else "rejected_on_iterative_development_benchmark"
                ),
                "accepted": benchmark_accepted,
                "train_oof_selection": selection,
                "dev": dev_metrics,
                "dev_acceptance_checks": acceptance_checks,
                "continuous_display_contract": "v12 regressor only; no tier hard fusion",
                "eval_loaded": False,
            }), indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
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
        if benchmark_accepted
        else "rejected_on_iterative_development_benchmark; eval not loaded"
    )
    _write_manifest(output, terminal_status, args, started, protocol, True)
    if not benchmark_accepted:
        raise RuntimeError("tiered burden heads failed iterative dev acceptance")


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
