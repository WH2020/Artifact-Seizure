"""Train the 460-D burden head with strictly train-only OOF hard negatives.

This entry point intentionally has no eval arguments and never reads an
upstream run manifest or historical metrics.  Model, mining, calibration and
working-point choices are made from patient-level out-of-fold predictions on
the train split.  The frozen pipeline is then evaluated once on dev using the
six v10 burden gates.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np

try:
    from .optimized_pipeline.burden import BurdenConfig
    from .optimized_pipeline.calibration import PlattCalibrator
    from .optimized_pipeline.modeling import create_xgboost_classifier
    from .train_tusz_burden_head import (
        BURDEN_HEAD_SCHEMA_ID,
        _compact_predictions,
        _duration_identity,
        _fingerprint,
        _json_safe,
        _save_npz,
        burden_acceptance_checks,
        compact_selection_metrics,
        evaluate_burden_head,
        extract_timeline_features,
        full_timeline_labels,
        load_full_timeline,
        patient_equal_weights,
        prepare_causal_history,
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
        FEATURE_DIM,
        FEATURE_SCHEMA_ID,
        assert_disjoint_split_patients,
        merge_event_rows,
    )
except ImportError:
    from optimized_pipeline.burden import BurdenConfig
    from optimized_pipeline.calibration import PlattCalibrator
    from optimized_pipeline.modeling import create_xgboost_classifier
    from train_tusz_burden_head import (
        BURDEN_HEAD_SCHEMA_ID,
        _compact_predictions,
        _duration_identity,
        _fingerprint,
        _json_safe,
        _save_npz,
        burden_acceptance_checks,
        compact_selection_metrics,
        evaluate_burden_head,
        extract_timeline_features,
        full_timeline_labels,
        load_full_timeline,
        patient_equal_weights,
        prepare_causal_history,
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
        FEATURE_DIM,
        FEATURE_SCHEMA_ID,
        assert_disjoint_split_patients,
        merge_event_rows,
    )


OOF_FOLDS = 5
MINIMUM_BOUNDARY_DISTANCE_SECONDS = 30.0
MINIMUM_CONTIGUOUS_SECONDS = 3.0
MAXIMUM_SEGMENT_SECONDS = 30.0
POSITIVE_WEIGHT_MULTIPLIER = 3.0
SOURCE_DEPENDENCIES = (
    "optimized_pipeline/burden.py",
    "optimized_pipeline/calibration.py",
    "optimized_pipeline/contracts.py",
    "optimized_pipeline/enhanced_features.py",
    "optimized_pipeline/modeling.py",
    "train_tusz_burden_head.py",
    "train_tusz_official_baseline.py",
    "train_tusz_sequential_confirmation.py",
)


def _source_dependency_fingerprints():
    root = Path(__file__).resolve().parent
    return {
        relative: _fingerprint(root / relative)
        for relative in SOURCE_DEPENDENCIES
    }


@dataclass(frozen=True)
class HardNegativeSegment:
    patient_id: str
    record_id: str
    start_seconds: float
    end_seconds: float
    source_indices: tuple[int, ...]
    mean_score: float
    peak_score: float
    minimum_boundary_distance_seconds: float

    @property
    def duration_seconds(self):
        return self.end_seconds - self.start_seconds


@dataclass(frozen=True)
class HardNegativeConfig:
    score_threshold: float
    maximum_segments_per_record: int
    maximum_segments_per_patient: int
    hard_negative_weight: float


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-data", required=True)
    parser.add_argument("--train-durations", required=True)
    parser.add_argument("--train-events-csv", required=True)
    parser.add_argument("--dev-data", required=True)
    parser.add_argument("--dev-durations", required=True)
    parser.add_argument("--dev-events-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--folds", type=int, default=OOF_FOLDS)
    parser.add_argument("--maximum-rows-per-patient", type=int, default=500)
    parser.add_argument("--minimum-positive-rows-per-patient", type=int, default=100)
    parser.add_argument("--inference-chunk-rows", type=int, default=25000)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--artifact-model")
    parser.add_argument("--artifact-training-json")
    parser.add_argument("--artifact-chunk-rows", type=int, default=100000)
    parser.add_argument(
        "--mining-score-thresholds", type=float, nargs="+", default=(0.5,)
    )
    parser.add_argument(
        "--hard-negative-presets",
        nargs="+",
        default=("0:0:1", "1:5:1", "3:15:1", "3:15:3"),
        help="record-limit:patient-limit:weight; selected only in train OOF",
    )
    parser.add_argument("--hard-negative-record-limits", type=int, nargs="+")
    parser.add_argument("--hard-negative-patient-limits", type=int, nargs="+")
    parser.add_argument("--hard-negative-weights", type=float, nargs="+")
    parser.add_argument("--maximum-hard-negative-segment-seconds", type=float, default=MAXIMUM_SEGMENT_SECONDS)
    parser.add_argument(
        "--occupancy-thresholds",
        type=float,
        nargs="+",
        default=(0.05, 0.075, 0.085, 0.1, 0.12, 0.15, 0.2, 0.3),
    )
    return parser.parse_args()


def make_patient_folds(patient_ids, folds=OOF_FOLDS, random_state=42):
    """Assign every patient, and all of its rows, to exactly one OOF fold."""

    patient_ids = np.asarray(patient_ids).astype(str)
    if patient_ids.ndim != 1 or patient_ids.size == 0:
        raise ValueError("patient_ids must be a non-empty vector")
    patients = np.unique(patient_ids)
    if folds < 2 or patients.size < folds:
        raise ValueError(f"at least {folds} patients are required for {folds}-fold OOF")
    shuffled = patients[np.random.default_rng(random_state).permutation(patients.size)]
    patient_fold = {
        patient: int(index % folds) for index, patient in enumerate(shuffled)
    }
    assignment = np.asarray([patient_fold[value] for value in patient_ids], dtype=np.int16)
    if np.any(assignment < 0) or set(np.unique(assignment)) != set(range(folds)):
        raise AssertionError("OOF fold assignment is incomplete")
    return assignment


def assert_oof_patient_isolation(patient_ids, fold_ids, training_patients_by_fold):
    """Fail closed if an OOF model was trained on any patient that it scored."""

    patient_ids = np.asarray(patient_ids).astype(str)
    fold_ids = np.asarray(fold_ids)
    if patient_ids.shape != fold_ids.shape:
        raise ValueError("patient_ids and fold_ids must align")
    expected_folds = set(int(value) for value in np.unique(fold_ids))
    if set(training_patients_by_fold) != expected_folds:
        raise ValueError("OOF audit does not cover exactly the observed folds")
    for fold in sorted(expected_folds):
        scored = set(patient_ids[fold_ids == fold])
        trained = set(str(value) for value in training_patients_by_fold[fold])
        overlap = scored & trained
        if overlap:
            raise ValueError(
                f"OOF patient leakage in fold {fold}: {sorted(overlap)[:5]}"
            )
        expected_training = set(patient_ids) - scored
        if trained != expected_training:
            raise ValueError(f"OOF fold {fold} training patient set is incomplete")
    return True


def distance_from_seizure_intervals(batch, merged_events):
    """Return each window's separation from the nearest seizure interval.

    For a negative one-second window ending 30 seconds before an onset, the
    distance is exactly 30 seconds. Records without seizures have infinite
    distance and remain eligible for mining.
    """

    distance = np.full(batch.size, np.inf, dtype=float)
    events_by_record = {}
    for event_row in merged_events:
        event = event_row["interval"] if isinstance(event_row, dict) else event_row
        events_by_record.setdefault(str(event.record_id), []).append(event)
    for record_id, events in events_by_record.items():
        indices = np.flatnonzero(batch.record_ids == record_id)
        if indices.size == 0:
            continue
        starts = batch.starts_seconds[indices]
        ends = starts + batch.window_seconds
        record_distance = np.full(indices.size, np.inf, dtype=float)
        for event in events:
            before = np.maximum(float(event.start_seconds) - ends, 0.0)
            after = np.maximum(starts - float(event.end_seconds), 0.0)
            separated = (ends <= float(event.start_seconds)) | (
                starts >= float(event.end_seconds)
            )
            current = np.where(separated, before + after, 0.0)
            record_distance = np.minimum(record_distance, current)
        distance[indices] = record_distance
    return distance


def find_hard_negative_segments(
    batch,
    labels,
    oof_scores,
    merged_events,
    score_threshold,
    minimum_boundary_distance_seconds=MINIMUM_BOUNDARY_DISTANCE_SECONDS,
    minimum_contiguous_seconds=MINIMUM_CONTIGUOUS_SECONDS,
    maximum_segment_seconds=MAXIMUM_SEGMENT_SECONDS,
):
    """Find complete, record-local high-score negative runs before limiting."""

    labels = np.asarray(labels)
    scores = np.asarray(oof_scores, dtype=float)
    if labels.shape != (batch.size,) or scores.shape != (batch.size,):
        raise ValueError("labels and OOF scores must align with the timeline")
    if not np.isfinite(scores).all() or not 0.0 <= score_threshold <= 1.0:
        raise ValueError("OOF scores and score threshold must be finite probabilities")
    if (
        minimum_boundary_distance_seconds < 0
        or minimum_contiguous_seconds <= 0
        or maximum_segment_seconds < minimum_contiguous_seconds
    ):
        raise ValueError("distance and contiguous-duration limits are invalid")

    distances = distance_from_seizure_intervals(batch, merged_events)
    eligible = (
        (labels == 0)
        & (distances + 1e-9 >= minimum_boundary_distance_seconds)
        & (scores + 1e-12 >= score_threshold)
    )
    candidates = np.flatnonzero(eligible)
    if candidates.size == 0:
        return []

    break_before = np.ones(candidates.size, dtype=bool)
    previous = candidates[:-1]
    current = candidates[1:]
    break_before[1:] = (
        (current != previous + 1)
        | (batch.patient_ids[current] != batch.patient_ids[previous])
        | (batch.record_ids[current] != batch.record_ids[previous])
        | (
            np.abs(
                batch.starts_seconds[current]
                - batch.starts_seconds[previous]
                - batch.window_seconds
            )
            > 1e-6
        )
    )
    starts = np.flatnonzero(break_before)
    runs = np.split(candidates, starts[1:])
    output = []
    for run in runs:
        first = int(run[0])
        last = int(run[-1])
        end_seconds = float(batch.starts_seconds[last] + batch.window_seconds)
        start_seconds = float(batch.starts_seconds[first])
        if end_seconds - start_seconds + 1e-9 < minimum_contiguous_seconds:
            continue
        max_rows = max(1, int(np.floor(maximum_segment_seconds / batch.window_seconds + 1e-9)))
        if run.size > max_rows:
            peak_position = int(np.argmax(scores[run]))
            left = min(max(0, peak_position - max_rows // 2), run.size - max_rows)
            run = run[left : left + max_rows]
            first = int(run[0])
            last = int(run[-1])
            end_seconds = float(batch.starts_seconds[last] + batch.window_seconds)
            start_seconds = float(batch.starts_seconds[first])
        output.append(
            HardNegativeSegment(
                patient_id=str(batch.patient_ids[first]),
                record_id=str(batch.record_ids[first]),
                start_seconds=start_seconds,
                end_seconds=end_seconds,
                source_indices=tuple(int(value) for value in run),
                mean_score=float(np.mean(scores[run])),
                peak_score=float(np.max(scores[run])),
                minimum_boundary_distance_seconds=float(np.min(distances[run])),
            )
        )
    return output


def limit_hard_negative_segments(
    segments, maximum_segments_per_record, maximum_segments_per_patient
):
    """Apply deterministic record and patient quotas in descending hardness."""

    if maximum_segments_per_record < 0 or maximum_segments_per_patient < 0:
        raise ValueError("hard-negative segment limits must be non-negative")
    ranked = sorted(
        segments,
        key=lambda item: (
            -item.peak_score,
            -item.mean_score,
            -item.duration_seconds,
            item.patient_id,
            item.record_id,
            item.start_seconds,
        ),
    )
    patient_counts = {}
    record_counts = {}
    selected = []
    for segment in ranked:
        record_key = (segment.patient_id, segment.record_id)
        if record_counts.get(record_key, 0) >= maximum_segments_per_record:
            continue
        if patient_counts.get(segment.patient_id, 0) >= maximum_segments_per_patient:
            continue
        selected.append(segment)
        record_counts[record_key] = record_counts.get(record_key, 0) + 1
        patient_counts[segment.patient_id] = patient_counts.get(segment.patient_id, 0) + 1
    return selected


def _segment_indices(segments):
    if not segments:
        return np.empty(0, dtype=np.int64)
    return np.unique(
        np.concatenate(
            [np.asarray(segment.source_indices, dtype=np.int64) for segment in segments]
        )
    )


def hard_negative_row_audit(batch, segments):
    indices = _segment_indices(segments)
    per_patient = {
        str(patient): int(np.sum(batch.patient_ids[indices] == patient))
        for patient in np.unique(batch.patient_ids[indices])
    }
    per_record = {
        str(record): int(np.sum(batch.record_ids[indices] == record))
        for record in np.unique(batch.record_ids[indices])
    }
    return {
        "rows": int(indices.size),
        "per_patient_rows": per_patient,
        "per_record_rows": per_record,
        "maximum_patient_rows": max(per_patient.values(), default=0),
        "maximum_record_rows": max(per_record.values(), default=0),
    }


def score_optional_artifact_probability(
    batch, model_path, training_json_path, chunk_rows=100000
):
    """Score frozen 80-D artifact probabilities for diagnostics only."""

    if chunk_rows < 1:
        raise ValueError("artifact chunk rows must be positive")
    metadata = json.loads(Path(training_json_path).read_text(encoding="utf-8"))
    if metadata.get("feature_schema_id") != batch.feature_schema_id:
        raise ValueError("artifact model feature schema is incompatible")
    if int(metadata.get("feature_dim", -1)) != batch.features.shape[1]:
        raise ValueError("artifact model feature dimension is incompatible")
    calibration = metadata.get("calibrator", {})
    required = {"slope", "intercept", "fitted"}
    if not required.issubset(calibration) or not calibration["fitted"]:
        raise ValueError("artifact training metadata lacks a frozen calibrator")
    try:
        from xgboost import XGBClassifier
    except ImportError as error:
        raise RuntimeError("XGBoost is required to score the artifact model") from error
    model = XGBClassifier()
    model.load_model(model_path)
    raw = np.empty(batch.size, dtype=np.float32)
    for first in range(0, batch.size, chunk_rows):
        last = min(first + chunk_rows, batch.size)
        predicted = np.asarray(model.predict_proba(batch.features[first:last]), dtype=float)
        if predicted.shape != (last - first, 2):
            raise ValueError("artifact predict_proba must return shape (rows, 2)")
        raw[first:last] = predicted[:, 1]
    calibrator = PlattCalibrator(**calibration)
    return calibrator.transform(raw).astype(np.float32)


def artifact_segment_stratification(segments, artifact_probability):
    """Summarize selected segments without feeding artifact scores into selection."""

    if artifact_probability is None:
        return {
            "status": "unavailable",
            "reason": "no optional frozen per-second artifact model was supplied",
            "used_for_selection_or_suppression": False,
        }
    probability = np.asarray(artifact_probability, dtype=float)
    strata = {"low_lt_0_33": 0, "medium_0_33_to_0_67": 0, "high_ge_0_67": 0}
    for segment in segments:
        value = float(np.mean(probability[list(segment.source_indices)]))
        if value < 0.33:
            strata["low_lt_0_33"] += 1
        elif value < 0.67:
            strata["medium_0_33_to_0_67"] += 1
        else:
            strata["high_ge_0_67"] += 1
    return {
        "status": "diagnostic_only",
        "segments": len(segments),
        "strata_by_mean_calibrated_artifact_probability": strata,
        "used_for_selection_or_suppression": False,
    }


def _selection_with_hard_negatives(
    labels,
    patient_ids,
    allowed_patients,
    hard_negative_indices,
    hard_negative_weight,
    positive_weight_multiplier,
    maximum_rows_per_patient,
    minimum_positive_rows_per_patient,
    random_state,
):
    """Build patient-balanced rows, then upweight selected hard negatives."""

    labels = np.asarray(labels)
    patient_ids = np.asarray(patient_ids).astype(str)
    allowed = np.isin(patient_ids, list(allowed_patients))
    fold_labels = labels.copy()
    fold_labels[~allowed] = -1
    base_indices, _, sampling = sample_patient_occupancy_rows(
        fold_labels,
        patient_ids,
        maximum_rows_per_patient,
        minimum_positive_rows_per_patient,
        random_state,
    )
    hard = np.asarray(hard_negative_indices, dtype=np.int64)
    if hard.size:
        hard = hard[allowed[hard] & (labels[hard] == 0)]
    selected = np.unique(np.concatenate((base_indices, hard)))
    hard_mask = np.isin(selected, hard)
    selected_labels = labels[selected]
    selected_patients = patient_ids[selected]
    weights = np.empty(selected.size, dtype=float)
    for patient in np.unique(selected_patients):
        mask = selected_patients == patient
        total = int(np.sum((labels >= 0) & (patient_ids == patient)))
        positive_prevalence = float(
            np.sum((labels == 1) & (patient_ids == patient)) / total
        )
        positive = mask & (selected_labels == 1)
        negative = mask & (selected_labels == 0)
        if np.any(positive):
            weights[positive] = positive_prevalence / np.sum(positive)
        if np.any(negative):
            weights[negative] = (1.0 - positive_prevalence) / np.sum(negative)
        weights[positive] *= positive_weight_multiplier
        weights[mask & hard_mask] *= hard_negative_weight
        weights[mask] /= weights[mask].sum()
    weights *= selected.size / weights.sum()
    sampling = {
        **sampling,
        "rows_after_hard_negative_union": int(selected.size),
        "hard_negative_rows": int(np.sum(hard_mask)),
        "hard_negative_weight": float(hard_negative_weight),
        "positive_weight_multiplier": float(positive_weight_multiplier),
    }
    return selected, weights, sampling


def score_timeline_indices(model, batch, source_indices, history, chunk_rows=25000):
    """Score arbitrary full-batch rows without copying their 80-D source data."""

    source_indices = np.asarray(source_indices, dtype=np.int64)
    if source_indices.ndim != 1 or chunk_rows < 1:
        raise ValueError("source indices must be a vector and chunk rows positive")
    probability = np.empty(source_indices.size, dtype=np.float32)
    for first in range(0, source_indices.size, chunk_rows):
        last = min(first + chunk_rows, source_indices.size)
        features = extract_timeline_features(
            batch, source_indices[first:last], history
        )
        predicted = np.asarray(model.predict_proba(features), dtype=float)
        if predicted.shape != (last - first, 2):
            raise ValueError("model.predict_proba must return shape (rows, 2)")
        probability[first:last] = predicted[:, 1]
    return probability


def fit_patient_oof_probabilities(
    batch,
    labels,
    fold_ids,
    hard_negative_indices=(),
    hard_negative_weight=1.0,
    positive_weight_multiplier=POSITIVE_WEIGHT_MULTIPLIER,
    maximum_rows_per_patient=500,
    minimum_positive_rows_per_patient=100,
    inference_chunk_rows=25000,
    n_estimators=300,
    random_state=42,
    hard_negative_indices_by_fold=None,
):
    """Fit one model per patient fold and score only its unseen patients."""

    labels = np.asarray(labels)
    fold_ids = np.asarray(fold_ids)
    scores = np.full(batch.size, np.nan, dtype=np.float32)
    training_patients_by_fold = {}
    fold_summaries = []
    all_patients = set(batch.patient_ids)
    history = prepare_causal_history(batch)
    observed_folds = sorted(int(value) for value in np.unique(fold_ids))
    if hard_negative_indices_by_fold is not None:
        if set(hard_negative_indices_by_fold) != set(observed_folds):
            raise ValueError("fold-specific hard negatives must cover every OOF fold")
    for fold in observed_folds:
        held_out = fold_ids == fold
        held_out_patients = set(batch.patient_ids[held_out])
        training_patients = all_patients - held_out_patients
        training_patients_by_fold[fold] = sorted(training_patients)
        fold_hard_negative_indices = (
            hard_negative_indices_by_fold[fold]
            if hard_negative_indices_by_fold is not None
            else hard_negative_indices
        )
        selected, weights, sampling = _selection_with_hard_negatives(
            labels,
            batch.patient_ids,
            training_patients,
            fold_hard_negative_indices,
            hard_negative_weight,
            positive_weight_multiplier,
            maximum_rows_per_patient,
            minimum_positive_rows_per_patient,
            random_state + fold,
        )
        features = extract_timeline_features(batch, selected, history)
        model = create_xgboost_classifier(
            labels[selected],
            random_state=random_state + fold,
            scale_pos_weight=1.0,
            n_estimators=n_estimators,
        )
        model.fit(features, labels[selected], sample_weight=weights)
        held_out_indices = np.flatnonzero(held_out)
        scores[held_out_indices] = score_timeline_indices(
            model, batch, held_out_indices, history, inference_chunk_rows
        )
        fold_summaries.append(
            {
                "fold": fold,
                "training_patients": sorted(training_patients),
                "scored_patients": sorted(held_out_patients),
                "scored_rows": int(held_out_indices.size),
                "sampling": sampling,
            }
        )
        del features, model
    assert_oof_patient_isolation(
        batch.patient_ids, fold_ids, training_patients_by_fold
    )
    if not np.isfinite(scores).all():
        raise AssertionError("each train row must receive exactly one finite OOF score")
    return scores, fold_summaries


def build_nested_hard_negative_segments(
    batch,
    labels,
    outer_fold_ids,
    merged_events,
    score_thresholds,
    maximum_rows_per_patient=500,
    minimum_positive_rows_per_patient=100,
    inference_chunk_rows=25000,
    n_estimators=300,
    maximum_segment_seconds=MAXIMUM_SEGMENT_SECONDS,
    random_state=42,
):
    """Mine each outer fold's training rows without seeing its held-out patients."""

    outer_fold_ids = np.asarray(outer_fold_ids)
    thresholds = tuple(sorted(set(float(value) for value in score_thresholds)))
    segments_by_threshold = {threshold: {} for threshold in thresholds}
    audit = {}
    for outer_fold in sorted(int(value) for value in np.unique(outer_fold_ids)):
        outer_training_indices = np.flatnonzero(outer_fold_ids != outer_fold)
        outer_training = batch.subset(outer_training_indices)
        outer_labels = np.asarray(labels)[outer_training_indices]
        inner_fold_ids = make_patient_folds(
            outer_training.patient_ids,
            OOF_FOLDS,
            random_state + 100 * (outer_fold + 1),
        )
        inner_oof, inner_fold_audit = fit_patient_oof_probabilities(
            outer_training,
            outer_labels,
            inner_fold_ids,
            maximum_rows_per_patient=maximum_rows_per_patient,
            minimum_positive_rows_per_patient=minimum_positive_rows_per_patient,
            inference_chunk_rows=inference_chunk_rows,
            n_estimators=n_estimators,
            random_state=random_state,
        )
        for threshold in thresholds:
            local_segments = find_hard_negative_segments(
                outer_training,
                outer_labels,
                inner_oof,
                merged_events,
                threshold,
                maximum_segment_seconds=maximum_segment_seconds,
            )
            remapped = []
            for segment in local_segments:
                remapped.append(
                    HardNegativeSegment(
                        patient_id=segment.patient_id,
                        record_id=segment.record_id,
                        start_seconds=segment.start_seconds,
                        end_seconds=segment.end_seconds,
                        source_indices=tuple(
                            int(outer_training_indices[index])
                            for index in segment.source_indices
                        ),
                        mean_score=segment.mean_score,
                        peak_score=segment.peak_score,
                        minimum_boundary_distance_seconds=(
                            segment.minimum_boundary_distance_seconds
                        ),
                    )
                )
            segments_by_threshold[threshold][outer_fold] = remapped
        audit[outer_fold] = {
            "held_out_patients": sorted(set(batch.patient_ids[outer_fold_ids == outer_fold])),
            "mining_patients": sorted(set(outer_training.patient_ids)),
            "inner_fold_audit": inner_fold_audit,
        }
        del outer_training, inner_oof
    return segments_by_threshold, audit


def _fit_full_model(
    batch,
    labels,
    hard_negative_indices,
    hard_negative_weight,
    positive_weight_multiplier,
    maximum_rows_per_patient,
    minimum_positive_rows_per_patient,
    n_estimators,
    random_state,
):
    patients = set(batch.patient_ids)
    selected, weights, sampling = _selection_with_hard_negatives(
        labels,
        batch.patient_ids,
        patients,
        hard_negative_indices,
        hard_negative_weight,
        positive_weight_multiplier,
        maximum_rows_per_patient,
        minimum_positive_rows_per_patient,
        random_state,
    )
    features = extract_timeline_features(
        batch, selected, prepare_causal_history(batch)
    )
    if features.shape[1] != FEATURE_DIM:
        raise AssertionError(f"burden feature dimension changed: {features.shape[1]}")
    model = create_xgboost_classifier(
        labels[selected],
        random_state=random_state,
        scale_pos_weight=1.0,
        n_estimators=n_estimators,
    )
    model.fit(features, labels[selected], sample_weight=weights)
    return model, selected, weights, sampling


def _validated_split_event_file(path, expected_split):
    """Require a split-specific CSV; a row from any other split is fatal."""

    path = Path(path).resolve()
    observed = set()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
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


def _freeze_token(values):
    return hashlib.sha256(
        json.dumps(_json_safe(values), sort_keys=True).encode("utf-8")
    ).hexdigest()


def verify_frozen_fingerprints(frozen_protocol):
    """Re-read every train-side file bound into the pre-dev freeze token."""

    expected_items = [frozen_protocol["source"]]
    expected_items.extend(frozen_protocol["train_input_fingerprints"].values())
    expected_items.extend(frozen_protocol["source_dependencies"].values())
    expected_items.extend(frozen_protocol["frozen_artifacts"].values())
    for expected in expected_items:
        actual = _fingerprint(expected["path"])
        if actual["sha256"] != expected["sha256"]:
            raise ValueError(f"frozen fingerprint changed: {expected['path']}")
    return True


def write_rejection_manifest(
    output_dir,
    reason,
    inputs,
    artifacts=(),
    frozen_protocol=None,
    dev_loaded=False,
    started_at=None,
):
    """Write an auditable rejection while refusing all eval-named inputs."""

    for name in inputs:
        if "eval" in str(name).lower():
            raise ValueError("rejection manifest refuses eval inputs")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    import xgboost

    manifest = {
        "format_version": 1,
        "status": "rejected; eval not loaded",
        "reason": str(reason),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": (
            time.monotonic() - started_at if started_at is not None else None
        ),
        "command": [sys.executable, *sys.argv],
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "xgboost": xgboost.__version__,
        },
        "inputs": {name: _fingerprint(path) for name, path in inputs.items()},
        "source": _fingerprint(Path(__file__)),
        "source_dependencies": _source_dependency_fingerprints(),
        "artifacts": {
            Path(path).name: _fingerprint(path)
            for path in artifacts
            if Path(path).exists()
        },
        "frozen_protocol": frozen_protocol,
        "data_access_audit": {
            "dev_loaded_after_freeze": bool(dev_loaded),
            "eval_npz_loaded": False,
            "eval_events_loaded": False,
            "historical_eval_metrics_read": False,
        },
    }
    path = output / "run_manifest.json"
    path.write_text(
        json.dumps(_json_safe(manifest), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    return manifest


def _configurations(args):
    if args.hard_negative_record_limits is None:
        presets = []
        for raw in args.hard_negative_presets:
            parts = str(raw).split(":")
            if len(parts) != 3:
                raise ValueError(f"invalid hard-negative preset: {raw}")
            record_limit, patient_limit = int(parts[0]), int(parts[1])
            weight = float(parts[2])
            if record_limit < 0 or patient_limit < 0 or not np.isfinite(weight) or weight <= 0:
                raise ValueError(f"invalid hard-negative preset: {raw}")
            presets.append((record_limit, patient_limit, weight))
    else:
        presets = [
            (record_limit, patient_limit, weight)
            for record_limit in args.hard_negative_record_limits
            for patient_limit in (args.hard_negative_patient_limits or ())
            for weight in (args.hard_negative_weights or ())
        ]
    for threshold in args.mining_score_thresholds:
        for record_limit, patient_limit, weight in presets:
                    yield HardNegativeConfig(
                        float(threshold), int(record_limit), int(patient_limit), float(weight)
                    )


def _burden_config():
    return BurdenConfig(
        epoch_seconds=1.0,
        minimum_evidence_seconds=1.0,
        burden_window_seconds=300.0,
        minimum_history_seconds=60.0,
        notification_threshold=0.1,
        reset_threshold=0.08,
        notification_cooldown_seconds=300.0,
        step_seconds=1.0,
    )


def _validate_args(args):
    if args.folds != OOF_FOLDS:
        raise ValueError("the protocol requires exactly five patient-level OOF folds")
    if args.maximum_rows_per_patient < 2 or args.minimum_positive_rows_per_patient < 1:
        raise ValueError("patient sampling limits are invalid")
    if args.inference_chunk_rows < 1 or args.n_estimators < 1:
        raise ValueError("inference chunk rows and estimator count must be positive")
    if args.artifact_chunk_rows < 1:
        raise ValueError("artifact chunk rows must be positive")
    if bool(args.artifact_model) != bool(args.artifact_training_json):
        raise ValueError(
            "artifact-model and artifact-training-json must be provided together"
        )
    if any(not 0.0 <= value <= 1.0 for value in args.mining_score_thresholds):
        raise ValueError("mining score thresholds must be in [0, 1]")
    if args.maximum_hard_negative_segment_seconds < MINIMUM_CONTIGUOUS_SECONDS:
        raise ValueError("maximum hard-negative segment must allow three seconds")
    if args.hard_negative_record_limits is not None:
        if not args.hard_negative_patient_limits or not args.hard_negative_weights:
            raise ValueError("explicit hard-negative limits require all three lists")
        if any(value < 0 for value in args.hard_negative_record_limits):
            raise ValueError("record limits must be non-negative")
        if any(value < 0 for value in args.hard_negative_patient_limits):
            raise ValueError("patient limits must be non-negative")
        if any(not np.isfinite(value) or value <= 0 for value in args.hard_negative_weights):
            raise ValueError("hard-negative weights must be positive and finite")
    if any(not np.isfinite(value) or not 0 < value < 1 for value in args.occupancy_thresholds):
        raise ValueError("occupancy thresholds must be in (0, 1)")


def main():
    args = _parse_args()
    _validate_args(args)
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    # Only train paths are opened before protocol freeze.
    train_inputs = {
        "train_data": Path(args.train_data).resolve(),
        "train_durations": Path(args.train_durations).resolve(),
        "train_events_csv": _validated_split_event_file(
            args.train_events_csv, "train"
        ),
    }
    train = load_full_timeline(train_inputs["train_data"], "train")
    train_source_durations = _load_durations(train_inputs["train_durations"])
    train_patients, train_records, train_durations = _batch_identity(
        train, train_source_durations
    )
    train_record_patients = {
        record: patient
        for patient, record in zip(train.patient_ids, train.record_ids)
    }
    train_exact_events = _load_event_table(train_inputs["train_events_csv"], "train")
    train_events = merge_event_rows(train_exact_events)
    _validate_event_rows(
        train_events, train_patients, train_records, train_durations, "train"
    )
    labels = full_timeline_labels(train, train_events)
    fold_ids = make_patient_folds(train.patient_ids, args.folds, args.random_state)

    artifact_probability = None
    if args.artifact_model:
        train_inputs["artifact_model"] = Path(args.artifact_model).resolve()
        train_inputs["artifact_training_json"] = Path(
            args.artifact_training_json
        ).resolve()
        artifact_probability = score_optional_artifact_probability(
            train,
            train_inputs["artifact_model"],
            train_inputs["artifact_training_json"],
            args.artifact_chunk_rows,
        )

    base_oof, base_fold_audit = fit_patient_oof_probabilities(
        train,
        labels,
        fold_ids,
        maximum_rows_per_patient=args.maximum_rows_per_patient,
        minimum_positive_rows_per_patient=args.minimum_positive_rows_per_patient,
        inference_chunk_rows=args.inference_chunk_rows,
        n_estimators=args.n_estimators,
        random_state=args.random_state,
    )
    candidate_configs = list(_configurations(args))
    non_control_thresholds = {
        candidate.score_threshold
        for candidate in candidate_configs
        if candidate.maximum_segments_per_record > 0
        and candidate.maximum_segments_per_patient > 0
    }
    if non_control_thresholds:
        nested_segment_cache, nested_mining_audit = (
            build_nested_hard_negative_segments(
                train,
                labels,
                fold_ids,
                train_events,
                non_control_thresholds,
                args.maximum_rows_per_patient,
                args.minimum_positive_rows_per_patient,
                args.inference_chunk_rows,
                args.n_estimators,
                args.maximum_hard_negative_segment_seconds,
                args.random_state,
            )
        )
    else:
        nested_segment_cache, nested_mining_audit = {}, {}
    config = _burden_config()
    grid = []
    best = None
    best_payload = None
    segment_cache = {}
    for candidate_index, candidate in enumerate(candidate_configs):
        if candidate.score_threshold not in segment_cache:
            segment_cache[candidate.score_threshold] = find_hard_negative_segments(
                train,
                labels,
                base_oof,
                train_events,
                candidate.score_threshold,
                maximum_segment_seconds=args.maximum_hard_negative_segment_seconds,
            )
        segments = limit_hard_negative_segments(
            segment_cache[candidate.score_threshold],
            candidate.maximum_segments_per_record,
            candidate.maximum_segments_per_patient,
        )
        hard_indices = _segment_indices(segments)
        nested_segments_by_fold = {}
        nested_hard_indices_by_fold = {}
        for outer_fold in sorted(int(value) for value in np.unique(fold_ids)):
            available = nested_segment_cache.get(
                candidate.score_threshold, {}
            ).get(outer_fold, ())
            limited = limit_hard_negative_segments(
                available,
                candidate.maximum_segments_per_record,
                candidate.maximum_segments_per_patient,
            )
            nested_segments_by_fold[outer_fold] = limited
            nested_hard_indices_by_fold[outer_fold] = _segment_indices(limited)
        nested_rows_by_fold = {
            str(fold): int(indices.size)
            for fold, indices in nested_hard_indices_by_fold.items()
        }
        if not any(nested_rows_by_fold.values()):
            candidate_oof = base_oof
            candidate_fold_audit = base_fold_audit
        else:
            candidate_oof, candidate_fold_audit = fit_patient_oof_probabilities(
                train,
                labels,
                fold_ids,
                hard_indices,
                candidate.hard_negative_weight,
                POSITIVE_WEIGHT_MULTIPLIER,
                args.maximum_rows_per_patient,
                args.minimum_positive_rows_per_patient,
                args.inference_chunk_rows,
                args.n_estimators,
                args.random_state,
                hard_negative_indices_by_fold=nested_hard_indices_by_fold,
            )
        valid = labels >= 0
        calibration_weight = patient_equal_weights(labels, train.patient_ids)
        calibrator = PlattCalibrator().fit(
            candidate_oof[valid],
            labels[valid],
            sample_weight=calibration_weight[valid],
        )
        probability = calibrator.transform(candidate_oof)
        for threshold in args.occupancy_thresholds:
            metrics = evaluate_burden_head(
                train,
                labels,
                (probability >= threshold).astype(float),
                train_durations,
                train_record_patients,
                train_events,
                config,
                diagnostic_probabilities=probability,
            )
            checks = burden_acceptance_checks(metrics)
            item = {
                "hard_negative_config": asdict(candidate),
                "hard_negative_segments": len(segments),
                "hard_negative_rows": int(hard_indices.size),
                "nested_oof_hard_negative_segments_by_fold": {
                    str(fold): len(values)
                    for fold, values in nested_segments_by_fold.items()
                },
                "nested_oof_hard_negative_rows_by_fold": nested_rows_by_fold,
                "occupancy_threshold": float(threshold),
                "train_oof_acceptance_checks": checks,
                "train_oof_eligible": all(checks.values()),
                "metrics": compact_selection_metrics(metrics),
            }
            grid.append(item)
            compact = item["metrics"]
            rank = (
                not item["train_oof_eligible"],
                -compact["tiers"]["burden_10pct"]["reference_sensitivity"],
                -compact["tiers"]["burden_30pct"]["reference_sensitivity"],
                compact["burden_accuracy"]["mae"],
                compact["tiers"]["burden_10pct"]["error_escalations_per_hour"],
                candidate_index,
                float(threshold),
            )
            if best is None or rank < best:
                best = rank
                best_payload = (
                    item,
                    candidate,
                    segments,
                    hard_indices,
                    candidate_oof.copy(),
                    calibrator,
                    candidate_fold_audit,
                )

    if best_payload is None:
        write_rejection_manifest(
            output,
            "train-only candidate grid was empty",
            train_inputs,
            started_at=started,
        )
        raise RuntimeError("train-only candidate grid was empty")
    (
        selected_item,
        selected_config,
        selected_segments,
        selected_hard_indices,
        selected_oof,
        calibrator,
        selected_fold_audit,
    ) = best_payload

    model, train_indices, train_weights, final_sampling = _fit_full_model(
        train,
        labels,
        selected_hard_indices,
        selected_config.hard_negative_weight,
        POSITIVE_WEIGHT_MULTIPLIER,
        args.maximum_rows_per_patient,
        args.minimum_positive_rows_per_patient,
        args.n_estimators,
        args.random_state,
    )
    model_path = output / "burden_model.ubj"
    model.save_model(model_path)
    mining_path = output / "train_oof_hard_negatives.npz"
    _save_npz(
        mining_path,
        {
            "patient_ids": train.patient_ids,
            "record_ids": train.record_ids,
            "starts_seconds": train.starts_seconds,
            "target_labels": labels,
            "oof_fold": fold_ids,
            "base_oof_probability": base_oof,
            "selected_oof_probability": selected_oof,
            "selected_hard_negative": np.isin(
                np.arange(train.size), selected_hard_indices
            ).astype(np.int8),
            **(
                {"artifact_probability_diagnostic": artifact_probability}
                if artifact_probability is not None
                else {}
            ),
            "feature_schema_id": np.asarray(BURDEN_HEAD_SCHEMA_ID),
            "source_feature_schema_id": np.asarray(FEATURE_SCHEMA_ID),
            "split": np.asarray("train"),
        },
    )
    samples_path = output / "train_samples.npz"
    _save_npz(
        samples_path,
        {
            "source_indices": train_indices,
            "patient_ids": train.patient_ids[train_indices],
            "record_ids": train.record_ids[train_indices],
            "starts_seconds": train.starts_seconds[train_indices],
            "target_labels": labels[train_indices],
            "sample_weight": train_weights,
            "feature_schema_id": np.asarray(BURDEN_HEAD_SCHEMA_ID),
            "source_feature_schema_id": np.asarray(FEATURE_SCHEMA_ID),
            "split": np.asarray("train"),
        },
    )
    frozen_train_inputs = {
        name: _fingerprint(path) for name, path in train_inputs.items()
    }
    frozen_source = _fingerprint(Path(__file__))
    frozen_dependencies = _source_dependency_fingerprints()
    frozen_artifacts = {
        path.name: _fingerprint(path)
        for path in (model_path, mining_path, samples_path)
    }
    frozen_values = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_from_split": "train_patient_oof_only",
        "feature_schema_id": BURDEN_HEAD_SCHEMA_ID,
        "source_feature_schema_id": FEATURE_SCHEMA_ID,
        "feature_dimension": FEATURE_DIM,
        "model_sha256": frozen_artifacts[model_path.name]["sha256"],
        "train_input_fingerprints": frozen_train_inputs,
        "source": frozen_source,
        "source_dependencies": frozen_dependencies,
        "frozen_artifacts": frozen_artifacts,
        "folds": OOF_FOLDS,
        "training_config": {
            "random_state": args.random_state,
            "n_estimators": args.n_estimators,
            "maximum_rows_per_patient": args.maximum_rows_per_patient,
            "minimum_positive_rows_per_patient": (
                args.minimum_positive_rows_per_patient
            ),
            "inference_chunk_rows": args.inference_chunk_rows,
            "positive_weight_multiplier": POSITIVE_WEIGHT_MULTIPLIER,
            "candidate_configurations": [
                asdict(candidate) for candidate in candidate_configs
            ],
            "occupancy_thresholds": list(args.occupancy_thresholds),
        },
        "selected": selected_item,
        "calibrator": calibrator.__dict__.copy(),
        "burden_config": config.__dict__.copy(),
        "mining_policy": {
            "label": 0,
            "minimum_boundary_distance_seconds": MINIMUM_BOUNDARY_DISTANCE_SECONDS,
            "minimum_contiguous_seconds": MINIMUM_CONTIGUOUS_SECONDS,
            "maximum_segment_seconds": args.maximum_hard_negative_segment_seconds,
            "positive_weight_multiplier": POSITIVE_WEIGHT_MULTIPLIER,
            "quota_unit": "segments, enforced per record and per patient",
        },
        "artifact_probability_stratification": artifact_segment_stratification(
            selected_segments, artifact_probability
        ),
        "hard_negative_row_audit": hard_negative_row_audit(
            train, selected_segments
        ),
        "selection_source": "train patient-level OOF only",
        "cv_nesting": "five outer patient folds with five-fold patient OOF mining inside each outer training partition",
        "dev_policy": "one-shot acceptance only; no tuning",
        "eval_policy": "unsupported and never accessed",
    }
    frozen_protocol = {
        **frozen_values,
        "freeze_token": _freeze_token(frozen_values),
    }
    freeze_path = output / "frozen_protocol.json"
    freeze_path.write_text(
        json.dumps(_json_safe(frozen_protocol), indent=2, sort_keys=True),
        encoding="utf-8",
    )

    # This is the first access to any dev path and it happens after freeze.
    dev_inputs = {
        "dev_data": Path(args.dev_data).resolve(),
        "dev_durations": Path(args.dev_durations).resolve(),
        "dev_events_csv": _validated_split_event_file(args.dev_events_csv, "dev"),
    }
    dev = load_full_timeline(dev_inputs["dev_data"], "dev")
    dev_durations, dev_record_patients = _duration_identity(dev_inputs["dev_durations"])
    dev_patients, dev_records, verified_dev_durations = _batch_identity(
        dev, _load_durations(dev_inputs["dev_durations"])
    )
    if verified_dev_durations != dev_durations:
        raise ValueError("dev duration identities are inconsistent")
    assert_disjoint_split_patients({"train": train_patients, "dev": dev_patients})
    dev_exact_events = _load_event_table(dev_inputs["dev_events_csv"], "dev")
    dev_events = merge_event_rows(dev_exact_events)
    _validate_event_rows(dev_events, dev_patients, dev_records, dev_durations, "dev")
    dev_labels = full_timeline_labels(dev, dev_events)
    dev_probability = calibrator.transform(
        score_full_timeline(model, dev, args.inference_chunk_rows)
    )
    occupancy_threshold = selected_item["occupancy_threshold"]
    dev_decisions = dev_probability >= occupancy_threshold
    dev_metrics = evaluate_burden_head(
        dev,
        dev_labels,
        dev_decisions.astype(float),
        dev_durations,
        dev_record_patients,
        dev_events,
        config,
        diagnostic_probabilities=dev_probability,
    )
    verify_frozen_fingerprints(frozen_protocol)
    dev_checks = burden_acceptance_checks(dev_metrics)
    accepted = all(dev_checks.values())
    metrics_path = output / "metrics.json"
    metrics = {
        "format_version": 1,
        "status": "accepted" if accepted else "rejected_on_one_shot_dev; eval not loaded",
        "accepted": accepted,
        "architecture": "unchanged full_timeline_occupancy460_v2",
        "train_oof_selection": {
            "selected": selected_item,
            "grid": grid,
            "base_fold_audit": base_fold_audit,
            "nested_mining_audit": nested_mining_audit,
            "selected_fold_audit": selected_fold_audit,
            "hard_negative_segments": [
                {
                    **asdict(segment),
                    "source_indices": list(segment.source_indices),
                }
                for segment in selected_segments
            ],
            "hard_negative_row_audit": hard_negative_row_audit(
                train, selected_segments
            ),
            "sampling": final_sampling,
            "cv_nesting": "same five folds reused for mining and candidate ranking; train-only non-nested CV may be optimistic",
        },
        "frozen_protocol": frozen_protocol,
        "dev": compact_selection_metrics(dev_metrics),
        "dev_acceptance_checks": dev_checks,
        "data_access_audit": {
            "train_used_for_model_and_selection": True,
            "dev_loaded_once_after_freeze": True,
            "dev_used_for_tuning": False,
            "eval_npz_loaded": False,
            "eval_events_loaded": False,
            "historical_eval_metrics_read": False,
            "frozen_fingerprints_reverified_after_dev": True,
        },
    }
    metrics_path.write_text(
        json.dumps(_json_safe(metrics), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    dev_prediction_path = output / "dev_occupancy_predictions.npz"
    _save_npz(
        dev_prediction_path,
        _compact_predictions(
            dev,
            dev_labels,
            dev_probability,
            dev_decisions,
            "dev",
            frozen_protocol["freeze_token"],
        ),
    )

    inputs = {**train_inputs, **dev_inputs}
    artifacts = [
        model_path,
        mining_path,
        samples_path,
        freeze_path,
        metrics_path,
        dev_prediction_path,
    ]
    if not accepted:
        write_rejection_manifest(
            output,
            "one-shot dev failed one or more v10 burden gates",
            inputs,
            artifacts,
            frozen_protocol,
            dev_loaded=True,
            started_at=started,
        )
        raise RuntimeError("frozen train-only protocol failed one-shot dev acceptance")

    import xgboost

    manifest = {
        "format_version": 1,
        "status": "accepted; eval unsupported and not loaded",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.monotonic() - started,
        "command": [sys.executable, *sys.argv],
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "xgboost": xgboost.__version__,
        },
        "inputs": {name: _fingerprint(path) for name, path in inputs.items()},
        "source": _fingerprint(Path(__file__)),
        "source_dependencies": _source_dependency_fingerprints(),
        "artifacts": {path.name: _fingerprint(path) for path in artifacts},
        "data_access_audit": metrics["data_access_audit"],
    }
    (output / "run_manifest.json").write_text(
        json.dumps(_json_safe(manifest), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
