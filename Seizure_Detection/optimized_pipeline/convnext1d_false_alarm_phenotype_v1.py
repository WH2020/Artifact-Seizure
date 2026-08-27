"""Causal waveform-phenotype diagnostics for ConvNeXt alarm notifications.

The module is deliberately independent from the TCN/XGBoost paths.  It works
at notification grain, reads only signal and score prefixes available at each
notification, and produces patient-grouped out-of-fold diagnostic scores.
Those scores are evidence for or against a future quality head; they are not a
promotable model artifact.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Mapping, Sequence

import numpy as np
from scipy.optimize import minimize

from .metrics import event_metrics
from .postprocessing import Interval


_LEAD_SUFFIXES = (
    "log_rms_2s",
    "log_rms_ratio_2s_60s",
    "log_line_2s",
    "log_line_ratio_2s_60s",
    "active",
)
_HORIZONS_SECONDS = (2, 5, 30, 60)
ALARM_WAVEFORM_FEATURE_NAMES_V1 = tuple(
    f"lead{lead}_{suffix}" for lead in range(8) for suffix in _LEAD_SUFFIXES
) + tuple(
    name
    for horizon in _HORIZONS_SECONDS
    for name in (
        f"median_log_rms_{horizon}s",
        f"median_log_line_{horizon}s",
        f"log_common_mode_rms_ratio_{horizon}s",
    )
) + (
    "median_zero_cross_rate_2s",
    "median_curvature_to_rms_2s",
    "median_abs_channel_correlation_5s",
    "log_lead_rms_max_median_2s",
    "active_lead_fraction",
    "history_fraction_60s",
    "montage_0",
    "montage_1",
    "montage_2",
)

ALARM_CONTEXT_FEATURE_NAMES_V1 = (
    "score_probability",
    "score_logit",
) + tuple(
    name
    for horizon in (5, 30, 60)
    for name in (
        f"score_mean_{horizon}s",
        f"score_max_{horizon}s",
        f"score_std_{horizon}s",
        f"score_fraction_above_threshold_{horizon}s",
    )
) + (
    "consecutive_above_threshold_seconds",
    "prior_alarm_count_log1p",
    "recent_alarm_count_60s",
    "recent_alarm_count_300s",
    "recent_alarm_count_600s",
    "has_prior_alarm",
    "gap_from_prior_alarm_log1p",
    "record_elapsed_log1p",
    "record_elapsed_fraction",
)


def _readonly(value: np.ndarray) -> np.ndarray:
    value.flags.writeable = False
    return value


def _logit(value: float, epsilon: float) -> float:
    clipped = min(max(float(value), epsilon), 1.0 - epsilon)
    return math.log(clipped) - math.log1p(-clipped)


@dataclass(frozen=True)
class AlarmWaveformFeatureConfigV1:
    sample_rate_hz: int = 50
    decision_seconds: float = 1.0
    history_seconds: int = 60
    channels: int = 8
    epsilon: float = 1e-6

    def __post_init__(self) -> None:
        if (
            isinstance(self.sample_rate_hz, bool)
            or self.sample_rate_hz != 50
            or not math.isfinite(self.decision_seconds)
            or self.decision_seconds != 1.0
            or isinstance(self.history_seconds, bool)
            or self.history_seconds != 60
            or isinstance(self.channels, bool)
            or self.channels != 8
            or not math.isfinite(self.epsilon)
            or not 0.0 < self.epsilon < 1e-2
        ):
            raise ValueError("alarm waveform feature contract is invalid")


@dataclass(frozen=True)
class AlarmWaveformFeatureBatchV1:
    row_indices: np.ndarray
    features: np.ndarray
    montage_codes: np.ndarray
    lead_masks: np.ndarray
    audit: Mapping[str, object]


@dataclass(frozen=True)
class AlarmContextFeatureBatchV1:
    row_indices: np.ndarray
    features: np.ndarray
    audit: Mapping[str, object]


@dataclass(frozen=True)
class PatientCrossfitResultV1:
    probabilities: np.ndarray
    fold_tags: np.ndarray
    audit: Mapping[str, object]


def _record_map(store: object) -> dict[int, Mapping[str, object]]:
    records: dict[int, Mapping[str, object]] = {}
    for expected, record in enumerate(store.records):
        code = int(record["record_code"])
        if code != expected or code in records:
            raise ValueError("timeline record code/order is invalid")
        if (
            int(record["windows"]) <= 0
            or int(record["row_stop"]) - int(record["row_start"])
            != int(record["windows"])
            or float(record["duration_seconds"]) <= 0.0
        ):
            raise ValueError("timeline record boundary is invalid")
        records[code] = record
    return records


def _validate_alarm_rows(store: object, alarm_rows: np.ndarray) -> np.ndarray:
    rows = np.asarray(alarm_rows)
    total_rows = len(store.record_codes)
    if (
        rows.ndim != 1
        or rows.size == 0
        or rows.dtype.kind not in "iu"
        or np.any((rows < 0) | (rows >= total_rows))
        or (rows.size > 1 and np.any(np.diff(rows) <= 0))
    ):
        raise ValueError("alarm rows must be a nonempty strictly increasing axis")
    return rows.astype(np.int64, copy=False)


def _metric_vector(values: np.ndarray, epsilon: float) -> tuple[np.ndarray, np.ndarray]:
    count = values.shape[1]
    rms = np.sqrt(np.maximum(np.mean(values * values, axis=1), 0.0))
    if count <= 1:
        line = np.zeros(values.shape[0], dtype=np.float64)
    else:
        line = np.mean(np.abs(np.diff(values, axis=1)), axis=1)
    return rms + epsilon, line + epsilon


def _median_abs_correlation(values: np.ndarray, epsilon: float) -> float:
    if values.shape[0] < 2 or values.shape[1] < 2:
        return 0.0
    centered = values - np.mean(values, axis=1, keepdims=True)
    norms = np.sqrt(np.sum(centered * centered, axis=1))
    pairs: list[float] = []
    for left in range(values.shape[0]):
        for right in range(left + 1, values.shape[0]):
            denominator = float(norms[left] * norms[right])
            if denominator > epsilon:
                pairs.append(
                    abs(float(np.dot(centered[left], centered[right]) / denominator))
                )
    return float(np.median(pairs)) if pairs else 0.0


def extract_causal_alarm_waveform_features_v1(
    *,
    store: object,
    alarm_rows: np.ndarray,
    montage_codes_by_record: Mapping[int, int],
    source: object,
    config: AlarmWaveformFeatureConfigV1 = AlarmWaveformFeatureConfigV1(),
) -> AlarmWaveformFeatureBatchV1:
    """Extract 2/5/30/60-second prefix-only waveform phenotypes."""

    rows = _validate_alarm_rows(store, alarm_rows)
    records = _record_map(store)
    montage = {int(key): int(value) for key, value in montage_codes_by_record.items()}
    if set(montage) != set(records) or any(value not in (0, 1, 2) for value in montage.values()):
        raise ValueError("montage mapping must cover the timeline with codes in {0,1,2}")
    record_codes = np.asarray(store.record_codes[rows], dtype=np.int64)
    features = np.empty(
        (rows.size, len(ALARM_WAVEFORM_FEATURE_NAMES_V1)), dtype=np.float32
    )
    montage_codes = np.empty(rows.size, dtype=np.uint8)
    lead_masks = np.empty((rows.size, config.channels), dtype=np.uint8)
    maximum_history_samples = config.history_seconds * config.sample_rate_hz
    samples_read = 0
    max_slice = 0
    digest = hashlib.sha256()

    for output_index, (row, code) in enumerate(zip(rows.tolist(), record_codes.tolist())):
        record = records[int(code)]
        endpoint_float = (
            float(store.starts[int(row)]) + config.decision_seconds
        ) * config.sample_rate_hz
        endpoint = int(round(endpoint_float))
        record_samples = int(record["windows"]) * config.sample_rate_hz
        if (
            not math.isfinite(endpoint_float)
            or abs(endpoint_float - endpoint) > 1e-9
            or not 0 < endpoint <= record_samples
        ):
            raise ValueError("alarm endpoint is outside its record or off the 50 Hz grid")
        start = max(0, endpoint - maximum_history_samples)
        raw, raw_mask, edf_sha256 = source.read_slice(record, start, endpoint)
        values = np.asarray(raw, dtype=np.float64)
        mask = np.asarray(raw_mask)
        count = endpoint - start
        if (
            values.shape != (config.channels, count)
            or mask.shape != (config.channels,)
            or not np.isfinite(mask).all()
            or not np.isin(mask, (0, 1)).all()
            or not np.any(mask)
        ):
            raise ValueError("waveform slice or lead mask is invalid")
        active = mask.astype(bool)
        if not np.isfinite(values[active]).all():
            raise ValueError("active waveform samples must be finite")
        values[~active] = 0.0
        rms_60, line_60 = _metric_vector(values[:, -count:], config.epsilon)
        short_count = min(count, 2 * config.sample_rate_hz)
        rms_2, line_2 = _metric_vector(values[:, -short_count:], config.epsilon)
        row_features: list[float] = []
        for lead in range(config.channels):
            if active[lead]:
                row_features.extend(
                    (
                        math.log(float(rms_2[lead])),
                        math.log(float(rms_2[lead] / rms_60[lead])),
                        math.log(float(line_2[lead])),
                        math.log(float(line_2[lead] / line_60[lead])),
                        1.0,
                    )
                )
            else:
                row_features.extend((0.0, 0.0, 0.0, 0.0, 0.0))

        for horizon in _HORIZONS_SECONDS:
            local_count = min(count, horizon * config.sample_rate_hz)
            local = values[:, -local_count:]
            rms, line = _metric_vector(local, config.epsilon)
            active_rms = rms[active]
            active_line = line[active]
            common = np.mean(local[active], axis=0)
            common_rms = math.sqrt(max(float(np.mean(common * common)), 0.0))
            median_rms = max(float(np.median(active_rms)), config.epsilon)
            row_features.extend(
                (
                    float(np.median(np.log(active_rms))),
                    float(np.median(np.log(active_line))),
                    math.log((common_rms + config.epsilon) / median_rms),
                )
            )

        short = values[active, -short_count:]
        if short_count > 1:
            crosses = np.mean(
                np.signbit(short[:, 1:]) != np.signbit(short[:, :-1]), axis=1
            )
        else:
            crosses = np.zeros(short.shape[0], dtype=np.float64)
        if short_count > 2:
            curvature = np.mean(
                np.abs(short[:, 2:] - 2.0 * short[:, 1:-1] + short[:, :-2]),
                axis=1,
            )
        else:
            curvature = np.zeros(short.shape[0], dtype=np.float64)
        five_count = min(count, 5 * config.sample_rate_hz)
        five = values[active, -five_count:]
        active_rms_2 = rms_2[active]
        median_rms_2 = max(float(np.median(active_rms_2)), config.epsilon)
        row_features.extend(
            (
                float(np.median(crosses)),
                float(np.median(curvature / active_rms_2)),
                _median_abs_correlation(five, config.epsilon),
                math.log(float(np.max(active_rms_2)) / median_rms_2),
                float(np.mean(active)),
                float(count / maximum_history_samples),
            )
        )
        montage_code = montage[int(code)]
        row_features.extend(float(montage_code == value) for value in range(3))
        if len(row_features) != len(ALARM_WAVEFORM_FEATURE_NAMES_V1):
            raise RuntimeError("alarm waveform feature schema drift")
        features[output_index] = np.asarray(row_features, dtype=np.float32)
        montage_codes[output_index] = np.uint8(montage_code)
        lead_masks[output_index] = active.astype(np.uint8)
        samples_read += count
        max_slice = max(max_slice, count)
        digest.update(str(edf_sha256).encode("ascii"))
        digest.update(int(code).to_bytes(4, "little", signed=False))
        digest.update(int(row).to_bytes(8, "little", signed=False))
        digest.update(endpoint.to_bytes(8, "little", signed=False))

    if not np.isfinite(features).all():
        raise RuntimeError("alarm waveform features became nonfinite")
    return AlarmWaveformFeatureBatchV1(
        row_indices=_readonly(rows.astype(np.int64, copy=True)),
        features=_readonly(features),
        montage_codes=_readonly(montage_codes),
        lead_masks=_readonly(lead_masks),
        audit={
            "schema_version": "convnext1d_alarm_waveform_feature_audit_v1",
            "rows": int(rows.size),
            "records": int(np.unique(record_codes).size),
            "features": len(ALARM_WAVEFORM_FEATURE_NAMES_V1),
            "feature_bytes": int(features.nbytes),
            "slice_reads": int(rows.size),
            "samples_read": int(samples_read),
            "maximum_slice_samples": int(max_slice),
            "maximum_allowed_slice_samples": int(maximum_history_samples),
            "future_samples_read": 0,
            "record_history_resets": int(np.unique(record_codes).size),
            "edf_endpoint_digest_sha256": digest.hexdigest(),
        },
    )


def _complete_record_segments(
    store: object, rows: np.ndarray
) -> tuple[np.ndarray, dict[int, tuple[int, int]]]:
    codes = np.asarray(store.record_codes[rows], dtype=np.int64)
    boundaries = np.flatnonzero(codes[1:] != codes[:-1]) + 1
    starts = np.r_[0, boundaries]
    stops = np.r_[boundaries, codes.size]
    segment_codes = codes[starts]
    if np.unique(segment_codes).size != segment_codes.size:
        raise ValueError("row axis revisits a record")
    records = _record_map(store)
    segments: dict[int, tuple[int, int]] = {}
    for begin, end, code in zip(starts.tolist(), stops.tolist(), segment_codes.tolist()):
        record = records[int(code)]
        expected = np.arange(
            int(record["row_start"]), int(record["row_stop"]), dtype=np.int64
        )
        if not np.array_equal(rows[begin:end], expected):
            raise ValueError("row axis must contain complete record sequences")
        segments[int(code)] = (int(begin), int(end))
    return codes, segments


def extract_causal_alarm_context_features_v1(
    *,
    store: object,
    row_indices: np.ndarray,
    probabilities: np.ndarray,
    alarm_rows: np.ndarray,
    seizure_threshold: float,
    epsilon: float = 1e-6,
) -> AlarmContextFeatureBatchV1:
    """Extract score and prior-notification context without future access."""

    rows = np.asarray(row_indices)
    scores = np.asarray(probabilities)
    selected = _validate_alarm_rows(store, alarm_rows)
    if (
        rows.ndim != 1
        or rows.size == 0
        or rows.dtype.kind not in "iu"
        or scores.shape != rows.shape
        or not np.isfinite(scores).all()
        or np.any((scores < 0.0) | (scores > 1.0))
        or (rows.size > 1 and np.any(np.diff(rows) <= 0))
        or not math.isfinite(seizure_threshold)
        or not 0.0 <= seizure_threshold <= 1.0
        or not math.isfinite(epsilon)
        or not 0.0 < epsilon < 1e-2
    ):
        raise ValueError("complete score axis or threshold is invalid")
    positions = np.searchsorted(rows, selected)
    if np.any(positions >= rows.size) or not np.array_equal(rows[positions], selected):
        raise ValueError("an alarm row is absent from the complete score axis")
    codes, segments = _complete_record_segments(store, rows.astype(np.int64, copy=False))
    record_lookup = _record_map(store)
    features = np.empty(
        (selected.size, len(ALARM_CONTEXT_FEATURE_NAMES_V1)), dtype=np.float32
    )
    prior_alarm_times: dict[int, list[float]] = {}
    for output_index, position in enumerate(positions.tolist()):
        code = int(codes[position])
        begin, _end = segments[code]
        now = float(store.starts[int(rows[position])]) + 1.0
        if not math.isfinite(now) or now <= 0.0:
            raise ValueError("alarm decision time is invalid")
        current = float(scores[position])
        row_features: list[float] = [current, _logit(current, epsilon)]
        for horizon in (5, 30, 60):
            local_begin = max(begin, position - horizon + 1)
            local = scores[local_begin : position + 1].astype(np.float64)
            row_features.extend(
                (
                    float(np.mean(local)),
                    float(np.max(local)),
                    float(np.std(local)),
                    float(np.mean(local >= seizure_threshold)),
                )
            )
        run = 0
        cursor = position
        while cursor >= begin and run < 60 and float(scores[cursor]) >= seizure_threshold:
            run += 1
            cursor -= 1
        prior = prior_alarm_times.setdefault(code, [])
        prior_count = len(prior)
        recent = [
            sum((now - horizon) < value < now for value in prior)
            for horizon in (60.0, 300.0, 600.0)
        ]
        has_prior = bool(prior)
        gap = now - prior[-1] if prior else 0.0
        duration = float(record_lookup[code]["duration_seconds"])
        row_features.extend(
            (
                float(run),
                math.log1p(prior_count),
                float(recent[0]),
                float(recent[1]),
                float(recent[2]),
                float(has_prior),
                math.log1p(max(gap, 0.0)),
                math.log1p(now),
                min(max(now / duration, 0.0), 1.0),
            )
        )
        prior.append(now)
        if len(row_features) != len(ALARM_CONTEXT_FEATURE_NAMES_V1):
            raise RuntimeError("alarm context feature schema drift")
        features[output_index] = np.asarray(row_features, dtype=np.float32)
    if not np.isfinite(features).all():
        raise RuntimeError("alarm context features became nonfinite")
    return AlarmContextFeatureBatchV1(
        row_indices=_readonly(selected.astype(np.int64, copy=True)),
        features=_readonly(features),
        audit={
            "schema_version": "convnext1d_alarm_context_feature_audit_v1",
            "rows": int(selected.size),
            "features": len(ALARM_CONTEXT_FEATURE_NAMES_V1),
            "feature_bytes": int(features.nbytes),
            "maximum_score_history_seconds": 60,
            "future_rows_read": 0,
            "record_history_resets": len(prior_alarm_times),
        },
    )


def _roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(labels, dtype=np.uint8)
    values = np.asarray(scores, dtype=np.float64)
    positive = int(np.count_nonzero(y == 1))
    negative = int(np.count_nonzero(y == 0))
    if positive == 0 or negative == 0:
        return math.nan
    order = np.argsort(values, kind="stable")
    ranks = np.empty(values.size, dtype=np.float64)
    cursor = 0
    while cursor < values.size:
        stop = cursor + 1
        while stop < values.size and values[order[stop]] == values[order[cursor]]:
            stop += 1
        average_rank = 0.5 * ((cursor + 1) + stop)
        ranks[order[cursor:stop]] = average_rank
        cursor = stop
    rank_sum = float(np.sum(ranks[y == 1]))
    return (rank_sum - positive * (positive + 1) / 2.0) / (positive * negative)


def _fit_balanced_logistic(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    l2_penalty: float,
    maximum_iterations: int,
) -> tuple[np.ndarray, float, dict[str, object]]:
    count, width = features.shape
    positives = int(np.count_nonzero(labels == 1))
    negatives = count - positives
    if positives == 0 or negatives == 0:
        raise ValueError("each logistic training split must contain both classes")
    sample_weights = np.where(
        labels == 1,
        count / (2.0 * positives),
        count / (2.0 * negatives),
    ).astype(np.float64)
    normalizer = float(np.sum(sample_weights))

    def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
        weights = parameters[:width]
        intercept = float(parameters[-1])
        logits = features @ weights + intercept
        losses = np.logaddexp(0.0, logits) - labels * logits
        value = float(np.dot(sample_weights, losses) / normalizer)
        value += 0.5 * l2_penalty * float(np.dot(weights, weights))
        probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -80.0, 80.0)))
        residual = sample_weights * (probabilities - labels) / normalizer
        gradient = np.empty(width + 1, dtype=np.float64)
        gradient[:width] = features.T @ residual + l2_penalty * weights
        gradient[-1] = float(np.sum(residual))
        return value, gradient

    fitted = minimize(
        objective,
        np.zeros(width + 1, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(maximum_iterations), "ftol": 1e-12, "gtol": 1e-8},
    )
    if not np.isfinite(fitted.x).all() or not math.isfinite(float(fitted.fun)):
        raise RuntimeError("logistic optimization became nonfinite")
    return (
        fitted.x[:width].copy(),
        float(fitted.x[-1]),
        {
            "converged": bool(fitted.success),
            "status": int(fitted.status),
            "iterations": int(fitted.nit),
            "objective": float(fitted.fun),
        },
    )


def patient_grouped_crossfit_logistic_v1(
    *,
    features: np.ndarray,
    labels: np.ndarray,
    patient_codes: np.ndarray,
    folds: int = 5,
    l2_penalty: float = 0.05,
    maximum_iterations: int = 300,
) -> PatientCrossfitResultV1:
    """Return deterministic patient-exclusive OOF probabilities."""

    matrix = np.asarray(features)
    y = np.asarray(labels)
    patients = np.asarray(patient_codes)
    if (
        matrix.ndim != 2
        or matrix.shape[0] == 0
        or y.shape != (matrix.shape[0],)
        or patients.shape != y.shape
        or not np.isfinite(matrix).all()
        or y.dtype.kind not in "iub"
        or not np.isin(y, (0, 1)).all()
        or np.unique(y).size != 2
        or patients.dtype.kind not in "iu"
        or not math.isfinite(l2_penalty)
        or l2_penalty <= 0.0
        or isinstance(maximum_iterations, bool)
        or maximum_iterations <= 0
    ):
        raise ValueError("patient-grouped logistic inputs are invalid")
    unique_patients = np.unique(patients.astype(np.int64))
    if unique_patients.size < 4:
        raise ValueError("patient-grouped crossfit requires at least four patients")
    if isinstance(folds, bool) or not 2 <= int(folds) <= unique_patients.size:
        raise ValueError("crossfit fold count is invalid")
    folds = int(folds)
    patient_stats = []
    for patient in unique_patients.tolist():
        local = patients == patient
        patient_stats.append(
            (
                -int(np.count_nonzero(local)),
                -int(np.count_nonzero(local & (y == 1))),
                int(patient),
            )
        )
    ordered_patients = [row[2] for row in sorted(patient_stats)]
    patient_to_fold = {
        int(patient): int(index % folds)
        for index, patient in enumerate(ordered_patients)
    }
    fold_tags = np.asarray(
        [patient_to_fold[int(patient)] for patient in patients], dtype=np.int8
    )
    predictions = np.empty(matrix.shape[0], dtype=np.float32)
    fold_audit: list[dict[str, object]] = []
    for fold in range(folds):
        test = fold_tags == fold
        train = ~test
        if not np.any(test) or np.unique(y[train]).size != 2:
            raise ValueError("a patient-grouped crossfit split is empty or single-class")
        train_matrix = matrix[train].astype(np.float64)
        test_matrix = matrix[test].astype(np.float64)
        mean = np.mean(train_matrix, axis=0)
        scale = np.std(train_matrix, axis=0)
        scale[scale < 1e-8] = 1.0
        train_matrix = (train_matrix - mean) / scale
        test_matrix = (test_matrix - mean) / scale
        weights, intercept, optimizer = _fit_balanced_logistic(
            train_matrix,
            y[train].astype(np.float64),
            l2_penalty=float(l2_penalty),
            maximum_iterations=int(maximum_iterations),
        )
        logits = test_matrix @ weights + intercept
        predictions[test] = (
            1.0 / (1.0 + np.exp(-np.clip(logits, -80.0, 80.0)))
        ).astype(np.float32)
        train_patients = set(int(value) for value in np.unique(patients[train]))
        test_patients = set(int(value) for value in np.unique(patients[test]))
        fold_audit.append(
            {
                "fold": fold,
                "train_rows": int(np.count_nonzero(train)),
                "test_rows": int(np.count_nonzero(test)),
                "train_patients": len(train_patients),
                "test_patients": len(test_patients),
                "patient_overlap": len(train_patients & test_patients),
                "train_positive_rows": int(np.count_nonzero(y[train] == 1)),
                "test_positive_rows": int(np.count_nonzero(y[test] == 1)),
                "optimizer": optimizer,
            }
        )
    if not np.isfinite(predictions).all() or np.any((predictions < 0.0) | (predictions > 1.0)):
        raise RuntimeError("crossfit probabilities are invalid")
    return PatientCrossfitResultV1(
        probabilities=_readonly(predictions),
        fold_tags=_readonly(fold_tags),
        audit={
            "schema_version": "convnext1d_alarm_patient_crossfit_logistic_v1",
            "rows": int(matrix.shape[0]),
            "features": int(matrix.shape[1]),
            "patients": int(unique_patients.size),
            "folds": folds,
            "patient_overlap_pairs": int(
                sum(int(row["patient_overlap"]) > 0 for row in fold_audit)
            ),
            "class_balance": "inverse_frequency_within_each_training_fold",
            "standardization": "training_fold_only",
            "l2_penalty": float(l2_penalty),
            "pooled_roc_auc": float(_roc_auc(y, predictions)),
            "fold_audit": fold_audit,
        },
    )


def _event_row(
    *,
    alarms: Sequence[Interval],
    truth: Sequence[Interval],
    durations: Mapping[str, float],
    early_tolerance: float,
) -> dict[str, object]:
    overall = event_metrics(
        truth,
        alarms,
        durations,
        early_tolerance,
    )
    longer = [
        event
        for event in truth
        if event.end_seconds - event.start_seconds > 10.0
    ]
    short = [
        event
        for event in truth
        if event.end_seconds - event.start_seconds <= 10.0
    ]
    gt_10 = event_metrics(
        longer,
        alarms,
        durations,
        early_tolerance,
        ignored_events=short,
    )
    return {
        "alarms": len(alarms),
        "events": int(overall.events),
        "detected_events": int(overall.detected_events),
        "event_sensitivity": float(overall.event_sensitivity),
        "gt_10_events": int(gt_10.events),
        "gt_10_detected_events": int(gt_10.detected_events),
        "gt_10_event_sensitivity": float(gt_10.event_sensitivity),
        "false_alarms": int(overall.false_alarms),
        "false_alarms_per_hour": float(overall.false_alarms_per_hour),
        "censored_alarms": int(overall.censored_alarms),
        "alarm_duty_cycle": float(overall.alarm_duty_cycle),
        "median_detection_latency_seconds": (
            float(overall.median_detection_latency_seconds)
            if math.isfinite(float(overall.median_detection_latency_seconds))
            else None
        ),
        "nonseizure_hours": float(overall.nonseizure_hours),
    }


def scan_alarm_quality_gates_v1(
    *,
    alarms: Sequence[Interval],
    quality_probabilities: np.ndarray,
    true_events: Sequence[Interval],
    record_durations_seconds: Mapping[str, float],
    early_tolerance_seconds: float = 30.0,
    minimum_event_sensitivity: float = 0.80,
    minimum_gt_10_event_sensitivity: float = 0.80,
    maximum_thresholds: int = 256,
) -> dict[str, object]:
    """Scan a bounded post-OOF quality threshold grid and freeze one result."""

    ordered_alarms = tuple(alarms)
    scores = np.asarray(quality_probabilities)
    truth = tuple(sorted(true_events))
    durations = {str(key): float(value) for key, value in record_durations_seconds.items()}
    if (
        any(not isinstance(value, Interval) for value in ordered_alarms)
        or ordered_alarms != tuple(sorted(ordered_alarms))
        or scores.shape != (len(ordered_alarms),)
        or not np.isfinite(scores).all()
        or np.any((scores < 0.0) | (scores > 1.0))
    ):
        raise ValueError("alarms or quality probabilities are invalid")
    numeric = (
        early_tolerance_seconds,
        minimum_event_sensitivity,
        minimum_gt_10_event_sensitivity,
    )
    if (
        not all(math.isfinite(value) for value in numeric)
        or early_tolerance_seconds < 0.0
        or not 0.0 <= minimum_event_sensitivity <= 1.0
        or not 0.0 <= minimum_gt_10_event_sensitivity <= 1.0
        or isinstance(maximum_thresholds, bool)
        or maximum_thresholds < 2
    ):
        raise ValueError("quality gate constraints are invalid")
    baseline = _event_row(
        alarms=ordered_alarms,
        truth=truth,
        durations=durations,
        early_tolerance=early_tolerance_seconds,
    )
    unique = np.unique(scores.astype(np.float64))
    if unique.size > maximum_thresholds:
        indices = np.unique(
            np.rint(np.linspace(0, unique.size - 1, maximum_thresholds)).astype(np.int64)
        )
        thresholds = unique[indices]
    else:
        thresholds = unique
    rows: list[dict[str, object]] = []
    for threshold in thresholds.tolist():
        keep = scores >= float(threshold)
        retained = tuple(
            alarm for alarm, accepted in zip(ordered_alarms, keep.tolist()) if accepted
        )
        metric = _event_row(
            alarms=retained,
            truth=truth,
            durations=durations,
            early_tolerance=early_tolerance_seconds,
        )
        metric["threshold"] = float(threshold)
        metric["threshold_frozen_after_oof_scoring"] = True
        metric["false_alarm_reduction_fraction"] = (
            (int(baseline["false_alarms"]) - int(metric["false_alarms"]))
            / max(int(baseline["false_alarms"]), 1)
        )
        metric["passed_sensitivity_constraints"] = bool(
            float(metric["event_sensitivity"]) + 1e-12
            >= minimum_event_sensitivity
            and float(metric["gt_10_event_sensitivity"]) + 1e-12
            >= minimum_gt_10_event_sensitivity
        )
        rows.append(metric)
    feasible = [row for row in rows if row["passed_sensitivity_constraints"]]
    selected = (
        min(
            feasible,
            key=lambda row: (
                float(row["false_alarms_per_hour"]),
                -float(row["gt_10_event_sensitivity"]),
                -float(row["event_sensitivity"]),
                -float(row["threshold"]),
            ),
        )
        if feasible
        else None
    )
    return {
        "schema_version": "convnext1d_alarm_quality_gate_scan_v1",
        "promotable": False,
        "threshold_search_scope": "posthoc_patient_grouped_oof_diagnostic",
        "baseline": baseline,
        "minimum_event_sensitivity": float(minimum_event_sensitivity),
        "minimum_gt_10_event_sensitivity": float(
            minimum_gt_10_event_sensitivity
        ),
        "evaluated_thresholds": len(rows),
        "feasible_thresholds": len(feasible),
        "selected": selected,
        "grid": rows,
    }


__all__ = [
    "ALARM_CONTEXT_FEATURE_NAMES_V1",
    "ALARM_WAVEFORM_FEATURE_NAMES_V1",
    "AlarmContextFeatureBatchV1",
    "AlarmWaveformFeatureBatchV1",
    "AlarmWaveformFeatureConfigV1",
    "PatientCrossfitResultV1",
    "extract_causal_alarm_context_features_v1",
    "extract_causal_alarm_waveform_features_v1",
    "patient_grouped_crossfit_logistic_v1",
    "scan_alarm_quality_gates_v1",
]
