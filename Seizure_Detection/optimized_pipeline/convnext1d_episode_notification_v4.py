"""Train-only causal episode notification ranking for ConvNeXt candidates.

The module consumes only authenticated ConvNeXt candidate rows and the already
extracted 49-D causal montage/waveform feature cache.  It never creates an
output outside a ConvNeXt candidate episode, never backfills a notification,
and emits at most one one-second notification per contiguous candidate episode.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np

from Seizure_Detection.optimized_pipeline.convnext1d_montage_wave_confirmation_v1 import (
    MONTAGE_WAVE_FEATURE_NAMES_V1,
)
from Seizure_Detection.optimized_pipeline.postprocessing import Interval


EPISODE_STATE_FEATURE_NAMES_V4 = (
    "episode_elapsed_log1p",
    "episode_probability_first",
    "episode_probability_cumulative_mean",
    "episode_probability_cumulative_max",
    "episode_probability_delta_first",
    "episode_logit_cumulative_mean",
    "episode_logit_cumulative_max",
    "episode_start_indicator",
)
EPISODE_NOTIFICATION_FEATURE_NAMES_V4 = (
    *MONTAGE_WAVE_FEATURE_NAMES_V1,
    *EPISODE_STATE_FEATURE_NAMES_V4,
)
_MONTAGE_FEATURE_INDICES = tuple(
    EPISODE_NOTIFICATION_FEATURE_NAMES_V4.index(f"montage_{code}")
    for code in range(3)
)


def _readonly(value: np.ndarray) -> np.ndarray:
    value.flags.writeable = False
    return value


def _probabilities(value: np.ndarray, label: str) -> np.ndarray:
    array = np.asarray(value)
    if (
        array.ndim != 1
        or array.size == 0
        or not np.isfinite(array).all()
        or np.any((array < 0.0) | (array > 1.0))
    ):
        raise ValueError(f"{label} must be a nonempty finite probability vector")
    return array


def _logit(value: np.ndarray | float, epsilon: float = 1e-6) -> np.ndarray:
    clipped = np.clip(np.asarray(value, dtype=np.float64), epsilon, 1.0 - epsilon)
    return np.log(clipped) - np.log1p(-clipped)


def _sigmoid(value: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(value, dtype=np.float64), -80.0, 80.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _candidate_axis(
    row_indices: np.ndarray, record_codes: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = np.asarray(row_indices)
    records = np.asarray(record_codes)
    if (
        rows.ndim != 1
        or rows.size == 0
        or records.shape != rows.shape
        or rows.dtype.kind not in "iu"
        or records.dtype.kind not in "iu"
        or np.any(np.diff(rows) <= 0)
    ):
        raise ValueError("candidate row and record axes are invalid")
    record_boundaries = np.flatnonzero(records[1:] != records[:-1]) + 1
    record_starts = np.r_[0, record_boundaries]
    record_sequence = records[record_starts]
    if np.unique(record_sequence).size != record_sequence.size:
        raise ValueError("each candidate record must occupy one contiguous sequence")
    episode_start = np.r_[
        True,
        (records[1:] != records[:-1]) | (np.diff(rows) != 1),
    ]
    episode_ids = np.cumsum(episode_start, dtype=np.int64) - 1
    return rows, records, episode_ids


@dataclass(frozen=True)
class CausalEpisodeFeatureBatchV4:
    features: np.ndarray
    episode_ids: np.ndarray
    episode_start_mask: np.ndarray
    audit: Mapping[str, object]


def build_causal_episode_features_v4(
    *,
    row_indices: np.ndarray,
    record_codes: np.ndarray,
    base_features: np.ndarray,
    convnext_probabilities: np.ndarray,
) -> CausalEpisodeFeatureBatchV4:
    """Append prefix-only state to the frozen 49-D candidate feature cache."""

    rows, records, episode_ids = _candidate_axis(row_indices, record_codes)
    base = np.asarray(base_features)
    probabilities = _probabilities(convnext_probabilities, "ConvNeXt")
    if (
        base.shape != (rows.size, len(MONTAGE_WAVE_FEATURE_NAMES_V1))
        or probabilities.shape != rows.shape
        or not np.isfinite(base).all()
    ):
        raise ValueError("episode feature inputs are misaligned or nonfinite")
    expected_logit = _logit(probabilities)
    if not np.allclose(
        base[:, -1].astype(np.float64), expected_logit, rtol=2e-5, atol=5e-5
    ):
        raise ValueError("ConvNeXt probability and cached logit are misaligned")

    starts = np.r_[0, np.flatnonzero(episode_ids[1:] != episode_ids[:-1]) + 1]
    stops = np.r_[starts[1:], rows.size]
    state = np.empty((rows.size, len(EPISODE_STATE_FEATURE_NAMES_V4)), dtype=np.float32)
    logit = expected_logit
    maximum_episode_rows = 0
    for start_raw, stop_raw in zip(starts, stops):
        start = int(start_raw)
        stop = int(stop_raw)
        local_probability = probabilities[start:stop].astype(np.float64)
        local_logit = logit[start:stop]
        count = stop - start
        maximum_episode_rows = max(maximum_episode_rows, count)
        denominator = np.arange(1, count + 1, dtype=np.float64)
        first_probability = float(local_probability[0])
        state[start:stop, 0] = np.log1p(np.arange(count, dtype=np.float64))
        state[start:stop, 1] = first_probability
        state[start:stop, 2] = np.cumsum(local_probability) / denominator
        state[start:stop, 3] = np.maximum.accumulate(local_probability)
        state[start:stop, 4] = local_probability - first_probability
        state[start:stop, 5] = np.cumsum(local_logit) / denominator
        state[start:stop, 6] = np.maximum.accumulate(local_logit)
        state[start:stop, 7] = 0.0
        state[start, 7] = 1.0
    features = np.concatenate(
        [base.astype(np.float32, copy=False), state], axis=1
    ).astype(np.float32, copy=False)
    if not np.isfinite(features).all():
        raise RuntimeError("causal episode features are nonfinite")
    start_mask = np.zeros(rows.size, dtype=np.uint8)
    start_mask[starts] = 1
    return CausalEpisodeFeatureBatchV4(
        features=_readonly(features),
        episode_ids=_readonly(episode_ids.astype(np.int64, copy=False)),
        episode_start_mask=_readonly(start_mask),
        audit={
            "schema_version": "convnext1d_causal_episode_feature_audit_v4",
            "candidate_rows": int(rows.size),
            "episodes": int(starts.size),
            "features": int(features.shape[1]),
            "feature_bytes": int(features.nbytes),
            "maximum_episode_rows": int(maximum_episode_rows),
            "record_history_resets": int(np.count_nonzero(np.r_[True, records[1:] != records[:-1]])),
            "candidate_gap_resets": int(starts.size),
            "future_candidate_rows_read": 0,
            "future_signal_samples_read": 0,
            "strictly_causal_prefix_state": True,
        },
    )


@dataclass(frozen=True)
class NotificationRelevanceLabelsV4:
    labels: np.ndarray
    audit: Mapping[str, object]


def build_notification_relevance_labels_v4(
    *,
    candidate_starts_seconds: np.ndarray,
    record_codes: np.ndarray,
    event_record_codes: np.ndarray,
    event_starts_seconds: np.ndarray,
    event_ends_seconds: np.ndarray,
    early_tolerance_seconds: float = 30.0,
) -> NotificationRelevanceLabelsV4:
    """Label candidate onsets that can match an event under the frozen metric."""

    starts = np.asarray(candidate_starts_seconds)
    records = np.asarray(record_codes)
    event_records = np.asarray(event_record_codes)
    event_starts = np.asarray(event_starts_seconds)
    event_ends = np.asarray(event_ends_seconds)
    if (
        starts.ndim != 1
        or starts.size == 0
        or records.shape != starts.shape
        or records.dtype.kind not in "iu"
        or not np.isfinite(starts).all()
        or np.any(starts < 0.0)
        or event_records.ndim != 1
        or event_records.size == 0
        or event_records.dtype.kind not in "iu"
        or event_starts.shape != event_records.shape
        or event_ends.shape != event_records.shape
        or not np.isfinite(event_starts).all()
        or not np.isfinite(event_ends).all()
        or np.any(event_ends <= event_starts)
        or not math.isfinite(early_tolerance_seconds)
        or early_tolerance_seconds < 0.0
    ):
        raise ValueError("notification relevance inputs are invalid")
    labels = np.zeros(starts.size, dtype=np.uint8)
    events_by_record: dict[int, list[tuple[float, float]]] = {}
    for code, start, end in zip(event_records, event_starts, event_ends):
        events_by_record.setdefault(int(code), []).append((float(start), float(end)))
    for code in np.unique(records):
        positions = np.flatnonzero(records == code)
        local_starts = starts[positions]
        local = np.zeros(positions.size, dtype=bool)
        for event_start, event_end in events_by_record.get(int(code), ()):
            local |= (local_starts >= event_start - early_tolerance_seconds) & (
                local_starts < event_end
            )
        labels[positions] = local.astype(np.uint8)
    return NotificationRelevanceLabelsV4(
        labels=_readonly(labels),
        audit={
            "schema_version": "convnext1d_notification_relevance_labels_v4",
            "candidate_rows": int(starts.size),
            "positive_rows": int(np.sum(labels)),
            "events": int(event_records.size),
            "early_detection_tolerance_seconds": float(early_tolerance_seconds),
            "event_truth_used_for_training_labels_only": True,
            "future_signal_samples_read": 0,
        },
    )


@dataclass(frozen=True)
class EpisodeNotificationSampleConfigV4:
    maximum_negative_rows: int = 30_000
    maximum_positive_rows_per_episode: int = 2
    maximum_negative_rows_per_episode: int = 2
    hard_fraction: float = 0.65
    minimum_tcp_le_fraction: float = 0.15
    maximum_negative_per_patient: int = 250
    maximum_negative_per_record: int = 40
    minimum_fill_fraction: float = 0.85
    hard_negative_multiplier: float = 1.5
    seed: int = 43

    def __post_init__(self) -> None:
        integers = (
            self.maximum_negative_rows,
            self.maximum_positive_rows_per_episode,
            self.maximum_negative_rows_per_episode,
            self.maximum_negative_per_patient,
            self.maximum_negative_per_record,
            self.seed,
        )
        fractions = (
            self.hard_fraction,
            self.minimum_tcp_le_fraction,
            self.minimum_fill_fraction,
        )
        if (
            any(isinstance(value, bool) or not isinstance(value, int) for value in integers)
            or min(integers[:-1]) <= 0
            or self.seed < 0
            or not np.isfinite(fractions).all()
            or not 0.0 < self.hard_fraction <= 1.0
            or not 0.0 <= self.minimum_tcp_le_fraction <= 1.0
            or not 0.0 < self.minimum_fill_fraction <= 1.0
            or not math.isfinite(self.hard_negative_multiplier)
            or self.hard_negative_multiplier < 1.0
        ):
            raise ValueError("episode notification sampling contract is invalid")


@dataclass(frozen=True)
class EpisodeNotificationSamplePlanV4:
    selected_indices: np.ndarray
    selected_row_indices: np.ndarray
    sample_weights: np.ndarray
    hard_negative_mask: np.ndarray
    audit: Mapping[str, object]


def _mixed_rank(rows: np.ndarray, seed: int) -> np.ndarray:
    with np.errstate(over="ignore"):
        value = np.asarray(rows, dtype=np.uint64) + np.uint64(seed + 1) * np.uint64(
            0x9E3779B97F4A7C15
        )
        value ^= value >> np.uint64(30)
        value *= np.uint64(0xBF58476D1CE4E5B9)
        value ^= value >> np.uint64(27)
        value *= np.uint64(0x94D049BB133111EB)
        value ^= value >> np.uint64(31)
    return value


def _episode_segments(episode_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    episodes = np.asarray(episode_ids)
    if (
        episodes.ndim != 1
        or episodes.size == 0
        or episodes.dtype.kind not in "iu"
        or int(episodes[0]) != 0
        or np.any((np.diff(episodes) < 0) | (np.diff(episodes) > 1))
    ):
        raise ValueError("episode ids must be contiguous and monotonic from zero")
    starts = np.r_[0, np.flatnonzero(episodes[1:] != episodes[:-1]) + 1]
    return starts, np.r_[starts[1:], episodes.size]


def build_episode_notification_sample_plan_v4(
    *,
    row_indices: np.ndarray,
    labels: np.ndarray,
    patient_codes: np.ndarray,
    record_codes: np.ndarray,
    episode_ids: np.ndarray,
    convnext_probabilities: np.ndarray,
    montage_codes: np.ndarray,
    allowed_patient_codes: set[int] | frozenset[int],
    config: EpisodeNotificationSampleConfigV4 = EpisodeNotificationSampleConfigV4(),
) -> EpisodeNotificationSamplePlanV4:
    rows = np.asarray(row_indices)
    truth = np.asarray(labels)
    patients = np.asarray(patient_codes)
    records = np.asarray(record_codes)
    episodes = np.asarray(episode_ids)
    montage = np.asarray(montage_codes)
    probabilities = _probabilities(convnext_probabilities, "ConvNeXt")
    vectors = (rows, truth, patients, records, episodes, montage)
    if any(value.ndim != 1 or value.shape != probabilities.shape for value in vectors):
        raise ValueError("episode sample columns must be aligned vectors")
    if (
        rows.dtype.kind not in "iu"
        or patients.dtype.kind not in "iu"
        or records.dtype.kind not in "iu"
        or montage.dtype.kind not in "iu"
        or np.any(np.diff(rows) <= 0)
        or not np.isin(truth, [0, 1]).all()
        or not np.isin(montage, [0, 1, 2]).all()
    ):
        raise ValueError("episode sample identities, labels, or montage are invalid")
    starts, stops = _episode_segments(episodes)
    allowed = {int(value) for value in allowed_patient_codes}
    observed = {int(value) for value in np.unique(patients)}
    if not observed or not observed <= allowed:
        raise ValueError("episode rows contain a patient outside the allowed set")
    if np.unique(truth).size != 2:
        raise ValueError("episode notification training needs both classes")

    selected_positive: list[int] = []
    negative_representatives: list[int] = []
    for start_raw, stop_raw in zip(starts, stops):
        start = int(start_raw)
        stop = int(stop_raw)
        if (
            np.unique(records[start:stop]).size != 1
            or np.unique(patients[start:stop]).size != 1
            or np.unique(montage[start:stop]).size != 1
        ):
            raise ValueError("episode crosses a patient, record, or montage boundary")
        local_positive = np.flatnonzero(truth[start:stop] == 1) + start
        if local_positive.size:
            chosen = [int(local_positive[0])]
            if config.maximum_positive_rows_per_episode > 1:
                peak = int(
                    local_positive[
                        np.lexsort(
                            (rows[local_positive], -probabilities[local_positive])
                        )[0]
                    ]
                )
                if peak not in chosen:
                    chosen.append(peak)
            if config.maximum_positive_rows_per_episode > 2:
                last = int(local_positive[-1])
                if last not in chosen:
                    chosen.append(last)
            selected_positive.extend(
                chosen[: config.maximum_positive_rows_per_episode]
            )
        local_negative = np.flatnonzero(truth[start:stop] == 0) + start
        if local_negative.size:
            chosen_negative = [int(local_negative[0])]
            if config.maximum_negative_rows_per_episode > 1:
                hard = int(
                    local_negative[
                        np.lexsort(
                            (rows[local_negative], -probabilities[local_negative])
                        )[0]
                    ]
                )
                if hard not in chosen_negative:
                    chosen_negative.append(hard)
            negative_representatives.extend(
                chosen_negative[: config.maximum_negative_rows_per_episode]
            )
    positive = np.asarray(sorted(set(selected_positive)), dtype=np.int64)
    negative_pool = np.asarray(sorted(set(negative_representatives)), dtype=np.int64)
    if positive.size == 0 or negative_pool.size == 0:
        raise ValueError("episode representative sampling needs both classes")

    target = min(config.maximum_negative_rows, int(negative_pool.size))
    hard_target = int(math.ceil(target * config.hard_fraction))
    tcp_target = int(math.ceil(target * config.minimum_tcp_le_fraction))
    hard_score = probabilities[negative_pool].astype(np.float64) + 0.15 * (
        montage[negative_pool] == 1
    )
    hard_order = negative_pool[
        np.lexsort((rows[negative_pool], -hard_score))
    ]
    background_order = negative_pool[
        np.argsort(_mixed_rank(rows[negative_pool], config.seed), kind="stable")
    ]
    selected: set[int] = set()
    hard_selected: set[int] = set()
    patient_counts: dict[int, int] = {}
    record_counts: dict[int, int] = {}
    tcp_count = 0

    def take(index: int, hard: bool) -> bool:
        nonlocal tcp_count
        patient = int(patients[index])
        record = int(records[index])
        if (
            index in selected
            or patient_counts.get(patient, 0)
            >= config.maximum_negative_per_patient
            or record_counts.get(record, 0) >= config.maximum_negative_per_record
        ):
            return False
        selected.add(index)
        if hard:
            hard_selected.add(index)
        patient_counts[patient] = patient_counts.get(patient, 0) + 1
        record_counts[record] = record_counts.get(record, 0) + 1
        tcp_count += int(montage[index] == 1)
        return True

    for index_raw in hard_order:
        index = int(index_raw)
        if montage[index] == 1:
            take(index, True)
        if tcp_count >= tcp_target:
            break
    for index_raw in hard_order:
        if len(hard_selected) >= hard_target:
            break
        take(int(index_raw), True)
    for index_raw in background_order:
        if len(selected) >= target:
            break
        take(int(index_raw), False)
    selected_negative = np.asarray(sorted(selected), dtype=np.int64)
    minimum = int(math.ceil(target * config.minimum_fill_fraction))
    if selected_negative.size < minimum:
        raise RuntimeError(
            "episode negative fill failed: "
            f"selected={selected_negative.size}, required={minimum}"
        )
    tcp_fraction = float(np.mean(montage[selected_negative] == 1))
    if tcp_fraction + 1e-12 < config.minimum_tcp_le_fraction:
        raise RuntimeError("episode TCP-LE quota is infeasible under frozen caps")

    selected_indices = np.sort(np.r_[positive, selected_negative]).astype(np.int64)
    sample_truth = truth[selected_indices]
    hard_mask = np.asarray(
        [int(index) in hard_selected for index in selected_indices], dtype=bool
    )
    weights = np.empty(selected_indices.size, dtype=np.float64)
    positive_count = int(np.count_nonzero(sample_truth == 1))
    negative_mask = sample_truth == 0
    negative_multiplier = np.where(
        hard_mask[negative_mask], config.hard_negative_multiplier, 1.0
    )
    weights[sample_truth == 1] = 0.5 / max(positive_count, 1)
    weights[negative_mask] = 0.5 * negative_multiplier / np.sum(negative_multiplier)
    weights /= np.mean(weights)
    weights = weights.astype(np.float32)
    return EpisodeNotificationSamplePlanV4(
        selected_indices=_readonly(selected_indices),
        selected_row_indices=_readonly(rows[selected_indices].astype(np.int64, copy=True)),
        sample_weights=_readonly(weights),
        hard_negative_mask=_readonly(hard_mask),
        audit={
            "schema_version": "convnext1d_episode_notification_sample_plan_v4",
            "candidate_rows": int(rows.size),
            "episodes": int(starts.size),
            "notification_relevant_rows": int(np.sum(truth)),
            "selected_rows": int(selected_indices.size),
            "selected_positive_rows": int(positive.size),
            "selected_negative_rows": int(selected_negative.size),
            "selected_hard_negative_rows": int(len(hard_selected)),
            "selected_tcp_le_fraction": tcp_fraction,
            "maximum_negative_per_patient_observed": max(patient_counts.values()),
            "maximum_negative_per_record_observed": max(record_counts.values()),
            "maximum_positive_rows_per_episode": config.maximum_positive_rows_per_episode,
            "maximum_negative_rows_per_episode": config.maximum_negative_rows_per_episode,
            "seed": config.seed,
        },
    )


@dataclass(frozen=True)
class FrozenEpisodeNotificationRankerV4:
    feature_names: tuple[str, ...]
    centers_by_montage: tuple[tuple[float, ...], ...]
    scales_by_montage: tuple[tuple[float, ...], ...]
    weights: tuple[float, ...]
    bias: float
    l2: float
    iterations: int
    converged: bool
    objective: float
    training_rows: int
    positive_rows: int

    @property
    def parameter_count(self) -> int:
        return len(self.weights) + 1

    def predict_proba(
        self,
        features: np.ndarray,
        montage_codes: np.ndarray,
        *,
        chunk_rows: int = 131_072,
    ) -> np.ndarray:
        values = np.asarray(features)
        montage = np.asarray(montage_codes)
        if (
            values.ndim != 2
            or values.shape[1] != len(self.weights)
            or values.shape[0] == 0
            or montage.shape != (values.shape[0],)
            or not np.isfinite(values).all()
            or not np.isin(montage, [0, 1, 2]).all()
            or isinstance(chunk_rows, bool)
            or chunk_rows <= 0
        ):
            raise ValueError("episode ranker prediction inputs are invalid")
        centers = np.asarray(self.centers_by_montage, dtype=np.float64)
        scales = np.asarray(self.scales_by_montage, dtype=np.float64)
        weights = np.asarray(self.weights, dtype=np.float64)
        output = np.empty(values.shape[0], dtype=np.float32)
        for start in range(0, values.shape[0], int(chunk_rows)):
            stop = min(start + int(chunk_rows), values.shape[0])
            local_montage = montage[start:stop].astype(np.int64)
            normalized = (
                values[start:stop].astype(np.float64) - centers[local_montage]
            ) / scales[local_montage]
            output[start:stop] = _sigmoid(
                normalized @ weights + self.bias
            ).astype(np.float32)
        return _readonly(output)


def _fit_montage_scale(
    features: np.ndarray, montage: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    centers = np.zeros((3, features.shape[1]), dtype=np.float64)
    scales = np.ones_like(centers)
    continuous = np.ones(features.shape[1], dtype=bool)
    continuous[list(_MONTAGE_FEATURE_INDICES)] = False
    for code in range(3):
        local = features[montage == code].astype(np.float64)
        if local.shape[0] < 16:
            raise ValueError("each montage needs at least 16 episode training rows")
        center = np.median(local[:, continuous], axis=0)
        scale = np.median(np.abs(local[:, continuous] - center), axis=0) * 1.4826
        standard = np.std(local[:, continuous], axis=0)
        scale = np.where(scale < 1e-5, standard, scale)
        scale = np.maximum(scale, 1e-5)
        centers[code, continuous] = center
        scales[code, continuous] = scale
    return centers, scales


def fit_episode_notification_ranker_v4(
    features: np.ndarray,
    labels: np.ndarray,
    montage_codes: np.ndarray,
    sample_weights: np.ndarray,
    *,
    l2: float = 3e-2,
    maximum_iterations: int = 24,
    tolerance: float = 1e-7,
) -> FrozenEpisodeNotificationRankerV4:
    values = np.asarray(features)
    truth = np.asarray(labels)
    montage = np.asarray(montage_codes)
    importance = np.asarray(sample_weights)
    if (
        values.ndim != 2
        or values.shape[1] != len(EPISODE_NOTIFICATION_FEATURE_NAMES_V4)
        or values.shape[0] == 0
        or truth.shape != (values.shape[0],)
        or montage.shape != truth.shape
        or importance.shape != truth.shape
        or not np.isfinite(values).all()
        or not np.isin(truth, [0, 1]).all()
        or np.unique(truth).size != 2
        or not np.isin(montage, [0, 1, 2]).all()
        or not np.isfinite(importance).all()
        or np.any(importance <= 0.0)
        or not math.isfinite(l2)
        or l2 <= 0.0
        or isinstance(maximum_iterations, bool)
        or maximum_iterations <= 0
        or not math.isfinite(tolerance)
        or tolerance <= 0.0
    ):
        raise ValueError("episode ranker training inputs are invalid")
    centers, scales = _fit_montage_scale(values, montage)
    normalized = (
        values.astype(np.float64) - centers[montage.astype(np.int64)]
    ) / scales[montage.astype(np.int64)]
    y = truth.astype(np.float64)
    sample_weight = importance.astype(np.float64)
    weight_sum = float(np.sum(sample_weight))
    coefficients = np.zeros(values.shape[1], dtype=np.float64)
    prevalence = float(np.dot(sample_weight, y) / weight_sum)
    prevalence = min(max(prevalence, 1e-6), 1.0 - 1e-6)
    bias = math.log(prevalence) - math.log1p(-prevalence)

    def objective(candidate: np.ndarray, candidate_bias: float) -> float:
        score = normalized @ candidate + candidate_bias
        loss = np.logaddexp(0.0, score) - y * score
        return float(
            np.dot(sample_weight, loss) / weight_sum
            + 0.5 * l2 * np.dot(candidate, candidate)
        )

    current = objective(coefficients, bias)
    iterations = 0
    converged = False
    for iteration in range(1, maximum_iterations + 1):
        score = normalized @ coefficients + bias
        probability = _sigmoid(score)
        residual = sample_weight * (probability - y) / weight_sum
        gradient = np.r_[
            normalized.T @ residual + l2 * coefficients,
            float(np.sum(residual)),
        ]
        if float(np.max(np.abs(gradient))) <= tolerance:
            converged = True
            iterations = iteration
            break
        curvature = sample_weight * probability * (1.0 - probability) / weight_sum
        hessian_weight = (normalized.T * curvature) @ normalized
        hessian_weight.flat[:: hessian_weight.shape[0] + 1] += l2
        cross = normalized.T @ curvature
        hessian = np.empty((values.shape[1] + 1, values.shape[1] + 1))
        hessian[:-1, :-1] = hessian_weight
        hessian[:-1, -1] = cross
        hessian[-1, :-1] = cross
        hessian[-1, -1] = float(np.sum(curvature)) + 1e-12
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hessian, gradient, rcond=None)[0]
        accepted = False
        multiplier = 1.0
        for _ in range(24):
            candidate = coefficients - multiplier * step[:-1]
            candidate_bias = bias - multiplier * float(step[-1])
            candidate_objective = objective(candidate, candidate_bias)
            if candidate_objective <= current + 1e-12:
                coefficients = candidate
                bias = candidate_bias
                current = candidate_objective
                accepted = True
                break
            multiplier *= 0.5
        iterations = iteration
        if not accepted:
            break
        if float(np.max(np.abs(multiplier * step))) <= tolerance:
            converged = True
            break
    return FrozenEpisodeNotificationRankerV4(
        feature_names=EPISODE_NOTIFICATION_FEATURE_NAMES_V4,
        centers_by_montage=tuple(
            tuple(float(value) for value in row) for row in centers
        ),
        scales_by_montage=tuple(
            tuple(float(value) for value in row) for row in scales
        ),
        weights=tuple(float(value) for value in coefficients),
        bias=float(bias),
        l2=float(l2),
        iterations=int(iterations),
        converged=bool(converged),
        objective=float(current),
        training_rows=int(values.shape[0]),
        positive_rows=int(np.sum(truth == 1)),
    )


def causal_single_notification_pulses_v4(
    *,
    scores: np.ndarray,
    row_indices: np.ndarray,
    record_codes: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """Emit only the first causal threshold crossing in each candidate episode."""

    rows, records, episode_ids = _candidate_axis(row_indices, record_codes)
    values = _probabilities(scores, "episode notification scores")
    if (
        values.shape != rows.shape
        or not math.isfinite(threshold)
        or not 0.0 < threshold < 1.0
    ):
        raise ValueError("episode notification threshold inputs are invalid")
    output = np.zeros(rows.size, dtype=np.uint8)
    emitted_episode = -1
    for index in range(rows.size):
        episode = int(episode_ids[index])
        if episode != emitted_episode and float(values[index]) >= threshold:
            output[index] = 1
            emitted_episode = episode
    return _readonly(output)


def build_refractory_notification_intervals_v4(
    *,
    notification_pulses: np.ndarray,
    record_codes: np.ndarray,
    starts_seconds: np.ndarray,
    record_durations_seconds: Mapping[str, float] | None = None,
    refractory_seconds: float = 30.0,
    window_seconds: float = 1.0,
) -> tuple[Interval, ...]:
    """Apply availability-time 1 s/0 s merge/30 s refractory sparsely."""

    pulses = np.asarray(notification_pulses)
    records = np.asarray(record_codes)
    starts = np.asarray(starts_seconds)
    if (
        pulses.ndim != 1
        or pulses.size == 0
        or records.shape != pulses.shape
        or starts.shape != pulses.shape
        or records.dtype.kind not in "iu"
        or not np.isin(pulses, [0, 1]).all()
        or not np.isfinite(starts).all()
        or np.any(starts < 0.0)
        or not math.isfinite(refractory_seconds)
        or refractory_seconds < 0.0
        or not math.isfinite(window_seconds)
        or window_seconds <= 0.0
    ):
        raise ValueError("sparse notification interval inputs are invalid")
    boundaries = np.flatnonzero(records[1:] != records[:-1]) + 1
    record_starts = np.r_[0, boundaries]
    record_stops = np.r_[boundaries, records.size]
    sequence = records[record_starts]
    if np.unique(sequence).size != sequence.size:
        raise ValueError("notification records must be contiguous")
    durations = (
        None
        if record_durations_seconds is None
        else {
            str(key): float(value)
            for key, value in record_durations_seconds.items()
        }
    )
    if durations is not None and any(
        not math.isfinite(value) or value <= 0.0 for value in durations.values()
    ):
        raise ValueError("notification record durations must be finite and positive")
    result: list[Interval] = []
    for begin_raw, end_raw in zip(record_starts, record_stops):
        begin = int(begin_raw)
        end = int(end_raw)
        if np.any(np.diff(starts[begin:end]) <= 0.0):
            raise ValueError("notification starts must be strictly increasing per record")
        eligible = -math.inf
        code = str(int(records[begin]))
        if durations is not None and code not in durations:
            raise ValueError(f"notification record duration is missing: {code}")
        record_end = math.inf if durations is None else durations[code]
        for index_raw in np.flatnonzero(pulses[begin:end]) + begin:
            index = int(index_raw)
            # A one-second score is available at the end of its source window.
            # Match the dense complete-record postprocessor exactly and never
            # manufacture duration after the final record endpoint.
            start = float(starts[index]) + float(window_seconds)
            stop = min(start + float(window_seconds), record_end)
            if stop <= start:
                continue
            adjusted_start = max(start, eligible)
            if stop - adjusted_start + 1e-12 < window_seconds:
                continue
            interval = Interval(code, adjusted_start, stop)
            result.append(interval)
            eligible = interval.end_seconds + float(refractory_seconds)
    return tuple(sorted(result))


@dataclass(frozen=True)
class EpisodeNotificationGateV4:
    maximum_sensitivity_drop: float = 0.02
    maximum_duty_cycle: float = 0.10
    minimum_false_alarm_reduction: float = 0.20
    minimum_tcp_le_fpr_reduction: float = 0.30

    def __post_init__(self) -> None:
        values = (
            self.maximum_sensitivity_drop,
            self.maximum_duty_cycle,
            self.minimum_false_alarm_reduction,
            self.minimum_tcp_le_fpr_reduction,
        )
        if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in values):
            raise ValueError("episode notification gate values must be finite rates")


def _evaluate_gate(
    *,
    baseline_event_sensitivity: float,
    candidate_event_sensitivity: float,
    baseline_false_alarms_per_hour: float,
    candidate_false_alarms_per_hour: float,
    candidate_duty_cycle: float,
    baseline_tcp_le_negative_fpr: float,
    candidate_tcp_le_negative_fpr: float,
    gate: EpisodeNotificationGateV4,
) -> dict[str, object]:
    values = (
        baseline_event_sensitivity,
        candidate_event_sensitivity,
        baseline_false_alarms_per_hour,
        candidate_false_alarms_per_hour,
        candidate_duty_cycle,
        baseline_tcp_le_negative_fpr,
        candidate_tcp_le_negative_fpr,
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("episode notification gate metrics must be finite")
    if (
        not 0.0 <= baseline_event_sensitivity <= 1.0
        or not 0.0 <= candidate_event_sensitivity <= 1.0
        or not 0.0 <= candidate_duty_cycle <= 1.0
        or baseline_false_alarms_per_hour <= 0.0
        or candidate_false_alarms_per_hour < 0.0
        or not 0.0 < baseline_tcp_le_negative_fpr <= 1.0
        or not 0.0 <= candidate_tcp_le_negative_fpr <= 1.0
    ):
        raise ValueError("episode notification gate reference metrics are invalid")
    false_alarm_reduction = 1.0 - (
        candidate_false_alarms_per_hour / baseline_false_alarms_per_hour
    )
    tcp_le_reduction = 1.0 - (
        candidate_tcp_le_negative_fpr / baseline_tcp_le_negative_fpr
    )
    sensitivity_floor = baseline_event_sensitivity - gate.maximum_sensitivity_drop
    epsilon = 1e-12
    checks = {
        "event_sensitivity_noninferior": bool(
            candidate_event_sensitivity + epsilon >= sensitivity_floor
        ),
        "false_alarm_reduction_passed": bool(
            false_alarm_reduction + epsilon >= gate.minimum_false_alarm_reduction
        ),
        "duty_cycle_passed": bool(
            candidate_duty_cycle <= gate.maximum_duty_cycle + epsilon
        ),
        "tcp_le_fpr_reduction_passed": bool(
            tcp_le_reduction + epsilon >= gate.minimum_tcp_le_fpr_reduction
        ),
    }
    return {
        "schema_version": "convnext1d_episode_notification_gate_v4",
        **checks,
        "passed": bool(all(checks.values())),
        "sensitivity_floor": float(sensitivity_floor),
        "false_alarm_reduction": float(false_alarm_reduction),
        "tcp_le_fpr_reduction": float(tcp_le_reduction),
        "criteria": {
            "maximum_sensitivity_drop": gate.maximum_sensitivity_drop,
            "maximum_duty_cycle": gate.maximum_duty_cycle,
            "minimum_false_alarm_reduction": gate.minimum_false_alarm_reduction,
            "minimum_tcp_le_fpr_reduction": gate.minimum_tcp_le_fpr_reduction,
        },
    }


def evaluate_episode_notification_gate_v4(
    *,
    baseline_event_sensitivity: float,
    candidate_event_sensitivity: float,
    baseline_false_alarms_per_hour: float,
    candidate_false_alarms_per_hour: float,
    candidate_duty_cycle: float,
    baseline_tcp_le_negative_fpr: float,
    candidate_tcp_le_negative_fpr: float,
    gate: EpisodeNotificationGateV4 = EpisodeNotificationGateV4(),
) -> dict[str, object]:
    """Evaluate the frozen acceptance gate without selecting a threshold."""

    return _evaluate_gate(
        baseline_event_sensitivity=baseline_event_sensitivity,
        candidate_event_sensitivity=candidate_event_sensitivity,
        baseline_false_alarms_per_hour=baseline_false_alarms_per_hour,
        candidate_false_alarms_per_hour=candidate_false_alarms_per_hour,
        candidate_duty_cycle=candidate_duty_cycle,
        baseline_tcp_le_negative_fpr=baseline_tcp_le_negative_fpr,
        candidate_tcp_le_negative_fpr=candidate_tcp_le_negative_fpr,
        gate=gate,
    )


def select_source_notification_threshold_v4(
    metric_rows: Sequence[Mapping[str, float]],
    *,
    baseline_event_sensitivity: float,
    baseline_false_alarms_per_hour: float,
    baseline_tcp_le_negative_fpr: float,
    gate: EpisodeNotificationGateV4 = EpisodeNotificationGateV4(),
) -> dict[str, object]:
    """Freeze a threshold from source nested OOF metrics without target inputs."""

    if not metric_rows:
        raise ValueError("source notification metric grid is empty")
    normalized: list[dict[str, object]] = []
    thresholds: set[float] = set()
    for raw in metric_rows:
        row = {
            key: float(raw[key])
            for key in (
                "threshold",
                "event_sensitivity",
                "false_alarms_per_hour",
                "duty_cycle",
                "tcp_le_negative_fpr",
            )
        }
        if (
            not all(math.isfinite(value) for value in row.values())
            or not 0.0 < row["threshold"] < 1.0
            or row["threshold"] in thresholds
        ):
            raise ValueError("source notification metric grid is invalid")
        thresholds.add(row["threshold"])
        source_gate = _evaluate_gate(
            baseline_event_sensitivity=baseline_event_sensitivity,
            candidate_event_sensitivity=row["event_sensitivity"],
            baseline_false_alarms_per_hour=baseline_false_alarms_per_hour,
            candidate_false_alarms_per_hour=row["false_alarms_per_hour"],
            candidate_duty_cycle=row["duty_cycle"],
            baseline_tcp_le_negative_fpr=baseline_tcp_le_negative_fpr,
            candidate_tcp_le_negative_fpr=row["tcp_le_negative_fpr"],
            gate=gate,
        )
        normalized.append({**row, "gate": source_gate})
    passing = [row for row in normalized if bool(row["gate"]["passed"])]
    if passing:
        chosen = min(
            passing,
            key=lambda row: (
                float(row["false_alarms_per_hour"]),
                float(row["duty_cycle"]),
                -float(row["event_sensitivity"]),
                -float(row["threshold"]),
            ),
        )
        policy = "source_gate_min_fa_then_duty_then_sensitivity_v4"
    else:
        preserving = [
            row
            for row in normalized
            if bool(row["gate"]["event_sensitivity_noninferior"])
            and bool(row["gate"]["duty_cycle_passed"])
            and bool(row["gate"]["tcp_le_fpr_reduction_passed"])
        ]
        if preserving:
            chosen = min(
                preserving,
                key=lambda row: (
                    float(row["false_alarms_per_hour"]),
                    float(row["duty_cycle"]),
                    -float(row["event_sensitivity"]),
                    -float(row["threshold"]),
                ),
            )
            policy = "controlled_reject_min_fa_at_noninferior_sensitivity_v4"
        else:
            chosen = min(
                normalized,
                key=lambda row: (
                    -sum(
                        bool(row["gate"][name])
                        for name in (
                            "event_sensitivity_noninferior",
                            "false_alarm_reduction_passed",
                            "duty_cycle_passed",
                            "tcp_le_fpr_reduction_passed",
                        )
                    ),
                    -float(row["event_sensitivity"]),
                    float(row["false_alarms_per_hour"]),
                    float(row["duty_cycle"]),
                ),
            )
            policy = "controlled_reject_best_source_diagnostic_v4"
    return {
        "schema_version": "convnext1d_episode_notification_threshold_selection_v4",
        "threshold": float(chosen["threshold"]),
        "metrics": {
            key: float(chosen[key])
            for key in (
                "event_sensitivity",
                "false_alarms_per_hour",
                "duty_cycle",
                "tcp_le_negative_fpr",
            )
        },
        "gate": chosen["gate"],
        "source_gate_passed": bool(chosen["gate"]["passed"]),
        "selection_policy": policy,
        "threshold_frozen_from_source_nested_oof": True,
        "target_metrics_used_for_selection": False,
        "metric_rows": len(normalized),
    }
