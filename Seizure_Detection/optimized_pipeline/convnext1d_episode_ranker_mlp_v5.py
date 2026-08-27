"""Strictly causal episode-level MLP ranking for ConvNeXt candidates.

The module augments the frozen v4 candidate features with prefix-only episode
shape and prior-candidate burden.  It trains a tiny deterministic MLP with
episode-balanced BCE plus pairwise ranking loss.  No feature reads a future
candidate row or signal sample.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import numpy as np

from Seizure_Detection.optimized_pipeline.convnext1d_episode_notification_v4 import (
    EPISODE_NOTIFICATION_FEATURE_NAMES_V4,
)


EPISODE_MLP_EXTRA_FEATURE_NAMES_V5 = (
    "episode_probability_prefix_std",
    "episode_probability_current_minus_mean",
    "episode_probability_current_minus_max",
    "episode_probability_slope_from_first",
    "episode_fraction_above_005",
    "episode_fraction_above_010",
    "episode_fraction_above_020",
    "prior_episode_count_log1p",
    "gap_from_prior_episode_log1p",
    "prior_episode_peak_mean",
    "prior_episode_peak_max",
    "prior_episode_length_mean_log1p",
    "recent_episode_count_60s_log1p",
    "episode_peak_minus_prior_peak_mean",
)
EPISODE_MLP_FEATURE_NAMES_V5 = (
    *EPISODE_NOTIFICATION_FEATURE_NAMES_V4,
    *EPISODE_MLP_EXTRA_FEATURE_NAMES_V5,
)
_MONTAGE_FEATURE_INDICES = tuple(
    EPISODE_MLP_FEATURE_NAMES_V5.index(f"montage_{code}") for code in range(3)
)


def _readonly(value: np.ndarray) -> np.ndarray:
    value.flags.writeable = False
    return value


def _sigmoid(value: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(value), -80.0, 80.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _logit(value: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
    clipped = np.clip(np.asarray(value, dtype=np.float64), epsilon, 1.0 - epsilon)
    return np.log(clipped) - np.log1p(-clipped)


def _candidate_axis(
    row_indices: np.ndarray, record_codes: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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
    record_starts = np.r_[0, np.flatnonzero(records[1:] != records[:-1]) + 1]
    record_sequence = records[record_starts]
    if np.unique(record_sequence).size != record_sequence.size:
        raise ValueError("each candidate record must occupy one contiguous sequence")
    episode_start = np.r_[
        True,
        (records[1:] != records[:-1]) | (np.diff(rows) != 1),
    ]
    episode_ids = np.cumsum(episode_start, dtype=np.int64) - 1
    return rows, records, episode_ids, episode_start


@dataclass(frozen=True)
class CausalEpisodeMLPFeatureBatchV5:
    features: np.ndarray
    episode_ids: np.ndarray
    episode_start_mask: np.ndarray
    audit: Mapping[str, object]


def augment_causal_episode_features_v5(
    *,
    row_indices: np.ndarray,
    record_codes: np.ndarray,
    v4_features: np.ndarray,
    convnext_probabilities: np.ndarray,
) -> CausalEpisodeMLPFeatureBatchV5:
    """Append current-prefix and completed-prior-episode features to v4."""

    rows, records, episode_ids, episode_start = _candidate_axis(
        row_indices, record_codes
    )
    base = np.asarray(v4_features)
    probabilities = np.asarray(convnext_probabilities)
    if (
        base.shape != (rows.size, len(EPISODE_NOTIFICATION_FEATURE_NAMES_V4))
        or probabilities.shape != rows.shape
        or not np.isfinite(base).all()
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0.0) | (probabilities > 1.0))
    ):
        raise ValueError("v5 episode feature inputs are misaligned or nonfinite")
    logit_index = EPISODE_NOTIFICATION_FEATURE_NAMES_V4.index("convnext_logit")
    if not np.allclose(
        base[:, logit_index].astype(np.float64),
        _logit(probabilities),
        rtol=2e-5,
        atol=5e-5,
    ):
        raise ValueError("ConvNeXt probability and v4 logit are misaligned")

    extra = np.zeros(
        (rows.size, len(EPISODE_MLP_EXTRA_FEATURE_NAMES_V5)), dtype=np.float32
    )
    record_starts = np.r_[0, np.flatnonzero(records[1:] != records[:-1]) + 1]
    record_stops = np.r_[record_starts[1:], rows.size]
    maximum_prior_episodes = 0
    for record_start_raw, record_stop_raw in zip(record_starts, record_stops):
        record_start = int(record_start_raw)
        record_stop = int(record_stop_raw)
        local_episode_starts = np.r_[
            record_start,
            np.flatnonzero(np.diff(rows[record_start:record_stop]) != 1)
            + record_start
            + 1,
        ]
        local_episode_stops = np.r_[local_episode_starts[1:], record_stop]
        prior_peaks: list[float] = []
        prior_lengths: list[int] = []
        prior_starts: list[int] = []
        previous_end_row: int | None = None
        for start_raw, stop_raw in zip(local_episode_starts, local_episode_stops):
            start = int(start_raw)
            stop = int(stop_raw)
            local = probabilities[start:stop].astype(np.float64)
            count = stop - start
            denominator = np.arange(1, count + 1, dtype=np.float64)
            cumulative_sum = np.cumsum(local)
            cumulative_mean = cumulative_sum / denominator
            cumulative_square_mean = np.cumsum(local * local) / denominator
            cumulative_std = np.sqrt(
                np.maximum(cumulative_square_mean - cumulative_mean**2, 0.0)
            )
            cumulative_max = np.maximum.accumulate(local)
            elapsed = np.arange(count, dtype=np.float64)
            first = float(local[0])
            prior_count = len(prior_peaks)
            prior_peak_mean = float(np.mean(prior_peaks)) if prior_peaks else 0.0
            prior_peak_max = float(max(prior_peaks)) if prior_peaks else 0.0
            prior_length_mean = (
                float(np.mean(prior_lengths)) if prior_lengths else 0.0
            )
            start_row = int(rows[start])
            gap = (
                max(start_row - int(previous_end_row) - 1, 0)
                if previous_end_row is not None
                else 0
            )
            recent_count = sum(
                1 for prior_start in prior_starts if start_row - prior_start <= 60
            )

            extra[start:stop, 0] = cumulative_std
            extra[start:stop, 1] = local - cumulative_mean
            extra[start:stop, 2] = local - cumulative_max
            extra[start:stop, 3] = (local - first) / (elapsed + 1.0)
            extra[start:stop, 4] = np.cumsum(local >= 0.05) / denominator
            extra[start:stop, 5] = np.cumsum(local >= 0.10) / denominator
            extra[start:stop, 6] = np.cumsum(local >= 0.20) / denominator
            extra[start:stop, 7] = math.log1p(prior_count)
            extra[start:stop, 8] = math.log1p(gap)
            extra[start:stop, 9] = prior_peak_mean
            extra[start:stop, 10] = prior_peak_max
            extra[start:stop, 11] = math.log1p(prior_length_mean)
            extra[start:stop, 12] = math.log1p(recent_count)
            extra[start:stop, 13] = cumulative_max - prior_peak_mean

            prior_peaks.append(float(np.max(local)))
            prior_lengths.append(count)
            prior_starts.append(start_row)
            previous_end_row = int(rows[stop - 1])
            maximum_prior_episodes = max(maximum_prior_episodes, prior_count)

    features = np.concatenate(
        [base.astype(np.float32, copy=False), extra], axis=1
    ).astype(np.float32, copy=False)
    if not np.isfinite(features).all():
        raise RuntimeError("v5 causal episode features are nonfinite")
    return CausalEpisodeMLPFeatureBatchV5(
        features=_readonly(features),
        episode_ids=_readonly(episode_ids.astype(np.int64, copy=False)),
        episode_start_mask=_readonly(episode_start.astype(np.uint8)),
        audit={
            "schema_version": "convnext1d_causal_episode_mlp_feature_audit_v5",
            "candidate_rows": int(rows.size),
            "episodes": int(np.count_nonzero(episode_start)),
            "base_features": len(EPISODE_NOTIFICATION_FEATURE_NAMES_V4),
            "extra_features": len(EPISODE_MLP_EXTRA_FEATURE_NAMES_V5),
            "features": int(features.shape[1]),
            "feature_bytes": int(features.nbytes),
            "record_history_resets": int(record_starts.size),
            "maximum_prior_episodes_in_record": int(maximum_prior_episodes),
            "future_candidate_rows_read": 0,
            "future_signal_samples_read": 0,
            "strictly_causal_prefix_state": True,
        },
    )


@dataclass(frozen=True)
class EpisodeMLPSampleConfigV5:
    maximum_negative_episodes: int = 20_000
    hard_fraction: float = 0.65
    minimum_tcp_le_fraction: float = 0.15
    maximum_negative_per_patient: int = 250
    maximum_negative_per_record: int = 40
    minimum_fill_fraction: float = 0.85
    seed: int = 43

    def __post_init__(self) -> None:
        integers = (
            self.maximum_negative_episodes,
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
        ):
            raise ValueError("episode MLP sampling contract is invalid")


@dataclass(frozen=True)
class EpisodeMLPSamplePlanV5:
    selected_indices: np.ndarray
    selected_row_indices: np.ndarray
    sample_weights: np.ndarray
    pair_positive_indices: np.ndarray
    pair_negative_indices: np.ndarray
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


def build_episode_mlp_sample_plan_v5(
    *,
    row_indices: np.ndarray,
    labels: np.ndarray,
    patient_codes: np.ndarray,
    record_codes: np.ndarray,
    episode_ids: np.ndarray,
    convnext_probabilities: np.ndarray,
    montage_codes: np.ndarray,
    allowed_patient_codes: set[int] | frozenset[int],
    config: EpisodeMLPSampleConfigV5 = EpisodeMLPSampleConfigV5(),
) -> EpisodeMLPSamplePlanV5:
    """Select one deployable representative per positive or negative episode."""

    rows = np.asarray(row_indices)
    truth = np.asarray(labels)
    patients = np.asarray(patient_codes)
    records = np.asarray(record_codes)
    episodes = np.asarray(episode_ids)
    probabilities = np.asarray(convnext_probabilities)
    montage = np.asarray(montage_codes)
    vectors = (rows, truth, patients, records, episodes, probabilities, montage)
    if any(value.ndim != 1 or value.shape != rows.shape for value in vectors):
        raise ValueError("episode MLP sample columns must be aligned vectors")
    if (
        rows.size == 0
        or rows.dtype.kind not in "iu"
        or patients.dtype.kind not in "iu"
        or records.dtype.kind not in "iu"
        or montage.dtype.kind not in "iu"
        or np.any(np.diff(rows) <= 0)
        or not np.isin(truth, [0, 1]).all()
        or not np.isin(montage, [0, 1, 2]).all()
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0.0) | (probabilities > 1.0))
    ):
        raise ValueError("episode MLP sample identities or values are invalid")
    allowed = {int(value) for value in allowed_patient_codes}
    observed = {int(value) for value in np.unique(patients)}
    if not observed or not observed <= allowed:
        raise ValueError("episode rows contain a patient outside the allowed set")
    starts, stops = _episode_segments(episodes)
    positive_representatives: list[int] = []
    negative_representatives: list[int] = []
    for start_raw, stop_raw in zip(starts, stops):
        start = int(start_raw)
        stop = int(stop_raw)
        if (
            np.unique(patients[start:stop]).size != 1
            or np.unique(records[start:stop]).size != 1
            or np.unique(montage[start:stop]).size != 1
        ):
            raise ValueError("episode crosses a patient, record, or montage boundary")
        positive = np.flatnonzero(truth[start:stop] == 1)
        if positive.size:
            positive_representatives.append(start + int(positive[0]))
        else:
            local = probabilities[start:stop] + 0.15 * (montage[start:stop] == 1)
            order = np.lexsort((rows[start:stop], -local))
            negative_representatives.append(start + int(order[0]))
    positive = np.asarray(positive_representatives, dtype=np.int64)
    negative_pool = np.asarray(negative_representatives, dtype=np.int64)
    if positive.size == 0 or negative_pool.size == 0:
        raise ValueError("episode MLP training needs positive and negative episodes")

    target = min(config.maximum_negative_episodes, int(negative_pool.size))
    hard_target = int(math.ceil(target * config.hard_fraction))
    tcp_target = int(math.ceil(target * config.minimum_tcp_le_fraction))
    hard_score = probabilities[negative_pool] + 0.15 * (montage[negative_pool] == 1)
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

    def take(index: int, *, hard: bool) -> bool:
        nonlocal tcp_count
        patient = int(patients[index])
        record = int(records[index])
        if (
            index in selected
            or patient_counts.get(patient, 0) >= config.maximum_negative_per_patient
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
            take(index, hard=True)
        if tcp_count >= tcp_target:
            break
    for index_raw in hard_order:
        if len(hard_selected) >= hard_target:
            break
        take(int(index_raw), hard=True)
    for index_raw in background_order:
        if len(selected) >= target:
            break
        take(int(index_raw), hard=False)
    negative = np.asarray(sorted(selected), dtype=np.int64)
    minimum = int(math.ceil(target * config.minimum_fill_fraction))
    if negative.size < minimum:
        raise RuntimeError(
            "episode negative fill failed: "
            f"selected={negative.size}, required={minimum}"
        )
    tcp_fraction = float(np.mean(montage[negative] == 1))
    if tcp_fraction + 1e-12 < config.minimum_tcp_le_fraction:
        raise RuntimeError("episode TCP-LE quota is infeasible under frozen caps")

    selected_indices = np.sort(np.r_[positive, negative]).astype(np.int64)
    selected_truth = truth[selected_indices]
    weights = np.where(
        selected_truth == 1,
        0.5 / positive.size,
        0.5 / negative.size,
    )
    weights = (weights / np.mean(weights)).astype(np.float32)
    selected_position = {
        int(original): position for position, original in enumerate(selected_indices)
    }
    positive_positions = np.asarray(
        [selected_position[int(index)] for index in positive], dtype=np.int64
    )
    negative_positions = np.asarray(
        [selected_position[int(index)] for index in negative], dtype=np.int64
    )
    pair_positive: list[int] = []
    pair_negative: list[int] = []
    for code in range(3):
        local_positive = positive_positions[
            montage[selected_indices[positive_positions]] == code
        ]
        local_negative = negative_positions[
            montage[selected_indices[negative_positions]] == code
        ]
        if local_positive.size == 0:
            continue
        if local_negative.size == 0:
            local_negative = negative_positions
        negative_probability = probabilities[selected_indices[local_negative]]
        order = np.lexsort(
            (rows[selected_indices[local_negative]], negative_probability)
        )
        sorted_negative = local_negative[order]
        sorted_probability = negative_probability[order]
        for positive_position_raw in local_positive:
            positive_position = int(positive_position_raw)
            probability = float(probabilities[selected_indices[positive_position]])
            insertion = int(np.searchsorted(sorted_probability, probability))
            candidates = {
                max(0, min(insertion, sorted_negative.size - 1)),
                max(0, min(insertion - 1, sorted_negative.size - 1)),
            }
            best = min(
                candidates,
                key=lambda item: (
                    abs(float(sorted_probability[item]) - probability),
                    int(rows[selected_indices[sorted_negative[item]]]),
                ),
            )
            pair_positive.append(positive_position)
            pair_negative.append(int(sorted_negative[best]))
    pair_positive_array = np.asarray(pair_positive, dtype=np.int64)
    pair_negative_array = np.asarray(pair_negative, dtype=np.int64)
    if pair_positive_array.size != positive.size:
        raise RuntimeError("every positive episode must receive a hard ranking pair")
    return EpisodeMLPSamplePlanV5(
        selected_indices=_readonly(selected_indices),
        selected_row_indices=_readonly(rows[selected_indices].astype(np.int64, copy=True)),
        sample_weights=_readonly(weights),
        pair_positive_indices=_readonly(pair_positive_array),
        pair_negative_indices=_readonly(pair_negative_array),
        audit={
            "schema_version": "convnext1d_episode_mlp_sample_plan_v5",
            "candidate_rows": int(rows.size),
            "episodes": int(starts.size),
            "selected_rows": int(selected_indices.size),
            "selected_positive_episodes": int(positive.size),
            "selected_negative_episodes": int(negative.size),
            "selected_hard_negative_episodes": int(len(hard_selected)),
            "ranking_pairs": int(pair_positive_array.size),
            "selected_tcp_le_fraction": tcp_fraction,
            "maximum_negative_per_patient_observed": max(patient_counts.values()),
            "maximum_negative_per_record_observed": max(record_counts.values()),
            "seed": config.seed,
            "episode_equal_class_weighting": True,
        },
    )


@dataclass(frozen=True)
class EpisodeMLPTrainingConfigV5:
    hidden_units: int = 12
    maximum_iterations: int = 48
    learning_rate: float = 0.02
    l2: float = 2e-4
    pairwise_loss_weight: float = 0.45
    seed: int = 43

    def __post_init__(self) -> None:
        if (
            isinstance(self.hidden_units, bool)
            or not isinstance(self.hidden_units, int)
            or not 1 <= self.hidden_units <= 64
            or isinstance(self.maximum_iterations, bool)
            or not isinstance(self.maximum_iterations, int)
            or self.maximum_iterations <= 0
            or isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or self.seed < 0
            or not all(
                math.isfinite(value)
                for value in (
                    self.learning_rate,
                    self.l2,
                    self.pairwise_loss_weight,
                )
            )
            or self.learning_rate <= 0.0
            or self.l2 < 0.0
            or self.pairwise_loss_weight < 0.0
        ):
            raise ValueError("episode MLP training contract is invalid")


@dataclass(frozen=True)
class FrozenEpisodeMLPRankerV5:
    feature_names: tuple[str, ...]
    centers_by_montage: tuple[tuple[float, ...], ...]
    scales_by_montage: tuple[tuple[float, ...], ...]
    input_weights: tuple[tuple[float, ...], ...]
    hidden_bias: tuple[float, ...]
    output_weights: tuple[float, ...]
    output_bias: float
    hidden_units: int
    iterations: int
    learning_rate: float
    l2: float
    pairwise_loss_weight: float
    seed: int
    initial_objective: float
    final_objective: float
    training_rows: int
    positive_rows: int
    ranking_pairs: int

    @property
    def parameter_count(self) -> int:
        return (
            len(self.feature_names) * self.hidden_units
            + self.hidden_units
            + self.hidden_units
            + 1
        )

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
            or values.shape[1] != len(self.feature_names)
            or values.shape[0] == 0
            or montage.shape != (values.shape[0],)
            or not np.isfinite(values).all()
            or not np.isin(montage, [0, 1, 2]).all()
            or isinstance(chunk_rows, bool)
            or not isinstance(chunk_rows, int)
            or chunk_rows <= 0
        ):
            raise ValueError("episode MLP prediction inputs are invalid")
        centers = np.asarray(self.centers_by_montage, dtype=np.float32)
        scales = np.asarray(self.scales_by_montage, dtype=np.float32)
        input_weights = np.asarray(self.input_weights, dtype=np.float32)
        hidden_bias = np.asarray(self.hidden_bias, dtype=np.float32)
        output_weights = np.asarray(self.output_weights, dtype=np.float32)
        output = np.empty(values.shape[0], dtype=np.float32)
        for start in range(0, values.shape[0], chunk_rows):
            stop = min(start + chunk_rows, values.shape[0])
            local_montage = montage[start:stop].astype(np.int64)
            normalized = (
                values[start:stop].astype(np.float32) - centers[local_montage]
            ) / scales[local_montage]
            hidden = np.tanh(normalized @ input_weights + hidden_bias)
            output[start:stop] = _sigmoid(
                hidden @ output_weights + self.output_bias
            ).astype(np.float32)
        return _readonly(output)


def _fit_montage_scale(
    features: np.ndarray, montage: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    centers = np.zeros((3, features.shape[1]), dtype=np.float32)
    scales = np.ones_like(centers)
    continuous = np.ones(features.shape[1], dtype=bool)
    continuous[list(_MONTAGE_FEATURE_INDICES)] = False
    for code in range(3):
        local = features[montage == code].astype(np.float32)
        if local.shape[0] < 16:
            raise ValueError("each montage needs at least 16 episode MLP rows")
        center = np.median(local[:, continuous], axis=0)
        scale = np.median(np.abs(local[:, continuous] - center), axis=0) * 1.4826
        standard = np.std(local[:, continuous], axis=0)
        scale = np.where(scale < 1e-5, standard, scale)
        scale = np.maximum(scale, 1e-5)
        centers[code, continuous] = center
        scales[code, continuous] = scale
    return centers, scales


def fit_episode_mlp_ranker_v5(
    features: np.ndarray,
    labels: np.ndarray,
    montage_codes: np.ndarray,
    sample_weights: np.ndarray,
    pair_positive_indices: np.ndarray,
    pair_negative_indices: np.ndarray,
    *,
    hidden_units: int = 12,
    maximum_iterations: int = 48,
    learning_rate: float = 0.02,
    l2: float = 2e-4,
    pairwise_loss_weight: float = 0.45,
    seed: int = 43,
) -> FrozenEpisodeMLPRankerV5:
    config = EpisodeMLPTrainingConfigV5(
        hidden_units=hidden_units,
        maximum_iterations=maximum_iterations,
        learning_rate=learning_rate,
        l2=l2,
        pairwise_loss_weight=pairwise_loss_weight,
        seed=seed,
    )
    values = np.asarray(features)
    truth = np.asarray(labels)
    montage = np.asarray(montage_codes)
    importance = np.asarray(sample_weights)
    pair_positive = np.asarray(pair_positive_indices)
    pair_negative = np.asarray(pair_negative_indices)
    if (
        values.ndim != 2
        or values.shape[1] != len(EPISODE_MLP_FEATURE_NAMES_V5)
        or values.shape[0] == 0
        or truth.shape != (values.shape[0],)
        or montage.shape != truth.shape
        or importance.shape != truth.shape
        or pair_positive.ndim != 1
        or pair_negative.shape != pair_positive.shape
        or pair_positive.size == 0
        or pair_positive.dtype.kind not in "iu"
        or pair_negative.dtype.kind not in "iu"
        or not np.isfinite(values).all()
        or not np.isin(truth, [0, 1]).all()
        or np.unique(truth).size != 2
        or not np.isin(montage, [0, 1, 2]).all()
        or not np.isfinite(importance).all()
        or np.any(importance <= 0.0)
        or np.any(pair_positive >= values.shape[0])
        or np.any(pair_negative >= values.shape[0])
        or np.any(truth[pair_positive] != 1)
        or np.any(truth[pair_negative] != 0)
    ):
        raise ValueError("episode MLP training inputs are invalid")
    centers, scales = _fit_montage_scale(values, montage)
    normalized = (
        values.astype(np.float32) - centers[montage.astype(np.int64)]
    ) / scales[montage.astype(np.int64)]
    y = truth.astype(np.float32)
    sample_weight = importance.astype(np.float32)
    sample_weight /= np.sum(sample_weight)
    generator = np.random.default_rng(config.seed)
    input_weights = generator.normal(
        0.0,
        math.sqrt(2.0 / (normalized.shape[1] + config.hidden_units)),
        size=(normalized.shape[1], config.hidden_units),
    ).astype(np.float32)
    hidden_bias = np.zeros(config.hidden_units, dtype=np.float32)
    output_weights = generator.normal(
        0.0,
        math.sqrt(1.0 / config.hidden_units),
        size=config.hidden_units,
    ).astype(np.float32)
    prevalence = float(np.dot(sample_weight, y))
    prevalence = min(max(prevalence, 1e-5), 1.0 - 1e-5)
    output_bias = np.float32(math.log(prevalence) - math.log1p(-prevalence))

    parameters = [input_weights, hidden_bias, output_weights]
    first_moment = [np.zeros_like(value) for value in parameters]
    second_moment = [np.zeros_like(value) for value in parameters]
    bias_first = np.float32(0.0)
    bias_second = np.float32(0.0)
    beta1 = 0.9
    beta2 = 0.999
    epsilon = 1e-8

    def forward() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        hidden = np.tanh(normalized @ input_weights + hidden_bias)
        score = hidden @ output_weights + output_bias
        probability = _sigmoid(score).astype(np.float32)
        return hidden, score, probability

    def objective(score: np.ndarray) -> float:
        bce = float(
            np.sum(sample_weight * (np.logaddexp(0.0, score) - y * score))
        )
        difference = score[pair_positive] - score[pair_negative]
        pairwise = float(np.mean(np.logaddexp(0.0, -difference)))
        penalty = 0.5 * config.l2 * (
            float(np.sum(input_weights * input_weights))
            + float(np.sum(output_weights * output_weights))
        )
        return bce + config.pairwise_loss_weight * pairwise + penalty

    _, initial_score, _ = forward()
    initial_objective = objective(initial_score)
    best_objective = initial_objective
    best = (
        input_weights.copy(),
        hidden_bias.copy(),
        output_weights.copy(),
        np.float32(output_bias),
    )
    for iteration in range(1, config.maximum_iterations + 1):
        hidden, score, probability = forward()
        gradient_score = sample_weight * (probability - y)
        difference = score[pair_positive] - score[pair_negative]
        pair_gradient = -_sigmoid(-difference).astype(np.float32)
        pair_gradient *= np.float32(
            config.pairwise_loss_weight / pair_positive.size
        )
        np.add.at(gradient_score, pair_positive, pair_gradient)
        np.add.at(gradient_score, pair_negative, -pair_gradient)
        gradient_output = hidden.T @ gradient_score + config.l2 * output_weights
        gradient_output_bias = np.float32(np.sum(gradient_score))
        gradient_hidden = gradient_score[:, None] * output_weights[None, :]
        gradient_hidden *= 1.0 - hidden * hidden
        gradient_input = normalized.T @ gradient_hidden + config.l2 * input_weights
        gradient_hidden_bias = np.sum(gradient_hidden, axis=0)
        gradients = [gradient_input, gradient_hidden_bias, gradient_output]
        correction_first = 1.0 - beta1**iteration
        correction_second = 1.0 - beta2**iteration
        for parameter, first, second, gradient in zip(
            parameters, first_moment, second_moment, gradients
        ):
            first *= beta1
            first += (1.0 - beta1) * gradient
            second *= beta2
            second += (1.0 - beta2) * gradient * gradient
            parameter -= config.learning_rate * (first / correction_first) / (
                np.sqrt(second / correction_second) + epsilon
            )
        bias_first = np.float32(
            beta1 * bias_first + (1.0 - beta1) * gradient_output_bias
        )
        bias_second = np.float32(
            beta2 * bias_second
            + (1.0 - beta2) * gradient_output_bias * gradient_output_bias
        )
        output_bias -= np.float32(
            config.learning_rate
            * (bias_first / correction_first)
            / (math.sqrt(float(bias_second / correction_second)) + epsilon)
        )
        _, candidate_score, _ = forward()
        candidate_objective = objective(candidate_score)
        if not math.isfinite(candidate_objective):
            raise RuntimeError("episode MLP training diverged")
        if candidate_objective < best_objective:
            best_objective = candidate_objective
            best = (
                input_weights.copy(),
                hidden_bias.copy(),
                output_weights.copy(),
                np.float32(output_bias),
            )
    input_weights[:], hidden_bias[:], output_weights[:], output_bias = best
    return FrozenEpisodeMLPRankerV5(
        feature_names=EPISODE_MLP_FEATURE_NAMES_V5,
        centers_by_montage=tuple(
            tuple(float(value) for value in row) for row in centers
        ),
        scales_by_montage=tuple(
            tuple(float(value) for value in row) for row in scales
        ),
        input_weights=tuple(
            tuple(float(value) for value in row) for row in input_weights
        ),
        hidden_bias=tuple(float(value) for value in hidden_bias),
        output_weights=tuple(float(value) for value in output_weights),
        output_bias=float(output_bias),
        hidden_units=config.hidden_units,
        iterations=config.maximum_iterations,
        learning_rate=config.learning_rate,
        l2=config.l2,
        pairwise_loss_weight=config.pairwise_loss_weight,
        seed=config.seed,
        initial_objective=float(initial_objective),
        final_objective=float(best_objective),
        training_rows=int(values.shape[0]),
        positive_rows=int(np.count_nonzero(truth == 1)),
        ranking_pairs=int(pair_positive.size),
    )
