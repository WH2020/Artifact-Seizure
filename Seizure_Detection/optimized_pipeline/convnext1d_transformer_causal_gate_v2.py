"""Lightweight causal score gate for independent ConvNeXt/Transformer OOF branches.

The gate consumes only current and record-local historical branch probabilities.
It contains no XGBoost, TCN, waveform, future-sample, or candidate-gate dependency.
The module is intentionally score-domain only so a cheap one-fold proxy can
reject an unhelpful fusion route before any expensive waveform retraining.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import numpy as np


CAUSAL_GATE_FEATURE_NAMES_V2 = (
    "convnext_logit",
    "transformer_logit",
    "minimum_logit",
    "maximum_logit",
    "transformer_minus_convnext_logit",
    "absolute_logit_disagreement",
    "convnext_trailing_3s_mean",
    "transformer_trailing_3s_mean",
    "convnext_trailing_5s_mean",
    "transformer_trailing_5s_mean",
    "convnext_past_60s_robust_z",
    "transformer_past_60s_robust_z",
    "agreement_trailing_3s_mean",
    "transformer_minus_convnext_trailing_3s_mean",
    "record_history_fraction_60s",
)


def _readonly(value: np.ndarray) -> np.ndarray:
    value.flags.writeable = False
    return value


def _probability_vector(value: np.ndarray, label: str) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{label} must be a nonempty vector")
    if not np.isfinite(array).all():
        raise ValueError(f"{label} probabilities must be finite")
    if np.any((array < 0.0) | (array > 1.0)):
        raise ValueError(f"{label} probabilities must be in [0, 1]")
    return array


def _logit(value: np.ndarray, epsilon: float) -> np.ndarray:
    clipped = np.clip(np.asarray(value, dtype=np.float64), epsilon, 1.0 - epsilon)
    return np.log(clipped) - np.log1p(-clipped)


def build_confirmation_scores_v2(
    gate_probabilities: np.ndarray, candidate_decisions: np.ndarray
) -> np.ndarray:
    """Mask gate scores so the confirmer can only remove candidate alarms."""

    probabilities = _probability_vector(gate_probabilities, "gate")
    candidates = np.asarray(candidate_decisions)
    if (
        candidates.shape != probabilities.shape
        or candidates.dtype.kind not in "bui"
        or not np.isin(candidates, [0, 1]).all()
    ):
        raise ValueError("candidate_decisions must be an aligned binary vector")
    scores = np.where(
        candidates.astype(bool, copy=False), probabilities, 0.0
    ).astype(np.float32, copy=False)
    if np.any(scores[~candidates.astype(bool, copy=False)] != 0.0):
        raise RuntimeError("confirmation masking created a non-candidate score")
    return _readonly(scores)


@dataclass(frozen=True)
class RobustScoreScaleV2:
    center: tuple[float, float]
    scale: tuple[float, float]
    epsilon: float = 1e-5

    def __post_init__(self) -> None:
        values = np.asarray([*self.center, *self.scale, self.epsilon], dtype=np.float64)
        if (
            not np.isfinite(values).all()
            or any(value <= 0.0 for value in self.scale)
            or not 0.0 < self.epsilon < 0.5
        ):
            raise ValueError("robust score scale is invalid")


@dataclass(frozen=True)
class CausalGateFeatureConfigV2:
    trailing_seconds: tuple[int, int] = (3, 5)
    normalization_history_seconds: int = 60
    minimum_normalization_history_seconds: int = 5
    clip_z: float = 6.0

    def __post_init__(self) -> None:
        if tuple(self.trailing_seconds) != (3, 5):
            raise ValueError("trailing_seconds must remain the frozen (3, 5) contract")
        if (
            isinstance(self.normalization_history_seconds, bool)
            or self.normalization_history_seconds != 60
            or isinstance(self.minimum_normalization_history_seconds, bool)
            or not 1
            <= self.minimum_normalization_history_seconds
            <= self.normalization_history_seconds
            or not math.isfinite(self.clip_z)
            or self.clip_z <= 0.0
        ):
            raise ValueError("causal normalization settings are invalid")


def fit_global_robust_score_scale_v2(
    convnext_probabilities: np.ndarray,
    transformer_probabilities: np.ndarray,
    *,
    training_mask: np.ndarray | None = None,
    maximum_samples: int = 200_000,
    epsilon: float = 1e-5,
) -> RobustScoreScaleV2:
    """Fit a deterministic global fallback scale from explicit training rows only."""

    convnext = _probability_vector(convnext_probabilities, "ConvNeXt")
    transformer = _probability_vector(transformer_probabilities, "Transformer")
    if transformer.shape != convnext.shape:
        raise ValueError("branch probability axes must align")
    if (
        isinstance(maximum_samples, bool)
        or not isinstance(maximum_samples, int)
        or maximum_samples < 16
        or not math.isfinite(epsilon)
        or not 0.0 < epsilon < 0.5
    ):
        raise ValueError("robust scale sampling settings are invalid")
    if training_mask is None:
        mask = np.ones(convnext.size, dtype=bool)
    else:
        mask = np.asarray(training_mask)
        if mask.shape != convnext.shape or mask.dtype.kind != "b":
            raise ValueError("training_mask must be a branch-aligned boolean vector")
    indices = np.flatnonzero(mask)
    if indices.size == 0:
        raise ValueError("robust scale training rows must not be empty")
    if indices.size > maximum_samples:
        positions = (
            np.arange(maximum_samples, dtype=np.int64) * indices.size
        ) // maximum_samples
        indices = indices[positions]
    centers: list[float] = []
    scales: list[float] = []
    for values in (convnext, transformer):
        logits = _logit(values[indices], epsilon)
        center = float(np.median(logits))
        mad = float(np.median(np.abs(logits - center))) * 1.4826
        if not math.isfinite(mad) or mad < 0.05:
            mad = float(np.std(logits))
        centers.append(center)
        scales.append(max(mad, 0.05))
    return RobustScoreScaleV2(
        center=(centers[0], centers[1]),
        scale=(scales[0], scales[1]),
        epsilon=float(epsilon),
    )


def _record_segments(record_codes: np.ndarray) -> list[tuple[int, int]]:
    codes = np.asarray(record_codes)
    if codes.ndim != 1 or codes.size == 0 or codes.dtype.kind not in "iu":
        raise ValueError("record_codes must be a nonempty integer vector")
    boundaries = np.flatnonzero(codes[1:] != codes[:-1]) + 1
    starts = np.r_[0, boundaries]
    stops = np.r_[boundaries, codes.size]
    segment_codes = codes[starts]
    if np.unique(segment_codes).size != segment_codes.size:
        raise ValueError("each record must occupy one contiguous sequence")
    return [(int(start), int(stop)) for start, stop in zip(starts, stops)]


def _trailing_mean(
    values: np.ndarray, segments: list[tuple[int, int]], window: int
) -> np.ndarray:
    result = np.empty(values.size, dtype=np.float64)
    for start, stop in segments:
        local = np.asarray(values[start:stop], dtype=np.float64)
        cumulative = np.r_[0.0, np.cumsum(local, dtype=np.float64)]
        endpoint = np.arange(1, local.size + 1, dtype=np.int64)
        left = np.maximum(0, endpoint - int(window))
        result[start:stop] = (cumulative[endpoint] - cumulative[left]) / (
            endpoint - left
        )
    return result


def _past_robust_z(
    logits: np.ndarray,
    segments: list[tuple[int, int]],
    *,
    center: float,
    scale: float,
    history: int,
    minimum_history: int,
    clip_z: float,
) -> np.ndarray:
    clipped = np.clip(logits, center - clip_z * scale, center + clip_z * scale)
    result = np.empty(logits.size, dtype=np.float64)
    for start, stop in segments:
        local = np.asarray(clipped[start:stop], dtype=np.float64)
        cumulative = np.r_[0.0, np.cumsum(local, dtype=np.float64)]
        cumulative_sq = np.r_[0.0, np.cumsum(local * local, dtype=np.float64)]
        index = np.arange(local.size, dtype=np.int64)
        left = np.maximum(0, index - int(history))
        count = index - left
        use_local = count >= int(minimum_history)
        denominator = np.maximum(count, 1)
        mean = (cumulative[index] - cumulative[left]) / denominator
        second = (cumulative_sq[index] - cumulative_sq[left]) / denominator
        variance = np.maximum(second - mean * mean, 0.0)
        local_scale = np.sqrt(variance)
        mean = np.where(use_local, mean, center)
        local_scale = np.where(use_local, local_scale, scale)
        local_scale = np.maximum(local_scale, max(0.05, scale * 0.25))
        result[start:stop] = np.clip(
            (logits[start:stop] - mean) / local_scale, -clip_z, clip_z
        )
    return result


def build_causal_gate_features_v2(
    convnext_probabilities: np.ndarray,
    transformer_probabilities: np.ndarray,
    record_codes: np.ndarray,
    scale: RobustScoreScaleV2,
    *,
    config: CausalGateFeatureConfigV2 = CausalGateFeatureConfigV2(),
) -> np.ndarray:
    """Build current/past-only features with an unconditional record reset."""

    convnext = _probability_vector(convnext_probabilities, "ConvNeXt")
    transformer = _probability_vector(transformer_probabilities, "Transformer")
    codes = np.asarray(record_codes)
    if transformer.shape != convnext.shape or codes.shape != convnext.shape:
        raise ValueError("branch probabilities and record codes must align")
    segments = _record_segments(codes)
    conv_logit = _logit(convnext, scale.epsilon)
    transformer_logit = _logit(transformer, scale.epsilon)
    conv_3 = _trailing_mean(convnext, segments, config.trailing_seconds[0])
    transformer_3 = _trailing_mean(
        transformer, segments, config.trailing_seconds[0]
    )
    conv_5 = _trailing_mean(convnext, segments, config.trailing_seconds[1])
    transformer_5 = _trailing_mean(
        transformer, segments, config.trailing_seconds[1]
    )
    conv_z = _past_robust_z(
        conv_logit,
        segments,
        center=scale.center[0],
        scale=scale.scale[0],
        history=config.normalization_history_seconds,
        minimum_history=config.minimum_normalization_history_seconds,
        clip_z=config.clip_z,
    )
    transformer_z = _past_robust_z(
        transformer_logit,
        segments,
        center=scale.center[1],
        scale=scale.scale[1],
        history=config.normalization_history_seconds,
        minimum_history=config.minimum_normalization_history_seconds,
        clip_z=config.clip_z,
    )
    history_fraction = np.empty(convnext.size, dtype=np.float64)
    for start, stop in segments:
        history_fraction[start:stop] = np.minimum(
            np.arange(stop - start, dtype=np.float64)
            / config.normalization_history_seconds,
            1.0,
        )
    features = np.column_stack(
        (
            conv_logit,
            transformer_logit,
            np.minimum(conv_logit, transformer_logit),
            np.maximum(conv_logit, transformer_logit),
            transformer_logit - conv_logit,
            np.abs(transformer_logit - conv_logit),
            conv_3,
            transformer_3,
            conv_5,
            transformer_5,
            conv_z,
            transformer_z,
            np.minimum(conv_3, transformer_3),
            transformer_3 - conv_3,
            history_fraction,
        )
    ).astype(np.float32, copy=False)
    if features.shape[1] != len(CAUSAL_GATE_FEATURE_NAMES_V2):
        raise RuntimeError("causal gate feature schema drift")
    if not np.isfinite(features).all():
        raise RuntimeError("causal gate feature construction became non-finite")
    return _readonly(features)


@dataclass(frozen=True)
class HardNegativeGateSampleConfigV2:
    maximum_negative_rows: int = 80_000
    hard_fraction: float = 0.60
    minimum_tcp_le_fraction: float = 0.22
    minimum_transformer_only_fraction: float = 0.35
    maximum_negative_per_patient: int = 600
    maximum_negative_per_record: int = 100
    minimum_fill_fraction: float = 0.90
    hard_negative_multiplier: float = 1.5
    seed: int = 43

    def __post_init__(self) -> None:
        integer_values = (
            self.maximum_negative_rows,
            self.maximum_negative_per_patient,
            self.maximum_negative_per_record,
            self.seed,
        )
        if any(isinstance(value, bool) or not isinstance(value, int) for value in integer_values):
            raise ValueError("hard-negative integer settings must be integers")
        if min(integer_values[:3]) <= 0 or self.seed < 0:
            raise ValueError("hard-negative counts and seed are invalid")
        fractions = (
            self.hard_fraction,
            self.minimum_tcp_le_fraction,
            self.minimum_transformer_only_fraction,
            self.minimum_fill_fraction,
        )
        if (
            not np.isfinite(fractions).all()
            or not 0.0 < self.hard_fraction <= 1.0
            or not 0.0 <= self.minimum_tcp_le_fraction <= 1.0
            or not 0.0 <= self.minimum_transformer_only_fraction <= 1.0
            or not 0.0 < self.minimum_fill_fraction <= 1.0
            or not math.isfinite(self.hard_negative_multiplier)
            or self.hard_negative_multiplier < 1.0
        ):
            raise ValueError("hard-negative fractions or multiplier are invalid")


@dataclass(frozen=True)
class HardNegativeGateSamplePlanV2:
    selected_indices: np.ndarray
    selected_row_indices: np.ndarray
    sample_weights: np.ndarray
    sample_strata: np.ndarray
    audit: Mapping[str, object]


def _mixed_uint64_rank(rows: np.ndarray, seed: int) -> np.ndarray:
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


def build_stratified_hard_negative_plan_v2(
    *,
    row_indices: np.ndarray,
    labels: np.ndarray,
    patient_codes: np.ndarray,
    record_codes: np.ndarray,
    convnext_probabilities: np.ndarray,
    transformer_probabilities: np.ndarray,
    montage_le_mask: np.ndarray,
    training_mask: np.ndarray,
    allowed_patient_codes: set[int] | frozenset[int],
    config: HardNegativeGateSampleConfigV2 = HardNegativeGateSampleConfigV2(),
) -> HardNegativeGateSamplePlanV2:
    """Select patient/record-capped hard and background negatives deterministically."""

    rows = np.asarray(row_indices)
    truth = np.asarray(labels)
    patients = np.asarray(patient_codes)
    records = np.asarray(record_codes)
    montage_le = np.asarray(montage_le_mask)
    training = np.asarray(training_mask)
    convnext = _probability_vector(convnext_probabilities, "ConvNeXt")
    transformer = _probability_vector(transformer_probabilities, "Transformer")
    vectors = (rows, truth, patients, records, montage_le, training)
    if any(value.ndim != 1 or value.shape != convnext.shape for value in vectors):
        raise ValueError("hard-negative timeline columns must be aligned vectors")
    if (
        rows.dtype.kind not in "iu"
        or patients.dtype.kind not in "iu"
        or records.dtype.kind not in "iu"
        or montage_le.dtype.kind != "b"
        or training.dtype.kind != "b"
        or not np.isin(truth, [0, 1]).all()
        or np.unique(rows).size != rows.size
    ):
        raise ValueError("hard-negative timeline identity, labels, or masks are invalid")
    allowed = {int(value) for value in allowed_patient_codes}
    training_patients = {int(value) for value in np.unique(patients[training])}
    if not training_patients or not training_patients <= allowed:
        raise ValueError("training rows contain a patient outside the allowed patient set")
    if np.any(training & ~np.isin(patients, sorted(allowed))):
        raise ValueError("training mask contains an unallowed patient")
    positive = np.flatnonzero(training & (truth == 1))
    negative = np.flatnonzero(training & (truth == 0))
    if positive.size == 0 or negative.size == 0:
        raise ValueError("gate training requires both positive and negative rows")
    negative_target = min(config.maximum_negative_rows, int(negative.size))
    hard_target = min(
        negative_target, int(math.ceil(negative_target * config.hard_fraction))
    )
    tcp_quota = int(math.ceil(negative_target * config.minimum_tcp_le_fraction))
    transformer_quota = int(
        math.ceil(negative_target * config.minimum_transformer_only_fraction)
    )
    transformer_dominant = transformer > convnext
    hard_score = (
        np.maximum(convnext[negative], transformer[negative]).astype(np.float64)
        + 0.25
        * np.maximum(
            transformer[negative].astype(np.float64)
            - convnext[negative].astype(np.float64),
            0.0,
        )
        + 0.15 * montage_le[negative].astype(np.float64)
    )
    hard_order = negative[
        np.lexsort((rows[negative].astype(np.int64), -hard_score))
    ]
    background_rank = _mixed_uint64_rank(rows[negative], config.seed)
    background_order = negative[np.argsort(background_rank, kind="stable")]

    selected: set[int] = set()
    hard_selected: set[int] = set()
    patient_counts: dict[int, int] = {}
    record_counts: dict[int, int] = {}
    tcp_count = 0
    transformer_count = 0

    def can_take(index: int) -> bool:
        patient = int(patients[index])
        record = int(records[index])
        return (
            index not in selected
            and patient_counts.get(patient, 0)
            < config.maximum_negative_per_patient
            and record_counts.get(record, 0) < config.maximum_negative_per_record
        )

    def take(index: int, *, hard: bool) -> None:
        nonlocal tcp_count, transformer_count
        selected.add(index)
        if hard:
            hard_selected.add(index)
        patient = int(patients[index])
        record = int(records[index])
        patient_counts[patient] = patient_counts.get(patient, 0) + 1
        record_counts[record] = record_counts.get(record, 0) + 1
        tcp_count += int(bool(montage_le[index]))
        transformer_count += int(bool(transformer_dominant[index]))

    def fill(
        order: np.ndarray,
        predicate,
        stop_predicate,
        *,
        hard: bool,
    ) -> None:
        if stop_predicate():
            return
        for raw in order:
            index = int(raw)
            if predicate(index) and can_take(index):
                take(index, hard=hard)
                if stop_predicate():
                    return

    fill(
        hard_order,
        lambda index: bool(montage_le[index] and transformer_dominant[index]),
        lambda: tcp_count >= tcp_quota and transformer_count >= transformer_quota,
        hard=True,
    )
    fill(
        hard_order,
        lambda index: bool(transformer_dominant[index]),
        lambda: transformer_count >= transformer_quota,
        hard=True,
    )
    fill(
        hard_order,
        lambda index: bool(montage_le[index]),
        lambda: tcp_count >= tcp_quota,
        hard=True,
    )
    fill(
        hard_order,
        lambda _index: True,
        lambda: len(selected) >= hard_target,
        hard=True,
    )
    fill(
        background_order,
        lambda _index: True,
        lambda: len(selected) >= negative_target,
        hard=False,
    )
    selected_negative = np.asarray(sorted(selected), dtype=np.int64)
    minimum_rows = int(math.ceil(negative_target * config.minimum_fill_fraction))
    if selected_negative.size < minimum_rows:
        raise RuntimeError(
            "hard-negative plan could not satisfy its minimum fill: "
            f"selected={selected_negative.size}, required={minimum_rows}, "
            f"target={negative_target}"
        )
    tcp_fraction = float(np.mean(montage_le[selected_negative]))
    transformer_fraction = float(
        np.mean(transformer_dominant[selected_negative])
    )
    if (
        tcp_fraction + 1e-12 < config.minimum_tcp_le_fraction
        or transformer_fraction + 1e-12
        < config.minimum_transformer_only_fraction
    ):
        raise RuntimeError(
            "hard-negative plan could not satisfy a frozen stratum quota: "
            f"tcp_le={tcp_fraction:.9f}/"
            f"{config.minimum_tcp_le_fraction:.9f}, "
            f"transformer_dominant={transformer_fraction:.9f}/"
            f"{config.minimum_transformer_only_fraction:.9f}, "
            f"selected={selected_negative.size}"
        )
    selected_indices = np.sort(np.r_[positive, selected_negative]).astype(
        np.int64, copy=False
    )
    strata_by_index = {index: 1 for index in hard_selected}
    strata = np.asarray(
        [2 if truth[index] == 1 else strata_by_index.get(int(index), 0) for index in selected_indices],
        dtype=np.uint8,
    )
    sample_truth = truth[selected_indices]
    negative_multiplier = np.where(
        strata[sample_truth == 0] == 1,
        config.hard_negative_multiplier,
        1.0,
    ).astype(np.float64)
    weights = np.empty(selected_indices.size, dtype=np.float64)
    weights[sample_truth == 1] = positive.size / max(int(np.sum(sample_truth == 1)), 1)
    weights[sample_truth == 0] = (
        negative.size * negative_multiplier / float(np.sum(negative_multiplier))
    )
    weights /= float(np.mean(weights))
    weights_f32 = weights.astype(np.float32)
    if not np.isfinite(weights_f32).all() or np.any(weights_f32 <= 0.0):
        raise RuntimeError("hard-negative sample weights became invalid")
    audit = {
        "schema_version": "cnn_transformer_causal_gate_sample_plan_v2",
        "training_rows": int(np.count_nonzero(training)),
        "training_patients": len(training_patients),
        "training_positive_rows": int(positive.size),
        "training_negative_rows": int(negative.size),
        "selected_rows": int(selected_indices.size),
        "selected_positive_rows": int(positive.size),
        "selected_negative_rows": int(selected_negative.size),
        "selected_hard_negative_rows": len(hard_selected),
        "selected_background_negative_rows": int(
            selected_negative.size - len(hard_selected)
        ),
        "selected_tcp_le_negative_fraction": tcp_fraction,
        "selected_transformer_dominant_negative_fraction": transformer_fraction,
        "maximum_negative_per_patient_observed": max(patient_counts.values(), default=0),
        "maximum_negative_per_record_observed": max(record_counts.values(), default=0),
        "sampled_positive_prevalence": float(np.mean(sample_truth == 1)),
        "timeline_positive_prevalence": float(positive.size / (positive.size + negative.size)),
        "class_mass_preserved_before_mean_normalization": True,
        "target_or_disallowed_patients_selected": 0,
        "seed": config.seed,
    }
    return HardNegativeGateSamplePlanV2(
        selected_indices=_readonly(selected_indices),
        selected_row_indices=_readonly(rows[selected_indices].astype(np.int64, copy=True)),
        sample_weights=_readonly(weights_f32),
        sample_strata=_readonly(strata),
        audit=audit,
    )


def _sigmoid(value: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(value, dtype=np.float64), -80.0, 80.0)
    return 1.0 / (1.0 + np.exp(-clipped))


@dataclass(frozen=True)
class FrozenLinearCausalGateV2:
    feature_names: tuple[str, ...]
    feature_mean: tuple[float, ...]
    feature_scale: tuple[float, ...]
    weights: tuple[float, ...]
    bias: float
    l2: float
    iterations: int
    converged: bool
    training_rows: int
    positive_rows: int
    objective: float

    @property
    def parameter_count(self) -> int:
        return len(self.weights) + 1

    def predict_proba(
        self, features: np.ndarray, *, chunk_rows: int = 131_072
    ) -> np.ndarray:
        values = np.asarray(features)
        if (
            values.ndim != 2
            or values.shape[1] != len(self.weights)
            or values.size == 0
            or not np.isfinite(values).all()
            or isinstance(chunk_rows, bool)
            or not isinstance(chunk_rows, int)
            or chunk_rows <= 0
        ):
            raise ValueError("gate prediction features or chunk size are invalid")
        mean = np.asarray(self.feature_mean, dtype=np.float64)
        scale = np.asarray(self.feature_scale, dtype=np.float64)
        weights = np.asarray(self.weights, dtype=np.float64)
        output = np.empty(values.shape[0], dtype=np.float32)
        for start in range(0, values.shape[0], chunk_rows):
            stop = min(start + chunk_rows, values.shape[0])
            normalized = (values[start:stop].astype(np.float64) - mean) / scale
            output[start:stop] = _sigmoid(normalized @ weights + self.bias).astype(
                np.float32
            )
        return _readonly(output)


def fit_linear_causal_gate_v2(
    features: np.ndarray,
    labels: np.ndarray,
    sample_weights: np.ndarray,
    *,
    l2: float = 1e-2,
    maximum_iterations: int = 48,
    tolerance: float = 1e-8,
) -> FrozenLinearCausalGateV2:
    """Fit a deterministic weighted linear gate with bounded Newton updates."""

    values = np.asarray(features)
    truth = np.asarray(labels)
    importance = np.asarray(sample_weights)
    if (
        values.ndim != 2
        or values.shape[1] != len(CAUSAL_GATE_FEATURE_NAMES_V2)
        or values.shape[0] == 0
        or truth.shape != (values.shape[0],)
        or importance.shape != truth.shape
        or not np.isfinite(values).all()
        or not np.isin(truth, [0, 1]).all()
        or np.unique(truth).size != 2
        or not np.isfinite(importance).all()
        or np.any(importance <= 0.0)
        or not math.isfinite(l2)
        or l2 <= 0.0
        or isinstance(maximum_iterations, bool)
        or maximum_iterations <= 0
        or not math.isfinite(tolerance)
        or tolerance <= 0.0
    ):
        raise ValueError("linear causal gate training inputs are invalid")
    x = values.astype(np.float64)
    y = truth.astype(np.float64)
    sample_weight = importance.astype(np.float64)
    weight_sum = float(np.sum(sample_weight))
    mean = np.sum(x * sample_weight[:, None], axis=0) / weight_sum
    variance = (
        np.sum((x - mean) ** 2 * sample_weight[:, None], axis=0) / weight_sum
    )
    scale = np.sqrt(np.maximum(variance, 0.0))
    scale[scale < 1e-6] = 1.0
    normalized = (x - mean) / scale
    coefficients = np.zeros(normalized.shape[1], dtype=np.float64)
    prevalence = float(np.sum(sample_weight * y) / weight_sum)
    prevalence = min(max(prevalence, 1e-6), 1.0 - 1e-6)
    bias = math.log(prevalence) - math.log1p(-prevalence)

    def objective(candidate: np.ndarray, candidate_bias: float) -> float:
        score = normalized @ candidate + candidate_bias
        loss = np.logaddexp(0.0, score) - y * score
        return float(
            np.dot(sample_weight, loss) / weight_sum
            + 0.5 * l2 * np.dot(candidate, candidate)
        )

    current_objective = objective(coefficients, bias)
    converged = False
    iterations = 0
    for iteration in range(1, maximum_iterations + 1):
        score = normalized @ coefficients + bias
        probability = _sigmoid(score)
        residual = sample_weight * (probability - y) / weight_sum
        gradient_weight = normalized.T @ residual + l2 * coefficients
        gradient_bias = float(np.sum(residual))
        gradient = np.r_[gradient_weight, gradient_bias]
        if float(np.max(np.abs(gradient))) <= tolerance:
            converged = True
            iterations = iteration
            break
        curvature = (
            sample_weight * probability * (1.0 - probability) / weight_sum
        )
        hessian_weight = (normalized.T * curvature) @ normalized
        hessian_weight.flat[:: hessian_weight.shape[0] + 1] += l2
        cross = normalized.T @ curvature
        hessian = np.empty(
            (normalized.shape[1] + 1, normalized.shape[1] + 1),
            dtype=np.float64,
        )
        hessian[:-1, :-1] = hessian_weight
        hessian[:-1, -1] = cross
        hessian[-1, :-1] = cross
        hessian[-1, -1] = float(np.sum(curvature)) + 1e-12
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError as error:
            raise RuntimeError("linear causal gate Hessian is singular") from error
        accepted = False
        line_scale = 1.0
        for _ in range(40):
            proposed = coefficients - line_scale * step[:-1]
            proposed_bias = bias - line_scale * float(step[-1])
            proposed_objective = objective(proposed, proposed_bias)
            if proposed_objective <= current_objective + 1e-15:
                coefficients = proposed
                bias = proposed_bias
                current_objective = proposed_objective
                accepted = True
                break
            line_scale *= 0.5
        iterations = iteration
        if not accepted:
            if float(np.max(np.abs(step))) <= 1e-7:
                converged = True
                break
            raise RuntimeError("linear causal gate line search failed")
        if float(np.max(np.abs(line_scale * step))) <= tolerance:
            converged = True
            break
    if not converged:
        score = normalized @ coefficients + bias
        residual = sample_weight * (_sigmoid(score) - y) / weight_sum
        final_gradient = np.r_[
            normalized.T @ residual + l2 * coefficients,
            float(np.sum(residual)),
        ]
        converged = bool(float(np.max(np.abs(final_gradient))) <= 1e-6)
    if not converged or not np.isfinite(
        np.r_[coefficients, bias, current_objective]
    ).all():
        raise RuntimeError("linear causal gate did not converge")
    return FrozenLinearCausalGateV2(
        feature_names=CAUSAL_GATE_FEATURE_NAMES_V2,
        feature_mean=tuple(float(value) for value in mean),
        feature_scale=tuple(float(value) for value in scale),
        weights=tuple(float(value) for value in coefficients),
        bias=float(bias),
        l2=float(l2),
        iterations=int(iterations),
        converged=True,
        training_rows=int(truth.size),
        positive_rows=int(np.sum(truth == 1)),
        objective=float(current_objective),
    )


__all__ = [
    "CAUSAL_GATE_FEATURE_NAMES_V2",
    "CausalGateFeatureConfigV2",
    "FrozenLinearCausalGateV2",
    "HardNegativeGateSampleConfigV2",
    "HardNegativeGateSamplePlanV2",
    "RobustScoreScaleV2",
    "build_causal_gate_features_v2",
    "build_confirmation_scores_v2",
    "build_stratified_hard_negative_plan_v2",
    "fit_global_robust_score_scale_v2",
    "fit_linear_causal_gate_v2",
]
