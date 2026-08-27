"""Strictly causal montage-aware waveform confirmation for ConvNeXt candidates.

The module is independent of Transformer, XGBoost, and TCN artifacts.  Signal
reads are endpoint-bounded: an output for endpoint ``t`` never requests a
sample at or after ``t``.  The confirmer can only delete an existing ConvNeXt
candidate; it cannot create a new alarm.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Mapping

import numpy as np


_LEAD_FEATURE_SUFFIXES = (
    "log_rms_2s",
    "log_rms_ratio_2s_30s",
    "log_line_2s",
    "log_line_ratio_2s_30s",
    "active",
)
MONTAGE_WAVE_FEATURE_NAMES_V1 = tuple(
    f"lead{lead}_{suffix}"
    for lead in range(8)
    for suffix in _LEAD_FEATURE_SUFFIXES
) + (
    "history_fraction_30s",
    "log_common_mode_rms_ratio_2s",
    "log_lead_rms_max_median_2s",
    "median_zero_cross_rate_2s",
    "median_curvature_to_rms_2s",
    "montage_0",
    "montage_1",
    "montage_2",
    "convnext_logit",
)
_MONTAGE_FEATURE_INDICES = tuple(
    MONTAGE_WAVE_FEATURE_NAMES_V1.index(f"montage_{index}") for index in range(3)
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


@dataclass(frozen=True)
class CausalMontageWaveFeatureConfigV1:
    sample_rate_hz: int = 50
    decision_seconds: float = 1.0
    current_seconds: int = 2
    baseline_seconds: int = 30
    channels: int = 8
    epsilon: float = 1e-6

    def __post_init__(self) -> None:
        if (
            isinstance(self.sample_rate_hz, bool)
            or self.sample_rate_hz != 50
            or not math.isfinite(self.decision_seconds)
            or self.decision_seconds != 1.0
            or isinstance(self.current_seconds, bool)
            or self.current_seconds != 2
            or isinstance(self.baseline_seconds, bool)
            or self.baseline_seconds != 30
            or self.channels != 8
            or not math.isfinite(self.epsilon)
            or not 0.0 < self.epsilon < 1e-2
        ):
            raise ValueError("causal montage waveform feature contract is invalid")


@dataclass(frozen=True)
class CausalMontageWaveFeatureBatchV1:
    row_indices: np.ndarray
    features: np.ndarray
    montage_codes: np.ndarray
    lead_masks: np.ndarray
    audit: Mapping[str, object]


def _record_map(store: object) -> dict[int, Mapping[str, object]]:
    records: dict[int, Mapping[str, object]] = {}
    for expected, record in enumerate(store.records):
        code = int(record["record_code"])
        if code != expected or code in records:
            raise ValueError("timeline record code/order is invalid")
        records[code] = record
    return records


def _selected_record_segments(codes: np.ndarray) -> list[tuple[int, int]]:
    boundaries = np.flatnonzero(codes[1:] != codes[:-1]) + 1
    starts = np.r_[0, boundaries]
    stops = np.r_[boundaries, codes.size]
    segment_codes = codes[starts]
    if np.unique(segment_codes).size != segment_codes.size:
        raise ValueError("each selected record must occupy one contiguous sequence")
    return [(int(start), int(stop)) for start, stop in zip(starts, stops)]


def _metric_sums(
    cumulative: np.ndarray, begin: int, end: int, offset: int
) -> np.ndarray:
    left = min(end, begin + offset)
    return cumulative[:, end] - cumulative[:, left]


def extract_causal_montage_wave_features_v1(
    *,
    store: object,
    row_indices: np.ndarray,
    convnext_probabilities: np.ndarray,
    montage_codes_by_record: Mapping[int, int],
    source: object,
    config: CausalMontageWaveFeatureConfigV1 = CausalMontageWaveFeatureConfigV1(),
) -> CausalMontageWaveFeatureBatchV1:
    """Extract endpoint-only features with incremental, never-future reads."""

    rows = np.asarray(row_indices)
    probabilities = _probabilities(convnext_probabilities, "ConvNeXt")
    timeline_rows = len(store.record_codes)
    if (
        rows.ndim != 1
        or rows.size == 0
        or rows.shape != probabilities.shape
        or rows.dtype.kind not in "iu"
        or np.any(np.diff(rows) <= 0)
        or np.any((rows < 0) | (rows >= timeline_rows))
    ):
        raise ValueError("candidate row axis is invalid or misaligned")
    selected_codes = np.asarray(store.record_codes[rows], dtype=np.int64)
    segments = _selected_record_segments(selected_codes)
    records = _record_map(store)
    montage_mapping = {int(key): int(value) for key, value in montage_codes_by_record.items()}
    if any(value not in (0, 1, 2) for value in montage_mapping.values()):
        raise ValueError("montage codes must be in {0, 1, 2}")
    missing = set(int(value) for value in np.unique(selected_codes)) - set(montage_mapping)
    if missing:
        raise ValueError("a selected record is missing montage metadata")

    features = np.empty(
        (rows.size, len(MONTAGE_WAVE_FEATURE_NAMES_V1)), dtype=np.float32
    )
    montage_codes = np.empty(rows.size, dtype=np.uint8)
    lead_masks = np.empty((rows.size, config.channels), dtype=np.uint8)
    short_samples = config.current_seconds * config.sample_rate_hz
    baseline_samples = config.baseline_seconds * config.sample_rate_hz
    reads = 0
    samples_read = 0
    max_slice = 0
    max_working_span = 0
    digest = hashlib.sha256()

    for segment_start, segment_stop in segments:
        code = int(selected_codes[segment_start])
        if code not in records:
            raise ValueError("candidate references an unknown timeline record")
        record = records[code]
        local_rows = rows[segment_start:segment_stop]
        endpoints_float = (
            np.asarray(store.starts[local_rows], dtype=np.float64)
            + config.decision_seconds
        ) * config.sample_rate_hz
        if (
            not np.isfinite(endpoints_float).all()
            or not np.array_equal(endpoints_float, np.rint(endpoints_float))
        ):
            raise ValueError("candidate endpoint does not map exactly to 50 Hz")
        endpoints = np.rint(endpoints_float).astype(np.int64)
        record_samples = int(record["windows"]) * config.sample_rate_hz
        if np.any(np.diff(endpoints) <= 0) or np.any(
            (endpoints <= 0) | (endpoints > record_samples)
        ):
            raise ValueError("candidate endpoint order or record boundary is invalid")

        group_start = 0
        while group_start < endpoints.size:
            group_stop = group_start + 1
            while (
                group_stop < endpoints.size
                and endpoints[group_stop] - endpoints[group_start]
                <= baseline_samples
            ):
                group_stop += 1
            group_endpoints = endpoints[group_start:group_stop]
            absolute_start = max(0, int(group_endpoints[0]) - baseline_samples)
            absolute_stop = int(group_endpoints[-1])
            span = absolute_stop - absolute_start
            max_working_span = max(max_working_span, span)
            raw_values = np.empty((config.channels, span), dtype=np.float64)
            cumulative_square = np.zeros((config.channels, span + 1), dtype=np.float64)
            cumulative_line = np.zeros_like(cumulative_square)
            cumulative_cross = np.zeros_like(cumulative_square)
            cumulative_curvature = np.zeros_like(cumulative_square)
            cumulative_common_square = np.zeros(span + 1, dtype=np.float64)
            previous_stop = absolute_start
            active_mask: np.ndarray | None = None

            for group_offset, endpoint in enumerate(group_endpoints):
                endpoint_int = int(endpoint)
                values, raw_mask, edf_sha256 = source.read_slice(
                    record, previous_stop, endpoint_int
                )
                reads += 1
                count = endpoint_int - previous_stop
                samples_read += count
                max_slice = max(max_slice, count)
                values = np.asarray(values, dtype=np.float64)
                raw_mask = np.asarray(raw_mask)
                if (
                    values.shape != (config.channels, count)
                    or raw_mask.shape != (config.channels,)
                    or not np.isfinite(raw_mask).all()
                    or not np.isin(raw_mask, [0, 1]).all()
                    or not bool(np.any(raw_mask))
                ):
                    raise ValueError("waveform slice or lead mask is invalid")
                current_active = raw_mask.astype(bool)
                if active_mask is None:
                    active_mask = current_active
                elif not np.array_equal(active_mask, current_active):
                    raise ValueError("lead mask changed within one record")
                if not np.isfinite(values[current_active]).all():
                    raise ValueError("active waveform samples must be finite")
                values[~current_active] = 0.0
                old = previous_stop - absolute_start
                new = endpoint_int - absolute_start
                raw_values[:, old:new] = values

                square_events = values * values
                cumulative_square[:, old + 1 : new + 1] = (
                    np.cumsum(square_events, axis=1)
                    + cumulative_square[:, old, None]
                )
                line_events = np.zeros_like(values)
                cross_events = np.zeros_like(values)
                curvature_events = np.zeros_like(values)
                first_difference = max(0, 1 - old)
                if first_difference < count:
                    current = raw_values[:, old + first_difference : new]
                    prior = raw_values[
                        :, old + first_difference - 1 : new - 1
                    ]
                    line_events[:, first_difference:] = np.abs(current - prior)
                    cross_events[:, first_difference:] = (
                        np.signbit(current) != np.signbit(prior)
                    )
                first_curvature = max(0, 2 - old)
                if first_curvature < count:
                    current = raw_values[:, old + first_curvature : new]
                    prior = raw_values[
                        :, old + first_curvature - 1 : new - 1
                    ]
                    prior_two = raw_values[
                        :, old + first_curvature - 2 : new - 2
                    ]
                    curvature_events[:, first_curvature:] = np.abs(
                        current - 2.0 * prior + prior_two
                    )
                cumulative_line[:, old + 1 : new + 1] = (
                    np.cumsum(line_events, axis=1) + cumulative_line[:, old, None]
                )
                cumulative_cross[:, old + 1 : new + 1] = (
                    np.cumsum(cross_events, axis=1) + cumulative_cross[:, old, None]
                )
                cumulative_curvature[:, old + 1 : new + 1] = (
                    np.cumsum(curvature_events, axis=1)
                    + cumulative_curvature[:, old, None]
                )
                common = np.mean(values[current_active], axis=0)
                cumulative_common_square[old + 1 : new + 1] = (
                    np.cumsum(common * common) + cumulative_common_square[old]
                )
                previous_stop = endpoint_int
                digest.update(str(edf_sha256).encode("ascii"))
                digest.update(code.to_bytes(4, "little", signed=False))
                digest.update(endpoint_int.to_bytes(8, "little", signed=False))

                output_index = segment_start + group_start + group_offset
                end = endpoint_int - absolute_start
                begin_short = max(0, end - short_samples)
                begin_baseline = max(0, end - baseline_samples)
                count_short = end - begin_short
                count_baseline = end - begin_baseline
                rms_short = np.sqrt(
                    np.maximum(
                        (
                            cumulative_square[:, end]
                            - cumulative_square[:, begin_short]
                        )
                        / max(count_short, 1),
                        0.0,
                    )
                )
                rms_baseline = np.sqrt(
                    np.maximum(
                        (
                            cumulative_square[:, end]
                            - cumulative_square[:, begin_baseline]
                        )
                        / max(count_baseline, 1),
                        0.0,
                    )
                )
                line_short = _metric_sums(
                    cumulative_line, begin_short, end, 1
                ) / max(count_short - 1, 1)
                line_baseline = _metric_sums(
                    cumulative_line, begin_baseline, end, 1
                ) / max(count_baseline - 1, 1)
                crosses = _metric_sums(
                    cumulative_cross, begin_short, end, 1
                ) / max(count_short - 1, 1)
                curvature = _metric_sums(
                    cumulative_curvature, begin_short, end, 2
                ) / max(count_short - 2, 1)
                row_features: list[float] = []
                for lead in range(config.channels):
                    if current_active[lead]:
                        row_features.extend(
                            (
                                math.log(float(rms_short[lead]) + config.epsilon),
                                math.log(
                                    (float(rms_short[lead]) + config.epsilon)
                                    / (float(rms_baseline[lead]) + config.epsilon)
                                ),
                                math.log(float(line_short[lead]) + config.epsilon),
                                math.log(
                                    (float(line_short[lead]) + config.epsilon)
                                    / (float(line_baseline[lead]) + config.epsilon)
                                ),
                                1.0,
                            )
                        )
                    else:
                        row_features.extend((0.0, 0.0, 0.0, 0.0, 0.0))
                active_rms = rms_short[current_active]
                median_rms = max(float(np.median(active_rms)), config.epsilon)
                common_rms = math.sqrt(
                    max(
                        float(
                            cumulative_common_square[end]
                            - cumulative_common_square[begin_short]
                        )
                        / max(count_short, 1),
                        0.0,
                    )
                )
                row_features.extend(
                    (
                        min(count_baseline / baseline_samples, 1.0),
                        math.log((common_rms + config.epsilon) / median_rms),
                        math.log(
                            (float(np.max(active_rms)) + config.epsilon)
                            / median_rms
                        ),
                        float(np.median(crosses[current_active])),
                        float(
                            np.median(
                                curvature[current_active]
                                / (active_rms + config.epsilon)
                            )
                        ),
                    )
                )
                montage = montage_mapping[code]
                row_features.extend(float(montage == value) for value in range(3))
                row_features.append(float(_logit(probabilities[output_index])))
                if len(row_features) != len(MONTAGE_WAVE_FEATURE_NAMES_V1):
                    raise RuntimeError("montage waveform feature schema drift")
                features[output_index] = np.asarray(row_features, dtype=np.float32)
                montage_codes[output_index] = montage
                lead_masks[output_index] = current_active.astype(np.uint8)
            group_start = group_stop

    if not np.isfinite(features).all():
        raise RuntimeError("montage waveform features became nonfinite")
    return CausalMontageWaveFeatureBatchV1(
        row_indices=_readonly(rows.astype(np.int64, copy=True)),
        features=_readonly(features),
        montage_codes=_readonly(montage_codes),
        lead_masks=_readonly(lead_masks),
        audit={
            "schema_version": "convnext1d_montage_wave_feature_audit_v1",
            "rows": int(rows.size),
            "records": len(segments),
            "features": len(MONTAGE_WAVE_FEATURE_NAMES_V1),
            "feature_bytes": int(features.nbytes),
            "slice_reads": reads,
            "samples_read": samples_read,
            "max_slice_samples": max_slice,
            "max_working_span_samples": max_working_span,
            "max_working_span_upper_bound_samples": 2 * baseline_samples,
            "maximum_allowed_slice_samples": baseline_samples,
            "future_samples_read": 0,
            "record_history_resets": len(segments),
            "edf_endpoint_digest_sha256": digest.hexdigest(),
        },
    )


@dataclass(frozen=True)
class WaveCandidateSampleConfigV1:
    maximum_negative_rows: int = 80_000
    hard_fraction: float = 0.60
    minimum_tcp_le_fraction: float = 0.22
    maximum_negative_per_patient: int = 600
    maximum_negative_per_record: int = 100
    minimum_fill_fraction: float = 0.90
    hard_negative_multiplier: float = 1.5
    seed: int = 43

    def __post_init__(self) -> None:
        integers = (
            self.maximum_negative_rows,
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
            or min(integers[:3]) <= 0
            or self.seed < 0
            or not np.isfinite(fractions).all()
            or not 0.0 < self.hard_fraction <= 1.0
            or not 0.0 <= self.minimum_tcp_le_fraction <= 1.0
            or not 0.0 < self.minimum_fill_fraction <= 1.0
            or not math.isfinite(self.hard_negative_multiplier)
            or self.hard_negative_multiplier < 1.0
        ):
            raise ValueError("wave candidate sampling contract is invalid")


@dataclass(frozen=True)
class WaveCandidateSamplePlanV1:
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


def build_wave_candidate_sample_plan_v1(
    *,
    row_indices: np.ndarray,
    labels: np.ndarray,
    patient_codes: np.ndarray,
    record_codes: np.ndarray,
    convnext_probabilities: np.ndarray,
    montage_codes: np.ndarray,
    allowed_patient_codes: set[int] | frozenset[int],
    config: WaveCandidateSampleConfigV1 = WaveCandidateSampleConfigV1(),
) -> WaveCandidateSamplePlanV1:
    rows = np.asarray(row_indices)
    truth = np.asarray(labels)
    patients = np.asarray(patient_codes)
    records = np.asarray(record_codes)
    montage = np.asarray(montage_codes)
    probabilities = _probabilities(convnext_probabilities, "ConvNeXt")
    vectors = (rows, truth, patients, records, montage)
    if any(value.ndim != 1 or value.shape != probabilities.shape for value in vectors):
        raise ValueError("candidate sample columns must be aligned vectors")
    if (
        rows.dtype.kind not in "iu"
        or patients.dtype.kind not in "iu"
        or records.dtype.kind not in "iu"
        or montage.dtype.kind not in "iu"
        or not np.isin(truth, [0, 1]).all()
        or not np.isin(montage, [0, 1, 2]).all()
        or np.unique(rows).size != rows.size
    ):
        raise ValueError("candidate sample identities, labels, or montage are invalid")
    allowed = {int(value) for value in allowed_patient_codes}
    observed = {int(value) for value in np.unique(patients)}
    if not observed or not observed <= allowed:
        raise ValueError("candidate rows contain a patient outside the allowed set")
    positive = np.flatnonzero(truth == 1)
    negative = np.flatnonzero(truth == 0)
    if positive.size == 0 or negative.size == 0:
        raise ValueError("candidate confirmation training needs both classes")
    target = min(config.maximum_negative_rows, int(negative.size))
    hard_target = int(math.ceil(target * config.hard_fraction))
    tcp_target = int(math.ceil(target * config.minimum_tcp_le_fraction))
    hard_score = probabilities[negative].astype(np.float64) + 0.15 * (
        montage[negative] == 1
    )
    hard_order = negative[np.lexsort((rows[negative], -hard_score))]
    background_order = negative[
        np.argsort(_mixed_rank(rows[negative], config.seed), kind="stable")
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
            f"candidate negative fill failed: selected={selected_negative.size}, required={minimum}"
        )
    tcp_fraction = float(np.mean(montage[selected_negative] == 1))
    if tcp_fraction + 1e-12 < config.minimum_tcp_le_fraction:
        raise RuntimeError("candidate TCP-LE quota is infeasible under frozen caps")
    selected_indices = np.sort(np.r_[positive, selected_negative]).astype(np.int64)
    sample_truth = truth[selected_indices]
    hard_mask = np.asarray(
        [int(index) in hard_selected for index in selected_indices], dtype=bool
    )
    negative_multiplier = np.where(
        hard_mask[sample_truth == 0], config.hard_negative_multiplier, 1.0
    )
    weights = np.empty(selected_indices.size, dtype=np.float64)
    weights[sample_truth == 1] = positive.size / max(np.sum(sample_truth == 1), 1)
    weights[sample_truth == 0] = (
        negative.size * negative_multiplier / np.sum(negative_multiplier)
    )
    weights /= np.mean(weights)
    weights = weights.astype(np.float32)
    return WaveCandidateSamplePlanV1(
        selected_indices=_readonly(selected_indices),
        selected_row_indices=_readonly(rows[selected_indices].astype(np.int64, copy=True)),
        sample_weights=_readonly(weights),
        hard_negative_mask=_readonly(hard_mask),
        audit={
            "schema_version": "convnext1d_wave_candidate_sample_plan_v1",
            "candidate_rows": int(rows.size),
            "candidate_positive_rows": int(positive.size),
            "candidate_negative_rows": int(negative.size),
            "selected_rows": int(selected_indices.size),
            "selected_positive_rows": int(positive.size),
            "selected_negative_rows": int(selected_negative.size),
            "selected_hard_negative_rows": len(hard_selected),
            "selected_tcp_le_fraction": tcp_fraction,
            "maximum_negative_per_patient_observed": max(patient_counts.values()),
            "maximum_negative_per_record_observed": max(record_counts.values()),
            "candidate_positive_prevalence": float(positive.size / rows.size),
            "sampled_positive_prevalence": float(np.mean(sample_truth == 1)),
            "seed": config.seed,
        },
    )


def _sigmoid(value: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(value, dtype=np.float64), -80.0, 80.0)
    return 1.0 / (1.0 + np.exp(-clipped))


@dataclass(frozen=True)
class FrozenMontageWaveLinearConfirmerV1:
    feature_names: tuple[str, ...]
    centers_by_montage: tuple[tuple[float, ...], ...]
    scales_by_montage: tuple[tuple[float, ...], ...]
    weights: tuple[float, ...]
    bias: float
    l2: float
    iterations: int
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
            raise ValueError("wave confirmer prediction inputs are invalid")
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
            raise ValueError("each montage needs at least 16 training rows")
        center = np.median(local[:, continuous], axis=0)
        scale = np.median(np.abs(local[:, continuous] - center), axis=0) * 1.4826
        standard = np.std(local[:, continuous], axis=0)
        scale = np.where(scale < 1e-5, standard, scale)
        scale = np.maximum(scale, 1e-5)
        centers[code, continuous] = center
        scales[code, continuous] = scale
    return centers, scales


def fit_montage_wave_linear_confirmer_v1(
    features: np.ndarray,
    labels: np.ndarray,
    montage_codes: np.ndarray,
    sample_weights: np.ndarray,
    *,
    l2: float = 2e-2,
    maximum_iterations: int = 36,
    tolerance: float = 1e-7,
) -> FrozenMontageWaveLinearConfirmerV1:
    values = np.asarray(features)
    truth = np.asarray(labels)
    montage = np.asarray(montage_codes)
    importance = np.asarray(sample_weights)
    if (
        values.ndim != 2
        or values.shape[1] != len(MONTAGE_WAVE_FEATURE_NAMES_V1)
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
        raise ValueError("wave confirmer training inputs are invalid")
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
        step = np.linalg.solve(hessian, gradient)
        line = 1.0
        accepted = False
        for _ in range(40):
            proposed = coefficients - line * step[:-1]
            proposed_bias = bias - line * float(step[-1])
            proposed_objective = objective(proposed, proposed_bias)
            if proposed_objective <= current + 1e-15:
                coefficients = proposed
                bias = proposed_bias
                current = proposed_objective
                accepted = True
                break
            line *= 0.5
        iterations = iteration
        if not accepted:
            raise RuntimeError("wave confirmer line search failed")
        if float(np.max(np.abs(line * step))) <= tolerance:
            converged = True
            break
    if not converged:
        raise RuntimeError("wave confirmer did not converge")
    return FrozenMontageWaveLinearConfirmerV1(
        feature_names=MONTAGE_WAVE_FEATURE_NAMES_V1,
        centers_by_montage=tuple(tuple(float(value) for value in row) for row in centers),
        scales_by_montage=tuple(tuple(float(value) for value in row) for row in scales),
        weights=tuple(float(value) for value in coefficients),
        bias=float(bias),
        l2=float(l2),
        iterations=iterations,
        objective=current,
        training_rows=int(truth.size),
        positive_rows=int(np.sum(truth == 1)),
    )


def build_confirmation_scores_v1(
    probabilities: np.ndarray, candidate_decisions: np.ndarray
) -> np.ndarray:
    scores = _probabilities(probabilities, "wave confirmation")
    candidate = np.asarray(candidate_decisions)
    if (
        candidate.shape != scores.shape
        or candidate.dtype.kind not in "bui"
        or not np.isin(candidate, [0, 1]).all()
    ):
        raise ValueError("candidate decisions must be an aligned binary vector")
    result = np.where(candidate.astype(bool), scores, 0.0).astype(np.float32)
    return _readonly(result)


__all__ = [
    "MONTAGE_WAVE_FEATURE_NAMES_V1",
    "CausalMontageWaveFeatureBatchV1",
    "CausalMontageWaveFeatureConfigV1",
    "FrozenMontageWaveLinearConfirmerV1",
    "WaveCandidateSampleConfigV1",
    "WaveCandidateSamplePlanV1",
    "build_confirmation_scores_v1",
    "build_wave_candidate_sample_plan_v1",
    "extract_causal_montage_wave_features_v1",
    "fit_montage_wave_linear_confirmer_v1",
]
