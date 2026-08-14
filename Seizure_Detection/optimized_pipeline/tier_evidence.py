"""Fold-safe tier30 sampling and causal K-of-W notification evidence."""

from __future__ import annotations

import math
from copy import deepcopy

import numpy as np

from .burden import Notification, notification_reference_metrics


def _validated_timeline_vectors(
    patient_ids,
    record_ids,
    starts_seconds,
    *value_vectors,
    context="timeline",
):
    patients = np.asarray(patient_ids).astype(str)
    records = np.asarray(record_ids).astype(str)
    starts = np.asarray(starts_seconds, dtype=np.float64)
    values = [np.asarray(vector, dtype=np.float64) for vector in value_vectors]
    arrays = [patients, records, starts, *values]
    if not arrays or any(array.ndim != 1 for array in arrays):
        raise ValueError("timeline inputs must be one-dimensional")
    if any(array.shape != patients.shape for array in arrays[1:]):
        raise ValueError("timeline inputs are not aligned")
    if patients.size == 0:
        raise ValueError("timeline inputs must not be empty")
    if np.any(patients == "") or np.any(records == ""):
        raise ValueError("patient and record IDs must be non-empty")
    if not np.isfinite(starts).all():
        raise ValueError("timeline times must be finite")
    record_patients = {}
    last_start_by_patient_record = {}
    for patient, record, start in zip(patients, records, starts):
        patient = str(patient)
        record = str(record)
        owner = record_patients.setdefault(record, patient)
        if owner != patient:
            raise ValueError(
                f"{context}: record {record!r} belongs to multiple patients"
            )
        key = (patient, record)
        if key in last_start_by_patient_record and start <= last_start_by_patient_record[key]:
            raise ValueError(
                f"{context}: record {record!r} times must be strictly increasing"
            )
        last_start_by_patient_record[key] = float(start)
    for vector in values:
        if not np.isfinite(vector).all() or np.any((vector < 0.0) | (vector > 1.0)):
            raise ValueError("timeline values must be finite and in [0, 1]")
    return (patients, records, starts, *values)


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer")
    value = int(value)
    if value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _time_order(indices, starts):
    indices = np.asarray(indices, dtype=np.int64)
    if indices.size == 0:
        return indices
    order = np.lexsort((indices, starts[indices]))
    return indices[order]


def _stable_unique(indices):
    output = []
    seen = set()
    for index in np.asarray(indices, dtype=np.int64):
        value = int(index)
        if value not in seen:
            seen.add(value)
            output.append(value)
    return np.asarray(output, dtype=np.int64)


def _evenly_spaced(indices, count):
    indices = np.asarray(indices, dtype=np.int64)
    count = max(0, min(int(count), int(indices.size)))
    if count == 0:
        return np.empty(0, dtype=np.int64)
    if count == indices.size:
        return indices.copy()
    positions = np.linspace(0, indices.size - 1, count).round().astype(np.int64)
    return _stable_unique(indices[positions])


def _validated_sampler_provenance(provenance, patients):
    if not isinstance(provenance, dict) or provenance.get("cross_fitted") is not True:
        raise ValueError("hard negatives require a cross-fitted baseline")
    training_patients = provenance.get("training_patients")
    if not isinstance(training_patients, (list, tuple, set, np.ndarray)):
        raise ValueError("hard negatives require cross-fitted baseline patient provenance")
    values = {str(patient) for patient in training_patients}
    if values != set(patients.tolist()) or "" in values:
        raise ValueError("hard negatives require cross-fitted baseline patient provenance")
    return sorted(values)


def _validated_crossings(crossing_times_by_record, records):
    if not isinstance(crossing_times_by_record, dict):
        raise ValueError("crossing_times_by_record must be a dictionary")
    known_records = set(records.tolist())
    unknown = {str(record) for record in crossing_times_by_record} - known_records
    if unknown:
        raise ValueError(f"crossing records are absent from the timeline: {sorted(unknown)}")
    output = {}
    for record, crossings in crossing_times_by_record.items():
        if not isinstance(crossings, (list, tuple, np.ndarray)):
            raise ValueError("crossing times must be finite sequences")
        values = np.asarray(crossings, dtype=np.float64)
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError("crossing times must be finite sequences")
        output[str(record)] = values
    return output


def episode_hard_negative_indices(
    patient_ids: np.ndarray,
    record_ids: np.ndarray,
    starts_seconds: np.ndarray,
    target_burden: np.ndarray,
    baseline_probability: np.ndarray,
    crossing_times_by_record: dict[str, list[float]],
    baseline_provenance: dict,
    maximum_rows_per_patient: int,
    random_state: int,
) -> tuple[np.ndarray, dict]:
    """Select deterministic event-aligned tier30 training rows per patient."""
    patients, records, starts, target, probability = _validated_timeline_vectors(
        patient_ids,
        record_ids,
        starts_seconds,
        target_burden,
        baseline_probability,
        context="episode sampler",
    )
    maximum_rows = _positive_integer(
        maximum_rows_per_patient, "maximum_rows_per_patient"
    )
    if maximum_rows > 1500:
        raise ValueError("maximum_rows_per_patient must not exceed 1500")
    if isinstance(random_state, bool) or not isinstance(
        random_state, (int, np.integer)
    ):
        raise ValueError("random_state must be a non-negative integer")
    random_state = int(random_state)
    if random_state < 0:
        raise ValueError("random_state must be a non-negative integer")
    training_patients = _validated_sampler_provenance(
        baseline_provenance, patients
    )
    crossings = _validated_crossings(crossing_times_by_record, records)

    generator = np.random.default_rng(random_state)
    selected_by_patient = []
    patient_audit = []
    ordered_patients = list(dict.fromkeys(patients.tolist()))
    for patient in ordered_patients:
        patient_indices = np.flatnonzero(patients == patient).astype(np.int64)
        selected = []
        selected_set = set()

        crossing_candidates = []
        patient_records = list(dict.fromkeys(records[patient_indices].tolist()))
        for record in patient_records:
            record_indices = patient_indices[records[patient_indices] == record]
            for crossing in crossings.get(record, ()):
                inside = record_indices[
                    (starts[record_indices] >= crossing - 120.0 - 1e-9)
                    & (starts[record_indices] <= crossing + 180.0 + 1e-9)
                ]
                crossing_candidates.extend(int(index) for index in inside)
        crossing_group = _time_order(
            _stable_unique(crossing_candidates), starts
        )
        crossing_group = _evenly_spaced(crossing_group, min(900, crossing_group.size))

        def append_group(group):
            remaining = maximum_rows - len(selected)
            ordered = _time_order(group, starts)
            if ordered.size > remaining:
                ordered = _evenly_spaced(ordered, remaining)
            for index in ordered:
                value = int(index)
                if value not in selected_set:
                    selected.append(value)
                    selected_set.add(value)
            return int(ordered.size)

        crossing_count = append_group(crossing_group)

        hard_candidates = patient_indices[
            (target[patient_indices] < 0.30)
            & (probability[patient_indices] >= 0.80)
            & ~np.isin(patient_indices, np.asarray(selected, dtype=np.int64))
        ]
        hard_order = np.lexsort(
            (hard_candidates, starts[hard_candidates], -probability[hard_candidates])
        )
        hard_group = hard_candidates[hard_order][:300]
        hard_count = append_group(hard_group)

        available_positive = patient_indices[target[patient_indices] >= 0.30]
        selected_positive = sum(target[index] >= 0.30 for index in selected)
        positive_goal = min(300, int(available_positive.size))
        positive_needed = max(0, positive_goal - selected_positive)
        positive_candidates = available_positive[
            ~np.isin(available_positive, np.asarray(selected, dtype=np.int64))
        ]
        positive_group = _evenly_spaced(
            _time_order(positive_candidates, starts), positive_needed
        )
        positive_count = append_group(positive_group)

        remaining = maximum_rows - len(selected)
        background_candidates = patient_indices[
            (target[patient_indices] < 0.30)
            & (probability[patient_indices] < 0.80)
            & ~np.isin(patient_indices, np.asarray(selected, dtype=np.int64))
        ]
        if remaining and background_candidates.size:
            count = min(remaining, int(background_candidates.size))
            background_group = generator.choice(
                background_candidates, size=count, replace=False
            )
        else:
            background_group = np.empty(0, dtype=np.int64)
        background_count = append_group(background_group)

        chosen = np.asarray(selected, dtype=np.int64)
        selected_by_patient.append(chosen)
        patient_audit.append(
            {
                "patient_id": patient,
                "crossing_rows": crossing_count,
                "hard_negative_rows": hard_count,
                "positive_rows": positive_count,
                "background_rows": background_count,
                "selected_rows": int(chosen.size),
            }
        )

    combined = np.concatenate(selected_by_patient)
    combined = np.sort(_stable_unique(combined))
    return combined, {
        "cross_fitted": True,
        "training_patients": training_patients,
        "maximum_rows_per_patient": maximum_rows,
        "random_state": random_state,
        "patients": patient_audit,
    }


def contiguous_patient_record_second_groups(
    patient_ids: np.ndarray,
    record_ids: np.ndarray,
    starts_seconds: np.ndarray,
) -> list[np.ndarray]:
    """Split a timeline wherever patient, record, or one-second cadence changes."""
    patients, records, starts = _validated_timeline_vectors(
        patient_ids, record_ids, starts_seconds, context="notification timeline"
    )
    boundaries = np.flatnonzero(
        (patients[1:] != patients[:-1])
        | (records[1:] != records[:-1])
        | (~np.isclose(np.diff(starts), 1.0, atol=1e-6, rtol=0.0))
    ) + 1
    return [
        group.astype(np.int64, copy=False)
        for group in np.split(np.arange(starts.size, dtype=np.int64), boundaries)
        if group.size
    ]


def _finite_number(value, name, minimum=None):
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be finite") from error
    if not math.isfinite(result) or (minimum is not None and result < minimum):
        raise ValueError(f"{name} must be finite and at least {minimum}")
    return result


def build_kofw_notifications(
    patient_ids: np.ndarray,
    record_ids: np.ndarray,
    starts_seconds: np.ndarray,
    probability: np.ndarray,
    threshold: float,
    window_seconds: int,
    k_seconds: int,
    level: float,
    minimum_history_seconds: float = 60.0,
    cooldown_seconds: float = 300.0,
    reset_ratio: float = 0.8,
) -> list[Notification]:
    """Emit causal K-of-W notifications from complete one-second timelines."""
    patients, records, starts, values = _validated_timeline_vectors(
        patient_ids,
        record_ids,
        starts_seconds,
        probability,
        context="K-of-W timeline",
    )
    threshold = _finite_number(threshold, "threshold")
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")
    window = _positive_integer(window_seconds, "window_seconds")
    k = _positive_integer(k_seconds, "k_seconds")
    if k > window:
        raise ValueError("k_seconds must not exceed window_seconds")
    minimum_history = _finite_number(
        minimum_history_seconds, "minimum_history_seconds", minimum=0.0
    )
    cooldown = _finite_number(
        cooldown_seconds, "cooldown_seconds", minimum=0.0
    )
    reset = _finite_number(reset_ratio, "reset_ratio")
    if not 0.0 <= reset < 1.0:
        raise ValueError("reset_ratio must be in [0, 1)")
    numeric_level = _finite_number(level, "level")
    if not 0.0 <= numeric_level <= 1.0:
        raise ValueError("level must be in [0, 1]")

    notifications = []
    for group_indices in contiguous_patient_record_second_groups(
        patients, records, starts
    ):
        above = values[group_indices] >= threshold
        cumulative = np.r_[0, np.cumsum(above, dtype=np.int64)]
        armed = True
        last_notification = -np.inf
        reset_threshold = threshold * reset
        group_start = float(starts[group_indices[0]])
        for local_index in range(group_indices.size):
            lower = max(0, local_index - window + 1)
            evidence = int(
                cumulative[local_index + 1] - cumulative[lower]
            )
            source_index = int(group_indices[local_index])
            current = float(values[source_index])
            available_at = float(starts[source_index] + 1.0)
            history_seconds = float(starts[source_index] - group_start + 1.0)
            if current < reset_threshold:
                armed = True
            eligible = (
                history_seconds + 1e-9 >= minimum_history
                and available_at - last_notification + 1e-9 >= cooldown
            )
            if (
                evidence >= k
                and current >= reset_threshold
                and armed
                and eligible
            ):
                notifications.append(
                    Notification(
                        str(records[source_index]),
                        available_at,
                        str(level),
                        current,
                    )
                )
                armed = False
                last_notification = available_at
    return sorted(notifications)


def _validated_grid_configuration(configuration):
    if not isinstance(configuration, dict):
        raise ValueError("tier30 configurations must be dictionaries")
    required = {"threshold", "window_seconds", "ratio", "k_seconds"}
    missing = required - set(configuration)
    if missing:
        raise ValueError(f"tier30 configuration missing fields: {sorted(missing)}")
    try:
        threshold = float(configuration["threshold"])
        ratio = float(configuration["ratio"])
    except (TypeError, ValueError) as error:
        raise ValueError("tier30 configuration must belong to the frozen grid") from error
    window = _positive_integer(configuration["window_seconds"], "window_seconds")
    k = _positive_integer(configuration["k_seconds"], "k_seconds")
    for registered in tier30_grid():
        if (
            math.isclose(threshold, registered["threshold"], abs_tol=1e-12)
            and window == registered["window_seconds"]
            and math.isclose(ratio, registered["ratio"], abs_tol=1e-12)
            and k == registered["k_seconds"]
        ):
            return dict(registered)
    raise ValueError("tier30 configuration must belong to the frozen grid")


def kofw_metric_table(
    patient_ids: np.ndarray,
    record_ids: np.ndarray,
    starts_seconds: np.ndarray,
    probability: np.ndarray,
    target_burden: np.ndarray,
    level: float,
    configurations: list[dict],
    recording_hours: float,
) -> list[dict]:
    """Score frozen K-of-W candidates on the complete held-out timeline."""
    patients, records, starts, values, target = _validated_timeline_vectors(
        patient_ids,
        record_ids,
        starts_seconds,
        probability,
        target_burden,
        context="K-of-W metric timeline",
    )
    hours = _finite_number(recording_hours, "recording_hours")
    if hours <= 0.0:
        raise ValueError("recording_hours must be positive")
    numeric_level = _finite_number(level, "level")
    if not 0.0 < numeric_level <= 1.0:
        raise ValueError("level must be in (0, 1]")
    if not isinstance(configurations, list) or not configurations:
        raise ValueError("at least one tier30 configuration is required")
    validated = [_validated_grid_configuration(row) for row in configurations]
    identities = [
        (
            row["threshold"],
            row["window_seconds"],
            row["ratio"],
            row["k_seconds"],
        )
        for row in validated
    ]
    if len(set(identities)) != len(identities):
        raise ValueError("tier30 configurations must be unique")

    reference = build_kofw_notifications(
        patients,
        records,
        starts,
        target,
        threshold=numeric_level,
        window_seconds=1,
        k_seconds=1,
        level=numeric_level,
    )
    table = []
    for configuration in validated:
        predicted = build_kofw_notifications(
            patients,
            records,
            starts,
            values,
            threshold=configuration["threshold"],
            window_seconds=configuration["window_seconds"],
            k_seconds=configuration["k_seconds"],
            level=numeric_level,
        )
        metric = notification_reference_metrics(reference, predicted, 10.0)
        false_rate = metric["false_predicted_notifications"] / hours
        sensitivity = metric["reference_sensitivity"]
        table.append(
            {
                **configuration,
                **metric,
                "false_escalations_per_hour": false_rate,
                "pooled_sensitivity": sensitivity,
                "pooled_false_per_hour": false_rate,
            }
        )
    return table


def _candidate_finite_number(row, field, minimum=None):
    if field not in row:
        raise ValueError(f"tier30 candidate missing field: {field}")
    return _finite_number(row[field], field, minimum=minimum)


def _passes_tier30_point_and_order_gates(row):
    threshold = float(row["threshold"])
    tier10 = _candidate_finite_number(row, "tier10_threshold", minimum=0.0)
    tier90 = _candidate_finite_number(row, "tier90_threshold", minimum=0.0)
    if tier10 > 1.0 or tier90 > 1.0:
        raise ValueError("tier thresholds must be in [0, 1]")
    if tier10 > threshold + 1e-12 or threshold > tier90 + 1e-12:
        raise ValueError("tier thresholds must satisfy t10 <= t30 <= t90")
    sensitivity = _candidate_finite_number(row, "pooled_sensitivity", minimum=0.0)
    false_rate = _candidate_finite_number(row, "pooled_false_per_hour", minimum=0.0)
    if sensitivity > 1.0:
        raise ValueError("pooled_sensitivity must be in [0, 1]")
    if row.get("tier10_pass") is not True or row.get("tier30_point_pass") is not True:
        return False
    if sensitivity + 1e-12 < 0.061 or false_rate > 0.65 + 1e-12:
        return False
    return True


def select_tier30_inner_candidate(
    candidate_tables: dict,
    bootstrap_tables: dict,
) -> dict | None:
    """Choose a gated tier30 candidate by the frozen seven-level order."""
    if not isinstance(candidate_tables, dict) or not isinstance(
        bootstrap_tables, dict
    ):
        raise ValueError("candidate and bootstrap tables must be dictionaries")
    if set(candidate_tables) != set(bootstrap_tables):
        raise ValueError("candidate and bootstrap tables must cover identical keys")
    if not candidate_tables:
        return None

    feasible = []
    for key, candidate in candidate_tables.items():
        bootstrap = bootstrap_tables[key]
        if not isinstance(candidate, dict) or not isinstance(bootstrap, dict):
            raise ValueError("tier30 table rows must be dictionaries")
        configuration = _validated_grid_configuration(candidate)
        model_candidate = candidate.get("model_candidate")
        if model_candidate not in {
            "baseline_sampler",
            "episode_hard_negative_sampler",
        }:
            raise ValueError("tier30 model candidate is not registered")
        normalized = deepcopy(candidate)
        normalized.update(configuration)
        bootstrap_sensitivity = _candidate_finite_number(
            bootstrap, "bootstrap_sensitivity_p10", minimum=0.0
        )
        bootstrap_false = _candidate_finite_number(
            bootstrap, "bootstrap_false_p90", minimum=0.0
        )
        if bootstrap_sensitivity > 1.0:
            raise ValueError("bootstrap_sensitivity_p10 must be in [0, 1]")
        normalized["bootstrap_sensitivity_p10"] = bootstrap_sensitivity
        normalized["bootstrap_false_p90"] = bootstrap_false
        if _passes_tier30_point_and_order_gates(normalized):
            feasible.append(normalized)
    if not feasible:
        return None

    def rank(row):
        return (
            row["bootstrap_sensitivity_p10"],
            -row["bootstrap_false_p90"],
            row["pooled_sensitivity"],
            -row["pooled_false_per_hour"],
            row["ratio"] == 1.0,
            -row["window_seconds"],
            row["threshold"],
            row["model_candidate"] == "baseline_sampler",
        )

    return deepcopy(max(feasible, key=rank))

def tier30_grid() -> list[dict]:
    """Return the frozen v16 tier30 state-machine candidate grid."""
    return [
        {
            "threshold": threshold,
            "window_seconds": window_seconds,
            "ratio": ratio,
            "k_seconds": int(math.ceil(window_seconds * ratio)),
        }
        for threshold in (0.80, 0.82, 0.84)
        for window_seconds in (60, 75, 90)
        for ratio in (0.8, 0.9, 1.0)
    ]
