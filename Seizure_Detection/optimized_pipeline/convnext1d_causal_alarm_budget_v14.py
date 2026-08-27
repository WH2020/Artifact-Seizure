"""Strictly causal record-local alarm budgeting for dense ConvNeXt scores.

The policy is intentionally small and deterministic.  It does not rescore EEG
or look ahead: it admits only the first eligible decision in each above-
threshold episode, subject to a token bucket and an optional high-confidence
entry override.  All state is reset at a record boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np

from .postprocessing import Interval


@dataclass(frozen=True)
class CausalAlarmBudgetConfig:
    seizure_threshold: float
    override_threshold: float
    refill_seconds: float
    capacity: int = 1
    initial_tokens: int = 1
    minimum_consecutive: int = 1
    refractory_seconds: float = 30.0

    def __post_init__(self) -> None:
        numeric = (
            self.seizure_threshold,
            self.override_threshold,
            self.refill_seconds,
            self.refractory_seconds,
        )
        if not all(math.isfinite(float(value)) for value in numeric):
            raise ValueError("alarm-budget configuration must be finite")
        if not 0.0 <= float(self.seizure_threshold) <= 1.0:
            raise ValueError("seizure_threshold must be in [0, 1]")
        if not float(self.seizure_threshold) <= float(self.override_threshold) <= 1.0:
            raise ValueError(
                "override_threshold must be in [seizure_threshold, 1]"
            )
        if float(self.refill_seconds) <= 0.0:
            raise ValueError("refill_seconds must be positive")
        if isinstance(self.capacity, bool) or int(self.capacity) != self.capacity:
            raise ValueError("capacity must be a positive integer")
        if int(self.capacity) <= 0:
            raise ValueError("capacity must be a positive integer")
        if (
            isinstance(self.initial_tokens, bool)
            or int(self.initial_tokens) != self.initial_tokens
            or not 0 <= int(self.initial_tokens) <= int(self.capacity)
        ):
            raise ValueError("initial_tokens must be an integer in [0, capacity]")
        if (
            isinstance(self.minimum_consecutive, bool)
            or int(self.minimum_consecutive) != self.minimum_consecutive
            or int(self.minimum_consecutive) <= 0
        ):
            raise ValueError("minimum_consecutive must be a positive integer")
        if float(self.refractory_seconds) < 0.0:
            raise ValueError("refractory_seconds must be non-negative")


def _readonly(value: np.ndarray) -> np.ndarray:
    value.setflags(write=False)
    return value


def causal_alarm_budget_decisions_v14(
    probabilities: np.ndarray,
    decision_times: np.ndarray,
    config: CausalAlarmBudgetConfig,
) -> np.ndarray:
    """Return one-second notification starts using prefix-only state.

    A record starts with a full bucket.  Tokens refill continuously, while a
    notification consumes one available token.  A high-confidence *episode
    entry* may notify with an empty bucket, but still cannot bypass the causal
    refractory interval.  There is no backfill and no repeated override within
    one contiguous episode.
    """

    scores = np.asarray(probabilities)
    times = np.asarray(decision_times)
    if scores.ndim != 1 or times.ndim != 1 or scores.shape != times.shape:
        raise ValueError("probabilities and decision times must be aligned 1-D arrays")
    if not np.isfinite(scores).all() or np.any((scores < 0.0) | (scores > 1.0)):
        raise ValueError("probabilities must be finite and in [0, 1]")
    if not np.isfinite(times).all() or np.any(times < 0.0):
        raise ValueError("decision times must be finite and non-negative")
    if times.size > 1 and np.any(np.diff(times) <= 0.0):
        raise ValueError("decision times must be strictly increasing")

    decisions = np.zeros(scores.shape, dtype=np.uint8)
    if scores.size == 0:
        return _readonly(decisions)

    tokens = float(config.initial_tokens)
    last_update = float(times[0])
    last_alarm_end = -math.inf
    consecutive = 0
    for index in range(scores.size):
        now = float(times[index])
        tokens = min(
            float(config.capacity),
            tokens + (now - last_update) / float(config.refill_seconds),
        )
        last_update = now
        probability = float(scores[index])
        if probability < float(config.seizure_threshold):
            consecutive = 0
            continue
        consecutive += 1
        if consecutive != int(config.minimum_consecutive):
            continue
        refractory_ready = now + 1e-12 >= (
            last_alarm_end + float(config.refractory_seconds)
        )
        token_ready = tokens + 1e-12 >= 1.0
        override_ready = probability >= float(config.override_threshold)
        if refractory_ready and (token_ready or override_ready):
            decisions[index] = 1
            if token_ready:
                tokens = max(0.0, tokens - 1.0)
            last_alarm_end = now + 1.0
    return _readonly(decisions)


def _complete_records_for_axis(
    store: object, rows: np.ndarray
) -> list[Mapping[str, object]]:
    if rows.ndim != 1 or rows.size == 0 or np.any(rows < 0):
        raise ValueError("row axis must contain complete records")
    if rows.size > 1 and np.any(np.diff(rows) <= 0):
        raise ValueError("row axis must contain complete records in source order")
    selected: list[Mapping[str, object]] = []
    cursor = 0
    previous_stop = 0
    for raw_record in store.records:
        record = raw_record
        start = int(record["row_start"])
        stop = int(record["row_stop"])
        windows = int(record["windows"])
        if start < previous_stop or stop <= start or stop - start != windows:
            raise ValueError("store record row boundaries are invalid")
        previous_stop = stop
        if cursor >= rows.size:
            continue
        current = int(rows[cursor])
        if current >= stop:
            continue
        if current != start:
            raise ValueError("row axis must contain complete records")
        local = rows[cursor : cursor + windows]
        if local.shape != (windows,) or not np.array_equal(
            local, np.arange(start, stop, dtype=np.int64)
        ):
            raise ValueError("row axis must contain complete records")
        selected.append(record)
        cursor += windows
    if cursor != rows.size:
        raise ValueError("row axis must contain complete records from the store")
    return selected


def build_causal_alarm_budget_intervals_v14(
    store: object,
    row_indices: np.ndarray,
    probabilities: np.ndarray,
    config: CausalAlarmBudgetConfig,
) -> tuple[list[Interval], dict[str, float], list[Mapping[str, object]]]:
    """Build record-clipped one-second alarms and reset all state per record."""

    rows = np.asarray(row_indices, dtype=np.int64)
    scores = np.asarray(probabilities)
    if scores.ndim != 1 or scores.shape != rows.shape:
        raise ValueError("row indices and probabilities must be aligned")
    if not np.isfinite(scores).all() or np.any((scores < 0.0) | (scores > 1.0)):
        raise ValueError("probabilities must be finite and in [0, 1]")
    selected_records = _complete_records_for_axis(store, rows)

    alarms: list[Interval] = []
    durations: dict[str, float] = {}
    cursor = 0
    for record in selected_records:
        count = int(record["windows"])
        start = int(record["row_start"])
        stop = int(record["row_stop"])
        duration = float(record["duration_seconds"])
        record_id = str(int(record["record_code"]))
        local_starts = np.asarray(store.starts[start:stop])
        if (
            local_starts.shape != (count,)
            or not np.isfinite(local_starts).all()
            or (count > 1 and np.any(np.diff(local_starts) <= 0.0))
            or not math.isfinite(duration)
            or duration <= 0.0
            or record_id in durations
        ):
            raise ValueError("record timeline or duration is invalid")
        durations[record_id] = duration
        decisions = causal_alarm_budget_decisions_v14(
            scores[cursor : cursor + count], local_starts + 1.0, config
        )
        for local_index in np.flatnonzero(decisions).tolist():
            alarm_start = float(local_starts[local_index]) + 1.0
            alarm_end = min(alarm_start + 1.0, duration)
            if alarm_end > alarm_start:
                alarms.append(Interval(record_id, alarm_start, alarm_end))
        cursor += count
    if cursor != scores.size:
        raise RuntimeError("complete-record scan did not consume all probabilities")
    return sorted(alarms), durations, selected_records


def select_strict_diagnostic_result_v14(
    metric_rows: Sequence[Mapping[str, object]],
    *,
    minimum_event_sensitivity: float = 0.80,
    minimum_gt_10_event_sensitivity: float = 0.80,
    maximum_false_alarms_per_hour: float = 5.60,
    maximum_duty_cycle: float = 0.10,
) -> dict[str, object]:
    """Select deterministically while keeping a post-hoc scan non-promotable."""

    if not metric_rows:
        raise ValueError("metric grid must be nonempty")
    gates = {
        "minimum_event_sensitivity": float(minimum_event_sensitivity),
        "minimum_gt_10_event_sensitivity": float(
            minimum_gt_10_event_sensitivity
        ),
        "maximum_false_alarms_per_hour": float(maximum_false_alarms_per_hour),
        "maximum_duty_cycle": float(maximum_duty_cycle),
    }
    if (
        not all(math.isfinite(value) for value in gates.values())
        or not 0.0 <= gates["minimum_event_sensitivity"] <= 1.0
        or not 0.0 <= gates["minimum_gt_10_event_sensitivity"] <= 1.0
        or gates["maximum_false_alarms_per_hour"] < 0.0
        or not 0.0 <= gates["maximum_duty_cycle"] <= 1.0
    ):
        raise ValueError("strict diagnostic gates are invalid")

    normalized: list[dict[str, object]] = []
    for raw in metric_rows:
        row = dict(raw)
        values = {
            key: float(row[key])
            for key in (
                "event_sensitivity",
                "gt_10_event_sensitivity",
                "false_alarms_per_hour",
                "duty_cycle",
            )
        }
        if (
            not all(math.isfinite(value) for value in values.values())
            or not 0.0 <= values["event_sensitivity"] <= 1.0
            or not 0.0 <= values["gt_10_event_sensitivity"] <= 1.0
            or values["false_alarms_per_hour"] < 0.0
            or not 0.0 <= values["duty_cycle"] <= 1.0
        ):
            raise ValueError("metric grid contains an invalid row")
        row.update(values)
        row["gate"] = {
            "overall_sensitivity_passed": bool(
                values["event_sensitivity"] + 1e-12
                >= gates["minimum_event_sensitivity"]
            ),
            "gt_10_sensitivity_passed": bool(
                values["gt_10_event_sensitivity"] + 1e-12
                >= gates["minimum_gt_10_event_sensitivity"]
            ),
            "false_alarms_passed": bool(
                values["false_alarms_per_hour"]
                <= gates["maximum_false_alarms_per_hour"] + 1e-12
            ),
            "duty_cycle_passed": bool(
                values["duty_cycle"] <= gates["maximum_duty_cycle"] + 1e-12
            ),
        }
        row["gate"]["passed"] = bool(all(row["gate"].values()))
        normalized.append(row)

    feasible = [row for row in normalized if bool(row["gate"]["passed"])]
    if feasible:
        selected = min(
            feasible,
            key=lambda row: (
                float(row["false_alarms_per_hour"]),
                float(row["duty_cycle"]),
                -float(row["event_sensitivity"]),
                -float(row["gt_10_event_sensitivity"]),
                str(row.get("config_id", "")),
            ),
        )
        decision = "source_feasible_nonpromotable"
    else:
        selected = max(
            normalized,
            key=lambda row: (
                min(
                    float(row["event_sensitivity"]),
                    float(row["gt_10_event_sensitivity"]),
                ),
                float(row["event_sensitivity"]),
                float(row["gt_10_event_sensitivity"]),
                -float(row["false_alarms_per_hour"]),
                -float(row["duty_cycle"]),
                str(row.get("config_id", "")),
            ),
        )
        decision = "controlled_reject"
    return {
        "decision": decision,
        "promotable": False,
        "scope": "consumed_inner1_posthoc_feasibility_diagnostic_v14",
        "gates": gates,
        "evaluated_configurations": len(normalized),
        "feasible_configurations": len(feasible),
        "selected": selected,
    }
