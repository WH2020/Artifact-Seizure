"""Read-only false-alarm attribution for the frozen balanced OOF result.

This diagnostic never opens model checkpoints or waveforms and never tunes an
operating point.  It authenticates the train-only OOF artifacts, reproduces the
published operating point, attributes maximum-fusion decisions to each branch,
and evaluates a small set of explicitly non-promotable causal post-processing
counterfactuals.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
from typing import Iterable, Mapping, Sequence
import uuid

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Seizure_Detection import (  # noqa: E402
    calibrate_tusz_convnext1d_transformer_balanced_oof_v1 as balanced_calibration,
)
from Seizure_Detection import (  # noqa: E402
    calibrate_tusz_convnext1d_transformer_oof_v1 as calibration_runtime,
)
from Seizure_Detection import (  # noqa: E402
    run_tusz_convnext1d_end_to_end_single_fold as source_contract,
)
from Seizure_Detection import (  # noqa: E402
    train_tusz_convnext1d_transformer_balanced_oof_v1 as balanced_training,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end import (  # noqa: E402
    load_train_timeline_store,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_single_fold_v2 import (  # noqa: E402
    alarms_from_complete_records,
)
from Seizure_Detection.optimized_pipeline.convnext1d_oof_calibration_v1 import (  # noqa: E402
    PlattScalerV1,
    apply_platt_scaler_v1,
    load_selected_train_events_v1,
)
from Seizure_Detection.optimized_pipeline.metrics import (  # noqa: E402
    _alarm_onset_matches,
    event_metrics,
)
from Seizure_Detection.optimized_pipeline.postprocessing import (  # noqa: E402
    AlarmConfig,
    Interval,
)
from Seizure_Detection.prepare_tusz_convnext1d_nested_store import (  # noqa: E402
    FROZEN_TRAIN_EVENTS_SHA256,
)


EXPECTED_CROSSFIT_MANIFEST_SHA256 = (
    "c16e0f12710db692bcf22139164dd5eeee7c23e9cb86cf317aba5233021ff79d"
)
EXPECTED_FOLD_MANIFEST_SHA256 = {
    0: "96ce365820cc8d03701c32770d799d6cf6188fabc43085e06b1ad2f8a8c36dcf",
    1: "c8916613479fe531b8ec5a7bee74ca09254bc67a20913a4a8587db18b14522bb",
    2: "6e4e4858273b3b12765826b96bcb007cdd27f351fc3a117b65c0e2afb6fc76c5",
    3: "7e659e16829138255a7019cac04aae9aff8cadf5613f5e123f670973e8309b4d",
}
DEFAULT_INPUT_ROOT = balanced_calibration.DEFAULT_INPUT_ROOT
DEFAULT_CROSSFIT_ROOT = balanced_calibration.DEFAULT_OUTPUT
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output"
    / "convnext1d_transformer"
    / "balanced_oof_false_alarm_diagnostic_v1_seed43"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _load_json(path: Path, expected_sha256: str | None = None) -> object:
    raw = path.read_bytes()
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"JSON fingerprint mismatch: {path}")
    value = json.loads(raw.decode("utf-8"))
    return value


def _write_json(path: Path, value: object) -> None:
    path.write_bytes(_canonical(value))


def _quantiles(values: Sequence[float] | np.ndarray) -> dict[str, float | int | None]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {
            "count": 0,
            "minimum": None,
            "p25": None,
            "median": None,
            "p75": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "maximum": None,
        }
    points = np.quantile(array, [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0])
    return {
        "count": int(array.size),
        "minimum": float(points[0]),
        "p25": float(points[1]),
        "median": float(points[2]),
        "p75": float(points[3]),
        "p90": float(points[4]),
        "p95": float(points[5]),
        "p99": float(points[6]),
        "maximum": float(points[7]),
    }


def _metric_projection(metrics: Mapping[str, object]) -> dict[str, object]:
    # These diagnostics feed frozen binary decisions into the event scanner so
    # fold-specific thresholds remain exact.  A Brier score of those binary
    # decisions is not a probability-calibration statistic and must not be
    # surfaced as one.
    projection = calibration_runtime._metric_projection(metrics)
    projection.pop("probability", None)
    return projection


def _alarm_config(
    *,
    vote_window: int = 1,
    votes_required: int = 1,
    min_alarm_seconds: float = 1.0,
    merge_gap_seconds: float = 0.0,
    refractory_seconds: float = 30.0,
) -> AlarmConfig:
    return AlarmConfig(
        seizure_threshold=0.5,
        artifact_suppression=0.0,
        seizure_override_threshold=0.9,
        vote_window=vote_window,
        votes_required=votes_required,
        min_alarm_seconds=min_alarm_seconds,
        merge_gap_seconds=merge_gap_seconds,
        refractory_seconds=refractory_seconds,
    )


def _classify_alarms(
    true_events: Sequence[Interval],
    alarms: Sequence[Interval],
    *,
    tolerance_seconds: float = 30.0,
) -> dict[str, object]:
    ordered_events = sorted(true_events)
    ordered_alarms = sorted(alarms)
    alarm_indices_by_record: dict[str, list[int]] = defaultdict(list)
    alarm_starts_by_record: dict[str, list[float]] = defaultdict(list)
    events_by_record: dict[str, list[Interval]] = defaultdict(list)
    for index, alarm in enumerate(ordered_alarms):
        alarm_indices_by_record[alarm.record_id].append(index)
        alarm_starts_by_record[alarm.record_id].append(alarm.start_seconds)
    for event in ordered_events:
        events_by_record[event.record_id].append(event)

    unmatched = set(range(len(ordered_alarms)))
    detected_indices: list[int] = []
    for event in ordered_events:
        indices = alarm_indices_by_record.get(event.record_id, ())
        starts = alarm_starts_by_record.get(event.record_id, ())
        position = bisect_left(starts, event.start_seconds - tolerance_seconds)
        matched = None
        while position < len(indices):
            index = indices[position]
            if ordered_alarms[index].start_seconds >= event.end_seconds:
                break
            if index in unmatched:
                matched = index
                break
            position += 1
        if matched is not None:
            unmatched.remove(matched)
            detected_indices.append(matched)

    censored_indices: list[int] = []
    false_indices: list[int] = []
    for index in sorted(unmatched):
        alarm = ordered_alarms[index]
        if any(
            _alarm_onset_matches(event, alarm, tolerance_seconds)
            for event in events_by_record.get(alarm.record_id, ())
        ):
            censored_indices.append(index)
        else:
            false_indices.append(index)
    return {
        "alarms": ordered_alarms,
        "detected_indices": detected_indices,
        "censored_indices": censored_indices,
        "false_indices": false_indices,
    }


def _concentration(counter: Counter[str]) -> dict[str, object]:
    counts = sorted(counter.values(), reverse=True)
    total = int(sum(counts))
    entities = len(counts)
    result: dict[str, object] = {
        "entities": entities,
        "active_entities": int(sum(value > 0 for value in counts)),
        "total": total,
        "count_distribution": _quantiles(np.asarray(counts, dtype=np.float64)),
    }
    for percentage in (1, 5, 10, 20):
        take = max(1, int(math.ceil(entities * percentage / 100.0))) if entities else 0
        subtotal = int(sum(counts[:take])) if take else 0
        result[f"top_{percentage}pct_entities"] = take
        result[f"top_{percentage}pct_share"] = (
            float(subtotal / total) if total else 0.0
        )
    return result


def _positive_runs_by_record(
    store: object, rows: np.ndarray, decisions: np.ndarray
) -> np.ndarray:
    lengths: list[int] = []
    record_codes = np.asarray(store.record_codes[rows], dtype=np.int64)
    cursor = 0
    while cursor < rows.size:
        stop = cursor + 1
        while stop < rows.size and record_codes[stop] == record_codes[cursor]:
            stop += 1
        local = np.asarray(decisions[cursor:stop], dtype=np.uint8)
        positive = np.flatnonzero(local)
        if positive.size:
            boundaries = np.flatnonzero(np.diff(positive) != 1)
            starts = np.concatenate(([positive[0]], positive[boundaries + 1]))
            ends = np.concatenate((positive[boundaries], [positive[-1]]))
            lengths.extend((ends - starts + 1).astype(int).tolist())
        cursor = stop
    return np.asarray(lengths, dtype=np.int64)


def _bucket_exposure_and_false_alarm_rate(
    records: Sequence[Mapping[str, object]],
    true_events: Sequence[Interval],
    false_alarms: Sequence[Interval],
) -> list[dict[str, object]]:
    boundaries = ((0.0, 30.0), (30.0, 60.0), (60.0, 120.0), (120.0, 300.0), (300.0, math.inf))
    events_by_record: dict[str, list[Interval]] = defaultdict(list)
    false_by_record: dict[str, list[Interval]] = defaultdict(list)
    for event in true_events:
        events_by_record[event.record_id].append(event)
    for alarm in false_alarms:
        false_by_record[alarm.record_id].append(alarm)

    result: list[dict[str, object]] = []
    for lower, upper in boundaries:
        exposure = 0.0
        false_count = 0
        for record in records:
            token = str(int(record["record_code"]))
            duration = float(record["duration_seconds"])
            start = min(lower, duration)
            end = duration if math.isinf(upper) else min(upper, duration)
            if end <= start:
                continue
            seizure_intervals: list[tuple[float, float]] = []
            for event in events_by_record.get(token, ()):
                left = max(start, event.start_seconds)
                right = min(end, event.end_seconds)
                if right > left:
                    seizure_intervals.append((left, right))
            seizure_intervals.sort()
            seizure_seconds = 0.0
            current: list[float] | None = None
            for left, right in seizure_intervals:
                if current is None:
                    current = [left, right]
                elif left <= current[1]:
                    current[1] = max(current[1], right)
                else:
                    seizure_seconds += current[1] - current[0]
                    current = [left, right]
            if current is not None:
                seizure_seconds += current[1] - current[0]
            exposure += max((end - start) - seizure_seconds, 0.0)
            false_count += sum(
                start <= alarm.start_seconds < end
                for alarm in false_by_record.get(token, ())
            )
        hours = exposure / 3600.0
        result.append(
            {
                "start_seconds": lower,
                "end_seconds": None if math.isinf(upper) else upper,
                "nonseizure_hours": hours,
                "false_alarms": int(false_count),
                "false_alarms_per_hour": float(false_count / hours) if hours else 0.0,
            }
        )
    return result


def _near_event_false_alarm_counts(
    false_alarms: Sequence[Interval], true_events: Sequence[Interval]
) -> dict[str, object]:
    events_by_record: dict[str, list[Interval]] = defaultdict(list)
    for event in true_events:
        events_by_record[event.record_id].append(event)
    result = {
        "false_alarms": len(false_alarms),
        "in_records_with_any_event": 0,
        "30_to_60_seconds_before_event": 0,
        "60_to_120_seconds_before_event": 0,
        "within_30_seconds_after_event": 0,
        "within_60_seconds_after_event": 0,
        "within_120_seconds_after_event": 0,
    }
    for alarm in false_alarms:
        local = events_by_record.get(alarm.record_id, ())
        if local:
            result["in_records_with_any_event"] += 1
        before = [event.start_seconds - alarm.start_seconds for event in local if alarm.start_seconds < event.start_seconds]
        after = [alarm.start_seconds - event.end_seconds for event in local if alarm.start_seconds >= event.end_seconds]
        if before:
            distance = min(before)
            if 30.0 < distance <= 60.0:
                result["30_to_60_seconds_before_event"] += 1
            if 60.0 < distance <= 120.0:
                result["60_to_120_seconds_before_event"] += 1
        if after:
            distance = min(after)
            if distance <= 30.0:
                result["within_30_seconds_after_event"] += 1
            if distance <= 60.0:
                result["within_60_seconds_after_event"] += 1
            if distance <= 120.0:
                result["within_120_seconds_after_event"] += 1
    return {key: int(value) for key, value in result.items()}


def _evaluate_groups(
    *,
    store: object,
    rows: np.ndarray,
    decisions: np.ndarray,
    true_events: Sequence[Interval],
    record_groups: Mapping[str, str],
) -> list[dict[str, object]]:
    codes_by_group: dict[str, set[int]] = defaultdict(set)
    for record in store.records:
        record_id = str(record["record_id"])
        if record_id in record_groups and int(record["outer_fold"]) != balanced_calibration.OUTER_FOLD:
            codes_by_group[str(record_groups[record_id])].add(int(record["record_code"]))
    row_record_codes = np.asarray(store.record_codes[rows], dtype=np.int64)
    event_by_group: dict[str, list[Interval]] = defaultdict(list)
    code_to_group = {
        str(code): group for group, codes in codes_by_group.items() for code in codes
    }
    for event in true_events:
        group = code_to_group.get(event.record_id)
        if group is not None:
            event_by_group[group].append(event)
    result: list[dict[str, object]] = []
    for group in sorted(codes_by_group):
        codes = codes_by_group[group]
        mask = np.isin(row_record_codes, np.fromiter(sorted(codes), dtype=np.int64))
        group_rows = rows[mask]
        group_decisions = decisions[mask]
        metrics = calibration_runtime._evaluate_operating_point(
            store,
            group_rows,
            group_decisions,
            true_events=event_by_group[group],
            alarm_config=_alarm_config(),
            include_per_patient=False,
        )
        result.append(
            {
                "group": group,
                "records": int(metrics["records"]),
                "timeline_rows": int(metrics["timeline_rows"]),
                **_metric_projection(metrics),
            }
        )
    return result


def _window_attribution_by_group(
    *,
    store: object,
    rows: np.ndarray,
    labels: np.ndarray,
    convnext_decisions: np.ndarray,
    transformer_decisions: np.ndarray,
    record_groups: Mapping[str, str],
) -> list[dict[str, object]]:
    group_by_code = {
        int(record["record_code"]): str(record_groups[str(record["record_id"])])
        for record in store.records
        if str(record["record_id"]) in record_groups
    }
    row_codes = np.asarray(store.record_codes[rows], dtype=np.int64)
    result: list[dict[str, object]] = []
    for group in sorted(set(group_by_code.values())):
        codes = np.fromiter(
            sorted(code for code, value in group_by_code.items() if value == group),
            dtype=np.int64,
        )
        mask = np.isin(row_codes, codes)
        local_labels = labels[mask]
        conv = np.asarray(convnext_decisions[mask], dtype=bool)
        trans = np.asarray(transformer_decisions[mask], dtype=bool)
        negative = local_labels == 0
        positive = local_labels == 1
        result.append(
            {
                "group": group,
                "rows": int(np.sum(mask)),
                "positive_rows": int(np.sum(positive)),
                "negative_rows": int(np.sum(negative)),
                "convnext_only_negative_windows": int(np.sum(negative & conv & ~trans)),
                "transformer_only_negative_windows": int(np.sum(negative & ~conv & trans)),
                "both_negative_windows": int(np.sum(negative & conv & trans)),
                "convnext_only_positive_windows": int(np.sum(positive & conv & ~trans)),
                "transformer_only_positive_windows": int(np.sum(positive & ~conv & trans)),
                "both_positive_windows": int(np.sum(positive & conv & trans)),
            }
        )
    return result


def _validate_complete_leads() -> dict[str, object]:
    packed_manifest = _load_json(
        balanced_training.DEFAULT_PACKED_MANIFEST,
        balanced_training.PACKED_MANIFEST_SHA256,
    )
    fallback_manifest = _load_json(
        balanced_training.DEFAULT_FALLBACK_MANIFEST,
        balanced_training.FALLBACK_MANIFEST_SHA256,
    )
    if not isinstance(packed_manifest, dict) or not isinstance(fallback_manifest, dict):
        raise ValueError("signal manifests are invalid")
    packed_root = balanced_training.DEFAULT_PACKED_MANIFEST.parent
    lead_descriptor = packed_manifest["index_columns"]["lead_mask"]
    lead_path = packed_root / str(lead_descriptor["path"])
    if _sha256(lead_path) != str(lead_descriptor["sha256"]):
        raise ValueError("packed lead-mask fingerprint mismatch")
    packed_masks = np.load(lead_path, mmap_mode="r", allow_pickle=False)
    packed_active = np.sum(np.asarray(packed_masks, dtype=np.uint8), axis=1)
    fallback_rows = fallback_manifest.get("records", ())
    fallback_active = np.asarray(
        [sum(int(value) for value in row["lead_mask"]) for row in fallback_rows],
        dtype=np.int64,
    )
    return {
        "packed_records": int(packed_active.size),
        "fallback_records": int(fallback_active.size),
        "packed_active_lead_distribution": {
            str(int(key)): int(value)
            for key, value in zip(*np.unique(packed_active, return_counts=True))
        },
        "fallback_active_lead_distribution": {
            str(int(key)): int(value)
            for key, value in zip(*np.unique(fallback_active, return_counts=True))
        },
        "missing_lead_records": int(np.sum(packed_active < 8) + np.sum(fallback_active < 8)),
        "waveform_payloads_opened": False,
    }


def run(
    output_dir: Path = DEFAULT_OUTPUT,
    *,
    input_root: Path = DEFAULT_INPUT_ROOT,
    crossfit_root: Path = DEFAULT_CROSSFIT_ROOT,
) -> dict[str, object]:
    output = Path(output_dir).resolve()
    input_root = Path(input_root).resolve()
    crossfit_root = Path(crossfit_root).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite diagnostic: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    store = None
    try:
        cross_manifest_path = crossfit_root / "manifest.json"
        cross_manifest = _load_json(
            cross_manifest_path, EXPECTED_CROSSFIT_MANIFEST_SHA256
        )
        if not isinstance(cross_manifest, dict):
            raise ValueError("crossfit manifest is invalid")
        result_path = crossfit_root / "result.json"
        if _sha256(result_path) != cross_manifest["artifacts_sha256"]["result.json"]:
            raise ValueError("crossfit result fingerprint mismatch")
        cross_result = _load_json(result_path)
        if not isinstance(cross_result, dict):
            raise ValueError("crossfit result is invalid")

        used_fold_sha256: dict[str, dict[str, str]] = {}
        fold_arrays: dict[int, dict[str, np.ndarray]] = {}
        stage_results: dict[int, Mapping[str, object]] = {}
        for fold in balanced_calibration.INNER_FOLDS:
            root = input_root / f"inner{fold}"
            manifest_path = root / "manifest.json"
            manifest = _load_json(
                manifest_path, EXPECTED_FOLD_MANIFEST_SHA256[fold]
            )
            if not isinstance(manifest, dict):
                raise ValueError(f"fold {fold} manifest is invalid")
            stage_result_path = root / "result.json"
            stage_result_sha256 = _sha256(stage_result_path)
            if stage_result_sha256 != manifest["artifacts_sha256"]["result.json"]:
                raise ValueError(f"fold {fold} result fingerprint mismatch")
            stage_result = _load_json(stage_result_path)
            if not isinstance(stage_result, dict):
                raise ValueError(f"fold {fold} result is invalid")
            stage_results[fold] = stage_result
            used_fold_sha256[str(fold)] = {}
            used_fold_sha256[str(fold)]["result.json"] = stage_result_sha256
            values: dict[str, np.ndarray] = {}
            for name, key in (
                ("rows", "row_indices.i64.npy"),
                ("convnext", "convnext_probabilities.f32.npy"),
                ("transformer", "transformer_probabilities.f32.npy"),
                ("fused", "fused_probabilities.f32.npy"),
            ):
                path = root / key
                digest = _sha256(path)
                if digest != manifest["artifacts_sha256"][key]:
                    raise ValueError(f"fold {fold} artifact fingerprint mismatch: {key}")
                used_fold_sha256[str(fold)][key] = digest
                values[name] = np.load(path, mmap_mode="r", allow_pickle=False)
            fold_arrays[fold] = values

        official_rows = np.load(
            crossfit_root / "row_indices.i64.npy", mmap_mode="r", allow_pickle=False
        )
        official_probabilities = np.load(
            crossfit_root / "crossfit_calibrated_probabilities.f32.npy",
            mmap_mode="r",
            allow_pickle=False,
        )
        official_decisions = np.load(
            crossfit_root / "crossfit_decisions.u8.npy",
            mmap_mode="r",
            allow_pickle=False,
        )
        for filename, value in (
            ("row_indices.i64.npy", official_rows),
            ("crossfit_calibrated_probabilities.f32.npy", official_probabilities),
            ("crossfit_decisions.u8.npy", official_decisions),
        ):
            if _sha256(crossfit_root / filename) != cross_manifest["artifacts_sha256"][filename]:
                raise ValueError(f"crossfit artifact fingerprint mismatch: {filename}")
            if value.shape != official_rows.shape:
                raise ValueError(f"crossfit artifact shape mismatch: {filename}")

        store = load_train_timeline_store(
            balanced_training.DEFAULT_TIMELINE_STORE,
            expected_schema_sha256=balanced_training.TIMELINE_SCHEMA_SHA256,
        )
        labels = np.asarray(store.labels[official_rows], dtype=np.uint8)
        branch_decisions = {
            "convnext": np.zeros(official_rows.size, dtype=np.uint8),
            "transformer": np.zeros(official_rows.size, dtype=np.uint8),
        }
        attribution_by_fold: dict[str, object] = {}
        filled = np.zeros(official_rows.size, dtype=bool)
        for fold in balanced_calibration.INNER_FOLDS:
            arrays = fold_arrays[fold]
            rows = np.asarray(arrays["rows"], dtype=np.int64)
            positions = np.searchsorted(official_rows, rows)
            if (
                np.any(positions >= official_rows.size)
                or not np.array_equal(official_rows[positions], rows)
                or np.any(filled[positions])
            ):
                raise ValueError(f"fold {fold} row axis mismatch")
            filled[positions] = True
            convnext = np.asarray(arrays["convnext"], dtype=np.float32)
            transformer = np.asarray(arrays["transformer"], dtype=np.float32)
            fused = np.asarray(arrays["fused"], dtype=np.float32)
            if not np.array_equal(fused, np.maximum(convnext, transformer)):
                raise ValueError(f"fold {fold} maximum fusion mismatch")
            route = cross_result["crossfit"][str(fold)]
            calibrator = route["calibrator"]
            scaler = PlattScalerV1(
                slope=float(calibrator["slope"]),
                intercept=float(calibrator["intercept"]),
                epsilon=float(calibrator["epsilon"]),
                l2=float(calibrator["l2"]),
                iterations=int(calibrator["iterations"]),
                converged=bool(calibrator["converged"]),
                training_rows=int(calibrator["training_rows"]),
                positive_rows=int(calibrator["positive_rows"]),
                objective=float(calibrator["objective"]),
            )
            threshold = float(route["selection"]["threshold"])
            calibrated_convnext = apply_platt_scaler_v1(convnext, scaler)
            calibrated_transformer = apply_platt_scaler_v1(transformer, scaler)
            calibrated_fused = np.maximum(calibrated_convnext, calibrated_transformer)
            if not np.allclose(
                calibrated_fused,
                np.asarray(official_probabilities[positions]),
                rtol=0.0,
                atol=2e-7,
            ):
                raise ValueError(f"fold {fold} calibrated fusion mismatch")
            conv_decision = np.asarray(calibrated_convnext >= threshold, dtype=np.uint8)
            transformer_decision = np.asarray(
                calibrated_transformer >= threshold, dtype=np.uint8
            )
            fused_decision = np.bitwise_or(conv_decision, transformer_decision)
            if not np.array_equal(fused_decision, official_decisions[positions]):
                raise ValueError(f"fold {fold} official decision mismatch")
            branch_decisions["convnext"][positions] = conv_decision
            branch_decisions["transformer"][positions] = transformer_decision
            local_labels = labels[positions]
            masks = {
                "convnext_only": (conv_decision == 1) & (transformer_decision == 0),
                "transformer_only": (conv_decision == 0) & (transformer_decision == 1),
                "both": (conv_decision == 1) & (transformer_decision == 1),
                "neither": (conv_decision == 0) & (transformer_decision == 0),
            }
            attribution_by_fold[str(fold)] = {
                "rows": int(rows.size),
                "positive_rows": int(np.sum(local_labels == 1)),
                "negative_rows": int(np.sum(local_labels == 0)),
                "threshold": threshold,
                "counts": {
                    key: {
                        "positive_windows": int(np.sum(mask & (local_labels == 1))),
                        "negative_windows": int(np.sum(mask & (local_labels == 0))),
                    }
                    for key, mask in masks.items()
                },
            }
        if not np.all(filled):
            raise ValueError("fold union did not fill the official axis")

        selected_record_codes = set(
            int(value) for value in np.unique(store.record_codes[official_rows])
        )
        selected_records_by_id = {
            str(record["record_id"]): (
                str(record["patient_id"]),
                int(record["record_code"]),
                float(record["duration_seconds"]),
            )
            for record in store.records
            if int(record["record_code"]) in selected_record_codes
        }
        known_record_patients = {
            str(record["record_id"]): str(record["patient_id"])
            for record in store.records
        }
        true_events, truth_audit = load_selected_train_events_v1(
            source_contract.DEFAULT_TRAIN_EVENTS,
            expected_sha256=FROZEN_TRAIN_EVENTS_SHA256,
            selected_records=selected_records_by_id,
            known_record_patients=known_record_patients,
        )

        formal_metrics = calibration_runtime._evaluate_operating_point(
            store,
            official_rows,
            official_decisions,
            true_events=true_events,
            alarm_config=_alarm_config(),
            include_per_patient=False,
        )
        published = cross_result["pooled"]["projection"]
        reproduced = _metric_projection(formal_metrics)
        for key in ("event_sensitivity", "false_alarms_per_hour", "duty_cycle"):
            if not math.isclose(float(reproduced[key]), float(published[key]), rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(f"published metric reproduction mismatch: {key}")

        both_decisions = np.bitwise_and(
            branch_decisions["convnext"], branch_decisions["transformer"]
        )
        branch_metrics: dict[str, object] = {}
        for name, decisions in (
            ("convnext_only_model", branch_decisions["convnext"]),
            ("transformer_only_model", branch_decisions["transformer"]),
            ("maximum_fusion_official", np.asarray(official_decisions)),
            ("agreement_and_counterfactual", both_decisions),
        ):
            metrics = calibration_runtime._evaluate_operating_point(
                store,
                official_rows,
                decisions,
                true_events=true_events,
                alarm_config=_alarm_config(),
                include_per_patient=False,
            )
            branch_metrics[name] = {
                **_metric_projection(metrics),
                "alarm_count": int(metrics["alarm_count"]),
                "window": metrics["window"],
            }

        negative = labels == 0
        positive = labels == 1
        conv = branch_decisions["convnext"].astype(bool)
        trans = branch_decisions["transformer"].astype(bool)
        contribution_counts = {
            "convnext_only": {
                "negative_windows": int(np.sum(negative & conv & ~trans)),
                "positive_windows": int(np.sum(positive & conv & ~trans)),
            },
            "transformer_only": {
                "negative_windows": int(np.sum(negative & ~conv & trans)),
                "positive_windows": int(np.sum(positive & ~conv & trans)),
            },
            "both": {
                "negative_windows": int(np.sum(negative & conv & trans)),
                "positive_windows": int(np.sum(positive & conv & trans)),
            },
            "neither": {
                "negative_windows": int(np.sum(negative & ~conv & ~trans)),
                "positive_windows": int(np.sum(positive & ~conv & ~trans)),
            },
        }
        fused_negative_positive = sum(
            contribution_counts[key]["negative_windows"]
            for key in ("convnext_only", "transformer_only", "both")
        )
        fused_true_positive = sum(
            contribution_counts[key]["positive_windows"]
            for key in ("convnext_only", "transformer_only", "both")
        )
        for key in ("convnext_only", "transformer_only", "both"):
            contribution_counts[key]["share_of_fused_negative_positive_windows"] = float(
                contribution_counts[key]["negative_windows"] / fused_negative_positive
            )
            contribution_counts[key]["share_of_fused_true_positive_windows"] = float(
                contribution_counts[key]["positive_windows"] / fused_true_positive
            )

        alarms, durations, selected_records = alarms_from_complete_records(
            store, official_rows, official_decisions, _alarm_config()
        )
        classes = _classify_alarms(true_events, alarms)
        false_alarms = [classes["alarms"][index] for index in classes["false_indices"]]
        censored_alarms = [classes["alarms"][index] for index in classes["censored_indices"]]
        detected_alarms = [classes["alarms"][index] for index in classes["detected_indices"]]
        if (
            len(false_alarms) != int(formal_metrics["event"]["false_alarms"])
            or len(censored_alarms) != int(formal_metrics["event"]["censored_alarms"])
            or len(detected_alarms) != int(formal_metrics["event"]["detected_events"])
        ):
            raise ValueError("alarm attribution does not reproduce event metrics")

        record_by_token = {
            str(int(record["record_code"])): record for record in selected_records
        }
        false_by_record = Counter(alarm.record_id for alarm in false_alarms)
        false_by_patient = Counter(
            str(record_by_token[alarm.record_id]["patient_id"])
            for alarm in false_alarms
        )
        all_record_counter = Counter(
            {str(int(record["record_code"])): 0 for record in selected_records}
        )
        all_record_counter.update(false_by_record)
        all_patient_counter = Counter(
            {str(record["patient_id"]): 0 for record in selected_records}
        )
        all_patient_counter.update(false_by_patient)
        false_durations = np.asarray(
            [alarm.end_seconds - alarm.start_seconds for alarm in false_alarms],
            dtype=np.float64,
        )
        raw_run_lengths = _positive_runs_by_record(
            store, official_rows, official_decisions
        )

        postprocessing_configs = {
            "official_1of1_min1_merge0_ref30": _alarm_config(),
            "min_duration_2s": _alarm_config(min_alarm_seconds=2.0),
            "causal_2of3": _alarm_config(vote_window=3, votes_required=2),
            "causal_3of5": _alarm_config(vote_window=5, votes_required=3),
            "merge_gap_5s": _alarm_config(merge_gap_seconds=5.0),
            "refractory_60s": _alarm_config(refractory_seconds=60.0),
            "causal_2of3_merge5": _alarm_config(
                vote_window=3, votes_required=2, merge_gap_seconds=5.0
            ),
        }
        postprocessing_counterfactuals: dict[str, object] = {}
        for name, config in postprocessing_configs.items():
            metrics = calibration_runtime._evaluate_operating_point(
                store,
                official_rows,
                official_decisions,
                true_events=true_events,
                alarm_config=config,
                include_per_patient=False,
            )
            postprocessing_counterfactuals[name] = {
                **_metric_projection(metrics),
                "alarm_count": int(metrics["alarm_count"]),
                "promotable": False,
            }

        audit = _load_json(
            source_contract.DEFAULT_TRAIN_AUDIT,
            source_contract.FROZEN_SOURCE_SHA256["train_audit"],
        )
        if not isinstance(audit, dict) or not isinstance(audit.get("records"), list):
            raise ValueError("train audit is invalid")
        sample_rate_groups = {
            str(row["record_id"]): str(float(row["source_sampling_rate_hz"]))
            for row in audit["records"]
        }
        montage_groups = {
            str(row["record_id"]): str(row["source_montage"])
            for row in audit["records"]
        }
        montage_sampling_groups = {
            record_id: f"{montage_groups[record_id]}|{sample_rate_groups[record_id]}Hz"
            for record_id in montage_groups.keys() & sample_rate_groups.keys()
        }

        training_sampling_audit: dict[str, object] = {}
        total_positive_rows = int(np.sum(positive))
        total_negative_rows = int(np.sum(negative))
        for fold in balanced_calibration.INNER_FOLDS:
            held_rows = np.asarray(fold_arrays[fold]["rows"], dtype=np.int64)
            held_positions = np.searchsorted(official_rows, held_rows)
            held_labels = labels[held_positions]
            training_positive_rows = total_positive_rows - int(np.sum(held_labels == 1))
            training_negative_rows = total_negative_rows - int(np.sum(held_labels == 0))
            sample_plan = stage_results[fold]["sample_plan"]
            sampled_positive = int(sample_plan["positive_rows"])
            sampled_negative = int(sample_plan["negative_rows"])
            training_sampling_audit[str(fold)] = {
                "epochs": int(stage_results[fold]["run_contract"]["epochs"]),
                "training_positive_timeline_rows": training_positive_rows,
                "training_negative_timeline_rows": training_negative_rows,
                "sampled_positive_rows": sampled_positive,
                "sampled_negative_rows": sampled_negative,
                "sampled_rows": int(sample_plan["rows"]),
                "sampled_positive_prevalence": float(
                    sampled_positive / int(sample_plan["rows"])
                ),
                "timeline_positive_prevalence": float(
                    training_positive_rows
                    / (training_positive_rows + training_negative_rows)
                ),
                "positive_row_coverage_per_epoch": float(
                    sampled_positive / training_positive_rows
                ),
                "negative_row_coverage_per_epoch": float(
                    sampled_negative / training_negative_rows
                ),
                "sampled_records": int(sample_plan["sampled_records"]),
                "sampled_patients": int(sample_plan["sampled_patients"]),
                "background_negative_per_record": int(
                    stage_results[fold]["sampling_config"]["background_negative_per_record"]
                ),
                "maximum_negative_per_record": int(
                    stage_results[fold]["sampling_config"]["max_negative_per_record"]
                ),
                "training_objective": str(
                    stage_results[fold]["run_contract"]["training_objective"]
                ),
            }

        crossfit_distribution_shift = {}
        for fold in balanced_calibration.INNER_FOLDS:
            route = cross_result["crossfit"][str(fold)]
            crossfit_distribution_shift[str(fold)] = {
                "source_folds": route["source_folds"],
                "threshold": float(route["selection"]["threshold"]),
                "source_gate_passed": bool(route["selection"]["joint_gate_passed"]),
                "source_event_sensitivity": float(route["selection"]["event_sensitivity"]),
                "source_false_alarms_per_hour": float(
                    route["selection"]["false_alarms_per_hour"]
                ),
                "source_duty_cycle": float(route["selection"]["duty_cycle"]),
                "target_event_sensitivity": float(
                    route["target_projection"]["event_sensitivity"]
                ),
                "target_false_alarms_per_hour": float(
                    route["target_projection"]["false_alarms_per_hour"]
                ),
                "target_duty_cycle": float(route["target_projection"]["duty_cycle"]),
            }

        montage_branch_attribution = _window_attribution_by_group(
            store=store,
            rows=np.asarray(official_rows),
            labels=labels,
            convnext_decisions=branch_decisions["convnext"],
            transformer_decisions=branch_decisions["transformer"],
            record_groups=montage_groups,
        )
        fold_montage_branch_attribution = {}
        for fold in balanced_calibration.INNER_FOLDS:
            fold_rows = np.asarray(fold_arrays[fold]["rows"], dtype=np.int64)
            fold_positions = np.searchsorted(official_rows, fold_rows)
            fold_montage_branch_attribution[str(fold)] = [
                row
                for row in _window_attribution_by_group(
                    store=store,
                    rows=fold_rows,
                    labels=labels[fold_positions],
                    convnext_decisions=branch_decisions["convnext"][fold_positions],
                    transformer_decisions=branch_decisions["transformer"][fold_positions],
                    record_groups=montage_groups,
                )
                if int(row["rows"]) > 0
            ]

        result = {
            "schema_version": "convnext1d_balanced_oof_false_alarm_diagnostic_v1",
            "scope": "train_only_outer2_training_balanced_oof_posthoc_non_promotable_v1",
            "decision": "diagnostic_complete_no_model_promotion",
            "promotable": False,
            "source_split": "train",
            "outer_fold": balanced_calibration.OUTER_FOLD,
            "outer_held_accessed": False,
            "dev_eval_accessed": False,
            "xgboost_accessed": False,
            "tcn_accessed": False,
            "model_checkpoints_opened": False,
            "waveforms_opened": False,
            "thresholds_tuned": False,
            "postprocessing_counterfactuals_promotable": False,
            "metric_definition": {
                "false_alarm": "unmatched causal alarm onset outside every official event onset match interval",
                "early_detection_tolerance_seconds": 30.0,
                "grain": "one_second_complete_record_timeline",
                "formal_postprocessing": "causal_1of1_min1_merge0_refractory30",
            },
            "axis": {
                "rows": int(official_rows.size),
                "positive_rows": int(np.sum(positive)),
                "negative_rows": int(np.sum(negative)),
                "patients": int(np.unique(store.patient_codes[official_rows]).size),
                "records": len(selected_records),
                "events": len(true_events),
            },
            "formal_reproduction": reproduced,
            "probability_separation": {
                "positive_window_probability": _quantiles(official_probabilities[positive]),
                "negative_window_probability": _quantiles(official_probabilities[negative]),
                "negative_window_false_positive_rate": float(
                    fused_negative_positive / int(np.sum(negative))
                ),
                "positive_window_true_positive_rate": float(
                    fused_true_positive / int(np.sum(positive))
                ),
                "positive_decision_precision": float(
                    fused_true_positive / (fused_true_positive + fused_negative_positive)
                ),
            },
            "branch_window_attribution": {
                "pooled": contribution_counts,
                "by_fold": attribution_by_fold,
                "by_montage": montage_branch_attribution,
                "by_fold_and_montage": fold_montage_branch_attribution,
            },
            "branch_operating_points": branch_metrics,
            "training_sampling_audit": training_sampling_audit,
            "crossfit_distribution_shift": crossfit_distribution_shift,
            "alarm_fragmentation": {
                "raw_positive_runs_before_refractory": int(raw_run_lengths.size),
                "raw_positive_run_length_seconds": _quantiles(raw_run_lengths),
                "accepted_alarms": len(alarms),
                "detected_alarm_onsets": len(detected_alarms),
                "censored_alarm_onsets": len(censored_alarms),
                "false_alarm_onsets": len(false_alarms),
                "false_alarm_duration_seconds": _quantiles(false_durations),
                "false_alarm_duration_at_most_1s_share": float(np.mean(false_durations <= 1.0)),
                "false_alarm_duration_at_most_2s_share": float(np.mean(false_durations <= 2.0)),
                "false_alarm_duration_at_most_5s_share": float(np.mean(false_durations <= 5.0)),
                "false_alarm_record_concentration": _concentration(all_record_counter),
                "false_alarm_patient_concentration": _concentration(all_patient_counter),
                "near_event": _near_event_false_alarm_counts(false_alarms, true_events),
                "record_time_buckets": _bucket_exposure_and_false_alarm_rate(
                    selected_records, true_events, false_alarms
                ),
            },
            "postprocessing_counterfactuals": postprocessing_counterfactuals,
            "source_sampling_rate_groups": _evaluate_groups(
                store=store,
                rows=np.asarray(official_rows),
                decisions=np.asarray(official_decisions),
                true_events=true_events,
                record_groups=sample_rate_groups,
            ),
            "source_montage_groups": _evaluate_groups(
                store=store,
                rows=np.asarray(official_rows),
                decisions=np.asarray(official_decisions),
                true_events=true_events,
                record_groups=montage_groups,
            ),
            "source_montage_sampling_groups": _evaluate_groups(
                store=store,
                rows=np.asarray(official_rows),
                decisions=np.asarray(official_decisions),
                true_events=true_events,
                record_groups=montage_sampling_groups,
            ),
            "lead_completeness": _validate_complete_leads(),
            "truth_audit": truth_audit,
            "source_sha256": {
                "crossfit_manifest.json": EXPECTED_CROSSFIT_MANIFEST_SHA256,
                "crossfit_result.json": cross_manifest["artifacts_sha256"]["result.json"],
                "fold_manifests": {
                    str(key): value for key, value in EXPECTED_FOLD_MANIFEST_SHA256.items()
                },
                "fold_arrays": used_fold_sha256,
                "timeline_schema.json": balanced_training.TIMELINE_SCHEMA_SHA256,
                "train_events.csv": FROZEN_TRAIN_EVENTS_SHA256,
                "train_audit.json": source_contract.FROZEN_SOURCE_SHA256["train_audit"],
                "packed_manifest.json": balanced_training.PACKED_MANIFEST_SHA256,
                "fallback_manifest.json": balanced_training.FALLBACK_MANIFEST_SHA256,
            },
        }

        result_path_out = staging / "diagnostic.json"
        _write_json(result_path_out, result)
        manifest = {
            "schema_version": "convnext1d_balanced_oof_false_alarm_diagnostic_artifact_v1",
            "scope": result["scope"],
            "decision": result["decision"],
            "promotable": False,
            "artifacts_sha256": {"diagnostic.json": _sha256(result_path_out)},
        }
        _write_json(staging / "manifest.json", manifest)
        os.replace(staging, output)
        return result
    except BaseException:
        if store is not None:
            store.close()
        if staging.exists():
            shutil.rmtree(staging)
        raise
    finally:
        if store is not None:
            store.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--crossfit-root", type=Path, default=DEFAULT_CROSSFIT_ROOT)
    parser.add_argument("--dry-run-contract", action="store_true")
    args = parser.parse_args(argv)
    if args.dry_run_contract:
        print(
            _canonical(
                {
                    "scope": "train_only_outer2_training_balanced_oof_posthoc_non_promotable_v1",
                    "promotable": False,
                    "outer_held_accessed": False,
                    "dev_eval_accessed": False,
                    "xgboost_accessed": False,
                    "tcn_accessed": False,
                    "waveforms_opened": False,
                    "thresholds_tuned": False,
                }
            ).decode("utf-8")
        )
        return 0
    result = run(args.output, input_root=args.input_root, crossfit_root=args.crossfit_root)
    print(_canonical({"decision": result["decision"], "output": str(args.output.resolve())}).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
