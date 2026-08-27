"""Train-only ConvNeXt duration-recall matched-control ablation on source fold 3.

Folds 1 and 2 are the only training partitions.  Fold 3 is the development
partition.  Fold 0 and the outer holdout remain sealed.  A baseline threshold
is frozen before duration-aware fine-tuning and is then applied unchanged, so
an apparent gain cannot be manufactured by retuning the operating point.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import csv
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
from typing import Mapping, Sequence
import uuid

import numpy as np
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Seizure_Detection import run_tusz_convnext1d_end_to_end_single_fold as source_contract
from Seizure_Detection import train_tusz_convnext1d_transformer_balanced_oof_v1 as balanced
from Seizure_Detection.optimized_pipeline import convnext1d_end_to_end_run_support_v3 as source_loader
from Seizure_Detection.optimized_pipeline.convnext1d_balanced_inner_oof_v1 import (
    build_restricted_event_balanced_sample_plan_v1,
)
from Seizure_Detection.optimized_pipeline.convnext1d_bce_training_audit_v1 import (
    BCE_OBJECTIVE_NAME,
    train_model_from_sample_plan_bce_audited_v1,
)
from Seizure_Detection.optimized_pipeline.convnext1d_duration_recall_sampling_v9 import (
    DurationRecallSamplingConfigV9,
    build_duration_recall_sample_plan_v9,
    derive_duration_recall_route_v9,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end import (
    CausalConvNeXt1DEndToEnd,
    EndToEndConvNeXtConfig,
    load_train_timeline_store,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_sampling_v3 import (
    EventBalancedSamplingConfigV3,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_single_fold_v2 import (
    alarms_from_complete_records,
    evaluate_timeline_partition,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_single_fold_v3 import (
    score_records_dense_streaming,
)
from Seizure_Detection.optimized_pipeline.convnext1d_packed_builder_compat_v1 import (
    load_packed_signal_source_focal_compat_v1,
)
from Seizure_Detection.optimized_pipeline.metrics import event_metrics
from Seizure_Detection.optimized_pipeline.postprocessing import AlarmConfig, Interval
from Seizure_Detection.prepare_tusz_convnext1d_nested_store import (
    FROZEN_TRAIN_EVENTS_SHA256,
    TRAIN_EVENT_COLUMNS,
)


SCOPE = "train_only_folds12_to_fold3_convnext_duration_recall_ablation_v9"
SEED = 43
EARLY_TOLERANCE_SECONDS = 30.0
FALSE_ALARMS_PER_HOUR_BUDGET = 5.6
HARD_RSS_DELTA_BYTES = 512 * 1024 * 1024
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output"
    / "convnext1d_duration_recall"
    / "fold3_matched_control_v9_seed43"
)


def build_dry_run_contract() -> dict[str, object]:
    return {
        "schema_version": "convnext1d_duration_recall_contract_v9",
        "scope": SCOPE,
        "source_split": "train",
        "outer_fold": 2,
        "training_inner_folds": [1, 2],
        "validation_inner_fold": 3,
        "sealed_inner_fold": 0,
        "fold0_labels_waveforms_probabilities_accessed": False,
        "outer_held_labels_waveforms_truth_accessed": False,
        "baseline": {
            "epochs": 1,
            "batch_size": 8,
            "learning_rate": 1e-3,
            "weight_decay": 1e-4,
            "positive_samples_per_run": 3,
            "short_event_weight": 2.0,
            "medium_event_weight": 1.5,
        },
        "duration_finetune": {
            "epochs": 1,
            "batch_size": 8,
            "learning_rate": 3e-4,
            "weight_decay": 1e-4,
            "anchors_by_duration": {
                "le_10": 3,
                "10_30": 6,
                "30_60": 9,
                "gt_60": 12,
            },
            "weights_by_duration": {
                "le_10": 1.0,
                "10_30": 1.25,
                "30_60": 1.5,
                "gt_60": 1.75,
            },
        },
        "threshold_policy": "freeze_on_baseline_then_apply_unchanged_to_duration_model",
        "threshold_selection": (
            "maximize_gt10_sensitivity_under_fa_h_le_5p6_and_duty_le_0p10"
        ),
        "primary_metric": "event_sensitivity_duration_gt_10_seconds",
        "ten_to_thirty_seconds_noninferiority_required": True,
        "false_alarms_per_hour_budget": FALSE_ALARMS_PER_HOUR_BUDGET,
        "dense_scoring_chunk_seconds": 300,
        "strictly_causal": True,
        "future_dependency_samples": 0,
        "candidate_gate_used": False,
        "xgboost_accessed": False,
        "tcn_accessed": False,
        "transformer_accessed": False,
        "dev_eval_accessed": False,
        "require_guard_present": False,
        "promotable": False,
        "hard_rss_delta_limit_bytes_exclusive": HARD_RSS_DELTA_BYTES,
    }


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(_canonical(value))
        handle.flush()
        os.fsync(handle.fileno())


def _write_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        np.save(handle, np.asarray(value), allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())


def _progress(phase: str, **values: object) -> None:
    print(_canonical({"phase": phase, **values}).decode("utf-8"), flush=True)


def _record_code_map(store: object) -> dict[str, tuple[int, ...]]:
    result: dict[str, list[int]] = {}
    for record in store.records:
        result.setdefault(str(record["patient_id"]), []).append(int(record["record_code"]))
    return {patient: tuple(values) for patient, values in result.items()}


def _load_authenticated_json(path: Path, expected_sha256: str, label: str) -> dict[str, object]:
    if not path.is_file() or _sha256(path) != expected_sha256:
        raise ValueError(f"{label} fingerprint mismatch")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{label} is not an object")
    return value


def _prepare_plans():
    preparation = _load_authenticated_json(
        balanced.BALANCED_PREPARATION_MANIFEST,
        balanced.BALANCED_PREPARATION_MANIFEST_SHA256,
        "balanced preparation manifest",
    )
    if (
        preparation.get("status") != "complete"
        or preparation.get("source_split") != "train"
        or preparation.get("outer_held_truth_used") is not False
    ):
        raise ValueError("balanced preparation contract is invalid")
    fold_manifest = _load_authenticated_json(
        balanced.BALANCED_MANIFEST,
        balanced.BALANCED_MANIFEST_SHA256,
        "balanced fold manifest",
    )
    store = load_train_timeline_store(
        balanced.DEFAULT_TIMELINE_STORE,
        expected_schema_sha256=balanced.TIMELINE_SCHEMA_SHA256,
    )
    try:
        inner_assignment, outer_training, outer_held = source_contract._validate_outer_manifest(
            fold_manifest, store
        )
        patient_codes = source_contract._patient_code_map(store)
        route = derive_duration_recall_route_v9(
            inner_assignment=inner_assignment,
            outer_training=outer_training,
            outer_held=outer_held,
            patient_codes=patient_codes,
            record_codes=_record_code_map(store),
        )
        if (
            len(route.train_patients) != 280
            or len(route.validation_patients) != 140
            or len(route.sealed_fold0_patients) != 140
            or len(route.outer_held_patients) != 19
        ):
            raise RuntimeError("duration-recall patient counts drifted")
        all_codes = set(patient_codes.values())
        held_codes = all_codes - set(route.train_codes)
        baseline_config = EventBalancedSamplingConfigV3(
            seed=SEED,
            positive_samples_per_run=3,
            max_negative_per_record=24,
            background_negative_per_record=1,
            negative_to_positive_ratio=2.0,
            short_event_weight=2.0,
            medium_event_weight=1.5,
        )
        baseline_plan = build_restricted_event_balanced_sample_plan_v1(
            store.labels,
            store.patient_codes,
            store.record_codes,
            store.outer_folds,
            train_patient_codes=set(route.train_codes),
            held_patient_codes=held_codes,
            config=baseline_config,
        )
        duration_config = DurationRecallSamplingConfigV9(seed=SEED)
        duration_plan = build_duration_recall_sample_plan_v9(
            store.labels,
            store.patient_codes,
            store.record_codes,
            store.outer_folds,
            train_patient_codes=set(route.train_codes),
            held_patient_codes=held_codes,
            config=duration_config,
        )
        for label, plan in (("baseline", baseline_plan), ("duration", duration_plan)):
            rows = np.asarray(plan.row_indices, dtype=np.int64)
            sampled = set(np.unique(store.patient_codes[rows]).astype(int).tolist())
            if not sampled <= set(route.train_codes):
                raise RuntimeError(f"{label} plan escaped folds 1 and 2")
        return (
            store,
            patient_codes,
            route,
            baseline_plan,
            baseline_config,
            duration_plan,
            duration_config,
        )
    except BaseException:
        store.close()
        raise


def preflight() -> dict[str, object]:
    store = None
    try:
        (
            store,
            _patient_codes,
            route,
            baseline_plan,
            baseline_config,
            duration_plan,
            duration_config,
        ) = _prepare_plans()
        baseline_rows = np.asarray(baseline_plan.row_indices, dtype=np.int64)
        duration_rows = np.asarray(duration_plan.row_indices, dtype=np.int64)
        return {
            "schema_version": "convnext1d_duration_recall_preflight_v9",
            "contract": build_dry_run_contract(),
            "route": route.to_artifact(),
            "baseline_sampling_config": asdict(baseline_config),
            "baseline_sampled_rows": int(baseline_rows.size),
            "baseline_positive_rows": int(np.sum(np.asarray(store.labels[baseline_rows]) == 1)),
            "baseline_negative_rows": int(np.sum(np.asarray(store.labels[baseline_rows]) == 0)),
            "duration_sampling_config": asdict(duration_config),
            "duration_sample_audit": dict(duration_plan.audit),
            "fold0_labels_indexed": False,
            "validation_labels_indexed_for_training": False,
            "estimated_training_endpoint_presentations": int(
                baseline_rows.size + duration_rows.size
            ),
        }
    finally:
        if store is not None:
            store.close()


def _load_fold3_truth(
    path: Path,
    *,
    expected_sha256: str,
    validation_patients: set[str],
    validation_records: Sequence[Mapping[str, object]],
) -> tuple[list[Interval], dict[str, object]]:
    """Authenticate the train CSV but parse interval fields only for fold 3."""

    before = (path.stat().st_size, path.stat().st_mtime_ns)
    source_bytes = path.read_bytes()
    actual_sha = hashlib.sha256(source_bytes).hexdigest()
    if actual_sha != expected_sha256:
        raise ValueError("train event truth fingerprint mismatch")
    record_meta = {
        str(record["record_id"]): (
            str(record["patient_id"]),
            int(record["record_code"]),
            float(record["duration_seconds"]),
        )
        for record in validation_records
    }
    if (
        not validation_patients
        or set(patient for patient, _code, _duration in record_meta.values())
        != validation_patients
        or any(not math.isfinite(duration) or duration <= 0 for _patient, _code, duration in record_meta.values())
    ):
        raise ValueError("fold3 truth identity universe is invalid")
    selected: list[tuple[str, int, float, float]] = []
    skipped_rows = 0
    with io.StringIO(source_bytes.decode("utf-8-sig"), newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != TRAIN_EVENT_COLUMNS:
            raise ValueError("train event truth columns drifted")
        for line_number, row in enumerate(reader, start=2):
            if row.get("split") != "train":
                raise ValueError("event truth contains a non-train row")
            patient = str(row.get("patient_id", ""))
            if patient not in validation_patients:
                skipped_rows += 1
                continue
            record_id = str(row.get("record_id", ""))
            meta = record_meta.get(record_id)
            if meta is None or meta[0] != patient:
                raise ValueError(f"fold3 event row {line_number} escaped its record universe")
            try:
                ordinal = int(row["event_ordinal"])
                start = float(row["start_seconds"])
                stop = float(row["stop_seconds"])
                stated_duration = float(row["duration_seconds"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"fold3 event row {line_number} is invalid") from error
            if (
                ordinal < 1
                or not np.isfinite([start, stop, stated_duration]).all()
                or start < 0
                or stop <= start
                or stop > meta[2] + 1e-9
                or abs((stop - start) - stated_duration) > 1e-6
            ):
                raise ValueError(f"fold3 event row {line_number} has an invalid interval")
            selected.append((record_id, ordinal, start, stop))
    if not selected or skipped_rows <= 0:
        raise ValueError("fold3 event selection is empty or did not seal other folds")
    keys = {(record, ordinal) for record, ordinal, _start, _stop in selected}
    if len(keys) != len(selected):
        raise ValueError("fold3 event ordinals are duplicated")
    ordinals: dict[str, list[int]] = {}
    for record, ordinal, _start, _stop in selected:
        ordinals.setdefault(record, []).append(ordinal)
    if any(sorted(values) != list(range(1, len(values) + 1)) for values in ordinals.values()):
        raise ValueError("fold3 event ordinals are not contiguous")
    selected.sort(key=lambda value: (value[0], value[2], value[3], value[1]))
    merged_raw: list[Interval] = []
    for record, _ordinal, start, stop in selected:
        if (
            merged_raw
            and merged_raw[-1].record_id == record
            and start <= merged_raw[-1].end_seconds
        ):
            previous = merged_raw[-1]
            merged_raw[-1] = Interval(record, previous.start_seconds, max(previous.end_seconds, stop))
        else:
            merged_raw.append(Interval(record, start, stop))
    events = [
        Interval(str(record_meta[event.record_id][1]), event.start_seconds, event.end_seconds)
        for event in merged_raw
    ]
    after = (path.stat().st_size, path.stat().st_mtime_ns)
    if after != before or _sha256(path) != actual_sha:
        raise ValueError("train event truth changed during fold3 selection")
    return events, {
        "source_sha256": actual_sha,
        "selected_patients": len(validation_patients),
        "selected_records": len(validation_records),
        "selected_raw_rows": len(selected),
        "selected_merged_events": len(events),
        "non_fold3_rows_numeric_fields_parsed": 0,
        "fold0_event_intervals_used": 0,
        "outer_held_event_intervals_used": 0,
    }


def _base_alarm(threshold: float) -> AlarmConfig:
    return AlarmConfig(
        seizure_threshold=float(threshold),
        artifact_suppression=0.0,
        seizure_override_threshold=0.9,
        vote_window=1,
        votes_required=1,
        min_alarm_seconds=1.0,
        merge_gap_seconds=0.0,
        refractory_seconds=30.0,
    )


def _threshold_grid(probabilities: np.ndarray) -> tuple[float, ...]:
    scores = np.asarray(probabilities, dtype=np.float64)
    if scores.ndim != 1 or scores.size == 0 or not np.isfinite(scores).all():
        raise ValueError("threshold scores are invalid")
    fixed = np.linspace(0.0, 1.0, 31)
    quantiles = np.quantile(scores, np.linspace(0.0, 1.0, 31))
    return tuple(sorted({float(value) for value in np.concatenate((fixed, quantiles))}))


def _event_dict(value: object) -> dict[str, object]:
    result = value.to_dict()
    latency = result.get("median_detection_latency_seconds")
    if latency is not None and not math.isfinite(float(latency)):
        result["median_detection_latency_seconds"] = None
    return result


def _operating_row(
    store: object,
    rows: np.ndarray,
    probabilities: np.ndarray,
    events: Sequence[Interval],
    threshold: float,
) -> dict[str, float]:
    alarms, durations, _records = alarms_from_complete_records(
        store, rows, probabilities, _base_alarm(threshold)
    )
    long_events = [event for event in events if event.end_seconds - event.start_seconds > 10.0]
    short_events = [event for event in events if event.end_seconds - event.start_seconds <= 10.0]
    overall = event_metrics(events, alarms, durations, EARLY_TOLERANCE_SECONDS)
    longer = event_metrics(
        long_events,
        alarms,
        durations,
        EARLY_TOLERANCE_SECONDS,
        ignored_events=short_events,
    )
    return {
        "threshold": float(threshold),
        "event_sensitivity": float(overall.event_sensitivity),
        "gt10_event_sensitivity": float(longer.event_sensitivity),
        "gt10_events": float(longer.events),
        "gt10_detected_events": float(longer.detected_events),
        "false_alarms_per_hour": float(overall.false_alarms_per_hour),
        "duty_cycle": float(overall.alarm_duty_cycle),
    }


def _select_envelope(
    store: object,
    rows: np.ndarray,
    probabilities: np.ndarray,
    events: Sequence[Interval],
) -> tuple[dict[str, float], list[dict[str, float]]]:
    grid = [
        _operating_row(store, rows, probabilities, events, threshold)
        for threshold in _threshold_grid(probabilities)
    ]
    feasible = [
        row
        for row in grid
        if row["false_alarms_per_hour"] <= FALSE_ALARMS_PER_HOUR_BUDGET
        and row["duty_cycle"] <= 0.10
    ]
    if not feasible:
        raise RuntimeError("duration-recall threshold grid has no feasible setting")
    selected = max(
        feasible,
        key=lambda row: (
            row["gt10_event_sensitivity"],
            row["event_sensitivity"],
            -row["false_alarms_per_hour"],
            -row["duty_cycle"],
            row["threshold"],
        ),
    )
    return dict(selected), grid


def _long_summary(metrics: Mapping[str, object]) -> dict[str, object]:
    strata = metrics["duration_strata"]
    selected = [strata[key] for key in ("10_30", "30_60", "gt_60")]
    events = sum(int(row["events"]) for row in selected)
    detected = sum(int(row["detected_events"]) for row in selected)
    return {
        "events": events,
        "detected_events": detected,
        "event_sensitivity": float(detected / events) if events else 0.0,
        "by_stratum": {
            key: {
                "events": int(strata[key]["events"]),
                "detected_events": int(strata[key]["detected_events"]),
                "event_sensitivity": float(strata[key]["event_sensitivity"]),
            }
            for key in ("10_30", "30_60", "gt_60")
        },
    }


def _runtime() -> dict[str, object]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "device": "cpu",
    }


def run(output_dir: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite duration-recall result: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    monitor = source_contract._PeakRSSMonitor()
    monitor.__enter__()
    store = None
    source = None
    resource = None
    original_packed_loader = source_loader.load_packed_signal_source
    try:
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
        torch.use_deterministic_algorithms(True)
        (
            store,
            patient_codes,
            route,
            baseline_plan,
            baseline_sampling,
            duration_plan,
            duration_sampling,
        ) = _prepare_plans()
        route_artifact = route.to_artifact()
        _progress(
            "duration_recall_preflight_complete",
            train_patients=len(route.train_patients),
            validation_patients=len(route.validation_patients),
            baseline_rows=int(np.asarray(baseline_plan.row_indices).size),
            duration_rows=int(np.asarray(duration_plan.row_indices).size),
            duration_positive_rows=int(duration_plan.audit["positive_rows"]),
        )
        source_loader.load_packed_signal_source = load_packed_signal_source_focal_compat_v1
        source, source_evidence = source_loader.load_streaming_hybrid_source_v3(
            store,
            packed_manifest_path=balanced.DEFAULT_PACKED_MANIFEST,
            expected_packed_manifest_sha256=balanced.PACKED_MANIFEST_SHA256,
            fallback_manifest_path=balanced.DEFAULT_FALLBACK_MANIFEST,
            expected_fallback_manifest_sha256=balanced.FALLBACK_MANIFEST_SHA256,
            expected_patient_codes=patient_codes,
        )
        validation_records = [
            record
            for record in store.records
            if int(record["record_code"]) in route.validation_record_codes
        ]
        true_events, truth_audit = _load_fold3_truth(
            source_contract.DEFAULT_TRAIN_EVENTS,
            expected_sha256=FROZEN_TRAIN_EVENTS_SHA256,
            validation_patients=set(route.validation_patients),
            validation_records=validation_records,
        )
        model_config = EndToEndConvNeXtConfig(chunk_seconds=300)
        torch.manual_seed(SEED)
        model = CausalConvNeXt1DEndToEnd(model_config)
        parameters = sum(value.numel() for value in model.parameters())

        phase_started = time.perf_counter()
        _progress("duration_recall_baseline_training_started", sampled_rows=len(baseline_plan.row_indices))
        baseline_training = train_model_from_sample_plan_bce_audited_v1(
            model,
            store,
            baseline_plan,
            source,
            seed=SEED,
            epochs=1,
            batch_size=8,
            learning_rate=1e-3,
            weight_decay=1e-4,
        )
        baseline_training_seconds = time.perf_counter() - phase_started
        if baseline_training.get("training_objective") != BCE_OBJECTIVE_NAME:
            raise RuntimeError("baseline BCE objective audit is missing")
        torch.save(model.state_dict(), staging / "baseline_model_state.pt")

        phase_started = time.perf_counter()
        _progress("duration_recall_baseline_scoring_started", validation_patients=len(route.validation_codes))
        baseline_scored = score_records_dense_streaming(
            model,
            store,
            set(route.validation_codes),
            source,
            chunk_seconds=300,
        )
        baseline_scoring_seconds = time.perf_counter() - phase_started
        baseline_selected, baseline_grid = _select_envelope(
            store,
            np.asarray(baseline_scored.row_indices),
            np.asarray(baseline_scored.probabilities),
            true_events,
        )
        frozen_threshold = float(baseline_selected["threshold"])
        baseline_metrics = evaluate_timeline_partition(
            store,
            baseline_scored.row_indices,
            baseline_scored.probabilities,
            true_events=true_events,
            alarm_config=_base_alarm(frozen_threshold),
            early_detection_tolerance_seconds=EARLY_TOLERANCE_SECONDS,
        )
        _write_npy(staging / "row_indices.i64.npy", np.asarray(baseline_scored.row_indices, dtype="<i8"))
        _write_npy(
            staging / "baseline_probabilities.f32.npy",
            np.asarray(baseline_scored.probabilities, dtype="<f4"),
        )
        _write_json(
            staging / "frozen_baseline_threshold.json",
            {
                "schema_version": "convnext1d_duration_recall_frozen_threshold_v9",
                "threshold": frozen_threshold,
                "selected_before_duration_training": True,
                "selection": baseline_selected,
                "probability_sha256": hashlib.sha256(
                    np.asarray(baseline_scored.probabilities, dtype="<f4").tobytes(order="C")
                ).hexdigest(),
            },
        )
        del baseline_scored
        gc.collect()

        phase_started = time.perf_counter()
        _progress(
            "duration_recall_finetune_started",
            sampled_rows=int(duration_plan.audit["sampled_rows"]),
            gt10_positive_rows=int(duration_plan.audit["longer_than_10_positive_samples"]),
            frozen_threshold=frozen_threshold,
        )
        duration_training = train_model_from_sample_plan_bce_audited_v1(
            model,
            store,
            duration_plan,
            source,
            seed=SEED + 1,
            epochs=1,
            batch_size=8,
            learning_rate=3e-4,
            weight_decay=1e-4,
        )
        duration_training_seconds = time.perf_counter() - phase_started
        if (
            duration_training.get("training_objective") != BCE_OBJECTIVE_NAME
            or duration_training.get("initial_model_sha256")
            != baseline_training.get("final_model_sha256")
        ):
            raise RuntimeError("duration fine-tune did not warm-start from the baseline")
        torch.save(model.state_dict(), staging / "duration_model_state.pt")

        phase_started = time.perf_counter()
        _progress("duration_recall_scoring_started", validation_patients=len(route.validation_codes))
        duration_scored = score_records_dense_streaming(
            model,
            store,
            set(route.validation_codes),
            source,
            chunk_seconds=300,
        )
        duration_scoring_seconds = time.perf_counter() - phase_started
        expected_rows = np.load(staging / "row_indices.i64.npy", mmap_mode="r", allow_pickle=False)
        if not np.array_equal(np.asarray(duration_scored.row_indices), expected_rows):
            raise RuntimeError("baseline and duration score axes differ")
        del expected_rows
        duration_metrics = evaluate_timeline_partition(
            store,
            duration_scored.row_indices,
            duration_scored.probabilities,
            true_events=true_events,
            alarm_config=_base_alarm(frozen_threshold),
            early_detection_tolerance_seconds=EARLY_TOLERANCE_SECONDS,
        )
        duration_selected, duration_grid = _select_envelope(
            store,
            np.asarray(duration_scored.row_indices),
            np.asarray(duration_scored.probabilities),
            true_events,
        )
        _write_npy(
            staging / "duration_probabilities.f32.npy",
            np.asarray(duration_scored.probabilities, dtype="<f4"),
        )
        baseline_long = _long_summary(baseline_metrics)
        duration_long = _long_summary(duration_metrics)
        baseline_10_30 = baseline_long["by_stratum"]["10_30"]
        duration_10_30 = duration_long["by_stratum"]["10_30"]
        baseline_event = baseline_metrics["event"]
        duration_event = duration_metrics["event"]
        resource = monitor.finish()
        resource.update(
            {
                "hard_rss_delta_limit_bytes_exclusive": HARD_RSS_DELTA_BYTES,
                "passed": int(resource["sampled_peak_rss_delta_bytes"]) < HARD_RSS_DELTA_BYTES,
            }
        )
        gate = {
            "resource_passed": resource["passed"] is True,
            "fixed_threshold_gt10_sensitivity_improved": (
                int(duration_long["detected_events"]) > int(baseline_long["detected_events"])
            ),
            "fixed_threshold_10_30_sensitivity_noninferior": (
                float(duration_10_30["event_sensitivity"])
                >= float(baseline_10_30["event_sensitivity"])
            ),
            "fixed_threshold_overall_sensitivity_noninferior": (
                float(duration_event["event_sensitivity"])
                >= float(baseline_event["event_sensitivity"])
            ),
            "fixed_threshold_false_alarm_budget_passed": (
                float(duration_event["false_alarms_per_hour"])
                <= FALSE_ALARMS_PER_HOUR_BUDGET
            ),
            "duration_pareto_gt10_sensitivity_improved": (
                float(duration_selected["gt10_event_sensitivity"])
                > float(baseline_selected["gt10_event_sensitivity"])
            ),
        }
        decision = (
            "source_fold3_duration_recall_improved_nonpromotable_v9"
            if all(gate.values())
            else "controlled_reject_source_fold3_duration_recall_v9"
        )
        source_snapshot = source.snapshot()
        result = {
            "schema_version": "convnext1d_duration_recall_result_v9",
            "scope": SCOPE,
            "source_split": "train",
            "decision": decision,
            "promotable": False,
            "run_contract": build_dry_run_contract(),
            "route": route_artifact,
            "fold0_access_audit": {
                "labels_accessed": False,
                "waveforms_accessed": False,
                "probabilities_accessed": False,
                "events_used": False,
            },
            "baseline_sampling_config": asdict(baseline_sampling),
            "duration_sampling_config": asdict(duration_sampling),
            "duration_sample_audit": dict(duration_plan.audit),
            "model_config": asdict(model_config),
            "parameter_count": parameters,
            "training": {
                "baseline": baseline_training,
                "duration_finetune": duration_training,
            },
            "frozen_threshold": {
                "value": frozen_threshold,
                "selected_before_duration_training": True,
                "applied_unchanged_to_duration_model": True,
                "baseline_selection": baseline_selected,
            },
            "fixed_threshold_comparison": {
                "baseline_metrics": baseline_metrics,
                "duration_metrics": duration_metrics,
                "baseline_gt10": baseline_long,
                "duration_gt10": duration_long,
                "delta": {
                    "event_sensitivity": float(duration_event["event_sensitivity"])
                    - float(baseline_event["event_sensitivity"]),
                    "gt10_event_sensitivity": float(duration_long["event_sensitivity"])
                    - float(baseline_long["event_sensitivity"]),
                    "false_alarms_per_hour": float(duration_event["false_alarms_per_hour"])
                    - float(baseline_event["false_alarms_per_hour"]),
                    "duty_cycle": float(duration_event["alarm_duty_cycle"])
                    - float(baseline_event["alarm_duty_cycle"]),
                },
            },
            "same_budget_pareto_diagnostic": {
                "promotable": False,
                "baseline_selected": baseline_selected,
                "duration_selected": duration_selected,
                "baseline_grid": baseline_grid,
                "duration_grid": duration_grid,
            },
            "gate": gate,
            "truth_audit": truth_audit,
            "candidate_gate_used": False,
            "xgboost_accessed": False,
            "tcn_accessed": False,
            "transformer_accessed": False,
            "dev_eval_accessed": False,
            "resource": resource,
            "phase_timing": {
                "baseline_training_seconds": baseline_training_seconds,
                "baseline_scoring_seconds": baseline_scoring_seconds,
                "duration_training_seconds": duration_training_seconds,
                "duration_scoring_seconds": duration_scoring_seconds,
                "baseline_decisions_per_second": len(duration_scored.row_indices)
                / baseline_scoring_seconds,
                "duration_decisions_per_second": len(duration_scored.row_indices)
                / duration_scoring_seconds,
            },
            "source": {**source_evidence, "final_snapshot": source_snapshot},
            "runtime": _runtime(),
            "elapsed_seconds": time.perf_counter() - started,
        }
        _write_json(staging / "result.json", result)
        artifacts = {
            path.relative_to(staging).as_posix(): _sha256(path)
            for path in sorted(staging.iterdir())
            if path.is_file()
        }
        manifest = {
            "schema_version": "convnext1d_duration_recall_artifact_v9",
            "scope": SCOPE,
            "decision": decision,
            "promotable": False,
            "result_sha256": artifacts["result.json"],
            "artifacts_sha256": artifacts,
            "resource": resource,
            "elapsed_seconds": result["elapsed_seconds"],
        }
        _write_json(staging / "manifest.json", manifest)
        staging.replace(output)
        _progress(
            "duration_recall_published",
            output=str(output),
            decision=decision,
            manifest_sha256=_sha256(output / "manifest.json"),
            baseline_gt10=baseline_long["event_sensitivity"],
            duration_gt10=duration_long["event_sensitivity"],
            duration_fa_h=duration_event["false_alarms_per_hour"],
        )
        return result
    except BaseException as error:
        if resource is None and monitor._thread.is_alive():
            resource = monitor.finish()
        try:
            _write_json(
                staging / "failure.json",
                {
                    "schema_version": "convnext1d_duration_recall_failure_v9",
                    "scope": SCOPE,
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "resource": resource,
                    "elapsed_seconds": time.perf_counter() - started,
                },
            )
            failed = output.with_name(output.name + ".FAILED-" + uuid.uuid4().hex)
            staging.replace(failed)
            _progress("duration_recall_failed", evidence=str(failed), error_type=type(error).__name__)
        except BaseException:
            pass
        raise
    finally:
        source_loader.load_packed_signal_source = original_packed_loader
        if source is not None:
            source.close()
        if store is not None:
            store.close()
        gc.collect()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.dry_run:
        print(_canonical(build_dry_run_contract()).decode("utf-8"))
        return 0
    if args.preflight:
        print(_canonical(preflight()).decode("utf-8"))
        return 0
    run(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
