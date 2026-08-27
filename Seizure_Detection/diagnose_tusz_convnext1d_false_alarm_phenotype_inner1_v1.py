"""Diagnose causal waveform phenotypes behind event-MIL false alarms.

This is a train-only, consumed-inner1, non-promotable source experiment.  It
reconstructs the lowest-FA alarm-budget policy that still has >=0.80 overall
and >10-second event sensitivity, labels its notification episodes with the
frozen one-to-one matcher, and compares patient-grouped OOF context-only and
context-plus-waveform probes.  No new held axis is opened.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Mapping, Sequence
import uuid

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Seizure_Detection import (  # noqa: E402
    diagnose_tusz_convnext1d_event_mil_alarm_budget as source_runner,
)
from Seizure_Detection import (  # noqa: E402
    diagnose_tusz_convnext1d_high_recall_alarm_budget_inner1_v14 as budget_helpers,
)
from Seizure_Detection import (  # noqa: E402
    run_tusz_convnext1d_end_to_end_single_fold as timeline_runner,
)
from Seizure_Detection import (  # noqa: E402
    train_tusz_convnext1d_inner_ablation_v3 as fallback_contract,
)
from Seizure_Detection import (  # noqa: E402
    train_tusz_convnext1d_montage_wave_confirmation_fold0_v1 as montage_contract,
)
from Seizure_Detection.optimized_pipeline.convnext1d_causal_alarm_budget_v14 import (  # noqa: E402
    CausalAlarmBudgetConfig,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end import (  # noqa: E402
    load_train_timeline_store,
)
from Seizure_Detection.optimized_pipeline.convnext1d_episode_false_alarm_attribution_v6 import (  # noqa: E402
    classify_alarm_intervals_v6,
    concentration_summary_v6,
    feature_contrast_v6,
    map_alarm_intervals_to_candidate_rows_v6,
    quantile_summary_v6,
)
from Seizure_Detection.optimized_pipeline.convnext1d_event_mil_source import (  # noqa: E402
    load_event_mil_historical_hybrid_source,
)
from Seizure_Detection.optimized_pipeline.convnext1d_false_alarm_phenotype_v1 import (  # noqa: E402
    ALARM_CONTEXT_FEATURE_NAMES_V1,
    ALARM_WAVEFORM_FEATURE_NAMES_V1,
    extract_causal_alarm_context_features_v1,
    extract_causal_alarm_waveform_features_v1,
    patient_grouped_crossfit_logistic_v1,
    scan_alarm_quality_gates_v1,
)
from Seizure_Detection.optimized_pipeline.postprocessing import Interval  # noqa: E402


SEED = 53
EARLY_TOLERANCE_SECONDS = 30.0
MINIMUM_EVENT_SENSITIVITY = 0.80
MINIMUM_GT_10_EVENT_SENSITIVITY = 0.80
SOURCE_BUDGET_MANIFEST_SHA256 = (
    "8f060b3df23e8ddd108319266cefafbb7afc6484b01e73dc28dc918421153b7a"
)
SOURCE_BUDGET_RESULT_SHA256 = (
    "859d4c94c00190890bab1c6f2170c45306e627758d8c18f317b58f6c3372f73d"
)
EXPECTED_SOURCE_POLICY_ID = "t0.575_o0.575_r120_c1_i0_k2"
SOURCE_BUDGET_ROOT = (
    REPO_ROOT
    / "output"
    / "convnext1d_event_mil"
    / "alarm_budget_posthoc_v1_seed47"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output"
    / "convnext1d_event_mil"
    / "false_alarm_phenotype_inner1_v1_seed53"
)
SCOPE = "consumed_inner1_false_alarm_waveform_phenotype_v1"
PREFERRED_RSS_DELTA_BYTES = 480 * 1024 * 1024
HARD_RSS_DELTA_BYTES = 512 * 1024 * 1024


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_canonical(value))


def _write_npy(path: Path, values: np.ndarray) -> None:
    with path.open("xb") as handle:
        np.save(handle, np.asarray(values), allow_pickle=False)


def _progress(phase: str, **values: object) -> None:
    print(_canonical({"phase": phase, **values}).decode("utf-8"), flush=True)


def build_run_contract_v1() -> dict[str, object]:
    return {
        "schema_version": "convnext1d_false_alarm_phenotype_contract_v1",
        "scope": SCOPE,
        "source_split": "train",
        "source_axis": "already_consumed_outer2_inner1",
        "promotable": False,
        "outer_held_accessed": False,
        "new_held_axis_consumed": False,
        "dev_eval_accessed": False,
        "xgboost_accessed": False,
        "tcn_accessed": False,
        "transformer_accessed": False,
        "alarm_grain": "one_second_record_local_notification",
        "event_matching": "one_to_one_30_second_early_tolerance",
        "waveform_history_seconds": [2, 5, 30, 60],
        "future_signal_accessed": False,
        "quality_probe": "fixed_l2_patient_grouped_5_fold_logistic",
        "quality_threshold_scope": "posthoc_oof_nonpromotable",
        "source_quality_gate": {
            "minimum_combined_auc": 0.75,
            "minimum_waveform_auc_increment": 0.02,
            "minimum_patient_auc_median": 0.60,
            "minimum_patients_with_auc": 5,
            "minimum_false_alarm_reduction": 0.50,
            "minimum_incremental_false_alarm_reduction": 0.10,
            "minimum_event_sensitivity": MINIMUM_EVENT_SENSITIVITY,
            "minimum_gt_10_event_sensitivity": MINIMUM_GT_10_EVENT_SENSITIVITY,
        },
    }


def select_minimum_fa_sensitivity_feasible_policy_v1(
    metric_rows: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    feasible = [
        dict(row)
        for row in metric_rows
        if float(row["event_sensitivity"]) + 1e-12
        >= MINIMUM_EVENT_SENSITIVITY
        and float(row["gt_10_event_sensitivity"]) + 1e-12
        >= MINIMUM_GT_10_EVENT_SENSITIVITY
    ]
    if not feasible:
        raise ValueError("alarm-budget source has no sensitivity-feasible policy")
    return min(
        feasible,
        key=lambda row: (
            float(row["false_alarms_per_hour"]),
            -float(row["gt_10_event_sensitivity"]),
            -float(row["event_sensitivity"]),
            str(row["config_id"]),
        ),
    )


def source_quality_gate_v1(
    *,
    context_scan: Mapping[str, object],
    combined_scan: Mapping[str, object],
    context_auc: float,
    combined_auc: float,
    patient_auc_median: float,
    patients_with_auc: int,
) -> dict[str, object]:
    context_selected = context_scan.get("selected")
    combined_selected = combined_scan.get("selected")
    if not isinstance(context_selected, Mapping) or not isinstance(
        combined_selected, Mapping
    ):
        raise ValueError("quality scans require a feasible selected threshold")
    values = (context_auc, combined_auc, patient_auc_median)
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("source quality AUC evidence must be finite")
    criteria = build_run_contract_v1()["source_quality_gate"]
    context_reduction = float(
        context_selected["false_alarm_reduction_fraction"]
    )
    combined_reduction = float(
        combined_selected["false_alarm_reduction_fraction"]
    )
    checks = {
        "combined_auc_passed": bool(
            combined_auc + 1e-12 >= float(criteria["minimum_combined_auc"])
        ),
        "waveform_increment_passed": bool(
            combined_auc - context_auc + 1e-12
            >= float(criteria["minimum_waveform_auc_increment"])
        ),
        "patient_auc_passed": bool(
            patient_auc_median + 1e-12
            >= float(criteria["minimum_patient_auc_median"])
            and int(patients_with_auc)
            >= int(criteria["minimum_patients_with_auc"])
        ),
        "false_alarm_reduction_passed": bool(
            combined_reduction + 1e-12
            >= float(criteria["minimum_false_alarm_reduction"])
        ),
        "incremental_false_alarm_reduction_passed": bool(
            combined_reduction - context_reduction + 1e-12
            >= float(criteria["minimum_incremental_false_alarm_reduction"])
        ),
        "event_sensitivity_passed": bool(
            float(combined_selected["event_sensitivity"]) + 1e-12
            >= float(criteria["minimum_event_sensitivity"])
        ),
        "gt_10_event_sensitivity_passed": bool(
            float(combined_selected["gt_10_event_sensitivity"]) + 1e-12
            >= float(criteria["minimum_gt_10_event_sensitivity"])
        ),
    }
    passed = all(checks.values())
    return {
        "schema_version": "convnext1d_false_alarm_source_quality_gate_v1",
        "promotable": False,
        "checks": checks,
        "criteria": dict(criteria),
        "context_auc": float(context_auc),
        "combined_auc": float(combined_auc),
        "waveform_auc_increment": float(combined_auc - context_auc),
        "patient_auc_median": float(patient_auc_median),
        "patients_with_auc": int(patients_with_auc),
        "context_false_alarm_reduction": context_reduction,
        "combined_false_alarm_reduction": combined_reduction,
        "incremental_false_alarm_reduction": float(
            combined_reduction - context_reduction
        ),
        "passed": passed,
        "decision": (
            "source_gate_pass_formal_quality_head_justified"
            if passed
            else "controlled_reject_waveform_quality_head_source_gate_failed"
        ),
    }


def _authenticate_budget_source() -> dict[str, object]:
    manifest_path = SOURCE_BUDGET_ROOT / "manifest.json"
    result_path = SOURCE_BUDGET_ROOT / "result.json"
    if (
        not manifest_path.is_file()
        or _sha256(manifest_path) != SOURCE_BUDGET_MANIFEST_SHA256
        or not result_path.is_file()
        or _sha256(result_path) != SOURCE_BUDGET_RESULT_SHA256
    ):
        raise ValueError("event-MIL alarm-budget source fingerprint mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if (
        manifest.get("schema_version")
        != "convnext1d_event_mil_alarm_budget_artifact_v1"
        or manifest.get("result_sha256") != SOURCE_BUDGET_RESULT_SHA256
        or manifest.get("promotable") is not False
        or manifest.get("outer_held_accessed") is not False
        or result.get("schema_version")
        != "convnext1d_event_mil_alarm_budget_result_v1"
        or result.get("promotable") is not False
        or result.get("outer_held_accessed") is not False
        or result.get("new_held_axis_consumed") is not False
        or not isinstance(result.get("grid"), list)
    ):
        raise ValueError("event-MIL alarm-budget source contract mismatch")
    return result


def _group_rows(
    values: np.ndarray,
    class_codes: np.ndarray,
    labels: Mapping[int, str] | None = None,
) -> list[dict[str, object]]:
    false_total = max(int(np.count_nonzero(class_codes == 0)), 1)
    rows: list[dict[str, object]] = []
    for value in np.unique(values):
        local = values == value
        count = int(np.count_nonzero(local))
        false = int(np.count_nonzero(local & (class_codes == 0)))
        detected = int(np.count_nonzero(local & (class_codes == 1)))
        censored = int(np.count_nonzero(local & (class_codes == 2)))
        rows.append(
            {
                "group": (
                    labels.get(int(value), str(int(value)))
                    if labels
                    else str(int(value))
                ),
                "alarms": count,
                "false_alarms": false,
                "detected_alarms": detected,
                "censored_alarms": censored,
                "false_alarm_fraction_of_group_alarms": false / count,
                "share_of_all_false_alarms": false / false_total,
            }
        )
    return rows


def _binary_auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    labels = np.asarray(labels, dtype=np.uint8)
    scores = np.asarray(scores, dtype=np.float64)
    positives = int(np.count_nonzero(labels == 1))
    negatives = int(np.count_nonzero(labels == 0))
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(scores.size, dtype=np.float64)
    cursor = 0
    while cursor < scores.size:
        stop = cursor + 1
        while stop < scores.size and scores[order[stop]] == scores[order[cursor]]:
            stop += 1
        ranks[order[cursor:stop]] = 0.5 * ((cursor + 1) + stop)
        cursor = stop
    rank_sum = float(np.sum(ranks[labels == 1]))
    return float(
        (rank_sum - positives * (positives + 1) / 2.0)
        / (positives * negatives)
    )


def _per_patient_auc(
    labels: np.ndarray, scores: np.ndarray, patients: np.ndarray
) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows: list[dict[str, object]] = []
    finite: list[float] = []
    for patient in np.unique(patients):
        local = patients == patient
        auc = _binary_auc(labels[local], scores[local])
        rows.append(
            {
                "patient_code": int(patient),
                "alarms": int(np.count_nonzero(local)),
                "associated_alarms": int(np.count_nonzero(labels[local] == 1)),
                "false_alarms": int(np.count_nonzero(labels[local] == 0)),
                "roc_auc": auc,
            }
        )
        if auc is not None:
            finite.append(float(auc))
    return rows, quantile_summary_v6(np.asarray(finite, dtype=np.float64))


def _near_event_counts(
    false_alarms: Sequence[object], true_events: Sequence[object]
) -> dict[str, int]:
    events_by_record: dict[str, list[object]] = {}
    for event in true_events:
        events_by_record.setdefault(str(event.record_id), []).append(event)
    counts = {
        "false_alarms": len(false_alarms),
        "event_free_records": 0,
        "in_records_with_any_event": 0,
        "30_to_60_seconds_before_event": 0,
        "60_to_120_seconds_before_event": 0,
        "within_30_seconds_after_event": 0,
        "within_120_seconds_after_event": 0,
    }
    for alarm in false_alarms:
        local = events_by_record.get(str(alarm.record_id), ())
        if local:
            counts["in_records_with_any_event"] += 1
        else:
            counts["event_free_records"] += 1
        before = [
            event.start_seconds - alarm.start_seconds
            for event in local
            if alarm.start_seconds < event.start_seconds
        ]
        after = [
            alarm.start_seconds - event.end_seconds
            for event in local
            if alarm.start_seconds >= event.end_seconds
        ]
        if before:
            distance = min(before)
            counts["30_to_60_seconds_before_event"] += int(30.0 < distance <= 60.0)
            counts["60_to_120_seconds_before_event"] += int(60.0 < distance <= 120.0)
        if after:
            distance = min(after)
            counts["within_30_seconds_after_event"] += int(distance <= 30.0)
            counts["within_120_seconds_after_event"] += int(distance <= 120.0)
    return {key: int(value) for key, value in counts.items()}


def run_v1(output_dir: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite phenotype diagnostic: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    monitor = timeline_runner._PeakRSSMonitor()
    monitor.__enter__()
    monitor_finished = False
    store = None
    source = None
    try:
        contract = build_run_contract_v1()
        _progress("false_alarm_phenotype_authentication_started")
        budget_result = _authenticate_budget_source()
        selected_policy = select_minimum_fa_sensitivity_feasible_policy_v1(
            budget_result["grid"]
        )
        if (
            selected_policy.get("config_id") != EXPECTED_SOURCE_POLICY_ID
            or int(selected_policy.get("false_alarms", -1)) != 1_122
            or abs(float(selected_policy["event_sensitivity"]) - 0.8038277511961722)
            > 1e-12
            or abs(
                float(selected_policy["gt_10_event_sensitivity"])
                - 0.8097560975609757
            )
            > 1e-12
        ):
            raise ValueError("minimum-FA sensitivity-feasible policy drifted")
        source_result, score_rows, probabilities = source_runner._load_source()
        store = load_train_timeline_store(
            timeline_runner.DEFAULT_TIMELINE_STORE,
            expected_schema_sha256=timeline_runner.TIMELINE_SCHEMA_SHA256,
        )
        patient_code_map = timeline_runner._patient_code_map(store)
        _audit, _edf_root, true_events_all = timeline_runner._load_bound_train_sources(
            store,
            timeline_runner.DEFAULT_TRAIN_AUDIT,
            timeline_runner.DEFAULT_TRAIN_DURATIONS,
            timeline_runner.DEFAULT_TRAIN_EVENTS,
        )
        config = CausalAlarmBudgetConfig(**dict(selected_policy["config"]))
        metric, alarms, durations, records = budget_helpers._grid_metric_row(
            config,
            store=store,
            rows=score_rows,
            probabilities=probabilities,
            truth_all=true_events_all,
        )
        for key in (
            "alarms",
            "detected_events",
            "false_alarms",
            "event_sensitivity",
            "gt_10_event_sensitivity",
            "false_alarms_per_hour",
        ):
            if isinstance(metric[key], float):
                if abs(float(metric[key]) - float(selected_policy[key])) > 1e-12:
                    raise RuntimeError(f"reconstructed source metric drifted: {key}")
            elif metric[key] != selected_policy[key]:
                raise RuntimeError(f"reconstructed source metric drifted: {key}")
        truth = sorted(
            Interval(
                str(event.record_id),
                float(event.start_seconds),
                float(event.end_seconds),
            )
            for event in true_events_all
            if event.record_id in durations
        )
        typed_alarms = sorted(
            Interval(
                str(alarm.record_id),
                float(alarm.start_seconds),
                float(alarm.end_seconds),
            )
            for alarm in alarms
        )
        classification = classify_alarm_intervals_v6(
            truth,
            typed_alarms,
            tolerance_seconds=EARLY_TOLERANCE_SECONDS,
        )
        if (
            int(classification.detected_indices.size) != int(metric["detected_events"])
            or int(classification.false_indices.size) != int(metric["false_alarms"])
        ):
            raise RuntimeError("alarm labels disagree with source event metrics")
        decisions = budget_helpers._decision_axis(
            store, records, probabilities, config
        )
        pulse_rows = np.asarray(score_rows[decisions == 1], dtype=np.int64)
        pulse_records = np.asarray(store.record_codes[pulse_rows], dtype=np.int64)
        pulse_starts = np.asarray(store.starts[pulse_rows], dtype=np.float64)
        nonempty_interval = np.asarray(
            [
                float(start) + 1.0 < float(durations[str(int(code))])
                for code, start in zip(pulse_records, pulse_starts)
            ],
            dtype=bool,
        )
        valid_pulse_rows = pulse_rows[nonempty_interval]
        valid_pulse_records = pulse_records[nonempty_interval]
        valid_pulse_starts = pulse_starts[nonempty_interval]
        mapped_alarm_rows = map_alarm_intervals_to_candidate_rows_v6(
            alarms=classification.alarms,
            pulse_row_indices=valid_pulse_rows,
            pulse_record_codes=valid_pulse_records,
            pulse_starts_seconds=valid_pulse_starts,
            notification_seconds=1.0,
        )
        timeline_order = np.argsort(mapped_alarm_rows, kind="stable")
        alarm_rows = np.asarray(mapped_alarm_rows[timeline_order], dtype=np.int64)
        if not np.array_equal(alarm_rows, valid_pulse_rows):
            pulse_set = set(int(value) for value in valid_pulse_rows)
            alarm_set = set(int(value) for value in alarm_rows)
            raise RuntimeError(
                "alarm notification row set disagrees with decisions: "
                f"mapped={alarm_rows.size}, pulses={valid_pulse_rows.size}, "
                f"missing={sorted(pulse_set - alarm_set)[:5]}, "
                f"extra={sorted(alarm_set - pulse_set)[:5]}"
            )
        matcher_class_codes = np.full(alarm_rows.size, 2, dtype=np.uint8)
        matcher_class_codes[classification.false_indices] = 0
        matcher_class_codes[classification.detected_indices] = 1
        class_codes = matcher_class_codes[timeline_order]
        labels = (class_codes != 0).astype(np.uint8)
        patient_codes = np.asarray(store.patient_codes[alarm_rows], dtype=np.int64)
        record_codes = np.asarray(store.record_codes[alarm_rows], dtype=np.int64)
        if np.unique(patient_codes).size != 19 or np.unique(record_codes).size == 0:
            raise RuntimeError("consumed inner1 alarm patient/record axis drifted")
        montage_by_record, train_audit_sha = (
            montage_contract._load_montage_codes_by_record_v1(store)
        )
        _progress(
            "false_alarm_waveform_extraction_started",
            alarms=int(alarm_rows.size),
            false_alarms=int(classification.false_indices.size),
            patients=int(np.unique(patient_codes).size),
        )
        source, source_evidence = load_event_mil_historical_hybrid_source(
            store,
            packed_manifest_path=timeline_runner.DEFAULT_PACKED_MANIFEST,
            expected_packed_manifest_sha256=timeline_runner.PACKED_MANIFEST_SHA256,
            fallback_manifest_path=fallback_contract.DEFAULT_FALLBACK_MANIFEST,
            expected_fallback_manifest_sha256=fallback_contract.FALLBACK_MANIFEST_SHA256,
            expected_patient_codes=patient_code_map,
        )
        waveform = extract_causal_alarm_waveform_features_v1(
            store=store,
            alarm_rows=alarm_rows,
            montage_codes_by_record=montage_by_record,
            source=source,
        )
        source_snapshot = source.snapshot()
        source.close()
        source = None
        context = extract_causal_alarm_context_features_v1(
            store=store,
            row_indices=score_rows,
            probabilities=probabilities,
            alarm_rows=alarm_rows,
            seizure_threshold=config.seizure_threshold,
        )
        montage_one_hot = np.eye(3, dtype=np.float32)[waveform.montage_codes]
        operational_features = np.concatenate(
            (
                np.asarray(context.features),
                montage_one_hot,
                np.asarray(waveform.lead_masks, dtype=np.float32),
            ),
            axis=1,
        ).astype(np.float32, copy=False)
        combined_features = np.concatenate(
            (operational_features, np.asarray(waveform.features)), axis=1
        ).astype(np.float32, copy=False)
        _progress(
            "false_alarm_patient_crossfit_started",
            operational_features=int(operational_features.shape[1]),
            combined_features=int(combined_features.shape[1]),
        )
        context_oof = patient_grouped_crossfit_logistic_v1(
            features=operational_features,
            labels=labels,
            patient_codes=patient_codes,
            folds=5,
        )
        combined_oof = patient_grouped_crossfit_logistic_v1(
            features=combined_features,
            labels=labels,
            patient_codes=patient_codes,
            folds=5,
        )
        context_oof_matcher_order = np.empty_like(context_oof.probabilities)
        context_oof_matcher_order[timeline_order] = context_oof.probabilities
        combined_oof_matcher_order = np.empty_like(combined_oof.probabilities)
        combined_oof_matcher_order[timeline_order] = combined_oof.probabilities
        context_scan = scan_alarm_quality_gates_v1(
            alarms=classification.alarms,
            quality_probabilities=context_oof_matcher_order,
            true_events=truth,
            record_durations_seconds=durations,
            early_tolerance_seconds=EARLY_TOLERANCE_SECONDS,
            minimum_event_sensitivity=MINIMUM_EVENT_SENSITIVITY,
            minimum_gt_10_event_sensitivity=MINIMUM_GT_10_EVENT_SENSITIVITY,
        )
        combined_scan = scan_alarm_quality_gates_v1(
            alarms=classification.alarms,
            quality_probabilities=combined_oof_matcher_order,
            true_events=truth,
            record_durations_seconds=durations,
            early_tolerance_seconds=EARLY_TOLERANCE_SECONDS,
            minimum_event_sensitivity=MINIMUM_EVENT_SENSITIVITY,
            minimum_gt_10_event_sensitivity=MINIMUM_GT_10_EVENT_SENSITIVITY,
        )
        patient_auc_rows, patient_auc_summary = _per_patient_auc(
            labels, combined_oof.probabilities, patient_codes
        )
        patient_auc_median = patient_auc_summary["median"]
        if patient_auc_median is None:
            raise RuntimeError("patient AUC evidence is empty")
        gate = source_quality_gate_v1(
            context_scan=context_scan,
            combined_scan=combined_scan,
            context_auc=float(context_oof.audit["pooled_roc_auc"]),
            combined_auc=float(combined_oof.audit["pooled_roc_auc"]),
            patient_auc_median=float(patient_auc_median),
            patients_with_auc=int(patient_auc_summary["count"]),
        )
        false_mask = class_codes == 0
        detected_mask = class_codes == 1
        false_patient_counts = Counter(
            str(int(value)) for value in patient_codes[false_mask]
        )
        false_record_counts = Counter(
            str(int(value)) for value in record_codes[false_mask]
        )
        selected_patient_universe = {
            str(int(value)) for value in np.unique(patient_codes)
        }
        selected_record_universe = {
            str(int(record["record_code"])) for record in records
        }
        patient_counts_with_zero = {
            key: int(false_patient_counts.get(key, 0))
            for key in selected_patient_universe
        }
        record_counts_with_zero = {
            key: int(false_record_counts.get(key, 0))
            for key in selected_record_universe
        }
        event_records = {str(event.record_id) for event in truth}
        event_presence = np.asarray(
            [int(str(int(code)) in event_records) for code in record_codes],
            dtype=np.uint8,
        )
        false_alarms = tuple(
            classification.alarms[int(index)]
            for index in classification.false_indices
        )
        waveform_contrast = feature_contrast_v6(
            feature_names=ALARM_WAVEFORM_FEATURE_NAMES_V1,
            alarm_features=waveform.features,
            false_alarm_mask=false_mask,
            detected_alarm_mask=detected_mask,
            fold_tags=combined_oof.fold_tags,
        )
        attribution = {
            "schema_version": "convnext1d_false_alarm_waveform_attribution_v1",
            "alarm_classification": dict(classification.audit),
            "associated_alarm_definition": "detected_or_censored_event_matching_alarm",
            "patient_concentration": concentration_summary_v6(
                patient_counts_with_zero
            ),
            "record_concentration": concentration_summary_v6(
                record_counts_with_zero
            ),
            "by_montage": _group_rows(
                waveform.montage_codes,
                class_codes,
                {0: "01_tcp_ar", 1: "02_tcp_le", 2: "03_tcp_ar_a"},
            ),
            "by_record_event_presence": _group_rows(
                event_presence,
                class_codes,
                {0: "record_without_event", 1: "record_with_event"},
            ),
            "false_alarm_near_event": _near_event_counts(false_alarms, truth),
            "quality_score_quantiles": {
                "context_false": quantile_summary_v6(
                    context_oof.probabilities[false_mask]
                ),
                "context_associated": quantile_summary_v6(
                    context_oof.probabilities[labels == 1]
                ),
                "combined_false": quantile_summary_v6(
                    combined_oof.probabilities[false_mask]
                ),
                "combined_associated": quantile_summary_v6(
                    combined_oof.probabilities[labels == 1]
                ),
            },
            "waveform_feature_contrast": waveform_contrast,
            "top_waveform_contrasts": waveform_contrast[:20],
        }
        resource = monitor.finish()
        monitor_finished = True
        resource.update(
            {
                "elapsed_seconds": time.perf_counter() - started,
                "preferred_rss_delta_limit_bytes": PREFERRED_RSS_DELTA_BYTES,
                "hard_rss_delta_limit_bytes_exclusive": HARD_RSS_DELTA_BYTES,
                "preferred_passed": bool(
                    int(resource["sampled_peak_rss_delta_bytes"])
                    <= PREFERRED_RSS_DELTA_BYTES
                ),
                "hard_passed": bool(
                    int(resource["sampled_peak_rss_delta_bytes"])
                    < HARD_RSS_DELTA_BYTES
                ),
                "waveform_feature_bytes": int(waveform.features.nbytes),
                "context_feature_bytes": int(context.features.nbytes),
                "combined_probe_feature_bytes": int(combined_features.nbytes),
            }
        )
        if not resource["hard_passed"]:
            gate = {
                **gate,
                "passed": False,
                "decision": "controlled_reject_resource_gate_failed",
                "resource_gate_override": True,
            }
        result = {
            "schema_version": "convnext1d_false_alarm_phenotype_result_v1",
            "run_contract": contract,
            "scope": SCOPE,
            "promotable": False,
            "outer_held_accessed": False,
            "new_held_axis_consumed": False,
            "source_policy": selected_policy,
            "reconstructed_source_metric": metric,
            "source_model": {
                "event_mil_manifest_sha256": source_runner.SOURCE_MANIFEST_SHA256,
                "event_mil_result_sha256": source_runner.SOURCE_RESULT_SHA256,
                "budget_manifest_sha256": SOURCE_BUDGET_MANIFEST_SHA256,
                "budget_result_sha256": SOURCE_BUDGET_RESULT_SHA256,
                "source_result_scope": source_result["scope"],
            },
            "axis": {
                "alarms": int(alarm_rows.size),
                "detected_alarms": int(classification.detected_indices.size),
                "censored_alarms": int(classification.censored_indices.size),
                "false_alarms": int(classification.false_indices.size),
                "associated_alarms": int(np.count_nonzero(labels == 1)),
                "patients": int(np.unique(patient_codes).size),
                "records": len(records),
                "patient_record_isolation": True,
            },
            "feature_schema": {
                "context": list(ALARM_CONTEXT_FEATURE_NAMES_V1),
                "operational_context_additions": [
                    "montage_0",
                    "montage_1",
                    "montage_2",
                    *[f"lead{lead}_available" for lead in range(8)],
                ],
                "waveform": list(ALARM_WAVEFORM_FEATURE_NAMES_V1),
            },
            "feature_audit": {
                "context": dict(context.audit),
                "waveform": dict(waveform.audit),
                "source": source_evidence,
                "source_runtime": source_snapshot,
                "train_audit_sha256": train_audit_sha,
            },
            "crossfit": {
                "context_only": dict(context_oof.audit),
                "context_plus_waveform": dict(combined_oof.audit),
                "patient_auc": patient_auc_rows,
                "patient_auc_summary": patient_auc_summary,
            },
            "quality_gate_scans": {
                "context_only": context_scan,
                "context_plus_waveform": combined_scan,
            },
            "attribution": attribution,
            "source_quality_gate": gate,
            "decision": gate["decision"],
            "resource": resource,
        }
        arrays = {
            "alarm_rows.i64.npy": alarm_rows.astype("<i8", copy=False),
            "class_codes.u1.npy": class_codes.astype("u1", copy=False),
            "patient_codes.i64.npy": patient_codes.astype("<i8", copy=False),
            "record_codes.i64.npy": record_codes.astype("<i8", copy=False),
            "context_features.f32.npy": np.asarray(context.features, dtype="<f4"),
            "waveform_features.f32.npy": np.asarray(waveform.features, dtype="<f4"),
            "context_oof.f32.npy": np.asarray(
                context_oof.probabilities, dtype="<f4"
            ),
            "combined_oof.f32.npy": np.asarray(
                combined_oof.probabilities, dtype="<f4"
            ),
            "crossfit_folds.i1.npy": np.asarray(
                combined_oof.fold_tags, dtype="i1"
            ),
        }
        for name, values in arrays.items():
            _write_npy(staging / name, values)
        result_path = staging / "result.json"
        _write_json(result_path, result)
        artifact_hashes = {
            name: _sha256(staging / name) for name in sorted(arrays)
        }
        artifact_hashes["result.json"] = _sha256(result_path)
        manifest = {
            "schema_version": "convnext1d_false_alarm_phenotype_artifact_v1",
            "scope": SCOPE,
            "promotable": False,
            "decision": gate["decision"],
            "outer_held_accessed": False,
            "new_held_axis_consumed": False,
            "artifacts_sha256": artifact_hashes,
            "source_sha256": {
                "budget_manifest": SOURCE_BUDGET_MANIFEST_SHA256,
                "budget_result": SOURCE_BUDGET_RESULT_SHA256,
                "event_mil_manifest": source_runner.SOURCE_MANIFEST_SHA256,
                "event_mil_result": source_runner.SOURCE_RESULT_SHA256,
            },
            "code_sha256": {
                "runner": _sha256(Path(__file__).resolve()),
                "core": _sha256(
                    SCRIPT_DIR
                    / "optimized_pipeline"
                    / "convnext1d_false_alarm_phenotype_v1.py"
                ),
                "core_tests": _sha256(
                    REPO_ROOT
                    / "tests"
                    / "test_tusz_convnext1d_false_alarm_phenotype_v1.py"
                ),
                "runner_tests": _sha256(
                    REPO_ROOT
                    / "tests"
                    / "test_diagnose_tusz_convnext1d_false_alarm_phenotype_inner1_v1.py"
                ),
            },
        }
        _write_json(staging / "manifest.json", manifest)
        os.replace(staging, output)
        return manifest
    except BaseException as error:
        if staging.exists():
            failure = {
                "schema_version": "convnext1d_false_alarm_phenotype_failure_v1",
                "scope": SCOPE,
                "promotable": False,
                "outer_held_accessed": False,
                "new_held_axis_consumed": False,
                "error_type": type(error).__name__,
                "error": str(error),
                "elapsed_seconds": time.perf_counter() - started,
            }
            _write_json(staging / "failure.json", failure)
            failed = output.with_name(
                output.name + ".FAILED-" + uuid.uuid4().hex
            )
            os.replace(staging, failed)
        raise
    finally:
        if source is not None:
            source.close()
        if store is not None:
            store.close()
        if not monitor_finished:
            monitor.finish()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(_canonical(run_v1(args.output_dir)).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
