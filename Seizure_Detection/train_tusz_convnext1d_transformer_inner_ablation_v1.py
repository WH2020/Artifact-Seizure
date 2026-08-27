"""Train-only outer2/inner1 CNN+Tiny-Transformer diagnostic.

This independent runner is deliberately non-promotable.  It trains on the
outer-2 training patients outside inner fold 1, scores exactly the inner-1
held patients, freezes a diagnostic threshold on that train-only partition,
and always stops before outer-held access.  XGBoost is comparison-only and no
XGBoost score, candidate mask, TCN artifact, TUSZ dev, or TUSZ eval input is
loaded.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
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
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end import (
    load_train_timeline_store,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_evidence_v3 import (
    build_failure_evidence_v3,
    freeze_run_provenance_v3,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_run_support_v3 import (
    load_streaming_hybrid_source_v3,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_sampling_v3 import (
    EventBalancedSamplingConfigV3,
    build_event_balanced_sample_plan_v3,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_single_fold_v2 import (
    evaluate_timeline_partition,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_single_fold_v3 import (
    train_model_from_sample_plan_buffered_v3,
)
from Seizure_Detection.optimized_pipeline.convnext1d_transformer_end_to_end import (
    MAX_TRAINABLE_PARAMETERS,
    CausalConvNeXtTransformer1DEndToEnd,
    ConvNeXtTransformer1DConfig,
    score_records_dense_cnn_transformer_streaming,
)
from Seizure_Detection.optimized_pipeline.postprocessing import AlarmConfig


OUTER_FOLD = 2
INNER_FOLD = 1
SEED = 43
PREFERRED_RSS_DELTA_BYTES = 480 * 1024 * 1024
HARD_RSS_DELTA_BYTES = 512 * 1024 * 1024
MINIMUM_EVENT_SENSITIVITY = 0.86124
MAXIMUM_FALSE_ALARMS_PER_HOUR = 32.8292
MAXIMUM_DUTY_CYCLE = 0.10
FALLBACK_MANIFEST_SHA256 = (
    "5e8e7fc71bbc180544cad37a1c5a898cdb4ba7cb9c8d8a5fc4cd5b8fe1171945"
)
DEFAULT_FALLBACK_MANIFEST = (
    REPO_ROOT
    / "output"
    / "convnext1d_end_to_end"
    / "train_streaming_fallback_v3_seed42"
    / "trusted_manifest.json"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output"
    / "convnext1d_transformer"
    / "outer2_inner1_diagnostic_v2_seed43"
)
DIAGNOSTIC_REFERENCE_PATH = (
    REPO_ROOT
    / "output"
    / "convnext1d_end_to_end"
    / "inner1_event_sampling_ablation_v3_seed43"
    / "result.json"
)
DIAGNOSTIC_REFERENCE_SHA256 = (
    "0f0a5946dd75c64c25ddf2ad8cbfc9f2f076fc5723441b11a10c52405863896d"
)


_RUN_CONTRACT = {
    "scope": "train_only_outer2_inner1_cnn_transformer_diagnostic_v2",
    "source_split": "train",
    "outer_fold": OUTER_FOLD,
    "inner_fold": INNER_FOLD,
    "seed": SEED,
    "epochs": 1,
    "batch_size": 8,
    "shuffle_buffer_rows": 128,
    "endpoint_batch_size": 10,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "positive_samples_per_run": 3,
    "max_negative_per_record": 24,
    "background_negative_per_record": 1,
    "negative_to_positive_ratio": 2.0,
    "promotable": False,
    "outer_held_scoring_allowed": False,
    "candidate_policy": "none_full_timeline_dense_scan",
    "candidate_gate_used": False,
    "xgboost_role": "baseline_only_not_model_input_or_gate",
    "xgboost_scores_accessed": False,
    "tcn_accessed": False,
    "preferred_rss_delta_limit_bytes": PREFERRED_RSS_DELTA_BYTES,
    "hard_rss_delta_limit_bytes": HARD_RSS_DELTA_BYTES,
    "decision_time_semantics": "window_end_available_time_no_backfill",
    "scoring_source_read_mode": "exact_one_second_no_future_prefetch",
    "physical_future_signal_reads_allowed": False,
}


@dataclass(frozen=True)
class InnerPartition:
    inner_train_patients: tuple[str, ...]
    inner_held_patients: tuple[str, ...]
    outer_held_patients: tuple[str, ...]
    inner_train_codes: frozenset[int]
    inner_held_codes: frozenset[int]
    outer_held_codes: frozenset[int]


def build_dry_run_contract() -> dict[str, object]:
    """Return a detached deterministic contract without loading any dataset."""

    return dict(_RUN_CONTRACT)


def derive_inner_partition(
    *,
    inner_assignment: Mapping[str, int],
    outer_training: set[str],
    outer_held: set[str],
    patient_codes: Mapping[str, int],
) -> InnerPartition:
    """Derive the only patient partitions this diagnostic may use."""

    training = {str(value) for value in outer_training}
    held = {str(value) for value in outer_held}
    assignment = {str(patient): int(fold) for patient, fold in inner_assignment.items()}
    codes = {str(patient): int(code) for patient, code in patient_codes.items()}
    if not training or not held:
        raise ValueError("outer training and outer-held sets must be nonempty")
    if training & held:
        raise ValueError("outer-held patients overlap the outer-training partition")
    if set(assignment) != training:
        raise ValueError("inner assignments must exactly cover outer-training patients")
    if any(fold not in (0, 1, 2, 3) for fold in assignment.values()):
        raise ValueError("inner assignment contains an invalid fold")
    if set(codes) != training | held or len(set(codes.values())) != len(codes):
        raise ValueError("patient code map must exactly and uniquely cover all patients")
    inner_held = {patient for patient, fold in assignment.items() if fold == INNER_FOLD}
    inner_train = training - inner_held
    if not inner_train or not inner_held:
        raise ValueError("inner train and inner-held partitions must be nonempty")
    if inner_train & held or inner_held & held:
        raise ValueError("outer-held patient entered an inner partition")
    return InnerPartition(
        inner_train_patients=tuple(sorted(inner_train)),
        inner_held_patients=tuple(sorted(inner_held)),
        outer_held_patients=tuple(sorted(held)),
        inner_train_codes=frozenset(codes[patient] for patient in inner_train),
        inner_held_codes=frozenset(codes[patient] for patient in inner_held),
        outer_held_codes=frozenset(codes[patient] for patient in held),
    )


def validate_scoring_and_threshold_scope(
    *,
    source_split: str,
    scored_patient_codes: set[int] | frozenset[int],
    scored_row_patient_codes: Sequence[int],
    inner_held_codes: set[int] | frozenset[int],
    outer_held_codes: set[int] | frozenset[int],
    outer_held_accessed: bool,
) -> None:
    """Reject any score/threshold axis other than exact train inner-held data."""

    if source_split != "train":
        raise ValueError("threshold source must be TUSZ train")
    scored = {int(value) for value in scored_patient_codes}
    row_codes = {int(value) for value in scored_row_patient_codes}
    expected = {int(value) for value in inner_held_codes}
    outer = {int(value) for value in outer_held_codes}
    if outer_held_accessed or scored & outer:
        raise ValueError("outer-held patients cannot be scored or accessed")
    if row_codes & outer:
        raise ValueError("outer-held row entered scoring or threshold selection")
    if not expected or scored != expected:
        raise ValueError("scoring must cover the exact inner-held patient set")
    if row_codes != expected:
        raise ValueError("threshold selection must contain exact inner-held rows")


def assess_diagnostic_gate(
    *,
    selected_metrics: Mapping[str, object],
    resource: Mapping[str, object],
) -> dict[str, object]:
    """Evaluate the predeclared joint diagnostic gate without promoting it."""

    try:
        sensitivity = float(selected_metrics["event_sensitivity"])
        false_alarms = float(selected_metrics["false_alarms_per_hour"])
        duty = float(selected_metrics["duty_cycle"])
        rss = int(resource["sampled_peak_rss_delta_bytes"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("diagnostic gate evidence is incomplete") from error
    if (
        not np.isfinite([sensitivity, false_alarms, duty]).all()
        or not 0.0 <= sensitivity <= 1.0
        or false_alarms < 0.0
        or not 0.0 <= duty <= 1.0
        or rss < 0
    ):
        raise ValueError("diagnostic gate evidence is outside valid ranges")
    checks = {
        "event_sensitivity_passed": sensitivity >= MINIMUM_EVENT_SENSITIVITY,
        "false_alarms_per_hour_passed": false_alarms <= MAXIMUM_FALSE_ALARMS_PER_HOUR,
        "duty_cycle_passed": duty <= MAXIMUM_DUTY_CYCLE,
        "preferred_resource_passed": rss <= PREFERRED_RSS_DELTA_BYTES,
        "hard_resource_passed": rss < HARD_RSS_DELTA_BYTES,
    }
    all_required = bool(
        checks["event_sensitivity_passed"]
        and checks["false_alarms_per_hour_passed"]
        and checks["duty_cycle_passed"]
        and checks["hard_resource_passed"]
    )
    return {
        **checks,
        "all_required_passed": all_required,
        "decision": (
            "eligible_for_independent_confirmation_inner"
            if all_required
            else "controlled_stop_no_outer_access"
        ),
        "observed": {
            "event_sensitivity": sensitivity,
            "false_alarms_per_hour": false_alarms,
            "duty_cycle": duty,
            "sampled_peak_rss_delta_bytes": rss,
        },
        "limits": {
            "minimum_event_sensitivity": MINIMUM_EVENT_SENSITIVITY,
            "maximum_false_alarms_per_hour": MAXIMUM_FALSE_ALARMS_PER_HOUR,
            "maximum_duty_cycle": MAXIMUM_DUTY_CYCLE,
            "preferred_rss_delta_bytes": PREFERRED_RSS_DELTA_BYTES,
            "hard_rss_delta_bytes_exclusive": HARD_RSS_DELTA_BYTES,
        },
    }


def select_diagnostic_threshold_row(
    grid: Sequence[Mapping[str, object]],
) -> tuple[dict[str, float], dict[str, object]]:
    """Select a joint-feasible point when one exists, else a diagnostic fallback."""

    normalized: list[dict[str, float]] = []
    for raw in grid:
        try:
            row = {
                "threshold": float(raw["threshold"]),
                "event_sensitivity": float(raw["event_sensitivity"]),
                "false_alarms_per_hour": float(raw["false_alarms_per_hour"]),
                "duty_cycle": float(raw["duty_cycle"]),
            }
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("threshold grid row is incomplete") from error
        if (
            not np.isfinite(list(row.values())).all()
            or not 0.0 <= row["threshold"] <= 1.0
            or not 0.0 <= row["event_sensitivity"] <= 1.0
            or row["false_alarms_per_hour"] < 0.0
            or not 0.0 <= row["duty_cycle"] <= 1.0
        ):
            raise ValueError("threshold grid row is outside valid ranges")
        normalized.append(row)
    if not normalized:
        raise ValueError("threshold grid must be nonempty")

    duty_feasible = [
        row for row in normalized if row["duty_cycle"] <= MAXIMUM_DUTY_CYCLE
    ]
    if not duty_feasible:
        raise RuntimeError("diagnostic threshold grid has no duty-feasible setting")
    joint_feasible = [
        row
        for row in duty_feasible
        if row["event_sensitivity"] >= MINIMUM_EVENT_SENSITIVITY
        and row["false_alarms_per_hour"] <= MAXIMUM_FALSE_ALARMS_PER_HOUR
    ]
    selection_pool = joint_feasible if joint_feasible else duty_feasible
    selected = min(
        selection_pool,
        key=lambda row: (
            -row["event_sensitivity"],
            row["false_alarms_per_hour"],
            row["duty_cycle"],
            -row["threshold"],
        ),
    )
    diagnostics = {
        "grid_points": len(normalized),
        "duty_feasible_points": len(duty_feasible),
        "joint_feasible_points": len(joint_feasible),
        "selection_scope": (
            "joint_metric_feasible"
            if joint_feasible
            else "duty_feasible_diagnostic_fallback"
        ),
        "joint_limits": {
            "minimum_event_sensitivity": MINIMUM_EVENT_SENSITIVITY,
            "maximum_false_alarms_per_hour": MAXIMUM_FALSE_ALARMS_PER_HOUR,
            "maximum_duty_cycle": MAXIMUM_DUTY_CYCLE,
        },
    }
    return dict(selected), diagnostics


def filter_inner_held_true_events(
    true_events: Sequence[object],
    *,
    inner_held_record_ids: set[str] | frozenset[str],
    outer_held_record_ids: set[str] | frozenset[str],
) -> tuple[object, ...]:
    """Materialize only inner-held truth before threshold selection."""

    inner = {str(value) for value in inner_held_record_ids}
    outer = {str(value) for value in outer_held_record_ids}
    if not inner or not outer or inner & outer:
        raise ValueError("inner-held and outer-held record sets must be nonempty/disjoint")
    selected = tuple(
        event for event in true_events if str(getattr(event, "record_id", "")) in inner
    )
    if any(str(getattr(event, "record_id", "")) in outer for event in selected):
        raise RuntimeError("outer-held truth entered inner-held evaluation")
    return selected


def _identifier_sha256(values: Sequence[object] | set[object]) -> str:
    normalized = sorted(str(value) for value in values)
    return hashlib.sha256(_canonical(normalized)).hexdigest()


def _row_axis_sha256(values: Sequence[int] | np.ndarray) -> tuple[int, str]:
    rows = np.asarray(values, dtype="<i8")
    if rows.ndim != 1 or rows.size == 0 or np.any(rows < 0):
        raise ValueError("partition row axis must be a nonempty nonnegative vector")
    return int(rows.size), hashlib.sha256(rows.tobytes(order="C")).hexdigest()


def build_partition_evidence(
    *,
    inner_train_patient_ids: Sequence[str],
    inner_held_patient_ids: Sequence[str],
    outer_held_patient_ids: Sequence[str],
    inner_held_record_ids: Sequence[str],
    outer_held_record_ids: Sequence[str],
    sampled_rows: Sequence[int] | np.ndarray,
    scored_rows: Sequence[int] | np.ndarray,
    scored_record_ids: Sequence[str],
    scored_source_sha256: str,
    inner_held_true_events: Sequence[object],
) -> dict[str, object]:
    """Persist auditable partition hashes without publishing patient identifiers."""

    inner_train = {str(value) for value in inner_train_patient_ids}
    inner_held = {str(value) for value in inner_held_patient_ids}
    outer_held = {str(value) for value in outer_held_patient_ids}
    if (
        not inner_train
        or not inner_held
        or not outer_held
        or inner_train & inner_held
        or inner_train & outer_held
        or inner_held & outer_held
    ):
        raise ValueError("patient partitions must be nonempty and pairwise disjoint")
    inner_records = {str(value) for value in inner_held_record_ids}
    outer_records = {str(value) for value in outer_held_record_ids}
    scored_records = {str(value) for value in scored_record_ids}
    if (
        not inner_records
        or not outer_records
        or inner_records & outer_records
        or scored_records != inner_records
    ):
        raise ValueError("scored records must exactly equal inner-held records")
    if (
        len(scored_source_sha256) != 64
        or any(character not in "0123456789abcdef" for character in scored_source_sha256)
    ):
        raise ValueError("scored source SHA-256 is invalid")
    event_records = [
        str(getattr(event, "record_id", "")) for event in inner_held_true_events
    ]
    if any(record not in inner_records for record in event_records):
        raise ValueError("non-inner-held event entered partition evidence")
    event_rows = [
        {
            "record_id": str(getattr(event, "record_id", "")),
            "start_seconds": getattr(event, "start_seconds", None),
            "end_seconds": getattr(event, "end_seconds", None),
        }
        for event in inner_held_true_events
    ]
    sampled_count, sampled_sha = _row_axis_sha256(sampled_rows)
    scored_count, scored_sha = _row_axis_sha256(scored_rows)
    return {
        "schema_version": "cnn_transformer_partition_evidence_v2",
        "inner_train_patients": len(inner_train),
        "inner_train_patient_ids_sha256": _identifier_sha256(inner_train),
        "inner_held_patients": len(inner_held),
        "inner_held_patient_ids_sha256": _identifier_sha256(inner_held),
        "outer_held_patients": len(outer_held),
        "outer_held_patient_ids_sha256": _identifier_sha256(outer_held),
        "inner_held_records": len(inner_records),
        "inner_held_record_ids_sha256": _identifier_sha256(inner_records),
        "outer_held_records": len(outer_records),
        "outer_held_record_ids_sha256": _identifier_sha256(outer_records),
        "sampled_rows": sampled_count,
        "sampled_rows_sha256": sampled_sha,
        "scored_rows": scored_count,
        "scored_rows_sha256": scored_sha,
        "scored_record_ids_sha256": _identifier_sha256(scored_records),
        "scored_source_sha256": scored_source_sha256,
        "inner_held_true_events": len(event_rows),
        "inner_held_true_events_sha256": hashlib.sha256(
            _canonical(event_rows)
        ).hexdigest(),
        "full_train_truth_file_authenticated": True,
        "inner_held_truth_filtered_before_evaluation": True,
        "outer_held_truth_used": False,
        "outer_held_waveforms_read": False,
        "outer_held_scores_computed": False,
    }
def make_unified_diagnostic_result(
    *,
    model_config: Mapping[str, object],
    parameter_count: int,
    training: Mapping[str, object],
    threshold: Mapping[str, object],
    alarm_config: Mapping[str, object],
    model_metrics: Mapping[str, object],
    threshold_grid: Sequence[Mapping[str, object]],
    diagnostic_gate: Mapping[str, object],
    resource: Mapping[str, object],
    source: Mapping[str, object],
    partition_evidence: Mapping[str, object],
    diagnostic_reference: Mapping[str, object],
    phase_timing: Mapping[str, object],
    provenance: Mapping[str, object],
    elapsed_seconds: float,
) -> dict[str, object]:
    """Build the comparison-compatible, permanently non-promotable result."""

    if (
        isinstance(parameter_count, bool)
        or not isinstance(parameter_count, int)
        or not 0 < parameter_count <= MAX_TRAINABLE_PARAMETERS
    ):
        raise ValueError("model parameter budget is invalid or exceeded")
    if threshold.get("source_split") != "train" or int(
        threshold.get("outer_fold", OUTER_FOLD)
    ) != OUTER_FOLD:
        raise ValueError("inner-fold threshold must use outer2 TUSZ train only")
    if int(training.get("future_samples_read", -1)) != 0:
        raise ValueError("training audit reports a future-sample dependency")
    if (
        partition_evidence.get("inner_held_truth_filtered_before_evaluation")
        is not True
        or partition_evidence.get("outer_held_truth_used") is not False
        or partition_evidence.get("outer_held_waveforms_read") is not False
        or partition_evidence.get("outer_held_scores_computed") is not False
    ):
        raise ValueError("partition evidence does not prove outer-held isolation")
    elapsed = float(elapsed_seconds)
    if not np.isfinite(elapsed) or elapsed < 0:
        raise ValueError("elapsed_seconds must be finite and nonnegative")
    metrics = dict(model_metrics)
    return {
        "schema_version": "unified_confirmation_result_v1",
        "scope": _RUN_CONTRACT["scope"],
        "promotable": False,
        "promotion_status": "single_inner_diagnostic_never_outer_promotable",
        "decision": "controlled_stop_no_outer_access",
        "source_split": "train",
        "outer_fold": OUTER_FOLD,
        "inner_fold": INNER_FOLD,
        "outer_held_accessed": False,
        "candidate_policy": "none_full_timeline_dense_scan",
        "candidate_gate_used": False,
        "xgboost_role": "baseline_only_not_model_input_or_gate",
        "xgboost_scores_accessed": False,
        "xgboost_80d_baseline_metrics": None,
        "tcn_comparison_status": "not_accessed_parallel_boundary",
        "tcn_accessed": False,
        "model_family": "causal_convnext1d_tiny_transformer",
        "model_metrics": metrics,
        "cnn_transformer_metrics": dict(metrics),
        "model_config": dict(model_config),
        "parameter_count": parameter_count,
        "run_contract": build_dry_run_contract(),
        "training": dict(training),
        "threshold": dict(threshold),
        "alarm_config": dict(alarm_config),
        "threshold_grid": [dict(row) for row in threshold_grid],
        "diagnostic_gate": dict(diagnostic_gate),
        "resource": dict(resource),
        "source": dict(source),
        "partition_evidence": dict(partition_evidence),
        "diagnostic_reference": dict(diagnostic_reference),
        "phase_timing": dict(phase_timing),
        "provenance": dict(provenance),
        "elapsed_seconds": elapsed,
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
    path.write_bytes(_canonical(value))


def _write_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        np.save(handle, np.asarray(value), allow_pickle=False)


def _progress(phase: str, **values: object) -> None:
    print(_canonical({"phase": phase, **values}).decode("utf-8"), flush=True)


def _runtime() -> dict[str, object]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "device": "cpu",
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


def _threshold_candidates(probabilities: np.ndarray) -> tuple[float, ...]:
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("threshold probabilities must be a finite nonempty vector")
    fixed = np.linspace(0.0, 1.0, 201)
    quantiles = np.quantile(values, np.linspace(0.0, 1.0, 101))
    return tuple(sorted({float(value) for value in np.concatenate((fixed, quantiles))}))


def _select_inner_diagnostic_threshold(
    store: object,
    rows: np.ndarray,
    probabilities: np.ndarray,
    true_events: Sequence[object],
) -> tuple[dict[str, object], AlarmConfig, list[dict[str, float]], dict[str, object]]:
    grid: list[dict[str, float]] = []
    for value in _threshold_candidates(probabilities):
        metrics = evaluate_timeline_partition(
            store,
            rows,
            probabilities,
            true_events=true_events,
            alarm_config=_base_alarm(value),
            early_detection_tolerance_seconds=30.0,
        )
        event = metrics["event"]
        grid.append(
            {
                "threshold": value,
                "event_sensitivity": float(event["event_sensitivity"]),
                "false_alarms_per_hour": float(event["false_alarms_per_hour"]),
                "duty_cycle": float(event["alarm_duty_cycle"]),
            }
        )
    selected, selection_diagnostics = select_diagnostic_threshold_row(grid)
    alarm = _base_alarm(selected["threshold"])
    metrics = evaluate_timeline_partition(
        store,
        rows,
        probabilities,
        true_events=true_events,
        alarm_config=alarm,
        early_detection_tolerance_seconds=30.0,
    )
    threshold = {
        "schema_version": "train_inner_diagnostic_threshold_v1",
        "source_split": "train",
        "source_partition": "outer2_inner1_held_only",
        "outer_fold": OUTER_FOLD,
        "inner_fold": INNER_FOLD,
        "outer_held_accessed": False,
        "value": float(selected["threshold"]),
        "selection_policy": "joint_feasible_then_duty_diagnostic_fallback_v2",
        "selection_diagnostics": selection_diagnostics,
        "selected_metrics": dict(selected),
    }
    return threshold, alarm, grid, metrics


def _code_paths() -> dict[str, Path]:
    pipeline = SCRIPT_DIR / "optimized_pipeline"
    return {
        "cnn_transformer_runner": Path(__file__).resolve(),
        "source_contract": SCRIPT_DIR / "run_tusz_convnext1d_end_to_end_single_fold.py",
        "cnn_transformer_model": pipeline / "convnext1d_transformer_end_to_end.py",
        "convnext_primitives": pipeline / "convnext1d_confirmation.py",
        "timeline_store": pipeline / "convnext1d_end_to_end.py",
        "event_sampling_v3": pipeline / "convnext1d_end_to_end_sampling_v3.py",
        "buffered_training_v3": pipeline / "convnext1d_end_to_end_single_fold_v3.py",
        "metric_helpers_v2": pipeline / "convnext1d_end_to_end_single_fold_v2.py",
        "signal_source_v3": pipeline / "convnext1d_end_to_end_signal_source_v3.py",
        "source_loader_v3": pipeline / "convnext1d_end_to_end_run_support_v3.py",
        "evidence_v3": pipeline / "convnext1d_end_to_end_evidence_v3.py",
        "metrics": pipeline / "metrics.py",
        "postprocessing": pipeline / "postprocessing.py",
    }


def _source_paths() -> dict[str, Path]:
    timeline = source_contract.DEFAULT_TIMELINE_STORE
    result = {
        "fold_manifest": source_contract.DEFAULT_FOLD_MANIFEST,
        "train_audit": source_contract.DEFAULT_TRAIN_AUDIT,
        "train_durations": source_contract.DEFAULT_TRAIN_DURATIONS,
        "train_events": source_contract.DEFAULT_TRAIN_EVENTS,
        "packed_manifest": source_contract.DEFAULT_PACKED_MANIFEST,
        "trusted_fallback_manifest": DEFAULT_FALLBACK_MANIFEST,
        "trusted_fallback_build_evidence": (
            DEFAULT_FALLBACK_MANIFEST.parent / "build_evidence.json"
        ),
        "diagnostic_reference": DIAGNOSTIC_REFERENCE_PATH,
    }
    for name in (
        "schema.json",
        "labels.i8",
        "outer_fold.i8",
        "patient_code.u16",
        "record_code.u16",
        "starts.f64",
        "records.jsonl",
    ):
        result[f"timeline_{name}"] = timeline / name
    return result


def _hash_declared(paths: Mapping[str, str | Path]) -> dict[str, str]:
    return {name: _sha256(path) for name, path in sorted(paths.items())}


def run(output_dir: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    """Execute one bounded train-only inner diagnostic and atomically publish it."""

    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite CNN+Transformer diagnostic: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    code_paths = _code_paths()
    source_paths = _source_paths()
    frozen = freeze_run_provenance_v3(
        code_paths=code_paths,
        source_paths=source_paths,
        trusted_cache_manifest_path=DEFAULT_FALLBACK_MANIFEST,
        expected_cache_manifest_sha256=FALLBACK_MANIFEST_SHA256,
    )
    monitor = source_contract._PeakRSSMonitor()
    monitor.__enter__()
    store = None
    source = None
    resource = None
    try:
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
        torch.use_deterministic_algorithms(True)
        store = load_train_timeline_store(
            source_contract.DEFAULT_TIMELINE_STORE,
            expected_schema_sha256=source_contract.TIMELINE_SCHEMA_SHA256,
        )
        fold = source_contract._load_json(
            source_contract.DEFAULT_FOLD_MANIFEST,
            source_contract.FROZEN_SOURCE_SHA256["fold_manifest"],
            "frozen patient fold manifest",
        )
        inner_assignment, outer_training, outer_held = source_contract._validate_outer_manifest(
            fold, store
        )
        patient_codes = source_contract._patient_code_map(store)
        partition = derive_inner_partition(
            inner_assignment=inner_assignment,
            outer_training=outer_training,
            outer_held=outer_held,
            patient_codes=patient_codes,
        )
        _audit, _edf_root, all_true_events = source_contract._load_bound_train_sources(
            store,
            source_contract.DEFAULT_TRAIN_AUDIT,
            source_contract.DEFAULT_TRAIN_DURATIONS,
            source_contract.DEFAULT_TRAIN_EVENTS,
        )
        inner_held_record_ids = {
            str(int(record["record_code"]))
            for record in store.records
            if int(record["patient_code"]) in partition.inner_held_codes
        }
        outer_held_record_ids = {
            str(int(record["record_code"]))
            for record in store.records
            if int(record["patient_code"]) in partition.outer_held_codes
        }
        inner_held_true_events = filter_inner_held_true_events(
            all_true_events,
            inner_held_record_ids=inner_held_record_ids,
            outer_held_record_ids=outer_held_record_ids,
        )
        all_codes = set(patient_codes.values())
        sampling = EventBalancedSamplingConfigV3(
            seed=SEED,
            positive_samples_per_run=int(_RUN_CONTRACT["positive_samples_per_run"]),
            max_negative_per_record=int(_RUN_CONTRACT["max_negative_per_record"]),
            background_negative_per_record=int(
                _RUN_CONTRACT["background_negative_per_record"]
            ),
            negative_to_positive_ratio=float(_RUN_CONTRACT["negative_to_positive_ratio"]),
            short_event_weight=2.0,
            medium_event_weight=1.5,
        )
        plan = build_event_balanced_sample_plan_v3(
            store.labels,
            store.patient_codes,
            store.record_codes,
            store.outer_folds,
            train_patient_codes=set(partition.inner_train_codes),
            held_patient_codes=all_codes - set(partition.inner_train_codes),
            config=sampling,
        )
        source, source_evidence = load_streaming_hybrid_source_v3(
            store,
            packed_manifest_path=source_contract.DEFAULT_PACKED_MANIFEST,
            expected_packed_manifest_sha256=source_contract.PACKED_MANIFEST_SHA256,
            fallback_manifest_path=DEFAULT_FALLBACK_MANIFEST,
            expected_fallback_manifest_sha256=FALLBACK_MANIFEST_SHA256,
            expected_patient_codes=patient_codes,
        )
        model_config = ConvNeXtTransformer1DConfig()
        torch.manual_seed(SEED)
        model = CausalConvNeXtTransformer1DEndToEnd(model_config)
        _progress(
            "cnn_transformer_inner_training_started",
            sampled_rows=int(plan.row_indices.size),
            batch_size=_RUN_CONTRACT["batch_size"],
        )
        training_started = time.perf_counter()
        training = train_model_from_sample_plan_buffered_v3(
            model,
            store,
            plan,
            source,
            seed=SEED,
            epochs=int(_RUN_CONTRACT["epochs"]),
            batch_size=int(_RUN_CONTRACT["batch_size"]),
            shuffle_buffer_rows=int(_RUN_CONTRACT["shuffle_buffer_rows"]),
            learning_rate=float(_RUN_CONTRACT["learning_rate"]),
            weight_decay=float(_RUN_CONTRACT["weight_decay"]),
        )
        training_elapsed = time.perf_counter() - training_started
        _progress(
            "cnn_transformer_inner_scoring_started",
            held_patients=len(partition.inner_held_codes),
        )
        scoring_started = time.perf_counter()
        scored = score_records_dense_cnn_transformer_streaming(
            model,
            store,
            set(partition.inner_held_codes),
            source,
            endpoint_batch_size=int(_RUN_CONTRACT["endpoint_batch_size"]),
        )
        scoring_elapsed = time.perf_counter() - scoring_started
        validate_scoring_and_threshold_scope(
            source_split="train",
            scored_patient_codes=set(scored.patient_codes),
            scored_row_patient_codes=np.asarray(
                store.patient_codes[scored.row_indices], dtype=np.int64
            ).tolist(),
            inner_held_codes=partition.inner_held_codes,
            outer_held_codes=partition.outer_held_codes,
            outer_held_accessed=False,
        )
        partition_evidence = build_partition_evidence(
            inner_train_patient_ids=partition.inner_train_patients,
            inner_held_patient_ids=partition.inner_held_patients,
            outer_held_patient_ids=partition.outer_held_patients,
            inner_held_record_ids=tuple(sorted(inner_held_record_ids)),
            outer_held_record_ids=tuple(sorted(outer_held_record_ids)),
            sampled_rows=plan.row_indices,
            scored_rows=scored.row_indices,
            scored_record_ids=tuple(str(value) for value in scored.record_codes),
            scored_source_sha256=scored.source_sha256,
            inner_held_true_events=inner_held_true_events,
        )
        threshold_started = time.perf_counter()
        threshold, alarm, grid, metrics = _select_inner_diagnostic_threshold(
            store,
            scored.row_indices,
            scored.probabilities,
            inner_held_true_events,
        )
        threshold_elapsed = time.perf_counter() - threshold_started
        source_snapshot = source.snapshot()
        torch.save(model.state_dict(), staging / "model_state.pt")
        _write_npy(staging / "row_indices.i64.npy", np.asarray(scored.row_indices, dtype="<i8"))
        _write_npy(
            staging / "probabilities.f32.npy",
            np.asarray(scored.probabilities, dtype="<f4"),
        )
        resource = monitor.finish()
        gate = assess_diagnostic_gate(
            selected_metrics=threshold["selected_metrics"], resource=resource
        )
        code_at_end = _hash_declared(frozen.code_paths)
        source_at_end = _hash_declared(frozen.source_paths)
        drift = (
            code_at_end != dict(frozen.code_sha256_at_start)
            or source_at_end != dict(frozen.source_sha256_at_start)
            or _sha256(DEFAULT_FALLBACK_MANIFEST)
            != frozen.trusted_cache_manifest_sha256
        )
        if drift:
            raise RuntimeError("CNN+Transformer diagnostic code/source drift detected")
        diagnostic_reference = {
            "schema_version": "cnn_transformer_diagnostic_reference_v2",
            "model_family": "pure_causal_convnext1d_v2_same_inner",
            "role": "predeclared_inner_routing_gate_not_xgboost_formal_result",
            "artifact_path": str(DIAGNOSTIC_REFERENCE_PATH.relative_to(REPO_ROOT)),
            "artifact_sha256": DIAGNOSTIC_REFERENCE_SHA256,
            "reference_manifest_sha256": (
                "27d8cb55ee864277173cdd899df4d8567eb5e744bebcf7af080cabd2acfb6b3f"
            ),
            "reference_pareto": {
                "event_sensitivity": 0.861244019138756,
                "false_alarms_per_hour": 32.8292404196774,
                "duty_cycle": 0.08816162166339234,
                "threshold": 0.34839314460754395,
            },
            "applied_rounded_limits": {
                "minimum_event_sensitivity": MINIMUM_EVENT_SENSITIVITY,
                "maximum_false_alarms_per_hour": MAXIMUM_FALSE_ALARMS_PER_HOUR,
                "maximum_duty_cycle": MAXIMUM_DUTY_CYCLE,
            },
            "formal_xgboost_comparison_status": (
                "not_evaluated_single_inner_diagnostic"
            ),
        }
        result = make_unified_diagnostic_result(
            model_config=asdict(model_config),
            parameter_count=model.parameter_count,
            training=training,
            threshold=threshold,
            alarm_config=asdict(alarm),
            model_metrics=metrics,
            threshold_grid=grid,
            diagnostic_gate=gate,
            resource=resource,
            source={**source_evidence, "snapshot": source_snapshot},
            partition_evidence=partition_evidence,
            diagnostic_reference=diagnostic_reference,
            phase_timing={
                "training_elapsed_seconds": training_elapsed,
                "scoring_elapsed_seconds": scoring_elapsed,
                "threshold_evaluation_elapsed_seconds": threshold_elapsed,
                "scored_decisions": int(scored.row_indices.size),
                "end_to_end_scoring_decisions_per_second": float(
                    scored.row_indices.size / scoring_elapsed
                ),
            },
            provenance={
                "code_sha256_at_start": dict(frozen.code_sha256_at_start),
                "source_sha256_at_start": dict(frozen.source_sha256_at_start),
                "trusted_cache_manifest_sha256": frozen.trusted_cache_manifest_sha256,
                "code_sha256_at_end": code_at_end,
                "source_sha256_at_end": source_at_end,
                "drift_detected": False,
            },
            elapsed_seconds=time.perf_counter() - started,
        )
        result["sampling_config"] = asdict(sampling)
        result["sampling_provenance"] = list(plan.provenance)
        result["runtime"] = _runtime()
        _write_json(staging / "result.json", result)
        artifacts = {
            path.relative_to(staging).as_posix(): _sha256(path)
            for path in sorted(staging.rglob("*"))
            if path.is_file()
        }
        manifest = {
            "schema_version": "cnn_transformer_inner_diagnostic_artifact_v2",
            "scope": result["scope"],
            "promotable": False,
            "decision": result["decision"],
            "diagnostic_gate": gate,
            "result_sha256": artifacts["result.json"],
            "artifacts_sha256": artifacts,
            "resource": resource,
            "elapsed_seconds": result["elapsed_seconds"],
        }
        _write_json(staging / "manifest.json", manifest)
        staging.replace(output)
        _progress(
            "cnn_transformer_inner_diagnostic_published",
            output=str(output),
            manifest_sha256=_sha256(output / "manifest.json"),
            decision=result["decision"],
            gate_eligible=gate["all_required_passed"],
        )
        return result
    except BaseException as error:
        if resource is None and monitor._thread.is_alive():
            resource = monitor.finish()
        try:
            failure = build_failure_evidence_v3(
                frozen,
                error,
                code_paths=code_paths,
                source_paths=source_paths,
                resource=resource,
                elapsed_seconds=time.perf_counter() - started,
            )
            _write_json(staging / "failure.json", failure)
            failed = output.with_name(output.name + ".FAILED-" + uuid.uuid4().hex)
            staging.replace(failed)
            _progress(
                "cnn_transformer_inner_diagnostic_failed",
                evidence=str(failed),
                error_type=type(error).__name__,
            )
        except BaseException:
            pass
        raise
    finally:
        if source is not None:
            source.close()
        if store is not None:
            store.close()
        gc.collect()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--dry-run-contract",
        action="store_true",
        help="print the frozen contract without loading TUSZ data",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.dry_run_contract:
        print(_canonical(build_dry_run_contract()).decode("utf-8"))
        return
    run(args.output_dir)


if __name__ == "__main__":
    main()


__all__ = [
    "DEFAULT_OUTPUT",
    "InnerPartition",
    "assess_diagnostic_gate",
    "build_partition_evidence",
    "build_dry_run_contract",
    "derive_inner_partition",
    "filter_inner_held_true_events",
    "make_unified_diagnostic_result",
    "run",
    "select_diagnostic_threshold_row",
    "validate_scoring_and_threshold_scope",
]
