"""Train-only source nested OOF for the causal ConvNeXt episode MLP v5.

The runner opens only TUSZ train source folds 1/2/3.  It never opens fold 0,
dev/eval, Transformer probabilities, XGBoost scores, or TCN artifacts.  A
source pass only authorizes a separate target confirmation run.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import gc
import hashlib
import json
import math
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
    train_tusz_convnext1d_episode_notification_source_v4 as v4r,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end import (  # noqa: E402
    load_train_timeline_store,
)
from Seizure_Detection.optimized_pipeline.convnext1d_episode_ranker_mlp_v5 import (  # noqa: E402
    EPISODE_MLP_FEATURE_NAMES_V5,
    EpisodeMLPSampleConfigV5,
    EpisodeMLPTrainingConfigV5,
    FrozenEpisodeMLPRankerV5,
    augment_causal_episode_features_v5,
    build_episode_mlp_sample_plan_v5,
    fit_episode_mlp_ranker_v5,
)


OUTER_FOLD = 2
SOURCE_FOLDS = (1, 2, 3)
TARGET_FOLD = 0
SEED = 43
PREFERRED_RSS_DELTA_BYTES = 480 * 1024 * 1024
HARD_RSS_DELTA_BYTES = 512 * 1024 * 1024
SOURCE_CACHE_SHA256 = v4r.SOURCE_CACHE_SHA256
TARGET_CACHE_SHA256: dict[int, dict[str, str]] = {}
EXPECTED_FOLD_MANIFEST_SHA256 = v4r.EXPECTED_FOLD_MANIFEST_SHA256
SOURCE_CONVNEXT_BASELINE = v4r.SOURCE_CONVNEXT_BASELINE
DEFAULT_INPUT_ROOT = v4r.DEFAULT_INPUT_ROOT
DEFAULT_CACHE_ROOT = v4r.DEFAULT_V1_CACHE_ROOT
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output"
    / "convnext1d_episode_ranker_mlp"
    / "source_nested_v5_seed43"
)


_RUN_CONTRACT = {
    "schema_version": "convnext1d_episode_ranker_mlp_run_contract_v5",
    "scope": "train_only_outer2_source_nested_episode_ranker_mlp_v5",
    "source_split": "train",
    "outer_fold": OUTER_FOLD,
    "source_folds": list(SOURCE_FOLDS),
    "source_nested_routes": {
        "1": [2, 3],
        "2": [1, 3],
        "3": [1, 2],
    },
    "target_fold": TARGET_FOLD,
    "target_evaluation_enabled": False,
    "target_fold_accessed": False,
    "source_pass_authorizes_separate_target_run_only": True,
    "seed": SEED,
    "strictly_causal": True,
    "future_candidate_rows_read": 0,
    "future_signal_samples_read": 0,
    "notification_seconds": 1.0,
    "merge_gap_seconds": 0.0,
    "refractory_seconds": 30.0,
    "one_notification_per_candidate_episode": True,
    "candidate_can_create_new_alarms": False,
    "threshold_frozen_from_source_nested_oof": True,
    "target_metrics_used_for_selection": False,
    "transformer_probability_files_opened": False,
    "xgboost_accessed": False,
    "tcn_accessed": False,
    "dev_eval_accessed": False,
    "outer_held_accessed": False,
    "formal_nested_oof_authorized": False,
    "promotable": False,
}


def _canonical(value: object) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _write_json(path: Path, value: object) -> None:
    path.write_text(_canonical(value) + "\n", encoding="utf-8")


def _write_npy(path: Path, values: np.ndarray) -> None:
    with path.open("wb") as stream:
        np.save(stream, values, allow_pickle=False)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _array_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _progress(phase: str, **values: object) -> None:
    print(_canonical({"phase": phase, **values}), flush=True)


def build_dry_run_contract() -> dict[str, object]:
    return json.loads(_canonical(_RUN_CONTRACT))


def build_mlp_config_v5() -> EpisodeMLPTrainingConfigV5:
    return EpisodeMLPTrainingConfigV5(
        hidden_units=12,
        maximum_iterations=48,
        learning_rate=0.02,
        l2=2e-4,
        pairwise_loss_weight=0.45,
        seed=SEED,
    )


def build_episode_sample_config_v5() -> EpisodeMLPSampleConfigV5:
    return EpisodeMLPSampleConfigV5(
        maximum_negative_episodes=20_000,
        maximum_negative_per_patient=250,
        maximum_negative_per_record=40,
        seed=SEED,
    )


def source_gate_authorizes_separate_target_v5(
    result: Mapping[str, object],
) -> bool:
    return bool(
        result.get("source_gate_passed") is True
        and result.get("source_resource_gate_passed") is True
        and result.get("threshold_frozen_from_source_nested_oof") is True
        and result.get("target_metrics_used_for_selection") is False
    )


def assert_sparse_full_metric_match_v5(
    sparse: Mapping[str, float], full: Mapping[str, float]
) -> None:
    for key in (
        "event_sensitivity",
        "false_alarms_per_hour",
        "duty_cycle",
        "tcp_le_negative_fpr",
    ):
        if key not in sparse or key not in full or not math.isclose(
            float(sparse[key]),
            float(full[key]),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise RuntimeError(f"sparse/full {key} metric mismatch")


@dataclass(frozen=True)
class _FitOutcomeV5:
    model: FrozenEpisodeMLPRankerV5
    sample_audit: Mapping[str, object]
    elapsed_seconds: float


def _load_v5_cache(
    *,
    fold: int,
    cache_root: Path,
    axis: object,
    events: Sequence[object],
) -> object:
    base_cache = v4r._load_candidate_cache_v4(
        fold=fold,
        cache_root=cache_root,
        axis=axis,
        events=events,
        expected=SOURCE_CACHE_SHA256[fold],
    )
    augmented = augment_causal_episode_features_v5(
        row_indices=base_cache.rows,
        record_codes=base_cache.record_codes,
        v4_features=base_cache.features,
        convnext_probabilities=base_cache.convnext_probabilities,
    )
    audit = {
        **dict(augmented.audit),
        "base_v4_audit": dict(base_cache.feature_audit),
    }
    result = replace(
        base_cache,
        features=augmented.features,
        episode_ids=augmented.episode_ids,
        episode_start_mask=augmented.episode_start_mask,
        feature_audit=audit,
    )
    del base_cache, augmented
    gc.collect()
    return result


def _fit_model_v5(
    folds: Sequence[int], caches: Mapping[int, object]
) -> _FitOutcomeV5:
    started = time.perf_counter()
    ordered = tuple(int(fold) for fold in folds)
    rows = np.concatenate([caches[fold].rows for fold in ordered])
    labels = np.concatenate([caches[fold].relevance_labels for fold in ordered])
    patients = np.concatenate([caches[fold].patient_codes for fold in ordered])
    records = np.concatenate([caches[fold].record_codes for fold in ordered])
    montage = np.concatenate([caches[fold].montage_codes for fold in ordered])
    probabilities = np.concatenate(
        [caches[fold].convnext_probabilities for fold in ordered]
    )
    fold_tags = np.concatenate(
        [np.full(caches[fold].rows.size, fold, dtype=np.int8) for fold in ordered]
    )
    local_indices = np.concatenate(
        [np.arange(caches[fold].rows.size, dtype=np.int64) for fold in ordered]
    )
    order = np.argsort(rows, kind="stable")
    rows = rows[order]
    labels = labels[order]
    patients = patients[order]
    records = records[order]
    montage = montage[order]
    probabilities = probabilities[order]
    fold_tags = fold_tags[order]
    local_indices = local_indices[order]
    if np.any(np.diff(rows) <= 0):
        raise RuntimeError("episode MLP training rows overlap")
    episode_start = np.r_[
        True,
        (records[1:] != records[:-1]) | (np.diff(rows) != 1),
    ]
    episode_ids = np.cumsum(episode_start, dtype=np.int64) - 1
    plan = build_episode_mlp_sample_plan_v5(
        row_indices=rows,
        labels=labels,
        patient_codes=patients,
        record_codes=records,
        episode_ids=episode_ids,
        convnext_probabilities=probabilities,
        montage_codes=montage,
        allowed_patient_codes={int(value) for value in np.unique(patients)},
        config=build_episode_sample_config_v5(),
    )
    selected = plan.selected_indices
    selected_features = np.empty(
        (selected.size, len(EPISODE_MLP_FEATURE_NAMES_V5)), dtype=np.float32
    )
    selected_tags = fold_tags[selected]
    selected_local = local_indices[selected]
    for fold in ordered:
        mask = selected_tags == fold
        selected_features[mask] = caches[fold].features[selected_local[mask]]
    config = build_mlp_config_v5()
    model = fit_episode_mlp_ranker_v5(
        selected_features,
        labels[selected],
        montage[selected],
        plan.sample_weights,
        plan.pair_positive_indices,
        plan.pair_negative_indices,
        **asdict(config),
    )
    audit = {
        **dict(plan.audit),
        "training_folds": list(ordered),
        "selected_row_indices_sha256": _array_sha256(plan.selected_row_indices),
        "selected_feature_bytes": int(selected_features.nbytes),
        "parameter_count": int(model.parameter_count),
        "strict_patient_isolation": True,
        "alarm_count_aware_episode_weighting": True,
        "pairwise_ranking_loss": True,
    }
    del (
        rows,
        labels,
        patients,
        records,
        montage,
        probabilities,
        fold_tags,
        local_indices,
        selected_features,
        plan,
    )
    gc.collect()
    return _FitOutcomeV5(
        model=model,
        sample_audit=audit,
        elapsed_seconds=time.perf_counter() - started,
    )


def _model_mapping(outcome: _FitOutcomeV5) -> dict[str, object]:
    return {
        "model": asdict(outcome.model),
        "sample_audit": dict(outcome.sample_audit),
        "elapsed_seconds": float(outcome.elapsed_seconds),
    }


def _resource_gate(resource: Mapping[str, object]) -> dict[str, object]:
    delta = int(resource["sampled_peak_rss_delta_bytes"])
    return {
        **dict(resource),
        "preferred_rss_delta_limit_bytes": PREFERRED_RSS_DELTA_BYTES,
        "hard_rss_delta_limit_bytes_exclusive": HARD_RSS_DELTA_BYTES,
        "preferred_passed": bool(delta <= PREFERRED_RSS_DELTA_BYTES),
        "hard_passed": bool(delta < HARD_RSS_DELTA_BYTES),
        "passed": bool(delta < HARD_RSS_DELTA_BYTES),
    }


def _failure_publish(
    staging: Path,
    output: Path,
    *,
    error: BaseException,
    source_resource: Mapping[str, object] | None,
) -> Path:
    if not staging.exists():
        return output
    _write_json(
        staging / "failure.json",
        {
            "schema_version": "convnext1d_episode_ranker_mlp_failure_v5",
            "scope": _RUN_CONTRACT["scope"],
            "error_type": type(error).__name__,
            "error": str(error),
            "source_resource": source_resource,
            "source_split": "train",
            "target_fold_accessed": False,
            "transformer_probability_files_opened": False,
            "xgboost_accessed": False,
            "tcn_accessed": False,
            "dev_eval_accessed": False,
            "outer_held_accessed": False,
        },
    )
    failed = output.with_name(output.name + ".FAILED-" + uuid.uuid4().hex)
    staging.replace(failed)
    return failed


def run_v5(
    output_dir: Path = DEFAULT_OUTPUT,
    *,
    input_root: Path = DEFAULT_INPUT_ROOT,
    cache_root: Path = DEFAULT_CACHE_ROOT,
) -> dict[str, object]:
    output = Path(output_dir).resolve()
    input_root = Path(input_root).resolve()
    cache_root = Path(cache_root).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite episode MLP output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    monitor = v4r.source_contract._PeakRSSMonitor()
    monitor.__enter__()
    monitor_finished = False
    source_resource: Mapping[str, object] | None = None
    try:
        code_sha256 = {
            "runner": _sha256(Path(__file__).resolve()),
            "core_module": _sha256(
                REPO_ROOT
                / "Seizure_Detection"
                / "optimized_pipeline"
                / "convnext1d_episode_ranker_mlp_v5.py"
            ),
            "core_tests": _sha256(
                REPO_ROOT / "tests" / "test_tusz_convnext1d_episode_ranker_mlp_v5.py"
            ),
            "runner_tests": _sha256(
                REPO_ROOT
                / "tests"
                / "test_train_tusz_convnext1d_episode_ranker_mlp_source_v5.py"
            ),
            "v4_runner_dependency": _sha256(Path(v4r.__file__).resolve()),
            "v4_core_dependency": _sha256(
                REPO_ROOT
                / "Seizure_Detection"
                / "optimized_pipeline"
                / "convnext1d_episode_notification_v4.py"
            ),
        }
        _progress("episode_mlp_source_authentication_started")
        with load_train_timeline_store(
            v4r.source_contract.DEFAULT_TIMELINE_STORE,
            expected_schema_sha256=v4r.source_contract.TIMELINE_SCHEMA_SHA256,
        ) as store:
            montage_by_record, train_audit_sha = v4r.v1._load_montage_codes_by_record_v1(
                store
            )
            montage_lookup = np.empty(len(store.records), dtype=np.uint8)
            for code, montage in montage_by_record.items():
                montage_lookup[int(code)] = np.uint8(montage)
            axes = {
                fold: v4r._load_fold_axis_v4(
                    fold=fold,
                    input_root=input_root,
                    store=store,
                    montage_lookup=montage_lookup,
                )
                for fold in SOURCE_FOLDS
            }
            partition_audit = v4r._validate_patient_isolation_v4(axes)
            source_events, events_by_fold, source_truth_audit = (
                v4r._load_events_for_axes_v4(store, axes)
            )
            caches: dict[int, object] = {}
            for fold in SOURCE_FOLDS:
                caches[fold] = _load_v5_cache(
                    fold=fold,
                    cache_root=cache_root,
                    axis=axes[fold],
                    events=events_by_fold[fold],
                )
            _progress(
                "episode_mlp_source_authentication_complete",
                candidate_rows={
                    str(fold): int(caches[fold].rows.size) for fold in SOURCE_FOLDS
                },
                episodes={
                    str(fold): int(caches[fold].feature_audit["episodes"])
                    for fold in SOURCE_FOLDS
                },
                events=len(source_events),
            )

            baseline_candidate_pulses = {
                fold: np.ones(caches[fold].rows.size, dtype=np.uint8)
                for fold in SOURCE_FOLDS
            }
            baseline_full = {
                fold: v4r._full_decision(
                    caches[fold], axes[fold], baseline_candidate_pulses[fold]
                )
                for fold in SOURCE_FOLDS
            }
            baseline_metrics, source_full_rows, _ = v4r._full_metrics_v4(
                store=store,
                folds=SOURCE_FOLDS,
                axes=axes,
                decisions=baseline_full,
                events=source_events,
                include_per_patient=False,
            )
            baseline_projection = v4r._metric_projection(baseline_metrics)
            if not v4r._reference_matches(baseline_projection):
                raise RuntimeError("source ConvNeXt baseline reference drifted")
            baseline_tcp_le_fpr = v4r._baseline_tcp_le_negative_fpr_v4(
                folds=SOURCE_FOLDS,
                axes=axes,
                caches=caches,
            )

            raw_scores: dict[int, np.ndarray] = {}
            nested_models: dict[str, object] = {}
            _progress("episode_mlp_source_nested_fit_started")
            for validation_fold in SOURCE_FOLDS:
                training_folds = tuple(
                    fold for fold in SOURCE_FOLDS if fold != validation_fold
                )
                outcome = _fit_model_v5(training_folds, caches)
                score_started = time.perf_counter()
                raw_scores[validation_fold] = outcome.model.predict_proba(
                    caches[validation_fold].features,
                    caches[validation_fold].montage_codes,
                )
                nested_models[str(validation_fold)] = {
                    **_model_mapping(outcome),
                    "application_fold": validation_fold,
                    "application_fold_used_for_fit": False,
                    "application_fold_oof_used_for_pooled_source_threshold": True,
                    "scoring_seconds": time.perf_counter() - score_started,
                    "scoring_rows": int(caches[validation_fold].rows.size),
                }
                _progress(
                    "episode_mlp_nested_fold_complete",
                    validation_fold=validation_fold,
                    training_folds=list(training_folds),
                    training_rows=outcome.model.training_rows,
                    ranking_pairs=outcome.model.ranking_pairs,
                    scoring_rows=int(caches[validation_fold].rows.size),
                )
                del outcome
                gc.collect()
            calibrator = v4r.fit_platt_scaler_v1(
                tuple(raw_scores[fold] for fold in SOURCE_FOLDS),
                tuple(caches[fold].relevance_labels for fold in SOURCE_FOLDS),
            )
            scores = {
                fold: v4r.apply_platt_scaler_v1(raw_scores[fold], calibrator)
                for fold in SOURCE_FOLDS
            }
            source_candidate_rows, source_oof_scores = v4r._combined_candidate(
                SOURCE_FOLDS, caches, scores, dtype=np.dtype("<f4")
            )
            thresholds = v4r._source_probability_grid_v4(source_oof_scores)
            durations = v4r._durations_for_axes_v4(store, axes)
            threshold_grid: list[dict[str, float]] = []

            def evaluate_threshold(threshold: float) -> dict[str, float]:
                pulses = {
                    fold: v4r.causal_single_notification_pulses_v4(
                        scores=scores[fold],
                        row_indices=caches[fold].rows,
                        record_codes=caches[fold].record_codes,
                        threshold=float(threshold),
                    )
                    for fold in SOURCE_FOLDS
                }
                event = v4r._sparse_metrics_v4(
                    folds=SOURCE_FOLDS,
                    caches=caches,
                    pulses=pulses,
                    events=source_events,
                    durations=durations,
                )
                return {
                    "threshold": float(threshold),
                    "event_sensitivity": float(event.event_sensitivity),
                    "false_alarms_per_hour": float(event.false_alarms_per_hour),
                    "duty_cycle": float(event.alarm_duty_cycle),
                    "tcp_le_negative_fpr": v4r._tcp_le_negative_fpr_v4(
                        folds=SOURCE_FOLDS,
                        axes=axes,
                        caches=caches,
                        pulses=pulses,
                    ),
                }

            _progress(
                "episode_mlp_source_threshold_grid_started",
                thresholds=len(thresholds),
            )
            threshold_grid.extend(evaluate_threshold(value) for value in thresholds)
            gate_config = v4r.EpisodeNotificationGateV4()
            refinements = v4r.source_refinement_thresholds_v4(
                source_oof_scores,
                threshold_grid,
                sensitivity_floor=float(baseline_projection["event_sensitivity"])
                - gate_config.maximum_sensitivity_drop,
                maximum_false_alarms_per_hour=float(
                    baseline_projection["false_alarms_per_hour"]
                )
                * (1.0 - gate_config.minimum_false_alarm_reduction),
            )
            threshold_grid.extend(evaluate_threshold(value) for value in refinements)
            threshold_grid.sort(key=lambda row: row["threshold"])
            selection = v4r.select_source_notification_threshold_v4(
                threshold_grid,
                baseline_event_sensitivity=float(
                    baseline_projection["event_sensitivity"]
                ),
                baseline_false_alarms_per_hour=float(
                    baseline_projection["false_alarms_per_hour"]
                ),
                baseline_tcp_le_negative_fpr=baseline_tcp_le_fpr,
                gate=gate_config,
            )
            selection = {
                **selection,
                "schema_version": "convnext1d_episode_ranker_mlp_threshold_selection_v5",
            }
            selected_threshold = float(selection["threshold"])
            selected_pulses = {
                fold: v4r.causal_single_notification_pulses_v4(
                    scores=scores[fold],
                    row_indices=caches[fold].rows,
                    record_codes=caches[fold].record_codes,
                    threshold=selected_threshold,
                )
                for fold in SOURCE_FOLDS
            }
            selected_full = {
                fold: v4r._full_decision(
                    caches[fold], axes[fold], selected_pulses[fold]
                )
                for fold in SOURCE_FOLDS
            }
            source_metrics, source_full_rows_check, source_full_decisions = (
                v4r._full_metrics_v4(
                    store=store,
                    folds=SOURCE_FOLDS,
                    axes=axes,
                    decisions=selected_full,
                    events=source_events,
                    include_per_patient=True,
                )
            )
            if not np.array_equal(source_full_rows, source_full_rows_check):
                raise RuntimeError("source full metric axis drifted")
            source_projection = v4r._metric_projection(source_metrics)
            source_montage = v4r._montage_metrics_v4(
                folds=SOURCE_FOLDS,
                axes=axes,
                baseline=baseline_full,
                candidate=selected_full,
            )
            tcp_row = next(
                row for row in source_montage if row["montage"] == "02_tcp_le"
            )
            source_gate = v4r.evaluate_episode_notification_gate_v4(
                baseline_event_sensitivity=float(
                    baseline_projection["event_sensitivity"]
                ),
                candidate_event_sensitivity=float(
                    source_projection["event_sensitivity"]
                ),
                baseline_false_alarms_per_hour=float(
                    baseline_projection["false_alarms_per_hour"]
                ),
                candidate_false_alarms_per_hour=float(
                    source_projection["false_alarms_per_hour"]
                ),
                candidate_duty_cycle=float(source_projection["duty_cycle"]),
                baseline_tcp_le_negative_fpr=float(
                    tcp_row["baseline_negative_fpr"]
                ),
                candidate_tcp_le_negative_fpr=float(
                    tcp_row["candidate_negative_fpr"]
                ),
            )
            sparse_projection = {
                **dict(selection["metrics"]),
                "tcp_le_negative_fpr": float(
                    selection["metrics"]["tcp_le_negative_fpr"]
                ),
            }
            full_projection = {
                "event_sensitivity": float(source_projection["event_sensitivity"]),
                "false_alarms_per_hour": float(
                    source_projection["false_alarms_per_hour"]
                ),
                "duty_cycle": float(source_projection["duty_cycle"]),
                "tcp_le_negative_fpr": float(tcp_row["candidate_negative_fpr"]),
            }
            assert_sparse_full_metric_match_v5(sparse_projection, full_projection)
            if bool(source_gate["passed"]) != bool(selection["source_gate_passed"]):
                raise RuntimeError("sparse and full source gates disagree")

            oracle_pulses = {
                fold: v4r._oracle_episode_pulses(caches[fold])
                for fold in SOURCE_FOLDS
            }
            first_pulses = {
                fold: caches[fold].episode_start_mask for fold in SOURCE_FOLDS
            }
            oracle_event = v4r._sparse_metrics_v4(
                folds=SOURCE_FOLDS,
                caches=caches,
                pulses=oracle_pulses,
                events=source_events,
                durations=durations,
            )
            first_event = v4r._sparse_metrics_v4(
                folds=SOURCE_FOLDS,
                caches=caches,
                pulses=first_pulses,
                events=source_events,
                durations=durations,
            )
            source_resource = _resource_gate(monitor.finish())
            monitor_finished = True

            if not bool(source_gate["passed"]):
                decision = "controlled_reject_source_gate_failed_v5"
            elif not bool(source_resource["hard_passed"]):
                decision = "controlled_reject_source_resource_gate_failed_v5"
            else:
                decision = "source_gate_pass_target_pending_separate_v5"
            source_authorizes_target = source_gate_authorizes_separate_target_v5(
                {
                    "source_gate_passed": bool(source_gate["passed"]),
                    "source_resource_gate_passed": bool(
                        source_resource["hard_passed"]
                    ),
                    "threshold_frozen_from_source_nested_oof": True,
                    "target_metrics_used_for_selection": False,
                }
            )
            source_candidate_rows_check, source_pulses = v4r._combined_candidate(
                SOURCE_FOLDS, caches, selected_pulses, dtype=np.dtype("u1")
            )
            if not np.array_equal(
                source_candidate_rows, source_candidate_rows_check
            ):
                raise RuntimeError("source candidate output axis drifted")
            source_payload = {
                "baseline": baseline_projection,
                "candidate": source_projection,
                "patient_distribution": v4r.v1.metric_runtime._patient_distribution(
                    source_metrics
                ),
                "montage": source_montage,
                "selection": selection,
                "gate": source_gate,
                "baseline_tcp_le_negative_fpr": baseline_tcp_le_fpr,
                "nested_models": nested_models,
                "oof_calibrator": asdict(calibrator),
                "feature_audit": {
                    str(fold): dict(caches[fold].feature_audit)
                    for fold in SOURCE_FOLDS
                },
                "label_audit": {
                    str(fold): dict(caches[fold].label_audit)
                    for fold in SOURCE_FOLDS
                },
                "candidate_rows_by_fold": {
                    str(fold): int(caches[fold].rows.size) for fold in SOURCE_FOLDS
                },
                "episodes_by_fold": {
                    str(fold): int(caches[fold].feature_audit["episodes"])
                    for fold in SOURCE_FOLDS
                },
                "oracle_one_notification_per_episode": v4r._finite_event(
                    oracle_event
                ),
                "first_candidate_row_per_episode": v4r._finite_event(first_event),
                "truth_audit": source_truth_audit,
                "partition_audit": partition_audit,
                "resource": source_resource,
                "sparse_full_metric_match": True,
            }
            result = {
                "schema_version": "convnext1d_episode_ranker_mlp_result_v5",
                "scope": _RUN_CONTRACT["scope"],
                "run_contract": build_dry_run_contract(),
                "decision": decision,
                "source": source_payload,
                "target": None,
                "target_fold_accessed": False,
                "source_gate_authorizes_separate_target": source_authorizes_target,
                "threshold": selected_threshold,
                "threshold_frozen_from_source_nested_oof": True,
                "target_metrics_used_for_selection": False,
                "source_gate_passed": bool(source_gate["passed"]),
                "source_resource_gate_passed": bool(source_resource["hard_passed"]),
                "formal_nested_oof_authorized": False,
                "promotable": False,
                "transformer_probability_files_opened": False,
                "xgboost_accessed": False,
                "tcn_accessed": False,
                "dev_eval_accessed": False,
                "outer_held_accessed": False,
                "train_audit_sha256": train_audit_sha,
                "timeline_schema_sha256": store.schema_sha256,
                "code_sha256": code_sha256,
                "environment": {
                    "python": sys.version.split()[0],
                    "numpy": np.__version__,
                    "platform": sys.platform,
                },
                "elapsed_seconds": time.perf_counter() - started,
            }
            incremental_parameters = next(
                int(payload["model"]["hidden_units"])
                * (len(EPISODE_MLP_FEATURE_NAMES_V5) + 2)
                + 1
                for payload in nested_models.values()
            )
            comparison = {
                "schema_version": "convnext1d_confirmation_unified_comparison_v1",
                "scope": _RUN_CONTRACT["scope"],
                "source_split": "train",
                "model_family": "convnext1d_plus_causal_episode_tiny_mlp_ranker",
                "outer_fold": OUTER_FOLD,
                "inner_fold": None,
                "evaluation_partition": "source_nested_oof_train_only",
                "candidate_baseline": baseline_projection,
                "metrics": source_projection,
                "stage_a_gate": source_gate,
                "source_nested_oof": {
                    "baseline": baseline_projection,
                    "candidate": source_projection,
                    "gate": source_gate,
                },
                "parameter_count": {
                    "convnext1d": 30_433,
                    "episode_ranker_increment": incremental_parameters,
                    "total": 30_433 + incremental_parameters,
                },
                "resource": source_resource,
                "decision": decision,
                "promotable": False,
                "transformer_accessed": False,
                "xgboost_accessed": False,
                "tcn_accessed": False,
            }

            _write_npy(
                staging / "source_candidate_rows.i64.npy",
                source_candidate_rows.astype("<i8", copy=False),
            )
            _write_npy(
                staging / "source_oof_notification_scores.f32.npy",
                source_oof_scores.astype("<f4", copy=False),
            )
            _write_npy(
                staging / "source_notification_pulses.u8.npy",
                source_pulses.astype("u1", copy=False),
            )
            _write_npy(
                staging / "source_full_rows.i64.npy",
                source_full_rows.astype("<i8", copy=False),
            )
            _write_npy(
                staging / "source_full_decisions.u8.npy",
                source_full_decisions.astype("u1", copy=False),
            )
            _write_json(staging / "source_nested_models.json", nested_models)
            _write_json(staging / "source_threshold_grid.json", threshold_grid)
            _write_json(staging / "comparison_result.json", comparison)
            _write_json(staging / "result.json", result)

        artifact_names = sorted(path.name for path in staging.iterdir() if path.is_file())
        artifacts_sha256 = {
            name: _sha256(staging / name) for name in artifact_names
        }
        manifest = {
            "schema_version": "convnext1d_episode_ranker_mlp_artifact_v5",
            "scope": _RUN_CONTRACT["scope"],
            "source_split": "train",
            "decision": result["decision"],
            "source_gate_passed": result["source_gate_passed"],
            "source_gate_authorizes_separate_target": result[
                "source_gate_authorizes_separate_target"
            ],
            "target_fold_accessed": False,
            "promotable": False,
            "formal_nested_oof_authorized": False,
            "result_sha256": artifacts_sha256["result.json"],
            "comparison_result_sha256": artifacts_sha256["comparison_result.json"],
            "artifacts_sha256": artifacts_sha256,
            "source_fold_manifest_sha256": {
                str(fold): EXPECTED_FOLD_MANIFEST_SHA256[fold]
                for fold in SOURCE_FOLDS
            },
            "source_cache_sha256": SOURCE_CACHE_SHA256,
            "code_sha256": code_sha256,
            "source_resource": source_resource,
            "transformer_probability_files_opened": False,
            "xgboost_accessed": False,
            "tcn_accessed": False,
            "dev_eval_accessed": False,
            "outer_held_accessed": False,
        }
        _write_json(staging / "manifest.json", manifest)
        staging.replace(output)
        _progress(
            "episode_mlp_run_complete",
            output=str(output),
            decision=result["decision"],
            manifest_sha256=_sha256(output / "manifest.json"),
        )
        return result
    except BaseException as error:
        if not monitor_finished:
            source_resource = _resource_gate(monitor.finish())
            monitor_finished = True
        failed = _failure_publish(
            staging,
            output,
            error=error,
            source_resource=source_resource,
        )
        _progress(
            "episode_mlp_run_failed",
            failed_output=str(failed),
            error_type=type(error).__name__,
            error=str(error),
        )
        raise
    finally:
        if not monitor_finished:
            monitor.finish()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.dry_run:
        print(json.dumps(build_dry_run_contract(), indent=2, sort_keys=True))
        return 0
    result = run_v5(
        args.output,
        input_root=args.input_root,
        cache_root=args.cache_root,
    )
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "source_gate_passed": result["source_gate_passed"],
                "source_gate_authorizes_separate_target": result[
                    "source_gate_authorizes_separate_target"
                ],
                "target_fold_accessed": result["target_fold_accessed"],
                "threshold": result["threshold"],
                "source": result["source"]["candidate"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
