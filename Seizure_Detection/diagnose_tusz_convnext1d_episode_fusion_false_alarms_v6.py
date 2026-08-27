"""Read-only source false-alarm attribution for the fixed v4/v5 fusion.

The fixed fusion and threshold are diagnostic evidence only.  This runner does
not search a threshold or weight, train a model, or open fold 0, dev/eval,
Transformer probabilities, XGBoost scores, or TCN artifacts.
"""

from __future__ import annotations

import argparse
from collections import Counter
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
from Seizure_Detection import (  # noqa: E402
    train_tusz_convnext1d_episode_ranker_mlp_source_v5 as v5r,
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
from Seizure_Detection.optimized_pipeline.convnext1d_episode_ranker_mlp_v5 import (  # noqa: E402
    EPISODE_MLP_FEATURE_NAMES_V5,
)


SOURCE_FOLDS = (1, 2, 3)
TARGET_FOLD = 0
SEED = 43
FUSION_V4_LOGIT_WEIGHT = 0.48
FUSION_V5_LOGIT_WEIGHT = 0.52
FROZEN_THRESHOLD = 0.075773125
EXPECTED_V4_MANIFEST_SHA256 = (
    "5df751fb9b8e8f21ea9c82c597b076924f28369403b3d64a3c84ec489068ccc1"
)
EXPECTED_V5_MANIFEST_SHA256 = (
    "03dcb9b7d11018c0fbedddf27d97854be111de87d9200d8e922f6565f50145a3"
)
DEFAULT_V4_ROOT = (
    REPO_ROOT
    / "output"
    / "convnext1d_episode_notification"
    / "source_nested_v4r3_seed43"
)
DEFAULT_V5_ROOT = (
    REPO_ROOT
    / "output"
    / "convnext1d_episode_ranker_mlp"
    / "source_nested_v5_seed43"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output"
    / "convnext1d_episode_ranker_mlp"
    / "fusion_false_alarm_attribution_v6r1_seed43"
)
TARGET_CACHE_SHA256: dict[int, dict[str, str]] = {}
PREFERRED_RSS_DELTA_BYTES = 480 * 1024 * 1024
HARD_RSS_DELTA_BYTES = 512 * 1024 * 1024


_RUN_CONTRACT = {
    "schema_version": "convnext1d_episode_fusion_false_alarm_contract_v6",
    "scope": "train_only_source_fixed_fusion_false_alarm_attribution_v6",
    "source_split": "train",
    "source_folds": list(SOURCE_FOLDS),
    "target_fold": TARGET_FOLD,
    "target_fold_accessed": False,
    "v4_logit_weight": FUSION_V4_LOGIT_WEIGHT,
    "v5_logit_weight": FUSION_V5_LOGIT_WEIGHT,
    "threshold": FROZEN_THRESHOLD,
    "threshold_source": "posthoc_nonpromotable_v4_v5_source_diagnostic",
    "threshold_search_allowed": False,
    "weight_search_allowed": False,
    "training_allowed": False,
    "notification_seconds": 1.0,
    "merge_gap_seconds": 0.0,
    "refractory_seconds": 30.0,
    "event_tolerance_seconds": 30.0,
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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path, expected_sha256: str | None = None) -> object:
    raw = path.read_bytes()
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"JSON fingerprint mismatch: {path}")
    return json.loads(raw.decode("utf-8"))


def _write_json(path: Path, value: object) -> None:
    path.write_text(_canonical(value) + "\n", encoding="utf-8")


def _write_npy(path: Path, values: np.ndarray) -> None:
    with path.open("wb") as stream:
        np.save(stream, values, allow_pickle=False)


def _readonly(value: np.ndarray) -> np.ndarray:
    value.flags.writeable = False
    return value


def _progress(phase: str, **values: object) -> None:
    print(_canonical({"phase": phase, **values}), flush=True)


def build_dry_run_contract() -> dict[str, object]:
    return json.loads(_canonical(_RUN_CONTRACT))


def fixed_fusion_probabilities_v6(
    v4_probabilities: np.ndarray, v5_probabilities: np.ndarray
) -> np.ndarray:
    v4 = np.asarray(v4_probabilities)
    v5 = np.asarray(v5_probabilities)
    if (
        v4.ndim != 1
        or v4.size == 0
        or v5.shape != v4.shape
        or not np.isfinite(v4).all()
        or not np.isfinite(v5).all()
        or np.any((v4 < 0.0) | (v4 > 1.0))
        or np.any((v5 < 0.0) | (v5 > 1.0))
    ):
        raise ValueError("fixed fusion inputs must be aligned probabilities")
    epsilon = 1e-6
    clipped_v4 = np.clip(v4.astype(np.float64), epsilon, 1.0 - epsilon)
    clipped_v5 = np.clip(v5.astype(np.float64), epsilon, 1.0 - epsilon)
    logit = FUSION_V4_LOGIT_WEIGHT * (
        np.log(clipped_v4) - np.log1p(-clipped_v4)
    ) + FUSION_V5_LOGIT_WEIGHT * (
        np.log(clipped_v5) - np.log1p(-clipped_v5)
    )
    result = (1.0 / (1.0 + np.exp(-np.clip(logit, -80.0, 80.0)))).astype(
        np.float32
    )
    return _readonly(result)


def _authenticate_input(
    root: Path,
    *,
    expected_manifest_sha256: str,
    expected_schema: str,
) -> tuple[Mapping[str, object], np.ndarray, np.ndarray]:
    manifest = _load_json(root / "manifest.json", expected_manifest_sha256)
    if (
        not isinstance(manifest, Mapping)
        or manifest.get("schema_version") != expected_schema
        or manifest.get("source_split") != "train"
        or manifest.get("target_fold_accessed") is not False
        or manifest.get("promotable") is not False
        or manifest.get("dev_eval_accessed") is not False
        or manifest.get("outer_held_accessed") is not False
        or manifest.get("transformer_probability_files_opened") is not False
        or manifest.get("xgboost_accessed") is not False
        or manifest.get("tcn_accessed") is not False
    ):
        raise ValueError(f"input manifest contract mismatch: {root}")
    artifacts = manifest.get("artifacts_sha256")
    if not isinstance(artifacts, Mapping):
        raise ValueError("input artifact hashes are missing")
    row_path = root / "source_candidate_rows.i64.npy"
    score_path = root / "source_oof_notification_scores.f32.npy"
    for path in (row_path, score_path):
        expected = artifacts.get(path.name)
        if not isinstance(expected, str) or _sha256(path) != expected:
            raise ValueError(f"input artifact fingerprint mismatch: {path}")
    rows = np.load(row_path, allow_pickle=False)
    scores = np.load(score_path, allow_pickle=False)
    if (
        rows.dtype != np.dtype("<i8")
        or rows.ndim != 1
        or rows.size == 0
        or np.any(np.diff(rows) <= 0)
        or scores.dtype != np.dtype("<f4")
        or scores.shape != rows.shape
        or not np.isfinite(scores).all()
        or np.any((scores < 0.0) | (scores > 1.0))
    ):
        raise ValueError("input source score axis is invalid")
    return manifest, rows, scores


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


def _near_event_counts(
    false_alarms: Sequence[object], true_events: Sequence[object]
) -> dict[str, int]:
    events_by_record: dict[str, list[object]] = {}
    for event in true_events:
        events_by_record.setdefault(event.record_id, []).append(event)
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
            result["30_to_60_seconds_before_event"] += int(30.0 < distance <= 60.0)
            result["60_to_120_seconds_before_event"] += int(60.0 < distance <= 120.0)
        if after:
            distance = min(after)
            result["within_30_seconds_after_event"] += int(distance <= 30.0)
            result["within_60_seconds_after_event"] += int(distance <= 60.0)
            result["within_120_seconds_after_event"] += int(distance <= 120.0)
    return {key: int(value) for key, value in result.items()}


def _group_rows(
    values: np.ndarray,
    class_codes: np.ndarray,
    labels: Mapping[int, str] | None = None,
) -> list[dict[str, object]]:
    groups: list[dict[str, object]] = []
    for value in np.unique(values):
        mask = values == value
        count = int(np.count_nonzero(mask))
        false = int(np.count_nonzero(mask & (class_codes == 0)))
        detected = int(np.count_nonzero(mask & (class_codes == 1)))
        censored = int(np.count_nonzero(mask & (class_codes == 2)))
        groups.append(
            {
                "group": labels.get(int(value), str(int(value))) if labels else str(int(value)),
                "alarms": count,
                "false_alarms": false,
                "detected_alarms": detected,
                "censored_alarms": censored,
                "false_alarm_fraction_of_group_alarms": false / count,
                "share_of_all_false_alarms": false
                / max(int(np.count_nonzero(class_codes == 0)), 1),
            }
        )
    return groups


def _bucket_rows(
    values: np.ndarray,
    class_codes: np.ndarray,
    boundaries: Sequence[float],
    names: Sequence[str],
) -> list[dict[str, object]]:
    bins = np.digitize(values.astype(np.float64), boundaries, right=True)
    labels = {index: name for index, name in enumerate(names)}
    return _group_rows(bins.astype(np.int16), class_codes, labels)


def _failure_publish(staging: Path, output: Path, error: BaseException) -> Path:
    if not staging.exists():
        return output
    _write_json(
        staging / "failure.json",
        {
            "schema_version": "convnext1d_episode_fusion_false_alarm_failure_v6",
            "error_type": type(error).__name__,
            "error": str(error),
            "run_contract": build_dry_run_contract(),
        },
    )
    failed = output.with_name(output.name + ".FAILED-" + uuid.uuid4().hex)
    staging.replace(failed)
    return failed


def run_v6(
    output_dir: Path = DEFAULT_OUTPUT,
    *,
    v4_root: Path = DEFAULT_V4_ROOT,
    v5_root: Path = DEFAULT_V5_ROOT,
) -> dict[str, object]:
    output = Path(output_dir).resolve()
    v4_root = Path(v4_root).resolve()
    v5_root = Path(v5_root).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite v6 attribution: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    monitor = v4r.source_contract._PeakRSSMonitor()
    monitor.__enter__()
    monitor_finished = False
    try:
        code_sha256 = {
            "runner": _sha256(Path(__file__).resolve()),
            "core_module": _sha256(
                REPO_ROOT
                / "Seizure_Detection"
                / "optimized_pipeline"
                / "convnext1d_episode_false_alarm_attribution_v6.py"
            ),
            "core_tests": _sha256(
                REPO_ROOT
                / "tests"
                / "test_tusz_convnext1d_episode_false_alarm_attribution_v6.py"
            ),
            "runner_tests": _sha256(
                REPO_ROOT
                / "tests"
                / "test_diagnose_tusz_convnext1d_episode_fusion_false_alarms_v6.py"
            ),
            "v4_runner_dependency": _sha256(Path(v4r.__file__).resolve()),
            "v5_runner_dependency": _sha256(Path(v5r.__file__).resolve()),
        }
        _progress("fusion_false_alarm_authentication_started")
        v4_manifest, v4_rows, v4_scores = _authenticate_input(
            v4_root,
            expected_manifest_sha256=EXPECTED_V4_MANIFEST_SHA256,
            expected_schema="convnext1d_episode_notification_artifact_v4",
        )
        v5_manifest, v5_rows, v5_scores = _authenticate_input(
            v5_root,
            expected_manifest_sha256=EXPECTED_V5_MANIFEST_SHA256,
            expected_schema="convnext1d_episode_ranker_mlp_artifact_v5",
        )
        if not np.array_equal(v4_rows, v5_rows):
            raise ValueError("v4/v5 source candidate axes differ")
        fused_scores = fixed_fusion_probabilities_v6(v4_scores, v5_scores)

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
                    input_root=v4r.DEFAULT_INPUT_ROOT,
                    store=store,
                    montage_lookup=montage_lookup,
                )
                for fold in SOURCE_FOLDS
            }
            partition_audit = v4r._validate_patient_isolation_v4(axes)
            source_events, events_by_fold, truth_audit = v4r._load_events_for_axes_v4(
                store, axes
            )
            caches = {
                fold: v5r._load_v5_cache(
                    fold=fold,
                    cache_root=v4r.DEFAULT_V1_CACHE_ROOT,
                    axis=axes[fold],
                    events=events_by_fold[fold],
                )
                for fold in SOURCE_FOLDS
            }
            scores_by_fold: dict[int, np.ndarray] = {}
            v4_by_fold: dict[int, np.ndarray] = {}
            v5_by_fold: dict[int, np.ndarray] = {}
            pulses: dict[int, np.ndarray] = {}
            for fold in SOURCE_FOLDS:
                positions = np.searchsorted(v4_rows, caches[fold].rows)
                if not np.array_equal(v4_rows[positions], caches[fold].rows):
                    raise RuntimeError("fold candidate rows do not map to fusion axis")
                scores_by_fold[fold] = fused_scores[positions]
                v4_by_fold[fold] = v4_scores[positions]
                v5_by_fold[fold] = v5_scores[positions]
                pulses[fold] = v4r.causal_single_notification_pulses_v4(
                    scores=scores_by_fold[fold],
                    row_indices=caches[fold].rows,
                    record_codes=caches[fold].record_codes,
                    threshold=FROZEN_THRESHOLD,
                )
            durations = v4r._durations_for_axes_v4(store, axes)
            alarms = tuple(
                sorted(
                    interval
                    for fold in SOURCE_FOLDS
                    for interval in v4r.build_refractory_notification_intervals_v4(
                        notification_pulses=pulses[fold],
                        record_codes=caches[fold].record_codes,
                        starts_seconds=caches[fold].starts_seconds,
                        record_durations_seconds=durations,
                        refractory_seconds=30.0,
                        window_seconds=1.0,
                    )
                )
            )
            event_metrics = v4r.v1.metric_runtime.event_metrics(
                source_events, alarms, durations, 30.0
            )
            classification = classify_alarm_intervals_v6(
                source_events, alarms, tolerance_seconds=30.0
            )
            if (
                int(event_metrics.detected_events)
                != int(classification.detected_indices.size)
                or int(event_metrics.false_alarms)
                != int(classification.false_indices.size)
                or int(event_metrics.censored_alarms)
                != int(classification.censored_indices.size)
            ):
                raise RuntimeError("alarm attribution disagrees with frozen event metrics")

            pulse_rows = np.concatenate(
                [caches[fold].rows[pulses[fold] == 1] for fold in SOURCE_FOLDS]
            )
            pulse_records = np.concatenate(
                [
                    caches[fold].record_codes[pulses[fold] == 1]
                    for fold in SOURCE_FOLDS
                ]
            )
            pulse_starts = np.concatenate(
                [
                    caches[fold].starts_seconds[pulses[fold] == 1]
                    for fold in SOURCE_FOLDS
                ]
            )
            pulse_order = np.argsort(pulse_rows, kind="stable")
            alarm_rows = map_alarm_intervals_to_candidate_rows_v6(
                alarms=classification.alarms,
                pulse_row_indices=pulse_rows[pulse_order],
                pulse_record_codes=pulse_records[pulse_order],
                pulse_starts_seconds=pulse_starts[pulse_order],
                notification_seconds=1.0,
            )
            alarm_count = alarm_rows.size
            alarm_features = np.empty(
                (alarm_count, len(EPISODE_MLP_FEATURE_NAMES_V5)), dtype=np.float32
            )
            alarm_fold = np.empty(alarm_count, dtype=np.int8)
            alarm_patient = np.empty(alarm_count, dtype=np.int64)
            alarm_record = np.empty(alarm_count, dtype=np.int64)
            alarm_montage = np.empty(alarm_count, dtype=np.uint8)
            alarm_start = np.empty(alarm_count, dtype=np.float64)
            alarm_v4_score = np.empty(alarm_count, dtype=np.float32)
            alarm_v5_score = np.empty(alarm_count, dtype=np.float32)
            alarm_fused_score = np.empty(alarm_count, dtype=np.float32)
            assigned = np.zeros(alarm_count, dtype=bool)
            for fold in SOURCE_FOLDS:
                positions = np.searchsorted(caches[fold].rows, alarm_rows)
                valid = positions < caches[fold].rows.size
                matched = np.zeros(alarm_count, dtype=bool)
                matched[valid] = caches[fold].rows[positions[valid]] == alarm_rows[valid]
                if np.any(assigned & matched):
                    raise RuntimeError("alarm row belongs to multiple source folds")
                local = positions[matched]
                alarm_features[matched] = caches[fold].features[local]
                alarm_fold[matched] = fold
                alarm_patient[matched] = caches[fold].patient_codes[local]
                alarm_record[matched] = caches[fold].record_codes[local]
                alarm_montage[matched] = caches[fold].montage_codes[local]
                alarm_start[matched] = caches[fold].starts_seconds[local]
                alarm_v4_score[matched] = v4_by_fold[fold][local]
                alarm_v5_score[matched] = v5_by_fold[fold][local]
                alarm_fused_score[matched] = scores_by_fold[fold][local]
                assigned |= matched
            if not np.all(assigned):
                raise RuntimeError("one or more alarm rows lack source-fold features")

            class_codes = np.full(alarm_count, 2, dtype=np.uint8)
            class_codes[classification.false_indices] = 0
            class_codes[classification.detected_indices] = 1
            false_mask = class_codes == 0
            detected_mask = class_codes == 1
            censored_mask = class_codes == 2
            feature_contrast = feature_contrast_v6(
                feature_names=EPISODE_MLP_FEATURE_NAMES_V5,
                alarm_features=alarm_features,
                false_alarm_mask=false_mask,
                detected_alarm_mask=detected_mask,
                fold_tags=alarm_fold,
            )
            false_patient_counts = Counter(
                str(int(value)) for value in alarm_patient[false_mask]
            )
            false_record_counts = Counter(
                str(int(value)) for value in alarm_record[false_mask]
            )
            all_patients = {
                str(int(value))
                for fold in SOURCE_FOLDS
                for value in np.unique(axes[fold].patient_codes)
            }
            all_records = {
                str(int(value))
                for fold in SOURCE_FOLDS
                for value in np.unique(axes[fold].record_codes)
            }
            patient_counts_with_zero = {
                value: int(false_patient_counts.get(value, 0)) for value in all_patients
            }
            record_counts_with_zero = {
                value: int(false_record_counts.get(value, 0)) for value in all_records
            }
            event_records = {event.record_id for event in source_events}
            false_alarms = tuple(
                classification.alarms[int(index)]
                for index in classification.false_indices
            )

            prior_count_index = EPISODE_MLP_FEATURE_NAMES_V5.index(
                "prior_episode_count_log1p"
            )
            gap_index = EPISODE_MLP_FEATURE_NAMES_V5.index(
                "gap_from_prior_episode_log1p"
            )
            recent_index = EPISODE_MLP_FEATURE_NAMES_V5.index(
                "recent_episode_count_60s_log1p"
            )
            elapsed_index = EPISODE_MLP_FEATURE_NAMES_V5.index(
                "episode_elapsed_log1p"
            )
            prior_count = np.rint(
                np.expm1(alarm_features[:, prior_count_index])
            ).astype(np.int64)
            gap_seconds = np.expm1(alarm_features[:, gap_index])
            recent_count = np.rint(
                np.expm1(alarm_features[:, recent_index])
            ).astype(np.int64)
            episode_elapsed = np.expm1(alarm_features[:, elapsed_index])
            attribution = {
                "schema_version": "convnext1d_episode_fusion_false_alarm_attribution_v6",
                "alarm_classification": dict(classification.audit),
                "patient_concentration": concentration_summary_v6(
                    patient_counts_with_zero
                ),
                "record_concentration": concentration_summary_v6(
                    record_counts_with_zero
                ),
                "by_fold": _group_rows(alarm_fold, class_codes),
                "by_montage": _group_rows(
                    alarm_montage,
                    class_codes,
                    {0: "01_tcp_ar", 1: "02_tcp_le", 2: "03_tcp_ar_a"},
                ),
                "by_prior_episode_count": _bucket_rows(
                    prior_count,
                    class_codes,
                    (0, 2, 5, 10),
                    ("0", "1-2", "3-5", "6-10", ">10"),
                ),
                "by_recent_episode_count_60s": _bucket_rows(
                    recent_count,
                    class_codes,
                    (0, 1, 3),
                    ("0", "1", "2-3", ">=4"),
                ),
                "by_gap_from_prior_episode_seconds": _bucket_rows(
                    gap_seconds,
                    class_codes,
                    (0.0, 5.0, 30.0, 120.0),
                    ("no-prior-or-zero", "<=5", "5-30", "30-120", ">120"),
                ),
                "by_episode_elapsed_seconds": _bucket_rows(
                    episode_elapsed,
                    class_codes,
                    (0.0, 1.0, 2.0, 5.0, 10.0),
                    ("0", "1", "2", "3-5", "6-10", ">10"),
                ),
                "by_record_event_presence": _group_rows(
                    np.asarray(
                        [int(str(int(value)) in event_records) for value in alarm_record],
                        dtype=np.uint8,
                    ),
                    class_codes,
                    {0: "record_without_event", 1: "record_with_event"},
                ),
                "false_alarm_near_event": _near_event_counts(
                    false_alarms, source_events
                ),
                "score_quantiles": {
                    "false_fused": quantile_summary_v6(alarm_fused_score[false_mask]),
                    "detected_fused": quantile_summary_v6(
                        alarm_fused_score[detected_mask]
                    ),
                    "false_margin": quantile_summary_v6(
                        alarm_fused_score[false_mask] - FROZEN_THRESHOLD
                    ),
                    "detected_margin": quantile_summary_v6(
                        alarm_fused_score[detected_mask] - FROZEN_THRESHOLD
                    ),
                    "false_v4": quantile_summary_v6(alarm_v4_score[false_mask]),
                    "detected_v4": quantile_summary_v6(
                        alarm_v4_score[detected_mask]
                    ),
                    "false_v5": quantile_summary_v6(alarm_v5_score[false_mask]),
                    "detected_v5": quantile_summary_v6(
                        alarm_v5_score[detected_mask]
                    ),
                },
                "feature_contrast": feature_contrast,
                "top_false_alarm_features": feature_contrast[:20],
            }

            full_decisions = {
                fold: v4r._full_decision(caches[fold], axes[fold], pulses[fold])
                for fold in SOURCE_FOLDS
            }
            baseline_full = {
                fold: v4r._full_decision(
                    caches[fold],
                    axes[fold],
                    np.ones(caches[fold].rows.size, dtype=np.uint8),
                )
                for fold in SOURCE_FOLDS
            }
            full_metrics, full_rows, full_decision = v4r._full_metrics_v4(
                store=store,
                folds=SOURCE_FOLDS,
                axes=axes,
                decisions=full_decisions,
                events=source_events,
                include_per_patient=True,
            )
            projection = v4r._metric_projection(full_metrics)
            if not (
                math.isclose(
                    float(projection["event_sensitivity"]),
                    float(event_metrics.event_sensitivity),
                    rel_tol=0.0,
                    abs_tol=1e-12,
                )
                and math.isclose(
                    float(projection["false_alarms_per_hour"]),
                    float(event_metrics.false_alarms_per_hour),
                    rel_tol=0.0,
                    abs_tol=1e-12,
                )
                and math.isclose(
                    float(projection["duty_cycle"]),
                    float(event_metrics.alarm_duty_cycle),
                    rel_tol=0.0,
                    abs_tol=1e-12,
                )
            ):
                raise RuntimeError("sparse and full fusion metrics disagree")
            source_resource = _resource_gate(monitor.finish())
            monitor_finished = True
            montage_metrics = v4r._montage_metrics_v4(
                folds=SOURCE_FOLDS,
                axes=axes,
                baseline=baseline_full,
                candidate=full_decisions,
            )
            tcp_le_row = next(
                row for row in montage_metrics if row["montage"] == "02_tcp_le"
            )
            false_alarm_limit = float(
                v4r.SOURCE_CONVNEXT_BASELINE["false_alarms_per_hour"] * 0.8
            )
            gate = v4r.evaluate_episode_notification_gate_v4(
                baseline_event_sensitivity=float(
                    v4r.SOURCE_CONVNEXT_BASELINE["event_sensitivity"]
                ),
                candidate_event_sensitivity=float(
                    projection["event_sensitivity"]
                ),
                baseline_false_alarms_per_hour=float(
                    v4r.SOURCE_CONVNEXT_BASELINE["false_alarms_per_hour"]
                ),
                candidate_false_alarms_per_hour=float(
                    projection["false_alarms_per_hour"]
                ),
                candidate_duty_cycle=float(projection["duty_cycle"]),
                baseline_tcp_le_negative_fpr=float(
                    tcp_le_row["baseline_negative_fpr"]
                ),
                candidate_tcp_le_negative_fpr=float(
                    tcp_le_row["candidate_negative_fpr"]
                ),
            )
            gate = {
                **gate,
                "schema_version": "convnext1d_episode_fusion_posthoc_gate_v6",
                "promotable": False,
                "posthoc_weight_selection": True,
                "maximum_false_alarms_per_hour": false_alarm_limit,
                "false_alarm_excess_per_hour": float(
                    projection["false_alarms_per_hour"] - false_alarm_limit
                ),
            }
            result = {
                "schema_version": "convnext1d_episode_fusion_false_alarm_result_v6",
                "scope": _RUN_CONTRACT["scope"],
                "run_contract": build_dry_run_contract(),
                "decision": "controlled_reject_posthoc_fusion_gate_failed_v6",
                "metrics": projection,
                "event_metrics": v4r._finite_event(event_metrics),
                "gate": gate,
                "montage_negative_window_metrics": montage_metrics,
                "attribution": attribution,
                "patient_distribution": v4r.v1.metric_runtime._patient_distribution(
                    full_metrics
                ),
                "partition_audit": partition_audit,
                "truth_audit": truth_audit,
                "resource": source_resource,
                "target": None,
                "target_fold_accessed": False,
                "formal_nested_oof_authorized": False,
                "promotable": False,
                "transformer_probability_files_opened": False,
                "xgboost_accessed": False,
                "tcn_accessed": False,
                "dev_eval_accessed": False,
                "outer_held_accessed": False,
                "v4_manifest_sha256": EXPECTED_V4_MANIFEST_SHA256,
                "v5_manifest_sha256": EXPECTED_V5_MANIFEST_SHA256,
                "train_audit_sha256": train_audit_sha,
                "timeline_schema_sha256": store.schema_sha256,
                "code_sha256": code_sha256,
                "elapsed_seconds": time.perf_counter() - started,
            }

            _write_npy(staging / "alarm_rows.i64.npy", alarm_rows.astype("<i8"))
            _write_npy(staging / "alarm_class.u8.npy", class_codes.astype("u1"))
            _write_npy(staging / "alarm_fold.i8.npy", alarm_fold.astype("i1"))
            _write_npy(staging / "alarm_patient.i64.npy", alarm_patient.astype("<i8"))
            _write_npy(staging / "alarm_record.i64.npy", alarm_record.astype("<i8"))
            _write_npy(staging / "alarm_montage.u8.npy", alarm_montage.astype("u1"))
            _write_npy(staging / "alarm_starts.f64.npy", alarm_start.astype("<f8"))
            _write_npy(
                staging / "alarm_features.f32.npy", alarm_features.astype("<f4")
            )
            _write_npy(staging / "alarm_v4_scores.f32.npy", alarm_v4_score.astype("<f4"))
            _write_npy(staging / "alarm_v5_scores.f32.npy", alarm_v5_score.astype("<f4"))
            _write_npy(
                staging / "alarm_fused_scores.f32.npy",
                alarm_fused_score.astype("<f4"),
            )
            _write_npy(staging / "full_rows.i64.npy", full_rows.astype("<i8"))
            _write_npy(staging / "full_decisions.u8.npy", full_decision.astype("u1"))
            _write_json(
                staging / "feature_names.json",
                {"feature_names": list(EPISODE_MLP_FEATURE_NAMES_V5)},
            )
            _write_json(staging / "attribution.json", attribution)
            _write_json(staging / "result.json", result)

        artifact_names = sorted(path.name for path in staging.iterdir() if path.is_file())
        artifacts_sha256 = {
            name: _sha256(staging / name) for name in artifact_names
        }
        manifest = {
            "schema_version": "convnext1d_episode_fusion_false_alarm_artifact_v6",
            "scope": _RUN_CONTRACT["scope"],
            "source_split": "train",
            "decision": result["decision"],
            "result_sha256": artifacts_sha256["result.json"],
            "attribution_sha256": artifacts_sha256["attribution.json"],
            "artifacts_sha256": artifacts_sha256,
            "input_manifest_sha256": {
                "v4": EXPECTED_V4_MANIFEST_SHA256,
                "v5": EXPECTED_V5_MANIFEST_SHA256,
            },
            "input_artifact_sha256": {
                "v4_rows": v4_manifest["artifacts_sha256"][
                    "source_candidate_rows.i64.npy"
                ],
                "v4_scores": v4_manifest["artifacts_sha256"][
                    "source_oof_notification_scores.f32.npy"
                ],
                "v5_rows": v5_manifest["artifacts_sha256"][
                    "source_candidate_rows.i64.npy"
                ],
                "v5_scores": v5_manifest["artifacts_sha256"][
                    "source_oof_notification_scores.f32.npy"
                ],
            },
            "code_sha256": code_sha256,
            "resource": result["resource"],
            "target_fold_accessed": False,
            "formal_nested_oof_authorized": False,
            "promotable": False,
            "transformer_probability_files_opened": False,
            "xgboost_accessed": False,
            "tcn_accessed": False,
            "dev_eval_accessed": False,
            "outer_held_accessed": False,
        }
        _write_json(staging / "manifest.json", manifest)
        staging.replace(output)
        _progress(
            "fusion_false_alarm_attribution_complete",
            output=str(output),
            false_alarms=int(classification.false_indices.size),
            manifest_sha256=_sha256(output / "manifest.json"),
        )
        return result
    except BaseException as error:
        failed = _failure_publish(staging, output, error)
        _progress(
            "fusion_false_alarm_attribution_failed",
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
    parser.add_argument("--v4-root", type=Path, default=DEFAULT_V4_ROOT)
    parser.add_argument("--v5-root", type=Path, default=DEFAULT_V5_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.dry_run:
        print(json.dumps(build_dry_run_contract(), indent=2, sort_keys=True))
        return 0
    result = run_v6(args.output, v4_root=args.v4_root, v5_root=args.v5_root)
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "metrics": result["metrics"],
                "alarm_classification": result["attribution"][
                    "alarm_classification"
                ],
                "target_fold_accessed": result["target_fold_accessed"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
