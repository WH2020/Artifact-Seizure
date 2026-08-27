"""Train-only score-domain causal gate proxy for balanced OOF fold 0.

This runner is deliberately diagnostic and non-promotable.  It learns from
inner folds 1/2/3, selects its operating point from nested OOF predictions on
those folds, and evaluates once on inner fold 0.  It never opens waveforms,
model checkpoints, XGBoost/TCN artifacts, the outer-held partition, or
TUSZ dev/eval.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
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
    calibrate_tusz_convnext1d_transformer_oof_v1 as calibration_runtime,
)
from Seizure_Detection import (  # noqa: E402
    run_tusz_convnext1d_end_to_end_single_fold as source_contract,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end import (  # noqa: E402
    load_train_timeline_store,
)
from Seizure_Detection.optimized_pipeline.convnext1d_oof_calibration_v1 import (  # noqa: E402
    PlattScalerV1,
    apply_platt_scaler_v1,
    fit_platt_scaler_v1,
    load_selected_train_events_v1,
    probability_quantile_grid_v1,
    select_threshold_metric_v1,
    validate_fold_sequence_boundaries_v1,
)
from Seizure_Detection.optimized_pipeline.convnext1d_transformer_causal_gate_v2 import (  # noqa: E402
    CAUSAL_GATE_FEATURE_NAMES_V2,
    FrozenLinearCausalGateV2,
    HardNegativeGateSampleConfigV2,
    RobustScoreScaleV2,
    build_causal_gate_features_v2,
    build_confirmation_scores_v2,
    build_stratified_hard_negative_plan_v2,
    fit_global_robust_score_scale_v2,
    fit_linear_causal_gate_v2,
)
from Seizure_Detection.prepare_tusz_convnext1d_nested_store import (  # noqa: E402
    FROZEN_TRAIN_EVENTS_SHA256,
)


OUTER_FOLD = 2
TARGET_INNER_FOLD = 0
SOURCE_INNER_FOLDS = (1, 2, 3)
SEED = 43
MAXIMUM_SOURCE_DUTY_CYCLE = 0.10
THRESHOLD_QUANTILE_POINTS = 17
PREFERRED_RSS_DELTA_BYTES = 480 * 1024 * 1024
HARD_RSS_DELTA_BYTES = 512 * 1024 * 1024

EXPECTED_FOLD_MANIFEST_SHA256 = {
    0: "96ce365820cc8d03701c32770d799d6cf6188fabc43085e06b1ad2f8a8c36dcf",
    1: "c8916613479fe531b8ec5a7bee74ca09254bc67a20913a4a8587db18b14522bb",
    2: "6e4e4858273b3b12765826b96bcb007cdd27f351fc3a117b65c0e2afb6fc76c5",
    3: "7e659e16829138255a7019cac04aae9aff8cadf5613f5e123f670973e8309b4d",
}
EXPECTED_CROSSFIT_MANIFEST_SHA256 = (
    "c16e0f12710db692bcf22139164dd5eeee7c23e9cb86cf317aba5233021ff79d"
)
EXPECTED_FOLD_SCOPE = "train_only_outer2_balanced_inner_oof_stage_v1"
EXPECTED_FOLD_MANIFEST_SCHEMA = "convnext_transformer_balanced_oof_stage_artifact_v1"

DEFAULT_INPUT_ROOT = (
    REPO_ROOT / "output" / "convnext1d_transformer" / "balanced_oof_v1_seed43"
)
DEFAULT_CROSSFIT_ROOT = (
    REPO_ROOT
    / "output"
    / "convnext1d_transformer"
    / "balanced_oof_crossfit_calibration_v1_seed43"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output"
    / "convnext1d_transformer"
    / "outer2_inner0_causal_confirmation_proxy_v3_seed43"
)
DEFAULT_SMOKE_OUTPUT = (
    REPO_ROOT
    / "output"
    / "convnext1d_transformer"
    / "outer2_inner0_causal_gate_proxy_smoke_v2_seed43"
)


def _canonical(value: object) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


_RUN_CONTRACT = {
    "schema_version": "convnext1d_transformer_causal_confirmation_run_contract_v3",
    "scope": "train_only_outer2_balanced_oof_causal_confirmation_fold0_v3",
    "source_split": "train",
    "outer_fold": OUTER_FOLD,
    "target_inner_fold": TARGET_INNER_FOLD,
    "source_inner_folds": list(SOURCE_INNER_FOLDS),
    "seed": SEED,
    "method": "score_domain_linear_causal_confirmation_gate_v3",
    "confirmation_only": True,
    "candidate_can_create_new_alarms": False,
    "source_inner_oof_for_threshold": True,
    "target_fold_used_for_fit": False,
    "target_fold_used_for_threshold": False,
    "same_fold_posthoc_diagnostic": True,
    "model_checkpoints_opened": False,
    "waveforms_opened": False,
    "xgboost_accessed": False,
    "tcn_accessed": False,
    "outer_held_accessed": False,
    "dev_eval_accessed": False,
    "future_dependency_samples_added": 0,
    "require_guard_present": False,
    "promotable": False,
    "waveform_retraining_authorized_by_pass_only": True,
}


def build_dry_run_contract() -> dict[str, object]:
    """Return a detached JSON-safe copy of the frozen execution contract."""

    return json.loads(_canonical(_RUN_CONTRACT))


@dataclass(frozen=True)
class StageAProxyGateV2:
    """Frozen cheap-proxy conditions required before waveform retraining."""

    maximum_sensitivity_drop: float = 0.02
    maximum_duty_cycle: float = 0.10
    minimum_transformer_only_reduction: float = 0.40
    minimum_tcp_le_fpr_reduction: float = 0.30
    ultimate_max_false_alarms_per_hour: float = 36.74218443196943

    def __post_init__(self) -> None:
        values = (
            self.maximum_sensitivity_drop,
            self.maximum_duty_cycle,
            self.minimum_transformer_only_reduction,
            self.minimum_tcp_le_fpr_reduction,
            self.ultimate_max_false_alarms_per_hour,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Stage A proxy gate values must be finite")
        if not 0.0 <= self.maximum_sensitivity_drop <= 1.0:
            raise ValueError("maximum_sensitivity_drop must be in [0, 1]")
        if not 0.0 <= self.maximum_duty_cycle <= 1.0:
            raise ValueError("maximum_duty_cycle must be in [0, 1]")
        if not 0.0 <= self.minimum_transformer_only_reduction <= 1.0:
            raise ValueError("minimum_transformer_only_reduction must be in [0, 1]")
        if not 0.0 <= self.minimum_tcp_le_fpr_reduction <= 1.0:
            raise ValueError("minimum_tcp_le_fpr_reduction must be in [0, 1]")
        if self.ultimate_max_false_alarms_per_hour <= 0.0:
            raise ValueError("ultimate false-alarm gate must be positive")


def evaluate_stage_a_proxy_gate_v2(
    *,
    baseline_event_sensitivity: float,
    candidate_event_sensitivity: float,
    candidate_duty_cycle: float,
    baseline_transformer_only_negative_windows: int,
    candidate_transformer_only_negative_windows: int,
    baseline_tcp_le_negative_fpr: float,
    candidate_tcp_le_negative_fpr: float,
    candidate_false_alarms_per_hour: float,
    gate: StageAProxyGateV2 = StageAProxyGateV2(),
) -> dict[str, object]:
    """Evaluate all frozen conditions; FA/h is reported as an ultimate gate."""

    floats = (
        baseline_event_sensitivity,
        candidate_event_sensitivity,
        candidate_duty_cycle,
        baseline_tcp_le_negative_fpr,
        candidate_tcp_le_negative_fpr,
        candidate_false_alarms_per_hour,
    )
    if not all(math.isfinite(value) for value in floats):
        raise ValueError("Stage A metrics must be finite")
    if any(
        not 0.0 <= value <= 1.0
        for value in (
            baseline_event_sensitivity,
            candidate_event_sensitivity,
            candidate_duty_cycle,
            baseline_tcp_le_negative_fpr,
            candidate_tcp_le_negative_fpr,
        )
    ):
        raise ValueError("Stage A rates must be in [0, 1]")
    if (
        isinstance(baseline_transformer_only_negative_windows, bool)
        or isinstance(candidate_transformer_only_negative_windows, bool)
        or not isinstance(baseline_transformer_only_negative_windows, int)
        or not isinstance(candidate_transformer_only_negative_windows, int)
        or baseline_transformer_only_negative_windows <= 0
        or not 0
        <= candidate_transformer_only_negative_windows
        <= baseline_transformer_only_negative_windows
        or baseline_tcp_le_negative_fpr <= 0.0
        or candidate_false_alarms_per_hour < 0.0
    ):
        raise ValueError("Stage A counts or reference rates are invalid")
    transformer_reduction = 1.0 - (
        candidate_transformer_only_negative_windows
        / baseline_transformer_only_negative_windows
    )
    tcp_le_reduction = 1.0 - (
        candidate_tcp_le_negative_fpr / baseline_tcp_le_negative_fpr
    )
    sensitivity_floor = (
        baseline_event_sensitivity - gate.maximum_sensitivity_drop
    )
    epsilon = 1e-12
    checks = {
        "event_sensitivity_noninferior": bool(
            candidate_event_sensitivity + epsilon >= sensitivity_floor
        ),
        "duty_cycle_passed": bool(
            candidate_duty_cycle <= gate.maximum_duty_cycle + epsilon
        ),
        "transformer_only_reduction_passed": bool(
            transformer_reduction + epsilon
            >= gate.minimum_transformer_only_reduction
        ),
        "tcp_le_fpr_reduction_passed": bool(
            tcp_le_reduction + epsilon >= gate.minimum_tcp_le_fpr_reduction
        ),
    }
    passed = all(checks.values())
    return {
        "schema_version": "convnext1d_transformer_stage_a_proxy_gate_v2",
        **checks,
        "passed": passed,
        "decision": (
            "diagnostic_proxy_pass_authorizes_waveform_retraining_only"
            if passed
            else "controlled_reject_stage_a_proxy_failed"
        ),
        "sensitivity_floor": sensitivity_floor,
        "transformer_only_reduction": transformer_reduction,
        "tcp_le_fpr_reduction": tcp_le_reduction,
        "ultimate_false_alarm_gate_passed": bool(
            candidate_false_alarms_per_hour
            <= gate.ultimate_max_false_alarms_per_hour + epsilon
        ),
        "criteria": {
            "maximum_sensitivity_drop": gate.maximum_sensitivity_drop,
            "maximum_duty_cycle": gate.maximum_duty_cycle,
            "minimum_transformer_only_reduction": (
                gate.minimum_transformer_only_reduction
            ),
            "minimum_tcp_le_fpr_reduction": gate.minimum_tcp_le_fpr_reduction,
            "ultimate_max_false_alarms_per_hour": (
                gate.ultimate_max_false_alarms_per_hour
            ),
        },
    }


def validate_gate_partition_v2(
    *,
    target_fold: int,
    source_folds: Sequence[int],
    patient_codes_by_fold: Mapping[int, set[int] | frozenset[int]],
) -> dict[str, object]:
    """Require the frozen 1/2/3 -> 0 route and pairwise patient isolation."""

    sources = tuple(int(value) for value in source_folds)
    if int(target_fold) != TARGET_INNER_FOLD or sources != SOURCE_INNER_FOLDS:
        raise ValueError("gate partition must use exactly source folds 1/2/3 and target fold 0")
    if set(patient_codes_by_fold) != {0, 1, 2, 3}:
        raise ValueError("patient partition must contain exactly inner folds 0/1/2/3")
    sets = {
        fold: {int(value) for value in patient_codes_by_fold[fold]}
        for fold in range(4)
    }
    if any(not values for values in sets.values()):
        raise ValueError("each inner fold must contain at least one patient")
    overlaps: list[dict[str, object]] = []
    for left in range(4):
        for right in range(left + 1, 4):
            shared = sets[left] & sets[right]
            if shared:
                overlaps.append(
                    {"left": left, "right": right, "patients": sorted(shared)}
                )
    if overlaps:
        raise ValueError("patient overlap detected between inner folds")
    target_source_overlap = sets[target_fold] & set().union(
        *(sets[fold] for fold in sources)
    )
    return {
        "schema_version": "convnext1d_transformer_causal_gate_partition_v2",
        "target_fold": int(target_fold),
        "source_folds": list(sources),
        "patients_by_fold": {
            str(fold): len(sets[fold]) for fold in range(4)
        },
        "patient_overlap_pairs": 0,
        "target_source_patient_overlap": len(target_source_overlap),
    }


@dataclass(frozen=True)
class _AuthenticatedFoldV2:
    fold: int
    root: Path
    rows: np.ndarray
    convnext: np.ndarray
    transformer: np.ndarray
    manifest: Mapping[str, object]
    result: Mapping[str, object]
    used_sha256: Mapping[str, str]


@dataclass(frozen=True)
class _FoldDataV2:
    fold: int
    rows: np.ndarray
    convnext: np.ndarray
    transformer: np.ndarray
    labels: np.ndarray
    patient_codes: np.ndarray
    record_codes: np.ndarray
    montage_le_mask: np.ndarray


@dataclass(frozen=True)
class _FitOutcomeV2:
    model: FrozenLinearCausalGateV2
    scale: RobustScoreScaleV2
    sample_audit: Mapping[str, object]
    elapsed_seconds: float


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    view = memoryview(array).cast("B")
    block = 4 * 1024 * 1024
    for start in range(0, len(view), block):
        digest.update(view[start : start + block])
    return digest.hexdigest()


def _load_json(path: Path, expected_sha256: str | None = None) -> object:
    raw = Path(path).read_bytes()
    if (
        expected_sha256 is not None
        and hashlib.sha256(raw).hexdigest() != expected_sha256
    ):
        raise ValueError(f"JSON fingerprint mismatch: {path}")
    return json.loads(raw.decode("utf-8"))


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = _canonical(value).encode("utf-8")
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    with temporary.open("wb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _write_npy(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    with temporary.open("wb") as handle:
        np.save(handle, np.asarray(values), allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _progress(phase: str, **values: object) -> None:
    print(_canonical({"phase": phase, **values}), flush=True)


def _validate_forbidden_access_contract(payload: Mapping[str, object]) -> None:
    for key in (
        "dev_eval_accessed",
        "xgboost_accessed",
        "tcn_accessed",
        "outer_held_truth_used",
        "outer_held_waveforms_read",
        "outer_held_labels_used_for_sampling",
    ):
        if payload.get(key) is not False:
            raise ValueError(f"input contract did not freeze {key}=false")
    contract = payload.get("run_contract")
    if not isinstance(contract, Mapping):
        raise ValueError("input result run contract is missing")
    if contract.get("require_guard_present") is not False:
        raise ValueError("input unexpectedly contains a require guard")
    for key in ("dev_eval_accessed", "xgboost_accessed", "tcn_accessed"):
        if contract.get(key) is not False:
            raise ValueError(f"input run contract did not freeze {key}=false")


def _authenticate_fold_v2(input_root: Path, fold: int) -> _AuthenticatedFoldV2:
    root = Path(input_root) / f"inner{fold}"
    manifest_path = root / "manifest.json"
    manifest = _load_json(manifest_path, EXPECTED_FOLD_MANIFEST_SHA256[fold])
    if (
        not isinstance(manifest, Mapping)
        or manifest.get("schema_version") != EXPECTED_FOLD_MANIFEST_SCHEMA
        or manifest.get("scope") != EXPECTED_FOLD_SCOPE
        or manifest.get("source_split") != "train"
        or manifest.get("outer_fold") != OUTER_FOLD
        or manifest.get("inner_fold") != fold
        or manifest.get("promotable") is not False
    ):
        raise ValueError(f"fold {fold} manifest contract mismatch")
    artifacts = manifest.get("artifacts_sha256")
    if not isinstance(artifacts, Mapping):
        raise ValueError(f"fold {fold} artifact map is missing")
    used: dict[str, str] = {"manifest.json": EXPECTED_FOLD_MANIFEST_SHA256[fold]}
    result_path = root / "result.json"
    result_sha256 = _sha256(result_path)
    if result_sha256 != artifacts.get("result.json"):
        raise ValueError(f"fold {fold} result fingerprint mismatch")
    used["result.json"] = result_sha256
    result = _load_json(result_path)
    if not isinstance(result, Mapping):
        raise ValueError(f"fold {fold} result is invalid")
    _validate_forbidden_access_contract(result)
    arrays: dict[str, np.ndarray] = {}
    for name, filename in (
        ("rows", "row_indices.i64.npy"),
        ("convnext", "convnext_probabilities.f32.npy"),
        ("transformer", "transformer_probabilities.f32.npy"),
    ):
        path = root / filename
        digest = _sha256(path)
        if digest != artifacts.get(filename):
            raise ValueError(f"fold {fold} artifact fingerprint mismatch: {filename}")
        used[filename] = digest
        arrays[name] = np.load(path, mmap_mode="r", allow_pickle=False)
    rows = arrays["rows"]
    convnext = arrays["convnext"]
    transformer = arrays["transformer"]
    if (
        rows.ndim != 1
        or rows.size == 0
        or rows.dtype != np.dtype("<i8")
        or convnext.shape != rows.shape
        or transformer.shape != rows.shape
        or convnext.dtype != np.dtype("<f4")
        or transformer.dtype != np.dtype("<f4")
        or np.any(rows[1:] <= rows[:-1])
    ):
        raise ValueError(f"fold {fold} OOF array shape, dtype, or order mismatch")
    for name, values in (("ConvNeXt", convnext), ("Transformer", transformer)):
        if not np.isfinite(values).all() or np.any((values < 0.0) | (values > 1.0)):
            raise ValueError(f"fold {fold} {name} probabilities are invalid")
    return _AuthenticatedFoldV2(
        fold=fold,
        root=root,
        rows=rows,
        convnext=convnext,
        transformer=transformer,
        manifest=manifest,
        result=result,
        used_sha256=used,
    )


def _authenticate_crossfit_v2(
    crossfit_root: Path,
) -> tuple[Mapping[str, object], Mapping[str, object], Mapping[str, str]]:
    root = Path(crossfit_root)
    manifest = _load_json(
        root / "manifest.json", EXPECTED_CROSSFIT_MANIFEST_SHA256
    )
    if (
        not isinstance(manifest, Mapping)
        or manifest.get("schema_version")
        != "convnext1d_balanced_oof_crossfit_artifact_v1"
        or manifest.get("scope") != "train_only_outer2_balanced_oof_crossfit_v1"
        or manifest.get("promotable") is not False
    ):
        raise ValueError("crossfit manifest contract mismatch")
    artifacts = manifest.get("artifacts_sha256")
    if not isinstance(artifacts, Mapping):
        raise ValueError("crossfit artifact map is missing")
    result_path = root / "result.json"
    result_sha256 = _sha256(result_path)
    if result_sha256 != artifacts.get("result.json"):
        raise ValueError("crossfit result fingerprint mismatch")
    result = _load_json(result_path)
    if not isinstance(result, Mapping):
        raise ValueError("crossfit result is invalid")
    contract = result.get("run_contract")
    routes = result.get("crossfit")
    if (
        not isinstance(contract, Mapping)
        or contract.get("source_split") != "train"
        or contract.get("outer_fold") != OUTER_FOLD
        or contract.get("outer_held_accessed") is not False
        or contract.get("dev_eval_accessed") is not False
        or contract.get("xgboost_accessed") is not False
        or contract.get("tcn_accessed") is not False
        or contract.get("require_guard_present") is not False
        or not isinstance(routes, Mapping)
    ):
        raise ValueError("crossfit result contract mismatch")
    target_route = routes.get(str(TARGET_INNER_FOLD))
    if (
        not isinstance(target_route, Mapping)
        or target_route.get("target_fold") != TARGET_INNER_FOLD
        or target_route.get("source_folds") != list(SOURCE_INNER_FOLDS)
        or target_route.get("target_fold_used_for_calibration") is not False
        or target_route.get("target_fold_used_for_threshold") is not False
    ):
        raise ValueError("crossfit target route mismatch")
    return (
        manifest,
        result,
        {
            "manifest.json": EXPECTED_CROSSFIT_MANIFEST_SHA256,
            "result.json": result_sha256,
        },
    )


def _load_montage_by_record_code_v2(store: object) -> tuple[dict[int, str], str]:
    audit_path = Path(source_contract.DEFAULT_TRAIN_AUDIT)
    expected = str(source_contract.FROZEN_SOURCE_SHA256["train_audit"])
    audit = _load_json(audit_path, expected)
    if not isinstance(audit, Mapping) or not isinstance(audit.get("records"), list):
        raise ValueError("train audit montage metadata is invalid")
    montage_by_id: dict[str, str] = {}
    for entry in audit["records"]:
        if not isinstance(entry, Mapping):
            raise ValueError("train audit record metadata is invalid")
        record_id = str(entry.get("record_id"))
        montage = str(entry.get("source_montage"))
        if montage not in {"01_tcp_ar", "02_tcp_le", "03_tcp_ar_a"}:
            raise ValueError(f"unrecognized source montage for {record_id}")
        if record_id in montage_by_id:
            raise ValueError(f"duplicate train audit record: {record_id}")
        montage_by_id[record_id] = montage
    result: dict[int, str] = {}
    for record in store.records:
        record_id = str(record["record_id"])
        if record_id not in montage_by_id:
            raise ValueError(f"timeline record missing from train audit: {record_id}")
        result[int(record["record_code"])] = montage_by_id[record_id]
    return result, expected


def _fold_data_v2(
    authenticated: _AuthenticatedFoldV2,
    *,
    store: object,
    tcp_le_record_codes: np.ndarray,
) -> _FoldDataV2:
    rows = authenticated.rows
    if int(rows[-1]) >= int(store.rows):
        raise ValueError(f"fold {authenticated.fold} row exceeds timeline axis")
    sequence_audit = validate_fold_sequence_boundaries_v1(
        rows, timeline_record_codes=store.record_codes
    )
    if sequence_audit.get("records") in (None, 0):
        raise ValueError(f"fold {authenticated.fold} sequence audit is empty")
    outer = np.asarray(store.outer_folds[rows], dtype=np.int8)
    if np.any(outer == OUTER_FOLD):
        raise ValueError(f"fold {authenticated.fold} contains outer-held rows")
    record_codes = np.asarray(store.record_codes[rows], dtype=np.int64)
    return _FoldDataV2(
        fold=authenticated.fold,
        rows=rows,
        convnext=authenticated.convnext,
        transformer=authenticated.transformer,
        labels=np.asarray(store.labels[rows], dtype=np.int8),
        patient_codes=np.asarray(store.patient_codes[rows], dtype=np.int64),
        record_codes=record_codes,
        montage_le_mask=np.isin(record_codes, tcp_le_record_codes),
    )


def _fit_scale_for_folds_v2(
    folds: Sequence[int], data: Mapping[int, _FoldDataV2]
) -> RobustScoreScaleV2:
    maximum_samples = 200_000
    per_fold = max(16, maximum_samples // len(folds))
    convnext_samples: list[np.ndarray] = []
    transformer_samples: list[np.ndarray] = []
    for fold in folds:
        count = int(data[fold].rows.size)
        take = min(per_fold, count)
        positions = (
            np.arange(take, dtype=np.int64) * count // take
        ).astype(np.int64, copy=False)
        convnext_samples.append(
            np.asarray(data[fold].convnext[positions], dtype=np.float32)
        )
        transformer_samples.append(
            np.asarray(data[fold].transformer[positions], dtype=np.float32)
        )
    convnext = np.concatenate(convnext_samples)
    transformer = np.concatenate(transformer_samples)
    try:
        return fit_global_robust_score_scale_v2(
            convnext,
            transformer,
            maximum_samples=maximum_samples,
        )
    finally:
        del convnext, transformer, convnext_samples, transformer_samples


def _fit_gate_for_folds_v2(
    folds: Sequence[int],
    data: Mapping[int, _FoldDataV2],
    *,
    sample_config: HardNegativeGateSampleConfigV2,
) -> _FitOutcomeV2:
    started = time.perf_counter()
    ordered = tuple(int(fold) for fold in folds)
    if not ordered or len(set(ordered)) != len(ordered):
        raise ValueError("gate training folds must be unique and nonempty")
    scale = _fit_scale_for_folds_v2(ordered, data)
    rows = np.concatenate([np.asarray(data[fold].rows) for fold in ordered])
    labels = np.concatenate([data[fold].labels for fold in ordered])
    patients = np.concatenate([data[fold].patient_codes for fold in ordered])
    records = np.concatenate([data[fold].record_codes for fold in ordered])
    convnext = np.concatenate(
        [np.asarray(data[fold].convnext, dtype=np.float32) for fold in ordered]
    )
    transformer = np.concatenate(
        [np.asarray(data[fold].transformer, dtype=np.float32) for fold in ordered]
    )
    montage_le = np.concatenate([data[fold].montage_le_mask for fold in ordered])
    training_mask = np.ones(rows.size, dtype=bool)
    allowed_patients = {int(value) for value in np.unique(patients)}
    plan = build_stratified_hard_negative_plan_v2(
        row_indices=rows,
        labels=labels,
        patient_codes=patients,
        record_codes=records,
        convnext_probabilities=convnext,
        transformer_probabilities=transformer,
        montage_le_mask=montage_le,
        training_mask=training_mask,
        allowed_patient_codes=allowed_patients,
        config=sample_config,
    )
    selected = plan.selected_indices
    selected_labels = labels[selected].astype(np.int8, copy=True)
    features = np.empty(
        (selected.size, len(CAUSAL_GATE_FEATURE_NAMES_V2)), dtype=np.float32
    )
    offset = 0
    for fold in ordered:
        count = int(data[fold].rows.size)
        begin = int(np.searchsorted(selected, offset, side="left"))
        end = int(np.searchsorted(selected, offset + count, side="left"))
        local_indices = selected[begin:end] - offset
        full_features = build_causal_gate_features_v2(
            data[fold].convnext,
            data[fold].transformer,
            data[fold].record_codes,
            scale,
        )
        features[begin:end] = full_features[local_indices]
        del full_features, local_indices
        offset += count
        gc.collect()
    if offset != rows.size or not np.isfinite(features).all():
        raise RuntimeError("gate training feature assembly is incomplete")
    model = fit_linear_causal_gate_v2(
        features,
        selected_labels,
        plan.sample_weights,
    )
    sample_audit = {
        **dict(plan.audit),
        "training_folds": list(ordered),
        "selected_row_indices_sha256": _array_sha256(plan.selected_row_indices),
        "selected_feature_bytes": int(features.nbytes),
        "parameter_count": model.parameter_count,
    }
    del (
        rows,
        labels,
        patients,
        records,
        convnext,
        transformer,
        montage_le,
        training_mask,
        selected_labels,
        features,
        plan,
    )
    gc.collect()
    return _FitOutcomeV2(
        model=model,
        scale=scale,
        sample_audit=sample_audit,
        elapsed_seconds=time.perf_counter() - started,
    )


def _score_fold_v2(
    outcome: _FitOutcomeV2, fold: _FoldDataV2
) -> tuple[np.ndarray, dict[str, object]]:
    feature_started = time.perf_counter()
    features = build_causal_gate_features_v2(
        fold.convnext,
        fold.transformer,
        fold.record_codes,
        outcome.scale,
    )
    feature_seconds = time.perf_counter() - feature_started
    inference_started = time.perf_counter()
    probabilities = outcome.model.predict_proba(features)
    inference_seconds = time.perf_counter() - inference_started
    audit = {
        "rows": int(fold.rows.size),
        "feature_activation_bytes": int(features.nbytes),
        "feature_seconds": feature_seconds,
        "inference_seconds": inference_seconds,
        "feature_rows_per_second": float(fold.rows.size / feature_seconds),
        "inference_rows_per_second": float(fold.rows.size / inference_seconds),
    }
    del features
    gc.collect()
    return probabilities, audit


def _platt_from_mapping_v2(payload: Mapping[str, object]) -> PlattScalerV1:
    return PlattScalerV1(
        slope=float(payload["slope"]),
        intercept=float(payload["intercept"]),
        epsilon=float(payload["epsilon"]),
        l2=float(payload["l2"]),
        iterations=int(payload["iterations"]),
        converged=bool(payload["converged"]),
        training_rows=int(payload["training_rows"]),
        positive_rows=int(payload["positive_rows"]),
        objective=float(payload["objective"]),
    )


def _selected_events_v2(
    store: object, data: Mapping[int, _FoldDataV2]
) -> tuple[list[object], dict[int, list[object]], Mapping[str, object]]:
    selected_record_codes = set().union(
        *(
            {int(value) for value in np.unique(data[fold].record_codes)}
            for fold in sorted(data)
        )
    )
    selected_records = {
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
        selected_records=selected_records,
        known_record_patients=known_record_patients,
    )
    record_sets = {
        fold: {int(value) for value in np.unique(data[fold].record_codes)}
        for fold in data
    }
    events_by_fold = {
        fold: calibration_runtime._events_for_records(true_events, record_sets[fold])
        for fold in data
    }
    if not true_events or any(not values for values in events_by_fold.values()):
        raise ValueError("event truth coverage is incomplete for gate folds")
    return true_events, events_by_fold, truth_audit


def _target_montage_metrics_v2(
    *,
    data: _FoldDataV2,
    montage_by_record_code: Mapping[int, str],
    baseline_decisions: np.ndarray,
    candidate_decisions: np.ndarray,
) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    negative = data.labels == 0
    for montage in ("01_tcp_ar", "02_tcp_le", "03_tcp_ar_a"):
        codes = np.fromiter(
            sorted(
                code
                for code, value in montage_by_record_code.items()
                if value == montage
            ),
            dtype=np.int64,
        )
        mask = negative & np.isin(data.record_codes, codes)
        count = int(np.count_nonzero(mask))
        if count == 0:
            raise ValueError(f"target fold has no negative windows for montage {montage}")
        baseline_count = int(np.count_nonzero(baseline_decisions[mask]))
        candidate_count = int(np.count_nonzero(candidate_decisions[mask]))
        result.append(
            {
                "montage": montage,
                "negative_windows": count,
                "baseline_positive_negative_windows": baseline_count,
                "candidate_positive_negative_windows": candidate_count,
                "baseline_negative_fpr": baseline_count / count,
                "candidate_negative_fpr": candidate_count / count,
                "relative_fpr_reduction": (
                    1.0 - candidate_count / baseline_count
                    if baseline_count
                    else None
                ),
            }
        )
    return result


def _build_source_oof_candidate_decisions_v3(
    *,
    store: object,
    data: Mapping[int, _FoldDataV2],
    events_by_fold: Mapping[int, Sequence[object]],
) -> tuple[dict[int, np.ndarray], Mapping[str, object], Mapping[str, object]]:
    """Build source-only nested OOF maximum-fusion candidate decisions."""

    fused = {
        fold: np.maximum(data[fold].convnext, data[fold].transformer).astype(
            np.float32, copy=False
        )
        for fold in SOURCE_INNER_FOLDS
    }
    rows_by_fold = {fold: data[fold].rows for fold in SOURCE_INNER_FOLDS}
    decisions_by_fold: dict[int, np.ndarray] = {}
    route_audit: dict[str, object] = {}
    for validation_fold in SOURCE_INNER_FOLDS:
        training_folds = tuple(
            fold for fold in SOURCE_INNER_FOLDS if fold != validation_fold
        )
        scaler = fit_platt_scaler_v1(
            tuple(fused[fold] for fold in training_folds),
            tuple(data[fold].labels for fold in training_folds),
        )
        calibrated_training = {
            fold: apply_platt_scaler_v1(fused[fold], scaler)
            for fold in training_folds
        }
        source_rows, source_probabilities = calibration_runtime._combine_fold_values(
            training_folds,
            rows_by_fold,
            calibrated_training,
            value_dtype=np.dtype("<f4"),
        )
        source_events = sorted(
            event for fold in training_folds for event in events_by_fold[fold]
        )
        grid = probability_quantile_grid_v1(
            source_probabilities, quantile_points=THRESHOLD_QUANTILE_POINTS
        )
        metrics = calibration_runtime._evaluate_threshold_grid(
            store,
            source_rows,
            source_probabilities,
            source_events,
            grid,
        )
        selection = select_threshold_metric_v1(
            metrics,
            minimum_event_sensitivity=0.80,
            maximum_duty_cycle=MAXIMUM_SOURCE_DUTY_CYCLE,
        )
        validation_probabilities = apply_platt_scaler_v1(
            fused[validation_fold], scaler
        )
        validation_decisions = np.asarray(
            validation_probabilities >= float(selection["threshold"]),
            dtype=np.uint8,
        )
        validation_decisions.flags.writeable = False
        decisions_by_fold[validation_fold] = validation_decisions
        validation_metrics = calibration_runtime._evaluate_operating_point(
            store,
            data[validation_fold].rows,
            validation_decisions,
            true_events=events_by_fold[validation_fold],
            alarm_config=calibration_runtime._base_alarm(0.5),
            include_per_patient=False,
        )
        validation_projection = calibration_runtime._metric_projection(
            validation_metrics
        )
        validation_projection.pop("probability", None)
        route_audit[str(validation_fold)] = {
            "validation_fold": validation_fold,
            "training_folds": list(training_folds),
            "target_fold_used": False,
            "calibrator": asdict(scaler),
            "selection": selection,
            "validation_projection": validation_projection,
        }
        del (
            calibrated_training,
            source_rows,
            source_probabilities,
            validation_probabilities,
            validation_decisions,
        )
        gc.collect()
    source_rows, source_decisions = calibration_runtime._combine_fold_values(
        SOURCE_INNER_FOLDS,
        rows_by_fold,
        decisions_by_fold,
        value_dtype=np.dtype("u1"),
    )
    source_events = sorted(
        event for fold in SOURCE_INNER_FOLDS for event in events_by_fold[fold]
    )
    source_metrics = calibration_runtime._evaluate_operating_point(
        store,
        source_rows,
        source_decisions,
        true_events=source_events,
        alarm_config=calibration_runtime._base_alarm(0.5),
        include_per_patient=False,
    )
    source_projection = calibration_runtime._metric_projection(source_metrics)
    source_projection.pop("probability", None)
    del fused, source_rows, source_decisions
    gc.collect()
    return decisions_by_fold, source_projection, route_audit


def _resource_gate_v2(resource: Mapping[str, object]) -> dict[str, object]:
    delta = int(resource["sampled_peak_rss_delta_bytes"])
    return {
        **dict(resource),
        "preferred_rss_delta_limit_bytes": PREFERRED_RSS_DELTA_BYTES,
        "hard_rss_delta_limit_bytes_exclusive": HARD_RSS_DELTA_BYTES,
        "preferred_passed": bool(delta <= PREFERRED_RSS_DELTA_BYTES),
        "hard_passed": bool(delta < HARD_RSS_DELTA_BYTES),
    }


def _publish_failure_v2(
    staging: Path,
    output: Path,
    *,
    error: BaseException,
    resource: Mapping[str, object] | None,
    scope: str,
) -> Path:
    failure = {
        "schema_version": "convnext1d_transformer_causal_gate_failure_v2",
        "scope": scope,
        "error_type": type(error).__name__,
        "error": str(error),
        "resource": resource,
        "promotable": False,
        "outer_held_accessed": False,
        "dev_eval_accessed": False,
        "xgboost_accessed": False,
        "tcn_accessed": False,
        "waveforms_opened": False,
        "require_guard_present": False,
    }
    _write_json(staging / "failure.json", failure)
    failed = output.with_name(output.name + ".failed-" + uuid.uuid4().hex)
    staging.replace(failed)
    return failed


def run_smoke_v2(
    output_dir: Path = DEFAULT_SMOKE_OUTPUT,
    *,
    input_root: Path = DEFAULT_INPUT_ROOT,
) -> dict[str, object]:
    """Run the representative full-fold feature/RSS smoke without fitting."""

    output = Path(output_dir).resolve()
    input_root = Path(input_root).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite causal-gate smoke: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    monitor = source_contract._PeakRSSMonitor()
    monitor.__enter__()
    monitor_finished = False
    resource: Mapping[str, object] | None = None
    try:
        _progress("causal_gate_smoke_input_authentication_started")
        authenticated = _authenticate_fold_v2(input_root, TARGET_INNER_FOLD)
        with load_train_timeline_store(
            source_contract.DEFAULT_TIMELINE_STORE,
            expected_schema_sha256=source_contract.TIMELINE_SCHEMA_SHA256,
        ) as store:
            fold = _fold_data_v2(
                authenticated,
                store=store,
                tcp_le_record_codes=np.asarray([], dtype=np.int64),
            )
            feature_started = time.perf_counter()
            scale = _fit_scale_for_folds_v2((TARGET_INNER_FOLD,), {0: fold})
            features = build_causal_gate_features_v2(
                fold.convnext,
                fold.transformer,
                fold.record_codes,
                scale,
            )
            feature_seconds = time.perf_counter() - feature_started
            feature_shape = [int(value) for value in features.shape]
            feature_bytes = int(features.nbytes)
            feature_checksum = _array_sha256(
                np.r_[features[0], features[-1]].astype("<f4", copy=False)
            )
            del features, fold
            gc.collect()
        resource = _resource_gate_v2(monitor.finish())
        monitor_finished = True
        decision = (
            "smoke_resource_gate_pass"
            if resource["hard_passed"]
            else "controlled_reject_smoke_resource_gate"
        )
        result = {
            "schema_version": "convnext1d_transformer_causal_gate_smoke_result_v2",
            "scope": "train_only_outer2_inner0_causal_gate_resource_smoke_v2",
            "source_split": "train",
            "outer_fold": OUTER_FOLD,
            "inner_fold": TARGET_INNER_FOLD,
            "rows": int(authenticated.rows.size),
            "feature_shape": feature_shape,
            "feature_activation_bytes": feature_bytes,
            "feature_endpoint_sha256": feature_checksum,
            "feature_seconds": feature_seconds,
            "feature_rows_per_second": float(
                authenticated.rows.size / feature_seconds
            ),
            "scale": asdict(scale),
            "resource": resource,
            "elapsed_seconds": time.perf_counter() - started,
            "input_sha256": dict(authenticated.used_sha256),
            "waveforms_opened": False,
            "model_checkpoints_opened": False,
            "target_fold_used_for_fit": False,
            "target_fold_used_for_threshold": False,
            "outer_held_accessed": False,
            "dev_eval_accessed": False,
            "xgboost_accessed": False,
            "tcn_accessed": False,
            "require_guard_present": False,
            "promotable": False,
            "decision": decision,
        }
        _write_json(staging / "result.json", result)
        artifacts = {
            path.name: _sha256(path)
            for path in sorted(staging.iterdir())
            if path.is_file()
        }
        manifest = {
            "schema_version": "convnext1d_transformer_causal_gate_smoke_artifact_v2",
            "scope": result["scope"],
            "decision": decision,
            "promotable": False,
            "resource": resource,
            "artifacts_sha256": artifacts,
            "result_sha256": artifacts["result.json"],
        }
        _write_json(staging / "manifest.json", manifest)
        staging.replace(output)
        _progress(
            "causal_gate_smoke_published",
            output=str(output),
            decision=decision,
            rows=result["rows"],
            feature_seconds=feature_seconds,
            peak_rss_delta_bytes=resource["sampled_peak_rss_delta_bytes"],
        )
        return result
    except Exception as error:
        if not monitor_finished and monitor._thread.is_alive():
            resource = _resource_gate_v2(monitor.finish())
            monitor_finished = True
        failed = _publish_failure_v2(
            staging,
            output,
            error=error,
            resource=resource,
            scope="train_only_outer2_inner0_causal_gate_resource_smoke_v2",
        )
        _progress(
            "causal_gate_smoke_failed",
            failure=str(failed),
            error_type=type(error).__name__,
            error=str(error),
        )
        raise
    finally:
        if not monitor_finished:
            monitor.__exit__(None, None, None)


def run_v2(
    output_dir: Path = DEFAULT_OUTPUT,
    *,
    input_root: Path = DEFAULT_INPUT_ROOT,
    crossfit_root: Path = DEFAULT_CROSSFIT_ROOT,
) -> dict[str, object]:
    """Execute the nested-source gate proxy and one diagnostic fold-0 check."""

    output = Path(output_dir).resolve()
    input_root = Path(input_root).resolve()
    crossfit_root = Path(crossfit_root).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite causal-gate proxy: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    monitor = source_contract._PeakRSSMonitor()
    monitor.__enter__()
    monitor_finished = False
    resource: Mapping[str, object] | None = None
    try:
        _progress("causal_gate_proxy_input_authentication_started")
        cross_manifest, cross_result, cross_sha256 = _authenticate_crossfit_v2(
            crossfit_root
        )
        authenticated = {
            fold: _authenticate_fold_v2(input_root, fold) for fold in range(4)
        }
        with load_train_timeline_store(
            source_contract.DEFAULT_TIMELINE_STORE,
            expected_schema_sha256=source_contract.TIMELINE_SCHEMA_SHA256,
        ) as store:
            montage_by_record_code, train_audit_sha256 = (
                _load_montage_by_record_code_v2(store)
            )
            tcp_le_codes = np.fromiter(
                sorted(
                    code
                    for code, montage in montage_by_record_code.items()
                    if montage == "02_tcp_le"
                ),
                dtype=np.int64,
            )
            data = {
                fold: _fold_data_v2(
                    authenticated[fold],
                    store=store,
                    tcp_le_record_codes=tcp_le_codes,
                )
                for fold in range(4)
            }
            patients_by_fold = {
                fold: {int(value) for value in np.unique(data[fold].patient_codes)}
                for fold in range(4)
            }
            partition_audit = validate_gate_partition_v2(
                target_fold=TARGET_INNER_FOLD,
                source_folds=SOURCE_INNER_FOLDS,
                patient_codes_by_fold=patients_by_fold,
            )
            true_events, events_by_fold, truth_audit = _selected_events_v2(
                store, data
            )
            _progress(
                "causal_gate_proxy_input_authentication_complete",
                rows={str(fold): int(data[fold].rows.size) for fold in range(4)},
                patients={
                    str(fold): len(patients_by_fold[fold]) for fold in range(4)
                },
                events={
                    str(fold): len(events_by_fold[fold]) for fold in range(4)
                },
            )

            sample_config = HardNegativeGateSampleConfigV2()
            (
                source_candidate_decisions,
                source_baseline_projection,
                source_baseline_routes,
            ) = _build_source_oof_candidate_decisions_v3(
                store=store,
                data=data,
                events_by_fold=events_by_fold,
            )
            source_noninferiority_floor = max(
                0.0,
                float(source_baseline_projection["event_sensitivity"])
                - StageAProxyGateV2().maximum_sensitivity_drop,
            )
            _progress(
                "causal_confirmation_source_baseline_complete",
                event_sensitivity=source_baseline_projection[
                    "event_sensitivity"
                ],
                false_alarms_per_hour=source_baseline_projection[
                    "false_alarms_per_hour"
                ],
                duty_cycle=source_baseline_projection["duty_cycle"],
                confirmation_sensitivity_floor=source_noninferiority_floor,
            )
            source_raw_probabilities: dict[int, np.ndarray] = {}
            nested_audit: dict[str, object] = {}
            nested_started = time.perf_counter()
            for validation_fold in SOURCE_INNER_FOLDS:
                training_folds = tuple(
                    fold
                    for fold in SOURCE_INNER_FOLDS
                    if fold != validation_fold
                )
                _progress(
                    "causal_gate_nested_source_started",
                    validation_fold=validation_fold,
                    training_folds=list(training_folds),
                )
                outcome = _fit_gate_for_folds_v2(
                    training_folds,
                    data,
                    sample_config=sample_config,
                )
                probabilities, scoring_audit = _score_fold_v2(
                    outcome, data[validation_fold]
                )
                source_raw_probabilities[validation_fold] = probabilities
                nested_audit[str(validation_fold)] = {
                    "validation_fold": validation_fold,
                    "training_folds": list(training_folds),
                    "target_fold_used": False,
                    "scale": asdict(outcome.scale),
                    "model": asdict(outcome.model),
                    "sample_audit": dict(outcome.sample_audit),
                    "fit_seconds": outcome.elapsed_seconds,
                    "scoring": scoring_audit,
                }
                _progress(
                    "causal_gate_nested_source_complete",
                    validation_fold=validation_fold,
                    fit_seconds=outcome.elapsed_seconds,
                    scoring_seconds=(
                        scoring_audit["feature_seconds"]
                        + scoring_audit["inference_seconds"]
                    ),
                )
                del outcome, probabilities
                gc.collect()
            nested_seconds = time.perf_counter() - nested_started

            source_calibrator = fit_platt_scaler_v1(
                tuple(
                    source_raw_probabilities[fold]
                    for fold in SOURCE_INNER_FOLDS
                ),
                tuple(data[fold].labels for fold in SOURCE_INNER_FOLDS),
            )
            source_calibrated_by_fold = {
                fold: apply_platt_scaler_v1(
                    source_raw_probabilities[fold], source_calibrator
                )
                for fold in SOURCE_INNER_FOLDS
            }
            source_confirmation_by_fold = {
                fold: build_confirmation_scores_v2(
                    source_calibrated_by_fold[fold],
                    source_candidate_decisions[fold],
                )
                for fold in SOURCE_INNER_FOLDS
            }
            rows_by_fold = {fold: data[fold].rows for fold in range(4)}
            source_rows, source_probabilities = (
                calibration_runtime._combine_fold_values(
                    SOURCE_INNER_FOLDS,
                    rows_by_fold,
                    source_confirmation_by_fold,
                    value_dtype=np.dtype("<f4"),
                )
            )
            source_events = sorted(
                event
                for fold in SOURCE_INNER_FOLDS
                for event in events_by_fold[fold]
            )
            threshold_grid = probability_quantile_grid_v1(
                source_probabilities,
                quantile_points=THRESHOLD_QUANTILE_POINTS,
            )
            source_metric_grid = calibration_runtime._evaluate_threshold_grid(
                store,
                source_rows,
                source_probabilities,
                source_events,
                threshold_grid,
            )
            source_selection = select_threshold_metric_v1(
                source_metric_grid,
                minimum_event_sensitivity=source_noninferiority_floor,
                maximum_duty_cycle=MAXIMUM_SOURCE_DUTY_CYCLE,
            )
            selected_threshold = float(source_selection["threshold"])
            _progress(
                "causal_gate_source_threshold_frozen",
                threshold=selected_threshold,
                joint_gate_passed=source_selection["joint_gate_passed"],
                event_sensitivity=source_selection["event_sensitivity"],
                false_alarms_per_hour=source_selection[
                    "false_alarms_per_hour"
                ],
                duty_cycle=source_selection["duty_cycle"],
            )
            del (
                source_rows,
                source_probabilities,
                source_raw_probabilities,
                source_calibrated_by_fold,
                source_confirmation_by_fold,
                source_candidate_decisions,
            )
            gc.collect()

            final_outcome = _fit_gate_for_folds_v2(
                SOURCE_INNER_FOLDS,
                data,
                sample_config=sample_config,
            )
            target_raw_probabilities, target_scoring_audit = _score_fold_v2(
                final_outcome, data[TARGET_INNER_FOLD]
            )
            target_probabilities = apply_platt_scaler_v1(
                target_raw_probabilities, source_calibrator
            )

            target_route = cross_result["crossfit"][str(TARGET_INNER_FOLD)]
            baseline_scaler = _platt_from_mapping_v2(target_route["calibrator"])
            baseline_threshold = float(target_route["selection"]["threshold"])
            baseline_convnext = apply_platt_scaler_v1(
                data[TARGET_INNER_FOLD].convnext, baseline_scaler
            )
            baseline_transformer = apply_platt_scaler_v1(
                data[TARGET_INNER_FOLD].transformer, baseline_scaler
            )
            baseline_convnext_decisions = np.asarray(
                baseline_convnext >= baseline_threshold, dtype=np.uint8
            )
            baseline_transformer_decisions = np.asarray(
                baseline_transformer >= baseline_threshold, dtype=np.uint8
            )
            baseline_decisions = np.bitwise_or(
                baseline_convnext_decisions, baseline_transformer_decisions
            )
            baseline_metrics = calibration_runtime._evaluate_operating_point(
                store,
                data[TARGET_INNER_FOLD].rows,
                baseline_decisions,
                true_events=events_by_fold[TARGET_INNER_FOLD],
                alarm_config=calibration_runtime._base_alarm(0.5),
                include_per_patient=False,
            )
            baseline_projection = calibration_runtime._metric_projection(
                baseline_metrics
            )
            baseline_projection.pop("probability", None)
            published_baseline = target_route["target_projection"]
            for key in (
                "event_sensitivity",
                "false_alarms_per_hour",
                "duty_cycle",
            ):
                if not math.isclose(
                    float(baseline_projection[key]),
                    float(published_baseline[key]),
                    rel_tol=0.0,
                    abs_tol=1e-12,
                ):
                    raise ValueError(f"target baseline reproduction mismatch: {key}")

            target_confirmation_scores = build_confirmation_scores_v2(
                target_probabilities, baseline_decisions
            )
            target_metrics = calibration_runtime._evaluate_operating_point(
                store,
                data[TARGET_INNER_FOLD].rows,
                target_confirmation_scores,
                true_events=events_by_fold[TARGET_INNER_FOLD],
                alarm_config=calibration_runtime._base_alarm(selected_threshold),
                include_per_patient=True,
            )
            target_projection = calibration_runtime._metric_projection(target_metrics)
            target_patient_distribution = calibration_runtime._patient_distribution(
                target_metrics
            )
            target_decisions = np.asarray(
                target_confirmation_scores >= selected_threshold, dtype=np.uint8
            )
            if np.any((target_decisions == 1) & (baseline_decisions == 0)):
                raise RuntimeError("confirmation gate created a new baseline alarm")

            negative = data[TARGET_INNER_FOLD].labels == 0
            transformer_only_negative = (
                negative
                & (baseline_convnext_decisions == 0)
                & (baseline_transformer_decisions == 1)
            )
            baseline_transformer_only_count = int(
                np.count_nonzero(transformer_only_negative)
            )
            candidate_transformer_only_count = int(
                np.count_nonzero(
                    transformer_only_negative & (target_decisions == 1)
                )
            )
            montage_metrics = _target_montage_metrics_v2(
                data=data[TARGET_INNER_FOLD],
                montage_by_record_code=montage_by_record_code,
                baseline_decisions=baseline_decisions,
                candidate_decisions=target_decisions,
            )
            tcp_le = next(
                row for row in montage_metrics if row["montage"] == "02_tcp_le"
            )
            stage_a_gate = evaluate_stage_a_proxy_gate_v2(
                baseline_event_sensitivity=float(
                    baseline_projection["event_sensitivity"]
                ),
                candidate_event_sensitivity=float(
                    target_projection["event_sensitivity"]
                ),
                candidate_duty_cycle=float(target_projection["duty_cycle"]),
                baseline_transformer_only_negative_windows=(
                    baseline_transformer_only_count
                ),
                candidate_transformer_only_negative_windows=(
                    candidate_transformer_only_count
                ),
                baseline_tcp_le_negative_fpr=float(
                    tcp_le["baseline_negative_fpr"]
                ),
                candidate_tcp_le_negative_fpr=float(
                    tcp_le["candidate_negative_fpr"]
                ),
                candidate_false_alarms_per_hour=float(
                    target_projection["false_alarms_per_hour"]
                ),
            )

            resource = _resource_gate_v2(monitor.finish())
            monitor_finished = True
            if not resource["hard_passed"]:
                decision = "controlled_reject_causal_gate_resource_gate"
            else:
                decision = str(stage_a_gate["decision"])
            elapsed_seconds = time.perf_counter() - started
            window_attribution = {
                "negative_windows": int(np.count_nonzero(negative)),
                "baseline_positive_negative_windows": int(
                    np.count_nonzero(negative & (baseline_decisions == 1))
                ),
                "candidate_positive_negative_windows": int(
                    np.count_nonzero(negative & (target_decisions == 1))
                ),
                "candidate_new_positive_negative_windows": int(
                    np.count_nonzero(
                        negative
                        & (baseline_decisions == 0)
                        & (target_decisions == 1)
                    )
                ),
                "baseline_transformer_only_negative_windows": (
                    baseline_transformer_only_count
                ),
                "candidate_retained_transformer_only_negative_windows": (
                    candidate_transformer_only_count
                ),
            }
            model_payload = {
                "schema_version": "convnext1d_transformer_causal_confirmation_model_v3",
                "training_folds": list(SOURCE_INNER_FOLDS),
                "target_fold": TARGET_INNER_FOLD,
                "target_fold_used_for_fit": False,
                "scale": asdict(final_outcome.scale),
                "linear_gate": asdict(final_outcome.model),
                "source_oof_calibrator": asdict(source_calibrator),
                "threshold": selected_threshold,
                "confirmation_only": True,
                "candidate_can_create_new_alarms": False,
                "sample_config": asdict(sample_config),
                "sample_audit": dict(final_outcome.sample_audit),
                "promotable": False,
            }
            result = {
                "schema_version": "convnext1d_transformer_causal_confirmation_result_v3",
                "scope": _RUN_CONTRACT["scope"],
                "run_contract": build_dry_run_contract(),
                "source_split": "train",
                "outer_fold": OUTER_FOLD,
                "target_inner_fold": TARGET_INNER_FOLD,
                "source_inner_folds": list(SOURCE_INNER_FOLDS),
                "partition_audit": partition_audit,
                "truth_audit": truth_audit,
                "event_counts_by_fold": {
                    str(fold): len(events_by_fold[fold]) for fold in range(4)
                },
                "source_threshold": {
                    "selection": source_selection,
                    "metric_grid": source_metric_grid,
                    "minimum_event_sensitivity": source_noninferiority_floor,
                    "relative_to_source_baseline_maximum_drop": (
                        StageAProxyGateV2().maximum_sensitivity_drop
                    ),
                    "maximum_duty_cycle": MAXIMUM_SOURCE_DUTY_CYCLE,
                    "target_fold_used": False,
                    "calibrator": asdict(source_calibrator),
                },
                "source_baseline": {
                    "projection": source_baseline_projection,
                    "nested_routes": source_baseline_routes,
                    "target_fold_used": False,
                },
                "nested_source_models": nested_audit,
                "final_gate": model_payload,
                "target": {
                    "rows": int(data[TARGET_INNER_FOLD].rows.size),
                    "events": len(events_by_fold[TARGET_INNER_FOLD]),
                    "threshold": selected_threshold,
                    "metrics": target_metrics,
                    "projection": target_projection,
                    "patient_distribution": target_patient_distribution,
                    "scoring": target_scoring_audit,
                    "confirmation_only": True,
                },
                "baseline_target": {
                    "threshold": baseline_threshold,
                    "projection": baseline_projection,
                    "published_projection_reproduced": True,
                },
                "false_alarm_proxy": {
                    "window_attribution": window_attribution,
                    "montage": montage_metrics,
                    "stage_a_gate": stage_a_gate,
                },
                "parameter_count": {
                    "gate_increment": final_outcome.model.parameter_count,
                    "reused_balanced_branches": 105_122,
                    "reused_branches_plus_gate": (
                        105_122 + final_outcome.model.parameter_count
                    ),
                },
                "resource": resource,
                "runtime": {
                    "nested_source_seconds": nested_seconds,
                    "final_fit_seconds": final_outcome.elapsed_seconds,
                    "target_scoring_seconds": (
                        target_scoring_audit["feature_seconds"]
                        + target_scoring_audit["inference_seconds"]
                    ),
                    "elapsed_seconds": elapsed_seconds,
                    "target_inference_rows_per_second": target_scoring_audit[
                        "inference_rows_per_second"
                    ],
                },
                "provenance": {
                    "fold_artifacts_sha256": {
                        str(fold): dict(authenticated[fold].used_sha256)
                        for fold in range(4)
                    },
                    "crossfit_sha256": dict(cross_sha256),
                    "timeline_schema_sha256": source_contract.TIMELINE_SCHEMA_SHA256,
                    "train_audit_sha256": train_audit_sha256,
                    "train_events_sha256": FROZEN_TRAIN_EVENTS_SHA256,
                    "runner_sha256": _sha256(Path(__file__)),
                    "gate_module_sha256": _sha256(
                        REPO_ROOT
                        / "Seizure_Detection"
                        / "optimized_pipeline"
                        / "convnext1d_transformer_causal_gate_v2.py"
                    ),
                    "authenticated_once_no_redundant_rehash": True,
                },
                "stage_a_passed": bool(
                    stage_a_gate["passed"] and resource["hard_passed"]
                ),
                "waveform_retraining_authorized": bool(
                    stage_a_gate["passed"] and resource["hard_passed"]
                ),
                "model_checkpoints_opened": False,
                "waveforms_opened": False,
                "outer_held_accessed": False,
                "dev_eval_accessed": False,
                "xgboost_accessed": False,
                "tcn_accessed": False,
                "require_guard_present": False,
                "same_fold_posthoc_diagnostic": True,
                "promotable": False,
                "decision": decision,
            }
            comparison = {
                "schema_version": "cnn_transformer_train_only_comparison_v3",
                "scope": result["scope"],
                "source_split": "train",
                "outer_fold": OUTER_FOLD,
                "inner_fold": TARGET_INNER_FOLD,
                "evaluation_partition": (
                    "balanced_oof_inner0_seen_diagnostic_nonpromotable"
                ),
                "model_family": "causal_score_gate_over_convnext1d_transformer",
                "operator": "maximum_fusion_candidate_then_linear_causal_confirmation_v3",
                "threshold": selected_threshold,
                "metrics": target_projection,
                "patient_distribution": target_patient_distribution,
                "baseline": baseline_projection,
                "stage_a_gate": stage_a_gate,
                "parameter_count": result["parameter_count"],
                "resource": resource,
                "xgboost_accessed": False,
                "tcn_accessed": False,
                "outer_held_accessed": False,
                "promotable": False,
                "decision": decision,
            }

            _write_npy(
                staging / "row_indices.i64.npy",
                np.asarray(data[TARGET_INNER_FOLD].rows, dtype="<i8"),
            )
            _write_npy(
                staging / "gate_raw_probabilities.f32.npy",
                np.asarray(target_raw_probabilities, dtype="<f4"),
            )
            _write_npy(
                staging / "gate_calibrated_probabilities.f32.npy",
                np.asarray(target_probabilities, dtype="<f4"),
            )
            _write_npy(
                staging / "confirmation_scores.f32.npy",
                np.asarray(target_confirmation_scores, dtype="<f4"),
            )
            _write_npy(
                staging / "gate_decisions.u8.npy",
                np.asarray(target_decisions, dtype="u1"),
            )
            _write_json(staging / "gate_model.json", model_payload)
            _write_json(staging / "result.json", result)
            _write_json(staging / "comparison_result.json", comparison)
            artifacts = {
                path.name: _sha256(path)
                for path in sorted(staging.iterdir())
                if path.is_file()
            }
            manifest = {
                "schema_version": "convnext1d_transformer_causal_confirmation_artifact_v3",
                "scope": result["scope"],
                "decision": decision,
                "stage_a_passed": result["stage_a_passed"],
                "waveform_retraining_authorized": result[
                    "waveform_retraining_authorized"
                ],
                "promotable": False,
                "artifacts_sha256": artifacts,
                "result_sha256": artifacts["result.json"],
                "comparison_result_sha256": artifacts["comparison_result.json"],
                "gate_model_sha256": artifacts["gate_model.json"],
                "input_fold_manifest_sha256": EXPECTED_FOLD_MANIFEST_SHA256,
                "input_crossfit_manifest_sha256": (
                    EXPECTED_CROSSFIT_MANIFEST_SHA256
                ),
                "resource": resource,
            }
            _write_json(staging / "manifest.json", manifest)
        staging.replace(output)
        _progress(
            "causal_gate_proxy_published",
            output=str(output),
            manifest_sha256=_sha256(output / "manifest.json"),
            decision=result["decision"],
            stage_a_passed=result["stage_a_passed"],
            event_sensitivity=target_projection["event_sensitivity"],
            false_alarms_per_hour=target_projection["false_alarms_per_hour"],
            duty_cycle=target_projection["duty_cycle"],
        )
        return result
    except Exception as error:
        if not monitor_finished and monitor._thread.is_alive():
            resource = _resource_gate_v2(monitor.finish())
            monitor_finished = True
        failed = _publish_failure_v2(
            staging,
            output,
            error=error,
            resource=resource,
            scope=str(_RUN_CONTRACT["scope"]),
        )
        _progress(
            "causal_gate_proxy_failed",
            failure=str(failed),
            error_type=type(error).__name__,
            error=str(error),
        )
        raise
    finally:
        if not monitor_finished:
            monitor.__exit__(None, None, None)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument(
        "--crossfit-root", type=Path, default=DEFAULT_CROSSFIT_ROOT
    )
    parser.add_argument("--dry-run-contract", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.dry_run_contract:
        print(_canonical(build_dry_run_contract()))
        return 0
    if args.smoke:
        run_smoke_v2(
            args.output_dir if args.output_dir is not None else DEFAULT_SMOKE_OUTPUT,
            input_root=args.input_root,
        )
        return 0
    run_v2(
        args.output_dir if args.output_dir is not None else DEFAULT_OUTPUT,
        input_root=args.input_root,
        crossfit_root=args.crossfit_root,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "StageAProxyGateV2",
    "build_dry_run_contract",
    "evaluate_stage_a_proxy_gate_v2",
    "run_smoke_v2",
    "run_v2",
    "validate_gate_partition_v2",
]
