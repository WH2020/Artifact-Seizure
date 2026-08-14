"""Leakage-safe nested OOF upstream generation for TUSZ v16."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import importlib
import numbers
from typing import Callable

import numpy as np

from .calibration import PlattCalibrator
from .burden import notification_reference_metrics
from .continuous_calibration import (
    apply_intercept_calibration,
    continuous_candidate_metrics,
    cross_fitted_continuous_candidates,
    fit_intercept_delta,
    select_continuous_candidate,
)
from .contracts import WindowBatch
from .nested_validation import (
    aggregate_patient_statistics,
    assert_patient_record_isolation,
    patient_cluster_bootstrap,
    poisson_rate_upper_bound,
    row_fold_ids,
    stable_choice,
    wilson_lower_bound,
)
from .tier_evidence import (
    build_kofw_notifications,
    episode_hard_negative_indices,
    select_tier30_inner_candidate,
    tier30_grid,
)


@dataclass(frozen=True)
class NestedV16Config:
    random_state: int = 42
    outer_folds: int = 5
    inner_folds: int = 4
    n_estimators: int = 300
    max_depth: int = 3
    inference_chunk_rows: int = 25000
    minimum_history_seconds: float = 60.0
    reset_ratio: float = 0.8
    cooldown_seconds: float = 300.0
    match_tolerance_seconds: float = 10.0


@dataclass(frozen=True)
class ModelFactories:
    fit_v11_oof: Callable
    fit_v11_final: Callable
    score_v11: Callable
    make_calibrator: Callable
    fit_continuous: Callable
    fit_tier: Callable


@dataclass(frozen=True)
class NestedUpstreamResult:
    outer_fold: int
    outer_train_source_indices: np.ndarray
    outer_held_source_indices: np.ndarray
    inner_oof_raw_probability: np.ndarray
    inner_oof_calibrated_probability: np.ndarray
    outer_raw_probability: np.ndarray
    outer_calibrated_probability: np.ndarray
    outer_held_patients: list[str]
    outer_scored_patients: list[str]
    fit_audits: list[dict]
    score_count: np.ndarray


@dataclass(frozen=True)
class OuterFoldResult:
    outer_fold: int
    outer_source_indices: np.ndarray
    outer_patient_ids: np.ndarray
    outer_record_ids: np.ndarray
    outer_starts_seconds: np.ndarray
    continuous_prediction: np.ndarray
    tier10_probability: np.ndarray
    tier30_probability: np.ndarray
    tier90_probability: np.ndarray
    continuous_selection: dict | None
    tier30_selection: dict | None
    selection_source: str
    selection_patients: list[str]
    outer_held_patients: list[str]
    outer_score_count: np.ndarray
    per_patient_metrics: list[dict]
    fit_audits: list[dict]


@dataclass(frozen=True)
class _V11ModelWithProvenance:
    model: object
    fit_indices: np.ndarray
    sample_weight: np.ndarray
    sampling: dict


def _validated_provenance_indices(values, total_rows, context):
    values = np.asarray(values)
    if (
        values.ndim != 1
        or values.size == 0
        or not np.issubdtype(values.dtype, np.integer)
    ):
        raise ValueError(f"{context} must be a non-empty integer vector")
    values = values.astype(np.int64, copy=False)
    if np.any(values < 0) or np.any(values >= total_rows):
        raise ValueError(f"{context} are outside the input batch")
    if np.unique(values).size != values.size:
        raise ValueError(f"{context} must be unique")
    return values


def _label_counts(labels, indices):
    selected = np.asarray(labels)[indices]
    return {
        "0": int(np.sum(selected == 0)),
        "1": int(np.sum(selected == 1)),
        "ignored": int(np.sum(selected < 0)),
    }


def _v11_module():
    try:
        return importlib.import_module("train_tusz_oof_hard_negatives")
    except ModuleNotFoundError:
        return importlib.import_module(
            "Seizure_Detection.train_tusz_oof_hard_negatives"
        )


def fit_v11_oof_adapter(batch, labels, fold_ids, config):
    """Delegate inner OOF generation to the existing v11 implementation."""

    v11 = _v11_module()
    labels = np.asarray(labels)
    fold_ids = np.asarray(fold_ids)
    probability, summaries = v11.fit_patient_oof_probabilities(
        batch,
        labels,
        fold_ids,
        hard_negative_indices=(),
        hard_negative_weight=1.0,
        positive_weight_multiplier=v11.POSITIVE_WEIGHT_MULTIPLIER,
        maximum_rows_per_patient=500,
        minimum_positive_rows_per_patient=100,
        inference_chunk_rows=config.inference_chunk_rows,
        n_estimators=config.n_estimators,
        random_state=config.random_state,
    )
    if not isinstance(summaries, list):
        raise ValueError("v11 OOF adapter requires a list of fold summaries")
    by_fold = {
        int(summary["fold"]): summary
        for summary in summaries
        if isinstance(summary, dict) and "fold" in summary
    }
    observed_folds = sorted(int(value) for value in np.unique(fold_ids))
    if len(by_fold) != len(summaries) or set(by_fold) != set(observed_folds):
        raise ValueError("v11 OOF adapter summaries must cover each fold exactly once")
    enriched = []
    all_patients = set(batch.patient_ids)
    for fold in observed_folds:
        scored_indices = np.flatnonzero(fold_ids == fold).astype(np.int64)
        scored_patients = set(batch.patient_ids[scored_indices])
        candidate_training_patients = all_patients - scored_patients
        selected, weights, sampling = v11._selection_with_hard_negatives(
            labels,
            batch.patient_ids,
            candidate_training_patients,
            (),
            1.0,
            v11.POSITIVE_WEIGHT_MULTIPLIER,
            500,
            100,
            config.random_state + fold,
        )
        selected = _validated_provenance_indices(
            selected, batch.size, f"v11 OOF fold {fold} fit indices"
        )
        if np.any(fold_ids[selected] == fold):
            raise ValueError(f"v11 OOF fold {fold} fit indices include scored rows")
        if not np.isin(labels[selected], [0, 1]).all():
            raise ValueError(f"v11 OOF fold {fold} fit indices include ignored labels")
        actual_training_patients = set(batch.patient_ids[selected])
        if not actual_training_patients <= candidate_training_patients:
            raise ValueError(f"v11 OOF fold {fold} fit patients are outside training")
        weights = np.asarray(weights, dtype=float)
        if (
            weights.shape != selected.shape
            or not np.isfinite(weights).all()
            or np.any(weights < 0.0)
        ):
            raise ValueError(f"v11 OOF fold {fold} sample weights are invalid")
        if not isinstance(sampling, dict):
            raise ValueError(f"v11 OOF fold {fold} sampling metadata is invalid")
        enriched.append(
            {
                **by_fold[fold],
                "fold": fold,
                "candidate_training_patients": sorted(candidate_training_patients),
                "training_patients": sorted(actual_training_patients),
                "scored_patients": sorted(scored_patients),
                "fit_indices": selected.tolist(),
                "scored_indices": scored_indices.tolist(),
                "fit_label_counts": _label_counts(labels, selected),
                "scored_label_counts": _label_counts(labels, scored_indices),
                "sampling": sampling,
                "provenance": "v11_selection_with_hard_negatives",
            }
        )
    return probability, enriched


def fit_v11_final_adapter(batch, labels, config):
    """Delegate an outer-train-only final v11 fit to the existing primitive."""

    v11 = _v11_module()
    result = v11._fit_full_model(
        batch,
        labels,
        hard_negative_indices=(),
        hard_negative_weight=1.0,
        positive_weight_multiplier=v11.POSITIVE_WEIGHT_MULTIPLIER,
        maximum_rows_per_patient=500,
        minimum_positive_rows_per_patient=100,
        n_estimators=config.n_estimators,
        random_state=config.random_state,
    )
    if not isinstance(result, tuple) or len(result) != 4 or result[0] is None:
        raise ValueError("v11 final fit must return model, indices, weights, sampling")
    model, selected, weights, sampling = result
    selected = _validated_provenance_indices(
        selected, batch.size, "v11 final fit indices"
    )
    labels = np.asarray(labels)
    if not np.isin(labels[selected], [0, 1]).all():
        raise ValueError("v11 final fit indices include ignored labels")
    weights = np.asarray(weights, dtype=float)
    if (
        weights.shape != selected.shape
        or not np.isfinite(weights).all()
        or np.any(weights < 0.0)
    ):
        raise ValueError("v11 final sample weights are invalid")
    if not isinstance(sampling, dict):
        raise ValueError("v11 final sampling metadata must be a dictionary")
    return _V11ModelWithProvenance(
        model=model,
        fit_indices=selected,
        sample_weight=weights,
        sampling=sampling,
    )


def score_v11_adapter(model, batch, config):
    """Score all supplied rows through the existing 460-D timeline adapter."""

    v11 = _v11_module()
    source_indices = np.arange(batch.size, dtype=np.int64)
    history = v11.prepare_causal_history(batch)
    fitted_model = model.model if isinstance(model, _V11ModelWithProvenance) else model
    return v11.score_timeline_indices(
        fitted_model,
        batch,
        source_indices,
        history,
        config.inference_chunk_rows,
    )


def make_platt_calibrator():
    """Return the existing dependency-free Platt implementation."""

    return PlattCalibrator()


def _aligned_vectors(raw_probability, labels, fold_ids):
    raw_probability = np.asarray(raw_probability, dtype=float)
    labels = np.asarray(labels)
    fold_ids = np.asarray(fold_ids)
    if (
        raw_probability.ndim != 1
        or labels.ndim != 1
        or fold_ids.ndim != 1
        or labels.shape != raw_probability.shape
        or fold_ids.shape != raw_probability.shape
        or raw_probability.size == 0
    ):
        raise ValueError("probabilities, labels, and fold IDs must be aligned vectors")
    if not np.isfinite(raw_probability).all() or np.any(
        (raw_probability < 0.0) | (raw_probability > 1.0)
    ):
        raise ValueError("raw probabilities must be finite and in [0, 1]")
    if not np.isin(labels, [-1, 0, 1]).all():
        raise ValueError("labels must contain only -1, 0, and 1")
    if not np.issubdtype(fold_ids.dtype, np.integer) or np.any(fold_ids < 0):
        raise ValueError("fold IDs must be non-negative integers")
    observed = np.unique(fold_ids).astype(int)
    if observed.size < 2 or not np.array_equal(observed, np.arange(observed.size)):
        raise ValueError("fold IDs must be contiguous from zero with at least two folds")
    return raw_probability, labels.astype(np.int8, copy=False), fold_ids.astype(
        np.int64, copy=False
    )


def _calibrator_parameters(calibrator):
    if hasattr(calibrator, "to_dict"):
        parameters = calibrator.to_dict()
    else:
        parameters = dict(vars(calibrator))
    if not isinstance(parameters, dict):
        raise ValueError("calibrator parameters must be a dictionary")
    return parameters


def cross_fitted_platt(
    raw_probability, labels, fold_ids, calibrator_factory, *, patient_ids=None
):
    """Calibrate each fold using only raw OOF rows from the other folds."""

    raw_probability, labels, fold_ids = _aligned_vectors(
        raw_probability, labels, fold_ids
    )
    patients = None
    if patient_ids is not None:
        patients = np.asarray(patient_ids).astype(str)
        if patients.ndim != 1 or patients.shape != raw_probability.shape:
            raise ValueError("patient IDs must align with probabilities")

    calibrated = np.full(raw_probability.shape, np.nan, dtype=np.float32)
    audit = []
    for fold in np.unique(fold_ids):
        scored_indices = np.flatnonzero(fold_ids == fold)
        fit_indices = np.flatnonzero((fold_ids != fold) & (labels >= 0))
        ignored_fit_indices = np.flatnonzero((fold_ids != fold) & (labels < 0))
        if fit_indices.size == 0 or scored_indices.size == 0:
            raise ValueError(f"calibration fold {int(fold)} has an empty fit or score set")
        overlap = np.intersect1d(fit_indices, scored_indices)
        if overlap.size:
            raise ValueError(f"calibration fold {int(fold)} has overlapping rows")
        fit_patients = []
        scored_patients = []
        if patients is not None:
            fit_patients = sorted(set(patients[fit_indices]))
            scored_patients = sorted(set(patients[scored_indices]))
            patient_overlap = sorted(set(fit_patients) & set(scored_patients))
            if patient_overlap:
                raise ValueError(
                    f"calibration fold {int(fold)} has patient overlap: "
                    f"{patient_overlap}"
                )

        calibrator = calibrator_factory()
        fitted = calibrator.fit(raw_probability[fit_indices], labels[fit_indices])
        if fitted is not None:
            calibrator = fitted
        transformed = np.asarray(
            calibrator.transform(raw_probability[scored_indices]), dtype=float
        )
        if transformed.shape != (scored_indices.size,):
            raise ValueError("calibrator output must be a vector aligned with scored rows")
        if not np.isfinite(transformed).all() or np.any(
            (transformed < 0.0) | (transformed > 1.0)
        ):
            raise ValueError("calibrated probabilities must be finite and in [0, 1]")
        calibrated[scored_indices] = transformed
        audit.append(
            {
                "fold": int(fold),
                "fit_indices": fit_indices.tolist(),
                "ignored_fit_indices": ignored_fit_indices.tolist(),
                "scored_indices": scored_indices.tolist(),
                "fit_patients": fit_patients,
                "scored_patients": scored_patients,
                "fit_label_counts": {
                    "0": int(np.sum(labels[fit_indices] == 0)),
                    "1": int(np.sum(labels[fit_indices] == 1)),
                    "ignored": int(np.sum(labels[fit_indices] < 0)),
                },
                "scored_label_counts": {
                    "0": int(np.sum(labels[scored_indices] == 0)),
                    "1": int(np.sum(labels[scored_indices] == 1)),
                    "ignored": int(np.sum(labels[scored_indices] < 0)),
                },
                "calibrator_parameters": _calibrator_parameters(calibrator),
                "overlap_indices": overlap.tolist(),
            }
        )
    if not np.isfinite(calibrated).all():
        raise ValueError("every row must receive one calibrated probability")
    return calibrated, audit


def _validated_probability_vector(values, expected_rows, context):
    values = np.asarray(values, dtype=float)
    if values.shape != (expected_rows,):
        raise ValueError(f"{context} must contain exactly {expected_rows} rows")
    if not np.isfinite(values).all() or np.any(
        (values < 0.0) | (values > 1.0)
    ):
        raise ValueError(f"{context} must be finite and in [0, 1]")
    return values.astype(np.float32, copy=False)


def _validated_outer_context(batch, labels, manifest, outer_fold, config):
    if not isinstance(batch, WindowBatch) or batch.size == 0:
        raise ValueError("batch must be a non-empty WindowBatch")
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.shape != (batch.size,):
        raise ValueError("labels must align with the batch")
    if not np.isin(labels, [-1, 0, 1]).all():
        raise ValueError("labels must contain only -1, 0, and 1")
    if not isinstance(config, NestedV16Config):
        raise ValueError("config must be NestedV16Config")
    if not isinstance(manifest, dict):
        raise ValueError("fold manifest must be a dictionary")
    required = {
        "outer_folds_count",
        "inner_folds_count",
        "outer_assignment",
        "outer_folds",
    }
    if required - set(manifest):
        raise ValueError("fold manifest is missing required fields")
    if (
        manifest["outer_folds_count"] != config.outer_folds
        or manifest["inner_folds_count"] != config.inner_folds
    ):
        raise ValueError("fold manifest fold counts do not match config")
    if isinstance(outer_fold, bool) or not isinstance(
        outer_fold, (int, np.integer)
    ):
        raise ValueError("outer fold must be an integer")
    outer_fold = int(outer_fold)
    if outer_fold < 0 or outer_fold >= config.outer_folds:
        raise ValueError("outer fold is outside the configured range")

    batch_patients = set(batch.patient_ids)
    outer_assignment = manifest["outer_assignment"]
    if not isinstance(outer_assignment, dict) or set(outer_assignment) != batch_patients:
        raise ValueError("fold manifest patient set does not match batch patients")
    if set(outer_assignment.values()) != set(range(config.outer_folds)):
        raise ValueError("fold manifest outer fold IDs must be contiguous")
    outer_entries = manifest["outer_folds"]
    if not isinstance(outer_entries, list) or len(outer_entries) != config.outer_folds:
        raise ValueError("fold manifest outer folds are incomplete")
    entries_by_fold = {
        entry.get("fold"): entry for entry in outer_entries if isinstance(entry, dict)
    }
    if set(entries_by_fold) != set(range(config.outer_folds)):
        raise ValueError("fold manifest outer fold entries are incomplete")
    outer = entries_by_fold[outer_fold]
    held_patients = set(outer.get("held_out_patients", []))
    training_patients = set(outer.get("training_patients", []))
    expected_held = {
        patient for patient, fold in outer_assignment.items() if fold == outer_fold
    }
    if (
        not held_patients
        or not training_patients
        or held_patients != expected_held
        or training_patients != batch_patients - expected_held
    ):
        raise ValueError("fold manifest outer patient provenance is inconsistent")

    inner_assignment = outer.get("inner_assignment")
    if not isinstance(inner_assignment, dict) or set(inner_assignment) != training_patients:
        raise ValueError("fold manifest inner patients must equal outer training patients")
    if set(inner_assignment.values()) != set(range(config.inner_folds)):
        raise ValueError("fold manifest inner fold IDs must be contiguous")

    train_mask = np.isin(batch.patient_ids, sorted(training_patients))
    held_mask = np.isin(batch.patient_ids, sorted(held_patients))
    if np.any(train_mask & held_mask) or not np.all(train_mask | held_mask):
        raise ValueError("fold manifest does not partition every batch row")
    train_indices = np.flatnonzero(train_mask).astype(np.int64)
    held_indices = np.flatnonzero(held_mask).astype(np.int64)
    assert_patient_record_isolation(
        training_patients,
        held_patients,
        set(batch.record_ids[train_indices]),
        set(batch.record_ids[held_indices]),
        f"outer-{outer_fold}",
    )
    return (
        labels.astype(np.int8, copy=False),
        outer,
        sorted(training_patients),
        sorted(held_patients),
        train_indices,
        held_indices,
    )


def _validated_v11_oof_audits(
    audits,
    patient_ids,
    record_ids,
    labels,
    fold_ids,
    source_indices,
    held_patients,
):
    if not isinstance(audits, list) or not audits:
        raise ValueError("v11 OOF fit audit must be a non-empty list")
    expected_folds = set(int(value) for value in np.unique(fold_ids))
    by_fold = {}
    for audit in audits:
        if not isinstance(audit, dict) or "fold" not in audit:
            raise ValueError("v11 OOF fit audit entries require a fold")
        fold = int(audit["fold"])
        if fold in by_fold:
            raise ValueError("v11 OOF fit audit contains duplicate folds")
        by_fold[fold] = audit
    if set(by_fold) != expected_folds:
        raise ValueError("v11 OOF fit audit does not cover every inner fold")

    patient_ids = np.asarray(patient_ids).astype(str)
    record_ids = np.asarray(record_ids).astype(str)
    labels = np.asarray(labels)
    source_indices = np.asarray(source_indices, dtype=np.int64)
    all_patients = set(patient_ids)
    output = []
    for fold in sorted(expected_folds):
        expected_scored_indices = np.flatnonzero(fold_ids == fold).astype(np.int64)
        candidate_fit_indices = np.flatnonzero(fold_ids != fold).astype(np.int64)
        expected_scored = set(patient_ids[expected_scored_indices])
        candidate_training = all_patients - expected_scored
        audit = by_fold[fold]
        has_fit_metadata = "fit_indices" in audit
        has_scored_metadata = "scored_indices" in audit
        if has_fit_metadata != has_scored_metadata:
            raise ValueError(
                f"v11 OOF fold {fold} fit and scored indices must be provided together"
            )
        if has_fit_metadata:
            fit_indices = _validated_provenance_indices(
                audit["fit_indices"],
                patient_ids.size,
                f"v11 OOF fold {fold} fit indices",
            )
            scored_indices = _validated_provenance_indices(
                audit["scored_indices"],
                patient_ids.size,
                f"v11 OOF fold {fold} scored indices",
            )
            if not np.array_equal(scored_indices, expected_scored_indices):
                raise ValueError(
                    f"v11 OOF fold {fold} scored indices do not match the held fold"
                )
            if np.any(fold_ids[fit_indices] == fold):
                raise ValueError(
                    f"v11 OOF fold {fold} fit indices include scored-fold rows"
                )
            if not np.isin(labels[fit_indices], [0, 1]).all():
                raise ValueError(
                    f"v11 OOF fold {fold} fit indices include ignored labels"
                )
        else:
            fit_indices = candidate_fit_indices
            scored_indices = expected_scored_indices
        if np.intersect1d(fit_indices, scored_indices).size:
            raise ValueError(f"v11 OOF fold {fold} fit and scored indices overlap")
        actual_training = set(patient_ids[fit_indices])
        actual_scored = set(patient_ids[scored_indices])
        if not actual_training or not actual_scored:
            raise ValueError(f"v11 OOF fold {fold} has an empty fit or score set")
        if not actual_training <= candidate_training or actual_scored != expected_scored:
            raise ValueError(f"v11 OOF fold {fold} metadata patients cross folds")
        reported_training = set(
            str(value) for value in audit.get("training_patients", [])
        )
        reported_scored = set(
            str(value) for value in audit.get("scored_patients", [])
        )
        if reported_training != actual_training or reported_scored != actual_scored:
            raise ValueError(f"v11 OOF fold {fold} audit patient set mismatch")
        reported_candidates = audit.get("candidate_training_patients")
        if reported_candidates is not None and set(reported_candidates) != candidate_training:
            raise ValueError(f"v11 OOF fold {fold} candidate patient set mismatch")
        if actual_training & actual_scored or actual_training & set(held_patients):
            raise ValueError(f"v11 OOF fold {fold} audit has patient overlap")
        fit_label_counts = _label_counts(labels, fit_indices)
        scored_label_counts = _label_counts(labels, scored_indices)
        if (
            "fit_label_counts" in audit
            and audit["fit_label_counts"] != fit_label_counts
        ):
            raise ValueError(f"v11 OOF fold {fold} fit label counts are inconsistent")
        if (
            "scored_label_counts" in audit
            and audit["scored_label_counts"] != scored_label_counts
        ):
            raise ValueError(
                f"v11 OOF fold {fold} scored label counts are inconsistent"
            )
        output.append(
            {
                **audit,
                "component": "v11_inner_oof",
                "fold": fold,
                "candidate_training_patients": sorted(candidate_training),
                "training_patients": sorted(actual_training),
                "scored_patients": sorted(actual_scored),
                "fit_indices": fit_indices.tolist(),
                "scored_indices": scored_indices.tolist(),
                "candidate_fit_source_indices": source_indices[
                    candidate_fit_indices
                ].tolist(),
                "fit_source_indices": source_indices[fit_indices].tolist(),
                "scored_source_indices": source_indices[scored_indices].tolist(),
                "training_records": sorted(set(record_ids[fit_indices])),
                "scored_records": sorted(set(record_ids[scored_indices])),
                "fit_label_counts": fit_label_counts,
                "scored_label_counts": scored_label_counts,
                "overlap_indices": [],
            }
        )
    return output


def build_outer_upstream(
    batch, labels, manifest, outer_fold, config, factories
) -> NestedUpstreamResult:
    """Build leakage-safe v11 raw/calibrated features for one outer fold."""

    if not isinstance(factories, ModelFactories):
        raise ValueError("factories must be explicitly provided as ModelFactories")
    (
        labels,
        outer,
        training_patients,
        held_patients,
        train_indices,
        held_indices,
    ) = _validated_outer_context(
        batch, labels, manifest, outer_fold, config
    )
    outer_fold = int(outer_fold)
    train_batch = batch.subset(train_indices)
    held_batch = batch.subset(held_indices)
    train_labels = labels[train_indices]
    inner_fold_ids = row_fold_ids(
        train_batch.patient_ids, outer["inner_assignment"]
    )
    for inner_fold in range(config.inner_folds):
        scored_mask = inner_fold_ids == inner_fold
        fit_mask = ~scored_mask
        assert_patient_record_isolation(
            set(train_batch.patient_ids[fit_mask]),
            set(train_batch.patient_ids[scored_mask]),
            set(train_batch.record_ids[fit_mask]),
            set(train_batch.record_ids[scored_mask]),
            f"outer-{outer_fold} inner-{inner_fold}",
        )

    inner_raw, v11_audits = factories.fit_v11_oof(
        train_batch, train_labels, inner_fold_ids, config
    )
    inner_raw = _validated_probability_vector(
        inner_raw, train_batch.size, "inner v11 OOF probabilities"
    )
    fit_audits = _validated_v11_oof_audits(
        v11_audits,
        train_batch.patient_ids,
        train_batch.record_ids,
        train_labels,
        inner_fold_ids,
        train_indices,
        held_patients,
    )
    inner_calibrated, platt_audits = cross_fitted_platt(
        inner_raw,
        train_labels,
        inner_fold_ids,
        factories.make_calibrator,
        patient_ids=train_batch.patient_ids,
    )
    for audit in platt_audits:
        fit_audits.append(
            {
                **audit,
                "component": "platt_inner_cross_fitted",
                "training_patients": list(audit["fit_patients"]),
                "scored_patients": list(audit["scored_patients"]),
                "fit_source_indices": train_indices[audit["fit_indices"]].tolist(),
                "scored_source_indices": train_indices[
                    audit["scored_indices"]
                ].tolist(),
            }
        )

    final_v11 = factories.fit_v11_final(train_batch, train_labels, config)
    if isinstance(final_v11, _V11ModelWithProvenance):
        final_fit_indices = _validated_provenance_indices(
            final_v11.fit_indices,
            train_batch.size,
            "v11 outer-final fit indices",
        )
        if not np.isin(train_labels[final_fit_indices], [0, 1]).all():
            raise ValueError("v11 outer-final fit indices include ignored labels")
        final_sampling = final_v11.sampling
        final_provenance = "v11_full_model_selected_indices"
    else:
        final_fit_indices = np.arange(train_batch.size, dtype=np.int64)
        final_sampling = None
        final_provenance = "factory_full_input"
    final_training_patients = sorted(
        set(train_batch.patient_ids[final_fit_indices])
    )
    fit_audits.append(
        {
            "component": "v11_outer_final",
            "fold": outer_fold,
            "candidate_training_patients": training_patients,
            "training_patients": final_training_patients,
            "scored_patients": held_patients,
            "candidate_fit_source_indices": train_indices.tolist(),
            "fit_source_indices": train_indices[final_fit_indices].tolist(),
            "scored_source_indices": held_indices.tolist(),
            "training_records": sorted(
                set(train_batch.record_ids[final_fit_indices])
            ),
            "scored_records": sorted(set(held_batch.record_ids)),
            "fit_label_counts": _label_counts(train_labels, final_fit_indices),
            "scored_label_counts": _label_counts(labels, held_indices),
            "sampling": final_sampling,
            "provenance": final_provenance,
        }
    )
    outer_raw = _validated_probability_vector(
        factories.score_v11(final_v11, held_batch, config),
        held_batch.size,
        "outer-held v11 probabilities",
    )

    final_calibrator = factories.make_calibrator()
    calibration_indices = np.flatnonzero(train_labels >= 0)
    if calibration_indices.size == 0:
        raise ValueError("outer calibrator fit set must not be empty")
    fitted = final_calibrator.fit(
        inner_raw[calibration_indices], train_labels[calibration_indices]
    )
    if fitted is not None:
        final_calibrator = fitted
    calibration_training_patients = sorted(
        set(train_batch.patient_ids[calibration_indices])
    )
    outer_calibrated = _validated_probability_vector(
        final_calibrator.transform(outer_raw),
        held_batch.size,
        "outer-held calibrated probabilities",
    )
    fit_audits.append(
        {
            "component": "platt_outer_final",
            "fold": outer_fold,
            "candidate_training_patients": training_patients,
            "training_patients": calibration_training_patients,
            "scored_patients": held_patients,
            "candidate_source_indices": train_indices.tolist(),
            "fit_source_indices": train_indices[calibration_indices].tolist(),
            "calibration_fit_source_indices": train_indices[
                calibration_indices
            ].tolist(),
            "scored_source_indices": held_indices.tolist(),
            "fit_label_counts": {
                "0": int(np.sum(train_labels == 0)),
                "1": int(np.sum(train_labels == 1)),
            },
            "calibrator_parameters": _calibrator_parameters(final_calibrator),
        }
    )

    scored_patients = sorted(set(held_batch.patient_ids))
    if scored_patients != held_patients:
        raise ValueError("outer scored patients do not match the fold manifest")
    return NestedUpstreamResult(
        outer_fold=outer_fold,
        outer_train_source_indices=train_indices,
        outer_held_source_indices=held_indices,
        inner_oof_raw_probability=inner_raw,
        inner_oof_calibrated_probability=inner_calibrated,
        outer_raw_probability=outer_raw,
        outer_calibrated_probability=outer_calibrated,
        outer_held_patients=held_patients,
        outer_scored_patients=scored_patients,
        fit_audits=fit_audits,
        score_count=np.ones(held_indices.size, dtype=np.int8),
    )


def combine_outer_identity(source_indices_by_fold, total_rows):
    """Verify and restore original row order after outer-held scoring."""

    if isinstance(total_rows, bool) or not isinstance(total_rows, (int, np.integer)):
        raise ValueError("total rows must be a positive integer")
    total_rows = int(total_rows)
    if total_rows < 1:
        raise ValueError("total rows must be a positive integer")
    if not isinstance(source_indices_by_fold, list) or not source_indices_by_fold:
        raise ValueError("outer source indices must be a non-empty list")
    score_count = np.zeros(total_rows, dtype=np.int16)
    outer_fold = np.full(total_rows, -1, dtype=np.int16)
    for fold, values in enumerate(source_indices_by_fold):
        values = np.asarray(values)
        if values.ndim != 1 or values.size == 0:
            raise ValueError(f"outer fold {fold} scored indices must be non-empty")
        if not np.issubdtype(values.dtype, np.integer):
            raise ValueError("outer source indices must be integers")
        values = values.astype(np.int64, copy=False)
        if np.any(values < 0) or np.any(values >= total_rows):
            raise ValueError("outer source indices are outside the batch")
        np.add.at(score_count, values, 1)
        outer_fold[values] = fold
    if not np.all(score_count == 1):
        missing = np.flatnonzero(score_count == 0).tolist()
        duplicate = np.flatnonzero(score_count > 1).tolist()
        raise ValueError(
            "every row must be outer-scored exactly once; "
            f"missing={missing}, duplicate={duplicate}"
        )
    return {
        "source_indices": np.arange(total_rows, dtype=np.int64),
        "outer_fold": outer_fold,
        "score_count": score_count.astype(np.int8),
    }


def combine_outer_upstream_results(results, total_rows):
    """Combine outer-held probabilities in original source-row order."""

    if not isinstance(results, list) or not results:
        raise ValueError("outer upstream results must be a non-empty list")
    if isinstance(total_rows, bool) or not isinstance(total_rows, (int, np.integer)):
        raise ValueError("total rows must be a positive integer")
    total_rows = int(total_rows)
    if total_rows < 1:
        raise ValueError("total rows must be a positive integer")
    if any(not isinstance(result, NestedUpstreamResult) for result in results):
        raise ValueError("every outer result must be NestedUpstreamResult")
    folds = [result.outer_fold for result in results]
    if any(
        isinstance(fold, bool) or not isinstance(fold, (int, np.integer))
        for fold in folds
    ):
        raise ValueError("outer result fold IDs must be integers")
    if set(int(fold) for fold in folds) != set(range(len(results))):
        raise ValueError("outer result fold IDs must be unique and contiguous")

    source_indices = np.arange(total_rows, dtype=np.int64)
    score_count = np.zeros(total_rows, dtype=np.int16)
    outer_fold = np.full(total_rows, -1, dtype=np.int16)
    outer_raw = np.full(total_rows, np.nan, dtype=np.float32)
    outer_calibrated = np.full(total_rows, np.nan, dtype=np.float32)
    fit_audits = {}
    held_patients = {}
    observed_held_patients = set()
    for result in sorted(results, key=lambda item: item.outer_fold):
        fold = int(result.outer_fold)
        held = np.asarray(result.outer_held_source_indices)
        train = np.asarray(result.outer_train_source_indices)
        if (
            held.ndim != 1
            or train.ndim != 1
            or held.size == 0
            or train.size == 0
            or not np.issubdtype(held.dtype, np.integer)
            or not np.issubdtype(train.dtype, np.integer)
        ):
            raise ValueError(f"outer fold {fold} source indices are invalid or empty")
        held = held.astype(np.int64, copy=False)
        train = train.astype(np.int64, copy=False)
        if (
            np.any(held < 0)
            or np.any(held >= total_rows)
            or np.any(train < 0)
            or np.any(train >= total_rows)
        ):
            raise ValueError(f"outer fold {fold} source indices are outside the batch")
        if (
            np.intersect1d(train, held).size
            or np.unique(np.concatenate((train, held))).size != total_rows
        ):
            raise ValueError(f"outer fold {fold} does not partition all source rows")
        local_count = np.asarray(result.score_count)
        if local_count.shape != held.shape or not np.all(local_count == 1):
            raise ValueError(f"outer fold {fold} score count must be exactly one")
        raw = _validated_probability_vector(
            result.outer_raw_probability,
            held.size,
            f"outer fold {fold} raw probabilities",
        )
        calibrated = _validated_probability_vector(
            result.outer_calibrated_probability,
            held.size,
            f"outer fold {fold} calibrated probabilities",
        )
        if (
            not result.outer_held_patients
            or sorted(set(result.outer_held_patients))
            != sorted(set(result.outer_scored_patients))
        ):
            raise ValueError(f"outer fold {fold} scored patient audit is incomplete")
        current_held_patients = set(result.outer_held_patients)
        if any(
            not isinstance(patient, str) or not patient
            for patient in current_held_patients
        ):
            raise ValueError(f"outer fold {fold} held patient IDs are invalid")
        patient_overlap = sorted(observed_held_patients & current_held_patients)
        if patient_overlap:
            raise ValueError(
                f"outer fold {fold} held patient overlap: {patient_overlap}"
            )
        observed_held_patients.update(current_held_patients)
        np.add.at(score_count, held, 1)
        outer_fold[held] = fold
        outer_raw[held] = raw
        outer_calibrated[held] = calibrated
        fit_audits[fold] = result.fit_audits
        held_patients[fold] = list(result.outer_held_patients)
    if not np.all(score_count == 1):
        missing = np.flatnonzero(score_count == 0).tolist()
        duplicate = np.flatnonzero(score_count > 1).tolist()
        raise ValueError(
            "every row must be outer-scored exactly once; "
            f"missing={missing}, duplicate={duplicate}"
        )
    if not np.isfinite(outer_raw).all() or not np.isfinite(outer_calibrated).all():
        raise ValueError("combined outer probabilities must be finite")
    return {
        "source_indices": source_indices,
        "outer_fold": outer_fold,
        "outer_raw_probability": outer_raw,
        "outer_calibrated_probability": outer_calibrated,
        "score_count": score_count.astype(np.int8),
        "outer_held_patients": held_patients,
        "fit_audits": fit_audits,
    }


def _direct_burden_module():
    try:
        return importlib.import_module("train_tusz_direct_burden_regression")
    except ModuleNotFoundError:
        return importlib.import_module(
            "Seizure_Detection.train_tusz_direct_burden_regression"
        )


def _tier_heads_module():
    try:
        return importlib.import_module("train_tusz_tiered_burden_heads")
    except ModuleNotFoundError:
        return importlib.import_module(
            "Seizure_Detection.train_tusz_tiered_burden_heads"
        )


def _tier_persistence_module():
    try:
        return importlib.import_module("train_tusz_tiered_burden_persistence")
    except ModuleNotFoundError:
        return importlib.import_module(
            "Seizure_Detection.train_tusz_tiered_burden_persistence"
        )


def _validated_feature_matrix(features, rows, context):
    values = np.asarray(features, dtype=np.float32)
    if values.ndim != 2 or values.shape != (rows, 13):
        raise ValueError(f"{context} must have shape ({rows}, 13)")
    if not np.isfinite(values).all():
        raise ValueError(f"{context} must be finite")
    return values


def _predict_continuous_model(model, features):
    if model is None or not hasattr(model, "predict"):
        raise ValueError("continuous factory must return a fitted prediction model")
    values = np.asarray(model.predict(features), dtype=float)
    if values.shape != (features.shape[0],) or not np.isfinite(values).all():
        raise ValueError("continuous model predictions must be a finite aligned vector")
    return np.clip(values, 0.0, 1.0).astype(np.float32)


def _predict_tier_models(models, features):
    if not isinstance(models, dict) or set(models) != {"tier10", "tier30", "tier90"}:
        raise ValueError("tier factory must return tier10, tier30, and tier90 models")
    columns = []
    for name in ("tier10", "tier30", "tier90"):
        model = models[name]
        if model is None or not hasattr(model, "predict_proba"):
            raise ValueError(f"{name} factory result must provide predict_proba")
        predicted = np.asarray(model.predict_proba(features), dtype=float)
        if predicted.shape != (features.shape[0], 2) or not np.isfinite(predicted).all():
            raise ValueError(f"{name} model probabilities are invalid")
        columns.append(np.clip(predicted[:, 1], 0.0, 1.0))
    return np.column_stack(columns).astype(np.float32)


def _baseline_sample_indices(target, patient_ids, level, random_state):
    target = np.asarray(target, dtype=float)
    patients = np.asarray(patient_ids).astype(str)
    tier_heads = _tier_heads_module()
    labels = (target + 1e-9 >= float(level)).astype(np.int8)
    values = np.asarray(
        tier_heads.sample_patient_rows(
            labels, patients, 1000, int(random_state)
        ),
        dtype=np.int64,
    )
    if values.size == 0:
        raise ValueError("tier sampler selected no training rows")
    return values


def _predict_tier_model(model, features, name):
    if model is None or not hasattr(model, "predict_proba"):
        raise ValueError(f"{name} factory result must provide predict_proba")
    predicted = np.asarray(model.predict_proba(features), dtype=float)
    if predicted.shape != (features.shape[0], 2) or not np.isfinite(predicted).all():
        raise ValueError(f"{name} model probabilities are invalid")
    return np.clip(predicted[:, 1], 0.0, 1.0).astype(np.float32)


def _validated_tier_fit_inputs(
    features, target_burden, patient_ids, fold_ids, baseline_probability, timeline
):
    target = _validated_probability_vector(
        target_burden, np.asarray(target_burden).size, "tier target burden"
    )
    rows = target.size
    features = _validated_feature_matrix(features, rows, "tier features")
    patients = np.asarray(patient_ids).astype(str)
    folds = np.asarray(fold_ids)
    baseline = _validated_probability_vector(
        baseline_probability, rows, "baseline tier probabilities"
    )
    if patients.shape != (rows,) or np.any(patients == ""):
        raise ValueError("tier patient IDs must be aligned non-empty strings")
    if folds.shape != (rows,) or folds.dtype.kind not in "iu":
        raise ValueError("tier fold IDs must be an aligned integer vector")
    observed = np.unique(folds).astype(int)
    if observed.size < 2 or not np.array_equal(observed, np.arange(observed.size)):
        raise ValueError("tier fold IDs must be contiguous from zero")
    if not isinstance(timeline, dict):
        raise ValueError("tier timeline must be a dictionary")
    required = {"record_ids", "starts_seconds", "tier30_crossings"}
    if required - set(timeline):
        raise ValueError("tier timeline is missing required fields")
    records = np.asarray(timeline["record_ids"]).astype(str)
    starts = np.asarray(timeline["starts_seconds"], dtype=float)
    if records.shape != (rows,) or starts.shape != (rows,) or not np.isfinite(starts).all():
        raise ValueError("tier timeline vectors must align with features")
    return features, target, patients, folds.astype(np.int64), baseline, records, starts


def fit_candidate_tier_probabilities(
    features: np.ndarray,
    target_burden: np.ndarray,
    patient_ids: np.ndarray,
    fold_ids: np.ndarray,
    sampler_candidate: str,
    baseline_probability: np.ndarray,
    timeline: dict,
    config: NestedV16Config,
    factories: ModelFactories,
) -> tuple[np.ndarray, list[dict]]:
    """Cross-fit one registered tier sampler on complete held-fold timelines."""
    if sampler_candidate not in {
        "baseline_sampler",
        "episode_hard_negative_sampler",
    }:
        raise ValueError("tier sampler candidate is not registered")
    if not isinstance(config, NestedV16Config) or not isinstance(factories, ModelFactories):
        raise ValueError("tier fitting requires v16 config and explicit factories")
    (
        features,
        target,
        patients,
        folds,
        baseline,
        records,
        starts,
    ) = _validated_tier_fit_inputs(
        features,
        target_burden,
        patient_ids,
        fold_ids,
        baseline_probability,
        timeline,
    )
    hard_indices = timeline.get("hard_negative_indices")
    if hard_indices is not None:
        hard_indices = _validated_provenance_indices(
            hard_indices, target.size, "episode sampler indices"
        )
    output = np.full((target.size, 3), np.nan, dtype=np.float32)
    score_count = np.zeros(target.size, dtype=np.int8)
    audits = []
    tier_names = ("tier10", "tier30", "tier90")
    for fold in np.unique(folds):
        scored_indices = np.flatnonzero(folds == fold).astype(np.int64)
        candidate_indices = np.flatnonzero(folds != fold).astype(np.int64)
        fit_indices = candidate_indices
        sampling = {
            "sampler_candidate": "baseline_sampler",
            "delegated_to_factory": True,
            "input_rows": int(candidate_indices.size),
            "input_patients": sorted(set(patients[candidate_indices])),
            "random_state_base": config.random_state + int(fold),
        }
        if sampler_candidate == "episode_hard_negative_sampler" and hard_indices is not None:
            fit_indices = np.intersect1d(
                candidate_indices, hard_indices, assume_unique=False
            ).astype(np.int64)
            if fit_indices.size == 0:
                raise ValueError("episode sampler has no rows in an inner training fold")
            episode_sampling = {
                "maximum_rows_per_patient": 1500,
                "cross_fitted": True,
                "source": "precomputed_outer_train_oof_baseline",
            }
        elif sampler_candidate == "episode_hard_negative_sampler":
            fit_records = set(records[candidate_indices])
            crossing_subset = {
                str(record): values
                for record, values in timeline["tier30_crossings"].items()
                if str(record) in fit_records
            }
            local, episode_sampling = episode_hard_negative_indices(
                patients[candidate_indices],
                records[candidate_indices],
                starts[candidate_indices],
                target[candidate_indices],
                baseline[candidate_indices],
                crossing_subset,
                {
                    "cross_fitted": True,
                    "training_patients": sorted(set(patients[candidate_indices])),
                },
                maximum_rows_per_patient=1500,
                random_state=(
                    config.random_state
                    + int(timeline.get("outer_fold", 0)) * 100
                    + int(fold)
                ),
            )
            fit_indices = candidate_indices[local]
        if sampler_candidate == "episode_hard_negative_sampler":
            sampling = {
                "sampler_candidate": "episode_hard_negative_sampler",
                "delegated_to_factory": False,
                "input_rows": int(fit_indices.size),
                "input_patients": sorted(set(patients[fit_indices])),
                **episode_sampling,
            }
        training_patients = sorted(set(patients[fit_indices]))
        scored_patients = sorted(set(patients[scored_indices]))
        if set(training_patients) & set(scored_patients):
            raise ValueError("tier inner fit and score patients overlap")
        models = factories.fit_tier(
            features[fit_indices],
            target[fit_indices],
            patients[fit_indices],
            sampler_candidate,
            replace(config, random_state=config.random_state + int(fold)),
        )
        if not isinstance(models, dict) or set(models) != set(tier_names):
            raise ValueError(
                "tier factory must return tier10, tier30, and tier90 models"
            )
        for tier_index, name in enumerate(tier_names):
            output[scored_indices, tier_index] = _predict_tier_model(
                models[name], features[scored_indices], name
            )
        score_count[scored_indices] += 1
        audits.append(
            {
                "component": "tier_inner_oof",
                "fold": int(fold),
                "sampler_candidate": sampler_candidate,
                "training_patients": training_patients,
                "scored_patients": scored_patients,
                "fit_indices": fit_indices.tolist(),
                "scored_indices": scored_indices.tolist(),
                "sampling": sampling,
            }
        )
    if not np.all(score_count == 1) or not np.isfinite(output).all():
        raise ValueError("every tier row must receive exactly one finite OOF score")
    return output, audits


def _compose_episode_tier_probabilities(baseline_raw, episode_raw):
    baseline = np.asarray(baseline_raw, dtype=np.float32)
    episode = np.asarray(episode_raw, dtype=np.float32)
    if (
        baseline.ndim != 2
        or baseline.shape[1:] != (3,)
        or episode.shape != baseline.shape
        or not np.isfinite(baseline).all()
        or not np.isfinite(episode).all()
    ):
        raise ValueError("tier probability matrices must be aligned and finite")
    output = baseline.copy()
    output[:, 1] = episode[:, 1]
    return output


def _upward_crossings(record_ids, starts, target, level=0.30):
    records = np.asarray(record_ids).astype(str)
    times = np.asarray(starts, dtype=float)
    values = np.asarray(target, dtype=float)
    crossings = {record: [] for record in dict.fromkeys(records.tolist())}
    previous_record = None
    previous_value = 0.0
    previous_start = None
    for record, start, value in zip(records, times, values):
        contiguous = (
            record == previous_record
            and previous_start is not None
            and np.isclose(start - previous_start, 1.0, atol=1e-6, rtol=0.0)
        )
        if (not contiguous or previous_value < level <= value) and value >= level:
            crossings[record].append(float(start))
        previous_record = record
        previous_start = float(start)
        previous_value = float(value)
    return crossings


def _persistent_notifications(
    patients,
    records,
    starts,
    probability,
    threshold,
    level,
    persistence,
    config,
):
    persistence_module = _tier_persistence_module()
    return persistence_module.build_persistent_probability_notifications(
        patients,
        records,
        starts,
        probability,
        threshold=float(threshold),
        level=float(level),
        persistence_seconds=int(persistence),
        reset_ratio=config.reset_ratio,
        cooldown_seconds=config.cooldown_seconds,
        minimum_history_seconds=config.minimum_history_seconds,
    )


def _tier_notifications(
    patients,
    records,
    starts,
    ordered,
    selection,
    config,
):
    tier10 = _persistent_notifications(
        patients,
        records,
        starts,
        ordered[:, 0],
        selection.get("tier10_threshold", 0.80),
        0.10,
        selection.get("tier10_persistence_seconds", 1),
        config,
    )
    tier30 = build_kofw_notifications(
        patients,
        records,
        starts,
        ordered[:, 1],
        threshold=selection.get("threshold", 0.84),
        window_seconds=selection.get("window_seconds", 90),
        k_seconds=selection.get("k_seconds", 90),
        level=0.30,
        minimum_history_seconds=config.minimum_history_seconds,
        cooldown_seconds=config.cooldown_seconds,
        reset_ratio=config.reset_ratio,
    )
    tier90 = _persistent_notifications(
        patients,
        records,
        starts,
        ordered[:, 2],
        selection.get("tier90_threshold", 0.90),
        0.90,
        selection.get("tier90_persistence_seconds", 1),
        config,
    )
    return {"tier10": tier10, "tier30": tier30, "tier90": tier90}


def _reference_notifications(patients, records, starts, target, config):
    return {
        "tier10": _persistent_notifications(
            patients, records, starts, target, 0.10, 0.10, 1, config
        ),
        "tier30": build_kofw_notifications(
            patients,
            records,
            starts,
            target,
            threshold=0.30,
            window_seconds=1,
            k_seconds=1,
            level=0.30,
            minimum_history_seconds=config.minimum_history_seconds,
            cooldown_seconds=config.cooldown_seconds,
            reset_ratio=config.reset_ratio,
        ),
        "tier90": _persistent_notifications(
            patients, records, starts, target, 0.90, 0.90, 1, config
        ),
    }


def _matched_notification_counts(reference, predicted):
    metric = notification_reference_metrics(reference, predicted, 10.0)
    return {
        "reference": int(metric["reference_notifications"]),
        "detected": int(metric["detected_reference_notifications"]),
        "false": int(metric["false_predicted_notifications"]),
    }


def _per_patient_metric_rows(
    patients,
    records,
    starts,
    source_indices,
    durations,
    target,
    continuous,
    ordered,
    selection,
    config,
):
    patients = np.asarray(patients).astype(str)
    records = np.asarray(records).astype(str)
    starts = np.asarray(starts, dtype=float)
    source_indices = np.asarray(source_indices, dtype=np.int64)
    target = np.asarray(target, dtype=float)
    continuous = np.asarray(continuous, dtype=float)
    ordered = np.asarray(ordered, dtype=float)
    if not (
        patients.shape
        == records.shape
        == starts.shape
        == target.shape
        == continuous.shape
        == source_indices.shape
        == (ordered.shape[0],)
    ) or ordered.shape[1] != 3:
        raise ValueError("outer score vectors are not aligned")
    predicted_notifications = _tier_notifications(
        patients, records, starts, ordered, selection or {}, config
    )
    reference_notifications = _reference_notifications(
        patients, records, starts, target, config
    )
    rows = []
    for patient in dict.fromkeys(patients.tolist()):
        mask = patients == patient
        patient_records = sorted(set(records[mask]))
        record_durations = {
            record: float(durations[record]) for record in patient_records
        }
        hours = sum(record_durations.values()) / 3600.0
        if hours <= 0.0:
            raise ValueError(f"patient {patient} has no positive recording duration")
        row = {
            "patient_id": str(patient),
            "reference": 0,
            "detected": 0,
            "false": 0,
            "points": int(np.sum(mask)),
            "high_points": int(np.sum(target[mask] >= 0.30)),
            "hours": hours,
            "source_indices": source_indices[mask].tolist(),
            "record_ids": patient_records,
            "recording_seconds": hours * 3600.0,
            "record_durations_seconds": record_durations,
            "error_sum": float(np.sum(continuous[mask] - target[mask])),
            "absolute_error_sum": float(
                np.sum(np.abs(continuous[mask] - target[mask]))
            ),
            "high_error_sum": float(
                np.sum(np.abs(continuous[mask][target[mask] >= 0.30] - target[mask][target[mask] >= 0.30]))
            ),
        }
        for name in ("tier10", "tier30", "tier90"):
            patient_reference = [
                item for item in reference_notifications[name]
                if item.record_id in patient_records
            ]
            patient_predicted = [
                item for item in predicted_notifications[name]
                if item.record_id in patient_records
            ]
            counts = _matched_notification_counts(patient_reference, patient_predicted)
            row[f"{name}_reference"] = counts["reference"]
            row[f"{name}_detected"] = counts["detected"]
            row[f"{name}_false"] = counts["false"]
            if name == "tier30":
                row["reference"] = counts["reference"]
                row["detected"] = counts["detected"]
                row["false"] = counts["false"]
        rows.append(row)
    return rows


def _tier30_patient_rows(
    patients, records, starts, target, probability, configuration, durations, config
):
    reference = build_kofw_notifications(
        patients,
        records,
        starts,
        target,
        threshold=0.30,
        window_seconds=1,
        k_seconds=1,
        level=0.30,
        minimum_history_seconds=config.minimum_history_seconds,
        cooldown_seconds=config.cooldown_seconds,
        reset_ratio=config.reset_ratio,
    )
    predicted = build_kofw_notifications(
        patients,
        records,
        starts,
        probability,
        threshold=configuration["threshold"],
        window_seconds=configuration["window_seconds"],
        k_seconds=configuration["k_seconds"],
        level=0.30,
        minimum_history_seconds=config.minimum_history_seconds,
        cooldown_seconds=config.cooldown_seconds,
        reset_ratio=config.reset_ratio,
    )
    rows = []
    for patient in dict.fromkeys(np.asarray(patients).astype(str).tolist()):
        mask = np.asarray(patients).astype(str) == patient
        patient_records = sorted(set(np.asarray(records).astype(str)[mask]))
        ref = [item for item in reference if item.record_id in patient_records]
        pred = [item for item in predicted if item.record_id in patient_records]
        metric = _matched_notification_counts(ref, pred)
        hours = _recording_hours(durations, np.asarray(records)[mask])
        rows.append(
            {
                "patient_id": str(patient),
                "reference": metric["reference"],
                "detected": metric["detected"],
                "false": metric["false"],
                "points": int(np.sum(mask)),
                "high_points": int(np.sum(mask & (np.asarray(target) >= 0.30))),
                "hours": hours,
                "error_sum": 0.0,
                "absolute_error_sum": 0.0,
                "high_error_sum": 0.0,
            }
        )
    return rows


def _recording_hours(durations, records):
    values = [float(durations[str(record)]) for record in sorted(set(np.asarray(records).astype(str)))]
    if not values or not np.isfinite(values).all() or min(values) <= 0.0:
        raise ValueError("recording durations must be finite and positive")
    return float(sum(values) / 3600.0)


def _tier_candidate_selection(
    patients,
    records,
    starts,
    target,
    ordered,
    sampler_candidate,
    durations,
    config,
):
    """Evaluate the frozen tier grids on an inner complete timeline."""
    patients = np.asarray(patients).astype(str)
    records = np.asarray(records).astype(str)
    starts = np.asarray(starts, dtype=float)
    target = np.asarray(target, dtype=float)
    ordered = np.asarray(ordered, dtype=float)
    hours = _recording_hours(durations, records)
    reference10 = _persistent_notifications(
        patients, records, starts, target, 0.10, 0.10, 1, config
    )
    tier10_rows = []
    for threshold in np.arange(0.760, 0.8201, 0.005):
        for persist in (1, 2, 3, 5, 8, 10, 15, 20):
            predicted = _persistent_notifications(
                patients, records, starts, ordered[:, 0], threshold, 0.10, persist, config
            )
            metric = _matched_notification_counts(reference10, predicted)
            tier10_rows.append(
                {
                    "threshold": float(threshold),
                    "persistence_seconds": int(persist),
                    "reference_sensitivity": (
                        metric["detected"] / metric["reference"]
                        if metric["reference"] else None
                    ),
                    "false_escalations_per_hour": metric["false"] / hours,
                    "tier10_pass": bool(
                        metric["reference"]
                        and metric["detected"] / metric["reference"] >= 0.25
                        and metric["false"] / hours <= 1.5
                    ),
                }
            )
    tier90_rows = []
    reference90 = _persistent_notifications(
        patients, records, starts, target, 0.90, 0.90, 1, config
    )
    for threshold in (0.85, 0.90, 0.95, 1.0):
        predicted = _persistent_notifications(
            patients, records, starts, ordered[:, 2], threshold, 0.90, 1, config
        )
        metric = _matched_notification_counts(reference90, predicted)
        tier90_rows.append(
            {
                "threshold": float(threshold),
                "persistence_seconds": 1,
                "reference_sensitivity": (
                    metric["detected"] / metric["reference"]
                    if metric["reference"] else None
                ),
                "false_escalations_per_hour": metric["false"] / hours,
            }
        )
    candidate_tables = {}
    bootstrap_tables = {}
    reference30 = build_kofw_notifications(
        patients,
        records,
        starts,
        target,
        threshold=0.30,
        window_seconds=1,
        k_seconds=1,
        level=0.30,
        minimum_history_seconds=config.minimum_history_seconds,
        cooldown_seconds=config.cooldown_seconds,
        reset_ratio=config.reset_ratio,
    )
    for grid in tier30_grid():
        predicted = build_kofw_notifications(
            patients,
            records,
            starts,
            ordered[:, 1],
            threshold=grid["threshold"],
            window_seconds=grid["window_seconds"],
            k_seconds=grid["k_seconds"],
            level=0.30,
            minimum_history_seconds=config.minimum_history_seconds,
            cooldown_seconds=config.cooldown_seconds,
            reset_ratio=config.reset_ratio,
        )
        metric = _matched_notification_counts(reference30, predicted)
        sensitivity = metric["detected"] / metric["reference"] if metric["reference"] else 0.0
        false_rate = metric["false"] / hours
        ordered10 = [
            row for row in tier10_rows
            if row["threshold"] <= grid["threshold"] + 1e-12
        ]
        eligible10 = [row for row in ordered10 if row["tier10_pass"]]
        eligible90 = [
            row for row in tier90_rows if row["threshold"] + 1e-12 >= grid["threshold"]
        ]
        if not ordered10 or not eligible90:
            raise ValueError("frozen tier threshold grids cannot satisfy ordering")
        tier10_pool = eligible10 if eligible10 else ordered10
        chosen10 = max(
            tier10_pool,
            key=lambda row: (
                row["reference_sensitivity"] or 0.0,
                -row["false_escalations_per_hour"],
                -row["persistence_seconds"],
                row["threshold"],
            ),
        )
        chosen90 = max(
            eligible90,
            key=lambda row: (
                row["reference_sensitivity"] or 0.0,
                -row["false_escalations_per_hour"],
                row["threshold"],
            ),
        )
        candidate = {
            **grid,
            "model_candidate": sampler_candidate,
            "tier10_threshold": chosen10["threshold"],
            "tier10_persistence_seconds": chosen10["persistence_seconds"],
            "tier90_threshold": chosen90["threshold"],
            "tier90_persistence_seconds": chosen90["persistence_seconds"],
            "tier10_pass": bool(chosen10["tier10_pass"]),
            "tier10_failure_reason": (
                None
                if chosen10["tier10_pass"]
                else "no_ordered_tier10_configuration_passed_point_gates"
            ),
            "tier30_point_pass": bool(sensitivity >= 0.061 and false_rate <= 0.65),
            "tier30_failure_reason": (
                None
                if sensitivity >= 0.061 and false_rate <= 0.65
                else "tier30_point_gate_failed"
            ),
            "pooled_sensitivity": sensitivity,
            "pooled_false_per_hour": false_rate,
            "tier10_sensitivity": chosen10["reference_sensitivity"],
            "tier10_false_per_hour": chosen10["false_escalations_per_hour"],
            "tier90_sensitivity": chosen90["reference_sensitivity"],
        }
        key = (
            sampler_candidate,
            grid["threshold"],
            grid["window_seconds"],
            grid["ratio"],
            grid["k_seconds"],
        )
        key = repr(key)
        candidate_tables[key] = candidate
        rows = _tier30_patient_rows(
            patients, records, starts, target, ordered[:, 1], grid, durations, config
        )
        bootstrap = patient_cluster_bootstrap(rows, samples=2000, random_state=config.random_state)
        bootstrap_tables[key] = {
            "bootstrap_sensitivity_p10": (
                bootstrap["sensitivity"]["p10"]
                if bootstrap["sensitivity"]["p10"] is not None
                else 0.0
            ),
            "bootstrap_false_p90": bootstrap["false_per_hour"]["p90"],
        }
    if len(candidate_tables) != 27 or len(bootstrap_tables) != 27:
        raise ValueError("each tier sampler must retain exactly 27 diagnostic rows")
    selected = select_tier30_inner_candidate(candidate_tables, bootstrap_tables)
    if selected is not None:
        selected["model_candidate"] = sampler_candidate
    return selected, candidate_tables, bootstrap_tables


def _continuous_inner_selection(features, target, patients, fold_ids, config, factories):
    base_oof = np.full(target.shape, np.nan, dtype=np.float32)
    audits = []
    for fold in np.unique(fold_ids):
        fit_indices = np.flatnonzero(fold_ids != fold).astype(np.int64)
        scored_indices = np.flatnonzero(fold_ids == fold).astype(np.int64)
        model = factories.fit_continuous(
            features[fit_indices], target[fit_indices], patients[fit_indices], config
        )
        base_oof[scored_indices] = _predict_continuous_model(
            model, features[scored_indices]
        )
        audits.append(
            {
                "component": "continuous_inner_oof",
                "fold": int(fold),
                "training_patients": sorted(set(patients[fit_indices])),
                "scored_patients": sorted(set(patients[scored_indices])),
                "fit_indices": fit_indices.tolist(),
                "scored_indices": scored_indices.tolist(),
            }
        )
    if not np.isfinite(base_oof).all():
        raise ValueError("continuous inner OOF predictions are incomplete")
    candidate_predictions = cross_fitted_continuous_candidates(
        target, base_oof, fold_ids
    )
    try:
        metrics = continuous_candidate_metrics(
            patients, target, candidate_predictions
        )
        selected = select_continuous_candidate(metrics)
    except ValueError as error:
        metrics = {"selection_error": str(error)}
        selected = None
    return base_oof, candidate_predictions, metrics, selected, audits


def _with_source_provenance(audits, source_indices):
    source = np.asarray(source_indices, dtype=np.int64)
    output = []
    for audit in audits:
        row = dict(audit)
        if "fit_indices" in row:
            fit = np.asarray(row["fit_indices"], dtype=np.int64)
            row["fit_source_indices"] = source[fit].tolist()
        if "scored_indices" in row:
            scored = np.asarray(row["scored_indices"], dtype=np.int64)
            row["scored_source_indices"] = source[scored].tolist()
        if "baseline_tier10_tier90_fit_indices" in row:
            baseline = np.asarray(
                row["baseline_tier10_tier90_fit_indices"], dtype=np.int64
            )
            row["baseline_tier10_tier90_fit_source_indices"] = source[
                baseline
            ].tolist()
        if "fit_indices_by_tier" in row:
            row["fit_source_indices_by_tier"] = {
                name: source[np.asarray(indices, dtype=np.int64)].tolist()
                for name, indices in row["fit_indices_by_tier"].items()
            }
        output.append(row)
    return output


def _outer_evaluation_duration_provenance(batch, source_indices, durations):
    source = np.asarray(source_indices, dtype=np.int64)
    if source.shape != (batch.size,):
        raise ValueError("duration provenance source indices must align with held rows")
    record_rows = []
    for record in sorted(set(batch.record_ids.astype(str))):
        mask = batch.record_ids.astype(str) == record
        owners = sorted(set(batch.patient_ids[mask].astype(str)))
        if len(owners) != 1 or record not in durations:
            raise ValueError("duration provenance records must have one owner and duration")
        duration = durations[record]
        points = int(np.sum(mask))
        if (
            isinstance(duration, (bool, np.bool_))
            or not isinstance(duration, numbers.Real)
            or not np.isfinite(duration)
            or float(duration) <= 0.0
            or int(np.floor(float(duration) + 1e-9)) != points
        ):
            raise ValueError("duration provenance does not match held record rows")
        record_rows.append(
            {
                "record_id": record,
                "patient_id": owners[0],
                "duration_seconds": float(duration),
                "source_indices": source[mask].tolist(),
                "points": points,
            }
        )
    patient_rows = []
    for patient in sorted(set(batch.patient_ids.astype(str))):
        owned = [row for row in record_rows if row["patient_id"] == patient]
        mask = batch.patient_ids.astype(str) == patient
        patient_rows.append(
            {
                "patient_id": patient,
                "record_ids": [row["record_id"] for row in owned],
                "seconds": float(sum(row["duration_seconds"] for row in owned)),
                "records": len(owned),
                "source_indices": source[mask].tolist(),
                "points": int(np.sum(mask)),
            }
        )
    return {
        "component": "outer_evaluation_duration_provenance",
        "records": record_rows,
        "patients": patient_rows,
        "fold_totals": {
            "seconds": float(sum(row["duration_seconds"] for row in record_rows)),
            "records": len(record_rows),
            "patients": len(patient_rows),
            "points": int(batch.size),
        },
    }


def _final_tier_fit_indices(
    target, patients, records, starts, baseline_probability, selected, timeline, config
):
    candidate = (selected or {}).get("model_candidate", "baseline_sampler")
    if candidate == "baseline_sampler":
        return _baseline_sample_indices(
            target, patients, 0.30, config.random_state + 1001
        ), {
            "level": 0.30,
            "maximum_rows_per_patient": 1000,
            "random_state": config.random_state + 1001,
            "cross_fitted": False,
        }
    hard = timeline.get("hard_negative_indices")
    if hard is None:
        hard, audit = episode_hard_negative_indices(
            patients,
            records,
            starts,
            target,
            baseline_probability,
            timeline["tier30_crossings"],
            {
                "cross_fitted": True,
                "training_patients": sorted(set(patients)),
            },
            maximum_rows_per_patient=1500,
            random_state=config.random_state,
        )
        return hard, audit
    hard = _validated_provenance_indices(hard, target.size, "outer episode indices")
    return hard, {
        "maximum_rows_per_patient": 1500,
        "cross_fitted": True,
        "source": "outer_train_oof_baseline",
    }


def _baseline_final_indices_by_tier(target, patients, config):
    output = {}
    sampling = {}
    for tier_index, (name, level) in enumerate(
        zip(("tier10", "tier30", "tier90"), (0.10, 0.30, 0.90))
    ):
        seed = config.random_state + 1000 + tier_index
        output[name] = _baseline_sample_indices(
            target, patients, level, seed
        )
        sampling[name] = {
            "sampler_candidate": "baseline_sampler",
            "level": level,
            "maximum_rows_per_patient": 1000,
            "random_state": seed,
        }
    return output, sampling


def _event_rows_for_target(events):
    if not isinstance(events, list):
        raise ValueError("events must be a list")
    rows = []
    for index, event in enumerate(events):
        if isinstance(event, dict) and "interval" in event:
            interval = event["interval"]
            row = dict(event)
        elif all(
            hasattr(event, field)
            for field in ("record_id", "start_seconds", "end_seconds")
        ):
            interval = event
            row = {"interval": event}
        else:
            raise ValueError(f"event {index} does not contain an interval")
        if (
            not isinstance(interval.record_id, str)
            or not interval.record_id
            or not np.isfinite(interval.start_seconds)
            or not np.isfinite(interval.end_seconds)
            or interval.end_seconds < interval.start_seconds
        ):
            raise ValueError(f"event {index} interval is invalid")
        rows.append(row)
    return rows


def _assert_frozen_notification_state(config):
    if not isinstance(config, NestedV16Config):
        raise ValueError("config must be NestedV16Config")
    frozen = {
        "minimum_history_seconds": 60.0,
        "reset_ratio": 0.8,
        "cooldown_seconds": 300.0,
        "match_tolerance_seconds": 10.0,
    }
    if any(
        not np.isfinite(float(getattr(config, field)))
        or not np.isclose(
            float(getattr(config, field)), value, atol=1e-12, rtol=0.0
        )
        for field, value in frozen.items()
    ):
        raise ValueError(
            "v16 requires the frozen notification state 60/0.8/300/10"
        )
    return True


def run_outer_fold(
    batch: WindowBatch,
    events: list,
    durations: dict[str, float],
    manifest: dict,
    outer_fold: int,
    config: NestedV16Config,
    factories: ModelFactories,
) -> OuterFoldResult:
    """Fit all inner candidates, then score one untouched outer timeline once."""
    if not isinstance(factories, ModelFactories):
        raise ValueError("factories must be explicitly provided as ModelFactories")
    _assert_frozen_notification_state(config)
    direct = _direct_burden_module()
    labels = np.asarray(batch.labels).astype(np.int8)
    target = np.asarray(
        direct.trailing_burden_target(
            batch.patient_ids,
            batch.record_ids,
            batch.starts_seconds,
            durations,
            _event_rows_for_target(events),
        ),
        dtype=np.float32,
    )
    if target.shape != (batch.size,) or not np.isfinite(target).all() or np.any((target < 0) | (target > 1)):
        raise ValueError("burden target must be finite and in [0, 1]")
    upstream = build_outer_upstream(
        batch, labels, manifest, outer_fold, config, factories
    )
    train_indices = np.asarray(upstream.outer_train_source_indices, dtype=np.int64)
    held_indices = np.asarray(upstream.outer_held_source_indices, dtype=np.int64)
    train_batch = batch.subset(train_indices)
    held_batch = batch.subset(held_indices)
    train_target = target[train_indices]
    held_target = target[held_indices]
    inner_fold_ids = row_fold_ids(
        train_batch.patient_ids,
        manifest["outer_folds"][int(outer_fold)]["inner_assignment"],
    )
    train_calibrated_history = direct.causal_probability_history_features(
        train_batch.patient_ids,
        train_batch.record_ids,
        train_batch.starts_seconds,
        upstream.inner_oof_calibrated_probability,
    )
    held_calibrated_history = direct.causal_probability_history_features(
        held_batch.patient_ids,
        held_batch.record_ids,
        held_batch.starts_seconds,
        upstream.outer_calibrated_probability,
    )
    continuous_base, _, continuous_metrics, continuous_selection, continuous_audits = _continuous_inner_selection(
        train_calibrated_history,
        train_target,
        train_batch.patient_ids.astype(str),
        inner_fold_ids,
        config,
        factories,
    )
    continuous_audits = _with_source_provenance(
        continuous_audits, train_indices
    )
    fit_audits = list(upstream.fit_audits) + continuous_audits
    final_continuous_model = factories.fit_continuous(
        train_calibrated_history,
        train_target,
        train_batch.patient_ids.astype(str),
        config,
    )
    held_base_continuous = _predict_continuous_model(
        final_continuous_model, held_calibrated_history
    )
    if continuous_selection is not None and continuous_selection.get("name") == "intercept_only":
        delta = fit_intercept_delta(train_target, continuous_base)
        held_continuous = apply_intercept_calibration(held_base_continuous, delta)
    else:
        delta = 0.0
        held_continuous = held_base_continuous
    fit_audits.append(
        {
            "component": "continuous_outer_final",
            "fold": int(outer_fold),
            "training_patients": sorted(set(train_batch.patient_ids)),
            "scored_patients": sorted(set(held_batch.patient_ids)),
            "fit_source_indices": train_indices.tolist(),
            "scored_source_indices": held_indices.tolist(),
            "selected_candidate": (
                continuous_selection.get("name") if continuous_selection else None
            ),
            "delta": float(delta),
            "candidate_metrics": continuous_metrics,
        }
    )

    tier_features_train = direct.causal_probability_history_features(
        train_batch.patient_ids,
        train_batch.record_ids,
        train_batch.starts_seconds,
        upstream.inner_oof_raw_probability,
    )
    tier_features_held = direct.causal_probability_history_features(
        held_batch.patient_ids,
        held_batch.record_ids,
        held_batch.starts_seconds,
        upstream.outer_raw_probability,
    )
    crossings = _upward_crossings(
        train_batch.record_ids, train_batch.starts_seconds, train_target, 0.30
    )
    tier_timeline = {
        "record_ids": train_batch.record_ids,
        "starts_seconds": train_batch.starts_seconds,
        "tier30_crossings": crossings,
        "outer_fold": int(outer_fold),
    }
    baseline_raw, baseline_audits = fit_candidate_tier_probabilities(
        tier_features_train,
        train_target,
        train_batch.patient_ids,
        inner_fold_ids,
        "baseline_sampler",
        np.full(train_target.shape, 0.5, dtype=np.float32),
        tier_timeline,
        config,
        factories,
    )
    hard_indices, hard_audit = episode_hard_negative_indices(
        train_batch.patient_ids,
        train_batch.record_ids,
        train_batch.starts_seconds,
        train_target,
        baseline_raw[:, 1],
        crossings,
        {
            "cross_fitted": True,
            "training_patients": sorted(set(train_batch.patient_ids)),
        },
        maximum_rows_per_patient=1500,
        random_state=config.random_state + int(outer_fold) * 100,
    )
    episode_timeline = {**tier_timeline, "hard_negative_indices": hard_indices}
    episode_raw, episode_audits = fit_candidate_tier_probabilities(
        tier_features_train,
        train_target,
        train_batch.patient_ids,
        inner_fold_ids,
        "episode_hard_negative_sampler",
        baseline_raw[:, 1],
        episode_timeline,
        config,
        factories,
    )
    tier_heads = _tier_heads_module()
    ordered_baseline, baseline_projection_audit = tier_heads.enforce_ordinal_probabilities(baseline_raw)
    episode_composed = _compose_episode_tier_probabilities(
        baseline_raw, episode_raw
    )
    ordered_episode, episode_projection_audit = tier_heads.enforce_ordinal_probabilities(
        episode_composed
    )
    projection_audits = {
        "baseline_sampler": baseline_projection_audit,
        "episode_hard_negative_sampler": episode_projection_audit,
    }
    all_candidate_tables = {}
    all_bootstrap_tables = {}
    tier_candidate_audits = []
    train_durations = {record: durations[record] for record in set(train_batch.record_ids)}
    for sampler, ordered in (
        ("baseline_sampler", ordered_baseline),
        ("episode_hard_negative_sampler", ordered_episode),
    ):
        selected, candidate_table, bootstrap_table = _tier_candidate_selection(
            train_batch.patient_ids,
            train_batch.record_ids,
            train_batch.starts_seconds,
            train_target,
            ordered,
            sampler,
            train_durations,
            config,
        )
        all_candidate_tables.update(candidate_table)
        all_bootstrap_tables.update(bootstrap_table)
        tier_candidate_audits.append(
            {
                "component": "tier_inner_selection",
                "sampler_candidate": sampler,
                "selected": selected,
                "evaluated_tier30_grid_count": len(tier30_grid()),
                "candidate_count": len(candidate_table),
                "bootstrap_count": len(bootstrap_table),
                "projection": projection_audits[sampler],
            }
        )
    expected_candidate_keys = {
        repr(
            (
                sampler,
                row["threshold"],
                row["window_seconds"],
                row["ratio"],
                row["k_seconds"],
            )
        )
        for sampler in (
            "baseline_sampler",
            "episode_hard_negative_sampler",
        )
        for row in tier30_grid()
    }
    if (
        set(all_candidate_tables) != expected_candidate_keys
        or set(all_bootstrap_tables) != expected_candidate_keys
        or len(all_candidate_tables) != 54
    ):
        raise ValueError("joint tier selection requires exactly 54 registered rows")
    tier30_selection = select_tier30_inner_candidate(
        all_candidate_tables, all_bootstrap_tables
    )
    fit_audits.extend(_with_source_provenance(baseline_audits, train_indices))
    fit_audits.extend(_with_source_provenance(episode_audits, train_indices))
    fit_audits.append(
        {
            "component": "episode_hard_negative_mining",
            **hard_audit,
            "selected_indices": hard_indices.tolist(),
            "selected_source_indices": train_indices[hard_indices].tolist(),
        }
    )
    fit_audits.extend(tier_candidate_audits)
    fit_audits.append(
        {
            "component": "tier_inner_joint_selection",
            "candidate_count": len(all_candidate_tables),
            "selected": tier30_selection,
            "selection_patients": sorted(set(train_batch.patient_ids)),
        }
    )
    selected_sampler = (tier30_selection or {}).get("model_candidate", "baseline_sampler")
    baseline_final_indices = np.arange(train_target.size, dtype=np.int64)
    baseline_final_sampling = {
        "sampler_candidate": "baseline_sampler",
        "delegated_to_factory": True,
        "input_rows": int(baseline_final_indices.size),
        "input_patients": sorted(set(train_batch.patient_ids)),
        "random_state_base": config.random_state + 1000,
    }
    baseline_final_models = factories.fit_tier(
        tier_features_train,
        train_target,
        train_batch.patient_ids,
        "baseline_sampler",
        replace(config, random_state=config.random_state + 1000),
    )
    if not isinstance(baseline_final_models, dict) or set(
        baseline_final_models
    ) != {"tier10", "tier30", "tier90"}:
        raise ValueError(
            "tier factory must return tier10, tier30, and tier90 models"
        )
    held_tier_raw = np.full((held_batch.size, 3), np.nan, dtype=np.float32)
    for tier_index, name in enumerate(("tier10", "tier30", "tier90")):
        held_tier_raw[:, tier_index] = _predict_tier_model(
            baseline_final_models[name], tier_features_held, name
        )
    tier30_final_indices = baseline_final_indices
    tier30_final_sampling = baseline_final_sampling
    if selected_sampler == "episode_hard_negative_sampler":
        tier30_final_indices, tier30_final_sampling = _final_tier_fit_indices(
            train_target,
            train_batch.patient_ids,
            train_batch.record_ids,
            train_batch.starts_seconds,
            baseline_raw[:, 1],
            tier30_selection,
            episode_timeline,
            config,
        )
        tier30_final_sampling = {
            "sampler_candidate": "episode_hard_negative_sampler",
            "delegated_to_factory": False,
            "input_rows": int(tier30_final_indices.size),
            "input_patients": sorted(
                set(train_batch.patient_ids[tier30_final_indices])
            ),
            **tier30_final_sampling,
        }
        episode_final_models = factories.fit_tier(
            tier_features_train[tier30_final_indices],
            train_target[tier30_final_indices],
            train_batch.patient_ids[tier30_final_indices],
            "episode_hard_negative_sampler",
            replace(config, random_state=config.random_state + 1001),
        )
        if not isinstance(episode_final_models, dict) or set(
            episode_final_models
        ) != {"tier10", "tier30", "tier90"}:
            raise ValueError(
                "tier factory must return tier10, tier30, and tier90 models"
            )
        held_tier_raw[:, 1] = _predict_tier_model(
            episode_final_models["tier30"], tier_features_held, "tier30"
        )
    held_tier_ordered, held_projection_audit = tier_heads.enforce_ordinal_probabilities(held_tier_raw)
    final_fit_indices = np.unique(
        np.concatenate((baseline_final_indices, tier30_final_indices))
    )
    fit_audits.append(
        {
            "component": "tier_outer_final",
            "fold": int(outer_fold),
            "sampler_candidate": selected_sampler,
            "training_patients": sorted(set(train_batch.patient_ids[final_fit_indices])),
            "scored_patients": sorted(set(held_batch.patient_ids)),
            "fit_source_indices": train_indices[final_fit_indices].tolist(),
            "baseline_fit_source_indices": train_indices[
                baseline_final_indices
            ].tolist(),
            "tier30_fit_source_indices": train_indices[
                tier30_final_indices
            ].tolist(),
            "scored_source_indices": held_indices.tolist(),
            "baseline_sampling": baseline_final_sampling,
            "tier30_sampling": tier30_final_sampling,
            "projection": held_projection_audit,
        }
    )
    default_selection = {
        "tier10_threshold": 0.80,
        "tier10_persistence_seconds": 1,
        "tier90_threshold": 0.90,
        "tier90_persistence_seconds": 1,
        "threshold": 0.84,
        "window_seconds": 90,
        "ratio": 1.0,
        "k_seconds": 90,
        "model_candidate": selected_sampler,
    }
    score_selection = tier30_selection or default_selection
    per_patient = _per_patient_metric_rows(
        held_batch.patient_ids,
        held_batch.record_ids,
        held_batch.starts_seconds,
        held_indices,
        durations,
        held_target,
        held_continuous,
        held_tier_ordered,
        score_selection,
        config,
    )
    fit_audits.append(
        _outer_evaluation_duration_provenance(
            held_batch, held_indices, durations
        )
    )
    return OuterFoldResult(
        outer_fold=int(outer_fold),
        outer_source_indices=held_indices,
        outer_patient_ids=held_batch.patient_ids.astype(str),
        outer_record_ids=held_batch.record_ids.astype(str),
        outer_starts_seconds=held_batch.starts_seconds.astype(float),
        continuous_prediction=held_continuous,
        tier10_probability=held_tier_ordered[:, 0],
        tier30_probability=held_tier_ordered[:, 1],
        tier90_probability=held_tier_ordered[:, 2],
        continuous_selection=(
            {"name": continuous_selection["name"], "delta": float(delta)}
            if continuous_selection is not None
            else None
        ),
        tier30_selection=tier30_selection,
        selection_source="outer_train_inner_oof_only",
        selection_patients=sorted(set(train_batch.patient_ids.astype(str))),
        outer_held_patients=sorted(set(held_batch.patient_ids.astype(str))),
        outer_score_count=np.ones(held_indices.size, dtype=np.int8),
        per_patient_metrics=per_patient,
        fit_audits=fit_audits,
    )


def _aggregate_tier(rows, name):
    reference = sum(int(row[f"{name}_reference"]) for row in rows)
    detected = sum(int(row[f"{name}_detected"]) for row in rows)
    false = sum(int(row[f"{name}_false"]) for row in rows)
    hours = sum(float(row["hours"]) for row in rows)
    return {
        "reference": reference,
        "detected": detected,
        "false": false,
        "hours": hours,
        "sensitivity": detected / reference if reference else None,
        "false_per_hour": false / hours,
    }


def _selection_identity(result):
    continuous = result.continuous_selection
    tier = result.tier30_selection
    if continuous is None or tier is None:
        return None, None
    continuous_choice = {"name": continuous.get("name")}
    tier_choice = {
        field: tier.get(field)
        for field in (
            "model_candidate",
            "threshold",
            "window_seconds",
            "k_seconds",
        )
    }
    if None in continuous_choice.values() or None in tier_choice.values():
        return None, None
    return continuous_choice, tier_choice


def _validated_duration_provenance(
    result, indices, row_patients, row_records, total_rows, manifest_entry
):
    audits = [
        audit
        for audit in result.fit_audits
        if isinstance(audit, dict)
        and audit.get("component") == "outer_evaluation_duration_provenance"
    ]
    if len(audits) != 1:
        raise ValueError("fold duration provenance must appear exactly once")
    audit = audits[0]
    record_rows = audit.get("records")
    patient_rows = audit.get("patients")
    totals = audit.get("fold_totals")
    if (
        not isinstance(record_rows, list)
        or not record_rows
        or not isinstance(patient_rows, list)
        or not patient_rows
        or not isinstance(totals, dict)
    ):
        raise ValueError("fold duration provenance is incomplete")
    expected_records = set(row_records.tolist())
    expected_patients = set(row_patients.tolist())
    records_by_id = {}
    for row in record_rows:
        if not isinstance(row, dict):
            raise ValueError("fold duration provenance record is invalid")
        record = row.get("record_id")
        patient = row.get("patient_id")
        if (
            not isinstance(record, str)
            or not record
            or record in records_by_id
            or record not in expected_records
            or not isinstance(patient, str)
            or not patient
        ):
            raise ValueError("fold duration provenance records are invalid")
        mask = row_records == record
        owners = set(row_patients[mask].tolist())
        points = row.get("points")
        duration = row.get("duration_seconds")
        try:
            source = _validated_provenance_indices(
                row.get("source_indices"), total_rows, "duration provenance source indices"
            )
        except ValueError as error:
            raise ValueError("fold duration provenance source indices are invalid") from error
        if (
            owners != {patient}
            or isinstance(points, (bool, np.bool_))
            or not isinstance(points, numbers.Integral)
            or int(points) != int(np.sum(mask))
            or not np.array_equal(np.sort(source), np.sort(indices[mask]))
            or isinstance(duration, (bool, np.bool_))
            or not isinstance(duration, numbers.Real)
            or not np.isfinite(duration)
            or float(duration) <= 0.0
            or int(np.floor(float(duration) + 1e-9)) != int(points)
        ):
            raise ValueError("fold duration provenance does not match held record rows")
        records_by_id[record] = {
            "patient_id": patient,
            "seconds": float(duration),
            "source_indices": np.sort(source),
            "points": int(points),
        }
    if set(records_by_id) != expected_records:
        raise ValueError("fold duration provenance records are incomplete")

    patients_by_id = {}
    for row in patient_rows:
        if not isinstance(row, dict):
            raise ValueError("fold duration provenance patient is invalid")
        patient = row.get("patient_id")
        record_ids = row.get("record_ids")
        if (
            not isinstance(patient, str)
            or not patient
            or patient in patients_by_id
            or patient not in expected_patients
            or not isinstance(record_ids, list)
            or not record_ids
            or len(set(record_ids)) != len(record_ids)
        ):
            raise ValueError("fold duration provenance patients are invalid")
        expected_owned = sorted(
            record
            for record, value in records_by_id.items()
            if value["patient_id"] == patient
        )
        mask = row_patients == patient
        try:
            source = _validated_provenance_indices(
                row.get("source_indices"), total_rows, "duration provenance source indices"
            )
        except ValueError as error:
            raise ValueError("fold duration provenance source indices are invalid") from error
        seconds = row.get("seconds")
        record_count = row.get("records")
        points = row.get("points")
        expected_seconds = sum(records_by_id[record]["seconds"] for record in expected_owned)
        if (
            sorted(record_ids) != expected_owned
            or not np.array_equal(np.sort(source), np.sort(indices[mask]))
            or isinstance(seconds, (bool, np.bool_))
            or not isinstance(seconds, numbers.Real)
            or not np.isfinite(seconds)
            or not np.isclose(float(seconds), expected_seconds, atol=1e-9, rtol=0.0)
            or isinstance(record_count, (bool, np.bool_))
            or not isinstance(record_count, numbers.Integral)
            or int(record_count) != len(expected_owned)
            or isinstance(points, (bool, np.bool_))
            or not isinstance(points, numbers.Integral)
            or int(points) != int(np.sum(mask))
        ):
            raise ValueError("fold duration provenance does not match held patient rows")
        patients_by_id[patient] = {
            "record_ids": expected_owned,
            "seconds": float(seconds),
            "source_indices": np.sort(source),
            "points": int(points),
        }
    if set(patients_by_id) != expected_patients:
        raise ValueError("fold duration provenance patients are incomplete")

    expected_totals = {
        "seconds": sum(value["seconds"] for value in records_by_id.values()),
        "records": len(records_by_id),
        "patients": len(patients_by_id),
        "points": int(indices.size),
    }
    for field in ("records", "patients", "points"):
        value = totals.get(field)
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, numbers.Integral)
            or int(value) != expected_totals[field]
        ):
            raise ValueError("fold duration provenance totals are invalid")
    seconds = totals.get("seconds")
    if (
        isinstance(seconds, (bool, np.bool_))
        or not isinstance(seconds, numbers.Real)
        or not np.isfinite(seconds)
        or not np.isclose(
            float(seconds), expected_totals["seconds"], atol=1e-9, rtol=0.0
        )
    ):
        raise ValueError("fold duration provenance totals are invalid")
    manifest_totals = manifest_entry.get("held_out_totals")
    if not isinstance(manifest_totals, dict):
        raise ValueError("manifest held-out totals are missing")
    manifest_seconds = manifest_totals.get("seconds")
    manifest_records = manifest_totals.get("records")
    if (
        isinstance(manifest_seconds, (bool, np.bool_))
        or not isinstance(manifest_seconds, numbers.Real)
        or not np.isfinite(manifest_seconds)
        or not np.isclose(
            float(manifest_seconds), expected_totals["seconds"], atol=1e-9, rtol=0.0
        )
        or isinstance(manifest_records, (bool, np.bool_))
        or not isinstance(manifest_records, numbers.Integral)
        or int(manifest_records) != expected_totals["records"]
    ):
        raise ValueError("fold duration provenance does not match manifest totals")
    return {"records": records_by_id, "patients": patients_by_id}


def _validated_fold_patient_metrics(
    result, indices, row_patients, row_records, total_rows, duration_provenance
):
    rows = result.per_patient_metrics
    if not isinstance(rows, list) or not rows:
        raise ValueError("fold patient metrics must be a non-empty list")
    expected_patients = set(row_patients.tolist())
    metric_patients = [
        row.get("patient_id") if isinstance(row, dict) else None for row in rows
    ]
    if (
        any(not isinstance(patient, str) or not patient for patient in metric_patients)
        or len(set(metric_patients)) != len(metric_patients)
        or set(metric_patients) != expected_patients
    ):
        raise ValueError("fold metric patients must exactly match held row patients")
    for row in rows:
        patient = row["patient_id"]
        mask = row_patients == patient
        expected_indices = np.sort(indices[mask])
        expected_records = sorted(set(row_records[mask].tolist()))
        points = row.get("points")
        if (
            isinstance(points, (bool, np.bool_))
            or not isinstance(points, numbers.Integral)
            or int(points) != int(np.sum(mask))
        ):
            raise ValueError(f"patient {patient} metric points do not match held rows")
        if "source_indices" in row:
            try:
                metric_indices = _validated_provenance_indices(
                    row["source_indices"], total_rows, "metric source indices"
                )
            except ValueError as error:
                raise ValueError(f"patient {patient} metric source indices are invalid") from error
            if not np.array_equal(np.sort(metric_indices), expected_indices):
                raise ValueError(
                    f"patient {patient} metric source indices do not match held rows"
                )
        else:
            provenance = row.get("source_provenance")
            payload = ",".join(str(int(value)) for value in expected_indices).encode("ascii")
            expected_provenance = {
                "count": int(expected_indices.size),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
            if provenance != expected_provenance:
                raise ValueError(
                    f"patient {patient} metric source provenance does not match held rows"
                )
        metric_records = row.get("record_ids")
        if (
            not isinstance(metric_records, list)
            or not metric_records
            or any(not isinstance(record, str) or not record for record in metric_records)
            or len(set(metric_records)) != len(metric_records)
            or sorted(metric_records) != expected_records
        ):
            raise ValueError(f"patient {patient} metric records do not match held rows")
        recording_seconds = row.get("recording_seconds")
        record_durations = row.get("record_durations_seconds")
        hours = row.get("hours")
        if (
            isinstance(recording_seconds, (bool, np.bool_))
            or not isinstance(recording_seconds, numbers.Real)
            or not np.isfinite(recording_seconds)
            or float(recording_seconds) <= 0.0
            or isinstance(hours, (bool, np.bool_))
            or not isinstance(hours, numbers.Real)
            or not np.isfinite(hours)
            or float(hours) <= 0.0
            or not np.isclose(
                float(hours) * 3600.0,
                float(recording_seconds),
                atol=1e-9,
                rtol=0.0,
            )
            or not isinstance(record_durations, dict)
            or set(record_durations) != set(expected_records)
        ):
            raise ValueError(f"patient {patient} metric exposure is invalid")
        for record, duration in record_durations.items():
            record_points = int(np.sum(mask & (row_records == record)))
            if (
                isinstance(duration, (bool, np.bool_))
                or not isinstance(duration, numbers.Real)
                or not np.isfinite(duration)
                or float(duration) <= 0.0
                or int(np.floor(float(duration) + 1e-9)) != record_points
            ):
                raise ValueError(f"patient {patient} metric exposure is invalid")
        if not np.isclose(
            sum(float(value) for value in record_durations.values()),
            float(recording_seconds),
            atol=1e-9,
            rtol=0.0,
        ):
            raise ValueError(f"patient {patient} metric exposure is invalid")
        trusted_patient = duration_provenance["patients"].get(patient)
        if trusted_patient is None or not np.isclose(
            float(recording_seconds),
            trusted_patient["seconds"],
            atol=1e-9,
            rtol=0.0,
        ):
            raise ValueError(f"patient {patient} metric duration provenance mismatch")
        for record, duration in record_durations.items():
            trusted_record = duration_provenance["records"].get(record)
            if trusted_record is None or not np.isclose(
                float(duration),
                trusted_record["seconds"],
                atol=1e-9,
                rtol=0.0,
            ):
                raise ValueError(
                    f"patient {patient} metric duration provenance mismatch"
                )
    return rows


def combine_outer_fold_results(results: list[OuterFoldResult], manifest: dict) -> dict:
    """Restore source order and pool fold/patient metrics without re-selection."""
    if not isinstance(results, list) or not results:
        raise ValueError("outer fold results must be a non-empty list")
    if any(not isinstance(result, OuterFoldResult) for result in results):
        raise ValueError("every result must be OuterFoldResult")
    if not isinstance(manifest, dict) or "outer_folds_count" not in manifest:
        raise ValueError("fold manifest is incomplete")
    fold_count = int(manifest["outer_folds_count"])
    if len(results) != fold_count or {result.outer_fold for result in results} != set(range(fold_count)):
        raise ValueError("outer fold results must cover every manifest fold exactly once")
    manifest_folds = manifest.get("outer_folds")
    if not isinstance(manifest_folds, list) or len(manifest_folds) != fold_count:
        raise ValueError("fold manifest outer entries are incomplete")
    manifest_by_fold = {
        entry.get("fold"): entry for entry in manifest_folds if isinstance(entry, dict)
    }
    if set(manifest_by_fold) != set(range(fold_count)):
        raise ValueError("fold manifest outer entries are incomplete")
    maximum = max(int(np.max(result.outer_source_indices)) for result in results)
    total_rows = maximum + 1
    score_count = np.zeros(total_rows, dtype=np.int16)
    outer_fold = np.full(total_rows, -1, dtype=np.int16)
    patients = np.full(total_rows, "", dtype=object)
    records = np.full(total_rows, "", dtype=object)
    starts = np.full(total_rows, np.nan, dtype=float)
    continuous = np.full(total_rows, np.nan, dtype=np.float32)
    tier10 = np.full(total_rows, np.nan, dtype=np.float32)
    tier30 = np.full(total_rows, np.nan, dtype=np.float32)
    tier90 = np.full(total_rows, np.nan, dtype=np.float32)
    all_patient_rows = []
    folds = []
    isolation_pass = True
    continuous_choices = []
    tier_choices = []
    fit_audits = {}
    for result in sorted(results, key=lambda value: value.outer_fold):
        fold = int(result.outer_fold)
        indices = _validated_provenance_indices(
            result.outer_source_indices, total_rows, f"outer fold {fold} source indices"
        )
        expected_held = set(
            manifest_by_fold[fold]["held_out_patients"]
        )
        if (
            len(result.outer_held_patients) != len(set(result.outer_held_patients))
            or set(result.outer_held_patients) != expected_held
        ):
            raise ValueError(f"outer fold {fold} held patients do not match manifest")
        vectors = (
            np.asarray(result.outer_patient_ids).astype(str),
            np.asarray(result.outer_record_ids).astype(str),
            np.asarray(result.outer_starts_seconds, dtype=float),
            _validated_probability_vector(result.continuous_prediction, indices.size, f"fold {fold} continuous"),
            _validated_probability_vector(result.tier10_probability, indices.size, f"fold {fold} tier10"),
            _validated_probability_vector(result.tier30_probability, indices.size, f"fold {fold} tier30"),
            _validated_probability_vector(result.tier90_probability, indices.size, f"fold {fold} tier90"),
        )
        if any(vector.shape != indices.shape for vector in vectors[:3]):
            raise ValueError(f"outer fold {fold} identity vectors are not aligned")
        if set(vectors[0]) != expected_held:
            raise ValueError(f"outer fold {fold} row patients do not match held patients")
        local_count = np.asarray(result.outer_score_count)
        if local_count.shape != indices.shape or not np.all(local_count == 1):
            raise ValueError(f"outer fold {fold} score count must equal one")
        if set(result.selection_patients) & expected_held:
            isolation_pass = False
        for audit in result.fit_audits:
            if set(audit.get("training_patients", ())) & expected_held:
                isolation_pass = False
        np.add.at(score_count, indices, 1)
        outer_fold[indices] = fold
        patients[indices], records[indices], starts[indices] = vectors[:3]
        continuous[indices], tier10[indices], tier30[indices], tier90[indices] = vectors[3:]
        duration_provenance = _validated_duration_provenance(
            result,
            indices,
            vectors[0],
            vectors[1],
            total_rows,
            manifest_by_fold[fold],
        )
        fold_patient_rows = _validated_fold_patient_metrics(
            result,
            indices,
            vectors[0],
            vectors[1],
            total_rows,
            duration_provenance,
        )
        all_patient_rows.extend(fold_patient_rows)
        aggregate = aggregate_patient_statistics(fold_patient_rows)
        fold_tier10 = _aggregate_tier(fold_patient_rows, "tier10")
        folds.append(
            {
                "outer_fold": fold,
                "tier30_reference": int(aggregate["reference"]),
                "tier30_detected": int(aggregate["detected"]),
                "tier30_false": int(aggregate["false"]),
                "tier30_sensitivity": aggregate["sensitivity"],
                "tier30_false_per_hour": aggregate["false_per_hour"],
                "tier10_reference": fold_tier10["reference"],
                "tier10_detected": fold_tier10["detected"],
                "continuous_mae": aggregate["mae"],
                "continuous_bias": aggregate["bias"],
                "continuous_selection": result.continuous_selection,
                "tier30_selection": result.tier30_selection,
                "selection_source": result.selection_source,
            }
        )
        fit_audits[fold] = result.fit_audits
        continuous_choice, tier_choice = _selection_identity(result)
        if continuous_choice is not None:
            continuous_choices.append(continuous_choice)
        if tier_choice is not None:
            tier_choices.append(tier_choice)
    if not np.all(score_count == 1):
        raise ValueError("every source row must be outer-scored exactly once")
    record_owner = {}
    last_start = {}
    for patient, record, start in zip(patients, records, starts):
        patient = str(patient)
        record = str(record)
        if not patient or not record:
            raise ValueError("combined patient and record identities must be non-empty")
        owner = record_owner.setdefault(record, patient)
        if owner != patient:
            raise ValueError(f"combined record {record!r} belongs to multiple patients")
        if record in last_start and float(start) <= last_start[record]:
            raise ValueError(f"combined record {record!r} times must increase")
        last_start[record] = float(start)
    patient_ids = [row["patient_id"] for row in all_patient_rows]
    if len(set(patient_ids)) != len(patient_ids):
        raise ValueError("each patient must have exactly one complete outer metric row")
    pooled = aggregate_patient_statistics(all_patient_rows)
    tier10_metrics = _aggregate_tier(all_patient_rows, "tier10")
    tier30_metrics = _aggregate_tier(all_patient_rows, "tier30")
    tier90_metrics = _aggregate_tier(all_patient_rows, "tier90")
    bootstrap = patient_cluster_bootstrap(
        all_patient_rows, samples=2000, random_state=42
    )
    tier30_metrics.update(
        {
            "wilson_lower": wilson_lower_bound(
                tier30_metrics["detected"], tier30_metrics["reference"], 0.90
            ),
            "poisson_upper": poisson_rate_upper_bound(
                tier30_metrics["false"], tier30_metrics["hours"], 0.90
            ),
            "bootstrap_sensitivity_p10": bootstrap["sensitivity"]["p10"],
            "bootstrap_false_p90": bootstrap["false_per_hour"]["p90"],
        }
    )
    continuous_metrics = {
        "points": int(pooled["points"]),
        "mae": pooled["mae"],
        "bias": pooled["bias"],
        "high_mae": pooled["high_mae"],
        "bootstrap_bias_low": bootstrap["bias"]["p05"],
        "bootstrap_bias_high": bootstrap["bias"]["p95"],
    }
    stable_continuous = (
        stable_choice(continuous_choices, required=4)
        if len(continuous_choices) == 5 else None
    )
    stable_tier = (
        stable_choice(tier_choices, required=4) if len(tier_choices) == 5 else None
    )
    stable_selection = (
        {"continuous": stable_continuous, "tier30": stable_tier}
        if stable_continuous is not None and stable_tier is not None
        else None
    )
    numeric_pass = bool(
        np.isfinite(continuous).all()
        and np.isfinite(tier10).all()
        and np.isfinite(tier30).all()
        and np.isfinite(tier90).all()
        and np.isfinite(starts).all()
        and np.all(tier10 + 1e-12 >= tier30)
        and np.all(tier30 + 1e-12 >= tier90)
    )
    combined = {
        "source_indices": np.arange(total_rows, dtype=np.int64),
        "outer_fold": outer_fold,
        "patient_ids": patients.astype(str),
        "record_ids": records.astype(str),
        "starts_seconds": starts,
        "continuous_prediction": continuous,
        "tier10_probability": tier10,
        "tier30_probability": tier30,
        "tier90_probability": tier90,
        "score_count": score_count.astype(np.int8),
        "continuous": continuous_metrics,
        "tier10": tier10_metrics,
        "tier30": tier30_metrics,
        "tier90": tier90_metrics,
        "folds": folds,
        "per_patient_metrics": all_patient_rows,
        "fit_audits": fit_audits,
        "stable_selection": stable_selection,
        "isolation_pass": isolation_pass,
        "numeric_pass": numeric_pass,
    }
    combined["acceptance_checks"] = nested_acceptance_checks(combined)
    return combined


def _finite_gate(container, key, predicate):
    if key not in container:
        return False
    value = container[key]
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        return False
    numeric = float(value)
    return bool(np.isfinite(numeric) and predicate(numeric))


def _valid_stable_selection(value):
    if not isinstance(value, dict) or set(value) != {"continuous", "tier30"}:
        return False
    continuous = value["continuous"]
    tier = value["tier30"]
    if (
        not isinstance(continuous, dict)
        or set(continuous) != {"name"}
        or continuous.get("name") not in {"identity", "intercept_only"}
        or not isinstance(tier, dict)
        or set(tier) != {
            "model_candidate", "threshold", "window_seconds", "k_seconds"
        }
        or tier.get("model_candidate") not in {
            "baseline_sampler",
            "episode_hard_negative_sampler",
        }
    ):
        return False
    threshold = tier["threshold"]
    window = tier["window_seconds"]
    k = tier["k_seconds"]
    if (
        isinstance(threshold, (bool, np.bool_))
        or not isinstance(threshold, numbers.Real)
        or not np.isfinite(threshold)
        or isinstance(window, (bool, np.bool_))
        or not isinstance(window, numbers.Integral)
        or isinstance(k, (bool, np.bool_))
        or not isinstance(k, numbers.Integral)
    ):
        return False
    identity = (float(threshold), int(window), int(k))
    registered = {
        (row["threshold"], row["window_seconds"], row["k_seconds"])
        for row in tier30_grid()
    }
    return identity in registered


def nested_acceptance_checks(combined: dict) -> dict[str, bool]:
    """Evaluate every section 10.2 gate fail-closed."""
    if not isinstance(combined, dict):
        combined = {}
    continuous = combined.get("continuous") if isinstance(combined.get("continuous"), dict) else {}
    tier10 = combined.get("tier10") if isinstance(combined.get("tier10"), dict) else {}
    tier30 = combined.get("tier30") if isinstance(combined.get("tier30"), dict) else {}
    folds = combined.get("folds") if isinstance(combined.get("folds"), list) else []
    bias_low = continuous.get("bootstrap_bias_low")
    bias_high = continuous.get("bootstrap_bias_high")
    bias_interval_ordered = bool(
        isinstance(bias_low, numbers.Real)
        and not isinstance(bias_low, (bool, np.bool_))
        and isinstance(bias_high, numbers.Real)
        and not isinstance(bias_high, (bool, np.bool_))
        and np.isfinite(bias_low)
        and np.isfinite(bias_high)
        and float(bias_low) <= float(bias_high)
    )
    checks = {
        "continuous_mae_at_most_0_060": _finite_gate(continuous, "mae", lambda value: 0.0 <= value <= 0.060),
        "continuous_absolute_bias_at_most_0_015": _finite_gate(continuous, "bias", lambda value: -1.0 <= value <= 1.0 and abs(value) <= 0.015),
        "continuous_absolute_bias_at_most_0_010": _finite_gate(continuous, "bias", lambda value: -1.0 <= value <= 1.0 and abs(value) <= 0.010),
        "continuous_bootstrap_bias_low_at_least_minus_0_015": bias_interval_ordered and _finite_gate(continuous, "bootstrap_bias_low", lambda value: -1.0 <= value <= 1.0 and value >= -0.015),
        "continuous_bootstrap_bias_high_at_most_0_015": bias_interval_ordered and _finite_gate(continuous, "bootstrap_bias_high", lambda value: -1.0 <= value <= 1.0 and value <= 0.015),
        "tier10_sensitivity_at_least_0_25": _finite_gate(tier10, "sensitivity", lambda value: 0.25 <= value <= 1.0),
        "tier10_false_per_hour_at_most_1_5": _finite_gate(tier10, "false_per_hour", lambda value: 0.0 <= value <= 1.5),
        "tier30_sensitivity_at_least_0_061": _finite_gate(tier30, "sensitivity", lambda value: 0.061 <= value <= 1.0),
        "tier30_false_per_hour_at_most_0_65": _finite_gate(tier30, "false_per_hour", lambda value: 0.0 <= value <= 0.65),
        "tier30_wilson_lower_at_least_0_061": _finite_gate(tier30, "wilson_lower", lambda value: 0.061 <= value <= 1.0),
        "tier30_poisson_upper_at_most_0_65": _finite_gate(tier30, "poisson_upper", lambda value: 0.0 <= value <= 0.65),
        "tier30_bootstrap_sensitivity_p10_at_least_0_061": _finite_gate(tier30, "bootstrap_sensitivity_p10", lambda value: 0.061 <= value <= 1.0),
        "tier30_bootstrap_false_p90_at_most_0_65": _finite_gate(tier30, "bootstrap_false_p90", lambda value: 0.0 <= value <= 0.65),
        "every_fold_has_tier30_reference_and_detection": bool(
            len(folds) == 5
            and all(
                isinstance(row, dict)
                and isinstance(row.get("tier30_reference"), (int, np.integer))
                and isinstance(row.get("tier30_detected"), (int, np.integer))
                and not isinstance(row.get("tier30_reference"), (bool, np.bool_))
                and not isinstance(row.get("tier30_detected"), (bool, np.bool_))
                and row["tier30_reference"] >= 1
                and row["tier30_detected"] >= 1
                for row in folds
            )
        ),
        "stable_selection": _valid_stable_selection(
            combined.get("stable_selection")
        ),
        "isolation_pass": combined.get("isolation_pass") is True,
        "numeric_pass": combined.get("numeric_pass") is True,
    }
    checks["all"] = all(checks.values())
    return checks
