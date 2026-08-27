"""Audit-only wrappers around the validated weighted-BCE training paths."""

from __future__ import annotations

from typing import Mapping

from .convnext1d_end_to_end_single_fold_v2 import (
    train_model_from_sample_plan as _BASE_CONVNEXT_TRAINER,
)
from .convnext1d_end_to_end_single_fold_v3 import (
    train_model_from_sample_plan_buffered_v3 as _BASE_TRANSFORMER_TRAINER,
)


BCE_OBJECTIVE_NAME = "weighted_binary_cross_entropy_with_logits_v1"


def _with_bce_audit(
    raw: Mapping[str, object], *, schema_version: str
) -> dict[str, object]:
    if not isinstance(raw, Mapping):
        raise TypeError("base BCE trainer must return an audit mapping")
    if "training_objective" in raw or "base_training_schema_version" in raw:
        raise ValueError("base BCE training audit already contains objective metadata")
    result = dict(raw)
    base_schema = result.get("schema_version")
    result["schema_version"] = schema_version
    result["base_training_schema_version"] = (
        None if base_schema is None else str(base_schema)
    )
    result["training_objective"] = BCE_OBJECTIVE_NAME
    return result


def train_model_from_sample_plan_bce_audited_v1(*args, **kwargs) -> dict[str, object]:
    """Run the unchanged ConvNeXt BCE trainer and label its returned audit."""

    return _with_bce_audit(
        _BASE_CONVNEXT_TRAINER(*args, **kwargs),
        schema_version="convnext1d_bce_training_audit_v1",
    )


def train_model_from_sample_plan_buffered_bce_audited_v1(
    *args, **kwargs
) -> dict[str, object]:
    """Run the unchanged buffered Transformer BCE trainer and label its audit."""

    return _with_bce_audit(
        _BASE_TRANSFORMER_TRAINER(*args, **kwargs),
        schema_version="convnext1d_buffered_bce_training_audit_v1",
    )


__all__ = [
    "BCE_OBJECTIVE_NAME",
    "train_model_from_sample_plan_bce_audited_v1",
    "train_model_from_sample_plan_buffered_bce_audited_v1",
]
