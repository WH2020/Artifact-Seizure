"""Leakage-resistant, artifact-aware seizure detection utilities."""

from .contracts import WindowBatch
from .features import (
    CERIBELL_FEATURE_SCHEMA_ID,
    extract_ceribell_features,
    FEATURE_SCHEMA_ID,
    extract_robust_features,
)
from .metrics import (
    BinaryProbabilityMetrics,
    EventMetrics,
    WindowMetrics,
    event_metrics,
    probability_metrics,
    window_metrics,
)
from .postprocessing import AlarmConfig, Interval, build_alarm_intervals

__all__ = [
    "AlarmConfig",
    "BinaryProbabilityMetrics",
    "CERIBELL_FEATURE_SCHEMA_ID",
    "EventMetrics",
    "FEATURE_SCHEMA_ID",
    "Interval",
    "WindowBatch",
    "WindowMetrics",
    "build_alarm_intervals",
    "event_metrics",
    "extract_ceribell_features",
    "extract_robust_features",
    "probability_metrics",
    "window_metrics",
]
