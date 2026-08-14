"""Data contracts shared by training, validation, and inference."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WindowBatch:
    """A feature matrix with enough identity and timing data for safe evaluation."""

    features: np.ndarray
    labels: np.ndarray
    patient_ids: np.ndarray
    record_ids: np.ndarray
    starts_seconds: np.ndarray
    window_seconds: float
    feature_schema_id: str

    def __post_init__(self):
        features = np.asarray(self.features)
        labels = np.asarray(self.labels)
        patient_ids = np.asarray(self.patient_ids)
        record_ids = np.asarray(self.record_ids)
        starts_seconds = np.asarray(self.starts_seconds, dtype=float)

        if features.ndim != 2:
            raise ValueError("features must have shape (windows, features)")
        size = features.shape[0]
        for name, values in (
            ("labels", labels),
            ("patient_ids", patient_ids),
            ("record_ids", record_ids),
            ("starts_seconds", starts_seconds),
        ):
            if values.ndim != 1 or values.shape[0] != size:
                raise ValueError(f"{name} must be one-dimensional with {size} rows")
        if not np.isin(labels, [0, 1]).all():
            raise ValueError("labels must contain only 0 and 1")
        if not np.isfinite(features).all() or not np.isfinite(starts_seconds).all():
            raise ValueError("features and starts_seconds must be finite")
        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        if not self.feature_schema_id:
            raise ValueError("feature_schema_id is required")

        object.__setattr__(self, "features", features)
        object.__setattr__(self, "labels", labels.astype(np.int8, copy=False))
        object.__setattr__(self, "patient_ids", patient_ids.astype(str))
        object.__setattr__(self, "record_ids", record_ids.astype(str))
        object.__setattr__(self, "starts_seconds", starts_seconds)

    @property
    def size(self):
        return self.features.shape[0]

    def group_ids(self, unit="patient"):
        if unit == "patient":
            return self.patient_ids
        if unit == "record":
            return np.char.add(np.char.add(self.patient_ids, "::"), self.record_ids)
        raise ValueError("unit must be 'patient' or 'record'")

    def subset(self, indices):
        indices = np.asarray(indices, dtype=int)
        return WindowBatch(
            features=self.features[indices],
            labels=self.labels[indices],
            patient_ids=self.patient_ids[indices],
            record_ids=self.record_ids[indices],
            starts_seconds=self.starts_seconds[indices],
            window_seconds=self.window_seconds,
            feature_schema_id=self.feature_schema_id,
        )

    @classmethod
    def from_npz(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(
                features=data["features"],
                labels=data["labels"],
                patient_ids=data["patient_ids"],
                record_ids=data["record_ids"],
                starts_seconds=data["starts_seconds"],
                window_seconds=float(data["window_seconds"]),
                feature_schema_id=str(data["feature_schema_id"]),
            )

    def to_npz(self, path):
        np.savez_compressed(
            path,
            features=self.features,
            labels=self.labels,
            patient_ids=self.patient_ids,
            record_ids=self.record_ids,
            starts_seconds=self.starts_seconds,
            window_seconds=np.asarray(self.window_seconds),
            feature_schema_id=np.asarray(self.feature_schema_id),
        )
