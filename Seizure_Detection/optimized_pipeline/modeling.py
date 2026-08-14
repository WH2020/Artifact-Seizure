"""Optional XGBoost training helpers and the integrated detector."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .calibration import PlattCalibrator
from .postprocessing import AlarmConfig, build_alarm_intervals


def _positive_probability(model, features):
    probabilities = np.asarray(model.predict_proba(features), dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] != 2:
        raise ValueError("model.predict_proba must return shape (windows, 2)")
    return probabilities[:, 1]


def create_xgboost_classifier(labels, random_state=42, **overrides):
    try:
        from xgboost import XGBClassifier
    except ImportError as error:
        raise RuntimeError(
            "XGBoost is required for training. Activate the project environment or install xgboost."
        ) from error

    labels = np.asarray(labels)
    negatives = max(int(np.sum(labels == 0)), 1)
    positives = max(int(np.sum(labels == 1)), 1)
    parameters = {
        "n_estimators": 300,
        "max_depth": 3,
        "learning_rate": 0.05,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": negatives / positives,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "random_state": random_state,
        "n_jobs": -1,
    }
    parameters.update(overrides)
    return XGBClassifier(**parameters)


@dataclass
class ArtifactAwareDetector:
    seizure_model: object
    artifact_model: object
    feature_schema_id: str
    seizure_calibrator: PlattCalibrator
    artifact_calibrator: PlattCalibrator
    alarm_config: AlarmConfig

    def predict_probabilities(self, features, feature_schema_id):
        if feature_schema_id != self.feature_schema_id:
            raise ValueError(
                f"feature schema mismatch: expected {self.feature_schema_id}, got {feature_schema_id}"
            )
        seizure = self.seizure_calibrator.transform(_positive_probability(self.seizure_model, features))
        if self.artifact_model is None:
            artifact = np.zeros(features.shape[0], dtype=float)
        else:
            artifact = self.artifact_calibrator.transform(
                _positive_probability(self.artifact_model, features)
            )
        return seizure, artifact

    def predict_alarms(self, features, feature_schema_id, stream_ids, starts_seconds, window_seconds):
        """Predict alarms for globally unique stream IDs such as patient::record."""
        seizure, artifact = self.predict_probabilities(features, feature_schema_id)
        return build_alarm_intervals(
            seizure,
            artifact,
            stream_ids,
            starts_seconds,
            window_seconds,
            self.alarm_config,
        )

    def save(self, output_directory):
        output_directory = Path(output_directory)
        output_directory.mkdir(parents=True, exist_ok=True)
        self.seizure_model.save_model(output_directory / "seizure_model.ubj")
        artifact_available = self.artifact_model is not None
        if artifact_available:
            self.artifact_model.save_model(output_directory / "artifact_model.ubj")
        metadata = {
            "format_version": 1,
            "feature_schema_id": self.feature_schema_id,
            "artifact_model_available": artifact_available,
            "seizure_calibrator": {
                "slope": self.seizure_calibrator.slope,
                "intercept": self.seizure_calibrator.intercept,
                "fitted": self.seizure_calibrator.fitted,
            },
            "artifact_calibrator": {
                "slope": self.artifact_calibrator.slope,
                "intercept": self.artifact_calibrator.intercept,
                "fitted": self.artifact_calibrator.fitted,
            },
            "alarm_config": self.alarm_config.__dict__,
        }
        (output_directory / "detector.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
        )

    @classmethod
    def load(cls, input_directory):
        try:
            from xgboost import XGBClassifier
        except ImportError as error:
            raise RuntimeError("XGBoost is required to load a trained detector") from error

        input_directory = Path(input_directory)
        metadata = json.loads((input_directory / "detector.json").read_text(encoding="utf-8"))
        if metadata.get("format_version") != 1:
            raise ValueError("unsupported detector format version")
        seizure_model = XGBClassifier()
        seizure_model.load_model(input_directory / "seizure_model.ubj")
        artifact_model = None
        if metadata["artifact_model_available"]:
            artifact_model = XGBClassifier()
            artifact_model.load_model(input_directory / "artifact_model.ubj")

        seizure_calibrator = PlattCalibrator(**metadata["seizure_calibrator"])
        artifact_calibrator = PlattCalibrator(**metadata["artifact_calibrator"])
        return cls(
            seizure_model=seizure_model,
            artifact_model=artifact_model,
            feature_schema_id=metadata["feature_schema_id"],
            seizure_calibrator=seizure_calibrator,
            artifact_calibrator=artifact_calibrator,
            alarm_config=AlarmConfig(**metadata["alarm_config"]),
        )
