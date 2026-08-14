"""Two-stage candidate and confirmation seizure detector."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .calibration import PlattCalibrator
from .modeling import _positive_probability, create_xgboost_classifier
from .postprocessing import artifact_adjusted_probability


def _confirmation_training_indices(indices, labels, candidate_mask, random_state, max_samples=300_000):
    """Bound the 460-D confirmation matrix while preserving every positive row."""

    indices = np.asarray(indices, dtype=int)
    labels = np.asarray(labels, dtype=np.int8)
    eligible = indices[np.asarray(candidate_mask, dtype=bool)]
    positive = eligible[labels[eligible] == 1]
    negative = eligible[labels[eligible] == 0]
    if positive.size == 0 or negative.size == 0:
        return eligible
    rng = np.random.default_rng(random_state)
    available_negative = max(max_samples - positive.size, positive.size)
    if negative.size > available_negative:
        negative = rng.choice(negative, size=available_negative, replace=False)
    selected = np.concatenate([positive, negative])
    rng.shuffle(selected)
    return selected


@dataclass
class CascadeSeizureDetector:
    candidate_model: object
    confirmation_model: object
    feature_schema_id: str
    candidate_calibrator: PlattCalibrator
    confirmation_calibrator: PlattCalibrator
    candidate_threshold: float
    decision_threshold: float = 0.5
    artifact_model: object = None
    artifact_calibrator: PlattCalibrator = None
    artifact_feature_schema_id: str = "ceribell8_robust80_v1"
    artifact_suppression: float = 0.0
    seizure_override_threshold: float = 0.9

    def predict_probabilities(self, candidate_features, confirmation_features, feature_schema_id,
                              artifact_features=None, artifact_feature_schema_id=None):
        if feature_schema_id != self.feature_schema_id:
            raise ValueError(
                f"feature schema mismatch: expected {self.feature_schema_id}, got {feature_schema_id}"
            )
        candidate_features = np.asarray(candidate_features)
        confirmation_features = np.asarray(confirmation_features)
        if candidate_features.shape[0] != confirmation_features.shape[0]:
            raise ValueError("candidate and confirmation features must have the same row count")
        candidate_raw = _positive_probability(self.candidate_model, candidate_features)
        confirmation_raw = _positive_probability(self.confirmation_model, confirmation_features)
        confirmation_probability = self.confirmation_calibrator.transform(confirmation_raw)
        confirmed = candidate_raw >= self.candidate_threshold
        seizure_probability = np.where(confirmed, confirmation_probability, 0.0)
        if self.artifact_model is None:
            artifact_probability = np.zeros(candidate_features.shape[0], dtype=float)
        else:
            if artifact_features is None:
                artifact_features = candidate_features
            if artifact_feature_schema_id is not None and artifact_feature_schema_id != self.artifact_feature_schema_id:
                raise ValueError("artifact feature schema mismatch")
            raw_artifact = _positive_probability(self.artifact_model, artifact_features)
            calibrator = self.artifact_calibrator or PlattCalibrator()
            artifact_probability = calibrator.transform(raw_artifact)
        return seizure_probability, artifact_probability

    def save(self, output_directory):
        output_directory = Path(output_directory)
        output_directory.mkdir(parents=True, exist_ok=True)
        self.candidate_model.save_model(output_directory / "candidate_model.ubj")
        self.confirmation_model.save_model(output_directory / "confirmation_model.ubj")
        artifact_available = self.artifact_model is not None
        if artifact_available:
            self.artifact_model.save_model(output_directory / "artifact_model.ubj")
        metadata = {
            "format_version": 1,
            "detector_type": "two_stage_cascade",
            "feature_schema_id": self.feature_schema_id,
            "candidate_threshold": self.candidate_threshold,
            "decision_threshold": self.decision_threshold,
            "candidate_calibrator": self.candidate_calibrator.__dict__,
            "confirmation_calibrator": self.confirmation_calibrator.__dict__,
            "artifact_model_available": artifact_available,
            "artifact_feature_schema_id": self.artifact_feature_schema_id,
            "artifact_calibrator": (self.artifact_calibrator or PlattCalibrator()).__dict__,
            "artifact_suppression": self.artifact_suppression,
            "seizure_override_threshold": self.seizure_override_threshold,
        }
        (output_directory / "cascade_detector.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
        )

    @classmethod
    def load(cls, input_directory):
        from xgboost import XGBClassifier
        input_directory = Path(input_directory)
        metadata = json.loads((input_directory / "cascade_detector.json").read_text(encoding="utf-8"))
        candidate_model = XGBClassifier(); candidate_model.load_model(input_directory / "candidate_model.ubj")
        confirmation_model = XGBClassifier(); confirmation_model.load_model(input_directory / "confirmation_model.ubj")
        artifact_model = None
        if metadata.get("artifact_model_available") and (input_directory / "artifact_model.ubj").exists():
            artifact_model = XGBClassifier(); artifact_model.load_model(input_directory / "artifact_model.ubj")
        return cls(
            candidate_model=candidate_model,
            confirmation_model=confirmation_model,
            feature_schema_id=metadata["feature_schema_id"],
            candidate_calibrator=PlattCalibrator(**metadata["candidate_calibrator"]),
            confirmation_calibrator=PlattCalibrator(**metadata["confirmation_calibrator"]),
            candidate_threshold=float(metadata["candidate_threshold"]),
            decision_threshold=float(metadata.get("decision_threshold", 0.5)),
            artifact_model=artifact_model,
            artifact_calibrator=PlattCalibrator(**metadata.get("artifact_calibrator", {})),
            artifact_feature_schema_id=metadata.get("artifact_feature_schema_id", "ceribell8_robust80_v1"),
            artifact_suppression=float(metadata.get("artifact_suppression", 0.0)),
            seizure_override_threshold=float(metadata.get("seizure_override_threshold", 0.9)),
        )


def fit_cascade(
    candidate_features,
    confirmation_features,
    labels,
    train_indices,
    validation_indices,
    feature_schema_id,
    random_state=42,
    candidate_threshold=0.01,
    decision_threshold=0.5,
    candidate_model_parameters=None,
    confirmation_model_parameters=None,
):
    """Fit candidate and confirmation XGBoost models without using test data."""

    labels = np.asarray(labels, dtype=np.int8)
    candidate_features = np.asarray(candidate_features)
    confirmation_features = np.asarray(confirmation_features)
    if candidate_features.shape[0] != confirmation_features.shape[0]:
        raise ValueError("candidate and confirmation features must have the same row count")
    candidate_model = create_xgboost_classifier(
        labels[train_indices], random_state=random_state, **dict(candidate_model_parameters or {})
    )
    candidate_model.fit(candidate_features[train_indices], labels[train_indices])
    train_candidate_probability = _positive_probability(
        candidate_model, candidate_features[train_indices]
    )
    candidate_mask = train_candidate_probability >= candidate_threshold
    if np.unique(labels[train_indices][candidate_mask]).size < 2:
        candidate_mask = np.ones(train_indices.size, dtype=bool)
    confirmation_indices = _confirmation_training_indices(
        train_indices, labels, candidate_mask, random_state + 17
    )
    confirmation_model = create_xgboost_classifier(
        labels[confirmation_indices],
        random_state=random_state + 1,
        **dict(confirmation_model_parameters or {}),
    )
    confirmation_model.fit(confirmation_features[confirmation_indices], labels[confirmation_indices])
    candidate_calibrator = PlattCalibrator().fit(
        _positive_probability(candidate_model, candidate_features[validation_indices]),
        labels[validation_indices],
    )
    validation_candidate_mask = (
        _positive_probability(candidate_model, candidate_features[validation_indices])
        >= candidate_threshold
    )
    if np.unique(labels[validation_indices][validation_candidate_mask]).size >= 2:
        confirmation_calibrator = PlattCalibrator().fit(
            _positive_probability(
                confirmation_model, confirmation_features[validation_indices][validation_candidate_mask]
            ),
            labels[validation_indices][validation_candidate_mask],
        )
    else:
        confirmation_calibrator = PlattCalibrator()
    return CascadeSeizureDetector(
        candidate_model=candidate_model,
        confirmation_model=confirmation_model,
        feature_schema_id=feature_schema_id,
        candidate_calibrator=candidate_calibrator,
        confirmation_calibrator=confirmation_calibrator,
        candidate_threshold=float(candidate_threshold),
        decision_threshold=float(decision_threshold),
    )
