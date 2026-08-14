"""Training helpers that keep fitting, calibration, and final testing separate."""

from dataclasses import dataclass

from .calibration import PlattCalibrator
from .metrics import event_metrics, labels_to_intervals, probability_metrics, window_metrics
from .modeling import ArtifactAwareDetector, create_xgboost_classifier
from .postprocessing import artifact_adjusted_probability, build_alarm_intervals
from .selection import select_alarm_config
from .splitting import grouped_train_validation_test_split


@dataclass(frozen=True)
class TrainingResult:
    detector: ArtifactAwareDetector
    split_indices: object
    validation_event_metrics: object
    validation_ungated_event_metrics: object
    ungated_alarm_config: object
    test_event_metrics: object
    test_ungated_event_metrics: object
    test_window_metrics: object
    test_ungated_window_metrics: object
    artifact_validation_probability_metrics: object
    artifact_test_probability_metrics: object


@dataclass(frozen=True)
class SeizureOnlyTrainingResult:
    detector: ArtifactAwareDetector
    split_indices: object
    validation_event_metrics: object
    test_event_metrics: object
    test_window_metrics: object


def _stream_ids(batch):
    return [f"{patient_id}::{record_id}" for patient_id, record_id in zip(batch.patient_ids, batch.record_ids)]


def _validation_durations(validation, record_durations_seconds):
    validation_streams = set(_stream_ids(validation))
    missing = validation_streams - set(record_durations_seconds)
    if missing:
        raise ValueError(
            "record_durations_seconds is missing validation streams: " + ", ".join(sorted(missing))
        )
    return {stream_id: float(record_durations_seconds[stream_id]) for stream_id in validation_streams}


def _evaluate_seizure_operating_point(
    detector,
    batch,
    record_durations_seconds,
    alarm_config,
    early_detection_tolerance_seconds,
):
    stream_ids = _stream_ids(batch)
    durations = _validation_durations(batch, record_durations_seconds)
    seizure_probability, artifact_probability = detector.predict_probabilities(
        batch.features, batch.feature_schema_id
    )
    alarms = build_alarm_intervals(
        seizure_probability,
        artifact_probability,
        stream_ids,
        batch.starts_seconds,
        batch.window_seconds,
        alarm_config,
    )
    events = labels_to_intervals(
        batch.labels, stream_ids, batch.starts_seconds, batch.window_seconds
    )
    adjusted_probability = artifact_adjusted_probability(
        seizure_probability,
        artifact_probability,
        artifact_suppression=alarm_config.artifact_suppression,
        seizure_override_threshold=alarm_config.seizure_override_threshold,
    )
    predictions = (adjusted_probability >= alarm_config.seizure_threshold).astype(int)
    return (
        event_metrics(
            events,
            alarms,
            durations,
            early_detection_tolerance_seconds,
        ),
        window_metrics(batch.labels, predictions),
    )


def train_integrated_detector(
    seizure_batch,
    artifact_batch,
    record_durations_seconds,
    split_unit="patient",
    random_state=42,
    minimum_event_sensitivity=0.8,
    maximum_alarm_duty_cycle=0.1,
    early_detection_tolerance_seconds=30.0,
    seizure_model_parameters=None,
    artifact_model_parameters=None,
    progress_callback=None,
):
    """Train both models, freeze validation settings, and evaluate each test once.

    Both datasets must be regenerated with the same feature schema. Artifact and
    seizure datasets can contain different patients, so their group splits are
    independent. The gated and ungated settings are both selected without test data.
    """

    if seizure_batch.feature_schema_id != artifact_batch.feature_schema_id:
        raise ValueError("artifact and seizure feature schemas must match")
    if seizure_batch.features.shape[1] != artifact_batch.features.shape[1]:
        raise ValueError("artifact and seizure feature dimensions must match")
    if seizure_batch.window_seconds != artifact_batch.window_seconds:
        raise ValueError("artifact and seizure window durations must match")
    overlapping_patients = set(seizure_batch.patient_ids) & set(artifact_batch.patient_ids)
    if overlapping_patients:
        raise ValueError(
            "patient IDs overlap across datasets; prefix IDs with a dataset namespace: "
            + ", ".join(sorted(overlapping_patients)[:5])
        )

    def notify(message):
        if progress_callback is not None:
            progress_callback(message)

    notify("creating independent patient-level seizure and artifact splits")
    seizure_split = grouped_train_validation_test_split(
        seizure_batch.group_ids(split_unit),
        labels=seizure_batch.labels,
        random_state=random_state,
    )
    artifact_split = grouped_train_validation_test_split(
        artifact_batch.group_ids(split_unit),
        labels=artifact_batch.labels,
        random_state=random_state,
    )

    notify("fitting seizure XGBoost model")
    seizure_model = create_xgboost_classifier(
        seizure_batch.labels[seizure_split.train],
        random_state=random_state,
        **dict(seizure_model_parameters or {}),
    )
    seizure_model.fit(
        seizure_batch.features[seizure_split.train], seizure_batch.labels[seizure_split.train]
    )
    notify("fitting artifact XGBoost model")
    artifact_model = create_xgboost_classifier(
        artifact_batch.labels[artifact_split.train],
        random_state=random_state,
        **dict(artifact_model_parameters or {}),
    )
    artifact_model.fit(
        artifact_batch.features[artifact_split.train], artifact_batch.labels[artifact_split.train]
    )

    notify("fitting validation-only Platt calibrators")
    seizure_calibrator = PlattCalibrator().fit(
        seizure_model.predict_proba(seizure_batch.features[seizure_split.validation])[:, 1],
        seizure_batch.labels[seizure_split.validation],
    )
    artifact_validation = artifact_batch.subset(artifact_split.validation)
    artifact_validation_raw_probability = artifact_model.predict_proba(
        artifact_validation.features
    )[:, 1]
    artifact_calibrator = PlattCalibrator().fit(
        artifact_validation_raw_probability,
        artifact_validation.labels,
    )
    artifact_validation_probability = artifact_calibrator.transform(
        artifact_validation_raw_probability
    )

    validation = seizure_batch.subset(seizure_split.validation)
    validation_stream_ids = _stream_ids(validation)
    validation_durations = _validation_durations(validation, record_durations_seconds)
    seizure_probability = seizure_calibrator.transform(
        seizure_model.predict_proba(validation.features)[:, 1]
    )
    # The artifact model is applied to the same seizure validation windows.
    artifact_probability = artifact_calibrator.transform(
        artifact_model.predict_proba(validation.features)[:, 1]
    )
    notify("selecting artifact-aware alarm configuration on CHB-MIT validation")
    alarm_config, validation_metrics = select_alarm_config(
        validation.labels,
        seizure_probability,
        artifact_probability,
        validation_stream_ids,
        validation.starts_seconds,
        validation.window_seconds,
        validation_durations,
        minimum_event_sensitivity=minimum_event_sensitivity,
        maximum_alarm_duty_cycle=maximum_alarm_duty_cycle,
        early_detection_tolerance_seconds=early_detection_tolerance_seconds,
    )
    notify("selecting ungated comparator configuration on CHB-MIT validation")
    ungated_alarm_config, validation_ungated_metrics = select_alarm_config(
        validation.labels,
        seizure_probability,
        artifact_probability,
        validation_stream_ids,
        validation.starts_seconds,
        validation.window_seconds,
        validation_durations,
        minimum_event_sensitivity=minimum_event_sensitivity,
        maximum_alarm_duty_cycle=maximum_alarm_duty_cycle,
        early_detection_tolerance_seconds=early_detection_tolerance_seconds,
        artifact_suppressions=(0.0,),
    )

    detector = ArtifactAwareDetector(
        seizure_model=seizure_model,
        artifact_model=artifact_model,
        feature_schema_id=seizure_batch.feature_schema_id,
        seizure_calibrator=seizure_calibrator,
        artifact_calibrator=artifact_calibrator,
        alarm_config=alarm_config,
    )
    notify("evaluating frozen configurations on CHB-MIT and TUAR test splits")
    test = seizure_batch.subset(seizure_split.test)
    test_event_metrics, test_window_metrics = _evaluate_seizure_operating_point(
        detector,
        test,
        record_durations_seconds,
        alarm_config,
        early_detection_tolerance_seconds,
    )
    test_ungated_event_metrics, test_ungated_window_metrics = _evaluate_seizure_operating_point(
        detector,
        test,
        record_durations_seconds,
        ungated_alarm_config,
        early_detection_tolerance_seconds,
    )
    artifact_test = artifact_batch.subset(artifact_split.test)
    artifact_test_probability = artifact_calibrator.transform(
        artifact_model.predict_proba(artifact_test.features)[:, 1]
    )
    notify("training and held-out evaluation complete")
    return TrainingResult(
        detector=detector,
        split_indices={"seizure": seizure_split, "artifact": artifact_split},
        validation_event_metrics=validation_metrics,
        validation_ungated_event_metrics=validation_ungated_metrics,
        ungated_alarm_config=ungated_alarm_config,
        test_event_metrics=test_event_metrics,
        test_ungated_event_metrics=test_ungated_event_metrics,
        test_window_metrics=test_window_metrics,
        test_ungated_window_metrics=test_ungated_window_metrics,
        artifact_validation_probability_metrics=probability_metrics(
            artifact_validation.labels, artifact_validation_probability
        ),
        artifact_test_probability_metrics=probability_metrics(
            artifact_test.labels, artifact_test_probability
        ),
    )


def train_seizure_only_detector(
    seizure_batch,
    record_durations_seconds,
    split_unit="patient",
    random_state=42,
    minimum_event_sensitivity=0.8,
    maximum_alarm_duty_cycle=0.1,
    early_detection_tolerance_seconds=30.0,
    seizure_model_parameters=None,
):
    """Train, calibrate, select an operating point, and evaluate once on test."""

    split = grouped_train_validation_test_split(
        seizure_batch.group_ids(split_unit),
        labels=seizure_batch.labels,
        random_state=random_state,
    )
    model = create_xgboost_classifier(
        seizure_batch.labels[split.train],
        random_state=random_state,
        **dict(seizure_model_parameters or {}),
    )
    model.fit(seizure_batch.features[split.train], seizure_batch.labels[split.train])

    validation = seizure_batch.subset(split.validation)
    calibrator = PlattCalibrator().fit(
        model.predict_proba(validation.features)[:, 1], validation.labels
    )
    validation_probability = calibrator.transform(
        model.predict_proba(validation.features)[:, 1]
    )
    validation_stream_ids = _stream_ids(validation)
    validation_durations = _validation_durations(validation, record_durations_seconds)
    alarm_config, validation_metrics = select_alarm_config(
        validation.labels,
        validation_probability,
        artifact_probability=[0.0] * validation.size,
        record_ids=validation_stream_ids,
        starts_seconds=validation.starts_seconds,
        window_seconds=validation.window_seconds,
        record_durations_seconds=validation_durations,
        minimum_event_sensitivity=minimum_event_sensitivity,
        maximum_alarm_duty_cycle=maximum_alarm_duty_cycle,
        early_detection_tolerance_seconds=early_detection_tolerance_seconds,
        artifact_suppressions=(0.0,),
    )

    detector = ArtifactAwareDetector(
        seizure_model=model,
        artifact_model=None,
        feature_schema_id=seizure_batch.feature_schema_id,
        seizure_calibrator=calibrator,
        artifact_calibrator=PlattCalibrator(),
        alarm_config=alarm_config,
    )
    test = seizure_batch.subset(split.test)
    test_stream_ids = _stream_ids(test)
    test_durations = _validation_durations(test, record_durations_seconds)
    test_probability, artifact_probability = detector.predict_probabilities(
        test.features, test.feature_schema_id
    )
    test_alarms = build_alarm_intervals(
        test_probability,
        artifact_probability,
        test_stream_ids,
        test.starts_seconds,
        test.window_seconds,
        alarm_config,
    )
    test_events = labels_to_intervals(
        test.labels, test_stream_ids, test.starts_seconds, test.window_seconds
    )
    test_event_metrics = event_metrics(
        test_events,
        test_alarms,
        test_durations,
        early_detection_tolerance_seconds,
    )
    test_window_predictions = (test_probability >= alarm_config.seizure_threshold).astype(int)
    return SeizureOnlyTrainingResult(
        detector=detector,
        split_indices=split,
        validation_event_metrics=validation_metrics,
        test_event_metrics=test_event_metrics,
        test_window_metrics=window_metrics(test.labels, test_window_predictions),
    )
