import unittest
from unittest import mock

import numpy as np

from Seizure_Detection.optimized_pipeline.contracts import WindowBatch
from Seizure_Detection.optimized_pipeline.features import FEATURE_SCHEMA_ID
from Seizure_Detection.optimized_pipeline.metrics import probability_metrics
from Seizure_Detection.optimized_pipeline.train import train_integrated_detector


class _ColumnProbabilityModel:
    def __init__(self, column):
        self.column = column

    def fit(self, features, labels):
        return self

    def predict_proba(self, features):
        positive = np.clip(np.asarray(features)[:, self.column], 0.0, 1.0)
        return np.column_stack((1.0 - positive, positive))


def _batch(dataset, task):
    features = []
    labels = []
    patient_ids = []
    record_ids = []
    starts = []
    for patient_index in range(6):
        for window_index in range(12):
            if task == "seizure":
                label = int(window_index in (5, 6))
                seizure_probability = 0.95 if label else 0.02
                artifact_probability = 0.95 if window_index in (2, 9) else 0.02
            else:
                label = int(window_index in (1, 3, 8, 10))
                seizure_probability = 0.02
                artifact_probability = 0.95 if label else 0.02
            features.append((seizure_probability, artifact_probability))
            labels.append(label)
            patient_ids.append(f"{dataset}::p{patient_index}")
            record_ids.append("r")
            starts.append(float(window_index))
    return WindowBatch(
        features=np.asarray(features, dtype=np.float32),
        labels=np.asarray(labels, dtype=np.int8),
        patient_ids=np.asarray(patient_ids),
        record_ids=np.asarray(record_ids),
        starts_seconds=np.asarray(starts),
        window_seconds=1.0,
        feature_schema_id=FEATURE_SCHEMA_ID,
    )


class ProbabilityMetricTests(unittest.TestCase):
    def test_probability_metrics_include_ranking_calibration_and_threshold_metrics(self):
        metrics = probability_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
        self.assertEqual(metrics.windows, 4)
        self.assertEqual(metrics.positive_windows, 2)
        self.assertEqual(metrics.roc_auc, 1.0)
        self.assertEqual(metrics.average_precision, 1.0)
        self.assertLess(metrics.brier_score, 0.1)
        self.assertEqual(metrics.threshold_metrics.true_positives, 2)

    def test_single_class_probability_metrics_mark_ranking_metrics_unavailable(self):
        metrics = probability_metrics([0, 0], [0.1, 0.2])
        self.assertIsNone(metrics.roc_auc)
        self.assertIsNone(metrics.average_precision)


class IntegratedTrainingTests(unittest.TestCase):
    def test_integrated_training_freezes_two_configs_and_evaluates_both_tests(self):
        seizure = _batch("seizure", "seizure")
        artifact = _batch("artifact", "artifact")
        durations = {
            f"{patient_id}::r": 12.0 for patient_id in np.unique(seizure.patient_ids)
        }
        models = [_ColumnProbabilityModel(0), _ColumnProbabilityModel(1)]
        with mock.patch(
            "Seizure_Detection.optimized_pipeline.train.create_xgboost_classifier",
            side_effect=models,
        ):
            result = train_integrated_detector(
                seizure,
                artifact,
                durations,
                minimum_event_sensitivity=1.0,
                maximum_alarm_duty_cycle=0.5,
                early_detection_tolerance_seconds=0.0,
            )

        self.assertEqual(result.ungated_alarm_config.artifact_suppression, 0.0)
        self.assertEqual(result.test_event_metrics.events, 1)
        self.assertEqual(result.test_ungated_event_metrics.events, 1)
        self.assertEqual(result.artifact_test_probability_metrics.roc_auc, 1.0)
        for split in result.split_indices.values():
            self.assertFalse(set(split.train) & set(split.validation))
            self.assertFalse(set(split.train) & set(split.test))
            self.assertFalse(set(split.validation) & set(split.test))


if __name__ == "__main__":
    unittest.main()
