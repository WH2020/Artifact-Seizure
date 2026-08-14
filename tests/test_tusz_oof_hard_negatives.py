import csv
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Seizure_Detection"))

from optimized_pipeline.contracts import WindowBatch
from optimized_pipeline.postprocessing import Interval
from train_tusz_oof_hard_negatives import (
    HardNegativeSegment,
    _configurations,
    _fingerprint,
    _validated_split_event_file,
    artifact_segment_stratification,
    assert_oof_patient_isolation,
    build_nested_hard_negative_segments,
    distance_from_seizure_intervals,
    find_hard_negative_segments,
    limit_hard_negative_segments,
    make_patient_folds,
    verify_frozen_fingerprints,
    write_rejection_manifest,
)


def _batch(patient_ids, record_ids, starts, labels=None):
    size = len(starts)
    return WindowBatch(
        features=np.zeros((size, 80), dtype=np.float32),
        labels=np.zeros(size, dtype=np.int8) if labels is None else labels,
        patient_ids=np.asarray(patient_ids),
        record_ids=np.asarray(record_ids),
        starts_seconds=np.asarray(starts, dtype=float),
        window_seconds=1.0,
        feature_schema_id="ceribell8_robust80_v1",
    )


class PatientOOFIsolationTests(unittest.TestCase):
    def test_five_folds_keep_every_patient_whole_and_unseen(self):
        patients = np.repeat([f"p{value}" for value in range(10)], [2] * 10)
        folds = make_patient_folds(patients, folds=5, random_state=7)
        for patient in np.unique(patients):
            self.assertEqual(np.unique(folds[patients == patient]).size, 1)
        training = {
            fold: sorted(set(patients[folds != fold])) for fold in range(5)
        }
        self.assertTrue(assert_oof_patient_isolation(patients, folds, training))

    def test_oof_audit_rejects_patient_seen_by_scoring_model(self):
        patients = np.asarray(["a", "a", "b", "b"])
        folds = np.asarray([0, 0, 1, 1])
        with self.assertRaisesRegex(ValueError, "leakage"):
            assert_oof_patient_isolation(
                patients, folds, {0: ["a", "b"], 1: ["a"]}
            )

    def test_nested_mining_excludes_each_outer_held_out_fold(self):
        patients = np.repeat([f"p{value}" for value in range(10)], 3)
        records = np.repeat([f"r{value}" for value in range(10)], 3)
        starts = np.tile(np.arange(3), 10)
        batch = _batch(patients, records, starts)
        outer_folds = make_patient_folds(patients, folds=5, random_state=7)
        observed_mining_patient_sets = []

        def fake_inner_oof(inner_batch, labels, fold_ids, **kwargs):
            observed_mining_patient_sets.append(set(inner_batch.patient_ids))
            return np.full(inner_batch.size, 0.9, dtype=np.float32), []

        with patch(
            "train_tusz_oof_hard_negatives.fit_patient_oof_probabilities",
            side_effect=fake_inner_oof,
        ):
            segments, _ = build_nested_hard_negative_segments(
                batch,
                np.zeros(batch.size, dtype=np.int8),
                outer_folds,
                [],
                [0.5],
                n_estimators=1,
            )

        self.assertEqual(len(observed_mining_patient_sets), 5)
        for outer_fold, mining_patients in enumerate(observed_mining_patient_sets):
            held_out = set(patients[outer_folds == outer_fold])
            self.assertFalse(held_out & mining_patients)
            segment_patients = {
                segment.patient_id for segment in segments[0.5][outer_fold]
            }
            self.assertFalse(held_out & segment_patients)


class HardNegativeMiningTests(unittest.TestCase):
    def test_candidate_grid_includes_an_unmodified_control(self):
        args = SimpleNamespace(
            hard_negative_record_limits=None,
            hard_negative_patient_limits=None,
            hard_negative_weights=None,
            hard_negative_presets=("0:0:1", "3:15:1"),
            mining_score_thresholds=(0.5,),
        )
        configs = list(_configurations(args))
        self.assertEqual(configs[0].maximum_segments_per_record, 0)
        self.assertEqual(configs[0].maximum_segments_per_patient, 0)
        self.assertEqual(configs[0].hard_negative_weight, 1.0)

    def test_distance_uses_window_to_event_gap_at_exact_boundary(self):
        batch = _batch(["p"] * 80, ["r"] * 80, np.arange(80))
        distance = distance_from_seizure_intervals(
            batch, [Interval("r", 40.0, 45.0)]
        )
        self.assertEqual(distance[9], 30.0)   # [9, 10) to onset 40
        self.assertEqual(distance[10], 29.0)
        self.assertEqual(distance[74], 29.0)  # offset 45 to [74, 75)
        self.assertEqual(distance[75], 30.0)
        self.assertEqual(distance[40], 0.0)

    def test_distance_accepts_the_merged_event_row_contract(self):
        batch = _batch(["p"] * 80, ["r"] * 80, np.arange(80))
        distance = distance_from_seizure_intervals(
            batch,
            [{"patient_id": "p", "record_id": "r", "interval": Interval("r", 40, 45)}],
        )
        self.assertEqual(distance[9], 30.0)
        self.assertEqual(distance[40], 0.0)

    def test_only_complete_three_second_record_local_runs_are_mined(self):
        batch = _batch(
            ["p"] * 8,
            ["r"] * 4 + ["s"] * 4,
            [0, 1, 2, 3, 0, 1, 2, 3],
        )
        scores = np.asarray([0.8, 0.8, 0.1, 0.1, 0.9, 0.9, 0.9, 0.1])
        segments = find_hard_negative_segments(
            batch,
            np.zeros(8, dtype=np.int8),
            scores,
            [],
            score_threshold=0.5,
            minimum_contiguous_seconds=3.0,
        )
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].record_id, "s")
        self.assertEqual(segments[0].source_indices, (4, 5, 6))

    def test_label_and_thirty_second_distance_are_both_required(self):
        labels = np.zeros(80, dtype=np.int8)
        labels[40:45] = 1
        batch = _batch(["p"] * 80, ["r"] * 80, np.arange(80), labels)
        scores = np.ones(80)
        segments = find_hard_negative_segments(
            batch, labels, scores, [Interval("r", 40.0, 45.0)], 0.5
        )
        selected = {index for segment in segments for index in segment.source_indices}
        self.assertIn(9, selected)
        self.assertNotIn(10, selected)
        self.assertNotIn(40, selected)
        self.assertNotIn(74, selected)
        self.assertIn(75, selected)

    def test_record_and_patient_segment_limits_are_both_enforced(self):
        def segment(patient, record, start, score):
            return HardNegativeSegment(
                patient, record, start, start + 3, (int(start),), score, score, 30
            )

        segments = [
            segment("p", "r1", 0, 0.99),
            segment("p", "r1", 10, 0.98),
            segment("p", "r2", 20, 0.97),
            segment("q", "r3", 30, 0.96),
        ]
        selected = limit_hard_negative_segments(segments, 1, 2)
        self.assertEqual(
            [(item.patient_id, item.record_id) for item in selected],
            [("p", "r1"), ("p", "r2"), ("q", "r3")],
        )

    def test_long_run_is_capped_at_thirty_seconds_around_peak(self):
        size = 100
        batch = _batch(["p"] * size, ["r"] * size, np.arange(size))
        scores = np.full(size, 0.8)
        scores[50] = 0.99
        segments = find_hard_negative_segments(
            batch,
            np.zeros(size, dtype=np.int8),
            scores,
            [],
            score_threshold=0.5,
            maximum_segment_seconds=30.0,
        )
        self.assertEqual(len(segments), 1)
        self.assertEqual(len(segments[0].source_indices), 30)
        self.assertIn(50, segments[0].source_indices)

    def test_artifact_strata_are_diagnostic_only(self):
        segments = [
            HardNegativeSegment("p", "r", 0, 3, (0, 1, 2), 0.9, 0.9, 30)
        ]
        result = artifact_segment_stratification(
            segments, np.asarray([0.8, 0.7, 0.9])
        )
        self.assertEqual(result["status"], "diagnostic_only")
        self.assertFalse(result["used_for_selection_or_suppression"])
        self.assertEqual(
            result["strata_by_mean_calibrated_artifact_probability"]["high_ge_0_67"],
            1,
        )


class DataIsolationManifestTests(unittest.TestCase):
    def test_frozen_fingerprint_verification_detects_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bound.bin"
            path.write_bytes(b"before")
            fingerprint = _fingerprint(path)
            protocol = {
                "source": fingerprint,
                "train_input_fingerprints": {},
                "source_dependencies": {},
                "frozen_artifacts": {},
            }
            self.assertTrue(verify_frozen_fingerprints(protocol))
            path.write_bytes(b"after")
            with self.assertRaisesRegex(ValueError, "fingerprint changed"):
                verify_frozen_fingerprints(protocol)

    def test_split_event_csv_rejects_an_eval_row(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.csv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["split", "record_id"])
                writer.writeheader()
                writer.writerow({"split": "train", "record_id": "r"})
                writer.writerow({"split": "eval", "record_id": "e"})
            with self.assertRaisesRegex(ValueError, "only 'train'"):
                _validated_split_event_file(path, "train")

    def test_rejection_manifest_records_no_eval_access(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train.bin"
            train.write_bytes(b"train")
            manifest = write_rejection_manifest(
                root / "output", "gate failure", {"train_data": train}
            )
            audit = manifest["data_access_audit"]
            self.assertFalse(audit["eval_npz_loaded"])
            self.assertFalse(audit["eval_events_loaded"])
            self.assertFalse(audit["historical_eval_metrics_read"])
            persisted = json.loads(
                (root / "output" / "run_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(persisted["status"], "rejected; eval not loaded")
            self.assertIn("command", persisted)
            self.assertIn("source", persisted)
            self.assertIn("source_dependencies", persisted)

    def test_rejection_manifest_refuses_eval_input_before_file_access(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "does-not-exist.npz"
            with self.assertRaisesRegex(ValueError, "refuses eval"):
                write_rejection_manifest(
                    Path(directory) / "output",
                    "failure",
                    {"eval_data": missing},
                )


if __name__ == "__main__":
    unittest.main()
