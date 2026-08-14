import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Seizure_Detection"))

from train_tusz_tiered_burden_heads import (
    _fingerprint,
    _freeze_token,
    _build_probability_notifications_many,
    _parse_args,
    _write_train_stage_rejection_manifest,
    _write_manifest,
    balanced_class_weight,
    benchmark_acceptance_checks,
    build_probability_notifications,
    enforce_ordinal_probabilities,
    fit_patient_oof_tier_probabilities,
    ordered_tier_output,
    select_joint_thresholds,
    validate_patient_folds,
    verify_frozen_fingerprints,
)


class FoldAndWeightTests(unittest.TestCase):
    def test_patient_cannot_span_oof_folds(self):
        with self.assertRaisesRegex(ValueError, "multiple OOF folds"):
            validate_patient_folds(["p", "p", "a", "b", "c", "d"], [0, 1, 1, 2, 3, 4])

    def test_balanced_class_weight_uses_negative_positive_ratio(self):
        weight, counts = balanced_class_weight([0, 0, 0, 1])
        self.assertEqual(weight, 3.0)
        self.assertEqual(counts, {"positive_rows": 1, "negative_rows": 3})
        with self.assertRaisesRegex(ValueError, "both classes"):
            balanced_class_weight([0, 0])

    def test_oof_models_never_train_on_scored_patient(self):
        patients = np.repeat(np.asarray(["p0", "p1", "p2", "p3", "p4"]), 12)
        folds = np.repeat(np.arange(5), 12)
        target = np.tile(np.linspace(0.0, 1.0, 12), 5)
        features = np.column_stack([target] * 13).astype(np.float32)

        class Model:
            def __init__(self, probability):
                self.probability = probability

            def fit(self, features, labels):
                self.probability = float(np.mean(labels))

            def predict_proba(self, features):
                p = np.full(features.shape[0], self.probability)
                return np.column_stack((1.0 - p, p))

        def factory(labels, random_state, n_estimators, max_depth, weight):
            return Model(float(np.mean(labels)))

        probability, audit = fit_patient_oof_tier_probabilities(
            features, target, patients, folds, maximum_rows_per_patient=12,
            n_estimators=1, max_depth=1, model_factory=factory,
        )
        self.assertEqual(probability.shape, (60, 3))
        self.assertTrue(np.isfinite(probability).all())
        self.assertEqual(len(audit), 15)
        for item in audit:
            self.assertFalse(set(item["training_patients"]) & set(item["scored_patients"]))


class OrdinalAndSelectionTests(unittest.TestCase):
    def test_ordinal_projection_and_public_output_order(self):
        raw = np.asarray([[0.2, 0.8, 0.5], [0.9, 0.2, 0.7], [0.8, 0.5, 0.1]])
        ordered, audit = enforce_ordinal_probabilities(raw)
        self.assertTrue(np.all(ordered[:, 0] >= ordered[:, 1]))
        self.assertTrue(np.all(ordered[:, 1] >= ordered[:, 2]))
        self.assertEqual(audit["raw_violation_rows"], 2)
        public, _ = ordered_tier_output(raw)
        self.assertEqual(list(public), [
            "tier10_probability", "tier30_probability", "tier90_probability"
        ])

    @staticmethod
    def _row(threshold, sensitivity, false_rate):
        return {
            "threshold": threshold,
            "reference_sensitivity": sensitivity,
            "false_escalations_per_hour": false_rate,
        }

    def test_joint_selection_enforces_ceilings_and_threshold_order(self):
        tables = {
            "tier10": [self._row(0.2, 0.8, 2.0), self._row(0.3, 0.6, 1.0)],
            "tier30": [self._row(0.2, 0.9, 0.5), self._row(0.4, 0.7, 0.4)],
            "tier90": [self._row(0.3, 0.4, 9.0), self._row(0.5, 0.3, 9.0)],
        }
        selected = select_joint_thresholds(tables)
        thresholds = [selected["tiers"][name]["threshold"] for name in ("tier10", "tier30", "tier90")]
        self.assertEqual(thresholds, sorted(thresholds))
        self.assertLessEqual(selected["tiers"]["tier10"]["false_escalations_per_hour"], 1.5)
        self.assertLessEqual(selected["tiers"]["tier30"]["false_escalations_per_hour"], 0.65)

    def test_joint_selection_rejects_when_no_ordered_feasible_combo(self):
        tables = {
            "tier10": [self._row(0.8, 0.5, 1.0)],
            "tier30": [self._row(0.7, 0.5, 0.5)],
            "tier90": [self._row(0.9, 0.5, 0.0)],
        }
        self.assertIsNone(select_joint_thresholds(tables))

    def test_threshold_one_can_supply_a_safe_ordered_fallback(self):
        tables = {
            "tier10": [self._row(0.95, 0.8, 2.0), self._row(1.0, 0.3, 0.0)],
            "tier30": [self._row(0.95, 0.8, 1.0), self._row(1.0, 0.1, 0.0)],
            "tier90": [self._row(1.0, 0.0, 0.0)],
        }
        selected = select_joint_thresholds(tables)
        self.assertEqual(
            [selected["tiers"][name]["threshold"] for name in ("tier10", "tier30", "tier90")],
            [1.0, 1.0, 1.0],
        )

    def test_zero_sensitivity_cannot_pass_train_oof_gate(self):
        tables = {
            name: [self._row(1.0, 0.0, 0.0)]
            for name in ("tier10", "tier30", "tier90")
        }
        self.assertIsNone(select_joint_thresholds(tables))


class NotificationTests(unittest.TestCase):
    def test_multi_threshold_scan_matches_individual_state_machines(self):
        values = np.asarray([0.1] * 59 + [0.7, 0.45, 0.2, 0.8] + [0.1] * 60)
        patients = ["p"] * values.size
        records = ["r"] * values.size
        starts = np.arange(values.size)
        many = _build_probability_notifications_many(
            patients, records, starts, values, [0.3, 0.5, 0.8], "tier",
            minimum_history_seconds=60,
        )
        for threshold in (0.3, 0.5, 0.8):
            individual = build_probability_notifications(
                patients, records, starts, values, threshold, "tier",
                minimum_history_seconds=60,
            )
            self.assertEqual(many[threshold], individual)

    def test_hysteresis_cooldown_and_record_reset_are_causal(self):
        values = np.full(370, 0.1)
        values[59] = 0.7
        values[60:70] = 0.45
        values[70] = 0.39
        values[71] = 0.7
        values[359] = 0.39
        values[360] = 0.7
        first = build_probability_notifications(
            ["p"] * 370, ["r"] * 370, np.arange(370), values,
            0.5, "tier10", minimum_history_seconds=60,
        )
        self.assertEqual([item.time_seconds for item in first], [60.0, 361.0])

        changed_future = values.copy()
        changed_future[200:] = 1.0
        second = build_probability_notifications(
            ["p"] * 370, ["r"] * 370, np.arange(370), changed_future,
            0.5, "tier10", minimum_history_seconds=60,
        )
        self.assertEqual(first[0], second[0])

        reset = build_probability_notifications(
            ["p"] * 120, ["r1"] * 60 + ["r2"] * 60,
            list(range(60)) + list(range(60)), [0.7] * 120,
            0.5, "tier10", minimum_history_seconds=60,
        )
        self.assertEqual([(item.record_id, item.time_seconds) for item in reset], [("r1", 60.0), ("r2", 60.0)])


class ProtocolContractTests(unittest.TestCase):
    def test_iterative_dev_uses_the_existing_acceptance_contract(self):
        metrics = {
            "continuous_burden": {"mae": 0.05, "bias": 0.01},
            "tiers": {
                "tier10": {
                    "reference_sensitivity": 0.25,
                    "false_escalations_per_hour": 1.5,
                },
                "tier30": {
                    "reference_sensitivity": 0.061,
                    "false_escalations_per_hour": 0.65,
                },
            },
        }
        self.assertTrue(all(benchmark_acceptance_checks(metrics).values()))
        metrics["tiers"]["tier10"]["reference_sensitivity"] = 0.0
        self.assertFalse(all(benchmark_acceptance_checks(metrics).values()))

    def test_cli_has_no_eval_argument(self):
        required = [
            "--v11-dir", "v11", "--v12-dir", "v12", "--train-oof", "train.npz",
            "--train-durations", "train.json", "--train-events-csv", "train.csv",
            "--dev-data", "dev.npz", "--dev-durations", "dev.json",
            "--dev-events-csv", "dev.csv", "--output-dir", "output",
        ]
        with patch.object(sys, "argv", ["program", *required]):
            args = _parse_args()
        self.assertFalse(any(name.startswith("eval") for name in vars(args)))

    def test_freeze_verification_detects_artifact_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / f"f{index}" for index in range(4)]
            for index, path in enumerate(paths):
                path.write_bytes(bytes([index]))
            configuration = {"folds": 5}
            values = {
                "configuration": configuration,
                "configuration_sha256": __import__(
                    "train_tusz_tiered_burden_heads"
                )._sha256_json(configuration),
                "source": _fingerprint(paths[0]),
                "train_input_fingerprints": {"train": _fingerprint(paths[1])},
                "source_dependencies": {"dependency": _fingerprint(paths[2])},
                "frozen_artifacts": {"oof": _fingerprint(paths[3])},
            }
            protocol = {**values, "freeze_token": _freeze_token(values)}
            self.assertTrue(verify_frozen_fingerprints(protocol))
            paths[3].write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "frozen fingerprint changed"):
                verify_frozen_fingerprints(protocol)

    def test_pre_dev_rejection_manifest_does_not_fingerprint_dev(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train.npz"
            train.write_bytes(b"train")
            args = type("Args", (), {
                "dev_data": str(root / "missing-dev.npz"),
                "dev_durations": str(root / "missing-dev.json"),
                "dev_events_csv": str(root / "missing-dev.csv"),
            })()
            protocol = {"train_input_fingerprints": {"train_oof": _fingerprint(train)}}
            manifest = _write_manifest(
                root, "rejected_on_train_oof", args, 0.0, protocol, False, "no feasible threshold"
            )
            self.assertEqual(set(manifest["inputs"]), {"train_oof"})
            self.assertFalse(manifest["data_access_audit"]["dev_loaded_once_after_freeze"])

    def test_train_stage_exception_writes_rejection_without_dev_access(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train.npz"
            train.write_bytes(b"train")
            missing_dev = root / "dev-must-not-be-opened.npz"
            args = type("Args", (), {
                "train_oof": str(train),
                "train_durations": str(root / "missing-train.json"),
                "train_events_csv": str(root / "missing-train.csv"),
                "v11_dir": str(root / "v11"),
                "v12_dir": str(root / "v12"),
                "dev_data": str(missing_dev),
                "dev_durations": str(root / "missing-dev.json"),
                "dev_events_csv": str(root / "missing-dev.csv"),
            })()
            manifest = _write_train_stage_rejection_manifest(
                root, args, 0.0, "synthetic train failure"
            )
            self.assertEqual(set(manifest["inputs"]), {"train_oof"})
            self.assertIn("dev and eval not loaded", manifest["status"])
            self.assertFalse(missing_dev.exists())


if __name__ == "__main__":
    unittest.main()
