from __future__ import annotations

from dataclasses import FrozenInstanceError
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end import (
    CausalConvNeXt1DEndToEnd,
    EndToEndConvNeXtConfig,
    TimelineSamplingConfig,
    assess_end_to_end_acceptance,
    benchmark_dense_scan,
    build_training_sample_plan,
    build_single_outer_sample_plan,
    freeze_inner_oof_threshold,
    load_train_timeline_store,
    make_end_to_end_result,
    scan_record_dense,
    scan_records_dense,
)
from Seizure_Detection.train_tusz_convnext1d_end_to_end import (
    run_resource_smoke,
    run_bounded_signal_smoke,
    run_synthetic_smoke,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_single_fold import (
    HybridSignalSource,
    evaluate_timeline_partition,
    filter_sample_plan_to_record_codes,
    freeze_threshold_from_inner_oof,
    score_records_dense,
    train_model_from_sample_plan,
)
from Seizure_Detection.optimized_pipeline.postprocessing import AlarmConfig, Interval


def _model(seed: int = 7) -> CausalConvNeXt1DEndToEnd:
    torch.manual_seed(seed)
    return CausalConvNeXt1DEndToEnd(
        EndToEndConvNeXtConfig(
            width=4,
            depths=(1,),
            expansion=2,
            history_seconds=30,
            chunk_seconds=2,
        )
    ).eval()


class EndToEndConvNeXtTests(unittest.TestCase):
    def test_dense_shape_and_one_hz_decision_axis(self) -> None:
        model = _model()
        signal = torch.randn(2, 8, 6 * 50)
        logits = model.forward_logits_1hz(signal)
        self.assertEqual(tuple(logits.shape), (2, 6))
        self.assertEqual(model.decision_end_samples(6 * 50).tolist(), [50, 100, 150, 200, 250, 300])

    def test_future_perturbation_does_not_change_past_outputs(self) -> None:
        model = _model()
        signal = torch.randn(1, 8, 8 * 50)
        changed = signal.clone()
        changed[:, :, 5 * 50 :] = torch.randn_like(changed[:, :, 5 * 50 :]) * 1000
        with torch.no_grad():
            before = model.forward_logits_1hz(signal)
            after = model.forward_logits_1hz(changed)
        torch.testing.assert_close(before[:, :5], after[:, :5], rtol=0.0, atol=0.0)

    def test_chunked_dense_scan_matches_single_pass(self) -> None:
        model = _model()
        recording = np.random.default_rng(4).normal(size=(8, 7 * 50)).astype(np.float32)
        with torch.no_grad():
            expected = torch.sigmoid(
                model.forward_logits_1hz(torch.from_numpy(recording[None]))
            )[0].numpy()
        actual = scan_record_dense(model, recording, np.ones(8, dtype=np.float32), chunk_seconds=2)
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)

    def test_records_are_reset_and_never_share_history(self) -> None:
        model = _model()
        rng = np.random.default_rng(9)
        first = rng.normal(size=(8, 4 * 50)).astype(np.float32)
        second = rng.normal(size=(8, 4 * 50)).astype(np.float32)
        baseline = scan_records_dense(
            model,
            {("p0", "r0"): first, ("p1", "r1"): second},
            {("p0", "r0"): np.ones(8), ("p1", "r1"): np.ones(8)},
            [("p0", "r0"), ("p1", "r1")],
            chunk_seconds=2,
        )
        first *= 1000.0
        changed = scan_records_dense(
            model,
            {("p0", "r0"): first, ("p1", "r1"): second},
            {("p0", "r0"): np.ones(8), ("p1", "r1"): np.ones(8)},
            [("p0", "r0"), ("p1", "r1")],
            chunk_seconds=2,
        )
        np.testing.assert_array_equal(baseline[("p1", "r1")], changed[("p1", "r1")])

    def test_missing_lead_is_masked_before_any_temporal_operation(self) -> None:
        model = _model()
        signal = torch.randn(1, 8, 4 * 50)
        changed = signal.clone()
        changed[:, 7, :] = float("nan")
        lead_mask = torch.ones(1, 8)
        lead_mask[:, 7] = 0
        with torch.no_grad():
            expected = model.forward_logits_1hz(signal, lead_mask=lead_mask)
            actual = model.forward_logits_1hz(changed, lead_mask=lead_mask)
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
        with self.assertRaisesRegex(ValueError, "active lead"):
            model.forward_logits_1hz(signal, lead_mask=torch.zeros(1, 8))

    def test_sampling_is_deterministic_patient_record_isolated_and_xgb_free(self) -> None:
        labels = np.asarray(
            [0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
            dtype=np.int8,
        )
        patient = np.asarray([0] * 10 + [1] * 10, dtype=np.int64)
        record = np.asarray([0] * 5 + [1] * 5 + [2] * 10, dtype=np.int64)
        outer = np.asarray([0] * 10 + [1] * 10, dtype=np.int8)
        config = TimelineSamplingConfig(
            seed=11,
            max_positive_per_record=8,
            max_negative_per_record=4,
            background_negative_per_record=1,
            short_event_weight=2.0,
        )
        first = build_training_sample_plan(
            labels,
            patient,
            record,
            outer,
            train_patient_codes={0},
            held_patient_codes={1},
            config=config,
        )
        second = build_training_sample_plan(
            labels,
            patient,
            record,
            outer,
            train_patient_codes={0},
            held_patient_codes={1},
            config=config,
        )
        np.testing.assert_array_equal(first.row_indices, second.row_indices)
        np.testing.assert_array_equal(first.sample_weights, second.sample_weights)
        self.assertTrue(np.all(patient[first.row_indices] == 0))
        self.assertTrue(np.all(np.isin(record[first.row_indices], [0, 1])))
        self.assertGreater(float(first.sample_weights[labels[first.row_indices] == 1].max()), 1.0)
        self.assertNotIn("xgb", " ".join(first.provenance).lower())
        with self.assertRaisesRegex(ValueError, "overlap"):
            build_training_sample_plan(
                labels,
                patient,
                record,
                outer,
                train_patient_codes={0, 1},
                held_patient_codes={1},
                config=config,
            )

    def test_threshold_is_frozen_from_complete_inner_oof_only(self) -> None:
        rows = [
            {"threshold": 0.3, "event_sensitivity": 0.86, "false_alarms_per_hour": 9.0, "duty_cycle": 0.09},
            {"threshold": 0.5, "event_sensitivity": 0.81, "false_alarms_per_hour": 6.0, "duty_cycle": 0.07},
            {"threshold": 0.7, "event_sensitivity": 0.75, "false_alarms_per_hour": 3.0, "duty_cycle": 0.04},
        ]
        frozen = freeze_inner_oof_threshold(
            rows,
            outer_fold=2,
            inner_folds=(0, 1, 2, 3),
            source_split="train",
            outer_held_accessed=False,
            provenance_sha256="a" * 64,
            minimum_event_sensitivity=0.80,
        )
        self.assertEqual(frozen.value, 0.5)
        self.assertEqual(frozen.outer_fold, 2)
        with self.assertRaises(FrozenInstanceError):
            frozen.value = 0.3
        with self.assertRaisesRegex(ValueError, "outer-held"):
            freeze_inner_oof_threshold(
                rows,
                outer_fold=2,
                inner_folds=(0, 1, 2, 3),
                source_split="train",
                outer_held_accessed=True,
                provenance_sha256="a" * 64,
                minimum_event_sensitivity=0.80,
            )

    def test_acceptance_and_unified_schema_keep_xgb_as_baseline_only(self) -> None:
        xgb = {"event_sensitivity": 0.80, "false_alarms_per_hour": 10.0}
        convnext = {
            "event_sensitivity": 0.81,
            "false_alarms_per_hour": 8.0,
            "alarm_duty_cycle": 0.06,
            "median_detection_latency_seconds": 1.0,
        }
        acceptance = assess_end_to_end_acceptance(
            convnext,
            xgb,
            resource_passed=True,
            threshold_frozen=True,
        )
        self.assertEqual(acceptance["decision"], "accept")
        result = make_end_to_end_result(
            outer_fold=2,
            convnext_metrics=convnext,
            xgb_baseline_metrics=xgb,
            acceptance=acceptance,
            threshold=0.5,
            fold_manifest_sha256="a" * 64,
        )
        self.assertEqual(result["schema_version"], "unified_confirmation_result_v1")
        self.assertEqual(result["candidate_policy"], "none_full_timeline_dense_scan")
        self.assertEqual(result["xgboost_role"], "baseline_only_not_model_input_or_gate")
        self.assertEqual(result["tcn_comparison_status"], "not_accessed_parallel_boundary")

    def test_dense_resource_benchmark_is_bounded_and_reports_no_future_dependency(self) -> None:
        report = benchmark_dense_scan(
            _model(),
            seconds=4,
            chunk_seconds=2,
            max_parameters=250_000,
            max_activation_bytes=256 * 1024 * 1024,
        )
        self.assertTrue(report["passed"])
        self.assertGreater(report["timeline_seconds_per_second"], 0.0)
        self.assertEqual(report["future_dependency_samples"], 0)
        self.assertLessEqual(report["parameters"], 250_000)
        self.assertLessEqual(report["activation_upper_bound_bytes"], 256 * 1024 * 1024)

    def test_timeline_loader_never_opens_feature_matrix_and_isolates_single_fold(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            labels = np.asarray([0, 1, 0, 0, 1, 0], dtype="i1")
            patient = np.asarray([0, 0, 0, 1, 1, 1], dtype="<u2")
            record = np.asarray([0, 0, 0, 1, 1, 1], dtype="<u2")
            outer = np.asarray([0, 0, 0, 1, 1, 1], dtype="i1")
            starts = np.asarray([0, 1, 2, 0, 1, 2], dtype="<f8")
            columns = {
                "labels.i8": (labels, "|i1"),
                "patient_code.u16": (patient, "<u2"),
                "record_code.u16": (record, "<u2"),
                "outer_fold.i8": (outer, "|i1"),
                "starts.f64": (starts, "<f8"),
            }
            hashes = {}
            descriptors = {
                "features.f32": {"dtype": "<f4", "shape": [6, 80]},
            }
            for name, (values, dtype) in columns.items():
                values.tofile(root / name)
                hashes[name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
                descriptors[name] = {"dtype": dtype, "shape": [6]}
            records = [
                {
                    "duration_seconds": 3.0,
                    "edf_relative_path": "train/p0/r0.edf",
                    "outer_fold": 0,
                    "patient_code": 0,
                    "patient_id": "p0",
                    "record_code": 0,
                    "record_id": "r0",
                    "row_start": 0,
                    "row_stop": 3,
                    "source_sampling_rate_hz": 250.0,
                    "windows": 3,
                },
                {
                    "duration_seconds": 3.0,
                    "edf_relative_path": "train/p1/r1.edf",
                    "outer_fold": 1,
                    "patient_code": 1,
                    "patient_id": "p1",
                    "record_code": 1,
                    "record_id": "r1",
                    "row_start": 3,
                    "row_stop": 6,
                    "source_sampling_rate_hz": 250.0,
                    "windows": 3,
                },
            ]
            records_path = root / "records.jsonl"
            records_path.write_text(
                "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in records),
                "utf-8",
            )
            hashes["records.jsonl"] = hashlib.sha256(records_path.read_bytes()).hexdigest()
            hashes["features.f32"] = "f" * 64  # Deliberately absent and unauthenticated.
            schema = {
                "format_version": 1,
                "scope": "complete_official_train",
                "source_binding": "frozen_official_train",
                "rows": 6,
                "records": 2,
                "feature_dim": 80,
                "window_seconds": 1.0,
                "columns": descriptors,
                "output_sha256": hashes,
            }
            schema_path = root / "schema.json"
            schema_path.write_text(json.dumps(schema, sort_keys=True, separators=(",", ":")), "utf-8")
            schema_sha = hashlib.sha256(schema_path.read_bytes()).hexdigest()
            with load_train_timeline_store(
                root,
                expected_schema_sha256=schema_sha,
                allow_non_frozen_test_store=True,
            ) as store:
                self.assertEqual(store.rows, 6)
                self.assertEqual(len(store.records), 2)
                self.assertFalse(store.features_accessed)
                plan = build_single_outer_sample_plan(
                    store,
                    outer_fold=1,
                    config=TimelineSamplingConfig(
                        seed=3,
                        max_positive_per_record=2,
                        max_negative_per_record=2,
                        background_negative_per_record=1,
                    ),
                )
                self.assertTrue(np.all(store.patient_codes[plan.sample_plan.row_indices] == 0))
                self.assertEqual(plan.outer_fold, 1)
                self.assertEqual(plan.held_patient_codes, (1,))
            self.assertFalse((root / "features.f32").exists())

    def test_independent_runner_is_deterministic_and_never_emits_clinical_smoke_metrics(self) -> None:
        first = run_synthetic_smoke(seed=19)
        second = run_synthetic_smoke(seed=19)
        self.assertEqual(first["initial_model_sha256"], second["initial_model_sha256"])
        self.assertEqual(first["final_model_sha256"], second["final_model_sha256"])
        self.assertEqual(first["losses"], second["losses"])
        self.assertFalse(first["candidate_gate_used"])
        self.assertEqual(first["xgboost_role"], "baseline_only_not_model_input_or_gate")
        self.assertFalse(first["clinical_metrics_emitted"])
        self.assertFalse(first["checkpoint_written"])

    def test_resource_runner_measures_rss_and_keeps_model_unchanged(self) -> None:
        result = run_resource_smoke(
            seed=23,
            seconds=8,
            chunk_seconds=2,
            torch_threads=1,
        )
        self.assertTrue(result["resource"]["passed"])
        self.assertEqual(
            result["initial_model_sha256"], result["final_model_sha256"]
        )
        self.assertEqual(result["future_dependency_samples"], 0)
        self.assertFalse(result["candidate_gate_used"])
        self.assertFalse(result["clinical_metrics_emitted"])

    def test_bounded_real_signal_path_trains_and_scans_disjoint_records(self) -> None:
        labels = np.asarray(
            [0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0], dtype=np.int8
        )
        patient = np.repeat(np.arange(4, dtype=np.uint16), 4)
        record = np.repeat(np.arange(4, dtype=np.uint16), 4)
        outer = np.repeat(np.asarray([0, 1, 2, 2], dtype=np.int8), 4)
        starts = np.tile(np.arange(4, dtype=np.float64), 4)
        records = tuple(
            {
                "record_code": code,
                "patient_code": code,
                "patient_id": f"p{code}",
                "record_id": f"r{code}",
                "outer_fold": int([0, 1, 2, 2][code]),
                "row_start": code * 4,
                "row_stop": code * 4 + 4,
                "windows": 4,
                "duration_seconds": 4.0,
            }
            for code in range(4)
        )
        sample_plan = build_training_sample_plan(
            labels,
            patient,
            record,
            outer,
            train_patient_codes={0, 1},
            held_patient_codes={2, 3},
            config=TimelineSamplingConfig(
                seed=5,
                max_positive_per_record=2,
                max_negative_per_record=2,
                background_negative_per_record=1,
            ),
        )
        outer_plan = SimpleNamespace(
            outer_fold=2,
            train_patient_codes=(0, 1),
            held_patient_codes=(2, 3),
            sample_plan=sample_plan,
        )
        store = SimpleNamespace(
            records=records,
            labels=labels,
            starts=starts,
            record_codes=record,
            patient_codes=patient,
            outer_folds=outer,
        )
        reads = []

        def reader(row):
            reads.append(int(row["record_code"]))
            rng = np.random.default_rng(int(row["record_code"]))
            return rng.normal(size=(8, 4 * 50)).astype(np.float32), {
                "lead_mask": [1] * 8,
                "edf_sha256": f"{int(row['record_code']) + 1:064x}",
            }

        result = run_bounded_signal_smoke(
            store,
            outer_plan,
            reader,
            seed=5,
            train_record_limit=2,
            held_record_limit=2,
            max_windows_per_record=2,
            model_config=EndToEndConvNeXtConfig(
                width=4, depths=(1,), expansion=2, chunk_seconds=2
            ),
        )
        self.assertEqual(set(reads), {0, 1, 2, 3})
        self.assertTrue(set(result["train_record_codes"]).isdisjoint(result["held_record_codes"]))
        self.assertEqual(result["held_decision_outputs"], 8)
        self.assertNotEqual(result["initial_model_sha256"], result["final_model_sha256"])
        self.assertFalse(result["candidate_gate_used"])
        self.assertFalse(result["clinical_metrics_emitted"])

    def test_single_fold_training_reads_only_each_sample_past(self) -> None:
        labels = np.asarray([0, 1, 0, 1, 0, 0], dtype=np.int8)
        patient = np.asarray([0, 0, 0, 1, 1, 1], dtype=np.uint16)
        record = np.asarray([0, 0, 0, 1, 1, 1], dtype=np.uint16)
        outer = np.asarray([0, 0, 0, 1, 1, 1], dtype=np.int8)
        starts = np.asarray([0, 1, 2, 0, 1, 2], dtype=np.float64)
        records = tuple(
            {
                "record_code": code,
                "patient_code": code,
                "patient_id": f"p{code}",
                "record_id": f"r{code}",
                "outer_fold": code,
                "row_start": code * 3,
                "row_stop": code * 3 + 3,
                "windows": 3,
                "duration_seconds": 3.0,
            }
            for code in range(2)
        )
        store = SimpleNamespace(
            records=records,
            labels=labels,
            starts=starts,
            record_codes=record,
            patient_codes=patient,
            outer_folds=outer,
        )
        plan = build_training_sample_plan(
            labels,
            patient,
            record,
            outer,
            train_patient_codes={0, 1},
            held_patient_codes={2},
            config=TimelineSamplingConfig(
                seed=8,
                max_positive_per_record=3,
                max_negative_per_record=3,
                background_negative_per_record=1,
            ),
        )

        class SliceSource:
            def __init__(self):
                self.calls = []

            def read_slice(self, row, start, stop):
                self.calls.append((int(row["record_code"]), int(start), int(stop)))
                value = np.full((8, stop - start), float(row["record_code"]), dtype=np.float32)
                return value, np.ones(8, dtype=np.float32), f"{int(row['record_code']) + 1:064x}"

        source = SliceSource()
        model = _model(seed=8)
        report = train_model_from_sample_plan(
            model,
            store,
            plan,
            source,
            seed=8,
            epochs=1,
            batch_size=2,
            learning_rate=1e-3,
            weight_decay=0.0,
        )
        expected_stops = sorted(
            int((starts[row] + 1) * 50) for row in plan.row_indices.tolist()
        )
        self.assertEqual(sorted(stop for _code, _start, stop in source.calls), expected_stops)
        self.assertEqual(report["future_samples_read"], 0)
        self.assertNotEqual(report["initial_model_sha256"], report["final_model_sha256"])
        self.assertGreater(report["optimizer_steps"], 0)

    def test_single_fold_filter_and_dense_score_cover_complete_records(self) -> None:
        labels = np.asarray([0, 1, 0, 0, 1, 0], dtype=np.int8)
        patient = np.asarray([0, 0, 0, 1, 1, 1], dtype=np.uint16)
        record = np.asarray([0, 0, 0, 1, 1, 1], dtype=np.uint16)
        outer = np.asarray([0, 0, 0, 1, 1, 1], dtype=np.int8)
        starts = np.asarray([0, 1, 2, 0, 1, 2], dtype=np.float64)
        records = tuple(
            {
                "record_code": code,
                "patient_code": code,
                "patient_id": f"p{code}",
                "record_id": f"r{code}",
                "outer_fold": code,
                "row_start": code * 3,
                "row_stop": code * 3 + 3,
                "windows": 3,
                "duration_seconds": 3.0,
            }
            for code in range(2)
        )
        store = SimpleNamespace(
            rows=6,
            records=records,
            labels=labels,
            starts=starts,
            record_codes=record,
            patient_codes=patient,
            outer_folds=outer,
        )
        plan = build_training_sample_plan(
            labels,
            patient,
            record,
            outer,
            train_patient_codes={0, 1},
            held_patient_codes={2},
            config=TimelineSamplingConfig(seed=2),
        )
        filtered = filter_sample_plan_to_record_codes(plan, record, {0})
        self.assertTrue(np.all(record[filtered.row_indices] == 0))

        class RecordSource:
            def read_record(self, row):
                code = int(row["record_code"])
                rng = np.random.default_rng(code)
                return rng.normal(size=(8, 3 * 50)).astype(np.float32), np.ones(8), f"{code + 1:064x}"

        scored = score_records_dense(
            _model(seed=2), store, {1}, RecordSource(), chunk_seconds=2
        )
        np.testing.assert_array_equal(scored.row_indices, np.asarray([3, 4, 5]))
        self.assertEqual(scored.probabilities.shape, (3,))
        self.assertEqual(scored.record_codes, (1,))
        self.assertEqual(scored.future_dependency_samples, 0)

    def test_partition_metrics_include_events_windows_patients_and_duration_strata(self) -> None:
        labels = np.asarray([0, 1, 1, 0, 0, 0, 0, 0], dtype=np.int8)
        patient = np.asarray([0] * 4 + [1] * 4, dtype=np.uint16)
        record = np.asarray([0] * 4 + [1] * 4, dtype=np.uint16)
        starts = np.tile(np.arange(4, dtype=np.float64), 2)
        records = tuple(
            {
                "record_code": code,
                "patient_code": code,
                "patient_id": f"p{code}",
                "record_id": f"r{code}",
                "row_start": code * 4,
                "row_stop": code * 4 + 4,
                "windows": 4,
                "duration_seconds": 4.0,
            }
            for code in range(2)
        )
        store = SimpleNamespace(
            records=records,
            labels=labels,
            starts=starts,
            record_codes=record,
            patient_codes=patient,
        )
        probabilities = np.asarray([0.1, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1])
        metrics = evaluate_timeline_partition(
            store,
            np.arange(8, dtype=np.int64),
            probabilities,
            true_events=[Interval("0", 1.0, 3.0)],
            alarm_config=AlarmConfig(
                seizure_threshold=0.5,
                artifact_suppression=0.0,
                vote_window=1,
                votes_required=1,
                min_alarm_seconds=1.0,
                merge_gap_seconds=0.0,
                refractory_seconds=0.0,
            ),
            early_detection_tolerance_seconds=30.0,
        )
        self.assertEqual(metrics["event"]["event_sensitivity"], 1.0)
        self.assertEqual(metrics["window"]["true_positives"], 2)
        self.assertEqual(len(metrics["per_patient"]), 2)
        self.assertEqual(metrics["duration_strata"]["le_10"]["events"], 1)
        frozen, config, grid = freeze_threshold_from_inner_oof(
            store,
            np.arange(8, dtype=np.int64),
            probabilities,
            true_events=[Interval("0", 1.0, 3.0)],
            thresholds=(0.5, 0.95),
            outer_fold=2,
            provenance_sha256="c" * 64,
            minimum_event_sensitivity=0.8,
            base_alarm_config=AlarmConfig(
                seizure_threshold=0.5,
                artifact_suppression=0.0,
                vote_window=1,
                votes_required=1,
                min_alarm_seconds=1.0,
                merge_gap_seconds=0.0,
                refractory_seconds=0.0,
            ),
            early_detection_tolerance_seconds=30.0,
        )
        self.assertEqual(frozen.value, 0.5)
        self.assertEqual(config.seizure_threshold, 0.5)
        self.assertEqual(len(grid), 2)

    def test_threshold_freeze_rejects_incomplete_record_axis(self) -> None:
        labels = np.asarray([0, 1, 0, 0], dtype=np.int8)
        store = SimpleNamespace(
            records=(
                {
                    "record_code": 0,
                    "patient_code": 0,
                    "patient_id": "p0",
                    "record_id": "r0",
                    "row_start": 0,
                    "row_stop": 4,
                    "windows": 4,
                    "duration_seconds": 4.0,
                },
            ),
            labels=labels,
            starts=np.arange(4, dtype=np.float64),
            record_codes=np.zeros(4, dtype=np.uint16),
            patient_codes=np.zeros(4, dtype=np.uint16),
        )
        with self.assertRaisesRegex(ValueError, "complete independently reset records"):
            freeze_threshold_from_inner_oof(
                store,
                np.asarray([0, 1, 2], dtype=np.int64),
                np.asarray([0.1, 0.9, 0.1], dtype=np.float64),
                true_events=[Interval("0", 1.0, 2.0)],
                thresholds=(0.5,),
                outer_fold=2,
                provenance_sha256="d" * 64,
                minimum_event_sensitivity=0.8,
                base_alarm_config=AlarmConfig(
                    seizure_threshold=0.5,
                    artifact_suppression=0.0,
                    vote_window=1,
                    votes_required=1,
                    min_alarm_seconds=1.0,
                    merge_gap_seconds=0.0,
                    refractory_seconds=30.0,
                ),
                early_detection_tolerance_seconds=30.0,
            )

    def test_hybrid_source_uses_authenticated_base_and_one_record_fallback_cache(self) -> None:
        records = {
            0: {"record_code": 0, "patient_id": "p0", "record_id": "r0"},
            1: {"record_code": 1, "patient_id": "p1", "record_id": "r1"},
        }

        class Base:
            def __init__(self):
                self.lead_masks = {("p0", "r0"): np.ones(8)}
                self.closed = False

            def read_slice(self, key, start, stop):
                return np.full((8, stop - start), 3.0, dtype=np.float32)

            def __getitem__(self, key):
                return np.full((8, 4 * 50), 3.0, dtype=np.float32)

            def close(self):
                self.closed = True

        fallback_calls = []

        def fallback(row):
            fallback_calls.append(int(row["record_code"]))
            return np.full((8, 4 * 50), 7.0, dtype=np.float32), {
                "lead_mask": [1] * 8,
                "edf_sha256": "b" * 64,
            }

        base = Base()
        source = HybridSignalSource(
            base,
            base_record_codes={0},
            base_edf_sha256={0: "a" * 64},
            fallback_reader=fallback,
        )
        values, _mask, digest = source.read_slice(records[0], 10, 20)
        self.assertTrue(np.all(values == 3))
        self.assertEqual(digest, "a" * 64)
        fallback_slice, _mask, digest = source.read_slice(records[1], 10, 20)
        fallback_record, _mask, _digest = source.read_record(records[1])
        self.assertTrue(np.all(fallback_slice == 7))
        self.assertTrue(np.all(fallback_record == 7))
        self.assertEqual(digest, "b" * 64)
        self.assertEqual(fallback_calls, [1])
        source.close()
        self.assertTrue(base.closed)


if __name__ == "__main__":
    unittest.main()
