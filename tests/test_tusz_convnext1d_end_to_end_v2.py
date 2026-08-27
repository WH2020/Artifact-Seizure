import importlib
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
SEIZURE_DIR = ROOT / "Seizure_Detection"
if str(SEIZURE_DIR) not in sys.path:
    sys.path.insert(0, str(SEIZURE_DIR))

from optimized_pipeline.convnext1d_end_to_end import (  # noqa: E402
    CausalConvNeXt1DEndToEnd,
    EndToEndConvNeXtConfig,
    TrainingSamplePlan,
)
from optimized_pipeline.postprocessing import AlarmConfig, Interval  # noqa: E402


v2 = importlib.import_module(
    "optimized_pipeline.convnext1d_end_to_end_single_fold_v2"
)


def _model(seed=7):
    torch.manual_seed(seed)
    return CausalConvNeXt1DEndToEnd(
        EndToEndConvNeXtConfig(
            width=4,
            depths=(1,),
            kernel_size=3,
            expansion=2,
            chunk_seconds=8,
        )
    )


def _store(windows_by_record=(3,)):
    records = []
    labels = []
    starts = []
    record_codes = []
    patient_codes = []
    cursor = 0
    for code, windows in enumerate(windows_by_record):
        records.append(
            {
                "record_code": code,
                "patient_code": code,
                "patient_id": f"p{code}",
                "record_id": f"r{code}",
                "row_start": cursor,
                "row_stop": cursor + windows,
                "windows": windows,
                "duration_seconds": float(windows),
            }
        )
        labels.extend(([0, 1] * ((windows + 1) // 2))[:windows])
        starts.extend(np.arange(windows, dtype=np.float64).tolist())
        record_codes.extend([code] * windows)
        patient_codes.extend([code] * windows)
        cursor += windows
    return SimpleNamespace(
        records=tuple(records),
        labels=np.asarray(labels, dtype=np.int8),
        starts=np.asarray(starts, dtype=np.float64),
        record_codes=np.asarray(record_codes, dtype=np.uint16),
        patient_codes=np.asarray(patient_codes, dtype=np.uint16),
    )


class EndToEndSingleFoldV2Tests(unittest.TestCase):
    def test_endpoint_input_has_exact_analytical_context_and_matches_full_record(self):
        model = _model()
        samples = 40 * model.config.sample_rate_hz
        rng = np.random.default_rng(11)
        signal = rng.normal(size=(8, samples)).astype(np.float32)
        signal[7] = np.nan
        lead_mask = np.asarray([1] * 7 + [0], dtype=np.float32)
        record = {
            "record_code": 0,
            "windows": 40,
            "patient_id": "p0",
            "record_id": "r0",
        }
        endpoint = 36 * model.config.sample_rate_hz

        class Source:
            def __init__(self):
                self.calls = []

            def read_slice(self, _record, start, stop):
                self.calls.append((start, stop))
                return signal[:, start:stop], lead_mask, "a" * 64

        source = Source()
        built = v2.construct_endpoint_input(model, record, endpoint, source)
        expected_samples = model.required_left_context_samples + 1
        self.assertEqual(built.signal.shape, (8, expected_samples))
        self.assertEqual(source.calls, [(endpoint - expected_samples, endpoint)])
        self.assertTrue(np.all(built.valid_mask == 1))
        self.assertTrue(np.isnan(built.signal[7]).all())

        model.eval()
        full = torch.from_numpy(signal[None])
        mask = torch.from_numpy(lead_mask[None])
        with torch.no_grad():
            full_logit = model.forward_logits_sequence(full, mask)[0, endpoint - 1]
            endpoint_logit = model.forward_logits_sequence(
                torch.from_numpy(np.array(built.signal[None], copy=True)),
                torch.from_numpy(np.array(built.lead_mask[None], copy=True)),
                torch.from_numpy(np.array(built.valid_mask[None], copy=True)),
            )[0, -1]
        torch.testing.assert_close(endpoint_logit, full_logit, rtol=1e-5, atol=1e-6)

        changed = signal.copy()
        changed[:, endpoint:] = 1e6
        changed_source = SimpleNamespace(
            read_slice=lambda _record, start, stop: (
                changed[:, start:stop], lead_mask, "a" * 64
            )
        )
        rebuilt = v2.construct_endpoint_input(
            model, record, endpoint, changed_source
        )
        np.testing.assert_array_equal(rebuilt.signal, built.signal)
        self.assertTrue(np.array_equal(built.signal[:7], signal[:7, endpoint - expected_samples:endpoint]))
        self.assertFalse(np.array_equal(changed[:, endpoint:], signal[:, endpoint:], equal_nan=True))

    def test_training_consumes_full_plan_without_record_filter(self):
        self.assertFalse(hasattr(v2, "filter_sample_plan_to_record_codes"))
        store = _store((3, 3))
        plan = TrainingSamplePlan(
            row_indices=np.asarray([0, 1, 3, 5], dtype=np.int64),
            sample_weights=np.ones(4, dtype=np.float32),
            provenance=("full_timeline_plan",),
        )

        class Source:
            def __init__(self):
                self.codes = []

            def read_slice(self, record, start, stop):
                self.codes.append(int(record["record_code"]))
                values = np.full((8, stop - start), int(record["record_code"]), dtype=np.float32)
                return values, np.ones(8, dtype=np.float32), f"{int(record['record_code']) + 1:064x}"

        source = Source()
        report = v2.train_model_from_sample_plan(
            _model(13),
            store,
            plan,
            source,
            seed=13,
            epochs=1,
            batch_size=2,
            learning_rate=1e-3,
            weight_decay=0.0,
        )
        self.assertEqual(set(source.codes), {0, 1})
        self.assertEqual(report["sampled_rows"], 4)
        self.assertEqual(report["future_samples_read"], 0)
        self.assertEqual(
            report["endpoint_input_samples"],
            _model().required_left_context_samples + 1,
        )
        self.assertEqual(report["training_signal_coverage"], "full_plan")

    def test_alarm_time_is_decision_availability_and_final_decision_is_clipped(self):
        store = _store((3,))
        config = AlarmConfig(
            seizure_threshold=0.5,
            artifact_suppression=0.0,
            vote_window=1,
            votes_required=1,
            min_alarm_seconds=1.0,
            merge_gap_seconds=0.0,
            refractory_seconds=0.0,
        )
        metrics = v2.evaluate_timeline_partition(
            store,
            np.arange(3, dtype=np.int64),
            np.asarray([0.9, 0.1, 0.9]),
            true_events=[Interval("0", 0.5, 1.5)],
            alarm_config=config,
            early_detection_tolerance_seconds=0.0,
        )
        self.assertEqual(
            metrics["alarms"],
            [{"record_id": "0", "start_seconds": 1.0, "end_seconds": 2.0}],
        )
        self.assertEqual(metrics["event"]["median_detection_latency_seconds"], 0.5)
        self.assertEqual(metrics["decision_time_semantics"], "window_end_available_time_no_backfill")

    def test_contiguous_alarm_is_clipped_to_record_end(self):
        store = _store((3,))
        alarms, durations, _records = v2.alarms_from_complete_records(
            store,
            np.arange(3, dtype=np.int64),
            np.ones(3, dtype=np.float64),
            AlarmConfig(
                seizure_threshold=0.5,
                artifact_suppression=0.0,
                vote_window=1,
                votes_required=1,
                min_alarm_seconds=1.0,
                merge_gap_seconds=0.0,
                refractory_seconds=0.0,
            ),
        )
        self.assertEqual(alarms, [Interval("0", 1.0, 3.0)])
        self.assertEqual(durations, {"0": 3.0})
        self.assertTrue(all(alarm.end_seconds <= durations[alarm.record_id] for alarm in alarms))

    def test_threshold_freezing_uses_same_decision_time_axis(self):
        store = _store((3,))
        config = AlarmConfig(
            seizure_threshold=0.5,
            artifact_suppression=0.0,
            vote_window=1,
            votes_required=1,
            min_alarm_seconds=1.0,
            merge_gap_seconds=0.0,
            refractory_seconds=0.0,
        )
        frozen, selected, grid = v2.freeze_threshold_from_inner_oof(
            store,
            np.arange(3, dtype=np.int64),
            np.asarray([0.9, 0.1, 0.9]),
            true_events=[Interval("0", 0.5, 1.5)],
            thresholds=(0.5,),
            outer_fold=2,
            provenance_sha256="c" * 64,
            minimum_event_sensitivity=1.0,
            base_alarm_config=config,
            early_detection_tolerance_seconds=0.0,
        )
        evaluated = v2.evaluate_timeline_partition(
            store,
            np.arange(3, dtype=np.int64),
            np.asarray([0.9, 0.1, 0.9]),
            true_events=[Interval("0", 0.5, 1.5)],
            alarm_config=selected,
            early_detection_tolerance_seconds=0.0,
        )
        self.assertEqual(frozen.value, 0.5)
        self.assertEqual(grid[0]["event_sensitivity"], evaluated["event"]["event_sensitivity"])
        self.assertEqual(grid[0]["false_alarms_per_hour"], evaluated["event"]["false_alarms_per_hour"])
        self.assertEqual(grid[0]["duty_cycle"], evaluated["event"]["alarm_duty_cycle"])

    def test_infeasible_inner_gate_can_emit_nonpromotable_diagnostic_threshold(self):
        store = _store((3,))
        config = AlarmConfig(
            seizure_threshold=0.5,
            artifact_suppression=0.0,
            vote_window=1,
            votes_required=1,
            min_alarm_seconds=1.0,
            merge_gap_seconds=0.0,
            refractory_seconds=0.0,
        )
        frozen, selected, grid = v2.freeze_threshold_from_inner_oof(
            store,
            np.arange(3, dtype=np.int64),
            np.asarray([0.9, 0.1, 0.1]),
            true_events=[Interval("0", 0.1, 0.5)],
            thresholds=(0.5, 0.8),
            outer_fold=2,
            provenance_sha256="d" * 64,
            minimum_event_sensitivity=1.0,
            base_alarm_config=config,
            early_detection_tolerance_seconds=0.0,
            allow_diagnostic_fallback=True,
        )
        self.assertEqual(frozen.minimum_event_sensitivity, 1.0)
        self.assertEqual(
            frozen.selection_policy,
            "diagnostic_max_sensitivity_then_min_fa_h_duty_then_max_threshold_v2",
        )
        self.assertEqual(frozen.selected_metrics["event_sensitivity"], 0.0)
        self.assertEqual(selected.seizure_threshold, frozen.value)
        self.assertEqual(len(grid), 2)

    def test_complete_record_and_patient_isolation_are_enforced(self):
        store = _store((2, 2))
        config = AlarmConfig(
            seizure_threshold=0.5,
            artifact_suppression=0.0,
            vote_window=1,
            votes_required=1,
            min_alarm_seconds=1.0,
            merge_gap_seconds=0.0,
            refractory_seconds=0.0,
        )
        with self.assertRaisesRegex(ValueError, "complete independently reset records"):
            v2.evaluate_timeline_partition(
                store,
                np.asarray([0, 1, 2], dtype=np.int64),
                np.asarray([0.1, 0.9, 0.1]),
                true_events=[],
                alarm_config=config,
                early_detection_tolerance_seconds=0.0,
            )
        metrics = v2.evaluate_timeline_partition(
            store,
            np.arange(4, dtype=np.int64),
            np.asarray([0.9, 0.1, 0.1, 0.9]),
            true_events=[],
            alarm_config=config,
            early_detection_tolerance_seconds=0.0,
        )
        self.assertEqual(len(metrics["per_patient"]), 2)
        self.assertEqual({row["patient_id"] for row in metrics["per_patient"]}, {"p0", "p1"})


if __name__ == "__main__":
    unittest.main()
