"""One-shot outer-held confirmation contracts for the frozen v11 ConvNeXt route."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Seizure_Detection import (  # noqa: E402
    evaluate_tusz_convnext1d_shared_postprocess_outer_held_v12 as runner,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sealed_receipt(path: Path, *, patients: int = 1, records: int = 1, rows: int = 10) -> str:
    payload = {
        "schema_version": runner.PREDICTION_RECEIPT_SCHEMA,
        "scope": runner.SCOPE,
        "source_split": "train",
        "prediction_phase_complete": True,
        "predictions_sealed_before_truth": True,
        "truth_opened": False,
        "outer_held_patients": patients,
        "outer_held_records": records,
        "timeline_rows": rows,
    }
    path.write_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    return _sha256(path)


def test_v12_contract_freezes_v11_without_fold0_or_model_selection():
    contract = runner.build_dry_run_contract()
    assert contract["source_split"] == "train"
    assert contract["evaluation_partition"] == "outer_held_19_patients_one_shot"
    assert contract["v11_manifest_sha256"] == runner.V11_MANIFEST_SHA256
    assert contract["thresholds"] == {
        "baseline_threshold": pytest.approx(0.465),
        "duration_threshold": pytest.approx(0.6675),
    }
    assert contract["postprocess"] == {
        "vote_window": 3,
        "votes_required": 2,
        "min_alarm_seconds": pytest.approx(2.0),
        "merge_gap_seconds": pytest.approx(5.0),
        "refractory_seconds": pytest.approx(30.0),
    }
    assert contract["threshold_search_permitted"] is False
    assert contract["predictions_must_be_sealed_before_truth"] is True
    assert contract["fold0_accessed"] is False
    assert contract["dev_eval_accessed"] is False
    assert contract["require_guard_present"] is False
    assert contract["xgboost_accessed"] is False
    assert contract["tcn_accessed"] is False
    assert contract["transformer_accessed"] is False


def test_outer_axis_is_complete_ordered_and_excludes_other_partitions():
    store = SimpleNamespace(
        records=[
            {"patient_code": 1, "record_code": 11, "row_start": 0, "row_stop": 3},
            {"patient_code": 2, "record_code": 22, "row_start": 3, "row_stop": 5},
            {"patient_code": 3, "record_code": 33, "row_start": 5, "row_stop": 9},
        ]
    )
    rows, records = runner._expected_partition_axis(
        store,
        patient_codes={1, 3},
        record_codes={11, 33},
    )
    np.testing.assert_array_equal(rows, np.asarray([0, 1, 2, 5, 6, 7, 8]))
    assert records == (11, 33)
    with pytest.raises(ValueError, match="record universe"):
        runner._expected_partition_axis(store, patient_codes={1, 3}, record_codes={11})


def test_truth_loader_authenticates_prediction_receipt_before_touching_truth(tmp_path: Path):
    missing_truth = tmp_path / "must-not-be-opened.csv"
    missing_receipt = tmp_path / "missing-receipt.json"
    with pytest.raises(ValueError, match="prediction receipt"):
        runner._load_outer_truth(
            missing_truth,
            expected_sha256="0" * 64,
            outer_patients={"patient-a"},
            outer_records=[
                {
                    "patient_id": "patient-a",
                    "record_id": "record-a",
                    "record_code": 7,
                    "duration_seconds": 20.0,
                }
            ],
            prediction_receipt_path=missing_receipt,
            expected_prediction_receipt_sha256="1" * 64,
            expected_prediction_rows=20,
        )


def test_truth_loader_never_parses_nonouter_numeric_fields(tmp_path: Path):
    truth = tmp_path / "events.csv"
    receipt = tmp_path / "prediction_receipt.json"
    receipt_sha = _sealed_receipt(receipt, rows=20)
    rows = [
        {
            "split": "train",
            "patient_id": "other-patient",
            "record_id": "other-record",
            "event_ordinal": "not-parsed",
            "start_seconds": "not-parsed",
            "stop_seconds": "not-parsed",
            "duration_seconds": "not-parsed",
        },
        {
            "split": "train",
            "patient_id": "outer-patient",
            "record_id": "outer-record",
            "event_ordinal": "1",
            "start_seconds": "2.0",
            "stop_seconds": "8.5",
            "duration_seconds": "6.5",
        },
    ]
    with truth.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=runner.v9.TRAIN_EVENT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    events, audit = runner._load_outer_truth(
        truth,
        expected_sha256=_sha256(truth),
        outer_patients={"outer-patient"},
        outer_records=[
            {
                "patient_id": "outer-patient",
                "record_id": "outer-record",
                "record_code": 17,
                "duration_seconds": 20.0,
            }
        ],
        prediction_receipt_path=receipt,
        expected_prediction_receipt_sha256=receipt_sha,
        expected_prediction_rows=20,
    )
    assert [(event.record_id, event.start_seconds, event.end_seconds) for event in events] == [
        ("17", 2.0, 8.5)
    ]
    assert audit["non_outer_rows_numeric_fields_parsed"] == 0
    assert audit["selected_raw_rows"] == 1
    assert audit["fold0_event_intervals_used"] == 0
    assert audit["fold3_event_intervals_used"] == 0
    assert audit["predictions_sealed_before_truth"] is True


def test_confirmation_gate_is_frozen_and_requires_sensitivity_and_false_alarm_limits():
    passing = runner._confirmation_gate(
        {
            "event": {
                "event_sensitivity": runner.MINIMUM_OVERALL_SENSITIVITY,
                "false_alarms_per_hour": runner.FALSE_ALARMS_PER_HOUR_BUDGET,
                "alarm_duty_cycle": runner.MAXIMUM_DUTY_CYCLE,
            }
        },
        {"event_sensitivity": runner.MINIMUM_GT10_SENSITIVITY},
    )
    assert passing["passed"] is True
    failing = runner._confirmation_gate(
        {
            "event": {
                "event_sensitivity": runner.MINIMUM_OVERALL_SENSITIVITY - 1e-6,
                "false_alarms_per_hour": runner.FALSE_ALARMS_PER_HOUR_BUDGET,
                "alarm_duty_cycle": runner.MAXIMUM_DUTY_CYCLE,
            }
        },
        {"event_sensitivity": runner.MINIMUM_GT10_SENSITIVITY},
    )
    assert failing["passed"] is False
    assert failing["checks"]["overall_sensitivity_noninferior"] is False


def test_prior_posttruth_failure_permanently_blocks_a_second_run(tmp_path: Path):
    failed = tmp_path / "outer_held_dual_or_shared_postprocess_v12_seed46.FAILED-deadbeef"
    failed.mkdir()
    (failed / "failure.json").write_text(
        json.dumps({"outer_truth_opened": True}), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="already consumed"):
        runner._refuse_reuse_after_truth(tmp_path / runner.DEFAULT_OUTPUT.name)
