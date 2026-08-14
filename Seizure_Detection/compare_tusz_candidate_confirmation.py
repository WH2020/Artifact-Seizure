"""Compare the TUSZ 80-D baseline, artifact gate, and 460-D confirmation branch."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

try:
    from .optimized_pipeline.contracts import WindowBatch
    from .optimized_pipeline.calibration import PlattCalibrator
    from .optimized_pipeline.metrics import event_metrics
    from .optimized_pipeline.modeling import _positive_probability
    from .train_tusz_candidate_confirmation import (
        finalize_confirmed_alarms,
        select_confirmation_threshold,
    )
    from .train_tusz_official_baseline import (
        _batch_identity,
        _duration_metrics,
        _event_diagnostics,
        _json_safe,
        _load_durations,
        _load_event_table,
        _validate_event_rows,
    )
except ImportError:
    from optimized_pipeline.contracts import WindowBatch
    from optimized_pipeline.calibration import PlattCalibrator
    from optimized_pipeline.metrics import event_metrics
    from optimized_pipeline.modeling import _positive_probability
    from train_tusz_candidate_confirmation import (
        finalize_confirmed_alarms,
        select_confirmation_threshold,
    )
    from train_tusz_official_baseline import (
        _batch_identity,
        _duration_metrics,
        _event_diagnostics,
        _json_safe,
        _load_durations,
        _load_event_table,
        _validate_event_rows,
    )


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-metrics", required=True)
    parser.add_argument("--gate-metrics", required=True)
    parser.add_argument("--confirmation-dir", required=True)
    parser.add_argument("--dev-data", required=True)
    parser.add_argument("--dev-durations", required=True)
    parser.add_argument("--eval-data", required=True)
    parser.add_argument("--eval-durations", required=True)
    parser.add_argument("--events-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--early-detection-tolerance-seconds", type=float, default=30.0)
    return parser.parse_args()


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _macro_metrics(per_patient):
    positive = [
        values["event_sensitivity"]
        for values in per_patient.values()
        if values["events"] > 0
    ]
    false_alarm_rates = [
        values["false_alarms_per_hour"] for values in per_patient.values()
    ]
    return {
        "event_sensitivity_positive_patients": float(np.mean(positive)),
        "false_alarms_per_hour_all_patients": float(np.mean(false_alarm_rates)),
        "positive_patient_count": len(positive),
        "patient_count": len(false_alarm_rates),
    }


def _confirmation_patient_metrics(
    evaluation,
    events,
    alarms,
    record_durations,
    tolerance_seconds,
):
    patient_by_record = {}
    records_by_patient = {}
    for patient_id, record_id in zip(evaluation.patient_ids, evaluation.record_ids):
        patient_id = str(patient_id)
        record_id = str(record_id)
        patient_by_record[record_id] = patient_id
        records_by_patient.setdefault(patient_id, set()).add(record_id)

    result = {}
    for patient_id, records in sorted(records_by_patient.items()):
        patient_events = [
            event for event in events if patient_by_record[event.record_id] == patient_id
        ]
        patient_alarms = [alarm for alarm in alarms if alarm.record_id in records]
        patient_durations = {
            record_id: record_durations[record_id] for record_id in records
        }
        result[patient_id] = event_metrics(
            patient_events,
            patient_alarms,
            patient_durations,
            tolerance_seconds,
        ).to_dict()
    return result


def _row(name, feature_dim, artifact_gate, confirmation, event, strata, macro, timing):
    short = strata["le_10_seconds"]
    medium = strata["gt_10_le_30_seconds"]
    return {
        "scheme": name,
        "feature_dim": feature_dim,
        "artifact_gate": artifact_gate,
        "secondary_confirmation": confirmation,
        "timing_basis": timing,
        "detected_events": event["detected_events"],
        "events": event["events"],
        "event_sensitivity": event["event_sensitivity"],
        "false_alarms": event["false_alarms"],
        "false_alarms_per_hour": event["false_alarms_per_hour"],
        "alarm_duty_cycle": event["alarm_duty_cycle"],
        "median_detection_latency_seconds": event["median_detection_latency_seconds"],
        "le_10_detected_events": short["detected_events"],
        "le_10_events": short["events"],
        "le_10_event_sensitivity": short["event_sensitivity"],
        "gt_10_le_30_detected_events": medium["detected_events"],
        "gt_10_le_30_events": medium["events"],
        "gt_10_le_30_event_sensitivity": medium["event_sensitivity"],
        "patient_macro_event_sensitivity": macro[
            "event_sensitivity_positive_patients"
        ],
        "patient_macro_false_alarms_per_hour": macro[
            "false_alarms_per_hour_all_patients"
        ],
    }


def _plot(rows, path):
    import matplotlib.pyplot as plt

    labels = ["Baseline 80-D", "Artifact gate", "460-D coarse", "460-D fine"]
    colors = ["#4C78A8", "#59A14F", "#E15759", "#F28E2B"]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=180)
    x = np.arange(len(rows))

    sensitivity = [row["event_sensitivity"] * 100 for row in rows]
    axes[0].bar(x, sensitivity, color=colors, width=0.68)
    axes[0].set_ylabel("Event sensitivity (%)")
    axes[0].set_xticks(x, labels, rotation=12, ha="right")
    axes[0].set_ylim(0, 100)
    for index, value in enumerate(sensitivity):
        axes[0].text(index, value + 1.2, f"{value:.2f}%", ha="center", fontsize=9)

    false_alarm_rate = [row["false_alarms_per_hour"] for row in rows]
    axes[1].bar(x, false_alarm_rate, color=colors, width=0.68)
    axes[1].set_ylabel("False alarms per hour")
    axes[1].set_xticks(x, labels, rotation=12, ha="right")
    for index, value in enumerate(false_alarm_rate):
        axes[1].text(index, value + 0.5, f"{value:.2f}", ha="center", fontsize=9)

    fig.suptitle("TUSZ eval: frozen operating-point comparison")
    fig.text(
        0.5,
        0.01,
        "460-D confirmation uses strict feature-availability issuance; legacy rows use window-start timing.",
        ha="center",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    args = _parse_args()
    baseline = _load_json(args.baseline_metrics)
    gate = _load_json(args.gate_metrics)
    confirmation_root = Path(args.confirmation_dir)
    confirmation = _load_json(confirmation_root / "metrics.json")

    development = WindowBatch.from_npz(args.dev_data)
    dev_patients, dev_records, dev_durations = _batch_identity(
        development, _load_durations(args.dev_durations)
    )
    dev_event_rows = _load_event_table(args.events_csv, "dev")
    _validate_event_rows(
        dev_event_rows, dev_patients, dev_records, dev_durations, "dev"
    )
    dev_events = [row["interval"] for row in dev_event_rows]
    with np.load(confirmation_root / "dev_candidates.npz") as values:
        dev_candidates = {name: values[name] for name in values.files}
    from xgboost import XGBClassifier

    model = XGBClassifier()
    model.load_model(confirmation_root / "confirmation_model.ubj")
    calibration = confirmation["confirmation"]["calibrator"]
    calibrator = PlattCalibrator(**calibration)
    dev_probability = calibrator.transform(
        _positive_probability(model, dev_candidates["features"])
    )
    fine_thresholds = np.round(np.arange(0.005, 0.0100001, 0.0001), 4)
    selected_fine, _ = select_confirmation_threshold(
        dev_candidates,
        dev_probability,
        dev_events,
        dev_durations,
        fine_thresholds,
        confirmation["confirmation"]["refractory_seconds"],
        args.early_detection_tolerance_seconds,
        confirmation["confirmation"]["minimum_dev_sensitivity"],
        confirmation["confirmation"]["maximum_dev_duty_cycle"],
    )

    evaluation = WindowBatch.from_npz(args.eval_data)
    patients, records, durations = _batch_identity(
        evaluation, _load_durations(args.eval_durations)
    )
    event_rows = _load_event_table(args.events_csv, "eval")
    _validate_event_rows(event_rows, patients, records, durations, "eval")
    events = [row["interval"] for row in event_rows]

    with np.load(confirmation_root / "eval_candidates.npz") as values:
        candidates = {name: values[name] for name in values.files}
    confirmed_alarms = finalize_confirmed_alarms(
        candidates,
        candidates["confirmation_probability"],
        confirmation["confirmation"]["threshold"],
        confirmation["confirmation"]["refractory_seconds"],
    )
    recomputed = event_metrics(
        events,
        confirmed_alarms,
        durations,
        args.early_detection_tolerance_seconds,
    ).to_dict()
    recorded = confirmation["eval"]["confirmed_event"]
    for field in ("events", "detected_events", "false_alarms"):
        if recomputed[field] != recorded[field]:
            raise ValueError(f"confirmation metric mismatch for {field}")

    fine_alarms = finalize_confirmed_alarms(
        candidates,
        candidates["confirmation_probability"],
        selected_fine["threshold"],
        confirmation["confirmation"]["refractory_seconds"],
    )
    fine_event = event_metrics(
        events,
        fine_alarms,
        durations,
        args.early_detection_tolerance_seconds,
    ).to_dict()
    patient_by_record = {
        str(record_id): str(patient_id)
        for patient_id, record_id in zip(
            evaluation.patient_ids, evaluation.record_ids
        )
    }
    fine_event_rows = _event_diagnostics(
        events,
        fine_alarms,
        args.early_detection_tolerance_seconds,
        patient_by_record,
    )
    fine_strata = _duration_metrics(fine_event_rows)

    confirmation_per_patient = _confirmation_patient_metrics(
        evaluation,
        events,
        confirmed_alarms,
        durations,
        args.early_detection_tolerance_seconds,
    )
    fine_per_patient = _confirmation_patient_metrics(
        evaluation,
        events,
        fine_alarms,
        durations,
        args.early_detection_tolerance_seconds,
    )
    gate_per_patient = {
        patient_id: values["event"]
        for patient_id, values in gate["eval"]["per_patient"].items()
    }
    rows = [
        _row(
            "TUSZ baseline 80-D",
            80,
            False,
            False,
            baseline["eval"]["event"],
            baseline["eval"]["duration_strata"],
            baseline["eval"]["patient_macro"],
            "legacy window-start interval",
        ),
        _row(
            "TUSZ baseline 80-D + TUAR artifact gate",
            80,
            True,
            False,
            gate["eval"]["selected"]["event"],
            gate["eval"]["selected_duration_strata"],
            _macro_metrics(gate_per_patient),
            "legacy window-start interval",
        ),
        _row(
            "TUSZ candidate confirmation 460-D",
            460,
            True,
            True,
            recorded,
            confirmation["eval"]["confirmed_duration_strata"],
            _macro_metrics(confirmation_per_patient),
            "strict feature-availability issuance (+1 s)",
        ),
        _row(
            "TUSZ candidate confirmation 460-D, fine dev threshold",
            460,
            True,
            True,
            fine_event,
            fine_strata,
            _macro_metrics(fine_per_patient),
            "strict feature-availability issuance (+1 s)",
        ),
    ]

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with (output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "status": "post-baseline comparative benchmark; not untouched confirmation",
        "timing_comparability_warning": (
            "The 460-D branch uses strict +1 s feature-availability issuance; "
            "legacy baseline rows retain their recorded window-start intervals."
        ),
        "schemes": rows,
        "fine_confirmation_selection": {
            "threshold": selected_fine["threshold"],
            "dev_event": selected_fine["metrics"].to_dict(),
            "eval_event": fine_event,
        },
        "confirmation_per_patient": confirmation_per_patient,
    }
    (output / "comparison.json").write_text(
        json.dumps(_json_safe(payload), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    _plot(rows, output / "comparison.png")
    print(json.dumps(_json_safe(rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
