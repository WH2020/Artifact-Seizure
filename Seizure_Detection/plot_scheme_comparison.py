"""Create a same-holdout comparison figure for the TUEP detector branches."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager, rcParams
import numpy as np


_FONT_PATH = Path(r"C:\Windows\Fonts\msyh.ttc")
if _FONT_PATH.exists():
    font_manager.fontManager.addfont(str(_FONT_PATH))
    rcParams["font.family"] = "Microsoft YaHei"
    rcParams["axes.unicode_minus"] = False


def load_metrics(base):
    baseline = json.loads((base / "seizure_only_tuep_v3_1_0_ceribell8_holdout" / "metrics.json").read_text(encoding="utf-8"))
    gate = json.loads((base / "cascade_tuep_v3_1_0_ceribell8_temporal_spatial460_filtered_tuar_gate" / "cascade_artifact_gate.json").read_text(encoding="utf-8"))
    replaced_path = base / "replaced_cascade_enhanced460_tuep_v3_1_0_seed42" / "replaced_cascade_metrics.json"
    rows = [
        {
            "scheme_id": "baseline80",
            "scheme": "原方案\n80维单级",
            "event_sensitivity": baseline["test_event"]["event_sensitivity"],
            "false_alarms_per_hour": baseline["test_event"]["false_alarms_per_hour"],
            "alarm_duty_cycle": baseline["test_event"]["alarm_duty_cycle"],
            "latency_seconds": baseline["test_event"]["median_detection_latency_seconds"],
            "window_sensitivity": baseline["test_window"]["sensitivity"],
            "window_specificity": baseline["test_window"]["specificity"],
            "window_precision": baseline["test_window"]["precision"],
            "window_f1": baseline["test_window"]["f1"],
            "detected_events": baseline["test_event"]["detected_events"],
            "events": baseline["test_event"]["events"],
        },
        {
            "scheme_id": "cascade460_ungated",
            "scheme": "当前分支\n460维级联\n未接伪迹",
            "event_sensitivity": gate["test_ungated"]["event"]["event_sensitivity"],
            "false_alarms_per_hour": gate["test_ungated"]["event"]["false_alarms_per_hour"],
            "alarm_duty_cycle": gate["test_ungated"]["event"]["alarm_duty_cycle"],
            "latency_seconds": gate["test_ungated"]["event"]["median_detection_latency_seconds"],
            "window_sensitivity": gate["test_ungated"]["window"]["sensitivity"],
            "window_specificity": gate["test_ungated"]["window"]["specificity"],
            "window_precision": gate["test_ungated"]["window"]["precision"],
            "window_f1": gate["test_ungated"]["window"]["f1"],
            "detected_events": gate["test_ungated"]["event"]["detected_events"],
            "events": gate["test_ungated"]["event"]["events"],
        },
        {
            "scheme_id": "cascade460_filtered_tuar",
            "scheme": "当前方案\n460维级联\n+过滤TUAR伪迹",
            "event_sensitivity": gate["test"]["event"]["event_sensitivity"],
            "false_alarms_per_hour": gate["test"]["event"]["false_alarms_per_hour"],
            "alarm_duty_cycle": gate["test"]["event"]["alarm_duty_cycle"],
            "latency_seconds": gate["test"]["event"]["median_detection_latency_seconds"],
            "window_sensitivity": gate["test"]["window"]["sensitivity"],
            "window_specificity": gate["test"]["window"]["specificity"],
            "window_precision": gate["test"]["window"]["precision"],
            "window_f1": gate["test"]["window"]["f1"],
            "detected_events": gate["test"]["event"]["detected_events"],
            "events": gate["test"]["event"]["events"],
        },
    ]
    if replaced_path.exists():
        replaced = json.loads(replaced_path.read_text(encoding="utf-8"))
        rows.append({
            "scheme_id": "replaced460_filtered_tuar",
            "scheme": "新分支\n80维候选\n+460维确认\n+过滤TUAR伪迹",
            "event_sensitivity": replaced["test"]["event"]["event_sensitivity"],
            "false_alarms_per_hour": replaced["test"]["event"]["false_alarms_per_hour"],
            "alarm_duty_cycle": replaced["test"]["event"]["alarm_duty_cycle"],
            "latency_seconds": replaced["test"]["event"]["median_detection_latency_seconds"],
            "window_sensitivity": replaced["test"]["window"]["sensitivity"],
            "window_specificity": replaced["test"]["window"]["specificity"],
            "window_precision": replaced["test"]["window"]["precision"],
            "window_f1": replaced["test"]["window"]["f1"],
            "detected_events": replaced["test"]["event"]["detected_events"],
            "events": replaced["test"]["event"]["events"],
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--output-png", required=True)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()
    base = Path(args.results_dir)
    rows = load_metrics(base)
    replaced_path = base / "replaced_cascade_enhanced460_tuep_v3_1_0_seed42" / "replaced_cascade_metrics.json"
    output_png = Path(args.output_png)
    output_json = Path(args.output_json)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    colors = ["#667085", "#2F80ED", "#D95F02", "#7A3E9D"]
    labels = [row["scheme"] for row in rows]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=180)
    fig.patch.set_facecolor("white")
    fig.suptitle("TUEP 同一测试集：癫痫检测方案性能对比", fontsize=18, fontweight="bold", y=0.98)
    fig.text(0.5, 0.945, "26 次发作事件，非发作时长 80.60 小时；测试集仅用于最终评估", ha="center", fontsize=10, color="#667085")

    def bar_panel(ax, key, title, ylabel, percent=False, lower_is_better=False):
        values = np.asarray([row[key] for row in rows], dtype=float)
        if percent:
            values = values * 100.0
        bars = ax.bar(x, values, color=colors, width=0.62, edgecolor="white", linewidth=1.0)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, labels, fontsize=9)
        ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        if lower_is_better:
            ax.text(0.99, 0.96, "越低越好", transform=ax.transAxes, ha="right", va="top", fontsize=9, color="#667085")
        for bar, value in zip(bars, values):
            text = f"{value:.2f}%" if percent else f"{value:.2f}"
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), text, ha="center", va="bottom", fontsize=9, fontweight="bold")

    bar_panel(axes[0, 0], "event_sensitivity", "事件灵敏度", "灵敏度", percent=True)
    bar_panel(axes[0, 1], "false_alarms_per_hour", "误报率", "次/小时", lower_is_better=True)
    bar_panel(axes[1, 0], "alarm_duty_cycle", "报警占空比", "%", percent=True, lower_is_better=True)
    bar_panel(axes[1, 1], "latency_seconds", "中位检测延迟", "秒", lower_is_better=True)
    fig.text(0.5, 0.015, "新 460 维确认模型已接入并冻结验证参数；测试集结果仍未显示事件召回改善。", ha="center", fontsize=11, color="#B54708")
    plt.tight_layout(rect=(0.02, 0.05, 0.98, 0.91))
    fig.savefig(output_png, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    payload = {
        "comparison_scope": "same TUEP test holdout",
        "events": 26,
        "nonseizure_hours": 80.59611111111111,
        "source_files": [
            str(base / "seizure_only_tuep_v3_1_0_ceribell8_holdout" / "metrics.json"),
            str(base / "cascade_tuep_v3_1_0_ceribell8_temporal_spatial460_filtered_tuar_gate" / "cascade_artifact_gate.json"),
        ],
        "rows": rows,
        "changes_current_vs_baseline": {
            "event_sensitivity_delta_pp": (rows[2]["event_sensitivity"] - rows[0]["event_sensitivity"]) * 100,
            "false_alarms_per_hour_change_percent": (rows[2]["false_alarms_per_hour"] / rows[0]["false_alarms_per_hour"] - 1) * 100,
            "alarm_duty_cycle_change_percent": (rows[2]["alarm_duty_cycle"] / rows[0]["alarm_duty_cycle"] - 1) * 100,
            "latency_change_seconds": rows[2]["latency_seconds"] - rows[0]["latency_seconds"],
        },
        "changes_gate_vs_ungated": {
            "event_sensitivity_delta_pp": (rows[2]["event_sensitivity"] - rows[1]["event_sensitivity"]) * 100,
            "false_alarms_per_hour_change_percent": (rows[2]["false_alarms_per_hour"] / rows[1]["false_alarms_per_hour"] - 1) * 100,
            "alarm_duty_cycle_change_percent": (rows[2]["alarm_duty_cycle"] / rows[1]["alarm_duty_cycle"] - 1) * 100,
            "latency_change_seconds": rows[2]["latency_seconds"] - rows[1]["latency_seconds"],
        },
    }
    if replaced_path.exists():
        payload["source_files"].append(str(replaced_path))
        payload["changes_replaced_vs_current"] = {
            "event_sensitivity_delta_pp": (rows[-1]["event_sensitivity"] - rows[2]["event_sensitivity"]) * 100,
            "false_alarms_per_hour_change_percent": (rows[-1]["false_alarms_per_hour"] / rows[2]["false_alarms_per_hour"] - 1) * 100,
            "alarm_duty_cycle_change_percent": (rows[-1]["alarm_duty_cycle"] / rows[2]["alarm_duty_cycle"] - 1) * 100,
            "latency_change_seconds": rows[-1]["latency_seconds"] - rows[2]["latency_seconds"],
        }
    output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
