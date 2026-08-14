# 事件均衡确认模型对照报告

## 结论

该实验分支不通过验证集替换标准，应保留为失败但有信息价值的实验分支。
事件均衡改善了窗口概率排序，但没有提高事件检出，并增加了误报与报警占空比。

## 验证集

- `validation_probability_roc_auc`：0.896550 -> 0.902581 （变化 +0.006031）。
- `validation_probability_average_precision`：0.095839 -> 0.128835 （变化 +0.032996）。
- `validation_event_sensitivity`：0.364583 -> 0.354167 （变化 -0.010417）。
- `validation_false_alarms_per_hour`：2.036767 -> 2.147461 （变化 +0.110694）。
- `validation_window_f1`：0.211116 -> 0.238817 （变化 +0.027701）。

## 测试集后验诊断

- `test_event_sensitivity_diagnostic`：0.153846 -> 0.153846。
- `test_false_alarms_per_hour_diagnostic`：8.722505 -> 9.479366。
- `test_alarm_duty_cycle_diagnostic`：0.049368 -> 0.062882。
- `test_window_f1_diagnostic`：0.128939 -> 0.110998。

## 目标患者

- `tuep::aaaaaoom`：检出 4 -> 4；确认概率最大值 0.4952 -> 0.5162。
- `tuep::aaaaaooo`：检出 0 -> 0；确认概率最大值 0.0755 -> 0.0604。
- `tuep::aaaaapkm`：检出 0 -> 0；确认概率最大值 0.0152 -> 0.0348。

## 判定依据

- 验证事件灵敏度不下降：False。
- 验证误报率不增加：False。
- 分支接受：False。
- 测试集结果只作后验诊断，不参与接受判定或后续调参。
