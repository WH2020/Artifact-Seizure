# Optimized Artifact-Aware Seizure Model

## Objective

Reduce false alarms during continuous monitoring without selecting thresholds on the test set. This is a research pipeline and is not approved for clinical use.

## Architecture

Both models use the same four temporal channels and the same one-second feature schema (`temporal4_robust40_v1`). Each channel contributes:

- log RMS and robust amplitude range;
- normalized line length;
- spectral entropy;
- energy ratio above 80 Hz;
- relative Haar energy in A4, D4, D3, D2, and D1.

The artifact and seizure classifiers produce calibrated probabilities. Artifact probability softly reduces seizure probability, while a high-confidence seizure score bypasses the gate. A causal M-of-N voter then creates alarms, merges short gaps, enforces a minimum duration, and applies a refractory period.

## Data Contract

Every window must retain:

- `patient_ids`;
- `record_ids`;
- `starts_seconds`;
- `window_seconds`;
- `feature_schema_id`.

For training, the record-duration mapping uses globally unique stream keys in the form `patient_id::record_id`. Event metrics must be calculated only from streams in the evaluated split.

These fields are mandatory because random window splitting is not an acceptable validation method.

Patient identifiers must include a dataset namespace (for example,
`chbmit::chb01`) so independently sourced cohorts cannot collide. Inference
uses globally unique stream IDs in the form `patient_id::record_id`.

## Training Protocol

1. Regenerate TUAR artifact features and CHB-MIT seizure features with `extract_robust_features()`.
2. Include seizure-free CHB-MIT records, not only `RECORDS-WITH-SEIZURES`.
3. Split complete patients for patient-independent evaluation, or complete records for patient-specific evaluation.
4. Fit both XGBoost models on the training groups.
5. Fit Platt calibration and select the alarm operating point on validation groups only.
6. Freeze the models, calibrators, feature schema, and alarm configuration.
7. Evaluate the test groups once. Report both window metrics and event metrics.

For patient-independent splitting, freeze test patient IDs from the sorted IDs
and random seed before reading any labels. Class-aware balancing is allowed only
between the remaining training and validation patients. Do not choose a test
split by searching for balanced event counts.

Because continuous EEG has a very low seizure-window prior, calibrated seizure
probabilities may be well below 0.5. The validation search therefore includes
thresholds from 0.0005 upward; these values are operating points for calibrated
continuous-monitoring probabilities, not uncalibrated classifier scores. The
positive-class weight is an explicit training parameter and must be selected
from development data rather than the test split.

The current implementation evaluates complete streams causally in batch form.
A deployment that calls inference on successive chunks still needs a persistent,
per-stream alarm-state wrapper so voting and refractory state survive chunk boundaries.

The event matcher uses alarm onset, not arbitrary interval overlap. An alarm
matches an event only when its onset is between the configured early-detection
tolerance and the annotated event end; the default training tolerance is 30
seconds. Operating-point selection also requires the validation non-seizure
alarm duty cycle to remain at or below 10% by default. These guardrails prevent
a nearly continuous alarm from appearing to have good sensitivity and a low
false-alarm count. A formal deployment study should still report pre-onset
warnings separately from alarms first raised after electrographic onset.

Siena has no artifact ground truth. Siena experiments therefore run the
seizure-only path with artifact suppression disabled. Its EDF headers also
declare heterogeneous hardware high-pass/low-pass settings, so frequency
features can shift by patient or recording even when the nominal feature schema
matches another dataset.

## Required Reports

- window sensitivity, specificity, precision, and F1;
- event sensitivity and detection latency;
- false alarms per non-seizure hour;
- alarms overlapping an already detected seizure, reported separately as censored/repeated alarms;
- non-seizure alarm duty cycle;
- per-patient and per-record results;
- results with and without artifact gating;
- external-dataset results without retuning the operating point.

## Migration Notes

The original scripts remain unchanged for paper reproduction. The optimized implementation is under `Seizure_Detection/optimized_pipeline/` and intentionally does not use `drop_anomaly()`, because that function reads test labels and cannot run online.

Run dependency-light tests with:

```powershell
python -m unittest discover -s tests -v
```

After generating the two `WindowBatch` NPZ files and the stream-duration JSON, train with:

```powershell
python Seizure_Detection/train_optimized.py `
  --seizure-data path/to/seizure_windows.npz `
  --artifact-data path/to/artifact_windows.npz `
  --record-durations path/to/record_durations.json `
  --output-dir results/optimized_detector `
  --minimum-event-sensitivity 0.8 `
  --maximum-alarm-duty-cycle 0.1 `
  --early-detection-tolerance-seconds 30
```

The output contains two XGBoost model files, calibrated operating-point metadata, validation metrics, and immutable split indices. If the artifact model is unavailable during inference, the detector fails open to the seizure-only path.
