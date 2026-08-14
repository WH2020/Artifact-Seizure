Copyright (C) 2024 ETH Zurich, Switzerland. SPDX-License-Identifier: Apache-2.0. See LICENSE file at the root of the repository for details.

Authors: Thorir Mar Ingolfsson, Simone Benatti, Xiaying Wang, Adriano Bernini, Pauline Ducouret, Philippe Ryvlin, Sandor Beniczky, Luca Benini & Andrea Cossettini 

# Seizure Detection
This project provides the experimental environment used to produce the results reported in the paper *Minimizing artifact-induced false-alarms for seizure detection in wearable EEG devices with gradient-boosted tree classifiers* available on [Nature](https://www.nature.com/articles/s41598-024-52551-0). If you find this work useful in your research, please cite
```
@article{ingolfsson2024minimizing,
  title={Minimizing artifact-induced false-alarms for seizure detection in wearable EEG devices with gradient-boosted tree classifiers},
  author={Ingolfsson, Thorir Mar and Benatti, Simone and Wang, Xiaying and Bernini, Adriano and Ducouret, Pauline and Ryvlin, Philippe and Beniczky, Sandor and Benini, Luca and Cossettini, Andrea},
  journal={Scientific Reports},
  volume={14},
  number={1},
  pages={2980},
  year={2024},
  publisher={Nature Publishing Group UK London}
}
```
## Getting started

### Prerequisites

* This code is based on Python 3, and [Anaconda3](https://www.anaconda.com/distribution/) is required.
* You will need to download the CHB-MIT dataset, which is available [here](https://physionet.org/content/chbmit/1.0.0/). Once downloaded, configure `data_dir` and `data_save` in `make_data.py` (and other relevant scripts) to point to the dataset and the directory where you would like to save processed features.

### Installing
Navigate to the main folder and create the environment using Anaconda:
```
conda env create -f XGBoost.yml -n XGBoost 
conda activate XGBoost
```
Note: The environment file (`XGBoost.yml`) was created on a Linux machine, so it might need modifications for compatibility with other operating systems.

## Usage

**Generate Dataset Features**:  
First and foremest the dataset needs to be created. This is done by running the make_data.py file. This will generate the required feqtures from the raw EEG data. Both subject specific features and global features. Do this by running:
```
python make_data.py
```
Ensure that `data_dir` and `data_save` in `make_data.py` and other scripts point to the CHB-MIT dataset location and the desired output directory. For example, `data_dir` might look like: `path_to_downloaded_dataset/chbmit/1.0.0/`.

**Train Models**:

- **Global Model**:  
  Run the following command to train an XGBoost model on global features:
  ```
  python train_xgboost.py
  ```

- **Subject-Specific Model**:  
  Run the following commands to train XGBoost models on subject-specific features with different cross-validation methods:
  ```
  python train_xgboost_LOOCV.py    # Leave-One-Out Cross-Validation
  python train_xgboost_RFCV.py     # Rolling Window Cross-Validation
  python train_xgboost_WFCV.py     # Walk-Forward Cross-Validation
  ```

## Results

To view the results, open and run the `read_results.ipynb` notebook. This notebook will load the results from each model and cross-validation method and display a summary table with relevant evaluation metrics.

## Optimized artifact-aware pipeline

The original scripts above are retained for paper reproduction. A leakage-resistant redesign is available in `optimized_pipeline/`. It adds a shared robust feature schema, patient/record group splitting, validation-only probability calibration and threshold selection, artifact-aware seizure scoring, causal alarm generation, and event-level false-alarm metrics.

See `../docs/optimized-model-design.md` for the architecture, data contract, training protocol, and required evaluation reports.

Generate a CHB-MIT seizure `WindowBatch` directly from raw EDF files with:

```powershell
python prepare_chbmit_optimized.py `
  --data-root "E:\WorkSpace\Epilepsy Detection\CHB-MIT\DESTINATION" `
  --output results\chbmit_windows.npz `
  --durations-output results\chbmit_record_durations.json
```

Train the seizure-only optimized baseline when artifact-labelled TUAR data is
not available:

```powershell
python train_seizure_only_optimized.py `
  --seizure-data results\chbmit_windows.npz `
  --record-durations results\chbmit_record_durations.json `
  --output-dir results\seizure_only_detector `
  --minimum-event-sensitivity 0.8 `
  --maximum-alarm-duty-cycle 0.1 `
  --early-detection-tolerance-seconds 30
```

Use `--positive-class-weight` only after selecting it on development data. The
test split must not be used to choose this value. Event matching uses alarm
onset with the configured early-detection tolerance; validation selection also
rejects candidates above the configured non-seizure alarm duty-cycle limit.

For Siena Scalp EEG, use the audited Siena adapter to construct the old-name
temporal montage, anti-alias resample 512 Hz to 256 Hz, and apply the frozen
`primary_45` annotation policy:

```powershell
python prepare_siena_optimized.py `
  --data-root "E:\WorkSpace\Epilepsy Detection\data\DESTINATION" `
  --siena-adapter-dir "E:\WorkSpace\Epilepsy Detection\.worktrees\chbmit-explainable-features\CHB-MIT\dwt_xgboost_benchmark" `
  --output results\optimized\siena_windows.npz `
  --durations-output results\optimized\siena_durations.json `
  --audit-output results\optimized\siena_audit.json
```

Siena does not provide artifact labels, so it can train and evaluate only the
seizure-only detector. Use `--verify-checksums` for a formal raw-data
conversion. Siena EDF files also declare heterogeneous hardware prefilters;
results from the 40-feature schema must therefore be treated as a separate
domain experiment rather than a direct like-for-like comparison with CHB-MIT.

The patient-independent splitter freezes test patients from sorted patient IDs
and the random seed before reading labels. Labels are used only to balance the
remaining train and validation patients. The training output includes a
`run_manifest.json` containing input, source, and model SHA-256 fingerprints.

For TUSZ v2.0.6, use the official patient-disjoint `train/dev/eval` partitions
with the Ceribell 8-channel, 80-feature schema. Validate all three prepared
archives against the exact event table before training:

```powershell
python validate_tusz_prepared.py `
  --input-dir results\optimized\tusz_v2_0_6_ceribell8_official `
  --events-csv results\optimized\tusz_v2_0_6_integration_audit\tusz_events.csv `
  --output results\optimized\tusz_v2_0_6_ceribell8_official\validation_manifest.json
```

Train with `train` only, fit Platt calibration and freeze the alarm operating
point on `dev`, then evaluate `eval` once:

```powershell
python train_tusz_official_baseline.py `
  --train-data results\optimized\tusz_v2_0_6_ceribell8_official\tusz_v2_0_6_train_ceribell8_windows.npz `
  --train-durations results\optimized\tusz_v2_0_6_ceribell8_official\tusz_v2_0_6_train_ceribell8_durations.json `
  --dev-data results\optimized\tusz_v2_0_6_ceribell8_official\tusz_v2_0_6_dev_ceribell8_windows.npz `
  --dev-durations results\optimized\tusz_v2_0_6_ceribell8_official\tusz_v2_0_6_dev_ceribell8_durations.json `
  --eval-data results\optimized\tusz_v2_0_6_ceribell8_official\tusz_v2_0_6_eval_ceribell8_windows.npz `
  --eval-durations results\optimized\tusz_v2_0_6_ceribell8_official\tusz_v2_0_6_eval_ceribell8_durations.json `
  --events-csv results\optimized\tusz_v2_0_6_integration_audit\tusz_events.csv `
  --output-dir results\optimized\tusz_v2_0_6_ceribell8_official_baseline80_seed42
```

Event metrics use the exact audit event table. Separate source events can
collapse into one contiguous segment after one-second binary windowization;
therefore `labels_to_intervals` is suitable for window diagnostics but must not
replace the source event table for event sensitivity or short-event analysis.

Recompute the saved eval result without changing its frozen configuration:

```powershell
python verify_tusz_official_baseline.py `
  --baseline-dir results\optimized\tusz_v2_0_6_ceribell8_official_baseline80_seed42 `
  --eval-data results\optimized\tusz_v2_0_6_ceribell8_official\tusz_v2_0_6_eval_ceribell8_windows.npz `
  --eval-durations results\optimized\tusz_v2_0_6_ceribell8_official\tusz_v2_0_6_eval_ceribell8_durations.json `
  --events-csv results\optimized\tusz_v2_0_6_integration_audit\tusz_events.csv
```

## License and Attribution

This code is licensed under the Apache License 2.0. Please refer to the LICENSE file at the root of the repository for details.
