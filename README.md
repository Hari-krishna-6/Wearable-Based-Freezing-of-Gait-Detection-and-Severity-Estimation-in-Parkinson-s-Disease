# Wearable Sensor-Based Freezing of Gait Detection and Severity Estimation

## Selected Models and Performance

This project uses two classical machine learning models to detect Freezing of Gait (FoG) and estimate its severity in people with Parkinson's disease.

| Task | Selected Model | Input Features | Accuracy | F1-score |
|---|---|---:|---:|---:|
| FoG Detection | **XGBoost** | 360 | **85.12%** | **67.39%** |
| FoG Severity Estimation | **LightGBM** | 240 | **71.86%** | **41.56% (Macro)** |

### Model 1: FoG Detection — XGBoost

| Metric | Result |
|---|---:|
| Accuracy | 85.12% |
| Precision | 59.90% |
| Recall | 77.02% |
| F1-score | 67.39% |
| Specificity | 87.14% |
| Balanced Accuracy | 82.08% |
| MCC | 0.5871 |
| ROC-AUC | 0.9104 |
| PR-AUC | 0.7218 |

**Objective:** Classify each sensor window as either No FoG or FoG.

### Model 2: FoG Severity Estimation — LightGBM

| Metric | Result |
|---|---:|
| Accuracy | 71.86% |
| Macro Precision | 43.64% |
| Macro Recall | 40.96% |
| Macro F1-score | 41.56% |
| Weighted F1-score | 69.31% |
| Balanced Accuracy | 40.96% |
| MCC | 0.2233 |
| Macro ROC-AUC | 0.6913 |
| Macro PR-AUC | 0.4532 |

**Objective:** Classify FoG-positive windows into Shuffling, Trembling, or Akinesia.

### Validation Methodology

- 22 participants.
- Leave-One-Subject-Out (LOSO) cross-validation.
- Nested participant-group validation for FoG detection.
- Participant-wise LOSO evaluation for severity estimation.

**Important:** These are cross-validation results, not results from an independent external dataset. Severity estimation remains challenging because of substantial class imbalance, particularly in the Shuffling category.

---

## 1. Project Overview

Freezing of Gait (FoG) is a common motor symptom experienced by people with Parkinson's disease. It is characterized by a temporary inability to initiate or continue walking, even when the intention to move is present.

FoG episodes can increase the risk of falls and reduce mobility and independence. Detecting these episodes objectively using wearable sensors can support monitoring and assist clinical assessment.

This project develops a lightweight machine learning framework using wearable Inertial Measurement Unit (IMU) sensor data to:

1. **Detect Freezing of Gait:** Classify whether a FoG episode is occurring.
2. **Estimate FoG Severity:** Classify detected FoG episodes into three severity categories.

The framework uses accelerometer and gyroscope signals from multiple body locations and evaluates classical machine learning algorithms using participant-independent validation.

## 2. Project Objectives

- Develop a wearable sensor-based FoG detection framework.
- Extract meaningful statistical and frequency-domain features from IMU signals.
- Develop a binary classification model for FoG detection.
- Develop a multiclass classification model for FoG severity estimation.
- Compare multiple classical machine learning algorithms.
- Evaluate generalization to unseen participants.
- Investigate the effect of class imbalance on model performance.
- Keep the approach computationally lightweight by using classical ML algorithms rather than deep learning architectures.

## 3. Dataset

### FoG-STAR Dataset

This project uses the **FoG-STAR dataset**, available through Zenodo.

- Dataset: FoG-STAR
- Zenodo record: [17838806](https://zenodo.org/records/17838806)
- Participants: 22 people with Parkinson's disease.
- Sensor sampling frequency: 60 Hz.
- IMU sensors: 4.
- Total sensor channels: 24.

### Sensor Configuration

Each participant was equipped with four wearable IMU sensors:

| Sensor | Location |
|---|---|
| ankleL | Left ankle |
| ankleR | Right ankle |
| back | Lower back (L3–L5) |
| wrist | Most-affected wrist |

Each sensor provides:
- 3-axis accelerometer data (X, Y, Z).
- 3-axis gyroscope data (X, Y, Z).

Therefore:
- 6 channels per sensor.
- 4 sensors.
- 24 total sensor channels.

### Dataset Files

| File | Description |
|---|---|
| `sensor_data.csv` | Time-series IMU measurements and activity/FoG annotations |
| `clinical_data.csv` | Participant-level clinical information |
| `README.txt` | Dataset documentation |

### Sensor Data Columns

The sensor dataset contains:
- `timestamp`
- 24 accelerometer and gyroscope channels
- `activity`
- `fog`
- `fog_severity`
- `subjectID`
- `sessionID`
- `taskID`

### Activity Labels

| Label | Activity |
|---|---|
| 1 | Walk |
| 2 | Sit |
| 3 | Stand |
| 4 | Sit-to-stand |
| 5 | Stand-to-sit |
| 6 | Turn-right |
| 7 | Turn-left |

Activity 0 was present in the raw dataset but was not documented in the dataset README. These samples were excluded.

### FoG Labels

| Label | Meaning |
|---|---|
| 0 | No Freezing of Gait |
| 1 | Freezing of Gait |

### FoG Severity Labels

| Label | Severity |
|---|---|
| 1 | Shuffling |
| 2 | Trembling |
| 3 | Akinesia |

### Task Labels

| Label | Task |
|---|---|
| 1 | Timed Up-and-Go |
| 2 | Stand 1 minute |
| 3 | Walk back and forth |
| 4 | Walk with doorway |
| 5 | Walk with water |
| 6 | Walk with counting |
| 7 | 360-degree turn |

## 4. Data Preprocessing

The raw sensor dataset initially contained 329,027 samples. The preprocessing workflow was performed before window generation and model training.

### 4.1 Dataset Filtering

Activity 0 was excluded because its meaning was not documented.

- Original samples: 329,027
- Excluded Activity 0 samples: 5,197
- Remaining samples: 323,830

Only documented activities from 1 to 7 were retained.

### 4.2 Missing Value Analysis

Missing values were identified across the 24 sensor channels. Missingness was not uniformly distributed across participants; some participants had substantially more missing sensor measurements than others.

For the initial complete-case baseline, rows containing missing values in any of the 24 sensor channels were removed.

- Samples before complete-case filtering: 323,830
- Incomplete samples removed: 47,618
- Complete sensor samples: 276,212

### 4.3 Temporal Gap Investigation

After removing incomplete rows, a temporal discontinuity was identified in:
- Participant: 9
- Session: 1
- Task: 6

Six missing sensor timestamps were reconstructed using linear interpolation between neighboring observations.

The reconstructed rows were retained for sensor continuity, but their FoG and severity labels were left unknown. Any supervised learning window containing one of these unlabeled rows was excluded.

After reconstruction and complete-case filtering:
- Cleaned samples: 276,218
- Missing sensor values: 0
- Missing FoG/severity labels: 6

### 4.4 Data Integrity Checks

The following checks were performed:
- Duplicate row detection.
- Data type verification.
- Infinite value detection.
- Sensor value range inspection.
- FoG and severity label consistency checks.
- Temporal continuity checks.

Sensor values were retained without clipping or outlier removal.

### 4.5 Final Preprocessed Dataset

| Property | Value |
|---|---:|
| Samples | 276,218 |
| Sensor channels | 24 |
| Participants | 22 |
| Recording groups | 88 |
| Missing sensor values | 0 |
| Missing annotation rows | 6 |

A recording group is defined by the combination of participant, session, and task.

## 5. Sliding Window Generation

The continuous sensor signals were divided into overlapping windows.

### Window Configuration

| Parameter | Value |
|---|---:|
| Sampling frequency | 60 Hz |
| Window duration | 2 seconds |
| Samples per window | 120 |
| Window step | 1 second |
| Step size | 60 samples |
| Overlap | 50% |
| Sensor channels | 24 |

Each window contains **120 time steps × 24 sensor channels**, giving an input shape of `(120, 24)`.

### Window Segmentation Rules

- Windows cannot cross participant boundaries.
- Windows cannot cross session boundaries.
- Windows cannot cross task boundaries.
- Windows cannot cross temporal recording gaps greater than 0.025 seconds.
- Activity transitions are allowed within a window.
- Windows containing unknown FoG or severity annotations are excluded from supervised training.

### Window-Level FoG Label

A binary label is assigned using the proportion of FoG-positive samples within a window:

`FoG = 1 if mean(FoG labels) >= 0.5`

Otherwise, `FoG = 0`. A tie is therefore classified as FoG.

### Window-Level Severity Label

Severity is determined using only FoG-positive samples within a window. The most frequent severity category among those samples is assigned to the window.

Windows without FoG samples receive severity label 0 and are not used to train the severity model.

### Generated Windows

| Property | Value |
|---|---:|
| Total windows | 4,469 |
| Window shape | 120 × 24 |
| FoG detection windows | 4,469 |
| Severity estimation windows | 892 |

### FoG Window Distribution

| Class | Windows | Percentage |
|---|---:|---:|
| No FoG | 3,577 | 80.04% |
| FoG | 892 | 19.96% |
| **Total** | **4,469** | **100%** |

### Severity Window Distribution

Only FoG-positive windows are considered.

| Severity | Windows | Percentage |
|---|---:|---:|
| Shuffling | 44 | 4.93% |
| Trembling | 191 | 21.41% |
| Akinesia | 657 | 73.65% |
| **Total** | **892** | **100%** |

The severity dataset has substantial class imbalance, particularly for Shuffling.

## 6. Feature Extraction

Classical machine learning algorithms require a two-dimensional feature matrix. Features were therefore extracted from each 120 × 24 sensor window.

Two feature groups were investigated:
1. Statistical features.
2. Frequency-domain features.

### 6.1 Statistical Features

Ten statistical features were extracted from each sensor channel.

| No. | Feature | Description |
|---|---|---|
| 1 | Mean | Average signal value |
| 2 | Standard Deviation | Measures signal variability |
| 3 | Minimum | Minimum signal value |
| 4 | Maximum | Maximum signal value |
| 5 | Median | Middle value of the signal |
| 6 | Peak-to-Peak | Difference between maximum and minimum |
| 7 | RMS | Root Mean Square amplitude |
| 8 | Interquartile Range | Spread between the 25th and 75th percentiles |
| 9 | Skewness | Measures signal asymmetry |
| 10 | Kurtosis | Measures distribution shape and tail behavior |

Feature calculation:
- 10 features per channel.
- 24 sensor channels.
- 240 features per window.

Final statistical feature matrix: `X_features.shape = (4469, 240)`.

### 6.2 Frequency-Domain Features

Frequency-domain features were extracted using the Fast Fourier Transform (FFT).

Five features were calculated for each sensor channel.

| No. | Feature | Description |
|---|---|---|
| 1 | Dominant Frequency | Frequency with the highest spectral magnitude |
| 2 | Total Spectral Power | Total signal power in the frequency domain |
| 3 | Spectral Entropy | Measures the distribution of spectral energy |
| 4 | Spectral Centroid | Represents the weighted center of the frequency spectrum |
| 5 | 3–8 Hz Band Power | Power contained within the selected frequency band |

Feature calculation:
- 5 features per channel.
- 24 sensor channels.
- 120 frequency-domain features per window.

Final frequency feature matrix: `X_frequency.shape = (4469, 120)`.

The 3–8 Hz band was included as a frequency-domain feature associated with trembling-related movement. It is not assumed to represent every FoG episode.

### 6.3 Combined Features

Statistical and frequency-domain features were concatenated.

| Feature Group | Number of Features |
|---|---:|
| Statistical | 240 |
| Frequency-domain | 120 |
| **Combined** | **360** |

Final combined feature matrix: `X_combined.shape = (4469, 360)`.

The combined feature representation is used for FoG detection. The statistical feature representation is used for severity estimation.

## 7. Machine Learning Architecture

The project contains two independent classification tasks.

### Model 1: FoG Detection

**Objective:** Determine whether a window contains Freezing of Gait.

- Input: 360 combined features.
- Output: Binary classification.
- Class 0: No FoG.
- Class 1: FoG.

Algorithms evaluated:
- Random Forest
- Support Vector Machine (SVM)
- XGBoost

The final selected algorithm is **XGBoost**.

### Model 2: FoG Severity Estimation

**Objective:** Estimate the severity category of a FoG-positive window.

- Input: 240 statistical features.
- Training data: FoG-positive windows only.
- Output: Three-class classification.

Classes:
- Shuffling
- Trembling
- Akinesia

Algorithms evaluated:
- Random Forest
- Support Vector Machine (SVM)
- XGBoost
- LightGBM

The selected baseline algorithm is **LightGBM**.

The severity model is evaluated separately from the FoG detection model. Its reported performance does not represent the performance of an end-to-end two-stage prediction pipeline.

## 8. Validation Methodology

### Leave-One-Subject-Out Cross-Validation (LOSO)

The dataset contains 22 participants. To evaluate whether the models generalize to unseen participants, Leave-One-Subject-Out cross-validation was used.

The process consists of 22 folds. For each fold:

1. One participant is held out for testing.
2. The remaining 21 participants are used for training.
3. A fresh model is trained.
4. Predictions are generated for the held-out participant.
5. The process is repeated until every participant has been used for testing.

This approach prevents windows from the same participant appearing in both the training and test sets.

It is more appropriate than a random window-level split because overlapping windows from the same participant can otherwise introduce data leakage.

### Threshold Selection for FoG Detection

For the nested FoG detection experiments, the classification threshold was selected using an inner participant-group validation split.

The selected threshold was 0.10 across the 22 XGBoost folds.

The threshold is applied to the predicted FoG probability:

`FoG = 1 if probability >= 0.10`

This prioritizes detecting more FoG windows, although it also increases false positives.

### Evaluation Metrics

For FoG detection:
- Accuracy
- Precision
- Recall
- F1-score
- Specificity
- Balanced Accuracy
- Matthews Correlation Coefficient (MCC)
- ROC-AUC
- PR-AUC

For severity estimation:
- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Weighted F1-score
- Balanced Accuracy
- Matthews Correlation Coefficient (MCC)
- Macro ROC-AUC
- Macro PR-AUC

Macro metrics are particularly important for severity estimation because the three severity classes are highly imbalanced.

## 9. Model 1 Results: FoG Detection

The following results use the 360-feature combined representation and nested LOSO evaluation.

| Metric | Random Forest | SVM | XGBoost |
|---|---:|---:|---:|
| Accuracy | 77.22% | 58.54% | **85.12%** |
| Precision | 46.41% | 31.34% | **59.90%** |
| Recall | **91.26%** | 90.47% | 77.02% |
| F1-score | 61.53% | 46.55% | **67.39%** |
| Specificity | 73.72% | 50.57% | **87.14%** |
| Balanced Accuracy | **82.49%** | 70.52% | 82.08% |
| MCC | 0.5319 | 0.3320 | **0.5871** |
| ROC-AUC | 0.8918 | 0.8523 | **0.9104** |
| PR-AUC | 0.6967 | 0.6682 | **0.7218** |

### Selected Model: XGBoost

XGBoost achieved the highest:
- Accuracy
- Precision
- F1-score
- Specificity
- MCC
- ROC-AUC
- PR-AUC

Random Forest achieved higher recall and slightly higher balanced accuracy.

XGBoost was selected because it provided the strongest overall balance between detection performance and false-positive control among the evaluated models.

**Note:** The SVM experiment used a calibrated SVC configuration, so its probability calibration procedure was not identical to the other models.

## 10. Model 2 Results: FoG Severity Estimation

The severity models were trained using statistical features extracted from FoG-positive windows.

### Model Comparison

| Metric | Random Forest | XGBoost | SVM | LightGBM |
|---|---:|---:|---:|---:|
| Accuracy | 70.00% | 68.72% | 64.57% | **71.86%** |
| Macro Precision | 42.00% | 41.15% | 41.92% | **43.64%** |
| Macro Recall | 41.00% | 40.15% | **41.92%** | 40.96% |
| Macro F1-score | 41.00% | 40.47% | 41.45% | **41.56%** |
| Weighted F1-score | 69.00% | 67.68% | 66.98% | **69.31%** |
| Balanced Accuracy | 41.00% | 40.15% | **41.92%** | 40.96% |
| MCC | 0.1926 | 0.1926 | **0.2264** | 0.2233 |

### Selected Baseline: LightGBM

LightGBM achieved the highest accuracy, macro precision, macro F1-score, and weighted F1-score among the evaluated severity models.

However, the overall differences between the algorithms were small.

### LightGBM Class-Level Performance

| Severity | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Shuffling | 0.10 | 0.07 | 0.08 |
| Trembling | 0.42 | 0.27 | 0.33 |
| Akinesia | 0.79 | 0.89 | 0.84 |

The model performs considerably better on Akinesia than on the other two categories.

Only 3 out of 44 Shuffling windows were correctly identified.

This demonstrates that severity estimation remains a challenging part of the framework.

### Class Imbalance Experiments

Additional experiments were performed using:
- SMOTE with LightGBM.
- Custom class weights with LightGBM.

Neither approach produced a meaningful overall improvement over the original LightGBM baseline.

Therefore, the original LightGBM configuration was retained as the selected baseline.

## 11. Final Model Selection

| Task | Selected Algorithm | Input Features | Output |
|---|---|---:|---|
| FoG Detection | XGBoost | 360 | No FoG / FoG |
| FoG Severity Estimation | LightGBM | 240 | Shuffling / Trembling / Akinesia |

### Why XGBoost for FoG Detection?

- Highest overall F1-score.
- Highest precision among the evaluated models.
- Highest specificity.
- Highest MCC.
- Highest ROC-AUC and PR-AUC.

### Why LightGBM for Severity Estimation?

- Highest accuracy.
- Highest macro precision.
- Highest macro F1-score.
- Highest weighted F1-score.
- Lightweight gradient-boosting approach.

The severity model should still be considered a baseline because its performance on the minority classes is limited.
