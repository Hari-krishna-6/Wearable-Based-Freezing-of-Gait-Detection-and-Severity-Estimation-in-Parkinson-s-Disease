# Wearable Sensor-Based Freezing of Gait Detection and Severity Estimation

## Final Model Performance

This project develops two participant-independent machine learning models using wearable IMU signals from people with Parkinson's disease.

| Task | Final Selected Model | Input Features | Accuracy | Main F1-score |
|---|---|---:|---:|---:|
| FoG Detection | **XGBoost** | 360 | **85.12%** | **67.39%** |
| FoG Severity Estimation | **Ordinal XGBoost** | 50 selected from 240 | **67.71%** | **47.63% (Macro)** |

### Model 1 — FoG Detection: XGBoost

| Metric | Result |
|---|---:|
| Accuracy | **85.12%** |
| Precision | 59.90% |
| Recall | 77.02% |
| F1-score | **67.39%** |
| Specificity | 87.14% |
| Balanced Accuracy | 82.08% |
| MCC | 0.5871 |
| ROC-AUC | 0.9104 |
| PR-AUC | 0.7218 |

**Objective:** Classify each sensor window as either No FoG or FoG.

### Model 2 — FoG Severity Estimation: Ordinal XGBoost

| Metric | Result |
|---|---:|
| Accuracy | **67.71%** |
| Macro Precision | 47.28% |
| Macro Recall | 50.39% |
| Macro F1-score | **47.63%** |
| Weighted F1-score | 70.22% |
| Balanced Accuracy | 50.39% |
| MCC | 0.3116 |
| Mean Participant Accuracy | 51.13% |
| Mean Participant Macro F1 | 23.92% |

**Severity-wise performance**

| Severity | Precision | Recall | F1-score | Correct |
|---|---:|---:|---:|---:|
| Shuffling | 0.11 | 0.27 | 0.16 | 12/44 |
| Trembling | 0.44 | 0.48 | 0.46 | 91/191 |
| Akinesia | 0.86 | 0.76 | 0.81 | 501/657 |

**Objective:** Classify FoG-positive windows into Shuffling, Trembling, or Akinesia.

### Validation Summary

- FoG detection was evaluated using nested participant-wise validation across 22 participants.
- Severity estimation was evaluated using participant-wise Leave-One-Subject-Out (LOSO) validation across 15 participants with FoG-positive severity windows.
- These are cross-validation results, not results from an independent external dataset.
- Severity estimation remains challenging because of substantial class imbalance, particularly in the Shuffling category.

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
- Develop a three-class classification model for FoG severity estimation.
- Compare multiple classical machine learning algorithms.
- Evaluate generalization to unseen participants.
- Investigate the effect of class imbalance on model performance.
- Keep the approach computationally lightweight by using classical ML algorithms rather than deep learning architectures.

## 3. Dataset

### FoG-STAR Dataset

This project uses the **FoG-STAR dataset**, available through [Zenodo record 17838806](https://zenodo.org/records/17838806).

- Participants: 22 people with Parkinson's disease.
- Sensor sampling frequency: 60 Hz.
- IMU sensors: 4.
- Total sensor channels: 24.

### Sensor Configuration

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

For the complete-case baseline, rows containing missing values in any of the 24 sensor channels were removed.

- Samples before complete-case filtering: 323,830
- Incomplete samples removed: 47,618
- Complete sensor samples before temporal reconstruction: 276,212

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

The combined feature representation is used for FoG detection. The statistical feature representation is used for severity estimation. For the final severity model, 50 features are selected within each training fold.

## 7. Machine Learning Architecture

The project contains two separate classification tasks.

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

- Input: Statistical features extracted from FoG-positive windows.
- Initial feature set: 240 statistical features.
- Final model: 50 selected features.
- Training data: FoG-positive windows only.
- Output: Three-class classification.

Classes:
- Shuffling
- Trembling
- Akinesia

Algorithms and approaches evaluated:
- Random Forest
- Support Vector Machine (SVM)
- XGBoost
- LightGBM
- CatBoost
- Ordinal variants of Random Forest, SVM, LightGBM, and XGBoost
- LightGBM regression with rounded class predictions

The final selected algorithm is **Ordinal XGBoost**.

The severity model is evaluated separately from the FoG detection model. Its reported performance does not represent the performance of an end-to-end two-stage prediction pipeline.

## 8. Validation Methodology

### Leave-One-Subject-Out Cross-Validation (LOSO)

Participant-wise Leave-One-Subject-Out validation was used to evaluate whether the models generalize to unseen participants.

For each fold:

1. One participant is held out for testing.
2. All remaining eligible participants are used for training.
3. A fresh model is trained.
4. Predictions are generated for the held-out participant.
5. The process is repeated until every eligible participant has been tested.

This approach prevents windows from the same participant appearing in both the training and test sets.

It is more appropriate than a random window-level split because overlapping windows from the same participant can otherwise introduce data leakage.

- Model 1: 22 participant folds.
- Model 2: 15 participant folds with FoG-positive severity windows.

### Threshold Selection for FoG Detection

For the nested FoG detection experiments, the classification threshold was selected using inner participant-group validation.

The selected threshold was 0.10 across the 22 XGBoost folds.

The threshold is applied to the predicted FoG probability:

`FoG = 1 if probability >= 0.10`

This prioritizes detecting more FoG windows, although it also increases false positives.

### Feature Selection and Model Selection for Severity

Severity feature selection was performed using only the training participants within each outer LOSO fold. The top 50 features were selected from the statistical feature set for that fold.

The ordinal approach uses two cumulative binary classification tasks:

- First classifier: predicts whether severity is greater than 1 (Trembling or Akinesia).
- Second classifier: predicts whether severity is greater than 2 (Akinesia).

The two cumulative predictions are combined to produce the three severity classes.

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

Macro metrics are particularly important for severity estimation because the three severity classes are highly imbalanced.

## 9. Model 1 Results: FoG Detection

The following results use the 360-feature combined representation and nested participant-wise evaluation.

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

The severity models were trained using statistical features extracted from FoG-positive windows. The initial comparison included direct multiclass models and alternative ordinal approaches. Further experiments focused on improving XGBoost.

### 10.1 Algorithm Comparison

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Balanced Accuracy | MCC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest (baseline) | 70.00% | 42.00% | 41.00% | 41.00% | 69.00% | 41.00% | 0.1926 |
| XGBoost (ordinal baseline) | 68.16% | 46.61% | 49.44% | 46.97% | 69.84% | 49.44% | 0.2869 |
| LightGBM (multiclass) | 71.86% | 43.64% | 40.96% | 41.56% | 69.31% | 40.96% | 0.2233 |
| CatBoost (multiclass) | 66.14% | 43.80% | 44.54% | 43.48% | 68.70% | 44.54% | 0.2679 |
| Ordinal LightGBM | 68.95% | 43.26% | 43.72% | 43.35% | 69.23% | 43.72% | 0.2604 |
| LightGBM regression | 54.48% | 45.08% | 40.47% | 36.18% | 57.25% | 40.47% | 0.1675 |
| Ordinal Random Forest | 70.96% | 44.72% | 44.10% | 44.37% | 70.47% | 44.10% | 0.2703 |
| Ordinal SVM | 71.86% | 41.51% | 42.30% | 41.86% | 70.20% | 42.30% | 0.2598 |

### 10.2 XGBoost Feature-Selection Experiments

Feature selection was evaluated using different numbers of selected statistical features.

| Selected Features | Accuracy | Macro F1 | Balanced Accuracy | MCC |
|---:|---:|---:|---:|---:|
| 50 | 71.41% | 47.12% | 47.65% | 0.3437 |
| 100 | 70.63% | 46.24% | 47.21% | 0.3427 |
| 150 | 68.83% | 43.91% | 44.41% | 0.2797 |
| 200 | 70.85% | 45.95% | 46.81% | 0.3333 |
| 240 | 69.96% | 44.39% | 44.80% | 0.2980 |

The top-50 feature configuration was retained for further XGBoost experiments.

### 10.3 XGBoost Hyperparameter and Class-Weight Experiments

Additional XGBoost experiments investigated:
- Model depth and minimum child weight.
- Regularization and split constraints.
- Class-weight multipliers for the two cumulative classifiers.
- Threshold optimization.

The experiments showed trade-offs between overall macro F1 and recognition of the minority Shuffling class.

An earlier weight configuration (1.25/1.0) achieved a Macro F1 of 47.94%, while the final selected configuration (0.75/1.0) achieved a Macro F1 of 47.63%. The final configuration was retained because it provided higher Shuffling recall (27.27% versus 20.45%) and higher balanced accuracy (50.39% versus 49.72%).

These configurations were compared using the same participant-wise LOSO evaluation framework. Their results should therefore be interpreted as model-selection results rather than an independent final performance estimate.

### 10.4 Final Selected Model: Ordinal XGBoost

The final selected severity model is Ordinal XGBoost with 50 fold-wise selected features.

| Metric | Result |
|---|---:|
| Accuracy | **67.71%** |
| Macro Precision | 47.28% |
| Macro Recall | 50.39% |
| Macro F1-score | **47.63%** |
| Weighted F1-score | 70.22% |
| Balanced Accuracy | 50.39% |
| MCC | 0.3116 |

### 10.5 Class-Level Performance

| Severity | Precision | Recall | F1-score | Support | Correct |
|---|---:|---:|---:|---:|---:|
| Shuffling | 0.11 | 0.27 | 0.16 | 44 | 12 |
| Trembling | 0.44 | 0.48 | 0.46 | 191 | 91 |
| Akinesia | 0.86 | 0.76 | 0.81 | 657 | 501 |

### 10.6 Confusion Matrix

Rows represent actual classes and columns represent predicted classes.

| Actual / Predicted | Shuffling | Trembling | Akinesia |
|---|---:|---:|---:|
| Shuffling | 12 | 23 | 9 |
| Trembling | 29 | 91 | 71 |
| Akinesia | 64 | 92 | 501 |

### 10.7 Participant-Wise Results

| Participant | Windows | Accuracy | Macro F1 |
|---:|---:|---:|---:|
| 1 | 177 | 71.19% | 0.2980 |
| 2 | 304 | 85.86% | 0.3362 |
| 3 | 89 | 49.44% | 0.3247 |
| 4 | 5 | 80.00% | 0.2963 |
| 5 | 6 | 83.33% | 0.3030 |
| 9 | 26 | 7.69% | 0.0533 |
| 11 | 60 | 53.33% | 0.3317 |
| 12 | 11 | 54.55% | 0.2500 |
| 13 | 3 | 33.33% | 0.1667 |
| 15 | 62 | 64.52% | 0.2614 |
| 16 | 2 | 0.00% | 0.0000 |
| 19 | 117 | 58.97% | 0.3156 |
| 20 | 17 | 64.71% | 0.2619 |
| 21 | 5 | 60.00% | 0.3889 |
| 22 | 8 | 0.00% | 0.0000 |

- Mean participant accuracy: **51.13%**
- Mean participant macro F1: **23.92%**

The pooled metrics are influenced by participants with more windows. Participants 1 and 2 contribute 481 of the 892 severity windows. Participant-level results also vary considerably, and some participants have very few windows. These factors should be considered when interpreting generalization.

## 11. Final Model Selection

| Task | Selected Algorithm | Input Representation | Accuracy | F1-score |
|---|---|---|---:|---:|
| FoG Detection | **XGBoost** | 360 combined features | 85.12% | 67.39% |
| FoG Severity Estimation | **Ordinal XGBoost** | 50 selected statistical features | 67.71% | 47.63% Macro |

### Why XGBoost for FoG Detection?

- Highest overall F1-score among the evaluated detection models.
- Highest precision and specificity.
- Highest MCC.
- Highest ROC-AUC and PR-AUC.
- Strong overall balance between detecting FoG and controlling false positives.

### Why Ordinal XGBoost for Severity Estimation?

- Highest macro F1 among the final selected XGBoost configurations considered for the chosen trade-off.
- Uses the ordinal relationship between Shuffling, Trembling, and Akinesia through two cumulative classification tasks.
- Fold-wise feature selection reduces the input from 240 statistical features to 50 selected features.
- Improved Shuffling recall compared with several earlier severity models.

The severity model remains limited in its recognition of Shuffling. Its overall accuracy should not be interpreted as equally reliable performance across all three severity classes.

## 12. Project Structure

```text
FoG Detection/
│
├── data/
│   ├── clinical_data.csv
│   ├── sensor_data.csv
│   └── README.txt
│
├── models/
│   └── (trained model artifacts, if exported)
│
├── results/
│   ├── model1_results.csv
│   ├── model1_final.csv
│   ├── model2_results.csv
│   └── model2_final.csv
│
├── prep.ipynb
├── .gitignore
└── README.md
```

### Directory Description

**data/**  
Contains the original dataset files.

**models/**  
Intended to contain trained model artifacts and associated metadata when exported.

**results/**  
Contains the model comparison results and final selected model metrics as CSV files.

**prep.ipynb**  
Contains the preprocessing, exploratory analysis, window generation, feature extraction, model training, validation, and evaluation workflow.

## 13. Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Numerical computation |
| Pandas | Dataset processing |
| SciPy | Statistical and signal-processing operations |
| Matplotlib | Data visualization |
| Seaborn | Exploratory data visualization |
| Scikit-learn | Machine learning and evaluation |
| XGBoost | FoG detection and final FoG severity estimation |
| LightGBM | Severity model comparison experiments |
| CatBoost | Severity model comparison experiments |
| Jupyter Notebook | Development and experimentation |
| Joblib | Model serialization |

## 14. Current Limitations

The following limitations should be considered when interpreting the results.

### 14.1 Limited Participant Count

The dataset contains 22 participants. Although LOSO validation evaluates participant-independent generalization, a larger and more diverse dataset is needed to establish stronger evidence.

### 14.2 Class Imbalance

The severity dataset contains only 44 Shuffling windows, compared with 657 Akinesia windows.

This makes reliable Shuffling classification difficult.

### 14.3 Missing Sensor Data

Some participants have substantial sensor missingness.

Complete-case filtering may introduce selection bias because the removed samples may not be representative of the original recordings.

### 14.4 Severity Classification Performance

The severity model performs substantially better for Akinesia than for Shuffling and Trembling.

Its overall accuracy should not be interpreted as equally reliable performance across all severity classes.

### 14.5 Participant-Level Generalization

The mean participant accuracy and mean participant macro F1 are lower than the pooled window-level metrics. This indicates that performance varies across participants.

Some participants contribute very few windows, making their individual metrics unstable. The pooled metrics are also influenced more heavily by participants with larger numbers of windows.

### 14.6 Window-Level Classification

The current framework performs classification on two-second windows.

It does not yet establish the exact onset and offset of individual FoG episodes.

### 14.7 Early FoG Prediction

The current system detects FoG within a window using its annotations.

It has not yet been validated as an early-warning system that predicts FoG before an episode begins.

### 14.8 External Validation

The current evaluation uses participants from one dataset.

Testing on an independent dataset is necessary to assess performance across different recording environments, sensor configurations, and participant populations.

### 14.9 Model-Selection Bias

Multiple feature-selection, hyperparameter, and class-weight experiments were compared using the same participant-wise LOSO framework. The reported selected-model results are therefore model-selection results and may be optimistic.

A properly nested evaluation with model selection confined to inner folds, or evaluation on an independent participant cohort, is required for a stronger unbiased estimate of generalization.

### 14.10 Separate Evaluation of the Two Models

FoG detection and severity estimation were evaluated as separate tasks. Severity metrics were calculated only on FoG-positive windows.

The reported metrics do not represent the performance of a complete end-to-end system in which the detection model first identifies FoG and the severity model then classifies it.

## 15. Future Work

Potential extensions include:

- Improving minority-class severity classification, particularly Shuffling.
- Investigating alternative feature representations.
- Evaluating different window durations and overlap ratios.
- Studying participant-specific versus participant-independent performance.
- Investigating early FoG prediction if suitable temporal annotations are available.
- Evaluating generalization using an independent dataset.
- Examining the effect of individual sensor locations and sensor combinations.
- Investigating whether clinical information can improve severity estimation.
- Performing nested participant-wise model selection to obtain a less biased performance estimate.

## 16. Research Summary

This project presents a wearable IMU-based machine learning framework for detecting Freezing of Gait and estimating its severity in people with Parkinson's disease.

The framework uses four wearable sensors, statistical and frequency-domain feature extraction, and classical machine learning algorithms.

Two separate models were selected:

1. **XGBoost** for binary FoG detection, achieving an accuracy of **85.12%** and an F1-score of **67.39%** under nested participant-wise evaluation.
2. **Ordinal XGBoost** for three-class FoG severity estimation, achieving an accuracy of **67.71%** and a macro F1-score of **47.63%** in participant-wise LOSO evaluation.

The results indicate that wearable IMU signals can support participant-independent FoG detection. However, distinguishing between severity categories, particularly the minority Shuffling class, remains challenging.

The evaluation also highlights the importance of participant-level generalization, class imbalance, and independent validation when developing wearable-sensor-based systems for Parkinson's disease monitoring.