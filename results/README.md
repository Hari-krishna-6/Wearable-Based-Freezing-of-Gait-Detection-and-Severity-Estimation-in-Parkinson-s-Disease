# FoG Detection and Severity Estimation - Results

## Model Comparisons
- model1_model_comparison.csv: FoG detection model comparison.
- model2_model_comparison.csv: FoG severity estimation model comparison.

## Final Model Results
- final_model1_results.csv: Final FoG detection model metrics.
- final_model2_results.csv: Final FoG severity model metrics.
- final_model2_class_results.csv: Severity-wise classification metrics.
- final_model2_confusion_matrix.csv: Final confusion matrix.
- final_model2_participant_results.csv: Participant-wise evaluation.
- final_model2_configuration.csv: Selected model configuration.

## Evaluation Notes
- FoG detection and severity estimation are separate evaluations.
- Severity estimation uses FoG-positive windows only.
- Severity validation uses participant-wise LOSO across 15 participants.
- The selected severity model is Ordinal XGBoost with 50 features.
- Model selection involved multiple experiments on the same LOSO framework.
  Results should therefore be interpreted as model-selection results rather
  than an independent unbiased estimate of generalization.
