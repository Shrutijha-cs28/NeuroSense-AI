# Architecture and model workflow

## Design

Alzheimer’s and Parkinson’s are modeled as separate research tasks, with common utilities for training, fusion, explanations, and longitudinal score exports.

```text
Approved data for Alzheimer’s
  MRI-derived numeric features ──> MRI branch ─┐
  EEG-derived numeric features ──> EEG branch ─┴─> late fusion ─> cohort score

Approved data for Parkinson’s
  speech features ──> speech branch ─┐
  gait features ──> gait branch ─────┤
  tremor features ──> tremor branch ─┼─> late fusion ─> cohort score
  movement features ──> movement branch ┘
```

Late fusion takes the mean of the modality-branch disease probabilities. Early fusion concatenates the selected numeric features into one model. The trainer compares both strategies and individual modalities. It uses `StratifiedGroupKFold` with `participant_id` groups so visits from one participant are not split across training and validation folds.

## Current models

- `src/alzheimer/train.py`: UCI DARWIN handwriting cohort experiment. It is not an MRI model.
- `src/alzheimer/train_mri_images.py`: four-class HOG/logistic-regression baseline for the local preprocessed 2-D MRI slices. It uses an image-level split because subject IDs are missing.
- `scripts/download_nemar_eeg.py` and `src/alzheimer/train_eeg.py`: download NEMAR's denoised AD/control EEG and extract per-channel spectral features with participant-grouped evaluation.
- `src/parkinsons/train.py`: UCI replicated acoustic Parkinson cohort experiment.
- `src/common/train_fusion.py`: report-oriented, feature-level early and late fusion training for approved matched data.
- `src/common/fusion.py`: reusable late-fusion classifier.
- `src/common/explain.py`: SHAP feature summaries for saved tabular model bundles.
- `src/common/longitudinal.py`: per-participant model score history from repeated sessions.

The MRI image baseline uses preprocessed 2-D slices; it is not a raw 3-D MRI network and has no subject-independent estimate. The EEG branch converts recordings into tabular band-power features. Grad-CAM for MRI images is not implemented. MRI+EEG training still requires a participant/session-matched feature table; BrainLat is a source candidate whose MRI files require access approval.

## Evaluation limits

The UCI reports are internal cross-validation results from small benchmark cohorts. They are not external validation, calibrated individual risk estimates, or evidence of clinical usefulness. Modality fusion can only be validly evaluated when the input modalities are matched to the same participants/sessions and the split is grouped at participant level.
