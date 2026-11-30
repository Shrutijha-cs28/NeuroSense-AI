# NeuroSenseAI Technical Requirements

## System boundary and current baseline

The repository is a Python research codebase with separate Alzheimer’s and Parkinson’s training scripts, MRI-slice and EEG baselines, a generic tabular early/late fusion trainer, an aggregate Streamlit dashboard, SHAP support, and longitudinal score export. The dashboard entry point is `app.py`; it reads saved aggregate reports and does not accept participant inputs or run inference.

The base environment uses scikit-learn, pandas, NumPy, joblib, and Streamlit. MRI/EEG extras are listed in `requirements-neuroimaging.txt` (MNE and Pillow) and installed separately from `requirements.txt`.

## Proposed logical architecture

```text
Rights-cleared source data
        |
Source-specific loader and provenance record
        |
Modality preprocessing and quality checks
        |
Modality feature tables / image tensors
        |
Separate modality baselines and evaluations
        |
Participant-session matching and disease-specific fusion
        |
Saved model bundles + evaluation/explanation metadata
        |
Streamlit aggregate research dashboard
```

Alzheimer’s and Parkinson’s stay separate. Shared code may provide data validation, split generation, metrics, model packaging, explanation interfaces, and dashboard components. It must not share disease labels or make an unsupported cross-disease inference.

## Data layout and provenance

```text
data/raw/                 ignored source recordings; local only
data/interim/             ignored cleaned/intermediate files
data/processed/           ignored private participant-level tables
data/external/            shareable public data/derivatives with attribution
data/approved/            ignored local approved feature tables
models/                   source-controlled small public demo artifacts only if allowed
reports/                  source-controlled aggregate reports only if allowed
```

Every dataset adapter records: source URL/DOI, version/date, license or agreement, retrieval date, label mapping, participant/session keys, inclusion and exclusion counts, preprocessing operations, units/sampling rate, and output schema. Do not put names, emails, access tokens, direct identifiers, or restricted records in logs or commits.

### Required feature-table contract

- `participant_id`: stable pseudonymous key within the source; string; never inferred from row order.
- `session_id`: stable assessment/visit key when repeated data exist.
- `visit_date`: optional date or relative visit index; no fabricated dates.
- `label`: binary cohort label only when the source supports it; documented as control/cohort, not a diagnosis for a new person.
- `<modality>__<feature>`: numeric model inputs, with units and preprocessing documented. Current prefixes: `mri__`, `eeg__`, `speech__`, `gait__`, `tremor__`, `movement__`.
- Provenance fields such as `source`, `site`, and `device` are metadata. Exclude them from predictors by default and analyze domain leakage explicitly.

Fusion input must contain matched modalities for the same participant and compatible session. If modalities have different dates, define an approved matching window and report it before joining. Preserve missingness indicators and complete-case counts; never fill a missing modality with another participant’s measurements.

## Modality pipeline requirements

### Alzheimer’s

- MRI: the current baseline uses preprocessed 2-D image slices with a stratified image-level holdout. These files have no participant identifiers, so the reported split is not participant-independent. This is a demo baseline, not a 3-D MRI model; Grad-CAM is not implemented.
- EEG: the current NEMAR baseline reads denoised EEGLAB recordings, extracts per-channel absolute/relative spectral power, excludes FTD, and validates Alzheimer/control with participant-grouped folds. It is a small single-source cohort; EEG has no matching MRI in this dataset.
- Fusion: compare MRI-only, EEG-only, early fusion, and late fusion on the identical matched participant set and same outer folds.

### Parkinson’s

- Speech: record device, language, task, sampling rate, segmentation, and feature extraction. The current UCI replicated voice experiment is a public benchmark only.
- Gait: document sensor positions, units, sample rate, walking task, and signal-quality rules. The current PhysioNet gait feature experiment is gait-only.
- Tremor and movement: define sensor placement, axes, sample rate, activity/task labels, window length, and derived features before training.
- Fusion: compare each modality with early and late fusion on the same participants/sessions. Do not combine unrelated UCI, PhysioNet, OASIS, or PPMI cohorts as if they were paired.

## Training and evaluation

- Use participant-grouped validation (for example `StratifiedGroupKFold`) for repeated walks, windows, epochs, recordings, or visits. Add site/cohort-held-out validation when the sample structure supports it.
- Put imputation, scaling, feature selection, threshold selection, and resampling inside each training fold. Freeze the final protocol before calculating headline results.
- Report accuracy, balanced accuracy, sensitivity, specificity, precision, macro-F1, AUROC, AUPRC, confusion matrix, participant/sample counts, class balance, and uncertainty intervals. Include calibration (such as Brier score and a reliability plot) if outputs are presented as probabilities.
- Compare against a majority-class baseline and report unimodal baselines before claiming benefit from fusion. Define a project target with the faculty guide; the Phase-I report sets no numeric target.
- For multiple sessions per participant, calculate the primary metrics at the participant level or define a session-level estimand in advance. Document exactly how repeated outputs are aggregated.
- Save a report that captures data version/hash, feature list, split seed/folds, model configuration, threshold, metrics, and warnings. Save model and preprocessing together so inference is reproducible.

## Explainability and longitudinal behavior

- SHAP explains the trained tabular model’s feature contribution, not causal biomarkers or clinical reasoning. Show input feature name, units, direction, and limitations.
- Grad-CAM requires a trained image model and its compatible image tensor. It must not be shown for tabular or signal-summary-only classifiers.
- Longitudinal output requires a valid stable participant key, ordered actual visits, and consistent model/data version. Show score history and change from personal baseline with uncertainty/context. Do not label score change as progression or treatment response without validated outcome labels.

## Dashboard and interfaces

The current dashboard reads saved aggregate reports only. Keep UI logic separate from model training. Any later individual-assessment interface would need a reviewed inference contract such as:

```python
load_model(model_version) -> model_bundle
validate_assessment(payload, disease, required_modalities) -> validation_result
predict(assessment) -> research_score, modality_scores, metadata
explain(assessment, model_bundle) -> explanation_artifact
get_history(participant_id, model_version) -> ordered_assessment_scores
```

The dashboard must accept only the supported schema, identify missing inputs, and show a descriptive error rather than guessing. Do not run training on dashboard requests. Store only what is required for the demonstration, protect local data, and avoid logging participant-level inputs. If Replit or another hosted frontend is later required, first define a documented API contract and confirm the data-use terms permit that hosting.

## Security, privacy, and operations

- Keep `.env`, credentials, restricted data, raw source files, and participant-level approved data outside Git. Keep raw and controlled data in ignored directories.
- Only use an approved model/data hosting route. A source agreement governs even when a feature table looks de-identified.
- Test data validators, preprocessing with known fixtures, participant split isolation, model serialization/loading, and dashboard error states during each phase. Never put controlled participant records in test fixtures.
- All outputs include version and research-only context. The dashboard must not offer treatment advice or claim clinical validation.

## Repository implementation notes

- MRI and EEG have separate local baselines and aggregate reports. The fusion trainer accepts participant-level feature CSVs and requires at least two modality groups; valid Alzheimer MRI+EEG results require verified matched rows not currently included.
- `LateFusionClassifier` accepts global modality subsets or per-row availability masks at inference. This does not imply modality-dropout training or matched-cohort performance.
- Existing longitudinal utility exports model scores from repeated sessions but does not establish disease progression.
- Existing explainability utility targets tabular SHAP. No Grad-CAM implementation is currently present.
- New model families, database services, REST endpoints, or dashboard packages require a specific phase decision and an architecture note; avoid introducing them all at once.
