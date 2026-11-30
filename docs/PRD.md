# NeuroSenseAI Product Requirements

## Purpose

NeuroSenseAI is a student research prototype for exploring early brain-health risk screening and longitudinal monitoring for Alzheimer’s disease and Parkinson’s disease. It will combine disease-relevant signals, show understandable model outputs, and make clear that results are research indicators rather than medical diagnoses.

This PRD translates the objectives in the Phase-I Major Project Report into buildable requirements. The current checkout implements separate MRI-image, EEG, handwriting, voice, and gait experiments plus an aggregate research dashboard. It does not have verified MRI+EEG participant pairing or a clinical inference interface.

## Problem and users

Current screening research often studies one signal at a time. The project proposes complementary information: MRI and EEG for the Alzheimer’s module, and speech, gait, tremor, and movement for the Parkinson’s module. The prototype is intended for academic demonstration by the student team and its faculty guide. It is not intended for patients to make care decisions.

## Report objectives and delivery status

| Report objective | Current repo evidence | Remaining work |
| --- | --- | --- |
| Combine MRI, EEG, gait, tremor, movement, and speech in a unified platform | Separate 2-D MRI-image and NEMAR EEG baselines, Parkinson voice/gait benchmarks, and a reusable feature-level fusion utility | Obtain approved MRI+EEG participant matches; tremor/movement sources and Parkinson’s fusion are not included |
| Extract features and train disease-specific ML/DL cohort classifiers | MRI HOG/image baseline; NEMAR EEG band-power baseline; DARWIN handwriting; UCI voice; PhysioNet gait | Add independent MRI validation IDs, external validation, and approved matched data before reporting Alzheimer MRI+EEG fusion metrics |
| Provide SHAP/Grad-CAM explanations and longitudinal monitoring | SHAP EEG summary is shown in the dashboard; longitudinal score export exists | Add MRI Grad-CAM for a validated CNN and within-person trend views with real repeated visits |
| Use subject-independent evaluation and standard metrics in an integrated dashboard | NEMAR EEG and Parkinson gait use grouped validation; MRI slice results are image-level only; aggregate dashboard is implemented | Add site-held-out evaluation where supported; the MRI slice source has no IDs for subject-level validation |

## Product scope

### Required for the academic prototype

1. Maintain separate Alzheimer’s and Parkinson’s prediction workflows.
2. Process data by modality with documented input contracts, preprocessing, label definitions, and provenance.
3. Train and compare unimodal models before attempting disease-specific multimodal fusion.
4. Fuse only modalities recorded for the same participant and compatible assessment/visit. Missing modalities must be reported explicitly; rows must never be joined by order or guessed identifiers.
5. Evaluate with participant-independent splits. Where data permit, hold out collection site or cohort for an additional transportability check.
6. Report accuracy, balanced accuracy, sensitivity, specificity, precision, F1, AUROC, AUPRC, confusion matrices, sample counts, and uncertainty. Add calibration metrics for any probability-like output.
7. Explain tabular features with SHAP. Use Grad-CAM only for an image model and show the image/region overlay with its limitations.
8. Show repeated assessment results over time only when visit dates and participant linkage are valid. Label change as model-score change, not clinical progression.
9. Provide an integrated dashboard for model outputs, available modalities, biomarkers, explanation summaries, and longitudinal views.
10. Display a prominent research-only notice and avoid terms implying diagnosis or treatment recommendations.

### Outside scope for this release

- A medical device, a clinical diagnosis, a treatment recommendation, or claims of clinical readiness.
- Combining Alzheimer’s and Parkinson’s labels into one disease model.
- Inferring results for a modality that was not supplied or trained.
- Joining unrelated datasets to simulate multimodal data.
- Mobile/edge deployment, facial-expression analysis, handwriting as a core report modality, or additional diseases.
- Public upload of controlled-access OASIS, PPMI, or participant-derived material without explicit permission under the applicable agreement.

## User stories

- As a project reviewer, I can see which modalities and data sources are available for each disease and which report requirements remain incomplete.
- As a researcher, I can run a documented preprocessing and training workflow from the repository root and reproduce the saved evaluation report.
- As a reviewer, I can inspect participant counts, class balance, held-out evaluation metrics, model limitations, and explanations beside a score.
- As a user of the demonstration dashboard, I can see available assessment results over time for the same pseudonymous participant and understand that the display is not a clinical interpretation.

## Acceptance criteria

### Data and modeling

- Every dataset has a source citation, license/data-use status, version, label meaning, participant/session keys, preprocessing description, and inclusion/exclusion counts.
- Each modality has an independently runnable baseline and a report containing input features, cohort counts, split definition, metrics, and limitations.
- Participant IDs are held out as groups during evaluation. Preprocessing, feature selection, and model selection are fitted inside training folds. Repeated sessions from one person never cross folds.
- Fusion is enabled only for validated participant/session matches. The report lists missing modalities and counts of complete cases.
- A model’s headline results use a prespecified evaluation protocol, with subject-level uncertainty intervals where the sample permits. Internal cross-validation is labeled internal validation.

### Performance targets and accuracy language

The Phase-I report requires standard metrics and subject-independent evaluation but does **not** define a numeric accuracy threshold. Do not invent or market one as a report requirement. During baseline work, compare each model with a majority-class baseline and each available unimodal branch. Before final evaluation, the team and faculty guide should agree on a numeric project target and a held-out cohort/site protocol. Publish all requested metrics and their uncertainty, including sensitivity and specificity; never describe accuracy alone as proof of health screening quality.

Current repository benchmark values are context only, not product acceptance targets:

| Separate experiment | Existing internal result | Limitation |
| --- | --- | --- |
| UCI DARWIN handwriting, Alzheimer’s cohort vs control | 0.836 mean accuracy; 0.837 mean balanced accuracy; 0.913 mean AUROC | Handwriting features, not MRI or EEG |
| UCI replicated voice, Parkinson’s cohort vs control | 0.854 mean accuracy and balanced accuracy; 0.907 mean AUROC | 80-person cohort; voice only |
| PhysioNet gait-force features, Parkinson’s cohort vs control | 0.788 accuracy and balanced accuracy; 0.853 AUROC in one 5-fold grouped evaluation | 165 represented participants; gait only; internal validation |
| NEMAR EEG, Alzheimer cohort vs control | 0.800 accuracy; 0.796 balanced accuracy; 0.867 AUROC in 5-fold participant-grouped CV | 65 participants; single EEG source; internal validation |
| Preprocessed MRI slices, four classes | 0.652 image-level holdout accuracy; 0.711 balanced accuracy; 0.869 macro AUROC | 6,400 slices without participant IDs; not subject-independent |

These values come from the checked-in experiment reports and are exploratory. They cannot establish clinical performance.

## Dashboard requirements

- Provide separate Alzheimer’s and Parkinson’s pages/workflows.
- Show what data were supplied and whether a score could be computed. Do not silently substitute missing modalities.
- Display model output with its cohort/training context, evaluation limits, and research-only notice.
- Display SHAP feature summaries only for features actually used by the selected model. Display Grad-CAM only when a compatible image model and input are present.
- Display longitudinal model-score history only for valid repeated assessments of the same pseudonymous participant; include dates, source, available modalities, and missingness.
- Provide an exportable research summary with dataset/model version and metric context; do not include direct identifiers.

## Risks and dependencies

- The core multimodal objectives depend on compatible, rights-cleared datasets with valid participant and session linkage.
- OASIS and PPMI are access-controlled. A dataset agreement may limit cloud use, AI tooling, derived artifacts, or redistribution. Check those terms before putting data into Antigravity, Replit, GitHub, or another service.
- The dashboard is an aggregate report viewer, not an individual prediction service. MRI+EEG fusion is not reportable until same-participant/same-session records are approved and joined with verified IDs.
- Different sensors, sites, demographics, protocols, and disease stages can cause domain shift and optimistic results if the split is not designed carefully.
- A public dataset containing only one Parkinson’s modality supports a separate benchmark, not multimodal fusion.

## Decisions to confirm before final release

1. Which access-approved datasets will supply each core report modality, and what sharing/cloud restrictions apply?
2. Where is the current Antigravity/Streamlit backend, and which branch or folder is authoritative?
3. Which numeric research target and external/held-out cohort protocol will the faculty guide approve?
4. Is the first dashboard required to be Streamlit, or is a separate web frontend still planned?
