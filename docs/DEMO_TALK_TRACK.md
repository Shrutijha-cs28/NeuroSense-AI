# NeuroSenseAI evaluation demo talk track

Use this as a rehearsal guide and adjust it to match the approved presentation template. Keep the project scope and limitations visible in both the slides and the live explanation.

## Suggested five-minute flow

### 1. Project goal

“NeuroSenseAI is an academic research prototype for exploring machine-learning workflows on neurological research datasets. It organizes separate experiments and their aggregate results in one dashboard. It is not a medical device and does not make individual diagnoses.”

### 2. What is implemented

“The repository has separate Alzheimer-related MRI, EEG, and handwriting experiments, and Parkinson-related voice and gait experiments. The dashboard reads saved experiment reports. It does not accept a person's scan or signal and return a health prediction.”

### 3. MRI experiment

“The MRI demo uses 6,400 preprocessed 2-D images in four labeled classes. The local class counts match the Mendeley dataset record, but exact file-level provenance is unverified. The baseline uses image features and logistic regression. On a stratified image-level holdout it reached 65.2% accuracy, 71.1% balanced accuracy, and 74.5% macro one-vs-rest AUPRC. The image files do not include participant identifiers, so this split cannot measure performance on unseen participants.”

### 4. EEG experiment

“The EEG experiment uses 65 participants from the NEMAR Alzheimer/control subset. It extracts spectral band-power features and evaluates them with five participant-grouped folds. Accuracy was 80.0%, balanced accuracy 79.6%, AUROC 86.7%, specificity 75.9%, and sensitivity 83.3%. This is a small, single-source research benchmark.”

### 5. Why the modalities are separate

“The MRI image collection and EEG study are not the same participants. We therefore report two separate experiments and do not claim MRI–EEG fusion performance. The fusion code is prepared for verified, approved matched feature tables, but those data are not available in this project copy.”

### 6. EEG model explanation

“The EEG page includes a global SHAP summary that shows which input features influenced the fitted tabular model most on these example rows. The explanation rows come from the same cohort used to fit the final model; this is not an independently validated explanation or causal biomarker evidence. There is no Grad-CAM for the current MRI feature-based model.”

### 7. Other experiments and next work

“The dashboard also shows separate handwriting, voice, and gait benchmarks. Paired multimodal evaluation, dedicated tremor/movement models, MRI Grad-CAM, and longitudinal validation remain future work. They require suitable data and further implementation.”

### 8. Close

“The contribution at this stage is a modular research prototype with reproducible dataset-specific pipelines, validation reports, and a dashboard for comparing aggregate results. The main next step is to obtain approved participant-matched data and complete further validation.”

## Likely panel questions

**Is this MRI and EEG combined?**  
No. They are separate datasets with no verified shared participants, so there is no combined metric.

**Can it diagnose Alzheimer’s or Parkinson’s?**  
No. It is an academic prototype on public research data, not clinically validated and not intended for individual screening or diagnosis.

**Why is the MRI validation limited?**  
The supplied files have no participant IDs. An image-level split can place slices from one person in both partitions, so it cannot establish performance on unseen people.

**Which methods are still future work?**  
Paired MRI–EEG validation, dedicated tremor/movement branches, MRI Grad-CAM and validated longitudinal monitoring. Do not describe them as completed.

**What does the dashboard show?**  
Saved aggregate experiment metrics and their dataset/validation details. It does not process a new patient's data.
