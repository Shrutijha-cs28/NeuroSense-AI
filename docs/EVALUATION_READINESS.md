# December 3 evaluation readiness

Updated 1 December 2026. The evaluation notice in the supplied images sets the end-term evaluation for Thursday, December 3, 2026.

## Readiness verdict

The repository can demonstrate separate research experiments for MRI, EEG, handwriting, voice, and gait. It is not a complete implementation of every objective in the Phase I report. Present it as a working academic prototype and state the limitations below. Do not describe the MRI and EEG results as a fused model or as clinical screening performance.

The EEG trainer uses 30-second chunks and recycles its worker every five recordings to keep memory use bounded during extraction on a laptop. MRI and EEG trainers cap BLAS thread pools at one by default; run them sequentially.

## Fit against the Phase I report

| Phase I objective or scope | Current evidence | Status for presentation |
| --- | --- | --- |
| Alzheimer MRI and EEG | Separate MRI image-slice and NEMAR EEG training pipelines and saved reports | Demonstrable separately; no paired participants or fusion metric |
| Parkinson speech and gait | Separate UCI voice and PhysioNet gait benchmark reports | Demonstrable separately |
| Tremor and movement | No dedicated tremor or movement model is included in this checkout | State as future work |
| Multimodal fusion | Fusion utilities accept verified matched feature tables, but no paired approved input table is available | Do not claim a trained or evaluated MRI+EEG fusion model |
| Explainability | EEG SHAP feature summary is generated and surfaced in the dashboard; MRI model is HOG plus logistic regression | SHAP is descriptive and uses the training cohort; MRI Grad-CAM is not implemented |
| Longitudinal monitoring | A score-export utility exists; it is not a validated progression measure or integrated monitoring workflow | Describe as a utility/prototype only |
| Integrated dashboard | Streamlit displays aggregate results for separate experiments | Demonstrable; it does not take patient input or issue individual predictions |
| Subject-independent validation | EEG and gait use participant grouping; MRI files have no participant identifiers | MRI result is image-level only, not evidence on unseen people |

## Results to report accurately

| Experiment | Dataset size | Validation | Accuracy | Balanced accuracy | AUROC |
| --- | ---: | --- | ---: | ---: | ---: |
| Alzheimer MRI image slices | 6,400 images | Single 80/20 image-level holdout | 65.2% | 71.1% | 86.9% macro one-vs-rest |
| Alzheimer EEG vs healthy controls | 65 participants | 5-fold participant-grouped cross-validation | 80.0% | 79.6% | 86.7% |
| Alzheimer handwriting | 174 participants | Repeated stratified cross-validation | 83.6% | 83.7% | 91.3% |
| Parkinson voice | 80 participants | Repeated stratified cross-validation, participant recordings averaged | 85.4% | 85.4% | 90.7% |
| Parkinson gait | 165 participants | 5-fold participant-grouped cross-validation | 78.8% | 78.8% | 85.3% |

These are exploratory results from separate datasets. They are not directly comparable across datasets and are not clinical performance estimates. The MRI images have no subject IDs, so images from the same person could occur on both sides of the holdout.

The latest MRI report also records macro one-vs-rest AUPRC (0.745), macro specificity (0.864), and multiclass Brier score (0.485). The latest EEG report records AUPRC (0.854), specificity (0.759), sensitivity (0.833), and Brier score (0.144). The dashboard exposes these in “Additional validation measures.”

## Missing-modality methods requested for the project

| Method | Current implementation | What can be claimed |
| --- | --- | --- |
| Imputation or generation | Not implemented | No missing MRI or EEG values are generated. |
| Shared latent representation | Not implemented | The separate modality branches do not learn a common embedding. |
| Teacher/student distillation | Not implemented | No all-modality teacher or reduced-modality student is trained. |
| Modality dropout during training | Not implemented | The EEG/MRI trainers do not randomly remove modalities while fitting. |
| Missing-aware inference | Partial code path | Late fusion accepts per-row availability masks and uses only selected trained branches; this is not learned gating or a paired-cohort result. |
| Prompt/foundation-model method | Not implemented | No pretrained multimodal transformer is included. |
| Graph/contrastive alignment | Not implemented | No cross-modal alignment loss is trained. |

These methods need genuinely paired, approved modalities for meaningful cross-modal training and evaluation. Do not present a mask-only inference path as evidence that missing-modality training has been completed.

## Demo setup

1. Copy the repository source and `reports/` folder to the laptop you will bring. Include the local MRI images only if you plan to show training. Raw EEG is not needed to view its saved report. Virtual environments are tied to their machine, so create `.venv313` on the presentation laptop rather than copying the existing environment.
2. If needed, create the environment on that laptop from the repository root with `py -3.13 -m venv .venv313`, then install dependencies with `\.venv313\Scripts\python.exe -m pip install -r requirements.txt`. From any PowerShell window, launch `scripts/run_evaluation_demo.ps1` by its full path. It checks for the environment, dashboard dependencies, and all five saved reports, then starts Streamlit. Press Ctrl+C in that terminal to stop it.
3. In the dashboard, open MRI, EEG, then the other benchmarks. Expand experiment details and saved report data to show the source, split, and limitations.
4. Keep a copy of this repository and the presentation on a second laptop if available. Bring chargers and verify both machines before travel.

If setting up the project on a different laptop, create `.venv313` with Python 3.13 and install `requirements.txt`. Add `requirements-neuroimaging.txt` only if you need to rerun EEG extraction/training. Training requires local datasets; opening the dashboard requires the saved report JSON files.

## Physical evaluation checklist from the notice

- [ ] End-term report printed, spiral-bound, and signed by the supervisor, using the institution's final template
- [ ] Printed plagiarism and AI-similarity reports attached and signed by the supervisor
- [ ] Ten weekly progress reports completed, signed, and attached at the end of the report
- [ ] Presentation prepared in the provided template
- [ ] Project outcome proof attached at the end of the report
- [ ] Working code and demo environment copied to the presentation laptop
- [ ] Laptop, charger, presentation file, and any required adapters ready; second laptop recommended
- [ ] Formal attire; confirm assigned venue and arrival time when the group schedule is issued

The Phase I report supplied for review is not a substitute for the required end-term report. Signatures, similarity reports, weekly reports, outcome proof, and the presentation template must come from your academic process; this repository cannot verify or create those approvals.

## MRI and EEG data boundary

The MRI image set and NEMAR EEG recordings are separate cohorts. Do not join them by file order or diagnosis label. Genuine paired fusion requires approved records for the same participants/sessions and valid identifiers from the dataset's own records table. The current repository has no such paired table. Until one is approved and available, show the MRI and EEG results separately.

All models are educational research prototypes. No result is a diagnosis, treatment recommendation, or clinically validated screening output.
