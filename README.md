# NeuroSenseAI

**A student research prototype exploring machine-learning workflows for Alzheimer’s- and Parkinson’s-related data.** The repository contains separate, dataset-specific experiments and an experimental fusion trainer for approved, matched participant data.

> [!WARNING]
> **Research use only.** NeuroSenseAI is not a medical device and has not been clinically validated. It must not be used for screening, diagnosis, treatment, or care decisions.

## About

NeuroSenseAI is an academic prototype for exploring separate machine-learning workflows on Alzheimer’s- and Parkinson’s-related research data. The repository includes handwriting, voice, and gait benchmark experiments, reusable fusion utilities, and documentation for the project’s data and validation limits.

Suggested GitHub repository description: **Student research prototype for Alzheimer’s and Parkinson’s data analysis with separate handwriting, voice, and gait ML benchmarks.**

Suggested GitHub topics: `neuroinformatics`, `machine-learning`, `alzheimers-research`, `parkinsons-research`, `explainable-ai`, `python`, `research-prototype`.

## Project at a glance

| Area | Current implementation | Status |
| --- | --- | --- |
| Alzheimer’s MRI | Four-class preprocessed 2-D MRI slice baseline; local class counts match the Mendeley record, but file-level provenance is unverified | Image-level demo; no participant IDs |
| Alzheimer’s EEG | NEMAR resting-state EEG band-power baseline; downloads to ignored `data/raw/` | Participant-grouped exploratory benchmark |
| Alzheimer’s handwriting | UCI DARWIN handwriting-feature classification; this is **not MRI analysis** | Exploratory benchmark |
| Parkinson’s voice | UCI replicated acoustic-feature classification | Exploratory benchmark |
| Parkinson’s gait | PhysioNet foot-force summary-feature classification | Optional, separate benchmark |
| Matched-modality fusion | Feature-level early/late fusion trainer with participant-grouped folds | Code is available; approved matched data is not included |
| Explainability | EEG global SHAP feature summary generated from the tabular baseline and shown in the dashboard | Describes fitted-model behavior on training-cohort rows; not causal evidence |
| Longitudinal scores | Per-participant/session score export | Utility only; not a progression measure |
| MRI deep learning / Grad-CAM | HOG + logistic regression on 2-D preprocessed image slices; no Grad-CAM | Image-level demo only; source has no participant IDs |
| Research dashboard | Streamlit page for aggregate experiment reports; no individual assessment input | Prototype implemented; broader user-facing frontend pending |

The separate public datasets do **not** contain the same participants across modalities. Their predictions cannot be combined into one participant-level multimodal result. See [the data and privacy guide](docs/DATA_AND_PRIVACY.md) and [the architecture guide](docs/ARCHITECTURE.md).

For the December 3 evaluation, see the [evaluation readiness guide](docs/EVALUATION_READINESS.md) for the current MRI/EEG data gap, allowed claims, and a short preparation checklist.

## Technology stack

| Layer | Technologies used in this repository |
| --- | --- |
| Language / runtime | Python 3.13 (the current evaluation checkout uses `.venv313`; Python 3.11 may also work with compatible dependencies) |
| Data handling | pandas, NumPy |
| Machine learning | scikit-learn: Logistic Regression, preprocessing pipelines, grouped and stratified cross-validation; fusion utilities also compare Extra Trees and Random Forest |
| Model persistence | Joblib (`.joblib`) |
| Explainability (optional) | SHAP, Matplotlib |
| Data and reports | CSV datasets/features, JSON evaluation reports |
| Application / interface | Streamlit research dashboard |
| Developer tools | Git, GitHub, PowerShell, Ruff configuration |

**Not currently part of this checked-in application:** a REST API or database. The Streamlit dashboard is local and displays aggregate research metrics; it is not a clinical prediction interface.

## Repository structure

```text
NeuroSenseAI/
├── data/
│   ├── external/       # Attributed public benchmark datasets and source notes
│   ├── supplied/       # Earlier user-provided datasets; not used by default trainers
│   ├── approved/       # Local-only location for approved, matched feature tables
│   ├── raw/            # Downloaded source signals; ignored by Git
│   ├── interim/        # Local preprocessing outputs; ignored by Git
│   └── processed/      # Local processed data; ignored by Git
├── docs/               # Architecture, requirements, privacy, and development guides
├── models/             # Small tracked benchmark bundles; generated models are ignored
├── reports/            # Tracked benchmark metrics; generated outputs are ignored
├── scripts/            # Dataset download and preprocessing utilities
├── src/
│   ├── alzheimer/      # Alzheimer-related benchmark training
│   ├── parkinsons/     # Parkinson voice and gait benchmark training
│   └── common/         # Fusion, explainability, and longitudinal utilities
├── requirements.txt
└── requirements-explainability.txt
```

The Streamlit research dashboard is [`app.py`](app.py). It displays saved aggregate experiment reports only; it does not accept participant data or generate individual predictions.

### Prepare a small Antigravity upload

To create a ZIP under Antigravity’s 20 MB upload limit, run:

```powershell
python scripts/build_antigravity_bundle.py
```

This creates `NeuroSenseAI_Antigravity.zip` in the repository root. It includes the current source and attributed public feature tables, but excludes raw clinical datasets, large archives, models, and incomplete downloads. The ZIP is ignored by Git; upload it directly to Antigravity rather than committing it.

## Get started (Windows PowerShell)

Run commands from the repository root (Python 3.13 for this checkout):

```powershell
py -3.13 -m venv .venv313
.\.venv313\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks virtual-environment activation, run the project interpreter directly, for example `\.venv313\Scripts\python.exe -m src.alzheimer.train`.

### Run the available benchmarks

```powershell
python -m src.alzheimer.train
python -m src.alzheimer.train_mri_images
python -m src.parkinsons.train
python -m src.parkinsons.train_gait
```

For EEG, first install the optional neuroimaging tools and fetch NEMAR data:

```powershell
pip install -r requirements-neuroimaging.txt
python scripts/download_nemar_eeg.py
python -m src.alzheimer.train_eeg
```

The NEMAR download is approximately 2.3 GB for the Alzheimer and healthy-control recordings. Raw EEG is ignored by Git. EEG feature extraction uses bounded 30-second chunks and recycles its worker every five recordings to limit memory use. The MRI and EEG trainers also default BLAS thread pools to one thread, so run the trainers sequentially on memory-constrained laptops. The MRI images are 2-D preprocessed slices; their files have no participant IDs, so that benchmark uses an image-level holdout and must not be described as participant-independent MRI validation.

The gait command is optional and uses the derived PhysioNet feature table. Training writes model bundles under `models/` and metrics under `reports/`; generated outputs are ignored by Git unless explicitly allowlisted.

### Launch the local research dashboard

```powershell
python -m streamlit run app.py
```

On the evaluation laptop, you can launch the saved-results demo from any PowerShell location with:

```powershell
& "C:\path\to\NeuroSenseAI\scripts\run_evaluation_demo.ps1"
```

The script uses the repository's `.venv313` interpreter and checks that the saved dashboard reports are present before opening Streamlit.

The dashboard visualizes saved metrics for five separate benchmark experiments. For demo recording and deployment preparation, see [Demo and deployment guide](docs/DEMO_AND_DEPLOYMENT.md). It is not an individual health-prediction tool.

### Rebuild the benchmark datasets

```powershell
python scripts/download_verified_datasets.py
python scripts/download_physionet_gait.py
python scripts/preprocess_physionet_gait.py
```

Check each source’s current terms and attribution before redistribution. The UCI files are cited in [`data/external/README.md`](data/external/README.md); the PhysioNet gait source is licensed under ODC-By 1.0. Raw downloads stay in the ignored `data/raw/` folder.

### Experimental fusion workflow

Fusion requires one CSV per disease with a verified participant/session row, a binary `label` (`0` control, `1` cohort), and numeric modality-prefixed features. Example:

```csv
participant_id,label,visit_date,mri__hippocampus_volume,eeg__theta_power
subject_001,0,2025-01-10,4100,0.22
subject_002,1,2025-02-11,3200,0.37
```

Keep the original participant and visit identifiers. **Only combine modalities that truly belong to the same participant/session**; do not join unrelated cohorts by row order, similar labels, or guessed IDs.

```powershell
python -m src.common.train_fusion --disease alzheimer --data data/approved/alzheimer_features.csv
python -m src.common.train_fusion --disease parkinsons --data data/approved/parkinsons_features.csv
```

The Alzheimer’s fusion trainer expects MRI and EEG branches. The Parkinson’s trainer expects speech, gait, tremor, and movement branches. The code compares individual branches, early feature fusion, and late probability fusion using participant-grouped cross-validation. `--allow-partial-modalities` permits an explicitly reduced experiment; it does **not** satisfy the full multimodal objective. The required matched input data is not provided in this repository.

At inference, `LateFusionClassifier.predict_proba(frame, available_modalities=[...])` can use one shared modality subset, or a mapping such as `{"mri": [True, False], "eeg": [False, True]}` to provide a per-row availability mask. It averages only branches with usable features in each row. This is missing-aware inference over independently trained branches, not modality-dropout training or a learned gate.

### Optional explainability and longitudinal utilities

```powershell
pip install -r requirements-explainability.txt
python -m src.common.explain --model models/alzheimer_multimodal.joblib --data data/approved/alzheimer_features.csv
python -m src.common.longitudinal --model models/alzheimer_multimodal.joblib --data data/approved/alzheimer_visits.csv
```

The explanation output summarizes model feature behavior. The longitudinal export records model scores across visits; neither should be interpreted as a diagnosis or clinical progression estimate.

## Existing benchmark results

These values are from the metric reports currently in the repository. They are exploratory, dataset-specific internal validation—not clinical performance estimates or independent external validation.

| Experiment | Cohort size | Evaluation | Accuracy | Balanced accuracy | AUROC |
| --- | ---: | --- | ---: | ---: | ---: |
| NEMAR Alzheimer EEG vs healthy controls | 65 | 5-fold participant-grouped CV | 80.0% | 79.6% | 86.7% |
| Preprocessed MRI slices, four classes | 6,400 images | Single stratified image-level 80/20 holdout | 65.2% | 71.1% | 86.9% macro one-vs-rest |
| UCI DARWIN handwriting features | 174 | 10 repeats of stratified 5-fold CV | 83.6% | 83.7% | 91.3% |
| UCI Parkinson replicated voice features | 80 | 10 repeats of stratified 5-fold CV after averaging each participant’s recordings | 85.4% | 85.4% | 90.7% |
| PhysioNet Parkinson gait-force features | 165 | 5-fold participant-grouped CV; average walks per participant | 78.8% | 78.8% | 85.3% |

The MRI count is images, not participants. Its report is an image-level demo because source participant IDs are absent; it cannot estimate unseen-participant performance. The EEG metrics are internal results from one small source, not external or clinical validation. MRI and EEG results are from separate cohorts and are not fused.

Full metrics, baselines, and additional measures: [`reports/alzheimer_mri_images_metrics.json`](reports/alzheimer_mri_images_metrics.json), [`reports/alzheimer_nemar_eeg_metrics.json`](reports/alzheimer_nemar_eeg_metrics.json), [`reports/alzheimer_darwin_metrics.json`](reports/alzheimer_darwin_metrics.json), [`reports/parkinsons_uci_replicated_metrics.json`](reports/parkinsons_uci_replicated_metrics.json), and [`reports/parkinsons_physionet_gait_metrics.json`](reports/parkinsons_physionet_gait_metrics.json).

## Data-access challenge, simply explained

The project has public benchmark datasets for separate tasks, but they come from different studies and different people. For example, the current Alzheimer’s benchmark contains handwriting features, while the Parkinson’s voice and gait data come from their own cohorts. That lets us prototype and evaluate each branch separately; it does **not** let us claim that MRI + EEG (or speech + gait + tremor + movement) has been fused for the same person.

To build and validate genuine multimodal fusion, the team needs approved data with multiple modalities linked by the source’s real participant/session IDs, plus permission to use those data in the intended tools and to share any resulting artifacts. OASIS and PPMI access is application/terms-controlled; access to one source does not guarantee all desired modalities or permission to upload them to GitHub, cloud IDEs, or AI services. Until matched, approved records are available, keep the current benchmarks separate and describe fusion as a planned/experimental capability.

See [Data, access, and privacy](docs/DATA_AND_PRIVACY.md) for source links and handling rules.

## Documentation

- [Product requirements and report alignment](docs/PRD.md)
- [Technical requirements](docs/TRD.md)
- [Phased implementation plan](docs/IMPLEMENTATION_PLAN.md)
- [Architecture and model workflow](docs/ARCHITECTURE.md)
- [Datasets, access, and privacy](docs/DATA_AND_PRIVACY.md)
- [December 3 evaluation readiness and honest data limits](docs/EVALUATION_READINESS.md)
- [Development and Git workflow](docs/DEVELOPMENT.md)

## Contributing and Git hygiene

Before committing, review `git status` and `git diff`. Commit source code, documentation, dependency files, and only those datasets/artifacts whose terms permit redistribution. Never commit credentials, `.env` files, controlled-access participant data, or restricted derived artifacts. See [Development and Git workflow](docs/DEVELOPMENT.md).
