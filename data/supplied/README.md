# Preserved supplied datasets

These folders were already present in the project and have been moved here to distinguish them from the verified UCI benchmarks used by the default trainers:

- `alzheimer_preprocessed/`: 6,400 preprocessed 2-D MRI image slices in four class folders. The local class counts match the [Mendeley Data Alzheimer MRI Preprocessed Dataset, v1](https://data.mendeley.com/datasets/3r8hw8wmmk/1), DOI 10.17632/3r8hw8wmmk.1 (CC BY 4.0). The exact file-level provenance has not been verified, and no participant/session IDs are present.
- `parkinsons_legacy/`: earlier Parkinson’s data files, including acoustic/telemonitoring material.

`python -m src.alzheimer.train_mri_images` uses the image folders for an explicitly image-level demonstration. The dataset description says the images were collected from multiple websites, hospitals, and public repositories; do not interpret them as subject-independent clinical scans. Review attribution before redistribution. The Parkinson legacy files remain unused by default trainers until their source and license are confirmed.
