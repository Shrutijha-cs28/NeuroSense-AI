# Development and Git workflow

## Local setup

This evaluation checkout uses Python 3.13 in `.venv313`. Create it from the repository root with `py -3.13 -m venv .venv313`, then install `requirements.txt`. The older `.venv` in the original checkout may point to an unavailable Python 3.11 installation. Optional SHAP plotting dependencies are listed in `requirements-explainability.txt`.

## Main commands

```powershell
python scripts/download_verified_datasets.py
python -m src.alzheimer.train
python -m src.parkinsons.train
python -m src.parkinsons.train_gait
python -m src.common.train_fusion --disease alzheimer --data data/approved/alzheimer_features.csv
python -m src.common.train_fusion --disease parkinsons --data data/approved/parkinsons_features.csv
```

Run commands from the repository root. Training outputs are saved below `models/` and `reports/`; Git ignores generated artifacts by default.

## Parkinson gait benchmark

The compact PhysioNet feature table is already tracked in `data/external/physionet_gaitpdb/gait_features.csv`. To recreate it from the source recordings, download and preprocess the raw files:

```powershell
python scripts/download_physionet_gait.py
python scripts/preprocess_physionet_gait.py
python -m src.parkinsons.train_gait
```

The model uses summary statistics for the 16 foot-pressure sensors and two total-force signals. Validation uses participant-grouped folds; probabilities from a person's multiple walks are averaged before metrics are calculated. Treat results as a small research benchmark, not evidence for clinical prediction.

## Git hygiene

- Commit source code, documentation, dependency files, and permitted small benchmark artifacts.
- Do not commit `.venv`, `.env`, credentials, access tokens, raw private datasets, or controlled-access/participant-derived data.
- Inspect `git status` and `git diff` before committing. Follow each dataset’s terms when sharing models or metrics derived from its participants.
- Do not paste PPMI participant data into tools that do not meet its current Data Use Agreement.

Typical PowerShell workflow:

```powershell
git status
git add README.md docs src requirements.txt requirements-explainability.txt
git commit -m "Describe the repository update"
git push origin main
```

If GitHub asks for a password, use the configured Git Credential Manager/browser sign-in or a GitHub token through a secure credential prompt. Never place a token in a command, source file, or chat message.
