"""Build a small, upload-ready source/data bundle for Antigravity.

The bundle includes only the repository's attributed public feature tables and
source code. It intentionally excludes raw clinical datasets, archives,
checkpoints, secrets, virtual environments, and incomplete browser downloads.
"""

from __future__ import annotations

import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "NeuroSenseAI_Antigravity.zip"

INCLUDE_FILES = [
    "README.md",
    "requirements.txt",
    "requirements-neuroimaging.txt",
    "pyproject.toml",
    "app.py",
    "data/external/README.md",
    "docs/ANTIGRAVITY_DATA_HANDOFF.md",
    "docs/EVALUATION_READINESS.md",
    "data/external/uci_darwin/data.csv",
    "data/external/uci_parkinsons/data.csv",
    "data/external/physionet_gaitpdb/gait_features.csv",
    "scripts/download_verified_datasets.py",
    "scripts/download_physionet_gait.py",
    "scripts/download_nemar_eeg.py",
    "scripts/preprocess_physionet_gait.py",
    "src/__init__.py",
    "src/alzheimer/__init__.py",
    "src/alzheimer/train.py",
    "src/alzheimer/train_mri_images.py",
    "src/alzheimer/train_eeg.py",
    "src/common/__init__.py",
    "src/common/explain.py",
    "src/common/fusion.py",
    "src/common/longitudinal.py",
    "src/common/train_fusion.py",
    "src/parkinsons/__init__.py",
    "src/parkinsons/train.py",
    "src/parkinsons/train_gait.py",
]

BUNDLE_README = """# NeuroSenseAI — Antigravity handoff package

This ZIP is a compact project starter for Antigravity. It contains the current
application and model source plus the small, attributed public feature tables
already present in the repository. It deliberately does not contain raw MRI,
EEG, video, or other controlled/large datasets.

## Included data

- `data/external/uci_darwin/data.csv` — handwriting features for the Alzheimer-related DARWIN benchmark; it is **not MRI**.
- `data/external/uci_parkinsons/data.csv` — participant-level replicated voice features.
- `data/external/physionet_gaitpdb/gait_features.csv` — derived gait features.
- `data/external/README.md` — source URLs, attribution, and limitations.

These are separate cohorts and modalities. Do not join their rows or claim
cross-modal fusion across participants. Read the provenance and license notes
before redistribution. Use the original sources to retrieve any additional
data; do not commit OASIS, NEMAR or other access-controlled/raw human data to
GitHub or upload it to a third-party workspace unless its terms explicitly
permit that storage and sharing.

## Additional modality data

- Alzheimer EEG: NEMAR `on004504` (88 participants; CC0 as listed by NEMAR).
  `scripts/download_nemar_eeg.py` fetches the denoised AD/control subset under
  ignored `data/raw/`. Raw EEG is not included in this ZIP.
- Alzheimer MRI: the local repository has 6,400 2-D slices whose class counts
  match the Mendeley Data v1 record (CC BY 4.0). This upload ZIP excludes those
  image folders. They have no subject IDs, so the image baseline is not
  participant-independent. OASIS is another source with data-use terms.
- Parkinson movement: PhysioNet PADS (469 participants, wearable signals;
  CC BY-NC-SA 4.0). Download only after reading its license and cite the source.
- Parkinson pose: MMU visual dataset (167 subjects; CC BY-NC 4.0). Use only for
  non-commercial work under its terms, and verify the supplied split/IDs.

## Run locally

1. Extract this ZIP to a project folder.
2. Create/activate a Python virtual environment.
3. Install `requirements.txt`.
4. Launch the prototype with `streamlit run app.py`.
5. For model experiments, use the training modules under `src/` and preserve
   participant-level splits. Check the source dataset README before training.

This is an educational research prototype, not a medical diagnostic device.
Model outputs must not be used for clinical decisions.
"""


def main() -> None:
    missing = [rel for rel in INCLUDE_FILES if not (ROOT / rel).is_file()]
    if missing:
        raise SystemExit("Cannot build bundle; missing required files:\n" + "\n".join(missing))

    OUTPUT.unlink(missing_ok=True)
    with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=7) as archive:
        archive.writestr("ANTIGRAVITY_README.md", BUNDLE_README)
        for rel in INCLUDE_FILES:
            archive.write(ROOT / rel, arcname=f"NeuroSenseAI/{rel}")

    size_mb = OUTPUT.stat().st_size / (1024 * 1024)
    print(f"Created: {OUTPUT}")
    print(f"Size: {size_mb:.2f} MB")
    if size_mb >= 20:
        OUTPUT.unlink(missing_ok=True)
        raise SystemExit("Bundle exceeded Antigravity's 20 MB upload limit; ZIP removed.")


if __name__ == "__main__":
    main()
