# Prototype demo and deployment checklist

## Current demo scope

`app.py` is a Streamlit research dashboard that reads aggregate JSON reports in `reports/`. It displays separate Alzheimer’s MRI-slice, EEG, and handwriting experiments plus Parkinson’s voice and gait benchmarks. It does not accept participant-level inputs or run inference. MRI+EEG performance is not reported because the current MRI slice collection and NEMAR EEG cohort are not participant-matched.

## Run locally

From the repository root in PowerShell:

```powershell
py -3.13 -m venv .venv313
.\.venv313\Scripts\python.exe -m pip install -r requirements.txt
.\.venv313\Scripts\python.exe -m pip install -r requirements-neuroimaging.txt
.\.venv313\Scripts\python.exe scripts\download_nemar_eeg.py
.\.venv313\Scripts\python.exe -m src.alzheimer.train_mri_images
.\.venv313\Scripts\python.exe -m src.alzheimer.train_eeg
.\.venv313\Scripts\python.exe -m streamlit run app.py
```

The EEG download is about 2.3 GB for the Alzheimer/control subset and stays under ignored `data/raw/`. The app should open in a browser. Select the MRI slice and EEG experiments in the sidebar, inspect their metrics and warnings, and expand “Show saved report data.” Stop the local server with `Ctrl+C` in the terminal.

## 3–5 minute demonstration recording

1. Introduce NeuroSenseAI as a student research prototype and read the research-only notice.
2. Show the GitHub README and the `src/`, `data/external/`, `reports/`, and `docs/` folders.
3. Show the MRI-slice experiment. Explain that it is a four-class 2-D image demo with an image-level split because the dataset has no participant IDs.
4. Show the EEG experiment. Explain the 65-participant NEMAR subset, 5-fold participant-grouped validation, and majority-class baseline.
5. Show the existing DARWIN result as the separate handwriting experiment, then Parkinson’s voice and gait results.
6. State that the MRI and EEG data are separate cohorts and the report therefore contains no MRI+EEG fusion metric. Do not describe it as a fused patient-level result.

Record with Windows Game Bar (`Win+G`, then Record) or another screen recorder. Do not show credentials, private folders, controlled-access OASIS/PPMI records, or a real person’s health information. Save the video to a shareable location and verify the evaluator can open it before submitting its link.

## Deployment preparation

The app is a local demonstration; it is not deployed yet. A hosted demo can be considered only with the aggregate public reports and code already in this repository. Do not upload OASIS/PPMI records, private participant data, secrets, or derived artifacts whose agreement does not permit hosting.

For a Streamlit Community Cloud deployment:

1. Push the reviewed `app.py`, `requirements.txt`, README, and aggregate reports to GitHub.
2. In Streamlit Community Cloud, sign in with GitHub and create an app from the repository and branch.
3. Set the app entry point to `app.py`, then deploy.
4. Open the generated URL in a private/incognito window and check every experiment selection and report details.
5. Add the public app URL to the evaluation form only after this check succeeds.

Community Cloud account sign-in and deployment must be completed by the repository owner. This repository has no production API, database, authentication, individual prediction endpoint, or clinical monitoring service.

## Evidence to submit

- Repository: `https://github.com/Shrutijha-cs28/NeuroSenseAI`
- Architecture: [`ARCHITECTURE.md`](ARCHITECTURE.md)
- Data provenance and limitations: [`DATA_AND_PRIVACY.md`](DATA_AND_PRIVACY.md)
- Saved experiment reports: [`../reports/`](../reports/)
- Demo video: add the owner-created share link here after recording.
- Deployed app: add its URL here after deployment and access verification.
