# Datasets, access, and privacy

## Dataset inventory

| Location | Contents | Used by default? |
| --- | --- | --- |
| `data/external/uci_darwin/data.csv` | UCI DARWIN online handwriting features | Yes, Alzheimer’s benchmark |
| `data/external/uci_parkinsons/data.csv` | UCI replicated Parkinson’s acoustic features | Yes, Parkinson’s benchmark |
| `data/external/physionet_gaitpdb/gait_features.csv` | Derived force-sensor features for 306 walks from 165 represented participants | Optional, separate Parkinson’s gait benchmark |
| `data/supplied/alzheimer_preprocessed/` | 6,400 preprocessed 2-D MRI images; counts match the Mendeley Data record, but participant IDs are absent | Optional image-level MRI demo |
| `data/raw/nemar_on004504/` | Ignored local denoised EEG recordings from NEMAR on004504 (downloaded with `scripts/download_nemar_eeg.py`) | Optional EEG benchmark |
| `data/supplied/parkinsons_legacy/` | Earlier supplied Parkinson’s data files | No |
| `data/approved/` | Local placeholder for approved, matched feature CSVs | No files should be committed here |

Source citations and UCI/PhysioNet license notes: [`../data/external/README.md`](../data/external/README.md). Review the original source license for the supplied datasets before redistributing or relying on them. The PhysioNet GaitPDB raw source files are not tracked; download them to the ignored `data/raw/physionet_gaitpdb/` directory to reproduce preprocessing.

For the image slice set, see its matching [Mendeley Data record](https://data.mendeley.com/datasets/3r8hw8wmmk/1). Its license is CC BY 4.0. The local image folder lacks participant/session IDs, so keep its evaluation at image level and state this limitation. For EEG, the [NEMAR on004504 record](https://www.nemar.org/dataset/on004504) lists CC0; downloader outputs remain under ignored `data/raw/`.

BrainLat is a candidate genuinely paired source: its dataset paper describes MRI and EEG files under participant-specific BIDS folders, but some participants lack one or more modalities and MRI access requires a request through Synapse. Use its records file to identify valid MRI+EEG pairs; do not infer pairings from group labels.

## Access-controlled data

- **OASIS:** Request access and accept its data-use terms through the [official OASIS access page](https://sites.wustl.edu/oasisbrains/request-access/). OASIS-1/2 are recommended by OASIS for course projects; OASIS-3/4 have additional access requirements.
- **PPMI:** Apply through the [official PPMI access page](https://www.ppmi-info.org/access-data-specimens/download-data), sign the Data Use Agreement, and follow the publication policy. Read the current [PPMI agreement](https://ida.loni.usc.edu/collaboration/access/appApply.jsp?project=PPMI) before using the data.

These sources do not automatically provide every report modality for the same people. Check approved files, data dictionaries, participant IDs, and visit IDs before designing a fusion table. Never join unrelated studies by row order or guessed IDs.

## Handling rules

1. Keep controlled-access raw data and participant-level features on a secure, access-controlled local system.
2. Do not commit controlled data, subject-level derived tables, or generated models to GitHub unless the source owner explicitly allows that sharing. PPMI’s current agreement specifically limits AI tools and third-party compute that cannot guarantee data containment, and restricts public sharing of participant-derived data/models.
3. Do not upload OASIS/PPMI data to public AI chats, cloud notebooks, Replit, or Antigravity without first confirming that the tool and workflow satisfy the dataset’s current terms.
4. Preserve source attribution and record the dataset version, preprocessing, participant selection, and split strategy in project reports.

The project’s existing UCI benchmark data are documented separately and are not the access-controlled datasets listed above.
