"""Train an exploratory participant-level EEG baseline from NEMAR on004504.

The default task is Alzheimer EEG versus healthy controls. FTD participants are
excluded. Recordings are reduced to channel-wise relative band-power features,
and folds keep each participant together.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import json
import os
import re
from pathlib import Path

# Small research runs should not let BLAS create a large thread pool on laptops.
for _thread_env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thread_env, "1")

import joblib
import mne
import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.dummy import DummyClassifier
from scipy.integrate import trapezoid
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss,
                             classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data" / "raw" / "nemar_on004504"
DEFAULT_FEATURES = ROOT / "data" / "processed" / "alzheimer_nemar_eeg_features.csv"
DEFAULT_MODEL = ROOT / "models" / "alzheimer_nemar_eeg.joblib"
DEFAULT_REPORT = ROOT / "reports" / "alzheimer_nemar_eeg_metrics.json"
BANDS = {"delta": (1.0, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0),
         "beta": (13.0, 30.0), "gamma": (30.0, 45.0)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--features-out", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--folds", type=int, default=5)
    return parser.parse_args()


def feature_row(raw: mne.io.BaseRaw, participant_id: str, label: int) -> dict[str, float | int | str]:
    raw.pick("eeg")
    sfreq = float(raw.info["sfreq"])
    if sfreq < 90 or len(raw.ch_names) < 4:
        raise ValueError(f"{participant_id}: unexpected EEG recording ({sfreq} Hz, {len(raw.ch_names)} channels).")
    # Process short blocks so feature extraction remains usable on laptops with
    # limited memory. A whole-recording Welch call can allocate a large
    # intermediate array for long recordings.
    n_per_seg = int(sfreq * 2)
    noverlap = n_per_seg // 2
    chunk_samples = int(sfreq * 30)
    psd_sum = None
    total_segments = 0
    freqs = None
    for start in range(0, raw.n_times, chunk_samples):
        stop = min(start + chunk_samples, raw.n_times)
        data = raw.get_data(start=start, stop=stop)
        if data.shape[-1] < n_per_seg:
            continue
        block_freqs, block_psd = welch(
            data,
            fs=sfreq,
            window="hamming",
            nperseg=n_per_seg,
            noverlap=noverlap,
            nfft=n_per_seg,
            detrend="constant",
            axis=-1,
            average="mean",
        )
        block_segments = 1 + (data.shape[-1] - n_per_seg) // (n_per_seg - noverlap)
        if psd_sum is None:
            psd_sum = np.zeros_like(block_psd)
            freqs = block_freqs
        psd_sum += block_psd * block_segments
        total_segments += block_segments
        del data, block_psd
    if psd_sum is None or total_segments == 0 or freqs is None:
        raise ValueError(f"{participant_id}: recording is too short for a two-second Welch window.")
    psd = psd_sum / total_segments
    frequency_mask = (freqs >= 0.5) & (freqs <= 45.0)
    freqs = freqs[frequency_mask]
    psd = psd[:, frequency_mask]
    total = trapezoid(psd, freqs, axis=1)
    row: dict[str, float | int | str] = {"participant_id": participant_id, "label": label}
    for band, (low, high) in BANDS.items():
        band_mask = (freqs >= low) & (freqs < high)
        if not band_mask.any():
            raise ValueError(f"{participant_id}: no EEG frequency bins for {band} band.")
        absolute = trapezoid(psd[:, band_mask], freqs[band_mask], axis=1)
        relative = absolute / np.maximum(total, np.finfo(float).tiny)
        for channel, power, ratio in zip(raw.ch_names, absolute, relative, strict=True):
            safe_channel = re.sub(r"[^A-Za-z0-9]+", "_", channel).strip("_").lower()
            row[f"eeg__{band}_logpower__{safe_channel}"] = float(np.log10(max(power, 1e-30)))
            row[f"eeg__{band}_relative__{safe_channel}"] = float(ratio)
    return row


def _extract_participant(data_dir: Path, participant: str, label: int) -> dict[str, float | int | str]:
    eeg_path = data_dir / "derivatives" / participant / "eeg" / f"{participant}_task-eyesclosed_eeg.set"
    if not eeg_path.is_file():
        raise FileNotFoundError(f"Missing EEG file for {participant}: {eeg_path}. Re-run the downloader.")
    # A fresh worker process bounds memory retained by MATLAB/EEGLAB decoding
    # across recordings on memory-constrained evaluation laptops.
    raw = mne.io.read_raw_eeglab(eeg_path, preload=True, verbose="ERROR")
    try:
        return feature_row(raw, participant, label)
    finally:
        raw.close()


def extract_features(data_dir: Path) -> pd.DataFrame:
    participants_path = data_dir / "participants.tsv"
    if not participants_path.is_file():
        raise SystemExit(f"Missing {participants_path}. Run scripts/download_nemar_eeg.py first.")
    participants = pd.read_csv(participants_path, sep="\t")
    rows = []
    eligible = []
    for record in participants.to_dict(orient="records"):
        group = str(record["Group"]).strip()
        if group not in {"A", "C"}:
            continue
        participant = str(record["participant_id"]).strip()
        eligible.append((participant, 1 if group == "A" else 0, group))

    # EEGLAB/MATLAB decoding can retain native allocations for the lifetime of
    # a process. Recycle the worker every five recordings to cap peak memory.
    with ProcessPoolExecutor(max_workers=1, max_tasks_per_child=5) as pool:
        for participant, label, group in eligible:
            rows.append(pool.submit(_extract_participant, data_dir, participant, label).result())
            print(f"Extracted {participant} ({'AD' if group == 'A' else 'control'})", flush=True)
            gc.collect()
    if not rows:
        raise SystemExit("No Alzheimer/control recordings were found.")
    features = pd.DataFrame(rows)
    if features["participant_id"].duplicated().any():
        raise SystemExit("Participant IDs are duplicated; resolve the source rows before training.")
    return features


def candidate() -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("classifier", LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000,
                                           random_state=42)),
    ])


def evaluate(features: pd.DataFrame, folds: int) -> tuple[dict, Pipeline]:
    y = features["label"].astype(int)
    groups = features["participant_id"].astype(str)
    if y.value_counts().min() < folds:
        raise SystemExit(f"Each class needs at least {folds} participants for {folds}-fold validation.")
    X = features.drop(columns=["participant_id", "label"])
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=42)
    predictions = np.full(len(y), -1, dtype=int)
    probabilities = np.full(len(y), np.nan)
    baseline_predictions = np.full(len(y), -1, dtype=int)
    model = candidate()
    for train_idx, test_idx in splitter.split(X, y, groups):
        model_fold = candidate().fit(X.iloc[train_idx], y.iloc[train_idx])
        predictions[test_idx] = model_fold.predict(X.iloc[test_idx])
        probabilities[test_idx] = model_fold.predict_proba(X.iloc[test_idx])[:, 1]
        baseline = DummyClassifier(strategy="most_frequent").fit(X.iloc[train_idx], y.iloc[train_idx])
        baseline_predictions[test_idx] = baseline.predict(X.iloc[test_idx])
    if (predictions < 0).any() or (baseline_predictions < 0).any() or not np.isfinite(probabilities).all():
        raise SystemExit("Cross-validation did not produce one finite out-of-fold result per participant.")
    report = {
        "task": "NEMAR Alzheimer EEG cohort versus healthy controls; FTD excluded",
        "source": "NEMAR on004504 v1.0.0, DOI 10.82901/nemar.on004504, CC0 as listed by NEMAR",
        "participants": int(groups.nunique()),
        "class_counts": {"healthy_control": int((y == 0).sum()), "Alzheimer_cohort": int((y == 1).sum())},
        "features": int(X.shape[1]),
        "evaluation": f"{folds}-fold StratifiedGroupKFold grouped by participant_id",
        "cross_validation": {
            "accuracy": float(accuracy_score(y, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
            "macro_f1": float(f1_score(y, predictions, average="macro")),
            "roc_auc": float(roc_auc_score(y, probabilities)),
            "auprc": float(average_precision_score(y, probabilities)),
            "brier_score": float(brier_score_loss(y, probabilities)),
            "sensitivity_class_1": float(recall_score(y, predictions, pos_label=1, zero_division=0)),
            "specificity_class_0": float(recall_score(y, predictions, pos_label=0, zero_division=0)),
            "precision_class_1": float(precision_score(y, predictions, pos_label=1, zero_division=0)),
            "classification_report": classification_report(y, predictions, labels=[0, 1],
                                                            target_names=["healthy_control", "Alzheimer_cohort"],
                                                            output_dict=True, zero_division=0),
            "confusion_matrix_labels_0_1": confusion_matrix(y, predictions, labels=[0, 1]).tolist(),
        },
        "majority_class_baseline": {
            "accuracy": float(accuracy_score(y, baseline_predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(y, baseline_predictions)),
            "macro_f1": float(f1_score(y, baseline_predictions, average="macro")),
        },
        "features_description": "Per-channel absolute log power and relative power in delta, theta, alpha, beta, and gamma bands from NEMAR denoised EEG.",
        "warning": "Small single-source cohort; internal grouped CV is not external or clinical validation. This EEG cohort is not paired with MRI data. Research/education only; not for diagnosis or screening.",
    }
    model.fit(X, y)
    return report, model


def main() -> None:
    args = parse_args()
    features = extract_features(args.data_dir)
    args.features_out.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(args.features_out, index=False)
    report, model = evaluate(features, args.folds)
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": model, "feature_names": list(features.columns[2:]),
                 "labels": {0: "healthy control", 1: "Alzheimer cohort"},
                 "dataset": "NEMAR on004504 v1.0.0", "modality": "EEG relative/absolute band power"},
                args.model_out)
    args.report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved participant EEG features: {args.features_out}\nSaved model: {args.model_out}\nSaved report: {args.report_out}")


if __name__ == "__main__":
    main()
