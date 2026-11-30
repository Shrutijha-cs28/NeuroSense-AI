"""Train an image-level MRI slice baseline on the repository's four-class set.

The source folder has no participant/session identifiers. The saved report is
therefore an image-level demonstration only, not subject-independent MRI
validation and not a clinical result.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

# Keep the baseline predictable on memory-constrained evaluation laptops.
for _thread_env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thread_env, "1")

import joblib
import numpy as np
from PIL import Image, ImageOps
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             average_precision_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data" / "supplied" / "alzheimer_preprocessed"
DEFAULT_MODEL = ROOT / "models" / "alzheimer_mri_images.joblib"
DEFAULT_REPORT = ROOT / "reports" / "alzheimer_mri_images_metrics.json"
CLASSES = ["Non_Demented", "Very_Mild_Demented", "Mild_Demented", "Moderate_Demented"]
IMAGE_SIZE = 64
CELL_SIZE = 8
ORIENTATION_BINS = 9


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--test-size", type=float, default=0.2)
    return parser.parse_args()


def image_features(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        gray = ImageOps.fit(image.convert("L"), (IMAGE_SIZE, IMAGE_SIZE), method=Image.Resampling.BILINEAR)
        values = np.asarray(gray, dtype=np.float32) / 255.0
    grad_y, grad_x = np.gradient(values)
    magnitude = np.hypot(grad_x, grad_y)
    orientation = (np.degrees(np.arctan2(grad_y, grad_x)) + 180.0) % 180.0
    cell_features = []
    bin_width = 180.0 / ORIENTATION_BINS
    for top in range(0, IMAGE_SIZE, CELL_SIZE):
        for left in range(0, IMAGE_SIZE, CELL_SIZE):
            cell_orientation = orientation[top:top + CELL_SIZE, left:left + CELL_SIZE]
            cell_magnitude = magnitude[top:top + CELL_SIZE, left:left + CELL_SIZE]
            bins = np.floor(cell_orientation / bin_width).astype(int) % ORIENTATION_BINS
            histogram = np.bincount(bins.ravel(), weights=cell_magnitude.ravel(), minlength=ORIENTATION_BINS)
            histogram /= max(float(np.linalg.norm(histogram)), 1e-8)
            cell_features.extend(histogram.tolist())
    pooled_intensity = values.reshape(8, 8, 8, 8).mean(axis=(1, 3)).ravel()
    return np.asarray(cell_features + pooled_intensity.tolist(), dtype=np.float32)


def load_dataset(data_dir: Path) -> tuple[np.ndarray, np.ndarray, dict[str, int], int]:
    missing = [label for label in CLASSES if not (data_dir / label).is_dir()]
    if missing:
        raise SystemExit(f"MRI data folder is missing class directories: {missing}")
    features, labels, counts = [], [], {}
    seen: dict[str, tuple[str, Path]] = {}
    duplicate_count = 0
    for label_index, label in enumerate(CLASSES):
        image_paths = sorted((data_dir / label).glob("*.jpg"))
        if not image_paths:
            raise SystemExit(f"No JPG images found in {data_dir / label}")
        counts[label] = len(image_paths)
        for path in image_paths:
            digest = sha256(path.read_bytes()).hexdigest()
            previous = seen.get(digest)
            if previous:
                if previous[0] != label:
                    raise SystemExit(f"Exact duplicate image has conflicting labels: {previous[1]} and {path}")
                duplicate_count += 1
                continue
            seen[digest] = (label, path)
            try:
                features.append(image_features(path))
            except (OSError, ValueError) as exc:
                raise SystemExit(f"Could not read MRI image {path}: {exc}") from exc
            labels.append(label_index)
    return np.vstack(features), np.asarray(labels, dtype=int), counts, duplicate_count


def main() -> None:
    args = parse_args()
    if not 0.05 <= args.test_size <= 0.4:
        raise SystemExit("--test-size must be between 0.05 and 0.4.")
    X, y, class_counts, exact_duplicates_removed = load_dataset(args.data_dir)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y,
    )
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000, random_state=42),
    )
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)
    probability = model.predict_proba(X_test)
    confusion = confusion_matrix(y_test, prediction, labels=list(range(len(CLASSES))))
    one_hot = np.eye(len(CLASSES), dtype=np.float32)[y_test]
    true_positive = np.diag(confusion).astype(float)
    false_positive = confusion.sum(axis=0) - true_positive
    true_negative = confusion.sum() - (true_positive + false_positive + confusion.sum(axis=1) - true_positive)
    specificity_by_class = true_negative / np.maximum(true_negative + false_positive, 1.0)
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    baseline_prediction = baseline.predict(X_test)
    report = {
        "task": "Four-class classification of preprocessed 2-D Alzheimer MRI slices",
        "source": "Local supplied 2-D MRI image collection; its class counts match Mendeley Data Alzheimer MRI Preprocessed Dataset v1 (DOI 10.17632/3r8hw8wmmk.1, CC BY 4.0), but exact file-level provenance is unverified",
        "images": int(len(y)),
        "image_files_scanned": int(sum(class_counts.values())),
        "exact_duplicate_images_removed": exact_duplicates_removed,
        "class_counts": class_counts,
        "features": int(X.shape[1]),
        "evaluation": "Single stratified 80/20 image-level holdout; random_state=42",
        "validation_limits": "The files have no participant/session identifiers. Similar slices from one person may appear on both sides of the split. This is a demonstration baseline, not subject-independent validation.",
        "accuracy": float(accuracy_score(y_test, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, prediction)),
        "macro_f1": float(f1_score(y_test, prediction, average="macro")),
        "macro_ovr_roc_auc": float(roc_auc_score(y_test, probability, multi_class="ovr", average="macro")),
        "macro_ovr_auprc": float(average_precision_score(one_hot, probability, average="macro")),
        "macro_specificity": float(specificity_by_class.mean()),
        "multiclass_brier_score": float(np.mean(np.square(one_hot - probability).sum(axis=1))),
        "majority_class_baseline": {
            "accuracy": float(accuracy_score(y_test, baseline_prediction)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, baseline_prediction)),
            "macro_f1": float(f1_score(y_test, baseline_prediction, average="macro")),
        },
        "classification_report": classification_report(y_test, prediction, labels=list(range(len(CLASSES))),
                                                        target_names=CLASSES, output_dict=True, zero_division=0),
        "confusion_matrix_labels_class_order": confusion.tolist(),
        "warning": "2-D preprocessed image demo only. Participant-independent performance cannot be estimated from these files, and model outputs are not for diagnosis or screening.",
    }
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": model, "classes": CLASSES, "input_shape": [IMAGE_SIZE, IMAGE_SIZE],
                 "features": "cell-wise HOG histograms plus pooled intensity grid", "dataset": report["source"]},
                args.model_out)
    args.report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved MRI slice model: {args.model_out}\nSaved image-level report: {args.report_out}")


if __name__ == "__main__":
    main()
