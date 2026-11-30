"""Reusable late-fusion estimator for NeuroSenseAI modality branches."""

from __future__ import annotations

import numpy as np
import pandas as pd
from collections.abc import Mapping
from sklearn.pipeline import Pipeline


class LateFusionClassifier:
    """Average available per-modality probabilities for matched input rows.

    Branches are trained independently, so a caller may explicitly select the
    modalities available for a row/batch. This is inference-time missing-
    modality handling; it does not claim that modality dropout was used during
    training or that the modalities came from different cohorts safely.
    """

    def __init__(self, modality_pipelines: dict[str, Pipeline],
                 modality_features: dict[str, list[str]]):
        self.modality_pipelines = modality_pipelines
        self.modality_features = modality_features
        self.classes_ = np.array([0, 1])

    def predict_proba(self, x: pd.DataFrame,
                      available_modalities: list[str] | tuple[str, ...] | Mapping[str, object] | None = None) -> np.ndarray:
        if x.empty:
            raise ValueError("Input must contain at least one row.")
        if isinstance(available_modalities, Mapping):
            selected = list(available_modalities)
            masks = {}
            for modality, values in available_modalities.items():
                mask = np.asarray(values, dtype=bool)
                if mask.ndim != 1 or len(mask) != len(x):
                    raise ValueError(f"Availability mask for {modality} must have one value per input row.")
                masks[modality] = mask
        else:
            selected = list(self.modality_pipelines) if available_modalities is None else list(available_modalities)
            masks = {modality: np.ones(len(x), dtype=bool) for modality in selected}
        if not selected:
            raise ValueError("At least one available modality must be selected.")
        unknown = sorted(set(selected) - set(self.modality_pipelines))
        if unknown:
            raise ValueError(f"No trained branch is available for modality: {unknown}.")
        if len(selected) != len(set(selected)):
            raise ValueError("available_modalities cannot contain duplicates.")

        probability_sum = np.zeros(len(x), dtype=float)
        branch_count = np.zeros(len(x), dtype=int)
        for modality in selected:
            pipeline = self.modality_pipelines[modality]
            columns = self.modality_features[modality]
            if not masks[modality].any():
                continue
            if not set(columns).issubset(x.columns):
                raise ValueError(f"Input is missing features for {modality} branch.")
            row_has_values = ~x[columns].isna().all(axis=1).to_numpy()
            rows = np.flatnonzero(masks[modality] & row_has_values)
            if not len(rows):
                continue
            branch_probability = pipeline.predict_proba(x.iloc[rows][columns])[:, 1]
            probability_sum[rows] += branch_probability
            branch_count[rows] += 1
        if (branch_count == 0).any():
            missing_rows = np.flatnonzero(branch_count == 0).tolist()
            raise ValueError(f"No available modality has usable features for input rows: {missing_rows}.")
        disease_probability = probability_sum / branch_count
        return np.column_stack((1.0 - disease_probability, disease_probability))

    def predict(self, x: pd.DataFrame,
                available_modalities: list[str] | tuple[str, ...] | Mapping[str, object] | None = None) -> np.ndarray:
        return (self.predict_proba(x, available_modalities)[:, 1] >= 0.5).astype(int)
