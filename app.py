"""NeuroSenseAI research dashboard for viewing saved benchmark results."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
EXPERIMENTS = {
    "Alzheimer’s — MRI image baseline": {
        "file": "alzheimer_mri_images_metrics.json",
        "dataset": "Supplied MRI image set; class counts match the Mendeley v1 record",
        "modality": "Preprocessed 2-D MRI slices",
        "population": "6,400 images across four labeled folders; participant IDs are unavailable",
        "validation": "Single stratified 80/20 image-level holdout",
        "count_label": "Images",
        "count_field": "images",
        "warning": "This is a 2-D image-slice demonstration. The split is image-level and cannot estimate performance on unseen participants.",
    },
    "Alzheimer’s — EEG baseline": {
        "file": "alzheimer_nemar_eeg_metrics.json",
        "dataset": "NEMAR on004504 v1.0.0",
        "modality": "EEG spectral band-power features",
        "population": "Alzheimer’s cohort versus healthy controls; FTD participants are excluded",
        "validation": "5-fold participant-grouped cross-validation",
        "explanation": {
            "json": "explanations/shap_summary.json",
            "plot": "explanations/shap_summary.png",
        },
        "warning": "This is a small EEG-only research cohort. It is not MRI+EEG fusion, diagnosis, or a clinically validated screening result.",
    },
    "Alzheimer’s — handwriting benchmark": {
        "file": "alzheimer_darwin_metrics.json",
        "dataset": "UCI DARWIN",
        "modality": "Online handwriting features (not MRI)",
        "population": "174 participants; 85 healthy and 89 Alzheimer’s cohort",
        "validation": "10 repeats of stratified 5-fold cross-validation",
        "warning": "This is a handwriting-feature cohort experiment. It does not analyze MRI, diagnose Alzheimer’s, or estimate an individual’s clinical risk.",
    },
    "Parkinson’s — voice benchmark": {
        "file": "parkinsons_uci_replicated_metrics.json",
        "dataset": "UCI replicated acoustic features",
        "modality": "Voice/acoustic features",
        "population": "80 participants; 40 control and 40 Parkinson’s cohort",
        "validation": "10 repeats of stratified 5-fold cross-validation after averaging recordings per participant",
        "warning": "This is a voice-only cohort experiment. It is not a diagnosis or a clinically validated screening result.",
    },
    "Parkinson’s — gait benchmark": {
        "file": "parkinsons_physionet_gait_metrics.json",
        "dataset": "PhysioNet Gait in Parkinson’s Disease",
        "modality": "Foot-force gait summary features",
        "population": "165 participants represented by 306 walks; 72 control and 93 Parkinson’s cohort",
        "validation": "5-fold participant-grouped cross-validation; walk scores averaged per participant",
        "warning": "This is a gait-only, retrospective benchmark. It is not a diagnosis or a clinically validated screening result.",
    },
}


def pct(value: object) -> str:
    try:
        return f"{float(value) * 100:.1f}%"
    except (TypeError, ValueError):
        return "Not reported"


def metric_mean(metrics: dict, name: str) -> object:
    value = metrics.get(name)
    return value.get("mean") if isinstance(value, dict) else value


@st.cache_data
def load_report(filename: str) -> dict:
    path = REPORTS / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing saved report: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


st.set_page_config(page_title="NeuroSenseAI | Research Dashboard", page_icon="🧠", layout="wide")
st.title("🧠 NeuroSenseAI")
st.caption("Research dashboard · Separate Alzheimer’s and Parkinson’s benchmark experiments")

st.warning(
    "Research use only. This prototype is not a medical device and is not clinically validated. "
    "Do not use these results for diagnosis, screening, treatment, or care decisions.",
    icon="⚠️",
)

with st.sidebar:
    st.header("Explore results")
    selected = st.selectbox("Experiment", list(EXPERIMENTS))
    st.divider()
    st.caption("This dashboard reads saved aggregate reports. It does not accept patient data or produce individual predictions.")

experiment = EXPERIMENTS[selected]
try:
    report = load_report(experiment["file"])
except (OSError, json.JSONDecodeError, FileNotFoundError) as exc:
    st.error(f"Could not load this experiment’s report: {exc}")
    st.stop()

cv = report.get("cross_validation", {})
if not cv:
    cv = report.get("validation", {})
if not cv:
    cv = report

st.subheader(selected)
left, middle, right = st.columns(3)
left.metric("Dataset", experiment["dataset"])
middle.metric(experiment.get("count_label", "Participants"),
             report.get(experiment.get("count_field", "participants"),
                        report.get("participant_count", "Not reported")))
right.metric("Modality", experiment["modality"])

st.info(f"**Cohort:** {experiment['population']}  \n**Evaluation:** {experiment['validation']}")

st.markdown("### Saved evaluation metrics")
metric_columns = st.columns(4)
metric_columns[0].metric("Accuracy", pct(metric_mean(cv, "accuracy")))
metric_columns[1].metric("Balanced accuracy", pct(metric_mean(cv, "balanced_accuracy")))
metric_columns[2].metric("AUROC", pct(metric_mean(cv, "roc_auc")
                                      if "roc_auc" in cv else metric_mean(cv, "macro_ovr_roc_auc")))
metric_columns[3].metric("Macro F1", pct(metric_mean(cv, "f1_macro") if "f1_macro" in cv else metric_mean(cv, "macro_f1")))

available = {
    key: value.get("mean") if isinstance(value, dict) else value
    for key, value in cv.items()
    if key in {"accuracy", "balanced_accuracy", "roc_auc", "macro_ovr_roc_auc", "f1_macro", "macro_f1", "sensitivity", "specificity", "precision"}
}
if available:
    st.markdown("#### Metric comparison")
    st.bar_chart(pd.DataFrame({"Score": {name.replace("_", " ").title(): float(value) for name, value in available.items()}}))

extra_metric_labels = {
    "auprc": "AUPRC",
    "specificity_class_0": "Specificity (control)",
    "sensitivity_class_1": "Sensitivity (cohort)",
    "brier_score": "Brier score",
    "macro_ovr_auprc": "Macro one-vs-rest AUPRC",
    "macro_specificity": "Macro specificity",
    "multiclass_brier_score": "Multiclass Brier score",
}
extra_metrics = {
    label: metric_mean(cv, key) if key in cv else report.get(key)
    for key, label in extra_metric_labels.items()
    if key in cv or key in report
}
if extra_metrics:
    with st.expander("Additional validation measures"):
        st.dataframe(
            pd.DataFrame([{"Measure": label, "Value": f"{float(value):.4f}"}
                          for label, value in extra_metrics.items() if value is not None]),
            hide_index=True,
        )

if "explanation" in experiment:
    explanation_files = experiment["explanation"]
    explanation_json = REPORTS / explanation_files["json"]
    explanation_plot = REPORTS / explanation_files["plot"]
    with st.expander("EEG model explanation"):
        if explanation_json.is_file() and explanation_plot.is_file():
            try:
                explanation = json.loads(explanation_json.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                st.error(f"Could not load the saved SHAP explanation: {exc}")
            else:
                st.image(str(explanation_plot), caption="Global SHAP summary for the EEG feature model")
                st.caption(explanation.get("warning", "SHAP describes model behavior, not clinical evidence."))
                top_features = explanation.get("top_features_by_mean_absolute_shap", [])
                if top_features:
                    st.dataframe(pd.DataFrame(top_features), hide_index=True)
        else:
            st.info(
                "No saved SHAP summary is available. Generate it with "
                "python -m src.common.explain --model models/alzheimer_nemar_eeg.joblib "
                "--data data/processed/alzheimer_nemar_eeg_features.csv after installing "
                "requirements-explainability.txt."
            )

with st.expander("Experiment details and limitations", expanded=True):
    st.write(f"**Task:** {report.get('task', 'Not described in report')}")
    st.write(f"**Source:** {report.get('source', experiment['dataset'])}")
    st.write(f"**Validation protocol:** {report.get('evaluation', experiment['validation'])}")
    st.write(f"**Features:** {report.get('features', 'Not reported')}")
    st.write(f"**Interpretation:** {experiment['warning']}")
    st.write("Modalities are from separate research cohorts. No matched-participant multimodal performance is reported here.")

with st.expander("Show saved report data"):
    st.json(report)

st.markdown("---")
st.caption("NeuroSenseAI · Academic prototype · Results are exploratory internal validation, not clinical evidence.")
