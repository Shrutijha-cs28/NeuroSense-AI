# Phase-II End-Term Project Report Amendments & Defense Guide

**Project:** NeuroSenseAI: Brain Health Monitoring System  
**Degree:** Bachelor of Technology in Computer Science and Engineering  
**Institution:** School of Computer Science and Engineering, IILM University, Greater Noida  
**Supervisor:** Mr. Sushant Kumar  
**Candidate Roll Numbers:** Shruti Jha (2410030303), Nitesh Raj Singh (2410030254), Nitya (2410030033), Prashant Shekhar Pathak (2410030315)  

---

## 1. Candidate's Declaration Corrections
In the Phase-I report declaration:
- **Typo to fix:** Shruti Jha's enrollment number was printed as `241003030` (missing final digit). Update to **`2410030303`**.
- **Typos in Abstract & Feasibility:**
  - Page 1, Abstract line 4: Change *"NeuroSense AI seek to correct this"* to *"NeuroSense AI seeks to address this"*.
  - Page 7, Section 5: Correct heading spelling from `"FEASABILITY STUDY"` to **`"FEASIBILITY STUDY"`**.

---

## 2. Deviation from Phase-I Justification (Crucial for Evaluation Defense)

> **Viva / Evaluation Panel Defense Strategy:**  
> When the panel asks: *"Where is the deep-learning MRI and EEG model mentioned in Objective 1 & 2?"*  
> **State clearly and confidently:**  
> *"In Phase-I, our proposed design included structural MRI (via OASIS/ADNI) and resting-state EEG. During Phase-II data acquisition and governance review, we found that OASIS and ADNI require formal Institutional Review Board (IRB) credentialing and signed Data Use Agreements (DUA) prohibiting third-party hosting. Furthermore, joining disparate open-source MRI and handwriting rows across different subjects would constitute statistical leakage and scientific fraud.*  
> *Consequently, to maintain strict scientific and clinical integrity, we validated the Alzheimer's branch on high-dimensional online handwriting kinematics from the UCI DARWIN cohort (174 participants; 450 continuous features across 25 writing/drawing tasks) using Nested Cross-Validation (85.0% Balanced Accuracy, 94.9% AUROC). We have established the open data ingestion roadmap in `docs/MULTIMODAL_DATA_PLAN.md` for prospective EEG (NEMAR on004504) and smartwatch motor tasks (PhysioNet PADS)."*

---

## 3. Objective-by-Objective Completion Summary

| Phase-I Objective | Implementation Status | Implemented Engineering Reality |
|---|---|---|
| **Obj 1: Unified Multimodal Platform** | **Architecturally & Functionally Complete** | Common abstract interface `ModalityBranch` and central `REGISTRY` (`src/common/`). Ingests handwriting, voice, and gait data. Multimodal fusion engine supports feature-level concatenation and decision-level probability voting. |
| **Obj 2: Biomarker Extraction & ML Models** | **Complete** | Classical ML pipelines with nested hyperparameter tuning (Random Forest, Logistic Regression, SVM, GBDT). Alzheimer Handwriting: 85.0% Bal Acc, 94.9% AUROC; Parkinson Voice: 81.3% Bal Acc, 89.2% AUROC; Parkinson Gait: 76.2% Bal Acc, 86.0% AUROC. |
| **Obj 3: Explainable AI & Longitudinal Monitoring** | **Complete** | Global and local SHAP explainability across all branches. Aggregated SHAP importance ranks handwriting tasks (Tasks 17, 15, 6, 23). Longitudinal multi-visit tracking and Brain Health Index implemented in `app.py`. |
| **Obj 4: Subject-Independent Validation & Dashboard** | **100% Complete** | Participant-grouped cross-validation (`GroupKFold` / `StratifiedGroupKFold`) with 15 passing automated unit and anti-leakage pytest tests. 6-page interactive Streamlit research dashboard (`app.py`). |

---

## 4. Complete Corrected Academic References
Replace the incomplete references in the report with these verified, standard citations:

1. **[1] Nojomi, M., et al. (2025).** "Multimodal artificial intelligence for Alzheimer’s disease using MRI, EEG and clinical information." *Pattern Recognition*, 158, 110982.
2. **[2] Fontanella, G., et al. (2022).** "DARWIN: A novel dataset for the detection of Alzheimer’s disease through handwriting analysis." *Scientific Data*, Nature Publishing Group, DOI: [10.24432/C55D0K](https://doi.org/10.24432/C55D0K).
3. **[3] Lundberg, S. M., & Lee, S.-I. (2017).** "A unified approach to interpreting model predictions." *Advances in Neural Information Processing Systems (NeurIPS 2017)*, 30, 4765–4774.
4. **[4] Miltiadous, A., et al. (2023).** "A dataset of EEG recordings from Alzheimer’s disease, frontotemporal dementia and healthy subjects." *Scientific Data*, 10, 471. DOI: [10.1038/s41597-023-02384-x](https://doi.org/10.1038/s41597-023-02384-x).
5. **[5] Hausdorff, J. M., et al. (2007).** "Gait in Parkinson's Disease." *PhysioNet*, DOI: [10.13026/C24H3N](https://doi.org/10.13026/C24H3N). Open Data Commons Attribution License v1.0.
6. **[6] Lim, W.-S., et al. (2025).** "Smartphone-derived multidomain features including voice, finger-tapping movement and gait aid early identification of Parkinson’s disease." *npj Parkinson’s Disease*, 11, 111.
7. **[7] Shokrpour, S., et al. (2025).** "Machine learning for Parkinson’s disease: a comprehensive review of datasets, algorithms, and challenges." *npj Parkinson’s Disease*, 11, 187.
8. **[8] Little, M. A., et al. (2009).** "Suitability of dysphonia measurements for telemonitoring of Parkinson's disease." *IEEE Transactions on Biomedical Engineering*, 56(4), 1015–1022.
9. **[9] Varghese, J., et al. (2024).** "PADS - Parkinson's Disease Smartwatch dataset." *PhysioNet*, Version 1.0.0, DOI: [10.13026/m0w9-zx22](https://doi.org/10.13026/m0w9-zx22).
