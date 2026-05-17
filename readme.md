# ATRX Mutation Prediction in Glioblastoma — ADC + ASL Radiomics

## Overview
This repository contains the full machine learning pipeline for predicting ATRX mutation status (Intact vs Loss) in glioblastoma using radiomic features extracted from ADC (apparent diffusion coefficient) and ASL (arterial spin labelling) MRI sequences.

This is an independent study evaluating the standalone predictive value of the tumour physiological microenvironment for non-invasive ATRX genotyping.

## Dataset
- **Source:** UCSD-PTGBM, The Cancer Imaging Archive (TCIA)
- **Cohort:** 106 glioblastoma patients
- **ATRX Intact:** 87 patients
- **ATRX Loss:** 19 patients
- **Sequences used:** ADC, ASL

## Pipeline Overview

| Script | Description |
|---|---|
| `01_train_model2_final.py` | Main training script — joint ADC+ASL feature matrix, ablation (separate sequences), and ensemble strategies |
| `02_feature_analysis_model2.py` | Feature importance analysis — ADC vs ASL contribution, stability across approaches |
| `03_full_metrics_model2.py` | Full performance metrics with 1000-iteration bootstrap CIs, DeLong tests, ROC, PR, calibration, and DCA figures |
| `04_shap_model2.py` | SHAP explainability analysis — beeswarm, bar plot, and waterfall figures |

## Key Results

| Model | AUC | Sensitivity | Specificity | NPV |
|---|---|---|---|---|
| Joint ADC+ASL | 0.717 (0.582–0.838) | 0.684 | 0.782 | 0.919 |

## Methodology Summary
- **Feature extraction:** PyRadiomics
- **Correlation filtering:** Six thresholds evaluated (0.85–0.99)
- **Feature selection:** SelectKBest with ANOVA F-statistic and mutual information
- **Class imbalance:** SMOTE applied within training folds only
- **Cross-validation:** Stratified 2-fold
- **Classifiers:** GradientBoost, LightGBM, LogisticRegression, RandomForest, SVM, KNN
- **Primary model:** LightGBM, mutual information scoring, k=20, threshold=0.90
- **Explainability:** SHAP TreeExplainer

## Requirements
See `requirements.txt` for all dependencies.

## How to Run

1. Clone the repository
2. Install dependencies
```bash
pip install -r requirements.txt
```
3. Update the `CSV_PATH` and `OUTPUT_DIR` variables at the top of each script to match your local file paths
4. Run scripts in order 

## Notes
- Age and sex were excluded from all modelling
- SMOTE is applied inside training folds only — never on test folds
- All feature selection is performed inside each CV fold to prevent data leakage
- Script 01 must be run before 02, 03, and 04 as downstream scripts load the saved probability files

## License
This project is for research purposes only and is not intended for clinical use.