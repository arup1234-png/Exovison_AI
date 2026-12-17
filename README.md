# ExoVision AI

An explainable hybrid artificial intelligence framework
for astronomical exoplanet candidate classification.

## Architecture

- Random Forest baseline
- XGBoost classifier
- Dual-input 1D CNN
- Optimized weighted fusion
- SHAP explainability
- CNN saliency maps
- Bootstrap uncertainty estimation

## Final Test Performance

| Metric | Result |
|---|---:|
| Accuracy | 84.03% |
| Precision | 81.25% |
| Recall | 88.14% |
| F1-score | 0.8455 |
| ROC-AUC | 0.9133 |
| Average Precision | 0.9194 |

## Hybrid Configuration

- XGBoost weight: 30%
- CNN weight: 70%
- Classification threshold: 0.545

## Data Sources

- NASA Exoplanet Archive
- Mikulski Archive for Space Telescopes (MAST)

## Run Locally

pip install -r requirements.txt

streamlit run app.py

## Limitations

This application performs astronomical candidate vetting,
not independent planetary confirmation.

The observed F1 improvement over XGBoost is promising
but is not statistically established.

## Developer

Arupananda Nayak

MSc Data Science

CHRIST (Deemed to be University)