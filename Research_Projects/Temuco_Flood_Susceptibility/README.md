# Flood Susceptibility Mapping in Temuco, Chile

Python scripts for flood susceptibility mapping in Temuco, Araucanía Region, Chile, using Sentinel-1 and Sentinel-2 satellite-derived flood evidence (2018–2026), 15 flood-conditioning factors, and four modelling approaches: Random Forest (RF), XGBoost, 1D Convolutional Neural Network (CNN), and Frequency Ratio (FR).

Model interpretation includes SHAP analysis. Spatial comparisons include SENAPRED critical points and the JRC river flood hazard map.

**Project status:** Manuscript in preparation.

The code is shared for research transparency. Input datasets are not included.

## 1. Research Workflow

| Folder | Main scripts | Description |
|---|---|---|
| `01_data_preparation` | SENAPRED download and audit; Table 3 / Figure 5; Figure 8 | Flood inventory preparation, validation-point assessment, and conditioning-factor association analysis |
| `02_modelling` | Table 5 | Random Forest and XGBoost hyperparameter optimization using spatial GroupKFold cross-validation |
| `03_evaluation` | Figure 9; robustness analyses | Model evaluation, ROC-AUC analysis, block-bootstrap confidence intervals, and ablation experiments |
| `04_maps_and_figures` | Figures 11, 13, 14 | Flood susceptibility maps, local case
