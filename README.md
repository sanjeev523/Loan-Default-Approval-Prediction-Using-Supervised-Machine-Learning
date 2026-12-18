# Loan Default / Approval Prediction Using Supervised Machine Learning

**Student:** Sanjeev Gowda S  
**USN:** 1JB24AI042  
**Course:** Machine Learning (23AII503) — Capstone Project (2026–27)  
**Department:** Artificial Intelligence and Machine Learning, SJB Institute of Technology (SJBIT), Bengaluru  

## Project Overview
This project implements a leak-free supervised Machine Learning pipeline for binary loan approval / default risk prediction using the **Loan Prediction Dataset** (614 applicant records, 12 input attributes). Missing values across seven attributes are imputed strictly using training-set mode/median statistics after a stratified 80/20 split, followed by log transformations (`TotalIncome_Log`, `LoanAmount_Log`), repayment-burden feature engineering (`EMI_Approx`, `Income_to_Loan`), one-hot encoding, and feature standardization.

Six supervised classification algorithms from the course syllabus are benchmarked on the exact same held-out test set (`n = 123`):
- Logistic Regression
- Decision Tree Classifier (`gini`, `max_depth=4`, `min_samples_leaf=8`)
- K-Nearest Neighbors (`k = 21`, uniform)
- Weighted KNN (`k = 21`, inverse distance)
- Gaussian Naïve Bayes
- Artificial Neural Network (`MLPClassifier`, hidden layers `(32, 16)`, ReLU, early stopping)

## Model Comparison Results (Held-Out Test Set, n = 123)

| Classifier | Test Accuracy | Precision | Recall | F1-score | ROC-AUC | 5-Fold CV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 8618.00% | 0.8400 | 0.9882 | 0.9081 | 0.8607 | 7881.00% |
| Decision Tree | 8699.00% | 0.8876 | 0.9294 | 0.9080 | 0.8450 | 7860.00% |
| KNN (k=21) | 8130.00% | 0.7925 | 0.9882 | 0.8796 | 0.7858 | 7739.00% |
| Weighted KNN (k=21) | 8293.00% | 0.8137 | 0.9765 | 0.8877 | 0.7783 | 7840.00% |
| Gaussian Naive Bayes | 8455.00% | 0.8300 | 0.9765 | 0.8973 | 0.7882 | 7718.00% |
| ANN (MLP) | 8130.00% | 0.8100 | 0.9529 | 0.8757 | 0.7554 | 7759.00% |

## Repository Structure
```text
.
├── data/
│   └── loan_data.csv               # Loan Prediction dataset (614 rows, 13 columns)
├── figures/                        # 16 generated EDA, heatmap, ROC, and confusion matrix plots
├── results/
│   └── metrics_summary.json        # Saved evaluation metrics and sample applicant prediction
├── loan_prediction.py              # Complete runnable Python training & visualization script
├── loan_prediction.ipynb           # Jupyter Notebook version of the pipeline
├── requirements.txt                # Python package dependencies
├── .gitignore
└── README.md
```

## How to Run Locally
```bash
pip install -r requirements.txt
python loan_prediction.py
```
This reproduces all 16 plots inside `figures/` and writes the evaluation metrics to `results/metrics_summary.json`.
