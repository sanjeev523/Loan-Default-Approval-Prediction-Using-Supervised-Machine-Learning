"""
Loan Default / Approval Prediction Using Supervised Machine Learning
Author : Sanjeev Gowda S (USN: 1JB24AI042)
Course : Machine Learning (23AII503) - Dept. of AI&ML, SJBIT (2026-27)

Run:
    pip install -r requirements.txt
    python loan_prediction.py
"""

import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)

DATA_PATH = "data/loan_data.csv"
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 220,
})
PRIMARY = "#1e3a5f"
TEAL = "#0f766e"
AMBER = "#d97706"
CORAL = "#c2410c"
SLATE = "#64748b"

# 1. Load & Audit
df_raw = pd.read_csv(DATA_PATH)
n_rows, n_cols = df_raw.shape
dup_count = int(df_raw.duplicated().sum())
missing_counts = {col: int(df_raw[col].isnull().sum()) for col in df_raw.columns if df_raw[col].isnull().sum() > 0}
missing_pcts = {col: round(100.0 * v / n_rows, 2) for col, v in missing_counts.items()}

# Encode target: Approved (Y) = 1, Rejected / Default Risk (N) = 0
y = (df_raw["Loan_Status"] == "Y").astype(int)
outcome_counts = {"0": int((y == 0).sum()), "1": int((y == 1).sum())}

# Drop ID column
X_raw = df_raw.drop(columns=["Loan_ID", "Loan_Status"]).copy()

# 2. Stratified 80/20 Split BEFORE imputation to prevent data leakage
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.20, stratify=y, random_state=42
)

cat_cols = ["Gender", "Married", "Dependents", "Education", "Self_Employed", "Property_Area"]
mode_impute_cols = ["Gender", "Married", "Dependents", "Self_Employed", "Credit_History", "Loan_Amount_Term"]
median_impute_cols = ["LoanAmount"]

X_train_clean = X_train_raw.copy()
X_test_clean = X_test_raw.copy()
imputation_values = {}

for col in mode_impute_cols:
    mode_val = X_train_clean[col].mode()[0]
    imputation_values[col] = str(int(mode_val)) if isinstance(mode_val, (int, float, np.integer, np.floating)) and float(mode_val).is_integer() else str(mode_val)
    X_train_clean[col] = X_train_clean[col].fillna(mode_val)
    X_test_clean[col] = X_test_clean[col].fillna(mode_val)

for col in median_impute_cols:
    med_val = float(X_train_clean[col].median())
    imputation_values[col] = f"{med_val:.1f}"
    X_train_clean[col] = X_train_clean[col].fillna(med_val)
    X_test_clean[col] = X_test_clean[col].fillna(med_val)

# Cleaned copy strictly for EDA visualizations
df_viz = df_raw.drop(columns=["Loan_ID"]).copy()
df_viz["Target"] = y
for col in mode_impute_cols:
    df_viz[col] = df_viz[col].fillna(df_viz[col].mode()[0])
for col in median_impute_cols:
    df_viz[col] = df_viz[col].fillna(df_viz[col].median())

# 3. Feature Engineering
def engineer_and_encode(df_in):
    d = df_in.copy()
    d["TotalIncome"] = d["ApplicantIncome"] + d["CoapplicantIncome"]
    d["TotalIncome_Log"] = np.log1p(d["TotalIncome"])
    d["LoanAmount_Log"] = np.log1p(d["LoanAmount"])
    d["EMI_Approx"] = (d["LoanAmount"] * 1000.0) / d["Loan_Amount_Term"]
    d["Income_to_Loan"] = d["TotalIncome"] / (d["LoanAmount"] * 1000.0 + 1.0)
    # Replace '3+' in Dependents with numeric ordinal 3
    d["Dependents_Num"] = d["Dependents"].replace("3+", "3").astype(int)
    # Binary encodings
    d["Gender_Male"] = (d["Gender"] == "Male").astype(int)
    d["Married_Yes"] = (d["Married"] == "Yes").astype(int)
    d["Education_Grad"] = (d["Education"] == "Graduate").astype(int)
    d["Self_Employed_Yes"] = (d["Self_Employed"] == "Yes").astype(int)
    d["Area_Semiurban"] = (d["Property_Area"] == "Semiurban").astype(int)
    d["Area_Urban"] = (d["Property_Area"] == "Urban").astype(int)
    keep = [
        "Credit_History", "TotalIncome_Log", "LoanAmount_Log",
        "Loan_Amount_Term", "EMI_Approx", "Income_to_Loan",
        "Dependents_Num", "Gender_Male", "Married_Yes",
        "Education_Grad", "Self_Employed_Yes", "Area_Semiurban", "Area_Urban"
    ]
    return d[keep]

X_train_fe = engineer_and_encode(X_train_clean)
X_test_fe = engineer_and_encode(X_test_clean)
eng_feature_cols = list(X_train_fe.columns)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_fe)
X_test_scaled = scaler.transform(X_test_fe)

# 4. Figure 1: Class Distribution & Missing Values
fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.0), constrained_layout=True)
labels_cls = ["Rejected (0)", "Approved (1)"]
counts_cls = [outcome_counts["0"], outcome_counts["1"]]
bars = axes[0].bar(labels_cls, counts_cls, color=[CORAL, PRIMARY], width=0.52)
axes[0].set_title("Loan Status Distribution (n=614)")
axes[0].set_ylabel("Number of Applicants")
axes[0].set_ylim(0, max(counts_cls) * 1.2)
for b, c in zip(bars, counts_cls):
    pct = 100.0 * c / n_rows
    axes[0].text(b.get_x() + b.get_width()/2, c + 8, f"{c}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=9, fontweight="bold")
axes[0].grid(axis="y", alpha=0.25)
axes[0].spines[["top", "right"]].set_visible(False)

m_items = sorted(missing_counts.items(), key=lambda kv: kv[1])
m_names = [k for k, _ in m_items]
m_vals = [v for _, v in m_items]
bars2 = axes[1].barh(m_names, m_vals, color=TEAL)
axes[1].set_title("Missing Values per Attribute")
axes[1].set_xlabel("Missing Record Count")
axes[1].set_xlim(0, max(m_vals) * 1.32)
for b, v, col in zip(bars2, m_vals, m_names):
    axes[1].text(v + 1, b.get_y() + b.get_height()/2, f"{v} ({missing_pcts[col]:.1f}%)", va="center", fontsize=8.3)
axes[1].grid(axis="x", alpha=0.25)
axes[1].spines[["top", "right"]].set_visible(False)
plt.savefig(f"{FIG_DIR}/fig1_class_and_missing.png", bbox_inches="tight")
plt.close()

# 5. Figure 2: Approval Rate by Credit History & Property Area
fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.0), constrained_layout=True)
ch_rate = df_viz.groupby("Credit_History")["Target"].mean() * 100
ch_labels = ["No History (0.0)", "Good History (1.0)"]
b1 = axes[0].bar(ch_labels, [ch_rate[0.0], ch_rate[1.0]], color=[CORAL, TEAL], width=0.52)
axes[0].set_title("Approval Rate by Credit History")
axes[0].set_ylabel("Approval Rate (%)")
axes[0].set_ylim(0, 100)
for b in b1:
    h = b.get_height()
    axes[0].text(b.get_x() + b.get_width()/2, h + 2.5, f"{h:.1f}%", ha="center", fontweight="bold", fontsize=9)
axes[0].grid(axis="y", alpha=0.25)
axes[0].spines[["top", "right"]].set_visible(False)

pa_order = ["Rural", "Semiurban", "Urban"]
pa_rate = df_viz.groupby("Property_Area")["Target"].mean().reindex(pa_order) * 100
b2 = axes[1].bar(pa_order, pa_rate.values, color=[SLATE, PRIMARY, AMBER], width=0.55)
axes[1].set_title("Approval Rate by Property Area")
axes[1].set_ylabel("Approval Rate (%)")
axes[1].set_ylim(0, 100)
for b in b2:
    h = b.get_height()
    axes[1].text(b.get_x() + b.get_width()/2, h + 2.5, f"{h:.1f}%", ha="center", fontweight="bold", fontsize=9)
axes[1].grid(axis="y", alpha=0.25)
axes[1].spines[["top", "right"]].set_visible(False)
plt.savefig(f"{FIG_DIR}/fig2_eda_categorical.png", bbox_inches="tight")
plt.close()

# 6. Figure 3: Raw vs Log-Transformed Income & Loan Amount
df_viz["TotalIncome"] = df_viz["ApplicantIncome"] + df_viz["CoapplicantIncome"]
df_viz["TotalIncome_Log"] = np.log1p(df_viz["TotalIncome"])
df_viz["LoanAmount_Log"] = np.log1p(df_viz["LoanAmount"])

fig, axes = plt.subplots(2, 2, figsize=(6.9, 4.4), constrained_layout=True)
axes[0, 0].hist(df_viz["TotalIncome"], bins=30, color=PRIMARY, alpha=0.8)
axes[0, 0].set_title("Raw Total Income (Right-Skewed)")
axes[0, 0].set_xlabel("Total Income (USD/month)")
axes[0, 0].set_ylabel("Applicants")

axes[0, 1].hist(df_viz["TotalIncome_Log"], bins=26, color=TEAL, alpha=0.8)
axes[0, 1].set_title("Log-Transformed Total Income")
axes[0, 1].set_xlabel("log(1 + TotalIncome)")
axes[0, 1].set_ylabel("Applicants")

axes[1, 0].hist(df_viz["LoanAmount"], bins=30, color=AMBER, alpha=0.85)
axes[1, 0].set_title("Raw Loan Amount (Thousands)")
axes[1, 0].set_xlabel("Loan Amount (in $1,000s)")
axes[1, 0].set_ylabel("Applicants")

axes[1, 1].hist(df_viz["LoanAmount_Log"], bins=26, color=CORAL, alpha=0.8)
axes[1, 1].set_title("Log-Transformed Loan Amount")
axes[1, 1].set_xlabel("log(1 + LoanAmount)")
axes[1, 1].set_ylabel("Applicants")

for ax in axes.flat:
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
plt.savefig(f"{FIG_DIR}/fig3_income_distributions.png", bbox_inches="tight")
plt.close()

# 7. Figure 4: Correlation Heatmap (Key Engineered Features + Target)
df_corr_src = engineer_and_encode(df_viz.drop(columns=["Loan_Status", "Target", "TotalIncome", "TotalIncome_Log", "LoanAmount_Log"]))
df_corr_src["Loan_Status"] = y
key_corr_cols = ["Credit_History", "TotalIncome_Log", "LoanAmount_Log", "EMI_Approx", "Income_to_Loan",
                 "Married_Yes", "Education_Grad", "Area_Semiurban", "Loan_Status"]
short_lbl = ["CreditHist", "Inc_Log", "Loan_Log", "EMI", "Inc/Loan", "Married", "Grad", "Semiurb", "Status"]
fig, ax = plt.subplots(figsize=(6.8, 4.7), constrained_layout=True)
sns.heatmap(
    df_corr_src[key_corr_cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-0.5, vmax=1.0,
    xticklabels=short_lbl, yticklabels=short_lbl, linewidths=0.5, cbar_kws={"shrink": 0.85},
    annot_kws={"size": 8.5}, ax=ax
)
ax.set_title("Correlation Matrix of Key Engineered Features & Loan Status")
plt.savefig(f"{FIG_DIR}/fig4_correlation_heatmap.png", bbox_inches="tight")
plt.close()

# Helpers for heatmaps & confusion matrices
def save_cls_heatmap(y_true, y_pred, title, fname):
    rep = classification_report(y_true, y_pred, target_names=["Rejected", "Approved"], output_dict=True)
    acc = accuracy_score(y_true, y_pred) * 100
    rows = ["Rejected", "Approved"]
    data = np.array([[rep[r]["precision"], rep[r]["recall"], rep[r]["f1-score"]] for r in rows])
    ylabels = [f"{r} (n={int(rep[r]['support'])})" for r in rows]
    fig, ax = plt.subplots(figsize=(6.2, 2.3), constrained_layout=True)
    sns.heatmap(
        data, annot=True, fmt=".2f", cmap="Blues", vmin=0.35, vmax=1.0,
        xticklabels=["Precision", "Recall", "F1-score"], yticklabels=ylabels,
        cbar_kws={"label": "Score"}, linewidths=1.2, linecolor="white",
        annot_kws={"size": 11, "weight": "bold"}, ax=ax
    )
    ax.set_title(f"{title} — Test Accuracy: {acc:.2f}%")
    plt.savefig(f"{FIG_DIR}/{fname}", bbox_inches="tight")
    plt.close()
    return rep

def save_cm(y_true, y_pred, title, fname):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.8, 3.2), constrained_layout=True)
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=True,
        xticklabels=["Predicted Rejected", "Predicted Approved"],
        yticklabels=["Actual Rejected", "Actual Approved"],
        annot_kws={"size": 13, "weight": "bold"}, linewidths=1, linecolor="white", ax=ax
    )
    ax.set_title(title)
    plt.savefig(f"{FIG_DIR}/{fname}", bbox_inches="tight")
    plt.close()
    return cm.tolist()

# 8. Tune KNN k (1..21 odd)
k_range = list(range(1, 22, 2))
uniform_accs, weighted_accs = [], []
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for k in k_range:
    m_u = KNeighborsClassifier(n_neighbors=k, weights="uniform")
    m_w = KNeighborsClassifier(n_neighbors=k, weights="distance")
    uniform_accs.append(float(cross_val_score(m_u, X_train_scaled, y_train, cv=cv, scoring="accuracy").mean()))
    weighted_accs.append(float(cross_val_score(m_w, X_train_scaled, y_train, cv=cv, scoring="accuracy").mean()))

best_k_u = k_range[int(np.argmax(uniform_accs))]
best_k_w = k_range[int(np.argmax(weighted_accs))]
k_selected = best_k_w

fig, ax = plt.subplots(figsize=(6.8, 3.2), constrained_layout=True)
ax.plot(k_range, [a*100 for a in uniform_accs], marker="o", color=PRIMARY, label="Uniform KNN", linewidth=2)
ax.plot(k_range, [a*100 for a in weighted_accs], marker="s", color=AMBER, label="Weighted KNN (distance)", linewidth=2)
ax.axvline(k_selected, color=TEAL, linestyle="--", alpha=0.85, label=f"Selected k = {k_selected}")
ax.set_title("5-Fold CV Accuracy vs. Number of Neighbors (k)")
ax.set_xlabel("Number of Neighbors (k)")
ax.set_ylabel("Mean CV Accuracy (%)")
ax.set_xticks(k_range)
ax.legend(frameon=True, fontsize=9)
ax.grid(alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
plt.savefig(f"{FIG_DIR}/fig5_knn_k_tuning.png", bbox_inches="tight")
plt.close()

# 9. Train & Evaluate all 6 syllabus models
models = [
    ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42), True),
    ("Decision Tree", DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=8, random_state=42), False),
    (f"KNN (k={k_selected})", KNeighborsClassifier(n_neighbors=k_selected, weights="uniform"), True),
    (f"Weighted KNN (k={k_selected})", KNeighborsClassifier(n_neighbors=k_selected, weights="distance"), True),
    ("Gaussian Naive Bayes", GaussianNB(), True),
    ("ANN (MLP)", MLPClassifier(hidden_layer_sizes=(32, 16), activation="relu", max_iter=1000, random_state=42, early_stopping=True, n_iter_no_change=25), True),
]

results = {}
roc_data = {}

for name, clf, use_scaled in models:
    Xtr = X_train_scaled if use_scaled else X_train_fe.values
    Xte = X_test_scaled if use_scaled else X_test_fe.values
    clf.fit(Xtr, y_train)
    y_pred = clf.predict(Xte)
    y_prob = clf.predict_proba(Xte)[:, 1]
    cv_scores = cross_val_score(clf, Xtr, y_train, cv=cv, scoring="accuracy")
    cm = confusion_matrix(y_test, y_pred)
    rep = classification_report(y_test, y_pred, target_names=["Rejected", "Approved"], output_dict=True)
    auc = float(roc_auc_score(y_test, y_prob))
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_data[name] = (fpr, tpr, auc)

    results[name] = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)) * 100, 2),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1": round(float(f1_score(y_test, y_pred)), 4),
        "rej_precision": round(float(rep["Rejected"]["precision"]), 4),
        "rej_recall": round(float(rep["Rejected"]["recall"]), 4),
        "macro_f1": round(float(rep["macro avg"]["f1-score"]), 4),
        "roc_auc": round(auc, 4),
        "cv_mean": round(float(cv_scores.mean()) * 100, 2),
        "cv_std": round(float(cv_scores.std()) * 100, 2),
        "cm": cm.tolist(),
        "report": rep,
        "correct": int((y_pred == y_test).sum()),
        "incorrect": int((y_pred != y_test).sum()),
    }

# Save per-model plots
save_cls_heatmap(y_test, models[0][1].predict(X_test_scaled), "Logistic Regression", "fig6_logreg_heatmap.png")
save_cm(y_test, models[1][1].predict(X_test_fe.values), "Decision Tree Confusion Matrix", "fig7_dt_cm.png")
save_cls_heatmap(y_test, models[1][1].predict(X_test_fe.values), "Decision Tree", "fig8_dt_heatmap.png")
save_cls_heatmap(y_test, models[3][1].predict(X_test_scaled), f"Weighted KNN (k={k_selected})", "fig9_wknn_heatmap.png")
save_cls_heatmap(y_test, models[4][1].predict(X_test_scaled), "Gaussian Naive Bayes", "fig10_nb_heatmap.png")

ann_model = models[5][1]
fig, ax = plt.subplots(figsize=(6.4, 2.8), constrained_layout=True)
ax.plot(ann_model.loss_curve_, color=PRIMARY, linewidth=2)
ax.set_title("ANN (MLPClassifier) Training Loss Curve")
ax.set_xlabel("Training Epoch")
ax.set_ylabel("Cross-Entropy Loss")
ax.grid(alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
plt.savefig(f"{FIG_DIR}/fig11_ann_loss.png", bbox_inches="tight")
plt.close()
save_cls_heatmap(y_test, ann_model.predict(X_test_scaled), "ANN (MLPClassifier)", "fig12_ann_heatmap.png")

# Decision Tree feature importance (top non-zero + rest)
dt_model = models[1][1]
fi = pd.Series(dt_model.feature_importances_, index=eng_feature_cols).sort_values(ascending=True)
fi_top = fi[fi > 0] if (fi > 0).sum() >= 5 else fi.tail(8)
fig, ax = plt.subplots(figsize=(6.6, 3.2), constrained_layout=True)
bars = ax.barh(fi_top.index, fi_top.values, color=TEAL)
ax.set_title("Decision Tree Feature Importance (Gini Reduction)")
ax.set_xlabel("Relative Importance")
for b, v in zip(bars, fi_top.values):
    ax.text(v + 0.01, b.get_y() + b.get_height()/2, f"{v:.3f}", va="center", fontsize=8.5)
ax.set_xlim(0, max(fi_top.values) * 1.18)
ax.grid(axis="x", alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
plt.savefig(f"{FIG_DIR}/fig13_feature_importance.png", bbox_inches="tight")
plt.close()

# ROC Curves
fig, ax = plt.subplots(figsize=(6.8, 3.9), constrained_layout=True)
palette = [PRIMARY, TEAL, "#6366f1", AMBER, CORAL, "#0ea5e9"]
for (name, (fpr, tpr, auc)), col in zip(roc_data.items(), palette):
    ax.plot(fpr, tpr, color=col, linewidth=1.9, label=f"{name} (AUC = {auc:.3f})")
ax.plot([0, 1], [0, 1], "k--", alpha=0.45, linewidth=1.2, label="Random Chance (AUC = 0.500)")
ax.set_title("ROC Curves Comparison Across All Six Classifiers")
ax.set_xlabel("False Positive Rate (1 - Specificity)")
ax.set_ylabel("True Positive Rate (Sensitivity / Recall)")
ax.legend(loc="lower right", fontsize=8.5, frameon=True)
ax.grid(alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
plt.savefig(f"{FIG_DIR}/fig14_roc_curves.png", bbox_inches="tight")
plt.close()

# Overall Comparison Bar Chart
names_short = ["LogReg", "Decision\nTree", f"KNN\n(k={k_selected})", f"Weighted\nKNN", "Gaussian\nNB", "ANN\n(MLP)"]
model_keys = [m[0] for m in models]
accs = [results[k]["accuracy"] for k in model_keys]
f1s = [results[k]["f1"] * 100 for k in model_keys]
aucs = [results[k]["roc_auc"] * 100 for k in model_keys]

x = np.arange(len(names_short))
w = 0.25
fig, ax = plt.subplots(figsize=(6.9, 3.5), constrained_layout=True)
b1 = ax.bar(x - w, accs, w, label="Accuracy (%)", color=PRIMARY)
b2 = ax.bar(x, f1s, w, label="Approval F1 (×100)", color=TEAL)
b3 = ax.bar(x + w, aucs, w, label="ROC-AUC (×100)", color=AMBER)
ax.set_title("Comparative Model Performance on Held-Out Test Set (n=123)")
ax.set_ylabel("Score (%)")
ax.set_xticks(x)
ax.set_xticklabels(names_short, fontsize=8.8)
ax.set_ylim(55, 102)
ax.legend(loc="upper right", fontsize=8.5, ncol=3, frameon=True)
for bars in [b1, b2, b3]:
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width()/2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=6.8)
ax.grid(axis="y", alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
plt.savefig(f"{FIG_DIR}/fig15_model_comparison.png", bbox_inches="tight")
plt.close()

# Best model selection (highest test accuracy, then ROC-AUC, then CV)
best_name = max(results.keys(), key=lambda k: (results[k]["accuracy"], results[k]["roc_auc"], results[k]["cv_mean"]))
best_idx = model_keys.index(best_name)
best_clf, best_scaled = models[best_idx][1], models[best_idx][2]
save_cm(
    y_test,
    best_clf.predict(X_test_scaled if best_scaled else X_test_fe.values),
    f"Best Model ({best_name}) Confusion Matrix",
    "fig16_best_cm.png"
)

# Sample Applicant Prediction Demo
sample_app = pd.DataFrame([{
    "Gender": "Male",
    "Married": "Yes",
    "Dependents": "1",
    "Education": "Graduate",
    "Self_Employed": "No",
    "ApplicantIncome": 6200,
    "CoapplicantIncome": 1800,
    "LoanAmount": 145.0,
    "Loan_Amount_Term": 360.0,
    "Credit_History": 1.0,
    "Property_Area": "Semiurban"
}])
sample_fe = engineer_and_encode(sample_app)
sample_in = scaler.transform(sample_fe) if best_scaled else sample_fe.values
sample_pred = int(best_clf.predict(sample_in)[0])
sample_prob = round(float(best_clf.predict_proba(sample_in)[0][1]) * 100, 2)

lr_model = models[0][1]
lr_coefs = {col: round(float(c), 4) for col, c in zip(eng_feature_cols, lr_model.coef_[0])}

summary = {
    "dataset": {
        "rows": n_rows,
        "cols": n_cols,
        "duplicates": dup_count,
        "outcome_counts": outcome_counts,
        "missing_counts": missing_counts,
        "missing_pcts": missing_pcts,
        "imputation_values": imputation_values,
        "train_size": int(len(X_train_raw)),
        "test_size": int(len(X_test_raw)),
        "train_pos": int(y_train.sum()),
        "train_neg": int((y_train == 0).sum()),
        "test_pos": int(y_test.sum()),
        "test_neg": int((y_test == 0).sum()),
        "credit_hist_rates": {"0.0": round(float(ch_rate[0.0]), 2), "1.0": round(float(ch_rate[1.0]), 2)},
        "area_rates": {k: round(float(pa_rate[k]), 2) for k in pa_order},
    },
    "k_tuning": {
        "k_range": k_range,
        "uniform_accs": [round(a*100, 2) for a in uniform_accs],
        "weighted_accs": [round(a*100, 2) for a in weighted_accs],
        "best_k_uniform": best_k_u,
        "best_k_weighted": best_k_w,
        "k_selected": k_selected,
    },
    "models": results,
    "best_model": best_name,
    "lr_coefs": lr_coefs,
    "lr_intercept": round(float(lr_model.intercept_[0]), 4),
    "dt_feature_importance": {k: round(float(v), 4) for k, v in fi.items()},
    "ann_epochs": int(ann_model.n_iter_),
    "ann_final_loss": round(float(ann_model.loss_curve_[-1]), 4),
    "sample_applicant": sample_app.iloc[0].to_dict(),
    "sample_prediction": sample_pred,
    "sample_prob_pct": sample_prob,
    "sample_total_income": 8000,
    "sample_emi_approx": round((145.0 * 1000.0) / 360.0, 2),
}

with open("results/metrics_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("=== LOAN PREDICTION SUMMARY ===")
for name, r in results.items():
    print(f"{name:22s} | Acc: {r['accuracy']:5.2f}% | Prec: {r['precision']:.4f} | Rec: {r['recall']:.4f} | F1: {r['f1']:.4f} | AUC: {r['roc_auc']:.4f} | CV: {r['cv_mean']:.2f}%±{r['cv_std']:.2f}%")
print("BEST MODEL:", best_name)
print(f"Sample applicant pred={sample_pred}, prob={sample_prob}%")
print(f"ANN epochs={ann_model.n_iter_}, final_loss={ann_model.loss_curve_[-1]:.4f}")
print("DT Feature Importances:", {k: round(float(v), 4) for k, v in fi.items() if v > 0})
