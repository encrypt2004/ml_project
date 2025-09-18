# pima_pipeline.py
# Complete pipeline for Pima Indians Diabetes dataset (from Plotly raw CSV URL)
# Requires: scikit-learn, pandas, numpy, matplotlib, seaborn

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve, auc,
                             classification_report)
import joblib
import os

# 1) Load dataset (from URL)
URL = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
df = pd.read_csv(URL)

print("Dataset shape:", df.shape)
print(df.head())

# 2) Quick EDA
print("\nMissing values per column:")
print(df.isnull().sum())
print("\nBasic statistics:")
print(df.describe().T)

# The Pima dataset encodes some missing values as zeros in certain columns.
zero_as_missing_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
for c in zero_as_missing_cols:
    n_zero = (df[c] == 0).sum()
    print(f"{c}: zeros = {n_zero}")

# 3) Visualizations - (run in a notebook for inline display)
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation heatmap")
plt.tight_layout()
plt.show()

# Distribution plots for selected columns
cols = ["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DiabetesPedigreeFunction","Age"]
plt.figure(figsize=(14,10))
for i, col in enumerate(cols, 1):
    plt.subplot(3,3,i)
    sns.histplot(df[col].replace(0, np.nan).dropna(), kde=False, bins=25)
    plt.title(col)
plt.tight_layout()
plt.show()

# 4) Preprocessing
X = df.drop(columns=["Outcome"])
y = df["Outcome"].astype(int)

# Replace zeros with np.nan for specific columns where zero is invalid, then impute
X_clean = X.copy()
for c in zero_as_missing_cols:
    X_clean[c] = X_clean[c].replace(0, np.nan)

imputer = SimpleImputer(strategy="median")
X_imputed = pd.DataFrame(imputer.fit_transform(X_clean), columns=X_clean.columns)

scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X_imputed), columns=X_imputed.columns)

# 5) Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# 6) Models
models = {
    "LogisticRegression": LogisticRegression(max_iter=2000),
    "KNN": KNeighborsClassifier(),
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(random_state=42),
    "SVC": SVC(probability=True, random_state=42)
}

results = {}
probas = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    try:
        y_score = model.predict_proba(X_test)[:,1]
    except:
        # fallback to decision function
        y_score = model.decision_function(X_test)
        y_score = (y_score - y_score.min())/(y_score.max()-y_score.min()+1e-9)
    results[name] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_score)
    }
    probas[name] = (y_pred, y_score, confusion_matrix(y_test, y_pred))

# 7) Results table
results_df = pd.DataFrame(results).T.sort_values("roc_auc", ascending=False)
print("\nModel comparison (sorted by ROC AUC):")
print(results_df)

# Save results
os.makedirs("output", exist_ok=True)
results_df.to_csv("output/model_comparison_results_pima.csv")

# 8) Confusion matrices
import itertools
n = len(models)
plt.figure(figsize=(5*n,4))
for i, name in enumerate(models.keys(), 1):
    plt.subplot(1, n, i)
    cm = probas[name][2]
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title(name)
    plt.xlabel("Predicted"); plt.ylabel("True")
plt.tight_layout()
plt.show()

# 9) ROC curves
plt.figure(figsize=(8,6))
for name in models.keys():
    y_pred, y_score, _ = probas[name]
    fpr, tpr, _ = roc_curve(y_test, y_score)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC={roc_auc:.3f})")
plt.plot([0,1],[0,1], linestyle="--", color="grey")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC curves")
plt.legend(loc="lower right")
plt.grid(True)
plt.show()

# 10) Classification report for best model (by roc_auc)
best_model_name = results_df.index[0]
best_model = models[best_model_name]
y_pred_best = best_model.predict(X_test)
print(f"\nBest model by ROC AUC: {best_model_name}")
print(classification_report(y_test, y_pred_best))

# 11) Persist best model and preprocessing (optional)
joblib.dump({
    "model": best_model,
    "scaler": scaler,
    "imputer": imputer,
    "feature_columns": X.columns.tolist()
}, "output/best_model_pima.joblib")

print("Saved results to ./output/")
