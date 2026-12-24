"""
Retrain all 3 disease models from the CSV/data files.

Replicates the exact training logic from the Colab notebooks, but:
  1. Matches the current sklearn version (avoids version-mismatch corruption)
  2. Does NOT use StandardScaler for any model (the app sends raw values)
  3. Saves every model with probability=True so we can show confidence %

Feature order is preserved exactly as in the original notebooks.
"""

import numpy as np
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn import svm
from sklearn.metrics import accuracy_score

DATA_DIR = "notebooks"
OUT_DIR = "."

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 1. DIABETES  (SVM, linear kernel)
#    Columns: Pregnancies, Glucose, BloodPressure, SkinThickness,
#             Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome
#    Outcome: 0 = Not Diabetic, 1 = Diabetic
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("━" * 60)
print("DIABETES")
print("━" * 60)

df_d = pd.read_csv(f"{DATA_DIR}/dibetes_disease.csv")
print(f"  Dataset shape: {df_d.shape}")
print(f"  Columns: {list(df_d.columns)}")

X_d = df_d.drop(columns="Outcome", axis=1)
Y_d = df_d["Outcome"]

X_train_d, X_test_d, Y_train_d, Y_test_d = train_test_split(
    X_d, Y_d, test_size=0.2, stratify=Y_d, random_state=2
)

# Train SVM — same as notebook but WITHOUT scaler
clf_d = svm.SVC(kernel="linear", probability=True)
clf_d.fit(X_train_d, Y_train_d)

acc_train_d = accuracy_score(Y_train_d, clf_d.predict(X_train_d))
acc_test_d = accuracy_score(Y_test_d, clf_d.predict(X_test_d))
print(f"  Train accuracy: {acc_train_d:.4f}")
print(f"  Test  accuracy: {acc_test_d:.4f}")

# Quick sanity: predict on a known target=0 row
row0 = X_d.iloc[2].values.reshape(1, -1)  # row 2 is Outcome=0 in the CSV
pred0 = clf_d.predict(row0)
print(f"  Sanity check (Outcome=0 row): predicted {pred0[0]}  {'✅' if pred0[0] == 0 else '❌'}")

# Save
pickle.dump(clf_d, open(f"{OUT_DIR}/trained_model.sav", "wb"))
print(f"  Saved → trained_model.sav\n")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 2. HEART DISEASE  (Logistic Regression)
#    Columns: age, sex, cp, trestbps, chol, fbs, restecg,
#             thalach, exang, oldpeak, slope, ca, thal, target
#    target in the CSV: 0 = Heart Disease, 1 = No Heart Disease (reversed from
#    the original UCI data), so it is flipped below to 1 = Heart Disease.
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("━" * 60)
print("HEART DISEASE")
print("━" * 60)

df_h = pd.read_csv(f"{DATA_DIR}/heart_disease_data.csv")
print(f"  Dataset shape: {df_h.shape}")
print(f"  Columns: {list(df_h.columns)}")

X_h = df_h.drop(columns="target", axis=1)
Y_h = 1 - df_h["target"]  # flip so that 1 = Heart Disease

# Stratify on the original column so the train/test rows stay the same as before
X_train_h, X_test_h, Y_train_h, Y_test_h = train_test_split(
    X_h, Y_h, test_size=0.2, stratify=df_h["target"], random_state=2
)

clf_h = LogisticRegression(max_iter=1000)
clf_h.fit(X_train_h, Y_train_h)

acc_train_h = accuracy_score(Y_train_h, clf_h.predict(X_train_h))
acc_test_h = accuracy_score(Y_test_h, clf_h.predict(X_test_h))
print(f"  Train accuracy: {acc_train_h:.4f}")
print(f"  Test  accuracy: {acc_test_h:.4f}")

# Sanity check
row0_h = X_h.iloc[-1].values.reshape(1, -1)
actual_h = Y_h.iloc[-1]
pred_h = clf_h.predict(row0_h)
print(f"  Sanity check (target={actual_h} row): predicted {pred_h[0]}  {'✅' if pred_h[0] == actual_h else '❌'}")

pickle.dump(clf_h, open(f"{OUT_DIR}/trained_model_h.sav", "wb"))
print(f"  Saved → trained_model_h.sav\n")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 3. PARKINSON'S  (SVM, linear kernel)
#    Drops: name, status → 22 features
#    status: 0 = Healthy, 1 = Parkinson's
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("━" * 60)
print("PARKINSON'S")
print("━" * 60)

df_p = pd.read_csv(f"{DATA_DIR}/parkinsons_disease.data")
print(f"  Dataset shape: {df_p.shape}")
print(f"  Columns: {list(df_p.columns)}")

X_p = df_p.drop(columns=["name", "status"], axis=1)
Y_p = df_p["status"]

print(f"  Feature columns ({len(X_p.columns)}): {list(X_p.columns)}")

X_train_p, X_test_p, Y_train_p, Y_test_p = train_test_split(
    X_p, Y_p, test_size=0.2, random_state=2
)

clf_p = svm.SVC(kernel="linear", probability=True)
clf_p.fit(X_train_p, Y_train_p)

acc_train_p = accuracy_score(Y_train_p, clf_p.predict(X_train_p))
acc_test_p = accuracy_score(Y_test_p, clf_p.predict(X_test_p))
print(f"  Train accuracy: {acc_train_p:.4f}")
print(f"  Test  accuracy: {acc_test_p:.4f}")

# Sanity: check a status=0 row
healthy_rows = df_p[df_p["status"] == 0]
if len(healthy_rows) > 0:
    row0_p = healthy_rows.iloc[0].drop(["name", "status"]).values.reshape(1, -1)
    pred_p = clf_p.predict(row0_p)
    print(f"  Sanity check (status=0 row): predicted {pred_p[0]}  {'✅' if pred_p[0] == 0 else '❌'}")

pickle.dump(clf_p, open(f"{OUT_DIR}/trained_model_p.sav", "wb"))
print(f"  Saved → trained_model_p.sav\n")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("=" * 60)
print("ALL MODELS RETRAINED AND SAVED ✅")
print("=" * 60)
