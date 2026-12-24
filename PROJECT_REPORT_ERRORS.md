# MedScan AI — Errors Encountered & Solutions

## Error 1: Diabetes Model Always Predicts "Positive" (Diabetic)

**Problem:** No matter what values the user entered — even healthy values from the dataset with `Outcome = 0` — the diabetes model always returned `1` (Diabetic). The model had only **35% accuracy** on its own training data, which is worse than random guessing.

**Root Cause:** Two issues were found by analyzing the original Colab training notebook (`diabetes_vo.ipynb`):

1. **Missing StandardScaler:** The model was trained on **StandardScaler-transformed data** (mean = 0, std = 1), but only the SVM classifier was saved (`trained_model.sav`). The **scaler was never saved**. When the app sent raw values like `Glucose = 85`, the model expected a scaled value like `-1.12`, so every input looked like an extreme outlier → always predicted positive.

2. **Scikit-learn version mismatch:** The model was saved with sklearn **1.6.1** (on Google Colab) but loaded with sklearn **1.8.0** (locally). SVM models serialized with `pickle` can break across sklearn versions.

**Solution:**
- Retrained the diabetes SVM model locally using the same dataset (`dibetes_disease.csv`) and same parameters (`svm.SVC(kernel='linear')`)
- Saved **both** the trained model (`trained_model.sav`) and the StandardScaler (`diabetes_scaler.sav`)
- Updated `app.py` to load the scaler and transform raw user input before passing it to the model:
```python
if scaler is not None:
    input_row = scaler.transform(np.array(input_row))
prediction = model.predict(input_row)
```

**Result:** Diabetes model accuracy restored to **78.4%** (matching the original Colab training). Healthy inputs now correctly predict "Not Diabetic".

---

## Error 2: Sklearn Version Incompatibility Warning

**Problem:** When loading any `.sav` model file, Python displayed:
```
InconsistentVersionWarning: Trying to unpickle estimator SVC from version 1.6.1
when using version 1.8.0. This might lead to breaking code or invalid results.
```

**Root Cause:** All 3 models were trained and saved on Google Colab (sklearn 1.6.1) but loaded locally with sklearn 1.8.0. `pickle`-based model serialization is not guaranteed to be compatible across sklearn versions.

**Solution:** Retrained all 3 models locally with the current sklearn version (1.8.0) using the same datasets and same algorithms:
- Diabetes: `svm.SVC(kernel='linear')` → 78.4% accuracy
- Heart Disease: `LogisticRegression()` → 84.5% accuracy
- Parkinson's: `svm.SVC(kernel='linear')` → 87.2% accuracy

---

## Error 3: `predict_proba` Not Available

**Problem:** When trying to show confidence percentages, the app crashed with:
```
AttributeError: predict_proba is not available when probability=False
```

**Root Cause:** The original SVM models were trained with `svm.SVC(kernel='linear')`, which defaults to `probability=False`. The `predict_proba()` method only works when `probability=True`.

**Solution:** Retrained the SVM models with `probability=True`:
```python
clf = svm.SVC(kernel='linear', probability=True)
```
This enables confidence scores (e.g., "70% likelihood of diabetes").

---

## Error 4: Sick-Person Default Values

**Problem:** Even without changing any input, the default form values always triggered a "Positive" (at-risk) prediction for all diseases.

**Root Cause:** The default values in the Streamlit form were set to **sick-person values** from the dataset, not healthy baselines. For example:
| Field | Old Default (sick) | New Default (healthy) |
|-------|-------|-------|
| Age (heart) | 52 | 35 |
| Glucose | 117 | 99 |
| BMI | 29 | 23 |
| Cholesterol | 230 | 200 |
| ST Depression | 1.0 | 0.0 |
| Chest Pain Type | Typical Angina (0) | Asymptomatic (3) |
| Exercise Angina | Yes (1) | No (0) |

**Solution:** Changed all form defaults to healthy baseline values so the model predicts "Negative" by default. Users then adjust values toward at-risk ranges during testing.

---

## Error 5: Medical Jargon in Input Labels

**Problem:** Users could not understand medical terminology like "Typical Angina", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy", "Reversible Defect", etc.

**Root Cause:** The original app used raw medical column names from the dataset as form labels.

**Solution:** Replaced all medical terms with plain-language labels and added `help=` tooltip descriptions to every input field:
| Before | After |
|--------|-------|
| Typical Angina | Typical chest tightness during activity |
| Atypical Angina | Unusual chest discomfort (not classic) |
| Non-anginal Pain | Sharp pain, usually not heart-related |
| ST-T Wave Abnormality | Minor irregularity (ST-T wave change) |
| Left Ventricular Hypertrophy | Signs of thickened heart wall |
| Reversible Defect | Reversible reduced blood flow |

---

## Error 6: `st.rerun()` Crash After Clearing History

**Problem:** App threw an error when the user clicked "Clear History" because `st.experimental_rerun()` was deprecated.

**Root Cause:** Older Streamlit API used `st.experimental_rerun()`, which was removed in newer versions.

**Solution:** Replaced with `st.rerun()` (the current stable API).

---

## Error 7: Missing Error Handling Around Predictions

**Problem:** If a model file was missing or corrupted, the app crashed with an unhandled exception.

**Solution:** Created a `safe_predict()` wrapper function that catches exceptions and shows a user-friendly error message instead of crashing:
```python
def safe_predict(model, features, disease_name, scaler=None):
    try:
        prediction = model.predict(input_row)
        return prediction, probability
    except Exception as exc:
        st.error(f"Prediction failed for {disease_name}: {exc}")
        return None
```

---

## Error 8: Parkinson's Model Scaler Not Applied

**Problem:** The Parkinson's Colab notebook (`Parkinsons_01.ipynb`) had `StandardScaler` code, raising concern that the model might also be broken.

**Root Cause (False Alarm):** On investigation, the notebook called `scaler.fit(X_train)` but **never actually transformed** the training data — it trained the SVM directly on raw (unscaled) features. So the scaler had no effect, and the model works correctly with raw input.

**Solution:** No fix needed for Parkinson's — confirmed it works at 87.2% accuracy with raw values.

---

## Error 9: Heart Disease Predictions Were Reversed

**Problem:** The heart model called healthy people high risk and sick people low risk. The app's own healthy default values gave a 98.7% likelihood of heart disease.

**Root Cause:** Two issues were found by comparing `heart_disease_data.csv` with the original UCI Cleveland data:

1. **Reversed target:** in this copy of the dataset, `target = 1` means **no** heart disease and `0` means heart disease. The model was trained as if it were the other way round.
2. **Wrong input codes:** the copy also renumbers chest pain, resting ECG, ST slope and thalassemia. The form sent codes that did not match its labels, for example "No chest pain at all" was sent as the code for typical angina.

Accuracy did not reveal this, because it is the same whether or not the labels are flipped.

**Solution:**
- Flipped the target in `retrain_models.py` and retrained the heart model
- Corrected the four code maps in `app.py`, and removed the "4 vessels" option, which is the dataset's code for a missing value
- Corrected `REFERENCE_GUIDE.md`

**Result:** Test accuracy is unchanged at 80.3%, and the predictions now point the right way.

---

## Summary Table

| # | Error | Root Cause | Fix | Impact |
|---|-------|-----------|-----|--------|
| 1 | Diabetes always positive | Scaler not saved | Saved scaler + integrated in app | Critical |
| 2 | Sklearn version warning | Version 1.6.1 vs 1.8.0 | Retrained all models locally | Critical |
| 3 | predict_proba crash | probability=False | Retrained with probability=True | High |
| 4 | Defaults trigger positive | Sick-person defaults | Changed to healthy baselines | Medium |
| 5 | Medical jargon | Raw dataset labels | Plain-language labels + tooltips | Medium |
| 6 | st.rerun() crash | Deprecated API | Updated to current API | Low |
| 7 | No error handling | Missing try/except | safe_predict() wrapper | Medium |
| 8 | Parkinson's scaler concern | Scaler was never applied | Confirmed no issue | None |
| 9 | Heart predictions reversed | Target and input codes differ from UCI | Flipped target, corrected codes, retrained | Critical |
