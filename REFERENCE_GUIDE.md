# MedScan AI — Dataset Reference Guide

> Use this to understand what each value means and to test the models with known data.

---

## 🩸 Diabetes

**Target:** `Outcome` → **0 = Not Diabetic**, **1 = Diabetic**

All fields are numeric (no coded categories):

| # | Field | What it means | Healthy range |
|---|---|---|---|
| 1 | Pregnancies | Number of pregnancies | 0–5 |
| 2 | Glucose | Blood sugar after fasting (mg/dl) | < 100 |
| 3 | BloodPressure | Diastolic BP (mm Hg) | 60–80 |
| 4 | SkinThickness | Tricep skinfold (mm) | 10–30 |
| 5 | Insulin | 2-hr serum insulin (µU/ml) | 16–166 |
| 6 | BMI | Body Mass Index | 18.5–24.9 |
| 7 | DiabetesPedigreeFunction | Family diabetes history score | 0.08–0.85 |
| 8 | Age | Age in years | — |

### Test Cases

| Case | Pregnancies | Glucose | BP | Skin | Insulin | BMI | Pedigree | Age | Expected |
|---|---|---|---|---|---|---|---|---|---|
| **Healthy** | 1 | 85 | 66 | 29 | 0 | 26.6 | 0.351 | 31 | **Not Diabetic (0)** |
| **Diabetic** | 6 | 148 | 72 | 35 | 0 | 33.6 | 0.627 | 50 | **Diabetic (1)** |

---

## ❤️ Heart Disease

**Target:** `target` → **0 = Heart Disease**, **1 = No Heart Disease** in the CSV.
This is reversed from the original UCI data, so `retrain_models.py` flips it.
**The model and the app output 1 = Heart Disease.**

### Coded (Categorical) Fields

| Field | Dataset Value | App Label |
|---|---|---|
| **sex** | 0 | Female |
| | 1 | Male |
| **cp** (chest pain) | 0 | No chest pain at all |
| | 1 | Unusual chest discomfort (not classic) |
| | 2 | Sharp pain, usually not heart-related |
| | 3 | Typical chest tightness during activity |
| **fbs** (fasting blood sugar) | 0 | Normal (120 mg/dl or below) |
| | 1 | Higher than normal (above 120 mg/dl) |
| **restecg** (resting ECG) | 0 | Signs of thickened heart wall |
| | 1 | Normal |
| | 2 | Minor irregularity (ST-T wave change) |
| **exang** (exercise angina) | 0 | No — no chest pain during exercise |
| | 1 | Yes — chest pain during exercise |
| **slope** (ST slope) | 0 | Going down (higher concern) |
| | 1 | Flat (possible concern) |
| | 2 | Going up (normal) |
| **thal** (thalassemia) | 0 | Unknown / not tested |
| | 1 | Fixed reduced blood flow |
| | 2 | Normal blood flow |
| | 3 | Reversible reduced blood flow |

### Numeric Fields

| Field | What it means | Unit |
|---|---|---|
| age | Age | years |
| trestbps | Resting blood pressure | mm Hg |
| chol | Cholesterol | mg/dl |
| thalach | Max heart rate achieved | bpm |
| oldpeak | ST depression during exercise | mm |
| ca | Number of major vessels colored by fluoroscopy (4 in the CSV means missing) | 0–3 |

### Test Cases

| Case | age | sex | cp | trestbps | chol | fbs | restecg | thalach | exang | oldpeak | slope | ca | thal | Expected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Heart Disease** | 67 | 1 (M) | 0 | 160 | 286 | 0 | 0 | 108 | 1 | 1.5 | 1 | 3 | 2 | **Disease (1)** |
| **Healthy** | 63 | 1 (M) | 3 | 145 | 233 | 1 | 0 | 150 | 0 | 2.3 | 0 | 0 | 1 | **No Disease (0)** |

---

## 🧠 Parkinson's Disease

**Target:** `status` → **0 = Healthy**, **1 = Parkinson's Detected**

All 22 features are numeric voice measurements (no coded categories):

| # | Field | What it measures |
|---|---|---|
| 1 | MDVP:Fo(Hz) | Average vocal frequency |
| 2 | MDVP:Fhi(Hz) | Maximum vocal frequency |
| 3 | MDVP:Flo(Hz) | Minimum vocal frequency |
| 4 | MDVP:Jitter(%) | Frequency variation % |
| 5 | MDVP:Jitter(Abs) | Absolute frequency variation |
| 6 | MDVP:RAP | Relative amplitude perturbation |
| 7 | MDVP:PPQ | Five-point period perturbation |
| 8 | Jitter:DDP | Avg. absolute jitter difference |
| 9 | MDVP:Shimmer | Amplitude variation |
| 10 | MDVP:Shimmer(dB) | Amplitude variation in dB |
| 11 | Shimmer:APQ3 | 3-point amplitude perturbation |
| 12 | Shimmer:APQ5 | 5-point amplitude perturbation |
| 13 | MDVP:APQ | 11-point amplitude perturbation |
| 14 | Shimmer:DDA | Avg. absolute shimmer difference |
| 15 | NHR | Noise-to-harmonics ratio |
| 16 | HNR | Harmonics-to-noise ratio |
| 17 | RPDE | Recurrence period density entropy |
| 18 | DFA | Detrended fluctuation analysis |
| 19 | spread1 | Nonlinear fundamental freq. variation |
| 20 | spread2 | Nonlinear fundamental freq. variation |
| 21 | D2 | Correlation dimension |
| 22 | PPE | Pitch period entropy |

### Test Cases

| Case | Fo | Fhi | Flo | Jit% | JitAbs | RAP | PPQ | DDP | Shim | ShimDB | APQ3 | APQ5 | APQ | DDA | NHR | HNR | RPDE | DFA | spr1 | spr2 | D2 | PPE | Expected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Healthy** | 197.076 | 206.896 | 192.055 | 0.00289 | 0.00001 | 0.00166 | 0.00168 | 0.00498 | 0.01098 | 0.097 | 0.00563 | 0.0068 | 0.00802 | 0.01689 | 0.00339 | 26.775 | 0.422 | 0.741 | -7.348 | 0.178 | 1.744 | 0.086 | **Healthy (0)** |
| **Parkinson's** | 119.992 | 157.302 | 74.997 | 0.00784 | 0.00007 | 0.0037 | 0.00554 | 0.01109 | 0.04374 | 0.426 | 0.02182 | 0.0313 | 0.02971 | 0.06545 | 0.02211 | 21.033 | 0.415 | 0.815 | -4.813 | 0.266 | 2.301 | 0.285 | **Parkinson's (1)** |
