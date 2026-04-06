# 🧠 Chronic Kidney Disease (CKD) Classification System

An end-to-end Machine Learning system to predict **Chronic Kidney Disease (CKD)** using multiple classification algorithms — implemented both **from scratch and using sklearn**.

---

# 📌 What is Classification?

Classification is a type of supervised Machine Learning where the model predicts a **category (label)**.

Examples:

* Spam / Not Spam
* Disease / No Disease
* Fraud / Legit

👉 In this project:

```
Output → CKD (1) or Not CKD (0)
```

---

# 🩺 What is CKD?

**Chronic Kidney Disease (CKD)** is a medical condition where kidneys gradually lose their ability to filter waste from the blood.

### Key Points:

* Can lead to kidney failure if untreated
* Often detected using blood & urine tests
* Early detection is critical

👉 This project predicts CKD based on patient health parameters.

---

# 📊 Dataset Information

* Source: CKD dataset (medical diagnostic dataset)
* Type: Structured tabular data
* Rows: Patient records
* Columns: Medical features

### Example Features:

* Blood Pressure
* Blood Glucose Level
* Serum Creatinine
* Hemoglobin
* Albumin
* Age

👉 Target Column:

```
classification → 0 (No CKD), 1 (CKD)
```

---

# 🔍 How Features Influence CKD

Each feature contributes differently to CKD prediction:

* **High Blood Glucose** → Indicates diabetes → higher CKD risk
* **High Serum Creatinine** → Poor kidney filtration
* **Low Hemoglobin** → Common in CKD patients
* **Albumin in urine** → Strong CKD indicator

👉 During feature analysis:

* Clear separation between CKD / non-CKD observed
* Some features showed strong correlation with target

---

# 🤖 Models Implemented

### 🔹 1. Logistic Regression

* Linear model
* Works well when data is linearly separable

---

### 🔹 2. Decision Tree

* Rule-based model
* Splits data based on feature thresholds

---

### 🔹 3. Random Forest

* Ensemble of decision trees
* Reduces overfitting
* Most powerful in this project

---

### 🔹 4. Support Vector Machine (SVM)

* Finds optimal boundary (margin)
* Performs similar to Logistic Regression

---

### 🔹 5. K-Nearest Neighbors (KNN)

* Distance-based model
* Predicts using nearest data points

---

### 🔹 6. Naive Bayes

* Probabilistic model
* Assumes feature independence

---

# ⭐ Project Highlights

- Implemented **6 ML algorithms from scratch**
- Compared with **sklearn implementations**
- Built complete **ML pipeline (data → training → evaluation → visualization)**
- Automatic **metric tracking & plotting**
- Clean modular architecture (production-ready structure)

---

# 🧹 Data Preprocessing

- Log transformation applied to skewed features
- Standard scaling for normalization
- Stratified train-test split to preserve class distribution

---

# 📈 Model Comparison

All models were evaluated using:

* Accuracy
* Precision
* Recall
* F1 Score

👉 Visualization generated automatically:

📊 Example (from results/plots):

* Accuracy Comparison
* Precision Comparison
* Recall Comparison
* F1 Score Comparison

---

# 🐛 Errors Faced & Fixes

### ❌ 1. Pandas vs NumPy Indexing Error

* Error: `InvalidIndexError`
* Cause: Using `X[:, feature]` on DataFrame
* Fix: Converted to NumPy using `.values`

---

### ❌ 2. `.iloc` on NumPy Array

* Error: `AttributeError`
* Cause: Mixing pandas & numpy
* Fix: Used `X[indices]` instead of `.iloc`

---

### ❌ 3. String Index Error in Prediction

* Error: `IndexError: string index out of range`
* Cause: Iterating DataFrame instead of array
* Fix: Ensured `X` is NumPy before prediction

---

### ❌ 4. Random Forest Not Improving

* Cause: No feature randomness
* Fix:

```
Used random subset of features at each split
```

---


# 📁 Project Structure

```
ckd_detection/
│
├── data/
│   ├── ckd.csv
│   └── cleaned_ckd.csv
│
├── models/
│   ├── logistic_regression/
│   ├── decision_tree/
│   ├── random_forest/
│   ├── svm/
│   ├── knn/
│   └── naive_bayes/
│
├── preprocessing/
│   ├── feature_engineering.py
│   └── preprocess.py
│
├── evaluation/
│   └── compare_models.py
│
├── utils/
│   ├── data_loader.py
│   ├── metrics.py
│   ├── visualization.py
│   └── model_saver.py
│
├── results/
│   ├── metrics.csv
│   └── plots/
│
├── notebooks/
│   └── feature_analysis.ipynb
│
├── main.py
└── README.md
```

---

# 🚀 How to Run

```bash
python main.py
```

---

# 📊 Final Model Comparison

|          Model        | Accuracy | Precision | Recall | F1 Score |
|-----------------------|----------|-----------|--------|----------|
| Logistic (Custom)     | 0.9875   | 1.0000    | 0.9800 | 0.9899   |
| Logistic (Sklearn)    | 0.9875   | 1.0000    | 0.9800 | 0.9899   |
|-----------------------|----------|-----------|--------|----------|
| Naive Bayes (Custom)  | 0.9500   | 1.0000    | 0.9200 | 0.9583   |
| Naive Bayes (Sklearn) | 0.9750   | 1.0000    | 0.9600 | 0.9796   |
|-----------------------|----------|-----------|--------|----------|
| KNN (Custom)          | 0.9750   | 1.0000    | 0.9600 | 0.9796   |
| KNN (Sklearn)         | 0.9750   | 1.0000    | 0.9600 | 0.9796   |
|-----------------------|----------|-----------|--------|----------|
| Decision Tree (Custom)| 0.9750   | 0.9800    | 0.9800 | 0.9800   |
| Decision Tree(Sklearn)| 0.9875   | 1.0000    | 0.9800 | 0.9899   |
|-----------------------|----------|-----------|--------|----------|
| Random Forest (Custom)| 0.9875   | 0.9804    | 1.0000 | 0.9901   |
| Random Forest(Sklearn)| 1.0000   | 1.0000    | 1.0000 | 1.0000   |
|-----------------------|----------|-----------|--------|----------|
| SVM (Custom)          | 0.9875   | 1.0000    | 0.9800 | 0.9899   |
| SVM (Sklearn)         | 0.9625   | 0.9796    | 0.9600 | 0.9796   |

---

# 🧠 Key Learnings

* Built ML models from scratch
* Understood model internals
* Implemented full ML pipeline
* Debugged real-world issues
* Compared models effectively

---

# 👤 Author

Manas Gupta
