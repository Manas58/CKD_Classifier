````md
# 📁 Project Structure - CKD Classification System

```bash
ckd_detection/
│
├── data/
│   └── ckd.csv
│       # Raw dataset (DO NOT modify directly)
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   │   # - df.head(), df.info(), df.describe()
│   │   # - detect missing values, anomalies, distributions
│   │
│   ├── 02_data_cleaning.ipynb
│   │   # - replace '?', strip spaces
│   │   # - test missing value strategies
│   │   # - finalize logic → preprocess.py
│   │
│   └── 03_feature_analysis.ipynb
│       # - correlation matrix
│       # - feature vs target analysis
│       # - identify important features
│
├── preprocessing/
│   ├── preprocess.py
│   │   # Data cleaning pipeline:
│   │   # - handle '?'
│   │   # - fix formatting
│   │   # - type conversion
│   │   # - missing value handling
│   │
│   └── feature_engineering.py
│       # Feature prep:
│       # - encode categorical variables
│       # - scaling (NumPy-based)
│       # - optional feature selection
│
├── utils/
│   ├── data_loader.py
│   │   # - load dataset
│   │   # - apply preprocessing + feature engineering
│   │   # - train-test split
│   │   # - return X_train, X_test, y_train, y_test
│   │
│   ├── metrics.py
│   │   # - accuracy, precision, recall, F1
│   │   # - confusion matrix (manual)
│   │
│   └── visualization.py
│       # - confusion matrix heatmap
│       # - model comparison plots
│       # - training curves
│
├── models/
│
│   ├── logistic_regression/
│   │   ├── myModel.py      # from-scratch (GD + sigmoid)
│   │   ├── skModel.py      # sklearn version
│   │   └── compare.py      # comparison logic
│
│   ├── svm/
│   │   ├── skModel.py      # sklearn SVM
│   │   └── compare.py
│
│   ├── knn/
│   │   ├── myModel.py      # distance + voting
│   │   ├── skModel.py
│   │   └── compare.py
│
│   ├── decision_tree/
│   │   ├── myModel.py      # gini/entropy splits
│   │   ├── skModel.py
│   │   └── compare.py
│
│   ├── random_forest/
│   │   ├── myModel.py      # ensemble of trees
│   │   ├── skModel.py
│   │   └── compare.py
│
│   └── naive_bayes/
│       ├── myModel.py      # Gaussian NB (from scratch)
│       ├── skModel.py
│       └── compare.py
│
├── evaluation/
│   └── compare_models.py
│       # - aggregate all model metrics
│       # - generate comparison table
│       # - identify best model
│
├── results/
│   ├── metrics.csv         # accuracy, precision, recall, F1
│   └── plots/              # confusion matrices, charts
│
├── main.py
│   # - run full pipeline
│   # - train all models
│   # - save results
│
└── README.md
    # - problem statement
    # - dataset explanation
    # - approach
    # - models used
    # - results & insights
````

---

# 🧾 Column Mapping for Dataset

```python
column_mapping = {
    "id": "patient_id",
    "age": "age",
    "bp": "blood_pressure",
    "sg": "specific_gravity",
    "al": "albumin",
    "su": "sugar",
    "rbc": "red_blood_cells",
    "pc": "pus_cells",
    "pcc": "pus_cell_clumps",
    "ba": "bacteria",
    "bgr": "blood_glucose_random",
    "bu": "blood_urea",
    "sc": "serum_creatinine",
    "sod": "sodium",
    "pot": "potassium",
    "hemo": "hemoglobin",
    "pcv": "packed_cell_volume",
    "wc": "white_blood_cell_count",
    "rc": "red_blood_cell_count",
    "htn": "hypertension",
    "dm": "diabetes",
    "cad": "coronary_artery_disease",
    "appet": "appetite",
    "pe": "pedal_edema",
    "ane": "anemia",
    "classification": "target"
}
```

```
```
