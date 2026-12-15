# Breast Cancer Diagnosis Prediction — Decision Tree ML Project

> **Dataset note:** The supplied `data.csv` is a breast-cancer diagnosis dataset (569 rows, 31 columns), not the Open University student-failure dataset. This project is therefore correctly named and modeled as a breast-cancer diagnosis classification exercise.

## 1. Project contents

- `data/raw/data.csv` — the original Kaggle CSV supplied for this project.
- `notebooks/Breast_Cancer_Diagnosis_Decision_Tree.ipynb` — complete, step-by-step Jupyter notebook.
- `src/train.py` — reusable end-to-end training and evaluation script.
- `outputs/` — charts, metrics and evaluation files created when the project runs.
- `models/` — saved trained model created when the project runs.
- `.env` and `.env.example` — local project configuration (no secrets required).
- `.gitignore` — excludes the local virtual environment, caches and generated artifacts as appropriate.
- `requirements.txt` and `setup_windows.bat` — environment setup.

## 2. Dataset columns and target

The CSV has 569 rows, 30 numeric predictor features, and a `diagnosis` target. In the commonly used Wisconsin diagnostic dataset convention, `0` represents benign and `1` represents malignant. Confirm this mapping against the Kaggle dataset page you downloaded from before using the labels outside this educational exercise.

## 3. Windows + Jupyter setup

Open Command Prompt in this project folder and run:

```bat
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name breast-cancer-tree --display-name "Python (Breast Cancer Tree)"
```

Then open Jupyter and select the kernel **Python (Breast Cancer Tree)**. Open `notebooks/Breast_Cancer_Diagnosis_Decision_Tree.ipynb`.

Alternatively, double-click `setup_windows.bat` to create `.venv` and install the requirements. It does not install Jupyter automatically unless you run the optional kernel commands above.

### About `.venv`

A virtual environment is machine- and Python-version-specific, so it should **not** be copied inside a ZIP or committed to Git. The included setup script creates it on your computer. `.venv/` is ignored by Git.

## 4. Run the full project

With the virtual environment activated:

```bat
python src/train.py
```

This creates the cleaned dataset, visualizations, class distribution reports, model metrics, confusion matrix, classification report, feature importance, and a saved model.

## 5. Methodology

1. Load and inspect the original CSV.
2. Check data types, missing values, duplicate rows, and target balance.
3. Keep the original observations; do not remove statistical outliers automatically because extreme measurements may be meaningful.
4. Split into training and test sets using stratification.
5. Fit preprocessing and SMOTE **only on training data** to prevent data leakage. The test set remains untouched and keeps the original class distribution.
6. Train a Decision Tree classifier and evaluate accuracy, precision, recall, F1, ROC-AUC, confusion matrix, and classification report.
7. Save the model and outputs.

SMOTE is applied to the training partition because the supplied class ratio is moderately imbalanced (357 vs 212; majority/minority ratio about 1.68). The test set is never oversampled.

## 6. Medical-use warning

This is an educational machine-learning project, not a medical device or diagnostic service. Predictions must not be used to diagnose, treat, or make decisions about any person. Real clinical use requires validated clinical data, rigorous external validation, bias assessment, regulatory review, and qualified medical oversight.
