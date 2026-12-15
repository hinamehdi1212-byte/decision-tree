from pathlib import Path
import json, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, RocCurveDisplay)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / '.env')
DATA_PATH = ROOT / os.getenv('DATA_PATH', 'data/raw/data.csv')
RANDOM_STATE = int(os.getenv('RANDOM_STATE', '42'))
TEST_SIZE = float(os.getenv('TEST_SIZE', '0.20'))
SMOTE_ENABLED = os.getenv('SMOTE_ENABLED', 'true').lower() == 'true'
OUT = ROOT / 'outputs'
FIG = OUT / 'figures'
MODEL_DIR = ROOT / 'models'
for folder in [OUT, FIG, MODEL_DIR, ROOT / 'data' / 'processed']:
    folder.mkdir(parents=True, exist_ok=True)

sns.set_theme(style='whitegrid')
df = pd.read_csv(DATA_PATH)
print('Dataset shape:', df.shape)
print('\nFirst five rows:\n', df.head())
print('\nData types:\n', df.dtypes)
print('\nMissing values:', int(df.isna().sum().sum()))
print('Duplicate rows:', int(df.duplicated().sum()))

if 'diagnosis' not in df.columns:
    raise ValueError("The dataset must contain a 'diagnosis' target column.")
if not set(df['diagnosis'].dropna().unique()).issubset({0, 1}):
    raise ValueError("Expected binary diagnosis labels 0 and 1. Check your Kaggle file's target encoding.")

# Cleaning: remove exact duplicate rows (if any), coerce predictors to numeric, impute missing values in pipeline.
df = df.drop_duplicates().copy()
y = df['diagnosis'].astype(int)
X = df.drop(columns=['diagnosis']).apply(pd.to_numeric, errors='coerce')
# Save a cleaned copy with the original target values.
cleaned = X.copy()
cleaned['diagnosis'] = y
cleaned.to_csv(ROOT / 'data' / 'processed' / 'cleaned_data.csv', index=False)

class_counts = y.value_counts().sort_index()
class_names = {0: 'Benign (0)', 1: 'Malignant (1)'}
print('\nTarget counts:\n', class_counts.rename(index=class_names))
imbalance_ratio = class_counts.max() / class_counts.min()
print(f'Majority/minority ratio: {imbalance_ratio:.2f}')

# EDA charts
plt.figure(figsize=(6, 4))
class_plot = y.map(class_names).value_counts().reindex(['Benign (0)', 'Malignant (1)'])
class_plot.plot(kind='bar')
plt.title('Diagnosis Class Distribution')
plt.xlabel('Diagnosis'); plt.ylabel('Number of records'); plt.tight_layout()
plt.savefig(FIG / '01_class_distribution.png', dpi=160); plt.close()

missing = X.isna().sum().sort_values(ascending=False)
plt.figure(figsize=(10, 4))
if (missing > 0).any():
    missing[missing > 0].plot(kind='bar')
else:
    plt.text(0.5, 0.5, 'No missing values found', ha='center', va='center')
    plt.xticks([])
plt.title('Missing Values by Feature')
plt.ylabel('Missing count'); plt.tight_layout()
plt.savefig(FIG / '02_missing_values.png', dpi=160); plt.close()

plt.figure(figsize=(14, 10))
corr = cleaned.corr(numeric_only=True)
sns.heatmap(corr, cmap='coolwarm', center=0, cbar_kws={'shrink': .7})
plt.title('Feature Correlation Heatmap'); plt.tight_layout()
plt.savefig(FIG / '03_correlation_heatmap.png', dpi=160); plt.close()

selected = [c for c in ['radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean'] if c in X.columns]
if selected:
    melted = cleaned[selected + ['diagnosis']].melt(id_vars='diagnosis', var_name='Feature', value_name='Value')
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=melted, x='Feature', y='Value', hue='diagnosis')
    plt.title('Selected Feature Distributions by Diagnosis'); plt.xticks(rotation=20); plt.tight_layout()
    plt.savefig(FIG / '04_selected_feature_boxplots.png', dpi=160); plt.close()

# Split before any resampling: test data stays untouched.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)
print('\nTrain class counts before balancing:\n', y_train.value_counts().sort_index())
print('Test class counts (untouched):\n', y_test.value_counts().sort_index())

steps = [('imputer', SimpleImputer(strategy='median'))]
if SMOTE_ENABLED and imbalance_ratio >= 1.5:
    steps.append(('smote', SMOTE(random_state=RANDOM_STATE)))
    print('\nSMOTE enabled: balancing only the training partition.')
else:
    print('\nSMOTE not applied: imbalance ratio is below 1.5 or SMOTE is disabled.')
steps.append(('tree', DecisionTreeClassifier(max_depth=5, min_samples_split=10,
                                              min_samples_leaf=4, random_state=RANDOM_STATE,
                                              class_weight=None)))
model = ImbPipeline(steps)
model.fit(X_train, y_train)

# Report class counts after SMOTE, if used.
X_train_imputed = model.named_steps['imputer'].transform(X_train)
if 'smote' in model.named_steps:
    _, y_train_balanced = model.named_steps['smote'].fit_resample(X_train_imputed, y_train)
    print('Training class counts after SMOTE:\n', pd.Series(y_train_balanced).value_counts().sort_index())

pred = model.predict(X_test)
proba = model.predict_proba(X_test)[:, 1]
metrics = {
    'accuracy': float(accuracy_score(y_test, pred)),
    'precision_malignant': float(precision_score(y_test, pred, zero_division=0)),
    'recall_malignant': float(recall_score(y_test, pred, zero_division=0)),
    'f1_malignant': float(f1_score(y_test, pred, zero_division=0)),
    'roc_auc': float(roc_auc_score(y_test, proba)),
    'smote_applied': 'smote' in model.named_steps,
    'train_rows': int(len(X_train)),
    'test_rows': int(len(X_test)),
    'class_counts_original': {str(k): int(v) for k, v in class_counts.items()},
}
print('\nEvaluation metrics:\n', json.dumps(metrics, indent=2))
print('\nClassification report:\n', classification_report(y_test, pred, target_names=['Benign (0)', 'Malignant (1)'], zero_division=0))

with open(OUT / 'metrics.json', 'w', encoding='utf-8') as f:
    json.dump(metrics, f, indent=2)
report = classification_report(y_test, pred, target_names=['Benign (0)', 'Malignant (1)'], output_dict=True, zero_division=0)
pd.DataFrame(report).transpose().to_csv(OUT / 'classification_report.csv')
pd.DataFrame({'actual': y_test, 'predicted': pred, 'malignant_probability': proba}, index=y_test.index).to_csv(OUT / 'test_predictions.csv')

cm = confusion_matrix(y_test, pred)
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(cm, display_labels=['Benign', 'Malignant']).plot(ax=ax, cmap='Blues', colorbar=False)
plt.title('Decision Tree — Confusion Matrix'); plt.tight_layout()
plt.savefig(FIG / '05_confusion_matrix.png', dpi=160); plt.close()

fig, ax = plt.subplots(figsize=(6, 5))
RocCurveDisplay.from_predictions(y_test, proba, ax=ax)
plt.title('Decision Tree — ROC Curve'); plt.tight_layout()
plt.savefig(FIG / '06_roc_curve.png', dpi=160); plt.close()

tree = model.named_steps['tree']
importance = pd.Series(tree.feature_importances_, index=X.columns).sort_values(ascending=False)
importance.rename('importance').to_csv(OUT / 'feature_importance.csv')
plt.figure(figsize=(10, 8))
importance.head(15).sort_values().plot(kind='barh')
plt.title('Top 15 Decision Tree Feature Importances'); plt.xlabel('Importance'); plt.tight_layout()
plt.savefig(FIG / '07_feature_importance.png', dpi=160); plt.close()

plt.figure(figsize=(24, 12))
plot_tree(tree, feature_names=list(X.columns), class_names=['Benign', 'Malignant'],
          filled=True, rounded=True, max_depth=3, fontsize=7)
plt.title('Decision Tree Visualization (top 3 levels shown)'); plt.tight_layout()
plt.savefig(FIG / '08_decision_tree.png', dpi=160); plt.close()

joblib.dump({'pipeline': model, 'feature_names': list(X.columns), 'class_names': class_names}, MODEL_DIR / 'decision_tree_model.joblib')
print(f'\nSaved model: {MODEL_DIR / "decision_tree_model.joblib"}')
print(f'Saved outputs in: {OUT}')
print('\nReminder: educational exercise only; not for clinical diagnosis.')
