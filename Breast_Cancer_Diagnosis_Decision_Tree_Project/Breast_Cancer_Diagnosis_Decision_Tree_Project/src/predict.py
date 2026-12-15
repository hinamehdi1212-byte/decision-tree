from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
artifact = joblib.load(ROOT / "models" / "decision_tree_model.joblib")
pipeline = artifact["pipeline"]

def predict_from_csv(csv_path):
    new_data = pd.read_csv(csv_path)
    expected = artifact["feature_names"]
    missing = [col for col in expected if col not in new_data.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")
    X_new = new_data[expected]
    predictions = pipeline.predict(X_new)
    probabilities = pipeline.predict_proba(X_new)[:, 1]
    result = pd.DataFrame({"predicted_diagnosis": predictions,
                           "malignant_probability": probabilities})
    result["predicted_label"] = result["predicted_diagnosis"].map({0: "Benign (0)", 1: "Malignant (1)"})
    return result

if __name__ == "__main__":
    print("Use predict_from_csv('path/to/new_features.csv') after training.")
    print("Input CSV must contain the same 30 feature columns; do not include diagnosis.")
