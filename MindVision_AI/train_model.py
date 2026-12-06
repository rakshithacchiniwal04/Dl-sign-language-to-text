import csv
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "data" / "gestures.csv"
MODEL_DIR = ROOT / "models"

def main():
    if not CSV_PATH.exists():
        raise SystemExit("No data found. Run collect_data.py for at least two sign labels first.")
    with CSV_PATH.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if len(rows) < 21:
        raise SystemExit("Collect more samples. Aim for at least 100-150 samples per sign.")
    data = rows[1:]
    labels = np.array([r[0] for r in data])
    X = np.array([[float(v) for v in r[1:64]] for r in data], dtype=np.float32)
    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) < 2:
        raise SystemExit("At least two different labels are required to train a classifier.")
    if counts.min() < 10:
        raise SystemExit("Each sign needs at least 10 samples; 100-150 is recommended.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=0.2, random_state=42, stratify=labels
    )
    model = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(n_estimators=250, class_weight="balanced",
                               random_state=42, n_jobs=-1)
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    print(f"Validation accuracy: {accuracy_score(y_test, predictions):.3f}")
    print(classification_report(y_test, predictions, zero_division=0))
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "gesture_model.joblib")
    (MODEL_DIR / "labels.json").write_text(
        json.dumps(sorted(classes.tolist()), indent=2), encoding="utf-8"
    )
    print("Saved model in models/. Now run: python app.py")

if __name__ == "__main__":
    main()
