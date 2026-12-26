from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(exist_ok=True)

DATASET_PATH = Path("data/SMSSpamCollection")

print("Loading SMS Spam Collection dataset...")

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}\n"
        "Check the dataset location inside the data folder."
    )

dataset = pd.read_csv(
    DATASET_PATH,
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="utf-8",
)

texts = dataset["message"].fillna("").astype(str)
labels = dataset["label"].astype(str).str.lower().str.strip()

valid = labels.isin(["ham", "spam"]) & texts.str.strip().ne("")
texts = texts[valid]
labels = labels[valid]

print(f"Messages loaded: {len(texts)}")
print("\nClass counts:")
print(labels.value_counts().to_string())

X_train, X_test, y_train, y_test = train_test_split(
    texts,
    labels,
    test_size=0.20,
    random_state=42,
    stratify=labels,
)

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=2,
            strip_accents="unicode",
        ),
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
        ),
    ),
])

print("\nTraining model...")
model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

report = classification_report(
    y_test,
    predictions,
    labels=["ham", "spam"],
    target_names=["legitimate-like (ham)", "spam-like"],
    output_dict=True,
    zero_division=0,
)

matrix = confusion_matrix(
    y_test,
    predictions,
    labels=["ham", "spam"],
)

model_path = ARTIFACTS_DIR / "phishing_model.joblib"
joblib.dump(model, model_path)

metrics = {
    "dataset": "UCI SMS Spam Collection",
    "random_state": 42,
    "test_size": 0.20,
    "test_accuracy": float(accuracy),
    "classification_report": report,
    "confusion_matrix_labels": ["ham", "spam"],
    "confusion_matrix": matrix.tolist(),
    "warning": (
        "Performance on SMS spam data does not establish "
        "performance on modern phishing, email, or other cybercrime."
    ),
}

metrics_path = ARTIFACTS_DIR / "metrics.json"

with open(metrics_path, "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=2)

print(f"\nTest accuracy: {accuracy:.3f}")

print("\nClassification report:")
print(
    classification_report(
        y_test,
        predictions,
        labels=["ham", "spam"],
        target_names=["legitimate-like (ham)", "spam-like"],
        zero_division=0,
    )
)

print(
    "\nConfusion matrix "
    "(rows=true [ham, spam], columns=predicted [ham, spam]):"
)
print(matrix)

print(f"\nSaved model: {model_path}")
print(f"Saved metrics: {metrics_path}")
print("\nNext: run `streamlit run app.py`")