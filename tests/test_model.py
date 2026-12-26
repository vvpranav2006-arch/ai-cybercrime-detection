from pathlib import Path

from sympy import python
import joblib
import train_model

MODEL_PATH = Path("artifacts/phishing_model.joblib")

def test_model_file_exists():
    assert MODEL_PATH.exists(), "Run `python train_model.py` before testing."

def test_model_predicts_expected_labels():
    model = joblib.load(MODEL_PATH)
    messages = [
        "Congratulations, you have won a free prize. Claim now!",
        "Hey, are we still meeting for lunch at noon?",
    ]
    predictions = model.predict(messages)
    assert len(predictions) == 2
    assert set(predictions).issubset({"ham", "spam"})
