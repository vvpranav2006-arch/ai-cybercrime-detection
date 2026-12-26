# AI Cybercrime Detection: Phishing and Spam Message Checker

A beginner-friendly machine-learning project that estimates whether an SMS resembles spam messages in a labelled dataset. It uses TF-IDF text features, Logistic Regression, scikit-learn, and a Streamlit web interface.

> **Important limitation:** The starter dataset is the UCI SMS Spam Collection. It is a spam-message dataset, not a comprehensive or current phishing/cybercrime dataset. The app's output is only an estimate. It must not be treated as proof that a message is safe or malicious.

## Features

- Train a text classifier using a public labelled dataset.
- Convert text to numeric features with TF-IDF.
- Train a Logistic Regression baseline.
- Evaluate with accuracy, precision, recall, F1-score and a confusion matrix.
- Check a message through a simple web interface.
- Add basic tests for the trained model.

## Technology

- Python
- pandas
- scikit-learn
- UCI Machine Learning Repository dataset ID 228
- Streamlit
- joblib
- pytest

## Project structure

```text
ai-cybercrime-detection/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── .gitignore
├── artifacts/
│   └── (model and metrics are generated here)
└── tests/
    └── test_model.py
```

## Requirements

Install Python 3.11 or 3.12 if you are starting fresh. Install VS Code and its Python extension. You need an internet connection for the initial dataset download.

## Setup on macOS

Open Terminal and run these commands one by one:

```bash
mkdir -p ~/Desktop/ai-cybercrime-detection
cd ~/Desktop/ai-cybercrime-detection
```

Copy the project files into this folder, or clone your own GitHub repository after you upload them.

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the packages:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `python3` is not found, install Python from https://www.python.org/downloads/macos/ and reopen Terminal.

## Train the model

```bash
python train_model.py
```

The script downloads the UCI SMS Spam Collection using the `ucimlrepo` package, splits it into training and test sets, trains the model, and prints evaluation metrics.

Generated files:
- `artifacts/phishing_model.joblib`
- `artifacts/metrics.json`

Do not claim a particular accuracy before running the script. Record the metrics actually produced on your machine.

## Run the web app

```bash
streamlit run app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`. Open that address in your browser. Paste a message and click **Analyze message**.

Stop the app with `Ctrl+C` in Terminal.

## Run tests

Train the model first, then run:

```bash
pytest -q
```

## Suggested manual tests

1. Submit an empty message. The app should ask you to enter a message.
2. Try a clearly spam-like example: `Congratulations! You won a prize. Claim now!`
3. Try a normal conversational message: `Hi, are we still meeting at 5 pm today?`
4. Try a message with a link or urgent request, but do not open the link.
5. Try a long message and a message with unusual punctuation.

The result can vary. The model may be wrong, especially on modern phishing messages, messages in other languages, and examples unlike its training data.

## How it works

1. **Dataset:** labelled examples are downloaded from the UCI SMS Spam Collection.
2. **Train/test split:** 80% is used for training and 20% for testing, with class proportions preserved.
3. **TF-IDF:** turns text into numeric word and word-pair features.
4. **Logistic Regression:** learns a baseline relationship between those features and the labels.
5. **Evaluation:** reports accuracy, precision, recall, F1-score and a confusion matrix.
6. **Inference:** the Streamlit app loads the saved pipeline and predicts the class of the entered message.

## Dataset citation

Almeida, T. and Hidalgo, J. (2011). *SMS Spam Collection*. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84

The UCI dataset page lists a CC BY 4.0 licence. Review the dataset's terms and citation requirements before redistributing the data itself. This repository does not include the dataset file.

## Limitations and responsible use

- SMS spam classification is not the same as comprehensive cybercrime detection.
- Training data may be old and may not represent current scams or local languages.
- Text-only models cannot reliably inspect a URL's destination, sender identity, attachments, or actual intent.
- A score is not a calibrated probability of criminal activity.
- Do not enter private messages, passwords, OTPs, banking information, or personal data into a public demo.
- Do not automatically block, accuse, or report someone based solely on this model.

## Improvements for a research-oriented version

1. Compare TF-IDF + Logistic Regression against Multinomial Naive Bayes and a suitable transformer.
2. Use a time-separated or external test set to measure generalisation.
3. Analyse false negatives and false positives separately.
4. Add URL features only using safe, offline parsing; do not automatically visit suspicious links.
5. Test for dataset bias, language differences and robustness to changed wording.
6. Document reproducibility, dataset provenance, limitations and ethical considerations.

## GitHub upload

After testing the project:

```bash
git init
git add app.py train_model.py requirements.txt README.md .gitignore tests
git commit -m "Build AI cybercrime message classifier"
```

Create an empty repository on GitHub, then follow GitHub's instructions to add the remote and push. Do not upload private messages, credentials, virtual environments, or generated model files unless you have a reason and understand the implications.
