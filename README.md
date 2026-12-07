# Mail Logic — Email Intent Classification System

**Mail Logic** is a desktop machine learning application that classifies emails into 8 intent categories using a calibrated Linear SVM pipeline (`scikit-learn`) and an interactive dark-themed GUI (`customtkinter`).

---

## Features

- **Calibrated Linear SVM Classifier**: Combines word n-grams `(1, 2)` and character `char_wb` n-grams `(3, 5)` TF-IDF features with `LinearSVC` and sigmoid probability calibration (`CalibratedClassifierCV`).
- **Desktop GUI (`src/gui_app.py`)**: Multi-page CustomTkinter interface with:
  - **Classifier**: Enter an email subject and body to view the predicted intent, confidence score with a color-coded progress bar (`>=80%` green, `>=60%` amber, `<60%` red), and Top 3 predictions.
  - **Analytics**: System overview cards (dataset size, categories, model type, and TF-IDF feature setup) and supported categories list.
  - **History**: Displays the 50 most recent classifications from `results/prediction_history.json` (retaining up to 1,000 entries).
  - **Model**: Technical summary of the active model configuration.
  - **Settings**: Switch application appearance between `Dark`, `Light`, and `System`.
- **Automated Training & Safe Model Replacement (`src/train_model.py`)**:
  - Validates CSV columns (`email_id`, `category`, `subject`, `body`) and the 8 expected categories.
  - Detects conflicting labels across identical emails and deduplicates exact `subject`/`body` duplicates in memory without altering `data/combined_dataset.csv`.
  - Tunes `LinearSVC` regularization parameter `C` via 3-fold stratified `GridSearchCV` (optimizing `f1_macro`) on an 80/20 stratified train/test split, evaluates on the held-out test set, and retrains on all unique cleaned emails.
  - Creates a timestamped backup in `model/backups/` before atomically replacing `model/email_intent_svm.pkl`.
- **Multi-Format Prediction Logging (`src/storage_manager.py`)**:
  - Saves each prediction to an individual numbered file: `results/<Category>/email_XXXX.txt`
  - Appends full prediction details to `results/result.txt`
  - Appends a compact summary to `results/combined/all_predictions.txt`
  - Retains optional legacy Excel logging and statistics helpers (`log_intent_excel`, `get_all_results`, `get_statistics`) via `pandas` and `openpyxl`.

---

## Email Categories

The model classifies emails into 8 intent categories:

- `Education`
- `Entertainment`
- `Finance`
- `General`
- `Healthcare`
- `Shopping`
- `Technology`
- `Travel`

---

## Project Structure

```text
├── data/
│   └── combined_dataset.csv         # 16,000 labeled emails (2,000 per category)
├── model/
│   └── email_intent_svm.pkl         # Trained calibrated Linear SVM pipeline
├── src/
│   ├── __init__.py                  # Package metadata (v1.0.0) & storage exports
│   ├── gui_app.py                   # Mail Logic desktop GUI application
│   ├── predict_engine.py            # Model loader, predict_email() API, & CLI test
│   ├── storage_manager.py           # Text/JSON/legacy-Excel prediction persistence
│   └── train_model.py               # Deduplication, CV tuning, calibration, & training
├── .gitignore                       # Git ignore rules
├── LICENSE                          # MIT License
├── QUICKSTART.md                    # Concise setup and run commands
├── README.md                        # Project documentation
└── requirements.txt                 # Python dependencies
```

> **Generated at runtime (gitignored):** `results/` (prediction logs and `prediction_history.json`) and `model/backups/` (timestamped model backups created when retraining).

---

## Installation

> **Requires:** Python 3 (tested with Python 3.11.9).

1. **Clone the repository and enter the project folder**:
   ```bash
   git clone <your-repo-url>
   cd <your-repo-folder>
   ```

2. **Create and activate a virtual environment**:
   ```bash
   python -m venv .venv
   ```
   - **Windows (PowerShell / CMD):**
     ```powershell
     .venv\Scripts\activate
     ```
   - **macOS / Linux:**
     ```bash
     source .venv/bin/activate
     ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage

### 1. Launch the Desktop GUI
```bash
python src/gui_app.py
```
Enter an email **Subject** (optional) and **Email Body** (required), then click **Analyze Email**. Results are automatically logged to `results/`.

### 2. Run a Quick CLI Prediction Test
`src/predict_engine.py` loads `model/email_intent_svm.pkl` and exposes `predict_email(email_text)`. Running it directly executes a built-in sample classification:
```bash
python src/predict_engine.py
```

Using `predict_email` in Python:
```python
from src.predict_engine import predict_email

result = predict_email("SUBJECT: Flight confirmation BODY: Your booking PNR is confirmed.")
# Example output structure:
# {
#     "intent": "Travel",
#     "confidence": 95.42,
#     "top_predictions": [
#         {"intent": "Travel", "confidence": 95.42},
#         ...
#     ]
# }
```

> **Note:** Both `train_model.py` and `gui_app.py` format inputs as `"SUBJECT: <subject> BODY: <body>"`.

### 3. Retrain the Model
To retrain and update `model/email_intent_svm.pkl` from `data/combined_dataset.csv`:
```bash
python src/train_model.py
```
This script prints dataset counts, cross-validation results, held-out test accuracy/macro-F1, classification report, and confusion matrix, backs up the previous `email_intent_svm.pkl` to `model/backups/`, and saves the newly calibrated model.

---

## Model Pipeline Overview

- **Input Format**: `"SUBJECT: <subject> BODY: <body>"`
- **Feature Extraction (`FeatureUnion`)**:
  - `word_tfidf`: `TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, max_df=0.98, sublinear_tf=True, strip_accents="unicode")`
  - `char_tfidf`: `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, strip_accents="unicode")`
- **Classifier**: `LinearSVC(max_iter=10000, random_state=42)` tuned over `C in [0.5, 1.0, 2.0, 5.0, 10.0]`
- **Calibration**: `CalibratedClassifierCV(method="sigmoid", cv=3)` so `predict_proba()` confidence scores are available

---

## Dependencies

Defined in `requirements.txt`:

- `pandas>=1.3.0`
- `scikit-learn>=1.0.0`
- `joblib>=1.1.0`
- `openpyxl>=3.1.5`
- `customtkinter>=5.0.0`
- `matplotlib>=3.5.0`

---

## License

Licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
