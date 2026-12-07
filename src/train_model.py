"""
Improved Email Intent Classification training script.

Expected project structure:
Email-intent-classification-main/
    data/combined_dataset.csv
    model/
    src/train_model.py

The script:
- Validates the eight expected categories and required CSV columns.
- Builds email text using the same SUBJECT/BODY format as the existing project.
- Detects exact duplicate email content and conflicting labels.
- Removes exact duplicate content from the in-memory training data only.
- Tunes Linear SVM C using stratified cross-validation on the training split.
- Calibrates the selected model so predict_proba() remains available.
- Evaluates on a held-out test set.
- Saves a timestamped backup before safely replacing the existing model file.

It does NOT modify combined_dataset.csv.
"""

import os
import shutil
import tempfile
from datetime import datetime

import joblib
import pandas as pd

from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC


# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "combined_dataset.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "email_intent_svm.pkl")
BACKUP_DIR = os.path.join(MODEL_DIR, "backups")

EXPECTED_CATEGORIES = [
    "Education",
    "Entertainment",
    "Finance",
    "General",
    "Healthcare",
    "Shopping",
    "Technology",
    "Travel",
]

RANDOM_STATE = 42
TEST_SIZE = 0.20
C_VALUES = [0.5, 1.0, 2.0, 5.0, 10.0]
CV_SPLITS = 3
CALIBRATION_SPLITS = 3

os.makedirs(MODEL_DIR, exist_ok=True)


def print_section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


# ============================================================
# 2. LOAD AND VALIDATE DATASET
# ============================================================

print_section("EMAIL INTENT CLASSIFICATION - IMPROVED LINEAR SVM")

if not os.path.isfile(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found:\n{DATA_PATH}\n"
        "Make sure combined_dataset.csv is inside the project's data folder."
    )

print(f"Loading dataset: {DATA_PATH}")
df = pd.read_csv(DATA_PATH)

required_columns = ["email_id", "category", "subject", "body"]
missing_columns = [column for column in required_columns if column not in df.columns]

if missing_columns:
    raise ValueError(f"Missing required CSV columns: {missing_columns}")

print(f"Original dataset shape: {df.shape}")

# Normalize labels and text fields.
df["category"] = df["category"].astype("string").str.strip()
df["subject"] = df["subject"].fillna("").astype(str).str.strip()
df["body"] = df["body"].fillna("").astype(str).str.strip()

# Blank category labels cannot be used for supervised training.
df = df[df["category"].notna() & (df["category"] != "")].copy()

actual_categories = sorted(df["category"].unique().tolist())
expected_categories = sorted(EXPECTED_CATEGORIES)

if actual_categories != expected_categories:
    raise ValueError(
        "Category mismatch.\n"
        f"Expected: {expected_categories}\n"
        f"Found:    {actual_categories}"
    )

empty_email_rows = (df["subject"] == "") & (df["body"] == "")
if empty_email_rows.any():
    print(f"Removing {int(empty_email_rows.sum())} rows with empty subject AND body.")
    df = df.loc[~empty_email_rows].copy()

print("\nCategory counts before duplicate removal:")
print(df["category"].value_counts().reindex(EXPECTED_CATEGORIES))


# ============================================================
# 3. BUILD THE MODEL INPUT TEXT
# ============================================================

# Keep this format consistent with predict_engine.py / gui_app.py.
df["text"] = (
    "SUBJECT: " + df["subject"]
    + " BODY: " + df["body"]
)

# A normalized key is used only for duplicate checking.
# It is not passed to the model.
def normalize_for_duplicate_check(value):
    return " ".join(str(value).casefold().split())


df["duplicate_key"] = (
    df["subject"].map(normalize_for_duplicate_check)
    + " || "
    + df["body"].map(normalize_for_duplicate_check)
)


# ============================================================
# 4. CHECK DUPLICATES AND LABEL CONFLICTS
# ============================================================

print_section("DUPLICATE CONTENT CHECK")

# If identical subject/body content has different labels, stop.
# Silently choosing one label would create incorrect training data.
label_counts_per_content = df.groupby("duplicate_key")["category"].nunique()
conflicting_keys = label_counts_per_content[label_counts_per_content > 1]

if not conflicting_keys.empty:
    examples = df[df["duplicate_key"].isin(conflicting_keys.index)][
        ["email_id", "category", "subject"]
    ].head(20)

    print("Conflicting duplicate content found:")
    print(examples.to_string(index=False))
    raise ValueError(
        f"Found {len(conflicting_keys)} identical email-content groups "
        "with different category labels. Correct these labels in the CSV "
        "before training."
    )

rows_before_deduplication = len(df)

# Remove exact/repeated subject-body content from the in-memory data.
# The source CSV itself is never changed.
df = df.drop_duplicates(subset=["duplicate_key"], keep="first").copy()

duplicates_removed = rows_before_deduplication - len(df)

print(f"Duplicate rows removed from training data: {duplicates_removed}")
print(f"Unique email content available for training: {len(df)}")

print("\nCategory counts after duplicate removal:")
print(df["category"].value_counts().reindex(EXPECTED_CATEGORIES))


# ============================================================
# 5. FEATURES AND TARGET
# ============================================================

X = df["text"]
y = df["category"]

minimum_class_count = int(y.value_counts().min())
if minimum_class_count < 10:
    raise ValueError(
        "At least 10 unique emails per category are required for "
        "the configured stratified split and cross-validation."
    )


# ============================================================
# 6. STRATIFIED TRAIN / TEST SPLIT
# ============================================================

print_section("TRAIN / TEST SPLIT")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples : {len(X_test)}")
print("The test set is held aside and is not used for hyperparameter tuning.")


# ============================================================
# 7. WORD + CHARACTER TF-IDF FEATURES
# ============================================================

features = FeatureUnion(
    [
        (
            "word_tfidf",
            TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                analyzer="word",
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.98,
                sublinear_tf=True,
            ),
        ),
        (
            "char_tfidf",
            TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=2,
                sublinear_tf=True,
            ),
        ),
    ]
)

base_pipeline = Pipeline(
    [
        ("features", features),
        (
            "svm",
            LinearSVC(
                class_weight=None,
                max_iter=10000,
                random_state=RANDOM_STATE,
            ),
        ),
    ]
)


# ============================================================
# 8. HYPERPARAMETER TUNING
# ============================================================

print_section("LINEAR SVM HYPERPARAMETER TUNING")

tuning_cv = StratifiedKFold(
    n_splits=CV_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)

search = GridSearchCV(
    estimator=base_pipeline,
    param_grid={"svm__C": C_VALUES},
    scoring="f1_macro",
    cv=tuning_cv,
    n_jobs=1,  # Safer for memory when word + character TF-IDF are combined.
    refit=True,
    verbose=2,
    return_train_score=False,
)

search.fit(X_train, y_train)

print("\nBest SVM parameter:", search.best_params_)
print(f"Best cross-validation macro F1: {search.best_score_:.4f}")


# ============================================================
# 9. CALIBRATE SELECTED MODEL
# ============================================================

print_section("CALIBRATING SELECTED MODEL")

calibration_cv = StratifiedKFold(
    n_splits=CALIBRATION_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)

# CalibratedClassifierCV preserves predict() and predict_proba().
# Its estimator is the tuned feature + LinearSVC pipeline.
try:
    evaluation_model = CalibratedClassifierCV(
        estimator=search.best_estimator_,
        method="sigmoid",
        cv=calibration_cv,
    )
except TypeError:
    # Compatibility fallback for older scikit-learn releases.
    evaluation_model = CalibratedClassifierCV(
        base_estimator=search.best_estimator_,
        method="sigmoid",
        cv=calibration_cv,
    )

evaluation_model.fit(X_train, y_train)


# ============================================================
# 10. HELD-OUT TEST EVALUATION
# ============================================================

print_section("HELD-OUT TEST RESULTS")

y_pred = evaluation_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
    y_test,
    y_pred,
    average="macro",
    zero_division=0,
)

print(f"\nAccuracy         : {accuracy * 100:.2f}%")
print(f"Macro Precision  : {macro_precision:.4f}")
print(f"Macro Recall     : {macro_recall:.4f}")
print(f"Macro F1-score   : {macro_f1:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=EXPECTED_CATEGORIES,
        target_names=EXPECTED_CATEGORIES,
        digits=4,
        zero_division=0,
    )
)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=EXPECTED_CATEGORIES,
)

print("Confusion Matrix (rows = actual, columns = predicted):")
print("Labels:", EXPECTED_CATEGORIES)
print(cm)


# ============================================================
# 11. TRAIN FINAL MODEL ON ALL CLEANED DATA
# ============================================================

print_section("TRAINING FINAL MODEL ON ALL UNIQUE EMAILS")

# After the held-out evaluation is complete, train the deployable model
# using all available cleaned data.
final_cv = StratifiedKFold(
    n_splits=CALIBRATION_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)

try:
    final_model = CalibratedClassifierCV(
        estimator=search.best_estimator_,
        method="sigmoid",
        cv=final_cv,
    )
except TypeError:
    final_model = CalibratedClassifierCV(
        base_estimator=search.best_estimator_,
        method="sigmoid",
        cv=final_cv,
    )

final_model.fit(X, y)

print("Final model training completed.")
print("Final model supports predict() and predict_proba().")


# ============================================================
# 12. BACKUP AND SAFELY SAVE MODEL
# ============================================================

print_section("SAVING MODEL SAFELY")

if os.path.exists(MODEL_PATH):
    os.makedirs(BACKUP_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = os.path.join(
        BACKUP_DIR,
        f"email_intent_svm_backup_{timestamp}.pkl",
    )
    shutil.copy2(MODEL_PATH, backup_path)
    print(f"Previous model backup created:\n{backup_path}")

# Write to a temporary file first. The existing model is replaced only
# after joblib successfully writes the new model.
temp_path = None
try:
    with tempfile.NamedTemporaryFile(
        prefix="email_intent_svm_",
        suffix=".tmp",
        dir=MODEL_DIR,
        delete=False,
    ) as temp_file:
        temp_path = temp_file.name

    joblib.dump(final_model, temp_path)
    os.replace(temp_path, MODEL_PATH)
    temp_path = None
except Exception:
    if temp_path and os.path.exists(temp_path):
        os.remove(temp_path)
    raise

print(f"New model saved successfully:\n{MODEL_PATH}")


# ============================================================
# 13. FINAL SUMMARY
# ============================================================

print_section("FINAL TRAINING SUMMARY")

print(f"Original CSV rows              : {rows_before_deduplication}")
print(f"Duplicate rows excluded        : {duplicates_removed}")
print(f"Unique emails used             : {len(df)}")
print(f"Number of categories           : {y.nunique()}")
print(f"Training split rows            : {len(X_train)}")
print(f"Testing split rows             : {len(X_test)}")
print(f"Best SVM parameters            : {search.best_params_}")
print(f"Best CV macro F1               : {search.best_score_:.4f}")
print(f"Held-out test accuracy         : {accuracy * 100:.2f}%")
print(f"Held-out test macro F1         : {macro_f1:.4f}")
print(f"Model file                     : {MODEL_PATH}")

print("\nCategory names:")
for category in EXPECTED_CATEGORIES:
    print(f"  - {category}")

print("\nTRAINING COMPLETED SUCCESSFULLY.")
print("The original CSV dataset was not modified.")
