"""Mail Logic storage manager.

Stores every classification in:
1. results/<Category>/email_XXXX.txt (one file per email)
2. results/result.txt (combined append-only log)

Legacy Excel logging/read helpers are retained for compatibility.
"""
from datetime import datetime
from pathlib import Path
import re

try:
    import pandas as pd
except ImportError:  # Excel helpers are optional; text storage does not need pandas.
    pd = None

PROJECT_DIR = Path(__file__).resolve().parent.parent
BASE_DIR = PROJECT_DIR / "results"
CATEGORIES = (
    "Education", "Entertainment", "Finance", "General",
    "Healthcare", "Shopping", "Technology", "Travel",
)


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def _safe_category(intent):
    value = str(intent or "General").strip()
    for category in CATEGORIES:
        if value.casefold() == category.casefold():
            return category
    # Unknown labels are safely grouped under General rather than creating arbitrary paths.
    return "General"


def _next_email_number(folder):
    numbers = []
    for item in folder.glob("email_*.txt"):
        match = re.fullmatch(r"email_(\d+)\.txt", item.name, re.IGNORECASE)
        if match:
            numbers.append(int(match.group(1)))
    return max(numbers, default=0) + 1


def log_prediction(intent, subject="", email_text="", confidence=None,
                   top_predictions=None, email_link=""):
    """Save one prediction to its category file and the combined result.txt."""
    category = _safe_category(intent)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    category_dir = BASE_DIR / category
    ensure_dir(category_dir)

    number = _next_email_number(category_dir)
    individual_file = category_dir / f"email_{number:04d}.txt"
    confidence_text = "Not available" if confidence is None else f"{float(confidence):.2f}%"

    top_lines = []
    for item in (top_predictions or []):
        if isinstance(item, dict):
            top_lines.append(
                f"- {item.get('intent', 'Unknown')}: "
                f"{float(item.get('confidence', 0)):.2f}%"
            )

    content = (
        f"Timestamp: {timestamp}\n"
        f"Subject: {subject or 'No subject'}\n"
        f"Email Link: {email_link or 'Not provided'}\n"
        f"Predicted Intent: {category}\n"
        f"Confidence: {confidence_text}\n"
        + ("Top 3 Predictions:\n" + "\n".join(top_lines) + "\n" if top_lines else "")
        + "\nEmail Body:\n"
        + (email_text or "")
        + "\n"
        + "=" * 72
        + "\n"
    )
    individual_file.write_text(content, encoding="utf-8")

    ensure_dir(BASE_DIR)
    with (BASE_DIR / "result.txt").open("a", encoding="utf-8") as handle:
        handle.write(content)

    # Keep the previous combined log path working for existing workflows.
    legacy_dir = BASE_DIR / "combined"
    ensure_dir(legacy_dir)
    with (legacy_dir / "all_predictions.txt").open("a", encoding="utf-8") as handle:
        handle.write(
            f"Email Link: {email_link}\nSubject: {subject}\n"
            f"Intent: {category}\nConfidence: {confidence_text}\n"
            f"Timestamp: {timestamp}\n{'-' * 50}\n"
        )

    return {"category_file": str(individual_file), "combined_file": str(BASE_DIR / "result.txt")}


def log_combined_txt(email_link, subject, intent):
    """Backward-compatible legacy combined logger."""
    log_prediction(intent=intent, subject=subject, email_link=email_link)


def log_intent_excel(intent, email_link, subject, confidence=None):
    """Backward-compatible Excel logger (requires pandas and an Excel engine)."""
    if pd is None:
        raise RuntimeError("Excel logging requires pandas and openpyxl. Install with: pip install pandas openpyxl")
    category = _safe_category(intent)
    folder = BASE_DIR / category
    ensure_dir(folder)
    file = folder / f"{category.lower()}.xlsx"
    row_data = {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Email Link": email_link,
        "Subject": subject,
        "Intent": category,
    }
    if confidence is not None:
        row_data["Confidence"] = round(float(confidence) * 100, 2)
    row = pd.DataFrame([row_data])
    if file.exists():
        row = pd.concat([pd.read_excel(file), row], ignore_index=True)
    row.to_excel(file, index=False)


def get_all_results(intent=None):
    """Read legacy Excel result files, if present."""
    if pd is None:
        return {}
    results = {}
    categories = [_safe_category(intent)] if intent else CATEGORIES
    for category in categories:
        file = BASE_DIR / category / f"{category.lower()}.xlsx"
        if file.exists():
            results[category] = pd.read_excel(file)
    return results


def get_statistics():
    """Calculate statistics from legacy Excel logs."""
    results = get_all_results()
    stats = {"total_predictions": 0, "categories": {}}
    for intent, frame in results.items():
        count = len(frame)
        stats["total_predictions"] += count
        stats["categories"][intent] = {"count": count, "percentage": 0}
    total = stats["total_predictions"]
    if total:
        for item in stats["categories"].values():
            item["percentage"] = round(item["count"] / total * 100, 2)
    return stats
