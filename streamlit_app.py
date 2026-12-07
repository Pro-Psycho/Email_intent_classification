from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from src.predict_engine import predict_email as classify_email
from src.storage_manager import log_prediction

# ---------------------------------------------------------
# PATHS AND APPLICATION SETTINGS
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
HISTORY_FILE = RESULTS_DIR / "prediction_history.json"
DATASET_FILE = BASE_DIR / "data" / "combined_dataset.csv"
MODEL_FILE = BASE_DIR / "model" / "email_intent_svm.pkl"

APP_NAME = "Mail Logic"
APP_VERSION = "1.0.0"

CATEGORIES = [
    "Education",
    "Entertainment",
    "Finance",
    "General",
    "Healthcare",
    "Shopping",
    "Technology",
    "Travel",
]

st.set_page_config(
    page_title=f"{APP_NAME} | AI Email Intelligence",
    page_icon="✉️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# SESSION STATE AND STORAGE
# ---------------------------------------------------------
def load_history() -> list[dict]:
    if not HISTORY_FILE.exists():
        return []
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def save_history(records: list[dict]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_FILE.write_text(
        json.dumps(records[:1000], indent=4, ensure_ascii=False),
        encoding="utf-8",
    )


if "history" not in st.session_state:
    st.session_state.history = load_history()

if "appearance" not in st.session_state:
    st.session_state.appearance = "Dark"

# ---------------------------------------------------------
# STYLING
# ---------------------------------------------------------
if st.session_state.appearance == "Dark":
    page_bg = "#0B1120"
    sidebar_bg = "#111827"
    card_bg = "#172033"
    card_border = "#334155"
    text_color = "#F8FAFC"
    muted_color = "#94A3B8"
else:
    page_bg = "#F5F7FB"
    sidebar_bg = "#FFFFFF"
    card_bg = "#FFFFFF"
    card_border = "#DCE3ED"
    text_color = "#172033"
    muted_color = "#64748B"

st.markdown(
    f"""
    <style>
      .stApp {{ background: {page_bg}; color: {text_color}; }}
      [data-testid="stSidebar"] {{ background: {sidebar_bg}; }}
      [data-testid="stSidebar"] * {{ color: {text_color}; }}
      .block-container {{ padding-top: 2rem; padding-bottom: 3rem; }}
      .ml-brand {{ font-size: 1.55rem; font-weight: 800; letter-spacing: .02em; }}
      .ml-subtitle {{ color: {muted_color}; font-size: .88rem; margin-top: -.35rem; }}
      .ml-card {{
        background: {card_bg}; border: 1px solid {card_border};
        border-radius: 14px; padding: 1.1rem 1.25rem; margin-bottom: .8rem;
      }}
      .ml-label {{ color: {muted_color}; font-size: .76rem; font-weight: 700; letter-spacing: .06em; }}
      .ml-value {{ color: {text_color}; font-size: 1.8rem; font-weight: 800; margin-top: .2rem; }}
      .ml-muted {{ color: {muted_color}; }}
      div[data-testid="stMetric"] {{
        background: {card_bg}; border: 1px solid {card_border};
        border-radius: 12px; padding: 1rem;
      }}
      div.stButton > button, div.stFormSubmitButton > button {{
        border-radius: 9px; font-weight: 700; min-height: 2.65rem;
      }}
      .stTextInput input, .stTextArea textarea {{
        border-radius: 9px;
      }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------
with st.sidebar:
    st.markdown(f'<div class="ml-brand">✉ {APP_NAME.upper()}</div>', unsafe_allow_html=True)
    st.markdown('<div class="ml-subtitle">AI Email Intelligence</div>', unsafe_allow_html=True)
    st.divider()
    st.caption("WORKSPACE")
    page = st.radio(
        "Navigate",
        ["Classifier", "Analytics", "History", "Model", "Settings"],
        label_visibility="collapsed",
    )
    st.divider()
    model_status = "ONLINE" if MODEL_FILE.exists() else "NOT FOUND"
    st.markdown(f"🟢 **MODEL {model_status}**")
    st.caption(f"Version {APP_VERSION}")

# ---------------------------------------------------------
# SHARED DATA HELPERS
# ---------------------------------------------------------
def dataset_row_count() -> int | None:
    if not DATASET_FILE.exists():
        return None
    try:
        return len(pd.read_csv(DATASET_FILE))
    except Exception:
        return None


def category_counts(records: list[dict]) -> pd.DataFrame:
    counts = {category: 0 for category in CATEGORIES}
    for record in records:
        intent = record.get("intent")
        if intent in counts:
            counts[intent] += 1
    return pd.DataFrame(
        {"Category": list(counts.keys()), "Predictions": list(counts.values())}
    )


def page_header(title: str, description: str) -> None:
    st.title(title)
    st.caption(description)


# =========================================================
# 1. CLASSIFIER
# =========================================================
if page == "Classifier":
    page_header(
        "Email Classification",
        "Analyze email content and automatically identify its most likely intent.",
    )

    st.subheader("Email Input")
    with st.form("classifier_form", clear_on_submit=False):
        subject = st.text_input(
            "Subject",
            placeholder="Enter email subject (optional)...",
        )
        email_body = st.text_area(
            "Email Body",
            height=190,
            placeholder="Paste or type the email body here...",
        )
        submitted = st.form_submit_button("Analyze Email", type="primary", use_container_width=True)

    if submitted:
        if not email_body.strip():
            st.warning("Please enter the email body before analyzing.")
        else:
            model_input = f"SUBJECT: {subject.strip()} BODY: {email_body.strip()}"
            try:
                with st.spinner("The AI model is analyzing your email..."):
                    result = classify_email(model_input)

                if result is None:
                    st.error("The prediction engine returned no result.")
                else:
                    intent = result["intent"]
                    confidence = float(result["confidence"])
                    top_predictions = result.get("top_predictions", [])

                    st.success("Classification completed successfully.")
                    st.subheader("Classification Result")
                    left, right = st.columns(2)
                    with left:
                        st.markdown(
                            f'<div class="ml-card"><div class="ml-label">FINAL INTENT</div>'
                            f'<div class="ml-value">{intent}</div></div>',
                            unsafe_allow_html=True,
                        )
                    with right:
                        st.markdown(
                            f'<div class="ml-card"><div class="ml-label">MODEL CONFIDENCE</div>'
                            f'<div class="ml-value">{confidence:.2f}%</div></div>',
                            unsafe_allow_html=True,
                        )
                    st.progress(min(max(confidence / 100, 0.0), 1.0))
                    st.markdown("**Top Predictions**")
                    for rank, item in enumerate(top_predictions[:3], start=1):
                        st.write(f"{rank}. **{item['intent']}** — {float(item['confidence']):.2f}%")

                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    record = {
                        "timestamp": timestamp,
                        "subject": subject.strip(),
                        "email": email_body.strip(),
                        "intent": intent,
                        "confidence": confidence,
                    }
                    st.session_state.history.insert(0, record)
                    st.session_state.history = st.session_state.history[:1000]
                    save_history(st.session_state.history)

                    # Preserve the existing category-wise and combined text logs.
                    log_prediction(
                        intent=intent,
                        subject=subject.strip(),
                        email_text=email_body.strip(),
                        confidence=confidence,
                        top_predictions=top_predictions,
                    )
            except Exception as error:
                st.error(f"Classification failed: {error}")

# =========================================================
# 2. ANALYTICS
# =========================================================
elif page == "Analytics":
    page_header(
        "Model Analytics",
        "Overview of the email intelligence classification system.",
    )

    rows = dataset_row_count()
    history = st.session_state.history
    total_predictions = len(history)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training dataset rows", f"{rows:,}" if rows is not None else "N/A")
    c2.metric("Categories", len(CATEGORIES))
    c3.metric("Predictions recorded", total_predictions)
    c4.metric("Model", "Linear SVM")

    st.subheader("Supported Email Categories")
    st.dataframe(
        pd.DataFrame({"Email Intent Categories": CATEGORIES}),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Prediction Distribution")
    counts_df = category_counts(history)
    if total_predictions:
        st.bar_chart(counts_df.set_index("Category"))
    else:
        st.info("No predictions have been recorded yet. Classify an email to populate this chart.")

# =========================================================
# 3. HISTORY
# =========================================================
elif page == "History":
    page_header(
        "Classification History",
        "Review the latest email classifications recorded by this application.",
    )

    history = st.session_state.history
    st.metric("Total saved predictions", len(history))

    if not history:
        st.info("No classification history yet. Classify an email to see it here.")
    else:
        history_df = pd.DataFrame(history[:50])
        display_columns = [
            column for column in ["timestamp", "subject", "intent", "confidence"]
            if column in history_df.columns
        ]
        if "confidence" in history_df.columns:
            history_df["confidence"] = history_df["confidence"].map(
                lambda value: f"{float(value):.2f}%"
            )
        st.dataframe(
            history_df[display_columns],
            use_container_width=True,
            hide_index=True,
        )
        with st.expander("View email body for a history record"):
            options = list(range(min(50, len(history))))
            selected = st.selectbox(
                "Select record (most recent first)",
                options,
                format_func=lambda index: (
                    f"{history[index].get('timestamp', 'Unknown time')} — "
                    f"{history[index].get('intent', 'Unknown intent')}"
                ),
            )
            selected_record = history[selected]
            st.write("**Subject:**", selected_record.get("subject") or "No subject")
            st.text_area(
                "Email body",
                value=selected_record.get("email", ""),
                height=180,
                disabled=True,
            )

# =========================================================
# 4. MODEL
# =========================================================
elif page == "Model":
    page_header(
        "Model Information",
        "Technical information about the machine learning model.",
    )

    model_information = [
        ("Algorithm", "Calibrated Linear SVM"),
        ("Feature Extraction", "Word + Character TF-IDF"),
        ("Word N-Grams", "1–2"),
        ("Character N-Grams", "3–5"),
        ("Probability Calibration", "Sigmoid"),
        ("Number of Categories", "8"),
        ("Training Dataset", "15,920 unique emails (as documented in the desktop app)"),
        ("Model File", "model/email_intent_svm.pkl"),
    ]
    for key, value in model_information:
        left, right = st.columns([1, 2])
        left.markdown(f"**{key}**")
        right.write(value)
        st.divider()

    if MODEL_FILE.exists():
        st.success("Trained model file found.")
        st.caption(f"Model file size: {MODEL_FILE.stat().st_size / (1024 * 1024):.2f} MB")
    else:
        st.error(f"Model file not found at: {MODEL_FILE}")

# =========================================================
# 5. SETTINGS
# =========================================================
elif page == "Settings":
    page_header(
        "Settings",
        "Configure the appearance and application preferences.",
    )

    st.subheader("Appearance")
    appearance = st.selectbox(
        "Application theme",
        ["Dark", "Light"],
        index=0 if st.session_state.appearance == "Dark" else 1,
    )
    if appearance != st.session_state.appearance:
        st.session_state.appearance = appearance
        st.rerun()

    st.caption("The selected appearance is applied to the application interface.")
    st.divider()
    st.subheader("Application")
    st.write(f"**Name:** {APP_NAME}")
    st.write(f"**Version:** {APP_VERSION}")
    st.write(f"**Supported categories:** {len(CATEGORIES)}")
