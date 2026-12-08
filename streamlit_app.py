from __future__ import annotations

import json
import html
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

APP_NAME = "MailSense AI"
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
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

      :root {{
        --ml-bg: {page_bg};
        --ml-sidebar: {sidebar_bg};
        --ml-card: {card_bg};
        --ml-border: {card_border};
        --ml-text: {text_color};
        --ml-muted: {muted_color};
        --ml-blue: #60A5FA;
        --ml-violet: #A78BFA;
      }}

      html, body, [class*="css"] {{ font-family: 'DM Sans', sans-serif; }}
      .stApp {{
        background:
          radial-gradient(ellipse at 12% 0%, rgba(59,130,246,.13), transparent 34%),
          radial-gradient(ellipse at 88% 8%, rgba(139,92,246,.12), transparent 30%),
          var(--ml-bg);
        color: var(--ml-text);
      }}
      [data-testid="stHeader"] {{ background: transparent; }}
      [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, {sidebar_bg} 0%, #0b1220 100%);
        border-right: 1px solid rgba(148,163,184,.14);
      }}
      [data-testid="stSidebar"] * {{ color: {text_color}; }}
      [data-testid="stSidebar"] .stRadio > div {{ gap: .42rem; }}
      [data-testid="stSidebar"] .stRadio label {{
        padding: .55rem .7rem;
        border-radius: 10px;
        transition: background .2s ease;
      }}
      [data-testid="stSidebar"] .stRadio label:hover {{
        background: rgba(96,165,250,.12);
      }}
      .block-container {{ padding-top: 2rem; padding-bottom: 3.5rem; max-width: 1440px; }}
      h1, h2, h3 {{ font-family: 'Space Grotesk', sans-serif !important; letter-spacing: -.035em; }}
      h1 {{ font-size: clamp(2rem, 3vw, 2.8rem) !important; font-weight: 700 !important; }}
      h2 {{ font-weight: 650 !important; }}
      p, label {{ line-height: 1.65; }}
      .ml-brand {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.45rem; font-weight: 700; letter-spacing: -.04em;
        background: linear-gradient(100deg, #93C5FD, #C4B5FD);
        -webkit-background-clip: text; background-clip: text; color: transparent !important;
      }}
      .ml-subtitle {{ color: #94A3B8; font-size: .78rem; letter-spacing: .12em; text-transform: uppercase; margin-top: .2rem; }}
      .ml-hero {{
        position: relative; overflow: hidden;
        background: linear-gradient(115deg, rgba(30,64,175,.38), rgba(91,33,182,.30) 58%, rgba(15,23,42,.55));
        border: 1px solid rgba(147,197,253,.24);
        border-radius: 22px; padding: 1.65rem 1.8rem; margin: .2rem 0 1.6rem;
        box-shadow: 0 18px 55px rgba(2,6,23,.20);
      }}
      .ml-hero:after {{
        content: ''; position: absolute; width: 240px; height: 240px; right: -65px; top: -125px;
        border-radius: 50%; background: rgba(167,139,250,.17); filter: blur(2px);
      }}
      .ml-eyebrow {{
        color: #BFDBFE; font-size: .72rem; font-weight: 800; letter-spacing: .16em;
        text-transform: uppercase; margin-bottom: .45rem;
      }}
      .ml-hero-title {{ font-family: 'Space Grotesk',sans-serif; font-size: clamp(1.55rem,2.7vw,2.25rem); font-weight: 700; color: #F8FAFC; letter-spacing: -.045em; }}
      .ml-hero-copy {{ color: #CBD5E1; max-width: 760px; font-size: .94rem; margin-top: .35rem; }}
      .ml-card {{
        background: linear-gradient(145deg, rgba(30,41,59,.88), rgba(15,23,42,.88));
        border: 1px solid rgba(148,163,184,.19);
        border-radius: 17px; padding: 1.15rem 1.25rem; margin-bottom: .85rem;
        box-shadow: 0 10px 28px rgba(2,6,23,.13);
      }}
      .ml-label {{ color: #94A3B8; font-size: .70rem; font-weight: 800; letter-spacing: .13em; text-transform: uppercase; }}
      .ml-value {{ color: #F8FAFC; font-family: 'Space Grotesk',sans-serif; font-size: 1.8rem; font-weight: 700; margin-top: .25rem; }}
      .ml-muted {{ color: #94A3B8; }}
      .ml-pill {{
        display:inline-block; padding:.28rem .65rem; border-radius:999px;
        border:1px solid rgba(96,165,250,.3); background:rgba(59,130,246,.12);
        color:#BFDBFE; font-size:.72rem; font-weight:700; letter-spacing:.04em;
      }}
      div[data-testid="stMetric"] {{
        background: linear-gradient(145deg, rgba(30,41,59,.82), rgba(15,23,42,.88));
        border: 1px solid rgba(148,163,184,.18); border-radius: 16px;
        padding: 1rem 1.1rem; box-shadow: 0 10px 28px rgba(2,6,23,.12);
      }}
      div[data-testid="stMetric"] label {{ color:#94A3B8 !important; font-weight:600; }}
      div[data-testid="stMetric"] [data-testid="stMetricValue"] {{ font-family:'Space Grotesk',sans-serif; }}
      div.stButton > button, div.stFormSubmitButton > button {{
        border: 0; border-radius: 11px; font-weight: 800; min-height: 2.8rem;
        background: linear-gradient(100deg, #2563EB, #7C3AED); color: white;
        box-shadow: 0 8px 22px rgba(79,70,229,.24); transition: transform .18s ease, filter .18s ease;
      }}
      div.stButton > button:hover, div.stFormSubmitButton > button:hover {{
        filter: brightness(1.12); transform: translateY(-1px); color:white;
      }}
      .stTextInput input, .stTextArea textarea, [data-baseweb="select"] > div {{
        border-radius: 11px !important; border-color: rgba(148,163,184,.28) !important;
        background: rgba(15,23,42,.42) !important;
      }}
      [data-testid="stDataFrame"], [data-testid="stTable"] {{
        border: 1px solid rgba(148,163,184,.18); border-radius: 14px; overflow: hidden;
      }}
      hr {{ border-color: rgba(148,163,184,.16) !important; }}
      .stProgress > div > div > div > div {{ background: linear-gradient(90deg,#3B82F6,#A78BFA); }}
      .stAlert {{ border-radius: 12px; }}
      footer {{ visibility: hidden; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------
with st.sidebar:
    st.markdown(f'<div class="ml-brand">✉ {APP_NAME}</div>', unsafe_allow_html=True)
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
    st.markdown(f'<span class="ml-pill">● MODEL {model_status}</span>', unsafe_allow_html=True)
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
    st.markdown(
        f"""
        <section class="ml-hero">
          <div class="ml-eyebrow">MAIL LOGIC &nbsp; / &nbsp; AI EMAIL INTELLIGENCE</div>
          <div class="ml-hero-title">{title}</div>
          <div class="ml-hero-copy">{description}</div>
        </section>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# 1. CLASSIFIER
# =========================================================
if page == "Classifier":
    page_header(
        "Email Classification",
        "Analyze email content and automatically identify its most likely intent.",
    )

    st.markdown(
        '<div class="ml-card"><span class="ml-pill">LIVE CLASSIFICATION</span>'
        '<div style="font-size:1.05rem;font-weight:700;margin-top:.7rem;">Turn incoming messages into actionable intent signals.</div>'
        '<div class="ml-muted" style="font-size:.88rem;margin-top:.25rem;">Add an email subject and body below. Your trained model will predict the most likely category.</div></div>',
        unsafe_allow_html=True,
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

                    # Category-specific visual identity for the primary prediction.
                    category_visuals = {
                        "Education": ("🎓", "#38BDF8", "rgba(14,165,233,.18)"),
                        "Entertainment": ("🎬", "#F472B6", "rgba(236,72,153,.18)"),
                        "Finance": ("💳", "#34D399", "rgba(16,185,129,.18)"),
                        "General": ("✉️", "#A5B4FC", "rgba(99,102,241,.18)"),
                        "Healthcare": ("🩺", "#FB7185", "rgba(244,63,94,.18)"),
                        "Shopping": ("🛍️", "#FBBF24", "rgba(245,158,11,.18)"),
                        "Technology": ("⚡", "#60A5FA", "rgba(59,130,246,.18)"),
                        "Travel": ("✈️", "#2DD4BF", "rgba(20,184,166,.18)"),
                    }
                    category_icon, category_accent, category_glow = category_visuals.get(
                        str(intent), ("✉️", "#A78BFA", "rgba(139,92,246,.18)")
                    )
                    safe_intent = html.escape(str(intent))
                    confidence_value = min(max(confidence, 0.0), 100.0)

                    st.markdown(
                        f"""
                        <style>
                          .ml-result-wrap {{
                            position:relative; overflow:hidden; padding:1.55rem 1.65rem;
                            border-radius:22px; margin:.65rem 0 1.15rem;
                            background:linear-gradient(125deg, rgba(15,23,42,.98), rgba(30,41,59,.94) 55%, rgba(49,46,129,.72));
                            border:1px solid {category_accent}66;
                            box-shadow:0 18px 48px rgba(2,6,23,.28), 0 0 35px {category_glow};
                          }}
                          .ml-result-wrap:after {{
                            content:''; position:absolute; width:260px; height:260px; right:-75px; top:-130px;
                            border-radius:50%; background:{category_glow}; filter:blur(8px);
                          }}
                          .ml-result-kicker {{ position:relative; z-index:1; color:#CBD5E1; font-size:.7rem; font-weight:800; letter-spacing:.17em; }}
                          .ml-result-main {{ position:relative; z-index:1; display:flex; align-items:center; gap:1rem; margin-top:.7rem; }}
                          .ml-result-icon {{
                            width:68px; height:68px; flex:0 0 68px; display:flex; align-items:center; justify-content:center;
                            border-radius:20px; font-size:2rem; background:{category_glow};
                            border:1px solid {category_accent}88; box-shadow:0 0 25px {category_glow};
                          }}
                          .ml-result-category {{ color:#F8FAFC; font-family:'Space Grotesk',sans-serif; font-size:clamp(1.8rem,4vw,2.65rem); font-weight:700; letter-spacing:-.05em; line-height:1.1; }}
                          .ml-result-caption {{ color:#CBD5E1; font-size:.86rem; margin-top:.35rem; }}
                          .ml-result-foot {{ position:relative; z-index:1; display:flex; justify-content:space-between; gap:1rem; flex-wrap:wrap; margin-top:1.25rem; padding-top:1rem; border-top:1px solid rgba(226,232,240,.15); }}
                          .ml-result-stat-label {{ color:#94A3B8; font-size:.68rem; font-weight:800; letter-spacing:.12em; }}
                          .ml-result-stat-value {{ color:#F8FAFC; font-family:'Space Grotesk',sans-serif; font-size:1.25rem; font-weight:700; margin-top:.12rem; }}
                        </style>
                        <div class="ml-result-wrap">
                          <div class="ml-result-kicker">✦ &nbsp; AI CLASSIFICATION COMPLETE</div>
                          <div class="ml-result-main">
                            <div class="ml-result-icon">{category_icon}</div>
                            <div>
                              <div class="ml-result-category">{safe_intent}</div>
                              <div class="ml-result-caption">Predicted email intent</div>
                            </div>
                          </div>
                          <div class="ml-result-foot">
                            <div><div class="ml-result-stat-label">MODEL CONFIDENCE</div>
                              <div class="ml-result-stat-value">{confidence_value:.2f}%</div></div>
                            <div><div class="ml-result-stat-label">CLASSIFICATION STATUS</div>
                              <div class="ml-result-stat-value" style="color:{category_accent}">● Complete</div></div>
                          </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    st.markdown("#### Confidence score")
                    st.progress(confidence_value / 100)
                    st.caption("Confidence is the model's estimated probability for its predicted category.")

                    st.markdown("#### Other likely categories")
                    if top_predictions:
                        prediction_cols = st.columns(min(3, len(top_predictions[:3])))
                        for rank, (column, item) in enumerate(
                            zip(prediction_cols, top_predictions[:3]), start=1
                        ):
                            item_intent = html.escape(str(item.get("intent", "Unknown")))
                            item_confidence = float(item.get("confidence", 0.0))
                            item_icon = category_visuals.get(
                                str(item.get("intent")), ("✉️", "#A78BFA", "rgba(139,92,246,.18)")
                            )[0]
                            with column:
                                st.markdown(
                                    f'<div class="ml-card" style="min-height:125px;">'
                                    f'<div class="ml-label">#{rank} ALTERNATIVE</div>'
                                    f'<div style="font-size:1.35rem;margin:.45rem 0;">{item_icon}</div>'
                                    f'<div style="font-weight:800;font-size:1rem;">{item_intent}</div>'
                                    f'<div style="color:#94A3B8;font-size:.84rem;margin-top:.3rem;">{item_confidence:.2f}% confidence</div>'
                                    f'</div>',
                                    unsafe_allow_html=True,
                                )
                    else:
                        st.info("The prediction engine did not return alternative categories.")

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
    history_count_col, history_action_col = st.columns([3, 1])
    with history_count_col:
        st.metric("Total saved predictions", len(history))
    with history_action_col:
        st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
        if history and st.button("🗑️ Clear History", type="secondary", use_container_width=True):
            st.session_state.confirm_clear_history = True

    if st.session_state.get("confirm_clear_history", False):
        st.warning("Are you sure? This will clear the saved prediction history shown in this application.")
        confirm_col, cancel_col = st.columns(2)
        with confirm_col:
            if st.button("Yes, clear history", type="primary", use_container_width=True):
                st.session_state.history = []
                save_history([])
                st.session_state.confirm_clear_history = False
                st.rerun()
        with cancel_col:
            if st.button("Cancel", use_container_width=True):
                st.session_state.confirm_clear_history = False
                st.rerun()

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


# ---------------------------------------------------------
# GLOBAL FOOTER — SHOWN ON ALL PAGES
# ---------------------------------------------------------
st.markdown(
    """
    <style>
      .mailsense-footer {
        box-sizing: border-box;
        width: 100%;
        margin-top: 3.25rem;
        padding: 1.35rem 1rem .65rem;
        border-top: 1px solid rgba(148, 163, 184, .28);
        text-align: center;
        color: #AAB7C8;
        font-family: 'DM Sans', sans-serif;
        font-size: .78rem;
        line-height: 1.9;
        letter-spacing: .015em;
        display: block;
        clear: both;
      }
      .mailsense-footer .copyright {
        color: #AAB7C8;
        font-weight: 600;
        display: block;
      }
      .mailsense-footer .credit {
        color: #94A3B8;
        font-weight: 400;
        display: block;
      }
      @media (max-width: 640px) {
        .mailsense-footer {
          margin-top: 2.25rem;
          padding: 1.05rem .5rem .45rem;
          font-size: .72rem;
          line-height: 1.8;
        }
      }
    </style>
    <div class="mailsense-footer">
      <div class="copyright">© 2026 MailSense AI. All Rights Reserved.</div>
      <div class="credit">Designed &amp; Developed by Utsav Dhobi.</div>
    </div>
    """,
    unsafe_allow_html=True,
)
