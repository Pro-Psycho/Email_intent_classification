# ============================================================
# MAIL LOGIC
# AI EMAIL INTELLIGENCE PLATFORM
# ============================================================

import os
import json
from datetime import datetime

import customtkinter as ctk
from tkinter import messagebox

from predict_engine import predict_email as classify_email
from storage_manager import log_prediction


# ============================================================
# APPLICATION CONFIGURATION
# ============================================================

APP_NAME = "Mail Logic"
APP_VERSION = "1.0.0"

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

HISTORY_DIR = os.path.join(
    BASE_DIR,
    "results"
)

HISTORY_FILE = os.path.join(
    HISTORY_DIR,
    "prediction_history.json"
)

os.makedirs(
    HISTORY_DIR,
    exist_ok=True
)


# ============================================================
# CATEGORIES
# ============================================================

CATEGORIES = [
    "Education",
    "Entertainment",
    "Finance",
    "General",
    "Healthcare",
    "Shopping",
    "Technology",
    "Travel"
]


# ============================================================
# THEME
# ============================================================

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


# ============================================================
# COLORS
# ============================================================

COLORS = {
    "background": "#0B1120",
    "sidebar": "#111827",
    "card": "#172033",
    "card_light": "#1E293B",
    "border": "#334155",

    "primary": "#2563EB",
    "primary_hover": "#1D4ED8",

    "success": "#22C55E",
    "warning": "#F59E0B",
    "danger": "#EF4444",

    "text": "#F8FAFC",
    "secondary": "#94A3B8",
    "muted": "#64748B",

    "input": "#0F172A"
}


# ============================================================
# MAIN APPLICATION
# ============================================================

app = ctk.CTk()

app.title(
    f"{APP_NAME} - AI Email Intelligence"
)

app.geometry(
    "1400x850"
)

app.minsize(
    1150,
    700
)

app.configure(
    fg_color=COLORS["background"]
)


# ============================================================
# GLOBAL VARIABLES
# ============================================================

current_page = "classifier"

history_data = []

current_result = None


# ============================================================
# LOAD HISTORY
# ============================================================

def load_history():

    global history_data

    if not os.path.exists(HISTORY_FILE):
        history_data = []
        return

    try:

        with open(
            HISTORY_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            history_data = json.load(file)

    except Exception:

        history_data = []


# ============================================================
# SAVE HISTORY
# ============================================================

def save_history():

    try:

        with open(
            HISTORY_FILE,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                history_data,
                file,
                indent=4,
                ensure_ascii=False
            )

    except Exception as error:

        print(
            f"History save error: {error}"
        )


# ============================================================
# ADD HISTORY RECORD
# ============================================================

def add_history(
    subject,
    email_text,
    result
):

    record = {
        "timestamp": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),

        "subject": subject,

        "email": email_text,

        "intent": result["intent"],

        "confidence": result["confidence"]
    }

    history_data.insert(
        0,
        record
    )

    # Keep latest 1000 predictions

    if len(history_data) > 1000:

        history_data.pop()

    save_history()


# ============================================================
# CLEAR CONTENT
# ============================================================

def clear_content():

    subject_entry.delete(
        0,
        "end"
    )

    email_box.delete(
        "1.0",
        "end"
    )

    reset_result()

    status_label.configure(
        text="Ready"
    )


# ============================================================
# RESET RESULT
# ============================================================

def reset_result():

    global current_result

    current_result = None

    result_intent.configure(
        text="—"
    )

    result_confidence.configure(
        text="—"
    )

    confidence_bar.set(
        0
    )

    prediction_1.configure(
        text="1. —"
    )

    prediction_2.configure(
        text="2. —"
    )

    prediction_3.configure(
        text="3. —"
    )


# ============================================================
# PREDICT EMAIL
# ============================================================

def predict_email():

    global current_result

    subject = subject_entry.get().strip()

    email_text = email_box.get(
        "1.0",
        "end"
    ).strip()

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    if not email_text:

        messagebox.showwarning(
            "Email Required",
            "Please enter the email body before analyzing."
        )

        return

    # --------------------------------------------------------
    # BUTTON STATE
    # --------------------------------------------------------

    analyze_button.configure(
        state="disabled",
        text="Analyzing..."
    )

    status_label.configure(
        text="AI model is analyzing the email..."
    )

    app.update()

    try:

        # ----------------------------------------------------
        # MODEL PREDICTION
        # ----------------------------------------------------

        model_input = f"SUBJECT: {subject} BODY: {email_text}"

        result = classify_email(
            model_input
        )

        if result is None:

            raise ValueError(
                "The prediction engine returned no result."
            )

        current_result = result

        # ----------------------------------------------------
        # FINAL INTENT
        # ----------------------------------------------------

        intent = result["intent"]

        confidence = float(
            result["confidence"]
        )

        result_intent.configure(
            text=intent
        )

        # ----------------------------------------------------
        # CONFIDENCE
        # ----------------------------------------------------

        result_confidence.configure(
            text=f"{confidence:.2f}%"
        )

        confidence_bar.set(
            min(
                confidence / 100,
                1
            )
        )

        # ----------------------------------------------------
        # CONFIDENCE COLOR
        # ----------------------------------------------------

        if confidence >= 80:

            confidence_bar.configure(
                progress_color=COLORS["success"]
            )

        elif confidence >= 60:

            confidence_bar.configure(
                progress_color=COLORS["warning"]
            )

        else:

            confidence_bar.configure(
                progress_color=COLORS["danger"]
            )

        # ----------------------------------------------------
        # TOP PREDICTIONS
        # ----------------------------------------------------

        predictions = result.get(
            "top_predictions",
            []
        )

        prediction_labels = [
            prediction_1,
            prediction_2,
            prediction_3
        ]

        for index, label in enumerate(
            prediction_labels
        ):

            if index < len(predictions):

                item = predictions[index]

                label.configure(
                    text=(
                        f"{index + 1}. "
                        f"{item['intent']}     "
                        f"{item['confidence']:.2f}%"
                    )
                )

            else:

                label.configure(
                    text=f"{index + 1}. —"
                )

        # ----------------------------------------------------
        # SAVE CATEGORY FILE + COMBINED RESULT
        # ----------------------------------------------------

        log_prediction(
            intent=intent,
            subject=subject,
            email_text=email_text,
            confidence=confidence,
            top_predictions=result.get("top_predictions", [])
        )

        # ----------------------------------------------------
        # SAVE GUI HISTORY (existing JSON history is preserved)
        # ----------------------------------------------------

        add_history(
            subject,
            email_text,
            result
        )

        # ----------------------------------------------------
        # STATUS
        # ----------------------------------------------------

        status_label.configure(
            text="✓ Classification completed successfully"
        )

    except Exception as error:

        messagebox.showerror(
            "Classification Error",
            str(error)
        )

        status_label.configure(
            text="Classification failed"
        )

    finally:

        analyze_button.configure(
            state="normal",
            text="Analyze Email"
        )


# ============================================================
# SIDEBAR BUTTON
# ============================================================

def sidebar_button(
    parent,
    text,
    command
):

    return ctk.CTkButton(
        parent,
        text=text,
        height=45,
        corner_radius=8,
        anchor="w",
        font=ctk.CTkFont(
            size=14,
            weight="bold"
        ),
        fg_color="transparent",
        hover_color=COLORS["card_light"],
        text_color=COLORS["secondary"],
        command=command
    )


# ============================================================
# MAIN CONTENT FRAME
# ============================================================

content_frame = ctk.CTkFrame(
    app,
    fg_color=COLORS["background"],
    corner_radius=0
)

content_frame.pack(
    side="right",
    fill="both",
    expand=True
)


# ============================================================
# SIDEBAR
# ============================================================

sidebar = ctk.CTkFrame(
    app,
    width=250,
    fg_color=COLORS["sidebar"],
    corner_radius=0
)

sidebar.pack(
    side="left",
    fill="y"
)

sidebar.pack_propagate(
    False
)


# ============================================================
# BRAND
# ============================================================

brand_frame = ctk.CTkFrame(
    sidebar,
    fg_color="transparent"
)

brand_frame.pack(
    fill="x",
    padx=20,
    pady=(25, 35)
)


brand_label = ctk.CTkLabel(
    brand_frame,
    text="✉  MAIL LOGIC",
    font=ctk.CTkFont(
        size=23,
        weight="bold"
    ),
    text_color=COLORS["text"]
)

brand_label.pack(
    anchor="w"
)


brand_subtitle = ctk.CTkLabel(
    brand_frame,
    text="AI Email Intelligence",
    font=ctk.CTkFont(
        size=11
    ),
    text_color=COLORS["secondary"]
)

brand_subtitle.pack(
    anchor="w",
    pady=(4, 0)
)


# ============================================================
# NAVIGATION TITLE
# ============================================================

nav_title = ctk.CTkLabel(
    sidebar,
    text="WORKSPACE",
    font=ctk.CTkFont(
        size=10,
        weight="bold"
    ),
    text_color=COLORS["muted"]
)

nav_title.pack(
    anchor="w",
    padx=20,
    pady=(0, 10)
)


# ============================================================
# NAVIGATION BUTTONS
# ============================================================

classifier_button = sidebar_button(
    sidebar,
    "▣   Classifier",
    lambda: show_page(
        "classifier"
    )
)

classifier_button.pack(
    fill="x",
    padx=15,
    pady=3
)


analytics_nav_button = sidebar_button(
    sidebar,
    "◈   Analytics",
    lambda: show_page(
        "analytics"
    )
)

analytics_nav_button.pack(
    fill="x",
    padx=15,
    pady=3
)


history_nav_button = sidebar_button(
    sidebar,
    "◷   History",
    lambda: show_page(
        "history"
    )
)

history_nav_button.pack(
    fill="x",
    padx=15,
    pady=3
)


model_nav_button = sidebar_button(
    sidebar,
    "◇   Model",
    lambda: show_page(
        "model"
    )
)

model_nav_button.pack(
    fill="x",
    padx=15,
    pady=3
)


settings_nav_button = sidebar_button(
    sidebar,
    "⚙   Settings",
    lambda: show_page(
        "settings"
    )
)

settings_nav_button.pack(
    fill="x",
    padx=15,
    pady=3
)


# ============================================================
# SIDEBAR BOTTOM
# ============================================================

sidebar_bottom = ctk.CTkFrame(
    sidebar,
    fg_color="transparent"
)

sidebar_bottom.pack(
    side="bottom",
    fill="x",
    padx=20,
    pady=25
)


online_label = ctk.CTkLabel(
    sidebar_bottom,
    text="●  MODEL ONLINE",
    font=ctk.CTkFont(
        size=12,
        weight="bold"
    ),
    text_color=COLORS["success"]
)

online_label.pack(
    anchor="w"
)


version_label = ctk.CTkLabel(
    sidebar_bottom,
    text=f"Version {APP_VERSION}",
    font=ctk.CTkFont(
        size=10
    ),
    text_color=COLORS["muted"]
)

version_label.pack(
    anchor="w",
    pady=(4, 0)
)


# ============================================================
# PAGE TITLE
# ============================================================

page_header = ctk.CTkFrame(
    content_frame,
    fg_color="transparent"
)

page_header.pack(
    fill="x",
    padx=35,
    pady=(25, 10)
)


page_title = ctk.CTkLabel(
    page_header,
    text="Email Classification",
    font=ctk.CTkFont(
        size=28,
        weight="bold"
    ),
    text_color=COLORS["text"]
)

page_title.pack(
    anchor="w"
)


page_description = ctk.CTkLabel(
    page_header,
    text=(
        "Analyze email content and automatically identify "
        "its most likely intent."
    ),
    font=ctk.CTkFont(
        size=13
    ),
    text_color=COLORS["secondary"]
)

page_description.pack(
    anchor="w",
    pady=(5, 0)
)


# ============================================================
# CLASSIFIER PAGE
# ============================================================

classifier_page = ctk.CTkScrollableFrame(
    content_frame,
    fg_color="transparent"
)

classifier_page.pack(
    fill="both",
    expand=True,
    padx=25,
    pady=(5, 20)
)


# ============================================================
# INPUT CARD
# ============================================================

input_card = ctk.CTkFrame(
    classifier_page,
    fg_color=COLORS["card"],
    corner_radius=12,
    border_width=1,
    border_color=COLORS["border"]
)

input_card.pack(
    fill="x",
    pady=(0, 15)
)


input_title = ctk.CTkLabel(
    input_card,
    text="Email Input",
    font=ctk.CTkFont(
        size=18,
        weight="bold"
    ),
    text_color=COLORS["text"]
)

input_title.pack(
    anchor="w",
    padx=25,
    pady=(20, 15)
)


# ============================================================
# SUBJECT
# ============================================================

subject_label = ctk.CTkLabel(
    input_card,
    text="Subject",
    font=ctk.CTkFont(
        size=12,
        weight="bold"
    ),
    text_color=COLORS["secondary"]
)

subject_label.pack(
    anchor="w",
    padx=25
)


subject_entry = ctk.CTkEntry(
    input_card,
    height=42,
    placeholder_text="Enter email subject...",
    fg_color=COLORS["input"],
    border_color=COLORS["border"],
    text_color=COLORS["text"]
)

subject_entry.pack(
    fill="x",
    padx=25,
    pady=(7, 15)
)


# ============================================================
# BODY
# ============================================================

body_label = ctk.CTkLabel(
    input_card,
    text="Email Body",
    font=ctk.CTkFont(
        size=12,
        weight="bold"
    ),
    text_color=COLORS["secondary"]
)

body_label.pack(
    anchor="w",
    padx=25
)


email_box = ctk.CTkTextbox(
    input_card,
    height=180,
    fg_color=COLORS["input"],
    border_width=1,
    border_color=COLORS["border"],
    text_color=COLORS["text"],
    font=ctk.CTkFont(
        size=14
    ),
    wrap="word"
)

email_box.pack(
    fill="x",
    padx=25,
    pady=(7, 20)
)


# ============================================================
# ACTION BUTTONS
# ============================================================

button_frame = ctk.CTkFrame(
    input_card,
    fg_color="transparent"
)

button_frame.pack(
    pady=(0, 20)
)


analyze_button = ctk.CTkButton(
    button_frame,
    text="Analyze Email",
    width=200,
    height=44,
    corner_radius=8,
    font=ctk.CTkFont(
        size=14,
        weight="bold"
    ),
    fg_color=COLORS["primary"],
    hover_color=COLORS["primary_hover"],
    command=predict_email
)

analyze_button.grid(
    row=0,
    column=0,
    padx=5
)


clear_button = ctk.CTkButton(
    button_frame,
    text="Clear",
    width=120,
    height=44,
    corner_radius=8,
    fg_color=COLORS["card_light"],
    hover_color=COLORS["border"],
    command=clear_content
)

clear_button.grid(
    row=0,
    column=1,
    padx=5
)


# ============================================================
# RESULT CARD
# ============================================================

result_card = ctk.CTkFrame(
    classifier_page,
    fg_color=COLORS["card"],
    corner_radius=12,
    border_width=1,
    border_color=COLORS["border"]
)

result_card.pack(
    fill="x",
    pady=(0, 15)
)


result_title = ctk.CTkLabel(
    result_card,
    text="Classification Result",
    font=ctk.CTkFont(
        size=18,
        weight="bold"
    ),
    text_color=COLORS["text"]
)

result_title.pack(
    anchor="w",
    padx=25,
    pady=(20, 20)
)


# ============================================================
# RESULT ROW
# ============================================================

result_row = ctk.CTkFrame(
    result_card,
    fg_color="transparent"
)

result_row.pack(
    fill="x",
    padx=25
)


# ============================================================
# INTENT RESULT
# ============================================================

intent_box = ctk.CTkFrame(
    result_row,
    fg_color=COLORS["card_light"],
    corner_radius=10
)

intent_box.pack(
    side="left",
    fill="both",
    expand=True,
    padx=(0, 8)
)


ctk.CTkLabel(
    intent_box,
    text="FINAL INTENT",
    font=ctk.CTkFont(
        size=11,
        weight="bold"
    ),
    text_color=COLORS["secondary"]
).pack(
    anchor="w",
    padx=20,
    pady=(18, 5)
)


result_intent = ctk.CTkLabel(
    intent_box,
    text="—",
    font=ctk.CTkFont(
        size=28,
        weight="bold"
    ),
    text_color=COLORS["success"]
)

result_intent.pack(
    anchor="w",
    padx=20,
    pady=(0, 18)
)


# ============================================================
# CONFIDENCE RESULT
# ============================================================

confidence_box = ctk.CTkFrame(
    result_row,
    fg_color=COLORS["card_light"],
    corner_radius=10
)

confidence_box.pack(
    side="right",
    fill="both",
    expand=True,
    padx=(8, 0)
)


ctk.CTkLabel(
    confidence_box,
    text="MODEL CONFIDENCE",
    font=ctk.CTkFont(
        size=11,
        weight="bold"
    ),
    text_color=COLORS["secondary"]
).pack(
    anchor="w",
    padx=20,
    pady=(18, 5)
)


result_confidence = ctk.CTkLabel(
    confidence_box,
    text="—",
    font=ctk.CTkFont(
        size=28,
        weight="bold"
    ),
    text_color=COLORS["text"]
)

result_confidence.pack(
    anchor="w",
    padx=20,
    pady=(0, 8)
)


confidence_bar = ctk.CTkProgressBar(
    confidence_box,
    height=10,
    corner_radius=5
)

confidence_bar.set(
    0
)

confidence_bar.pack(
    fill="x",
    padx=20,
    pady=(0, 18)
)


# ============================================================
# TOP PREDICTIONS
# ============================================================

top_frame = ctk.CTkFrame(
    result_card,
    fg_color=COLORS["card_light"],
    corner_radius=10
)

top_frame.pack(
    fill="x",
    padx=25,
    pady=20
)


ctk.CTkLabel(
    top_frame,
    text="Top Predictions",
    font=ctk.CTkFont(
        size=15,
        weight="bold"
    ),
    text_color=COLORS["text"]
).pack(
    anchor="w",
    padx=20,
    pady=(15, 12)
)


prediction_1 = ctk.CTkLabel(
    top_frame,
    text="1. —",
    font=ctk.CTkFont(
        size=13
    ),
    text_color=COLORS["text"]
)

prediction_1.pack(
    anchor="w",
    padx=20,
    pady=5
)


prediction_2 = ctk.CTkLabel(
    top_frame,
    text="2. —",
    font=ctk.CTkFont(
        size=13
    ),
    text_color=COLORS["text"]
)

prediction_2.pack(
    anchor="w",
    padx=20,
    pady=5
)


prediction_3 = ctk.CTkLabel(
    top_frame,
    text="3. —",
    font=ctk.CTkFont(
        size=13
    ),
    text_color=COLORS["text"]
)

prediction_3.pack(
    anchor="w",
    padx=20,
    pady=(5, 15)
)


# ============================================================
# STATUS
# ============================================================

status_label = ctk.CTkLabel(
    classifier_page,
    text="Ready",
    font=ctk.CTkFont(
        size=11
    ),
    text_color=COLORS["secondary"]
)

status_label.pack(
    pady=5
)


# ============================================================
# ANALYTICS PAGE
# ============================================================

analytics_page = ctk.CTkScrollableFrame(
    content_frame,
    fg_color="transparent"
)


def create_stat_card(
    parent,
    title,
    value,
    subtitle
):

    card = ctk.CTkFrame(
        parent,
        fg_color=COLORS["card"],
        corner_radius=10,
        border_width=1,
        border_color=COLORS["border"]
    )

    card.pack(
        side="left",
        fill="both",
        expand=True,
        padx=5
    )

    ctk.CTkLabel(
        card,
        text=title,
        font=ctk.CTkFont(
            size=11,
            weight="bold"
        ),
        text_color=COLORS["secondary"]
    ).pack(
        anchor="w",
        padx=18,
        pady=(18, 5)
    )

    ctk.CTkLabel(
        card,
        text=value,
        font=ctk.CTkFont(
            size=25,
            weight="bold"
        ),
        text_color=COLORS["text"]
    ).pack(
        anchor="w",
        padx=18
    )

    ctk.CTkLabel(
        card,
        text=subtitle,
        font=ctk.CTkFont(
            size=10
        ),
        text_color=COLORS["muted"]
    ).pack(
        anchor="w",
        padx=18,
        pady=(3, 18)
    )

    return card


analytics_title = ctk.CTkLabel(
    analytics_page,
    text="Model Analytics",
    font=ctk.CTkFont(
        size=25,
        weight="bold"
    )
)

analytics_title.pack(
    anchor="w",
    pady=(10, 20)
)


stats_frame = ctk.CTkFrame(
    analytics_page,
    fg_color="transparent"
)

stats_frame.pack(
    fill="x",
    pady=(0, 20)
)


create_stat_card(
    stats_frame,
    "TRAINING DATA",
    "15,920",
    "Unique emails after duplicate removal"
)

create_stat_card(
    stats_frame,
    "CATEGORIES",
    "8",
    "Email intent classes"
)

create_stat_card(
    stats_frame,
    "MODEL",
    "SVM",
    "Calibrated Linear SVM"
)

create_stat_card(
    stats_frame,
    "FEATURES",
    "TF-IDF",
    "Word + Character"
)


# Category cards

category_card = ctk.CTkFrame(
    analytics_page,
    fg_color=COLORS["card"],
    corner_radius=10,
    border_width=1,
    border_color=COLORS["border"]
)

category_card.pack(
    fill="x"
)


ctk.CTkLabel(
    category_card,
    text="Supported Email Categories",
    font=ctk.CTkFont(
        size=17,
        weight="bold"
    )
).pack(
    anchor="w",
    padx=20,
    pady=20
)


for category in CATEGORIES:

    ctk.CTkLabel(
        category_card,
        text=f"●  {category}",
        font=ctk.CTkFont(
            size=13
        ),
        text_color=COLORS["secondary"]
    ).pack(
        anchor="w",
        padx=25,
        pady=4
    )


# ============================================================
# HISTORY PAGE
# ============================================================

history_page = ctk.CTkScrollableFrame(
    content_frame,
    fg_color="transparent"
)


history_title = ctk.CTkLabel(
    history_page,
    text="Classification History",
    font=ctk.CTkFont(
        size=25,
        weight="bold"
    )
)

history_title.pack(
    anchor="w",
    pady=(10, 20)
)


history_container = ctk.CTkFrame(
    history_page,
    fg_color=COLORS["card"],
    corner_radius=10
)

history_container.pack(
    fill="both",
    expand=True
)


def refresh_history():

    for widget in history_container.winfo_children():

        widget.destroy()

    if not history_data:

        ctk.CTkLabel(
            history_container,
            text="No classification history yet.",
            font=ctk.CTkFont(
                size=14
            ),
            text_color=COLORS["secondary"]
        ).pack(
            pady=40
        )

        return

    for record in history_data[:50]:

        item = ctk.CTkFrame(
            history_container,
            fg_color=COLORS["card_light"],
            corner_radius=8
        )

        item.pack(
            fill="x",
            padx=12,
            pady=6
        )

        text = (
            f"{record['timestamp']}    |    "
            f"{record['intent']}    |    "
            f"{float(record['confidence']):.2f}%"
        )

        ctk.CTkLabel(
            item,
            text=text,
            font=ctk.CTkFont(
                size=12,
                weight="bold"
            ),
            text_color=COLORS["text"]
        ).pack(
            anchor="w",
            padx=15,
            pady=(10, 3)
        )

        subject = record.get(
            "subject",
            ""
        )

        ctk.CTkLabel(
            item,
            text=subject if subject else "No subject",
            font=ctk.CTkFont(
                size=11
            ),
            text_color=COLORS["secondary"]
        ).pack(
            anchor="w",
            padx=15,
            pady=(0, 10)
        )


# ============================================================
# MODEL PAGE
# ============================================================

model_page = ctk.CTkScrollableFrame(
    content_frame,
    fg_color="transparent"
)


model_title = ctk.CTkLabel(
    model_page,
    text="Model Information",
    font=ctk.CTkFont(
        size=25,
        weight="bold"
    )
)

model_title.pack(
    anchor="w",
    pady=(10, 20)
)


model_card = ctk.CTkFrame(
    model_page,
    fg_color=COLORS["card"],
    corner_radius=10
)

model_card.pack(
    fill="x"
)


model_information = [
    ("Algorithm", "Calibrated Linear SVM"),
    ("Feature Extraction", "Word + Character TF-IDF"),
    ("Word N-Grams", "1–2"),
    ("Character N-Grams", "3–5"),
    ("Probability Calibration", "Sigmoid"),
    ("Number of Categories", "8"),
    ("Training Dataset", "15,920 unique emails"),
    ("Model File", "email_intent_svm.pkl")
]


for key, value in model_information:

    row = ctk.CTkFrame(
        model_card,
        fg_color="transparent"
    )

    row.pack(
        fill="x",
        padx=20,
        pady=7
    )

    ctk.CTkLabel(
        row,
        text=key,
        width=250,
        anchor="w",
        font=ctk.CTkFont(
            size=13,
            weight="bold"
        ),
        text_color=COLORS["secondary"]
    ).pack(
        side="left"
    )

    ctk.CTkLabel(
        row,
        text=value,
        anchor="w",
        font=ctk.CTkFont(
            size=13
        ),
        text_color=COLORS["text"]
    ).pack(
        side="left"
    )


# ============================================================
# SETTINGS PAGE
# ============================================================

settings_page = ctk.CTkScrollableFrame(
    content_frame,
    fg_color="transparent"
)


settings_title = ctk.CTkLabel(
    settings_page,
    text="Settings",
    font=ctk.CTkFont(
        size=25,
        weight="bold"
    )
)

settings_title.pack(
    anchor="w",
    pady=(10, 20)
)


settings_card = ctk.CTkFrame(
    settings_page,
    fg_color=COLORS["card"],
    corner_radius=10
)

settings_card.pack(
    fill="x"
)


# Appearance

ctk.CTkLabel(
    settings_card,
    text="Appearance",
    font=ctk.CTkFont(
        size=14,
        weight="bold"
    )
).pack(
    anchor="w",
    padx=20,
    pady=(20, 5)
)


appearance_menu = ctk.CTkOptionMenu(
    settings_card,
    values=[
        "Dark",
        "Light",
        "System"
    ],
    command=lambda value: change_appearance(
        value
    )
)

appearance_menu.set(
    "Dark"
)

appearance_menu.pack(
    anchor="w",
    padx=20,
    pady=(0, 20)
)


# ============================================================
# CHANGE APPEARANCE
# ============================================================

def change_appearance(
    value
):

    if value == "Dark":

        ctk.set_appearance_mode(
            "dark"
        )

    elif value == "Light":

        ctk.set_appearance_mode(
            "light"
        )

    else:

        ctk.set_appearance_mode(
            "system"
        )


# ============================================================
# PAGE SWITCHING
# ============================================================

def hide_all_pages():

    for page in [
        classifier_page,
        analytics_page,
        history_page,
        model_page,
        settings_page
    ]:

        page.pack_forget()


def show_page(
    page_name
):

    global current_page

    current_page = page_name

    hide_all_pages()

    if page_name == "classifier":

        classifier_page.pack(
            fill="both",
            expand=True,
            padx=25,
            pady=(5, 20)
        )

        page_title.configure(
            text="Email Classification"
        )

        page_description.configure(
            text=(
                "Analyze email content and automatically "
                "identify its most likely intent."
            )
        )

    elif page_name == "analytics":

        analytics_page.pack(
            fill="both",
            expand=True,
            padx=25,
            pady=(5, 20)
        )

        page_title.configure(
            text="Model Analytics"
        )

        page_description.configure(
            text=(
                "Overview of the email intelligence "
                "classification system."
            )
        )

    elif page_name == "history":

        history_page.pack(
            fill="both",
            expand=True,
            padx=25,
            pady=(5, 20)
        )

        page_title.configure(
            text="Classification History"
        )

        page_description.configure(
            text=(
                "Review previously classified emails."
            )
        )

        refresh_history()

    elif page_name == "model":

        model_page.pack(
            fill="both",
            expand=True,
            padx=25,
            pady=(5, 20)
        )

        page_title.configure(
            text="Model Information"
        )

        page_description.configure(
            text=(
                "Technical information about the "
                "machine learning model."
            )
        )

    elif page_name == "settings":

        settings_page.pack(
            fill="both",
            expand=True,
            padx=25,
            pady=(5, 20)
        )

        page_title.configure(
            text="Settings"
        )

        page_description.configure(
            text=(
                "Configure the appearance and application preferences."
            )
        )


# ============================================================
# LOAD DATA
# ============================================================

load_history()


# ============================================================
# INITIAL PAGE
# ============================================================

show_page(
    "classifier"
)


# ============================================================
# START APPLICATION
# ============================================================

app.mainloop()