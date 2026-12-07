import os
import joblib

# ---------------------------------------------------------
# PATH CONFIGURATION
# ---------------------------------------------------------
# This file is inside the "src" folder.
# Project structure:
# project/
#   model/email_intent_svm.pkl
#   src/predict_engine.py

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "email_intent_svm.pkl")


# ---------------------------------------------------------
# LOAD TRAINED MODEL
# ---------------------------------------------------------
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Trained model not found. Expected model at: " + MODEL_PATH
    )

model = joblib.load(MODEL_PATH)


# ---------------------------------------------------------
# PREDICT EMAIL INTENT
# ---------------------------------------------------------
def predict_email(email_text):
    """
    Predict the intent of an email.

    Args:
        email_text (str): Email text supplied by the GUI.

    Returns:
        dict: {
            "intent": predicted category,
            "confidence": top prediction confidence (percentage),
            "top_predictions": top 3 categories and confidence values
        }

    The return keys are kept compatible with the existing GUI.
    """

    # Check empty or invalid input
    if not isinstance(email_text, str) or not email_text.strip():
        return None

    email_text = email_text.strip()

    # Predict category
    prediction = model.predict([email_text])[0]

    # Get class probabilities
    if not hasattr(model, "predict_proba"):
        raise AttributeError(
            "The loaded model does not support predict_proba(). "
            "Please retrain it using the calibrated training script."
        )

    probabilities = model.predict_proba([email_text])[0]
    classes = model.classes_

    # Sort categories from highest to lowest probability
    ranked_indices = probabilities.argsort()[::-1]

    # Keep the top 3 predictions (or fewer if model has fewer classes)
    top_predictions = []
    for index in ranked_indices[:3]:
        top_predictions.append({
            "intent": str(classes[index]),
            "confidence": float(probabilities[index] * 100)
        })

    # Confidence of the highest-ranked prediction
    final_confidence = top_predictions[0]["confidence"]

    return {
        "intent": str(prediction),
        "confidence": final_confidence,
        "top_predictions": top_predictions
    }


# ---------------------------------------------------------
# DIRECT TEST
# ---------------------------------------------------------
if __name__ == "__main__":
    test_email = (
        "Subject: Damaged product received\n"
        "Body: I received a damaged product and would like "
        "to request a replacement."
    )

    result = predict_email(test_email)

    if result is None:
        print("Please provide a valid email.")
    else:
        print("\nPredicted Intent :", result["intent"])
        print("Confidence       : {:.2f}%".format(result["confidence"]))
        print("\nTop Predictions:")
        for item in result["top_predictions"]:
            print(
                "{} : {:.2f}%".format(
                    item["intent"], item["confidence"]
                )
            )
