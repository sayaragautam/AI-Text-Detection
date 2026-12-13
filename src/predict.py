# This file loads the saved model and makes predictions.
# The app uses the predict_text function from here.

import joblib
from pathlib import Path

# Find the project folder
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Load the trained model
MODEL_PATH = PROJECT_DIR / "models" / "text_detector_pipeline.joblib"
model = joblib.load(MODEL_PATH)


def predict_text(text):
    # predict_proba gives [probability of human, probability of AI]
    probabilities = model.predict_proba([text])[0]
    ai_probability = probabilities[1]

    if ai_probability >= 0.5:
        label = "Likely AI-Generated"
    else:
        label = "Likely Human-Written"

    return label, ai_probability


# Test the prediction function
if __name__ == "__main__":
    sample_text = "Artificial intelligence is changing the way people learn and work."

    label, ai_probability = predict_text(sample_text)

    print("Input Text:", sample_text)
    print("Prediction:", label)
    print("AI Probability:", round(ai_probability * 100, 2), "%")
