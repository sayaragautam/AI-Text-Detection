import joblib
from pathlib import Path

# Find the project folder
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Find the saved model
MODEL_PATH = PROJECT_DIR / "models" / "text_detector_pipeline.joblib"

# Load the trained model
model = joblib.load(MODEL_PATH)


def predict_text(text):
    """
    Predict whether text is likely human-written or AI-generated.
    """

    prediction = model.predict([text])[0]

    if prediction == 0:
        return "Likely Human-Written"
    else:
        return "Likely AI-Generated"


# Test the prediction function
if __name__ == "__main__":
    sample_text = "Artificial intelligence is changing the way people learn and work."

    result = predict_text(sample_text)

    print("Input Text:", sample_text)
    print("Prediction:", result)