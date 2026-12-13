# This file trains the final model and saves it.
# Run it from the project folder:  python src/train.py

import joblib
from pathlib import Path

from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

from data import load_clean_data
from features import create_vectorizer

# Find the main project folder
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Load the cleaned data
train_df, test_df = load_clean_data()

X_train = train_df["text"]
y_train = train_df["label"]

X_test = test_df["text"]
y_test = test_df["label"]

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Baseline: always guess the most common label in the training data
most_common_label = y_train.mode()[0]
baseline_pred = [most_common_label] * len(y_test)
baseline_accuracy = accuracy_score(y_test, baseline_pred)

# Final model: TF-IDF + Logistic Regression
BEST_C = 10
# C = BEST_C was chosen using a validation set in notebooks/02_modeling.ipynb
model = make_pipeline(
    create_vectorizer(),
    LogisticRegression(C=BEST_C, max_iter=1000)
)

print("\nTraining Logistic Regression model...")
model.fit(X_train, y_train)
print("Training completed!")

# Evaluate on the test data
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\nBaseline Accuracy:", round(baseline_accuracy * 100, 2), "%")
print("Model Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save the model (TF-IDF and Logistic Regression are saved together)
model_dir = PROJECT_DIR / "models"
model_dir.mkdir(parents=True, exist_ok=True)

model_path = model_dir / "text_detector_pipeline.joblib"
joblib.dump(model, model_path)

print("Model saved at:", model_path)
