import pandas as pd
import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report

# Find the main project folder
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Load training and testing datasets
train_path = PROJECT_DIR / "data" / "raw" / "train.csv"
test_path = PROJECT_DIR / "data" / "raw" / "test.csv"

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

# Separate text and labels
X_train = train_df["text"]
y_train = train_df["label"]

X_test = test_df["text"]
y_test = test_df["label"]

# Create the machine learning pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2)
    )),
    ("classifier", LinearSVC())
])

# Train the model
print("Training Linear SVM model...")

model.fit(X_train, y_train)

print("Training completed!")

# Evaluate the model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save the trained model
model_dir = PROJECT_DIR / "models"
model_dir.mkdir(parents=True, exist_ok=True)

model_path = model_dir / "text_detector_pipeline.joblib"

joblib.dump(model, model_path)

print("\nModel saved successfully!")
print("Saved at:", model_path)