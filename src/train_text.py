import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("datasets/text_data.csv")

X = df["content"]
y = df["label"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# TF-IDF
vectorizer = TfidfVectorizer(stop_words="english", max_features=8000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Base model
svm = LinearSVC()

# Calibration (to get probability output)
model = CalibratedClassifierCV(svm, method="sigmoid")
model.fit(X_train_vec, y_train)

# Evaluate
y_pred = model.predict(X_test_vec)
acc = accuracy_score(y_test, y_pred)

print("Text Model Accuracy:", acc)
print(classification_report(y_test, y_pred))

# Save
joblib.dump(model, "models/text_model.pkl")
joblib.dump(vectorizer, "models/text_vectorizer.pkl")

print("Text model saved successfully!")