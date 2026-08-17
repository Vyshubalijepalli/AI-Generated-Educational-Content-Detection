import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("datasets/code_data.csv")

X = df["content"]
y = df["label"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Character-level TF-IDF for code
vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 6), max_features=12000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Base model
svm = LinearSVC()

# Calibration (probability output)
model = CalibratedClassifierCV(svm, method="sigmoid")
model.fit(X_train_vec, y_train)

# Evaluate
y_pred = model.predict(X_test_vec)
acc = accuracy_score(y_test, y_pred)

print("Code Model Accuracy:", acc)
print(classification_report(y_test, y_pred))

# Save
joblib.dump(model, "models/code_model.pkl")
joblib.dump(vectorizer, "models/code_vectorizer.pkl")

print("Code model saved successfully!")