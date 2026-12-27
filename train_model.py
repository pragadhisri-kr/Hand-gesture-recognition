import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from utils import GESTURES

data = pd.read_csv("data/gestures.csv", header=None)
X = data.iloc[:, 1:]
y = data.iloc[:, 0]

print("Samples per gesture:")
print(y.map(lambda i: GESTURES[i]).value_counts(), "\n")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, pred):.3f}\n")
print(classification_report(y_test, pred, target_names=GESTURES))
print("Confusion matrix:")
print(confusion_matrix(y_test, pred))

os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/gesture_model.pkl")
print("\nSaved model/gesture_model.pkl")
