# train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib

# Step 1: Load dataset (here we use sklearn’s breast cancer dataset)
from sklearn.datasets import load_breast_cancer
data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

# Step 2: Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 3: Train a model
model = LogisticRegression(max_iter=10000)
model.fit(X_train, y_train)

# Step 4: Evaluate accuracy
accuracy = model.score(X_test, y_test)
print(f"Model accuracy: {accuracy:.2f}")

# Step 5: Save the trained model
joblib.dump(model, "ml_model.pkl")
joblib.dump(data.feature_names, "features.pkl")
print("Model saved successfully.")
