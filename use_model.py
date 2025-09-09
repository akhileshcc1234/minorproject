# use_model.py
import joblib
import numpy as np

# Load the trained model and features
model = joblib.load("ml_model.pkl")
features = joblib.load("features.pkl")

print("Enter values for the following features:")
user_input = []
for feature in features[:5]:  # only ask first 5 features for simplicity
    val = float(input(f"{feature}: "))
    user_input.append(val)

# Fill missing features with zeros (demo purpose)
while len(user_input) < len(features):
    user_input.append(0.0)

# Convert to numpy and reshape
user_input = np.array(user_input).reshape(1, -1)

# Predict
prediction = model.predict(user_input)

if prediction[0] == 0:
    print("Prediction: Malignant")
else:
    print("Prediction: Benign")