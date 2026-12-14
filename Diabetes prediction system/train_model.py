import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# Load dataset
data = pd.read_csv("diabetes_prediction_dataset.csv")


# Encode gender
gender_encoder = LabelEncoder()
data["gender"] = gender_encoder.fit_transform(data["gender"])


# Encode smoking history
smoking_encoder = LabelEncoder()
data["smoking_history"] = smoking_encoder.fit_transform(
    data["smoking_history"]
)


# Split features and target
X = data.drop("diabetes", axis=1)
Y = data["diabetes"]


# Split dataset
X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)


# Create model
model = LogisticRegression(max_iter=1000)


# Train
model.fit(X_train, Y_train)


# Test accuracy
prediction = model.predict(X_test)

accuracy = accuracy_score(
    Y_test,
    prediction
)

print("Accuracy:", accuracy)


# Save model + encoders
pickle.dump(
    {
        "model": model,
        "gender_encoder": gender_encoder,
        "smoking_encoder": smoking_encoder
    },
    open("diabetes_model.pkl","wb")
)


print("Model saved!")