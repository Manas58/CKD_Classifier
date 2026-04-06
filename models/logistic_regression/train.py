import pandas as pd
from preprocessing.feature_engineering import process_data
from .myModel import train, predict #for run_training
import pickle

def save_model(w, b, path="models/logistic_regression/model.pkl"):
    with open(path, "wb") as f:
        pickle.dump({"w": w, "b": b}, f)


def load_model(path="models/logistic_regression/model.pkl"):
    with open(path, "rb") as f:
        model = pickle.load(f)
    return model["w"], model["b"]


def run_training(X_train, X_test, y_train, y_test):

    # Convert to numpy
    X_train_np = X_train.values
    y_train_np = y_train.values
    X_test_np = X_test.values

    # Train model
    w, b, costs = train(X_train_np, y_train_np)
    save_model(w, b)

    # Predict
    y_pred = predict(X_test_np, w, b)

    return y_pred, y_test, costs


# Load data
df = pd.read_csv("data/cleaned_ckd.csv")

# Process
X_train, X_test, y_train, y_test = process_data(df)

# Train + Predict
y_pred, y_test, costs = run_training(X_train, X_test, y_train, y_test)

print("Predictions:", y_pred[:10])
