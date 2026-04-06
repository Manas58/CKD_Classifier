import numpy as np
from models.decision_tree.myModel import DecisionTree
from utils.metrics import accuracy, precision, recall, f1_score


def train_decision_tree(X_train, y_train, X_test, y_test):

    model = DecisionTree(max_depth=5)

    X_train = X_train.values
    X_test = X_test.values
    y_train = y_train.values
    y_test = y_test.values
    # Train
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)

    # Metrics
    acc = accuracy(y_test, y_pred)
    prec = precision(y_test, y_pred)
    rec = recall(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("\n🌳 Decision Tree Results (Custom)")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    return model, y_pred