from sklearn.ensemble import RandomForestClassifier
from utils.metrics import accuracy, precision, recall, f1_score


def train_sklearn_rf(X_train, y_train, X_test, y_test):

    model = RandomForestClassifier(n_estimators=10, max_depth=5, random_state=42)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy(y_test, y_pred)
    prec = precision(y_test, y_pred)
    rec = recall(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("\n🌲 Random Forest Results (Sklearn)")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    return model, y_pred