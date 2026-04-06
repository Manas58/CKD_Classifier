from models.random_forest.myModel import RandomForest
from utils.metrics import accuracy, precision, recall, f1_score


def train_random_forest(X_train, y_train, X_test, y_test):

    model = RandomForest(n_trees=10, max_depth=5)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy(y_test, y_pred)
    prec = precision(y_test, y_pred)
    rec = recall(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("\n🌲 Random Forest Results (Custom)")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    return model, y_pred