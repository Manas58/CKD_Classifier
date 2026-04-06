from models.decision_tree.train import train_decision_tree
from models.decision_tree.skModel import train_sklearn_decision_tree


def compare_decision_tree(X_train, y_train, X_test, y_test):

    print("\n==============================")
    print(" Decision Tree Comparison")
    print("==============================")

    # Custom model
    custom_model, y_pred_custom = train_decision_tree(
        X_train, y_train, X_test, y_test
    )

    # Sklearn model
    sk_model, y_pred_sk = train_sklearn_decision_tree(
        X_train, y_train, X_test, y_test
    )

    return {
        "custom": y_pred_custom,
        "sklearn": y_pred_sk
    }