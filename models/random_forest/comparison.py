from models.random_forest.train import train_random_forest
from models.random_forest.skModel import train_sklearn_rf


def compare_random_forest(X_train, y_train, X_test, y_test):

    print("\n==============================")
    print(" Random Forest Comparison")
    print("==============================")

    # Custom model
#variable custom_model is not accessed at compile time but is needed for the function to work, so we ignore the unused variable warning
    custom_model, y_pred_custom = train_random_forest(
        X_train, y_train, X_test, y_test
    )

    # Sklearn model
    sk_model, y_pred_sk = train_sklearn_rf(
        X_train, y_train, X_test, y_test
    )

    return {
        "custom": y_pred_custom,
        "sklearn": y_pred_sk
    }