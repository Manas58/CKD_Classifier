from models.knn.train import train_knn
from models.knn.skModel import train_sklearn_knn


def compare_knn(X_train, y_train, X_test, y_test):

    print("\n==============================")
    print(" KNN Comparison")
    print("==============================")

    _, y_pred_custom = train_knn(X_train, y_train, X_test, y_test)
    _, y_pred_sk = train_sklearn_knn(X_train, y_train, X_test, y_test)

    return {
        "custom": y_pred_custom,
        "sklearn": y_pred_sk
    }