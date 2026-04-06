from models.svm.train import train_svm
from models.svm.skModel import train_sklearn_svm


def compare_svm(X_train, y_train, X_test, y_test):

    print("\n==============================")
    print(" SVM Comparison")
    print("==============================")

    _, y_pred_custom = train_svm(X_train, y_train, X_test, y_test)
    _, y_pred_sk = train_sklearn_svm(X_train, y_train, X_test, y_test)

    return {
        "custom": y_pred_custom,
        "sklearn": y_pred_sk
    }