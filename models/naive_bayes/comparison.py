from models.naive_bayes.train import train_naive_bayes
from models.naive_bayes.skModel import train_sklearn_nb


def compare_naive_bayes(X_train, y_train, X_test, y_test):

    print("\n==============================")
    print(" Naive Bayes Comparison")
    print("==============================")

    _, y_pred_custom = train_naive_bayes(X_train, y_train, X_test, y_test)
    _, y_pred_sk = train_sklearn_nb(X_train, y_train, X_test, y_test)

    return {
        "custom": y_pred_custom,
        "sklearn": y_pred_sk
    }