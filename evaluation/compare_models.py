import os
import pandas as pd

from models.logistic_regression.train import run_training
from models.logistic_regression.skModel import run_sklearn_model

from models.decision_tree.train import train_decision_tree
from models.decision_tree.skModel import train_sklearn_decision_tree

from models.naive_bayes.skModel import train_sklearn_nb
from models.random_forest.train import train_random_forest
from models.random_forest.skModel import train_sklearn_rf

from models.svm.train import train_svm
from models.svm.skModel import train_sklearn_svm

from models.knn.train import train_knn
from models.knn.skModel import train_sklearn_knn
\
from models.naive_bayes.train import train_naive_bayes
from models.naive_bayes.skModel import train_sklearn_nb

from utils.metrics import accuracy, precision, recall, f1_score
from utils.visualization import plot_model_comparison


def evaluate_all_models(X_train, y_train, X_test, y_test):

    results = []

    # ---------------- Logistic Regression ----------------
    y_pred_lr, _, _ = run_training(X_train, X_test, y_train, y_test)
    y_pred_lr_sk = run_sklearn_model(X_train, X_test, y_train, y_test)

    results.append({
        "model": "Logistic_Custom",
        "accuracy": accuracy(y_test, y_pred_lr),
        "precision": precision(y_test, y_pred_lr),
        "recall": recall(y_test, y_pred_lr),
        "f1": f1_score(y_test, y_pred_lr),
    })

    results.append({
        "model": "Logistic_Sklearn",
        "accuracy": accuracy(y_test, y_pred_lr_sk),
        "precision": precision(y_test, y_pred_lr_sk),
        "recall": recall(y_test, y_pred_lr_sk),
        "f1": f1_score(y_test, y_pred_lr_sk),
    })

    # ---------------- Naive Bayes ----------------
    _, y_pred_nb = train_naive_bayes(X_train, y_train, X_test, y_test)
    _, y_pred_nb_sk = train_sklearn_nb(X_train, y_train, X_test, y_test)

    results.append({
        "model": "NaiveBayes_Custom",
        "accuracy": accuracy(y_test, y_pred_nb),
        "precision": precision(y_test, y_pred_nb),
        "recall": recall(y_test, y_pred_nb),
        "f1": f1_score(y_test, y_pred_nb),
    })

    results.append({
        "model": "NaiveBayes_Sklearn",
        "accuracy": accuracy(y_test, y_pred_nb_sk),
        "precision": precision(y_test, y_pred_nb_sk),
        "recall": recall(y_test, y_pred_nb_sk),
        "f1": f1_score(y_test, y_pred_nb_sk),
    })

    # ---------------- KNN ----------------
    _, y_pred_knn = train_knn(X_train, y_train, X_test, y_test)
    _, y_pred_knn_sk = train_sklearn_knn(X_train, y_train, X_test, y_test)

    results.append({
        "model": "KNN_Custom",
        "accuracy": accuracy(y_test, y_pred_knn),
        "precision": precision(y_test, y_pred_knn),
        "recall": recall(y_test, y_pred_knn),
        "f1": f1_score(y_test, y_pred_knn),
    })

    results.append({
        "model": "KNN_Sklearn",
        "accuracy": accuracy(y_test, y_pred_knn_sk),
        "precision": precision(y_test, y_pred_knn_sk),
        "recall": recall(y_test, y_pred_knn_sk),
        "f1": f1_score(y_test, y_pred_knn_sk),
    })


    # ---------------- Decision Tree ----------------
    _, y_pred_dt = train_decision_tree(X_train, y_train, X_test, y_test)
    _, y_pred_dt_sk = train_sklearn_decision_tree(X_train, y_train, X_test, y_test)

    results.append({
        "model": "DecisionTree_Custom",
        "accuracy": accuracy(y_test, y_pred_dt),
        "precision": precision(y_test, y_pred_dt),
        "recall": recall(y_test, y_pred_dt),
        "f1": f1_score(y_test, y_pred_dt),
    })

    results.append({
        "model": "DecisionTree_Sklearn",
        "accuracy": accuracy(y_test, y_pred_dt_sk),
        "precision": precision(y_test, y_pred_dt_sk),
        "recall": recall(y_test, y_pred_dt_sk),
        "f1": f1_score(y_test, y_pred_dt_sk),
    })

    # ---------------- Random Forest ----------------
    _, y_pred_rf = train_random_forest(X_train, y_train, X_test, y_test)
    _, y_pred_rf_sk = train_sklearn_rf(X_train, y_train, X_test, y_test)

    results.append({
        "model": "RandomForest_Custom",
        "accuracy": accuracy(y_test, y_pred_rf),
        "precision": precision(y_test, y_pred_rf),
        "recall": recall(y_test, y_pred_rf),
        "f1": f1_score(y_test, y_pred_rf),
    })

    results.append({
        "model": "RandomForest_Sklearn",
        "accuracy": accuracy(y_test, y_pred_rf_sk),
        "precision": precision(y_test, y_pred_rf_sk),
        "recall": recall(y_test, y_pred_rf_sk),
        "f1": f1_score(y_test, y_pred_rf_sk),
    })

    # ---------------- SVM ----------------
    _, y_pred_svm = train_svm(X_train, y_train, X_test, y_test)
    _, y_pred_svm_sk = train_sklearn_svm(X_train, y_train, X_test, y_test)

    results.append({
        "model": "SVM_Custom",
        "accuracy": accuracy(y_test, y_pred_svm),
        "precision": precision(y_test, y_pred_svm),
        "recall": recall(y_test, y_pred_svm),
        "f1": f1_score(y_test, y_pred_svm),
    })

    results.append({
        "model": "SVM_Sklearn",
        "accuracy": accuracy(y_test, y_pred_svm_sk),
        "precision": precision(y_test, y_pred_svm_sk),
        "recall": recall(y_test, y_pred_svm_sk),
        "f1": f1_score(y_test, y_pred_nb_sk),
    })


    # ---------------- Save Results ----------------
    df = pd.DataFrame(results)

    os.makedirs("results", exist_ok=True)
    df.to_csv("results/metrics.csv", index=False)

    print("\n📁 Metrics saved to results/metrics.csv")

    # ---------------- Visualization ----------------
    plot_model_comparison("results/metrics.csv")

    return df