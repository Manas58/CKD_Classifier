from utils.metrics import accuracy, precision, recall, f1_score

def compare_models(y_test, y_pred_custom, y_pred_sklearn):

    results = {
        "Custom": {
            "Accuracy": accuracy(y_test, y_pred_custom),
            "Precision": precision(y_test, y_pred_custom),
            "Recall": recall(y_test, y_pred_custom),
            "F1": f1_score(y_test, y_pred_custom),
        },
        "Sklearn": {
            "Accuracy": accuracy(y_test, y_pred_sklearn),
            "Precision": precision(y_test, y_pred_sklearn),
            "Recall": recall(y_test, y_pred_sklearn),
            "F1": f1_score(y_test, y_pred_sklearn),
        }
    }

    return results