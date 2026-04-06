from utils.data_loader import load_data
from preprocessing.feature_engineering import process_data
from evaluation.compare_models import evaluate_all_models


def main():
    # ---------------- Load Data ----------------
    df = load_data("data/cleaned_ckd.csv")

    # ---------------- Preprocess ----------------
    X_train, X_test, y_train, y_test = process_data(df)

    # ---------------- Evaluate All Models ----------------
    results_df = evaluate_all_models(
        X_train, y_train, X_test, y_test
    )

    # ---------------- Display Final Results ----------------
    print("\n==============================")
    print(" FINAL MODEL COMPARISON")
    print("==============================")

    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()