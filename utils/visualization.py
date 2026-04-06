import os
import pandas as pd
import matplotlib.pyplot as plt


def plot_model_comparison(csv_path="results/metrics.csv"):
    """
    Create bar plots for model comparison
    """
    df = pd.read_csv(csv_path)

    os.makedirs("results/plots", exist_ok=True)

    metrics = ["accuracy", "precision", "recall", "f1"]

    for metric in metrics:
        plt.figure()

        plt.bar(df["model"], df[metric])
        plt.xlabel("Model")
        plt.ylabel(metric.capitalize())
        plt.title(f"{metric.capitalize()} Comparison")

        filepath = f"results/plots/{metric}.png"
        plt.savefig(filepath)

        print(f"📊 Saved plot: {filepath}")

        plt.close()


def plot_confusion_matrix(cm, model_name="model"):
    """
    Plot confusion matrix
    """
    import numpy as np

    os.makedirs("results/plots", exist_ok=True)

    plt.figure()
    plt.imshow(cm)
    plt.title(f"Confusion Matrix - {model_name}")
    plt.colorbar()

    tick_marks = np.arange(len(cm))
    plt.xticks(tick_marks)
    plt.yticks(tick_marks)

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    filepath = f"results/plots/{model_name}_confusion_matrix.png"
    plt.savefig(filepath)

    print(f"📊 Saved plot: {filepath}")

    plt.close()