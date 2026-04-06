import pickle
import os


def save_model(model, filename):
    """
    Save model to disk
    """
    os.makedirs("saved_models", exist_ok=True)

    filepath = os.path.join("saved_models", filename)

    with open(filepath, "wb") as f:
        pickle.dump(model, f)

    print(f"✅ Model saved at: {filepath}")


def load_model(filename):
    """
    Load model from disk
    """
    filepath = os.path.join("saved_models", filename)

    with open(filepath, "rb") as f:
        model = pickle.load(f)

    return model