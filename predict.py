from pathlib import Path

import joblib
import numpy as np

MODEL_PATH = Path("models/model.joblib")


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run train.py first.")

    return joblib.load(MODEL_PATH)


def predict(model, image: np.ndarray) -> int:
    image = image.reshape(1, 784)

    prediction = model.predict(image)

    return int(prediction[0])
