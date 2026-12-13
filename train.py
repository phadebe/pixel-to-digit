from pathlib import Path

import joblib
from sklearn import datasets, linear_model, model_selection, pipeline, preprocessing

MODEL_PATH = Path("models/model.joblib")


def train():
    print("Loading MNIST dataset...")

    mnist = datasets.fetch_openml(
        name="mnist_784",
        version=1,
        as_frame=False,
    )

    X, y = mnist.data, mnist.target

    X_train, X_test, y_train, y_test = model_selection.train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    pipe = pipeline.make_pipeline(
        preprocessing.StandardScaler(),
        linear_model.LogisticRegression(
            solver="lbfgs",
            max_iter=1000,
        ),
    )

    print("Training model...")
    pipe.fit(X_train, y_train)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipe, MODEL_PATH)

    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    train()
