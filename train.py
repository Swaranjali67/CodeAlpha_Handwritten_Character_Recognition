
import gzip
import numpy as np
from pathlib import Path

DATASET_DIR = Path("dataset")


def load_images(filename):
    file_path = DATASET_DIR / filename

    with gzip.open(file_path, "rb") as file:
        data = file.read()

    images = np.frombuffer(data, dtype=np.uint8, offset=16)
    images = images.reshape(-1, 28, 28)

    return images


def load_labels(filename):
    file_path = DATASET_DIR / filename

    with gzip.open(file_path, "rb") as file:
        data = file.read()

    labels = np.frombuffer(data, dtype=np.uint8, offset=8)

    return labels


def load_emnist_data():
    X_train = load_images("emnist-letters-train-images-idx3-ubyte.gz")
    y_train = load_labels("emnist-letters-train-labels-idx1-ubyte.gz")

    X_test = load_images("emnist-letters-test-images-idx3-ubyte.gz")
    y_test = load_labels("emnist-letters-test-labels-idx1-ubyte.gz")

    # Normalize pixel values
    X_train = X_train.astype("float32") / 255.0
    X_test = X_test.astype("float32") / 255.0

    # Add channel dimension for CNN
    X_train = X_train.reshape(-1, 28, 28, 1)
    X_test = X_test.reshape(-1, 28, 28, 1)

    # EMNIST Letters labels are 1 to 26.
    # Convert them to 0 to 25 for model training.
    y_train = y_train - 1
    y_test = y_test - 1

    return X_train, y_train, X_test, y_test


def build_model():
    import tensorflow as tf
    from tensorflow.keras import layers, models

    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),

        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),

        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),

        layers.Dense(26, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_emnist_data()

    print("Dataset loaded successfully!")

    model = build_model()
    model.summary()

    print("\nStarting CNN model training...")

    history = model.fit(
        X_train,
        y_train,
        epochs=10,
        batch_size=128,
        validation_split=0.1
    )

    print("\nEvaluating model...")

    test_loss, test_accuracy = model.evaluate(X_test, y_test)

    print("\nTest Accuracy:", round(test_accuracy * 100, 2), "%")

    model.save("models/handwritten_character_model.keras")

    print("\nModel saved successfully!")
