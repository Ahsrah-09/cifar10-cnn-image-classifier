"""CIFAR-10 CNN: the notebook's model as a script, plus an optional improved variant.

Usage:
  python train_cnn.py                    # notebook model, 10 epochs
  python train_cnn.py --improved         # adds augmentation, batch norm and dropout (extra)
  python train_cnn.py --smoke-test       # tiny run on random data, to check the code works

The notebook model gets 70.8% on the 10,000 test images (its own log). The improved
variant is an extra suggestion and was NOT benchmarked, so its accuracy is unknown.
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import datasets, layers, models

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]


def baseline_model():
    """Exactly the notebook's architecture (122,570 parameters)."""
    return models.Sequential([
        layers.Input((32, 32, 3)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dense(10),
    ])


def improved_model():
    """Extra: augmentation, batch normalisation and dropout (not benchmarked)."""
    return models.Sequential([
        layers.Input((32, 32, 3)),
        layers.RandomFlip("horizontal"),
        layers.RandomTranslation(0.1, 0.1),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dropout(0.4),
        layers.Dense(128, activation="relu"),
        layers.Dense(10),
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--improved", action="store_true")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:  # random data, only checks that the code runs
        rng = np.random.default_rng(0)
        train_x, train_y = rng.random((256, 32, 32, 3)), rng.integers(0, 10, (256, 1))
        test_x, test_y = rng.random((64, 32, 32, 3)), rng.integers(0, 10, (64, 1))
        args.epochs = 1
    else:
        (train_x, train_y), (test_x, test_y) = datasets.cifar10.load_data()
        train_x, test_x = train_x / 255.0, test_x / 255.0  # pixels to 0..1

    model = improved_model() if args.improved else baseline_model()
    model.summary()
    model.compile(optimizer="adam",
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["accuracy"])
    history = model.fit(train_x, train_y, epochs=args.epochs, validation_data=(test_x, test_y))
    loss, acc = model.evaluate(test_x, test_y, verbose=0)
    print(f"Test accuracy: {acc:.4f}")

    plt.plot(history.history["accuracy"], label="train accuracy")
    plt.plot(history.history["val_accuracy"], label="validation accuracy")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend(loc="lower right")
    plt.savefig("training_curves.png", dpi=150)
    model.save("cifar10_cnn.keras")


if __name__ == "__main__":
    main()
