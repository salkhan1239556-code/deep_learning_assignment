# Modified by: Salman Ahmed Khan
# Based on tutorial concepts by Joseph Lee (Intuitive Deep Learning)

import numpy as np
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam

def main():
    print("Loading MNIST dataset...")

    # Load dataset
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    # Reshape and normalize
    x_train = x_train.reshape((x_train.shape[0], 28, 28, 1)).astype("float32") / 255
    x_test = x_test.reshape((x_test.shape[0], 28, 28, 1)).astype("float32") / 255

    # One-hot encode labels
    y_train_cat = to_categorical(y_train, 10)
    y_test_cat = to_categorical(y_test, 10)

    # Build CNN model
    model = Sequential()
    model.add(Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)))
    model.add(MaxPooling2D((2, 2)))
    model.add(Conv2D(64, (3, 3), activation="relu"))
    model.add(MaxPooling2D((2, 2)))
    model.add(Flatten())
    model.add(Dense(64, activation="relu"))
    model.add(Dense(10, activation="softmax"))

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    print("\nModel Summary:")
    model.summary()

    # Train model
    model.fit(
        x_train, y_train_cat,
        epochs=3,
        batch_size=64,
        validation_split=0.1,
        verbose=1
    )

    # Evaluate model
    test_loss, test_acc = model.evaluate(x_test, y_test_cat, verbose=0)
    print("\nTest accuracy:", test_acc)

if __name__ == "__main__":
    main()
