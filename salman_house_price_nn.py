# Modified by: Salman Ahmed Khan
# Based on tutorial concepts by Joseph Lee (Intuitive Deep Learning)

import numpy as np
from tensorflow.keras.datasets import boston_housing
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

def main():
    print("Loading Boston Housing Dataset...")

    # Load dataset
    (x_train, y_train), (x_test, y_test) = boston_housing.load_data()

    print("Training samples:", x_train.shape[0])
    print("Test samples:", x_test.shape[0])

    # Normalize input features
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    x_train_norm = (x_train - mean) / std
    x_test_norm = (x_test - mean) / std

    # Build Neural Network Model
    model = Sequential()
    model.add(Dense(64, activation='relu', input_shape=(x_train.shape[1],)))
    model.add(Dense(64, activation='relu'))
    model.add(Dense(1))  # Output: predicted price

    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='mse',
                  metrics=['mae'])

    print("\nModel Summary:")
    model.summary()

    # Train model
    history = model.fit(
        x_train_norm, y_train,
        epochs=20,
        batch_size=16,
        validation_split=0.2,
        verbose=1
    )

    # Evaluate model
    test_loss, test_mae = model.evaluate(x_test_norm, y_test, verbose=0)
    print("\nTest Mean Absolute Error (MAE):", test_mae)

if __name__ == "__main__":
    main()
