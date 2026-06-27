# models/build_model.py

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense


def build_model(vocab_size, max_sequence_length):
    """
    Build and compile the LSTM model.
    """

    model = Sequential()

    model.add(
        Embedding(
            input_dim=vocab_size,
            output_dim=64,
            input_length=max_sequence_length - 1,
        )
    )

    model.add(
        LSTM(
            units=100,
        )
    )

    model.add(
        Dense(
            units=vocab_size,
            activation="softmax",
        )
    )

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model