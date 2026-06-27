# preprocessing/pad_sequences.py

import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences


def create_training_data(input_sequences):
    """
    Pad input sequences and split them into features (X)
    and labels (y).
    """

    max_sequence_length = max(len(sequence) for sequence in input_sequences)

    padded_sequences = pad_sequences(
        input_sequences,
        maxlen=max_sequence_length,
        padding="pre",
    )

    X = padded_sequences[:, :-1]
    y = padded_sequences[:, -1]

    return X, y, max_sequence_length


def one_hot_encode_labels(y, vocab_size):
    """
    Convert labels into one-hot encoded vectors.
    """

    y = np.eye(vocab_size)[y]

    return y