# models/predict.py

import pickle

import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

from config import (
    MODEL_PATH,
    TOKENIZER_PATH,
)


def load_trained_model():
    """
    Load trained model.
    """

    model = load_model(MODEL_PATH)

    return model


def load_tokenizer():
    """
    Load saved tokenizer.
    """

    with open(TOKENIZER_PATH, "rb") as file:
        tokenizer = pickle.load(file)

    return tokenizer


def predict_next_word(
    text,
    model,
    tokenizer,
    max_sequence_length,
):
    """
    Predict next word.
    """

    token_list = tokenizer.texts_to_sequences([text])[0]

    token_list = pad_sequences(
        [token_list],
        maxlen=max_sequence_length - 1,
        padding="pre",
    )

    prediction = model.predict(
        token_list,
        verbose=0,
    )

    predicted_index = np.argmax(prediction)

    predicted_word = ""

    for word, index in tokenizer.word_index.items():

        if index == predicted_index:
            predicted_word = word
            break

    return predicted_word