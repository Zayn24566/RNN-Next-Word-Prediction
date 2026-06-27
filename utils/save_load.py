# utils/save_load.py

import pickle

from tensorflow.keras.models import load_model


def save_tokenizer(tokenizer, path):
    """
    Save tokenizer to disk.
    """
    with open(path, "wb") as file:
        pickle.dump(tokenizer, file)


def load_tokenizer(path):
    """
    Load tokenizer from disk.
    """
    with open(path, "rb") as file:
        tokenizer = pickle.load(file)

    return tokenizer


def save_model(model, path):
    """
    Save trained model.
    """
    model.save(path)


def load_saved_model(path):
    """
    Load trained model.
    """
    return load_model(path)