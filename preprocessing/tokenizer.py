# preprocessing/tokenizer.py

import pickle

from tensorflow.keras.preprocessing.text import Tokenizer

from config import DATASET_PATH, TOKENIZER_PATH


def load_dataset():
    """Read text dataset."""

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        text = file.read()

    return text


def create_tokenizer(text):
    """Create and fit tokenizer."""

    tokenizer = Tokenizer()

    tokenizer.fit_on_texts([text])

    return tokenizer


def save_tokenizer(tokenizer):
    """Save tokenizer."""

    with open(TOKENIZER_PATH, "wb") as file:
        pickle.dump(tokenizer, file)


def main():

    text = load_dataset()

    tokenizer = create_tokenizer(text)

    save_tokenizer(tokenizer)

    print("=" * 50)
    print("Tokenizer Created Successfully")
    print("=" * 50)

    print(f"Vocabulary Size : {len(tokenizer.word_index)}")

    print("\nFirst 10 Words\n")

    for word, index in list(tokenizer.word_index.items())[:10]:
        print(f"{word:<20} -> {index}")


if __name__ == "__main__":
    main()
    