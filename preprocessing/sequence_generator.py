# preprocessing/sequence_generator.py

import pickle

from tensorflow.keras.preprocessing.sequence import pad_sequences

from config import DATASET_PATH, TOKENIZER_PATH


def load_dataset():
    """Load dataset from file."""

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        return file.read()


def load_tokenizer():
    """Load saved tokenizer."""

    with open(TOKENIZER_PATH, "rb") as file:
        return pickle.load(file)


def generate_sequences(text, tokenizer):
    """Generate input sequences."""

    input_sequences = []

    for line in text.split("\n"):

        token_list = tokenizer.texts_to_sequences([line])[0]

        for i in range(1, len(token_list)):
            sequence = token_list[: i + 1]
            input_sequences.append(sequence)

    return input_sequences


def pad_input_sequences(sequences):
    """Pad sequences."""

    max_sequence_length = max(len(seq) for seq in sequences)

    padded_sequences = pad_sequences(
        sequences,
        maxlen=max_sequence_length,
        padding="pre",
    )

    return padded_sequences, max_sequence_length


def main():

    text = load_dataset()

    tokenizer = load_tokenizer()

    sequences = generate_sequences(text, tokenizer)

    padded_sequences, max_length = pad_input_sequences(sequences)

    print("=" * 50)
    print("Sequences Generated Successfully")
    print("=" * 50)

    print(f"Total Sequences : {len(padded_sequences)}")
    print(f"Max Length      : {max_length}")

    print("\nFirst 5 Sequences\n")

    for sequence in padded_sequences[:5]:
        print(sequence)


if __name__ == "__main__":
    main()