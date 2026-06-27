# models/train_model.py

import numpy as np

from tensorflow.keras.utils import to_categorical

from preprocessing.tokenizer import (
    load_dataset,
    create_tokenizer,
    save_tokenizer,
)

from preprocessing.sequence_generator import (
    generate_sequences,
)

from preprocessing.pad_sequences import (
    create_training_data,
)

from models.build_model import build_model

from config import (
    EPOCHS,
    BATCH_SIZE,
    MODEL_PATH,
)


def train():

    # Load dataset
    text = load_dataset()

    # Create tokenizer
    tokenizer = create_tokenizer(text)

    # Save tokenizer
    save_tokenizer(tokenizer)

    # Generate sequences
    sequences = generate_sequences(text, tokenizer)

    # Create X and y
    X, y, max_sequence_length = create_training_data(sequences)

    # Vocabulary Size
    vocab_size = len(tokenizer.word_index) + 1

    # One Hot Encode Labels
    y = to_categorical(y, num_classes=vocab_size)

    # Build Model
    model = build_model(vocab_size, max_sequence_length)

    print("=" * 50)
    print("Training Started...")
    print("=" * 50)

    history = model.fit(
        X,
        y,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1,
    )

    # Save Model
    model.save(MODEL_PATH)

    print("\nModel Saved Successfully.")
    print(f"Location : {MODEL_PATH}")

    return history, max_sequence_length