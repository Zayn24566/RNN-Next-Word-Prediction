# app.py

from models.train_model import train
from models.predict import (
    load_trained_model,
    load_tokenizer,
    predict_next_word,
)


def main():

    print("=" * 50)
    print("RNN NEXT WORD PREDICTION")
    print("=" * 50)

    print("\nTraining model...\n")

    history, max_sequence_length = train()

    print("\nTraining Completed Successfully.")

    model = load_trained_model()
    tokenizer = load_tokenizer()

    print("\nType 'exit' to quit.\n")

    while True:

        text = input("Enter Text: ").strip().lower()

        if text == "exit":
            print("Goodbye!")
            break

        if not text:
            print("Please enter some text.\n")
            continue

        predicted_word = predict_next_word(
            text=text,
            model=model,
            tokenizer=tokenizer,
            max_sequence_length=max_sequence_length,
        )

        print(f"Predicted Word: {predicted_word}\n")


if __name__ == "__main__":
    main()
    