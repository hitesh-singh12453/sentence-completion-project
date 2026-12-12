import numpy as np
import pickle

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences




# Load trained models
lstm_model = load_model("models/lstm_model.h5")
rnn_model = load_model("models/rnn_model.h5")


# Load tokenizer
with open("artifacts/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)


# Load max_len
with open("artifacts/max_len.pkl", "rb") as f:
    max_len = pickle.load(f)


# Create index-to-word mapping
word_index = tokenizer.word_index

index_to_word = {
    index: word
    for word, index in word_index.items()
}


def predictor(model, tokenizer, text, max_len):

    text = text.lower()

    seq = tokenizer.texts_to_sequences([text])[0]

    seq = pad_sequences(
        [seq],
        maxlen=max_len,
        padding="pre"
    )

    pred = model.predict(seq, verbose=0)

    pred_index = np.argmax(pred)

    return index_to_word[pred_index]


def generate_text(model, tokenizer, seed_text, max_len, n_words):

    for _ in range(n_words):

        next_word = predictor(
            model,
            tokenizer,
            seed_text,
            max_len
        )

        if next_word == "":
            break

        seed_text += " " + next_word

    return seed_text

""" 
What this file does
Section	Purpose
Imports	Loads required libraries
load_model()	Loads both trained models
pickle.load()	Loads tokenizer and max length
index_to_word	Converts predicted word IDs back into words
predictor()	Predicts the next word
generate_text()	Repeatedly predicts and appends words
"""