
import streamlit as st

from predictor import (
    lstm_model,
    rnn_model,
    tokenizer,
    max_len,
    generate_text
)

# Page configuration
st.set_page_config(
    page_title="Sentence Completion App",
    page_icon="✍️",
    layout="centered"
)

# App title
st.title("✍️ Sentence Completion & Text Generation")

st.write(
    "Generate text using Deep Learning models trained on a quotes dataset."
)

st.divider()

# User input
seed_text = st.text_input(
    "Enter your starting phrase",
    placeholder="Example: what are you"
)

# Model selection
model_choice = st.selectbox(
    "Choose your model",
    ["LSTM", "SimpleRNN"]
)

# Number of words
n_words = st.slider(
    "Number of words to generate",
    min_value=1,
    max_value=30,
    value=10
)

# Generate button
if st.button("Generate Text", type="primary"):

    if not seed_text.strip():
        st.warning("Please enter a starting phrase.")

    else:
        selected_model = (
            lstm_model if model_choice == "LSTM"
            else rnn_model
        )

        with st.spinner("Generating text..."):

            result = generate_text(
                selected_model,
                tokenizer,
                seed_text,
                max_len,
                n_words
            )

        st.subheader("Generated Text")
        st.success(result)
