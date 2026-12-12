# Sentence Completion & Text Generation

A Deep Learning project that predicts the next word in a sentence and generates text using SimpleRNN and LSTM neural network architectures.

## Project Overview

This application uses recurrent neural networks to learn patterns from a text dataset and predict the next word based on a user-provided starting phrase.

It includes two trained models:

- **SimpleRNN:** A basic recurrent neural network for sequence learning.
- **LSTM:** A Long Short-Term Memory network designed to learn longer-term dependencies in sequential data.

The trained models are integrated into an interactive Streamlit application.

## Features

- Next-word prediction using Deep Learning.
- Text generation by repeatedly predicting and appending words.
- Two model choices: SimpleRNN and LSTM.
- Text preprocessing and tokenization.
- Saved models and tokenizer for inference.
- Interactive Streamlit interface.

## Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Pickle
- Streamlit
- SimpleRNN
- LSTM

## Project Structure

```text
sentence-completion-project/
│
├── app.py
├── predictor.py
├── requirements.txt
├── README.md
│
├── models/
│   ├── lstm_model.h5
│   └── rnn_model.h5
│
├── artifacts/
│   ├── tokenizer.pkl
│   └── max_len.pkl
│
├── notebooks/
│   └── sentence_completion.ipynb
│
└── screenshots/
```

## Installation and Setup

1. Clone the repository:

```bash
git clone https://github.com/hitesh-singh12453/sentence-completion-project.git
```

2. Navigate to the project directory:

```bash
cd sentence-completion-project
```

3. Create a virtual environment:

```bash
python -m venv venv
```

4. Activate the environment on Windows:

```bash
venv\Scripts\activate
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

Enter a starting phrase, select LSTM or SimpleRNN, choose the number of words, and click **Generate Text**.

## Model Workflow

1. Load and preprocess the text dataset.
2. Tokenize text into numerical sequences.
3. Prepare input sequences for next-word prediction.
4. Train SimpleRNN and LSTM models.
5. Save trained models and tokenizer artifacts.
6. Load the saved models for inference.
7. Predict the next word and generate text iteratively.

## Project Purpose

This project demonstrates practical implementation of recurrent neural networks, sequence modelling, next-word prediction, and deployment of Deep Learning models using Streamlit.