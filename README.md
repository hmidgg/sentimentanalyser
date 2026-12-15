# Sentiment Analyzer

A movie-review sentiment analyzer built with Python, spaCy, scikit-learn, and
Streamlit. It cleans review text, converts it to TF-IDF features, and predicts
whether a review is **positive** or **negative**.

## Features

- Interactive Streamlit app for analyzing a review.
- spaCy-based text cleaning, including lemmatization and preserving negation.
- TF-IDF features with unigrams and bigrams.
- Logistic regression classifier with prediction confidence.
- Training and evaluation scripts for the machine-learning pipeline.

## Project structure

```text
sentiment_nlp/
├── app.py                         # Streamlit interface
├── config.py                      # Data, artifact, and training settings
├── requirements.txt
├── artifacts/
│   ├── sentiment_model.joblib     # Trained classifier
│   ├── tfidf_vectorizer.joblib    # Fitted TF-IDF vectorizer
│   └── test_split.joblib          # Saved test data for evaluation
├── data/
│   ├── raw/reviews.csv            # Input dataset for training
│   └── processed/clean.csv        # Preprocessed dataset (generated)
└── src/
    ├── evaluate.py                # Evaluate saved model artifacts
    ├── ingest.py
    ├── predict.py                 # Prediction helper
    ├── preprocess.py              # Text cleaning
    └── train.py                   # Train and save model artifacts
```

## Setup

Use Python 3.9 or newer. From the project directory, create and activate a
virtual environment, then install the dependencies and spaCy English model:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.

## Run the app

The repository includes trained model artifacts, so after completing setup you
can launch the app without training:

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit, enter a review, and select **Analyze
Sentiment**.

## Train the model

Training requires `data/raw/reviews.csv` with these columns:

| Column | Description |
| --- | --- |
| `text` | Review text |
| `label` | Sentiment label: `positive` or `negative` |

Run the training pipeline from the project directory:

```bash
python -m src.train
```

The script cleans the text, makes a stratified train/test split, fits the
TF-IDF vectorizer and logistic regression model, prints the test-set macro
F1-score, and saves the processed data and model artifacts.

## Evaluate the model

After training (or when the corresponding artifacts are available), run:

```bash
python -m src.evaluate
```

This prints a classification report, confusion matrix, and examples of
high-confidence incorrect predictions.

