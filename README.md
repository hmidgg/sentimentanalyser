# Sentiment Analyzer

A modular movie-review sentiment analysis pipeline built with Python, spaCy, scikit-learn, and Streamlit. It preprocesses review text with negation preservation, extracts unigram and bigram TF-IDF features, and classifies reviews as **positive** or **negative** using Logistic Regression.

## Key Highlights

- **Modular ML Pipeline:** Separated preprocessing (`src/preprocess.py`), training (`src/train.py`), evaluation & error analysis (`src/evaluate.py`), and inference (`src/predict.py`).
- **Negation-Aware Text Cleaning:** Strips HTML tags and URLs, applies spaCy (`en_core_web_sm`) lemmatization, and preserves negation cues (`no`, `not`, `nor`, `never`, `n't`).
- **Error Analysis Built-In:** Inspects confusion matrix and top high-confidence mistakes to understand edge cases like sarcasm, irony, and contrast clauses.
- **Interactive UI:** Streamlit web app (`app.py`) for testing reviews with prediction probabilities.

## Model Performance

Evaluated on **25,000 IMDB movie reviews** (80/20 stratified split; 5,000 evaluation samples):

| Metric | Negative | Positive | Macro / Overall |
| --- | --- | --- | --- |
| **Precision** | `0.90` | `0.88` | `0.89` |
| **Recall** | `0.87` | `0.91` | `0.89` |
| **F1-Score** | `0.89` | `0.89` | **`0.8910` (Macro F1)** |

### Error Analysis Takeaways

Most high-confidence errors (`545 / 5,000`) occur on reviews involving **sarcasm / irony**, **"so bad it's good" humor**, or **strong contrast / expectation shifts** (e.g., praising a movie after listing negative tropes or plot setup), which bag-of-words / TF-IDF features handle less nuancedly than contextual Transformer models.

## Project Structure

```text
sentiment_nlp/
├── app.py                         # Streamlit interactive web application
├── config.py                      # Paths, sampling, split, and TF-IDF configuration
├── requirements.txt               # Python dependencies
├── .gitignore                     # Ignores datasets, trained artifacts, and cache
├── artifacts/                     # Trained model & vectorizer (.joblib, gitignored)
├── data/
│   ├── raw/reviews.csv            # Raw input dataset (gitignored)
│   └── processed/clean.csv        # Cleaned & lemmatized dataset (generated)
└── src/
    ├── __init__.py
    ├── preprocess.py              # Text cleaning & spaCy lemmatization
    ├── train.py                   # TF-IDF + LogisticRegression training pipeline
    ├── evaluate.py                # Metrics, confusion matrix & error analysis
    └── predict.py                 # Inference helper for single & batch texts
```

## Setup

Use Python 3.9+ and create an isolated environment (e.g., pyenv or venv):

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m spacy download en_core_web_sm
```

## Dataset & Training

Place your dataset at data/raw/reviews.csv with the following columns:

| Column | Description |
| --- | --- |
| `text` | Raw review text |
| `label` | Sentiment label (positive or negative) |

Run training from the project root:

```bash
python3 -m src.train
```

## Evaluation

Run evaluation after training to inspect metrics and high-confidence errors:

```bash
python3 -m src.evaluate
```

## Run the App

Once artifacts are generated in artifacts/, launch the Streamlit interface:

```bash
streamlit run app.py
```