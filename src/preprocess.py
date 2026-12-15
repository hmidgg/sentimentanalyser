import re
import spacy

from spacy.cli import download as spacy_download

MODEL_NAME = "en_core_web_sm"
try:
    nlp = spacy.load(MODEL_NAME, disable=["parser", "ner"])
except OSError:
    spacy_download(MODEL_NAME)
    nlp = spacy.load(MODEL_NAME, disable=["parser", "ner"])

# Preserve negation words so sentiment polarity is not inverted
NEGATION_WORDS = {"no", "not", "nor", "never", "n't"}
STOPWORDS = nlp.Defaults.stop_words - NEGATION_WORDS


def clean_text(text: str) -> str:
    """Clean raw review text and lemmatize tokens while keeping negations."""
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)          # Remove HTML tags such as <br />
    text = re.sub(r"http\S+|www\S+", " ", text)   # Remove URLs
    text = re.sub(r"[^a-z\s']", " ", text)        # Keep letters and apostrophes
    text = re.sub(r"\s+", " ", text).strip()

    doc = nlp(text)
    tokens = [
        token.lemma_.strip()
        for token in doc
        if token.text not in STOPWORDS
        and not token.is_punct
        and len(token.lemma_.strip()) > 1
    ]
    return " ".join(tokens)


def clean_corpus(texts: list[str], batch_size: int = 256) -> list[str]:
    """Fast batch preprocessing using SpaCy's nlp.pipe."""
    cleaned_inputs = []
    for text in texts:
        if not isinstance(text, str):
            cleaned_inputs.append("")
            continue
        t = text.lower()
        t = re.sub(r"<[^>]+>", " ", t)
        t = re.sub(r"http\S+|www\S+", " ", t)
        t = re.sub(r"[^a-z\s']", " ", t)
        t = re.sub(r"\s+", " ", t).strip()
        cleaned_inputs.append(t)

    results = []
    for doc in nlp.pipe(cleaned_inputs, batch_size=batch_size):
        tokens = [
            token.lemma_.strip()
            for token in doc
            if token.text not in STOPWORDS
            and not token.is_punct
            and len(token.lemma_.strip()) > 1
        ]
        results.append(" ".join(tokens))
    return results
