import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

import config
from src.preprocess import clean_corpus


def train_pipeline() -> None:
    """Load data/raw/reviews.csv, preprocess, train model, and save artifacts."""
    if not config.RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {config.RAW_DATA_PATH}. "
            "Copy reviews.csv into data/raw/reviews.csv first."
        )

    config.PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(config.RAW_DATA_PATH).dropna(subset=["text", "label"])

    if config.MAX_SAMPLES_PER_CLASS is not None:
        df = (
            df.groupby("label", group_keys=False)
            .apply(lambda g: g.sample(n=min(len(g), config.MAX_SAMPLES_PER_CLASS), random_state=config.RANDOM_STATE))
            .reset_index(drop=True)
        )

    print(f"Preprocessing {len(df)} reviews with SpaCy...")
    df["clean_text"] = clean_corpus(df["text"].tolist())
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)
    df.to_csv(config.PROCESSED_DATA_PATH, index=False)

    X_train, X_test, y_train, y_test, raw_train, raw_test = train_test_split(
        df["clean_text"],
        df["label"],
        df["text"],
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=df["label"],
    )

    vectorizer = TfidfVectorizer(
        max_features=config.MAX_FEATURES,
        ngram_range=config.NGRAM_RANGE,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    preds = model.predict(X_test_vec)
    macro_f1 = f1_score(y_test, preds, average="macro")
    print(f"Training complete | Validation Macro F1-Score: {macro_f1:.4f}")

    joblib.dump(vectorizer, config.VECTORIZER_PATH)
    joblib.dump(model, config.MODEL_PATH)
    joblib.dump(
        {"X_test": X_test, "y_test": y_test, "raw_test": raw_test},
        config.TEST_SPLIT_PATH,
    )
    print(f"Artifacts saved to {config.ARTIFACTS_DIR}")


if __name__ == "__main__":
    train_pipeline()
