import joblib
import config
from src.preprocess import clean_text


class SentimentPredictor:
    """Load saved TF-IDF vectorizer and classifier for inference."""

    def __init__(self):
        if not config.VECTORIZER_PATH.exists() or not config.MODEL_PATH.exists():
            raise FileNotFoundError(
                "Model artifacts not found. Run `python3 -m src.train` first."
            )
        self.vectorizer = joblib.load(config.VECTORIZER_PATH)
        self.model = joblib.load(config.MODEL_PATH)

    def predict(self, text: str) -> dict:
        cleaned = clean_text(text)
        if not cleaned:
            return {"label": "unknown", "confidence": 0.0, "cleaned_text": ""}

        features = self.vectorizer.transform([cleaned])
        label = self.model.predict(features)[0]
        confidence = float(self.model.predict_proba(features)[0].max())

        return {
            "label": label,
            "confidence": round(confidence * 100, 2),
            "cleaned_text": cleaned,
        }
