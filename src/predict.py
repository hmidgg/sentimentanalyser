from pathlib import Path
import joblib

import config


class SentimentPredictor:
    def __init__(self, model_path=None, vectorizer_path=None):
        self.model_path = Path(model_path or config.MODEL_PATH)
        self.vectorizer_path = Path(vectorizer_path or config.VECTORIZER_PATH)
        self.model = None
        self.vectorizer = None
        self.is_ready = False

        if self.model_path.exists() and self.vectorizer_path.exists():
            self.model = joblib.load(self.model_path)
            self.vectorizer = joblib.load(self.vectorizer_path)
            self.is_ready = True

    def predict(self, text: str) -> dict:
        if not self.is_ready:
            return {
                "label": None,
                "confidence": None,
                "cleaned_text": "",
                "ready": False,
            }
        from src.preprocess import clean_text

        cleaned = clean_text(text)
        X = self.vectorizer.transform([cleaned])
        pred = self.model.predict(X)[0]
        confidence = None
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(X)[0]
            confidence = float(max(probs))
        return {
            "label": pred,
            "confidence": confidence,
            "cleaned_text": cleaned,
            "ready": True,
        }
