import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
import config


def evaluate_model() -> None:
    """Evaluate the trained model on the test split and print error analysis."""
    vectorizer = joblib.load(config.VECTORIZER_PATH)
    model = joblib.load(config.MODEL_PATH)
    split_data = joblib.load(config.TEST_SPLIT_PATH)

    X_test = split_data["X_test"]
    y_test = split_data["y_test"]
    raw_test = split_data["raw_test"]

    X_test_vec = vectorizer.transform(X_test)
    preds = model.predict(X_test_vec)
    probs = model.predict_proba(X_test_vec).max(axis=1)

    print("=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    print(classification_report(y_test, preds))

    print("CONFUSION MATRIX (rows=actual, cols=predicted):")
    print(confusion_matrix(y_test, preds, labels=model.classes_))

    results = pd.DataFrame({
        "raw_text": raw_test.values,
        "actual": y_test.values,
        "predicted": preds,
        "confidence": probs,
    })
    mistakes = results[results["actual"] != results["predicted"]].sort_values(
        by="confidence", ascending=False
    )

    print("\n" + "=" * 60)
    print(f"TOP 5 HIGH-CONFIDENCE MISTAKES (Total errors: {len(mistakes)} / {len(results)})")
    print("=" * 60)
    for _, row in mistakes.head(5).iterrows():
        snippet = row["raw_text"][:220].replace("\n", " ")
        print(f"\n[Actual: {row['actual']} | Predicted: {row['predicted']} ({row['confidence']*100:.1f}%)]")
        print(f"Review: {snippet}...")


if __name__ == "__main__":
    evaluate_model()
