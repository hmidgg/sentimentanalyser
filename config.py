from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "reviews.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed" / "clean.csv"

ARTIFACTS_DIR = BASE_DIR / "artifacts"
VECTORIZER_PATH = ARTIFACTS_DIR / "tfidf_vectorizer.joblib"
MODEL_PATH = ARTIFACTS_DIR / "sentiment_model.joblib"
TEST_SPLIT_PATH = ARTIFACTS_DIR / "test_split.joblib"

# Training and feature extraction settings
MAX_SAMPLES_PER_CLASS = None  # Set an int (e.g., 5000) for faster runs, or None to use all rows
TEST_SIZE = 0.2
RANDOM_STATE = 42
MAX_FEATURES = 20000
NGRAM_RANGE = (1, 2)
