import streamlit as st
from src.predict import SentimentPredictor

st.set_page_config(page_title=" Sentiment Analyzer", page_icon="🎬")
st.title("🎬  Sentiment Analyzer")


@st.cache_resource
def load_predictor(version: int = 7):
    return SentimentPredictor()


predictor = load_predictor(version=7)

if not predictor.is_ready:
    st.caption(
        "Note: Trained artifacts (`artifacts/*.joblib`) are excluded via `.gitignore` on Streamlit Cloud. "
        "Run `python3 -m src.train` locally with `data/raw/reviews.csv` (25,000 IMDB reviews) for live predictions."
    )

user_text = st.text_area(
    "Enter a movie review or opinion:",
    placeholder="e.g., The acting was phenomenal, even though the ending felt slightly rushed.",
    height=140,
)

if st.button("Analyze Sentiment"):
    if not predictor.is_ready:
        st.warning(
            "Model artifacts are not available in this cloud environment. "
            "Run `python3 -m src.train` locally with `data/raw/reviews.csv` to generate `artifacts/*.joblib`."
        )
    else:
        result = predictor.predict(user_text)
        if result["label"] == "unknown":
            st.warning("Please enter valid text with meaningful words.")
        else:
            raw_conf = result.get("confidence")
            conf_str = f"{raw_conf * 100:.1f}%" if raw_conf is not None else "N/A"
            if result["label"] == "positive":
                st.success(f"Prediction: **POSITIVE** ({conf_str} confidence)")
            else:
                st.error(f"Prediction: **NEGATIVE** ({conf_str} confidence)")
