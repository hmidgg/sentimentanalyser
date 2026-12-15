import streamlit as st
from src.predict import SentimentPredictor

st.set_page_config(page_title=" Sentiment Analyzer", page_icon="🎬")
st.title("🎬  Sentiment Analyzer")



@st.cache_resource
def load_predictor():
    return SentimentPredictor()


try:
    predictor = load_predictor()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

user_text = st.text_area(
    "Enter a movie review or opinion:",
    placeholder="e.g., The acting was phenomenal, even though the ending felt slightly rushed.",
    height=140,
)

if st.button("Analyze Sentiment"):
    result = predictor.predict(user_text)
    if result["label"] == "unknown":
        st.warning("Please enter valid text with meaningful words.")
    else:
        if result["label"] == "positive":
            st.success(f"Prediction: **POSITIVE** ({result['confidence']}% confidence)")
        else:
            st.error(f"Prediction: **NEGATIVE** ({result['confidence']}% confidence)")
        
