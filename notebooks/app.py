import streamlit as st
import joblib

# Load model and vectorizer
model = joblib.load("models/fake_news_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

# Page settings
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered"
)

# Title
st.title("📰 Fake News Detection System")
st.write(
    "Enter a news article below and our NLP model will classify it "
    "as Fake or Real."
)

st.divider()

# News input
news_text = st.text_area(
    "📝 Enter News Article",
    height=250,
    placeholder="Paste the complete news article here..."
)

# Analyze button
if st.button("🔍 Analyze News", use_container_width=True):

    if not news_text.strip():
        st.warning("⚠️ Please enter a news article.")

    else:
        # Convert text into TF-IDF
        text_vector = vectorizer.transform([news_text])

        # Prediction
        prediction = model.predict(text_vector)[0]

        # Probability
        probabilities = model.predict_proba(text_vector)[0]

        fake_probability = probabilities[0] * 100
        real_probability = probabilities[1] * 100

        st.divider()

        # Result
        if prediction == 0:
            st.error("🚨 FAKE NEWS")
            confidence = fake_probability
        else:
            st.success("✅ REAL NEWS")
            confidence = real_probability

        # Metrics
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Confidence",
                f"{confidence:.2f}%"
            )

        with col2:
            st.metric(
                "Fake Probability",
                f"{fake_probability:.2f}%"
            )

        with col3:
            st.metric(
                "Real Probability",
                f"{real_probability:.2f}%"
            )

        st.divider()

        # Model information
        st.subheader("🤖 Model Information")

        st.write("**Algorithm:** Logistic Regression")
        st.write("**Feature Extraction:** TF-IDF")
        st.write("**Task:** Binary Text Classification")

        st.info(
            "⚠️ This system predicts based on patterns learned from "
            "its training dataset. It does not independently verify "
            "claims against live news sources."
        )

# About section
with st.expander("ℹ️ About this project"):

    st.write("""
    This project uses Natural Language Processing (NLP) and Machine
    Learning to classify news articles as Fake or Real.

    Pipeline:

    News Article
        ↓
    Text Processing
        ↓
    TF-IDF
        ↓
    Logistic Regression
        ↓
    Fake / Real Prediction
    """)