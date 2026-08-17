import streamlit as st
import joblib

# Load trained model
model = joblib.load("models/fake_news_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

# Page configuration
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰"
)

st.title("📰 Fake News Detection using NLP")
st.write("Enter a news article below to check whether it is Fake or Real.")

# Text input
news_text = st.text_area(
    "Enter News Article:",
    height=250,
    placeholder="Paste the news article here..."
)

# Prediction button
if st.button("🔍 Check News"):

    if news_text.strip() == "":
        st.warning("Please enter some news text.")

    else:
        # Convert text using trained TF-IDF vectorizer
        text_vector = vectorizer.transform([news_text])

        # Make prediction
        prediction = model.predict(text_vector)[0]

        # Display result
        if prediction == 0:
            st.error("🚨 FAKE NEWS")
        else:
            st.success("✅ REAL NEWS")