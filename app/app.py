import streamlit as st
import joblib
import re

# Load model and vectorizer
model = joblib.load("model/genre_model.pkl")
vectorizer = joblib.load("model/tfidf_vectorizer.pkl")

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text

# App UI
st.title("🎬 Movie Genre Classification")
st.write("Enter a movie description and predict its genre")

user_input = st.text_area("Movie Description")

if st.button("Predict Genre"):
    if user_input.strip() == "":
        st.warning("Please enter a movie description")
    else:
        cleaned = clean_text(user_input)
        vectorized = vectorizer.transform([cleaned])
        prediction = model.predict(vectorized)
        st.success(f"Predicted Genre: **{prediction[0]}**")