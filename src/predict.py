import joblib
import re

# Load saved model and vectorizer
model = joblib.load("model/genre_model.pkl")
vectorizer = joblib.load("model/tfidf_vectorizer.pkl")

# Text cleaning function (SAME as training)
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text

# Example input (you can change this)
sample_text = """
A police officer investigates a series of brutal murders 
connected to an underground crime syndicate.
"""

# Clean and transform text
cleaned_text = clean_text(sample_text)
vectorized_text = vectorizer.transform([cleaned_text])

# Predict genre
prediction = model.predict(vectorized_text)

print("Predicted Genre:", prediction[0])