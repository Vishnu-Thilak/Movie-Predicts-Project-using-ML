import pandas as pd

# Load dataset
train_data = pd.read_csv(
    "data/train_data.txt",
    sep=" ::: ",
    engine="python",
    names=["ID", "TITLE", "GENRE", "DESCRIPTION"]
)

print(train_data.head())
import re

# Function to clean text
def clean_text(text):
    text = text.lower()                      # convert to lowercase
    text = re.sub(r'[^a-z\s]', '', text)     # remove punctuation & numbers
    text = re.sub(r'\s+', ' ', text)         # remove extra spaces
    return text

# Apply cleaning
train_data["clean_description"] = train_data["DESCRIPTION"].apply(clean_text)

print(train_data[["DESCRIPTION", "clean_description"]].head())
from sklearn.feature_extraction.text import TfidfVectorizer

# Create TF-IDF vectorizer
vectorizer = TfidfVectorizer(max_features=5000)

# Input features (X) and target (y)
X = vectorizer.fit_transform(train_data["clean_description"])
y = train_data["GENRE"]

print("Feature matrix shape:", X.shape)
from sklearn.model_selection import train_test_split

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42
)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])
from sklearn.naive_bayes import MultinomialNB

# Create model
model = MultinomialNB()

# Train model
model.fit(X_train, y_train)

print("Model training completed")
from sklearn.metrics import accuracy_score, classification_report

# Predict on test data
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# Detailed performance
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
import joblib
import os

# Create model directory if not exists
os.makedirs("model", exist_ok=True)

# Save model
joblib.dump(model, "model/genre_model.pkl")

# Save vectorizer
joblib.dump(vectorizer, "model/tfidf_vectorizer.pkl")

print("Model and vectorizer saved successfully")