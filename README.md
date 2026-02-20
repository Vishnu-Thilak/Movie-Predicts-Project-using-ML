# 🎬 Movie Genre Classification

This project predicts the genre of a movie based on its description using Machine Learning and Natural Language Processing.

## 🔍 Problem Statement
Given a movie plot description, predict its genre such as drama, thriller, comedy, documentary, etc.

## 🧠 Approach
- Text preprocessing (lowercasing, punctuation removal)
- Feature extraction using TF-IDF
- Model training using Multinomial Naive Bayes
- Model evaluation using accuracy and classification report
- Deployment using Streamlit

## 🛠️ Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn
- Streamlit

## 🚀 How to Run
```bash
pip install -r requirements.txt
streamlit run app/app.py

📌 Result

The model predicts movie genres in real time through a web interface.
